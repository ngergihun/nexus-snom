"""A window to turn a neaspec folder or file(s) into a NeXus file, styled like the dark theme of VS Code.

    python converter_app.py

Choose a location folder (a session, or the folder of one measurement) or one or more files
(Interferograms.txt, Spectra.txt, the .txt of a scan, .gsf images, an overview .png),
then press Convert. The NeXus file goes to the folder "converted" unless you choose another place,
and an HTML report with all parameters and plots can be written next to it.

Or choose a project folder: every subfolder in it is a session, and each becomes a NeXus file of its own,
in "converted/<project name>" unless you choose another folder.
"""
import contextlib
import queue
import subprocess
import sys
import threading
import tkinter as tk
import traceback
import webbrowser
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import h5py

from convert_and_list import TIMEZONE, write_report
from neasnom_nexus import NeaSnomFile

HERE = Path(__file__).resolve().parent
OUTPUT_FOLDER = HERE / "converted"

# Colours of the VS Code "Dark Modern" theme.
BG = "#1f1f1f"            # editor
PANEL = "#181818"         # title bar, side bar, panel
BORDER = "#2b2b2b"
INPUT = "#313131"
INPUT_BORDER = "#3c3c3c"
FG = "#cccccc"
FG_BRIGHT = "#e7e7e7"
MUTED = "#9d9d9d"
ACCENT = "#0078d4"
ACCENT_HOVER = "#026ec1"
SECONDARY_HOVER = "#3c3c3c"
SELECTION = "#264f78"
STATUS = "#007acc"
STATUS_ERROR = "#c72e0f"
GREEN, RED, YELLOW, BLUE = "#89d185", "#f48771", "#cca700", "#3794ff"


class QueueWriter:
    """Sends everything printed by the converter to the log in the window."""

    def __init__(self, q):
        self.q = q

    def write(self, text):
        if text:
            self.q.put(("log", text))

    def flush(self):
        pass


def convert(sources, output, timezone, user, pixel_size, report):
    """Write the NeXus file and, if wanted, its report. Returns (entries, report path or None)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary name first, so a failed run never destroys an earlier file.
    part = output.with_name(output.name + ".part")
    try:
        with NeaSnomFile(part, user=user, timezone=timezone) as f:
            f.h5.attrs["file_name"] = output.name
            f.add_session(sources if len(sources) > 1 else sources[0], pixel_size)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(output)
    with h5py.File(output) as h:
        entries = [k + (" (empty)" if k.startswith("overview_") and not h[k]["data"].attrs["available"] else "") for k in h]
    print(f"wrote {output}: " + ", ".join(entries))
    if not report:
        return entries, None
    print("making the report ...")
    path = output.with_name(output.stem + " report.html")
    write_report(output, path)
    print(f"wrote {path}")
    return entries, path


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("neaspec → NeXus")
        self.geometry("780x780")
        self.minsize(700, 640)
        self.configure(background=BG)
        with contextlib.suppress(tk.TclError):  # dark title bar on macOS
            self.tk.call("::tk::unsupported::MacWindowStyle", "appearance", self._w, "darkaqua")
        self.sources = []
        self.project = None  # the project folder, when every subfolder is converted as a session of its own
        self.output_chosen = False  # True once the user picked the output file or folder themselves
        self.result = None
        self.messages = queue.Queue()

        self.source_text = tk.StringVar(value="Nothing chosen yet")
        self.output = tk.StringVar()
        self.timezone = tk.StringVar(value=TIMEZONE)
        self.user = tk.StringVar()
        self.pixel_size = tk.StringVar()
        self.report = tk.BooleanVar(value=False)
        self.open_report = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Choose a folder or files to convert")

        self.fonts()
        self.style()
        self.build()
        self.after(100, self.poll)

    # -- theme
    def fonts(self):
        family = font.nametofont("TkDefaultFont").actual("family")
        self.ui = (family, 13)
        self.ui_bold = (family, 13, "bold")
        self.small = (family, 11)
        self.heading = (family, 11, "bold")
        self.title_font = (family, 15, "bold")
        self.mono = ("Menlo", 12) if sys.platform == "darwin" else ("Consolas", 11)

    def style(self):
        s = ttk.Style(self)
        s.theme_use("clam")  # the only built-in theme whose colours can all be changed
        s.configure(".", background=BG, foreground=FG, font=self.ui, bordercolor=BORDER, focuscolor=ACCENT,
                    troughcolor=PANEL, selectbackground=SELECTION, selectforeground=FG_BRIGHT)
        s.configure("TFrame", background=BG)
        s.configure("Panel.TFrame", background=PANEL)
        s.configure("Line.TFrame", background=BORDER)
        s.configure("TLabel", background=BG, foreground=FG)
        s.configure("Panel.TLabel", background=PANEL)
        s.configure("Title.TLabel", background=PANEL, foreground=FG_BRIGHT, font=self.title_font)
        s.configure("Muted.TLabel", foreground=MUTED, font=self.small)
        s.configure("PanelMuted.TLabel", background=PANEL, foreground=MUTED, font=self.small)
        s.configure("Heading.TLabel", foreground=FG_BRIGHT, font=self.heading)
        s.configure("Name.TLabel", foreground=FG_BRIGHT)
        s.configure("Tab.TLabel", background=PANEL, foreground=FG_BRIGHT, font=self.heading)
        s.configure("TabLine.TFrame", background=ACCENT)

        # Buttons: flat, blue for the main action, grey for the others.
        flat = dict(relief="flat", borderwidth=1, padding=(14, 5), font=self.ui)
        for name, bg, hover, fg in (("Primary", ACCENT, ACCENT_HOVER, "#ffffff"), ("Secondary", INPUT, SECONDARY_HOVER, FG)):
            s.configure(f"{name}.TButton", background=bg, foreground=fg, bordercolor=bg, lightcolor=bg, darkcolor=bg, **flat)
            s.map(f"{name}.TButton",
                  background=[("disabled", "#2a2a2a"), ("pressed", hover), ("active", hover)],
                  bordercolor=[("disabled", "#2a2a2a"), ("focus", ACCENT), ("active", hover)],
                  lightcolor=[("disabled", "#2a2a2a"), ("pressed", hover), ("active", hover)],
                  darkcolor=[("disabled", "#2a2a2a"), ("pressed", hover), ("active", hover)],
                  foreground=[("disabled", "#6e6e6e")])

        s.configure("TEntry", fieldbackground=INPUT, foreground=FG, insertcolor=FG, bordercolor=INPUT_BORDER,
                    lightcolor=INPUT, darkcolor=INPUT, padding=(6, 4))
        s.map("TEntry", bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)])

        s.configure("TCheckbutton", background=BG, foreground=FG, indicatorbackground=INPUT, indicatorforeground="#ffffff",
                    upperbordercolor=INPUT_BORDER, lowerbordercolor=INPUT_BORDER, indicatormargin=(0, 0, 8, 0), padding=2)
        s.map("TCheckbutton",
              background=[("active", BG)],
              foreground=[("disabled", "#6e6e6e")],
              indicatorbackground=[("disabled", "#2a2a2a"), ("selected", ACCENT), ("active", SECONDARY_HOVER)],
              upperbordercolor=[("selected", ACCENT)], lowerbordercolor=[("selected", ACCENT)])

        # A thin progress line, as at the top of a VS Code panel.
        s.configure("Line.Horizontal.TProgressbar", thickness=2, background=ACCENT, troughcolor=PANEL,
                    bordercolor=PANEL, lightcolor=ACCENT, darkcolor=ACCENT)

        # Scroll bar without arrows.
        s.layout("Slim.Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
            ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        s.configure("Slim.Vertical.TScrollbar", background="#424242", troughcolor=PANEL, bordercolor=PANEL,
                    lightcolor="#424242", darkcolor="#424242", arrowsize=10, gripcount=0)
        s.map("Slim.Vertical.TScrollbar", background=[("active", "#4f4f4f")])

    # -- layout
    def build(self):
        # Title bar
        top = ttk.Frame(self, style="Panel.TFrame", padding=(20, 14))
        top.pack(fill="x")
        ttk.Label(top, text="neaspec → NeXus", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="convert an s-SNOM / nano-FTIR session to one NeXus file", style="PanelMuted.TLabel").pack(side="left", padx=12, pady=(3, 0))
        ttk.Frame(self, style="Line.TFrame", height=1).pack(fill="x")

        # Status bar (packed before the middle, so it keeps its place when the window gets small)
        self.status_bar = tk.Frame(self, background=STATUS, height=24)
        self.status_bar.pack(side="bottom", fill="x")
        self.status_icon = tk.Label(self.status_bar, text="●", background=STATUS, foreground="#ffffff", font=self.small)
        self.status_icon.pack(side="left", padx=(10, 4))
        tk.Label(self.status_bar, textvariable=self.status, background=STATUS, foreground="#ffffff", font=self.small,
                 anchor="w").pack(side="left", fill="x", expand=True)
        self.status_zone = tk.Label(self.status_bar, background=STATUS, foreground="#ffffff", font=self.small)
        self.status_zone.pack(side="right", padx=10)
        self.timezone.trace_add("write", lambda *_: self.status_zone.configure(text=self.timezone.get().strip() or "no time zone"))
        self.timezone.set(self.timezone.get())
        self.status_parts = [self.status_bar, self.status_icon, self.status_zone, *self.status_bar.winfo_children()]

        # Settings
        main = ttk.Frame(self, padding=(20, 6, 20, 10))
        main.pack(side="top", fill="x")
        main.columnconfigure(0, weight=1)

        source = self.section(main, "SOURCE", "Location folder: one session or measurement.  Files: one or more neaspec files.  "
                                              "Project folder: every subfolder is a session, and each gets its own NeXus file.")
        source.note.configure(wraplength=700, justify="left")
        buttons = ttk.Frame(source)
        buttons.pack(fill="x", pady=(6, 0))
        ttk.Button(buttons, text="Choose Location Folder…", style="Secondary.TButton", command=self.choose_folder).pack(side="left")
        ttk.Button(buttons, text="Choose Files…", style="Secondary.TButton", command=self.choose_files).pack(side="left", padx=8)
        ttk.Button(buttons, text="Choose Project Folder…", style="Secondary.TButton", command=self.choose_project).pack(side="left")
        self.source_label = ttk.Label(source, textvariable=self.source_text, style="Muted.TLabel", wraplength=700, justify="left")
        self.source_label.pack(fill="x", pady=(6, 0))

        self.save_section = self.section(main, "SAVE TO", "")
        row = ttk.Frame(self.save_section)
        row.pack(fill="x", pady=(6, 0))
        ttk.Entry(row, textvariable=self.output, font=self.ui).pack(side="left", fill="x", expand=True)
        self.save_button = ttk.Button(row, style="Secondary.TButton", command=self.choose_output)
        self.save_button.pack(side="left", padx=(8, 0))

        options = self.section(main, "OPTIONS", None)
        grid = ttk.Frame(options)
        grid.pack(fill="x", pady=(4, 0))
        for i, (name, var, hint) in enumerate([
                ("Time Zone", self.timezone, "e.g. Europe/Vienna; empty: times have no UTC offset"),
                ("User", self.user, "optional"),
                ("Overview Pixel Size (µm)", self.pixel_size, "optional, from the ruler in the overview picture")]):
            ttk.Label(grid, text=name, style="Name.TLabel").grid(row=i, column=0, sticky="w", pady=3)
            ttk.Entry(grid, textvariable=var, width=22, font=self.ui).grid(row=i, column=1, sticky="w", padx=12, pady=3)
            ttk.Label(grid, text=hint, style="Muted.TLabel").grid(row=i, column=2, sticky="w")
        ttk.Checkbutton(options, text="Also write an HTML report with all parameters and plots", variable=self.report,
                        command=self.update_report_box).pack(anchor="w", pady=(8, 0))
        self.open_box = ttk.Checkbutton(options, text="Open the report when done", variable=self.open_report)
        self.open_box.pack(anchor="w", padx=(26, 0))

        actions = ttk.Frame(main)
        actions.pack(fill="x", pady=(14, 0))
        self.convert_button = ttk.Button(actions, text="Convert", style="Primary.TButton", command=self.start, state="disabled")
        self.convert_button.pack(side="left")
        self.reveal_button = ttk.Button(actions, text="Show in Finder" if sys.platform == "darwin" else "Show File",
                                        style="Secondary.TButton", command=self.reveal, state="disabled")
        self.reveal_button.pack(side="right")
        self.report_button = ttk.Button(actions, text="Open Report", style="Secondary.TButton", command=self.show_report, state="disabled")
        self.report_button.pack(side="right", padx=8)


        # Output panel
        panel = ttk.Frame(self, style="Panel.TFrame")
        panel.pack(side="top", fill="both", expand=True)
        ttk.Frame(panel, style="Line.TFrame", height=1).pack(fill="x")
        self.progress = ttk.Progressbar(panel, mode="indeterminate", style="Line.Horizontal.TProgressbar")
        self.progress.pack(fill="x")
        tabs = ttk.Frame(panel, style="Panel.TFrame", padding=(20, 6, 20, 0))
        tabs.pack(fill="x")
        tab = ttk.Frame(tabs, style="Panel.TFrame")
        tab.pack(side="left")
        ttk.Label(tab, text="OUTPUT", style="Tab.TLabel").pack(pady=(0, 4))
        ttk.Frame(tab, style="TabLine.TFrame", height=1).pack(fill="x")
        body = ttk.Frame(panel, style="Panel.TFrame", padding=(20, 6, 6, 8))
        body.pack(fill="both", expand=True)
        self.log = tk.Text(body, height=6, wrap="word", state="disabled", font=self.mono, background=PANEL, foreground=FG,
                           insertbackground=FG, selectbackground=SELECTION, relief="flat", borderwidth=0,
                           highlightthickness=0, padx=0, pady=4)
        for tag, colour in (("ok", GREEN), ("error", RED), ("warn", YELLOW), ("info", BLUE), ("muted", MUTED)):
            self.log.tag_configure(tag, foreground=colour)
        bar = ttk.Scrollbar(body, command=self.log.yview, style="Slim.Vertical.TScrollbar")
        self.log.configure(yscrollcommand=bar.set)
        self.log.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        self.update_save_section()

    def section(self, parent, title, description):
        """A block like those in the VS Code settings: a heading, a grey description, then its controls."""
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=(10, 4))
        ttk.Label(frame, text=title, style="Heading.TLabel").pack(anchor="w")
        frame.note = ttk.Label(frame, text=description or "", style="Muted.TLabel")
        if description is not None:
            frame.note.pack(anchor="w", pady=(2, 0))
        return frame

    def update_save_section(self):
        """SAVE TO is a file for one session and a folder for a project."""
        if self.project:
            self.save_section.note.configure(text="The folder for the NeXus files, one per session; the reports go next to them")
            self.save_button.configure(text="Choose Folder…")
        else:
            self.save_section.note.configure(text="The NeXus file to write; the report goes next to it")
            self.save_button.configure(text="Save As…")
        self.update_report_box()

    def update_report_box(self):
        # Opening one report per session of a project would open many browser tabs at once.
        wanted = self.report.get() and not self.project
        self.open_box.configure(state="normal" if wanted else "disabled")

    def set_status(self, text, icon="●", colour=STATUS):
        self.status.set(text)
        self.status_icon.configure(text=icon)
        for widget in self.status_parts:
            widget.configure(background=colour)

    # -- choosing
    def choose_folder(self):
        folder = filedialog.askdirectory(title="Choose a location folder: one neaspec session or measurement")
        if folder:
            self.set_sources([Path(folder)])

    def choose_project(self):
        folder = filedialog.askdirectory(title="Choose a project folder: every subfolder is a session")
        if not folder:
            return
        folder = Path(folder)
        sessions = sorted((p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")), key=lambda p: p.name.lower())
        if not sessions:
            messagebox.showerror("No sessions", f"{folder.name} has no subfolders.\n\nTo convert one session, use Choose Location Folder.")
            return
        self.set_mode(folder)
        self.sources = sessions
        names = ", ".join(p.name for p in sessions[:3]) + (", …" if len(sessions) > 3 else "")
        self.source_text.set(f"Project:  {folder}\n{len(sessions)} session{'s' * (len(sessions) != 1)}: {names}")
        self.source_label.configure(foreground=FG)
        if not self.output_chosen:
            self.output.set(str(OUTPUT_FOLDER / folder.name))
        self.convert_button.configure(state="normal")
        self.set_status(f"Ready — {len(sessions)} session{'s' * (len(sessions) != 1)} to convert")

    def set_mode(self, project):
        """Switch between one NeXus file and one per session. The output is a file in one and a folder in the other."""
        if bool(project) != bool(self.project):
            self.output_chosen = False
        self.project = project
        self.update_save_section()

    def choose_files(self):
        files = filedialog.askopenfilenames(
            title="Choose neaspec file(s)",
            filetypes=[("neaspec files", "*.txt *.gsf *.png"), ("All files", "*")])
        if files:
            self.set_sources([Path(f) for f in files])

    def set_sources(self, sources):
        self.set_mode(None)
        self.sources = sources
        first = sources[0]
        if len(sources) == 1:
            self.source_text.set(f"{'Folder' if first.is_dir() else 'File'}:  {first}")
        else:
            self.source_text.set(f"{len(sources)} files in {first.parent}:\n" + ", ".join(p.name for p in sources[:4])
                                 + (", …" if len(sources) > 4 else ""))
        self.source_label.configure(foreground=FG)
        if not self.output_chosen:
            name = first.stem if first.is_file() else first.resolve().name
            self.output.set(str(OUTPUT_FOLDER / (name + ".nxs")))
        self.convert_button.configure(state="normal")
        self.set_status("Ready — press Convert")

    def choose_output(self):
        if self.project:
            current = Path(self.output.get()) if self.output.get() else OUTPUT_FOLDER
            start = next((p for p in (current, *current.parents) if p.exists()), HERE)
            folder = filedialog.askdirectory(title="Choose the folder for the NeXus files", initialdir=start)
            if folder:
                self.output.set(folder)
                self.output_chosen = True
            return
        current = Path(self.output.get()) if self.output.get() else OUTPUT_FOLDER / "session.nxs"
        path = filedialog.asksaveasfilename(title="Save the NeXus file as", defaultextension=".nxs",
                                            initialdir=current.parent if current.parent.exists() else HERE,
                                            initialfile=current.name,
                                            filetypes=[("NeXus files", "*.nxs"), ("HDF5 files", "*.h5 *.hdf5")])
        if path:
            self.output.set(path)
            self.output_chosen = True

    # -- converting
    def options(self):
        """(time zone, user, pixel size, report) from the window, or None after telling what is wrong."""
        timezone = self.timezone.get().strip() or None
        if timezone:
            try:
                ZoneInfo(timezone)
            except (ZoneInfoNotFoundError, ValueError):
                messagebox.showerror("Unknown time zone", f"“{timezone}” is not a time zone. Use a name like Europe/Vienna, or leave it empty.")
                return None
        pixel_size = None
        if self.pixel_size.get().strip():
            try:
                pixel_size = float(self.pixel_size.get().replace(",", "."))
            except ValueError:
                messagebox.showerror("Pixel size", "The overview pixel size must be a number, in µm.")
                return None
        return timezone, self.user.get().strip() or None, pixel_size, self.report.get()

    def start(self):
        if not self.sources:
            return
        output = Path(self.output.get().strip()).expanduser()
        if not output.name:
            messagebox.showerror("Nothing to save to", "Give a folder to save to." if self.project else "Give a file to save to.")
            return
        options = self.options()
        if options is None:
            return
        if self.project:
            return self.start_project(output, options)
        if output.suffix == "":
            output = output.with_suffix(".nxs")
        if output.exists() and not messagebox.askyesno("Replace file?", f"{output.name} already exists in\n{output.parent}\n\nReplace it?"):
            return

        self.begin(f"> converting {', '.join(p.name for p in self.sources)}\n")
        self.set_status("Converting…", icon="⟳")
        threading.Thread(target=self.work, args=(list(self.sources), output, *options), daemon=True).start()

    def start_project(self, folder, options):
        if folder.exists() and not folder.is_dir():
            messagebox.showerror("Not a folder", f"{folder} is a file. Choose a folder for the NeXus files.")
            return
        existing = [s.name for s in self.sources if (folder / (s.name + ".nxs")).exists()]
        skip = False
        if existing:
            answer = messagebox.askyesnocancel(
                "Some sessions are already converted",
                f"{len(existing)} of {len(self.sources)} NeXus files already exist in\n{folder}\n\n"
                "Yes: replace them\nNo: keep them and convert only the other sessions\nCancel: do nothing")
            if answer is None:
                return
            skip = not answer
        self.begin(f"> converting {len(self.sources)} sessions of {self.project.name} to {folder}\n")
        self.progress.configure(mode="determinate", maximum=len(self.sources), value=0)
        threading.Thread(target=self.work_project, args=(list(self.sources), folder, skip, *options), daemon=True).start()

    def begin(self, first_line):
        self.result = None
        self.clear_log()
        self.write_log(first_line)
        self.set_busy(True)

    def work_project(self, sessions, folder, skip, *options):
        """Convert every session to its own file. A session that fails is reported, and the next one goes on."""
        done, skipped, failed = [], [], []
        writer = QueueWriter(self.messages)
        with contextlib.redirect_stdout(writer):
            for i, session in enumerate(sessions, 1):
                self.messages.put(("progress", (i - 1, f"Converting {i}/{len(sessions)}: {session.name}")))
                print()
                print(f"> [{i}/{len(sessions)}] {session.name}")
                output = folder / (session.name + ".nxs")
                if skip and output.exists():
                    print("skipped (already converted)")
                    skipped.append(session.name)
                    continue
                try:
                    convert([session], output, *options)
                    done.append(session.name)
                except Exception as error:
                    print(f"Error: {error or type(error).__name__}")
                    failed.append(session.name)
                except SystemExit as error:  # the report code uses it for some messages
                    print(f"Error: {error}")
                    failed.append(session.name)
        self.messages.put(("project done", (folder, done, skipped, failed)))

    def work(self, *args):
        writer = QueueWriter(self.messages)
        try:
            with contextlib.redirect_stdout(writer):
                entries, report = convert(*args)
            self.messages.put(("done", (args[1], entries, report)))
        except BaseException as error:  # SystemExit too: the report code uses it for some messages
            self.messages.put(("log", traceback.format_exc()))
            self.messages.put(("failed", str(error) or type(error).__name__))

    def poll(self):
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "log":
                    self.write_log(value)
                elif kind == "done":
                    self.finished(*value)
                elif kind == "progress":
                    self.progress["value"] = value[0]
                    self.set_status(value[1], icon="⟳")
                elif kind == "project done":
                    self.finished_project(*value)
                elif kind == "failed":
                    self.set_busy(False)
                    self.set_status(f"Failed: {value}", icon="✕", colour=STATUS_ERROR)
                    messagebox.showerror("Conversion failed", value)
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def finished(self, output, entries, report):
        self.set_busy(False)
        self.result = (output, report)
        self.reveal_button.configure(state="normal")
        self.report_button.configure(state="normal" if report else "disabled")
        self.set_status(f"{output.name} — {len(entries)} entr{'y' if len(entries) == 1 else 'ies'}: {', '.join(entries)}", icon="✓")
        if report and self.open_report.get():
            self.show_report()

    def finished_project(self, folder, done, skipped, failed):
        self.set_busy(False)
        self.result = (folder, None)
        self.reveal_button.configure(state="normal" if folder.exists() else "disabled")
        parts = [f"{len(done)} of {len(done) + len(skipped) + len(failed)} sessions converted"]
        parts += [f"{len(skipped)} skipped"] * bool(skipped) + [f"{len(failed)} failed"] * bool(failed)
        text = ", ".join(parts)
        self.write_log(f"\n> {text}\n")
        if failed and not done:
            self.set_status(text, icon="✕", colour=STATUS_ERROR)
        else:
            self.set_status(text, icon="!" if failed else "✓")
        if failed:
            names = "\n".join(failed[:10]) + ("\n…" if len(failed) > 10 else "")
            messagebox.showwarning("Some sessions failed", f"{text}.\n\nFailed:\n{names}\n\nThe log says why.")

    def set_busy(self, busy):
        state = "disabled" if busy else "normal"
        self.convert_button.configure(state=state)
        if busy:
            self.reveal_button.configure(state="disabled")
            self.report_button.configure(state="disabled")
            if not self.project:
                self.progress.configure(mode="indeterminate")
                self.progress.start(8)
        else:
            self.progress.stop()
            self.progress.configure(mode="indeterminate", value=0)

    # -- log
    def clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def write_log(self, text):
        """Colours as in a terminal: green for written files, red for errors, yellow for skipped folders."""
        if text.startswith("wrote"):
            tag = "ok"
        elif text.startswith("Traceback") or "Error" in text:
            tag = "error"
        elif text.startswith("skipped"):
            tag = "warn"
        elif text.startswith(">"):
            tag = "info"
        elif text.startswith("making"):
            tag = "muted"
        else:
            tag = ()
        self.log.configure(state="normal")
        self.log.insert("end", text, tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    # -- results
    def reveal(self):
        if not self.result:
            return
        path = self.result[0]
        if path.is_dir():  # a project: open its output folder
            subprocess.run(["open" if sys.platform == "darwin" else "explorer" if sys.platform == "win32" else "xdg-open", str(path)])
        elif sys.platform == "darwin":
            subprocess.run(["open", "-R", str(path)])
        elif sys.platform == "win32":
            subprocess.run(["explorer", "/select,", str(path)])
        else:
            subprocess.run(["xdg-open", str(path.parent)])

    def show_report(self):
        if self.result and self.result[1]:
            webbrowser.open(self.result[1].resolve().as_uri())


if __name__ == "__main__":
    App().mainloop()
