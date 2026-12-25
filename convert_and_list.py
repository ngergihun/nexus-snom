"""Convert a neaspec folder or file to a NeXus file and write an HTML report of what is in it.

    python convert_and_list.py FOLDER_OR_FILE                  a neaspec session or measurement folder, or a file
    python convert_and_list.py FOLDER_OR_FILE --range 650 1750 plot only this part of the spectra (1/cm); the file keeps everything
    python convert_and_list.py FOLDER_OR_FILE --no-open        do not open the report in the browser
    python convert_and_list.py FOLDER_OR_FILE --fields         also list every field with its type and size in the terminal
    python convert_and_list.py FOLDER_OR_FILE --attributes     the same, with the attributes (units, NeXus classes, ...)

Written to the folder "converted":
    <name>.nxs            the NeXus file
    <name> report.html    all fields that are not measured data, with their values, and plots of all measured data

The report is one file with the pictures inside, so it can be moved or sent on its own.
The raw data is only read, and the plots show the stored values: nothing is averaged, levelled or normalized.
"""
import argparse
import base64
import html
import io
import re
import webbrowser
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from neasnom_nexus import NeaSnomFile
from plot_session import INK, LINE, MUTED, plot_overview, plt, positions, scan_frame, text

HERE = Path(__file__).resolve().parent
TIMEZONE = "Europe/Vienna"

# Fields in a data group that describe the data and are not measured themselves.
DESCRIPTIVE = {"pixel_size", "scanner_center"}
SECTIONS = {"": "General", "source_files": "Source files", "data": "Picture"}
# Units as they are shown in the report. The file keeps its own spelling.
UNIT_TEXT = {"um": "µm", "deg": "°", "percent": "%", "1/cm": "cm⁻¹"}

STYLE = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #f6f5f2; color: #0b0b0b; font: 15px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 1240px; margin: 0 auto; padding: 32px 24px 64px; }
h1 { font-size: 26px; line-height: 1.25; margin: 0 0 4px; overflow-wrap: anywhere; }
h2 { font-size: 21px; margin: 0; overflow-wrap: anywhere; }
h3 { font-size: 12px; margin: 0 0 6px; color: #52514e; text-transform: uppercase; letter-spacing: .05em; }
.muted { color: #52514e; }
nav { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 18px 0 0; }
a { color: #1f5fae; }
section { margin-top: 44px; padding-top: 20px; border-top: 2px solid #0b0b0b; }
.cards { columns: 340px; column-gap: 16px; margin: 16px 0; }
.card, details, figure { background: #fff; border: 1px solid #e4e3df; border-radius: 8px; }
.card { break-inside: avoid; padding: 14px 16px; margin: 0 0 16px; }
table { width: 100%; border-collapse: collapse; }
td { padding: 4px 0; border-top: 1px solid #efeeea; vertical-align: top; overflow-wrap: anywhere; }
tr:first-child td { border-top: 0; }
td:first-child { width: 46%; padding-right: 12px; color: #52514e; }
.empty { color: #8a8983; font-style: italic; }
details { margin: 0 0 12px; padding: 10px 16px; }
summary { cursor: pointer; font-weight: 600; }
details table { margin-top: 8px; }
details td:first-child { width: 26%; }
pre { overflow-x: auto; font-size: 12px; background: #f6f5f2; padding: 12px; border-radius: 6px; }
figure { margin: 16px 0 0; padding: 16px; }
figcaption { margin-bottom: 10px; }
figcaption strong { font-size: 16px; }
figure img { display: block; max-width: 100%; height: auto; margin: 0 auto; }
@media print { body { background: #fff; } figure, .card { border: 0; padding: 0; } }
"""


def convert(source, output, timezone=TIMEZONE):
    """Write everything found in `source` to the NeXus file `output`."""
    output.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary name first, so a failed run never destroys an earlier file.
    part = output.with_name(output.name + ".part")
    with NeaSnomFile(part, timezone=timezone) as f:
        f.h5.attrs["file_name"] = output.name
        f.add_session(source)
    part.replace(output)


def type_name(dtype):
    """'text' for strings, 'bool' for true/false, otherwise the number type, e.g. 'float32'."""
    if h5py.check_string_dtype(dtype) or dtype.kind in "SU":
        return "text"
    return dtype.name


def shape_text(shape):
    return " x ".join(str(n) for n in shape) if shape else "single value"


def value_text(dataset, width=60):
    """The value of a single-value field, shortened to one line. Arrays show nothing."""
    if dataset.shape != ():
        return ""
    value = dataset[()]
    text = repr(value.decode("utf-8")) if isinstance(value, bytes) else str(value)
    return text if len(text) <= width else text[:width - 3] + "..."


def attribute_text(value):
    text = " ".join(str(value).split())
    return text if len(text) <= 60 else text[:57] + "..."


def list_fields(path, attributes=False):
    """Print one line per field: path, type, size, unit and value."""
    rows = []

    def add_attributes(name, item):
        if attributes:
            for key, value in item.attrs.items():
                kind = "text" if isinstance(value, str) else type_name(getattr(value, "dtype", h5py.string_dtype()))
                shape = getattr(value, "shape", ())
                rows.append((f"{name}@{key}", kind, shape_text(shape), "", attribute_text(value)))

    def visit(name, item):
        name = "/" + name
        if isinstance(item, h5py.Dataset):
            rows.append((name, type_name(item.dtype), shape_text(item.shape), str(item.attrs.get("units", "")),
                         value_text(item)))
        add_attributes(name, item)

    with h5py.File(path) as h:
        add_attributes("/", h)
        h.visititems(visit)
        fields = sum("@" not in row[0] for row in rows)

    header = ("Field", "Type", "Size", "Unit", "Value")
    widths = [max(len(row[i]) for row in rows + [header]) for i in range(4)]
    for row in [header, tuple("-" * w for w in widths) + ("-----",)] + rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)) + "  " + row[4])
    print(f"\n{fields} fields in {path}")


def is_measured(field):
    """Measured data are the fields of an NXdata group: images, spectra, interferograms and their axes."""
    return field.parent.attrs.get("NX_class") == "NXdata" and field.name.split("/")[-1] not in DESCRIPTIVE


def data_groups(entry):
    return [g for g in entry.values() if isinstance(g, h5py.Group) and g.attrs.get("NX_class") == "NXdata"]


def summary_value(field):
    """The complete value with its unit, in one line."""
    if field.size == 0:
        return ""
    value = field.asstr()[()] if type_name(field.dtype) == "text" else field[()]
    if field.dtype.kind == "f":
        value = ", ".join(f"{v:.10g}" for v in np.ravel(value))
    elif isinstance(value, np.ndarray):
        value = ", ".join(str(v) for v in value.ravel())
    unit = field.attrs.get("units", "")
    return f"{value} {UNIT_TEXT.get(unit, unit)}".strip()


def label(name):
    name = name.replace("_", " ")
    return name[:1].upper() + name[1:]


def table(rows):
    cells = (f"<tr><td>{html.escape(name)}</td><td>" + (html.escape(value) or '<span class="empty">empty</span>') + "</td></tr>"
             for name, value in rows)
    return "<table>" + "".join(cells) + "</table>"


def parameters(entry):
    """All fields that are not measured data: {section: [(field, value)]}. General comes first."""
    sections = {"General": []}

    def visit(name, item):
        if isinstance(item, h5py.Dataset) and not is_measured(item):
            group, _, field = name.rpartition("/")
            section = SECTIONS.get(group) or label(group.split("/")[-1])
            value = text(item.parent, field) if field == "header_text" else summary_value(item)
            sections.setdefault(section, []).append((label(field), value))

    entry.visititems(visit)
    return sections


def report_entry(entry, wavenumbers):
    """The part of the report about one entry: parameters, then a plot of every data group."""
    name = entry.name[1:]
    out = [f'<section id="{name}"><h2>{html.escape(text(entry, "title") or label(name))}</h2><div class="muted">{name}</div>']
    cards, folded = [], []
    for section, rows in parameters(entry).items():
        headers = [value for field, value in rows if field == "Header text" and value]
        rows = [(field, value) for field, value in rows if field != "Header text" or not value]
        if section in ("Neaspec parameters", "Source files") and len(rows) > 1:
            title = "All parameters from the neaspec header" if section == "Neaspec parameters" else section
            folded.append(f"<details><summary>{title} ({len(rows)})</summary>{table(rows)}</details>")
        else:
            cards.append(f'<div class="card"><h3>{html.escape(section)}</h3>{table(rows)}</div>')
        folded += [f"<details><summary>Original header text: {html.escape(section.lower())}</summary><pre>{html.escape(h)}</pre></details>"
                   for h in headers]
    out += ['<div class="cards">', *cards, "</div>", *folded]
    for group in data_groups(entry):
        title = {"data": "Overview picture", "data_afm": "AFM data", "data_snom": "SNOM data"}.get(group.name.split("/")[-1])
        title = title or label(group.name.split("/")[-1])
        if not group.attrs.get("available", True):
            out.append(f'<figure><figcaption><strong>{title}</strong> <span class="empty">empty</span></figcaption></figure>')
            continue
        names = [k for k in group if is_measured(group[k])]
        sizes = " and ".join(sorted({shape_text(group[k].shape) for k in names}))
        picture = base64.b64encode(plot_group(group, wavenumbers)).decode()
        out.append(f'<figure><figcaption><strong>{title}</strong><br><span class="muted">{len(names)} field{"s" * (len(names) != 1)}, {sizes}: '
                   f'{", ".join(names)}</span></figcaption>'
                   f'<img alt="{title}: {", ".join(names)}" src="data:image/png;base64,{picture}"></figure>')
    return "\n".join(out) + "</section>"


def write_report(path, output, wavenumbers=None):
    """Write the report of a converted file as one HTML file."""
    with h5py.File(path) as h:
        # The overview comes first, then scans, points and line scans. An empty overview comes last.
        order = {"overview": 0, "scan": 1}
        entries = sorted(h.values(), key=lambda e: (not any(g.attrs.get("available", True) for g in data_groups(e)),
                                                    order.get(e.name[1:].split("_")[0], 2)))
        links = "".join(f'<a href="#{e.name[1:]}">{html.escape(text(e, "title") or label(e.name[1:]))}</a>' for e in entries)
        body = "\n".join(report_entry(e, wavenumbers) for e in entries)
        # file_time is local time with its offset from UTC, e.g. 2026-12-24T11:33:53+01:00
        written = datetime.fromisoformat(str(h.attrs["file_time"]))
        offset = written.strftime("%z")
        when = written.strftime("%Y-%m-%d %H:%M") + (f" (UTC{offset[:3]}:{offset[3:5]})" if offset else "")
        about = f"NeXus file, format version {h.attrs['format_version']}, written {when}"
    title = html.escape(path.stem)
    output.write_text(f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
                      f'<meta name="viewport" content="width=device-width, initial-scale=1"><style>{STYLE}</style></head><body><main>'
                      f'<h1>{title}</h1><div class="muted">{about}</div><nav>{links}</nav>\n{body}\n'
                      '<p class="muted">The grey scales leave out the lowest and highest 1 % of the values, so that a few extreme '
                      'values do not hide the rest. a.u.: the neaspec files state no unit.</p></main></body></html>\n', encoding="utf-8")


def channel_grid(names):
    """Place the channels in rows and columns: one row per order, with amplitude, phase, and both backward."""
    cells = {}
    for name in names:
        base = name.removesuffix("_backward")
        backward = 2 * (base != name)
        if re.fullmatch(r"[A-Z]\d[AP]", base):
            row, column = base[:2], base.endswith("P") + backward
        elif base in ("Z", "Z_C"):
            row, column = "", (base == "Z_C") + backward  # topography, first row
        else:
            row, column = base, backward
        cells[row, column] = name
    rows, columns = sorted({r for r, _ in cells}), sorted({c for _, c in cells})
    return [[cells.get((r, c)) for c in columns] for r in rows]


def image(fig, ax, values, extent, unit, aspect):
    # A few extreme values would hide the rest, so the grey scale leaves out the lowest and highest 1 %.
    lo, hi = np.nanpercentile(values, (1, 99)) if np.isfinite(values).any() else (0, 1)
    shown = ax.imshow(values, origin="lower", extent=extent, cmap="gray", vmin=lo, vmax=hi, aspect=aspect)
    bar = fig.colorbar(shown, ax=ax, shrink=0.85)
    bar.set_label(unit or "a.u.", fontsize=8)
    bar.ax.tick_params(labelsize=8, colors=MUTED)


def png(fig):
    """The figure as a PNG with 256 colours, which keeps the report small."""
    drawn, small = io.BytesIO(), io.BytesIO()
    fig.savefig(drawn, format="png", dpi=110, facecolor="white")
    plt.close(fig)
    Image.open(drawn).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(small, format="png")
    return small.getvalue()


def plot_group(group, wavenumbers=None):
    """One PNG with every channel of a data group. wavenumbers: (lowest, highest) to show in spectra."""
    if "image" in group:
        fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
        plot_overview({group.parent.name[1:]: group.parent}, ax)
        ax.set_title("")
        return png(fig)
    entry, kind = group.parent, group.name.split("/")[-1]
    is_maps = kind in ("data_afm", "data_snom")
    # The maps of a scan or hyperspectral scan are images; those of a line scan have one value per position.
    is_image = is_maps and all(group[k].ndim == 2 for k in group if is_measured(group[k]))
    is_line_map = is_maps and not is_image
    # Line scans and hyperspectral scans have several positions. They are drawn below each other.
    is_line = not is_maps and "point" != text(entry, "measurement_type")
    axes_only = {"wavenumber", "run"} if is_line else {"wavenumber", "run", "mirror_position"}
    grid = channel_grid([k for k in group if is_measured(group[k]) and k not in axes_only and group[k].ndim > 0])
    rows, columns = len(grid), len(grid[0])
    if "wavenumber" in group:
        k = group["wavenumber"][()]
        lo, hi = wavenumbers or (k.min(), k.max())
        use = (k >= lo) & (k <= hi)
        if not use.any():
            raise SystemExit(f"--range: the spectra go from {k.min():g} to {k.max():g} 1/cm")
        k = k[use]
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, (3.6 if is_image else 2.7) * rows + 0.6), squeeze=False, layout="constrained")
    for ax, name in zip(axes.ravel(), (n for row in grid for n in row)):
        if name is None:
            ax.axis("off")
            continue
        field, values = group[name], group[name][()]
        unit, factor = field.attrs.get("units", ""), 1
        if unit == "m":
            unit, factor = ("µm", 1e6) if name in ("mirror_position", "M") else ("nm", 1e9)
        values = values * factor
        ax.set_title(name.replace("_backward", " backward").replace("_", " "), fontsize=10, color=INK, loc="left")
        ax.tick_params(labelsize=8, colors=MUTED)
        if is_line_map:  # along the line, at the middle of each position
            place, place_label = positions(entry)
            ax.plot(place, values, "o-", color=LINE, ms=3, lw=1)
            ax.set_xlabel(place_label, fontsize=8)
            ax.set_ylabel(unit or "a.u.", fontsize=8)
            ax.grid(color="#e4e3df", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
        elif is_image:
            extent, axis, _ = scan_frame(entry)
            image(fig, ax, values, extent, unit, "equal")
            ax.set_xlabel(axis.format("x"), fontsize=8)
            ax.set_ylabel(axis.format("y"), fontsize=8)
        elif is_line:
            place, place_label = positions(entry)
            height = entry["instrument/line/length"][()] if "instrument/line" in entry else len(place)
            if kind == "interferogram":  # every run is one row; the runs of a position follow each other
                values = values.reshape(-1, values.shape[-1])
                span, axis = (0, values.shape[1]), "Mirror step"
            else:
                values = values.reshape(-1, len(use))[:, use]
                span, axis = (k[0], k[-1]), "Wavenumber (1/cm)"
            image(fig, ax, values, (*span, 0, height), unit, "auto")
            ax.set_xlabel(axis, fontsize=8)
            ax.set_ylabel(place_label, fontsize=8)
        else:
            if kind == "interferogram":
                ax.plot(group["mirror_position"][()].T * 1e6, values.T, color=LINE, lw=0.5, alpha=0.4)
                ax.set_xlabel("Mirror position (µm)", fontsize=8)
            else:
                ax.plot(k, values[use], color=LINE, lw=1)
                ax.set_xlabel("Wavenumber (1/cm)", fontsize=8)
            ax.set_ylabel(unit or "a.u.", fontsize=8)
            ax.grid(color="#e4e3df", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
    return png(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="neaspec session or measurement folder, or a file")
    ap.add_argument("-o", "--output", type=Path, help="file to write (default: converted/<name of the source>.nxs)")
    ap.add_argument("--fields", action="store_true", help="also list every field with its type and size")
    ap.add_argument("--attributes", action="store_true", help="the same, with the attributes")
    ap.add_argument("--no-open", action="store_true", help="do not open the report in the browser")
    ap.add_argument("--range", nargs=2, type=float, metavar=("MIN", "MAX"), help="wavenumbers (1/cm) to show in the plots of spectra")
    a = ap.parse_args()
    if not a.source.exists():
        ap.error(f"not found: {a.source}. Give a neaspec folder or file.")
    name = a.source.stem if a.source.is_file() else a.source.resolve().name
    output = a.output or HERE / "converted" / (name + ".nxs")
    convert(a.source, output)
    if a.fields or a.attributes:
        list_fields(output, a.attributes)
    report = output.with_name(output.stem + " report.html")
    print("making the report ...", flush=True)
    write_report(output, report, a.range)
    print(f"NeXus file: {output}\nReport:     {report}")
    if not a.no_open:
        webbrowser.open(report.resolve().as_uri())


if __name__ == "__main__":
    main()
