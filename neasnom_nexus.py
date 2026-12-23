"""Write neaspec neaSNOM / nano-FTIR measurements into one NeXus (HDF5) file.

One file holds one session:

    /overview_001   camera picture(s)                    NXentry
    /scan_001       AFM + s-SNOM images                  NXentry, definition NXsnom
    /nanoftir_001   one point: interferograms + spectra  NXentry, definition NXnanoftir
    /linescan_001   the same along a line                NXentry, definition NXnanoftir
    /hyperspectral_001   the same on a grid of positions NXentry, definition NXnanoftir

Usage
-----
    from neasnom_nexus import NeaSnomFile

    with NeaSnomFile("session.nxs", timezone="Europe/Vienna") as f:
        f.add_overview("camera.png", pixel_size_um=0.8)
        scan = f.add_scan("scan.txt", "scan_folder_with_gsf/")      # or a .gwy file
        f.add_point("p1 Interferograms.txt", "p1 Spectra.txt", "p1 NORM Spectra.txt",
                    scan=scan)
        f.add_linescan("l1 Interferograms.txt", normalized="l1 NORM Spectra.txt", scan=scan)

    python neasnom_nexus.py SESSION_FOLDER -o session.nxs --timezone Europe/Vienna
    python neasnom_nexus.py --demo example.nxs     # simulated example file

A session folder is the raw neaspec download: overview .png file(s), scan folders
(.txt header + .gsf channels) and "NF S" point, "NF LS" line scan or "NF HSI"
hyperspectral folders (Interferograms.txt, Spectra.txt and, if normalized,
NORM ... Spectra.txt; line scan and hyperspectral folders can also have .gsf maps).
Rotations are taken from the .gsf files when there are any: the .txt header rounds them to whole degrees.
The folder of a single measurement works too, and so do single
Interferograms.txt, Spectra.txt, scan .txt, .gsf image or overview .png files. Only what
you give is stored; nothing is calculated, not even positions of pixels:

    python neasnom_nexus.py "... s3-bright Spectra.txt" -o s3-bright.nxs

Needs: h5py, numpy, Pillow; gwyfile only for .gwy input.
"""
import argparse
import hashlib
import re
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import h5py
import numpy as np

FORMAT_VERSION = "0.18"
UNITS = {"µm": "um", "μm": "um", "°": "deg", "%": "percent", "px": "", "cm⁻¹": "1/cm", "cm^-1": "1/cm", "cm-1": "1/cm"}

TEXT_LABELS = {"Scan", "Project", "Description", "Date", "Reference", "Laser Source", "Detector", "Demodulation Mode", "Version"}

# ---------------------------------------------------------------- readers ---
def read_header(path):
    """Return (parameters, verbatim header text, rows after the header).

    parameters: {label: (value, unit)}; value is a float, a list or a string.
    """
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    n = 0
    while n < len(lines) and (not lines[n].strip() or lines[n].startswith("#")):
        n += 1
    return _parse_header(lines[:n]), "\n".join(lines[:n]), lines[n:]


def _parse_header(lines):
    params = {}
    for line in lines:
        cells = [c.strip() for c in line.lstrip("# ").split("\t")]
        if len(cells) < 2:
            continue
        label, unit = cells[0].rstrip(":"), cells[1].strip("[]")
        raw = [c for c in cells[2:] if c]
        if label in TEXT_LABELS:  # a description such as "20250430" is a name, not a number
            params[label] = (" ".join(raw), "")
            continue
        try:
            vals = [float(c.replace(",", "")) for c in raw]
            value = vals[0] if len(vals) == 1 else (vals or "")
        except ValueError:
            value = " ".join(raw)
        params[label] = (value, UNITS.get(unit, unit))
    return params


def read_table(path):
    """Read an '... Interferograms.txt' or '... Spectra.txt' export."""
    params, header, rows = read_header(path)
    if not rows:
        raise ValueError(f"{path}: no data table found")
    names = [c.strip() for c in rows[0].split("\t") if c.strip()]
    data = np.loadtxt(rows[1:], delimiter="\t", usecols=range(len(names)), ndmin=2)
    return params, header, {n: compact(c) for n, c in zip(names, data.T)}


def read_top(path):
    """Return (parameters, column names) without reading the table. No column names: not a table."""
    lines = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            lines.append(line)
            if line.strip() and not line.startswith("#"):
                break
    params = _parse_header([line.rstrip("\r\n") for line in lines if line.startswith("#")])
    last = lines[-1] if lines and not lines[-1].startswith("#") else ""
    return params, [c.strip() for c in last.split("\t") if c.strip()]


def table_kind(path):
    """'interferograms', 'spectra' or 'normalized', from the contents of a .txt file; None if it is something else."""
    try:
        params, names = read_top(path)
    except UnicodeDecodeError:
        return None
    if "Date" not in params:
        return None
    if {"Run", "Depth", "M"} <= set(names):
        return "interferograms"
    if {"Omega", "Wavenumber"} <= set(names):
        name = Path(path).name
        if re.search(r"(?<![A-Za-z])NF(?![A-Za-z])", name):  # an original neaspec file name
            return "normalized" if re.search(r"(?<![A-Za-z])NORM(?![A-Za-z])", name) else "spectra"
        return "normalized" if "Reference" in params else "spectra"
    return None


def group_tables(paths):
    """Sort table files into measurements: [{kind: path}], in the order they were measured."""
    found = {}
    for path in paths:
        kind = table_kind(path)
        if kind is None:
            continue
        p, _ = read_top(path)
        m = found.setdefault((p["Date"][0], str(p.get("Description", ("",))[0])), {})
        if kind in m:
            raise ValueError(f"two files with {kind} of the same measurement:\n  {m[kind]}\n  {path}")
        m[kind] = path
    return list(found.values())


def compact(column):
    """Store as 32-bit floats if that gives back exactly the decimal numbers in the text file.

    neaspec writes most channels in single precision, so this halves the size without any loss.
    """
    single = column.astype("f4")
    return single if np.array_equal(single.astype("U").astype(float), column) else column


CHANNEL = re.compile(r"(?:^|\s)((?:R-)?(?:O\d[AP]|M\d[AP]|M|Z|EA|EP|D\d?)(?: raw| CH| C| H)?)$")


def read_gsf_header(path):
    """Header of a Gwyddion Simple Field file -> ({label: text}, verbatim text, offset of the data)."""
    raw = Path(path).read_bytes()
    end = raw.find(b"\0")
    if not raw.startswith(b"Gwyddion Simple Field") or end < 0:
        raise ValueError(f"{path}: not a Gwyddion Simple Field (.gsf) file")
    text = raw[:end].decode("utf-8", "replace")
    meta = dict(l.split("=", 1) for l in text.splitlines() if "=" in l)
    return {k.strip(): v.strip() for k, v in meta.items()}, text, end + 4 - end % 4


def read_gsf(path):
    """Read a Gwyddion Simple Field file -> (2D array, z unit)."""
    meta, _, start = read_gsf_header(path)
    nx, ny = int(meta["XRes"]), int(meta["YRes"])
    raw = Path(path).read_bytes()
    if len(raw) - start != 4 * nx * ny:
        raise ValueError(f"{path}: {nx} x {ny} pixels need {4 * nx * ny} bytes of data, the file has {len(raw) - start}")
    return np.frombuffer(raw, "<f4", nx * ny, start).reshape(ny, nx), meta.get("ZUnits", "")


def split_gsf_name(path):
    """'2025-02-01 204401 WL sample-name O1A raw.gsf' -> ('2025-02-01 204401 WL sample-name', 'O1A raw')."""
    stem = Path(path).stem
    m = CHANNEL.search(stem)
    if not m:
        raise ValueError(f"{path}: no neaspec channel name (such as 'O3A raw') at the end of the file name")
    return stem[: m.start()], m.group(1)


def gsf_parameters(path, date_format):
    """What a .gsf file says about its scan, with the labels of the scan's .txt header.

    Size, pixels and angle (Neaspec_Angle, not rounded as in the .txt) come from the header;
    date and description only from the file name.
    The header gives a corner (XOffset, YOffset) but not the centre; it is kept in neaspec_parameters.
    """
    meta = read_gsf_header(path)[0]
    p = {"Pixel Area (X, Y, Z)": ([float(meta["XRes"]), float(meta["YRes"]), 1.0], "px")}
    if meta.get("XYUnits") == "m" and "XReal" in meta and "YReal" in meta:
        p["Scan Area (X, Y, Z)"] = ([float(meta["XReal"]), float(meta["YReal"])], "m")
    if "Neaspec_Angle" in meta:
        p["Rotation"] = (float(meta["Neaspec_Angle"]), "deg")
    base = split_gsf_name(path)[0]
    p["Description"] = (base, "")
    m = re.match(r"(\d{4}-\d\d-\d\d \d{6}) (?:[A-Z]{2} )?(.+)", base)
    if m:
        p["Date"] = (datetime.strptime(m[1], "%Y-%m-%d %H%M%S").strftime(date_format), "")
        p["Description"] = (m[2], "")
    return p


def gsf_angle(paths):
    """The rotation in the .gsf headers (Neaspec_Angle), or None. It is more exact than the one in the
    .txt header, which neaspec rounds to whole degrees (a line scan at 8.3768° has "+8" in its .txt)."""
    for path in paths or ():
        meta = read_gsf_header(path)[0]
        if "Neaspec_Angle" in meta:
            return float(meta["Neaspec_Angle"])
    return None


def with_gsf_angle(p, paths):
    """Header parameters p with the rotation of the .gsf files, if they give one. p itself is not changed."""
    angle = gsf_angle(paths)
    return p if angle is None else dict(p, Rotation=(angle, "deg"), rotation_from_gsf=(True, ""))


def rotation_field(parent, name, p, comment):
    """Write the rotation, saying where it comes from."""
    value = p.get("Rotation", (None,))[0]
    if "rotation_from_gsf" in p:
        return field(parent, name, value, "deg", neaspec_name="Neaspec_Angle",
                     comment=f"{comment}; from the .gsf files, the .txt header rounds it to whole degrees")
    return field(parent, name, value, "deg", neaspec_name="Rotation", comment=comment)


def read_images(source):
    """Return {neaspec channel name: (2D array, unit)} from a .gwy file or a .gsf folder."""
    source = Path(source)
    if source.is_dir():
        out = {}
        for p in sorted(source.glob("*.gsf")):
            if not CHANNEL.search(p.stem):
                print(f"skipped (unknown channel name): {p.name}")
                continue
            out[split_gsf_name(p)[1]] = read_gsf(p)
        return out
    import gwyfile

    fields = gwyfile.util.get_datafields(gwyfile.load(str(source)))
    return {k: (np.asarray(v.data), v.si_unit_z.unitstr if v.si_unit_z else "") for k, v in fields.items()}


def parse_reference(text):
    """'02/01/2025 21:43:07 Si ref' -> ('02/01/2025 21:43:07', 'Si ref')."""
    m = re.match(r"(\d+/\d+/\d+ \d+:\d+:\d+)\s*(.*)", text)
    return m.groups() if m else ("", text)


def in_scan_area(position, scan):
    """Is a position inside a scan, going by the scan's header parameters (with the rotation as stored)?
    True, False, or None if the header has no centre or size.

    The scan area is turned by the rotation around its centre. The rotation is signed: a positive angle turns
    counterclockwise (x to the right, y up). A point of the scan at (x, y) from its centre is therefore on the
    scanner at centre + R(angle)·(x, y); a position is brought into the scan by R(-angle)·(position - centre).
    """
    keys = ("Scanner Center Position (X, Y)", "Scan Area (X, Y, Z)")
    if not all(k in scan for k in keys):
        return None
    (cx, cy), size = scan[keys[0]][0][:2], scan[keys[1]][0]
    dx, dy = position[0] - cx, position[1] - cy
    a = np.radians(scan.get("Rotation", (0.0,))[0] or 0.0)
    x, y = dx * np.cos(a) + dy * np.sin(a), dy * np.cos(a) - dx * np.sin(a)
    # 1e-6 um: rounding, so that a position on the edge counts as inside
    return bool(abs(x) <= size[0] / 2 + 1e-6 and abs(y) <= size[1] / 2 + 1e-6)


def _number(text):
    try:
        return float(text)
    except ValueError:
        return text


def describe_channel(name):
    """'R-O3A raw' -> ('O3A_backward', attributes)."""
    m = re.fullmatch(r"(R-)?([OM])(\d)([AP])( raw)?", name)
    if m:
        back, kind, order, quantity, _ = m.groups()
        attrs = {
            "signal_type": "optical" if kind == "O" else "mechanical",
            "demodulation_order": int(order),
            "quantity": "amplitude" if quantity == "A" else "phase",
        }
        field = f"{kind}{order}{quantity}"
    else:
        back = name.startswith("R-")
        field = re.sub(r"\W+", "_", re.sub(r"^R-| raw$", "", name))
        attrs = {"signal_type": "topography" if field.startswith("Z") else "other"}
        if name.endswith(" C"):
            attrs["corrected"] = True
    attrs["direction"] = "backward" if back else "forward"
    attrs["neaspec_channel"] = name
    return field + ("_backward" if back else ""), attrs


# ----------------------------------------------------------------- writer ---
def group(parent, name, nxclass, **attrs):
    g = parent.create_group(name)
    g.attrs["NX_class"] = nxclass
    g.attrs.update(attrs)
    return g


def field(parent, name, value, units=None, **attrs):
    if value is None or (isinstance(value, str) and value == ""):
        return None
    big = isinstance(value, np.ndarray) and value.size > 256
    d = parent.create_dataset(name, data=value, **(dict(compression="gzip", shuffle=True) if big else {}))
    if units is not None:
        d.attrs["units"] = units
    d.attrs.update(attrs)
    return d


def signal(parent, name, value, unit, attrs):
    """Channel data. The exports give no unit for most channels; say so instead of guessing."""
    if not unit and attrs.get("quantity") == "phase":
        unit = "rad"
    if not unit:
        attrs = dict(attrs, units_note="unit not stated in the neaspec export")
    return field(parent, name, value, unit, **attrs)


class NeaSnomFile:
    def __init__(self, path, user=None, timezone=None, date_format="%m/%d/%Y %H:%M:%S"):
        """date_format: the example exports checked use month/day/year. Change it if yours differ."""
        self.h5 = h5py.File(path, "w")
        self.h5.attrs.update({
            "NX_class": "NXroot",
            "file_name": Path(path).name,
            "file_time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "creator": "neasnom_nexus.py",
            "format_name": "neasnom-nexus",
            "format_version": FORMAT_VERSION,
        })
        self.user = user
        self.tz = ZoneInfo(timezone) if timezone else None
        self.date_format = date_format

    def __enter__(self):
        return self

    def __exit__(self, error, *_):
        if error is None:
            if not any(k.startswith("overview_") for k in self.h5):
                self.add_overview()  # empty, so that every file has this entry
            if "default" not in self.h5.attrs:
                self.h5.attrs["default"] = next(iter(self.h5))  # nanoftir_ and linescan_ come before overview_
        self.h5.close()

    # -- shared pieces
    def _time(self, text):
        t = datetime.strptime(text, self.date_format)
        return (t.replace(tzinfo=self.tz) if self.tz else t).isoformat()

    def _source_files(self, e, **files):
        """Record where the data came from: file names and SHA-256 checksums."""
        g = group(e, "source_files", "NXcollection")
        for name, path in files.items():
            if path is not None:
                path = Path(path)
                field(g, name, path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def _entry(self, prefix, title):
        n = 1 + sum(k.startswith(prefix + "_") for k in self.h5)
        e = group(self.h5, f"{prefix}_{n:03d}", "NXentry")
        field(e, "title", title)
        if self.user:
            field(group(e, "user", "NXuser"), "name", self.user)
        return e

    def _common(self, e, p, header):
        """Parameters that scans and point spectra share."""
        def put(parent, name, label):
            if label in p:
                value, unit = p[label]
                field(parent, name, value, unit or None, neaspec_name=label)

        if p.get("Date", ("",))[0]:
            field(e, "start_time", self._time(p["Date"][0]))
        put(e, "experiment_description", "Description")
        put(e, "project", "Project")

        ins = group(e, "instrument", "NXinstrument")
        sw = group(ins, "software", "NXfabrication")
        put(sw, "version", "Version")

        src = group(ins, "source", "NXsource")
        put(src, "name", "Laser Source")
        put(src, "target_wavelength", "Target Wavelength")
        det = group(ins, "detector", "NXdetector")
        put(det, "description", "Detector")
        if "Integration time" in p:
            field(det, "count_time", p["Integration time"][0], p["Integration time"][1])

        can = group(ins, "cantilever", "NXspm_cantilever")
        osc = group(can, "cantilever_oscillator", "NXspm_cantilever_oscillator")
        put(osc, "reference_frequency", "Tip Frequency")
        put(osc, "reference_amplitude", "Tapping Amplitude")
        put(osc, "drive_amplitude", "Tip Amplitude")
        put(osc, "quality_factor", "Q-Factor")
        put(can, "m1a_scaling", "M1A Scaling")
        put(can, "m1a_cantilever_factor", "M1A Cantilever Factor")
        put(can, "tip_potential", "Tip Potential")
        fb = group(ins, "feedback", "NXpid_controller")
        put(fb, "setpoint", "Setpoint")
        pid = next((v for k, (v, _) in p.items() if k.startswith("Regulator") and isinstance(v, list)), [])
        for name, v in zip(("K_p_value", "K_i_value", "K_d_value"), pid):
            field(fb, name, v)

        lock = group(ins, "lockin_amplifier", "NXlockin")
        put(lock, "demodulation_mode", "Demodulation Mode")
        put(lock, "modulation_frequency", "Modulation Frequency")
        put(lock, "modulation_amplitude", "Modulation Amplitude")
        put(lock, "modulation_bias", "Modulation Offset")

        if "Interferometer Center/Distance" in p:
            itf = group(ins, "interferometer", "NXcomponent")
            center, distance = p["Interferometer Center/Distance"][0]
            field(itf, "mirror_center", center, "um")
            field(itf, "mirror_travel", distance, "um")

        # Nothing is lost: every header line, parsed and verbatim.
        ven = group(e, "neaspec_parameters", "NXcollection")
        for label, (value, unit) in p.items():
            field(ven, re.sub(r"\W+", "_", label).strip("_"), value, unit or None, neaspec_name=label)
        field(ven, "header_text", header)
        return ins

    def _scan_region(self, ins, p):
        """Centre, size, rotation and pixels of a scan or a hyperspectral scan, as given."""
        center = p.get("Scanner Center Position (X, Y)", (None,))[0]
        size, unit_size = p.get("Scan Area (X, Y, Z)", (None, None))
        pixels = [int(v) for v in p["Pixel Area (X, Y, Z)"][0]]
        env = group(ins, "scan_environment", "NXenvironment")
        ctl = group(env, "scan_control", "NXspm_scan_control")
        reg = group(ctl, "scan_region", "NXspm_scan_region")
        mesh = group(ctl, "mesh_scan", "NXspm_scan_pattern")
        rotation_field(reg, "rotation", p, "rotation of the scan around its centre, counterclockwise positive")
        for i, ax in enumerate("xy"):
            field(mesh, f"scan_points_{ax}", pixels[i])
            if size:
                field(reg, f"scan_range_{ax}", size[i], unit_size)
            if center:
                field(reg, f"scan_offset_value_{ax}", center[i], "um", comment="centre of the image, scanner coordinates")

    def _images(self, e, channels, p, line=False):
        """Write images into the groups data_afm and data_snom. Returns their names. channels: {name: (array, unit)}

        line: the maps of a line scan, whose single row is stored as [position], like its other data.
        """
        pixels = [int(v) for v in p["Pixel Area (X, Y, Z)"][0]]
        groups = {}
        for name, (arr, unit) in channels.items():
            if arr.shape != (pixels[1], pixels[0]):
                raise ValueError(f"channel {name!r} is {arr.shape}, header says {(pixels[1], pixels[0])}")
            if line:
                arr = arr[0]
            fname, attrs = describe_channel(name)
            where = "data_snom" if attrs["signal_type"] == "optical" else "data_afm"
            groups.setdefault(where, []).append((fname, arr, unit, attrs))
        for where, items in groups.items():
            names = [i[0] for i in items]
            first = next((c for c in ("Z", "Z_C", "O3A", "O2A", "M1A") if c in names), names[0])
            same = [i[0] for i in items if i[0] != first and i[3].get("quantity") == "amplitude"] if where == "data_snom" else []
            d = group(e, where, "NXdata", signal=first, axes=["."] * (1 if line else 2))
            if same:
                d.attrs["auxiliary_signals"] = same
            for fname, arr, unit, attrs in items:
                signal(d, fname, arr, unit, attrs if line else dict(attrs, interpretation="image"))
        return list(groups)

    # -- public
    def add_overview(self, image=None, pixel_size_um=None, title="Overview image", center_um=None):
        """image: file path or array [y, x] / [y, x, rgb]. center_um: scanner (x, y) at the image centre.

        The .png exports hold no pixel size, only a ruler drawn into the picture; read it off there.
        The entry always has the same fields. What is not given is empty: text "", and arrays of length 0.
        Without an image, the attribute "available" of its data group is False.
        """
        available = image is not None
        path = None if isinstance(image, np.ndarray) else image
        if not available:
            image, title = np.empty((0, 0, 3), "u1"), ""
        elif not isinstance(image, np.ndarray):
            from PIL import Image

            im = Image.open(image)
            image = np.asarray(im if im.mode == "L" else im.convert("RGB"))
        e = self._entry("overview", title)
        self._source_files(e, image=path)
        rgb = image.ndim == 3
        d = group(e, "data", "NXdata", available=available, signal="image", axes=["."] * image.ndim)
        field(d, "image", image, interpretation="rgb-image" if rgb else "image", long_name=title)
        unknown = np.empty(0)
        field(d, "pixel_size", unknown if pixel_size_um is None else pixel_size_um, "um", comment="entered by the user")
        field(d, "scanner_center", unknown if center_um is None else np.asarray(center_um, float), "um", comment="entered by the user")
        for g, name in ((e, "title"), (e["source_files"], "image")):
            if name not in g:
                g.create_dataset(name, data="")
        e.attrs["default"] = "data"
        return e.name

    def add_scan(self, info_file=None, images=None, overview=None):
        """info_file: the scan's .txt header.

        images: folder of .gsf files, a .gwy file, a list of .gsf files, or a dict {channel: (array, unit)}.
        With a list of .gsf files, info_file may be None. Then only the .gsf header is stored,
        and the date and description are taken from the file name.
        """
        files = {}
        if isinstance(images, (list, tuple)):
            for path in images:
                name = split_gsf_name(path)[1]
                if name in files:
                    raise ValueError(f"channel {name!r} is given twice:\n  {files[name]}\n  {path}")
                files[name] = path
            channels = {name: read_gsf(path) for name, path in files.items()}
        else:
            channels = images if isinstance(images, dict) else read_images(images)
        if not channels:
            raise ValueError(f"no image channels found in {images}")
        if info_file is not None:
            p, header, _ = read_header(info_file)
        elif files:
            p, header = self._gsf_scan(list(files.values()))
        else:
            raise ValueError("a scan without its .txt file needs a list of .gsf files")

        e = self._entry("scan", p.get("Description", ("scan",))[0] or "s-SNOM scan")
        field(e, "definition", "NXsnom", version=FORMAT_VERSION)
        field(e, "experiment_technique", "SNOM")
        # The "Scan" line of the .txt, such as "2D (PsHet)"; empty for .gsf images without their .txt.
        e.create_dataset("scan_mode", data=p.get("Scan", ("",))[0]).attrs["neaspec_name"] = "Scan"
        e.create_dataset("related_overview", data=overview or "")
        if info_file is not None:
            ins = self._common(e, p, header)
        else:
            meta = {k: (_number(v), "") for k, v in read_gsf_header(next(iter(files.values())))[0].items() if k != "ZUnits"}
            ins = self._common(e, meta, header)
            for g in [g for g in ins.values() if len(g) == 0 or list(g) == ["cantilever_oscillator"]]:
                del ins[g.name]  # nothing is known about these parts
            if "Date" in p:
                field(e, "start_time", self._time(p["Date"][0]), comment="from the file name")
            field(e, "experiment_description", p["Description"][0], comment="from the file name")
        sources = {} if info_file is None else {"header": info_file}
        self._source_files(e, **sources, **{describe_channel(n)[0]: path for n, path in files.items()})

        gsf = list(files.values()) or (sorted(Path(images).glob("*.gsf")) if isinstance(images, (str, Path)) and Path(images).is_dir() else [])
        self._scan_region(ins, with_gsf_angle(p, gsf))
        groups = self._images(e, channels, p)
        e.attrs["default"] = "data_afm" if "data_afm" in groups else "data_snom"
        if "default" not in self.h5.attrs:
            self.h5.attrs["default"] = e.name.strip("/")
        return e.name

    @staticmethod
    def _scans_in(folder, infos):
        """Scans in one folder: [(the scan's .txt or None, .gsf files)]. Every .gsf file belongs to one of them."""
        files = {}
        for path in sorted(folder.glob("*.gsf")):
            if CHANNEL.search(path.stem):
                files.setdefault(split_gsf_name(path)[0], []).append(path)
            else:
                print(f"skipped (unknown channel name): {path.name}")
        named = {info.stem: info for info in infos}
        if len(files) == len(infos) == 1:  # one scan; the names do not have to match
            return [(infos[0], *files.values())]
        return [(named.get(name), paths) for name, paths in files.items()]

    def _gsf_scan(self, paths):
        """Parameters and header text shared by .gsf files of one scan."""
        found = [gsf_parameters(path, self.date_format) for path in paths]
        for path, p in zip(paths, found):
            if p != found[0]:
                raise ValueError(f"not from the same scan:\n  {paths[0]}\n  {path}")
        print(f"note: {Path(paths[0]).name}: no scan .txt given, so laser, tip and detector settings are not stored")
        return found[0], read_gsf_header(paths[0])[1]

    def add_nanoftir(self, interferograms=None, spectra=None, normalized=None, scan=None, maps=None, reference_folder=""):
        """One nano-FTIR point, line scan or hyperspectral scan; the header says which.

        Also called add_point, add_linescan and add_hyperspectral.

        interferograms, spectra, normalized: the "Interferograms.txt", "Spectra.txt" and "NORM ... Spectra.txt"
        exports. At least one of them is needed. The others are stored as empty parts, so every entry has the same
        structure: check entry["spectrum"].attrs["available"].
        scan: name returned by add_scan. The link is stored only if given.
        reference_folder: name of the folder with the reference measurement. Its data is never stored.
        maps: the .gsf images of a line scan or a hyperspectral scan (one value per position), as a list of files.
        A line scan has the position along the line as an additional first axis in all arrays,
        a hyperspectral scan has two: [row, column, ...].
        """
        if scan and scan not in self.h5:
            raise KeyError(f"{scan} is not in this file")
        source = interferograms or spectra or normalized
        if source is None:
            raise ValueError("give at least one of interferograms, spectra and normalized")
        p, header, t = read_table(source)
        nx, ny, depth = (int(v) for v in p["Pixel Area (X, Y, Z)"][0])
        area = ny > 1
        line = nx > 1 and not area
        # Axes in front of the runs or wavenumbers: none for a point, the position on a line, or row and column.
        lead = (ny, nx) if area else (nx,) if line else ()
        lead_columns = ("Row", "Column")[-len(lead):] if lead else ()
        if maps and not lead:
            raise ValueError(f"{source}: only line scans and hyperspectral scans have maps")

        def to_grid(t, *axes):
            """Function that puts a table column into an array with the position axes + axes; missing rows become NaN."""
            index = tuple(t[name].astype(int) for name, _ in axes)
            shape = tuple(size for _, size in axes)
            index, shape = (*(t[c].astype(int) for c in lead_columns), *index), (*lead, *shape)
            if any(i.min() < 0 or i.max() >= size for i, size in zip(index, shape)):
                raise ValueError(f"{source}: the tables do not fit the pixel area {nx} x {ny} x {depth}")
            flat = np.ravel_multi_index(index, shape)
            if len(np.unique(flat)) != len(flat):
                raise ValueError(f"{source}: repeated rows in the tables")
            missing = int(np.prod(shape)) - len(flat)
            if missing:
                print(f"note: {missing} rows are missing for {Path(source).name}; stored as NaN")

            def place(column):
                out = np.full(shape, np.nan, column.dtype)
                out.flat[flat] = column
                return out

            return place

        kind = "hyperspectral scan" if area else "line scan" if line else "point"
        e = self._entry("hyperspectral" if area else "linescan" if line else "nanoftir", str(p.get("Description", ("",))[0]) or f"nano-FTIR {kind}")
        field(e, "definition", "NXnanoftir", version=FORMAT_VERSION)
        field(e, "measurement_type", kind)
        field(e, "related_scan", scan)
        ins = self._common(e, p, header)
        images = {split_gsf_name(path)[1]: path for path in maps or ()}
        self._source_files(e, interferograms=interferograms, spectra=spectra, normalized_spectra=normalized,
                           **{describe_channel(name)[0]: path for name, path in images.items()})
        # Positions as given in the header: the tip position, or the middle of the line or area.
        middle = {"comment": f"middle of the {'area' if area else 'line'}"} if lead else {}
        for i, ax in enumerate("xy"):
            field(group(ins, f"scanner_{ax}", "NXpositioner"), "value", p["Scanner Center Position (X, Y)"][0][i], "um",
                  neaspec_name="Scanner Center Position (X, Y)", **middle)
        if line:
            p = with_gsf_angle(p, maps)
            g = group(ins, "line", "NXcollection")
            field(g, "length", p["Scan Area (X, Y, Z)"][0][0], "um", neaspec_name="Scan Area (X, Y, Z)")
            rotation_field(g, "rotation", p, "rotation around the middle of the line, counterclockwise positive")
            field(g, "number_of_positions", nx, neaspec_name="Pixel Area (X, Y, Z)")
        if area:
            self._scan_region(ins, with_gsf_angle(p, maps))
        if lead:  # the maps: one value per position, [position] for a line, [row, column] for an area
            written = self._images(e, {name: read_gsf(path) for name, path in images.items()}, p, line=line)
            for name in ("data_afm", "data_snom"):
                if name in written:
                    e[name].attrs["available"] = True
                else:
                    group(e, name, "NXdata", available=False)

        optical = [c for c in t if re.fullmatch(r"O\d[AP]", c)]

        def optical_data(name, table, place, axes):
            amps = [c for c in optical if c[2] == "A" and c in table]
            sig = "O3A" if "O3A" in amps else amps[0]
            d = group(e, name, "NXdata", available=True, signal=sig, axes=["."] * len(lead) + axes)
            if len(amps) > 1:
                d.attrs["auxiliary_signals"] = [a for a in amps if a != sig]
            for c in optical:
                if c in table:
                    signal(d, c, place(table[c]), "", describe_channel(c)[1])
            return d

        # A part whose file is not given gets the same datasets, with length 0 where the length is not known.
        # Zeros or NaN would look like measured values. The attribute "available" says which parts hold data.
        def empty_data(name, shape, axes, others):
            d = group(e, name, "NXdata", available=False, signal=signal_name, axes=["."] * len(lead) + axes)
            more = [c for c in optical if c[2] == "A" and c != signal_name]
            if more:
                d.attrs["auxiliary_signals"] = more
            for c in optical:
                signal(d, c, np.empty(lead + shape, "f4"), "", describe_channel(c)[1])
            for other, (value, unit, attrs) in others.items():
                field(d, other, value, unit, **attrs)
            return d

        def fill(process, texts=(), numbers=()):
            """Add what the files do not give: empty text, and number arrays of length 0."""
            for label in texts:
                if label not in process:
                    process.create_dataset(label, data="")
            for label, kind in numbers:
                if label not in process:
                    process.create_dataset(label, data=np.empty(0, kind))

        signal_name = "O3A" if "O3A" in optical else next(c for c in optical if c[2] == "A")
        mirror_attrs = dict(neaspec_channel="M")
        height_attrs = dict(neaspec_channel="Z", long_name="tip height during the run")

        if interferograms:
            runs = int(t["Run"].max()) + 1
            place = to_grid(t, ("Run", runs), ("Depth", depth))
            d = optical_data("interferogram", t, place, ["run", "."])
            field(d, "run", np.arange(runs))
            # The mirror position is measured, so every run has its own axis.
            field(d, "mirror_position", place(t["M"]), "m", **mirror_attrs)
            if "Z" in t:
                field(d, "Z", place(t["Z"]), "m", **height_attrs)
            else:
                field(d, "Z", np.empty(lead + (0, depth), "f4"), "m", **height_attrs)
            e.attrs["default"] = "interferogram"
        else:
            nothing = np.empty(lead + (0, depth), "f4")
            d = empty_data("interferogram", (0, depth), ["run", "."], {
                "run": (np.empty(0, int), None, {}), "mirror_position": (nothing, "m", mirror_attrs), "Z": (nothing, "m", height_attrs)})
        d.attrs["mirror_position_indices"] = list(range(2 + len(lead)))

        def add_spectra(name, path):
            """Write one spectra table. Returns (group, parameters, header text)."""
            ps, sheader, s = (p, header, t) if path == source else read_table(path)
            for key in ("Date", "Scanner Center Position (X, Y)", "Pixel Area (X, Y, Z)"):
                if ps.get(key) != p.get(key):
                    raise ValueError(f"{key} differs between {source} and {path}")
            n = int(s["Omega"].max()) + 1
            place = to_grid(s, ("Omega", n))
            k = place(s["Wavenumber"]).reshape(-1, n)
            axis = k[np.argmin(np.isnan(k).sum(1))]
            if not np.all((k == axis) | np.isnan(k)):
                raise ValueError(f"{path}: the wavenumber axis differs between positions")
            d = optical_data(name, s, place, ["wavenumber"])
            field(d, "wavenumber", axis, "1/cm")
            e.attrs["default"] = name
            return d, ps, sheader

        results = {}
        for name, path in (("spectrum", spectra), ("normalized_spectrum", normalized)):
            if path:
                results[name] = add_spectra(name, path)
            else:
                empty_data(name, (0,), ["wavenumber"], {"wavenumber": (np.empty(0), "1/cm", {})})
        for c in optical:
            if c in e["normalized_spectrum"]:  # a ratio: amplitudes have no unit
                d = e["normalized_spectrum"][c]
                d.attrs["units"] = "" if c.endswith("A") else "rad"
                d.attrs.pop("units_note", None)
                if c.endswith("A") and np.any(d[()] == 0):
                    d.attrs["comment"] = "amplitude 0 (with phase 0) marks wavenumbers without a value in the export"

        pr = group(e, "fourier_transform", "NXprocess", available=bool(results))
        if results:
            _, ps, sheader = next(iter(results.values()))
            if interferograms:
                field(pr, "input", f"{e.name}/interferogram")
            if spectra:
                field(pr, "output", f"{e.name}/spectrum")
                field(pr, "header_text", sheader)
            field(pr, "wavenumber_scaling", ps.get("Wavenumber Scaling", (None,))[0])
            field(pr, "number_of_averages", int(ps["Averaging"][0]) if "Averaging" in ps else None)
        fill(pr, ("input", "output", "header_text"), (("wavenumber_scaling", float), ("number_of_averages", int)))

        pr = group(e, "normalization", "NXprocess", available=bool(normalized))
        if normalized:
            _, pn, nheader = results["normalized_spectrum"]
            field(pr, "output", f"{e.name}/normalized_spectrum")
            when, name = parse_reference(str(pn.get("Reference", ("",))[0]))
            field(pr, "reference_name", name)
            if when:
                field(pr, "reference_start_time", self._time(when))
            field(pr, "header_text", nheader)
            field(pr, "reference_folder", reference_folder)
        fill(pr, ("output", "reference_name", "reference_start_time", "reference_folder", "header_text"))
        fill(e["source_files"], ("interferograms", "spectra", "normalized_spectra"))
        if results:
            e.attrs["default"] = list(results)[-1]
        return e.name

    add_point = add_linescan = add_hyperspectral = add_nanoftir

    def add_session(self, source, overview_pixel_size_um=None):
        """Add everything in one raw neaspec download, in the order it was measured.

        source: a session folder, the folder of one measurement, or one or more files:
        Interferograms.txt, Spectra.txt, the .txt header of a scan, .gsf images or an overview .png.
        Only the given data is stored. A scan's .txt alone stands for the scan with all .gsf images in its folder;
        together with .gsf files of that scan, only these images are stored.
        """
        overview, scans, points = None, [], []
        sources = [Path(p) for p in (source if isinstance(source, (list, tuple)) else [source])]
        for p in sources:
            if not p.exists():
                raise FileNotFoundError(p)
        if all(p.is_file() for p in sources):
            tables, infos, images = [], [], {}
            for p in dict.fromkeys(sources):
                if p.suffix.lower() == ".png":
                    overview = self.add_overview(p, overview_pixel_size_um, title=p.stem)
                elif p.suffix.lower() == ".txt" and table_kind(p):
                    tables.append(p)
                elif p.suffix.lower() == ".txt" and "Pixel Area (X, Y, Z)" in read_top(p)[0] and any(p.parent.glob("*.gsf")):
                    infos.append(p)
                elif p.suffix.lower() == ".gsf":
                    images.setdefault((p.resolve().parent, split_gsf_name(p)[0]), []).append(p)
                else:
                    raise ValueError(f"{p}: not a file that can be converted. For a scan, give its .txt file, .gsf images or its folder.")
            for p in infos:
                folder = p.resolve().parent
                # Images belong to the .txt with the same name, or to the only .txt given from their folder.
                keys = [k for k in images if k == (folder, p.stem)]
                if not keys and sum(q.resolve().parent == folder for q in infos) == 1:
                    keys = [k for k in images if k[0] == folder]
                scans.append((p, sum((images.pop(k) for k in keys), []) or p.parent))
            scans += [(None, paths) for paths in images.values()]
            points = group_tables(tables)
        elif len(sources) == 1:
            folder = sources[0]
            for p in sorted(folder.glob("*.png")):
                overview = self.add_overview(p, overview_pixel_size_um, title=p.stem)
            for d in [folder, *sorted(p for p in folder.iterdir() if p.is_dir())]:
                texts = sorted(d.glob("*.txt"))
                measurements = group_tables(texts)
                found = self._scans_in(d, [t for t in texts if table_kind(t) is None])
                is_scan = bool(found)
                scans += found
                points += measurements
                if not is_scan and not measurements and d != folder and d.name != "Images":
                    print(f"skipped (neither a scan nor a nano-FTIR measurement): {d.name}")
        else:
            raise ValueError("give one folder, or only files")
        if not (overview or scans or points):
            raise ValueError(f"no neaspec data found in {sources[0]}")

        # The .gsf images in the folder of a line scan or hyperspectral scan are its maps, not a scan of their own.
        headers = [read_top(next(iter(m.values())))[0] for m in points]
        maps = [None] * len(points)
        for i, p in enumerate(headers):
            pixels = p["Pixel Area (X, Y, Z)"][0][:2]
            for item in [s for s in scans if s[0] is None and max(pixels) > 1]:
                q = gsf_parameters(item[1][0], self.date_format)
                if q["Pixel Area (X, Y, Z)"][0][:2] == pixels and q.get("Date") == p["Date"]:
                    maps[i] = item[1]
                    scans.remove(item)

        placed = []
        for info, images in scans:
            e = self.h5[self.add_scan(info, images, overview=overview)]
            if info:  # linked by the rotation stored, the one of the .gsf files if they give it
                q = read_header(info)[0]
                rotation = e.get("instrument/scan_environment/scan_control/scan_region/rotation")
                if rotation is not None:
                    q["Rotation"] = (float(rotation[()]), "deg")
                placed.append((e.name, q))
            n = sum(len(e[g]) for g in ("data_afm", "data_snom") if g in e)
            what = e["scan_mode"].asstr()[()] or "scan"
            wave = e.get("instrument/source/target_wavelength")
            at = f", {wave[()]:g} {wave.attrs.get('units', '')}".rstrip() if wave is not None else ""
            print(f"{e.name.strip('/')}: {what}{at}, {n} image{'s' * (n != 1)}: {e['title'].asstr()[()]}")

        def scan_of(p):
            """The scan a spectrum belongs to. The exports do not name it, so it is found from the headers:

            the last scan that started before the spectrum, has the same project and contains its position.
            """
            when = lambda q: datetime.strptime(q["Date"][0], self.date_format)
            title, position = p.get("Description", ("",))[0], p["Scanner Center Position (X, Y)"][0]
            fits, unclear = [], []
            for name, q in placed:
                if when(q) <= when(p) and q.get("Project", ("",))[0] == p.get("Project", ("",))[0]:
                    inside = in_scan_area(position, q)
                    if inside is not False:
                        (fits if inside else unclear).append((when(q), name))
            last = max(fits + unclear, default=None)
            if last is None or last in unclear:
                if placed:
                    why = (f"the header of {last[1]} has no centre or size" if last
                           else "no earlier scan of the same project contains its position")
                    print(f"note: {title}: not linked to a scan, {why}")
                return None
            if len(fits) > 1:
                print(f"note: {title}: lies in {len(fits)} earlier scans, linked to the last one, {last[1]}")
            return last[1]

        # A measurement that others name as their reference is not stored. They keep its name, time and folder.
        def wanted_reference(m):
            if "normalized" not in m:
                return ""
            return parse_reference(str(read_top(m["normalized"])[0].get("Reference", ("",))[0]))[0]

        wanted = {wanted_reference(m) for m in points} - {""}
        folders = {p["Date"][0]: Path(next(iter(m.values()))).resolve().parent.name
                   for m, p in zip(points, headers) if p["Date"][0] in wanted}
        for folder in folders.values():
            print(f"reference, only its name is stored: {folder}")
        for m, p, images in zip(points, headers, maps):
            if p["Date"][0] not in wanted:
                self.add_nanoftir(**m, scan=scan_of(p), maps=images, reference_folder=folders.get(wanted_reference(m), ""))


# ------------------------------------------------------------------- demo ---
def _demo_header(scan, desc, center, area, pixels, extra=(), averaging=1):
    rows = [("Scan", "", scan), ("Project", "", "SIMULATED DATA"), ("Description", "", desc),
            ("Date", "", "12/22/2026 10:00:00"), ("Scanner Center Position (X, Y)", "[µm]", *center),
            ("Rotation", "[°]", 0), ("Scan Area (X, Y, Z)", "[µm]", *area), ("Pixel Area (X, Y, Z)", "[px]", *pixels),
            *extra, ("Averaging", "", averaging), ("Integration time", "[ms]", 10), ("Laser Source", "", "simulated"),
            ("Detector", "", "MIR"), ("Tip Frequency", "[Hz]", "250,000.000"), ("Tip Amplitude", "[mV]", 500),
            ("Tapping Amplitude", "[nm]", 60), ("Setpoint", "[%]", 80), ("Regulator (P, I, D)", "", 4, 8, 1),
            ("Q-Factor", "", 500), ("Version", "", "simulated")]
    return "\n".join(["# www.neaspec.com"] + ["# " + r[0] + ":\t" + "\t".join(map(str, r[1:])) for r in rows]) + "\n"


def _demo_spectra(m, table, factor=2, zero_filling=4):
    """Spectra for the simulated example only. The converter never calculates spectra from real data."""
    runs, n = m.shape
    grid = np.linspace(m.min(1).max(), m.max(1).min(), n) * 100  # m -> cm
    out = []
    for o in range(6):
        z = table[:, :, 1 + 2 * o] * np.exp(1j * table[:, :, 2 + 2 * o])
        y = np.mean([np.interp(grid, x * 100, v.real) + 1j * np.interp(grid, x * 100, v.imag) for v, x in zip(z, m)], axis=0)
        y = y - y.mean()
        peak = int(np.argmax(abs(y)))
        ramp = np.interp(np.arange(n), [0, peak, n - 1], [-1, 0, 1])
        padded = np.zeros(zero_filling * n, complex)
        padded[:n] = y * np.cos(np.pi * ramp / 2) ** 2
        out.append(np.fft.fft(np.roll(padded, -peak))[: zero_filling * n // 2])
    k = np.fft.fftfreq(zero_filling * n, factor * (grid[1] - grid[0]))[: zero_filling * n // 2]
    return k, out


def make_demo(path):
    """Simulated session, written as neaspec-style exports and imported through the normal route."""
    rng = np.random.default_rng(1)
    n = 128
    yy, xx = np.mgrid[0:n, 0:n] / n
    blob = 1 / (1 + np.exp((np.hypot(xx - 0.5, yy - 0.45) - 0.25) / 0.02))
    channels = {"Z raw": ((40e-9 * blob + 1e-9 * rng.normal(size=(n, n))).astype("f4"), "m"),
                "M1A raw": ((60 - 2 * blob + 0.1 * rng.normal(size=(n, n))).astype("f4"), ""),
                "M1P raw": ((0.1 * blob + 0.01 * rng.normal(size=(n, n))).astype("f4"), "")}
    for o in range(6):
        channels[f"O{o}A raw"] = ((30 * 0.4**o * (1 - 0.5 * blob * (o > 0)) * (1 + 0.02 * rng.normal(size=(n, n)))).astype("f4"), "")
        channels[f"O{o}P raw"] = ((0.6 * blob * (o > 0) + 0.02 * rng.normal(size=(n, n))).astype("f4"), "")
    camera = np.stack([150 - 60 * blob, 150 - 40 * blob, 160 + 0 * blob], -1).astype("u1").repeat(3, 0).repeat(3, 1)

    depth, runs, travel = 1024, 4, 490.0
    names = ["M"] + [f"O{o}{q}" for o in range(6) for q in "AP"]
    kk = np.linspace(800, 1800, 500)
    source = np.exp(-(((kk - 1250) / 220) ** 2))

    def point(folder, label, desc, xy, strength):
        response = 1 + strength * 25 / (1730 - kk - 12j) + strength * 30 / (1150 - kk - 15j)
        table = np.zeros((runs, depth, len(names)))
        for r in range(runs):
            jitter = rng.normal(0, 0.01, depth)
            jitter[[0, -1]] = 0
            m = 470 - travel / 2 + np.arange(depth) * travel / (depth - 1) + jitter
            burst = np.exp(4j * np.pi * np.outer((m - 330) * 1e-4, kk))
            wave = (burst @ (source * response)).real / len(kk)
            table[r, :, 0] = m * 1e-6
            for o in range(6):
                z = 30 * 0.4**o * (1 + wave + rng.normal(0, 0.003, depth)) * np.exp(0.3j * o)
                table[r, :, 1 + 2 * o], table[r, :, 2 + 2 * o] = abs(z), np.angle(z)
        head = _demo_header("Fourier Scan", desc, xy, (0, 0, 0), (1, 1, depth),
                            [("Interferometer Center/Distance", "[µm]", 470, travel), ("Wavenumber Scaling", "", 1)], runs)
        ifg, spec = folder / f"{label} Interferograms.txt", folder / f"{label} Spectra.txt"
        rows = ["\t".join(["Row", "Column", "Run", "Depth"] + names)]
        rows += [f"0\t0\t{r}\t{i}\t" + "\t".join(f"{v:.8g}" for v in table[r, i]) for r in range(runs) for i in range(depth)]
        ifg.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")
        k, spectra = _demo_spectra(table[:, :, 0], table)
        cols = [k] + [f(z) for z in spectra for f in (abs, np.angle)]
        rows = ["\t".join(["Row", "Column", "Omega", "Wavenumber"] + names[1:])]
        rows += [f"0\t0\t{i}\t" + "\t".join(f"{v:.10g}" for v in row) for i, row in enumerate(zip(*cols))]
        spec.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")
        return ifg, spec

    with tempfile.TemporaryDirectory() as tmp, NeaSnomFile(path, timezone="Europe/Vienna") as f:
        tmp = Path(tmp)
        info = tmp / "scan.txt"
        info.write_text(_demo_header("2D (PsHet)", "Simulated scan", (50, 50), (5, 5, 0), (n, n, 1),
                                     [("Target Wavelength", "[µm]", 5.78), ("Demodulation Mode", "", "PsHet")]), encoding="utf-8")
        ov = f.add_overview(camera, pixel_size_um=5 / 384, title="Simulated overview", center_um=(50, 50))
        scan = f.add_scan(info, channels, overview=ov)
        for i, (xy, s) in enumerate([((50.0, 49.75), 1.0), ((50.8, 49.75), 0.8), ((51.15, 49.75), 0.4)], 1):
            f.add_point(*point(tmp, f"p{i}", f"Simulated point {i}", xy, s), scan=scan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="*", help="raw session folder, folder of one measurement, or single file(s)")
    ap.add_argument("-o", "--output", help="file to write (default: name of the input + .nxs, in the current directory)")
    ap.add_argument("--user")
    ap.add_argument("--timezone", help="e.g. Europe/Vienna; without it, times have no UTC offset")
    ap.add_argument("--overview-pixel-size", type=float, metavar="UM", help="um per pixel, from the ruler in the picture")
    ap.add_argument("--demo", metavar="FILE", help="write a simulated example file instead")
    a = ap.parse_args()
    if a.demo:
        return make_demo(a.demo)
    if not a.source:
        ap.error("give a session folder or a file, or --demo FILE")
    first = Path(a.source[0])
    name = first.stem if first.is_file() else first.resolve().name
    out = Path(a.output or name + ".nxs")
    # Write to a temporary name first, so a failed run never destroys an earlier file.
    part = out.with_name(out.name + ".part")
    with NeaSnomFile(part, user=a.user, timezone=a.timezone) as f:
        f.h5.attrs["file_name"] = out.name
        f.add_session(a.source, a.overview_pixel_size)
    with h5py.File(part) as h:
        entries = [k + (" (empty)" if k.startswith("overview_") and not h[k]["data"].attrs["available"] else "") for k in h]
    part.replace(out)
    print(f"wrote {out}: " + ", ".join(entries))


if __name__ == "__main__":
    main()
