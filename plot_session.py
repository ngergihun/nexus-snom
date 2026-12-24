"""Preview of a converted session: overview, topography, s-SNOM images and point spectra.

Without point spectra, every scan gets one row: topography, optical amplitude and phase.
If there are point spectra and several scans, these rows are saved as "<output name> scans.png".
Each line scan and hyperspectral scan gets its own figure, saved as "<output name> linescan_001.png".

    python plot_session.py session.nxs -o preview.png [--channel O2] [--range 650 1750]

The file holds the centre, size and rotation of a scan. The positions of pixels are worked out here, for plotting only.
A rotated scan is drawn in its own frame, around its centre; the positions of spectra are turned into it.

Needs matplotlib. It reads only the .nxs file, so it also shows how to use one.
"""
import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, LINE, MARK = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"


def text(node, name):
    return node[name].asstr()[()] if name in node else ""


def scan_region(entry):
    """(centre, size, rotation in degrees) of a scan or hyperspectral scan in um; centre or size None if unknown."""
    r = entry["instrument/scan_environment/scan_control/scan_region"]
    size = ([r[f"scan_range_{ax}"][()] * (1e6 if r[f"scan_range_{ax}"].attrs["units"] == "m" else 1) for ax in "xy"]
            if "scan_range_x" in r else None)
    centre = tuple(r[f"scan_offset_value_{ax}"][()] for ax in "xy") if "scan_offset_value_x" in r else None
    return centre, size, float(r["rotation"][()]) if "rotation" in r else 0.0


def scan_frame(scan):
    """(extent in um, axis label, True if spectra can be marked on it) for plotting a scan's images.

    The images are drawn unrotated around the scan's centre. For a rotated scan that is its own frame, whose axes
    run along the scan; to_frame turns scanner coordinates into it.
    """
    centre, size, rotation = scan_region(scan)
    if size is None:
        return None, "{} (pixel)", False
    if centre is None:
        return (0, size[0], 0, size[1]), "{} in the scan (µm)", False
    (x, y), label = centre, "{} along the scan (µm)" if rotation else "scanner {} (µm)"
    return (x - size[0] / 2, x + size[0] / 2, y - size[1] / 2, y + size[1] / 2), label, True


def to_frame(scan, points):
    """Scanner coordinates (um) in the frame of a scan's images: turned by -rotation around its centre.

    The rotation is signed, positive counterclockwise: a point of the scan at (x, y) from its centre is on the
    scanner at centre + R(rotation)·(x, y), so a position goes back by R(-rotation)·(position - centre).
    """
    centre, _, rotation = scan_region(scan)
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not rotation:
        return points
    a = np.radians(-rotation)
    d = points - centre
    return np.column_stack([centre[0] + d[:, 0] * np.cos(a) - d[:, 1] * np.sin(a),
                            centre[1] + d[:, 0] * np.sin(a) + d[:, 1] * np.cos(a)])


def area_corners(entry):
    """The corners of a hyperspectral scan's area on the scanner (um), closed, or None if its place is unknown."""
    centre, size, rotation = scan_region(entry)
    if centre is None or size is None:
        return None
    w, h = size[0] / 2, size[1] / 2
    a = np.radians(rotation)
    corners = np.array([(-w, -h), (w, -h), (w, h), (-w, h), (-w, -h)])
    return np.column_stack([centre[0] + corners[:, 0] * np.cos(a) - corners[:, 1] * np.sin(a),
                            centre[1] + corners[:, 0] * np.sin(a) + corners[:, 1] * np.cos(a)])


def tip_position(entry):
    """Position of a point, or the middle of a line."""
    return tuple(entry[f"instrument/scanner_{ax}/value"][()] for ax in "xy")


def line_ends(entry):
    """Start and end of a line scan on the scanner (um), or None if its length is not known.

    At rotation 0 the line runs along x, from middle - length/2 to middle + length/2. The rotation turns it around
    its middle, counterclockwise for a positive angle, as for scans.
    """
    g = entry.get("instrument/line")
    if g is None or "length" not in g:
        return None
    a = np.radians(float(g["rotation"][()]) if "rotation" in g else 0.0)
    half = g["length"][()] / 2 * np.array([np.cos(a), np.sin(a)])
    middle = np.array(tip_position(entry), dtype=float)
    return np.array([middle - half, middle + half])


def has(entry, part):
    """Does an entry hold this part, such as "spectrum" or the "data" of an overview? Empty parts do not count."""
    return part in entry and bool(entry[part].attrs.get("available", True))


def in_range(k, a, what):
    """Which wavenumbers k to show: those in a.range, or all of them if none is in it."""
    use = (k >= a.range[0]) & (k <= a.range[1])
    if use.any() or not len(k):
        return use
    print(f"note: {what}: no wavenumber between {a.range[0]:g} and {a.range[1]:g} 1/cm, showing all "
          f"({np.nanmin(k):g} to {np.nanmax(k):g} 1/cm); choose others with --range")
    return np.ones(len(k), bool)


def limits(values, percent, symmetric=False):
    """Colour limits that leave out outliers; (0, 1) if there is no value to go by."""
    values = values.compressed() if np.ma.isMaskedArray(values) else np.ravel(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return (-1.0, 1.0) if symmetric else (0.0, 1.0)
    if symmetric:
        limit = float(np.percentile(abs(values), percent[1])) or 1.0
        return -limit, limit
    lo, hi = (float(v) for v in np.percentile(values, percent))
    return (lo, hi) if hi > lo else (lo - 0.5, lo + 0.5)


def plot_spectra(fig, points, a):
    """One small panel per point, all on the same scale, so that they can be compared."""
    points = [p for p in points if has(p, "normalized_spectrum") or has(p, "spectrum")]
    if not points:
        return
    columns = min(4, len(points))
    rows = -(-len(points) // columns)
    grid = fig.subplots(rows, columns, sharex=True, sharey=True, squeeze=False).ravel()
    group = "normalized_spectrum" if all(has(p, "normalized_spectrum") for p in points) else "spectrum"
    for n, (ax, p) in enumerate(zip(grid, points), 1):
        if not has(p, group):
            ax.set_title(f"{n}  {text(p, 'title')} (normalized only)", fontsize=9, color=INK, loc="left")
            continue
        k = p[f"{group}/wavenumber"][()]
        use = in_range(k, a, text(p, "title"))
        ax.plot(k[use], p[f"{group}/{a.channel}A"][()][use], color=LINE, lw=1.6)
        ax.set_title(f"{n}  {text(p, 'title')}", fontsize=9, color=INK, loc="left")
        ax.grid(color="#e4e3df", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    grid[0].set_ylim(bottom=0)  # shared; set after plotting so that no curve is cut off
    for ax in grid[len(points):]:
        ax.axis("off")
    reference = text(points[0], "normalization/reference_name") if points else ""
    label = f"{a.channel}A normalized to {reference}" if group == "normalized_spectrum" else f"{a.channel}A (a.u.)"
    fig.supylabel(label, fontsize=9)
    fig.supxlabel("Wavenumber (1/cm)", fontsize=9)


def positions(entry):
    """(value of each position, axis label) of a line scan or a hyperspectral scan."""
    if "instrument/line" not in entry:
        ny, nx = (int(entry[f"instrument/scan_environment/scan_control/mesh_scan/scan_points_{ax}"][()]) for ax in "yx")
        return np.arange(ny * nx), "Position number, row by row"
    g = entry["instrument/line"]
    n = int(g["number_of_positions"][()])
    return (np.arange(n) + 0.5) * g["length"][()] / n, "Distance along the line (µm)"  # middle of each pixel


def mark_spectra(h, scan, ax):
    """Mark the points, lines and hyperspectral areas that are linked to this scan, in the frame of its images."""
    for n, k in enumerate((k for k in h if k.startswith("hyperspectral_")), 1):
        corners = area_corners(h[k])
        if text(h[k], "related_scan") == scan.name and corners is not None:
            corners = to_frame(scan, corners)
            ax.plot(corners[:, 0], corners[:, 1], color=MARK, lw=1.8)
            ax.annotate(f"area {n}", corners[3], (2, 4), textcoords="offset points", color=INK, fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    for prefix, symbol in (("nanoftir_", "o"), ("linescan_", "s")):
        for n, k in enumerate((k for k in h if k.startswith(prefix)), 1):
            if text(h[k], "related_scan") == scan.name:
                place = to_frame(scan, tip_position(h[k]))[0]
                ends = line_ends(h[k]) if symbol == "s" else None
                if ends is not None:
                    ends = to_frame(scan, ends)
                    ax.plot(ends[:, 0], ends[:, 1], color="white", lw=4, solid_capstyle="round")
                    ax.plot(ends[:, 0], ends[:, 1], color=MARK, lw=2, solid_capstyle="round")
                ax.plot(*place, symbol, ms=8, mfc=MARK, mec="white", mew=1.5)
                ax.annotate(str(n) if symbol == "o" else f"line {n}", place, (6, 5), textcoords="offset points",
                            color=INK, fontsize=8, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def plot_overview(h, ax):
    overview = next((h[k] for k in h if k.startswith("overview_") and has(h[k], "data")), None)
    if overview is None:
        ax.axis("off")
        return
    d = overview["data"]
    rows, columns = d["image"].shape[:2]
    scale, unit = (d["pixel_size"][()], "µm") if d["pixel_size"].size == 1 else (1, "pixel")
    ax.imshow(d["image"][()], extent=(0, columns * scale, rows * scale, 0), cmap="gray")
    ax.set(title="Overview", xlabel=f"x ({unit})", ylabel=f"y ({unit})")


def plot_scans(h, scans, a, output):
    """One row per scan: topography, amplitude and phase. The overview is in the first row."""
    first = int(any(k.startswith("overview_") and has(h[k], "data") for k in h))
    fig = plt.figure(figsize=(4.4 * (3 + first), 4.9 * len(scans)), layout="constrained")
    for i, (row, scan) in enumerate(zip(fig.subfigures(len(scans), 1, squeeze=False)[:, 0], scans)):
        axes = row.subplots(1, 3 + first)
        if first:
            plot_overview(h if i == 0 else {}, axes[0])
        wave = scan.get("instrument/source/target_wavelength")
        parts = [text(scan, "title"), text(scan, "scan_mode"), f"{wave[()]:g} {wave.attrs.get('units', '')}" if wave is not None else "",
                 text(scan, "start_time")[:16].replace("T", " ")]
        row.suptitle(", ".join(p for p in parts if p), fontsize=10, color=INK)
        extent, label, placed = scan_frame(scan)
        for ax, name in zip(axes[first:], ("data_afm/Z", f"data_snom/{a.channel}A", f"data_snom/{a.channel}P")):
            if name not in scan:
                ax.axis("off")
                continue
            image, title = scan[name][()], f"{name.split('/')[1]} ({scan[name].attrs['units'] or 'a.u.'})"
            if name.endswith("/Z"):
                image, title = (image - np.nanmedian(image)) * 1e9, "Topography Z (nm)"
            lo, hi = np.nanpercentile(image, (1, 99))
            shown = ax.imshow(image, origin="lower", extent=extent, cmap="gray", vmin=lo, vmax=hi)
            row.colorbar(shown, ax=ax, shrink=0.8)
            if placed and name.endswith("A"):
                mark_spectra(h, scan, ax)
            ax.set(title=title, xlabel=label.format("x"), ylabel=label.format("y"))
    fig.savefig(output, dpi=130 if len(scans) <= 10 else 60, facecolor="white")
    print(f"wrote {output}")


def plot_scan(h, scan, a, output):
    """The scan, the overview and all points. Points and lines are marked if they are linked to it."""
    points = [h[k] for k in h if k.startswith("nanoftir_")]
    fig = plt.figure(figsize=(13, 11), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.45])
    axes = top.subplots(1, 3, width_ratios=[1.35, 1, 1])
    plot_overview(h, axes[0])

    afm, snom = scan["data_afm"], scan["data_snom"]
    extent, label, placed = scan_frame(scan)
    height = afm["Z"][()] * 1e9
    images = [(height - np.median(height), "Topography Z (nm)"), (snom[a.channel + "A"][()], f"Near-field amplitude {a.channel}A (a.u.)")]
    for ax, (image, title) in zip(axes[1:], images):
        lo, hi = np.percentile(image, (1, 99))
        shown = ax.imshow(image, origin="lower", extent=extent, cmap="gray", vmin=lo, vmax=hi)
        top.colorbar(shown, ax=ax, shrink=0.75)
        ax.set(title=title, xlabel=label.format("x"), ylabel=label.format("y"))
    if placed:
        mark_spectra(h, scan, axes[2])

    plot_spectra(bottom, points, a)
    fig.savefig(output, dpi=130, facecolor="white")
    print(f"wrote {output}")


def plot_images(scan, output):
    """For files made from single images: every stored channel, up to 12."""
    found = [(g, c) for g in ("data_afm", "data_snom") if g in scan for c in scan[g] if scan[g][c].ndim == 2]
    if len(found) > 12:
        print(f"note: the preview shows 12 of {len(found)} channels")
        found = found[:12]
    extent, label, _ = scan_frame(scan)
    columns = min(4, len(found))
    rows = -(-len(found) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.4 * columns + 0.6, 3.9 * rows + 0.5), squeeze=False, layout="constrained")
    for ax, (g, c) in zip(axes.ravel(), found):
        d = scan[g]
        lo, hi = np.nanpercentile(d[c], (1, 99))
        shown = ax.imshow(d[c], origin="lower", extent=extent, cmap="gray", vmin=lo, vmax=hi)
        fig.colorbar(shown, ax=ax, shrink=0.8, label=d[c].attrs["units"] or "a.u.")
        ax.set(title=c, xlabel=label.format("x"), ylabel=label.format("y"))
    for ax in axes.ravel()[len(found):]:
        ax.axis("off")
    fig.suptitle(text(scan, "title"), fontsize=10, color=INK)
    fig.savefig(output, dpi=130, facecolor="white")
    print(f"wrote {output}")


def plot_interferograms(entry, a, output):
    """For files made from interferograms alone: the runs of a point, or the run average at each position."""
    d = entry["interferogram"]
    mirror, values = d["mirror_position"][()] * 1e6, d[a.channel + "A"][()]
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    if values.ndim == 2:
        ax.plot(mirror.T, values.T, color="#c9c7c1", lw=0.6)
        ax.plot([], [], color="#c9c7c1", lw=1.6, label=f"{len(values)} single runs")
        ax.plot(np.nanmean(mirror, 0), np.nanmean(values, 0), color=LINE, lw=1.6, label="average")
        ax.legend(frameon=False)
        ax.grid(color="#e4e3df", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel(f"{a.channel}A (a.u.)")
    else:
        place, label = positions(entry)
        steps = values.shape[-1]
        shown = ax.pcolormesh(np.nanmedian(mirror.reshape(-1, steps), 0), place, np.nanmean(values, -2).reshape(-1, steps), shading="nearest", cmap="Blues", rasterized=True)
        fig.colorbar(shown, ax=ax, label=f"{a.channel}A (a.u.), average of {values.shape[-2]} runs")
        ax.set_ylabel(label)
    ax.set_xlabel("Mirror position (µm)")
    ax.set_title(f"Interferogram: {text(entry, 'title')}", fontsize=10, color=INK)
    fig.savefig(output, dpi=130, facecolor="white")
    print(f"wrote {output}")


def plot_linescan(entry, a, output):
    """Height, amplitude and phase along a line, or at the positions of a hyperspectral scan, row by row."""
    group = entry["normalized_spectrum" if has(entry, "normalized_spectrum") else "spectrum"]
    k, (position, label) = group["wavenumber"][()], positions(entry)
    use = in_range(k, a, text(entry, "title"))
    amplitude, phase = (group[a.channel + c][()].reshape(-1, len(k))[:, use] for c in "AP")
    empty = amplitude == 0  # no value in the export
    amplitude, phase = np.ma.masked_where(empty, amplitude), np.ma.masked_where(empty, phase)

    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True, layout="constrained", width_ratios=[0.5, 1, 1])
    if has(entry, "interferogram") and "Z" in entry["interferogram"]:
        height = np.nanmean(entry["interferogram/Z"][()], axis=(-2, -1)).ravel() * 1e9
        axes[0].plot(height - np.nanmin(height), position, "o-", color=LINE, ms=4, lw=1.6)
        axes[0].set(xlabel="Mean tip height Z (nm)", ylabel=label)
        axes[0].grid(color="#e4e3df", lw=0.6)
        axes[0].spines[["top", "right"]].set_visible(False)
    else:  # converted from a spectra file alone
        axes[0].remove()
        axes[1].set_ylabel(label)
        axes[1].tick_params(labelleft=True)

    normalized = group.name.endswith("normalized_spectrum")
    reference = f"normalized to {text(entry, 'normalization/reference_name')}" if normalized else "(a.u.)"
    lo, hi = limits(amplitude, (1, 99))
    limit = limits(phase, (1, 99), symmetric=True)[1]
    panels = [(amplitude, f"{a.channel}A {reference}", dict(cmap="Blues", vmin=lo, vmax=hi)),
              (phase, f"{a.channel}P (rad)", dict(cmap="RdBu_r", vmin=-limit, vmax=limit))]
    for ax, (values, title, style) in zip(axes[1:], panels):
        shown = ax.pcolormesh(k[use], position, values, shading="nearest", rasterized=True, **style)
        fig.colorbar(shown, ax=ax)
        ax.set_facecolor("#e4e3df")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("Wavenumber (1/cm)")
    fig.suptitle(f"{text(entry, 'title')}, {text(entry, 'start_time')[:16].replace('T', ' ')}", fontsize=10, color=INK)
    fig.savefig(output, dpi=130, facecolor="white")
    print(f"wrote {output}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("-o", "--output", default="preview.png")
    ap.add_argument("--channel", default="O2", help="optical demodulation order to show")
    ap.add_argument("--range", nargs=2, type=float, default=(650, 1750), metavar=("FROM", "TO"), help="wavenumbers in 1/cm")
    a = ap.parse_args()

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    out = Path(a.output)
    with h5py.File(a.file) as h:
        scans = [h[k] for k in h if k.startswith("scan_")]
        linked = [text(e, "related_scan") for e in h.values()]
        scan = max(scans, key=lambda s: linked.count(s.name), default=None)  # the scan with most spectra, or the first
        located = any(k.startswith("nanoftir_") for k in h)  # points get their panels below the scan
        lines = [k for k in h if k.startswith(("linescan_", "hyperspectral_"))]
        full = scan is not None and all(n in scan for n in ("data_afm/Z", f"data_snom/{a.channel}A"))
        if full and located:
            plot_scan(h, scan, a, out)
            if len(scans) > 1:
                plot_scans(h, scans, a, out.with_name(f"{out.stem} scans.png"))
        elif full or len(scans) > 1:
            plot_scans(h, scans, a, out)
        elif scan is not None:
            plot_images(scan, out)
        else:
            points = [h[k] for k in h if k.startswith("nanoftir_") and (has(h[k], "spectrum") or has(h[k], "normalized_spectrum"))]
            if points:
                fig = plt.figure(figsize=(3.3 * min(4, len(points)) + 2, 2.6 * -(-len(points) // 4) + 1), layout="constrained")
                plot_spectra(fig, points, a)
                fig.savefig(out, dpi=130, facecolor="white")
                print(f"wrote {out}")
        # Measurements without spectra get a figure of their interferograms.
        raw = [k for k in h if has(h[k], "interferogram") and not has(h[k], "spectrum") and not has(h[k], "normalized_spectrum")]
        for k in raw:
            only = sum(not k.startswith("overview_") for k in h) == 1
            plot_interferograms(h[k], a, out if only else out.with_name(f"{out.stem} {k}.png"))
        for k in lines:
            if k in raw:
                continue
            plot_linescan(h[k], a, out.with_name(f"{out.stem} {k}.png"))


if __name__ == "__main__":
    main()
