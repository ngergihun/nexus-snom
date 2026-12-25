"""Tests for neasnom_nexus. Run: python -m pytest

The last test compares a converted file with its raw folder. It runs only if you set
    NEASPEC_SESSION=/path/to/raw/session/folder
"""
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

import neasnom_nexus as nn

HEADER = """# www.neaspec.com
# Scan:\t\tFourier Scan
# Description:\t\t{desc}
# Date:\t\t{date}
{ref}# Scanner Center Position (X, Y):\t[µm]\t{x}\t{y}
# Rotation:\t[°]\t0
# Scan Area (X, Y, Z):\t[µm]\t{area}\t{area}\t0
# Pixel Area (X, Y, Z):\t[px]\t{px}
# Interferometer Center/Distance:\t[µm]\t470\t490
# Averaging:\t\t2
# Wavenumber Scaling:\t\t1
"""


def write_point(session, stamp, date, desc, x, y, ref=None):
    d = session / f"2025-02-01 {stamp} NF S {desc}"
    d.mkdir()
    h = dict(desc=desc, date=date, x=x, y=y, area=0, px="1\t1\t4")
    head, norm_head = HEADER.format(ref="", **h), HEADER.format(ref=f"# Reference:\t\t{ref}\n", **h)
    ifg = "Row\tColumn\tRun\tDepth\tZ\tM\tO2A\tO2P\n" + "".join(
        f"0\t0\t{r}\t{i}\t1E-06\t{(225 + i) * 1e-6:.8g}\t{r + i + 0.1}\t0.5\n" for r in range(2) for i in range(4))
    spec = "Row\tColumn\tOmega\tWavenumber\tO2A\tO2P\n" + "".join(f"0\t0\t{i}\t{i * 2.5492221264030612}\t{i}\t0\n" for i in range(8))
    (d / f"{d.name} Interferograms.txt").write_text(head + ifg, encoding="utf-8")
    (d / f"{d.name} Spectra.txt").write_text(head + spec, encoding="utf-8")
    if ref:
        name = d.name.replace("NF S ", "NF S NORM ")
        (d / f"{name} Spectra.txt").write_text(norm_head + spec, encoding="utf-8")


def write_line(session, drop_rows=0, maps=()):
    """3 positions, 2 runs, 4 mirror positions. Values encode their position, run and depth.
    maps: channels of .gsf maps to write next to the tables, one row of 3 values each, as neaspec does."""
    d = session / "2025-02-01 220000 NF LS line"
    d.mkdir()
    head = HEADER.format(desc="line", date="02/01/2025 22:00:00", ref="", x=50, y=50, area=3, px="3\t1\t4").replace(
        "[µm]\t3\t3\t0", "[µm]\t3\t0\t0").replace("[°]\t0", "[°]\t+90")
    rows = [f"0\t{c}\t{r}\t{i}\t1E-06\t{(225 + i) * 1e-6:.8g}\t{100 * c + 10 * r + i}\t0.5\n"
            for c in range(3) for r in range(2) for i in range(4)]
    ifg = "Row\tColumn\tRun\tDepth\tZ\tM\tO2A\tO2P\n" + "".join(rows[: len(rows) - drop_rows])
    spec = "Row\tColumn\tOmega\tWavenumber\tO2A\tO2P\n" + "".join(
        f"0\t{c}\t{i}\t{i * 2}\t{100 * c + i}\t0\n" for c in range(3) for i in range(8))
    (d / f"{d.name} Interferograms.txt").write_text(head + ifg, encoding="utf-8")
    (d / f"{d.name.replace('LS', 'LS NORM')} Spectra.txt").write_text(head + spec, encoding="utf-8")
    for channel in maps:  # the .gsf files give the angle more exactly than the header, which rounds it
        write_gsf(d / f"{d.name} {channel}.gsf", np.array([[10.0, 11.0, 12.0]]), angle=90.4)
    return d


def write_gsf(path, a, angle=0):
    head = (f"Gwyddion Simple Field 1.0\nXRes={a.shape[1]}\nYRes={a.shape[0]}\nXOffset=4.5E-05\nYOffset=4.5E-05\n"
            f"Neaspec_Angle={angle}\nXReal=9.999999999999999E-06\nYReal=1E-05\nXYUnits=m\nZUnits=m\n").encode()
    path.write_bytes(head + b"\0" * (4 - len(head) % 4) + a.astype("<f4").tobytes())


def entries(h):
    """Names of the entries that hold data, without an empty overview."""
    return [k for k in h if not k.startswith("overview_") or h[k]["data"].attrs["available"]]


def available(e):
    return [g for g in ("interferogram", "spectrum", "normalized_spectrum") if e[g].attrs["available"]]


def no_positions(data):
    """True if a group holds images only, and no calculated axes."""
    return all(v.ndim == 2 for v in data.values()) and list(data.attrs["axes"]) == [".", "."]


@pytest.fixture
def session(tmp_path):
    s = tmp_path / "2025-02-01 test"
    s.mkdir()
    d = s / "2025-02-01 204401 WL scan"
    d.mkdir()
    (d / "scan.txt").write_text(HEADER.format(
        desc="scan", date="02/01/2025 20:44:01", ref="", x=50, y=50, area=10, px="3\t2\t1"), encoding="utf-8")
    write_gsf(d / "scan Z raw.gsf", np.arange(6.0).reshape(2, 3))
    write_gsf(d / "scan R-Z raw.gsf", np.zeros((2, 3)))
    ref = "02/01/2025 21:43:07 SiRef"
    write_point(s, "210211", "02/01/2025 21:02:11", "inside", 53, 46, ref)
    write_point(s, "210534", "02/01/2025 21:05:34", "outside", 80, 46, ref)
    return s


def convert(session, out):
    with nn.NeaSnomFile(out, timezone="Europe/Vienna") as f:
        f.add_session(session)
    return h5py.File(out)


def test_session_without_reference(session, tmp_path):
    with convert(session, tmp_path / "a.nxs") as h:
        assert sorted(entries(h)) == ["nanoftir_001", "nanoftir_002", "scan_001"]
        p = h["nanoftir_001"]
        assert p["start_time"].asstr()[()] == "2025-02-01T21:02:11+01:00"  # month/day/year
        assert p["related_scan"].asstr()[()] == "/scan_001"
        assert "related_scan" not in h["nanoftir_002"]
        assert p["normalization/reference_name"].asstr()[()] == "SiRef"
        assert p["normalization/reference_folder"].asstr()[()] == ""
        assert p["interferogram/O2A"].shape == (2, 4)
        assert p["interferogram/O2A"][1, 3] == np.float32(4.1)
        assert p["spectrum/wavenumber"].dtype == "f8"
        assert h["scan_001/data_afm/Z_backward"].shape == (2, 3)
        assert no_positions(h["scan_001/data_afm"])


def test_session_with_reference(session, tmp_path):
    """The data of the reference is not stored, only its name, time and folder."""
    write_point(session, "214307", "02/01/2025 21:43:07", "SiRef", 5, 5)
    with convert(session, tmp_path / "a.nxs") as h:
        assert sorted(entries(h)) == ["nanoftir_001", "nanoftir_002", "scan_001"]
        for k in ("nanoftir_001", "nanoftir_002"):
            assert h[k]["title"].asstr()[()] != "SiRef"
            n = h[k]["normalization"]
            assert n["reference_name"].asstr()[()] == "SiRef"
            assert n["reference_start_time"].asstr()[()] == "2025-02-01T21:43:07+01:00"
            assert n["reference_folder"].asstr()[()] == "2025-02-01 214307 NF S SiRef"


def test_line_scan(session, tmp_path):
    write_line(session)
    with convert(session, tmp_path / "a.nxs") as h:
        e = h["linescan_001"]
        assert e["measurement_type"].asstr()[()] == "line scan"
        assert e["related_scan"].asstr()[()] == "/scan_001"
        o = e["interferogram/O2A"]
        assert o.shape == (3, 2, 4) and o[2, 1, 3] == 213
        assert e["normalized_spectrum/O2A"].shape == (3, 8) and e["normalized_spectrum/O2A"][1, 5] == 105
        assert not e["spectrum"].attrs["available"] and e["spectrum/O2A"].shape == (3, 0)
        assert e["fourier_transform/output"].asstr()[()] == ""
        assert "position" not in e["interferogram"]
        assert (e["instrument/scanner_x/value"][()], e["instrument/scanner_y/value"][()]) == (50, 50)  # as in the header
        assert (e["instrument/line/length"][()], e["instrument/line/rotation"][()]) == (3, 90)
        assert not e["data_afm"].attrs["available"] and not e["data_snom"].attrs["available"]  # no maps given
        # At rotation 0 a line runs along x; +90° turns it counterclockwise, so that it runs along y.
        import plot_session
        assert np.allclose(plot_session.line_ends(e), [(50, 48.5), (50, 51.5)])


def test_line_scan_maps(session, tmp_path):
    """The .gsf maps of a line scan are stored in its entry, as for a hyperspectral scan, not as a scan."""
    write_line(session, maps=("M", "Z", "O2A"))
    with convert(session, tmp_path / "a.nxs") as h:
        assert sorted(entries(h)) == ["linescan_001", "nanoftir_001", "nanoftir_002", "scan_001"]
        e = h["linescan_001"]
        assert e["data_afm"].attrs["available"] and e["data_snom"].attrs["available"]
        assert set(e["data_afm"]) == {"M", "Z"} and set(e["data_snom"]) == {"O2A"}
        assert np.array_equal(e["data_snom/O2A"][()], [10, 11, 12])  # [position], like the line's other data
        assert list(e["data_snom"].attrs["axes"]) == ["."]
        assert {"O2A", "M", "Z"} <= set(e["source_files"])
        rotation = e["instrument/line/rotation"]
        assert rotation[()] == 90.4 and rotation.attrs["neaspec_name"] == "Neaspec_Angle"
        assert e["neaspec_parameters/Rotation"][()] == 90  # the header's value is kept as it is
        # The report plots them along the line; it used to take them for scan images and fail
        import convert_and_list
        for name in ("data_afm", "data_snom"):
            assert convert_and_list.plot_group(e[name]).startswith(b"\x89PNG")
    # The folder of the line scan alone
    with convert(next(session.glob("*NF LS*")), tmp_path / "b.nxs") as h:
        assert entries(h) == ["linescan_001"] and set(h["linescan_001/data_snom"]) == {"O2A"}


def write_hyperspectral(session, name="2025-02-01 220500 NF HSI area"):
    """2 rows, 3 columns, 2 runs, 4 mirror positions. Values encode row, column, run and depth."""
    d = session / name
    d.mkdir()
    head = HEADER.format(desc="area", date="02/01/2025 22:05:00", ref="", x=51, y=49, area=3, px="3\t2\t4")
    norm = head.replace("# Scanner Center", "# Reference:\t\t02/01/2025 21:43:07 SiRef\n# Scanner Center")
    ifg = "Row\tColumn\tRun\tDepth\tZ\tM\tO2A\tO2P\n" + "".join(
        f"{y}\t{x}\t{r}\t{i}\t1E-06\t{(225 + i) * 1e-6:.8g}\t{1000 * y + 100 * x + 10 * r + i}\t0.5\n"
        for y in range(2) for x in range(3) for r in range(2) for i in range(4))
    spec = "Row\tColumn\tOmega\tWavenumber\tO2A\tO2P\n" + "".join(
        f"{y}\t{x}\t{i}\t{i * 2}\t{1000 * y + 100 * x + i}\t0\n" for y in range(2) for x in range(3) for i in range(8))
    (d / f"{name} Interferograms.txt").write_text(head + ifg, encoding="utf-8")
    (d / f"{name} Spectra.txt").write_text(head + spec, encoding="utf-8")
    (d / f"{name.replace('HSI', 'HSI NORM')} Spectra.txt").write_text(norm + spec, encoding="utf-8")
    for channel in ("M", "Z", "O2A"):
        write_gsf(d / f"{name} {channel}.gsf", np.arange(6.0).reshape(2, 3))
    return d


def test_hyperspectral_scan(session, tmp_path):
    d = write_hyperspectral(session)
    with convert(session, tmp_path / "a.nxs") as h:
        assert sorted(entries(h)) == ["hyperspectral_001", "nanoftir_001", "nanoftir_002", "scan_001"]  # maps are not a scan
        e = h["hyperspectral_001"]
        assert e["measurement_type"].asstr()[()] == "hyperspectral scan"
        assert e["related_scan"].asstr()[()] == "/scan_001"
        assert e["interferogram/O2A"].shape == e["interferogram/mirror_position"].shape == (2, 3, 2, 4)
        assert e["interferogram/O2A"][1, 2, 1, 3] == 1213
        assert list(e["interferogram"].attrs["axes"]) == [".", ".", "run", "."]
        for name in ("spectrum", "normalized_spectrum"):
            assert e[name]["O2A"].shape == (2, 3, 8) and e[name]["O2A"][1, 2, 5] == 1205
            assert e[name]["wavenumber"].shape == (8,)
        region = e["instrument/scan_environment/scan_control/scan_region"]
        assert [region[f"scan_{k}_x"][()] for k in ("offset_value", "range")] == [51, 3]
        assert region["rotation"][()] == 0
        assert set(e["data_afm"]) == {"M", "Z"} and set(e["data_snom"]) == {"O2A"}
        assert np.array_equal(e["data_snom/O2A"][()], np.arange(6).reshape(2, 3)) and no_positions(e["data_afm"])
        assert {"interferograms", "O2A", "M"} <= set(e["source_files"])

    # One table alone: the same groups, with the missing parts empty.
    with convert(next(d.glob("*NORM*")), tmp_path / "b.nxs") as h:
        e = h["hyperspectral_001"]
        assert available(e) == ["normalized_spectrum"]
        assert e["interferogram/O2A"].shape == (2, 3, 0, 4) and e["spectrum/O2A"].shape == (2, 3, 0)
        assert not e["data_afm"].attrs["available"] and not e["data_snom"].attrs["available"]
    # Maps given with a table belong to it.
    with convert([next(d.glob("*NORM*")), next(d.glob("*O2A.gsf"))], tmp_path / "c.nxs") as h:
        assert entries(h) == ["hyperspectral_001"] and set(h["hyperspectral_001/data_snom"]) == {"O2A"}


def test_single_folder_and_interrupted_line(tmp_path):
    with convert(write_line(tmp_path, drop_rows=3), tmp_path / "a.nxs") as h:
        o = h["linescan_001/interferogram/O2A"][()]
        assert np.isnan(o[2, 1, 1:]).all() and np.isnan(o).sum() == 3 and o[2, 1, 0] == 210


@pytest.mark.parametrize("name, group", [
    ("NF S inside Interferograms.txt", "interferogram"),
    ("NF S inside Spectra.txt", "spectrum"),
    ("NF S NORM inside Spectra.txt", "normalized_spectrum"),
])
def test_single_file(session, tmp_path, name, group):
    path = session / "2025-02-01 210211 NF S inside" / f"2025-02-01 210211 {name}"
    with convert(path, tmp_path / "a.nxs") as h:
        assert entries(h) == ["nanoftir_001"]
        e = h["nanoftir_001"]
        assert available(e) == [group]
        assert e.attrs["default"] == group
        source = {"interferogram": "interferograms", "spectrum": "spectra", "normalized_spectrum": "normalized_spectra"}[group]
        assert {k: v.asstr()[()] for k, v in e["source_files"].items() if v.asstr()[()]} == {source: path.name}
        assert e["fourier_transform"].attrs["available"] == (group != "interferogram")
        assert e["normalization"].attrs["available"] == (group == "normalized_spectrum")
        assert e["fourier_transform/input"].asstr()[()] == ""


@pytest.mark.parametrize("line", [False, True])
def test_every_combination_of_files_gives_the_same_structure(tmp_path, line):
    import itertools

    if line:
        d = write_line(tmp_path)
        norm = next(d.glob("*NORM*"))
        (d / f"{d.name} Spectra.txt").write_bytes(norm.read_bytes())
    else:
        write_point(tmp_path, "210211", "02/01/2025 21:02:11", "p", 50, 50, "02/01/2025 21:43:07 SiRef")
        d = next(tmp_path.glob("*NF S p"))
    parts = {"interferogram": next(d.glob("*Interferograms.txt")), "normalized_spectrum": next(d.glob("*NORM*"))}
    parts["spectrum"] = next(p for p in d.glob("*Spectra.txt") if "NORM" not in p.name)

    def structure(e):
        found = {}
        e.visititems(lambda name, o: found.update({name: (o.dtype.kind, o.ndim, o.attrs.get("units")) if isinstance(o, h5py.Dataset)
                                                   else (o.attrs["NX_class"], str(o.attrs.get("axes")), o.attrs.get("signal"))}))
        # Lengths differ, and so do the lines of the header and scalar numbers that are not given.
        return {k: v for k, v in found.items() if not k.startswith("neaspec_parameters/") and not k.startswith("fourier_transform/")} | {
            k: v[0] for k, v in found.items() if k.startswith("fourier_transform/")}

    results = {}
    for n in (1, 2, 3):
        for given in itertools.combinations(parts, n):
            with convert([parts[g] for g in given], tmp_path / "a.nxs") as h:
                (name,) = entries(h)
                e = h[name]
                assert set(available(e)) == set(given)
                for g in parts:
                    size = e[g]["O2A"].size
                    assert (size > 0) == (g in given)
                    assert g in given or all(v.size == 0 for v in e[g].values())
                results[given] = structure(e)
    full = results[tuple(parts)]
    for given, found in results.items():
        assert found == full, given


def test_renamed_files_and_several_files(session, tmp_path):
    d = session / "2025-02-01 210211 NF S inside"
    for i, p in enumerate(sorted(d.glob("*.txt"))):
        p.rename(tmp_path / f"file{i}.txt")
    with convert(sorted(tmp_path.glob("file*.txt")), tmp_path / "a.nxs") as h:
        assert entries(h) == ["nanoftir_001"]
        assert len(available(h["nanoftir_001"])) == 3


def test_line_scan_spectra_only(tmp_path):
    path = next(write_line(tmp_path).glob("*Spectra.txt"))
    with convert(path, tmp_path / "a.nxs") as h:
        assert h["linescan_001/normalized_spectrum/O2A"].shape == (3, 8)


@pytest.mark.parametrize("source", [".", "scan.txt"])
def test_scan_only(session, tmp_path, source):
    with convert(next(session.glob("*WL*")) / source, tmp_path / "a.nxs") as h:
        assert entries(h) == ["scan_001"]


def test_overview_only(tmp_path):
    from PIL import Image
    Image.new("RGB", (4, 3), "red").save(tmp_path / "view.png")
    with convert(tmp_path / "view.png", tmp_path / "a.nxs") as h:
        assert entries(h) == ["overview_001"] and h["overview_001/data/image"].shape == (3, 4, 3)


@pytest.mark.parametrize("source", ["session", "png", "point", "scan", "gsf"])
def test_the_overview_always_has_the_same_fields(session, tmp_path, source):
    from PIL import Image
    Image.new("RGB", (4, 3), "red").save(session / "view.png")
    path = {"session": session, "png": session / "view.png", "point": next(session.glob("*NF S inside/*NORM*")),
            "scan": next(session.glob("*WL*")), "gsf": next(session.glob("*WL*/* Z raw.gsf"))}[source]
    given = source in ("session", "png")
    with convert(path, tmp_path / "a.nxs") as h:
        e = h["overview_001"]
        names = []
        e.visit(names.append)
        assert sorted(names) == ["data", "data/image", "data/pixel_size", "data/scanner_center", "source_files", "source_files/image", "title"]
        assert e["data"].attrs["available"] == given and (e["data/image"].size > 0) == given
        assert e["data/image"].ndim == 3 and e["data/image"].dtype == "u1"
        assert e["title"].asstr()[()] == e["source_files/image"].asstr()[()].removesuffix(".png") == ("view" if given else "")
        assert e["data/pixel_size"].shape == (0,)
        assert h.attrs["default"] == {"point": "nanoftir_001", "png": "overview_001"}.get(source, "scan_001")
        if "scan_001" in h:
            assert h["scan_001/related_overview"].asstr()[()] == ("/overview_001" if given else "")


def test_nothing_is_stored_that_the_files_do_not_say(session, tmp_path):
    """The user asked for these to be left out."""
    write_point(session, "214307", "02/01/2025 21:43:07", "SiRef", 5, 5)
    with convert(session, tmp_path / "a.nxs") as h:
        names = []
        h.visit(names.append)
        assert not {n.split("/")[-1] for n in names} & {"measurement_role", "vendor", "model", "hardware", "program",
                                                        "scan_type", "method", "sample", "apodization"}


def test_other_files_are_refused(session, tmp_path):
    (tmp_path / "a.gwy").write_bytes(b"")
    with pytest.raises(ValueError, match="not a file that can be converted"):
        convert(tmp_path / "a.gwy", tmp_path / "a.nxs")


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "2025-01-29 110813 PH film_960cm-1 O1A raw.gsf"
    write_gsf(path, np.arange(6.0).reshape(2, 3))
    return path


def test_single_gsf_stores_only_that_image(image, tmp_path):
    write_gsf(image.with_name(image.name.replace("O1A", "O2A")), np.ones((2, 3)))  # not given, so not stored
    with convert(image, tmp_path / "a.nxs") as h:
        assert entries(h) == ["scan_001"]
        e = h["scan_001"]
        assert "data_afm" not in e and e.attrs["default"] == "data_snom"
        assert [k for k, v in e["data_snom"].items() if v.ndim == 2] == ["O1A"]
        assert np.array_equal(e["data_snom/O1A"], np.arange(6.0).reshape(2, 3))
        assert e["start_time"].asstr()[()] == "2025-01-29T11:08:13+01:00"
        assert e["start_time"].attrs["comment"] == "from the file name"
        assert e["title"].asstr()[()] == "film_960cm-1"
        assert e["scan_mode"].asstr()[()] == "" and e["experiment_technique"].asstr()[()] == "SNOM"
        region = e["instrument/scan_environment/scan_control/scan_region"]
        assert "scan_offset_value_x" not in region  # the .gsf header does not state the centre
        assert region["scan_range_x"][()] == 9.999999999999999e-06 and region["scan_range_x"].attrs["units"] == "m"
        assert e["neaspec_parameters/XOffset"][()] == 4.5e-05
        assert not {"source", "detector", "cantilever", "feedback", "lockin_amplifier"} & set(e["instrument"])


def test_gsf_files_of_one_scan_share_an_entry(image, tmp_path):
    other = image.with_name(image.name.replace("O1A raw", "Z C"))
    write_gsf(other, np.ones((2, 3)))
    with convert([image, other], tmp_path / "a.nxs") as h:
        assert entries(h) == ["scan_001"] and "Z" in str(list(h["scan_001/data_afm"])) and "O1A" in h["scan_001/data_snom"]


def test_gsf_with_txt_stores_that_image_and_all_parameters(session, tmp_path):
    d = next(session.glob("*WL*"))
    with convert([d / "scan.txt", d / "scan R-Z raw.gsf"], tmp_path / "a.nxs") as h:
        assert entries(h) == ["scan_001"]
        assert [k for k, v in h["scan_001/data_afm"].items() if v.ndim == 2] == ["Z_backward"]
        assert "Averaging" in h["scan_001/neaspec_parameters"]


def test_rotated_scan_is_stored_as_given(session, tmp_path):
    info = next(session.glob("*WL*/scan.txt"))
    info.write_text(info.read_text(encoding="utf-8").replace("[°]\t0", "[°]\t30"), encoding="utf-8")
    for path in info.parent.glob("*.gsf"):  # neaspec rounds the angle in the .txt, not in the .gsf files
        write_gsf(path, np.zeros((2, 3)), angle=30.25)
    with convert(info, tmp_path / "a.nxs") as h:
        region = h["scan_001/instrument/scan_environment/scan_control/scan_region"]
        assert {k: v[()] for k, v in region.items()} == {
            "scan_offset_value_x": 50, "scan_offset_value_y": 50, "scan_range_x": 10, "scan_range_y": 10,
            "rotation": 30.25}
        assert region["rotation"].attrs["neaspec_name"] == "Neaspec_Angle"
        assert h["scan_001/neaspec_parameters/Rotation"][()] == 30
        assert no_positions(h["scan_001/data_afm"])
    # Without .gsf files, the header's angle is the one there is
    with nn.NeaSnomFile(tmp_path / "b.nxs", "w") as f:
        f.add_scan(info, {"Z raw": (np.zeros((2, 3)), "m")})
    with h5py.File(tmp_path / "b.nxs") as h:
        rotation = h["scan_001/instrument/scan_environment/scan_control/scan_region/rotation"]
        assert rotation[()] == 30 and rotation.attrs["neaspec_name"] == "Rotation"


def test_all_topography_channels_are_stored(session, tmp_path):
    """Besides Z raw and Z C, neaspec writes Z CH and Z H; they are stored under their own names."""
    d = next(session.glob("*WL*"))
    for channel in ("Z C", "Z CH", "Z H", "R-Z CH"):
        write_gsf(d / f"scan {channel}.gsf", np.zeros((2, 3)))
    with convert(session, tmp_path / "a.nxs") as h:
        afm = h["scan_001/data_afm"]
        assert {"Z", "Z_C", "Z_CH", "Z_H", "Z_CH_backward"} <= set(afm)
        assert afm["Z_CH"].attrs["neaspec_channel"] == "Z CH" and "corrected" not in afm["Z_CH"].attrs
        assert afm["Z_C"].attrs["corrected"] and afm.attrs["signal"] == "Z"


def test_folder_of_pshet_scans(tmp_path, capsys):
    """Every scan and every image in the session folder ends up in the file."""
    s = tmp_path / "2025-01-29 QCL"
    for i, (stamp, wave) in enumerate((("110813", 960), ("113000", 1000), ("115000", 1040))):
        d = s / f"2025-01-29 {stamp} PH film_{wave}cm-1"
        d.mkdir(parents=True)
        head = HEADER.format(desc=f"film_{wave}cm-1", date=f"01/29/2025 11:{i:02}:00", ref="", x=50, y=50, area=10, px="3\t2\t1")
        head = head.replace("Fourier Scan", "2D (PsHet)") + f"# Target Wavelength:\t[cm⁻¹]\t{wave}.000\n# Demodulation Mode:\t\tPsHet\n"
        (d / f"{d.name}.txt").write_text(head, encoding="utf-8")
        for c in ("Z raw", "O2A raw", "O2P raw", "R-O2A raw"):
            write_gsf(d / f"{d.name} {c}.gsf", np.full((2, 3), wave + i))
    # A folder with images only is not left out, and neither is a second scan in the same folder.
    d = s / "2025-01-29 120000 PH film_1080cm-1"
    d.mkdir()
    write_gsf(d / f"{d.name} O2A raw.gsf", np.ones((2, 3)))
    write_gsf(d / "2025-01-29 121000 PH film_1100cm-1 O2A raw.gsf", np.ones((2, 3)))
    with convert(s, tmp_path / "a.nxs") as h:
        assert entries(h) == [f"scan_00{i}" for i in range(1, 6)]
        for i, wave in enumerate((960, 1000, 1040)):
            e = h[f"scan_00{i + 1}"]
            assert e["definition"].asstr()[()] == "NXsnom"
            assert e["scan_mode"].asstr()[()] == "2D (PsHet)" and e["experiment_technique"].asstr()[()] == "SNOM"
            assert e["instrument/lockin_amplifier/demodulation_mode"].asstr()[()] == "PsHet"
            source = e["instrument/source/target_wavelength"]
            assert source[()] == wave and source.attrs["units"] == "1/cm"
            assert set(e["data_snom"]) == {"O2A", "O2P", "O2A_backward"} and set(e["data_afm"]) == {"Z"}
            assert np.all(e["data_snom/O2A"][()] == wave + i)
    assert "scan_001: 2D (PsHet), 960 1/cm, 4 images: film_960cm-1" in capsys.readouterr().out


def test_spectra_are_linked_to_the_right_scan(tmp_path, capsys):
    s = tmp_path / "2025-02-01 links"
    s.mkdir()

    def scan(name, time, x, y, area=10, angle=0, project="A", height=None):
        d = s / f"{name} scan"
        d.mkdir()
        head = HEADER.format(desc=name, date=f"02/01/2025 {time}", ref="", x=x, y=y, area=area, px="3\t2\t1")
        head = head.replace("[°]\t0", f"[°]\t{angle}").replace(f"[µm]\t{area}\t{area}\t0", f"[µm]\t{area}\t{height or area}\t0")
        (d / f"{name}.txt").write_text(f"{head}# Project:\t\t{project}\n", encoding="utf-8")
        write_gsf(d / f"{name} Z raw.gsf", np.zeros((2, 3)), angle=angle)

    def point(name, time, x, y):
        write_point(s, time.replace(":", ""), f"02/01/2025 {time}", name, x, y)
        for f in next(s.glob(f"*{name}")).glob("*.txt"):
            f.write_text("# Project:\t\tA\n" + f.read_text(encoding="utf-8"), encoding="utf-8")

    scan("1", "10:00:00", 50, 50)
    scan("2", "11:00:00", 50, 50)
    scan("3", "12:00:00", 80, 80, angle=45)
    scan("4", "12:30:00", 20, 20, project="B")
    scan("5", "13:30:00", 30, 30, angle=30, height=2)  # a narrow scan, turned counterclockwise by 30°
    point("before", "09:00:00", 50, 50)
    point("early", "10:30:00", 50, 50)
    point("repeated", "11:30:00", 54, 46)
    point("elsewhere", "11:40:00", 60, 60)
    point("rotated", "13:00:00", 83, 83)
    point("corner", "13:10:00", 84.9, 84.9)  # inside the unrotated square, outside the rotated one
    point("otherproject", "13:20:00", 20, 20)
    along = (4 * np.cos(np.radians(30)), 4 * np.sin(np.radians(30)))  # 4 um from the centre, along the long side
    point("counterclockwise", "13:40:00", 30 + along[0], 30 + along[1])
    point("clockwise", "13:50:00", 30 + along[0], 30 - along[1])  # where it would be if the angle turned clockwise
    with convert(s, tmp_path / "a.nxs") as h:
        found = {e["title"].asstr()[()]: e["related_scan"].asstr()[()] if "related_scan" in e else None
                 for k, e in h.items() if k.startswith("nanoftir")}
    assert found == {"before": None, "early": "/scan_001", "repeated": "/scan_002", "elsewhere": None,
                     "rotated": "/scan_003", "corner": None, "otherproject": None,
                     "counterclockwise": "/scan_005", "clockwise": None}
    out = capsys.readouterr().out
    assert "repeated: lies in 2 earlier scans, linked to the last one, /scan_002" in out
    assert "elsewhere: not linked to a scan" in out


def test_position_in_a_rotated_scan():
    scan = {"Scanner Center Position (X, Y)": ([50, 50], "um"), "Scan Area (X, Y, Z)": ([10, 2, 0], "um"), "Rotation": (30.0, "deg")}
    assert nn.in_scan_area((50.5, 50), scan) is True
    assert nn.in_scan_area((50, 54), scan) is False
    # 4 um along the long side of the scan: turned counterclockwise by the positive angle, not clockwise
    assert nn.in_scan_area((50 + 4 * np.cos(np.radians(30)), 50 + 4 * np.sin(np.radians(30))), scan) is True
    assert nn.in_scan_area((50 + 4 * np.cos(np.radians(30)), 50 - 4 * np.sin(np.radians(30))), scan) is False
    turned = dict(scan, Rotation=(-30.0, "deg"))  # a negative angle turns clockwise
    assert nn.in_scan_area((50 + 4 * np.cos(np.radians(30)), 50 - 4 * np.sin(np.radians(30))), turned) is True
    assert nn.in_scan_area((50, 50), {"Rotation": (30.0, "deg")}) is None  # no centre or size in the header


def test_damaged_or_unnamed_gsf_is_refused(image, tmp_path):
    unnamed = tmp_path / "picture.gsf"
    unnamed.write_bytes(image.read_bytes())
    with pytest.raises(ValueError, match="no neaspec channel name"):
        convert(unnamed, tmp_path / "a.nxs")
    image.write_bytes(image.read_bytes()[:-4])
    with pytest.raises(ValueError, match="bytes of data"):
        convert(image, tmp_path / "b.nxs")


def test_compact_is_lossless():
    assert nn.compact(np.array([167.37863, 1.3250755e-06])).dtype == "f4"
    assert nn.compact(np.array([2.5492221264030612])).dtype == "f8"


@pytest.mark.skipif("NEASPEC_SESSION" not in os.environ, reason="NEASPEC_SESSION is not set")
def test_real_session_is_stored_unchanged(tmp_path):
    session = Path(os.environ["NEASPEC_SESSION"])
    text = lambda path: [l.split("\t") for l in path.read_text(encoding="utf-8-sig").splitlines() if not l.startswith("#")]
    with convert(session, tmp_path / "a.nxs") as h:
        points = {e["title"].asstr()[()]: e for k, e in h.items() if k.startswith(("nanoftir", "linescan", "hyperspectral"))}
        folders = [d for d in [session, *session.iterdir()] if d.is_dir() and any(d.glob("*Interferograms.txt"))]
        assert len(points) == len(folders) and len(h) > 0
        for d in folders:
            for path in d.glob("*.txt"):
                kind = "interferogram" if "Interferograms" in path.name else "normalized_spectrum" if " NORM " in path.name else "spectrum"
                names, *rows = text(path)
                e = next(e for t, e in points.items() if d.name.endswith(" " + t))
                for i, name in enumerate(names):
                    stored = e[kind].get({"M": "mirror_position", "Wavenumber": "wavenumber"}.get(name, name))
                    if stored is None:
                        assert name in ("Row", "Column", "Run", "Depth", "Omega", "")
                        continue
                    # Compare the decimal text, so that 32-bit storage is tested too.
                    values = stored[()].ravel().astype("U").astype(float)
                    raw = np.array([r[i] for r in rows], float)
                    if name == "Wavenumber":  # stored once, in the file once per position
                        values = np.tile(values, len(raw) // len(values))
                    assert np.array_equal(values, raw)
        scans = {e["source_files/header"].asstr()[()]: e for k, e in h.items() if k.startswith("scan_")}
        scan_folders = [d for d in session.iterdir() if d.is_dir() and any(d.glob("*.gsf")) and d not in folders]
        assert len(scans) == len(scan_folders)
        maps = {d: next(e for t, e in points.items() if d.name.endswith(" " + t)) for d in folders if any(d.glob("*.gsf"))}
        for d in [*scan_folders, *maps]:
            e = maps[d] if d in maps else scans[next(d.glob("*.txt")).name]
            images = {k: v for g in ("data_afm", "data_snom") if g in e for k, v in e[g].items()}
            paths = list(d.glob("*.gsf"))
            assert len(images) == len(paths)
            for path in paths:
                stored = images[nn.describe_channel(nn.split_gsf_name(path)[1])[0]][()]
                assert np.array_equal(stored.ravel(), np.frombuffer(path.read_bytes()[-4 * stored.size:], "<f4"))
        for path in session.glob("*.png"):
            from PIL import Image
            assert np.array_equal(h["overview_001/data/image"], np.asarray(Image.open(path).convert("RGB")))
