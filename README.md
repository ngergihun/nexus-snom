# nexus-snom

Stores a neaspec s-SNOM / nano-FTIR session in one NeXus (HDF5) file.

## Use

```
pip install -r requirements.txt

python snom_app.py        # a window: choose a folder, files or a whole project, then Convert

python neasnom_nexus.py "/path/to/session folder" -o converted/session.nxs --timezone Europe/Vienna --overview-pixel-size 0.2476
python plot_session.py converted/session.nxs -o preview.png
```

The session folder is the raw neaspec download:

| In the folder | In the file |
|---|---|
| overview `.png` | `/overview_001`; without a picture it has the same fields, but they are empty |
| scan folder (`.txt` + `.gsf`) | `/scan_001`, with `data_afm` and `data_snom` |
| several scan folders, e.g. 2D PsHet scans | `/scan_001`, `/scan_002`, ..., one for each scan |
| `NF S` folder, `Interferograms.txt` | `/nanoftir_001/interferogram`, `[run, mirror position]` |
| `NF S` folder, `Spectra.txt` | `/nanoftir_001/spectrum` |
| `NF S` folder, `NORM ... Spectra.txt` | `/nanoftir_001/normalized_spectrum` and `normalization` |

The same files in a `NF LS` folder (line scan) go to `/linescan_001`, with the position along the line as an additional first axis. A `NF HSI` folder (hyperspectral scan) goes to `/hyperspectral_001`, with row and column as two additional first axes, and its `.gsf` maps to `data_afm` and `data_snom` in the same entry. To convert one measurement only, give its own folder. Single files work too, including single `.gsf` images. Only what you give is stored. Nothing is calculated, neither spectra nor positions. Points, line scans and hyperspectral scans always have the same structure: a part without a file is empty, and its attribute `available` is `False`:

```
python neasnom_nexus.py "... s3-bright Spectra.txt" -o s3-bright.nxs --timezone Europe/Vienna
```

Raw files are only read. The `.gwy`, `.html` and `Images` files are not needed: they repeat the same data.

## Files

- `DOCUMENTATION.md`: file structure, converter and limitations in detail
- `neasnom_nexus.py`: the converter, also usable as a Python module
- `convert_and_list.py`: converts a neaspec folder or file and writes an HTML report with all parameters and plots of all measured data
- `snom_app.py`: a window to choose a location folder or file(s), convert them and optionally write the report. With "Choose Project Folder", every subfolder is converted as a session of its own, one `.nxs` each. Start it with `python snom_app.py`
- `NXsnom.nxdl.xml`: definition of the scan entries (own draft, not an official NeXus definition)
- `NXnanoftir.nxdl.xml`: definition of the point, line scan and hyperspectral entries (own draft)
- `plot_session.py`: preview figure, and an example of reading a file
- `test_neasnom_nexus.py`: tests. Run them with `python -m pytest`, see section 6 of the documentation
- `requirements.txt`: the Python packages needed

`python neasnom_nexus.py --demo example.nxs` writes a file with simulated data, to try the reading and plotting scripts without a measurement.

## Conventions

- **Dates** in the exports are month/day/year (checked against the folder names).
- **Scan images:** row 0 is the lowest scanner y. Plot with `origin="lower"`. Channels that start with `R-` get the suffix `_backward`.
- **Position:** the scanner centre is the middle of the image, the scan area is its size, and the rotation turns the scan around that centre. All three are stored as given.
- **Links:** `related_scan` is the last scan that started before the spectrum, has the same project and contains its position. Of a reference, only name, time and folder are stored (`normalization/reference_name`, `reference_start_time`, `reference_folder`), never its data.
- **Overview pixel size** is not in the `.png`. It has to be read from the ruler in the picture. For the 2560 x 1920 pictures of the example session it is 0.2476 um. The position of the overview in scanner coordinates is unknown.
- **Line scans:** centre, length and rotation are stored as given. Amplitude 0 in normalized spectra means "no value".
- **Normalized phase** can contain a term that is linear in wavenumber and differs between points.
- **Number format:** 32-bit floats are used only where they give back exactly the decimal numbers in the text files.

## Known limits

- The preview does not place points on rotated scans, because the direction of a positive angle is not known.
- The exports give no unit for optical amplitudes and no apodization window.
- `pynx validate --ignore-undocumented` (pynxtools 0.17.1) accepts all entries if both `.nxdl.xml` files are among its definitions.

## License

MIT, see [LICENSE](LICENSE).
