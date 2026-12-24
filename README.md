# nexus-snom

Stores a neaspec s-SNOM / nano-FTIR data in NeXus (HDF5) files. Can store scans, spectra, interferogram individually or an entire location/session consisting of multiple point,line/hyperspectral scan, snom images, overview maps.

Advantages:
- Data organization: everything that belongs together is kept in a single file. The 232 raw files of the example session become one file, `example_session.nxs`, with one entry for each scan, spectrum, line scan, hyperspectral scan and overview picture.
- Data size: since NeXus (`.nxs`) is based on HDF5, it inherits its binary storage and compression. The 33.5 MB of the example session take 13.7 MB, and another session of 55.8 MB takes 18.3 MB, with the same values as in the text files.
- Reading speed: binary data is read much faster than plain text. All interferograms of the example hyperspectral scan, a 10 MB text file, load in 37 ms instead of 88 ms with pandas. The interferograms of a single pixel load in under 1 ms, without reading the rest of the file.
- Self-describing: every array carries its units, axes and NeXus class, so a file can be read without knowing the neaspec export format. The definitions `NXsnom` and `NXnanoftir` describe what is where.
- Linked measurements: each point spectrum, line scan and hyperspectral scan names the scan it was measured on (`related_scan`). The link is found from the positions, sizes and rotations in the headers. Normalized spectra keep the name, time and folder of their reference.
- Same structure every time: points, line scans and hyperspectral scans always have the same groups. A part without data is empty, and its attribute `available` is `False`, so one script works for every file.
- Nothing calculated, nothing left out: the values are stored as they are in the exports, without corrections or calculated positions, together with every header parameter (`neaspec_parameters`) and the header text itself.
- Traceable: the names and SHA-256 checksums of the raw files are stored, so you can always check which export an entry came from.
- Open standard: HDF5 files can be read in Python (h5py), MATLAB, Julia, C and other languages, and opened in viewers such as HDFView or H5Web. This suits archiving and sharing data (FAIR).
- Tools included: a converter app, a browser that shows scans with the positions of their spectra, and a preview script.

## Use

```
pip install -r requirements.txt

python converter_app.py   # a window: choose a folder, files or a whole project, then Convert
python nexus_browser.py   # a window: browse folders of NeXus files and look inside them; opens example_session.nxs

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

The same files in a `NF LS` folder (line scan) go to `/linescan_001`, with the position along the line as an additional first axis. A `NF HSI` folder (hyperspectral scan) goes to `/hyperspectral_001`, with row and column as two additional first axes. The `.gsf` maps of both go to `data_afm` and `data_snom` in the same entry. To convert one measurement only, give its own folder. Single files work too, including single `.gsf` images. Only what you give is stored. Nothing is calculated, neither spectra nor positions. Points, line scans and hyperspectral scans always have the same structure: a part without a file is empty, and its attribute `available` is `False`:

```
python neasnom_nexus.py "... s3-bright Spectra.txt" -o s3-bright.nxs --timezone Europe/Vienna
```

Raw files are only read. The `.gwy`, `.html` and `Images` files are not needed: they repeat the same data.

## Example: a converted session

A nano-FTIR session with an overview picture, one white-light scan and eleven point spectra:

```
2025-02-01 6235 sample-name-nanoFTIR/
├── 2025-02-01 6235 sample-name-nanoFTIR.png       overview picture
├── 2025-02-01 204401 WL sample-name/              scan: .txt header + 52 .gsf images
├── 2025-02-01 210211 NF S sample-name-s1-dark/    point: Interferograms.txt, Spectra.txt, NORM ... Spectra.txt
├── ...
└── 2025-02-01 213550 NF S sample-name-s11-dark/
```

```
python neasnom_nexus.py "2025-02-01 6235 sample-name-nanoFTIR" --timezone Europe/Vienna --overview-pixel-size 0.2476
```

gives `2025-02-01 6235 sample-name-nanoFTIR.nxs` with 13 entries. Shapes are in brackets. `A` channels are amplitudes, `P` channels phases, and the number is the demodulation order:

```
/                                    NXroot   default = scan_001, format_version, file_time, creator
├── scan_001/                        NXentry  definition = NXsnom          ← 204401 WL folder
│   ├── title                        "sample-name"
│   ├── start_time                   "2025-02-01T20:44:01+01:00"
│   ├── scan_mode                    "Whitelight Imaging"
│   ├── experiment_technique         "SNOM"
│   ├── experiment_description, project
│   ├── related_overview             "/overview_001"
│   ├── data_afm/                    NXdata   signal = Z
│   │   ├── Z, Z_C                   float32 [200, 200]  m
│   │   ├── M0A ... M5A              float32 [200, 200]
│   │   ├── M0P ... M5P              float32 [200, 200]  rad
│   │   └── ..._backward             the same channels of the backward scan (R- files)
│   ├── data_snom/                   NXdata   signal = O3A
│   │   ├── O0A ... O5A              float32 [200, 200]
│   │   ├── O0P ... O5P              float32 [200, 200]  rad
│   │   └── ..._backward
│   ├── instrument/                  NXinstrument
│   │   ├── cantilever/              NXspm_cantilever: drive amplitude, Q factor, tapping amplitude and frequency
│   │   ├── detector/                NXdetector: count_time = 10 ms
│   │   ├── feedback/                NXpid_controller: K_p_value, K_i_value, K_d_value, setpoint
│   │   ├── interferometer/          mirror_center, mirror_travel
│   │   ├── lockin_amplifier/        NXlockin: demodulation_mode = "Fourier"
│   │   ├── scan_environment/scan_control/
│   │   │   ├── mesh_scan/           scan_points_x, scan_points_y = 200
│   │   │   └── scan_region/         scan_offset_value_x/y = 50 µm, scan_range_x/y = 10 µm, rotation = 0°
│   │   ├── software/                version = "2.1.12235.0"
│   │   └── source/                  NXsource
│   ├── neaspec_parameters/          NXcollection: every line of the header as given, and header_text
│   └── source_files/                names of the .txt header and of every .gsf image
│
├── nanoftir_001/                    NXentry  definition = NXnanoftir      ← 210211 NF S ... s1-dark
│   ├── title                        "sample-name-s1-dark"
│   ├── start_time                   "2025-02-01T21:02:11+01:00"
│   ├── measurement_type             "point"
│   ├── experiment_description, project
│   ├── related_scan                 "/scan_001"
│   ├── interferogram/               NXdata   signal = O3A, axes = [run, .]       ← Interferograms.txt
│   │   ├── O0A ... O5A, O0P ... O5P float32 [16 runs, 600 mirror steps]
│   │   ├── Z, mirror_position       float32 [16, 600]  m
│   │   └── run                      int64 [16]
│   ├── spectrum/                    NXdata   signal = O3A, axes = wavenumber     ← Spectra.txt
│   │   ├── O0A ... O5A, O0P ... O5P float32 [1200]
│   │   └── wavenumber               float64 [1200]  1/cm
│   ├── normalized_spectrum/         NXdata   the same fields                     ← NORM ... Spectra.txt
│   ├── fourier_transform/           NXprocess: number_of_averages = 16, wavenumber_scaling, input, output
│   ├── normalization/               NXprocess: reference_name, reference_start_time, reference_folder
│   ├── instrument/                  as in the scan, plus scanner_x, scanner_y: the position of the point
│   ├── neaspec_parameters/          NXcollection
│   └── source_files/                interferograms, spectra, normalized_spectra
├── nanoftir_002/ ... nanoftir_011/  the same, one for each NF S folder (s2-bright ... s11-dark)
│
└── overview_001/                    NXentry                               ← the .png
    ├── title                        "2025-02-01 6235 sample-name-nanoFTIR"
    ├── data/                        NXdata   signal = image
    │   ├── image                    uint8 [1920, 2560, 3]  RGB
    │   ├── pixel_size               0.2476 µm, from --overview-pixel-size
    │   └── scanner_center           empty: the position of the overview is not known
    └── source_files/                image
```

Optical amplitudes have no unit, because the exports give none. Section 2 of `DOCUMENTATION.md` describes every entry and its fields.

## Files

- `DOCUMENTATION.md`: file structure, converter and limitations in detail
- `neasnom_nexus.py`: the converter, also usable as a Python module
- `convert_and_list.py`: converts a neaspec folder or file and writes an HTML report with all parameters and plots of all measured data
- `converter_app.py`: a window to choose a location folder or file(s), convert them and optionally write the report. With "Choose Project Folder", every subfolder is converted as a session of its own, one `.nxs` each. Start it with `python converter_app.py`
- `nexus_browser.py` (work in progress): a file browser for NeXus files. On the left the folders, showing only NeXus files; next to it the groups and fields of the selected file with class, type, shape, unit and value; below the attributes and the full value of the selected item. The folder panel collapses to a narrow strip with the arrow in its title, a click on the strip, or Ctrl/⌘+B (View > Collapse Explorer). Dark and light theme (View > Theme). Start it with `python nexus_browser.py [folder or file]`; without one it opens `example_session.nxs`
- `example_session.nxs`: a converted example session to try the browser on: a white light scan rotated by 30°, with a nano-FTIR point, a line scan and a hyperspectral scan measured on it
- `vs_theme.py`: the dark and light Visual Studio style of the browser
- `nexus_plot.py`: the plot panel of the browser: an image with a line plot below. A click in the image chooses the row, or the pixel of a hyperspectral map, that the line plot shows. Select several items with Ctrl/⌘-click or Shift-click, e.g. several nanoFTIR entries, to plot their spectra or interferograms together, with a legend. For nanoFTIR spectra, line scans and hyperspectral scans the image shows the scan they were measured on, with their positions marked in the colours of their curves. A line scan or hyperspectral scan gets a point for each of its spectra: click one, or move with the arrow keys, to plot its spectrum. The last button of the image sidebar, "Show spectrum positions", turns this off, to see the data of a line or area itself. The sidebar of the image chooses the channel, applies line and plane levelling, and sets the colormap and the limits of the colour scale. The sidebar of the line plot chooses the channel and data group to plot when an entry is selected, fixes the axis limits, colours several curves, and with "Show averages" draws the average of all curves in the plot with a band of ± one standard deviation
- `NXsnom.nxdl.xml`: definition of the scan entries (own draft, not an official NeXus definition)
- `NXnanoftir.nxdl.xml`: definition of the point, line scan and hyperspectral entries (own draft)
- `plot_session.py`: preview figure, and an example of reading a file
- `test_neasnom_nexus.py`: tests. Run them with `python -m pytest`, see section 6 of the documentation
- `requirements.txt`: the Python packages needed

`python neasnom_nexus.py --demo example.nxs` writes a file with simulated data, to try the reading and plotting scripts without a measurement.

## Conventions

- **Dates** in the exports are month/day/year (checked against the folder names).
- **Scan images:** row 0 is the lowest scanner y. Plot with `origin="lower"`. Channels that start with `R-` get the suffix `_backward`. All channels are stored, also `Z CH` and `Z H` (as `Z_CH`, `Z_H`), whose meaning neaspec does not document.
- **Position:** the scanner centre is the middle of the image, the scan area is its size, and the rotation turns the scan around that centre, counterclockwise for a positive angle. All three are stored as given. The angle comes from the `.gsf` files when there are any, because the `.txt` header rounds it to whole degrees (`8.3768°` becomes `+8`); the header's value stays in `neaspec_parameters`.
- **Links:** `related_scan` is the last scan that started before the spectrum, has the same project and contains its position. Of a reference, only name, time and folder are stored (`normalization/reference_name`, `reference_start_time`, `reference_folder`), never its data.
- **Overview pixel size** is not in the `.png`. It has to be read from the ruler in the picture. For the 2560 x 1920 pictures of the example session it is 0.2476 um. The position of the overview in scanner coordinates is unknown.
- **Line scans:** centre, length and rotation are stored as given (the rotation from the `.gsf` maps, if there are any). At rotation 0 a line runs along x; the rotation turns it around its middle, counterclockwise for a positive angle. Amplitude 0 in normalized spectra means "no value".
- **Normalized phase** can contain a term that is linear in wavenumber and differs between points.
- **Number format:** 32-bit floats are used only where they give back exactly the decimal numbers in the text files.

## Known limits

- The exports give no unit for optical amplitudes and no apodization window.
- `pynx validate --ignore-undocumented` (pynxtools 0.17.1) accepts all entries if both `.nxdl.xml` files are among its definitions.

## License

MIT, see [LICENSE](LICENSE).
