# neaspec to NeXus: file format and converter

Format version 0.19, 24 December 2026. For the short version, see [README.md](README.md).

Changes from 0.18: the `.gsf` maps of a line scan are stored in its entry (`data_afm`, `data_snom`, `[position]`) instead of as a scan entry of their own, so later scans keep their numbers; the channels `Z CH` and `Z H` are stored (`Z_CH`, `Z_H`); the rotation comes from the `.gsf` files when there are any, and its attribute `neaspec_name` says from where (`Neaspec_Angle` or `Rotation`).

1. [Overview](#1-overview)
2. [File structure](#2-file-structure)
3. [What the converter does](#3-what-the-converter-does)
4. [Reading a file](#4-reading-a-file)
5. [Limitations](#5-limitations)
6. [Running the tests](#6-running-the-tests)

## 1. Overview

One `.nxs` file holds one measurement session: the overview picture, the AFM and s-SNOM scans, and all nano-FTIR points, line scans and hyperspectral scans with their interferograms, spectra and measurement parameters.

NeXus files are HDF5 files with standard names, so any HDF5 software can open them (h5py, MATLAB, Igor, HDFView). The file keeps the measured values as neaspec exported them. The converter does not filter, level or correct anything, and it calculates nothing, neither spectra nor positions: it stores the data and parameters you give it.

## 2. File structure

### 2.1 Top level

```
session.nxs
├── overview_001      overview picture
├── scan_001          AFM + s-SNOM images of one scan
├── nanoftir_001      one point: interferograms, spectrum, normalized spectrum
├── nanoftir_002
├── ...
├── linescan_001      one line scan: the same data for each position on the line
└── hyperspectral_001 one hyperspectral scan: the same data for each position on a grid
```

Each of these groups is an `NXentry`. The numbers follow the folder names, which start with date and time. The `default` attributes tell NeXus viewers what to plot when the file is opened.

The file itself has the attributes `format_name`, `format_version`, `creator`, `file_name`, `file_time` and `default`.

### 2.2 Channel names

Channels keep their neaspec names, without the ending ` raw`.

| neaspec channel | Name in the file | Meaning |
|---|---|---|
| `O3A raw`, `O3P raw` | `O3A`, `O3P` | Optical amplitude and phase, demodulation order 3 |
| `M1A raw`, `M1P raw` | `M1A`, `M1P` | Mechanical amplitude and phase, order 1 |
| `Z raw` | `Z` | Topography |
| `Z C` | `Z_C` | Topography corrected by the neaspec software |
| `Z CH`, `Z H` | `Z_CH`, `Z_H` | Further topography channels written by the neaspec software. Stored as they are, without an interpretation (`neaspec_channel` keeps the name) |
| `R-O3A raw` | `O3A_backward` | The same channel in the backward scan direction |

Each channel also has attributes:

| Attribute | Values |
|---|---|
| `signal_type` | `optical`, `mechanical`, `topography` or `other` |
| `quantity` | `amplitude` or `phase` (O and M channels) |
| `demodulation_order` | 0 to 5 (O and M channels) |
| `direction` | `forward` or `backward` |
| `neaspec_channel` | Original name |
| `units` | `m` or `rad`, otherwise empty |
| `units_note` | Present if the export states no unit |

### 2.3 Overview: `/overview_NNN`

This entry is in every file and always has the same fields, whether you convert a full session, one scan, one image or one spectrum. What is not given is empty.

| Path | With a picture | Without a picture | Contents |
|---|---|---|---|
| `title` | text | empty text | File name of the picture |
| `data`, attribute `available` | `True` | `False` | Whether there is a picture |
| `data/image` | `[y, x, 3]`, 8-bit | `[0, 0, 3]` | RGB picture (`[y, x]` for a greyscale file). Row 0 is the top. |
| `data/pixel_size` | number, or length 0 | length 0 | In um, if you entered it |
| `data/scanner_center` | length 0 | length 0 | Scanner position of the middle of the picture. Not in the neaspec files; it can be entered with the Python function `add_overview`. |
| `source_files/image` | text | empty text | File name, with its SHA-256 checksum as an attribute |

### 2.4 Scan: `/scan_NNN`

| Path | Shape | Contents |
|---|---|---|
| `definition` | | `NXsnom`, see `NXsnom.nxdl.xml` |
| `title`, `experiment_description` | | Both hold the description from the export header |
| `start_time`, `project` | | From the export header |
| `experiment_technique` | | Always `SNOM` |
| `scan_mode` | | The `Scan` line of the header: `2D (PsHet)`, `Whitelight Imaging`, ... Empty text for `.gsf` images without their `.txt`. |
| `related_overview` | | Path of the overview, e.g. `/overview_001`. Empty text if there is no picture. |
| `data_afm/...` | `[y, x]` | `Z`, `Z_C`, `Z_CH`, `Z_H` and the `M` channels, forward and backward |
| `data_snom/...` | `[y, x]` | The `O` channels, forward and backward |

The geometry is stored as in the scan's `.txt` header, in `instrument/scan_environment/scan_control`:

| Path | neaspec header | Meaning |
|---|---|---|
| `scan_region/scan_offset_value_x`, `_y` | Scanner Center Position | Middle of the image, in scanner coordinates |
| `scan_region/scan_range_x`, `_y` | Scan Area | Size of the image in x and y |
| `scan_region/rotation` | Rotation | Rotation of the scan around the middle of the image, in degrees. Signed: a positive angle turns counterclockwise (x to the right, y up). It does not change the centre: a point of the image at (x, y) from the centre is at centre + R(rotation)·(x, y) on the scanner. The angle is taken from the `.gsf` files (`Neaspec_Angle`) when there are any, because the `.txt` header rounds it to whole degrees: a line scan at 8.3768° has `+8` in its `.txt`. The attribute `neaspec_name` says which one was used (`Neaspec_Angle` or `Rotation`); the header's value stays in `neaspec_parameters/Rotation`. |
| `mesh_scan/scan_points_x`, `_y` | Pixel Area | Number of pixels |

The file holds no pixel positions, so viewers show pixel numbers on the axes. For an unrotated scan, the image goes from centre - size/2 to centre + size/2 (example in section 4).

**Orientation:** row 0 is the lowest scanner y. In matplotlib, use `origin="lower"`.

### 2.5 Point: `/nanoftir_NNN`

| Path | Shape | Contents |
|---|---|---|
| `definition` | | `NXnanoftir`, see `NXnanoftir.nxdl.xml` |
| `title`, `experiment_description` | | Both hold the description from the export header |
| `start_time`, `project` | | From the export header |
| `measurement_type` | | `point`, `line scan` (section 2.6) or `hyperspectral scan` (section 2.7) |
| `related_scan` | | Path of the scan the spectrum belongs to, e.g. `/scan_001`, found from the headers (section 3.3). Missing if no scan fits. |
| `instrument/scanner_x/value`, `scanner_y/value` | | Tip position in scanner coordinates, in um |
| **`interferogram/`** | | Raw data, from the `Interferograms.txt` file |
| `OnA`, `OnP` | `[run, mirror position]` | Optical channels, n = 0 to 5 |
| `Z` | `[run, mirror position]` | Tip height during the run, in m |
| `run` | `[run]` | Run number, from 0 |
| `mirror_position` | `[run, mirror position]` | Measured mirror position, in m. Every run has its own axis. |
| **`spectrum/`** | | Fourier transform calculated by the neaspec software, from the `Spectra.txt` file |
| `OnA`, `OnP` | `[wavenumber]` | Optical channels |
| `wavenumber` | `[wavenumber]` | In 1/cm |
| **`normalized_spectrum/`** | | From the `NORM` file |
| `OnA`, `OnP` | `[wavenumber]` | Amplitude ratio and phase difference to the reference |
| `wavenumber` | `[wavenumber]` | In 1/cm |
| **`fourier_transform/`** | | Wavenumber scaling and number of averages from the header |
| **`normalization/`** | | Name, time and folder of the reference: `reference_name`, `reference_start_time`, `reference_folder`. The data of the reference is never stored. |

The optical path difference is 2 x `mirror_position`. It is not stored.

**Missing parts:** the structure is the same whether you give one, two or all three files. A part whose file is missing is still there, but empty:

| | Part is there | Part is missing |
|---|---|---|
| Attribute `available` of the group | `True` | `False` |
| Arrays, e.g. `spectrum/O2A` | `[1200]` | `[0]`, length 0 |
| Interferogram arrays | `[16, 600]` | `[0, 600]`: no runs |
| Texts, e.g. `normalization/reference_name` | the text | empty text |

`fourier_transform` and `normalization` have the attribute `available` too. Length 0 was chosen instead of NaN because the number of runs or wavenumbers is not known without the file, and because NaN already marks rows that are missing in a table. The channels of an empty part are those of the file that was given.

```python
if entry["spectrum"].attrs["available"]:
    ...
```

In the example session, each point has 16 runs with 600 mirror positions and 1200 wavenumbers from 0 to 3056.5 1/cm.

### 2.6 Line scan: `/linescan_NNN`

A line scan has the same groups and names as a point, and also uses the definition `NXnanoftir`. The differences:

| Path | Shape | Contents |
|---|---|---|
| `measurement_type` | | `line scan` |
| `interferogram/OnA`, `OnP`, `Z`, `mirror_position` | `[position, run, mirror position]` | One more axis at the front |
| Missing parts | `[position, 0, mirror position]` and `[position, 0]` | Empty, as for points |
| `spectrum/OnA`, `OnP` and `normalized_spectrum/OnA`, `OnP` | `[position, wavenumber]` | One spectrum per position |
| `instrument/scanner_x/value`, `scanner_y/value` | | Middle of the line in scanner coordinates, in um |
| `instrument/line` | | `length`, `rotation` and `number_of_positions`, as in the header. At rotation 0 the line runs along x, from middle - length/2 to middle + length/2. The rotation turns it around its middle, counterclockwise for a positive angle, as for scans: the ends are at middle ± R(rotation)·(length/2, 0). When the line scan has `.gsf` maps, the rotation is their more exact `Neaspec_Angle` (see `scan_region/rotation`). |
| `data_afm/`, `data_snom/` | `[position]` | The maps from the `.gsf` files in the same folder, as for a hyperspectral scan: one value per position. The `.gsf` files hold one row; it is stored with the position axis of the line scan. Always there; `available` is `False` if no map was given. |

- **Maps** are processed by neaspec, as those of a hyperspectral scan (section 2.7), and are in the order of the positions.
- **Positions** along the line are not stored. They follow from the length and the number of positions, in the order of the export columns.
- **Wavenumbers** are stored once, after checking that they are the same for all positions.
- **Amplitude 0** in `normalized_spectrum` means that the export has no value there. The phase is 0 at the same places. The zeros are kept, and a comment on the channel points them out.

The example line scan "23+17 ROI_" has 25 positions over 2.501 um, 20 runs, 1024 mirror positions and 2048 wavenumbers.

### 2.7 Hyperspectral scan: `/hyperspectral_NNN`

A hyperspectral scan (`NF HSI`) has the same groups and names as a point, and also uses the definition `NXnanoftir`. The differences:

| Path | Shape | Contents |
|---|---|---|
| `measurement_type` | | `hyperspectral scan` |
| `interferogram/OnA`, `OnP`, `Z`, `mirror_position` | `[row, column, run, mirror position]` | Two more axes at the front |
| `spectrum/OnA`, `OnP` and `normalized_spectrum/OnA`, `OnP` | `[row, column, wavenumber]` | One spectrum per position |
| Missing parts | `[row, column, 0, mirror position]` and `[row, column, 0]` | Empty, as for points |
| `instrument/scan_environment/scan_control` | | Centre, size, rotation and number of positions, with the same names as in a scan (section 2.4) |
| `instrument/scanner_x/value`, `scanner_y/value` | | Middle of the area, in um |
| `data_afm/`, `data_snom/` | `[row, column]` | The maps from the `.gsf` files in the same folder: one value per position. Always there; `available` is `False` if no map was given. |

- **Rows and columns** are those of the export (`Row`, `Column`). They have the same order as the rows and columns of the `.gsf` maps, so row 0 is the lowest scanner y, as in scans.
- **Maps** are stored as given. They are not simple averages of the interferograms: neaspec has already processed them, for example levelled `Z`. `data_afm/M` is the map of the mirror position.
- **Wavenumbers** are stored once, after checking that they are the same for all positions.

The example "sample-name search for measured spot" has 8 x 8 positions on 2.561 x 2.438 um, 16 runs, 512 mirror positions and 1024 wavenumbers from 0 to 1604.3 1/cm. Its channels `O5A` and `O5P` are 0 everywhere in the export.

To get the spectrum at one position, or a map at one wavenumber:

```python
s = f["hyperspectral_001/normalized_spectrum"]
k = s["wavenumber"][()]
spectrum = s["O2A"][3, 5]                          # row 3, column 5
image = s["O2A"][:, :, abs(k - 1000).argmin()]     # nearest to 1000 1/cm
```

### 2.8 Measurement parameters

Scans, points, line scans and hyperspectral scans store the parameters in two places.

`instrument` holds the main ones under NeXus names:

| Group in `instrument` | Contents |
|---|---|
| `software` | `version`: version of the neaspec software |
| `source` | Laser source and target wavelength, if filled in. For QCL scans neaspec gives the wavelength in 1/cm, and it is stored that way. |
| `detector` | Detector, integration time (`count_time`) |
| `interferometer` | Mirror centre and travel |
| `cantilever` | Tip frequency, drive and tapping amplitude, Q factor, tip potential, M1A scaling |
| `feedback` | Setpoint, P, I and D values |
| `lockin_amplifier` | Demodulation mode, modulation frequency, amplitude and offset (`modulation_bias`) |

`neaspec_parameters` holds every filled-in header line under its neaspec name. Its `header_text` is the complete header as plain text. The headers of the `Spectra.txt` and `NORM` files are in `fourier_transform/header_text` and `normalization/header_text`.

`source_files` holds the names and SHA-256 checksums of the input files. For a scan given as its `.txt` alone, that is only the `.txt` file.

## 3. What the converter does

### 3.1 Running it

```
pip install h5py numpy pillow matplotlib pytest

python neasnom_nexus.py "/path/to/session folder" -o converted/session.nxs --timezone Europe/Vienna --overview-pixel-size 0.2476
```

Instead of a session folder, you can also give:

- the folder of one scan, point, line scan or hyperspectral scan
- one or more single files:

| File | What is stored |
|---|---|
| `Interferograms.txt` | Only the interferograms; the other parts are empty (section 2.5) |
| `Spectra.txt` | Only the spectrum; the other parts are empty |
| `NORM ... Spectra.txt` | Only the normalized spectrum; the other parts are empty |
| `.txt` file of a scan | Only the scan, with the `.gsf` images from the same folder |
| one `.gsf` image | Only that image, as `/scan_001` |
| several `.gsf` images of one scan | Only these images, in one `/scan_001` |
| `.gsf` image(s) + the `.txt` of the scan | Only these images, with all scan parameters |
| overview `.png` | Only the picture |

The measurement parameters from the file header are always stored with the data.

```
python neasnom_nexus.py "/path/to/2025-02-01 210855 NF S ... s3-bright Spectra.txt" -o s3-bright.nxs --timezone Europe/Vienna
```

**Single `.gsf` images:** the header of a `.gsf` file holds only the pixels, size, corner position and angle of the scan. The size is stored in m, as in that header. The centre is not in it and is not calculated; the corner is in `neaspec_parameters` as `XOffset` and `YOffset`. The channel, date and description are taken from the file name, and `start_time` and `experiment_description` carry the comment "from the file name". Laser, tip and detector settings are only in the scan's `.txt` file, so they are missing unless you give that file too. The converter prints a note about this and does not read the `.txt` by itself. The file name must end with the channel name, as in the neaspec download (`... O1A raw.gsf`).

Other files in the same folder are not added, except for the images of a scan given as `.txt` alone. Several files with the same date and description become one entry.

| Option | Meaning | Default |
|---|---|---|
| `-o`, `--output` | File to write. **An existing file with this name is replaced.** | Name of the folder or first file + `.nxs`, in the current directory |
| `--user` | Name of the operator | Not stored |
| `--timezone` | Time zone of the microscope computer | Times without UTC offset, which the NeXus validator rejects |
| `--overview-pixel-size` | um per pixel, read from the ruler in the picture | Empty |
| `--demo FILE` | Write a file with simulated data instead | |

### 3.2 Expected input

```
session folder/
├── *.png                                    overview picture(s)
├── 2025-02-01 204401 WL .../                scan folder
│   ├── ....txt                              header with the parameters
│   └── ... O3A raw.gsf, ... Z C.gsf, ...    one file per channel
└── 2025-02-01 210211 NF S .../              point folder; NF LS: line scan; NF HSI: hyperspectral scan
    ├── ... Interferograms.txt
    ├── ... Spectra.txt                      at least one of these three files
    ├── ... NORM ... Spectra.txt
    └── ... O2A.gsf, ... Z.gsf, ...          maps, line scans and hyperspectral scans only
```

The converter recognizes folders by their contents, not by `WL`, `NF S`, `NF LS` or `NF HSI` in the name. The header says whether a measurement is a point, a line scan or a hyperspectral scan. The `.gsf` images in a line scan or hyperspectral folder are recognized as its maps by their date (in the file name) and number of pixels, so they do not become a scan of their own. Whether a table holds interferograms or spectra is read from its column names, so renamed files work too. A normalized spectrum is recognized by `NORM` in the file name, or in renamed files by the `Reference` line in the header. Any other folder is skipped with a message.

**Folders of 2D scans**, such as PsHet scans with a QCL: every scan in the session folder becomes its own entry (`/scan_001`, `/scan_002`, ...), with all its `.gsf` images and parameters. The kind of scan is read from the `Scan` line in the `.txt`. A session may hold only scans, or scans together with points and line scans. Images without a `.txt` are stored too, as described in 3.1. The converter prints one line for each scan:

```
scan_001: 2D (PsHet), 960 1/cm, 52 images: sample-name-vacuum_960cm-1
```

These files are not used: `.gwy`, `.html` and the `Images` folder. For the example session, the 52 `.gwy` channels were identical to the `.gsf` files.

### 3.3 Steps

1. **Overview:** stores every `.png` in the session folder. If there is none, the overview entry is empty.
2. **Scans:** reads the header and all `.gsf` channels, and checks that each image has the size given in the header.
3. **Points and line scans:** reads the interferograms, if present, and sorts them into `[run, mirror position]`, for line scans `[position, run, mirror position]`. Adds the spectra and normalized spectra, after checking that date, position and pixel area are the same in all files. Missing rows, for example from an interrupted line scan, are stored as NaN and reported.
4. **Links:**
   - Point or line to scan: see below.
   - Reference: a measurement whose date and time match the `Reference` line of a `NORM` file is not stored. The normalized measurements keep its name and time from that line and, if it is in the session folder, the name of its folder.
   - Scan to overview: the last overview picture by file name.
5. **Writing:** writes to a temporary `.part` file and renames it at the end, so a failed run does not damage an earlier file.

The raw folder is only read, never changed.

**How a spectrum is linked to its scan:** the neaspec headers do not name the scan, so the converter compares header lines. The link goes to the last scan for which all of this is true:

| Header line | Condition |
|---|---|
| `Date` | The scan started before the spectrum |
| `Project` | The same in both |
| `Scanner Center Position`, `Scan Area`, `Rotation` | The position of the spectrum lies in the scan area. For a line scan or hyperspectral scan, its middle counts. |

Only the link is stored, no calculated positions. Special cases:

- **Several scans fit:** the last one is used, and a message says so.
- **No scan fits:** no link is stored, and a message says so.
- **Rotated scans:** the position is turned into the scan by R(-rotation)·(position - centre), with the signed rotation (positive is counterclockwise), and then compared with the scan area. The rotation is the one stored, from the `.gsf` files if they give it.
- **Scans given as `.gsf` without their `.txt`** are not considered, because their centre is not known.
- The scan and the spectrum must be converted together, for example as one session folder.

### 3.4 Changes to the data

- **Number format:** text values are stored as 32-bit floats where this gives back exactly the same decimal number, otherwise as 64-bit.
- **Compression:** arrays are compressed without loss.
- **Dates** are read as month/day/year and stored in ISO format, e.g. `2025-02-01T21:02:11+01:00`.
- **Units:** `µm` is written as `um`, `°` as `deg`, `%` as `percent` and `cm⁻¹` as `1/cm`.

The sample name, the use of a measurement (sample or reference), and the vendor and model of the microscope are not stored, because the neaspec header does not state them. The example files usually name the sample in `experiment_description`.

**Added by the converter**, because it is not in the neaspec files:

- the unit `rad` for phases without a unit
- `experiment_technique` (`SNOM`) in scans
- links between entries, file checksums, and the NeXus names and attributes

### 3.5 What was checked

For the example session (values compared with version 0.15):

- All values in the 33 text tables, the 52 scan channels and the overview picture match the raw files.
- The scan orientation fits the point names: points called "bright" lie on brighter areas of `O2A` than points called "dark".
- All 11 `NORM` files are the spectrum divided by one common Si reference. Point s1 has an additional phase slope that the other ten do not have.

For the line scan "23+17 ROI_" (values compared with version 0.4):

- All values in the interferogram and `NORM` tables match the raw files.
- The order of positions is the same in the interferograms and the `NORM` spectra. This was checked once with a separate Fourier transform, which is not part of the converter.

For the QCL scan "sample-name-vacuum_960cm-1" (version 0.7): the session folder is recognized as one PsHet scan. The 14 of its 52 images that were compared match the raw files.

For the session "2023-06-03 3251" with the hyperspectral scan (version 0.16):

- All values in the three tables, the 14 maps, the 52 white-light images and the overview picture match the raw files.
- Rows and columns of the tables and of the `.gsf` maps have the same order: the averaged O2, O3 and O4 amplitudes agree best with the maps without any flip or swap (correlation 0.72 to 0.87).
- The comparison with the white-light scan, measured 5 hours earlier, did not show whether row 0 is really the lowest scanner y. This is taken over from the scans.

To repeat the comparison, see section 6.

## 4. Reading a file

```python
import h5py
import matplotlib.pyplot as plt

with h5py.File("converted/session.nxs") as f:
    # Scan image with the point on it
    scan, point = f["scan_001/data_snom"], f["nanoftir_001"]
    region = f["scan_001/instrument/scan_environment/scan_control/scan_region"]
    x, y = region["scan_offset_value_x"][()], region["scan_offset_value_y"][()]    # middle
    w, h = region["scan_range_x"][()], region["scan_range_y"][()]                  # size
    plt.imshow(scan["O2A"][()], origin="lower", cmap="gray",
               extent=(x - w / 2, x + w / 2, y - h / 2, y + h / 2))    # for rotation 0
    plt.plot(point["instrument/scanner_x/value"][()], point["instrument/scanner_y/value"][()], "o")

    # Normalized spectrum
    s = point["normalized_spectrum"]
    if s.attrs["available"]:
        plt.figure()
        plt.plot(s["wavenumber"][()], s["O2A"][()])
        plt.xlim(650, 1750)

    # Line scan (in a file that has one)
    if "linescan_001" in f:
        s = f["linescan_001/normalized_spectrum"]
        plt.figure()
        plt.pcolormesh(s["wavenumber"][()], range(len(s["O2A"])), s["O2A"][()])    # position number

    # Text fields and units
    print(point["title"].asstr()[()], s["wavenumber"].attrs["units"])
plt.show()
```

`plot_session.py` makes a preview figure of a whole session, and one figure for each line scan and hyperspectral scan. If there are only scans, it shows topography, amplitude and phase of each scan. With points and several scans, the scans are in a second figure, `... scans.png`. For files made from interferograms alone, it plots the interferograms. Points, line scans and hyperspectral areas are marked on the scan they are linked to. A rotated scan is drawn in its own frame around its centre (axes "along the scan"), and the marks are turned into it.

## 5. Limitations

### Not supported yet

- **Adding to an existing file.** Convert the whole session again.

### Incomplete

- **References:** only name, time and folder of a reference are stored, never its data. A reference is recognized only if a `NORM` file in the same conversion names it. If you convert the folder of a reference on its own, it is stored like any other point.
- **Overview picture:** its pixel size must be entered by hand, and its position in scanner coordinates is unknown. The scan area therefore cannot be marked in it.
- **Single files:** a spectrum file alone gives no mirror positions or tip height, and an interferogram file alone gives no spectrum. These parts are empty. The link to the scan is set only if both are converted together. A single `.gsf` image has no laser, tip or detector settings. Its centre is missing too, unless you also give the `.txt`.
- **Checksums:** a scan given as its `.txt` alone stores the checksum of that file, not of the `.gsf` files. The short `.gsf` headers are kept only for images without a `.txt`.

### Missing in the neaspec exports

- **The scan a spectrum belongs to.** The link is found from date, project and position (section 3.3), so it can be wrong, for example if the same area was scanned twice and the points were set in the first scan.
- **Some maps of the hyperspectral scan:** O0, O1 and M2 to M5 are only in the `Images` folder as pictures, not as `.gsf`, so they are not stored as maps. O0 and O1 are in the interferograms and spectra.
- **Units** of the optical and mechanical amplitudes. They are stored with an empty unit and a note.
- **Apodization window** of the Fourier transform. It is not stored.
- **Laser source and target wavelength** are empty in the example session, so they are missing in the file too.

### Take care when evaluating

- **Phase of normalized spectra:** it can contain a slope that is linear in wavenumber and differs between points. Correct for it before comparing phases.
- **Spectral range:** the wavenumber axis starts at 0, but the light source covers only part of it. In the normalized spectra of the example session, noise is low between about 650 and 2000 1/cm and rises strongly below that range and more gradually above it.
- **Drift:** points use the position in the export. Sample drift between scan and point is not corrected.
- **Image orientation:** the pictures that neaspec saves in the `Images` folder show the first data row at the top. This converter treats that row as the lowest scanner y, so previews with y pointing up are upside down compared with those pictures. In the example session, only this reading puts the "bright" points on bright grains and the "dark" points on dark grains in O2A.

### Tested only on a few data sets

The converter was tested with one real session (neaspec software 2.1.12235.0), one real session with a single QCL scan (same software), one real line scan (2.1.10902.0), one real session with a hyperspectral scan (2.1.10719.0) and simulated data. Not tested:

- rotated scans and rotated hyperspectral scans (simulated scans only)
- incomplete hyperspectral scans
- renamed `NORM` and `Spectra.txt` files from other software versions
- line scans with a `Spectra.txt` file that is not normalized
- interrupted scans, and real interrupted line scans
- real sessions with several scans (tested with simulated data and copies of one scan), and sessions with several overview pictures
- real sessions that contain their reference, whose data is then left out (tested with simulated data only)
- exports with day/month/year dates, which would be read wrongly or stop with an error

### NeXus status

- `NXsnom` (scans) and `NXnanoftir` (points, line scans and hyperspectral scans) are our own drafts, not official NeXus definitions. General NeXus tools can open the entries but do not know these definitions. Tools that look for `NXafm` do not recognize the scans.
- The validator (`pynx validate --ignore-undocumented`, pynxtools 0.17.1) accepts all entries. It needs `NXsnom.nxdl.xml` and `NXnanoftir.nxdl.xml` among its definitions, and times with a UTC offset (`--timezone`).
- `NXafm`, the official AFM definition, is not used because it allows only `AFM` as the technique and requires vendor and model fields that the neaspec header does not contain.
- The format can still change. Check `format_version` when reading files in scripts.

## 6. Running the tests

The tests use small simulated files in a temporary folder. They do not change the raw data or the files in `converted/`. They need Python with `h5py`, `numpy`, `pillow` and `pytest`. From the folder of the repository:

```
pip install -r requirements.txt
python -m pytest
```

The expected result is `33 passed, 1 skipped`. The skipped test compares every value of a converted session with its raw files. To run it too, give the raw session folder:

```
NEASPEC_SESSION="/path/to/2025-02-01 6235 sample-name-nanoFTIR" python -m pytest
```

The expected result is then `34 passed`. This comparison supports sessions with one overview picture and one `.txt` in each scan folder.
