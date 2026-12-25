"""Plot panel of the NeXus browser: an image on top and a line plot below, in the style of the SnowDrift step scan app.

What is shown depends on the selected field (a group shows its default signal):

- 1D field, e.g. a spectrum: the line plot, against its axis (wavenumber, ...). For the spectra of point
  measurements (nanoFTIR) the image shows the scan they were measured on (their related_scan), with a dot at
  every position in the colour of its curve. The channel of that scan is chosen in the image sidebar.
  The image of a rotated scan is shown in its own frame, so the positions are turned into it (see to_scan_frame).
- 2D field: the image. A click on it chooses a row, which the line plot shows. Scan images have
  their axes in µm, with y pointing up (row 0 is the lowest scanner y).
- 3D or 4D field of a hyperspectral scan: the image is the map, averaged over the other axes.
  A click on a pixel shows its spectrum or its interferograms.
- The overview picture: the image, as the picture was taken.

Several selected items (Ctrl/⌘- or Shift-click in the content tree): the image shows the current one,
the line plot the same row or pixel of all of them, with a legend, e.g. the spectra of several nanoFTIR
entries. Items with another x axis, unit or number of axes are left out, as the title says.

Image: mouse wheel zooms, dragging moves, double-click shows everything again, the arrow keys move the
chosen row or pixel. Right-click for the colormap.

Sidebar of the image, as in the step scan app:
- Channel: the same choice as in the sidebar of the line plot; for the scan of spectra, its own channel.
- Image correction: line levelling (subtract the median of every row) and plane levelling (subtract a
  fitted plane). They change what is shown, and the rows of a 2D field taken from it; the file is not changed.
- Colormap and colour scale: the colormap of this kind of channel, the limits of the colour scale, and
  leaving out the extreme 1 %.

Sidebar of the line plot, as in the step scan app: the channel (and the data group) to plot when an
entry or a data group is selected, the axis limits, and the colours of several curves.
"""
import math
import os
import warnings

import h5py
import numpy as np
from qtpy import API_NAME
from qtpy.QtCore import QLocale, QPoint, QPointF, QRectF, QSize, Qt, Signal
from qtpy.QtGui import (QBrush, QColor, QIcon, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap,
                        QPolygonF, QRegion)
from qtpy.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout, QHBoxLayout,
                            QLabel, QMenu, QPushButton, QSizePolicy, QSplitter, QToolButton, QVBoxLayout, QWidget)

os.environ.setdefault("PYQTGRAPH_QT_LIB", API_NAME)  # the same Qt binding as qtpy
try:
    import pyqtgraph as pg
except ImportError:
    pg = None

# Colormaps as in the step scan app: amplitudes, phases and everything else.
DEFAULT_COLORMAPS = {"amplitude": "blackbody", "phase": "seismic", "other": "gray"}
COLORMAPS = ("gray", "blackbody", "inferno", "magma", "viridis", "cividis", "seismic", "coolwarm", "twilight")
# matplotlib names for the colormaps, when the cmap package is not installed
MATPLOTLIB_NAMES = {"blackbody": "afmhot"}
CURVE_COLORS = ("#f97316", "#22c55e", "#e11d48", "#a855f7", "#eab308",
                "#14b8a6", "#ec4899", "#84cc16", "#38bdf8", "#94a3b8")
UNIT_TEXT = {"um": "µm", "1/cm": "cm⁻¹", "deg": "°", "percent": "%"}
MAX_VALUES = 200_000_000  # larger fields are not read
DISTINCT_COLORS = "Distinct colors"
CURVE_COLORMAPS = (DISTINCT_COLORS, "viridis", "plasma", "inferno", "magma", "cividis", "turbo", "coolwarm", "twilight")
# Fields of a data group that are axes or describe it, not channels to plot
NOT_CHANNELS = {"wavenumber", "mirror_position", "run", "pixel_size", "scanner_center"}
_luts = {}

# Style of the sidebar and its popups, added to the theme (same fields as vs_theme.STYLE)
PLOT_STYLE = """
#plotSidebar { background: %(panel)s; border: 1px solid %(border)s; border-radius: 6px; }
#plotSidebar QToolButton { border: 1px solid %(field_border)s; border-radius: 3px; background: transparent; }
#plotSidebar QToolButton:hover { background: %(hover)s; border-color: %(accent)s; }
#plotSidebar QToolButton:disabled { border-color: %(border)s; }
#plotSidebar QToolButton:checked { background: %(selection)s; border-color: %(accent)s; }
#popupTool { border: 1px solid transparent; border-radius: 4px; padding: 2px 8px; background: transparent;
    color: %(text)s; text-align: left; }
#popupTool:hover { background: %(hover)s; }
#popupTool:checked { background: %(selection)s; border-color: %(accent)s; color: %(selection_text)s; }
QComboBox { background: %(field)s; border: 1px solid %(field_border)s; padding: 3px 6px; }
QComboBox:hover, QComboBox:focus { border-color: %(accent)s; }
QComboBox:disabled { background: %(frame)s; border-color: %(border)s; }
QComboBox::drop-down { border: none; width: 18px; }
QComboBox::down-arrow { image: url("%(icons)s/down.svg"); width: 9px; height: 9px; }
QComboBox QAbstractItemView { background: %(panel)s; border: 1px solid %(border)s; outline: none;
    selection-background-color: %(selection)s; selection-color: %(selection_text)s; }
QCheckBox { spacing: 6px; background: transparent; }
QCheckBox::indicator { width: 13px; height: 13px; border: 1px solid %(field_border)s; background: %(field)s; }
QCheckBox::indicator:hover { border-color: %(accent)s; }
QCheckBox::indicator:checked { background: %(accent)s; border-color: %(accent)s; image: url("%(icons)s/check.svg"); }
"""


def text(value):
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def unit_text(unit):
    return UNIT_TEXT.get(unit, unit)


def event_position(event):
    """Mouse position of an event as QPointF (Qt 6: position(), Qt 5: localPos())."""
    return event.position() if hasattr(event, "position") else event.localPos()


def channel_kind(name):
    """'amplitude' for channels like O2A, 'phase' for O2P, 'other' for Z and the rest."""
    base = name.removesuffix("_backward")
    if len(base) >= 2 and base[-2].isdigit():
        return {"A": "amplitude", "P": "phase"}.get(base[-1], "other")
    return "other"


def colormap_lut(name):
    """256 x 3 colours of a colormap."""
    if name not in _luts:
        positions = np.linspace(0.0, 1.0, 256)
        try:
            from cmap import Colormap

            samples = np.asarray(Colormap(name)(positions), dtype=float)
        except Exception:  # cmap missing, or a name it does not know
            import matplotlib

            samples = np.asarray(matplotlib.colormaps[MATPLOTLIB_NAMES.get(name, name)](positions), dtype=float)
        _luts[name] = (samples[:, :3] * 255).astype(np.uint8)
    return _luts[name]


def colormap_colors(name, count):
    """count colours (hex) spread evenly over a colormap."""
    lut = colormap_lut(name)
    positions = np.linspace(0, 255, count).round().astype(int) if count > 1 else [128]
    return [QColor(*(int(c) for c in lut[i])).name() for i in positions]


# -- reading

def data_choices(h, item_path):
    """({name: path} of the data groups to choose from, the default one) for an entry or a data group.

    None for a field: then the field itself is plotted. Data groups without data (available = False) are left out.
    """
    item = h[item_path]
    if isinstance(item, h5py.Dataset):
        return None
    if text(item.attrs.get("NX_class")) == "NXdata":
        return {item.name.split("/")[-1]: item.name}, item.name.split("/")[-1]
    groups = {name: group.name for name, group in item.items()
              if isinstance(group, h5py.Group) and text(group.attrs.get("NX_class")) == "NXdata"
              and text(group.attrs.get("available", True)) != "False"}
    if not groups:
        return None
    default = text(item.attrs.get("default"))
    return groups, default if default in groups else next(iter(groups))


def channel_names(group):
    """(the channels of a data group, its signal): the numeric fields shaped like the signal, without the axes."""
    signal = text(group.attrs.get("signal"))
    shape = group[signal].shape if signal in group else None
    skip = NOT_CHANNELS | set(axis_names(group))
    names = [name for name, field in group.items()
             if isinstance(field, h5py.Dataset) and name not in skip and field.dtype.kind in "iufb"
             and field.ndim >= 1 and (shape is None or field.shape == shape)]
    return names, signal if signal in names else (names[0] if names else "")


def resolve_dataset(h, path):
    """The field to plot for an item: the field itself, the signal of an NXdata group, the default of an entry."""
    item = h[path]
    for _ in range(4):
        if isinstance(item, h5py.Dataset):
            return item
        name = text(item.attrs.get("signal")) if text(item.attrs.get("NX_class")) == "NXdata" else text(item.attrs.get("default"))
        if not name or name not in item:
            return None
        item = item[name]
    return None


def axis_names(group):
    axes = group.attrs.get("axes")
    return [] if axes is None else [text(a) for a in np.atleast_1d(axes)]


def last_axis(ds):
    """(values, name, unit) of the last axis of a field: its NXdata axis, a wavenumber or a mirror position."""
    group, n, own = ds.parent, ds.shape[-1], ds.name.split("/")[-1]
    names = axis_names(group)[-1:]
    names = [a for a in names if a != "."] + ["wavenumber", "mirror_position"]
    for name in names:
        if name == own or name not in group or not isinstance(group[name], h5py.Dataset):
            continue
        axis = group[name]
        if axis.shape == (n,) or axis.shape == ds.shape:
            values, unit = np.asarray(axis[()], dtype=float), text(axis.attrs.get("units"))
            if unit == "m":
                values, unit = values * 1e6, "µm"
            return values, name.replace("_", " ").capitalize(), unit_text(unit)
    return None


def scan_area(entry):
    """(x0, x1, y0, y1) in µm of the scan area of a scan or hyperspectral entry, or None."""
    region = entry.get("instrument/scan_environment/scan_control/scan_region")
    if region is None:
        return None
    try:
        x, y = region["scan_offset_value_x"][()], region["scan_offset_value_y"][()]
        w, h = region["scan_range_x"][()], region["scan_range_y"][()]
    except KeyError:
        return None
    if not (w > 0 and h > 0):
        return None
    return float(x - w / 2), float(x + w / 2), float(y - h / 2), float(y + h / 2)


def read_plot(path, item_path):
    """Everything the plot panel needs for one item, as a dict, or a message why there is nothing to plot."""
    with h5py.File(path, "r") as h:
        ds = resolve_dataset(h, item_path)
        if ds is None:
            return {"message": "Select a field with numbers, a data group or an entry"}
        name = ds.name.split("/")[-1]
        if ds.dtype.kind not in "iufb" or ds.ndim == 0:
            return {"message": f"{name}: nothing to plot"}
        if ds.size == 0:
            return {"message": f"{name} is empty"}
        if ds.size > MAX_VALUES:
            return {"message": f"{name} is too large to plot ({ds.size:,} values)"}
        entry = h[ds.name.split("/")[1]]
        unit = text(ds.attrs.get("units"))
        rgb = ds.ndim == 3 and ds.shape[-1] in (3, 4) and ds.dtype == np.uint8
        values = ds[()] if rgb else np.asarray(ds[()], dtype=float)
        if unit == "m":
            values, unit = values * 1e9, "nm"
        plot = {"name": name, "path": ds.name, "values": values, "unit": unit_text(unit), "rgb": rgb,
                "kind": channel_kind(name), "axes": axis_names(ds.parent)}
        if rgb:
            size = ds.parent.get("pixel_size")
            pixel = float(size[()]) if size is not None and size.shape == () else None
            plot["pixel_size"] = pixel
            return plot
        plot["x_axis"] = last_axis(ds)
        if entry.name[1:].startswith(("scan_", "hyperspectral_")) and ds.ndim >= 2:
            plot["area"] = scan_area(entry)
            plot["rotation"] = scan_rotation(entry)
        plot.update(point_position(entry))
        plot.update(spectrum_positions(entry))
        return plot


def point_position(entry):
    """For a point measurement (a nanoFTIR spectrum): {"position": (x, y) in µm, "related_scan": path}."""
    kind = entry.get("measurement_type")
    if not isinstance(kind, h5py.Dataset) or text(kind[()]) != "point":
        return {}
    try:
        x, y = (float(entry[f"instrument/scanner_{axis}/value"][()]) for axis in "xy")
    except (KeyError, TypeError, ValueError):
        return {}
    related = entry.get("related_scan")
    related = text(related[()]) if isinstance(related, h5py.Dataset) else ""
    return {"position": (x, y), "related_scan": related}


def micrometres(field):
    """A length field in µm."""
    unit = text(field.attrs.get("units"))
    return float(field[()]) * {"m": 1e6, "mm": 1e3, "nm": 1e-3}.get(unit, 1.0)


def spectrum_positions(entry):
    """For a line scan or a hyperspectral scan: {"positions": array of the scanner (x, y) in µm of each of its
    spectra, [position, 2] for a line and [row, column, 2] for an area, "spacing": µm between neighbours,
    "related_scan": path}.

    As stored by the converter: at rotation 0 a line runs along x, from middle - length/2 to middle + length/2,
    and an area is centred on its offset, row 0 at the lowest y. The rotation (signed, counterclockwise positive)
    turns them around their middle. Each spectrum is at the middle of its pixel."""
    kind = entry.get("measurement_type")
    kind = text(kind[()]) if isinstance(kind, h5py.Dataset) else ""
    if kind not in ("line scan", "hyperspectral scan"):
        return {}
    try:
        if kind == "line scan":
            line = entry["instrument/line"]
            middle = [float(entry[f"instrument/scanner_{axis}/value"][()]) for axis in "xy"]
            n, length = int(line["number_of_positions"][()]), micrometres(line["length"])
            rotation = float(line["rotation"][()]) if "rotation" in line else 0.0
            along = ((np.arange(n) + 0.5) / n - 0.5) * length
            offsets = np.stack([along, np.zeros(n)], axis=-1)
            spacing = length / n
        else:
            area = scan_area(entry)
            mesh = entry["instrument/scan_environment/scan_control/mesh_scan"]
            columns, rows = (int(mesh[f"scan_points_{axis}"][()]) for axis in "xy")
            if area is None or rows < 1 or columns < 1:
                return {}
            middle = [(area[0] + area[1]) / 2, (area[2] + area[3]) / 2]
            width, height = area[1] - area[0], area[3] - area[2]
            rotation = scan_rotation(entry)
            u = ((np.arange(columns) + 0.5) / columns - 0.5) * width
            v = ((np.arange(rows) + 0.5) / rows - 0.5) * height
            offsets = np.stack(np.meshgrid(u, v), axis=-1)  # [row, column, (x, y)]
            spacing = min(width / columns, height / rows)
    except (KeyError, TypeError, ValueError):
        return {}
    a = math.radians(rotation)
    turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    positions = np.asarray(middle) + offsets @ turn.T
    related = entry.get("related_scan")
    related = text(related[()]) if isinstance(related, h5py.Dataset) else ""
    return {"positions": positions, "spacing": float(spacing), "related_scan": related}


def spectra_at_positions(data):
    """Does a field hold one spectrum (or interferogram) per position of its line or area?"""
    positions = data.get("positions")
    if positions is None:
        return False
    lead = positions.shape[:-1]
    values = data["values"]
    return values.ndim > len(lead) and values.shape[:len(lead)] == lead


def on_scan(data):
    """Can a field be shown as positions on the scan it was measured on?"""
    if not data or "message" in data or not data.get("related_scan"):
        return False
    return bool(data.get("position") and data["values"].ndim == 1) or spectra_at_positions(data)


def middle_index(data):
    """The position in the middle of a line or area."""
    return tuple(n // 2 for n in data["positions"].shape[:-1])


def position_text(data, index):
    x, y = data["positions"][index]
    where = f"position {index[0]}" if len(index) == 1 else f"pixel row {index[0]}, column {index[1]}"
    return f"{where} (x = {x:.3f}, y = {y:.3f} µm)"


def curves_at(data, index):
    """The curves of an item at one position of its line or area, as curves_of."""
    part = data["values"][index]
    x, x_label, x_unit = x_values(data, np.arange(part.shape[-1]), index)
    return several(part, x, x_label, x_unit, position_text(data, index))


def to_scan_frame(position, area, rotation):
    """A position in scanner coordinates, in the frame of a scan image, which is shown unrotated.

    The scan's rotation (degrees, signed: positive is counterclockwise) turns the scan around its centre,
    the scan offset: a point of the scan image is at centre + R(rotation) · (point - centre) on the scanner.
    The way back, for a measured position: centre + R(-rotation) · (position - centre).
    """
    if not rotation:
        return position
    cx, cy = (area[0] + area[1]) / 2, (area[2] + area[3]) / 2
    angle = -math.radians(rotation)
    dx, dy = position[0] - cx, position[1] - cy
    return (cx + dx * math.cos(angle) - dy * math.sin(angle),
            cy + dx * math.sin(angle) + dy * math.cos(angle))


def scan_rotation(entry):
    rotation = entry.get("instrument/scan_environment/scan_control/scan_region/rotation")
    try:
        return float(rotation[()]) if rotation is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


# -- image

class ImagePanel(QWidget):
    """An image with axes and a colorbar, drawn as the image preview of the step scan app."""

    pixel_selected = Signal(int, int)  # row, column
    marker_clicked = Signal(object)  # the key of a marker that can be chosen
    marker_step = Signal(int, int)  # arrow keys over the markers: rows up, columns right

    def __init__(self, parent=None):
        super().__init__(parent)
        self.colors = {"editor": "#1e1e1e", "text": "#f1f1f1", "muted": "#a0a0a0", "axis": "#b0b0b0",
                       "border": "#3f3f46", "accent": "#007acc"}
        self.values = None  # 2D, for the colours; None for a colour picture
        self.qimage = None
        self.extent = (0.0, 1.0, 0.0, 1.0)  # outer edges of the pixels
        self.view = list(self.extent)
        self.labels = ("", "")
        self.title = ""
        self.unit = ""
        self.equal_aspect = False
        self.y_down = False
        self.mode = None  # "row", "pixel" or None: what a click chooses
        self.selection = None
        self.kind = "other"
        self.colormaps = dict(DEFAULT_COLORMAPS)
        self.clip = False
        self.range = None  # the colour scale shown
        self.manual_range = None  # set in the colormap popup; None: from the data
        self.markers = []  # positions of spectra, in data coordinates: see draw_markers
        self.message = "Select a field to plot"
        self.hover = ""
        self._press = None
        self._dragged = False
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(240, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_theme(self, colors):
        self.colors = colors
        self.update()

    def clear(self, message):
        self.values = self.qimage = self.range = self.selection = self.mode = None
        self.message, self.title, self.hover, self.markers = message, "", "", []
        self.update()

    def set_markers(self, markers):
        self.markers = list(markers)
        self.update()

    def set_manual_range(self, limits):
        """Fix the colour scale at (low, high), or None to take it from the data again."""
        self.manual_range = None if limits is None else (float(limits[0]), float(limits[1]))
        if self.values is not None:
            self.rebuild()

    def set_clip(self, clip):
        self.clip, self.manual_range = clip, None
        if self.values is not None:
            self.rebuild()

    def set_image(self, values, extent, labels, title, unit="", kind="other", equal_aspect=False,
                  y_down=False, mode=None, selection=None, rgb=False):
        same_frame = (self.qimage is not None and self.extent == extent and self.values is not None and not rgb
                      and values.shape[:2] == self.values.shape[:2])
        if not (same_frame and title == self.title):  # other data: the colour scale from it again
            self.manual_range = None
        self.values = None if rgb else values
        self.extent, self.labels, self.title, self.unit = extent, labels, title, unit
        self.kind, self.equal_aspect, self.y_down, self.mode = kind, equal_aspect, y_down, mode
        self.message, self.hover = "", ""
        if not same_frame:  # a new picture: show all of it; the same frame keeps the zoom, to compare
            self.view = list(extent)
            self.selection = selection
        elif self.selection is None or mode != ("row" if len(self.selection) == 1 else "pixel"):
            self.selection = selection
        if rgb:
            picture = np.ascontiguousarray(values if values.shape[-1] == 4 else
                                           np.dstack([values, np.full(values.shape[:2], 255, np.uint8)]))
            h, w = picture.shape[:2]
            self.qimage = QImage(picture.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
            self.range = None
            self.update()
        else:
            self.rebuild()

    def rebuild(self):
        """Colour the values with the colormap of their kind of channel."""
        finite = self.values[np.isfinite(self.values)]
        if finite.size == 0:
            self.clear(f"{self.title}: no values")
            return
        if self.manual_range is not None:
            low, high = self.manual_range
        else:
            low, high = np.percentile(finite, (1, 99)) if self.clip else (finite.min(), finite.max())
        self.range = (float(low), float(high))
        lut = colormap_lut(self.colormaps[self.kind])
        if high > low:
            index = np.clip((np.nan_to_num(self.values, nan=low) - low) / (high - low) * 255, 0, 255).astype(np.intp)
        else:
            index = np.zeros(self.values.shape, dtype=np.intp)
        rows = index if self.y_down else index[::-1]  # the top row of the picture comes first
        h, w = rows.shape
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = lut[rows]
        rgba[..., 3] = np.where(np.isnan(self.values if self.y_down else self.values[::-1]), 0, 255)
        self.qimage = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self.update()

    def set_selection(self, selection):
        self.selection = selection
        self.update()

    # -- coordinates
    def canvas_rect(self):
        right = 96 if self.range is not None else 20
        available = QRectF(70, 32, max(self.width() - 70 - right, 1), max(self.height() - 32 - 54, 1))
        if not self.equal_aspect:
            return available
        aspect = (self.view[1] - self.view[0]) / (self.view[3] - self.view[2])
        if available.width() / available.height() > aspect:
            width, height = available.height() * aspect, available.height()
        else:
            width, height = available.width(), available.width() / aspect
        return QRectF(available.left() + (available.width() - width) / 2,
                      available.top() + (available.height() - height) / 2, width, height)

    def to_screen(self, x, y):
        c = self.canvas_rect()
        x0, x1, y0, y1 = self.view
        t = (y - y0) / (y1 - y0)
        return QPointF(c.left() + (x - x0) / (x1 - x0) * c.width(),
                       c.top() + t * c.height() if self.y_down else c.bottom() - t * c.height())

    def to_data(self, point):
        c = self.canvas_rect()
        x0, x1, y0, y1 = self.view
        t = (point.y() - c.top()) / c.height()
        return (x0 + (point.x() - c.left()) / c.width() * (x1 - x0),
                y0 + (t if self.y_down else 1 - t) * (y1 - y0))

    def pixel_at(self, point):
        """(row, column) under a screen point, or None outside the image."""
        shape = self.values.shape if self.values is not None else (self.qimage.height(), self.qimage.width())
        row, column = pixel_of(*self.to_data(point), self.extent, shape)
        if self.values is None:  # a picture: row 0 is at the top
            row = shape[0] - 1 - row if not self.y_down else row
        if 0 <= row < shape[0] and 0 <= column < shape[1]:
            return row, column
        return None

    def pixel_rect(self, row, column):
        shape = self.values.shape
        e = self.extent
        dx, dy = (e[1] - e[0]) / shape[1], (e[3] - e[2]) / shape[0]
        a = self.to_screen(e[0] + column * dx, e[2] + row * dy)
        b = self.to_screen(e[0] + (column + 1) * dx, e[2] + (row + 1) * dy)
        return QRectF(a, b).normalized()

    # -- drawing
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(self.colors["editor"]))
        if self.qimage is None:
            painter.setPen(QColor(self.colors["muted"]))
            painter.drawText(QRectF(self.rect()).adjusted(20, 20, -20, -20),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            return
        canvas = self.canvas_rect()
        painter.save()
        painter.setClipRect(canvas)
        e = self.extent
        target = QRectF(self.to_screen(e[0], e[3]), self.to_screen(e[1], e[2])).normalized()
        if self.values is None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(target, self.qimage)
        grid = QColor(255, 255, 255, 34)
        painter.setPen(QPen(grid, 1))
        for i in range(1, 10):
            x = canvas.left() + canvas.width() * i / 10
            y = canvas.top() + canvas.height() * i / 10
            painter.drawLine(QPointF(x, canvas.top()), QPointF(x, canvas.bottom()))
            painter.drawLine(QPointF(canvas.left(), y), QPointF(canvas.right(), y))
        self.draw_selection(painter, canvas)
        self.draw_markers(painter)
        painter.restore()
        self.draw_axes(painter, canvas)
        self.draw_colorbar(painter, canvas)
        # The title may use the width up to the hover text; if it is longer it ends with "…".
        metrics = painter.fontMetrics()
        hover = metrics.horizontalAdvance(self.hover) + 16 if self.hover else 0
        right = canvas.right() + 6 if self.colorbar_label() else self.width() - 12  # not over the colorbar's unit
        width = max(right - canvas.left() - hover, 40)
        painter.setPen(QColor(self.colors["text"]))
        painter.drawText(QRectF(canvas.left(), 6, width, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         metrics.elidedText(self.title, Qt.TextElideMode.ElideRight, int(width)))
        if self.hover:
            painter.setPen(QColor(self.colors["muted"]))
            painter.drawText(QRectF(canvas.left(), 6, self.width() - canvas.left() - 12, 20),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.hover)

    def draw_selection(self, painter, canvas):
        if self.selection is None or self.values is None:
            return
        accent = QColor(self.colors["accent"])
        if len(self.selection) == 1:
            rect = self.pixel_rect(self.selection[0], 0)
            y = rect.center().y()
            painter.setPen(QPen(QColor(0, 0, 0, 120), 3))
            painter.drawLine(QPointF(canvas.left(), y), QPointF(canvas.right(), y))
            painter.setPen(QPen(accent, 1.5))
            painter.drawLine(QPointF(canvas.left(), y), QPointF(canvas.right(), y))
        else:
            rect = self.pixel_rect(*self.selection)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(0, 0, 0, 120), 4))
            painter.drawRect(rect)
            painter.setPen(QPen(accent, 2))
            painter.drawRect(rect)

    def draw_markers(self, painter):
        """The positions of the spectra, as dicts {x, y, color, label, key, spacing}.

        A marker with a colour is a spectrum in the line plot: a dot in the colour of its curve, with a dark and
        a light ring so it shows on any colormap. Without a colour it is another position of a line or area
        (spacing: µm to its neighbours), a small light dot that can be clicked to plot its spectrum."""
        c = self.canvas_rect()
        per_um = c.width() / max(self.view[1] - self.view[0], 1e-12)
        for marker in sorted(self.markers, key=lambda m: m["color"] is not None):
            point = self.to_screen(marker["x"], marker["y"])
            if marker["color"] is None:
                radius = min(3.5, max(1.2, 0.3 * marker.get("spacing", 1.0) * per_um))
                painter.setPen(QPen(QColor(0, 0, 0, 140), 1))
                painter.setBrush(QColor(255, 255, 255, 200))
                painter.drawEllipse(point, radius, radius)
                continue
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(0, 0, 0, 150), 4))
            painter.drawEllipse(point, 5.5, 5.5)
            painter.setPen(QPen(QColor(255, 255, 255, 220), 1.5))
            painter.setBrush(QColor(marker["color"]))
            painter.drawEllipse(point, 5.5, 5.5)

    def nearest_marker(self, position, reach=8, choosable=False):
        """The marker nearest to a screen point, if close enough; choosable: only those with a key."""
        best, found = reach, None
        for marker in self.markers:
            if choosable and marker.get("key") is None:
                continue
            p = self.to_screen(marker["x"], marker["y"]) - position
            distance = math.hypot(p.x(), p.y())
            if distance <= best:
                best, found = distance, marker
        return found

    def marker_at(self, position, reach=8):
        """Label of the spectrum position nearest to a screen point, if close enough."""
        marker = self.nearest_marker(position, reach)
        return marker["label"] if marker else None

    def draw_axes(self, painter, canvas):
        painter.setPen(QPen(QColor(self.colors["border"]), 1))
        painter.drawLine(canvas.bottomLeft(), canvas.bottomRight())
        painter.drawLine(canvas.topLeft(), canvas.bottomLeft())
        x0, x1, y0, y1 = self.view
        painter.setPen(QColor(self.colors["axis"]))
        for value, label in self.ticks(x0, x1):
            x = self.to_screen(value, y0).x()
            painter.drawLine(QPointF(x, canvas.bottom()), QPointF(x, canvas.bottom() + 5))
            painter.drawText(QRectF(x - 40, canvas.bottom() + 8, 80, 18), Qt.AlignmentFlag.AlignCenter, label)
        for value, label in self.ticks(y0, y1):
            y = self.to_screen(x0, value).y()
            painter.drawLine(QPointF(canvas.left() - 5, y), QPointF(canvas.left(), y))
            painter.drawText(QRectF(4, y - 9, canvas.left() - 12, 18),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)
        painter.drawText(QRectF(canvas.left(), canvas.bottom() + 28, canvas.width(), 18),
                         Qt.AlignmentFlag.AlignCenter, self.labels[0])
        painter.save()
        painter.translate(14, canvas.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-canvas.height() / 2, -9, canvas.height(), 18), Qt.AlignmentFlag.AlignCenter, self.labels[1])
        painter.restore()

    @staticmethod
    def ticks(low, high, count=6):
        """(value, label) of round tick values between low and high: steps of 1, 2 or 5 × 10^n."""
        span = high - low
        if not span > 0:
            return []
        step = 10.0 ** math.floor(math.log10(span / count))
        for factor in (1, 2, 5, 10):
            if span / (step * factor) <= count:
                step *= factor
                break
        decimals = max(0, -math.floor(math.log10(step) + 1e-9))
        first = math.ceil(low / step - 1e-9)
        values = [(first + i) * step for i in range(int((high - first * step) / step + 1e-9) + 1)]
        return [(v, f"{0.0 if abs(v) < step * 1e-6 else v:.{decimals}f}") for v in values]

    def colorbar_exponent(self):
        """The power of ten the colorbar labels are divided by: 0 for values from 0.001 to 9999."""
        peak = max(abs(self.range[0]), abs(self.range[1]))
        exponent = math.floor(math.log10(peak)) if peak > 0 else 0
        return 0 if -3 <= exponent <= 3 else exponent

    def colorbar_label(self):
        """The text above the colorbar: its power of ten and the unit."""
        if self.range is None:
            return ""
        exponent = self.colorbar_exponent()
        return " ".join(t for t in (f"×10^{exponent}" if exponent else "", self.unit) if t)

    def draw_colorbar(self, painter, canvas):
        if self.range is None:
            return
        low, high = self.range
        lut = colormap_lut(self.colormaps[self.kind])
        bar = QRectF(canvas.right() + 12, canvas.top(), 14, canvas.height())
        gradient = QLinearGradient(bar.topLeft(), bar.bottomLeft())
        for position in np.linspace(0.0, 1.0, 17):
            r, g, b = lut[int(round((1.0 - position) * 255))]
            gradient.setColorAt(float(position), QColor(int(r), int(g), int(b)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(gradient))
        painter.drawRect(bar)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(self.colors["border"]), 1))
        painter.drawRect(bar)
        painter.setPen(QColor(self.colors["axis"]))
        metrics = painter.fontMetrics()
        exponent = self.colorbar_exponent()
        scale = 10.0 ** exponent
        top = self.colorbar_label()
        if top:
            painter.drawText(QPointF(bar.left(), bar.top() - 8), top)
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = bar.bottom() - fraction * bar.height()
            painter.drawLine(QPointF(bar.right(), y), QPointF(bar.right() + 4, y))
            painter.drawText(QPointF(bar.right() + 7, y + metrics.ascent() / 2.0 - 1),
                             f"{(low + fraction * (high - low)) / scale:.4g}")

    # -- mouse and keys
    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.qimage is None:
            return
        self._press = (event_position(event), list(self.view))
        self._dragged = False

    def mouseMoveEvent(self, event):
        position = event_position(event)
        if self._press is not None:
            start, view = self._press
            if (position - start).manhattanLength() > 3:
                self._dragged = True
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                c = self.canvas_rect()
                dx = (position.x() - start.x()) / c.width() * (view[1] - view[0])
                dy = (position.y() - start.y()) / c.height() * (view[3] - view[2])
                dy = dy if self.y_down else -dy
                self.view = [view[0] - dx, view[1] - dx, view[2] - dy, view[3] - dy]
                self.keep_in_view()
                self.update()
            return
        self.hover = self.hover_text(position)
        self.update()

    def mouseReleaseEvent(self, event):
        if self._press is not None and not self._dragged and self.mode is None:
            marker = self.nearest_marker(event_position(event), choosable=True)
            if marker is not None:
                self.marker_clicked.emit(marker["key"])
        elif self._press is not None and not self._dragged and self.mode and self.values is not None:
            pixel = self.pixel_at(event_position(event))
            if pixel is not None:
                self.choose(pixel)
        self._press = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, event):
        self.reset_view()

    def reset_view(self):
        self.view = list(self.extent)
        self.update()

    def leaveEvent(self, event):
        self.hover = ""
        self.update()

    def wheelEvent(self, event):
        if self.qimage is None or event.angleDelta().y() == 0:
            return
        factor = 0.9 ** (event.angleDelta().y() / 120.0)
        ax, ay = self.to_data(event_position(event))
        full_w = self.extent[1] - self.extent[0]
        width = min(max((self.view[1] - self.view[0]) * factor, full_w / 500), full_w)
        factor = width / (self.view[1] - self.view[0])
        self.view = [ax + (self.view[0] - ax) * factor, ax + (self.view[1] - ax) * factor,
                     ay + (self.view[2] - ay) * factor, ay + (self.view[3] - ay) * factor]
        self.keep_in_view()
        self.update()
        event.accept()

    def keep_in_view(self):
        """The view may not leave the image."""
        e = self.extent
        for low, high in ((0, 1), (2, 3)):
            size = self.view[high] - self.view[low]
            start = min(max(self.view[low], e[low]), e[high] - size) if size < e[high] - e[low] else e[low]
            self.view[low], self.view[high] = start, start + min(size, e[high] - e[low])

    def keyPressEvent(self, event):
        arrows = {Qt.Key.Key_Up: (1, 0), Qt.Key.Key_Down: (-1, 0), Qt.Key.Key_Left: (0, -1), Qt.Key.Key_Right: (0, 1)}
        if self.mode is None and event.key() in arrows and any(m.get("key") is not None for m in self.markers):
            self.marker_step.emit(*arrows[event.key()])  # to the next position of a line or area
            return
        if self.selection is None or self.values is None:
            return super().keyPressEvent(event)
        rows, columns = self.values.shape
        row, column = self.selection[0], (self.selection[1] if len(self.selection) == 2 else 0)
        up = -1 if self.y_down else 1
        moves = {Qt.Key.Key_Up: (up, 0), Qt.Key.Key_Down: (-up, 0), Qt.Key.Key_Left: (0, -1), Qt.Key.Key_Right: (0, 1)}
        if event.key() not in moves:
            return super().keyPressEvent(event)
        dr, dc = moves[event.key()]
        self.choose((min(max(row + dr, 0), rows - 1), min(max(column + dc, 0), columns - 1)))

    def choose(self, pixel):
        row, column = pixel
        self.selection = (row,) if self.mode == "row" else (row, column)
        self.update()
        self.pixel_selected.emit(row, column)

    def hover_text(self, position):
        if self.qimage is None or not self.canvas_rect().contains(position):
            return ""
        x, y = self.to_data(position)
        text = f"{self.labels[0].split(' (')[0]} {x:.4g}, {self.labels[1].split(' (')[0]} {y:.4g}"
        pixel = self.pixel_at(position)
        if pixel is not None and self.values is not None:
            value = self.values[pixel]
            text += f"  ·  {value:.4g} {self.unit}".rstrip() if np.isfinite(value) else "  ·  no value"
        label = self.marker_at(position)
        return f"{label}  ·  {text}" if label else text

    def contextMenuEvent(self, event):
        if self.qimage is None:
            return
        menu = QMenu(self)
        if self.values is not None:
            colormaps = menu.addMenu("Colormap")
            for name in COLORMAPS:
                action = colormaps.addAction(name, lambda name=name: self.set_colormap(name))
                action.setCheckable(True)
                action.setChecked(name == self.colormaps[self.kind])
            clip = menu.addAction("Leave out the extreme 1 %", self.toggle_clip)
            clip.setCheckable(True)
            clip.setChecked(self.clip)
            clip.setToolTip("Colour scale from the 1st to the 99th percentile, so a few extreme values do not hide the rest")
        menu.addSeparator()
        menu.addAction("Show everything", self.reset_view)
        menu.exec(event.globalPos())

    def set_colormap(self, name):
        self.colormaps[self.kind] = name  # for every channel of this kind, as in the step scan app
        self.rebuild()

    def toggle_clip(self):
        self.clip = not self.clip
        self.rebuild()


# -- line plot

if pg is not None:

    class RoundedPlotWidget(pg.PlotWidget):
        RADIUS = 10

        def resizeEvent(self, event):
            super().resizeEvent(event)
            path = QPainterPath()
            path.addRoundedRect(QRectF(self.rect()), self.RADIUS, self.RADIUS)
            self.setMask(QRegion(path.toFillPolygon().toPolygon()))


class LinePlot(QWidget):
    """The line plot, as the spectrum plot of the step scan app."""

    curves_drawn = Signal()  # after the curves were drawn, see item_colors

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.colors = {"editor": "#1e1e1e", "text": "#f1f1f1", "axis": "#b0b0b0", "muted": "#a0a0a0", "curve": "#4fc3f7"}
        self.last = None
        self.item_colors = {}  # colour of every named curve drawn, and None: the colour of a single item
        self.legend = None
        self.limits = {"x": None, "y": None}  # fixed axis limits, None: automatic
        self.curve_colormap = DISTINCT_COLORS
        self.show_average = False  # draw the average of the curves with their standard deviation instead
        if pg is None:
            self.plot = None
            layout.addWidget(QLabel("Install pyqtgraph to show the line plot"))
            return
        self.plot = RoundedPlotWidget()
        self.plot.getPlotItem().layout.setContentsMargins(12, 10, 12, 8)
        self.plot.setMinimumHeight(120)
        for axis in ("bottom", "left"):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)  # keep cm⁻¹, µm and rad as written
        # Automatic y scaling fits the data inside the visible x range, so fixing x rescales y to it.
        self.plot.getViewBox().setAutoVisible(y=True)
        # pyqtgraph makes the plot at least as wide as its title, and then keeps it so, past the edge of
        # the widget, when the title gets shorter. Let the title be cut at the sides instead.
        title = self.plot.getPlotItem().titleLabel
        update_min = title.updateMin

        def title_min():
            update_min()
            title.setMinimumWidth(0)
            title._sizeHint[Qt.SizeHint.MinimumSize] = (0, title._sizeHint[Qt.SizeHint.MinimumSize][1])
            title.updateGeometry()
        title.updateMin = title_min
        self.legend = self.plot.addLegend(offset=(-12, 10), labelTextSize="8pt", verSpacing=-4)
        self.legend.setVisible(False)
        layout.addWidget(self.plot)
        self.clear("")

    def set_theme(self, colors):
        self.colors = colors
        if self.plot is None:
            return
        self.plot.setBackground(colors["editor"])
        for axis in ("bottom", "left"):
            self.plot.getAxis(axis).setPen(colors["axis"])
            self.plot.getAxis(axis).setTextPen(colors["text"])
        background = QColor(colors["editor"])
        background.setAlpha(210)
        self.legend.setBrush(pg.mkBrush(background))
        self.legend.setPen(pg.mkPen(colors["border"]))
        self.legend.setLabelTextColor(colors["text"])
        if self.last:
            self.show_curves(*self.last, rescale=False)

    def clear(self, message):
        self.last = None
        self.item_colors = {}
        if self.plot is None:
            return
        self.plot.clear()
        self.legend.clear()
        self.legend.setVisible(False)
        self.plot.setLabel("bottom", "")
        self.plot.setLabel("left", "")
        self.set_title(message, self.colors["muted"])

    def set_title(self, title, color):
        self.plot.setTitle(title, color=color, size="10pt")

    def curve_colors(self, count):
        if count == 1:
            return [self.colors["curve"]]
        if self.curve_colormap == DISTINCT_COLORS:
            return [CURVE_COLORS[i % len(CURVE_COLORS)] for i in range(count)]
        return colormap_colors(self.curve_colormap, count)

    def show_curves(self, curves, x_label, x_unit, y_label, y_unit, title, rescale=True):
        """curves: [(x, y)] or [(x, y, name)]. One curve gets the theme colour, several the colours chosen
        in the sidebar. With several names (several selected items) each name gets a colour and a line in
        the legend; the unnamed curves after a named one are drawn in its colour."""
        self.last = (curves, x_label, x_unit, y_label, y_unit, title)
        if self.plot is None:
            return
        self.plot.clear()
        self.legend.clear()
        self.legend.setColumnCount(1)
        self.set_title(title, self.colors["text"])
        self.plot.setLabel("bottom", x_label, units=x_unit or None)
        self.plot.setLabel("left", y_label, units=y_unit or None)
        if self.show_average and curves:
            return self.draw_average(curves, title, rescale)
        names = [curve[2] if len(curve) > 2 else None for curve in curves]
        count = sum(1 for name in names if name)
        if count > 1:
            item_colors, index, colors = self.curve_colors(count), 0, []
            for name in names:
                index += 1 if name else 0
                colors.append(item_colors[max(index - 1, 0)])
            width = 1.5
        else:
            colors, width = self.curve_colors(len(curves)), 2 if len(curves) == 1 else 1
        for curve, name, color in zip(curves, names, colors):
            self.plot.plot(curve[0], curve[1], pen=pg.mkPen(color, width=width), connect="finite",
                           name=name if count > 1 and name else None)
        self.item_colors = ({name: color for name, color in zip(names, colors) if name} if count > 1
                            else {None: colors[0]} if colors else {})
        # A long legend gets columns of LEGEND_ROWS; with too many items it would hide the curves.
        columns = math.ceil(count / LEGEND_ROWS)
        self.legend.setColumnCount(max(columns, 1))
        self.legend.setOffset(self.legend.opts["offset"])  # place it again, now that it has its size
        self.legend.setVisible(1 < count and columns <= 4)
        self.apply_limits(rescale_unlocked=rescale)
        self.curves_drawn.emit()

    def draw_average(self, curves, title, rescale):
        """The average of the curves, with a band of ± one standard deviation around it."""
        found = average_of(curves)
        if found is None:
            self.set_title(f"{title}  (no values to average)", self.colors["muted"])
            self.item_colors = {}
            self.curves_drawn.emit()
            return
        x, mean, std, count = found
        color = QColor(self.colors["curve"])
        band = QColor(color)
        band.setAlpha(70)
        lower = self.plot.plot(x, mean - std, pen=pg.mkPen(None))
        upper = self.plot.plot(x, mean + std, pen=pg.mkPen(None))
        self.plot.addItem(pg.FillBetweenItem(lower, upper, brush=pg.mkBrush(band)))
        self.plot.plot(x, mean, pen=pg.mkPen(color, width=2), name=f"Average of {count} curves" if count > 1 else None)
        if count > 1:  # one curve is its own average, without a band
            sample = pg.PlotDataItem([], [], pen=pg.mkPen(None), fillLevel=0, fillBrush=pg.mkBrush(band))
            self.legend.addItem(sample, "± 1 standard deviation")
            self.legend.setOffset(self.legend.opts["offset"])
        self.legend.setVisible(count > 1)
        self.set_title(f"{title}  · average of {count} {'curve' if count == 1 else 'curves'} ± standard deviation",
                       self.colors["text"])
        self.item_colors = {None: color.name()}  # the positions on the scan get the colour of the average
        self.apply_limits(rescale_unlocked=rescale)
        self.curves_drawn.emit()

    def set_average(self, on):
        self.show_average = bool(on)
        if self.last:
            self.show_curves(*self.last, rescale=True)

    def set_curve_colormap(self, name):
        self.curve_colormap = name
        if self.last:
            self.show_curves(*self.last, rescale=False)

    # -- axis limits, as in the step scan app
    def set_axis_limits(self, axis, limits):
        """Fix one axis at (low, high), or unlock it (None) without rescaling."""
        self.limits[axis] = None if limits is None else (float(limits[0]), float(limits[1]))
        self.apply_limits()

    def apply_limits(self, rescale_unlocked=False):
        """Hold fixed axes at their limits. Unlocked axes keep their view, unless rescale_unlocked (new data)."""
        if self.plot is None:
            return
        view = self.plot.getViewBox()
        x_limits, y_limits = self.limits["x"], self.limits["y"]
        view.setMouseEnabled(x=x_limits is None, y=y_limits is None)  # a fixed axis ignores the mouse
        for limits, view_axis, set_range in ((x_limits, view.XAxis, view.setXRange), (y_limits, view.YAxis, view.setYRange)):
            if limits is None:
                if rescale_unlocked:
                    view.enableAutoRange(axis=view_axis, enable=True)
            else:
                set_range(*limits, padding=0)

    def view_range(self):
        if self.plot is None:
            return (0, 1), (0, 1)
        view = self.plot.getViewBox()
        view.updateAutoRange()  # automatic scaling is otherwise done at the next paint
        return view.viewRange()

    def autoscale(self):
        if self.plot is not None:
            view = self.plot.getViewBox()
            view.enableAutoRange(axis=view.XYAxes, enable=True)
            view.updateAutoRange()

    def autoscale_y(self):
        """Lock x at the displayed range and fit y to the data inside it. Returns the x limits."""
        if self.plot is None:
            return None
        view = self.plot.getViewBox()
        view.updateAutoRange()
        x_limits = tuple(view.viewRange()[0])
        self.limits.update(x=x_limits, y=None)
        self.apply_limits()
        view.enableAutoRange(axis=view.YAxis, enable=True)
        view.updateAutoRange()
        return x_limits


def average_of(curves):
    """(x, mean, standard deviation, number of curves) of curves [(x, y, ...)], or None without values.

    Curves on the same x are averaged point by point; others are first interpolated onto the x of the first
    curve, inside the range each of them covers. Missing values are left out. The standard deviation is that
    of the sample (n - 1); it is 0 where only one curve has a value."""
    xs = [np.asarray(curve[0], dtype=float) for curve in curves]
    ys = [np.asarray(curve[1], dtype=float) for curve in curves]
    x = xs[0]
    if all(a.shape == x.shape and np.allclose(a, x, equal_nan=True) for a in xs) and all(y.shape == x.shape for y in ys):
        stack = np.vstack(ys)
    else:
        rows = []
        for a, y in zip(xs, ys):
            ok = np.isfinite(a) & np.isfinite(y)
            row = np.full(x.shape, np.nan)
            if ok.sum() >= 2:
                order = np.argsort(a[ok])
                row = np.interp(x, a[ok][order], y[ok][order], left=np.nan, right=np.nan)
            rows.append(row)
        stack = np.vstack(rows)
    counts = np.isfinite(stack).sum(axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(stack, axis=0)
        std = np.where(counts > 1, np.nanstd(stack, axis=0, ddof=1), 0.0)
    keep = np.isfinite(x) & np.isfinite(mean)
    if not keep.any():
        return None
    return x[keep], mean[keep], np.nan_to_num(std[keep]), len(curves)


# -- sidebar, as in the step scan app

class FloatingPanel(QFrame):
    """Rounded popup that opens beside a sidebar button."""

    def __init__(self, owner, name):
        super().__init__(owner, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setLocale(QLocale.c())
        self.setObjectName(name)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._background = "#252526"
        self._border = "#3f3f46"

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(self._border), 1))
        painter.setBrush(QColor(self._background))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)

    def apply_theme(self, colors):
        self._background, self._border = colors["panel"], colors["border"]
        name = self.objectName()
        self.setStyleSheet(f"#{name} {{ background: transparent; border: none; }}"
                           f"#{name} QLabel {{ color: {colors['text']}; background: transparent; }}")
        self.update()

    def show_beside(self, button):
        """Open to the left of the button, its bottom level with the button's bottom."""
        self.adjustSize()
        origin = button.mapToGlobal(QPoint(0, 0))
        screen = button.screen().availableGeometry()
        x = max(origin.x() - self.width() - 10, screen.left())
        y = origin.y() + button.height() - self.height()
        y = min(max(y, screen.top() + 4), screen.bottom() - self.height() - 4)
        self.move(x, y)
        self.show()


class ChannelPopup(FloatingPanel):
    """The data group and the channel to plot, for an entry or a data group."""

    group_changed = Signal(str)
    channel_changed = Signal(str)

    def __init__(self, owner):
        super().__init__(owner, "channelPopup")
        layout = QFormLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setVerticalSpacing(6)
        self.group_box, self.channel_box = QComboBox(), QComboBox()
        for box in (self.group_box, self.channel_box):
            box.setMinimumWidth(170)
            box.setMaxVisibleItems(20)
        self.group_box.currentTextChanged.connect(self.group_changed)
        self.channel_box.currentTextChanged.connect(self.channel_changed)
        self.group_box.setToolTip("Which data of the entry: spectrum, normalized spectrum, interferogram, ...")
        layout.addRow("Data", self.group_box)
        layout.addRow("Channel", self.channel_box)

    def set_choices(self, groups, group, channels, channel):
        for box, items, current in ((self.group_box, groups, group), (self.channel_box, channels, channel)):
            box.blockSignals(True)
            box.clear()
            box.addItems(items)
            box.setCurrentText(current)
            box.setEnabled(len(items) > 1)
            box.blockSignals(False)


class AxisLimitsPopup(FloatingPanel):
    """The limits of the line plot's axes.

    Editing a limit fixes that axis. Unticking "Fixed" only unlocks it: the view stays where it is and the
    mouse can move it again. "Auto" and "Autoscale Y" rescale on request.
    """

    limits_changed = Signal(str, object)
    autoscale_requested = Signal()
    autoscale_y_requested = Signal()

    def __init__(self, owner):
        super().__init__(owner, "axisLimitsPopup")
        layout = QGridLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(6)
        layout.addWidget(QLabel("Min"), 0, 1)
        layout.addWidget(QLabel("Max"), 0, 2)
        self.min_spins, self.max_spins, self.fixed_boxes = {}, {}, {}
        for row, axis in enumerate(("x", "y"), start=1):
            low, high = self.spin(), self.spin()
            fixed = QCheckBox("Fixed")
            fixed.setToolTip(f"Keep the {axis} axis at these limits, also for the next fields")
            layout.addWidget(QLabel(axis.upper()), row, 0)
            layout.addWidget(low, row, 1)
            layout.addWidget(high, row, 2)
            layout.addWidget(fixed, row, 3)
            self.min_spins[axis], self.max_spins[axis], self.fixed_boxes[axis] = low, high, fixed
            low.valueChanged.connect(lambda _value, axis=axis: self.limit_edited(axis))
            high.valueChanged.connect(lambda _value, axis=axis: self.limit_edited(axis))
            fixed.toggled.connect(lambda checked, axis=axis: self.fixed_toggled(axis, checked))
        autoscale_y = QPushButton("Autoscale Y")
        autoscale_y.setToolTip("Lock the x axis at the displayed range and fit y to the data shown")
        autoscale_y.clicked.connect(self.autoscale_y_requested)
        auto = QPushButton("Auto")
        auto.setToolTip("Scale both axes automatically")
        auto.clicked.connect(self.reset_to_auto)
        buttons = QHBoxLayout()
        buttons.addWidget(autoscale_y)
        buttons.addWidget(auto)
        layout.addLayout(buttons, 3, 0, 1, 4)

    @staticmethod
    def spin():
        spin = QDoubleSpinBox()
        spin.setLocale(QLocale.c())
        spin.setDecimals(6)
        spin.setRange(-1e12, 1e12)
        spin.setKeyboardTracking(False)
        spin.setMinimumWidth(120)
        return spin

    def limit_edited(self, axis):
        if self.fixed_boxes[axis].isChecked():
            self.emit(axis)
        else:
            self.fixed_boxes[axis].setChecked(True)  # which emits the limits

    def fixed_toggled(self, axis, checked):
        if checked:
            self.emit(axis)
        else:
            self.limits_changed.emit(axis, None)

    def emit(self, axis):
        low, high = self.min_spins[axis].value(), self.max_spins[axis].value()
        if high > low:  # wait until max is above min
            self.limits_changed.emit(axis, (low, high))

    def set_fixed(self, axis, limits):
        """Show an axis as fixed at these limits, without reporting it."""
        for spin, value in zip((self.min_spins[axis], self.max_spins[axis]), limits):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.fixed_boxes[axis].blockSignals(True)
        self.fixed_boxes[axis].setChecked(limits is not None)
        self.fixed_boxes[axis].blockSignals(False)

    def reset_to_auto(self):
        for box in self.fixed_boxes.values():
            box.setChecked(False)
        self.autoscale_requested.emit()

    def show_view_range(self, x_range, y_range):
        """Show the plotted range in the editors of the axes that are not fixed."""
        for axis, (low, high) in (("x", x_range), ("y", y_range)):
            if self.fixed_boxes[axis].isChecked():
                continue
            decimals = max(2, min(9, 3 - math.floor(math.log10(abs(high - low))))) if high != low else 6
            for spin, value in ((self.min_spins[axis], low), (self.max_spins[axis], high)):
                spin.blockSignals(True)
                spin.setDecimals(decimals)
                spin.setSingleStep(10.0 ** -max(decimals - 2, 0))
                spin.setValue(value)
                spin.blockSignals(False)


class CurveColorsPopup(FloatingPanel):
    """Colours of several curves, e.g. the runs of an interferogram."""

    changed = Signal(str)

    def __init__(self, owner):
        super().__init__(owner, "curveColorsPopup")
        layout = QFormLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        self.box = QComboBox()
        self.box.addItems(CURVE_COLORMAPS)
        self.box.setMinimumWidth(150)
        self.box.setToolTip("Distinct colors, or a colormap spread over the curves in their order")
        self.box.currentTextChanged.connect(self.changed)
        layout.addRow("Colors", self.box)


class ToolButtonsPopup(FloatingPanel):
    """A column of buttons with text, as the correction popup of the step scan app."""

    def __init__(self, owner, name, tools, checkable=True, exclusive=True):
        super().__init__(owner, name)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)
        self.buttons = {}
        self.group = QButtonGroup(self)
        self.group.setExclusive(exclusive)
        for tool, label, tip in tools:
            button = QToolButton()
            button.setObjectName("popupTool")
            button.setIconSize(QSize(28, 28))
            button.setText(label)
            button.setToolTip(tip)
            button.setCheckable(checkable)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setMinimumSize(200, 38)
            layout.addWidget(button)
            self.buttons[tool] = button
            if checkable:
                self.group.addButton(button)

    def apply_theme(self, colors):
        super().apply_theme(colors)
        for tool, button in self.buttons.items():
            button.setIcon(tool_icon(tool, colors))


class CorrectionPopup(ToolButtonsPopup):
    """Line and plane levelling of the image, as in the step scan app."""

    changed = Signal()

    TOOLS = (("line_level", "Line levelling", "Subtract the median of every row of the image"),
             ("plane_level", "Plane levelling", "Subtract a fitted plane (x and y order 1)"))

    def __init__(self, owner):
        super().__init__(owner, "correctionPopup", self.TOOLS, exclusive=False)
        for button in self.buttons.values():
            button.toggled.connect(lambda _checked: self.changed.emit())

    def corrections(self):
        return tuple(tool for tool, button in self.buttons.items() if button.isChecked())


class ColormapPopup(FloatingPanel):
    """The colormap and the colour scale of the image, as in the step scan app."""

    colormap_changed = Signal(str)
    range_changed = Signal(object)  # (low, high), or None: from the data
    clip_changed = Signal(bool)

    def __init__(self, owner):
        super().__init__(owner, "colormapPopup")
        layout = QFormLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setVerticalSpacing(6)
        self.colormap_box = QComboBox()
        self.colormap_box.addItems(COLORMAPS)
        self.colormap_box.setMaxVisibleItems(15)
        self.colormap_box.setToolTip("For all channels of this kind: amplitudes, phases or the others")
        self.min_spin, self.max_spin = AxisLimitsPopup.spin(), AxisLimitsPopup.spin()
        self.clip_box = QCheckBox("Leave out the extreme 1 %")
        self.clip_box.setToolTip("Colour scale from the 1st to the 99th percentile, so a few extreme values do not hide the rest")
        auto = QPushButton("Auto")
        auto.setToolTip("Colour scale from the data again")
        layout.addRow("Colormap", self.colormap_box)
        layout.addRow("Min", self.min_spin)
        layout.addRow("Max", self.max_spin)
        layout.addRow(self.clip_box)
        layout.addRow(auto)
        self.colormap_box.currentTextChanged.connect(self.colormap_changed)
        self.min_spin.valueChanged.connect(self.emit_range)
        self.max_spin.valueChanged.connect(self.emit_range)
        self.clip_box.toggled.connect(self.clip_changed)
        auto.clicked.connect(lambda: self.range_changed.emit(None))

    def emit_range(self):
        low, high = self.min_spin.value(), self.max_spin.value()
        if high > low:
            self.range_changed.emit((low, high))

    def show_state(self, colormap, limits, clip):
        """Show the image's colormap and colour scale without changing them."""
        for widget in (self.colormap_box, self.min_spin, self.max_spin, self.clip_box):
            widget.blockSignals(True)
        self.colormap_box.setCurrentText(colormap)
        self.clip_box.setChecked(clip)
        for spin in (self.min_spin, self.max_spin):
            spin.setEnabled(limits is not None)
        if limits is not None:
            low, high = limits
            decimals = max(2, min(9, 3 - math.floor(math.log10(abs(high - low))))) if high != low else 6
            for spin, value in ((self.min_spin, low), (self.max_spin, high)):
                spin.setDecimals(decimals)
                spin.setSingleStep((high - low) / 50 if high > low else 1.0)
                spin.setValue(value)
        for widget in (self.colormap_box, self.min_spin, self.max_spin, self.clip_box):
            widget.blockSignals(False)


def tool_icon(tool, colors):
    """The icons of the sidebar buttons, drawn as in the step scan app."""
    pixmap = QPixmap(28, 28)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(colors["text"]), 2))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    accent = colors["accent"]
    if tool == "channel":
        for offset, color in ((0, "#f97316"), (4, accent), (8, colors["text"])):
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(QRectF(5, 5 + offset, 16, 8), 2, 2)
    elif tool == "axis_limits":
        painter.drawLine(QPointF(6, 4), QPointF(6, 22))
        painter.drawLine(QPointF(6, 22), QPointF(24, 22))
        painter.setPen(QPen(QColor(accent), 2))
        painter.drawPolyline(QPolygonF([QPointF(8, 18), QPointF(12, 10), QPointF(16, 15), QPointF(21, 7)]))
        painter.setPen(QPen(QColor("#f97316"), 1.5, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(10, 5), QPointF(10, 21))
        painter.drawLine(QPointF(22, 5), QPointF(22, 21))
    elif tool == "correction":
        painter.drawLine(QPointF(5, 20), QPointF(23, 8))
        painter.setBrush(QColor("#f97316"))
        for x, y in ((8, 11), (12, 21), (16, 12), (20, 19)):
            painter.drawEllipse(QPointF(x, y), 1.8, 1.8)
    elif tool == "line_level":
        for i, y in enumerate((6, 10, 14, 18, 22)):
            painter.setPen(QPen(QColor("#1d4ed8" if i % 2 == 0 else "#60a5fa"), 2))
            painter.drawLine(QPointF(5, y), QPointF(23, y))
    elif tool == "plane_level":
        gradient = QLinearGradient(QPointF(5, 5), QPointF(23, 23))
        gradient.setColorAt(0, QColor("#1d4ed8"))
        gradient.setColorAt(1, QColor("#7dd3fc"))
        painter.setBrush(gradient)
        painter.drawRect(QRectF(5, 5, 18, 18))
    elif tool == "colormap":
        gradient = QLinearGradient(QPointF(5, 0), QPointF(23, 0))
        for position, color in ((0, "#440154"), (0.5, "#21918c"), (1, "#fde725")):
            gradient.setColorAt(position, QColor(color))
        painter.setBrush(gradient)
        painter.drawRoundedRect(QRectF(5, 6, 18, 16), 3, 3)
    elif tool == "scan":  # spectra on their scan: a map with positions
        painter.setBrush(QColor("#2a6f97"))
        painter.drawRoundedRect(QRectF(4, 4, 20, 20), 3, 3)
        painter.setPen(QPen(QColor("#ffffff"), 1))
        painter.setBrush(QColor("#ffffff"))
        for x in (9, 14, 19):
            painter.drawEllipse(QPointF(x, 18 - (x - 9) * 0.8), 1.4, 1.4)
        painter.setPen(QPen(QColor("#1e1e1e"), 1.5))
        painter.setBrush(QColor("#f97316"))
        painter.drawEllipse(QPointF(14, 10), 3.2, 3.2)
    elif tool == "average":  # curves with their average and its band
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(79, 195, 247, 90))
        painter.drawPolygon(QPolygonF([QPointF(4, 13), QPointF(10, 8), QPointF(16, 11), QPointF(24, 6),
                                       QPointF(24, 14), QPointF(16, 19), QPointF(10, 16), QPointF(4, 21)]))
        painter.setPen(QPen(QColor("#4fc3f7"), 2.2))
        painter.drawPolyline(QPolygonF([QPointF(4, 17), QPointF(10, 12), QPointF(16, 15), QPointF(24, 10)]))
    elif tool == "curve_colors":
        for offset, color in ((0, "#440154"), (5, "#21918c"), (10, "#fde725")):
            painter.setPen(QPen(QColor(color), 2))
            painter.drawPolyline(QPolygonF([QPointF(4, 12 + offset), QPointF(9, 6 + offset), QPointF(15, 10 + offset),
                                            QPointF(20, 4 + offset), QPointF(24, 8 + offset)]))
    painter.end()
    return QIcon(pixmap)


class Sidebar(QFrame):
    """A column of tool buttons, beside the image or the line plot."""

    LINE_TOOLS = (("channel", "Channel"), ("axis_limits", "Axis limits"), ("curve_colors", "Colors of several curves"),
                  ("average", "Show averages"))
    IMAGE_TOOLS = (("channel", "Channel"), ("correction", "Image correction"), ("colormap", "Colormap and color scale"),
                   ("scan", "Show spectrum positions"))

    def __init__(self, tools=LINE_TOOLS, parent=None):
        super().__init__(parent)
        self.setObjectName("plotSidebar")
        self.setFixedWidth(58)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        self.buttons = {}
        for tool, tip in tools:
            button = QToolButton()
            button.setIconSize(QSize(28, 28))
            button.setToolTip(tip)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            button.setFixedSize(42, 42)
            layout.addWidget(button)
            self.buttons[tool] = button
        layout.addStretch(1)

    def set_theme(self, colors):
        for tool, button in self.buttons.items():
            button.setIcon(tool_icon(tool, colors))


# -- the panel

class PlotPanel(QSplitter):
    """Image with its sidebar on top, line plot with its sidebar below. A row or pixel chosen in the image is shown
    in the line plot."""

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Vertical, parent)
        self.setChildrenCollapsible(False)
        self.image = ImagePanel()
        self.line = LinePlot()
        self.image_sidebar = Sidebar(Sidebar.IMAGE_TOOLS)
        self.sidebar = Sidebar(Sidebar.LINE_TOOLS)
        for widget, sidebar, margins in ((self.image, self.image_sidebar, (0, 6, 6, 0)),
                                         (self.line, self.sidebar, (0, 0, 6, 6))):
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(*margins)
            layout.setSpacing(8)
            layout.addWidget(widget, 1)
            layout.addWidget(sidebar)
            self.addWidget(row)
        self.setStretchFactor(0, 3)
        self.setStretchFactor(1, 2)
        self.data = None
        self.frame = None  # how the image shows self.data: see image_frame
        self.source = None  # (file, selected items, current item) shown
        self.items = []  # (legend label, read_plot data) of the selected items that can be plotted
        self.main = None  # the one of them in the image
        self.cache = {}
        self.choice = {"group": None, "channel": None}  # chosen in the sidebar, kept for the next entries
        # Spectra of point measurements: the image shows the scan they were measured on, with their positions.
        self.scan = None  # read_plot data of that scan, when it is shown
        self.scan_key = None
        self.scan_note = ""
        self.scan_choice = {"group": None, "channel": None}  # its channel, chosen in the image sidebar
        self.shown_labels = []  # the items in the line plot, in order
        self.curve_names = {}  # {item label: its name in the legend}
        # Line scans and hyperspectral scans on their scan: the position whose spectrum is plotted, per entry.
        self.picked = {}
        self.last_picked = None  # the entry the arrow keys move in
        self.colors = None
        self.image.pixel_selected.connect(self.show_pixel)
        self.image.marker_clicked.connect(self.pick)
        self.image.marker_step.connect(self.step_pick)
        self.line.curves_drawn.connect(self.update_markers)

        self.channel_popup = ChannelPopup(self)
        self.channel_popup.group_changed.connect(lambda group: self.choose(group=group))
        self.channel_popup.channel_changed.connect(lambda channel: self.choose(channel=channel))
        self.limits_popup = AxisLimitsPopup(self)
        self.limits_popup.limits_changed.connect(self.line.set_axis_limits)
        self.limits_popup.autoscale_requested.connect(self.autoscale)
        self.limits_popup.autoscale_y_requested.connect(self.autoscale_y)
        self.colors_popup = CurveColorsPopup(self)
        self.colors_popup.changed.connect(self.line.set_curve_colormap)
        buttons = self.sidebar.buttons
        buttons["channel"].clicked.connect(lambda: self.open_popup(self.channel_popup, buttons["channel"]))
        buttons["axis_limits"].clicked.connect(self.open_limits)
        buttons["curve_colors"].clicked.connect(lambda: self.open_popup(self.colors_popup, buttons["curve_colors"]))
        buttons["average"].setCheckable(True)
        buttons["average"].toggled.connect(self.line.set_average)

        # the image sidebar, as in the step scan app
        self.correction_popup = CorrectionPopup(self)
        self.correction_popup.changed.connect(self.corrections_changed)
        self.colormap_popup = ColormapPopup(self)
        self.colormap_popup.colormap_changed.connect(self.set_colormap)
        self.colormap_popup.range_changed.connect(self.set_color_range)
        self.colormap_popup.clip_changed.connect(self.set_clip)
        image_buttons = self.image_sidebar.buttons
        image_buttons["channel"].clicked.connect(self.open_image_channel)
        self.scan_popup = ChannelPopup(self)
        self.scan_popup.group_box.setToolTip("Which data of the scan: AFM or optical")
        self.scan_popup.group_changed.connect(lambda group: self.choose_scan(group=group))
        self.scan_popup.channel_changed.connect(lambda channel: self.choose_scan(channel=channel))
        image_buttons["correction"].clicked.connect(
            lambda: self.open_popup(self.correction_popup, image_buttons["correction"]))
        image_buttons["colormap"].clicked.connect(self.open_colormap)
        image_buttons["correction"].setCheckable(True)  # shown pressed while a correction is on; a click opens the popup
        image_buttons["scan"].setCheckable(True)
        image_buttons["scan"].setChecked(True)
        image_buttons["scan"].toggled.connect(self.scan_view_toggled)
        self.set_channel_choices(None)
        self.update_image_tools()

    def set_theme(self, colors):
        self.colors = colors
        self.image.set_theme(colors)
        self.line.set_theme(colors)
        self.sidebar.set_theme(colors)
        self.image_sidebar.set_theme(colors)

    def open_popup(self, popup, button):
        self.update_image_tools()  # a click on a checkable button toggles it: show the state again
        if self.colors:
            popup.apply_theme(self.colors)
        popup.show_beside(button)

    def open_limits(self):
        self.limits_popup.show_view_range(*self.line.view_range())
        self.open_popup(self.limits_popup, self.sidebar.buttons["axis_limits"])

    def autoscale(self):
        self.line.limits.update(x=None, y=None)
        self.line.apply_limits()
        self.line.autoscale()
        self.limits_popup.show_view_range(*self.line.view_range())

    def autoscale_y(self):
        x_limits = self.line.autoscale_y()
        if x_limits is not None:
            self.limits_popup.set_fixed("x", x_limits)
            self.limits_popup.fixed_boxes["y"].blockSignals(True)
            self.limits_popup.fixed_boxes["y"].setChecked(False)
            self.limits_popup.fixed_boxes["y"].blockSignals(False)
            self.limits_popup.show_view_range(*self.line.view_range())

    # -- image sidebar
    def corrections(self):
        return self.correction_popup.corrections()

    def corrections_changed(self):
        self.update_image_tools()
        if self.data is not None and self.frame is not None:
            self.show_image()
            self.update_line()

    def open_colormap(self):
        image = self.image
        self.colormap_popup.show_state(image.colormaps[image.kind], image.range, image.clip)
        self.open_popup(self.colormap_popup, self.image_sidebar.buttons["colormap"])

    def set_colormap(self, name):
        if self.image.values is not None:
            self.image.set_colormap(name)

    def set_color_range(self, limits):
        self.image.set_manual_range(limits)
        if limits is None:  # Auto: show the scale taken from the data
            self.colormap_popup.show_state(self.image.colormaps[self.image.kind], self.image.range, self.image.clip)

    def set_clip(self, clip):
        self.image.set_clip(clip)
        self.colormap_popup.show_state(self.image.colormaps[self.image.kind], self.image.range, clip)

    def scan_view_toggled(self, checked):
        if self.source:
            self.show_items(*self.source)

    def pick(self, key):
        """A position of a line or area was clicked on the scan: plot its spectrum."""
        entry, index = key
        self.picked[entry], self.last_picked = tuple(index), entry
        self.update_line()

    def step_pick(self, rows, columns):
        """Arrow keys on the scan: the next position of the line or area chosen last, else of the current item."""
        positioned = {data["path"].split("/")[1]: data for _, data in self.items if spectra_at_positions(data)}
        entry = self.last_picked if self.last_picked in positioned else next(
            (e for e in positioned if self.main and self.main[1].get("path", "").split("/")[1] == e),
            next(iter(positioned), None))
        if entry is None:
            return
        data = positioned[entry]
        shape = data["positions"].shape[:-1]
        index = list(self.pick_of(data))
        if len(shape) == 1:
            index[0] += columns or rows  # along the line: any arrow
        else:
            index = [index[0] + rows, index[1] + columns]
        self.pick((entry, tuple(min(max(i, 0), n - 1) for i, n in zip(index, shape))))

    def pick_of(self, data):
        """The position of a line or area whose spectrum is plotted: the one clicked last, else its middle."""
        index = self.picked.get(data["path"].split("/")[1])
        shape = data["positions"].shape[:-1]
        if index is None or len(index) != len(shape) or any(i >= n for i, n in zip(index, shape)):
            return middle_index(data)
        return index

    def update_image_tools(self):
        """Enable the correction and colormap for an image of numbers, and show the correction pressed while on."""
        buttons = self.image_sidebar.buttons
        buttons["scan"].setEnabled(any(on_scan(data) for _, data in self.items))
        numeric = self.image.values is not None
        for tool in ("correction", "colormap"):
            buttons[tool].setEnabled(numeric)
        corrections = self.corrections()
        buttons["correction"].setChecked(bool(corrections))
        names = {"line_level": "line levelling", "plane_level": "plane levelling"}
        buttons["correction"].setToolTip("Image correction" + (": " + ", ".join(names[c] for c in corrections)
                                                               if corrections else ""))

    def open_image_channel(self):
        """The channel of the image: of the scan when it shows the scan of the spectra, else the same choice
        as in the sidebar of the line plot."""
        popup = self.scan_popup if self.scan is not None else self.channel_popup
        self.open_popup(popup, self.image_sidebar.buttons["channel"])

    def choose_scan(self, **choice):
        self.scan_choice.update({k: v for k, v in choice.items() if v})
        if self.source:
            self.show_items(*self.source)

    def clear(self, message="Select a field to plot"):
        self.data = self.frame = self.scan = None
        self.image.setToolTip("")  # the hint for clicking positions belongs to the scan view
        self.items = []
        self.image.clear(message)
        self.line.clear("")
        self.update_image_tools()

    def set_channel_choices(self, choices):
        """Offer the data groups and channels of the selected entry or data group; None: a field is selected."""
        buttons = (self.sidebar.buttons["channel"], self.image_sidebar.buttons["channel"])
        if choices is None:
            for button in buttons:
                button.setEnabled(False)
                button.setToolTip("Channel: select an entry or a data group to choose which of its channels to plot")
            self.channel_popup.hide()
            return
        groups, group, channels, channel = choices
        self.channel_popup.set_choices(groups, group, channels, channel)
        for button in buttons:
            button.setEnabled(True)
            button.setToolTip(f"Channel: {channel} of {group}")

    def choose(self, **choice):
        """Plot the chosen data group or channel. The last channel chosen is kept for other data groups
        and entries that have it; the others show their signal."""
        self.choice.update({k: v for k, v in choice.items() if v})
        if self.source:
            self.show_items(*self.source)

    def show_item(self, path, item_path):
        """Plot one item. For an entry or a data group: the channel chosen in the sidebar."""
        self.show_items(path, [item_path], item_path)

    def target(self, h, item_path, choice=None):
        """The field to plot for an item, and the data groups and channels the sidebar offers for it."""
        choice = choice or self.choice
        choices = data_choices(h, item_path)
        if choices is None:
            return item_path, None
        groups, default = choices
        group = choice["group"] if choice["group"] in groups else default
        channels, signal = channel_names(h[groups[group]])
        channel = choice["channel"] if choice["channel"] in channels else signal
        target = f"{groups[group]}/{channel}" if channel else groups[group]
        return target, (list(groups), group, channels, channel)

    def read(self, path, target):
        """read_plot, kept for the items of the selection: adding an item to it does not read the others again."""
        key = (path, os.path.getmtime(path), target)
        if key not in self.cache:
            try:
                self.cache[key] = read_plot(path, target)
            except Exception as error:
                self.cache[key] = {"message": f"Could not be read: {error}"}
        return key, self.cache[key]

    def show_items(self, path, item_paths, current=None):
        """Plot the selected items: the image shows the current one, the line plot the lines of all of them
        (at the same row or pixel), so that several spectra or interferograms can be compared."""
        item_paths = list(item_paths)
        if not item_paths:
            self.source = None
            return self.clear()
        current = current if current in item_paths else item_paths[0]
        self.source = (path, item_paths, current)
        try:
            with h5py.File(path, "r") as h:
                resolved = [self.target(h, item_path) for item_path in item_paths]
                titles = [entry_title(h, target) for target, _ in resolved]
        except Exception as error:
            return self.clear(f"Could not be read: {error}")
        # The sidebar offers the channels of the current item, else of the first entry or group selected.
        offered = resolved[item_paths.index(current)][1]
        if offered is None:
            offered = next((choices for _, choices in resolved if choices is not None), None)
        self.set_channel_choices(offered)

        targets = [target for target, _ in resolved]
        labels = curve_labels(targets, titles)
        keys, items = [], []
        for target, label in zip(targets, labels):
            key, data = self.read(path, target)
            keys.append(key)
            items.append((label, data))
        keys += [self.scan_key] if self.scan_key in self.cache else []
        self.cache = {key: self.cache[key] for key in keys}  # keep only the selection, and the scan of its spectra
        main = items[item_paths.index(current)]
        if "message" in main[1]:  # the current item has nothing to plot: show the first one that has
            main = next((item for item in items if "message" not in item[1]), main)
        self.items = [item for item in items if "message" not in item[1]] if "message" not in main[1] else []
        self.main = main
        self.show_field(main[1])

    def show_field(self, data):
        self.image.setToolTip("")
        if "message" in data:
            return self.clear(data["message"])
        self.data, self.frame, self.scan = data, None, None
        values, name = data["values"], data["name"]
        if data["rgb"]:
            h, w = values.shape[:2]
            pixel = data["pixel_size"]
            if pixel:
                extent, labels = (0.0, w * pixel, 0.0, h * pixel), ("X (µm)", "Y (µm)")
            else:
                extent, labels = (0.0, float(w), 0.0, float(h)), ("Column", "Row")
            self.image.set_image(values, extent, labels, name, equal_aspect=True, y_down=True, rgb=True)
            self.line.clear("The picture has no line plot")
            self.update_image_tools()
            return
        # Spectra of points, lines and areas: on the scan they were measured on, unless turned off in the sidebar.
        spectra = on_scan(data) or (values.ndim == 1 and any(on_scan(d) for _, d in self.items))
        if spectra and self.image_sidebar.buttons["scan"].isChecked() and self.show_scan_of_spectra():
            self.update_line()
            return
        if values.ndim == 1:
            others = len(self.items) - 1
            self.image.clear(f"{name} has one dimension: it is in the line plot below" if others < 1 else
                             f"{name} of {len(self.items)} items has one dimension: they are in the line plot below")
            self.update_image_tools()
            self.update_line()
            return
        self.frame = image_frame(data)
        self.show_image()
        self.update_line()

    def show_scan_of_spectra(self):
        """For spectra of point measurements, line scans and hyperspectral scans: show the scan they were
        measured on (their related scan) in the image, where update_markers marks their positions.
        False if there is no such scan to show."""
        spots = [data for _, data in self.items if on_scan(data)]
        current = self.main[1] if self.main else {}
        related = current.get("related_scan") or next((data["related_scan"] for data in spots
                                                       if data["related_scan"]), "")
        if not related:
            return False
        path = self.source[0]
        try:
            with h5py.File(path, "r") as h:
                if related not in h:
                    return False
                target, choices = self.target(h, related, self.scan_choice)
        except Exception:
            return False
        key, scan = self.read(path, target)
        if "message" in scan or scan["rgb"] or scan["values"].ndim != 2 or not scan.get("area"):
            return False
        notes = []
        others = sum(1 for data in spots if data["related_scan"] != related)
        if others:
            notes.append(f"{others} {'item' if others == 1 else 'items'} of other scans not marked")
        if abs(scan.get("rotation") or 0.0) > 1e-9:
            notes.append(f"rotated by {scan['rotation']:g}°")
        self.scan, self.scan_key, self.scan_note = scan, key, "; ".join(notes)
        self.image.setToolTip("Click a position of a line or area to plot its spectrum; the arrow keys go to the "
                              "next one" if any(spectra_at_positions(data) for data in spots) else "")
        buttons = self.image_sidebar.buttons
        if choices is not None:
            groups, group, channels, channel = choices
            self.scan_popup.set_choices(groups, group, channels, channel)
            buttons["channel"].setEnabled(True)
            buttons["channel"].setToolTip(f"Channel of the scan: {channel} of {group}")
        self.frame = image_frame(scan)
        self.show_image()
        return True

    def update_markers(self):
        """Mark the positions of the spectra on their scan, in the colours of their curves."""
        if self.scan is None:
            if self.image.markers:
                self.image.set_markers([])
            return
        related = self.scan["path"].split("/")[1]
        area, rotation = self.scan["area"], self.scan.get("rotation") or 0.0
        colors = self.line.item_colors
        markers = []
        for label, data in self.items:
            if label not in self.shown_labels or not on_scan(data) or data["related_scan"].strip("/") != related:
                continue
            color = colors.get(None) if None in colors else colors.get(self.curve_names.get(label, label))
            if color is None:
                continue
            if not spectra_at_positions(data):  # a point
                x, y = to_scan_frame(data["position"], area, rotation)
                markers.append({"x": x, "y": y, "color": color, "label": label, "key": None})
                continue
            entry, picked = data["path"].split("/")[1], self.pick_of(data)
            positions = data["positions"]
            for index in np.ndindex(positions.shape[:-1]):
                x, y = to_scan_frame(tuple(positions[index]), area, rotation)
                markers.append({"x": x, "y": y, "color": color if index == picked else None,
                                "label": f"{label} · {position_text(data, index)}", "key": (entry, index),
                                "spacing": data["spacing"]})
        self.image.set_markers(markers)

    def show_image(self):
        """The image of the current item, or the scan of its spectra, with the corrections chosen in the sidebar."""
        data, frame = self.scan or self.data, self.frame
        values, name = data["values"], data["name"]
        rows, columns = values.shape[:2]
        corrections = self.corrections()
        image = corrected(data, corrections)
        title = name + ("" if values.ndim == 2 else f"  (mean over {' × '.join(map(str, values.shape[2:]))})")
        if self.scan is not None:
            title = f"{data['path'].split('/')[1]} · {title}: where the spectra were measured"
        if corrections:
            title += "  · " + ", ".join({"line_level": "line levelled", "plane_level": "plane levelled"}[c]
                                         for c in corrections)
        if self.scan is not None and self.scan_note:
            title += f"  ({self.scan_note})"
        elif self.scan is None and len(self.items) > 1:
            title = f"{title}  ·  {self.main[0].split(' · ')[0]}"  # its entry; the field is in the title
        mode = frame["mode"] if self.scan is None else None  # on the scan of the spectra a click chooses nothing
        middle = (None if mode is None else (rows // 2,) if mode == "row" and data.get("area")
                  else (0,) if mode == "row" else (rows // 2, columns // 2))
        labels = frame["labels"]
        if self.scan is not None and abs(self.scan.get("rotation") or 0.0) > 1e-9:
            labels = ("X along the scan (µm)", "Y along the scan (µm)")  # its own frame, turned on the scanner
        self.image.set_image(image, frame["extent"], labels, title, data["unit"], data["kind"],
                             equal_aspect=frame["equal"], mode=mode, selection=middle)
        self.update_image_tools()

    def show_pixel(self, row, column):
        """A row or pixel was chosen in the image."""
        self.update_line()

    def update_line(self):
        """The line plot: the row or pixel chosen in the image, of the current item and of the other selected
        items that have the same kind of data (same number of axes, same x axis and unit)."""
        main = self.data
        if main is None or main["rgb"]:
            return
        selection = self.image.selection or (0,)
        row, column = selection[0], (selection[1] if len(selection) == 2 else 0)
        corrections = self.corrections()
        on_its_scan = self.scan is not None  # points, lines and areas are shown on their scan

        def curves(data):
            if on_its_scan and spectra_at_positions(data):
                return curves_at(data, self.pick_of(data))  # the position clicked on the scan
            return curves_of(data, row, column, corrections)

        found = curves(main)
        if found is None:
            return self.line.clear("")
        main_curves, x_label, x_unit, where = found
        name, y_unit = main["name"], y_unit_of(main)
        title = f"{name}, {where}" if where else name
        self.curve_names = {}
        if len(self.items) < 2:
            self.shown_labels = [self.main[0]] if self.main else []
            self.line.show_curves(main_curves, x_label, x_unit, name, y_unit, title)
            return
        named, skipped, capped, shown = [], 0, 0, []
        for label, data in self.items:
            found = None
            same_kind = on_its_scan or data["values"].ndim == main["values"].ndim
            if same_kind and y_unit_of(data) == y_unit:
                found = curves(data)
            if found is None or found[1:3] != (x_label, x_unit):
                skipped += 1
                continue
            shown.append(data["name"])
            legend = label
            if on_its_scan and spectra_at_positions(data):  # which position of the line or area
                legend = f"{label}, {found[3].split(' (')[0]}"
                self.curve_names[label] = legend
            for index, (x, y) in enumerate(found[0]):
                if len(named) >= MAX_CURVES:
                    capped += 1
                    break
                named.append((x, y, legend if index == 0 else None))
        notes = [f"{len(shown)} of {len(self.items)} items, the others have other axes or units"
                 if skipped else f"{len(shown)} items"]
        if capped:
            notes.append(f"first {MAX_CURVES} curves")
        channels = list(dict.fromkeys(shown))
        y_label = ", ".join(channels) if len(channels) <= 3 else "Signal"
        legends = {legend: label for label, legend in self.curve_names.items()}
        self.shown_labels = [legends.get(name, name) for _, _, name in named if name]
        self.line.show_curves(named, x_label, x_unit, y_label, y_unit, f"{title}  ({', '.join(notes)})")


MAX_CURVES = 100  # curves of all selected items together in the line plot
LEGEND_ROWS = 8  # the legend gets a column for every 8 items, and is left out past 4 columns


def entry_title(h, path):
    """The title of the entry an item belongs to, else the entry's name."""
    entry = h[path.split("/")[1]]
    title = entry.get("title")
    if isinstance(title, h5py.Dataset) and title.shape == ():
        value = text(title[()]).strip()
        if value:
            return value
    return entry.name[1:]


def curve_labels(targets, titles):
    """Legend labels of the selected items: their entry titles without the part all of them share, as
    "s1-dark" for "sample-name-s1-dark", and the data group and channel when these differ between items."""
    def common_part(names):
        prefix = os.path.commonprefix(names)
        if len(names) < 2 or prefix in names:
            return 0
        cut = max(prefix.rfind(sep) for sep in "-_ ")  # back to a separator, so "s10" and "s11" keep their "s1"
        return cut + 1
    entries = [target.split("/")[1] for target in targets]
    unique_titles = len(set(titles)) == len(set(entries))
    names = titles if unique_titles else entries
    cut = common_part(sorted(set(names)))
    labels = [name[cut:] or name for name in names]
    rests = ["/".join(target.split("/")[2:]) for target in targets]
    if len(set(rests)) > 1:
        labels = [f"{label} · {rest}" if rest else label for label, rest in zip(labels, rests)]
    return labels


def y_unit_of(data):
    return data["unit"] or ("a.u." if data["kind"] == "amplitude" else "")


def x_values(data, index, row=None):
    """x of the curves: the field's last axis (all of it, or the part of a row or pixel), else the index."""
    x_axis = data["x_axis"]
    if x_axis is None:
        return index, "Index", ""
    values, label, unit = x_axis
    if values.shape == data["values"].shape and row is not None:
        values = values[row]
    return values, label, unit


def row_text(data, row, rows):
    if data.get("area"):
        e = data["area"]
        y = e[2] + (row + 0.5) * (e[3] - e[2]) / rows
        return f"row {row} (y = {y:.3f} µm)"
    first = data["axes"][0] if data["axes"] and data["axes"][0] != "." else "row"
    return f"{first} {row}"


def image_frame(data):
    """How a field of two or more axes is shown as an image: its map (the mean over the axes after the
    first two), the extent in data coordinates, the axis labels, equal axes or not, and what a click chooses."""
    if "frame" in data:
        return data["frame"]
    values = data["values"]
    rows, columns = values.shape[:2]
    if values.ndim == 2:
        image, mode = values, "row"
    else:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # pixels without values
            image = np.nanmean(values.reshape(rows, columns, -1), axis=2)
        mode = "pixel"
    area = data.get("area")
    if area:
        extent, labels, equal = area, ("X (µm)", "Y (µm)"), True
    else:
        x_axis = data["x_axis"]
        if values.ndim == 2 and x_axis is not None and x_axis[0].ndim == 1 and x_axis[0].size > 1:
            x = x_axis[0]
            step = (x[-1] - x[0]) / (x.size - 1)
            extent = (float(x[0] - step / 2), float(x[-1] + step / 2), -0.5, rows - 0.5)
            x_label = f"{x_axis[1]} ({x_axis[2]})" if x_axis[2] else x_axis[1]
        else:
            extent = (-0.5, columns - 0.5, -0.5, rows - 0.5)
            x_label = "Mirror step" if values.ndim == 2 and data["x_axis"] is not None else "Column"
        if extent[0] > extent[1]:
            extent = (-0.5, columns - 0.5, -0.5, rows - 0.5)
        first = data["axes"][0] if data["axes"] and data["axes"][0] != "." else "row"
        labels, equal = (x_label, first.capitalize()), False
    data["frame"] = {"image": image, "extent": extent, "labels": labels, "equal": equal, "mode": mode}
    return data["frame"]


def line_level(image):
    """Subtract the median of every row."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows without values
        median = np.nanmedian(image, axis=1, keepdims=True)
    return image - np.nan_to_num(median)


def plane_level(image):
    """Subtract the plane a + b·column + c·row fitted to the values (x and y order 1)."""
    rows, columns = np.indices(image.shape)
    ok = np.isfinite(image)
    if ok.sum() < 3:
        return image
    design = np.column_stack([np.ones(ok.sum()), columns[ok], rows[ok]])
    coefficients = np.linalg.lstsq(design, image[ok], rcond=None)[0]
    return image - (coefficients[0] + coefficients[1] * columns + coefficients[2] * rows)


CORRECTIONS = {"line_level": line_level, "plane_level": plane_level}  # applied in this order


def corrected(data, corrections):
    """The image of an item with the corrections applied: its values for a 2D field, else its map."""
    image = image_frame(data)["image"]
    if not corrections:
        return image
    kept = data.setdefault("corrected", {})
    if corrections not in kept:
        result = np.asarray(image, dtype=float)
        for name in CORRECTIONS:
            if name in corrections:
                result = CORRECTIONS[name](result)
        kept.clear()  # one set of corrections at a time
        kept[corrections] = result
    return kept[corrections]


def pixel_of(x, y, extent, shape):
    """(row, column) of the pixel at data coordinates (x, y); may be outside the image."""
    e = extent
    return (math.floor((y - e[2]) / (e[3] - e[2]) * shape[0]),
            math.floor((x - e[0]) / (e[1] - e[0]) * shape[1]))


def curves_of(data, row=0, column=0, corrections=()):
    """The curves of an item at a row (2D) or pixel (3D, 4D): ([(x, y)], x label, x unit, where), or None
    when the item has no such row or pixel. The rows of a 2D field are taken with the image corrections, as shown."""
    values = data["values"]
    if values.ndim == 1:
        x, x_label, x_unit = x_values(data, np.arange(values.size))
        return [(x, values)], x_label, x_unit, ""
    if row >= values.shape[0]:
        return None
    if values.ndim == 2:
        curve = corrected(data, corrections)[row]
        x, x_label, x_unit = row_x(data, row)
        return [(x, curve)], x_label, x_unit, row_text(data, row, values.shape[0])
    if column >= values.shape[1]:
        return None
    part = values[row, column]
    x, x_label, x_unit = x_values(data, np.arange(part.shape[-1]), (row, column))
    return several(part, x, x_label, x_unit, f"pixel row {row}, column {column}")


def row_x(data, row):
    """x of a row of a 2D field: the scan's x in µm, else its axis."""
    columns = data["values"].shape[1]
    area = data.get("area")
    if area:
        step = (area[1] - area[0]) / columns
        return area[0] + step * (np.arange(columns) + 0.5), "X", "µm"
    return x_values(data, np.arange(columns), row)


def several(part, x, x_label, x_unit, where):
    """The curves of one pixel: one, or one per run (at most 50)."""
    every = part.reshape(-1, part.shape[-1])
    xs = np.broadcast_to(x, part.shape).reshape(-1, part.shape[-1])
    extra = f", {every.shape[0]} curves" if every.shape[0] > 1 else ""
    return list(zip(xs[:50], every[:50])), x_label, x_unit, where + extra
