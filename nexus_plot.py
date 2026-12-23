"""Plot panel of the NeXus browser: an image on top and a line plot below, in the style of the SnowDrift step scan app.

What is shown depends on the selected field (a group shows its default signal):

- 1D field, e.g. a spectrum: the line plot, against its axis (wavenumber, ...).
- 2D field: the image. A click on it chooses a row, which the line plot shows. Scan images have
  their axes in µm, with y pointing up (row 0 is the lowest scanner y).
- 3D or 4D field of a hyperspectral scan: the image is the map, averaged over the other axes.
  A click on a pixel shows its spectrum or its interferograms.
- The overview picture: the image, as the picture was taken.

Image: mouse wheel zooms, dragging moves, double-click shows everything again, the arrow keys move the
chosen row or pixel. Right-click for the colormap.
"""
import math
import os

import h5py
import numpy as np
from qtpy import API_NAME
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QBrush, QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRegion
from qtpy.QtWidgets import QLabel, QMenu, QSizePolicy, QSplitter, QVBoxLayout, QWidget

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
_luts = {}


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


# -- reading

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
        return plot


# -- image

class ImagePanel(QWidget):
    """An image with axes and a colorbar, drawn as the image preview of the step scan app."""

    pixel_selected = Signal(int, int)  # row, column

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
        self.range = None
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
        self.message, self.title, self.hover = message, "", ""
        self.update()

    def set_image(self, values, extent, labels, title, unit="", kind="other", equal_aspect=False,
                  y_down=False, mode=None, selection=None, rgb=False):
        same_frame = (self.qimage is not None and self.extent == extent and self.values is not None and not rgb
                      and values.shape[:2] == self.values.shape[:2])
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
        x, y = self.to_data(point)
        e = self.extent
        column = math.floor((x - e[0]) / (e[1] - e[0]) * shape[1])
        row = math.floor((y - e[2]) / (e[3] - e[2]) * shape[0])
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
        painter.restore()
        self.draw_axes(painter, canvas)
        self.draw_colorbar(painter, canvas)
        painter.setPen(QColor(self.colors["text"]))
        painter.drawText(QRectF(canvas.left(), 6, canvas.width(), 20),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.title)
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
        peak = max(abs(low), abs(high))
        exponent = math.floor(math.log10(peak)) if peak > 0 else 0
        if -3 <= exponent <= 3:
            exponent = 0
        scale = 10.0 ** exponent
        top = " ".join(t for t in (f"×10^{exponent}" if exponent else "", self.unit) if t)
        if top:
            painter.drawText(QPointF(bar.left(), bar.top() - 8), top)
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = bar.bottom() - fraction * bar.height()
            painter.drawLine(QPointF(bar.right(), y), QPointF(bar.right() + 4, y))
            painter.drawText(QPointF(bar.right() + 7, y + metrics.ascent() / 2.0 - 1),
                             f"{(low + fraction * (high - low)) / scale:.4g}")

    # -- mouse and keys
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.qimage is not None:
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
        if self._press is not None and not self._dragged and self.mode and self.values is not None:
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
        return text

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

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.colors = {"editor": "#1e1e1e", "text": "#f1f1f1", "axis": "#b0b0b0", "muted": "#a0a0a0", "curve": "#4fc3f7"}
        self.last = None
        if pg is None:
            self.plot = None
            layout.addWidget(QLabel("Install pyqtgraph to show the line plot"))
            return
        self.plot = RoundedPlotWidget()
        self.plot.getPlotItem().layout.setContentsMargins(12, 10, 12, 8)
        self.plot.setMinimumHeight(120)
        for axis in ("bottom", "left"):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)  # keep cm⁻¹, µm and rad as written
        self.plot.getViewBox().setAutoVisible(y=True)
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
        if self.last:
            self.show_curves(*self.last)

    def clear(self, message):
        self.last = None
        if self.plot is None:
            return
        self.plot.clear()
        self.plot.setLabel("bottom", "")
        self.plot.setLabel("left", "")
        self.plot.setTitle(message, color=self.colors["muted"], size="10pt")

    def show_curves(self, curves, x_label, x_unit, y_label, y_unit, title):
        """curves: [(x, y)]. One curve gets the theme colour, several get distinct colours."""
        self.last = (curves, x_label, x_unit, y_label, y_unit, title)
        if self.plot is None:
            return
        self.plot.clear()
        self.plot.setTitle(title, color=self.colors["text"], size="10pt")
        self.plot.setLabel("bottom", x_label, units=x_unit or None)
        self.plot.setLabel("left", y_label, units=y_unit or None)
        for i, (x, y) in enumerate(curves):
            color = self.colors["curve"] if len(curves) == 1 else CURVE_COLORS[i % len(CURVE_COLORS)]
            self.plot.plot(x, y, pen=pg.mkPen(color, width=2 if len(curves) == 1 else 1), connect="finite")
        self.plot.getViewBox().enableAutoRange()


# -- the panel

class PlotPanel(QSplitter):
    """Image on top, line plot below. A row or pixel chosen in the image is shown in the line plot."""

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Vertical, parent)
        self.setChildrenCollapsible(False)
        self.image = ImagePanel()
        self.line = LinePlot()
        self.addWidget(self.image)
        self.addWidget(self.line)
        self.setStretchFactor(0, 3)
        self.setStretchFactor(1, 2)
        self.data = None
        self.image.pixel_selected.connect(self.show_pixel)

    def set_theme(self, colors):
        self.image.set_theme(colors)
        self.line.set_theme(colors)

    def clear(self, message="Select a field to plot"):
        self.data = None
        self.image.clear(message)
        self.line.clear("")

    def show_item(self, path, item_path):
        try:
            data = read_plot(path, item_path)
        except Exception as error:
            return self.clear(f"Could not be read: {error}")
        if "message" in data:
            return self.clear(data["message"])
        self.data = data
        values, name, unit = data["values"], data["name"], data["unit"]
        if data["rgb"]:
            h, w = values.shape[:2]
            pixel = data["pixel_size"]
            if pixel:
                extent, labels = (0.0, w * pixel, 0.0, h * pixel), ("X (µm)", "Y (µm)")
            else:
                extent, labels = (0.0, float(w), 0.0, float(h)), ("Column", "Row")
            self.image.set_image(values, extent, labels, name, equal_aspect=True, y_down=True, rgb=True)
            self.line.clear("The picture has no line plot")
            return
        if values.ndim == 1:
            self.image.clear(f"{name} has one dimension: it is in the line plot below")
            x, x_label, x_unit = self.x_values(np.arange(values.size))
            self.line.show_curves([(x, values)], x_label, x_unit, name, self.y_unit(), name)
            return
        area = data.get("area")
        rows, columns = values.shape[:2]
        if values.ndim == 2:
            image, mode = values, "row"
        else:
            with np.errstate(all="ignore"):
                image = np.nanmean(values.reshape(rows, columns, -1), axis=2)
            mode = "pixel"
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
        middle = (rows // 2,) if mode == "row" and area else (0,) if mode == "row" else (rows // 2, columns // 2)
        title = name + ("" if values.ndim == 2 else f"  (mean over {' × '.join(map(str, values.shape[2:]))})")
        self.image.set_image(image, extent, labels, title, unit, data["kind"], equal_aspect=equal,
                             mode=mode, selection=middle)
        selection = self.image.selection
        self.show_pixel(selection[0], selection[1] if len(selection) == 2 else 0)

    def y_unit(self):
        unit = self.data["unit"]
        return unit or ("a.u." if self.data["kind"] == "amplitude" else "")

    def x_values(self, index, row=None):
        """x of the curves: the field's last axis (all of it, or the part of a row or pixel), else the index."""
        x_axis = self.data["x_axis"]
        if x_axis is None:
            return index, "Index", ""
        values, label, unit = x_axis
        if values.shape == self.data["values"].shape and row is not None:
            values = values[row]
        return values, label, unit

    def show_pixel(self, row, column):
        """Show a row of a 2D field, or the data of one pixel of a map, in the line plot."""
        if self.data is None or self.data["rgb"]:
            return
        values, name = self.data["values"], self.data["name"]
        area = self.data.get("area")
        if values.ndim == 2:
            curve = values[row]
            if area:
                x0, x1 = area[0], area[1]
                step = (x1 - x0) / curve.size
                x, x_label, x_unit = x0 + step * (np.arange(curve.size) + 0.5), "X", "µm"
            else:
                x, x_label, x_unit = self.x_values(np.arange(curve.size), row)
            where = self.row_text(row, values.shape[0])
            self.line.show_curves([(x, curve)], x_label, x_unit, name, self.y_unit(), f"{name}, {where}")
            return
        part = values[row, column]
        x, x_label, x_unit = self.x_values(np.arange(part.shape[-1]), (row, column))
        curves = part.reshape(-1, part.shape[-1])[:50]
        xs = np.broadcast_to(x, part.shape).reshape(-1, part.shape[-1])[:50]
        extra = f", {part.reshape(-1, part.shape[-1]).shape[0]} curves" if curves.shape[0] > 1 else ""
        self.line.show_curves(list(zip(xs, curves)), x_label, x_unit, name, self.y_unit(),
                              f"{name}, pixel row {row}, column {column}{extra}")

    def row_text(self, row, rows):
        first = self.data["axes"][0] if self.data["axes"] and self.data["axes"][0] != "." else "row"
        if self.data.get("area"):
            e = self.data["area"]
            y = e[2] + (row + 0.5) * (e[3] - e[2]) / rows
            return f"row {row} (y = {y:.3f} µm)"
        return f"{first} {row}"
