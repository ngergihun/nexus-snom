"""Browse folders of NeXus files and look inside them.

    python nexus_browser.py                 open example_session.nxs, the example next to this script
    python nexus_browser.py FOLDER_OR_FILE  start in this folder, or open this file

Left: the folders, with only the NeXus files in them (the panel collapses to a strip: Ctrl/⌘+B). Right of it: the content of the selected file,
with the NeXus class, type, shape, unit and value of every group and field. Below: the attributes and
the full value of the selected item. On the right: an image and a line plot of the selected item
(see nexus_plot.py). Ctrl/⌘-click and Shift-click select several items, e.g. several nanoFTIR entries,
whose spectra or interferograms the line plot then shows together.

Needs Qt for Python: PySide6, PyQt6 or PyQt5, through qtpy. The look is the Visual Studio theme of
vs_theme.py, dark or light (View > Theme).
"""
import html
import os
import pathlib
import re
import sys
from dataclasses import dataclass, field

import h5py
import numpy as np
from qtpy.QtCore import QDir, QPointF, QRectF, QSettings, QSize, QSortFilterProxyModel, Qt, QTimer, Signal
from qtpy.QtGui import (QAction, QActionGroup, QBrush, QColor, QGuiApplication, QIcon, QKeySequence, QPainter, QPen,
                        QPixmap)
from qtpy.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QTextBrowser,
    QToolButton,
    QTreeView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nexus_plot import PLOT_STYLE, PlotPanel
from vs_theme import THEMES, apply_theme, set_dark_title_bar

try:
    from qtpy.QtWidgets import QFileSystemModel
except ImportError:
    from qtpy.QtGui import QFileSystemModel

EXTENSIONS = {".nxs", ".nx", ".nx5", ".h5", ".hdf5", ".hdf"}
EXAMPLE = pathlib.Path(__file__).resolve().with_name("example_session.nxs")  # opened when no file is given
Policy = QSizePolicy.Policy


# -- reading

def is_nexus_file(path):
    """True for an HDF5 file with a NeXus structure: an NXroot, or at least one NXentry at the top."""
    if os.path.splitext(path)[1].lower() not in EXTENSIONS:
        return False
    try:
        if not h5py.is_hdf5(path):
            return False
        with h5py.File(path, "r") as h:
            if text(h.attrs.get("NX_class")) == "NXroot":
                return True
            return any(text(g.attrs.get("NX_class")) == "NXentry" for g in h.values() if isinstance(g, h5py.Group))
    except Exception:  # unreadable, locked or being written
        return False


def text(value):
    """An attribute or value as text: bytes decoded, arrays as lists."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.ndarray):
        return ", ".join(text(v) for v in value.ravel())
    if isinstance(value, (float, np.floating)):
        return f"{value:.10g}"
    return str(value)


def short(value, width=80):
    """The first line, shortened."""
    first, *rest = value.split("\n", 1) or [""]
    if rest or len(first) > width:
        return first[:width - 1].rstrip() + "…"
    return first


def shape_text(shape):
    return " × ".join(str(n) for n in shape) if shape else "scalar"


def dataset_value(ds, limit=8):
    """The value of a small dataset as text. Large arrays give an empty text."""
    if ds.size == 0:
        return "empty"
    if ds.size > limit:
        return ""
    if h5py.check_string_dtype(ds.dtype) or ds.dtype.kind in "SUO":
        value = ds.asstr()[()] if h5py.check_string_dtype(ds.dtype) else ds[()]
    else:
        value = ds[()]
    return text(value)


def type_text(dtype):
    if h5py.check_string_dtype(dtype) or dtype.kind in "SUO":
        return "string"
    return dtype.name


@dataclass
class Node:
    """A group or field of the file, read once so that the file can be closed again."""
    name: str
    path: str
    is_group: bool
    nxclass: str = ""
    dtype: str = ""
    shape: tuple = ()
    units: str = ""
    value: str = ""
    attrs: dict = field(default_factory=dict)
    children: list = field(default_factory=list)


def read_structure(path):
    """The tree of groups and fields of a NeXus file, with attributes and the values of small fields."""
    def node(name, item):
        attrs = {k: text(v) for k, v in item.attrs.items()}
        if isinstance(item, h5py.Group):
            n = Node(name, item.name, True, nxclass=attrs.get("NX_class", ""), attrs=attrs)
            n.children = [node(k, item[k]) for k in item]
            if n.nxclass == "NXentry" and "title" in item and isinstance(item["title"], h5py.Dataset):
                n.value = dataset_value(item["title"])
            elif "signal" in attrs:
                n.value = f"signal: {attrs['signal']}"
            if attrs.get("available") == "False":
                n.value = "empty" + (f" ({n.value})" if n.value else "")
            return n
        return Node(name, item.name, False, dtype=type_text(item.dtype), shape=item.shape,
                    units=attrs.get("units", ""), value=dataset_value(item), attrs=attrs)

    with h5py.File(path, "r") as h:
        root = node("/", h)
    return root


def describe_file(path, root):
    """A few lines about the file for the Info box, as HTML."""
    size = os.path.getsize(path)
    size = f"{size / 2**20:.1f} MiB" if size >= 2**20 else f"{size / 2**10:.0f} KiB"
    lines = [f"<b>{html.escape(os.path.basename(path))}</b>", size]
    a = root.attrs
    if a.get("format_name"):
        lines.append(f"{html.escape(a['format_name'])} {html.escape(a.get('format_version', ''))}".strip())
    if a.get("file_time"):
        lines.append(f"written {html.escape(a['file_time'][:19].replace('T', ' '))}")
    kinds = {}
    for entry in root.children:
        kind = re.sub(r"_\d+$", "", entry.name)
        kinds[kind] = kinds.get(kind, 0) + 1
    if kinds:
        lines.append(", ".join(f"{n} {k}" for k, n in kinds.items()))
    return "<br>".join(lines)


# -- address bar, as in the file browser of orange-snom

class AddressBarLabel(QLabel):
    clicked = Signal()

    def __init__(self, txt, interact=True):
        super().__init__(f" {txt} ")
        self.interaction_allowed = interact
        self.setObjectName("crumb" if interact else "crumbSeparator")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if interact:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(Policy.Preferred, Policy.Preferred)
        self.setFixedWidth(self.fontMetrics().horizontalAdvance(self.text()) + 4)

    def mousePressEvent(self, event):
        if self.interaction_allowed and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


class AddressBar(QWidget):
    """The parts of the folder path. A click on one goes to that folder."""
    directoryClicked = Signal(str)

    def __init__(self):
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setObjectName("addressBar")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.sub_frame = QWidget()
        self.sub_layout = QHBoxLayout(self.sub_frame)
        self.sub_layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.sub_layout.setContentsMargins(4, 2, 4, 2)
        self.sub_layout.setSpacing(0)
        layout.addWidget(self.sub_frame)
        self.path_parts = ()

    def update_address(self, path):
        while self.sub_layout.count():
            label = self.sub_layout.takeAt(0).widget()
            label.hide()
            label.deleteLater()
        self.path_parts = pathlib.PurePath(path).parts
        self.sub_layout.addWidget(AddressBarLabel("...", interact=False))
        for i, part in enumerate(self.path_parts):
            label = AddressBarLabel(part.split("\\")[0] if "\\" in part else part)
            label.clicked.connect(lambda i=i: self.directoryClicked.emit(str(pathlib.PurePath(*self.path_parts[:i + 1]))))
            self.sub_layout.addWidget(label)
            if i < len(self.path_parts) - 1 and not part.endswith(("/", "\\")):
                self.sub_layout.addWidget(AddressBarLabel("/", interact=False))
        self.resize_to_fit(self.width())

    def resize_to_fit(self, maxsize):
        """Replace the first parts of the path with "..." until the rest fits."""
        if not self.sub_layout.count():
            return
        ddd, *labels = [self.sub_layout.itemAt(i).widget() for i in range(self.sub_layout.count())]
        margins = self.sub_layout.contentsMargins()
        width = margins.left() + margins.right() + sum(label.minimumWidth() for label in labels)
        hidden = 0
        while width > maxsize and hidden < len(labels) - 1:
            if hidden == 0:
                width += ddd.minimumWidth()
            width -= labels[hidden].minimumWidth()
            hidden += 1
        ddd.setVisible(hidden > 0)
        for i, label in enumerate(labels):
            label.setVisible(i >= hidden)
        self.sub_frame.setFixedWidth(width)

    def resizeEvent(self, event):
        self.resize_to_fit(event.size().width())


# -- file tree

class NexusFileProxyModel(QSortFilterProxyModel):
    """Show the folders, and the files that are NeXus files and match the filter."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pattern = re.compile("")
        self._checked = {}  # (path, modified, size): is a NeXus file

    def set_name_filter(self, pattern):
        try:
            self._pattern = re.compile(pattern, re.IGNORECASE)
        except re.error:  # not a regular expression: search for the text itself
            self._pattern = re.compile(re.escape(pattern), re.IGNORECASE)
        self.invalidateFilter()

    def is_nexus(self, source_index):
        model = self.sourceModel()
        path = model.filePath(source_index)
        key = (path, model.lastModified(source_index).toMSecsSinceEpoch(), model.size(source_index))
        if key not in self._checked:
            self._checked[key] = is_nexus_file(path)
        return self._checked[key]

    def filterAcceptsRow(self, source_row, source_parent):
        model = self.sourceModel()
        index = model.index(source_row, 0, source_parent)
        if model.isDir(index):
            return True
        return self._pattern.search(model.fileName(index)) is not None and self.is_nexus(index)

    def path_of(self, index):
        """(path, is a folder) of a row of the tree."""
        source = self.mapToSource(index.sibling(index.row(), 0))
        return os.path.normpath(self.sourceModel().filePath(source)), self.sourceModel().isDir(source)


# -- content tree

class ContentTree(QTreeWidget):
    COLUMNS = ("Name", "Class / type", "Shape", "Unit", "Value")

    def __init__(self):
        super().__init__()
        self.setHeaderLabels(self.COLUMNS)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)  # Ctrl/⌘- and Shift-click: several items
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.context_menu)
        header = self.header()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        style = self.style()
        self.group_icon = style.standardIcon(QStyle.StandardPixmap.SP_DirIcon)
        self.field_icon = style.standardIcon(QStyle.StandardPixmap.SP_FileIcon)
        copy = QAction("Copy path", self, shortcut=QKeySequence.StandardKey.Copy,
                       shortcutContext=Qt.ShortcutContext.WidgetShortcut, triggered=self.copy_path)
        self.addAction(copy)
        self.root = None
        self.empty_brush = QBrush(QColor("#808080"))
        for column, width in enumerate((300, 130, 90, 60)):
            self.setColumnWidth(column, width)

    def show_structure(self, root):
        """Fill the tree. Groups that were open stay open, and the same items stay selected."""
        expanded = {item.data(0, Qt.ItemDataRole.UserRole).path for item in self.all_items() if item.isExpanded()}
        selected = set(self.selected_paths())
        current = self.currentItem()
        current = current.data(0, Qt.ItemDataRole.UserRole).path if current else None
        # Quiet while refilling: the window shows the selected item once, afterwards.
        blocked = self.blockSignals(True)
        try:
            self.clear()
            self.root = root
            if root is None:
                return
            for child in root.children:
                self.addTopLevelItem(self.make_item(child))
            for item in self.all_items():
                node = item.data(0, Qt.ItemDataRole.UserRole)
                if node.path in expanded:
                    item.setExpanded(True)
                if node.path == current:
                    self.setCurrentItem(item)
            for item in self.all_items():
                if item.data(0, Qt.ItemDataRole.UserRole).path in selected:
                    item.setSelected(True)
        finally:
            self.blockSignals(blocked)

    def selected_paths(self):
        """Paths of the selected items, in the order of the tree."""
        return [item.data(0, Qt.ItemDataRole.UserRole).path for item in self.all_items() if item.isSelected()]

    def make_item(self, node):
        if node.is_group:
            item = QTreeWidgetItem([node.name, node.nxclass, "", "", node.value])
            item.setIcon(0, self.group_icon)
            if node.value.startswith("empty"):
                for column in range(len(self.COLUMNS)):
                    item.setForeground(column, self.empty_brush)
        else:
            item = QTreeWidgetItem([node.name, node.dtype, shape_text(node.shape), node.units, short(node.value)])
            item.setIcon(0, self.field_icon)
        item.setData(0, Qt.ItemDataRole.UserRole, node)
        item.setToolTip(0, node.path)
        if node.value:
            item.setToolTip(4, short(node.value, 300))
        for child in node.children:
            item.addChild(self.make_item(child))
        return item

    def all_items(self, parent=None):
        parent = parent or self.invisibleRootItem()
        for i in range(parent.childCount()):
            child = parent.child(i)
            yield child
            yield from self.all_items(child)

    def apply_filter(self, pattern):
        """Show the items whose name or path contains the text, with the groups above them."""
        pattern = pattern.strip().lower()

        def visit(item):
            node = item.data(0, Qt.ItemDataRole.UserRole)
            matches = not pattern or pattern in node.name.lower() or pattern in node.value.lower()
            below = [visit(item.child(i)) for i in range(item.childCount())]
            shown = matches or any(below)
            item.setHidden(not shown)
            if pattern and any(below):
                item.setExpanded(True)
            return shown

        root = self.invisibleRootItem()
        for i in range(root.childCount()):
            visit(root.child(i))

    def copy_path(self):
        item = self.currentItem()
        if item:
            QGuiApplication.clipboard().setText(item.data(0, Qt.ItemDataRole.UserRole).path)

    def context_menu(self, position):
        item = self.itemAt(position)
        if not item:
            return
        node = item.data(0, Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        menu.addAction("Copy path", lambda: QGuiApplication.clipboard().setText(node.path))
        if node.value:
            menu.addAction("Copy value", lambda: QGuiApplication.clipboard().setText(node.value))
        menu.addSeparator()
        menu.addAction("Expand all", self.expandAll)
        menu.addAction("Collapse all", self.collapseAll)
        menu.exec(self.viewport().mapToGlobal(position))


def details_html(path, node, muted="#808080"):
    """Everything about one item: path, type, value or statistics, and all attributes."""
    rows = []
    if node.is_group:
        rows.append(("NeXus class", node.nxclass or "—"))
        rows.append(("Contains", f"{len(node.children)} item{'s' * (len(node.children) != 1)}"))
    else:
        rows += [("Type", node.dtype), ("Shape", shape_text(node.shape))]
        if node.units:
            rows.append(("Unit", node.units))
    value = ""
    if not node.is_group:
        try:
            with h5py.File(path, "r") as h:
                ds = h[node.path]
                if ds.size and ds.size <= 1000 and (h5py.check_string_dtype(ds.dtype) or ds.dtype.kind in "SUO"):
                    value = text(ds.asstr()[()] if h5py.check_string_dtype(ds.dtype) else ds[()])
                elif ds.size and ds.size <= 1000:
                    value = text(ds[()])
                elif ds.size and ds.dtype.kind in "iufb" and ds.size <= 50_000_000:
                    data = ds[()]
                    finite = data[np.isfinite(data)] if data.dtype.kind == "f" else data
                    if finite.size:
                        rows += [("Minimum", f"{finite.min():.6g}"), ("Maximum", f"{finite.max():.6g}"),
                                 ("Mean", f"{finite.mean():.6g}")]
                    if finite.size < data.size:
                        rows.append(("Not a number", f"{data.size - finite.size} of {data.size} values"))
        except Exception as error:
            value = f"could not be read: {error}"
    out = [f"<p><b>{html.escape(node.path)}</b></p><table cellspacing=0 cellpadding=2>"]
    out += [f"<tr><td style='color:{muted};padding-right:12px'>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>"
            for k, v in rows]
    out.append("</table>")
    if value:
        tag = "pre" if "\n" in value or len(value) > 120 else "p"
        out.append(f"<p style='color:{muted};margin-bottom:2px'>Value</p><{tag} style='white-space:pre-wrap'>{html.escape(value)}</{tag}>")
    attrs = {k: v for k, v in node.attrs.items()}
    if attrs:
        out.append(f"<p style='color:{muted};margin-bottom:2px'>Attributes</p><table cellspacing=0 cellpadding=2>")
        out += [f"<tr><td style='padding-right:12px'><code>@{html.escape(k)}</code></td><td>{html.escape(short(v, 200))}</td></tr>"
                for k, v in attrs.items()]
        out.append("</table>")
    return "".join(out)


# -- window

# Rules for the parts of this window, added to the theme. Same fields as vs_theme.STYLE.
EXTRA_STYLE = """
#dockTitle { background: %(frame)s; border: 1px solid %(border)s; border-bottom: 2px solid %(accent)s; }
#dockTitle QLabel { background: transparent; }
#dockTitle QToolButton { background: transparent; border: none; padding: 2px; }
#dockTitle QToolButton:hover { background: %(hover)s; }
#collapsedStrip { background: %(panel)s; border: 1px solid %(border)s; border-top: none; }
#panelTitle { background: %(frame)s; padding: 6px 8px; border: 1px solid %(border)s; border-bottom: 2px solid %(accent)s; }
#addressBar { background: %(field)s; border: 1px solid %(field_border)s; }
#toolWindow #crumb { color: %(text)s; }
#crumb:hover { background: %(hover)s; }
#toolWindow QTreeView { border-top: 1px solid %(border)s; alternate-background-color: %(frame)s; }
#toolWindow QLabel#info { padding: 4px 2px 0 2px; }
QTextBrowser { background: %(panel)s; border: none; }
QHeaderView::up-arrow { image: url("%(icons)s/up.svg"); width: 9px; height: 9px; subcontrol-position: center right; }
QHeaderView::down-arrow { image: url("%(icons)s/down.svg"); width: 9px; height: 9px; subcontrol-position: center right; }
"""


def line_icon(path, color, size=12):
    """An icon of straight strokes, as the icons of the theme: path is a list of polylines of (x, y) in 0..12."""
    scale = 2  # sharp on high-resolution screens
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(color), 1.4 * scale * size / 12))
    for line in path:
        points = [QPointF(x * scale * size / 12, y * scale * size / 12) for x, y in line]
        for a, b in zip(points, points[1:]):
            painter.drawLine(a, b)
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return QIcon(pixmap)


ICON_PATHS = {
    "collapse": [[(7.5, 2.5), (4, 6), (7.5, 9.5)]], "expand": [[(4.5, 2.5), (8, 6), (4.5, 9.5)]],
    "close": [[(3, 3), (9, 9)], [(9, 3), (3, 9)]],
    "float": [[(2.5, 3), (9.5, 3), (9.5, 9.5), (2.5, 9.5), (2.5, 3)], [(2.5, 4), (9.5, 4)]],
}


class DockTitle(QFrame):
    """Title bar of a dock that can collapse to a narrow strip, in the look of the other dock titles.

    Expanded: a collapse button, the title, float and close buttons. Collapsed: only a button to expand."""

    collapse_clicked = Signal()

    def __init__(self, dock):
        super().__init__()
        self.setObjectName("dockTitle")
        self.dock = dock
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 3, 4, 3)
        layout.setSpacing(2)
        self.toggle = QToolButton()
        self.toggle.clicked.connect(self.collapse_clicked.emit)
        self.label = QLabel(dock.windowTitle())
        self.float_button = QToolButton()
        self.float_button.setToolTip("Float")
        self.float_button.clicked.connect(lambda: dock.setFloating(not dock.isFloating()))
        self.close_button = QToolButton()
        self.close_button.setToolTip("Close (View menu to show it again)")
        self.close_button.clicked.connect(dock.close)
        for button in (self.toggle, self.float_button, self.close_button):
            button.setIconSize(QSize(12, 12))  # as the buttons of the other dock titles
        layout.addWidget(self.toggle)
        layout.addWidget(self.label, 1)
        layout.addWidget(self.float_button)
        layout.addWidget(self.close_button)
        self.collapsed = False
        self.color = "#f1f1f1"
        self.set_collapsed(False)

    def set_theme(self, colors):
        self.color = colors["text"]
        self.float_button.setIcon(line_icon(ICON_PATHS["float"], self.color))
        self.close_button.setIcon(line_icon(ICON_PATHS["close"], self.color))
        self.set_collapsed(self.collapsed)

    def set_collapsed(self, collapsed):
        self.collapsed = collapsed
        for widget in (self.label, self.float_button, self.close_button):
            widget.setVisible(not collapsed)
        self.toggle.setIcon(line_icon(ICON_PATHS["expand" if collapsed else "collapse"], self.color))
        self.toggle.setToolTip(f"{'Expand' if collapsed else 'Collapse'} the {self.dock.windowTitle().lower()} (Ctrl+B)")


class CollapsedStrip(QWidget):
    """What a collapsed dock shows: its title written downwards. A click expands it."""

    clicked = Signal()

    def __init__(self, title):
        super().__init__()
        self.setObjectName("collapsedStrip")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.title = title
        self.color = "#a0a0a0"
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"Expand the {title.lower()} (Ctrl+B)")

    def set_theme(self, colors):
        self.color = colors["muted"]
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setPen(QColor(self.color))
        painter.translate(self.width() / 2 + 5, 12)
        painter.rotate(90)
        painter.drawText(QRectF(0, 0, max(self.height() - 24, 10), 14), Qt.AlignmentFlag.AlignLeft, self.title)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


def tool_window(*widgets, margins=6):
    """A panel in the style of a Visual Studio tool window, holding the widgets one below the other."""
    frame = QFrame()
    frame.setObjectName("toolWindow")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(margins, margins, margins, margins)
    layout.setSpacing(6)
    for widget in widgets:
        if isinstance(widget, QHBoxLayout):
            layout.addLayout(widget)
        else:
            layout.addWidget(widget)
    return frame


class Browser(QMainWindow):
    def __init__(self, start=None):
        super().__init__()
        self.setWindowTitle("NeXus SNOM browser")
        self.settings = QSettings("nexus-snom", "nexus_browser")
        self.file_path = None
        self.root = None
        self.colors = THEMES["Dark"]

        start = pathlib.Path(start).expanduser().resolve() if start else None
        folder = str(start.parent if start and start.is_file() else start or self.settings.value("folder", os.getcwd()))
        if not os.path.isdir(folder):
            folder = os.path.expanduser("~")
        self.folder = folder

        self.explorer = self.add_dock("Explorer", self.explorer_panel(folder), Qt.DockWidgetArea.LeftDockWidgetArea)
        self.make_collapsible(self.explorer)
        self.setCentralWidget(self.content_panel())
        self.details_dock = self.add_dock("Details", self.details_panel(), Qt.DockWidgetArea.BottomDockWidgetArea)
        self.plot = PlotPanel()
        self.plot_dock = self.add_dock("Plot", tool_window(self.plot, margins=0), Qt.DockWidgetArea.RightDockWidgetArea)
        # The explorer and the plot take the whole height, the details stay below the content.
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self.plot_dock.visibilityChanged.connect(self.plot_shown)
        self.add_menus()

        self.status = QLabel("No file opened")
        self.status_right = QLabel()
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.status_right)
        self.statusBar().setSizeGripEnabled(False)

        self.resize(1700, 900)
        self.resizeDocks([self.explorer, self.plot_dock], [400, 620], Qt.Orientation.Horizontal)
        self.resizeDocks([self.details_dock], [230], Qt.Orientation.Vertical)
        if self.settings.value("geometry"):
            self.restoreGeometry(self.settings.value("geometry"))
        if self.settings.value("state"):
            self.restoreState(self.settings.value("state"))
        theme = self.settings.value("theme", "Dark")
        self.set_theme(theme if theme in THEMES else "Dark")
        if str(self.settings.value("explorer_collapsed", "false")).lower() == "true":
            self.set_explorer_collapsed(True)

        self.jump_to_folder(folder)
        if start and start.is_file():
            self.open_file(str(start))
            self.select_in_tree(str(start))
        self.update_status()

    # -- layout
    def add_dock(self, title, widget, area):
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        self.addDockWidget(area, dock)
        return dock

    COLLAPSED_WIDTH = 30

    def make_collapsible(self, dock):
        """The explorer can collapse to a strip at the side of the window, to leave the room to the content and
        the plot, as the side bar of Visual Studio Code."""
        self.explorer_title = DockTitle(dock)
        self.explorer_title.collapse_clicked.connect(lambda: self.set_explorer_collapsed(not self.explorer_collapsed))
        dock.setTitleBarWidget(self.explorer_title)
        self.explorer_strip = CollapsedStrip(dock.windowTitle())
        self.explorer_strip.clicked.connect(lambda: self.set_explorer_collapsed(False))
        self.explorer_stack = QStackedWidget()
        self.explorer_stack.addWidget(dock.widget())
        self.explorer_stack.addWidget(self.explorer_strip)
        dock.setWidget(self.explorer_stack)
        self.explorer_collapsed = False
        self.explorer_width = int(self.settings.value("explorer_width", 400))

    def set_explorer_collapsed(self, collapsed):
        dock = self.explorer
        if collapsed == self.explorer_collapsed:
            return
        if collapsed:
            if dock.isFloating():  # back to the side; it opens again as wide as it was there
                dock.setFloating(False)
            elif dock.isVisible():
                self.explorer_width = max(dock.width(), 150)
                self.settings.setValue("explorer_width", self.explorer_width)
            dock.show()
            self.explorer_stack.setCurrentIndex(1)
            dock.setFixedWidth(self.COLLAPSED_WIDTH)
        else:
            self.explorer_stack.setCurrentIndex(0)
            dock.setMinimumWidth(0)
            dock.setMaximumWidth(16777215)  # QWIDGETSIZE_MAX
            dock.show()
            self.resizeDocks([dock], [self.explorer_width], Qt.Orientation.Horizontal)
        self.explorer_collapsed = collapsed
        self.explorer_title.set_collapsed(collapsed)
        self.collapse_action.setChecked(collapsed)
        self.settings.setValue("explorer_collapsed", collapsed)

    def explorer_panel(self, folder):
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.address = AddressBar()
        self.address.setMinimumSize(QSize(100, 28))
        self.address.setSizePolicy(Policy.Expanding, Policy.Fixed)
        self.address.directoryClicked.connect(self.jump_to_folder)
        bar.addWidget(self.address)
        browse = QPushButton("...")
        browse.setAutoDefault(False)
        browse.setToolTip("Choose a folder")
        browse.clicked.connect(self.browse_folder)
        bar.addWidget(browse)

        self.filter_files = QLineEdit()
        self.filter_files.setPlaceholderText("Enter a string to filter files...")
        self.filter_files.setClearButtonEnabled(True)

        self.tree = QTreeView()
        self.tree.setSizePolicy(Policy.Expanding, Policy.Expanding)
        self.files = QFileSystemModel()
        self.files.setReadOnly(True)
        self.files.setRootPath(folder)
        self.files.setFilter(QDir.Filter.Files | QDir.Filter.AllDirs | QDir.Filter.NoDotAndDotDot)
        self.proxy = NexusFileProxyModel()
        self.proxy.setSourceModel(self.files)
        self.tree.setModel(self.proxy)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tree.selectionModel().currentChanged.connect(self.on_file_selected)
        self.tree.doubleClicked.connect(self.on_double_click)
        self.filter_files.textChanged.connect(lambda t: self.proxy.set_name_filter(t.strip()))

        self.info = QLabel("No file opened.")
        self.info.setObjectName("info")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return tool_window(bar, self.filter_files, self.tree, self.info)

    def content_panel(self):
        title = QLabel("Content")
        title.setObjectName("panelTitle")
        self.filter_content = QLineEdit()
        self.filter_content.setPlaceholderText("Filter groups and fields by name or value...")
        self.filter_content.setClearButtonEnabled(True)
        self.content = ContentTree()
        self.content.currentItemChanged.connect(self.on_item_selected)
        # The plot follows the selection; selection and current item change one after the other, so wait for both.
        self.plot_timer = QTimer(self)
        self.plot_timer.setSingleShot(True)
        self.plot_timer.setInterval(0)
        self.plot_timer.timeout.connect(self.update_plot)
        self.content.itemSelectionChanged.connect(self.plot_timer.start)
        self.content.currentItemChanged.connect(self.plot_timer.start)
        self.filter_content.textChanged.connect(self.content.apply_filter)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(title)
        layout.addWidget(tool_window(self.filter_content, self.content))
        return panel

    def details_panel(self):
        self.details = QTextBrowser()
        self.details.setOpenLinks(False)
        self.details.setPlaceholderText("Select a group or field to see its attributes and value.")
        return tool_window(self.details, margins=2)

    def add_menus(self):
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction("Open &Folder...", self.browse_folder, QKeySequence.StandardKey.Open)
        file_menu.addAction("Open F&ile...", self.browse_file)
        file_menu.addSeparator()
        file_menu.addAction("E&xit", self.close, QKeySequence.StandardKey.Quit)
        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(self.explorer.toggleViewAction())
        self.collapse_action = view_menu.addAction("Collapse Explorer")
        self.collapse_action.setCheckable(True)
        self.collapse_action.setShortcut(QKeySequence("Ctrl+B"))
        self.collapse_action.triggered.connect(lambda checked: self.set_explorer_collapsed(checked))
        view_menu.addAction(self.details_dock.toggleViewAction())
        view_menu.addAction(self.plot_dock.toggleViewAction())
        view_menu.addSeparator()
        view_menu.addAction("Expand All", self.content.expandAll)
        view_menu.addAction("Collapse All", self.content.collapseAll)
        view_menu.addSeparator()
        theme_menu = view_menu.addMenu("Theme")
        themes = QActionGroup(self)
        self.theme_actions = {}
        for name in THEMES:
            action = theme_menu.addAction(name)
            action.setCheckable(True)
            action.triggered.connect(lambda _checked, name=name: self.set_theme(name))
            themes.addAction(action)
            self.theme_actions[name] = action

    def plot_shown(self, visible):
        if visible:
            self.update_plot()

    def set_theme(self, name):
        self.colors = apply_theme(QApplication.instance(), name, EXTRA_STYLE + PLOT_STYLE)
        self.theme_actions[name].setChecked(True)
        self.settings.setValue("theme", name)
        set_dark_title_bar(self, name == "Dark")
        self.content.empty_brush = QBrush(QColor(self.colors["disabled"]))
        self.explorer_title.set_theme(self.colors)
        self.explorer_strip.set_theme(self.colors)
        self.plot.set_theme(self.colors)
        if self.root is not None:  # draw the greyed entries and the details in the new colours
            self.content.show_structure(self.root)
            self.content.apply_filter(self.filter_content.text())
            self.on_item_selected(self.content.currentItem())
            self.update_plot()

    def update_status(self):
        bar = self.statusBar()
        if self.file_path:
            self.status.setText(self.file_path)
            items = sum(1 for _ in self.content.all_items())
            self.status_right.setText(f"{len(self.root.children)} entries  ·  {items} groups and fields")
        else:
            self.status.setText("No file opened")
            self.status_right.setText("")
        bar.setProperty("state", "connected" if self.file_path else "idle")
        bar.style().unpolish(bar)
        bar.style().polish(bar)

    # -- folders
    def browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder", self.folder)
        if folder:
            self.jump_to_folder(folder)

    def browse_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open a NeXus file", self.folder,
                                              "NeXus files (*.nxs *.nx *.nx5 *.h5 *.hdf5 *.hdf);;All files (*)")
        if path:
            self.jump_to_folder(os.path.dirname(path))
            self.open_file(path)
            self.select_in_tree(path)

    def jump_to_folder(self, folder):
        self.folder = folder
        self.files.setRootPath(folder)
        self.tree.setRootIndex(self.proxy.mapFromSource(self.files.index(folder)))
        self.tree.clearSelection()
        self.address.update_address(folder)
        self.settings.setValue("folder", folder)

    def on_double_click(self, index):
        path, is_dir = self.proxy.path_of(index)
        if is_dir:
            self.jump_to_folder(path)

    def select_in_tree(self, path):
        index = self.proxy.mapFromSource(self.files.index(path))
        if index.isValid():
            self.tree.setCurrentIndex(index)

    # -- files
    def on_file_selected(self, index):
        if not index.isValid():
            return
        path, is_dir = self.proxy.path_of(index)
        if not is_dir and path != self.file_path:
            self.open_file(path)

    def open_file(self, path):
        try:
            root = read_structure(path)
        except Exception as error:
            self.file_path, self.root = None, None
            self.content.show_structure(None)
            self.details.clear()
            self.plot.clear()
            self.info.setText(f"<b>{html.escape(os.path.basename(path))}</b><br>could not be read: {html.escape(str(error))}")
            self.update_status()
            return
        self.file_path, self.root = path, root
        self.info.setText(describe_file(path, root))
        self.content.show_structure(root)
        self.content.apply_filter(self.filter_content.text())
        self.on_item_selected(self.content.currentItem())
        self.update_plot()
        self.update_status()

    def on_item_selected(self, item, _previous=None):
        if item is None or self.file_path is None:
            self.details.clear()
            return
        node = item.data(0, Qt.ItemDataRole.UserRole)
        self.details.setHtml(details_html(self.file_path, node, self.colors["muted"]))

    def update_plot(self):
        """Plot the selected items: the current one in the image, all of them in the line plot."""
        self.plot_timer.stop()
        if not self.plot_dock.isVisible():
            return
        paths = self.content.selected_paths() if self.file_path else []
        if not paths:
            self.plot.source = None
            self.plot.clear()
            return
        current = self.content.currentItem()
        current = current.data(0, Qt.ItemDataRole.UserRole).path if current else None
        self.plot.show_items(self.file_path, paths, current)

    def closeEvent(self, event):
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("state", self.saveState())
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("NeXus SNOM browser")
    window = Browser(sys.argv[1] if len(sys.argv) > 1 else EXAMPLE if EXAMPLE.is_file() else None)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
