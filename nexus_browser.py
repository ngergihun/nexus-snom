"""Browse folders of NeXus files and look inside them.

    python nexus_browser.py                 start in the folder used last time
    python nexus_browser.py FOLDER_OR_FILE  start in this folder, or open this file

Left: the folders, with only the NeXus files in them. Right of it: the content of the selected file,
with the NeXus class, type, shape, unit and value of every group and field. Below: the attributes and
the full value of the selected item.

Needs Qt for Python: PySide6, PyQt6 or PyQt5, through qtpy.
"""
import html
import os
import pathlib
import re
import sys
from dataclasses import dataclass, field

import h5py
import numpy as np
from qtpy.QtCore import QDir, QSettings, QSize, QSortFilterProxyModel, Qt, Signal
from qtpy.QtGui import QAction, QGuiApplication, QKeySequence
from qtpy.QtWidgets import (
    QApplication,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStyle,
    QTextBrowser,
    QToolButton,
    QTreeView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

try:
    from qtpy.QtWidgets import QFileSystemModel
except ImportError:
    from qtpy.QtGui import QFileSystemModel

EXTENSIONS = {".nxs", ".nx", ".nx5", ".h5", ".hdf5", ".hdf"}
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
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if interact:
            self.setStyleSheet("QLabel { border-radius: 5px; } QLabel:hover { background-color: #d4d2d2; }")
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(Policy.Preferred, Policy.Preferred)
        self.setFixedWidth(self.fontMetrics().horizontalAdvance(self.text()) + 2)

    def mousePressEvent(self, event):
        if self.interaction_allowed and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


class AddressBar(QWidget):
    """The parts of the folder path. A click on one goes to that folder."""
    directoryClicked = Signal(str)

    def __init__(self):
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setObjectName("main_frame")
        self.setStyleSheet("QWidget#main_frame { border: 2px grey; border-radius: 5px; background-color: white; }")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.sub_frame = QWidget()
        self.sub_frame.setObjectName("sub_frame")
        self.sub_frame.setStyleSheet("QWidget#sub_frame { border-radius: 5px; background-color: white; }")
        self.sub_layout = QHBoxLayout(self.sub_frame)
        self.sub_layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.sub_layout.setContentsMargins(5, 2, 5, 2)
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
        self.setSelectionMode(QTreeWidget.SelectionMode.SingleSelection)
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
        for column, width in enumerate((300, 130, 90, 60)):
            self.setColumnWidth(column, width)

    def show_structure(self, root):
        """Fill the tree. Groups that were open stay open, and the same item stays selected."""
        expanded = {item.data(0, Qt.ItemDataRole.UserRole).path for item in self.all_items() if item.isExpanded()}
        current = self.currentItem()
        current = current.data(0, Qt.ItemDataRole.UserRole).path if current else None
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

    def make_item(self, node):
        if node.is_group:
            item = QTreeWidgetItem([node.name, node.nxclass, "", "", node.value])
            item.setIcon(0, self.group_icon)
            if node.value.startswith("empty"):
                for column in range(len(self.COLUMNS)):
                    item.setForeground(column, self.palette().placeholderText())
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


def details_html(path, node):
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
    out += [f"<tr><td style='color:#666;padding-right:12px'>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>" for k, v in rows]
    out.append("</table>")
    if value:
        tag = "pre" if "\n" in value or len(value) > 120 else "p"
        out.append(f"<p style='color:#666;margin-bottom:2px'>Value</p><{tag} style='white-space:pre-wrap'>{html.escape(value)}</{tag}>")
    attrs = {k: v for k, v in node.attrs.items()}
    if attrs:
        out.append("<p style='color:#666;margin-bottom:2px'>Attributes</p><table cellspacing=0 cellpadding=2>")
        out += [f"<tr><td style='padding-right:12px'><code>@{html.escape(k)}</code></td><td>{html.escape(short(v, 200))}</td></tr>"
                for k, v in attrs.items()]
        out.append("</table>")
    return "".join(out)


# -- window

class Browser(QMainWindow):
    def __init__(self, start=None):
        super().__init__()
        self.setWindowTitle("NeXus SNOM browser")
        self.settings = QSettings("nexus-snom", "nexus_browser")
        self.file_path = None
        self.root = None

        start = pathlib.Path(start).expanduser().resolve() if start else None
        folder = str(start.parent if start and start.is_file() else start or self.settings.value("folder", os.getcwd()))
        if not os.path.isdir(folder):
            folder = os.path.expanduser("~")
        self.folder = folder

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.setCentralWidget(self.splitter)

        # Left: the file browser
        browser = QWidget()
        left = QVBoxLayout(browser)
        left.setContentsMargins(8, 8, 4, 8)
        left.setSpacing(6)
        bar = QHBoxLayout()
        self.address = AddressBar()
        self.address.setMinimumSize(QSize(100, 30))
        self.address.setSizePolicy(Policy.Expanding, Policy.Fixed)
        self.address.directoryClicked.connect(self.jump_to_folder)
        bar.addWidget(self.address)
        browse = QPushButton(" ... ")
        browse.setAutoDefault(False)
        browse.setToolTip("Choose a folder")
        browse.clicked.connect(self.browse_folder)
        bar.addWidget(browse)
        self.panel_button = QToolButton()
        self.panel_button.setAutoRaise(True)
        self.panel_button.setCheckable(True)
        self.panel_button.toggled.connect(self.set_content_visible)
        bar.addWidget(self.panel_button)
        left.addLayout(bar)

        self.filter_files = QLineEdit()
        self.filter_files.setPlaceholderText("Enter a string to filter files...")
        self.filter_files.setClearButtonEnabled(True)
        left.addWidget(self.filter_files)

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
        left.addWidget(self.tree)

        info_box = QGroupBox("Info")
        info_layout = QVBoxLayout(info_box)
        self.info = QLabel("No file opened.")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        info_layout.addWidget(self.info)
        left.addWidget(info_box)
        self.splitter.addWidget(browser)

        # Right of it: the content of the file
        self.content_panel = QSplitter(Qt.Orientation.Vertical)
        self.content_panel.setChildrenCollapsible(False)
        content_box = QGroupBox("Content")
        content_layout = QVBoxLayout(content_box)
        self.filter_content = QLineEdit()
        self.filter_content.setPlaceholderText("Filter groups and fields by name or value...")
        self.filter_content.setClearButtonEnabled(True)
        content_layout.addWidget(self.filter_content)
        self.content = ContentTree()
        self.content.currentItemChanged.connect(self.on_item_selected)
        self.filter_content.textChanged.connect(self.content.apply_filter)
        content_layout.addWidget(self.content)
        self.content_panel.addWidget(content_box)

        details_box = QGroupBox("Details")
        details_layout = QVBoxLayout(details_box)
        self.details = QTextBrowser()
        self.details.setOpenLinks(False)
        self.details.setPlaceholderText("Select a group or field to see its attributes and value.")
        details_layout.addWidget(self.details)
        self.content_panel.addWidget(details_box)
        self.content_panel.setStretchFactor(0, 3)
        self.content_panel.setStretchFactor(1, 1)
        self.splitter.addWidget(self.content_panel)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)

        self.resize(1300, 800)
        self.splitter.setSizes([430, 870])
        if self.settings.value("geometry"):
            self.restoreGeometry(self.settings.value("geometry"))
        if self.settings.value("splitter"):
            self.splitter.restoreState(self.settings.value("splitter"))
        visible = self.settings.value("content_visible", True)
        visible = visible if isinstance(visible, bool) else str(visible).lower() == "true"
        self.panel_button.setChecked(visible)
        self.set_content_visible(visible)

        self.jump_to_folder(folder)
        if start and start.is_file():
            self.open_file(str(start))
            self.select_in_tree(str(start))

    # -- folders
    def browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder", self.folder)
        if folder:
            self.jump_to_folder(folder)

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

    def set_content_visible(self, visible):
        self.content_panel.setVisible(visible)
        self.panel_button.setArrowType(Qt.ArrowType.RightArrow if visible else Qt.ArrowType.LeftArrow)
        self.panel_button.setToolTip("Hide the content" if visible else "Show the content")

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
            self.info.setText(f"<b>{html.escape(os.path.basename(path))}</b><br>could not be read: {html.escape(str(error))}")
            return
        self.file_path, self.root = path, root
        self.info.setText(describe_file(path, root))
        self.content.show_structure(root)
        self.content.apply_filter(self.filter_content.text())
        self.panel_button.setChecked(True)
        self.on_item_selected(self.content.currentItem())

    def on_item_selected(self, item, _previous=None):
        if item is None or self.file_path is None:
            self.details.clear()
            return
        self.details.setHtml(details_html(self.file_path, item.data(0, Qt.ItemDataRole.UserRole)))

    def closeEvent(self, event):
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("splitter", self.splitter.saveState())
        self.settings.setValue("content_visible", self.panel_button.isChecked())
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("NeXus SNOM browser")
    window = Browser(sys.argv[1] if len(sys.argv) > 1 else None)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
