"""Widgets and value bindings shared by the PySide6 panels.

``Var`` keeps the small Tk-variable API (``get``/``set``/``trace_add``) that
the reconstruction workers and the session store already rely on, so the
scientific code paths of each panel are reused unchanged and only the layout
is written for Qt.
"""

import math
import os
import re
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QListWidget, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter, QSpinBox,
    QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from Gimntools.GimnRec.ui.qt.theme import current as current_theme, style_figure

try:
    import matplotlib.pyplot as _plt
    ALL_CMAPS = sorted(_plt.colormaps())
except Exception:   # pragma: no cover - matplotlib always ships colormaps
    ALL_CMAPS = ["gray", "hot", "viridis", "magma", "inferno", "plasma", "bone"]

END = "end"


# ---------------------------------------------------------------------------
#  Values
# ---------------------------------------------------------------------------

class Var:
    """Typed observable value with the subset of the Tk variable API we use."""

    def __init__(self, value=None):
        self._kind = type(value) if value is not None else None
        self._value = value
        self._traces = []

    def get(self):
        return self._value

    def set(self, value):
        value = self._coerce(value)
        if type(value) is type(self._value) and value == self._value:
            return
        self._value = value
        for callback in list(self._traces):
            callback()

    def _coerce(self, value):
        kind = self._kind
        if kind is bool:
            return bool(value)
        if kind is int:
            return int(round(float(value)))
        if kind is float:
            return float(str(value).replace(",", ".")) if isinstance(value, str) else float(value)
        if kind is str:
            return "" if value is None else str(value)
        return value

    def trace_add(self, _mode, callback):
        self._traces.append(callback)
        return callback


def _set_invalid(widget, invalid):
    if widget.property("invalid") != invalid:
        widget.setProperty("invalid", invalid)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def bind(widget, var):
    """Two-way link between a Qt input and a ``Var``. Returns the widget."""
    busy = [False]

    def guarded(fn):
        def run(*args):
            if busy[0]:
                return
            busy[0] = True
            try:
                fn(*args)
            finally:
                busy[0] = False
        return run

    if isinstance(widget, QCheckBox):
        widget.setChecked(bool(var.get()))
        widget.toggled.connect(guarded(var.set))
        var.trace_add("write", guarded(lambda: widget.setChecked(bool(var.get()))))
    elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        widget.setValue(var.get())
        widget.valueChanged.connect(guarded(var.set))
        var.trace_add("write", guarded(lambda: widget.setValue(var.get())))
    elif isinstance(widget, QComboBox):
        def show():
            text = str(var.get())
            if not text and not widget.isEditable():
                widget.setCurrentIndex(-1)   # empty value shows the placeholder, not a blank item
                return
            if widget.findText(text) < 0 and not widget.isEditable():
                widget.addItem(text)
            widget.setCurrentText(text)
        show()
        widget.currentTextChanged.connect(guarded(var.set))
        var.trace_add("write", guarded(show))
    elif isinstance(widget, QLineEdit):
        def fmt(value):
            return f"{value:g}" if isinstance(value, float) else str(value)

        widget.setText(fmt(var.get()))

        def edited(text):
            try:
                var.set(text)
            except (TypeError, ValueError):
                _set_invalid(widget, True)
            else:
                _set_invalid(widget, False)

        def show_value():
            try:
                same = var._coerce(widget.text()) == var.get()
            except (TypeError, ValueError):
                same = False
            if not same:
                widget.setText(fmt(var.get()))
            _set_invalid(widget, False)

        widget.textEdited.connect(guarded(edited))
        var.trace_add("write", guarded(show_value))
    elif isinstance(widget, QLabel):
        widget.setText(str(var.get()))
        var.trace_add("write", lambda: widget.setText(str(var.get())))
    else:   # pragma: no cover - programming error
        raise TypeError(f"Cannot bind {type(widget).__name__}")
    return widget


# ---------------------------------------------------------------------------
#  Layout helpers
# ---------------------------------------------------------------------------

def hint(text, parent=None):
    label = QLabel(text, parent)
    label.setProperty("role", "hint")
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


def button(text, callback=None, *, icon_name=None, primary=False, tooltip=None, flat=False):
    cls = QToolButton if flat else QPushButton
    widget = cls()
    widget.setText(text)
    if primary:
        widget.setProperty("primary", True)
    if flat:
        widget.setProperty("flat", True)
        widget.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly if not text
                                  else Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    if tooltip or (flat and not text):
        widget.setToolTip(tooltip or "")
        widget.setAccessibleName(tooltip or text)
    if callback is not None:
        widget.clicked.connect(lambda *_: callback())
    if icon_name:
        theme = current_theme()
        if theme is not None:
            theme.set_icon(widget, icon_name, "accent_text" if primary else "text")
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    return widget


def row(*widgets, stretch_last=False, spacing=6):
    holder = QWidget()
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(spacing)
    for widget in widgets:
        if widget is None:
            layout.addStretch(1)
        else:
            layout.addWidget(widget)
    if stretch_last and widgets:
        layout.setStretch(len(widgets) - 1, 1)
    return holder


def parse_numbers(value, length, convert, label):
    try:
        result = tuple(convert(part) for part in re.split(r"[\s,;]+", value.strip()))
        if length is not None and len(result) != length:
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"Enter {label} as numbers separated by spaces or commas") from exc
    return result


def choice_box(var, values=()):
    """Read-only combo bound to ``var`` whose items can be replaced with ``set_choices``."""
    box = QComboBox()
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(8)
    box.addItems([str(v) for v in values])
    return bind(box, var)


def set_choices(box, var, values):
    """Replace the items of ``box``; keep the current value when it is still offered."""
    values = [str(v) for v in values]
    box.blockSignals(True)
    box.clear()
    box.addItems(values)
    box.blockSignals(False)
    current = str(var.get())
    target = current if current in values else (values[0] if values else "")
    box.setCurrentText(target)
    var.set(target)


def labeled(text, widget):
    """Caption + widget for toolbar-style rows."""
    label = QLabel(text)
    label.setBuddy(widget)
    return row(label, widget)


def set_enabled(section, widget, enabled):
    """Enable a form field together with its caption."""
    widget.setEnabled(enabled)
    caption = section.form.labelForField(widget)
    if caption is not None:
        caption.setEnabled(enabled)


class Section(QGroupBox):
    """Titled group of related controls with a form layout."""

    def __init__(self, title, parent=None):
        super().__init__(title, parent)
        self.outer = QVBoxLayout(self)
        self.outer.setSpacing(6)
        self.form = Form()
        self.outer.addLayout(self.form)

    def add(self, widget):
        self.outer.addWidget(widget)
        return widget

    def field(self, *a, **k): return self.form.field(*a, **k)   # noqa: E704
    def combo(self, *a, **k): return self.form.combo(*a, **k)   # noqa: E704
    def entry(self, *a, **k): return self.form.entry(*a, **k)   # noqa: E704
    def spin(self, *a, **k): return self.form.spin(*a, **k)     # noqa: E704
    def check(self, *a, **k): return self.form.check(*a, **k)   # noqa: E704
    def file(self, *a, **k): return self.form.file(*a, **k)     # noqa: E704
    def note(self, *a, **k): return self.form.note(*a, **k)     # noqa: E704


class Form(QFormLayout):
    def __init__(self):
        super().__init__()
        self.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.setHorizontalSpacing(12)
        self.setVerticalSpacing(6)

    def field(self, label, widget, tooltip=None):
        if tooltip:
            widget.setToolTip(tooltip)
        if label is None:
            self.addRow(widget)
        else:
            text = QLabel(label)
            text.setBuddy(widget)
            self.addRow(text, widget)
        return widget

    def combo(self, label, var, values, tooltip=None, editable=False):
        box = QComboBox()
        box.setEditable(editable)
        box.addItems([str(v) for v in values])
        box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(8)
        return self.field(label, bind(box, var), tooltip)

    def entry(self, label, var, tooltip=None, placeholder=None):
        edit = QLineEdit()
        if placeholder:
            edit.setPlaceholderText(placeholder)
        return self.field(label, bind(edit, var), tooltip)

    def spin(self, label, var, lo, hi, step=None, decimals=None, tooltip=None, suffix=None):
        if isinstance(var.get(), float) or decimals is not None:
            box = QDoubleSpinBox()
            box.setDecimals(4 if decimals is None else decimals)
            box.setSingleStep(step or 0.1)
        else:
            box = QSpinBox()
            box.setSingleStep(int(step or 1))
        box.setRange(lo, hi)
        box.setKeyboardTracking(False)
        if suffix:
            box.setSuffix(f" {suffix}")
        return self.field(label, bind(box, var), tooltip)

    def check(self, text, var, tooltip=None):
        return self.field(None, bind(QCheckBox(text), var), tooltip)

    def file(self, label, var, purpose, kind="open", patterns=(("ROOT", "*.root"),), tooltip=None):
        edit = bind(QLineEdit(), var)
        edit.setPlaceholderText("No file selected")

        def pick():
            picker = filedialog.askopenfilename if kind == "open" else filedialog.asksaveasfilename
            current = Path(var.get()).parent if var.get() else None
            window = edit.window()
            path = window.session.choose(
                purpose, picker, parent=window, title=label,
                initialdir=str(current) if current and current != Path(".") else "",
                filetypes=list(patterns),
            )
            if path:
                var.set(path)

        browse = button("Browse…", pick, icon_name="open")
        return self.field(label, row(edit, browse, stretch_last=False), tooltip)

    def note(self, text):
        return self.field(None, hint(text))


class ScrollColumn(QScrollArea):
    """Vertically scrolling column of sections."""

    def __init__(self, max_width=None, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        # A column narrower than its content scrolls instead of hiding controls under the next pane.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.body = QWidget()
        self.body.setObjectName("page")
        self.layout_ = QVBoxLayout(self.body)
        self.layout_.setContentsMargins(2, 2, 10, 12)
        self.layout_.setSpacing(10)
        self.layout_.addStretch(1)
        self.setWidget(self.body)
        if max_width:
            self.setMaximumWidth(max_width)

    def add(self, widget):
        self.layout_.insertWidget(self.layout_.count() - 1, widget)
        return widget

    def minimumSizeHint(self):
        # QScrollArea reports a tiny minimum, so splitters squeezed the column under its neighbour.
        hint = super().minimumSizeHint()
        want = (self.body.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()
                + 2 * self.frameWidth())
        hint.setWidth(min(want, self.maximumWidth()))
        return hint


class PersistentSplitter(QSplitter):
    """Draggable divider whose position is remembered in the desktop session."""

    def __init__(self, key, orientation=Qt.Orientation.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self.key = f"split.{key}"
        self.setChildrenCollapsible(False)
        self.setHandleWidth(6)
        self._restored = False
        self.splitterMoved.connect(self._remember)

    def _session(self):
        return getattr(self.window(), "session", None)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._restored:
            self._restored = True
            sizes = self._session().get(self.key) if self._session() else None
            if isinstance(sizes, list) and len(sizes) == self.count() and all(isinstance(s, int) for s in sizes):
                self.setSizes(sizes)

    def _remember(self, *_):
        if self._session() is not None:
            self._session().remember(self.key, self.sizes())


class SplitLayout(QHBoxLayout):
    """Horizontal layout whose panes sit in a PersistentSplitter, so users can resize them."""

    def __init__(self, parent, key=None):
        super().__init__(parent)
        self.setContentsMargins(0, 0, 0, 0)
        self.splitter = PersistentSplitter(key or type(parent).__name__)
        super().addWidget(self.splitter)

    def addWidget(self, widget, stretch=0, *_):
        widget.setMaximumWidth(16777215)   # the divider, not a fixed cap, limits the pane width
        self.splitter.addWidget(widget)
        self.splitter.setStretchFactor(self.splitter.count() - 1, stretch)

    def addLayout(self, layout, stretch=0):
        holder = QWidget()
        holder.setLayout(layout)
        self.addWidget(holder, stretch)


# ---------------------------------------------------------------------------
#  Dialog functions with the Tk call signatures used by the panels
# ---------------------------------------------------------------------------

def _parent(parent):
    return parent if isinstance(parent, QWidget) else QApplication.activeWindow()


def _filters(filetypes):
    parts = [f"{label} ({pattern})" for label, pattern in (filetypes or ())]
    if not any("*.*" in p or "(*)" in p for p in parts):
        parts.append("All files (*)")
    return ";;".join(parts)


class filedialog:   # noqa: N801 - mirrors tkinter.filedialog
    @staticmethod
    def askopenfilename(parent=None, title="Open", initialdir="", filetypes=(), **_):
        path, _ = QFileDialog.getOpenFileName(_parent(parent), title, initialdir or "", _filters(filetypes))
        return path

    @staticmethod
    def askopenfilenames(parent=None, title="Open", initialdir="", filetypes=(), **_):
        paths, _ = QFileDialog.getOpenFileNames(_parent(parent), title, initialdir or "", _filters(filetypes))
        return tuple(paths)

    @staticmethod
    def asksaveasfilename(parent=None, title="Save", initialdir="", filetypes=(),
                          defaultextension="", initialfile="", **_):
        start = os.path.join(initialdir or "", initialfile or "")
        path, _ = QFileDialog.getSaveFileName(_parent(parent), title, start, _filters(filetypes))
        if path and defaultextension and not Path(path).suffix:
            path += defaultextension
        return path

    @staticmethod
    def askdirectory(parent=None, title="Choose folder", initialdir="", **_):
        return QFileDialog.getExistingDirectory(_parent(parent), title, initialdir or "")


class messagebox:   # noqa: N801 - mirrors tkinter.messagebox
    @staticmethod
    def _show(kind, title, message, parent=None, detail=None):
        box = QMessageBox(_parent(parent))
        box.setIcon(kind)
        box.setWindowTitle(title)
        box.setText(message)
        if detail:
            box.setDetailedText(detail)
        box.exec()

    @classmethod
    def showerror(cls, title, message, parent=None, **_):
        message = str(message)
        detail = None
        if "Traceback (most recent call last)" in message:
            detail = message
            message = message.strip().splitlines()[-1]
        cls._show(QMessageBox.Icon.Critical, title, message, parent, detail)

    @classmethod
    def showwarning(cls, title, message, parent=None, **_):
        cls._show(QMessageBox.Icon.Warning, title, message, parent)

    @classmethod
    def showinfo(cls, title, message, parent=None, **_):
        cls._show(QMessageBox.Icon.Information, title, message, parent)

    @staticmethod
    def askyesno(title, message, parent=None, **_):
        answer = QMessageBox.question(_parent(parent), title, message)
        return answer == QMessageBox.StandardButton.Yes


def select_entries(parent, entries, *, title, prompt, hint_text=None):
    """Multi-select dialog over registry entries (dicts with ``name``)."""
    dialog = QDialog(_parent(parent))
    dialog.setWindowTitle(title)
    layout = QVBoxLayout(dialog)
    label = QLabel(prompt)
    label.setWordWrap(True)
    layout.addWidget(label)
    names = QListWidget()
    names.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    names.addItems([entry["name"] for entry in entries])
    names.selectAll()
    layout.addWidget(names)
    if hint_text:
        layout.addWidget(hint(hint_text))
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.resize(460, 360)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    rows = sorted(index.row() for index in names.selectedIndexes())
    return tuple(entries[i] for i in rows) or None


# ---------------------------------------------------------------------------
#  Table with the Treeview calls used by the panels
# ---------------------------------------------------------------------------

class Table(QTreeWidget):
    selection_changed = Signal()

    def __init__(self, columns, widths=None, height=6, editable=(), parent=None):
        super().__init__(parent)
        self.columns = list(columns)
        self.setColumnCount(len(self.columns))
        self.setHeaderLabels(self.columns)
        self.setRootIsDecorated(False)
        self.setAlternatingRowColors(True)
        self.setUniformRowHeights(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.editable = {self.columns.index(c) if isinstance(c, str) else c for c in editable}
        header = self.header()
        header.setStretchLastSection(True)
        for i, width in enumerate(widths or ()):
            self.setColumnWidth(i, width)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.setMinimumHeight(28 + 24 * height)
        self.itemSelectionChanged.connect(self.selection_changed.emit)
        if self.editable:
            self.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                 | QAbstractItemView.EditTrigger.EditKeyPressed)
        self._next = 0

    def _col(self, col):
        if isinstance(col, int):
            return col
        if isinstance(col, str) and col.startswith("#"):
            return int(col[1:]) - 1
        return self.columns.index(col)

    def insert(self, _parent="", _index=END, iid=None, values=()):
        item = QTreeWidgetItem([str(v) for v in values])
        if iid is None:
            iid = f"I{self._next:04d}"
            self._next += 1
        item.setData(0, Qt.ItemDataRole.UserRole, iid)
        flags = item.flags() | (Qt.ItemFlag.ItemIsEditable if self.editable else Qt.ItemFlag.NoItemFlags)
        item.setFlags(flags)
        self.addTopLevelItem(item)
        return iid

    def _item(self, iid):
        for i in range(self.topLevelItemCount()):
            item = self.topLevelItem(i)
            if item.data(0, Qt.ItemDataRole.UserRole) == iid:
                return item
        raise KeyError(iid)

    def get_children(self, _item=""):
        return tuple(self.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole)
                     for i in range(self.topLevelItemCount()))

    def item(self, iid, option="values"):
        item = self._item(iid)
        return tuple(item.text(c) for c in range(self.columnCount()))

    def set(self, iid, col, value=None):
        item = self._item(iid)
        if value is None:
            return item.text(self._col(col))
        item.setText(self._col(col), str(value))

    def delete(self, *iids):
        for iid in iids:
            item = self._item(iid)
            self.takeTopLevelItem(self.indexOfTopLevelItem(item))

    def clear_rows(self):
        self.clear()

    def selection(self):
        return tuple(item.data(0, Qt.ItemDataRole.UserRole) for item in self.selectedItems())

    def selection_set(self, iid):
        self.clearSelection()
        self._item(iid).setSelected(True)

    def edit(self, index, trigger=None, event=None):   # restrict editing to editable columns
        if index.column() not in self.editable:
            return False
        return super().edit(index, trigger, event) if trigger is not None else super().edit(index)


# ---------------------------------------------------------------------------
#  Plots
# ---------------------------------------------------------------------------

class ThemedCanvas(FigureCanvasQTAgg):
    def __init__(self, figure, theme, themed=True):
        super().__init__(figure)
        self.theme = theme
        self.themed = themed
        if theme is not None and themed:
            theme.canvases.add(self)

    def draw(self):
        if self.theme is not None and self.themed:
            style_figure(self.figure, self.theme.palette)
        super().draw()


class SessionToolbar(NavigationToolbar2QT):
    """Matplotlib toolbar whose save dialog remembers the figure folder."""

    def __init__(self, canvas, parent):
        super().__init__(canvas, parent)
        theme = current_theme()
        if theme is not None:
            theme.listeners.append(self._retheme)

    def _icon(self, name):
        # Matplotlib chooses black or white glyphs from the toolbar palette, which
        # does not follow our style sheet; ask the desktop theme instead.
        try:
            from matplotlib import cbook
            from matplotlib.backends.backend_qt import _IconEngine
        except ImportError:   # older Matplotlib without the icon engine
            return super()._icon(name)

        class ThemedIconEngine(_IconEngine):
            def _is_dark_mode(self):
                theme = current_theme()
                return theme.name == "dark" if theme is not None else super()._is_dark_mode()

        from PySide6.QtGui import QIcon
        return QIcon(ThemedIconEngine(cbook._get_data_path("images", name), self))

    def _retheme(self, _palette):
        """Matplotlib picks light or dark icons when they are created; redo it after a theme change."""
        try:
            for _text, _tip, image, callback in self.toolitems:
                if callback in self._actions:
                    self._actions[callback].setIcon(self._icon(image + ".png"))
        except RuntimeError:   # toolbar already deleted by Qt
            current_theme().listeners.remove(self._retheme)

    def save_figure(self, *args):
        import matplotlib

        session = getattr(self.window(), "session", None)
        if session is None:
            return super().save_figure(*args)
        default = matplotlib.rcParams["savefig.directory"]
        initial = session.directory("figure.save") or default
        with matplotlib.rc_context({"savefig.directory": initial}):
            filename = super().save_figure(*args)
            last = matplotlib.rcParams["savefig.directory"]
        if filename:
            session.remember_directory("figure.save", Path(filename).parent)
        elif last != initial:
            session.remember_directory("figure.save", last)
        return filename


class PlotView(QWidget):
    """Matplotlib figure, toolbar and canvas following the desktop theme."""

    def __init__(self, figsize=(7, 5), *, themed=True, toolbar=True, parent=None):
        super().__init__(parent)
        # Fixed screen DPI: a user matplotlibrc (e.g. figure.dpi: 200) must not inflate on-screen text.
        self.figure = Figure(figsize=figsize, dpi=100, layout="constrained")
        theme = current_theme()
        self.canvas = ThemedCanvas(self.figure, theme, themed)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        if toolbar:
            self.toolbar = SessionToolbar(self.canvas, self)
            self.toolbar.setIconSize(self.toolbar.iconSize() * 0.9)
            layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

    def empty(self, text):
        """Draw a centred instruction instead of blank axes."""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_axis_off()
        theme = self.canvas.theme
        color = theme.palette["muted"] if theme else "#555"
        ax.text(0.5, 0.5, text, ha="center", va="center", color=color, wrap=True, transform=ax.transAxes)
        self.canvas.draw_idle()
        return ax


class SliceSlider(QWidget):
    """Labelled slider used for slice selection; ``get``/``set`` like ttk.Scale."""

    changed = Signal(int)

    def __init__(self, label, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.caption = QLabel(label)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.value = QLabel("0 / 0")
        self.value.setProperty("role", "hint")
        self.value.setMinimumWidth(56)
        self.caption.setBuddy(self.slider)
        layout.addWidget(self.caption)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.value)
        self.slider.valueChanged.connect(self._changed)

    def _changed(self, value):
        self.value.setText(f"{value} / {self.slider.maximum()}")
        self.changed.emit(value)

    def get(self):
        return self.slider.value()

    def set(self, value, emit=True):
        self.slider.blockSignals(not emit)
        self.slider.setValue(int(value))
        self.slider.blockSignals(False)
        self.value.setText(f"{self.slider.value()} / {self.slider.maximum()}")

    def set_maximum(self, maximum):
        self.slider.blockSignals(True)
        self.slider.setMaximum(max(0, int(maximum)))
        self.slider.blockSignals(False)
        self.value.setText(f"{self.slider.value()} / {self.slider.maximum()}")

    def step(self, delta):
        self.set(min(max(self.get() + delta, 0), self.slider.maximum()))


class ImageControls(QGroupBox):
    """Colormap and display range: from the slice, the volume, or manual."""

    def __init__(self, on_change, default_cmap="gray", default_mode="volume", parent=None):
        super().__init__("Display", parent)
        self.on_change = on_change
        self.cmap = Var(default_cmap if default_cmap in ALL_CMAPS else "gray")
        self.mode = Var(default_mode)
        self.vmin = Var("")
        self.vmax = Var("")
        layout = QGridLayout(self)   # two rows so narrow screens do not force the window wider
        layout.setHorizontalSpacing(8)
        cmap = bind(QComboBox(), self.cmap)
        cmap.addItems(ALL_CMAPS)
        cmap.setCurrentText(self.cmap.get())
        cmap.setToolTip("Colormap")
        mode = bind(QComboBox(), self.mode)
        mode.addItems(["slice", "volume", "manual"])
        mode.setCurrentText(self.mode.get())
        mode.setToolTip("Display range taken from the current slice, the whole volume, or typed values")
        lo = bind(QLineEdit(), self.vmin)
        hi = bind(QLineEdit(), self.vmax)
        for edit, name in ((lo, "Minimum"), (hi, "Maximum")):
            edit.setPlaceholderText(name.lower())
            edit.setMaximumWidth(90)
            edit.setAccessibleName(f"Display {name.lower()}")
            edit.returnPressed.connect(self._manual)
        cmap.setMinimumContentsLength(8)
        cmap.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for i, (text, widget) in enumerate((("Colormap", cmap), ("Range", mode), ("Min", lo), ("Max", hi))):
            label = QLabel(text)
            label.setBuddy(widget)
            layout.addWidget(label, i // 2, (i % 2) * 2)
            layout.addWidget(widget, i // 2, (i % 2) * 2 + 1)
        layout.addWidget(button("Apply", self._manual), 1, 4)
        layout.setColumnStretch(5, 1)
        self.cmap.trace_add("write", lambda: self.on_change())
        self.mode.trace_add("write", lambda: self.on_change())

    def _manual(self):
        if self.mode.get() != "manual":
            self.mode.set("manual")
        else:
            self.on_change()

    def get_cmap(self):
        return self.cmap.get()

    def clim(self, slice_arr, volume_arr, update_display=True):
        mode = self.mode.get()
        if mode == "manual":
            try:
                return float(self.vmin.get()), float(self.vmax.get())
            except ValueError:
                src = slice_arr
        else:
            src = volume_arr if mode == "volume" else slice_arr
        arr = np.asarray(src, dtype=float)
        if arr.size == 0 or not np.isfinite(arr).any():
            lo, hi = 0.0, 1.0
        else:
            lo = float(np.nanmin(arr))
            hi = float(np.nanmax(arr))
            if hi <= lo:
                hi = lo + 1e-9
        if update_display and mode != "manual":
            self.vmin.set(f"{lo:.4g}")
            self.vmax.set(f"{hi:.4g}")
        return lo, hi


def finite_float(text, default=None):
    try:
        value = float(str(text).replace(",", "."))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default
