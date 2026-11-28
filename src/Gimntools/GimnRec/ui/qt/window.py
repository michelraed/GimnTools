"""PySide6 main window: navigation, header, log and status around the panels."""

import sys

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QFontDatabase, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu,
    QPlainTextEdit, QProgressBar, QSplitter, QStackedWidget, QStatusBar, QTabWidget, QToolButton,
    QVBoxLayout, QWidget,
)

from Gimntools.GimnRec.storage import Store
from Gimntools.GimnRec.ui.qt.core import messagebox
from Gimntools.GimnRec.ui.qt.theme import Theme, icon
from Gimntools.GimnRec.ui.session import DesktopSession
from Gimntools.GimnRec.ui.workspace import Workspace


class QtSession(DesktopSession):
    """Desktop preferences with Qt timers and Qt tab/page widgets."""

    def watch_notebook(self, key, widget):
        if isinstance(widget, QTabWidget):
            labels = [widget.tabText(i) for i in range(widget.count())]
            wanted = self.get(key)
            if wanted in labels:
                widget.setCurrentIndex(labels.index(wanted))
            widget.currentChanged.connect(lambda i: self.remember(key, widget.tabText(i)))


# (page id, section, label, icon, panel attribute)
PAGES = (
    ("gate", "Acquisition", "GATE simulation", "detector", "gate"),
    ("petsys", "Acquisition", "PETSYS scanner", "chip", "petsys"),
    ("sinogram", "Data", "Sinogram", "sinogram", "sino_panel"),
    ("reconstruction", "Reconstruction", "Reconstruct", "reconstruct", "recon_panel"),
    ("listmode", "Reconstruction", "List mode", "listmode", "listmode_panel"),
    ("convergence", "Reconstruction", "Convergence", "convergence", "convergence_panel"),
    ("iterations", "Reconstruction", "Iterations & ROIs", "layers", "iteration_panel"),
    ("nema", "Analysis", "NEMA resolution", "target", "nema_panel"),
    ("plot", "Analysis", "Figure composer", "figure", "plot_panel"),
    ("dicom", "Export", "DICOM series", "dicom", "dicom_panel"),
    ("pseudo", "Tools", "Pseudo-simulator", "simulate", "pseudo_panel"),
    ("profiles", "Tools", "Saved profiles", "database", "profiles_panel"),
)


class MainWindow(QMainWindow, Workspace):
    def __init__(self, theme, store=None):
        super().__init__()
        self.theme = theme
        self.setWindowTitle("GimnTools — PET reconstruction")
        store = store or Store()
        self.init_workspace(store, QtSession(self, store))
        self._timers = {}
        self._build_chrome()
        self._build_pages()
        self.restore()
        self._drain_timer = QTimer(self)
        self._drain_timer.timeout.connect(self.drain)
        self._drain_timer.start(100)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1440, screen.width() - 40), min(900, screen.height() - 60))

    # ---- Tk-style timer API used by DesktopSession ----------------------
    def after(self, ms, callback):
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(callback)
        timer.start(ms)
        return timer

    def after_cancel(self, timer):
        timer.stop()
        timer.deleteLater()

    # ---- chrome ---------------------------------------------------------
    def _build_chrome(self):
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.setCentralWidget(central)

        header = QWidget()
        header.setObjectName("header")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(16, 8, 12, 8)
        brand = QLabel("GimnTools")
        brand.setProperty("role", "brand")
        self.context = QLabel("No acquisition loaded")
        self.context.setProperty("role", "status")
        hl.addWidget(brand)
        hl.addSpacing(16)
        hl.addWidget(self.context, 1)
        self.theme_button = QToolButton()
        self.theme_button.setProperty("flat", True)
        self.theme_button.setToolTip("Appearance")
        self.theme_button.setAccessibleName("Appearance")
        self.theme_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.theme_button.setMenu(self._appearance_menu())
        self.theme_button.setIconSize(QSize(18, 18))
        hl.addWidget(self.theme_button)
        outer.addWidget(header)

        body = QWidget()   # the sidebar has a fixed width, so no splitter (it left an empty strip)
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)
        self.sidebar = QListWidget()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setIconSize(QSize(18, 18))
        self.sidebar.setFixedWidth(212)
        self.sidebar.setAccessibleName("Pages")
        self.stack = QStackedWidget()
        page_host = QWidget()
        page_host.setObjectName("page")
        pl = QVBoxLayout(page_host)
        pl.setContentsMargins(16, 12, 16, 8)
        self.page_title = QLabel("")
        self.page_title.setProperty("role", "title")
        pl.addWidget(self.page_title)
        pl.addWidget(self.stack, 1)

        vertical = QSplitter(Qt.Orientation.Vertical)
        vertical.addWidget(page_host)
        self.log_text = QPlainTextEdit()
        self.log_text.setObjectName("log")
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumBlockCount(5000)
        self.log_text.setPlaceholderText("Messages from builds and reconstructions appear here.")
        self.log_text.setAccessibleName("Log")
        vertical.addWidget(self.log_text)
        vertical.setStretchFactor(0, 1)
        vertical.setSizes([700, 130])
        self.vertical = vertical
        body_layout.addWidget(self.sidebar)
        body_layout.addWidget(vertical, 1)
        outer.addWidget(body, 1)

        status = QStatusBar()
        self.setStatusBar(status)
        self.busy_label = QLabel("Ready")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumWidth(140)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.log_toggle = QToolButton()
        self.log_toggle.setProperty("flat", True)
        self.log_toggle.setText("Log")
        self.log_toggle.setCheckable(True)
        self.log_toggle.setChecked(True)
        self.log_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.log_toggle.toggled.connect(self.log_text.setVisible)
        self.log_toggle.setShortcut(QKeySequence("Ctrl+L"))
        self.log_toggle.setToolTip("Show or hide the log (Ctrl+L)")
        status.addWidget(self.busy_label, 1)
        status.addPermanentWidget(self.progress)
        status.addPermanentWidget(self.log_toggle)
        self.theme.set_icon(self.log_toggle, "log", "muted")
        self.theme.listeners.append(self._themed)
        self._themed(self.theme.palette)

    def _appearance_menu(self):
        menu = QMenu(self)
        group = QActionGroup(menu)
        for mode, text in (("system", "Follow system"), ("light", "Light"), ("dark", "Dark")):
            action = QAction(text, menu, checkable=True)
            action.setChecked(self.theme.mode == mode)
            action.triggered.connect(lambda _c=False, m=mode: self.set_theme(m))
            group.addAction(action)
            menu.addAction(action)
        menu.addSeparator()
        fonts = menu.addMenu("Interface font")
        families = sorted(set(QFontDatabase.families()), key=str.casefold)
        preferred = [f for f in ("Inter", "Noto Sans", "Segoe UI", "Helvetica Neue", "DejaVu Sans", "Ubuntu")
                     if f in families]
        fgroup = QActionGroup(fonts)
        for family in preferred + [None] + [f for f in families if f not in preferred][:40]:
            if family is None:
                fonts.addSeparator()
                continue
            action = QAction(family, fonts, checkable=True)
            action.setChecked(family == self.theme.font_family)
            action.triggered.connect(lambda _c=False, f=family: self.set_font(f))
            fgroup.addAction(action)
            fonts.addAction(action)
        return menu

    def set_theme(self, mode):
        self.theme.set_mode(mode)
        self.store.set_setting("desktop_theme", mode)

    def set_font(self, family):
        self.theme.set_font(family)
        self.session.remember("ui.font", family)

    def _themed(self, palette):
        self.theme_button.setIcon(icon("moon" if self.theme.name == "dark" else "sun", palette["text"]))
        for i in range(self.sidebar.count()):
            item = self.sidebar.item(i)
            name = item.data(Qt.ItemDataRole.UserRole + 1)
            if name:
                item.setIcon(icon(name, palette["text"]))

    # ---- pages ----------------------------------------------------------
    def _build_pages(self):
        from Gimntools.GimnRec.ui.qt import panels

        self.pages = {}
        section = None
        for page_id, group, label, icon_name, attr in PAGES:
            if group != section:
                header = QListWidgetItem(group)
                header.setFlags(Qt.ItemFlag.NoItemFlags)
                self.sidebar.addItem(header)
                section = group
            widget = panels.create(page_id, self)
            setattr(self, attr, widget)
            self.stack.addWidget(widget)
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, page_id)
            item.setData(Qt.ItemDataRole.UserRole + 1, icon_name)
            item.setToolTip(label)
            self.sidebar.addItem(item)
            self.pages[page_id] = (item, widget, label)
        self.notebook = self.sidebar    # session key compatibility ("ui.tab")
        self.sidebar.currentItemChanged.connect(self._page_changed)
        self._themed(self.theme.palette)
        self.show_page("reconstruction")

    def _page_changed(self, item, _previous=None):
        if item is None or not item.data(Qt.ItemDataRole.UserRole):
            return
        _, widget, label = self.pages[item.data(Qt.ItemDataRole.UserRole)]
        self.stack.setCurrentWidget(widget)
        self.page_title.setText(label)

    def show_page(self, page_id):
        item = self.pages[page_id][0]
        self.sidebar.setCurrentItem(item)

    def watch_pages(self):
        wanted = self.session.get("ui.page")
        if wanted in self.pages:
            self.show_page(wanted)
        self.sidebar.currentItemChanged.connect(
            lambda item, _p=None: item and item.data(Qt.ItemDataRole.UserRole)
            and self.session.remember("ui.page", item.data(Qt.ItemDataRole.UserRole)))
        self.session.watch_notebook("ui.petsys_tab", self.petsys.notebook)
        notebook = getattr(self.pseudo_panel, "notebook", None)
        if isinstance(notebook, QTabWidget):
            self.session.watch_notebook("ui.pseudo_tab", notebook)

    # ---- workspace UI hooks ---------------------------------------------
    def append_log(self, message):
        self.log_text.appendPlainText(message)

    def show_error(self, message):
        self.busy_label.setText("Something went wrong — see the message and the log")
        messagebox.showerror("GimnTools", message, parent=self)

    def show_info(self, title, message):
        messagebox.showinfo(title, message, parent=self)

    def notify(self, message, ms=6000):
        self.statusBar().showMessage(message, ms)

    def set_busy(self, operation):
        if operation:
            self.busy_label.setText(f"Running: {operation}…")
            self.progress.show()
        else:
            self.busy_label.setText("Ready")
            self.progress.hide()
        self._update_context()

    def show_analytical_lut(self, *payload):
        from Gimntools.GimnRec.ui.qt.analytical import show_lut
        show_lut(self.recon_panel, *payload)

    def _update_context(self):
        if self.current_sino_name:
            self.context.setText(f"Sinogram: {self.current_sino_name} · {len(self.sinograms)} loaded · "
                                 f"{len(self.reconstructions)} reconstruction(s)")

    def _handle(self, kind, payload):
        super()._handle(kind, payload)
        if kind in ("sino_refresh", "recon_list_refresh", "vol_refresh"):
            self._update_context()

    def closeEvent(self, event):
        self.shutdown()
        self.session.flush()
        super().closeEvent(event)


def main(argv=None):
    import matplotlib
    matplotlib.use("QtAgg")

    app = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    app.setApplicationName("GimnTools")
    app.setOrganizationName("GimnTools")
    store = Store()
    mode = store.get_setting("desktop_theme", store.get_setting("vtk_desktop_theme", "system"))
    font = store.get_settings("desktop.").get("desktop.ui.font")
    families = set(QFontDatabase.families())
    if font not in families:
        font = next((f for f in ("Inter", "Noto Sans", "Segoe UI", "Helvetica Neue", "DejaVu Sans")
                     if f in families), app.font().family())
    theme = Theme(app, mode=mode, font_family=font)
    theme.apply()
    window = MainWindow(theme, store)
    window.show()
    return app.exec()
