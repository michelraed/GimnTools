"""Light and dark presentation for the PySide6 desktop.

One palette drives the Qt palette, the style sheet, the icons and the
Matplotlib figures, so text never inherits a foreground meant for the other
theme (the cause of white-on-white labels in the earlier Tk launcher).
"""

from weakref import WeakSet

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QFontDatabase, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

# Contrast (WCAG 2.x) checked against "surface": text >= 13:1, muted >= 6:1,
# accent_text on accent >= 5.5:1 in both themes (see tests/test_qt_desktop.py).
PALETTES = {
    "light": {
        "window": "#eef1f5", "surface": "#ffffff", "raised": "#e6eaf0", "hover": "#dbe2ea",
        "sidebar": "#e3e8ee", "field": "#ffffff", "text": "#17202b", "muted": "#4d5966",
        "border": "#c4ccd6", "accent": "#0b6b60", "accent_hover": "#08574e",
        "accent_text": "#ffffff", "selection": "#cde8e3", "danger": "#b42318",
        "warning": "#8a5300", "plot": "#ffffff",
    },
    "dark": {
        "window": "#10151b", "surface": "#171e26", "raised": "#202933", "hover": "#2a3542",
        "sidebar": "#131a21", "field": "#0f141a", "text": "#e6ebf1", "muted": "#a2aebb",
        "border": "#35414e", "accent": "#4cc9b0", "accent_hover": "#72d8c4",
        "accent_text": "#05261f", "selection": "#1d4842", "danger": "#f97066",
        "warning": "#f5b04c", "plot": "#171e26",
    },
}


PREFERRED_FONTS = ("Inter", "Noto Sans", "Segoe UI", "Helvetica Neue", "DejaVu Sans", "Ubuntu")


def relative_luminance(color):
    rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast_ratio(a, b):
    la, lb = sorted((relative_luminance(a), relative_luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def system_mode():
    hints = QApplication.styleHints()
    scheme = getattr(hints, "colorScheme", lambda: None)()
    return "dark" if scheme == Qt.ColorScheme.Dark else "light"


def style_sheet(p, font_family, base_pt):
    small = max(8, base_pt - 1)
    return f"""
* {{ font-family: "{font_family}"; font-size: {base_pt}pt; }}
QWidget {{ color: {p['text']}; background: transparent; }}
QMainWindow, QDialog, QMessageBox, #page {{ background: {p['window']}; }}
QToolTip {{ color: {p['text']}; background: {p['surface']}; border: 1px solid {p['border']}; padding: 4px 6px; }}
QLabel[role="hint"] {{ color: {p['muted']}; font-size: {small}pt; }}
QLabel[role="title"] {{ font-size: {base_pt + 5}pt; font-weight: 600; }}
QLabel[role="brand"] {{ font-size: {base_pt + 3}pt; font-weight: 700; }}
QLabel[role="status"] {{ color: {p['muted']}; }}
QLabel[role="error"] {{ color: {p['danger']}; }}
#header {{ background: {p['surface']}; border-bottom: 1px solid {p['border']}; }}
#sidebar {{ background: {p['sidebar']}; border: none; border-right: 1px solid {p['border']}; outline: 0; padding: 6px 0; }}
#sidebar::item {{ padding: 7px 12px; margin: 1px 8px; border-radius: 6px; color: {p['text']}; }}
#sidebar::item:hover {{ background: {p['hover']}; }}
#sidebar::item:selected {{ background: {p['selection']}; color: {p['text']}; font-weight: 600; }}
#sidebar::item:disabled {{ color: {p['muted']}; font-size: {small}pt; font-weight: 600; padding: 12px 12px 3px 12px; }}
QGroupBox {{ background: {p['surface']}; border: 1px solid {p['border']}; border-radius: 8px;
             margin-top: 22px; padding: 10px 10px 8px 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 4px; top: 2px; padding: 0 4px; color: {p['text']}; font-weight: 600; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {p['field']}; color: {p['text']}; border: 1px solid {p['border']}; border-radius: 5px;
    padding: 3px 6px; selection-background-color: {p['selection']}; selection-color: {p['text']}; min-height: 20px; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border: 1px solid {p['accent']}; }}
QLineEdit[invalid="true"], QSpinBox[invalid="true"] {{ border: 1px solid {p['danger']}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {p['muted']}; background: {p['raised']}; }}
QLineEdit[readOnly="true"] {{ background: {p['raised']}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {p['surface']}; color: {p['text']}; border: 1px solid {p['border']};
    selection-background-color: {p['selection']}; selection-color: {p['text']}; outline: 0; }}
QPushButton, QToolButton {{ background: {p['raised']}; color: {p['text']}; border: 1px solid {p['border']};
    border-radius: 5px; padding: 4px 10px; min-height: 20px; }}
QPushButton:hover, QToolButton:hover {{ background: {p['hover']}; }}
QPushButton:pressed, QToolButton:pressed, QToolButton:checked {{ background: {p['selection']}; }}
QPushButton:focus, QToolButton:focus {{ border: 1px solid {p['accent']}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {p['muted']}; background: {p['window']}; }}
QPushButton[primary="true"] {{ background: {p['accent']}; color: {p['accent_text']}; border: 1px solid {p['accent']}; font-weight: 600; padding: 6px 14px; }}
QPushButton[primary="true"]:hover {{ background: {p['accent_hover']}; }}
QPushButton[primary="true"]:disabled {{ background: {p['raised']}; color: {p['muted']}; border-color: {p['border']}; }}
QToolButton[flat="true"] {{ background: transparent; border: 1px solid transparent; }}
QToolButton[flat="true"]:hover {{ background: {p['hover']}; }}
QCheckBox, QRadioButton {{ color: {p['text']}; spacing: 6px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 15px; height: 15px; border: 1px solid {p['border']}; background: {p['field']}; }}
QCheckBox::indicator {{ border-radius: 3px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {{ background: {p['accent']}; border-color: {p['accent']}; }}
QCheckBox::indicator:focus, QRadioButton::indicator:focus {{ border-color: {p['accent']}; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {p['muted']}; padding: 7px 14px; border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {p['text']}; border-bottom: 2px solid {p['accent']}; font-weight: 600; }}
QTabBar::tab:hover {{ color: {p['text']}; }}
QTreeView, QTableView, QListView, QTreeWidget, QListWidget {{ background: {p['surface']}; color: {p['text']};
    border: 1px solid {p['border']}; border-radius: 5px; alternate-background-color: {p['window']};
    selection-background-color: {p['selection']}; selection-color: {p['text']}; outline: 0; }}
QHeaderView::section {{ background: {p['raised']}; color: {p['text']}; border: none; border-right: 1px solid {p['border']};
    border-bottom: 1px solid {p['border']}; padding: 4px 6px; font-weight: 600; }}
QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {p['border']}; border-radius: 4px; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {p['muted']}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: none; width: 0; height: 0; }}
QSlider::groove:horizontal {{ height: 4px; background: {p['border']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {p['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {p['surface']}; border: 2px solid {p['accent']}; width: 12px; margin: -6px 0; border-radius: 7px; }}
QSlider::handle:horizontal:focus {{ background: {p['selection']}; }}
QProgressBar {{ background: {p['raised']}; border: none; border-radius: 3px; max-height: 6px; }}
QProgressBar::chunk {{ background: {p['accent']}; border-radius: 3px; }}
QStatusBar {{ background: {p['surface']}; border-top: 1px solid {p['border']}; color: {p['muted']}; }}
QStatusBar QLabel {{ color: {p['muted']}; }}
QMenu {{ background: {p['surface']}; color: {p['text']}; border: 1px solid {p['border']}; padding: 4px; }}
QMenu::item {{ padding: 5px 18px 5px 10px; border-radius: 4px; }}
QMenu::item:selected {{ background: {p['selection']}; color: {p['text']}; }}
QMenu::separator {{ height: 1px; background: {p['border']}; margin: 4px 6px; }}
QSplitter::handle {{ background: {p['border']}; }}
QPlainTextEdit#log {{ background: {p['surface']}; border: none; border-top: 1px solid {p['border']}; border-radius: 0;
    font-family: "DejaVu Sans Mono", "Consolas", monospace; font-size: {small}pt; }}
"""


def qt_palette(p):
    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: "window", QPalette.ColorRole.WindowText: "text",
        QPalette.ColorRole.Base: "field", QPalette.ColorRole.AlternateBase: "window",
        QPalette.ColorRole.Text: "text", QPalette.ColorRole.Button: "raised",
        QPalette.ColorRole.ButtonText: "text", QPalette.ColorRole.ToolTipBase: "surface",
        QPalette.ColorRole.ToolTipText: "text", QPalette.ColorRole.Highlight: "selection",
        QPalette.ColorRole.HighlightedText: "text", QPalette.ColorRole.PlaceholderText: "muted",
        QPalette.ColorRole.Link: "accent", QPalette.ColorRole.BrightText: "danger",
    }
    for role, key in roles.items():
        pal.setColor(role, QColor(p[key]))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(p["muted"]))
    return pal


def style_figure(figure, p):
    """Apply chrome colours; data colours (colormaps, line colours) stay as drawn."""
    figure.set_facecolor(p["window"])
    for text in figure.texts:
        text.set_color(p["text"])
    for ax in figure.axes:
        ax.set_facecolor(p["plot"])
        ax.tick_params(colors=p["muted"], which="both")
        ax.title.set_color(p["text"])
        ax.xaxis.label.set_color(p["muted"])
        ax.yaxis.label.set_color(p["muted"])
        for spine in ax.spines.values():
            spine.set_color(p["border"])
        legend = ax.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor(p["surface"])
            legend.get_frame().set_edgecolor(p["border"])
            for text in legend.get_texts():
                text.set_color(p["text"])


_CURRENT = [None]


def current():
    """The application's Theme (None before the desktop starts, e.g. in tests)."""
    return _CURRENT[0]


class Theme:
    """Current palette plus everything that has to be restyled when it changes."""

    MODES = ("system", "light", "dark")

    def __init__(self, app, mode="system", font_family=None, base_pt=10):
        self.app = app
        self.mode = mode if mode in self.MODES else "system"
        self.font_family = font_family or "Inter"
        self.base_pt = base_pt
        self.canvases = WeakSet()
        self.icon_buttons = []   # (weakref-able widget, icon name, role)
        self.listeners = []
        _CURRENT[0] = self
        hints = QApplication.styleHints()
        if hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(lambda *_: self.mode == "system" and self.apply())

    @classmethod
    def from_store(cls, app, store):
        """Theme and interface font saved by an earlier session (``desktop_theme``, ``desktop.ui.font``)."""
        mode = store.get_setting("desktop_theme", store.get_setting("vtk_desktop_theme", "system"))
        families = set(QFontDatabase.families())
        font = store.get_settings("desktop.").get("desktop.ui.font")
        if font not in families:
            font = next((f for f in PREFERRED_FONTS if f in families), app.font().family())
        return cls(app, mode=mode, font_family=font)

    @property
    def name(self):
        return system_mode() if self.mode == "system" else self.mode

    @property
    def palette(self):
        return PALETTES[self.name]

    def set_mode(self, mode):
        self.mode = mode if mode in self.MODES else "system"
        self.apply()

    def set_font(self, family):
        self.font_family = family
        self.apply()

    def apply(self):
        p = self.palette
        if self.app.style().name().lower() != "fusion":
            self.app.setStyle("Fusion")
        self.app.setPalette(qt_palette(p))
        self.app.setStyleSheet(style_sheet(p, self.font_family, self.base_pt))
        for widget, name, role in list(self.icon_buttons):
            try:
                widget.setIcon(icon(name, p[role]))
            except RuntimeError:   # widget deleted by Qt
                self.icon_buttons.remove((widget, name, role))
        for canvas in list(self.canvases):
            try:
                canvas.draw_idle()
            except RuntimeError:
                pass
        for listener in list(self.listeners):
            listener(p)

    def set_icon(self, widget, name, role="text"):
        """Give a button an icon that is recoloured with the theme."""
        widget.setIcon(icon(name, self.palette[role]))
        self.icon_buttons.append((widget, name, role))
        return widget


# ---------------------------------------------------------------------------
#  Line icons (24x24, 1.75 stroke). Drawn for this application; stroke colour
#  is substituted per theme so icons keep contrast on every surface.
# ---------------------------------------------------------------------------

_ICON_PATHS = {
    "detector": '<rect x="3" y="4" width="5" height="16" rx="1"/><rect x="16" y="4" width="5" height="16" rx="1"/>'
                '<path d="M8 12h8" stroke-dasharray="2 2"/><circle cx="12" cy="12" r="1.6"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    "sinogram": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 12c3-6 6-6 9 0s6 6 9 0"/>',
    "reconstruct": '<circle cx="12" cy="12" r="8.5"/><circle cx="10" cy="10" r="2"/><circle cx="15" cy="14.5" r="1.4"/><path d="M12 3.5v2M12 18.5v2M3.5 12h2M18.5 12h2"/>',
    "listmode": '<path d="M4 6h16M4 12h16M4 18h10"/><circle cx="18" cy="18" r="2"/>',
    "convergence": '<path d="M3 20h18"/><path d="M4 17c3-9 6-11 16-12"/><path d="M4 17l4-2 4 1 4-3 4-1" opacity=".55"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/>',
    "dicom": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4"/><path d="M9 13h6M9 17h6"/>',
    "figure": '<rect x="3" y="4" width="8" height="7" rx="1"/><rect x="13" y="4" width="8" height="7" rx="1"/><rect x="3" y="13" width="8" height="7" rx="1"/><rect x="13" y="13" width="8" height="7" rx="1"/>',
    "target": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/>',
    "database": '<ellipse cx="12" cy="5.5" rx="7.5" ry="2.5"/><path d="M4.5 5.5v13c0 1.4 3.4 2.5 7.5 2.5s7.5-1.1 7.5-2.5v-13"/><path d="M4.5 12c0 1.4 3.4 2.5 7.5 2.5s7.5-1.1 7.5-2.5"/>',
    "simulate": '<circle cx="12" cy="12" r="2"/><path d="M12 4a8 8 0 0 1 8 8M12 20a8 8 0 0 1-8-8"/><path d="M5 5l2 2M17 17l2 2"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    "moon": '<path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>',
    "open": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "save": '<path d="M5 3h11l3 3v13a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M7 3v5h8V3M7 21v-7h10v7"/>',
    "play": '<path d="M7 4.5v15l12-7.5z"/>',
    "stack": '<path d="M7 4.5v15l12-7.5z"/><path d="M3 6v12"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "minus": '<path d="M5 12h14"/>',
    "trash": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
    "refresh": '<path d="M20 11a8 8 0 0 0-14.3-4.9L4 8"/><path d="M4 3v5h5"/><path d="M4 13a8 8 0 0 0 14.3 4.9L20 16"/><path d="M20 21v-5h-5"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7"/>',
    "export": '<path d="M12 15V3M7 8l5-5 5 5"/><path d="M5 13v6a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-6"/>',
    "import": '<path d="M12 3v12M7 10l5 5 5-5"/><path d="M5 13v6a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-6"/>',
    "crosshair": '<circle cx="12" cy="12" r="7"/><path d="M12 2v6M12 16v6M2 12h6M16 12h6"/>',
    "log": '<path d="M5 4h14v16H5z"/><path d="M8 8h8M8 12h8M8 16h5"/>',
    "up": '<path d="M6 15l6-6 6 6"/>',
    "down": '<path d="M6 9l6 6 6-6"/>',
    "left": '<path d="M15 6l-6 6 6 6"/>',
    "right": '<path d="M9 6l6 6-6 6"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="1.5"/>',
}

ICON_NAMES = tuple(_ICON_PATHS)
_cache = {}


def icon(name, color, size=20):
    key = (name, color, size)
    if key not in _cache:
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
               f'stroke="{color}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
               f'{_ICON_PATHS[name]}</svg>')
        renderer = QSvgRenderer(QByteArray(svg.encode()))
        result = QIcon()
        for scale in (1, 2):
            pixmap = QPixmap(size * scale, size * scale)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            renderer.render(painter, QRectF(0, 0, size * scale, size * scale))
            painter.end()
            pixmap.setDevicePixelRatio(scale)
            result.addPixmap(pixmap)
        _cache[key] = result
    return _cache[key]
