"""PySide6 desktop: themes, value bindings, page wiring and a reconstruction (synthetic data)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("PySide6.QtSvg")

from PySide6.QtCore import SignalInstance  # noqa: E402
from PySide6.QtWidgets import QApplication, QLineEdit, QWidget  # noqa: E402

from Gimntools.GimnRec.ui.qt.theme import PALETTES, Theme, contrast_ratio  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    # PlotView builds QtAgg canvases directly, so pyplot's backend can stay whatever other tests chose.
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("GIMNTOOLS_DB", str(tmp_path / "desktop.db"))
    from Gimntools.GimnRec.ui.qt.window import MainWindow

    theme = Theme(qapp, mode="dark")
    theme.apply()
    win = MainWindow(theme)
    yield win
    win.close()


@pytest.mark.parametrize("name", sorted(PALETTES))
def test_theme_text_contrast(name):
    p = PALETTES[name]
    for surface in ("surface", "window", "field", "raised", "sidebar"):
        assert contrast_ratio(p["text"], p[surface]) >= 7.0, surface
        assert contrast_ratio(p["muted"], p[surface]) >= 4.5, surface
    assert contrast_ratio(p["accent_text"], p["accent"]) >= 4.5
    assert contrast_ratio(p["text"], p["selection"]) >= 7.0


def test_numeric_entry_keeps_last_valid_value(qapp):
    from Gimntools.GimnRec.ui.qt.core import Var, bind

    var = Var(1.5)
    edit = bind(QLineEdit(), var)
    edit.textEdited.emit("2,5")
    assert var.get() == 2.5
    edit.textEdited.emit("abc")
    assert var.get() == 2.5 and edit.property("invalid") is True
    var.set(4.0)
    assert edit.text() == "4" and edit.property("invalid") is False


def test_every_page_builds_without_shadowing_qt_methods(window):
    from Gimntools.GimnRec.ui.qt.window import PAGES

    for page_id, *_rest, attr in PAGES:
        window.show_page(page_id)
        widget = getattr(window, attr)
        assert window.stack.currentWidget() is widget
        shadowed = [name for name, value in vars(widget).items()
                    if not name.startswith("_") and hasattr(QWidget, name)
                    and not isinstance(value, SignalInstance)]   # PySide caches bound signals here
        assert not shadowed, f"{page_id}: {shadowed}"


def test_window_fits_a_1280_pixel_screen_and_columns_do_not_clip(window):
    from Gimntools.GimnRec.ui.qt.core import ScrollColumn

    assert window.minimumSizeHint().width() <= 1240
    for column in window.findChildren(ScrollColumn):
        if column.maximumWidth() < 16777215:   # bounded columns must fit their content
            assert column.body.minimumSizeHint().width() <= column.maximumWidth(), column.body.children()[:3]


def test_reconstruct_synthetic_sinogram_and_switch_theme(window, qapp):
    n_dist, n_ang = 32, 36
    angles = (np.arange(n_ang) + 0.5) * 180 / n_ang
    bins = (np.arange(n_dist) + 0.5) * 32.0 / n_dist - 16.0
    r = 4.0 * np.cos(np.deg2rad(angles))
    sino = np.exp(-0.5 * ((bins[:, None] - r) / 1.0) ** 2)[None] * 50.0   # synthetic point at x = 4 mm
    window.set_sinogram(sino, 40.0, 32.0, "synthetic", name="synthetic_point")
    window.drain()
    panel = window.recon_panel
    assert panel.var_sino.get() == "synthetic_point"
    panel.v["iters"].set(3)
    panel.v["subsets"].set(4)
    window.run_recon(panel._snapshot(), "synthetic_point", "synthetic_osem")
    window.drain()
    qapp.processEvents()
    volume = window.reconstructions[-1]["volume"]
    assert volume.shape[0] == 1 and volume.sum() > 0
    centre = (np.arange(volume.shape[2]) - (volume.shape[2] - 1) / 2) * window.reconstructions[-1]["spacing"][0]
    peak = np.unravel_index(volume[0].argmax(), volume[0].shape)
    assert abs(centre[peak[1]] - 4.0) <= 1.0
    assert "crystal-pair coverage unavailable" in window.log_text.toPlainText()

    window.set_theme("light")
    panel.canvas.draw()
    face = panel.fig.get_facecolor()
    light = PALETTES["light"]["window"]
    assert np.allclose(face[:3], [int(light[i:i + 2], 16) / 255 for i in (1, 3, 5)], atol=1e-3)
    assert _glyph_value(panel.plot.toolbar) < 128      # dark glyphs on the light theme
    window.set_theme("dark")
    assert _glyph_value(panel.plot.toolbar) > 128      # light glyphs on the dark theme
    assert window.store.get_setting("desktop_theme") == "dark"


def _glyph_value(toolbar):
    """Mean brightness of the opaque pixels of the toolbar's home icon."""
    from PySide6.QtCore import QSize

    image = toolbar._actions["home"].icon().pixmap(QSize(24, 24)).toImage()
    values = [image.pixelColor(x, y).value() for x in range(image.width()) for y in range(image.height())
              if image.pixelColor(x, y).alpha() > 200]
    return sum(values) / len(values)


def test_page_dividers_are_draggable_and_remembered(window, qapp):
    from Gimntools.GimnRec.ui.qt.core import PersistentSplitter

    window.show()
    window.show_page("plot")
    qapp.processEvents()
    splitter = window.plot_panel.findChild(PersistentSplitter)
    assert splitter is not None and splitter.count() == 2
    left, right = splitter.sizes()
    splitter.moveSplitter(left + 60, 1)
    qapp.processEvents()
    assert window.session.get(splitter.key) == splitter.sizes()
    assert splitter.sizes()[0] > left


def test_composer_layout_spacing_is_applied(window, qapp):
    panel = window.plot_panel
    panel.fields.v_wspace.set(0.3)
    panel.fields.v_hspace.set(0.2)
    engine_kwargs = {}
    from matplotlib.figure import Figure

    figure = Figure()
    panel._add_column("case 1")
    panel._add_row("image")
    panel._build_figure(figure)
    engine_kwargs = figure.get_layout_engine().get()
    assert engine_kwargs["wspace"] == pytest.approx(0.3) and engine_kwargs["hspace"] == pytest.approx(0.2)
