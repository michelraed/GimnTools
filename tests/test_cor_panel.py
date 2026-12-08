"""Interactive centre-of-rotation control of the Sinogram panel (PySide6, synthetic data)."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6.QtWidgets")

SR, ND, NA = 32.0, 64, 36
BW = SR / ND
SHIFT_BINS = int(round(4.0 / BW))          # injected +4 mm axis offset


def _event(ax, y):
    return SimpleNamespace(inaxes=ax, ydata=y, xdata=90.0, button=1)


@pytest.fixture
def sp(window):
    z = np.zeros((3, ND, NA))
    z[:, ND // 2 + SHIFT_BINS, :] = 100.0
    window.set_sinogram(z, fov_mm=SR, sino_range_mm=SR, source="TEST",
                        detector_config={"Half_FOV": SR / 2, "sipm_pitch": [1.0, 1.0]},
                        angles_deg=(np.arange(NA) + 0.5) * (180.0 / NA), name="synthetic")
    window.drain()
    window.sino_panel.on_new()
    window.recon_panel.refresh_sino_list(select="synthetic")
    return window.sino_panel


def _line_y(sp):
    return float(np.asarray(sp._cor_line.get_ydata())[0])


def test_cor_starts_at_zero_with_a_line(sp):
    assert sp.var_cor.get() == 0.0
    assert sp._cor_line is not None


def test_line_follows_the_spin_value(sp):
    sp.var_cor.set(2.5)
    assert _line_y(sp) == pytest.approx(2.5)


def test_nudge_moves_by_one_radial_bin(sp):
    assert sp.var_step.get() == pytest.approx(BW)
    sp.var_cor.set(2.5)
    sp._nudge(+1)
    assert sp.var_cor.get() == pytest.approx(2.5 + BW)
    sp._nudge(-1)
    assert sp.var_cor.get() == pytest.approx(2.5)


def test_click_sets_cor_and_drag_follows_until_release(sp):
    sp._on_click(_event(sp.ax, -3.25))
    assert sp.var_cor.get() == pytest.approx(-3.25) and _line_y(sp) == pytest.approx(-3.25)
    sp._on_motion(_event(sp.ax, 1.75))
    assert sp.var_cor.get() == pytest.approx(1.75)
    sp._on_release(_event(sp.ax, 1.75))
    sp._on_motion(_event(sp.ax, 9.0))
    assert sp.var_cor.get() == pytest.approx(1.75)


def test_click_ignored_when_interaction_is_off(sp):
    sp.var_cor.set(1.75)
    sp.fields.var_click.set(False)
    sp._on_click(_event(sp.ax, -8.0))
    assert sp.var_cor.get() == pytest.approx(1.75)


def test_cor_is_stored_on_the_entry_and_synced_to_the_recon_panel(sp, window):
    sp.var_cor.set(1.75)
    assert window.get_sinogram("synthetic")["cor_mm"] == pytest.approx(1.75)
    assert window.recon_panel.v["cor_mm"].get() == pytest.approx(1.75)


def test_estimate_recovers_the_injected_offset(sp):
    sp._estimate()
    assert abs(sp.var_cor.get() - SHIFT_BINS * BW) < BW


def test_cor_reaches_the_reconstructor(sp, window):
    sp.var_cor.set(1.25)
    v = window.recon_panel.v
    v["method"].set("fbp")
    window.run_recon(v, "synthetic", "test_recon")
    window.drain()
    rec = window.reconstructions[-1]
    assert rec["geometry"]["cor_mm"] == pytest.approx(1.25)
    assert np.isfinite(rec["volume"]).all()
