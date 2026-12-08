"""Drive the real MainWindow.run_recon through the Reconstruction panel's FBP controls.

Unit tests on filters.py cannot show that the widgets are read, passed down and recorded
on the reconstruction; these do.
"""
import numpy as np
import pytest

pytest.importorskip("PySide6.QtWidgets")

from Gimntools.GimnRec.filters import FBP_WINDOWS  # noqa: E402

FOV, NR, NANG, NZ = 40.0, 64, 60, 2


@pytest.fixture
def ui(window):
    b = FOV / NR
    r = (np.arange(NR) + 0.5) * b - FOV / 2
    proj = np.sqrt(2 * np.pi) * 2.0 * np.exp(-r ** 2 / (2 * 2.0 ** 2))
    sino = np.repeat(np.repeat(proj[None, :, None], NANG, axis=2), NZ, axis=0)
    window.sinograms.append({
        "name": "S", "sino": sino, "fov_mm": FOV, "sino_range_mm": FOV,
        "angles": np.linspace(0, 180, NANG, endpoint=False),
        "source": "GATE", "detector_config": None, "norm": None,
    })
    return window


def _run(ui, name, **overrides):
    v = ui.recon_panel.v
    defaults = dict(method="fbp", grid_mode="sinogram", fbp_window="ramp", fbp_cutoff=1.0, fbp_order=5,
                    fbp_hard_cut=True, fbp_pad_mode="pow2", fbp_pad_factor=2, fbp_interp="none",
                    fbp_interp_factor=2, fbp_legacy_scale=False)
    for k, val in {**defaults, **overrides}.items():
        v[k].set(val)
    before = len(ui.reconstructions)
    ui.run_recon(v, "S", name)
    ui.drain()
    assert len(ui.reconstructions) == before + 1, "reconstruction failed"
    return ui.reconstructions[-1]


def test_defaults_produce_a_quantitative_reconstruction(ui):
    rec = _run(ui, "r_default")
    assert rec["method"] == "fbp"
    assert rec["source"] == "S"           # what the sinogram row keys on
    assert rec["volume"].max() == pytest.approx(1.0, abs=0.05)


def test_fbp_settings_are_recorded_on_the_reconstruction(ui):
    rec = _run(ui, "r_rec", fbp_window="hann", fbp_cutoff=0.5, fbp_pad_mode="exact", fbp_pad_factor=3)
    f = rec["fbp"]
    assert f["window"] == "hann"
    assert f["cutoff_nyquist"] == pytest.approx(0.5)
    assert f["pad_mode"] == "exact" and f["pad_length"] == 3 * NR
    assert f["cutoff_mm_inv"] == pytest.approx(0.5 / (2 * FOV / NR))   # mm^-1 matches the radial bin used
    assert "hann" in rec["info"]


def test_manual_display_limits_belong_to_the_selected_reconstruction(ui):
    p = ui.recon_panel
    small = _run(ui, "display_low")
    p.on_new_volume()
    p.ctrl.vmin.set("0.1")
    p.ctrl.vmax.set("0.5")
    p.ctrl.mode.set("manual")
    bright = {**small, "name": "display_bright", "volume": small["volume"] * 10000}
    ui._publish_reconstruction(ui._study_generation, bright, "S", "fbp")
    p.on_new_volume()
    assert p.ctrl.mode.get() == "volume"
    assert p.ax_ax.images[0].get_clim()[1] > 1000
    p.current_recon, ui.volume = small, small["volume"]
    p.on_new_volume()
    assert p.ctrl.mode.get() == "manual"
    assert p.ax_ax.images[0].get_clim() == (0.1, 0.5)


@pytest.mark.parametrize("name", list(FBP_WINDOWS))
def test_every_window_runs(ui, name):
    volume = _run(ui, f"r_w_{name}", fbp_window=name, fbp_cutoff=0.6)["volume"]
    assert np.isfinite(volume).all() and volume.max() > 0


@pytest.mark.parametrize("mode,factor,expected", [("none", 1, 64), ("none", 4, 64), ("pow2", 2, 128), ("exact", 3, 192)])
def test_every_padding_procedure_runs(ui, mode, factor, expected):
    rec = _run(ui, f"r_p_{mode}{factor}", fbp_pad_mode=mode, fbp_pad_factor=factor)
    assert rec["fbp"]["pad_length"] == expected


def test_lower_cutoff_smooths_the_image(ui):
    sharp = _run(ui, "r_sharp", fbp_window="hann", fbp_cutoff=1.0)["volume"][0]
    smooth = _run(ui, "r_smooth", fbp_window="hann", fbp_cutoff=0.2)["volume"][0]
    grad = lambda a: np.abs(np.diff(a, axis=1)).mean()
    assert grad(smooth) < grad(sharp)


@pytest.mark.parametrize("kind", ["linear", "cubic", "conservative"])
def test_radial_interpolation_changes_the_matrix_in_sinogram_mode(ui, kind):
    rec = _run(ui, f"r_i_{kind}", fbp_interp=kind, fbp_interp_factor=2)
    assert rec["volume"].shape[1] == 2 * NR
    assert rec["fbp"]["interp"] == kind and rec["fbp"]["interp_factor"] == 2


def test_interpolation_keeps_the_scale_on_a_fixed_grid(ui):
    """Resampling the projections must not rescale the image on a pinned grid."""
    base = _run(ui, "r_ni", grid_mode="matrix", n_img=64)["volume"].max()
    for k in (2, 4):
        got = _run(ui, f"r_i{k}", grid_mode="matrix", n_img=64,
                   fbp_interp="linear", fbp_interp_factor=k)["volume"].max()
        assert got == pytest.approx(base, rel=0.06), f"interp x{k} rescaled the image: {got} vs {base}"


def test_legacy_scale_reproduces_the_old_ratio(ui):
    new = _run(ui, "r_new", grid_mode="matrix", n_img=128)["volume"].max()
    old = _run(ui, "r_old", grid_mode="matrix", n_img=128, fbp_legacy_scale=True)["volume"].max()
    assert old / new == pytest.approx((FOV / 128) / (FOV / NR), rel=1e-6)


def test_cutoff_hint_reports_physical_units(ui):
    p = ui.recon_panel
    p.var_sino.set("S")
    p.v["fbp_cutoff"].set(0.5)
    p.v["fbp_interp"].set("none")
    p._update_fbp_hint()
    assert "0.400 mm" in p.lbl_cutoff.text()


def test_cutoff_hint_accounts_for_interpolation(ui):
    """Interpolating halves the bin, so Nyquist doubles and the hint must move."""
    p = ui.recon_panel
    p.var_sino.set("S")
    p.v["fbp_interp"].set("none")
    p._update_fbp_hint()
    a = p.lbl_cutoff.text()
    p.v["fbp_interp"].set("linear")
    p.v["fbp_interp_factor"].set(2)
    p._update_fbp_hint()
    b = p.lbl_cutoff.text()
    assert "0.6250 mm" in a and "0.3125 mm" in b
