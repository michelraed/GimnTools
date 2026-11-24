import json

import numpy as np
import pytest

from Gimntools.GimnRec.calibration import load_calibration
from Gimntools.GimnRec.cli import rays_per_bin_arg
from Gimntools.GimnRec.quality_metrics import fwhm_by_bins, roi_metrics


def gaussian(n=64, pixel=0.5, centre=16.0, sigma=1.0, background=0.0):
    x = np.arange(n) * pixel
    return x, np.exp(-0.5 * ((x - centre) / sigma) ** 2) + background


def test_parabolic_peak_recovers_off_grid_maximum():
    x, p = gaussian(centre=16.25, sigma=1.0)
    plain, _ = fwhm_by_bins(p, x, baseline="zero")
    nema, _ = fwhm_by_bins(p, x, baseline="zero", parabolic_peak=True)
    assert abs(nema - 2.3548) < abs(plain - 2.3548)
    assert abs(nema - 2.3548) < 0.05


def test_roi_metrics_square_on_gaussian_spot():
    x, p = gaussian(n=32, pixel=0.5, centre=8.0, sigma=1.0)
    image = np.outer(p, p)
    m = roi_metrics(image, "square", {"x0": 4, "y0": 4, "size": 24}, 0.5, 0.5)
    assert m["FWHM_X_mm"] == pytest.approx(2.35, abs=0.05)
    assert m["FWHM_Y_mm"] == m["FWHM_X_mm"]
    assert m["FWHM_X_px"] == pytest.approx(m["FWHM_X_mm"] / 0.5, abs=0.02)
    assert m["Max"] == pytest.approx(1.0, abs=0.01)
    assert roi_metrics(image, "square", {"x0": 40, "y0": 40, "size": 3}, 0.5, 0.5) is None


@pytest.mark.parametrize("content", [
    {"dx_cor": 0.5, "dy_cor_mm": 0.0, "phi_offset_deg": 0.0},
    {"dx_cor_mm": "0.5", "dy_cor_mm": 0.0, "phi_offset_deg": 0.0},
    {"dx_cor_mm": float("nan"), "dy_cor_mm": 0.0, "phi_offset_deg": 0.0},
    [0.0, 0.0, 0.0],
])
def test_load_calibration_rejects_missing_or_bad_offsets(tmp_path, content):
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError):
        load_calibration(path)


def test_load_calibration_accepts_complete_file(tmp_path):
    path = tmp_path / "cal.json"
    path.write_text(json.dumps({"dx_cor_mm": 0.4, "dy_cor_mm": -0.1, "phi_offset_deg": 1}))
    assert load_calibration(path)["dx_cor_mm"] == 0.4


def test_rays_per_bin_arg():
    assert rays_per_bin_arg("auto") == "auto"
    assert rays_per_bin_arg("3") == 3
    for bad in ("0", "4x", "-1", "2.0"):
        with pytest.raises(Exception):
            rays_per_bin_arg(bad)
