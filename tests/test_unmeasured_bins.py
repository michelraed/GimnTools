"""Regression tests for unmeasured sinogram bins, OSEM subsets and the PSF kernel.

All data are synthetic.
"""

import numpy as np
import pytest

from Gimntools.GimnRec.filters import make_psf_kernel
from Gimntools.GimnRec.normalization import crystal_pair_coverage
from Gimntools.GimnRec.reconstructor import siddon_reconstructor


def _point_sinogram(n_dist=16, n_ang=20, source=(2.0, -1.0), sino_range=16.0):
    angles = (np.arange(n_ang) + 0.5) * 180.0 / n_ang
    bins = (np.arange(n_dist) + 0.5) * sino_range / n_dist - sino_range / 2
    theta = np.deg2rad(angles)
    r = source[0] * np.cos(theta) + source[1] * np.sin(theta)
    sino = np.exp(-0.5 * ((bins[:, None] - r[None, :]) / 0.8) ** 2) * 100.0
    return sino[None], angles, sino_range


def _with_unmeasured_columns(sino, empty):
    norm = np.ones(sino.shape[1:])
    norm[:, empty] = 0.0
    sino = sino.copy()
    sino[0][:, empty] = 0.0
    return sino, norm


def test_osem_subset_with_only_unmeasured_bins_keeps_the_image():
    sino, angles, srange = _point_sinogram()
    # Interleaved subsets of 20 angles into 5: subset 1 holds columns 1, 6, 11, 16.
    sino, norm = _with_unmeasured_columns(sino, [1, 6, 11, 16])
    rec = siddon_reconstructor(sino, fov_mm=srange, sino_range_mm=srange, voxel_mm=1.0)
    image = rec.osem(angles, iterations=4, subsets_n=5, norm_sino=norm, verbose=False,
                     regularization_every=0)[0]
    assert image.sum() > 0
    peak = np.unravel_index(image.argmax(), image.shape)
    centre = (np.arange(image.shape[0]) - (image.shape[0] - 1) / 2) * rec.voxel_mm
    assert abs(centre[peak[1]] - 2.0) <= 1.0 and abs(centre[peak[0]] + 1.0) <= 1.0


def test_osem_refuses_to_erase_the_image_when_unmeasured_bins_are_modelled_as_zero_counts():
    sino, angles, srange = _point_sinogram()
    sino, _ = _with_unmeasured_columns(sino, [1, 6, 11, 16])
    rec = siddon_reconstructor(sino, fov_mm=srange, sino_range_mm=srange, voxel_mm=1.0)
    with pytest.raises(ValueError, match="unmeasured"):
        rec.osem(angles, iterations=2, subsets_n=5, verbose=False, regularization_every=0)


def test_mlem_and_osem_agree_on_the_fully_measured_point():
    sino, angles, srange = _point_sinogram()
    rec = siddon_reconstructor(sino, fov_mm=srange, sino_range_mm=srange, voxel_mm=1.0)
    mlem = rec.mlem(angles, iterations=40, verbose=False, regularization_every=0)[0]
    osem = rec.osem(angles, iterations=8, subsets_n=5, verbose=False, regularization_every=0)[0]
    assert np.unravel_index(mlem.argmax(), mlem.shape) == np.unravel_index(osem.argmax(), osem.shape)


@pytest.mark.parametrize("fwhm_bins", [0.4, 0.8, 1.5, 4.0])
def test_psf_kernel_variance_matches_the_requested_fwhm(fwhm_bins):
    kernel = make_psf_kernel(fwhm_bins, 1.0)
    x = np.arange(kernel.size) - kernel.size // 2
    assert kernel.sum() == pytest.approx(1.0)
    assert np.allclose(kernel, kernel[::-1]) and (kernel >= 0).all()
    sigma = fwhm_bins / (2 * np.sqrt(2 * np.log(2)))
    assert np.sum(kernel * x ** 2) == pytest.approx(sigma ** 2, rel=1e-3)


def test_psf_kernel_legacy_keeps_the_point_sampled_gaussian():
    kernel = make_psf_kernel(2.3548200450309493, 1.0, legacy=True)   # sigma = 1 bin
    assert kernel.size == 9 and kernel.sum() == pytest.approx(1.0)
    assert kernel[5] / kernel[4] == pytest.approx(np.exp(-0.5), rel=1e-12)
    assert kernel[8] / kernel[4] == pytest.approx(np.exp(-8.0), rel=1e-12)


def test_crystal_pair_coverage_needs_acquisition_metadata():
    with pytest.raises(ValueError, match="acquisition"):
        crystal_pair_coverage(None, (15, 180), 26.88)


@pytest.mark.parametrize("n_ang,subsets_n,order", [(20, 5, "interleaved"), (23, 4, "interleaved"),
                                                   (20, 5, "contiguous"), (23, 4, "contiguous"), (7, 7, "interleaved")])
def test_build_subsets_partitions_every_angle_exactly_once(n_ang, subsets_n, order):
    from Gimntools.GimnRec.reconstructor import build_subsets

    subsets = build_subsets(n_ang, subsets_n, order)
    assert len(subsets) == subsets_n
    assert sorted(np.concatenate(subsets).tolist()) == list(range(n_ang))
    with pytest.raises(ValueError):
        build_subsets(n_ang, n_ang + 1, order)


def test_detector_config_json_round_trip_keeps_arrays(tmp_path):
    from pathlib import Path
    from Gimntools.GimnRec.data_loaders import load_detector_config, save_detector_config

    src = Path(__file__).resolve().parents[1] / "examples/CONFIG_PETSYS/detector_config_petsys.json"
    cfg = load_detector_config(src)
    save_detector_config(cfg, tmp_path / "again.json")
    again = load_detector_config(tmp_path / "again.json")
    assert again.keys() == cfg.keys()
    for key, value in cfg.items():
        np.testing.assert_array_equal(again[key], value)
