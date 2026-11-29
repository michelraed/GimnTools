"""Public API surface and the forward/adjoint projector methods (synthetic data)."""

import numpy as np
import pytest

import Gimntools.GimnRec as gr


def test_every_public_name_resolves():
    for name in gr.__all__:
        assert callable(getattr(gr, name)), name


def _simulator(slices=1, **kwargs):
    return gr.siddon_reconstructor(np.zeros((slices, 24, 18)), sino_range_mm=24.0, n_img=32, voxel_mm=0.75,
                                   verbose=False, **kwargs)


def test_project_and_backproject_are_adjoint_for_slices_and_volumes():
    rng = np.random.default_rng(0)
    angles = (np.arange(18) + 0.5) * 10.0
    sim = _simulator(2, cor_mm=0.4)
    kernel = gr.make_psf_kernel(1.5, 1.0)
    x, y = rng.random((2, 32, 32)), rng.random((2, 24, 18))
    ax = sim.project(x, angles, psf_kernel=kernel)
    aty = sim.backproject(y, angles, psf_kernel=kernel)
    assert ax.shape == (2, 24, 18) and aty.shape == (2, 32, 32)
    assert np.vdot(ax, y) == pytest.approx(np.vdot(x, aty), rel=1e-12)
    assert np.allclose(sim.project(x[0], angles, psf_kernel=kernel), ax[0])


def test_projected_point_reconstructs_at_its_position():
    angles = (np.arange(18) + 0.5) * 10.0
    sim = _simulator()
    coords = (np.arange(32) - 15.5) * 0.75
    image = np.zeros((32, 32))
    image[np.argmin(abs(coords - 3.0)), np.argmin(abs(coords + 4.5))] = 1.0   # y = 3, x = -4.5 mm
    data = sim.project(image, angles)[None] * 1000
    rec = gr.siddon_reconstructor(data, sino_range_mm=24.0, n_img=32, voxel_mm=0.75, verbose=False)
    out = rec.mlem(angles, iterations=30, regularization_every=0, verbose=False)[0]
    iy, ix = np.unravel_index(out.argmax(), out.shape)
    assert (coords[ix], coords[iy]) == pytest.approx((-4.5 + 0.375, 3.0 - 0.375), abs=0.8)


def test_project_rejects_wrong_shapes():
    with pytest.raises(ValueError, match="image must be"):
        _simulator().project(np.zeros((10, 10)), [0.0])
