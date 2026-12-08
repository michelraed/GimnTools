"""
reconstruction_v2.py
====================

Refined reconstruction pipeline that incorporates the parameters estimated
by the joint calibration (calibration.joint_calibration).

Corrections/model:
  1) Centre of rotation (COR): compensated in the projector GEOMETRY.
  2) Encoder offset (phi_offset): modifies the projection angles, not counts.
  3) Raw prompt data and exposure-scaled additive background remain separate
     in Poisson MLEM/OSEM; linear FBP can use the background difference.
  4) Supports arbitrary positive gantry-angle count consistent with data.

Deliberately NOT done (documented limitations):
  - Out-of-plane detector tilt.
  - Per-crystal-pair efficiency correction (requires an adequate flood).
  - Attenuation or scatter correction.

Usage:
    >>> from Gimntools.GimnRec.calibration import load_calibration
    >>> cal = load_calibration('calibration.json')
    >>> res = process_file_v2(fname, bgname, cfg, det_angles, params, rsec,
    ...                        calibration=cal, methods=("osem", "fbp"))
"""

import os
import numpy as np

from Gimntools.GimnRec.reconstruct import (
    RECON_DEFAULTS, _fbp, _fbp_input, _with_coverage, grid_kwargs, parse_methods, resolve_options,
    sinogram_entry,
)
from Gimntools.GimnRec.reconstructor import siddon_reconstructor
from Gimntools.GimnRec.utils import coincidence_to_lor


# ---------------------------------------------------------------------------
#  Applying the corrections to the sinogram
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
#  Main pipeline (replacement for the legacy process_file)
# ---------------------------------------------------------------------------

def process_file_v2(fname, bgname, cfg, det_angles, params, rsec,
                     calibration,
                     fwhm_mm=RECON_DEFAULTS["fwhm"], n_dist_out=128, angular_sigma=0.5,
                     recon_iters=RECON_DEFAULTS["iters"], recon_subsets=5, mlem_iters=100,
                     gauss_every=RECON_DEFAULTS["gevery"], gauss_sigma=RECON_DEFAULTS["gsigma"],
                     use_psf=RECON_DEFAULTS["use_psf"],   # -> regularization_*
                     rotation_angles_override=None,
                     save_intermediates=True, plot=False,
                     output_prefix="",
                     n_img=None, voxel_mm=None, rays_per_bin="auto",
                     backproject_chunks=RECON_DEFAULTS["bp_chunks"], interpolate_radial=False,
                     cor_mm=RECON_DEFAULTS["cor_mm"], background_scale=1.0,
                     methods=("osem", "mlem", "fbp"), *, detector_response=None,
                     model_coverage=RECON_DEFAULTS["model_coverage"]):
    """
    Refined reconstruction pipeline.

    Applies:
      - Poisson MLEM/OSEM on measured prompt count bins with additive background
      - Background subtraction/rebin/smoothing for linear FBP ONLY
      - Calibrated COR and encoder offsets in the system geometry, not counts
      - Configurable OSEM / MLEM / FBP selection
      - No flood sensitivity correction (norm_sino=None).

    Supports acquisitions with 12 or 24 gantry positions, controlled by
    `rotation_angles_override`. If None, uses cfg['rotation_angles'].

    Parameters
    ----------
    calibration : dict
        Output of calibration.joint_calibration or load_calibration().
    plot : bool
        Draw the stage plots (when ``save_intermediates``) and, with all three
        methods, the OSEM/MLEM/FBP comparison (``plots.plot_stages_mm`` and
        ``plots.plot_comparison_mm``).
    rotation_angles_override : int or None
        For 24-angle acquisitions, pass 24. For regular 12-angle files,
        leave None.

    Image-grid control (volume-driven reconstruction)
    ------------------------------------------------
    n_img, voxel_mm : int / float, optional
        Reconstruction matrix (n_img x n_img) and in-plane voxel size (mm).
        Give either of them, or both. When either is given, the image grid
        is defined EXPLICITLY instead of being inherited from the number of
        radial bins, and ``interpolate_radial`` should normally be set to
        False so the measured bins are used as acquired.
          * n_img only     -> voxel = fov_mm / n_img
          * voxel_mm only  -> n_img  = round(fov_mm / voxel_mm)
          * both           -> fov is redefined as n_img * voxel_mm
        Leaving both as None uses the original measured number of radial bins
        for EM; FBP may use a different bin count if it is resampled.
    interpolate_radial : bool
        Whether to radially rebin the sinogram to ``n_dist_out``.  The
        default is False: reconstruct directly from the measured bins.
        When enabled, the FBP-only difference is rebinned conservatively.
        MLEM/OSEM ALWAYS receive the original count bins. Rebinning creates
        correlated bin noise, incompatible with a naive independent-Poisson
        EM likelihood.
    rays_per_bin : int or 'auto'
        Sub-rays traced per radial bin (see siddon_reconstructor). 'auto'
        keeps the sub-ray spacing below one voxel, which is required once
        the voxel is smaller than the radial bin.
    backproject_chunks : int
        >1 parallelizes the backprojection over angle chunks.
    cor_mm : float
        CONSTANT radial offset of the rotation axis (mm), applied to the
        projector geometry (no sinogram resampling). This is independent of
        the calibrated (dx, dy) sinusoidal COR correction applied in step 5;
        use `corrections.estimate_cor_offset` to obtain it. Both can be used
        together, but if the calibration already contains a non-zero
        (dx, dy) check that you are not correcting the same misalignment
        twice.
    model_coverage : bool
        Default True. MLEM/OSEM use ``normalization.crystal_pair_coverage``
        as ``norm_sino`` so bins that no crystal pair reaches are treated as
        unmeasured. False reproduces the 2.1.0 behaviour (every bin
        treated as a measured count, unmeasured bins as zeros).
    """
    name = os.path.basename(fname).replace(".root", "")
    fov_mm = 2.0 * cfg["Half_FOV"]
    sino_range_mm = cfg.get("sino_range_mm", cfg["crystal_size"][1])

    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"{'='*70}")
    print(f"  Image FOV: {fov_mm:.1f} mm | sino range: {sino_range_mm:.2f} mm")

    # 1) Optional override of the number of rotation angles
    cfg_local = dict(cfg)
    if rotation_angles_override is not None:
        cfg_local['rotation_angles'] = int(rotation_angles_override)
        print(f"  rotation_angles override: {rotation_angles_override}")

    # 2) The measured prompt counts Y and the background estimate B must
    # remain SEPARATE for Poisson EM: Y~Poisson(Ax+B). Direct subtraction gives
    # Skellam-like noise, not nonnegative Poisson measurements.
    if not np.isfinite(background_scale) or background_scale < 0:
        raise ValueError("background_scale must be nonnegative and finite")
    methods = parse_methods(methods)
    acquisition = {}
    geometry_kw = ({"geometry_out": acquisition}
                   if detector_response is not None or model_coverage else {})
    if detector_response is not None and (use_psf or set(methods) == {"fbp"}):
        raise ValueError("DOI/SV-PSF requires MLEM/OSEM and its own response model")
    sino_src, _ = coincidence_to_lor(fname, cfg_local, det_angles,
                                     params, rsectors=rsec, **geometry_kw)
    if bgname is not None and acquisition:
        acquisition.update(background=str(bgname), background_scale=float(background_scale))
    if bgname is None:
        sino_bg = np.zeros_like(sino_src)
    else:
        sino_bg, _ = coincidence_to_lor(bgname, cfg_local, det_angles,
                                        params, rsectors=rsec)
    sino_src = np.asarray(sino_src, dtype=np.float64)
    sino_bg = np.asarray(sino_bg, dtype=np.float64)
    if (sino_src.shape != sino_bg.shape or sino_src.ndim != 3 or
            not np.isfinite(sino_src).all() or not np.isfinite(sino_bg).all() or
            np.any(sino_src < 0) or np.any(sino_bg < 0)):
        raise ValueError("measurement/background must be matched finite nonnegative 3-D count histograms")
    background = background_scale * sino_bg
    if not np.isfinite(background).all():
        raise ValueError("scaled background overflows float64")
    n_ang = sino_src.shape[2]
    angles = (np.arange(n_ang) + 0.5) * (180.0 / n_ang)
    dx = float(calibration.get('dx_cor_mm', 0.0))
    dy = float(calibration.get('dy_cor_mm', 0.0))
    phi_off = float(calibration.get('phi_offset_deg', 0.0))
    if not np.isfinite([dx, dy, phi_off]).all():
        raise ValueError("calibration offsets must be finite")
    # The physical angles can span beyond 180 degrees: do NOT reduce modulo
    # 180 unless radial parity is applied. Siddon works with full angles.
    angles = angles + phi_off
    print(f"  [CAL] geometric COR dx={dx:+.3f}, dy={dy:+.3f} mm; "
          f"angle offset {phi_off:+.3f} deg (NO count resampling)")
    print(f"  Counts: prompts={sino_src.sum():.0f}  "
          f"background (scaled)={background.sum():.1f}")
    n_dist_eff = sino_src.shape[1]
    # Shared grid/FBP/coverage rules live in reconstruct.py; only the grid mode is chosen here.
    opts = resolve_options({
        "grid_mode": ("matrix+voxel" if n_img is not None and voxel_mm is not None else
                      "matrix" if n_img is not None else "voxel" if voxel_mm is not None else "sinogram"),
        **{k: v for k, v in (("n_img", n_img), ("voxel_mm", voxel_mm)) if v is not None},
        "rays_auto": rays_per_bin == "auto",
        **({} if rays_per_bin == "auto" else {"rays_per_bin": rays_per_bin}),
        "bp_chunks": backproject_chunks, "cor_mm": cor_mm, "model_coverage": model_coverage,
        "fbp_interp": "conservative" if interpolate_radial else "none",
    })
    entry = sinogram_entry(sino_src, fov_mm, sino_range_mm, name=name, angles_deg=angles,
                           background=background, cor_mm=cor_mm, dx_cor_mm=dx, dy_cor_mm=dy,
                           acquisition=acquisition)
    say = lambda m: print(f"  {m}")      # noqa: E731
    # FBP is a LINEAR transform of a background-subtracted estimate; it does
    # not apply the Poisson likelihood, so negative bins are permitted here.
    fbp_wanted = 'fbp' in methods
    sino_fbp, interp = _fbp_input(
        entry, opts, say, n_out=n_dist_out if interpolate_radial and fbp_wanted else None,
        angular_sigma=angular_sigma if fbp_wanted else 0.0)
    sino_cal = sino_src  # legacy result key; now explicitly unresampled prompts
    sino_pixel = sino_range_mm / n_dist_eff
    distances = np.linspace(-sino_range_mm/2 + sino_pixel/2,
                            sino_range_mm/2 - sino_pixel/2, n_dist_eff)

    # 6) Stage plots
    if plot and save_intermediates:
        from Gimntools.GimnRec.plots import plot_stages_mm
        plot_stages_mm([
            ("Measured prompts (Poisson)", sino_src),
            ("Scaled background", background),
            ("FBP preprocessed difference", sino_fbp),
        ], fov=sino_range_mm, title=name, sl=min(7, sino_cal.shape[0]-1))

    # 8) Reconstruction: the same measured counts are used for OSEM and
    # MLEM; the forward model includes the estimated additive background.
    grid_kw = {**grid_kwargs(opts, fov_mm, sino_range_mm), "dx_cor_mm": dx, "dy_cor_mm": dy}
    psf_k = None
    if use_psf and any(m in methods for m in ("osem", "mlem")):
        from Gimntools.GimnRec.filters import make_psf_kernel
        psf_k = make_psf_kernel(fwhm_mm, sino_pixel)
    em_rec = response = None
    if detector_response is not None:
        from Gimntools.GimnRec.detector_response import DetectorResponse
        em_rec = siddon_reconstructor(sino_src, **grid_kw)
        response = DetectorResponse(em_rec, angles, detector_response, acquisition)
    em_options = {"response": response} if response is not None else {}
    coverage = (_with_coverage(entry, opts, None, response, None, say)
                if any(m in methods for m in ("osem", "mlem")) else None)
    outputs = {}
    geometry = None
    for method in methods:
        if method == "fbp":
            rec = siddon_reconstructor(sino_fbp, **grid_kw)
            out, _ = _fbp(rec, angles, opts, interp, say)
        elif method == "osem":
            rec = em_rec or siddon_reconstructor(sino_src, **grid_kw)
            out = rec.osem(angles, iterations=recon_iters,
                           subsets_n=recon_subsets, psf_kernel=psf_k,
                           background_sino=background, norm_sino=coverage,
                           regularization_every=gauss_every,
                           regularization_sigma=gauss_sigma, **em_options)
        else:
            rec = em_rec or siddon_reconstructor(sino_src, **grid_kw)
            out = rec.mlem(angles, iterations=mlem_iters, psf_kernel=psf_k,
                           background_sino=background, norm_sino=coverage,
                           regularization_every=gauss_every,
                           regularization_sigma=gauss_sigma, **em_options)
        outputs[method] = out
        geometry = rec.geometry()
        print(f"  {method.upper()}: {out.shape}")

    if response is not None:
        geometry["detector_response"] = response.metadata

    if plot and all(m in outputs for m in ("osem", "mlem", "fbp")):
        from Gimntools.GimnRec.plots import plot_comparison_mm
        plot_comparison_mm(outputs['osem'], outputs['mlem'], outputs['fbp'],
                           sl=min(7, outputs['osem'].shape[0]-1),
                           fov=geometry['fov_mm'], title=name)

    # Store JSON as Unicode arrays rather than object dictionaries. The
    # resulting NPZ can be loaded securely with allow_pickle=False.
    from Gimntools.GimnRec.storage import dumps
    out_name = f"{output_prefix}recon_{name}.npz"
    np.savez_compressed(out_name, sino_raw=sino_src,
                        sino_background=background,
                        sino_fbp=sino_fbp, sino_calibrated=sino_cal,
                        distances=distances, angles_deg=angles,
                        calibration_used_json=dumps(calibration),
                        geometry_json=dumps(geometry),
                        background_scale=float(background_scale),
                        **outputs)
    print(f"  Saved: {out_name}")

    return {
        'name': name, **outputs,
        'sino_raw': sino_src, 'sino_background': background,
        'sino_fbp': sino_fbp, 'sino_calibrated': sino_cal,
        'distances': distances, 'angles_deg': angles,
        'fov_mm': geometry['fov_mm'], 'voxel_mm': geometry['voxel_mm'],
        'geometry': geometry,
    }
