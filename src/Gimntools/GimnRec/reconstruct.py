"""Reconstruct one acquisition with FBP, MLEM or OSEM from a set of named options.

``reconstruct`` is the single place that turns a sinogram entry plus options
(image grid, centre of rotation, detector response, crystal-pair coverage, FBP
filter, EM settings) into a volume. The desktop, notebooks and scripts all call
it; ``RECON_DEFAULTS`` lists every option with its default.

>>> entry = sinogram_entry(counts, fov_mm=64, sino_range_mm=64, name="phantom")
>>> rec = reconstruct(entry, {"method": "osem", "iters": 10, "subsets": 6})
>>> rec["volume"].shape, rec["spacing"]
"""

from functools import partial
from types import SimpleNamespace

import numpy as np

from Gimntools.GimnRec.filters import (
    interpolate_distance, make_fbp_filter, make_psf_kernel, resolve_pad_length, smooth_angular,
)
from Gimntools.GimnRec.reconstructor import check_subset_count, siddon_reconstructor

#: Every option ``reconstruct`` reads, with its default. ``doi_material``, ``doi_mu`` and ``doi_face``
#: are absent on purpose: unset, they come from the sinogram's detector setup.
RECON_DEFAULTS = {
    "method": "osem",                     # "fbp", "mlem" or "osem"
    "backend": "CPU",                     # "CPU" or "CUDA"
    "iters": 10, "subsets": 4,            # EM iterations and OSEM subsets
    "gevery": 5, "gsigma": 0.4,           # Gaussian regularizer: every N iterations, sigma in pixels
    "em_relaxation": 1.0, "ratio_cap": 1e6,
    "sensitivity_pct": "auto",            # minimum sensitivity: "auto" or a percentage of the peak
    "legacy": False,                      # EM as in GimnTools <= 2.1 (no coverage, old floor)
    "model_coverage": True,               # bins no crystal pair reaches are unmeasured, not zero counts
    "use_psf": False, "fwhm": 3.0,        # radial Gaussian response (mm FWHM)
    "response_mode": "Conventional",
    "doi_face_order": "auto", "doi_depth_order": "3", "sv_lut": "",
    "grid_mode": "sampled field",         # "sampled field", "sinogram", "matrix", "voxel" or "matrix+voxel"
    "n_img": 128, "voxel_mm": 0.5,
    "rays_auto": True, "rays_per_bin": 1, "bp_chunks": 1,
    "cor_mm": 0.0,
    "zoom": 1,                            # axial upsampling of the output, interpolated
    "fbp_window": "ramp", "fbp_cutoff": 1.0, "fbp_order": 5, "fbp_hard_cut": True,
    "fbp_pad_mode": "pow2", "fbp_pad_factor": 2,
    "fbp_interp": "none", "fbp_interp_factor": 2, "fbp_legacy_scale": False,
}
#: Defaults of ``process_file_v2`` and the CLIs that ``reconstruct`` does not read.
PIPELINE_DEFAULTS = {
    "n_dist_out": 128, "angular_sigma": 0.5,   # FBP radial rebin (bins) and angular smoothing (bins)
    "mlem_iters": 100,                    # MLEM iterations (process_file_v2; the CLI uses CLI_MLEM_ITERS)
}
#: OSEM subsets of ``process_file_v2`` and ``reconstruct_petsys``; ``RECON_DEFAULTS["subsets"]`` is used elsewhere.
PETSYS_OSEM_SUBSETS = 5

RESPONSE_MODES = ("Conventional", "Existing radial Gaussian", "DOI-aware", "Spatially variant PSF",
                  "Automatic SV-PSF", "DOI + residual SV response", "Analytical detector response")
_DOI_MODES = ("DOI-aware", "DOI + residual SV response", "Analytical detector response")
_LUT_MODES = ("Spatially variant PSF", "DOI + residual SV response")
_AUTOMATIC_FLOOR = 0.005    # 0.5 % of the peak sensitivity for the analytical and automatic responses


def sinogram_entry(sino, fov_mm, sino_range_mm, source="API", *, name=None, angles_deg=None,
                   detector_config=None, norm=None, background=None, cor_mm=0.0, dx_cor_mm=0.0,
                   dy_cor_mm=0.0, acquisition=None, rebinned=False):
    """Validated acquisition entry for ``reconstruct``.

    Parameters
    ----------
    sino : array_like, shape ``(slices, radial, angles)``
        Measured counts (finite, nonnegative).
    fov_mm, sino_range_mm : float
        Acquisition field of view and radial span of the bins (mm).
    angles_deg : array_like, optional
        Projection angles; default uniform over 180 degrees.
    norm : array_like, shape ``(radial, angles)``, optional
        Sensitivity per bin; 0 marks unmeasured bins.
    background : array_like, same shape as ``sino``, optional
        Expected additive counts (randoms, scatter), kept separate from the prompts.
    """
    data = np.asarray(sino, dtype=np.float64).copy()
    if data.ndim != 3 or not data.size or not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("measured sinogram must be finite and nonnegative")
    if background is not None:
        background = np.asarray(background, dtype=float).copy()
        if background.shape != data.shape or not np.isfinite(background).all() or (background < 0).any():
            raise ValueError("background has invalid shape or values")
    angles = (np.asarray(angles_deg, float).copy() if angles_deg is not None
              else (np.arange(data.shape[2]) + .5) * (180.0 / data.shape[2]))
    if angles.shape != (data.shape[2],) or not np.isfinite(angles).all():
        raise ValueError("invalid acquisition angles")
    fov_mm, sino_range_mm, cor_mm, dx_cor_mm, dy_cor_mm = map(float, (fov_mm, sino_range_mm, cor_mm,
                                                                      dx_cor_mm, dy_cor_mm))
    if not np.isfinite([fov_mm, sino_range_mm, cor_mm, dx_cor_mm, dy_cor_mm]).all() or min(fov_mm, sino_range_mm) <= 0:
        raise ValueError("Invalid sinogram field of view or COR")
    if norm is not None:
        norm = np.asarray(norm, dtype=float)
        if norm.shape != data.shape[1:] or not np.isfinite(norm).all() or np.any(norm < 0):
            raise ValueError("Invalid sinogram normalization")
    return {
        "name": name or str(source), "sino": data, "fov_mm": fov_mm, "sino_range_mm": sino_range_mm,
        "source": source, "detector_config": detector_config, "angles": angles, "norm": norm,
        "background": background, "cor_mm": cor_mm, "dx_cor_mm": dx_cor_mm, "dy_cor_mm": dy_cor_mm,
        "acquisition": acquisition, "rebinned": rebinned,
    }


def parse_methods(methods):
    """Ordered unique tuple of ``osem``/``mlem``/``fbp`` from a comma-separated string or an iterable."""
    if isinstance(methods, str):
        methods = methods.split(",")
    names = tuple(dict.fromkeys(m.strip().lower() for m in methods if m.strip()))
    if not names or any(m not in ("osem", "mlem", "fbp") for m in names):
        raise ValueError("methods must be a nonempty selection of osem,mlem,fbp")
    return names


def resolve_options(options=None):
    """Merge ``options`` over ``RECON_DEFAULTS``. Values may be plain or objects with ``.get()``."""
    options = dict(options or {})
    unknown = sorted(set(options) - set(RECON_DEFAULTS) - {"doi_material", "doi_mu", "doi_face"})
    if unknown:
        raise ValueError(f"Unknown reconstruction options: {', '.join(unknown)}")
    merged = {**RECON_DEFAULTS, **{k: (v.get() if hasattr(v, "get") else v) for k, v in options.items()}}
    if merged["method"] not in ("fbp", "mlem", "osem"):
        raise ValueError(f"method must be 'fbp', 'mlem' or 'osem', not {merged['method']!r}")
    if merged["response_mode"] not in RESPONSE_MODES:
        raise ValueError(f"response_mode must be one of {RESPONSE_MODES}")
    return merged


def grid_kwargs(opts, fov_mm, sino_range_mm):
    """Image-grid keywords of ``siddon_reconstructor`` for the ``grid_mode`` option.

    'sinogram' reproduces the legacy behaviour (image matrix = number of radial
    bins); the other modes define the grid explicitly.
    """
    rays = "auto" if opts["rays_auto"] else int(opts["rays_per_bin"])
    kw = dict(fov_mm=fov_mm, sino_range_mm=sino_range_mm, rays_per_bin=rays,
              backproject_chunks=int(opts["bp_chunks"]), cor_mm=float(opts["cor_mm"]))
    mode, n_img, voxel = opts["grid_mode"], int(opts["n_img"]), float(opts["voxel_mm"])
    if mode == "sinogram":
        return kw
    if mode not in ("sampled field", "matrix", "voxel", "matrix+voxel"):
        raise ValueError(f"unknown grid mode: {mode!r}")
    if mode != "matrix" and voxel <= 0:
        raise ValueError(f"voxel (mm) must be > 0 in '{mode}' grid mode")
    if mode == "sampled field":
        # Pixels beyond the radial span are seen at only some angles and EM piles activity
        # there, so the default grid covers the span only.
        kw.update(fov_mm=sino_range_mm, voxel_mm=voxel)
    elif mode == "matrix":
        kw["n_img"] = n_img
    elif mode == "voxel":
        kw["voxel_mm"] = voxel
    else:
        kw.update(n_img=n_img, voxel_mm=voxel, fov_mm=None)
    return kw


def axial_spacing(entry, default):
    """Slice thickness (mm) from the entry's detector setup, else ``default``."""
    from Gimntools.GimnRec.volume_io import resolve_slice_thickness

    config = entry.get("detector_config") or {}
    if "sipm_pitch" in config or "slice_thickness_mm" in config:
        return resolve_slice_thickness(config, entry["sino"].shape[0])
    return default


def reconstruct(entry, options=None, *, name="", sweep=None, log=print):
    """Reconstruct ``entry`` (see ``sinogram_entry``) and return the result dict.

    Returns ``{"name", "volume" (z, y, x), "spacing" (x, y, z mm), "source", "method", "geometry",
    "info"}`` plus ``"fbp"`` (filter settings) or ``"psf_lut_bytes"`` (fitted PSF map) when they
    apply. With ``sweep`` (iterations, subsets and region settings of the convergence tool) it
    returns ``(rows, regions)`` instead of a volume.

    ``log`` receives progress and advisory messages; errors raise ``ValueError`` or the
    backend's own exception.
    """
    opts = resolve_options(options)
    label = entry["name"]
    say = lambda message: log(f"[{label}] {message}")      # noqa: E731
    method = opts["method"]
    sino, angles, srange = entry["sino"], entry["angles"], entry["sino_range_mm"]
    norm, background = entry.get("norm"), entry.get("background")
    say(f"reconstructing ({method}{', geom-norm' if norm is not None else ''})… (first time compiles Numba)")

    sino_for_r, interp = fbp_input(entry, opts, say) if method == "fbp" else (sino, ("none", 1))
    grid = grid_kwargs(opts, entry["fov_mm"], srange)
    grid.update(dx_cor_mm=entry.get("dx_cor_mm", 0.0), dy_cor_mm=entry.get("dy_cor_mm", 0.0),
                backend=opts["backend"])
    r = siddon_reconstructor(sino_for_r, **grid)
    say(f"grid: {r.n_img}x{r.n_img} px @ {r.voxel_mm:.4f} mm | radial bin {r.sino_pixel:.4f} mm "
        f"| rays/bin {r.rays_per_bin} | COR {r.cor_mm:+.4f} mm ({r.cor_mm / r.sino_pixel:+.3f} bins)")
    say(f"Reconstruction backend · {r.geometry()['backend'].upper()}")

    mode = opts["response_mode"]
    psf = response = auto_lut = None
    if method != "fbp":
        psf, response, auto_lut, mode = _detector_response(entry, opts, r, say)
        norm = with_coverage(entry, opts, r, response, norm, say)
        _advise_grid(r, srange, say)

    extra = {}
    if method == "fbp":
        volume, extra["fbp"] = fbp(r, angles, opts, interp, say)
        info_tail = _fbp_info(extra["fbp"])
    else:
        floor = _sensitivity_floor(opts, mode, say)
        em = dict(psf_kernel=psf, norm_sino=norm, background_sino=background,
                  regularization_every=int(opts["gevery"]), regularization_sigma=float(opts["gsigma"]),
                  legacy=bool(opts["legacy"]), verbose=False, relaxation=float(opts["em_relaxation"]),
                  ratio_cap=float(opts["ratio_cap"]), response=response, sensitivity_floor=floor)

        def run(iterations, subsets, checkpoint=None, *, update_callback=None):
            if subsets > 1:
                return r.osem(angles, iterations=iterations, subsets_n=subsets, checkpoint=checkpoint,
                              update_callback=update_callback, **em)
            return r.mlem(angles, iterations=iterations, checkpoint=checkpoint,
                          update_callback=update_callback, **em)

        if sweep is not None:
            return _convergence(entry, r, run, response, norm, floor, sweep)
        if method == "osem":
            subsets = int(opts["subsets"])
            acquisition = entry.get("acquisition") or {}
            if acquisition.get("observed_count") and acquisition.get("object_angles_deg"):
                check_subset_count(len(acquisition["object_angles_deg"]), subsets)
            volume = r.osem(angles, iterations=int(opts["iters"]), subsets_n=subsets, **em)
        else:
            volume = r.mlem(angles, iterations=int(opts["iters"]), **em)
        info_tail = ""

    zoom = int(opts["zoom"])
    if zoom > 1:
        from scipy.ndimage import zoom as ndzoom

        volume = ndzoom(volume, (zoom, 1, 1), order=1)
        say(f"Z upsample x{zoom} (interpolation) -> {volume.shape}")
    # dxy comes from the RESOLVED grid, not from fov/n_dist: the two are independent once a
    # volume-driven grid is selected. The axial upsample is folded into dz.
    dxy = r.voxel_mm
    dz = axial_spacing(entry, dxy) / zoom
    result = {"name": (name or "").strip() or f"{label}_{method}", "volume": volume, "spacing": (dxy, dxy, dz),
              "source": label, "method": method, "geometry": r.geometry(), **extra,
              "info": f"{label} · {method} · {volume.shape} · COR {r.cor_mm:+.3f} mm"}
    if response is not None:
        result["geometry"]["detector_response"] = response.metadata
        result["info"] += f" · {mode}"
    if auto_lut is not None:
        result["psf_lut_bytes"] = auto_lut
    result["info"] += info_tail
    log(f"[{result['name']}] reconstruction ready: {volume.shape}, voxel {dxy:.3f}×{dxy:.3f}×{dz:.3f} mm")
    return result


def fbp_input(entry, opts, say, *, n_out=None, angular_sigma=0.0):
    """Background-subtracted, normalised and (optionally) radially resampled projections for FBP.

    ``n_out`` fixes the resampled bin count (default: ``fbp_interp_factor`` times the measured bins);
    ``angular_sigma`` (bins) smooths the angular axis after resampling.
    """
    sino, norm, background = entry["sino"], entry.get("norm"), entry.get("background")
    data = sino - background if background is not None else sino
    if norm is not None:
        from Gimntools.GimnRec.normalization import apply_norm_to_sinogram

        data = apply_norm_to_sinogram(data, norm)
    # Resampling comes after the flood normalisation, which is defined per measured detector
    # bin and would be meaningless on a resampled axis.
    kind, factor = opts["fbp_interp"], max(1, int(opts["fbp_interp_factor"]))
    if n_out is None:
        n_out, active = factor * data.shape[1], factor > 1
    else:
        factor, active = n_out / data.shape[1], True
    if kind != "none" and active:
        srange = entry["sino_range_mm"]
        data = interpolate_distance(data, n_out=n_out, kind=kind, align="centers")
        say(f"radial interpolation '{kind}' x{factor:g}: {sino.shape[1]} -> {n_out} bins over the same "
            f"{srange:.3f} mm (bin {srange / n_out:.4f} mm). This resamples the projections; it is NOT an "
            "interpolating back-projector.")
        if opts["grid_mode"] == "sinogram":
            say(f"NOTE: grid mode is 'sinogram', so the image matrix follows the radial bins and also "
                f"becomes {n_out}x{n_out}. Use grid mode 'matrix'/'voxel' to interpolate the projections "
                "without changing the volume.")
    else:
        kind, factor = "none", 1
    if angular_sigma > 0:
        data = smooth_angular(data, sigma_bins=angular_sigma)
        say(f"FBP angular smoothing sigma={angular_sigma:g} bins")
    return data, (kind, factor)


def fbp(r, angles, opts, interp, say):
    window, cutoff, order = opts["fbp_window"], float(opts["fbp_cutoff"]), int(opts["fbp_order"])
    hard, legacy_scale = bool(opts["fbp_hard_cut"]), bool(opts["fbp_legacy_scale"])
    pad_mode, pad_factor = opts["fbp_pad_mode"], int(opts["fbp_pad_factor"])
    n_pad = resolve_pad_length(r.n_dist, pad_factor, pad_mode)
    nyquist = 1.0 / (2.0 * r.sino_pixel)
    say(f"FBP filter: {window}" + (f" (order {order})" if window == "butterworth" else "")
        + f", cutoff {cutoff:.3g}x Nyquist = {cutoff * nyquist:.3f} mm^-1 ({cutoff * nyquist * 10:.2f} cycles/cm)"
        + ("" if window in ("ramp", "butterworth")
           else f", window {'rescaled onto' if hard else 'shaped to Nyquist, truncated at'} the cutoff")
        + f" | zero-padding '{pad_mode}' x{pad_factor} -> {n_pad} bins (from {r.n_dist})"
        + f" | radial interp '{interp[0]}' x{interp[1]}" + (" | LEGACY scale" if legacy_scale else ""))
    volume = r.fbp(angles, filter_type=make_fbp_filter(window, cutoff=cutoff, order=order, hard_cutoff=hard),
                   pad_factor=pad_factor, pad_mode=pad_mode, legacy_scale=legacy_scale)
    settings = {"window": window, "cutoff_nyquist": cutoff, "cutoff_mm_inv": cutoff / (2.0 * r.sino_pixel),
                "order": order, "hard_cutoff": hard, "pad_mode": pad_mode, "pad_factor": pad_factor,
                "pad_length": n_pad, "interp": interp[0], "interp_factor": interp[1],
                "legacy_scale": legacy_scale}
    return volume, settings


def _fbp_info(fbp):
    text = f" · {fbp['window']} @ {fbp['cutoff_nyquist']:.3g}xNyq"
    return text + (f" · interp {fbp['interp']} x{fbp['interp_factor']}" if fbp["interp"] != "none" else "")


def _detector_response(entry, opts, r, say):
    """``(radial kernel, DetectorResponse, fitted-map bytes, mode label)`` for the EM model."""
    from Gimntools.GimnRec.detector_response import DetectorResponse, ResponseSettings, crystal_response_settings

    mode = opts["response_mode"]
    use_doi, use_lut = mode in _DOI_MODES, mode in _LUT_MODES
    automatic = mode == "Automatic SV-PSF"
    if not (use_doi or use_lut or automatic):
        psf = None
        if mode == "Existing radial Gaussian" or opts["use_psf"]:
            psf = make_psf_kernel(float(opts["fwhm"]), entry["sino_range_mm"] / entry["sino"].shape[1])
        return psf, None, None, mode
    if entry.get("rebinned"):
        raise ValueError("Build the raw sinogram without radial interpolation for DOI/SV-PSF")
    if (use_doi or automatic) and entry.get("norm") is not None:
        raise ValueError("Build the sinogram with geometric normalization disabled for this detector response")
    if opts["legacy"]:
        raise ValueError("Disable Legacy EM for DOI/SV-PSF")
    lut = opts["sv_lut"] if use_lut else None
    if use_lut and not lut:
        raise ValueError("Select an SV-PSF LUT file")
    settings = ResponseSettings(lut_path=lut)
    if use_doi or automatic:
        settings = crystal_response_settings(
            entry.get("detector_config"), material=opts.get("doi_material"), mu=opts.get("doi_mu"),
            face=opts.get("doi_face"), face_order=opts["doi_face_order"], depth_order=opts["doi_depth_order"],
            lut_path=lut, analytical=automatic or mode == "Analytical detector response")
        say(f"{settings.material}, μ={settings.mu_per_mm:.5g} mm⁻¹, face={settings.face_width_mm:.4g} mm")
    say(f"{mode} (exploratory 2D model)")
    acquisition, auto_lut = entry.get("acquisition"), None
    if automatic:
        response, auto_lut, mode = _fitted_response(entry, r, settings, acquisition, mode, say)
    else:
        response = DetectorResponse(r, entry["angles"], settings, acquisition)
    if use_doi:
        say(f"crystal quadrature: face={response.metadata['face_order_used']}, "
            f"depth={response.metadata['depth_order_used']}")
    if use_lut and response.metadata["lut"]["reference_factors_recomputed"]:
        say(f"LUT acceptance recomputed for {r.n_img}×{r.n_img} at {r.voxel_mm:.4g} mm")
    if entry.get("norm") is not None and response.reference_factors is not None:
        raise ValueError("Build the sinogram with geometric normalization disabled for an analytical LUT")
    return None, response, auto_lut, mode


def _fitted_response(entry, r, settings, acquisition, mode, say):
    """Analytical response with a PSF map fitted on this grid (used when the fit is accurate enough)."""
    from Gimntools.GimnRec.analytical_response import (
        DEFAULT_LUT_FIT_TOLERANCE, generate_analytical_lut, pack_analytical_lut,
    )
    from Gimntools.GimnRec.detector_response import DetectorResponse, ResponseSettings

    angles = entry["angles"]
    say("Fitting the PSF map on the current grid…")
    response = DetectorResponse(r, angles, settings, acquisition)
    half_support = min(2, (r.n_img - 1) // 2)
    fit = {"tolerance": DEFAULT_LUT_FIT_TOLERANCE, "used_lut": False}
    auto_lut = None
    try:
        fitted = generate_analytical_lut(
            r, angles, settings, acquisition, sample_count=min(5, r.n_img - 2 * half_support),
            half_support=half_support, analytical_matrix=response.doi, fit_tolerance=fit["tolerance"])
    except ValueError as exc:
        fit["failure"] = str(exc)
        say(f"PSF fit unavailable · {exc} · using analytical response")
    else:
        auto_lut = pack_analytical_lut(fitted)
        maximum = fit["maximum_projection_error"] = float(fitted["relative_error"].max())
        fit["used_lut"] = maximum <= fit["tolerance"]
        if fit["used_lut"]:
            response = DetectorResponse(r, angles, ResponseSettings(), acquisition, lut_bytes=auto_lut)
        say(f"PSF map fitted in {fitted['elapsed_seconds']:.1f} s · maximum projection error {maximum:.1%}"
            f" · using {'fitted PSF' if fit['used_lut'] else 'full analytical response'}")
    response.metadata["automatic_psf"] = fit
    return response, auto_lut, mode if fit["used_lut"] else mode + " (analytical projector)"


def with_coverage(entry, opts, r, response, norm, say):
    """``norm`` with the crystal-pair coverage folded in, so unreached bins are unmeasured."""
    if response is not None or not opts["model_coverage"]:
        return norm
    if entry.get("rebinned"):
        say("crystal-pair coverage skipped: the sinogram was radially rebinned")
        return norm
    from Gimntools.GimnRec.normalization import report_coverage

    coverage = report_coverage(entry.get("acquisition"), entry["sino"].shape[1:], entry["sino_range_mm"], log=say)
    if coverage is None:
        return norm
    return coverage if norm is None else norm * (coverage > 0)


def _advise_grid(r, srange, say):
    if r.fov_mm > srange * 1.01:
        say(f"NOTE: the image FOV ({r.fov_mm:.1f} mm) is larger than the sampled radial span ({srange:.2f} mm). "
            f"Pixels farther than {srange / 2:.2f} mm from the axis are seen at only some angles and EM can "
            "place spurious activity there; grid mode 'sampled field' avoids this.")
    if r.voxel_mm > r.sino_pixel * 1.01:
        say(f"NOTE: the image voxel ({r.voxel_mm:.3f} mm) is coarser than the radial bin ({r.sino_pixel:.3f} mm); "
            "positions snap to the voxel grid and FWHM is limited by it. Use grid mode 'voxel' with a smaller voxel.")


def _sensitivity_floor(opts, mode, say):
    automatic = _AUTOMATIC_FLOOR if mode in ("Automatic SV-PSF", "Analytical detector response") else 0.0
    value = str(opts["sensitivity_pct"]).strip().lower()
    floor = automatic if value == "auto" else float(value) / 100
    if floor:
        say(f"relative sensitivity floor {100 * floor:.3g}%")
    return floor


def _convergence(entry, r, run, response, norm, floor, sweep):
    from Gimntools.GimnRec.convergence import DEFAULT_BACKGROUND_GAP_MM, convergence_series, detect_source_regions

    if max(sweep["subsets"]) > r.n_ang:
        raise ValueError(f"The sweep can use at most {r.n_ang} subsets for this sinogram")
    iterations = sweep["iterations"]
    shape = (r.n_slices, r.n_img, r.n_img)
    spacing = (r.voxel_mm, r.voxel_mm, axial_spacing(entry, r.voxel_mm))
    history, regions = sweep.get("history"), sweep.get("regions")
    if regions is None:
        reference = run(min(4, max(iterations)), 1)
        support = None
        if response is not None:
            _, backproject = response.operators()
            sensitivity = backproject(norm if norm is not None else np.ones(entry["sino"].shape[1:]))
            support = sensitivity > sensitivity.max() * floor
        regions = detect_source_regions(
            reference, spacing, radius_mm=sweep["radius_mm"], source_count=sweep["source_count"],
            background_gap_mm=sweep.get("background_gap_mm", DEFAULT_BACKGROUND_GAP_MM),
            relative_threshold=sweep["threshold"],
            search_radius_mm=sweep.get("search_radius_mm") or entry["sino_range_mm"] / 2, support=support)
        if history is not None:
            history.set_reference(reference, spacing, regions)
    recording = None
    if history is not None and sweep.get("record_steps"):
        recording = partial(history.record, sweep["case"], shape=shape, spacing=spacing)
    rows = convergence_series(run, regions, iterations, sweep["subsets"], cor_mm=r.cor_mm,
                              label=sweep["case"], recording=recording)
    return rows, regions


def snapshot(options):
    """Freeze option values read from live controls (objects with ``.get()``) into ``.get()`` stand-ins."""
    return {key: SimpleNamespace(get=lambda value=var.get(): value) for key, var in options.items()}
