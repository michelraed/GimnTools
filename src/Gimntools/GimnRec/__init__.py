"""GimnRec — sinogram building and tomographic reconstruction (PET).

Public API (re-exported here for convenience)
---------------------------------------------
Sinogram building
    :func:`~Gimntools.GimnRec.utils.coincidence_to_lor`
Reconstruction
    :class:`~Gimntools.GimnRec.reconstructor.siddon_reconstructor`
    (FBP / MLEM / OSEM), :func:`~Gimntools.GimnRec.reconstructor.build_subsets`,
    :func:`~Gimntools.GimnRec.reconstructor.check_subset_count`
Pre-processing
    :func:`~Gimntools.GimnRec.filters.interpolate_distance`,
    :func:`~Gimntools.GimnRec.filters.smooth_angular`,
    :func:`~Gimntools.GimnRec.filters.make_psf_kernel`,
    :func:`~Gimntools.GimnRec.filters.ramLak`,
    :func:`~Gimntools.GimnRec.filters.cosine_filter`
Saving volumes
    :func:`~Gimntools.GimnRec.volume_io.save_reconstructions`
    (Portuguese alias kept: ``salvar_reconstrucoes``)
High-level pipeline
    :func:`~Gimntools.GimnRec.reconstruction_v2.process_file_v2`
Simulation and analysis
    ``siddon_reconstructor.project/backproject`` (forward model and adjoint),
    ``make_phantom``, ``simulate_listmode``/``load_listmode``/``reconstruct_listmode``,
    ``measure_point_source``/``measure_dual_source``, ``detect_source_regions``/
    ``convergence_series``, ``crystal_pair_coverage``, ``estimate_sinogram_cor``
I/O
    ``save_sinogram``/``load_sinogram`` (portable NPZ), ``save_reconstructions``
    (MHD/NRRD), ``export_dicom_series``

A runnable tour with synthetic data: ``examples/api_tour.ipynb``.

Import example
--------------
>>> from Gimntools.GimnRec import siddon_reconstructor, coincidence_to_lor

Heavy optional dependencies (uproot, SimpleITK, matplotlib) are only
imported when the corresponding submodule is first used; this ``__init__``
therefore imports lazily and never fails at package-import time just
because an optional dependency is missing.
"""

__version__ = "2.2.0"

__all__ = [
    "siddon_reconstructor",
    "build_subsets",
    "check_subset_count",
    "coincidence_to_lor",
    "save_reconstructions",
    "salvar_reconstrucoes",
    "interpolate_distance",
    "smooth_angular",
    "make_psf_kernel",
    "ramLak",
    "cosine_filter",
    "hann_filter",
    "hamming_filter",
    "shepp_logan_filter",
    "process_file_v2",
    "geometric_norm_sinogram",
    "apply_norm_to_sinogram",
    # grid, projectors and filters
    "resolve_image_grid",
    "siddon_forward_2d",
    "siddon_backward_2d",
    "make_fbp_filter",
    "butterworth_filter",
    "convolve_sino_1d",
    # normalization and corrections
    "crystal_pair_coverage",
    "estimate_sinogram_cor",
    # phantoms, simulation and list mode
    "make_phantom",
    "simulate_listmode",
    "load_listmode",
    "reconstruct_listmode",
    # metrics and convergence
    "measure_point_source",
    "measure_dual_source",
    "fwhm_by_bins",
    "detect_source_regions",
    "convergence_series",
    # input / output
    "save_sinogram",
    "load_sinogram",
    "export_dicom_series",
]

_LAZY = {
    "siddon_reconstructor": ("Gimntools.GimnRec.reconstructor", "siddon_reconstructor"),
    "build_subsets": ("Gimntools.GimnRec.reconstructor", "build_subsets"),
    "check_subset_count": ("Gimntools.GimnRec.reconstructor", "check_subset_count"),
    "coincidence_to_lor": ("Gimntools.GimnRec.utils", "coincidence_to_lor"),
    "save_reconstructions": ("Gimntools.GimnRec.volume_io", "save_reconstructions"),
    "salvar_reconstrucoes": ("Gimntools.GimnRec.volume_io", "save_reconstructions"),
    "interpolate_distance": ("Gimntools.GimnRec.filters", "interpolate_distance"),
    "smooth_angular": ("Gimntools.GimnRec.filters", "smooth_angular"),
    "make_psf_kernel": ("Gimntools.GimnRec.filters", "make_psf_kernel"),
    "ramLak": ("Gimntools.GimnRec.filters", "ramLak"),
    "cosine_filter": ("Gimntools.GimnRec.filters", "cosine_filter"),
    "hann_filter": ("Gimntools.GimnRec.filters", "hann_filter"),
    "hamming_filter": ("Gimntools.GimnRec.filters", "hamming_filter"),
    "shepp_logan_filter": ("Gimntools.GimnRec.filters", "shepp_logan_filter"),
    "process_file_v2": ("Gimntools.GimnRec.reconstruction_v2", "process_file_v2"),
    "geometric_norm_sinogram": ("Gimntools.GimnRec.normalization", "geometric_norm_sinogram"),
    "apply_norm_to_sinogram": ("Gimntools.GimnRec.normalization", "apply_norm_to_sinogram"),
    "resolve_image_grid": ("Gimntools.GimnRec.reconstructor", "resolve_image_grid"),
    "siddon_forward_2d": ("Gimntools.GimnRec.projectors", "siddon_forward_2d"),
    "siddon_backward_2d": ("Gimntools.GimnRec.projectors", "siddon_backward_2d"),
    "make_fbp_filter": ("Gimntools.GimnRec.filters", "make_fbp_filter"),
    "butterworth_filter": ("Gimntools.GimnRec.filters", "butterworth_filter"),
    "convolve_sino_1d": ("Gimntools.GimnRec.filters", "convolve_sino_1d"),
    "crystal_pair_coverage": ("Gimntools.GimnRec.normalization", "crystal_pair_coverage"),
    "estimate_sinogram_cor": ("Gimntools.GimnRec.corrections", "estimate_sinogram_cor"),
    "make_phantom": ("Gimntools.GimnRec.phantoms", "make_phantom"),
    "simulate_listmode": ("Gimntools.GimnRec.pseudo_simulator", "simulate_listmode"),
    "load_listmode": ("Gimntools.GimnRec.listmode", "load_listmode"),
    "reconstruct_listmode": ("Gimntools.GimnRec.listmode", "reconstruct_listmode"),
    "measure_point_source": ("Gimntools.GimnRec.quality_metrics", "measure_point_source"),
    "measure_dual_source": ("Gimntools.GimnRec.quality_metrics", "measure_dual_source"),
    "fwhm_by_bins": ("Gimntools.GimnRec.quality_metrics", "fwhm_by_bins"),
    "detect_source_regions": ("Gimntools.GimnRec.convergence", "detect_source_regions"),
    "convergence_series": ("Gimntools.GimnRec.convergence", "convergence_series"),
    "save_sinogram": ("Gimntools.GimnRec.sinogram_io", "save_sinogram"),
    "load_sinogram": ("Gimntools.GimnRec.sinogram_io", "load_sinogram"),
    "export_dicom_series": ("Gimntools.GimnRec.dicom_export", "export_dicom_series"),
}


def __getattr__(name):
    """PEP 562 lazy attribute access for the public API."""
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    import importlib

    module = importlib.import_module(module_name)
    value = getattr(module, attr)
    globals()[name] = value  # cache for subsequent lookups
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
