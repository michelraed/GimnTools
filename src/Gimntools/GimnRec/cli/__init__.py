"""Command-line entry points (``reconstruct_petsys``, ``reconstruct_gate``)."""

#: The CLIs have always run 50 MLEM iterations; ``PIPELINE_DEFAULTS["mlem_iters"]`` (100) is the API default.
CLI_MLEM_ITERS = 50


def rays_per_bin_arg(text):
    """argparse type for --rays-per-bin: 'auto' or a positive integer."""
    if text == "auto":
        return text
    if not text.isdigit() or int(text) < 1:
        import argparse
        raise argparse.ArgumentTypeError("must be 'auto' or a positive integer")
    return int(text)


def add_recon_arguments(p):
    """Add the options shared by ``reconstruct_gate`` and ``reconstruct_petsys``.

    Defaults come from ``reconstruct.RECON_DEFAULTS``; a CLI that has always used another
    value overrides it with ``parser.set_defaults``.
    """
    from Gimntools.GimnRec.reconstruct import PIPELINE_DEFAULTS, RECON_DEFAULTS as D

    p.add_argument("--n-dist-out", type=int, default=PIPELINE_DEFAULTS["n_dist_out"])
    p.add_argument("--angular-sigma", type=float, default=PIPELINE_DEFAULTS["angular_sigma"],
                   help="FBP-only angular smoothing sigma; never changes EM counts. 0 disables it.")
    p.add_argument("--n-img", type=int, default=None,
                   help="Reconstruction matrix (n-img x n-img). Defines the "
                        "image grid EXPLICITLY instead of inheriting it from "
                        "the number of radial bins. Combine with --voxel-mm "
                        "to also fix the physical voxel size (the FOV then "
                        "becomes n-img*voxel-mm and overrides 2*Half_FOV).")
    p.add_argument("--voxel-mm", type=float, default=None,
                   help="In-plane voxel size (mm). With --n-img it fixes the "
                        "FOV; alone it is combined with 2*Half_FOV to give "
                        "n-img = round(FOV/voxel).")
    p.add_argument("--rays-per-bin", default="auto" if D["rays_auto"] else D["rays_per_bin"],
                   type=rays_per_bin_arg,
                   help="Sub-rays traced per radial bin ('auto' or an int). "
                        "'auto' keeps the sub-ray spacing <= one voxel, "
                        "which is required when the voxel is smaller than "
                        "the radial bin. 1 = previous behaviour.")
    p.add_argument("--backproject-chunks", type=int, default=D["bp_chunks"],
                   help="Parallel accumulation buffers in the backprojector "
                        "(>1 is faster; changes only float summation order).")
    p.add_argument("--cor-mm", type=float, default=D["cor_mm"],
                   help="Radial position (mm) of the rotation axis in the "
                        "sinogram: a CONSTANT offset of every angular column. "
                        "Applied to the projector geometry, so the counts are "
                        "never resampled and sub-bin values are exact.")
    p.add_argument("--methods", default="osem,mlem,fbp",
                   help="Comma-separated list: osem,mlem,fbp.")
    p.add_argument("--osem-iters", type=int, default=D["iters"])
    p.add_argument("--osem-subsets", type=int, default=D["subsets"])
    p.add_argument("--mlem-iters", type=int, default=CLI_MLEM_ITERS)
    p.add_argument("--gauss-every", type=int, default=D["gevery"])
    p.add_argument("--gauss-sigma", type=float, default=D["gsigma"])
    p.add_argument("--use-psf", action="store_true", default=D["use_psf"],
                   help="Include a 1-D Gaussian radial detector-response "
                        "kernel in the system model of MLEM/OSEM (it enters "
                        "both the forward step and the sensitivity image).")
    p.add_argument("--fwhm-mm", type=float, default=D["fwhm"],
                   help="FWHM (mm) of the --use-psf kernel.")
    p.add_argument("--legacy-em", action="store_true", default=D["legacy"],
                   help="Use the old MLEM/OSEM behaviour (for comparison).")
