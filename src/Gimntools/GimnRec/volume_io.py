"""Reconstructed volumes: axial slice spacing and MHD/NRRD export.

  - :func:`resolve_slice_thickness` — axial spacing between reconstructed slices.
  - :func:`save_reconstructions` — save volumes as MHD/NRRD
    (Portuguese alias kept: :func:`salvar_reconstrucoes`).
"""

import json
import os
import warnings

import numpy as np


def resolve_slice_thickness(detector_config, n_slices):
    """Axial spacing (mm) between reconstructed slices.

    The slice index of a coincidence is the SUM of the two axial coordinates
    (the summed crystal rows for segmented crystals,
    ``Sinogramer.get_slice_mono`` for monolithic ones). As in any
    direct/cross-plane PET rebinning, the mid-plane of the LOR is HALF that
    sum, so consecutive slices are separated by half a detector element, not
    a full one.

    Resolution order:

    1. ``detector_config['slice_thickness_mm']`` if present -- always wins,
       and is the recommended way to pin the value down.
    2. Segmented crystals reached through ``process_as='CrystalID'``:
       ``sipm_pitch[1] / 2``, since the index is the sum of two crystal ROW
       indices spaced by the pitch.
    3. Monolithic rebinning (the ``*GlobalPosition*`` branches): the axial
       field of view in mid-plane coordinates is ``crystal_size[1]`` spread
       over ``n_slices`` bins, hence ``crystal_size[1] / n_slices``.

    Otherwise (in particular PETSYS data, where the slice index comes
    pre-computed in the ``slice_1`` branch and its convention is a property of
    the acquisition software, not of this package) the function falls back to
    ``sipm_pitch[1] / 2`` and warns. Set ``slice_thickness_mm`` explicitly to
    silence the warning.

    .. note:: **Corrected in 0.4.0.** The exporter previously wrote
       ``sipm_pitch[1]`` as the axial spacing, i.e. a FULL detector pitch.
       For the shipped 8x8 / 3.36 mm geometry that is 3.36 mm where the
       segmented rebinning gives 1.68 mm -- a factor of 2 in the axial
       direction of every exported MHD/NRRD header. Volumes exported before
       0.4.0 are axially stretched by that factor; any axial distance
       measured on them must be halved (or the header corrected).

    Parameters
    ----------
    detector_config : dict
    n_slices : int
        Number of slices in the volume actually being exported.

    Returns
    -------
    float
        Axial spacing in mm.
    """
    explicit = detector_config.get("slice_thickness_mm")
    if explicit is not None:
        return float(explicit)

    pitch_axial = float(np.asarray(detector_config["sipm_pitch"],
                                   dtype=float)[1])
    process_as = str(detector_config.get("process_as", "")).strip()
    data_from = str(detector_config.get("data_from", "")).upper()

    if data_from == "GATE" and process_as == "CrystalID":
        return pitch_axial / 2.0
    if data_from == "GATE" and process_as.endswith("GlobalPosition") \
            or process_as == "GateGlobalPositions":
        axial_fov = float(np.asarray(detector_config["crystal_size"],
                                     dtype=float)[1])
        return axial_fov / max(int(n_slices), 1)

    warnings.warn(
        "[export] the axial slice spacing could not be derived from "
        f"detector_config (data_from={data_from!r}, process_as={process_as!r}); "
        f"falling back to sipm_pitch[1]/2 = {pitch_axial / 2.0:.4f} mm. Set "
        "detector_config['slice_thickness_mm'] to the value your acquisition "
        "actually uses -- the exported header is only as trustworthy as this "
        "number.", stacklevel=3)
    return pitch_axial / 2.0


def _build_sitk_image(img_array, detector_config, n_dist_out=None,
                      fov_mm=None, voxel_mm=None, slice_thickness_mm=None):
    """Convert a ``(Z, Y, X)`` volume into a centred SimpleITK image.

    Shared by the MHD and NRRD exporters.

    The in-plane spacing is derived from the ACTUAL in-plane size of the
    volume (``fov_mm / img_array.shape[-1]``), not from ``n_dist_out``: the
    two are independent since the image grid became an explicit
    reconstruction parameter. ``n_dist_out`` is kept for call compatibility
    and only used to warn about a mismatch. ``voxel_mm`` overrides the
    in-plane spacing; ``slice_thickness_mm`` overrides the axial one
    (otherwise :func:`resolve_slice_thickness` decides).
    """
    img_array = np.asarray(img_array).astype(np.float32)
    n_xy = int(img_array.shape[-1])
    if fov_mm is None:
        fov_mm = detector_config["Half_FOV"] * 2.0
    fov_mm = float(fov_mm)

    if voxel_mm is not None:
        spacing_xy = float(voxel_mm)
        fov_mm = spacing_xy * n_xy
    else:
        spacing_xy = fov_mm / n_xy

    if n_dist_out is not None and int(n_dist_out) != n_xy:
        print(f"[NOTE] volume is {n_xy} px in-plane but n_dist_out="
              f"{int(n_dist_out)}; spacing derived from the volume "
              f"({spacing_xy:.4f} mm/px).")

    if slice_thickness_mm is not None:
        spacing_z = float(slice_thickness_mm)
    else:
        spacing_z = resolve_slice_thickness(detector_config,
                                            img_array.shape[0])

    import SimpleITK as sitk  # optional until volume export
    sitk_img = sitk.GetImageFromArray(img_array)  # SimpleITK reads [Z, Y, X]
    sitk_img.SetSpacing([spacing_xy, spacing_xy, spacing_z])  # order [X, Y, Z]
    origin_xy = -(fov_mm / 2.0) + (spacing_xy / 2.0)
    origin_z = -((img_array.shape[0] * spacing_z) / 2.0) + (spacing_z / 2.0)
    sitk_img.SetOrigin([origin_xy, origin_xy, origin_z])
    return sitk_img, (spacing_xy, spacing_xy, spacing_z)


def save_reconstructions(res_dict, detector_config, n_dist_out=None, output_dir=None,
                         fmt="mhd", keys=('osem', 'mlem', 'fbp'),
                         fov_mm=None, voxel_mm=None, slice_thickness_mm=None,
                         chaves_recon=None):
    """Save the reconstructions in the dict as MHD or NRRD via SimpleITK.

    fmt: 'mhd' (MetaImage, .mhd+.raw) or 'nrrd'. Both use SimpleITK, which
         is already a project dependency; NRRD adds no new dependency.

    fov_mm / voxel_mm: optional overrides for the in-plane geometry. Pass
         ``voxel_mm=rec.voxel_mm`` (from the reconstructor) when the image
         grid was chosen independently of the sinogram, so the exported
         header carries the true voxel size.

    slice_thickness_mm: optional override for the axial spacing. When None,
         :func:`resolve_slice_thickness` derives it from detector_config.

    chaves_recon: deprecated Portuguese alias of ``keys``.

    The Portuguese alias :func:`salvar_reconstrucoes` points to this same
    function and is kept for backward compatibility.
    """
    if chaves_recon is not None:
        keys = chaves_recon
    if output_dir is None:
        raise ValueError("output_dir is required")
    fmt = fmt.lower().lstrip('.')
    if fmt not in ("mhd", "nrrd"):
        raise ValueError(f"Unsupported format: {fmt!r} (use 'mhd' or 'nrrd')")
    os.makedirs(output_dir, exist_ok=True)
    base_name = res_dict.get('name', 'unnamed_reconstruction')

    saved = []
    for key in keys:
        img_array = res_dict.get(key)
        if img_array is None:
            continue
        sitk_img, sp = _build_sitk_image(
            img_array, detector_config, n_dist_out, fov_mm=fov_mm,
            voxel_mm=voxel_mm, slice_thickness_mm=slice_thickness_mm)
        response = (res_dict.get("geometry") or {}).get("detector_response")
        if key in ("mlem", "osem") and response is not None:
                sitk_img.SetMetaData("GimnToolsDetectorResponse", json.dumps(response))
        out_filename = os.path.join(output_dir, f"{base_name}_{key}.{fmt}")
        import SimpleITK as sitk
        sitk.WriteImage(sitk_img, out_filename)
        saved.append(out_filename)
        print(f"[{fmt.upper()} saved] {out_filename} | "
              f"Spacing: {sp[0]:.3f}x{sp[1]:.3f}x{sp[2]:.3f} mm")
    return saved


# Portuguese aliases kept for backward compatibility with existing scripts.
salvar_reconstrucoes = save_reconstructions
