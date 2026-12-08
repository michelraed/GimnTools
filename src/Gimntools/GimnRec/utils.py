"""Sinogram building from coincidence data (ROOT files).

Main entry point: :func:`coincidence_to_lor` — build a (slice, distance, angle)
sinogram from a GATE or PETSYS ROOT file.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from operator import index

from scipy.spatial.transform import Rotation as ROT
from Gimntools.GimnRec.gate_input import (
    crystal_ids_from_positions, detector_frame_spread_deg, gate_centers, gate_points, gate_run_step,
    gate_start_deg, gate_tree_name, read_gate_coincidences,
)
from Gimntools.GimnRec.systemSpace import DetectorReference, systemSpace
import numpy as np
import pandas as pd
import os
import warnings


def resolve_axes(detector_config):
    """Derive the system axes from detector_config['rotate_along'].

    In tomography the rotation axis is PARALLEL to the slice axis; the
    projection happens in the plane perpendicular to it. global_to_sinogram
    already follows this convention:
        rotate_along='z' -> project onto (x, y), slice = z (index 2)
        rotate_along='y' -> project onto (x, z), slice = y (index 1)
        rotate_along='x' -> project onto (y, z), slice = x (index 0)

    Returns (rotate_along, slice_axis_index).

    METHODOLOGY NOTE (GimnToolsV2): in the original code the gantry rotation
    axis was hard-coded to 'y' (systemSpace.rotateGantry/rotateBy and the
    systemSpace construction inside coincidence_to_lor), while the PROJECTION
    axis varied per `process_as` branch ('y' for GateGlobalPositions, 'z' for
    GeneralGlobalPosition). That is internally inconsistent whenever
    rotate_along != 'y'. Everything now derives from rotate_along.
    For rotate_along='y' the result is IDENTICAL to the old code; it only
    changes when a different axis is configured.
    """
    ra = str(detector_config.get("rotate_along", "y")).lower()
    if ra not in ("x", "y", "z"):
        raise ValueError(f"invalid rotate_along: {ra!r} (expected 'x', 'y' or 'z')")
    slice_axis_index = {"x": 0, "y": 1, "z": 2}[ra]
    return ra, slice_axis_index



_LOR_CHUNK_SIZE = 32_768


def lor_coordinates(p1, p2):
    du, dv = (p2 - p1).T
    midpoint = 0.5 * (p1 + p2)
    phi = np.arctan2(du, -dv) % np.pi
    distance = midpoint[:, 0] * np.cos(phi) + midpoint[:, 1] * np.sin(phi)
    angle = np.rad2deg(phi)
    degenerate = (du == 0) & (dv == 0)
    distance[degenerate] = angle[degenerate] = np.nan
    return distance, angle


def _lor_bins(distance, angle, axial, shape, radial_half):
    nz, nr, na = shape
    radial = np.floor(((distance + radial_half) / (2.0 * radial_half)) * nr)
    angular = np.floor((angle / 180.0) * na)
    valid = ((axial >= 0) & (axial < nz) & (radial >= 0) & (radial < nr)
             & (angular >= 0) & (angular < na))
    return ((axial[valid].astype(np.intp) * nr + radial[valid].astype(np.intp)) * na
            + angular[valid].astype(np.intp))


def petsys_points(data, block, space, rsectors, local_rotation, origin, energy_range):
    """Transform energy-selected GimnROOT hits into the shared object frame."""
    chips = [data[f"chipID_{hit}"][block] for hit in (1, 2)]
    energies = [data[f"energyCorrected_{hit}"][block] for hit in (1, 2)]
    e_min, e_max = energy_range
    reject = ((energies[0] < e_min) | (energies[0] > e_max)
              | (energies[1] < e_min) | (energies[1] > e_max))
    mapped_chips = list(rsectors)
    accepted = ~reject & np.isin(chips[0], mapped_chips) & np.isin(chips[1], mapped_chips)

    gantry_angle = data["angleGantry_1"][block][accepted]
    points = []
    if gantry_angle.size:
        gantry = ROT.from_euler(space.rotate_along, -gantry_angle[:, None], degrees=True)
        for hit, ids in enumerate(chips, 1):
            ids = ids[accepted]
            coords = np.column_stack((data[f"SiPMPosX_{hit}"][block][accepted],
                                      data[f"SiPMPosY_{hit}"][block][accepted],
                                      np.zeros(ids.size)))
            coords = local_rotation.apply(coords)[:, ::-1] + origin
            for chip in np.unique(ids):
                group = ids == chip
                coords[group] = space.detectors[rsectors[chip]].apply(coords[group])
            points.append(gantry.apply(coords))
    return points, accepted


def _petsys_chunk(start, *, data, space, rsectors, local_rotation, origin,
                  plane, energy_range, radial_half):
    block = slice(start, start + _LOR_CHUNK_SIZE)
    points, accepted = petsys_points(data, block, space, rsectors, local_rotation, origin, energy_range)
    if not points:
        return np.empty(0), np.empty(0), np.empty(0, dtype=int), np.empty(0, dtype=int)
    distance, angle = lor_coordinates(*(coords[:, plane] for coords in points))
    axial = data["slice_1"][block][accepted]
    if not np.issubdtype(axial.dtype, np.integer):
        # Preserve truncation toward zero and the scalar reader's error on non-finite slices.
        if np.all(np.isfinite(axial) & (axial >= -2.0**63) & (axial < 2.0**63)):
            axial = axial.astype(np.int64)
        else:
            axial = np.asarray([int(value) for value in axial])

    bins = _lor_bins(distance, angle, axial, space.sinogram.shape, radial_half)
    return distance, angle, axial, bins


def _collect_lor_chunks(processor, sino, total, workers, return_events):
    workers = index(workers)
    if workers < 1:
        raise ValueError("workers must be a positive integer")
    starts = range(0, total, _LOR_CHUNK_SIZE)
    columns = {"distance": [], "angle": [], "slice": []}

    def collect(results):
        for distance, angle, axial, bins in results:
            # Workers compute geometry. One ordered reduction owns the histogram.
            np.add.at(sino.ravel(), bins, 1)
            if return_events and distance.size:
                for key, values in zip(columns, (distance, angle, axial)):
                    columns[key].append(values)

    workers = min(workers, len(starts))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # Bound outstanding chunks so large files do not queue every future at once.
            for first in range(0, len(starts), workers * 2):
                collect(executor.map(processor, starts[first:first + workers * 2]))
    else:
        collect(map(processor, starts))
    if not return_events:
        return sino, None
    events = pd.DataFrame({key: np.concatenate(parts) if parts else []
                           for key, parts in columns.items()})
    return sino, events


def _petsys_sinogram(data, space, config, rsectors, workers, return_events):
    total = len(data["SiPMPosX_1"])
    if workers is None:
        workers = min(2, os.cpu_count() or 1) if total >= 1_000_000 else 1
    processor = partial(
        _petsys_chunk, data=data, space=space,
        rsectors={chip: name for chip, name in rsectors.items() if name is not None},
        local_rotation=ROT.from_euler("z", config["det_z_rotation"], degrees=True),
        origin=DetectorReference(np.zeros(3), config["crystal_size"],
                                 config["pla_thickness"], config["radius"]),
        plane=space._PLANE_AXES[space.rotate_along],
        energy_range=(config["e_min"], config["e_max"]),
        radial_half=float(config.get("sino_range_mm", config["crystal_size"][1])) / 2,
    )
    return _collect_lor_chunks(processor, space.sinogram, total, workers, return_events)


































def _gate_chunk(start, *, data, space, centers, step_deg, slice_axis, radial_half, axial_width, start_deg=0.0):
    block = slice(start, start + _LOR_CHUNK_SIZE)
    points, axial = gate_points(data, block, space, centers, step_deg, start_deg=start_deg)
    if axial is None:
        # Direct/cross-plane axial bins use the mean of the two positions.
        nz = space.sinogram.shape[0]
        summed = points[0][:, slice_axis] + points[1][:, slice_axis]
        bins = np.floor((summed + axial_width) / (2 * axial_width / nz))
        valid = (bins >= 0) & (bins < nz)
        axial = np.where(valid, bins, -1).astype(np.intp)
    plane = space._PLANE_AXES[space.rotate_along]
    distance, angle = lor_coordinates(*(coords[:, plane] for coords in points))
    return distance, angle, axial, _lor_bins(distance, angle, axial, space.sinogram.shape, radial_half)


def _gate_sinogram(data, space, cfg, rsectors, step_deg, slice_axis, workers, return_events):
    total = len(data["runID"])
    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    centers = gate_centers(space, cfg, rsectors) if cfg["process_as"] == "CrystalID" else None
    processor = partial(_gate_chunk, data=data, space=space, centers=centers,
                        step_deg=step_deg, slice_axis=slice_axis, start_deg=gate_start_deg(cfg),
                        radial_half=float(cfg.get("sino_range_mm", cfg["crystal_size"][1])) / 2,
                        axial_width=float(cfg["crystal_size"][1]))
    return _collect_lor_chunks(processor, space.sinogram, total, workers, return_events)






def coincidence_to_lor(file_name, detector_config, detectors_angles, parameters,
                       matrix=None, rsectors=None,
                       first_rotation=None, verbose=False, *, geometry_out=None, workers=None,
                       infer_rotation_angles=False, return_events=False):
    """Build the (slice, distance, angle) sinogram from a ROOT file.

    Parameters
    ----------
    workers : int or None
        Number of geometry workers. None selects up to four for GATE and
        up to two for PETSYS acquisitions with at least one million events.
        One worker processes vectorized batches on the caller thread.
    geometry_out : dict or None
        Receives the geometry, observed PETSYS poses and GATE run IDs.
    return_events : bool
        Also return a per-event DataFrame (distance, angle, slice). Off by
        default: it costs 24 bytes per event and no pipeline uses it, so the
        second return value is then None.
    infer_rotation_angles : bool
        Size a PETSYS sinogram from the number of distinct recorded poses.
        GATE uses the configured rotation plan to transform each run ID.
    first_rotation : str or None
        Axis used to place the detectors initially. If None, uses the same
        axis as rotate_along (the geometrically consistent choice: detector
        ring perpendicular to the rotation axis). It can be overridden when
        the physical setup places the detectors on one axis and rotates the
        gantry about another.
    """
    from Gimntools.GimnRec.data_loaders import require_valid_detector_config
    matrix = [128, 128, 128] if matrix is None else matrix
    rsectors = {0: "detector-1", 1: "detector-2"} if rsectors is None else rsectors
    data_from = str(detector_config.get("data_from", "")).strip().upper()
    require_valid_detector_config(detector_config, data_from)
    if data_from not in ("GATE", "PETSYS"):
        raise ValueError(f"detector_config['data_from'] must be 'GATE' or 'PETSYS', not {data_from!r}")
    detector_config = dict(detector_config, data_from=data_from,
                           crystal_size=np.asarray(detector_config["crystal_size"], dtype=float))
    import uproot as up   # ROOT dependency only when reading actual ROOT files
    rotate_along, slice_axis = resolve_axes(detector_config)
    first_rot = (rotate_along if first_rotation is None
                 else str(first_rotation).lower())
    if first_rot not in ("x", "y", "z"):
        raise ValueError("first_rotation must be 'x', 'y' or 'z'")
    if verbose:
        print(f"[coincidence_to_lor] rotate_along={rotate_along!r}, "
              f"first_rotation={first_rot!r}, slice_axis_index={slice_axis}")

    if data_from == "GATE":
        PETSYS = systemSpace(detectors_angles, rotate_along, detector_config, first_rot)
        with up.open(file_name) as root:
            tree = root[gate_tree_name(root, detector_config)]
            c = read_gate_coincidences(tree, parameters, detector_config)
        runs = np.unique(c["runID"]) if len(c.get("runID", ())) else ()
        if detector_config["process_as"] == "GeneralGlobalPosition" and len(runs) > 1:
            step = 360.0 / float(detector_config["rotation_angles"]) / float(detector_config["detNum"])
            spread = detector_frame_spread_deg(c, PETSYS)
            if spread < 0.5 * step * (len(runs) - 1):
                warnings.warn(
                    f"process_as='GeneralGlobalPosition' expects positions that turn with the object, but the "
                    f"hits keep the same direction in all {len(runs)} runs (spread {spread:.1f} deg, expected about "
                    f"{step * (len(runs) - 1):.0f} deg): they look like detector-frame positions, which this mode "
                    "does not rotate. Use 'GateGlobalPositions' or 'CrystalID'", UserWarning, stacklevel=2)
        if detector_config["process_as"] == "CrystalID" and "crystalID1" not in c:
            c.update(crystal_ids_from_positions(c, PETSYS, detector_config, rsectors))
        if detector_config["process_as"] in ("GateGlobalPositions","PaulGlobalPosition","GeneralGlobalPosition"):
            PETSYS.set_matrix(matrix)
        astep = gate_run_step(detector_config)
        if geometry_out is not None:
            from Gimntools.GimnRec.detector_response import acquisition_geometry
            runs = np.unique(c["runID"])
            geometry_out.update(acquisition_geometry(
                file_name, detector_config, detectors_angles, rsectors,
                first_rot, -(gate_start_deg(detector_config) + astep * runs.astype(float)),
            ))
            geometry_out["gate_run_ids"] = runs.astype(int).tolist()
            geometry_out["count_kind"] = "runs"
            geometry_out["observed_count"] = len(runs)
        return _gate_sinogram(c, PETSYS, detector_config, rsectors, astep, slice_axis, workers,
                              return_events)

    else:
        with up.open(file_name) as root:
            tree = root["tomographicCoincidences"]
            branches = parameters
            if geometry_out is not None:
                from Gimntools.GimnRec.detector_response import PETSYS_ID_BRANCHES
                available = set(tree.keys())
                branches = list(dict.fromkeys([*parameters, *(
                    name for name in PETSYS_ID_BRANCHES if name in available
                )]))
            co = tree.arrays(branches, library="np")
        poses = None
        if infer_rotation_angles or geometry_out is not None:
            poses = np.unique(co["angleGantry_1"].astype(float))
        if infer_rotation_angles:
            if not poses.size or not np.isfinite(poses).all():
                raise ValueError("PETSYS rotation detection requires finite positions in angleGantry_1")
            detector_config["rotation_angles"] = len(poses)
        PETSYS = systemSpace(detectors_angles, rotate_along, detector_config, first_rot)
        if geometry_out is not None:
            from Gimntools.GimnRec.detector_response import (
                acquisition_geometry, check_petsys_lattice,
            )
            geometry_out.update(acquisition_geometry(
                file_name, detector_config, detectors_angles, rsectors,
                first_rot, -poses,
            ))
            geometry_out["count_kind"] = "positions"
            geometry_out["observed_count"] = int(np.count_nonzero(np.isfinite(poses)))
            geometry_out.update(check_petsys_lattice(co, detector_config, rsectors))
        ev_n = co['SiPMPosX_1'].shape[0]
        print(f"PETSYS: {ev_n} events — {os.path.basename(file_name)}")
        sino, df = _petsys_sinogram(co, PETSYS, detector_config, rsectors, workers, return_events)
        print(f"  Sino: {sino.shape}, max={sino.max():.0f}, binned LORs={sino.sum():.0f}")
        return sino, df

