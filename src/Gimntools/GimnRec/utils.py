"""Sinogram building from coincidence data (ROOT files) and volume export.

Main entry points:
  - :func:`coincidence_to_lor` — build a (slice, distance, angle) sinogram
    from a GATE or PETSYS ROOT file.
  - :func:`save_reconstructions` — save reconstructed volumes as MHD/NRRD
    (Portuguese alias kept: :func:`salvar_reconstrucoes`).
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from operator import index

from scipy.spatial.transform import Rotation as ROT
from Gimntools.GimnRec.systemSpace import DetectorReference, systemSpace
import numpy as np
import pandas as pd
import os
import re
import warnings


def _resolve_axes(detector_config):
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


def _lor_coordinates(p1, p2):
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


def _petsys_points(data, block, space, rsectors, local_rotation, origin, energy_range):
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
    points, accepted = _petsys_points(data, block, space, rsectors, local_rotation, origin, energy_range)
    if not points:
        return np.empty(0), np.empty(0), np.empty(0, dtype=int), np.empty(0, dtype=int)
    distance, angle = _lor_coordinates(*(coords[:, plane] for coords in points))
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


# Data the GATE readers need, under their GATE 9.x names, with a label for the desktop.
GATE_ROLES = {
    **{f"globalPos{axis}{hit}": f"Hit {hit} {axis.lower()} (mm)" for hit in (1, 2) for axis in "XYZ"},
    "runID": "Gantry position (run ID)",
    "edep1": "Hit 1 energy (list mode)",
    "edep2": "Hit 2 energy (list mode)",
    "crystalID1": "Hit 1 crystal index (CrystalID mode)",
    "crystalID2": "Hit 2 crystal index (CrystalID mode)",
    "rsectorID1": "Hit 1 head / rsector ID (CrystalID mode)",
    "rsectorID2": "Hit 2 head / rsector ID (CrystalID mode)",
}
CRYSTAL_ROLES = ("crystalID1", "crystalID2", "rsectorID1", "rsectorID2")
# Leaf-name patterns per role, highest priority first, as (GATE version, regex).
# GATE 9.x: Coincidences variables of the GATE 9 manual ("Data output", 4.8.4):
#   runID, globalPosX1..Z2, energy1/2, crystalID1/2, rsectorID1/2.
# GATE 10: opengate's coincidence sorter appends "1"/"2" to each single attribute
#   (opengate/actors/coincidences.py): PostPosition_X1, TotalEnergyDeposit1, RunID1;
#   GATE 10 files have also been seen with PostPosition1_X (number before the axis).
# "any" patterns accept close variants from user scripts (case, "_1", pos_x1...).
def _role_patterns():
    patterns = {}
    for h in (1, 2):
        for a in "XYZ":
            patterns[f"globalPos{a}{h}"] = [
                ("9", rf"globalPos{a}{h}"), ("10", rf"PostPosition_{a}{h}"),
                # GATE 10 trees seen in practice also put the hit number before the axis
                ("10", rf"PostPosition{h}_{a}"),
                ("any", rf"(global_?)?(post_?)?pos(ition)?_?{a}_?{h}"),
                ("any", rf"(global_?)?(post_?)?pos(ition)?_?{h}_?{a}"), ("any", rf"{a}_?{h}"),
            ]
        patterns[f"edep{h}"] = [("9", rf"energy{h}"), ("10", rf"TotalEnergyDeposit{h}"),
                                ("any", rf"(total_?)?(energy|edep|e)(_?deposit)?_?{h}")]
        patterns[f"crystalID{h}"] = [("9", rf"crystalID{h}"), ("any", rf"crystal_?id_?{h}")]
        patterns[f"rsectorID{h}"] = [("9", rf"rsectorID{h}"), ("any", rf"r?sector_?id_?{h}")]
    patterns["runID"] = [("9", r"runID"), ("10", r"RunID1"), ("any", r"run_?id_?1?")]
    return patterns


GATE_ROLE_PATTERNS = _role_patterns()


def guess_gate_branches(tree_keys, version="auto"):
    """Recognise the leaf for each GATE_ROLES entry with GATE_ROLE_PATTERNS.

    ``version`` "9" or "10" restricts the search to that version's exact
    names; "auto" tries GATE 9.x, then GATE 10, then the variants. Matching
    is case-insensitive and anchored to the whole leaf name.
    """
    keys = list(tree_keys)
    allowed = {"auto": ("9", "10", "any"), "9": ("9",), "9.2": ("9",), "10": ("10",)}.get(str(version).lower())
    if allowed is None:
        raise ValueError(f"gate_version must be 'auto', '9' or '10', not {version!r}")
    guess, used = {}, set()
    for tier in allowed:   # exact names of a version win over variants
        for role, patterns in GATE_ROLE_PATTERNS.items():
            if role in guess:
                continue
            for pattern_tier, pattern in patterns:
                if pattern_tier != tier:
                    continue
                found = next((k for k in keys if k not in used and re.fullmatch(pattern, k, re.IGNORECASE)), None)
                if found:
                    guess[role] = found
                    used.add(found)
                    break
    return guess


def gate_branch_map(tree_keys, detector_config):
    """Map GATE 9.x branch names to the leaves present in a GATE coincidence tree.

    ``detector_config["gate_branches"]`` (``{role: leaf}``, roles in
    ``GATE_ROLES``) states the leaves explicitly. Otherwise the leaves are
    recognised with ``guess_gate_branches`` (regular expressions for GATE 9.x,
    GATE 10 and close variants; ``detector_config["gate_version"]`` "9" or
    "10" restricts it). A GATE 9.x tree returns an empty map (names unchanged).

    Raises
    ------
    ValueError
        For an unknown version or leaf, for the CrystalID mode without
        crystalID/rsectorID leaves, or when a GATE 10 tree lacks RunID1 and no
        explicit mapping is given.
    """
    keys = set(tree_keys)
    explicit = detector_config.get("gate_branches")
    if explicit:
        unknown = sorted(set(explicit) - set(GATE_ROLES))
        missing = sorted(leaf for leaf in explicit.values() if leaf not in keys)
        if unknown or missing:
            raise ValueError(f"Invalid GATE leaf selection: unknown roles {unknown}, leaves not in the tree {missing}")
        crystal_ids = all(role in explicit or role in keys for role in CRYSTAL_ROLES)
        if detector_config.get("process_as") == "CrystalID" and crystal_ids:
            pass   # crystal centres come from the IDs; positions are not read
        else:      # positions, also for CrystalID without IDs (nearest crystal centre)
            positions = [role for role in GATE_ROLES if role.startswith("globalPos") and role not in explicit]
            if positions:
                raise ValueError(f"Select a leaf for every hit position; missing: {', '.join(positions)}")
        return {role: leaf for role, leaf in explicit.items() if role != leaf}
    guess = guess_gate_branches(keys, str(detector_config.get("gate_version", "auto")).strip())
    if detector_config.get("process_as") == "CrystalID" and all(role in guess for role in CRYSTAL_ROLES):
        pass   # crystal centres come from the IDs
    else:      # positions; in CrystalID mode they are assigned to the nearest crystal centre
        positions = [role for role in GATE_ROLES if role.startswith("globalPos") and role not in guess]
        if positions:
            raise ValueError(f"No leaf recognised for {', '.join(positions)} (expected GATE 9.x globalPosX1… "
                             "or GATE 10 PostPosition_X1…); select the leaves explicitly")
    if "runID" not in guess and int(detector_config.get("rotation_angles", 1) or 1) > 1:
        raise ValueError("No run-ID leaf recognised (GATE 9.x runID, GATE 10 RunID1). In GATE 10 add 'RunID' "
                         "to the attributes of the hits/singles actors so each gantry position (one run per "
                         "sim.run_timing_intervals entry) can be identified, or select the leaves explicitly")
    return {role: leaf for role, leaf in guess.items() if role != leaf}


def root_trees(root):
    """Names of the event tables (TTree or RNTuple) in an open ROOT file, cycle numbers removed."""
    return list(dict.fromkeys(name.split(";")[0] for name, kind in root.classnames().items()
                              if kind.startswith("TTree") or "RNTuple" in kind))


def gate_tree_name(root, detector_config):
    """The coincidence tree to read from an open file: ``gate_tree`` or ``"Coincidences"``.

    GATE 10 lets the user name the coincidence output, so the default name may
    be absent; the error then lists the trees found in the file.
    """
    name = detector_config.get("gate_tree") or "Coincidences"
    if name not in root:
        trees = root_trees(root)
        raise ValueError(f"The ROOT file has no {name!r} tree. Trees in the file: {', '.join(trees) or 'none'}. "
                         "Select the coincidence tree (detector_config['gate_tree'], "
                         "reconstruct_gate --gate-tree, or Coincidence tree on the GATE page)")
    return name


# Singles trees carry one single per row: GATE 10 DigitizerAdderActor output
# (PostPosition_X, GlobalTime [ns], TotalEnergyDeposit, RunID, PreStepUniqueVolumeID)
# or the GATE 9.x "Singles" tree (globalPosX, time [s], energy, runID, crystalID,
# rsectorID; GATE 9 manual, Data output 4.8.4). Same priority scheme as the
# coincidence roles: exact GATE 10 names, exact GATE 9.x names, then variants.
SINGLES_ROLE_PATTERNS = {
    **{axis: [("10", rf"PostPosition_{axis.upper()}"), ("9", rf"globalPos{axis.upper()}"),
              ("any", rf"(global_?)?(post_?)?pos(ition)?_?{axis}")] for axis in "xyz"},
    "time": [("10", r"GlobalTime"), ("9", r"time"), ("any", r"(global_?)?time")],
    "edep": [("10", r"TotalEnergyDeposit"), ("9", r"energy"), ("any", r"(total_?)?(energy|edep)(_?deposit)?")],
    "run": [("10", r"RunID"), ("9", r"runID"), ("any", r"run_?id")],
    "volume": [("10", r"PreStepUniqueVolumeID"), ("any", r"(pre_?step_?)?unique_?volume_?id")],
    "crystal": [("9", r"crystalID"), ("any", r"crystal_?id")],
    "sector": [("9", r"rsectorID"), ("any", r"r?sector_?id")],
}
SINGLES_POLICIES = ("TakeAllGoods", "RemoveMultiples")


def guess_singles_leaves(tree_keys):
    """Recognise singles leaves; returns ``(role -> leaf, time unit "ns" or "s")``.

    GATE 10 GlobalTime is in ns (Geant4 unit); the GATE 9.x ``time`` leaf is in
    s (GATE 9 manual, Data output). Variants are assumed to be in ns.
    """
    keys = list(tree_keys)
    guess, used = {}, set()
    for tier in ("10", "9", "any"):
        for role, patterns in SINGLES_ROLE_PATTERNS.items():
            if role in guess:
                continue
            for pattern_tier, pattern in patterns:
                if pattern_tier != tier:
                    continue
                flags = 0 if pattern_tier == "9" else re.IGNORECASE   # GATE 9 'time' is lowercase
                found = next((k for k in keys if k not in used and re.fullmatch(pattern, k, flags)), None)
                if found:
                    guess[role] = found
                    used.add(found)
                    break
    unit = "s" if guess.get("time") == "time" else "ns"
    return guess, unit


def is_singles_tree(tree_keys):
    """True when the tree has single-hit positions and time but no hit-1/hit-2 positions."""
    keys = list(tree_keys)
    pairs = guess_gate_branches(keys)
    if all(f"globalPos{a}{h}" in pairs for a in "XYZ" for h in (1, 2)):
        return False
    singles, _ = guess_singles_leaves(keys)
    return {"x", "y", "z", "time"} <= set(singles)


def sort_coincidences(singles, window_ns, policy="TakeAllGoods", *, min_transaxial_distance_mm=None,
                      transaxial_plane="XY"):
    """Pair GATE 10 singles into coincidences.

    Follows opengate's CoincidenceSorter with ``multi_window=True``: singles are
    sorted by time, every single opens its own window, and pairs ``k = 1, 2, …``
    positions apart in the sorted list are taken while their time difference is
    ``<= window_ns``. Pairs in the same volume (``PreStepUniqueVolumeID``) are
    rejected, as in opengate; pairs from different runs are rejected here as
    well because each run is a different gantry position. ``RemoveMultiples``
    keeps only windows that contain a single pair. ``min_transaxial_distance_mm``
    (opengate's ``min_transaxial_distance``, measured in ``transaxial_plane``)
    rejects closer pairs, e.g. two crystals of the same head; None disables it,
    as in opengate. The axial-distance cut is not implemented.

    Parameters
    ----------
    singles : dict
        Arrays keyed like ``SINGLES_ROLE_PATTERNS`` (``x``, ``y``, ``z``, ``time`` required).
    window_ns : float
        Coincidence window in the unit of ``singles["time"]``.
    policy : {"TakeAllGoods", "RemoveMultiples"}

    Returns
    -------
    first, second : ndarray
        Indices into ``singles`` of the two singles of each coincidence.
    """
    if policy not in SINGLES_POLICIES:
        raise ValueError(f"Coincidence policy must be one of {SINGLES_POLICIES}")
    if not np.isfinite(window_ns) or window_ns <= 0:
        raise ValueError("The coincidence window must be a positive time in ns")
    time = np.asarray(singles["time"], dtype=float)
    order = np.argsort(time, kind="stable")
    t = time[order]
    first, second = [], []
    for k in range(1, len(t)):
        ok = np.nonzero(t[k:] - t[:-k] <= window_ns)[0]
        if not ok.size:
            break   # sorted times: no pair further apart can fit either
        first.append(ok)
        second.append(ok + k)
    i = np.concatenate(first) if first else np.empty(0, dtype=np.intp)
    j = np.concatenate(second) if second else np.empty(0, dtype=np.intp)
    if policy == "RemoveMultiples":
        alone = np.bincount(i, minlength=len(t))[i] == 1   # one pair in the window opened by i
        i, j = i[alone], j[alone]
    i, j = order[i], order[j]
    keep = np.ones(len(i), dtype=bool)
    if min_transaxial_distance_mm:
        plane = str(transaxial_plane).lower()
        if plane not in ("xy", "yz", "xz"):
            raise ValueError("transaxial_plane must be 'XY', 'YZ' or 'XZ'")
        a, b = (np.asarray(singles[axis], dtype=float) for axis in plane)
        keep &= np.hypot(a[i] - a[j], b[i] - b[j]) >= float(min_transaxial_distance_mm)
    for key, same in (("volume", False), ("run", True)):
        if key in singles:
            values = np.asarray(singles[key])
            keep &= (values[i] == values[j]) if same else (values[i] != values[j])
    return i[keep], j[keep]


def read_gate_singles(tree, branches, detector_config):
    """Read a GATE 9.x or GATE 10 singles tree and return coincidences under GATE 9.x names."""
    window = detector_config.get("gate_coincidence_window_ns")
    if window is None:
        raise ValueError("The selected tree holds singles (one hit per row, no hit-1/hit-2 positions). "
                         "Set the coincidence window used to pair them (detector_config"
                         "['gate_coincidence_window_ns'], or Coincidence window on the GATE page)")
    leaves, unit = guess_singles_leaves(tree.keys())
    unit = detector_config.get("gate_time_unit", unit)
    if unit not in ("ns", "s"):
        raise ValueError("gate_time_unit must be 'ns' or 's'")
    data = tree.arrays(list(leaves.values()), library="np")
    singles = {key: data[leaf] for key, leaf in leaves.items()}
    if "volume" not in singles and {"crystal", "sector"} <= set(singles):
        # GATE 9.x singles: the crystal within its sector identifies the volume.
        singles["volume"] = (np.asarray(singles["sector"], dtype=np.int64) * 1_000_000
                             + np.asarray(singles["crystal"], dtype=np.int64))
    first, second = sort_coincidences(
        singles, float(window) * (1e-9 if unit == "s" else 1.0),
        detector_config.get("gate_multiples_policy", "TakeAllGoods"),
        min_transaxial_distance_mm=detector_config.get("gate_min_transaxial_distance_mm"),
        transaxial_plane=detector_config.get("gate_transaxial_plane", "XY"))
    result = {}
    for hit, rows in ((1, first), (2, second)):
        for axis in "XYZ":
            result[f"globalPos{axis}{hit}"] = np.asarray(singles[axis.lower()], dtype=float)[rows]
        for role, name in (("edep", "edep"), ("crystal", "crystalID"), ("sector", "rsectorID")):
            if role in singles:
                result[f"{name}{hit}"] = np.asarray(singles[role])[rows]
    result["runID"] = (np.asarray(singles["run"])[first].astype(np.int64) if "run" in singles
                       else np.zeros(len(first), dtype=np.int64))
    return {b: result[b] for b in branches if b in result}


def read_gate_coincidences(tree, branches, detector_config):
    """Read ``branches`` (GATE 9.x names) from a GATE 9.x or GATE 10 coincidence or singles tree."""
    keys = set(tree.keys())
    if not detector_config.get("gate_branches") and is_singles_tree(keys):
        return read_gate_singles(tree, branches, detector_config)
    names = gate_branch_map(keys, detector_config)
    wanted = branches
    if names or detector_config.get("gate_branches"):   # read only leaves that exist or were mapped
        branches = [b for b in branches if b in names or b in keys]
    data = tree.arrays([names.get(b, b) for b in branches], library="np")
    result = {b: data[names.get(b, b)] for b in branches}
    if "runID" in wanted and "runID" not in result and result:
        # No run leaf selected: every coincidence belongs to one pose.
        result["runID"] = np.zeros(len(next(iter(result.values()))), dtype=np.int64)
    return result


def _gate_centers(space, cfg, rsectors):
    columns, rows = map(int, cfg["sipm_pixel_n"])
    row, column = np.divmod(np.arange(columns * rows), columns)
    local = np.column_stack((np.zeros(len(row)), -np.asarray(space.positionsY)[row],
                             -np.asarray(space.positionsX)[columns - 1 - column]))
    origin = DetectorReference(np.zeros(3), cfg["crystal_size"], cfg["pla_thickness"], cfg["radius"])
    return {sector: space.detectors[name].apply(local + origin)
            for sector, name in rsectors.items() if name in space.detectors}


def _detector_frame_spread_deg(data, space):
    """Spread (deg) across runs of the mean transaxial direction of the hits.

    Hits on fixed heads keep the same direction in every run (spread ~0);
    hits stored in a frame that turns with the object move by the gantry step.
    The angle is doubled so the two opposite heads count as one direction.
    """
    plane = space._PLANE_AXES[space.rotate_along]
    names = "XYZ"
    a = np.r_[[np.asarray(data[f"globalPos{names[plane[0]]}{h}"], dtype=float) for h in (1, 2)]].ravel()
    b = np.r_[[np.asarray(data[f"globalPos{names[plane[1]]}{h}"], dtype=float) for h in (1, 2)]].ravel()
    runs = np.r_[data["runID"], data["runID"]]
    phase = np.exp(2j * np.arctan2(b, a))
    means = np.array([np.angle(phase[runs == r].mean()) for r in np.unique(runs)])
    return float(np.degrees(np.ptp(np.unwrap(means)) / 2))


def _crystal_ids_from_positions(data, space, cfg, rsectors):
    """Assign each hit to the nearest crystal centre (CrystalID mode for trees without crystal IDs).

    GATE 10 singles/coincidences give the hit position but no crystal index.
    With a DigitizerAdderActor grouped by crystal, the position lies inside
    the crystal that recorded it, so its nearest crystal centre identifies it.
    Whether the positions are in the detector frame or rotate with the gantry
    is not stored in the file, so the frame (no rotation, +pose, -pose; pose =
    step x run ID) with the smallest median distance is used, and an error is
    raised when none matches the configured geometry.
    """
    from scipy.spatial import cKDTree

    centers = _gate_centers(space, cfg, rsectors)
    sectors = list(centers)
    table = np.concatenate([centers[s] for s in sectors])
    sector_of = np.concatenate([np.full(len(centers[s]), s) for s in sectors])
    crystal_of = np.concatenate([np.arange(len(centers[s])) for s in sectors])
    tree = cKDTree(table)
    step = (360.0 / float(cfg["rotation_angles"])) / float(cfg["detNum"])
    pose = float(cfg.get("gate_start_angle_deg", 0.0) or 0.0) + step * np.asarray(data["runID"], dtype=float)
    best = None
    for sign in (0, 1, -1):
        hits, distances = [], []
        for hit in (1, 2):
            points = np.column_stack([np.asarray(data[f"globalPos{a}{hit}"], dtype=float) for a in "XYZ"])
            if sign and len(points):
                points = ROT.from_euler(space.rotate_along, -sign * pose[:, None], degrees=True).apply(points)
            distance, row = tree.query(points)
            hits.append(row)
            distances.append(distance)
        median = float(np.median(np.concatenate(distances))) if len(pose) else 0.0
        if best is None or median < best[0]:
            best = (median, sign, hits)
    median, sign, hits = best
    depth = float(cfg["crystal_size"][0])
    bound = np.hypot(depth, max(map(float, cfg["sipm_pitch"])))
    if median > bound:
        raise ValueError(f"Hit positions are {median:.1f} mm (median) from the nearest crystal centre, more than "
                         f"{bound:.1f} mm: they do not match the configured detector geometry. Check the detector "
                         "setup and angles, or use a global-position mode")
    frame = {0: "detector frame", 1: "rotated by +pose", -1: "rotated by -pose"}[sign]
    print(f"[coincidence_to_lor] crystal IDs from hit positions ({frame}); median distance to the crystal "
          f"centre {median:.2f} mm")
    result = {}
    for hit, row in zip((1, 2), hits):
        result[f"crystalID{hit}"] = crystal_of[row]
        result[f"rsectorID{hit}"] = sector_of[row]
    return result


def _gate_points(data, block, space, centers, step_deg, *, pose_degrees=None, start_deg=0.0):
    points = []
    axial = None
    if centers is not None:
        axial = np.zeros(len(data["crystalID1"][block]), dtype=np.intp)
        total_crystals = space.cols * space.rows
        for hit in (1, 2):
            crystal = data[f"crystalID{hit}"][block]
            if np.any((crystal < 0) | (crystal >= total_crystals) | (crystal != np.floor(crystal))):
                raise ValueError("crystal_id outside segmented detector grid")
            crystal = crystal.astype(np.intp, copy=False)
            axial += crystal // space.cols
            sector = data[f"rsectorID{hit}"][block]
            coords = np.empty((len(crystal), 3))
            for item in np.unique(sector):
                group = sector == item
                if item not in centers:
                    raise ValueError(f"GATE rsectorID {item} is missing from the detector mapping")
                coords[group] = centers[item][crystal[group]]
            points.append(coords)
    else:
        points = [np.column_stack([data[f"globalPos{axis}{hit}"][block] for axis in "XYZ"])
                  .astype(float, copy=False) for hit in (1, 2)]
    if pose_degrees is None and step_deg:
        pose_degrees = start_deg + step_deg * data["runID"][block].astype(np.int64)
    if pose_degrees is not None:
        rotation = ROT.from_euler(space.rotate_along, -pose_degrees[:, None], degrees=True)
        points = [rotation.apply(coords) for coords in points]
    return points, axial


def _gate_chunk(start, *, data, space, centers, step_deg, slice_axis, radial_half, axial_width, start_deg=0.0):
    block = slice(start, start + _LOR_CHUNK_SIZE)
    points, axial = _gate_points(data, block, space, centers, step_deg, start_deg=start_deg)
    if axial is None:
        # Direct/cross-plane axial bins use the mean of the two positions.
        nz = space.sinogram.shape[0]
        summed = points[0][:, slice_axis] + points[1][:, slice_axis]
        bins = np.floor((summed + axial_width) / (2 * axial_width / nz))
        valid = (bins >= 0) & (bins < nz)
        axial = np.where(valid, bins, -1).astype(np.intp)
    plane = space._PLANE_AXES[space.rotate_along]
    distance, angle = _lor_coordinates(*(coords[:, plane] for coords in points))
    return distance, angle, axial, _lor_bins(distance, angle, axial, space.sinogram.shape, radial_half)


def _gate_sinogram(data, space, cfg, rsectors, step_deg, slice_axis, workers, return_events):
    total = len(data["runID"])
    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    centers = _gate_centers(space, cfg, rsectors) if cfg["process_as"] == "CrystalID" else None
    processor = partial(_gate_chunk, data=data, space=space, centers=centers,
                        step_deg=step_deg, slice_axis=slice_axis, start_deg=_gate_start_deg(cfg),
                        radial_half=float(cfg.get("sino_range_mm", cfg["crystal_size"][1])) / 2,
                        axial_width=float(cfg["crystal_size"][1]))
    return _collect_lor_chunks(processor, space.sinogram, total, workers, return_events)


def _gate_run_step(config):
    # GeneralGlobalPosition already stores hits in the object frame.
    if config["process_as"] == "GeneralGlobalPosition":
        return 0.
    return (360 / config["rotation_angles"]) / config["detNum"]


def _gate_start_deg(config):
    """Gantry angle of run 0 (``gate_start_angle_deg``); pose = start + run x step.

    Simulations may place run k at k*step plus an offset (e.g. half a step
    when the rotation is evaluated mid-interval); the file does not store it.
    Ignored when positions are already in the object frame.
    """
    start = float(config.get("gate_start_angle_deg", 0.0) or 0.0)
    if not np.isfinite(start):
        raise ValueError("gate_start_angle_deg must be finite")
    return start if _gate_run_step(config) else 0.0


def coincidence_to_lor(file_name, detector_config, detectors_angles, parameters,
                       matrix=[128,128,128], rsectors={0:"detector-1",1:"detector-2"},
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
    # Fail early on invalid hardware configuration rather than processing
    # thousands of events with corrupt geometric coefficients.
    from Gimntools.GimnRec.data_loaders import require_valid_detector_config
    require_valid_detector_config(detector_config, detector_config.get("data_from", ""))
    detector_config = dict(detector_config,
                           crystal_size=np.asarray(detector_config["crystal_size"], dtype=float))
    import uproot as up   # ROOT dependency only when reading actual ROOT files
    rotate_along, slice_axis = _resolve_axes(detector_config)
    first_rot = (rotate_along if first_rotation is None
                 else str(first_rotation).lower())
    if first_rot not in ("x", "y", "z"):
        raise ValueError("first_rotation must be 'x', 'y' or 'z'")
    if verbose:
        print(f"[coincidence_to_lor] rotate_along={rotate_along!r}, "
              f"first_rotation={first_rot!r}, slice_axis_index={slice_axis}")

    if detector_config["data_from"] == "GATE":
        PETSYS = systemSpace(detectors_angles, rotate_along, detector_config, first_rot)
        with up.open(file_name) as root:
            tree = root[gate_tree_name(root, detector_config)]
            c = read_gate_coincidences(tree, parameters, detector_config)
        runs = np.unique(c["runID"]) if len(c.get("runID", ())) else ()
        if detector_config["process_as"] == "GeneralGlobalPosition" and len(runs) > 1:
            step = 360.0 / float(detector_config["rotation_angles"]) / float(detector_config["detNum"])
            spread = _detector_frame_spread_deg(c, PETSYS)
            if spread < 0.5 * step * (len(runs) - 1):
                warnings.warn(
                    f"process_as='GeneralGlobalPosition' expects positions that turn with the object, but the "
                    f"hits keep the same direction in all {len(runs)} runs (spread {spread:.1f} deg, expected about "
                    f"{step * (len(runs) - 1):.0f} deg): they look like detector-frame positions, which this mode "
                    "does not rotate. Use 'GateGlobalPositions' or 'CrystalID'", UserWarning, stacklevel=2)
        if detector_config["process_as"] == "CrystalID" and "crystalID1" not in c:
            c.update(_crystal_ids_from_positions(c, PETSYS, detector_config, rsectors))
        if detector_config["process_as"] in ("GateGlobalPositions","PaulGlobalPosition","GeneralGlobalPosition"):
            PETSYS.set_matrix(matrix)
        astep = _gate_run_step(detector_config)
        if geometry_out is not None:
            from Gimntools.GimnRec.detector_response import acquisition_geometry
            runs = np.unique(c["runID"])
            geometry_out.update(acquisition_geometry(
                file_name, detector_config, detectors_angles, rsectors,
                first_rot, -(_gate_start_deg(detector_config) + astep * runs.astype(float)),
            ))
            geometry_out["gate_run_ids"] = runs.astype(int).tolist()
            geometry_out["count_kind"] = "runs"
            geometry_out["observed_count"] = len(runs)
        return _gate_sinogram(c, PETSYS, detector_config, rsectors, astep, slice_axis, workers,
                              return_events)

    elif detector_config["data_from"] == "PETSYS":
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
    else:
        print("Unrecognized data_from value."); return None, None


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
            import json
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
