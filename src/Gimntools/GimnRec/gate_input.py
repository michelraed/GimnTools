"""GATE input: which tree and leaves to read, singles sorting, and where each hit sits.

Reads the ROOT output of GATE 9.x and GATE 10 (opengate): coincidence trees or singles
trees, with the leaves recognised by regular expressions or chosen by hand. Everything a
GATE file needs before sinogram or list-mode code can use it lives here; ``utils`` and
``root_listmode`` import it.

The options travel in ``detector_config`` under ``gate_*`` keys; ``GateOptions`` is the one
place that names, validates and defaults them (and builds the command-line arguments).
"""

import re
from dataclasses import dataclass, fields

import numpy as np
from scipy.spatial.transform import Rotation as ROT

from Gimntools.GimnRec.systemSpace import DetectorReference

_PLANES = ("XY", "YZ", "XZ")


@dataclass(frozen=True)
class GateOptions:
    """How to read a GATE ROOT file; each field is the ``detector_config`` key ``gate_<field>``."""

    tree: str = None                        # tree to read; None = "Coincidences"
    version: str = "auto"                   # leaf-name set: "auto", "9" or "10"
    branches: dict = None                   # {role: leaf} chosen by hand (roles in GATE_ROLES)
    coincidence_window_ns: float = None     # singles trees: pairing window (required there)
    multiples_policy: str = "TakeAllGoods"  # singles trees: "TakeAllGoods" or "RemoveMultiples"
    min_transaxial_distance_mm: float = None    # singles trees: reject closer pairs (same head)
    transaxial_plane: str = "XY"
    start_angle_deg: float = 0.0            # gantry angle of run 0; run k is at start + k x step
    time_unit: str = None                   # singles time unit "ns" or "s"; None = by leaf names

    @classmethod
    def from_config(cls, config):
        values = {f.name: config[f"gate_{f.name}"] for f in fields(cls) if config.get(f"gate_{f.name}") is not None}
        options = cls(**values)
        if str(options.version).lower() not in ("auto", "9", "9.2", "10"):
            raise ValueError(f"gate_version must be 'auto', '9' or '10', not {options.version!r}")
        if options.multiples_policy not in ("TakeAllGoods", "RemoveMultiples"):
            raise ValueError("gate_multiples_policy must be 'TakeAllGoods' or 'RemoveMultiples'")
        if str(options.transaxial_plane).upper() not in _PLANES:
            raise ValueError("gate_transaxial_plane must be 'XY', 'YZ' or 'XZ'")
        if options.time_unit not in (None, "ns", "s"):
            raise ValueError("gate_time_unit must be 'ns' or 's'")
        if not np.isfinite(float(options.start_angle_deg)):
            raise ValueError("gate_start_angle_deg must be finite")
        if options.coincidence_window_ns is not None and not float(options.coincidence_window_ns) > 0:
            raise ValueError("The coincidence window must be a positive time in ns")
        return options

    def into(self, config):
        """Copy of ``config`` with these options stored under their ``gate_*`` keys."""
        return {**config, **{f"gate_{f.name}": getattr(self, f.name) for f in fields(self)
                             if getattr(self, f.name) is not None}}

    @staticmethod
    def add_arguments(parser):
        """Command-line options for the fields below; absent ones leave ``detector_config`` untouched."""
        add = parser.add_argument
        add("--gate-tree", dest="tree", help="Coincidence or singles tree to read (default 'Coincidences').")
        add("--gate-version", dest="version", choices=["auto", "9", "10"],
            help="Leaf names: GATE 9.x (globalPosX1, runID, ...) or GATE 10 (PostPosition_X1, RunID1, ...).")
        add("--coincidence-window-ns", dest="coincidence_window_ns", type=float,
            help="Singles tree: coincidence window in ns.")
        add("--multiples-policy", dest="multiples_policy", choices=["TakeAllGoods", "RemoveMultiples"],
            help="Singles tree: windows with several pairs (default TakeAllGoods).")
        add("--min-transaxial-distance-mm", dest="min_transaxial_distance_mm", type=float,
            help="Singles tree: reject pairs closer than this in the transaxial plane (opengate min_transaxial_distance).")
        add("--transaxial-plane", dest="transaxial_plane", choices=list(_PLANES))
        add("--start-angle-deg", dest="start_angle_deg", type=float, help="Gantry angle of run 0 (default 0).")

    @classmethod
    def overrides_from_args(cls, args):
        """``{gate_*: value}`` for the command-line options that were given."""
        return {f"gate_{f.name}": getattr(args, f.name) for f in fields(cls) if getattr(args, f.name, None) is not None}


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
    options = GateOptions.from_config(detector_config)
    explicit = options.branches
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
    guess = guess_gate_branches(keys, options.version)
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
    name = GateOptions.from_config(detector_config).tree or "Coincidences"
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
    options = GateOptions.from_config(detector_config)
    window = options.coincidence_window_ns
    if window is None:
        raise ValueError("The selected tree holds singles (one hit per row, no hit-1/hit-2 positions). "
                         "Set the coincidence window used to pair them (detector_config"
                         "['gate_coincidence_window_ns'], or Coincidence window on the GATE page)")
    leaves, unit = guess_singles_leaves(tree.keys())
    unit = options.time_unit or unit
    data = tree.arrays(list(leaves.values()), library="np")
    singles = {key: data[leaf] for key, leaf in leaves.items()}
    if "volume" not in singles and {"crystal", "sector"} <= set(singles):
        # GATE 9.x singles: the crystal within its sector identifies the volume.
        singles["volume"] = (np.asarray(singles["sector"], dtype=np.int64) * 1_000_000
                             + np.asarray(singles["crystal"], dtype=np.int64))
    first, second = sort_coincidences(
        singles, float(window) * (1e-9 if unit == "s" else 1.0),
        options.multiples_policy, min_transaxial_distance_mm=options.min_transaxial_distance_mm,
        transaxial_plane=options.transaxial_plane)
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
    options = GateOptions.from_config(detector_config)
    if not options.branches and is_singles_tree(keys):
        return read_gate_singles(tree, branches, detector_config)
    names = gate_branch_map(keys, detector_config)
    wanted = branches
    if names or options.branches:   # read only leaves that exist or were mapped
        branches = [b for b in branches if b in names or b in keys]
    data = tree.arrays([names.get(b, b) for b in branches], library="np")
    result = {b: data[names.get(b, b)] for b in branches}
    if "runID" in wanted and "runID" not in result and result:
        # No run leaf selected: every coincidence belongs to one pose.
        result["runID"] = np.zeros(len(next(iter(result.values()))), dtype=np.int64)
    return result


def gate_centers(space, cfg, rsectors):
    columns, rows = map(int, cfg["sipm_pixel_n"])
    row, column = np.divmod(np.arange(columns * rows), columns)
    local = np.column_stack((np.zeros(len(row)), -np.asarray(space.positionsY)[row],
                             -np.asarray(space.positionsX)[columns - 1 - column]))
    origin = DetectorReference(np.zeros(3), cfg["crystal_size"], cfg["pla_thickness"], cfg["radius"])
    return {sector: space.detectors[name].apply(local + origin)
            for sector, name in rsectors.items() if name in space.detectors}


def detector_frame_spread_deg(data, space):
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


def crystal_ids_from_positions(data, space, cfg, rsectors):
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

    centers = gate_centers(space, cfg, rsectors)
    sectors = list(centers)
    table = np.concatenate([centers[s] for s in sectors])
    sector_of = np.concatenate([np.full(len(centers[s]), s) for s in sectors])
    crystal_of = np.concatenate([np.arange(len(centers[s])) for s in sectors])
    tree = cKDTree(table)
    step = (360.0 / float(cfg["rotation_angles"])) / float(cfg["detNum"])
    pose = gate_start_deg(cfg) + step * np.asarray(data["runID"], dtype=float)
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


def gate_points(data, block, space, centers, step_deg, *, pose_degrees=None, start_deg=0.0):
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


def gate_run_step(config):
    # GeneralGlobalPosition already stores hits in the object frame.
    if config["process_as"] == "GeneralGlobalPosition":
        return 0.
    return (360 / config["rotation_angles"]) / config["detNum"]


def gate_start_deg(config):
    """Gantry angle of run 0 (``gate_start_angle_deg``); pose = start + run x step.

    Simulations may place run k at k*step plus an offset (e.g. half a step
    when the rotation is evaluated mid-interval); the file does not store it.
    Ignored when positions are already in the object frame.
    """
    start = GateOptions.from_config(config).start_angle_deg
    return start if gate_run_step(config) else 0.0
