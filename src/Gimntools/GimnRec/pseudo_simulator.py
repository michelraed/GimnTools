"""Geometric PET coincidence simulation using the configured detector montage."""

from dataclasses import asdict
from operator import index

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

from Gimntools.GimnRec.crystal_geometry import crystal_trace, detector_geometry
from Gimntools.GimnRec.listmode_io import event_rows, write_listmode
from Gimntools.GimnRec.phantoms import unit_directions


def acquisition_plan(config, steps=None, arc_deg=None, start_deg=0.):
    steps = index(config["rotation_angles"] if steps is None else steps)
    if arc_deg is None:
        arc_deg = (360 / config["detNum"] if config["data_from"] == "GATE"
                   else config["arround"])
    if steps < 1 or not np.isfinite([arc_deg, start_deg]).all() or not 0 < abs(arc_deg) <= 360:
        raise ValueError("Enter a positive step count, a nonzero rotation arc up to ±360° and a finite start angle")
    return start_deg + np.arange(steps) * (arc_deg / steps)


@njit(cache=True)
def _interaction(p, d, lower, upper, grid, pitch, pixels, face, travel,
                 center_hits, segmented):
    distance, hit, _ = crystal_trace(p, d, lower, upper, grid, pitch, pixels, face,
                                     travel, center_hits, segmented)
    return distance, hit


@njit(cache=True, nogil=True)
def _coincidences(points, directions, travel, heads, lower, upper, grid,
                  pitch, pixels, face, center_hits, segmented):
    endpoints = np.empty((len(points), 6))
    count = 0
    for event in range(len(points)):
        nearest = np.full(2, np.inf)
        head_ids = np.full(2, -1)
        hits = np.empty((2, 3))
        for h in range(len(heads)):
            transform = heads[h].T
            local = transform @ points[event]
            direction = transform @ directions[event]
            for photon in range(2):
                signed = direction if photon == 0 else -direction
                length, point = _interaction(local, signed, lower, upper, grid, pitch, pixels,
                                             face, travel[event, photon, h], center_hits, segmented)
                if length < nearest[photon]:
                    nearest[photon] = length
                    head_ids[photon] = h
                    hits[photon] = heads[h] @ point
        if head_ids[0] >= 0 and head_ids[1] >= 0 and head_ids[0] != head_ids[1]:
            endpoints[count, :3], endpoints[count, 3:] = hits[0], hits[1]
            count += 1
    return endpoints[:count]


def simulate_listmode(path, phantom, config, detector_angles, mapping, *,
                      primaries, steps=None, arc_deg=None, start_deg=0., seed=0,
                      hit_mode="Match acquisition", progress=None, chunk_size=16384):
    """Acquire the same number of annihilations per pose and save detected pairs."""
    geometry = detector_geometry(config, detector_angles, mapping)
    if phantom.diameter_mm / 2 >= geometry.lower[0]:
        raise ValueError("The phantom radius must be smaller than the inner detector radius")
    primaries, seed, chunk_size = index(primaries), index(seed), index(chunk_size)
    if primaries < 1 or seed < 0 or chunk_size < 1:
        raise ValueError("Use positive primaries per step and a nonnegative random seed")
    poses = acquisition_plan(config, steps, arc_deg, start_deg)
    fmt = config["data_from"]
    if hit_mode not in ("Match acquisition", "Crystal centres", "Interaction positions"):
        raise ValueError("Unknown detector position output mode")
    center_hits = hit_mode == "Crystal centres" or (
        hit_mode == "Match acquisition" and (fmt == "PETSYS" or config["process_as"] == "CrystalID")
    )
    rng = np.random.default_rng(seed)
    metadata = {
        "source": "pseudo-simulator", "format": fmt,
        "phantom": dict(asdict(phantom), insert_to_background=phantom.insert_to_background),
        "detector_config": {key: np.asarray(value).tolist() for key, value in config.items()},
        "detector_angles_deg": dict(zip(geometry.names, geometry.angles.tolist())),
        "detector_mapping": {int(key): name for key, name in mapping.items() if name is not None},
        "object_axes": ["xyz"[a] for a in geometry.axes], "rotation_axis": geometry.axis,
        "hit_positions": "readout plane" if center_hits else "first interaction",
        "mu_511_mm_inv": geometry.mu, "seed": seed, "primaries_per_step": primaries,
        "poses": [], "model": "isotropic back-to-back 511 keV photons, first crystal interaction",
    }
    scanner_axes = np.argsort(geometry.axes)

    def batches():
        for step, angle in enumerate(poses):
            rotation = Rotation.from_euler(geometry.axis, angle, degrees=True)
            inverse = rotation.inv()
            count = 0
            for offset in range(0, primaries, chunk_size):
                size = min(chunk_size, primaries - offset)
                points = rotation.apply(phantom.sample(rng, size)[:, scanner_axes])
                directions = unit_directions(rng, size)
                travel = rng.exponential(1 / geometry.mu, (size, 2, len(geometry.heads)))
                hits = _coincidences(points, directions, travel, geometry.heads, geometry.lower,
                                     geometry.upper, geometry.grid, geometry.pitch, geometry.pixels,
                                     geometry.face, center_hits, geometry.segmented)
                if len(hits):
                    first_hit = inverse.apply(hits[:, :3])[:, geometry.axes]
                    second_hit = inverse.apply(hits[:, 3:])[:, geometry.axes]
                    yield event_rows(first_hit, second_hit, (511., 511.)), angle, step
                    count += len(hits)
            pose = {"step": step, "angle_deg": float(angle), "primaries": primaries, "coincidences": count}
            metadata["poses"].append(pose)
            if progress:
                progress(step + 1, len(poses), count)

    return write_listmode(path, batches(), metadata)
