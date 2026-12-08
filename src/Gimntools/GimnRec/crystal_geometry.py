"""Crystal ray tracing and detector-head geometry shared by the simulator and the list-mode response."""

from dataclasses import dataclass
import math

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

from Gimntools.GimnRec.data_loaders import require_valid_detector_config
from Gimntools.GimnRec.detector_response import crystal_response_settings
from Gimntools.GimnRec.listmode_io import object_axes


@njit(cache=True)
def _clip(lo, hi, position, direction, lower, upper):
    if abs(direction) < 1e-14:
        if lower <= position <= upper:
            return lo, hi
        return hi, lo
    a, b = (lower - position) / direction, (upper - position) / direction
    return max(lo, min(a, b)), min(hi, max(a, b))


@njit(cache=True)
def crystal_trace(p, d, lower, upper, grid, pitch, pixels, face, travel,
                   center_hits, segmented):
    """Find the first interaction or the total active path when travel is infinite."""
    lo, hi = 0., np.inf
    for axis in range(3):
        lo, hi = _clip(lo, hi, p[axis], d[axis], lower[axis], upper[axis])
        if hi <= lo:
            return np.inf, np.zeros(3), 0.
    if not segmented:
        if travel >= hi - lo:
            return np.inf, np.zeros(3), hi - lo
        hit = p + (lo + travel) * d
        if center_hits:
            hit[0] = lower[0]
        return lo + travel, hit, travel

    uv = grid @ p[1:]
    duv = grid @ d[1:]
    half = pixels * pitch / 2
    for j in range(2):
        lo, hi = _clip(lo, hi, uv[j], duv[j], -half[j], half[j])
        if hi <= lo:
            return np.inf, np.zeros(3), 0.

    # Walk grid cells in ray order. Pitch defines the cells, while the
    # smaller crystal face leaves inactive gaps between neighbouring cells.
    current = lo
    traversed = 0.
    while current < hi:
        centers = np.empty(2)
        next_at = hi
        for j in range(2):
            coord = (uv[j] + (current + 1e-10) * duv[j] + half[j]) / pitch[j]
            cell = min(max(int(math.floor(coord)), 0), pixels[j] - 1)
            centers[j] = (cell + .5) * pitch[j] - half[j]
            if abs(duv[j]) > 1e-14:
                boundary = centers[j] + math.copysign(pitch[j] / 2, duv[j])
                crossing = (boundary - uv[j]) / duv[j]
                if current < crossing < next_at:
                    next_at = crossing
        start, end = current, next_at
        for j in range(2):
            start, end = _clip(start, end, uv[j], duv[j],
                               centers[j] - face / 2, centers[j] + face / 2)
            if end <= start:
                break
        active_length = max(0., end - start)
        if travel < active_length:
            interaction = start + travel
            if center_hits:
                coords = np.empty(3)
                coords[0] = lower[0]
                coords[1:] = grid.T @ centers
                return interaction, coords, traversed + travel
            return interaction, p + interaction * d, traversed + travel
        travel -= active_length
        traversed += active_length
        current = next_at

    return np.inf, np.zeros(3), traversed


@dataclass(frozen=True)
class DetectorGeometry:
    axis: str
    axes: tuple
    names: tuple
    angles: np.ndarray
    heads: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    grid: np.ndarray
    pitch: np.ndarray
    pixels: np.ndarray
    face: float
    mu: float
    segmented: bool


def detector_geometry(config, detector_angles, mapping):
    """Resolve the same crystal layout for acquisition and reconstruction."""
    fmt = config.get("data_from")
    require_valid_detector_config(config, fmt)
    axis, axes = object_axes(config)
    response = crystal_response_settings(config)
    names = tuple(dict.fromkeys(name for name in mapping.values() if name is not None))
    if set(names) - detector_angles.keys():
        raise ValueError("The detector mapping refers to a head missing from the montage")
    angles = np.asarray([detector_angles[name] for name in names], dtype=float)
    if not np.isfinite(angles).all() or len(angles) < 2:
        raise ValueError("Map at least two detector heads with finite angles in the acquisition tab")
    heads = Rotation.from_euler(axis, angles[:, None], degrees=True).as_matrix()
    if len(np.unique(np.round(heads[:, :, 0], 9), axis=0)) != len(heads):
        raise ValueError("The configured rotation axis and detector angles place heads at the same position")

    front = config["radius"] + config["pla_thickness"]
    depth, size_y, size_z = config["crystal_size"]
    lower = np.array([front, -size_y / 2, -size_z / 2])
    upper = np.array([front + depth, size_y / 2, size_z / 2])
    segmented = config["crystal_type"] == "segmented"
    if not segmented and config["crystal_type"] != "monolithic":
        raise ValueError("Choose segmented or monolithic crystals in the acquisition tab")
    if fmt == "PETSYS" and not config["e_min"] <= 511 <= config["e_max"]:
        raise ValueError("The PETSYS energy window must include 511 keV for simulated events")
    pitch = np.asarray(config["sipm_pitch"], dtype=float)
    pixels = np.asarray(config["sipm_pixel_n"], dtype=np.int64)
    if segmented and response.face_width_mm > pitch.min():
        raise ValueError("The active face width cannot exceed the SiPM pitch")
    theta = np.deg2rad(config.get("det_z_rotation", 0.) if fmt == "PETSYS" else 0.)
    sine, cosine = math.sin(theta), math.cos(theta)
    grid = np.array([[sine, cosine], [cosine, -sine]])
    return DetectorGeometry(axis, axes, names, angles, heads, lower, upper, grid, pitch, pixels,
                            response.face_width_mm, response.mu_per_mm, segmented)
