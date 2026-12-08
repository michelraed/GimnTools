"""Three-dimensional Siddon ray tracing for list-mode EM (lengths in millimetres)."""

import math

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.sparse import csr_matrix


@njit(cache=True)
def trace_3d_segments(ray, shape, spacing, corner, columns, lengths, index, step, next_at, stride):
    enter, exit_at = 0.0, 1.0
    norm = 0.
    for axis in range(3):
        direction = ray[axis + 3] - ray[axis]
        norm += direction * direction
    distance = math.sqrt(norm)
    if not (0 < distance < np.inf):
        return 0
    for axis in range(3):
        lo = corner[axis]
        hi = lo + shape[axis] * spacing[axis]
        p, d = ray[axis], ray[axis + 3] - ray[axis]
        if d == 0.0:
            if p < lo or p >= hi:
                return 0
        else:
            a, b = (lo - p) / d, (hi - p) / d
            near, far = (a, b) if a <= b else (b, a)
            enter = enter if enter >= near else near
            exit_at = exit_at if exit_at <= far else far
    if enter >= exit_at:
        return 0

    for axis in range(3):
        d = ray[axis + 3] - ray[axis]
        pos = (ray[axis] + d * enter - corner[axis]) / spacing[axis]
        nearest = round(pos)
        if abs(pos - nearest) < 1e-10:
            pos = nearest
        cell = math.floor(pos) - int(d < 0.0 and pos == nearest)
        index[axis] = 0 if cell < 0 else (shape[axis] - 1 if cell >= shape[axis] else cell)
        step[axis], next_at[axis], stride[axis] = 0, np.inf, np.inf
        if d != 0.0:
            step[axis] = 1 if d > 0.0 else -1
            face = corner[axis] + (index[axis] + int(d > 0.0)) * spacing[axis]
            next_at[axis] = (face - ray[axis]) / d
            stride[axis] = spacing[axis] / abs(d)

    n = 0
    t = enter
    while t < exit_at:
        t1 = exit_at
        for axis in range(3):
            crossing = next_at[axis]
            t1 = crossing if crossing < t1 else t1
        if t1 > t:
            columns[n] = (index[2] * shape[1] + index[1]) * shape[0] + index[0]
            lengths[n] = (t1 - t) * distance
            n += 1
        if t1 >= exit_at - 1e-12:
            break
        for axis in range(3):
            if next_at[axis] <= t1 + 1e-12:
                index[axis] += step[axis]
                next_at[axis] += stride[axis]
                if index[axis] < 0 or index[axis] >= shape[axis]:
                    return n
        t = t1
    return n


@njit(cache=True)
def _trace_3d(ray, shape, spacing, corner, columns, lengths):
    return trace_3d_segments(ray, shape, spacing, corner, columns, lengths,
                             np.empty(3, dtype=np.int64), np.empty(3, dtype=np.int64),
                             np.empty(3), np.empty(3))


@njit(cache=True, parallel=True)
def _trace_block(rays, shape, spacing, corner):
    width = np.sum(shape)
    indices = np.empty((len(rays), width), dtype=np.int32)
    values = np.empty((len(rays), width), dtype=np.float64)
    counts = np.empty(len(rays), dtype=np.int32)
    for row in prange(len(rays)):
        counts[row] = _trace_3d(rays[row], shape, spacing, corner, indices[row], values[row])
    ptr = np.empty(len(rays) + 1, dtype=np.int32)
    ptr[0] = 0
    for row in range(len(counts)):
        ptr[row + 1] = ptr[row] + counts[row]
    packed_indices = np.empty(ptr[-1], dtype=np.int32)
    packed_values = np.empty(ptr[-1], dtype=np.float64)
    for row in prange(len(rays)):
        packed_indices[ptr[row]:ptr[row + 1]] = indices[row, :counts[row]]
        packed_values[ptr[row]:ptr[row + 1]] = values[row, :counts[row]]
    return packed_values, packed_indices, ptr


def ray_matrix(rays, shape_xyz, spacing, corner):
    maximum = get_num_threads()
    active = min(maximum, max(1, len(rays) // 512))
    set_num_threads(active)
    try:
        packed = _trace_block(rays, shape_xyz, spacing, corner)
    finally:
        set_num_threads(maximum)
    return csr_matrix(packed, shape=(len(rays), int(np.prod(shape_xyz))))


def volume_grid(shape, spacing, center):
    shape = tuple(shape)
    spacing, center = np.asarray(spacing, dtype=float), np.asarray(center, dtype=float)
    if (len(shape) != 3 or any(int(n) != n or n < 1 for n in shape)
            or spacing.shape != (3,) or center.shape != (3,)
            or not np.isfinite([spacing, center]).all() or np.any(spacing <= 0)):
        raise ValueError("Enter a positive 3D matrix and voxel spacing and a finite FOV centre")
    shape_xyz = np.asarray(shape[::-1], dtype=np.int64)
    if np.prod(shape_xyz) >= np.iinfo(np.int32).max:
        raise ValueError("The volume exceeds the 3D projector index range")
    return shape_xyz, spacing, center, center - shape_xyz * spacing / 2
