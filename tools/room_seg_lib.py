"""Reusable watershed-based room segmentation core.

Used by both:
- `tools/p0_room_seg_validation.py` (offline validation on HM3D navmesh)
- `room_seg_node/room_seg_node.py` (online ROS node fed by /grid_map/free)
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


@dataclass
class RoomSegParams:
    meters_per_pixel: float = 0.05
    wall_dilation_m: float = 0.30   # δ
    min_seed_dist_m: float = 1.0    # τ
    seed_abs_m: float = 0.5         # τ_abs
    min_room_area_m2: float = 1.0   # α


def merge_small_regions(labels: np.ndarray, min_pixels: int) -> np.ndarray:
    out = labels.copy()
    changed = True
    while changed:
        changed = False
        ids, counts = np.unique(out[out > 0], return_counts=True)
        small_ids = ids[counts < min_pixels]
        if len(small_ids) == 0:
            break
        for sid in small_ids:
            mask = out == sid
            dilated = binary_dilation(mask, iterations=1)
            border = dilated & ~mask
            neighbours = out[border]
            neighbours = neighbours[(neighbours > 0) & (neighbours != sid)]
            if len(neighbours) == 0:
                continue
            tgt = int(np.bincount(neighbours).argmax())
            out[mask] = tgt
            changed = True
    remap = {0: 0}
    nxt = 1
    for u in np.unique(out):
        if u == 0:
            continue
        remap[int(u)] = nxt
        nxt += 1
    return np.vectorize(remap.get)(out).astype(np.int32)


def segment(free_mask: np.ndarray, params: RoomSegParams):
    """Run RATE-Nav style watershed. Returns (labels, dist, wall_dilated).

    labels : int32, 0 = unassigned/wall, 1..K = room ids
    dist   : float32, distance transform in meters
    wall_dilated : bool, dilated wall mask used internally
    """
    mpp = params.meters_per_pixel
    occ = ~free_mask
    iters = max(1, int(round(params.wall_dilation_m / mpp)))
    wall_dilated = binary_dilation(occ, iterations=iters)

    free_after = (~wall_dilated) & free_mask
    if free_after.sum() < 50:
        free_after = free_mask
        wall_dilated = occ

    dist = distance_transform_edt(free_after).astype(np.float32) * mpp

    min_dist_px = max(1, int(round(params.min_seed_dist_m / mpp)))
    coords = peak_local_max(
        dist,
        min_distance=min_dist_px,
        threshold_abs=params.seed_abs_m,
        exclude_border=False,
    )
    if len(coords) == 0:
        labels = free_after.astype(np.int32)
        return labels, dist, wall_dilated

    markers = np.zeros_like(dist, dtype=np.int32)
    for i, (r, c) in enumerate(coords):
        markers[r, c] = i + 1
    labels = watershed(-dist, markers, mask=free_after)
    labels = merge_small_regions(
        labels, min_pixels=int(round(params.min_room_area_m2 / (mpp * mpp)))
    )
    return labels, dist, wall_dilated


def centroids(labels: np.ndarray) -> list[tuple[int, float, float, int]]:
    """Return [(room_id, mean_row, mean_col, pixel_count), ...] for each room."""
    out = []
    for rid in np.unique(labels):
        if rid == 0:
            continue
        ys, xs = np.where(labels == rid)
        out.append((int(rid), float(ys.mean()), float(xs.mean()), int(len(ys))))
    return out
