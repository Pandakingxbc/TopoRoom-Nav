"""Phase 0 — Room Segmentation Validation (RATE-Nav style watershed).

Goal: validate that watershed produces sensible room segmentation on HM3D val
scenes. Outputs 4-panel PNGs for human review. This is the go/no-go decision
gate per CODER_PLAN.md Phase 0.

Pipeline per CODER_PLAN.md §5:
  free mask  → wall dilation → distance transform → peak_local_max seeds
             → watershed → small-region merge → colored labels

For HM3D the only height info we have via PathFinder is the navmesh slice
itself. We approximate "walls + outdoors" as everything NOT navigable inside
the scene bounding box, then dilate those occupied pixels to thicken thin
walls before the distance transform.

Run: cd /home/yangz/Nav/CAC/ApexNav && python tools/p0_room_seg_validation.py
"""

from __future__ import annotations
import os
import time
from pathlib import Path

import numpy as np
import habitat_sim
from scipy.ndimage import binary_dilation, distance_transform_edt, label as cc_label
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

# --- Config ---------------------------------------------------------------
SCENE_ROOT = Path("/home/yangz/Nav/CAC/ApexNav/data/scene_datasets/hm3d/val")
OUT_DIR = Path("/home/yangz/Nav/CAC/ApexNav/tools/p0_outputs")
NUM_SCENES = 5
METERS_PER_PIXEL = 0.05
WALL_DILATION_M = 0.30   # δ in plan
MIN_SEED_DIST_M = 1.0    # τ in plan
SEED_ABS_M = 0.5         # τ_abs in plan
MIN_ROOM_AREA_M2 = 1.0   # α in plan


# --- Helpers --------------------------------------------------------------
def pick_largest_floor(pf: habitat_sim.PathFinder, mpp: float) -> tuple[np.ndarray, float]:
    """Sweep heights, return the topdown view with the largest navigable area
    plus the height at which it was sampled."""
    lower, upper = pf.get_bounds()
    y_min, y_max = float(lower[1]), float(upper[1])
    # Sample every 0.5 m within scene vertical extent (clip to plausible floors).
    heights = np.arange(y_min + 0.05, y_max, 0.5)
    best_view, best_h, best_area = None, y_min, -1
    for h in heights:
        v = pf.get_topdown_view(meters_per_pixel=mpp, height=float(h))
        a = int(v.sum())
        if a > best_area:
            best_area, best_view, best_h = a, v, float(h)
    return best_view, best_h


def watershed_room_seg(free_mask: np.ndarray, mpp: float):
    """Run the RATE-Nav style watershed pipeline. Returns (wall_dilated, dist,
    labels) for visualization."""
    occ = ~free_mask  # everything not navigable (walls + outdoors + holes)
    # Dilate walls to thicken thin partitions so the watershed seeds in
    # different rooms are not merged.
    iters = max(1, int(round(WALL_DILATION_M / mpp)))
    wall_dilated = binary_dilation(occ, iterations=iters)

    # Free mask after wall dilation: this is what watershed gets to label.
    free_after = (~wall_dilated) & free_mask
    if free_after.sum() < 50:
        # Wall dilation ate everything; fall back to original free mask.
        free_after = free_mask
        wall_dilated = occ

    # Distance transform on free space.
    dist = distance_transform_edt(free_after).astype(np.float32) * mpp  # in meters

    # Local maxima seeds.
    min_dist_px = max(1, int(round(MIN_SEED_DIST_M / mpp)))
    coords = peak_local_max(
        dist,
        min_distance=min_dist_px,
        threshold_abs=SEED_ABS_M,
        exclude_border=False,
    )
    if len(coords) == 0:
        # Degenerate scene → single room.
        labels = free_after.astype(np.int32)
        return wall_dilated, dist, labels

    markers = np.zeros_like(dist, dtype=np.int32)
    for i, (r, c) in enumerate(coords):
        markers[r, c] = i + 1

    labels = watershed(-dist, markers, mask=free_after)
    labels = merge_small_regions(labels, min_pixels=int(round(MIN_ROOM_AREA_M2 / (mpp * mpp))))
    return wall_dilated, dist, labels


def merge_small_regions(labels: np.ndarray, min_pixels: int) -> np.ndarray:
    """Merge labelled regions smaller than `min_pixels` into the largest
    neighbouring region. Returns relabelled array starting at 1."""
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
            # Boundary of mask, find adjacent labels.
            dilated = binary_dilation(mask, iterations=1)
            border = dilated & ~mask
            neighbours = out[border]
            neighbours = neighbours[(neighbours > 0) & (neighbours != sid)]
            if len(neighbours) == 0:
                continue  # isolated region; leave as is
            tgt = int(np.bincount(neighbours).argmax())
            out[mask] = tgt
            changed = True
    # Relabel contiguous 1..K.
    remap = {0: 0}
    nxt = 1
    for u in np.unique(out):
        if u == 0:
            continue
        remap[int(u)] = nxt
        nxt += 1
    return np.vectorize(remap.get)(out).astype(np.int32)


def render_panel(scene_id: str, view: np.ndarray, wall_dil: np.ndarray,
                 dist: np.ndarray, labels: np.ndarray, height: float,
                 out_path: Path, elapsed_ms: float) -> None:
    """4-panel visualization: navmesh / dilated walls / distance / labels."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(view, cmap="gray", origin="lower")
    axes[0].set_title(f"Navmesh free space\n(scene={scene_id}, h={height:.2f}m)")
    axes[1].imshow(wall_dil, cmap="gray_r", origin="lower")
    axes[1].set_title(f"Dilated walls (δ={WALL_DILATION_M}m)")
    axes[2].imshow(dist, cmap="magma", origin="lower")
    axes[2].set_title("Distance transform (m)")

    # Colorful room labels.
    n_rooms = int(labels.max())
    rng = np.random.default_rng(0)
    base = plt.get_cmap("tab20")(np.linspace(0, 1, max(n_rooms, 1)))
    rng.shuffle(base)
    cmap = mcolors.ListedColormap(np.vstack([[0, 0, 0, 1], base]))
    axes[3].imshow(labels, cmap=cmap, origin="lower", vmin=0, vmax=max(n_rooms, 1))
    axes[3].set_title(f"Rooms = {n_rooms} | {elapsed_ms:.0f} ms")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --- Main -----------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenes = sorted(SCENE_ROOT.iterdir())[:NUM_SCENES]
    print(f"[p0] picked {len(scenes)} scenes from {SCENE_ROOT}")

    summary = []
    for i, scene_dir in enumerate(scenes):
        scene_id = scene_dir.name
        navmesh = next(scene_dir.glob("*.basis.navmesh"), None)
        if navmesh is None:
            print(f"[p0]  {scene_id}: no navmesh, skipping")
            continue

        pf = habitat_sim.PathFinder()
        if not pf.load_nav_mesh(str(navmesh)):
            print(f"[p0]  {scene_id}: failed to load navmesh")
            continue

        view, h = pick_largest_floor(pf, METERS_PER_PIXEL)
        t0 = time.perf_counter()
        wall_dil, dist, labels = watershed_room_seg(view, METERS_PER_PIXEL)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        n_rooms = int(labels.max())
        free_m2 = float(view.sum()) * METERS_PER_PIXEL * METERS_PER_PIXEL
        out_path = OUT_DIR / f"scene_{i}_{scene_id}.png"
        render_panel(scene_id, view, wall_dil, dist, labels, h, out_path, elapsed_ms)

        print(f"[p0]  scene_{i}={scene_id}: free={free_m2:.1f} m², "
              f"rooms={n_rooms}, t={elapsed_ms:.0f} ms → {out_path.name}")
        summary.append((scene_id, free_m2, n_rooms, elapsed_ms))

    print("\n[p0] === summary ===")
    print(f"{'scene':30s} {'free(m²)':>10s} {'rooms':>7s} {'time(ms)':>10s}")
    for s in summary:
        print(f"{s[0]:30s} {s[1]:>10.1f} {s[2]:>7d} {s[3]:>10.0f}")
    # Pass / fail per plan: ≥3 of 5 give ≥3 rooms; latency < 200ms.
    ok_rooms = sum(1 for _, _, n, _ in summary if n >= 3)
    ok_lat = all(t < 200 for _, _, _, t in summary)
    print(f"\n[p0] verdict: rooms≥3 in {ok_rooms}/{len(summary)} scenes "
          f"(plan threshold 3); latency<200ms: {ok_lat}")
    if ok_rooms >= 3 and ok_lat:
        print("[p0] ✅ Phase 0 verdict: GO (proceed to Phase 1/2)")
    else:
        print("[p0] ⚠️  Phase 0 verdict: marginal — review PNGs before continuing")


if __name__ == "__main__":
    main()
