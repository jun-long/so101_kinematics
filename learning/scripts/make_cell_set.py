"""A fixed validation set with one cube in every heatmap cell (region_cells, ~30 mm), two cubes per
trial (the last trial has one when the count is odd). The yaw of each cube is the middle of the largest
gap between the training yaws of the dataset in that cell (yaw folded to -45..45, as the policy sees it),
so it is a yaw the dataset does not contain, between demonstrated ones.

Each cube must be clear of the arm at rest (no contact, does not move when the episode starts) and be
found by the perception (not masked as arm); each trial's camera sees all its cubes. A cell where no
such point is found is left out (and listed).

    python scripts/make_cell_set.py --dataset sim_pick_v6                # -> data/cell_layouts_v6.json
    python scripts/eval_pick_policy.py <model> --layouts data/cell_layouts_v6.json --trials 0
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from pickcube.config import load_config  # noqa: E402
from state_act.sim import RecEpisode, _to_marker, in_region, marker_to_base, perceive, pick_camera, region_cells  # noqa: E402


def dataset_cubes(ds: Path) -> np.ndarray:
    """(x, y, yaw) of the target cube at the first frame of every episode, yaw folded to -45..45."""
    import pyarrow.parquet as pq

    rows = []
    for f in sorted(glob.glob(str(ds / "data" / "**" / "*.parquet"), recursive=True)):
        t = pq.read_table(f, columns=["observation.environment_state", "frame_index"]).to_pandas()
        rows += [np.asarray(v) for v in t[t.frame_index == 0]["observation.environment_state"]]
    e = np.array(rows)
    return np.c_[e[:, :2], np.degrees(np.arctan2(e[:, 2], e[:, 3])) / 4]


def gap_yaw(yaws: np.ndarray, rng) -> tuple[float, float]:
    """Middle of the largest gap on the 90-degree circle; (yaw, distance to the nearest training yaw)."""
    if len(yaws) < 2:
        return float(rng.uniform(-45, 45)), float("nan")
    y = np.sort(yaws)
    gaps = np.diff(np.r_[y, y[0] + 90])
    k = int(np.argmax(gaps))
    mid = (y[k] + gaps[k] / 2 + 45) % 90 - 45
    return float(mid), float(gaps[k] / 2)


def check(cfg, cubes, cam_seed) -> str:
    """'' if every cube stays where it was put (no contact with the arm) and the perception finds every
    cube with this camera; else 'moved' or 'not seen'."""
    ep = RecEpisode(cfg, [tuple(c) for c in cubes], pick_camera(cfg, np.random.default_rng(cam_seed)))
    try:
        ep.hold(0.5)
        for (p, _, _), c in zip(ep.cube_poses(), cubes):
            if np.hypot(p[0] - c[0], p[1] - c[1]) > 2.0 or abs(p[2] - cfg["cube"]["size_mm"] / 2) > 2.0:
                return "moved"
        per = perceive(ep.camera_image(), cfg, ep.kin, ep.state(), "selfcal")
        if per.error or not all(any(np.hypot(*(d.xyz[:2] - np.asarray(c[:2]))) < 15 for d in per.cubes) for c in cubes):
            return "not seen"
        return ""
    finally:
        ep.close()


def allowed_points(cfg, a, b, n=25):
    """Base-frame points on an n x n grid of the cell (marker frame) where a cube center may be."""
    g = [marker_to_base(cfg, a + (b - a) * [u, v]) for u in np.linspace(0.02, 0.98, n) for v in np.linspace(0.02, 0.98, n)]
    return [p for p in g if in_region(cfg, p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sim_pick_v6", help="data/<dataset> (+ data/<dataset>_project.json)")
    ap.add_argument("--grid-mm", type=float, default=30.0)
    ap.add_argument("--min-gap", type=float, default=60.0, help="mm between the two cubes of a trial")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tries", type=int, default=8, help="random allowed points tried per cell")
    ap.add_argument("--cams", type=int, default=3, help="random cameras tried per point")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = ROOT / "data"
    cfg = load_config(str(data / f"{args.dataset}_project.json"))
    rng = np.random.default_rng(args.seed)
    cells = region_cells(cfg, args.grid_mm)
    train = dataset_cubes(data / args.dataset)
    tm = np.array([_to_marker(cfg, p) for p in train[:, :2]])

    cubes, skipped = [], []
    for i, (a, b) in enumerate(cells):
        inside = np.all((tm >= a) & (tm < b), 1)
        yaw, dist = gap_yaw(train[inside, 2], rng)
        pts = allowed_points(cfg, a, b)
        why = "no allowed point" if not pts else ""
        for _ in range(args.tries if pts else 0):
            p = pts[rng.integers(len(pts))]
            cube = (round(float(p[0]), 1), round(float(p[1]), 1), round(yaw, 1))
            # a few cameras: a cube is only rejected for "not seen" if no camera sees it
            why = next((r for r in (check(cfg, [cube], int(rng.integers(1 << 30))) for _ in range(args.cams)) if r == ""), "moved or not seen")
            if why == "":
                cubes.append({"cell": i, "cube": cube, "train_in_cell": int(inside.sum()), "yaw_gap_half": round(dist, 2)})
                break
        if why:
            c = marker_to_base(cfg, (a + b) / 2)
            skipped.append({"cell": i, "center_base": np.round(c, 1).tolist(), "why": why,
                            "marker_lo": np.round(a, 1).tolist(), "marker_hi": np.round(b, 1).tolist()})
        print(f"cell {i + 1}/{len(cells)}: {'ok ' + str(cubes[-1]['cube']) if cubes and cubes[-1]['cell'] == i else 'SKIPPED'}", flush=True)

    # pair the cubes: random order, each with the next one that is far enough away
    order = list(rng.permutation(len(cubes)))
    layouts = []
    while order:
        a = order.pop(0)
        j = next((k for k, b in enumerate(order)
                  if np.hypot(cubes[a]["cube"][0] - cubes[b]["cube"][0], cubes[a]["cube"][1] - cubes[b]["cube"][1]) >= args.min_gap), None)
        group = [a] if j is None else [a, order.pop(j)]
        cs = [list(cubes[g]["cube"]) for g in group]
        seed = next((sd for sd in (int(rng.integers(1 << 30)) for _ in range(40)) if check(cfg, cs, sd) == ""), None)
        if seed is None:
            raise SystemExit(f"no camera sees both cubes {cs}")
        layouts.append({"id": f"cells_{'_'.join(str(cubes[g]['cell']) for g in group)}",
                        "cubes": cs, "cells": [cubes[g]["cell"] for g in group], "seed": seed})
    layouts.sort(key=lambda L: -len(L["cubes"]))  # the single-cube trial last

    half = np.array([c["yaw_gap_half"] for c in cubes], float)
    out = Path(args.out or data / f"cell_layouts_{args.dataset.replace('sim_pick_', '')}.json")
    out.write_text(json.dumps({"dataset": args.dataset, "grid_mm": args.grid_mm, "cells": len(cells),
                               "cubes": cubes, "skipped_cells": skipped, "layouts": layouts}, indent=1))
    for s_ in skipped:
        print(f"left out: cell {s_['cell']} around base {s_['center_base']}: {s_['why']}")
    print(f"\n{len(cells)} cells: {len(cubes)} cubes, {len(skipped)} cells left out; "
          f"{len(layouts)} trials ({sum(len(L['cubes']) == 2 for L in layouts)} x 2 cubes, "
          f"{sum(len(L['cubes']) == 1 for L in layouts)} x 1); unseen yaw is {np.nanmedian(half):.1f} deg (median, "
          f"max {np.nanmax(half):.1f}) from the nearest training yaw in its cell -> {out}")


if __name__ == "__main__":
    main()
