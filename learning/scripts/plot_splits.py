"""Where are the target cubes of the training episodes, the held-out validation episodes
(lerobot-train --dataset.eval_split: the last N% of the episodes) and the fixed sim validation
layouts (validate_checkpoints.py --seed / --trials)? Same top view and cells as plot_dataset.py.

    python scripts/plot_splits.py                         # data/sim_pick_v3, eval_split 0.1, seed 2024, 40 trials
    -> outputs/<dataset>_splits.png
"""

from __future__ import annotations

import argparse
import glob
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from state_act.sim import _to_marker, marker_to_base, pick_camera, red_zone_from_cfg, region_cells, sample_region  # noqa: E402


def sim_layouts(cfg, seed, trials):
    """The validation layouts: same draws as eval_sim_policy.py / eval_pick_policy.py."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(trials):
        n = int(rng.integers(1, 3))
        cubes = [(x, y, float(rng.uniform(-45, 45))) for x, y in sample_region(cfg, rng, n, min_gap=60.0)]
        pick_camera(cfg, rng)
        out.append(cubes)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "data" / "sim_pick_v3"))
    ap.add_argument("--eval-split", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--grid-mm", type=float, default=30.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.patches import Polygon
    from pickcube.config import load_config
    from pickcube.vision import marker_frame, marker_world_corners

    from state_act.common import dataset_settings

    cfg = load_config(dataset_settings(args.root))
    cells = region_cells(cfg, args.grid_mm)
    root = Path(args.root)
    out = Path(args.out or ROOT / "outputs" / f"{root.name}_splits.png")

    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "cube_true"])
                    for f in sorted(glob.glob(str(root / "data/chunk-*/*.parquet")))])
    first = df[df.frame_index == 0].sort_values("episode_index")
    n_ep = len(first)
    n_eval = math.ceil(n_ep * args.eval_split)  # lerobot: the last ceil(n * eval_split) episodes
    xy = np.stack(first["cube_true"].values)[:, :2]
    is_eval = first["episode_index"].to_numpy() >= n_ep - n_eval

    def cell_of(p):
        m = _to_marker(cfg, p)
        return int(np.argmin([np.abs((m - (a + b) / 2) / ((b - a) / 2)).max() for a, b in cells]))

    def counts(P):
        c = np.zeros(len(cells))
        for p in P:
            c[cell_of(p)] += 1
        return c

    layouts = sim_layouts(cfg, args.seed, args.trials)
    sim_xy = np.array([c[:2] for L in layouts for c in L])
    n_cubes = np.array([len(L) for L in layouts])

    panels = [
        (counts(xy[~is_eval]), "Blues", f"training episodes ({(~is_eval).sum()}, target cube)", None),
        (counts(xy[is_eval]), "Greens", f"validation episodes ({is_eval.sum()}, last {args.eval_split:.0%}: eval_loss)", None),
        (counts(sim_xy), "Purples", f"sim validation layouts ({args.trials}, seed {args.seed}: "
                                    f"{(n_cubes == 1).sum()} x 1 cube, {(n_cubes == 2).sum()} x 2 = {len(sim_xy)} cubes)", layouts),
    ]

    up, right = marker_frame(cfg)
    sq = [np.array([marker_to_base(cfg, q) for q in ([a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]])]) for a, b in cells]
    P = lambda A: np.column_stack([-A[:, 1], A[:, 0]])  # noqa: E731  (x fwd, y left) -> (left, up)

    fig, ax = plt.subplots(1, 3, figsize=(19, 6.2))
    for a, (val, cmap, title, lay) in zip(ax, panels):
        cm = plt.get_cmap(cmap)
        vmax = max(val.max(), 1)
        for c, v in zip(sq, val):
            a.add_patch(Polygon(P(c), closed=True, fc=cm(0.12 + 0.88 * v / vmax) if v else "#f4f4f4", ec="white", lw=1.5))
        for mid, corners in marker_world_corners(cfg).items():
            a.add_patch(Polygon(P(corners[:, :2]), closed=True, fc="#222", ec="none"))
            m = corners[:, :2].mean(0)
            a.text(-m[1], m[0], f"ID{mid}", color="white", ha="center", va="center", fontsize=8)
        cx, cy, w, h = red_zone_from_cfg(cfg)
        rz = np.array([[-h / 2, -w / 2], [h / 2, -w / 2], [h / 2, w / 2], [-h / 2, w / 2]])
        rz = rz[:, :1] * up + rz[:, 1:] * right + [cx, cy]
        a.add_patch(Polygon(P(rz), closed=True, fc="none", ec="#c62828", lw=2))
        a.text(-cy, cx, "red\nzone", color="#c62828", ha="center", va="center", fontsize=8)
        a.plot(0, 0, "k+", ms=14, mew=2)
        a.text(0, -18, "pan axis", ha="center", va="top", fontsize=8)
        if lay is not None:  # the actual cube positions; 2-cube layouts joined by a line
            for L in lay:
                q = np.array([c[:2] for c in L])
                if len(q) == 2:
                    a.plot(-q[:, 1], q[:, 0], color="#555", lw=0.8, alpha=0.6, zorder=3)
                a.scatter(-q[:, 1], q[:, 0], s=34, c="#e65100" if len(q) == 1 else "#1b1b1b", ec="white", lw=0.8, zorder=4)
            a.scatter([], [], s=34, c="#e65100", ec="white", label="1-cube layout")
            a.scatter([], [], s=34, c="#1b1b1b", ec="white", label="2-cube layout (joined)")
            a.legend(loc="lower left", fontsize=8, frameon=True)
        a.set_aspect("equal")
        a.set_xlim(-235, 275)
        a.set_ylim(-45, 425)
        a.set_title(title, fontsize=10)
        a.set_xlabel("robot's left  <-  y (mm)  ->  robot's right")
        a.set_ylabel("x forward (mm)")
        a.set_xticks(a.get_xticks())
        a.set_xticklabels([f"{-t + 0:g}" for t in a.get_xticks()])
        sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, vmax))
        fig.colorbar(sm, ax=a, fraction=0.035, pad=0.02, label="cubes per cell")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    cov = [(v > 0).sum() for v, *_ in panels]
    print(f"cells with cubes: train {cov[0]}, validation {cov[1]}, sim layouts {cov[2]} of {len(cells)} -> {out}")


if __name__ == "__main__":
    main()
