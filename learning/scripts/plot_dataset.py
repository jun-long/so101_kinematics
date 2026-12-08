"""Where are the cubes in the generated dataset? Top view (seen from behind the robot: forward = up,
robot's left = left), one square per ~30 mm cell of the task region (marker-center rectangle).

    python scripts/plot_dataset.py [--root data/sim_state_act]  -> outputs/<dataset>_heatmap.png
    python scripts/plot_dataset.py --root data/sim_pick_v3       # v3: the target cube of every pick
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

from state_act.common import decode_cubes  # noqa: E402
from state_act.sim import _to_marker, marker_to_base, red_zone_from_cfg, region_cells  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "sim_state_act"))
    ap.add_argument("--grid-mm", type=float, default=30.0)
    ap.add_argument("--out", default=None, help="default outputs/<dataset folder>_heatmap.png")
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
    args.out = args.out or str(ROOT / "outputs" / f"{root.name}_heatmap.png")
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "cube_true", "observation.environment_state"])
                    for f in sorted(glob.glob(str(root / "data/chunk-*/*.parquet")))])
    first = df[df.frame_index == 0]

    def nearest(xy):  # the cell (marker frame) containing xy
        m = _to_marker(cfg, xy)
        d = [np.abs((m - (a + b) / 2) / ((b - a) / 2)).max() for a, b in cells]
        return int(np.argmin(d))

    pick = len(first["observation.environment_state"].iloc[0]) == 8  # v3: one target cube per episode
    yaw4 = lambda v: float(np.degrees(np.arctan2(v[0], v[1])) / 4)  # noqa: E731  (sin, cos of 4 yaw)
    saved = np.zeros(len(cells))
    yaw_true, yaw_det = [], []
    for t, e in zip(first["cube_true"], first["observation.environment_state"]):
        pairs = [((t[0], t[1], yaw4(t[2:4])), (e[0], e[1], yaw4(e[2:4])))] if pick else zip(decode_cubes(t), decode_cubes(e))
        for ct, cd in pairs:
            saved[nearest(ct)] += 1
            yaw_true.append(ct[2])
            yaw_det.append(cd[2])
    failed = np.zeros(len(cells))
    log = root.parent / f"{root.name}_gen_log.jsonl"
    n_fail = 0
    if log.exists():
        for line in log.read_text().splitlines():
            d = json.loads(line)
            if pick:  # failed picks (the cube did not end in the red zone)
                for sg in d.get("segments", []):
                    if "ok" in sg and not sg["ok"]:
                        n_fail += 1
                        failed[nearest(sg["true"])] += 1
            elif not d["saved"]:
                n_fail += 1
                for c in d["cubes"]:
                    failed[nearest(c)] += 1

    up, right = marker_frame(cfg)
    cell = [np.array([marker_to_base(cfg, q) for q in ([a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]])])
            for a, b in cells]  # cell squares in the base frame
    to_plot = lambda P: np.column_stack([-P[:, 1], P[:, 0]])  # (x fwd, y left) -> plot (left, up)

    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    panels = [(saved, "Blues", f"target cubes of saved episodes ({len(first)} episodes, one pick each)" if pick
               else f"cubes in saved episodes ({int(saved.sum())} cubes, {len(first)} episodes)"),
              (failed, "Oranges", f"failed picks ({n_fail}, not saved)" if pick
               else f"cubes in failed attempts ({n_fail} episodes, not saved)")]
    for a, (val, cmap, title) in zip(ax[:2], panels):
        cm = plt.get_cmap(cmap)
        vmax = max(val.max(), 1)
        for c, v in zip(cell, val):
            a.add_patch(Polygon(to_plot(c), closed=True, fc=cm(0.12 + 0.88 * v / vmax) if v else "#f4f4f4",
                                ec="white", lw=1.5))
        for mid, corners in marker_world_corners(cfg).items():
            a.add_patch(Polygon(to_plot(corners[:, :2]), closed=True, fc="#222", ec="none"))
            m = corners[:, :2].mean(0)
            a.text(-m[1], m[0], f"ID{mid}", color="white", ha="center", va="center", fontsize=8)
        cx, cy, w, h = red_zone_from_cfg(cfg)
        rz = np.array([[-h / 2, -w / 2], [h / 2, -w / 2], [h / 2, w / 2], [-h / 2, w / 2]])
        rz = rz[:, :1] * up + rz[:, 1:] * right + [cx, cy]
        a.add_patch(Polygon(to_plot(rz), closed=True, fc="none", ec="#c62828", lw=2))
        a.text(-cy, cx, "red\nzone", color="#c62828", ha="center", va="center", fontsize=8)
        a.plot(0, 0, "k+", ms=14, mew=2)
        a.text(0, -18, "pan axis", ha="center", va="top", fontsize=8)
        a.set_aspect("equal")
        a.autoscale_view()
        a.set_xlim(-235, 275)
        a.set_ylim(-45, 425)
        a.set_title(title, fontsize=11)
        a.set_xlabel("robot's left  <-  y (mm)  ->  robot's right")
        a.set_ylabel("x forward (mm)")
        a.set_xticks(a.get_xticks())
        a.set_xticklabels([f"{-t + 0:g}" for t in a.get_xticks()])
        a.grid(False)
        sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, vmax))
        fig.colorbar(sm, ax=a, fraction=0.035, pad=0.02, label="cubes per cell")
    bins = np.arange(-45, 46, 5)
    ax[2].hist(yaw_true, bins=bins, color="#9ab8d8", ec="white", label="true yaw")
    ax[2].hist(yaw_det, bins=bins, histtype="step", color="#1f3b63", lw=2, label="detected yaw (env_state)")
    ax[2].set_xlabel("cube yaw in the base frame (deg, mod 90)")
    ax[2].set_ylabel("cubes")
    ax[2].set_title("yaw distribution", fontsize=11)
    ax[2].legend(fontsize=9, frameon=False)
    for s in ("top", "right"):
        ax[2].spines[s].set_visible(False)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"cells {len(cells)}, with a saved cube {int((saved > 0).sum())}, empty {int((saved == 0).sum())};"
          f" per cell min {int(saved.min())} median {int(np.median(saved))} max {int(saved.max())} -> {args.out}")

if __name__ == "__main__":
    main()
