"""Compare the current pipeline with the 86 recorded (teleoperated) episodes.

For every recorded grasp (gripper closing on the table):
  * recorded: the grasp point from the joint states (URDF FK + grasp_offset_tip_mm, base frame) and
    the jaw direction
  * ours: the cube the camera sees in the episode's start frame (same code as run_real.py), and the
    IK plan our planner would make for it
Error = ours - recorded, split into radial (away from the pan axis) and tangential (sideways, +
= robot's left / counter-clockwise) components: a constant radial error points at the grasp offset or
the pan-axis distance, a tangential error growing with distance at the base yaw.

    python scripts/compare_dataset.py        # -> outputs/compare_dataset/{summary.json, errors.png, per_grasp.json}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pickcube.config import load_config  # noqa: E402
from pickcube.kinematics import SO101  # noqa: E402
from pickcube.pipeline import perceive  # noqa: E402
from pickcube.planner import plan_pick_place  # noqa: E402


def main():
    cfg = load_config()
    kin = SO101(cfg)
    frames = ROOT / "data" / "real_frames"
    idx = json.loads((frames / "index.json").read_text())
    out = ROOT / "outputs" / "compare_dataset"
    out.mkdir(parents=True, exist_ok=True)
    eps: dict[int, dict] = {}
    for name, v in idx.items():
        e = eps.setdefault(v["episode"], {"start": None, "grasps": []})
        if v["kind"] == "start":
            e["start"] = (name, v["state"])
        elif v["kind"] == "grasp":
            e["grasps"].append((name, v["state"]))

    rows, skipped = [], {"no_start/markers": 0, "no_cube": 0, "in_air": 0}
    for ep, d in sorted(eps.items()):
        if d["start"] is None:
            skipped["no_start/markers"] += 1
            continue
        img = cv2.imread(str(frames / d["start"][0]))
        per = perceive(img, cfg, kin, d["start"][1], "selfcal")
        if per.error:
            skipped["no_start/markers"] += 1
            continue
        if not per.cubes:
            skipped["no_cube"] += 1
            continue
        for name, st in d["grasps"]:
            q = {k: float(v) for k, v in st.items()}
            g = kin.grasp_point(q)
            if g[2] > 45:  # closed in the air (not on a cube)
                skipped["in_air"] += 1
                continue
            j = int(np.argmin([np.hypot(*(c.xyz[:2] - g[:2])) for c in per.cubes]))
            c = per.cubes[j]
            err = c.xyz[:2] - g[:2]
            u = g[:2] / np.linalg.norm(g[:2])
            t = np.array([-u[1], u[0]])
            jaw = kin.jaw_dir_world_deg(q)
            yaw_err = ((c.yaw_deg - jaw + 45) % 90) - 45
            row = {"episode": ep, "frame": name, "recorded_xy": g[:2].round(1).tolist(), "recorded_z": round(float(g[2]), 1),
                   "ours_xy": c.xyz[:2].round(1).tolist(), "err_mm": round(float(np.hypot(*err)), 1),
                   "radial_mm": round(float(err @ u), 1), "tangential_mm": round(float(err @ t), 1),
                   "dist_mm": round(float(np.hypot(*g[:2])), 1), "yaw_err_deg": round(float(yaw_err), 1),
                   "recorded_gripper": round(q["gripper"], 1)}
            frames_p, info = plan_pick_place(kin, c.xyz, c.yaw_deg, per.place_xy, cfg)
            if frames_p is None:
                row["plan"] = info
            else:
                gq = next(f for f in frames_p if f["_phase"] == "close")
                row["pan_diff_deg"] = round(gq["shoulder_pan.pos"] - q["shoulder_pan"], 1)
            rows.append(row)

    e = np.array([r["err_mm"] for r in rows])
    rad = np.array([r["radial_mm"] for r in rows])
    tan = np.array([r["tangential_mm"] for r in rows])
    dist = np.array([r["dist_mm"] for r in rows])
    yaw = np.array([r["yaw_err_deg"] for r in rows])
    ok = e < 25  # grasps of the cube we matched (others: the operator grasped a moved / different cube)
    A = np.column_stack([np.ones(ok.sum()), dist[ok]])
    tan_fit = np.linalg.lstsq(A, tan[ok], rcond=None)[0]
    summary = {
        "grasps_compared": len(rows), "skipped": skipped,
        "matched_within_25mm": int(ok.sum()),
        "err_mm": {"median": round(float(np.median(e[ok])), 1), "p90": round(float(np.percentile(e[ok], 90)), 1),
                   "max": round(float(e[ok].max()), 1)},
        "radial_mm (ours - recorded, + = ours farther)": {"mean": round(float(rad[ok].mean()), 1), "std": round(float(rad[ok].std()), 1)},
        "tangential_mm (+ = ours to the robot's left)": {"mean": round(float(tan[ok].mean()), 1), "std": round(float(tan[ok].std()), 1),
                                                        "slope_per_100mm": round(float(tan_fit[1] * 100), 2),
                                                        "= yaw_deg": round(float(np.rad2deg(tan_fit[1])), 2)},
        "jaw_vs_cube_yaw_deg": {"median_abs": round(float(np.median(np.abs(yaw[ok]))), 1), "mean": round(float(yaw[ok].mean()), 1)},
        "plan_failed": sum("plan" in r for r in rows),
        "recorded_grasp_z_mm_median": round(float(np.median([r["recorded_z"] for r in rows])), 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    (out / "per_grasp.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(summary, indent=1, ensure_ascii=False))

    # top view: recorded grasp point -> our cube (arrows x3)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for r, k in zip(rows, ok):
        a, b = np.array(r["recorded_xy"]), np.array(r["ours_xy"])
        ax[0].annotate("", xy=a + 3 * (b - a), xytext=a,
                       arrowprops=dict(arrowstyle="->", color="tab:blue" if k else "tab:red", lw=1))
        ax[0].plot(*a, ".", color="k", ms=3)
    ax[0].plot(0, 0, "k+", ms=12)
    ax[0].set_aspect("equal"); ax[0].set_title("recorded grasp -> our cube (arrows x3), base frame mm")
    ax[0].set_xlabel("x (forward)"); ax[0].set_ylabel("y (robot's left)")
    ax[0].autoscale()
    ax[1].scatter(dist[ok], rad[ok], s=8, label="radial")
    ax[1].scatter(dist[ok], tan[ok], s=8, label="tangential")
    ax[1].plot(dist[ok], tan_fit[0] + tan_fit[1] * dist[ok], "C1-", lw=1)
    ax[1].axhline(0, color="k", lw=0.5); ax[1].legend(); ax[1].set_xlabel("distance from pan axis (mm)")
    ax[1].set_ylabel("ours - recorded (mm)"); ax[1].set_title("error components vs distance")
    ax[2].hist(yaw[ok], bins=30); ax[2].set_title("our cube yaw - recorded jaw direction (deg, mod 90)")
    fig.tight_layout()
    fig.savefig(out / "errors.png", dpi=110)
    print("->", out)


if __name__ == "__main__":
    main()
