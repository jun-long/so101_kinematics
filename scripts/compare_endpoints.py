"""End-point check against the 86 recorded episodes: forward kinematics (URDF link lengths + joint
angles) of the recorded arm at every grasp and every release, vs the same forward kinematics of the
joint angles our planner would command for that episode.

  grasp   : recorded = FK(joint state when the jaws close on a cube) -> grasp point (cube center)
            ours     = FK(our planned joint angles at the 'close' frame) for the cube seen in the
                       episode's start frame (same perception code as run_real.py)
  release : recorded = FK(joint state just before the jaws open over the red zone) -> held cube center
            ours     = FK(our planned joint angles at the 'release' frame) -> our red-zone slot

Both sides use the same URDF, so the difference is how far our commanded end point is from where the
operator actually put the gripper. Also reported: the raw tool tip (gripper_frame_link, no cube
offset) and the joint angle differences.

    python scripts/compare_endpoints.py [--dataset ~/.cache/huggingface/lerobot/group1/pick_place_P0_backup86]
    -> outputs/compare_endpoints/{summary.json, per_event.json, endpoints.png}
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pickcube.config import load_config  # noqa: E402
from pickcube.kinematics import ARM, SO101  # noqa: E402
from pickcube.pipeline import perceive  # noqa: E402
from pickcube.planner import in_place_zone, place_slots, plan_pick_place  # noqa: E402

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def events(g: np.ndarray):
    """(grasp_i, release_i) pairs from the gripper trace: the jaws close onto something (stop partly
    open), then later open again."""
    out = []
    i = 10
    while i < len(g) - 15:
        if g[i - 10] - g[i] > 6 and abs(g[i + 15] - g[i]) < 1.5 and g[i] > 4:
            held = np.median(g[i:i + 15])
            j = i + 15
            while j < len(g) - 1 and g[j] < held + 5:
                j += 1
            r = max(i + 15, j - 3)  # just before the jaws start to open
            out.append((i, r if j < len(g) - 1 else None))
            i = j + 10
        else:
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="~/.cache/huggingface/lerobot/group1/pick_place_P0_backup86")
    args = ap.parse_args()
    cfg = load_config()
    kin = SO101(cfg)
    held = kin.holding()
    root = Path(args.dataset).expanduser()
    data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data/chunk-*/*.parquet")))])
    frames_dir = ROOT / "data" / "real_frames"
    idx = json.loads((frames_dir / "index.json").read_text())
    start = {v["episode"]: (k, v["state"]) for k, v in idx.items() if v["kind"] == "start"}
    out = ROOT / "outputs" / "compare_endpoints"
    out.mkdir(parents=True, exist_ok=True)

    rows, skipped = [], {"no_start_frame/markers": 0, "grasp_in_air": 0, "no_match": 0, "plan_failed": 0}
    for ep in sorted(data.episode_index.unique()):
        if ep not in start:
            skipped["no_start_frame/markers"] += 1
            continue
        d = data[data.episode_index == ep].sort_values("frame_index")
        S = np.stack(d["observation.state"].values)
        img = cv2.imread(str(frames_dir / start[ep][0]))
        per = perceive(img, cfg, kin, start[ep][1], "selfcal")
        if per.error or not per.cubes:
            skipped["no_start_frame/markers"] += 1
            continue
        slots = place_slots(cfg, per.place_xy)
        for k, (gi, ri) in enumerate(events(S[:, 5])):
            qg = dict(zip(NAMES, map(float, S[gi])))
            rec_g = kin.grasp_point(qg)
            if rec_g[2] > 45:
                skipped["grasp_in_air"] += 1
                continue
            c = min(per.cubes, key=lambda c: np.hypot(*(c.xyz[:2] - rec_g[:2])))
            if np.hypot(*(c.xyz[:2] - rec_g[:2])) > 25:
                skipped["no_match"] += 1
                continue
            row = {"episode": int(ep), "grasp_frame": int(gi), "cube_xy": c.xyz[:2].round(1).tolist()}
            # our plan for this cube, placed in the slot nearest to where the operator put it
            rec_r = held.grasp_point(dict(zip(NAMES, map(float, S[ri])))) if ri is not None else None
            slot = slots[0] if rec_r is None else min(slots, key=lambda s: np.hypot(*(s - rec_r[:2])))
            fr, info = plan_pick_place(kin, c.xyz, c.yaw_deg, slot, cfg)
            if fr is None:
                skipped["plan_failed"] += 1
                continue
            fg = [f for f in fr if f["_phase"] == "close"][-1]
            qo = {j: fg[f"{j}.pos"] for j in ARM + ("gripper",)}
            our_g = kin.grasp_point(qo)
            row["grasp"] = {
                "recorded_xyz": rec_g.round(1).tolist(), "ours_xyz": our_g.round(1).tolist(),
                "diff_xy_mm": round(float(np.hypot(*(our_g[:2] - rec_g[:2]))), 1),
                "diff_z_mm": round(float(our_g[2] - rec_g[2]), 1),
                "ik_check_mm": round(float(np.linalg.norm(our_g - np.r_[c.xyz[:2], cfg["motion"]["grasp_z_mm"]])), 2),
                "tool_tip_diff_mm": round(float(np.linalg.norm(kin._T(qo)[:3, 3] - kin._T(qg)[:3, 3])), 1),
                "joint_diff_deg": {j: round(qo[j] - qg[j], 1) for j in ARM[:4]},
                # the cube is 90-deg symmetric: compare the jaw direction modulo 90
                "jaw_dir_diff_deg": round(float((kin.jaw_dir_world_deg(qo) - kin.jaw_dir_world_deg(qg) + 45) % 90 - 45), 1),
                "recorded_tool_tip_z_mm": round(float(kin._T(qg)[2, 3]), 1),
                "our_tool_tip_z_mm": round(float(kin._T(qo)[2, 3]), 1),
            }
            if rec_r is not None:
                fr_r = [f for f in fr if f["_phase"] == "release"][0]
                qr = {j: fr_r[f"{j}.pos"] for j in ARM + ("gripper",)}
                our_r = held.grasp_point(qr)
                row["release"] = {
                    "recorded_xyz": rec_r.round(1).tolist(), "ours_xyz": our_r.round(1).tolist(),
                    "diff_xy_mm": round(float(np.hypot(*(our_r[:2] - rec_r[:2]))), 1),
                    "recorded_in_red_zone": bool(in_place_zone(cfg, per.place_xy, rec_r)),
                    "ours_in_red_zone": bool(in_place_zone(cfg, per.place_xy, our_r)),
                    "recorded_to_zone_center_mm": round(float(np.hypot(*(rec_r[:2] - per.place_xy))), 1),
                }
            rows.append(row)

    G = [r["grasp"] for r in rows]
    R = [r["release"] for r in rows if "release" in r]
    gxy = np.array([g["diff_xy_mm"] for g in G])
    rxy = np.array([r["diff_xy_mm"] for r in R])

    def stats(a):
        return {"median": round(float(np.median(a)), 1), "p90": round(float(np.percentile(a, 90)), 1),
                "max": round(float(a.max()), 1)}

    summary = {
        "grasps": len(G), "releases": len(R), "skipped": skipped,
        "grasp_end_point_xy_diff_mm": stats(gxy),
        "grasp_within_10mm": f"{int((gxy <= 10).sum())}/{len(G)}",
        "grasp_within_15mm (jaws still close on the cube)": f"{int((gxy <= 15).sum())}/{len(G)}",
        "grasp_height_diff_mm (ours - recorded)": stats(np.array([g["diff_z_mm"] for g in G])),
        "our_ik_end_point_error_mm (FK of our joints vs target)": stats(np.array([g["ik_check_mm"] for g in G])),
        "joint_diff_deg_median_abs": {j: round(float(np.median([abs(g["joint_diff_deg"][j]) for g in G])), 1) for j in ARM[:4]},
        "jaw_direction_diff_deg_median_abs (mod 90)": round(float(np.median([abs(g["jaw_dir_diff_deg"]) for g in G])), 1),
        "tool_tip_z_mm_median (recorded / ours)": [round(float(np.median([g["recorded_tool_tip_z_mm"] for g in G])), 1),
                                                   round(float(np.median([g["our_tool_tip_z_mm"] for g in G])), 1)],
        "release_recorded_z_mm_median": round(float(np.median([r["recorded_xyz"][2] for r in R])), 1),
        "release_end_point_xy_diff_mm (ours = our slot)": stats(rxy),
        "release_recorded_in_red_zone": f"{sum(r['recorded_in_red_zone'] for r in R)}/{len(R)}",
        "release_ours_in_red_zone": f"{sum(r['ours_in_red_zone'] for r in R)}/{len(R)}",
        "release_recorded_to_zone_center_mm": stats(np.array([r["recorded_to_zone_center_mm"] for r in R])),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    (out / "per_event.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(summary, indent=1, ensure_ascii=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    for g in G:
        a, b = np.array(g["recorded_xyz"][:2]), np.array(g["ours_xyz"][:2])
        ax[0].plot([a[0], b[0]], [a[1], b[1]], "-", color="0.6", lw=0.8)
        ax[0].plot(*a, "o", color="tab:blue", ms=3)
        ax[0].plot(*b, "x", color="tab:red", ms=4)
    for r in R:
        a, b = np.array(r["recorded_xyz"][:2]), np.array(r["ours_xyz"][:2])
        ax[0].plot(*a, "o", color="tab:green", ms=3)
        ax[0].plot(*b, "x", color="tab:purple", ms=4)
    ax[0].plot([], [], "o", color="tab:blue", label="recorded grasp (FK)")
    ax[0].plot([], [], "x", color="tab:red", label="our grasp (FK of our joints)")
    ax[0].plot([], [], "o", color="tab:green", label="recorded release (FK)")
    ax[0].plot([], [], "x", color="tab:purple", label="our release = slot")
    ax[0].plot(0, 0, "k+", ms=12)
    ax[0].set_aspect("equal"); ax[0].legend(fontsize=7, loc="lower left")
    ax[0].set_title("end points, base frame (mm)"); ax[0].set_xlabel("x forward"); ax[0].set_ylabel("y robot's left")
    ax[1].hist(gxy, bins=np.arange(0, 31, 1.5), alpha=0.8, label="grasp")
    ax[1].axvline(15, color="k", ls="--", lw=0.8)
    ax[1].set_xlabel("|ours - recorded| in xy (mm)"); ax[1].set_title("grasp end-point difference"); ax[1].legend()
    jd = np.array([[g["joint_diff_deg"][j] for j in ARM[:4]] for g in G])
    ax[2].boxplot(jd, tick_labels=[j.replace("_", "\n") for j in ARM[:4]])
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_title("joint angle: ours - recorded at the grasp (deg)")
    fig.tight_layout()
    fig.savefig(out / "endpoints.png", dpi=110)
    print("->", out)


if __name__ == "__main__":
    main()
