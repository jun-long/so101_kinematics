"""Locate the robot base relative to the markers using recorded episodes.

Every grasp frame gives the fingertip position from URDF forward kinematics (robot base frame);
the start frame of the same episode gives the cube positions from the camera (marker frame).
Fitting the rigid 2D transform between them = where the shoulder_pan axis is on the table.

    python scripts/fit_base_from_dataset.py            # uses data/real_frames (extract_dataset_frames.py)
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pickcube.config import load_config  # noqa: E402
from pickcube.urdf_kin import URDFChain  # noqa: E402
from pickcube.vision import calibrate_view, detect_cubes, detect_markers, detect_red_zone, localize_cube  # noqa: E402


def marker_frame_cfg(cfg):
    """Same config but marker centers expressed in the marker frame (ID3 top-left corner = origin,
    x = away from the robot, y = robot's left), from config['markers']['layout_mm']."""
    c = copy.deepcopy(cfg)
    s = cfg["markers"]["size_mm"]
    c["markers"]["centers_mm"] = {k: [v[0] + s / 2, v[1] + s / 2, 0.0] for k, v in cfg["markers"]["layout_mm"].items()}
    return c


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix-axis", default=None, help="x,y: hold the pan axis at this marker-frame position "
                    "(mm) and fit only yaw + grasp offset")
    ap.add_argument("--out", default=str(ROOT / "calib" / "base_fit.json"))
    args = ap.parse_args()
    fixed = None if args.fix_axis is None else np.array([float(v) for v in args.fix_axis.split(",")])
    cfg = load_config()
    mcfg = marker_frame_cfg(cfg)
    frames = ROOT / "data" / "real_frames"
    idx = json.loads((frames / "index.json").read_text())
    chain = URDFChain()
    pan_axis = chain.fk({}, "shoulder_link")[:3, 3] * 1000  # pan axis in base_link (mm)
    pan_axis[2] = 0.0  # base_link z=0 is the table

    by_ep: dict[int, dict] = {}
    for name, v in idx.items():
        by_ep.setdefault(v["episode"], {"start": None, "grasps": []})
        if v["kind"] == "start":
            by_ep[v["episode"]]["start"] = name
        else:
            by_ep[v["episode"]]["grasps"].append(v["state"])

    cubes_m, tips_b, reds = [], [], []
    for ep, d in sorted(by_ep.items()):
        if d["start"] is None or not d["grasps"]:
            continue
        img = cv2.imread(str(frames / d["start"]))
        mk = detect_markers(img, mcfg)
        if len(mk) < 4:
            continue
        calib = calibrate_view(mk, mcfg, "selfcal", (img.shape[1], img.shape[0]))
        rz = detect_red_zone(img, calib, cfg["place"]["center_marker_mm"], 120.0)
        excl = []
        if rz is not None:
            reds.append(rz[0][:2])
            c = rz[1].mean(0)
            excl = [(rz[1] - c) * 1.25 + c]
        dets, _, _ = detect_cubes(img, calib, mcfg, excl)
        cubes = [localize_cube(dd, calib, mcfg, img.shape).xyz[:2] for dd in dets]
        if not cubes:
            continue
        for st in d["grasps"]:
            T = chain.fk(st)
            T[:3, 3] = T[:3, 3] * 1000 - pan_axis
            if T[2, 3] > 30:  # gripper closed in the air, not on a cube
                continue
            cubes_m.append(np.array(cubes))
            tips_b.append(T)

    # model: marker = R(th) @ base_xy + t ; ICP over "which cube was grasped"
    def apply(p, T):
        """p = [tx, ty, yaw, ox, oy]: grasp point = tip frame origin + (ox, oy) in the tip frame."""
        if fixed is not None:
            p = np.r_[fixed, p[2:]]
        xy = (T @ np.array([p[3], p[4], 0.0, 1.0]))[:2]
        c, s = np.cos(p[2]), np.sin(p[2])
        return np.array([[c, -s], [s, c]]) @ xy + p[:2]

    s = cfg["markers"]["size_mm"]
    p = np.array([s, cfg["markers"]["layout_mm"]["2"][1] - 205.0, 0.0, 0.0, 0.0])  # user's measurement as start
    for _ in range(10):
        pairs = []
        for cubes, tip in zip(cubes_m, tips_b):
            q = apply(p, tip)
            j = int(np.argmin(np.linalg.norm(cubes - q, axis=1)))
            pairs.append((tip, cubes[j]))

        def resid(pp):
            return np.concatenate([apply(pp, a) - b for a, b in pairs])

        p = least_squares(resid, p, loss="soft_l1", f_scale=10.0).x
    r = resid(p).reshape(-1, 2)
    e = np.linalg.norm(r, axis=1)
    keep = e < 25
    p = least_squares(lambda pp: np.concatenate([apply(pp, a) - b for (a, b), k in zip(pairs, keep) if k]), p).x
    e = np.linalg.norm(np.array([apply(p, a) - b for a, b in pairs]), axis=1)
    tip_z = np.array([t[2, 3] for t in tips_b])
    out = {
        "pan_axis_in_marker_frame_mm": p[:2].round(1).tolist(),
        "base_yaw_deg": float(np.rad2deg(p[2]).round(2)),
        "grasp_point_offset_in_tip_frame_mm": p[3:5].round(1).tolist(),
        "n_grasps": len(pairs), "inliers": int((e < 25).sum()),
        "residual_mm_median": float(np.median(e)), "residual_mm_p90": float(np.percentile(e, 90)),
        "grasp_tip_z_mm_median": float(np.median(tip_z)),
        "red_zone_center_marker_frame_mm": np.median(reds, axis=0).round(1).tolist() if reds else None,
    }
    if fixed is not None:
        out["pan_axis_in_marker_frame_mm"] = fixed.tolist()
        out["pan_axis_fixed"] = True
    print(json.dumps(out, indent=1))
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
