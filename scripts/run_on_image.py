"""Run the vision + IK pipeline on a real 640x480 photo.

    # 1) record the basic view (no cubes needed)
    python scripts/run_on_image.py figures/reference.png --save-basic
    # 2) any later photo (camera may have moved): cubes -> base frame -> IK plan
    python scripts/run_on_image.py some_photo.png --method homography   # or selfcal / dlt / auto
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pickcube.config import load_config, marker_to_base  # noqa: E402
from pickcube.kinematics import SO101  # noqa: E402
from pickcube.planner import plan_pick_place  # noqa: E402
from pickcube.vision import (  # noqa: E402
    ViewCalib, calibrate_view, detect_cubes, detect_markers, detect_red_zone, homography_new_to_basic,
    localize_cube, robot_mask_px,
)
from scripts.sim_run import draw_overlay  # noqa: E402

BASIC = ROOT / "calib" / "basic.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--config", default=None)
    ap.add_argument("--method", default="auto", choices=["auto", "homography", "selfcal", "dlt"])
    ap.add_argument("--save-basic", action="store_true")
    ap.add_argument("--state", default=None, help="joint state JSON of the arm in the photo (default: robot.rest_q, "
                    "or the entry of data/real_frames/index.json for extracted frames)")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "real"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"cannot read {args.image}")
    if img.shape[:2] != (480, 640):
        print(f"warning: image is {img.shape[1]}x{img.shape[0]}, expected 640x480")
    mk = detect_markers(img, cfg)
    print("markers:", {k: np.round(v.mean(0), 1).tolist() for k, v in sorted(mk.items())})

    method = args.method
    if method == "homography" and BASIC.exists() and not args.save_basic:
        basic = json.loads(BASIC.read_text())
        bmk = {int(k): np.array(v) for k, v in basic["markers_px"].items()}
        H0b = np.array(basic["calib"]["H0_world_to_px"])
        H_px_to_world = np.linalg.inv(H0b) @ homography_new_to_basic(mk, bmk)
        calib = ViewCalib("homography", np.linalg.inv(H_px_to_world))
        print("using basic.json chain: new px -> basic px -> world")
    else:
        calib = calibrate_view(mk, cfg, method, (img.shape[1], img.shape[0]))
    print(f"calibration: {calib.method}  reprojection {calib.reproj_px:.2f}px  {calib.info}")

    rz = detect_red_zone(img, calib, marker_to_base(cfg, cfg["place"]["center_marker_mm"]) if "pan_axis_in_marker_mm" in cfg["markers"] else None)
    if rz is not None:
        print("red zone center (mm):", np.round(rz[0][:2], 1).tolist())
    excl = []
    if rz is not None:
        c = rz[1].mean(0)
        excl = [(rz[1] - c) * 1.25 + c]
    kin = SO101(cfg)
    q = cfg["robot"]["rest_q"]
    idx_file = ROOT / "data" / "real_frames" / "index.json"
    if args.state:
        q = json.loads(Path(args.state).read_text())
    elif idx_file.exists() and Path(args.image).name in (ix := json.loads(idx_file.read_text())):
        q = ix[Path(args.image).name]["state"]
    if calib.P is not None:
        excl += robot_mask_px(kin, q, calib)
    dets, binm, thr = detect_cubes(img, calib, cfg, excl)
    for d in dets:
        localize_cube(d, calib, cfg, img.shape)
        print(f"cube at ({d.xyz[0]:.1f}, {d.xyz[1]:.1f}) mm  yaw {d.yaw_deg:.0f} deg  area {d.area_px:.0f}px")
    print(f"threshold gray < {thr:.0f}, {len(dets)} cube(s)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    overlay = draw_overlay(img, calib, mk, dets, rz, cfg)
    cv2.imwrite(str(out / f"{stem}_binary.png"), binm)

    if args.save_basic:
        BASIC.parent.mkdir(exist_ok=True)
        BASIC.write_text(json.dumps({
            "image": str(args.image), "image_size": [img.shape[1], img.shape[0]],
            "markers_px": {str(k): v.tolist() for k, v in mk.items()}, "calib": calib.to_dict(),
            "red_zone_center_mm": None if rz is None else rz[0].tolist(),
        }, indent=1))
        print("saved", BASIC)

    place = rz[0][:2] if rz is not None else marker_to_base(cfg, cfg["place"]["center_marker_mm"])
    for d in dets:
        frames, info = plan_pick_place(kin, d.xyz, d.yaw_deg, place, cfg)
        print("plan:", info if frames is not None else f"FAILED {info}")
        if frames is not None and calib.P is not None:  # draw the arm at the grasp moment
            g = next(f for f in frames if f["_phase"] == "close")
            qg = {k[:-4]: v for k, v in g.items() if k.endswith(".pos")}
            fp = kin.fk_points(qg)
            uv = calib.world_to_px(np.vstack([fp["chain"], fp["tip"]]))
            for a_, b_ in zip(uv[:-1], uv[1:]):
                cv2.line(overlay, tuple(a_.astype(int)), tuple(b_.astype(int)), (0, 200, 0), 2)
            cv2.circle(overlay, tuple(uv[-1].astype(int)), 5, (0, 200, 0), 2)
        if frames is not None:
            (out / f"{stem}_traj_{d.xyz[0]:.0f}_{d.xyz[1]:.0f}.json").write_text(
                json.dumps({"fps": cfg["motion"]["fps"], "frames": frames}))
    cv2.imwrite(str(out / f"{stem}_overlay.png"), overlay)
    print("outputs ->", out)


if __name__ == "__main__":
    main()
