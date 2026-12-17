"""Camera calibration of a run_real_policy video (run.mp4), intrinsics-free.

The camera does not move during a run, so the ArUco corners are pooled over every frame where all
markers are visible (median per corner, which removes noise and frames where the arm covers part of
a marker) and one projection matrix P (world mm -> pixel) is fitted with the "selfcal" method.
Per-frame fits are also made to check that the camera did not move.

Writes <run>/camera_calib.json and <run>/calib_check.png (marker corners, work area, red zone and
the arm's joint chain at the first frame, projected with P).

    python scripts/calib_video.py outputs/run_real_policy/final20/20261217_115928
    python scripts/calib_video.py outputs/run_real_policy/final20/20261217_115928 --to-p0   # + video in the P0 view
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pickcube.config import load_config  # noqa: E402
from pickcube.kinematics import SO101  # noqa: E402
from pickcube.vision import calibrate_view, detect_markers, marker_frame, work_polygon_world  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run folder with run.mp4 (and log.json, seg1_traj.json)")
    ap.add_argument("--step", type=int, default=1, help="use every n-th frame")
    ap.add_argument("--to-p0", nargs="?", const=str(ROOT / "outputs/align_camera/pick_place_P0_backup86_reference.png"),
                    default=None, metavar="REFERENCE",
                    help="also warp the video into the P0 view (table-plane homography from the markers): "
                         "<run>/run_p0.mp4 and <run>/p0_check.png. Default reference: the P0 dataset view")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = load_config()
    ids = sorted(int(k) for k in cfg["markers"]["centers_mm"])

    cap = cv2.VideoCapture(str(run / "run.mp4"))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    corners = {i: [] for i in ids}
    per_frame, seen, first = [], 0, None
    for k in range(n_frames):
        ok, img = cap.read()
        if not ok:
            break
        if first is None:
            first = img.copy()
        if k % args.step:
            continue
        mk = detect_markers(img, cfg)
        for i, c in mk.items():
            corners[i].append(c)
        if len(mk) == len(ids):
            seen += 1
            c = calibrate_view(mk, cfg, method="selfcal", image_size=size)
            per_frame.append((k, c.info["focal_px"], *c.info["camera_center_mm"], c.reproj_px))
    if any(len(v) == 0 for v in corners.values()):
        sys.exit(f"marker never seen: {[i for i, v in corners.items() if not v]}")

    med = {i: np.median(np.stack(v), axis=0) for i, v in corners.items()}
    calib = calibrate_view(med, cfg, method="selfcal", image_size=size)
    pf = np.array(per_frame)
    drift = {i: float(np.max(np.linalg.norm(np.stack(v) - med[i], axis=2).max(axis=1))) for i, v in corners.items()}
    out = {
        "video": str(run / "run.mp4"), "frames": n_frames, "image_size": size,
        "method": calib.method, "P": calib.P.tolist(), "H0": calib.H0.tolist(),
        "focal_px": calib.info["focal_px"], "focal_degenerate": calib.info["focal_degenerate"],
        "camera_center_mm": calib.info["camera_center_mm"], "reproj_px": calib.reproj_px,
        "marker_frames": {str(i): len(v) for i, v in corners.items()},
        "frames_all_markers": seen,
        "per_frame": None if not len(pf) else {
            "focal_px_median": float(np.median(pf[:, 1])), "focal_px_p5_p95": np.percentile(pf[:, 1], [5, 95]).tolist(),
            "camera_center_std_mm": pf[:, 2:5].std(axis=0).tolist(), "reproj_px_median": float(np.median(pf[:, 5]))},
        "corner_max_dev_px": drift,
    }
    (run / "camera_calib.json").write_text(json.dumps(out, indent=1))

    # ---- check image: frame 0 with projections
    vis = first.copy()
    W = []
    s = cfg["markers"]["size_mm"] / 2
    for i in ids:
        cx, cy, cz = cfg["markers"]["centers_mm"][str(i)]
        pts = calib.world_to_px([[cx, cy, cz]])
        cv2.drawMarker(vis, tuple(int(v) for v in pts[0]), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
        for c in med[i]:
            cv2.circle(vis, tuple(int(v) for v in c), 3, (255, 255, 0), -1)
    wp = work_polygon_world(cfg)
    cv2.polylines(vis, [calib.world_to_px(np.c_[wp, np.zeros(len(wp))]).astype(np.int32)], True, (255, 200, 0), 1)
    log = json.loads((run / "log.json").read_text()) if (run / "log.json").exists() else None
    if log and log["segments"]:
        zc = np.array(log["segments"][0]["red_zone"], float)
        L, Wd = cfg["place"]["size_mm"]
        up, right = marker_frame(cfg)
        quad = [zc + a * up * L / 2 + b * right * Wd / 2 for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        cv2.polylines(vis, [calib.world_to_px(np.c_[quad, np.zeros(4)]).astype(np.int32)], True, (0, 0, 255), 2)
    traj = run / "seg1_traj.json"
    if traj.exists():
        q = dict(zip(JOINTS, json.loads(traj.read_text())["ticks"][0]["q"]))
        kin = SO101(cfg)
        fk = kin.fk_points(q)
        ch = calib.world_to_px(fk["chain"]).astype(np.int32)
        cv2.polylines(vis, [ch], False, (255, 0, 255), 2)
        for p in ch:
            cv2.circle(vis, tuple(p), 4, (255, 0, 255), -1)
        cv2.circle(vis, tuple(calib.world_to_px(fk["tip"][None])[0].astype(int)), 5, (0, 255, 255), -1)
        base = calib.world_to_px([[0, 0, 0]])[0].astype(int)
        cv2.drawMarker(vis, tuple(base), (0, 128, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
    cv2.imwrite(str(run / "calib_check.png"), vis)
    if args.to_p0:
        out["p0"] = to_p0(run, cfg, med, Path(args.to_p0), size)
        (run / "camera_calib.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("focal_px", "focal_degenerate", "camera_center_mm", "reproj_px",
                                          "frames_all_markers", "marker_frames", "per_frame", "corner_max_dev_px")}, indent=1))


def to_p0(run: Path, cfg: dict, med: dict, ref_path: Path, size) -> dict:
    """Warp run.mp4 into the reference (P0) view. Exact on the table plane (z = 0: markers, red zone,
    the bottom of the cubes); anything above the table (arm, cube tops) is shifted by parallax,
    because the two cameras stand in different places."""
    ref = cv2.imread(str(ref_path))
    if ref is None:
        sys.exit(f"cannot read {ref_path}")
    mk = detect_markers(ref, cfg)
    common = sorted(set(mk) & set(med))
    if len(common) < 2:
        sys.exit(f"reference {ref_path}: markers {sorted(mk)}, need >= 2 in common with the video")
    src = np.concatenate([med[i] for i in common])
    dst = np.concatenate([mk[i] for i in common])
    H, _ = cv2.findHomography(src, dst, 0)
    err = float(np.mean(np.linalg.norm(cv2.perspectiveTransform(src[None], H)[0] - dst, axis=1)))
    ref_cal = calibrate_view(mk, cfg, method="selfcal", image_size=size)

    cap = cv2.VideoCapture(str(run / "run.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = ref.shape[1], ref.shape[0]
    wr = cv2.VideoWriter(str(run / "run_p0.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    mid, k = None, 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    while True:
        ok, img = cap.read()
        if not ok:
            break
        warped = cv2.warpPerspective(img, H, (w, h))
        wr.write(warped)
        if k == n // 3:
            mid = warped
        k += 1
    wr.release()
    # check image: reference | warped frame | 50/50 blend, marker corners of the reference in green
    blend = cv2.addWeighted(ref, 0.5, mid, 0.5, 0)
    for v in (ref, mid, blend):
        for c in dst:
            cv2.circle(v, tuple(int(a) for a in c), 3, (0, 255, 0), -1)
    cv2.imwrite(str(run / "p0_check.png"), np.hstack([ref, mid, blend]))
    return {"reference": str(ref_path), "H_video_to_p0": H.tolist(), "marker_corner_err_px": err,
            "markers_used": common, "p0_P": ref_cal.P.tolist(), "p0_focal_px": ref_cal.info["focal_px"],
            "p0_camera_center_mm": ref_cal.info["camera_center_mm"], "p0_reproj_px": ref_cal.reproj_px}


if __name__ == "__main__":
    main()
