#!/usr/bin/env python
"""Put the camera back where the P0 dataset was recorded, using the red target box.

The reference view comes from the dataset itself (group1/pick_place_P0_backup86 by default: median
of every episode's first frame, so the cubes and hands disappear), or from one photo (--reference). The red box is found in the reference and in the live
webcam; their difference is turned into instructions (pan / tilt / roll / closer-farther /
higher-lower / left-right) that you follow until every item is OK.

    python scripts/align_camera.py --camera 0
    python scripts/align_camera.py --image some.png      # offline check, prints once

(Copied from ~/so101_viewpoint/scripts/align_camera.py. Changes: default dataset = P0 instead of
pick_place_basic_20261119_111953, --reference PHOTO, and the cached reference
(<dataset>_reference.png/.json) and snapshots go to outputs/align_camera/.)

Keys in the window: g = toggle ghost of the reference image, q = quit, s = save snapshot.
The robot base and the red box must be where they were when the reference was taken.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_REPO = "group1/pick_place_P0_backup86"  # the P0 scene (86 teleop episodes)

# Tolerances for "OK"
TOL_CENTER_PX = 3.0
TOL_SCALE = 0.01
TOL_ROLL_DEG = 0.5
TOL_PARALLAX_PX = 3.0
ROBOT_ROI = (
    265,
    50,
    475,
    215,
)  # x0, y0, x1, y1 of the robot (rest pose) in the reference view
TOL_CORNER_PX = 3.0


# ---------------------------------------------------------------- red box detection
def find_red_box(rgb: np.ndarray) -> np.ndarray | None:
    """Return the 4 outer corners (float32, 4x2) of the hollow red rectangle, or None."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 60, 50), (12, 255, 255)) | cv2.inRange(
        hsv, (160, 60, 50), (180, 255, 255)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area < 1500:
            continue
        _, (w, h), _ = cv2.minAreaRect(hull)
        rectangularity = hull_area / (w * h + 1e-6)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [hull], -1, 255, -1)
        fill_ratio = (
            cv2.countNonZero(filled & mask) / hull_area
        )  # an outline is mostly hollow
        quad = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True).reshape(
            -1, 2
        )
        if len(quad) != 4 or rectangularity < 0.8 or fill_ratio > 0.6:
            continue
        if best is None or hull_area > best[0]:
            best = (hull_area, quad, c)
    if best is None:
        return None
    quad = _refine_corners(
        best[1].astype(np.float32), best[2].reshape(-1, 2).astype(np.float32)
    )
    center = quad.mean(0)
    order = np.argsort(np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0]))
    return quad[order]


def _refine_corners(quad: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Fit a line to the outline points along each side and intersect neighbours (sub-pixel corners)."""
    center = quad.mean(0)
    order = np.argsort(np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0]))
    quad = quad[order]
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        ab = b - a
        L = float(np.linalg.norm(ab))
        t = ((pts - a) @ ab) / (L * L)
        dist = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / L
        sel = pts[(t > 0.15) & (t < 0.85) & (dist < 6)]
        if len(sel) < 5:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return quad
        t1, _ = np.linalg.solve(A, p2 - p1)
        out.append(p1 + t1 * d1)
    return np.array(out, dtype=np.float32)


def match_order(quad: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Cyclically shift `quad` so each corner corresponds to the same corner of `ref`."""
    q = quad - quad.mean(0)
    r = ref - ref.mean(0)
    shifts = [np.roll(q, k, axis=0) for k in range(4)]
    k = int(np.argmin([np.linalg.norm(s - r) for s in shifts]))
    return np.roll(quad, k, axis=0)


# ---------------------------------------------------------------- reference
def build_reference(repo_id: str, out_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    name = repo_id.split("/")[-1]  # one cached reference per dataset
    img_path, json_path = (
        out_dir / f"{name}_reference.png",
        out_dir / f"{name}_reference.json",
    )
    if img_path.exists() and json_path.exists():
        ref = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        return ref, np.array(
            json.loads(json_path.read_text())["red_box"], dtype=np.float32
        )

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    print(
        f"Building the reference view from {repo_id} (first frame of every episode)..."
    )
    ds = LeRobotDataset(repo_id)
    key = next(k for k in ds.meta.camera_keys)
    starts = [int(i) for i in ds.meta.episodes["dataset_from_index"]]
    frames = [
        (ds[i][key].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for i in starts
    ]
    boxes = [b for b in (find_red_box(f) for f in frames) if b is not None]
    if not boxes:
        sys.exit("Could not find the red box in the dataset frames.")
    boxes = [match_order(b, boxes[0]) for b in boxes]
    box = np.median(np.stack(boxes), axis=0).astype(np.float32)
    spread = float(np.max(np.linalg.norm(np.stack(boxes) - box, axis=2)))
    ref = np.median(np.stack(frames), axis=0).astype(np.uint8)  # removes cubes / hands
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(img_path), cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))
    json_path.write_text(
        json.dumps(
            {
                "repo_id": repo_id,
                "camera_key": key,
                "red_box": box.tolist(),
                "episodes_used": len(boxes),
                "max_corner_spread_px": spread,
            },
            indent=1,
        )
    )
    print(
        f"Red box found in {len(boxes)}/{len(frames)} episodes; corners varied by at most {spread:.1f} px."
    )
    print(f"Saved {img_path} and {json_path}.")
    return ref, box


# ---------------------------------------------------------------- comparison
def _edges(q: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(q[i], q[(i + 1) % 4]) for i in range(4)]


def _box_angle(q: np.ndarray) -> float:
    """Mean edge direction modulo 90 deg (all four edges vote), in degrees."""
    angles = [np.arctan2(b[1] - a[1], b[0] - a[0]) for a, b in _edges(q)]
    z = np.mean([np.exp(4j * a) for a in angles])  # 4-fold symmetric average
    return float(np.degrees(np.angle(z) / 4))


def compare(live: np.ndarray, ref: np.ndarray) -> dict:
    live = match_order(live, ref)
    d = live.mean(0) - ref.mean(0)
    scale = float(np.sqrt(cv2.contourArea(live) / cv2.contourArea(ref)))
    roll = (_box_angle(live) - _box_angle(ref) + 45) % 90 - 45
    return {
        "dx": float(d[0]),
        "dy": float(d[1]),
        "scale": scale,
        "roll": float(roll),
        "corner_err": float(np.linalg.norm(live - ref, axis=1).mean()),
        "live": live,
    }


def robot_parallax(
    live_rgb: np.ndarray, live_box: np.ndarray, ref_rgb: np.ndarray, ref_box: np.ndarray
):
    """Offset (px) of the robot after the table plane is aligned through the red box.

    A camera that is only turned gives 0; a camera that sits somewhere else makes the robot,
    which stands above the table, shift against the table (parallax).
    """
    # Similarity (shift + rotation + scale) from the box: a full homography from such a small
    # box is too sensitive to sub-pixel corner noise far away from it.
    M, _ = cv2.estimateAffinePartial2D(
        live_box.astype(np.float32), ref_box.astype(np.float32)
    )
    if M is None:
        return None
    warped = cv2.warpAffine(live_rgb, M, (ref_rgb.shape[1], ref_rgb.shape[0]))
    x0, y0, x1, y1 = ROBOT_ROI
    a = cv2.cvtColor(ref_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(warped[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    if b.std() < 5:
        return None
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, win)
    return (float(dx), float(dy)) if response > 0.05 else None


def instructions(m: dict) -> list[tuple[bool, str]]:
    """(ok, text) per degree of freedom, biggest-effect items first."""
    out = []
    out.append(
        (
            abs(m["roll"]) < TOL_ROLL_DEG,
            f"roll   {m['roll']:+.1f} deg  -> "
            + (
                "OK"
                if abs(m["roll"]) < TOL_ROLL_DEG
                else f"turn the camera {'clockwise' if m['roll'] > 0 else 'counter-clockwise'} (seen from behind the camera)"
            ),
        )
    )
    s = m["scale"] - 1
    out.append(
        (
            abs(s) < TOL_SCALE,
            f"size   {100 * s:+.1f} %  -> "
            + (
                "OK"
                if abs(s) < TOL_SCALE
                else f"move the camera {'farther from' if s > 0 else 'closer to'} the table"
            ),
        )
    )
    if m.get("parallax") is None:
        out.append(
            (
                False,
                "robot  not matched -> put the arm in its rest pose, nothing in front of it",
            )
        )
    else:
        px, py = m["parallax"]
        out.append(
            (
                abs(px) < TOL_PARALLAX_PX,
                f"side   {px:+.0f} px  -> "
                + (
                    "OK"
                    if abs(px) < TOL_PARALLAX_PX
                    else f"move the camera to the {'left' if px > 0 else 'right'} (keep it aimed at the box)"
                ),
            )
        )
        out.append(
            (
                abs(py) < TOL_PARALLAX_PX,
                f"height {py:+.0f} px  -> "
                + (
                    "OK"
                    if abs(py) < TOL_PARALLAX_PX
                    else f"move the camera {'up' if py > 0 else 'down'} (keep it aimed at the box)"
                ),
            )
        )
    out.append(
        (
            abs(m["dx"]) < TOL_CENTER_PX,
            f"pan    {m['dx']:+.0f} px  -> "
            + (
                "OK"
                if abs(m["dx"]) < TOL_CENTER_PX
                else f"aim the camera more to the {'right' if m['dx'] > 0 else 'left'}"
            ),
        )
    )
    out.append(
        (
            abs(m["dy"]) < TOL_CENTER_PX,
            f"tilt   {m['dy']:+.0f} px  -> "
            + (
                "OK"
                if abs(m["dy"]) < TOL_CENTER_PX
                else f"aim the camera more {'down' if m['dy'] > 0 else 'up'}"
            ),
        )
    )
    return out


def draw(
    live_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    ref_box: np.ndarray,
    m: dict | None,
    ghost: bool,
) -> np.ndarray:
    vis = cv2.addWeighted(live_rgb, 0.5, ref_rgb, 0.5, 0) if ghost else live_rgb.copy()
    cv2.polylines(vis, [ref_box.astype(np.int32)], True, (0, 255, 0), 2)
    x0, y0, x1, y1 = ROBOT_ROI
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 200, 255), 1)
    lines: list[tuple[bool, str]]
    if m is None:
        lines = [(False, "red box not found in the webcam image")]
    else:
        cv2.polylines(vis, [m["live"].astype(np.int32)], True, (255, 0, 255), 2)
        c0, c1 = m["live"].mean(0), ref_box.mean(0)
        cv2.arrowedLine(
            vis,
            tuple(int(v) for v in c0),
            tuple(int(v) for v in c1),
            (255, 255, 0),
            2,
            tipLength=0.3,
        )
        items = instructions(m)
        ok_all = m["corner_err"] < TOL_CORNER_PX and all(ok for ok, _ in items)
        lines = [
            (
                ok_all,
                f"corner error {m['corner_err']:.1f} px  "
                + (
                    "ALIGNED - lock the camera"
                    if ok_all
                    else "(every line must turn green)"
                ),
            )
        ]
        lines += items
    panel = np.full((22 * len(lines) + 30, vis.shape[1], 3), 30, np.uint8)
    for i, (ok, text) in enumerate(lines):
        cv2.putText(
            panel,
            text,
            (8, 24 + 22 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (120, 255, 120) if ok else (255, 200, 90),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        panel,
        "green = target box, magenta = now, blue = robot area.  g ghost  s save  q quit",
        (8, panel.shape[0] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([vis, panel])


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--camera", default="0", help="OpenCV index or /dev/videoX path.")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument(
        "--reference",
        default="dataset",
        help="'dataset' (default) = the target view is built from --repo-id (median of every "
        "episode's first frame, cached in --calib-dir); or a photo, e.g. figures/reference.png "
        "(this repo's basic view, calib/basic.json).",
    )
    p.add_argument(
        "--repo-id",
        default=DEFAULT_REPO,
        help="Dataset that defines the target view (default: the P0 scene).",
    )
    p.add_argument("--calib-dir", default="outputs/align_camera",
                   help="Where the reference view (basic_reference.png/.json, built once from --repo-id) "
                   "and the live / snapshot images go.")
    p.add_argument(
        "--image",
        default=None,
        help="Compare one image file instead of the webcam (prints once).",
    )
    args = p.parse_args()

    if args.reference != "dataset":
        bgr = cv2.imread(args.reference)
        if bgr is None:
            sys.exit(f"cannot read the reference photo {args.reference}")
        ref_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ref_box = find_red_box(ref_rgb)
        if ref_box is None:
            sys.exit(f"red box not found in the reference photo {args.reference}")
    else:
        ref_rgb, ref_box = build_reference(args.repo_id, Path(args.calib_dir))

    if args.image:
        live = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
        box = find_red_box(live)
        if box is None:
            sys.exit("Red box not found in the image.")
        m = compare(box, ref_box)
        m["parallax"] = robot_parallax(live, m["live"], ref_rgb, ref_box)
        print(f"corner error {m['corner_err']:.1f} px")
        for _, text in instructions(m):
            print(" ", text)
        return

    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

    index = int(args.camera) if args.camera.isdigit() else args.camera
    cam = OpenCVCamera(
        OpenCVCameraConfig(
            index_or_path=index, fps=args.fps, width=args.width, height=args.height
        )
    )
    cam.connect()
    ghost = True
    gui = _gui_available()
    live_png = Path(args.calib_dir) / "align_live.png"
    if gui:
        print(
            "Follow the orange lines until every line is green. g = ghost, s = save, q = quit."
        )
    else:
        print(
            "This OpenCV has no window support (opencv-python-headless): text mode.\n"
            f"Instructions refresh below; the picture is written to {live_png} twice a second\n"
            "(open it with an image viewer that reloads, e.g. `eog`). Ctrl+C to quit.\n"
            "For the window version: pip install \"opencv-python==" + cv2.__version__ + ".*\""
        )
    last_write = 0.0
    try:
        smooth = None
        while True:
            live = cam.read()
            box = find_red_box(live)
            if box is not None:
                box = match_order(box, ref_box)
                smooth = (
                    box if smooth is None else 0.7 * smooth + 0.3 * box
                )  # steadier numbers
            else:
                smooth = None
            m = compare(smooth, ref_box) if smooth is not None else None
            if m is not None:
                m["parallax"] = robot_parallax(live, m["live"], ref_rgb, ref_box)
            vis = draw(live, ref_rgb, ref_box, m, ghost)
            if not gui:
                now = time.monotonic()
                if now - last_write > 0.5:
                    last_write = now
                    cv2.imwrite(str(live_png), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
                    _print_text(m)
                continue
            cv2.imshow("align_camera", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("g"):
                ghost = not ghost
            if key == ord("s"):
                out = Path(args.calib_dir) / "align_snapshot.png"
                cv2.imwrite(str(out), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
                print(
                    f"Saved {out}"
                    + (f"  (corner error {m['corner_err']:.1f} px)" if m else "")
                )
    except KeyboardInterrupt:
        pass
    finally:
        cam.disconnect()
        if gui:
            cv2.destroyAllWindows()


def _gui_available() -> bool:
    try:
        cv2.namedWindow("align_camera")
        return True
    except cv2.error:
        return False


def _print_text(m: dict | None) -> None:
    """Redraw the instruction block in the terminal (text mode)."""
    lines = (
        ["red box not found in the webcam image"]
        if m is None
        else (
            [
                f"corner error {m['corner_err']:.1f} px"
                + (
                    "   ALIGNED - lock the camera"
                    if m["corner_err"] < TOL_CORNER_PX
                    and all(ok for ok, _ in instructions(m))
                    else ""
                )
            ]
            + [("  OK  " if ok else "  >>  ") + text for ok, text in instructions(m)]
        )
    )
    sys.stdout.write("\033[2J\033[H" + "\n".join(lines) + "\n(Ctrl+C to quit)\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
