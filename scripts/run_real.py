"""Real SO-101 (IK): pick the cubes into the red zone. Usage and the main loop are described below.

Red zone from its far edge (camera side): once the markers calibrate the view, the red zone does not
move. But the first cube placed in it (arm-side slot) hides the arm-side part of the red outline, so
the detected outline shrinks and its centre shifts away from the arm (15-23 mm on the 12-10 photos).
The far edge (away from the arm = image bottom = nearest the camera) stays visible, so: far edge +
side edges + the known outer size (--zone-outer-mm) -> the whole rectangle. If the far edge is not
found, the last good zone (outputs/real_run/red_zone.json, --reset-red-zone) is used, then the config
position.

Cube top face from its outline (fit_top_face, --cube-fit edges): the camera looks from the image-
bottom side, so the top of the yellow outline is the top face's two back edges (the back side faces
are hidden). Start at the outline point highest in the image ("up" = the projected vertical), walk
the outline both ways until it turns (corner), move the edge points to the sub-pixel dark->bright
crossing of the grey image, fit a line to each edge on the z = cube-size plane -> yaw. Two edges:
their intersection is a corner; one edge (cube facing the camera): that edge alone. The position
then comes from the original centroid matching with the new yaw. Checks: edge length <= 38 mm,
corner angle 90 +- 15 deg (else the longer edge alone), contrast along the edge (else not a real
edge, e.g. cut by the arm mask), silhouette overlap not worse than the original fit's by > 0.08;
otherwise the original silhouette-IoU result is kept (--cube-fit iou = always the original).
MuJoCo, 116 cubes: yaw error mean 0.6 / 90% <= 1.3 deg (edge fit used for 113: max 2.7 deg);
original IoU fit mean 5.2 / 90% <= 9.9 deg. Position unchanged (mean 1.2 mm).

Gripper moves = the arm waits (--no-gripper-wait to turn off): at the end of every gripper phase of the
plan (open_max, close, release, close_empty) the arm holds that frame until the jaw has really
stopped -- at its target, or blocked by the cube (no motion for 0.2 s), at most --gripper-wait-max-s.
The real jaw lags its command (lerobot clips every command to present +- real_run.gripper_max_rel):
on the 12-15 logs it was still at 23-37 when the close command reached 0 and settled 0.3-0.6 s later,
so at --speed 1.0 the arm lifted before the cube was held. The waits are in log.json (gripper_waits).

Joint log: pick<N>_traj.json has the plan ("frames") and, once the arm has moved, "ticks": every
command sent with the joints read back right after it ({"t", "phase", "cmd", "q"}, order = "joints"),
so the real grasp point can be compared with the plan (learning/scripts/ik_grasp_error.py).

Real SO-101: camera -> ArUco / cubes -> IK plan -> joint commands, cube by cube, into the red zone.
Step-by-step guide and which config field to change for what: RUN_REAL.md. Defaults: config "real_run".

    # 0) no robot, no camera: plan on a saved photo (overlay -> outputs/real_run/)
    python scripts/run_real.py --image data/real_frames/ep040_f0000.png
    # 1) camera only, robot not moved: check detection + plan live
    python scripts/run_real.py --camera 0 --dry-run
    # 2) robot: stops above each cube and asks before going down (default), half speed
    python scripts/run_real.py --port /dev/ttyACM0 --camera 0
    # 3) once trusted
    python scripts/run_real.py --port /dev/ttyACM0 --camera 0 --speed 1.0 --yes

Each round: arm at the rest pose (out of the camera's way) -> photo -> perception (same code as the
MuJoCo simulation) -> nearest reachable cube -> free red-zone slot (seen in the photo) -> plan ->
execute at the config fps x --speed. After closing the jaws, the gripper reading is checked: if it
closed on nothing, the place part is skipped and the arm goes back to rest. Ctrl+C at any time: the
arm stops where it is, then (after Enter) goes back to rest slowly.

!! The torque is turned OFF when the program exits (lerobot default), so the arm must end at the rest
pose resting on itself. Use --keep-torque to keep holding. Keep a hand near the arm the first times. !!

The camera is recorded the whole time to outputs/real_run/<time>/run.mp4 (config real_run.record_video,
or --no-video).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pickcube.config import load_config, marker_to_base  # noqa: E402
from pickcube.kinematics import ARM, SO101  # noqa: E402
from pickcube.pipeline import Perception, choose_slot, perceive  # noqa: E402
from pickcube.vision import cube_corners, detect_cubes, localize_cube, marker_frame, marker_masks_px  # noqa: E402
from pickcube.planner import JOINTS, in_place_zone, place_target, plan_pick_place  # noqa: E402
from scripts.sim_run import draw_overlay  # noqa: E402


# ------------------------------------------------------------------------------------ red zone
def red_mask(img):
    """Red pixels, same thresholds as vision.detect_red_zone."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 90, 60), (10, 255, 255)) | cv2.inRange(hsv, (165, 90, 60), (180, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def zone_from_far_edge(img, per, cfg, guess_xy, outer_mm, window_mm=40.0, min_edge_frac=0.6):
    """Rebuild the red zone from the edge farthest from the arm (marker 'up' = +x marker = away from
    the arm = image bottom, nearest the camera). Returns (center_xy, info) or None.
    u = along the long side (+ = away from the arm), v = along the short side, both around guess_xy."""
    Lo, Wo = outer_mm
    up, right = marker_frame(cfg)
    g = np.asarray(guess_xy, float)[:2]
    m = red_mask(img)
    for ex in list(per.robot_px) + marker_masks_px(cfg, per.calib):  # arm cables are red too
        cv2.fillPoly(m, [np.round(ex).astype(np.int32)], 0)
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return None
    w = per.calib.px_to_world(np.column_stack([xs, ys]).astype(np.float64), 0.0)[:, :2] - g
    u, v = w @ up, w @ right
    keep = (np.abs(u) <= Lo / 2 + window_mm) & (np.abs(v) <= Wo / 2 + window_mm)
    u, v = u[keep], v[keep]
    if len(u) < 50:
        return None
    # far edge: the outermost red line along +u; it must run across most of the short side
    far = float(np.percentile(u, 99.5))
    band = u > far - 6.0
    if band.sum() < 20:
        return None
    vb = v[band]
    span = float(np.percentile(vb, 98) - np.percentile(vb, 2))
    if span < min_edge_frac * Wo:
        return None
    # side edges: only the far half (the arm-side half may be hidden by a cube)
    side = u > far - Lo / 2
    v_lo, v_hi = float(np.percentile(v[side], 0.5)), float(np.percentile(v[side], 99.5))
    if abs((v_hi - v_lo) - Wo) <= 12.0:  # both long sides seen: use their middle
        vc, how_v = (v_lo + v_hi) / 2, "side edges"
    else:  # one side hidden: middle of the far edge
        vc, how_v = float((np.percentile(vb, 2) + np.percentile(vb, 98)) / 2), "far edge"
    c = g + (far - Lo / 2) * up + vc * right
    return c, {"far_edge_span_mm": round(span, 1), "width_seen_mm": round(v_hi - v_lo, 1), "center_v_from": how_v}


def perceive_test(img, cfg, kin, q_state, method, zone_file, zone_xy_last, outer_mm, calibrate=True):
    """perceive() + red zone rebuilt from the far edge; cubes are detected again with the rebuilt
    zone masked out. calibrate=False: the fixed P0 view. Returns (per, zone_xy, how)."""
    per = perceive(img, cfg, kin, q_state, method, calibrate)
    if per.error:
        return per, zone_xy_last, "error"
    guess = zone_xy_last if zone_xy_last is not None else marker_to_base(cfg, cfg["place"]["center_marker_mm"])
    r = zone_from_far_edge(img, per, cfg, guess, outer_mm)
    if r is not None:
        zone_xy, info = r
        old = None if per.red_zone is None else per.red_zone[0][:2]
        moved = "" if old is None else f", raw detection was {np.hypot(*(old - zone_xy)):.1f} mm off"
        how = (f"rebuilt from far edge ({zone_xy[0]:.1f}, {zone_xy[1]:.1f}) mm [{info['center_v_from']}, "
               f"edge {info['far_edge_span_mm']} mm{moved}]")
        zone_file.write_text(json.dumps({"place_xy": np.round(zone_xy, 2).tolist(), **info}))
    elif zone_xy_last is not None:
        zone_xy = np.asarray(zone_xy_last, float)
        how = f"far edge NOT found -> last good ({zone_xy[0]:.1f}, {zone_xy[1]:.1f}) mm"
    else:
        zone_xy, how = np.asarray(guess, float)[:2], "far edge NOT found -> config position"
    # the zone actually used: overlay + masked out of cube detection
    up, right = marker_frame(cfg)
    a, b = outer_mm[0] / 2, outer_mm[1] / 2
    poly_w = np.array([zone_xy - a * up - b * right, zone_xy + a * up - b * right,
                       zone_xy + a * up + b * right, zone_xy - a * up + b * right])
    poly_px = per.calib.world_to_px(np.column_stack([poly_w, np.zeros(4)]))
    v = cfg.get("vision", {})
    ctr = poly_px.mean(0)
    excl = [(poly_px - ctr) * v.get("red_zone_exclude_scale", 1.25) + ctr] + list(per.robot_px)
    dets, binm, _ = detect_cubes(img, per.calib, cfg, excl)
    off = np.asarray(cfg.get("correction", {}).get("cube_xy_offset_mm", [0.0, 0.0]), float)
    for d in dets:
        localize_cube(d, per.calib, cfg, img.shape)
        d.xyz[:2] += off
    per = Perception(per.markers, per.calib, (np.r_[zone_xy, 0.0], poly_px), np.asarray(zone_xy, float), dets, binm,
                     robot_px=per.robot_px)
    return per, zone_xy, how


# ------------------------------------------------------------------------------------ cube top face
def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def _ang(a, b) -> float:
    """Angle (deg) between two directions, 0..180."""
    return float(np.degrees(np.arccos(np.clip(_unit(a) @ _unit(b), -1.0, 1.0))))


def _walk_edge(P, i0, step, up_px, max_px=80.0, look_px=6.0, turn_deg=30.0, skip_px=3.0, trim_px=3.0):
    """Walk the closed outline P (N,2) from index i0 in direction step (+1/-1) along one straight
    edge. The edge ends where the outline turns by > turn_deg from the edge so far (looking look_px
    ahead, and still turned 2 px further on: pixel steps and the rounded corner at the start are
    not corners). Returns (edge point indices, corner index, edge length px) or None if the edge is
    a vertical cube edge (along the projected vertical)."""
    N = len(P)
    idx = [i0 % N]
    s = 0.0
    while s < max_px and len(idx) < N // 2:
        j = (idx[-1] + step) % N
        s += float(np.linalg.norm(P[j] - P[idx[-1]]))
        idx.append(j)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[idx], axis=0), axis=1))]

    def turned(k):
        ahead = np.searchsorted(arc, arc[k] + look_px)
        return ahead < len(idx) and _ang(P[idx[k]] - P[idx[0]], P[idx[ahead]] - P[idx[k]]) > turn_deg

    corner = len(idx) - 1
    for k in range(1, len(idx)):
        if arc[k] < skip_px + look_px:
            continue
        k2 = np.searchsorted(arc, arc[k] + 2.0)
        if np.searchsorted(arc, arc[k] + look_px) >= len(idx):
            break
        if turned(k) and (k2 >= len(idx) or turned(k2)):
            corner = k
            break
    length = float(np.linalg.norm(P[idx[corner]] - P[idx[0]]))
    if length < 5.0:
        return None
    if _ang(P[idx[corner]] - P[idx[0]], up_px) < 25 or _ang(P[idx[corner]] - P[idx[0]], -up_px) < 25:
        return None  # along the projected vertical: a vertical cube edge, not a top-face edge
    # line points: away from both (rounded) corners by trim_px
    keep = (arc >= trim_px) & (arc <= arc[corner] - trim_px)
    pts = [i for i, k in zip(idx, keep) if k]
    if len(pts) < 4:
        return None
    return pts, idx[corner], length


def _subpixel_edge(gray, pts, n, half=3.0, step=0.25, min_contrast=30.0):
    """Move outline points pts (n,2) to the dark->bright crossing of the grey image along the outward
    normal n (pixel line direction known): the outline is whole pixels (1 px = several degrees on a
    25 px edge), the crossing is good to ~0.1 px. Points with too little contrast are dropped."""
    offs = np.arange(-half, half + 1e-6, step)
    xy = pts[:, None, :] + offs[None, :, None] * n[None, None, :]
    v = cv2.remap(gray, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    out = []
    for p, row in zip(pts, v):
        lo, hi = row[:3].mean(), row[-3:].mean()
        if hi - lo < min_contrast:
            continue
        mid = (lo + hi) / 2
        k = int(np.argmax(row >= mid))
        if k == 0:
            continue
        t = (mid - row[k - 1]) / max(row[k] - row[k - 1], 1e-6)
        out.append(p + (offs[k - 1] + t * step) * n)
    return np.array(out)


def _fit_line(W):
    """Least-squares line through points W (n,2): (point, unit direction)."""
    c = W.mean(0)
    _, _, vt = np.linalg.svd(W - c)
    return c, vt[0]


def centroid_xy(det, calib, size, yaw_deg, xy):
    """vision.localize_cube's position step with a fixed yaw: move xy until the centroid of the
    projected cube silhouette is on the outline's centroid (on the cube's mid plane)."""
    target = calib.px_to_world(det.centroid_px, size / 2)[0, :2]
    xy = np.asarray(xy, float)[:2].copy()
    for _ in range(20):
        sil = cv2.convexHull(calib.world_to_px(cube_corners(xy, yaw_deg, size)).astype(np.float32))
        M = cv2.moments(sil)
        pred = calib.px_to_world(np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]]), size / 2)[0, :2]
        d = target - pred
        xy += d
        if np.linalg.norm(d) < 0.05:
            break
    return xy


def fit_top_face(det, calib, cfg, why=None, xy_from="centroid", gray=None):
    """Cube top face from the two back edges of the outline (see the module docstring).
    Returns (center_xy, yaw_deg, corners_xy (4,2), info) or None (reason appended to why)."""
    why = [] if why is None else why
    if calib.P is None:
        return None
    size = float(cfg["cube"]["size_mm"])
    P = det.contour_px.astype(np.float64)
    if len(P) < 20:
        return None
    # the projected vertical ("up") at the cube, in pixels
    xy0 = calib.px_to_world(det.centroid_px, size / 2)[0, :2]
    a, b = calib.world_to_px(np.array([[*xy0, 0.0], [*xy0, size]]))
    up_px = _unit(b - a)
    i0 = int(np.argmax(P @ up_px))  # the outline point highest up = a top-face corner (or on a back edge)
    W = calib.px_to_world(P, size)[:, :2]  # outline on the top-face plane (true there for the back edges)
    cen_px = P.mean(0)

    def edge_px(pts):
        """Edge points in pixels, moved to the sub-pixel dark->bright crossing when gray is given."""
        q = P[pts]
        if gray is None:
            return q
        _, t = _fit_line(q)
        n = np.array([-t[1], t[0]])
        if n @ (q.mean(0) - cen_px) < 0:
            n = -n  # outward
        r = _subpixel_edge(gray, q, n)
        # no dark->bright step along most of it: not a real cube edge (e.g. the arm mask cut the
        # outline there, the cube continues on the other side)
        return r if len(r) >= max(4, 0.6 * len(q)) else None

    edges = []
    for step in (+1, -1):
        r = _walk_edge(P, i0, step, up_px)
        if r is not None:
            pts, ic, _ = r
            q = edge_px(pts)
            if q is None:
                why.append("edge without contrast (masked?)")
                continue
            o, d = _fit_line(calib.px_to_world(q, size)[:, :2])
            if d @ (W[ic] - W[i0]) < 0:
                d = -d  # pointing away from the start
            edges.append({"o": o, "d": d, "start": W[i0], "end": W[ic], "len": float(np.linalg.norm(W[ic] - W[i0])),
                          "px": q})
    if not edges:
        why.append("no back edge found")
        return None
    # the two walks on the same straight edge (start point in the middle of a back edge): merge
    if len(edges) == 2 and _ang(edges[0]["d"], -edges[1]["d"]) < 20:
        e0, e1 = edges
        o, d = _fit_line(np.vstack([calib.px_to_world(e["px"], size)[:, :2] for e in edges]))
        if d @ (e0["end"] - e1["end"]) < 0:
            d = -d
        edges = [{"o": o, "d": d, "start": e1["end"], "end": e0["end"],
                  "len": float(np.linalg.norm(e0["end"] - e1["end"])), "px": np.vstack([e0["px"], e1["px"]])}]
    why.append("edges " + ", ".join(f"{e['len']:.1f}mm" for e in edges))
    edges = [e for e in edges if e["len"] <= size + 8]
    if not edges:
        why.append("edges too long")
        return None
    inner = W.mean(0)  # outline centre on the top plane: on the camera side of the back edges
    if len(edges) == 2 and min(e["len"] for e in edges) < 10:  # a short edge: its direction is unreliable
        edges = [max(edges, key=lambda e: e["len"])]
    if len(edges) == 2:
        e1, e2 = edges
        if abs(_ang(e1["d"], e2["d"]) - 90) > 15:
            why.append(f"corner angle {_ang(e1['d'], e2['d']):.0f} deg -> longer edge only")
            edges = [max(edges, key=lambda e: e["len"])]
    if len(edges) == 2:
        e1, e2 = edges
        # corner = intersection of the two fitted lines
        A = np.column_stack([e1["d"], -e2["d"]])
        t = np.linalg.solve(A, e2["o"] - e1["o"])
        corner = e1["o"] + t[0] * e1["d"]
        # square: average the two edge directions (4 x angle, mod 90), weighted by edge length
        th = np.arctan2(*e1["d"][::-1]), np.arctan2(*e2["d"][::-1])
        z = e1["len"] * np.exp(4j * th[0]) + e2["len"] * np.exp(4j * th[1])
        yaw = np.angle(z) / 4
        axes = [np.array([np.cos(yaw + k * np.pi / 2), np.sin(yaw + k * np.pi / 2)]) for k in range(4)]
        u1 = max(axes, key=lambda v: v @ e1["d"])
        u2 = max(axes, key=lambda v: v @ e2["d"])
        center = corner + size / 2 * (u1 + u2)
        how = "two back edges"
    else:
        # one back edge: yaw and the offset across it from the edge line; the position along it
        # (its ends are rounded off in the outline) from the original centroid fit
        e = max(edges, key=lambda e: e["len"])
        if e["len"] < 12:
            why.append("single edge too short")
            return None
        o, d = e["o"], _unit(e["d"])
        n = np.array([-d[1], d[0]])
        if n @ (inner - o) < 0:
            n = -n
        off = np.asarray(cfg.get("correction", {}).get("cube_xy_offset_mm", [0.0, 0.0]), float)
        along = (np.asarray(det.xyz[:2], float) - off - o) @ d  # det.xyz has the config offset added
        center = o + along * d + size / 2 * n
        yaw = np.arctan2(d[1], d[0])
        how = "one back edge"
    yaw_deg = float(((np.degrees(yaw) + 45) % 90) - 45)
    edge_center = center
    if xy_from == "centroid":  # position: the original centroid matching, now with the edge yaw
        center = centroid_xy(det, calib, size, yaw_deg, center)
    corners = cube_corners(center, yaw_deg, size)[4:, :2]
    return center, yaw_deg, corners, {"how": how, "edge_center": edge_center, "edges_mm": [round(e["len"], 1) for e in edges],
                                      "edge_px": np.vstack([e["px"] for e in edges])}


def silhouette_iou(det, calib, size, xy, yaw_deg) -> float:
    """Overlap (IoU) of the projected cube silhouette with the outline blob (as vision.localize_cube)."""
    P = det.contour_px
    x0, y0, bw, bh = cv2.boundingRect(P.astype(np.int32))
    off = np.array([x0 - 20, y0 - 20])
    shape = (bh + 40, bw + 40)
    blob = np.zeros(shape, np.uint8)
    cv2.fillPoly(blob, [np.round(P - off).astype(np.int32)], 1)
    sil = cv2.convexHull(calib.world_to_px(cube_corners(np.asarray(xy, float), yaw_deg, size)).astype(np.float32))
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(sil.reshape(-1, 2) - off).astype(np.int32)], 1)
    return float(np.logical_and(m, blob).sum() / max(np.logical_or(m, blob).sum(), 1))


def refine_cubes(per, cfg, mode="edges", max_iou_drop=0.08, img=None):
    """Replace each cube's xy/yaw by fit_top_face() (mode 'edges'); keeps the original (IoU) values in
    det.iou_xy / det.iou_yaw and how it went in det.fit."""
    for d in per.cubes:
        d.iou_xy, d.iou_yaw, d.fit, d.edge_px = d.xyz[:2].copy(), float(d.yaw_deg), "iou", None
        if mode != "edges":
            continue
        why = []
        gray = None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        r = fit_top_face(d, per.calib, cfg, why, gray=gray)
        if r is None:
            d.fit = "iou (edge fit failed: " + "; ".join(why) + ")"
            continue
        c, yaw, _, info = r
        off = np.asarray(cfg.get("correction", {}).get("cube_xy_offset_mm", [0.0, 0.0]), float)
        # guard: the edge result must explain the outline about as well as the original fit (a
        # vertical cube edge taken for a top edge gives a clearly worse silhouette overlap)
        size = float(cfg["cube"]["size_mm"])
        iou_old = silhouette_iou(d, per.calib, size, d.iou_xy - off, d.iou_yaw)
        iou_new = silhouette_iou(d, per.calib, size, c, yaw)
        d.overlap = (round(iou_old, 3), round(iou_new, 3))
        if iou_new < iou_old - max_iou_drop:
            d.fit = f"iou (edge fit yaw {yaw:.1f} rejected: overlap {iou_new:.2f} < {iou_old:.2f})"
            continue
        d.xyz = np.r_[c + off, d.xyz[2]]
        d.yaw_deg = yaw
        d.fit = f"edges ({info['how']}, {info['edges_mm']} mm)"
        d.edge_px = info["edge_px"]
        d.edge_center = info["edge_center"] + off  # the edge-line position (not used; for comparison)


# ------------------------------------------------------------------------------------ devices
class Camera:
    """lerobot OpenCV camera, or a still image (--image) for offline tests. Returns BGR 640x480.

    With video=path, a background thread reads the camera all the time and writes every frame to an
    mp4 (the whole run, arm moving included); grab() then returns the next frame after the call."""

    def __init__(self, args, cfg, video: Path | None = None):
        self.still, self.writer, self.thread = None, None, None
        if args.image:
            self.still = cv2.imread(args.image)
            if self.still is None:
                sys.exit(f"cannot read {args.image}")
            return
        from lerobot.cameras.configs import ColorMode
        from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

        src = int(args.camera) if str(args.camera).isdigit() else args.camera
        w, h = cfg["image"]["width"], cfg["image"]["height"]
        self.fps = 30
        self.cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=src, fps=self.fps, width=w, height=h,
                                                   color_mode=ColorMode.BGR))
        self.cam.connect()
        if video is not None:
            import threading
            self.writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            self.lock, self.stop = threading.Lock(), threading.Event()
            self.last, self.last_t = None, 0.0
            self.thread = threading.Thread(target=self._record, daemon=True)
            self.thread.start()

    def _record(self):
        t0, written = time.perf_counter(), 0
        while not self.stop.is_set():
            try:
                f = self.cam.read()
            except Exception as e:  # keep the run going even if one read fails
                print("camera read failed:", e)
                time.sleep(0.05)
                continue
            now = time.perf_counter()
            with self.lock:
                self.last, self.last_t = f, now
            # keep the video in real time: repeat a frame if the camera delivered late
            n = max(1, int(round((now - t0) * self.fps)) - written)
            for _ in range(n):
                self.writer.write(f)
            written += n

    def grab(self):
        if self.still is not None:
            return self.still.copy()
        if self.thread is None:
            for _ in range(5):  # drop frames buffered while the arm was moving
                self.cam.read()
            return self.cam.read()
        t = time.perf_counter() + 0.2  # a frame taken after the arm has stopped
        while True:
            with self.lock:
                if self.last is not None and self.last_t > t:
                    return self.last.copy()
            time.sleep(0.01)

    def close(self):
        if self.still is None:
            if self.thread is not None:
                self.stop.set()
                self.thread.join(timeout=2)
                self.writer.release()
            self.cam.disconnect()


GRIPPER_PHASES = ("open_max", "close", "release", "close_empty")  # planner phases that only move the jaw


class Arm:
    """lerobot SO101Follower (use_degrees=True: the units the planner uses), or None in dry runs."""

    def __init__(self, args, cfg):
        self.cfg, self.robot = cfg, None
        self.fps = cfg["motion"]["fps"] * args.speed
        # (programs that reuse this class without these options, e.g. run_real_policy.py: no plan
        # phases are played there, so there is nothing to wait for)
        self.grip_wait = not getattr(args, "no_gripper_wait", False)
        self.grip_wait_max_s = float(getattr(args, "gripper_wait_max_s", 3.0))
        self.waits = []  # one entry per gripper wait (phase, seconds, reading, why it ended)
        self.ticks = None  # list = log every command with the joints read right after it (start_log)
        self.t_log = 0.0
        if args.dry_run or args.image:
            return
        from lerobot.robots.so_follower import SO101Follower, SOFollowerRobotConfig

        # per-motor clip: the gripper's (real_run.gripper_max_rel) also caps how hard it squeezes a held cube
        g_rel = cfg.get("real_run", {}).get("gripper_max_rel")
        max_rel = float(args.max_rel_deg) if g_rel is None else {
            **{j: float(args.max_rel_deg) for j in JOINTS}, "gripper": float(g_rel)}
        self.robot = SO101Follower(SOFollowerRobotConfig(
            port=args.port, id=args.id, use_degrees=True, max_relative_target=max_rel,
            disable_torque_on_disconnect=not args.keep_torque))
        self.robot.connect(calibrate=False)
        if not self.robot.is_calibrated:
            self.robot.disconnect()
            sys.exit("calibration in the motors != calibration file: run lerobot calibration first")
        calib = Path(cfg["robot"]["calibration_file"]).expanduser()
        if self.robot.calibration_fpath.resolve() != calib.resolve():
            print(f"warning: lerobot uses {self.robot.calibration_fpath}, config limits come from {calib}")

    def q(self) -> dict:
        if self.robot is None:
            return {**self.cfg["robot"]["rest_q"]}
        obs = self.robot.bus.sync_read("Present_Position")
        return {j: float(obs[j]) for j in JOINTS}

    def send(self, q: dict):
        self.robot.send_action({f"{j}.pos": float(q[j]) for j in JOINTS})

    def start_log(self):
        self.ticks, self.t_log = [], time.perf_counter()

    def _log(self, phase, cmd: dict, q: dict | None = None):
        """One tick: time, plan phase, command sent, present joints (read now unless given)."""
        if self.ticks is None or self.robot is None:
            return
        q = self.q() if q is None else q
        self.ticks.append({"t": round(time.perf_counter() - self.t_log, 3), "phase": phase,
                           "cmd": [round(float(cmd[j]), 2) for j in JOINTS], "q": [round(q[j], 2) for j in JOINTS]})

    def play(self, frames):
        """Send the frames at the control rate. After the last frame of a gripper phase, wait (arm still)
        until the jaw has stopped. With start_log(): every tick is logged (command + present joints)."""
        dt = 1.0 / self.fps
        t = time.perf_counter()
        for i, f in enumerate(frames):
            cmd = {j: f[f"{j}.pos"] for j in JOINTS}
            self.send(cmd)
            self._log(f.get("_phase", "move"), cmd)
            t += dt
            time.sleep(max(0.0, t - time.perf_counter()))
            ph = f.get("_phase")
            if self.grip_wait and ph in GRIPPER_PHASES and (i + 1 == len(frames) or frames[i + 1].get("_phase") != ph):
                self.wait_gripper(f, ph)
                t = time.perf_counter()

    def wait_gripper(self, f, phase, tol=2.0, still_s=0.2, still_range=0.5):
        """Hold frame f (arm still) until the jaw is within tol of the frame's gripper value or has not
        moved more than still_range for still_s (blocked by the cube). The command is re-sent every tick:
        lerobot clips it to present +- gripper_max_rel, so the jaw only keeps moving while commanded."""
        if self.robot is None:
            return
        q = {j: f[f"{j}.pos"] for j in JOINTS}
        target = q["gripper"]
        dt = 1.0 / self.cfg["motion"]["fps"]  # real time, whatever --speed is
        n = max(2, int(round(still_s / dt)))
        hist, t0 = [], time.perf_counter()
        while True:
            self.send(q)
            time.sleep(dt)
            qn = self.q()
            self._log(phase + "_wait", q, qn)
            g = qn["gripper"]
            hist.append(g)
            el = time.perf_counter() - t0
            if abs(g - target) <= tol:
                why = "reached"
            elif len(hist) > n and max(hist[-n:]) - min(hist[-n:]) < still_range:
                why = "stopped"
            elif el > self.grip_wait_max_s:
                why = "timeout"
            else:
                continue
            break
        self.waits.append({"phase": phase, "s": round(el, 2), "gripper": round(g, 1), "target": round(target, 1),
                           "end": why})
        if why == "timeout":
            print(f"  ! gripper ({phase}) still moving after {el:.1f} s (at {g:.1f}, target {target:.1f}): going on")

    def move_to(self, q_to: dict, max_step_deg=1.0):
        """Slow joint-space move from the present pose (used to go to / back to rest)."""
        q0 = self.q()
        d = max(abs(q_to[j] - q0[j]) for j in ARM)
        n = max(1, int(np.ceil(d / max_step_deg)))
        self.play([{f"{j}.pos": q0[j] + (q_to[j] - q0[j]) * i / n for j in JOINTS} for i in range(1, n + 1)])
        time.sleep(0.3)

    def hold_here(self):
        if self.robot is not None:
            self.send(self.q())

    def close(self):
        if self.robot is not None:
            self.robot.disconnect()


# ------------------------------------------------------------------------------------ helpers
def ask(prompt, args) -> str:
    if not args.confirm:
        return ""
    return input(prompt).strip().lower()


def draw_plan(img, calib, kin, frames, color=(0, 200, 0)):
    """Planned grasp-point path, and the arm at the grasp moment, projected into the photo."""
    if calib.P is None:
        return img
    tips = np.array([f["_tip"] for f in frames])
    uv = calib.world_to_px(tips).astype(int)
    cv2.polylines(img, [uv.reshape(-1, 1, 2)], False, (255, 160, 0), 1)
    g = next(f for f in frames if f["_phase"] == "close")
    fp = kin.fk_points({j: g[f"{j}.pos"] for j in JOINTS})
    uv = calib.world_to_px(np.vstack([fp["chain"], fp["tip"]]))
    for a, b in zip(uv[:-1], uv[1:]):
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), color, 2)
    cv2.circle(img, tuple(uv[-1].astype(int)), 5, color, 2)
    return img


# ------------------------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # defaults come from config/project.json "real_run"; anything given here overrides it
    ap.add_argument("--port", default=None)
    ap.add_argument("--id", default=None, help="lerobot robot id (calibration file name)")
    ap.add_argument("--camera", default=None, help="camera index or /dev/videoN")
    ap.add_argument("--image", default=None, help="use a saved photo instead of the camera (implies --dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="do not connect the robot: detect + plan only")
    ap.add_argument("--method", default=None, choices=["auto", "homography", "selfcal", "dlt"])
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True,
                    help="calibrate the camera view from the ArUco markers in every photo (default); "
                         "--no-calibrate (ablation) = always the fixed P0 view, config/p0_view.json")
    ap.add_argument("--flip-place-roll", action=argparse.BooleanOptionalAction, default=False,
                    help="place with the jaw across the red outline's long side (wrist_roll ~ +47 / +54), so no "
                         "finger goes between the two slots; default = the roll nearest the grasp's (often -43 / -36)")
    ap.add_argument("--max-picks", type=int, default=None)
    ap.add_argument("--speed", type=float, default=None, help="x the config fps (0.5 = half speed)")
    ap.add_argument("--no-hover-check", action="store_true",
                    help="do not stop above the cube to ask before going down")
    ap.add_argument("--yes", action="store_true", help="never ask (no confirmation, no hover stop)")
    ap.add_argument("--max-rel-deg", type=float, default=None,
                    help="lerobot safety clip of one command vs the present position (deg)")
    ap.add_argument("--min-grip", type=float, default=None,
                    help="gripper reading after closing below this = nothing grasped "
                         "(default: robot.gripper_holding_min in config, else 5)")
    ap.add_argument("--keep-torque", action="store_true", help="keep the motors powered when exiting")
    ap.add_argument("--no-video", action="store_true", help="do not record the camera to run.mp4")
    ap.add_argument("--reset-red-zone", action="store_true",
                    help="forget the last good red zone (outputs/real_run/red_zone.json)")
    ap.add_argument("--zone-outer-mm", type=float, nargs=2, default=[105.0, 55.0],
                    help="outer size of the red tape outline (long, short); measured ~105 x 55")
    ap.add_argument("--cube-fit", default="edges", choices=["edges", "iou"],
                    help="cube xy/yaw: edges = from the top face's back edges (new); iou = original silhouette fit")
    ap.add_argument("--no-gripper-wait", action="store_true",
                    help="do not hold the arm still until the jaw has stopped after each gripper phase")
    ap.add_argument("--gripper-wait-max-s", type=float, default=3.0, help="longest gripper wait (s)")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "real_run"))
    args = ap.parse_args()
    if args.image:
        args.dry_run = True

    cfg = load_config()
    rc = cfg.get("real_run", {})
    for a, key, default in (("port", "port", "/dev/ttyACM0"), ("id", "robot_id", "my_awesome_follower_arm"),
                            ("camera", "camera", "0"), ("method", "method", "selfcal"),
                            ("max_picks", "max_picks", 4), ("speed", "speed", 0.5),
                            ("max_rel_deg", "max_rel_deg", 10.0)):
        if getattr(args, a) is None:
            setattr(args, a, rc.get(key, default))
    args.camera = str(args.camera)
    args.keep_torque = args.keep_torque or bool(rc.get("keep_torque", False))
    args.hover = bool(rc.get("hover_check", True)) and not (args.no_hover_check or args.yes)
    args.confirm = bool(rc.get("confirm_each_pick", True)) and not args.yes
    warn_px = float(rc.get("warn_reprojection_px", 3.0))
    skip_r = float(rc.get("skip_radius_mm", 15.0))
    kin = SO101(cfg)
    rest = {**cfg["robot"]["rest_q"], "gripper": cfg["robot"]["gripper_closed"]}
    min_grip = args.min_grip if args.min_grip is not None else cfg["robot"].get("gripper_holding_min", 5.0)
    out = Path(args.out) / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log = {"args": vars(args), "picks": []}

    video = None if (args.image or args.no_video or not rc.get("record_video", True)) else out / "run.mp4"
    cam = Camera(args, cfg, video)
    arm = Arm(args, cfg)
    live = arm.robot is not None
    print(f"robot: {'CONNECTED' if live else 'not connected (dry run)'}   "
          f"camera: {args.image or args.camera}   speed x{args.speed}   outputs -> {out}")

    # red zone: rebuilt from its far edge in every photo; the last good one is kept in
    # red_zone.json for photos where the far edge is not found
    # (own file without calibration: those positions are off when the camera is not at P0)
    zone_file = Path(args.out) / ("red_zone.json" if args.calibrate else "red_zone_nocalib.json")
    zone_xy, unreachable = None, []
    if args.reset_red_zone and zone_file.exists():
        zone_file.unlink()
        print("last good red zone forgotten")
    if zone_file.exists():
        zone_xy = np.array(json.loads(zone_file.read_text())["place_xy"], float)
        print(f"red zone: last good one ({zone_xy[0]:.1f}, {zone_xy[1]:.1f}) mm from {zone_file}")
    try:
        if live:
            if ask("Arm will move to the rest pose. Enter = go, q = quit: ", args) == "q":
                return
            arm.move_to(rest)
        for k in range(args.max_picks):
            q_now = arm.q()
            img = cam.grab()
            cv2.imwrite(str(out / f"pick{k + 1}_photo.png"), img)
            per, zone_xy, zone_how = perceive_test(img, cfg, kin, q_now, args.method, zone_file, zone_xy,
                                                   args.zone_outer_mm, args.calibrate)
            if per.error:
                print("perception:", per.error)
                log["picks"].append({"error": per.error})
                break
            refine_cubes(per, cfg, args.cube_fit, img=img)
            print(f"\n[{k + 1}] calibration {per.calib.method}, reprojection {per.calib.reproj_px:.2f}px, "
                  f"red zone {zone_how}, "
                  f"{len(per.cubes)} cube(s)")
            if per.calib.reproj_px > warn_px:
                print(f"  ! marker reprojection > {warn_px} px: marker layout in the config may be wrong")
            # cubes already in (or sticking out of) the red zone are done
            todo = [c for c in per.cubes if not in_place_zone(cfg, zone_xy, c.xyz, 15.0)
                    and not any(np.hypot(*(c.xyz[:2] - u)) < skip_r for u in unreachable)]
            for c in todo:
                print(f"  cube ({c.xyz[0]:.1f}, {c.xyz[1]:.1f}) mm  yaw {c.yaw_deg:.1f} deg  [{c.fit}; "
                      f"original IoU fit ({c.iou_xy[0]:.1f}, {c.iou_xy[1]:.1f}) yaw {c.iou_yaw:.0f}]")
            overlay = draw_overlay(img, per.calib, per.markers, per.cubes, per.red_zone, cfg)
            for c in per.cubes:  # outline points used for the top-face edges (cyan)
                if c.edge_px is not None:
                    for q in c.edge_px.astype(int):
                        cv2.circle(overlay, tuple(q), 1, (255, 255, 0), -1)
            if not todo:
                cv2.imwrite(str(out / f"pick{k + 1}_overlay.png"), overlay)
                print("no cube left to pick")
                break
            slot, free, slot_info = choose_slot(img, per, cfg, zone_xy)
            if not free:
                cv2.imwrite(str(out / f"pick{k + 1}_overlay.png"), overlay)
                print(f"red zone full ({slot_info}): stop")
                break
            c = min(todo, key=lambda c: np.hypot(*c.xyz[:2]))
            frames, info = plan_pick_place(kin, c.xyz, c.yaw_deg, place_target(cfg, slot), cfg,
                                           flip_place_roll=args.flip_place_roll)
            entry = {"red_zone": np.round(zone_xy, 1).tolist(), "red_zone_how": zone_how,
                     "cube_xy": c.xyz[:2].round(1).tolist(), "cube_yaw": round(float(c.yaw_deg), 1),
                     "cube_fit": c.fit, "cube_iou_xy": np.round(c.iou_xy, 1).tolist(), "cube_iou_yaw": c.iou_yaw,
                     "slot": slot.round(1).tolist(), **slot_info}
            if frames is None:
                print("  plan failed:", info)
                entry["plan_error"] = info
                unreachable.append(c.xyz[:2])
                log["picks"].append(entry)
                continue
            draw_plan(overlay, per.calib, kin, frames)
            cv2.imwrite(str(out / f"pick{k + 1}_overlay.png"), overlay)
            (out / f"pick{k + 1}_traj.json").write_text(json.dumps({"fps": cfg["motion"]["fps"], "frames": frames}))
            print(f"  -> cube ({c.xyz[0]:.1f}, {c.xyz[1]:.1f}) to slot ({slot[0]:.1f}, {slot[1]:.1f}); "
                  f"pitch {info['pitch_pick']}, {info['duration_s'] / args.speed:.1f} s")
            for w in ("warning", "warning_z"):
                if w in info:
                    print("  !", info[w])
            entry["plan"] = info
            log["picks"].append(entry)
            if not live:
                print("dry run: nothing moved (one plan shown; the robot would re-look after each pick)")
                break
            a = ask(f"  overlay: {out / f'pick{k + 1}_overlay.png'}\n  Enter = pick, s = skip this cube, q = quit: ", args)
            if a == "q":
                break
            if a == "s":
                unreachable.append(c.xyz[:2])
                continue

            # every tick (command + joints read back) -> pick<N>_traj.json 'ticks', even after Ctrl+C
            try:
                # start the plan from where the arm really is
                arm.waits = entry["gripper_waits"] = []
                arm.start_log()
                arm.move_to({j: frames[0][f"{j}.pos"] for j in JOINTS})
                i0 = 0
                if args.hover:
                    i_hover = max(i for i, f in enumerate(frames) if f["_phase"] == "to_cube")
                    arm.play(frames[:i_hover + 1])
                    i0 = i_hover + 1
                    if input("  above the cube: aligned? Enter = go down, a = abort (back to rest): ").strip().lower() == "a":
                        entry["aborted_at"] = "hover"
                        arm.move_to(rest)
                        unreachable.append(c.xyz[:2])
                        continue
                # down, close, then check the gripper before carrying anything
                i_close = max(i for i, f in enumerate(frames) if f["_phase"] == "close")
                arm.play(frames[i0:i_close + 1])
                time.sleep(0.3)
                g = arm.q()["gripper"]
                entry["gripper_after_close"] = round(g, 1)
                if g < min_grip:
                    print(f"  ! gripper closed to {g:.1f} (< {min_grip}): nothing grasped, back to rest")
                    entry["grasp_missed"] = True
                    arm.play([f for f in frames[i_close + 1:] if f["_phase"] == "lift"])
                    arm.move_to(rest)
                    continue
                print(f"  holding (gripper {g:.1f}), placing")
                arm.play(frames[i_close + 1:])
                time.sleep(0.5)
            finally:
                if arm.ticks:
                    (out / f"pick{k + 1}_traj.json").write_text(json.dumps(
                        {"fps": cfg["motion"]["fps"], "speed": args.speed, "joints": list(JOINTS),
                         "cube_xy": entry["cube_xy"], "cube_yaw": entry["cube_yaw"],
                         "gripper_after_close": entry.get("gripper_after_close"),
                         "frames": frames, "ticks": arm.ticks}))
                arm.ticks = None
    except KeyboardInterrupt:
        print("\nstopped (Ctrl+C): arm holds its position")
        log["interrupted"] = True
        arm.hold_here()
        if live:
            try:
                if input("Enter = go back to rest slowly, q = stay here: ").strip().lower() != "q":
                    arm.move_to(rest, 0.7)
            except KeyboardInterrupt:
                pass
    finally:
        (out / "log.json").write_text(json.dumps(log, indent=1, default=str))
        if live and not args.keep_torque:
            print("torque will be turned OFF: the arm should be at rest")
        arm.close()
        cam.close()
        print("log ->", out / "log.json")
        if video is not None:
            print("video ->", video)


if __name__ == "__main__":
    main()
