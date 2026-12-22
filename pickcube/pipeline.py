"""One camera image -> markers, view calibration, red zone, cubes (base frame). Shared by the
real-image script and the MuJoCo simulation."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import marker_to_base
from .kinematics import SO101
from .vision import (calibrate_view, detect_cubes, detect_markers, detect_red_zone, fixed_view, localize_cube,
                     marker_masks_px, robot_mask_px)


@dataclass
class Perception:
    markers: dict
    calib: object | None
    red_zone: tuple | None
    place_xy: np.ndarray | None
    cubes: list = field(default_factory=list)  # CubeDetection with .xyz, .yaw_deg
    binary: np.ndarray | None = None
    error: str = ""
    robot_px: list = field(default_factory=list)  # image polygons of the arm (masked out)


def perceive(img, cfg, kin: SO101, q_state: dict, method: str = "auto", calibrate: bool = True) -> Perception:
    """calibrate=False (ablation): the view is not calibrated from the markers of this photo; the fixed
    P0 view (config/p0_view.json) is used instead, and the markers need not be visible."""
    mk = detect_markers(img, cfg)
    size = (img.shape[1], img.shape[0])
    if calibrate:
        if len(mk) < 4:
            return Perception(mk, None, None, None, error=f"only markers {sorted(mk)} visible")
        calib = calibrate_view(mk, cfg, method, size)
    else:
        calib = fixed_view(cfg, method, size)
    v = cfg.get("vision", {})
    prior = marker_to_base(cfg, cfg["place"]["center_marker_mm"])
    rz = detect_red_zone(img, calib, prior, max_dist_mm=v.get("red_zone_max_dist_mm", 80.0))
    excl = []
    if rz is not None:
        c = rz[1].mean(0)
        excl = [(rz[1] - c) * v.get("red_zone_exclude_scale", 1.25) + c]
    if calib.P is not None:
        excl += robot_mask_px(kin, q_state, calib, radius_mm=v.get("robot_mask_radius_mm", 45.0),
                              tip_radius_mm=v.get("robot_mask_tip_radius_mm", 25.0))
    dets, binm, _ = detect_cubes(img, calib, cfg, excl)
    off = np.asarray(cfg.get("correction", {}).get("cube_xy_offset_mm", [0.0, 0.0]), float)
    for d in dets:
        localize_cube(d, calib, cfg, img.shape)
        d.xyz[:2] += off  # config correction.cube_xy_offset_mm
    place = rz[0][:2] if rz is not None else prior
    robot_px = excl[1:] if rz is not None else excl
    return Perception(mk, calib, rz, np.asarray(place, float), dets, binm, robot_px=robot_px)


def zone_cubes_xy(img, per: Perception, cfg, zone_xy, margin_mm: float = 5.0) -> list[np.ndarray]:
    """Cubes already inside the red zone (grown by margin_mm): dark blobs (HSV value < cube.max_gray,
    so the bright red outline does not count, as in slot_dark_fraction) on the cubes' top-face plane.
    A blob about twice a cube's top face counts as two cubes. Returns their xy (base frame)."""
    from .vision import marker_frame

    s = float(cfg["cube"]["size_mm"])
    up, right = marker_frame(cfg)
    L, W = cfg["place"]["size_mm"]
    c = np.asarray(zone_xy, float)[:2]
    a, b = L / 2 + margin_mm, W / 2 + margin_mm
    poly = np.array([c - a * up - b * right, c + a * up - b * right, c + a * up + b * right, c - a * up + b * right])
    uv = per.calib.world_to_px(np.column_stack([poly, np.full(4, s)]))
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 255)
    for ex in list(per.robot_px) + marker_masks_px(cfg, per.calib):
        cv2.fillPoly(m, [np.round(ex).astype(np.int32)], 0)
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    dark = ((v < cfg["cube"]["max_gray"]) & (m > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    top = np.array([[-s / 2, -s / 2], [s / 2, -s / 2], [s / 2, s / 2], [-s / 2, s / 2]]) + c
    face = float(cv2.contourArea(per.calib.world_to_px(np.column_stack([top, np.full(4, s)])).astype(np.float32)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.3 * face:
            continue
        ys, xs = np.nonzero(lab == i)
        u = (per.calib.px_to_world(np.column_stack([xs, ys]).astype(float), s)[:, :2] - c) @ up
        w = (per.calib.px_to_world(np.column_stack([xs, ys]).astype(float), s)[:, :2] - c) @ right
        lo, hi, wm = float(np.percentile(u, 2)), float(np.percentile(u, 98)), float(np.median(w))
        # longer than ~1.65 cubes along the zone = two cubes touching (the side faces of one cube in a
        # tilted view add at most ~15 mm): one at each end; else one cube in the middle
        us = [lo + s / 2, hi - s / 2] if hi - lo > 1.65 * s else [(lo + hi) / 2]
        out += [c + uu * up + wm * right for uu in us]
    return out


def choose_slot(img, per: Perception, cfg, zone_xy) -> tuple[np.ndarray, bool, dict]:
    """Where to put the next cube in the red zone centred at zone_xy: (slot, free, info).
    place.slot_mode "count": from the cubes seen inside the zone (planner.choose_slot_by_count);
    "dark" (default, the original): dark-pixel fraction of each fixed slot (slot_occupied)."""
    from .planner import choose_place_slot, choose_slot_by_count, place_slots

    if cfg["place"].get("slot_mode", "dark") == "count":
        inside = zone_cubes_xy(img, per, cfg, zone_xy)
        slot, free = choose_slot_by_count(cfg, zone_xy, inside)
        return slot, free, {"slot_mode": "count", "cubes_in_zone": [np.round(c, 1).tolist() for c in inside]}
    dark = slot_dark_fraction(img, per.calib, cfg, place_slots(cfg, zone_xy))
    taken = [f > cfg["place"].get("slot_max_dark", 0.06) for f in dark]
    slot, free = choose_place_slot(cfg, zone_xy, taken=taken)
    return slot, free, {"slot_mode": "dark", "slots_taken": taken, "slots_dark": [round(f, 3) for f in dark]}


def slot_dark_fraction(img, calib, cfg, slots, clear_mm: float | None = None) -> list[float]:
    """Fraction of dark pixels where the top face of a new cube (+ clear_mm all round) would be, at
    each red-zone slot. Any cube in the way -- wherever it was put, by the robot or by hand -- has its
    top face there. Only the top-face plane (z = cube size) is used: the side faces of a cube in the
    neighbouring slot spread towards it in a tilted view. Dark = HSV value below cube.max_gray, so the
    bright red outline does not count. (Tuned on 40 random MuJoCo cameras: free slot <= 0.015,
    taken >= 0.42, a cube 5 mm into the slot's space >= 0.043; real recorded end frames >= 0.11.)"""
    if clear_mm is None:
        clear_mm = cfg.get("vision", {}).get("slot_clear_mm", 3.0)
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    s = float(cfg["cube"]["size_mm"])
    half = s / 2 + clear_mm
    sq = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    out = []
    for c in slots:
        m = np.zeros(v.shape, np.uint8)
        uv = calib.world_to_px(np.column_stack([sq + np.asarray(c)[:2], np.full(4, s)]))
        cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 255)
        px = v[m > 0]
        out.append(float((px < cfg["cube"]["max_gray"]).mean()) if px.size else 1.0)
    return out


def slot_occupied(img, calib, cfg, slots) -> list[bool]:
    """Is the space of each red-zone slot already (partly) taken by a cube? Placed cubes are masked
    out of detect_cubes, so this is checked directly in the image."""
    return [f > cfg["place"].get("slot_max_dark", 0.06) for f in slot_dark_fraction(img, calib, cfg, slots)]
