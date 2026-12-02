"""One camera image -> markers, view calibration, red zone, cubes (base frame). Shared by the
real-image script and the MuJoCo simulation."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import marker_to_base
from .kinematics import SO101
from .vision import calibrate_view, detect_cubes, detect_markers, detect_red_zone, localize_cube, robot_mask_px


@dataclass
class Perception:
    markers: dict
    calib: object | None
    red_zone: tuple | None
    place_xy: np.ndarray | None
    cubes: list = field(default_factory=list)  # CubeDetection with .xyz, .yaw_deg
    binary: np.ndarray | None = None
    error: str = ""


def perceive(img, cfg, kin: SO101, q_state: dict, method: str = "auto") -> Perception:
    mk = detect_markers(img, cfg)
    if len(mk) < 4:
        return Perception(mk, None, None, None, error=f"only markers {sorted(mk)} visible")
    calib = calibrate_view(mk, cfg, method, (img.shape[1], img.shape[0]))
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
    return Perception(mk, calib, rz, np.asarray(place, float), dets, binm)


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
