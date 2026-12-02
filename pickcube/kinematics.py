"""SO-101 inverse kinematics on the official URDF (so101_new_calib.urdf), in lerobot degrees.

World/base frame (mm): origin = shoulder_pan axis on the table, +x forward, +y robot's left, +z up
(= URDF base_link shifted so the pan axis is at x=y=0; base_link z=0 is the table).

Controlled point = the URDF gripper_frame_link plus `grasp_offset_tip_mm` (the cube center between
the jaws, fitted from the recorded grasps). The tool approach direction (-z of gripper_link) is held
at a pitch (-90 = straight down); wrist_roll turns the jaws to the cube's yaw.
Joint limits come from the lerobot calibration file (use_degrees=True: 0 deg = middle of range).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .urdf_kin import URDFChain

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
SOLVE = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
MAX_RES = 4095


def load_limits(calib_path: str | Path, margin_deg: float) -> dict[str, tuple[float, float]]:
    data = json.loads(Path(calib_path).expanduser().read_text())
    lim = {}
    for j in ARM:
        half = (data[j]["range_max"] - data[j]["range_min"]) / 2 * 360 / MAX_RES
        lim[j] = (-half + margin_deg, half - margin_deg)
    lim["gripper"] = (0.0, 100.0)
    return lim


def _wrap(a, period=360.0):
    return (a + period / 2) % period - period / 2


@dataclass
class IKResult:
    q: dict[str, float]
    pitch_deg: float
    ok: bool
    reason: str = ""


class SO101:
    def __init__(self, cfg: dict):
        r = cfg["robot"]
        self.r = r
        self.chain = URDFChain(r["urdf"])
        pa = self.chain.fk({}, "shoulder_link")[:3, 3] * 1000
        self.offset = np.array([pa[0], pa[1], 0.0])  # base_link -> world
        self.grasp_off = np.r_[r.get("grasp_offset_tip_mm", [0.0, 0.0]), 0.0, 1.0]
        self.held_off = np.r_[r.get("held_offset_tip_mm", r.get("grasp_offset_tip_mm", [0.0, 0.0])), 0.0, 1.0]
        self.limits = load_limits(r["calibration_file"], r["limit_margin_deg"])
        m = cfg["motion"]
        self.pitch_pref, self.pitch_min, self.pitch_max = m["preferred_pitch_deg"], m["min_pitch_deg"], m["max_pitch_deg"]
        self._last = None

    def holding(self) -> "SO101":
        """Same arm, but the controlled point is where a grasped cube sits between the closed jaws."""
        import copy

        k = copy.copy(self)
        k.grasp_off = self.held_off
        k._last = None
        return k

    # ---------------------------------------------------------------- FK
    def _T(self, q, link=None):
        T = self.chain.fk(q, link)
        T = T.copy()
        T[:3, 3] = T[:3, 3] * 1000 - self.offset
        return T

    def grasp_point(self, q) -> np.ndarray:
        return (self._T(q) @ self.grasp_off)[:3]

    def approach(self, q) -> np.ndarray:
        return -self._T(q, "gripper_link")[:3, 2]

    def jaw_dir_world_deg(self, q) -> float:
        x = self._T(q, "gripper_link")[:3, 0]
        return float(np.rad2deg(np.arctan2(x[1], x[0])))

    def fk_points(self, q) -> dict[str, np.ndarray]:
        pts = [p * 1000 - self.offset for p in self.chain.joint_points(q)]
        return {"chain": np.array(pts), "tip": self.grasp_point(q)}

    # ---------------------------------------------------------------- IK
    def within(self, q) -> str:
        for j in ARM + ("gripper",):
            lo, hi = self.limits[j]
            if not (lo - 1e-6 <= q[j] <= hi + 1e-6):
                return f"{j}={q[j]:.1f} outside [{lo:.1f}, {hi:.1f}]"
        return ""

    def _solve(self, target, d, roll, grip, seed, w=150.0):
        """Damped Gauss-Newton on 4 joints: grasp point (3) + tool pitch (1) -> square system.
        Returns q, position error (mm), pitch error (deg)."""
        lo = np.array([self.limits[j][0] for j in SOLVE])
        hi = np.array([self.limits[j][1] for j in SOLVE])
        sin_p = d[2]

        def q_of(v):
            return {**dict(zip(SOLVE, v)), "wrist_roll": roll, "gripper": grip}

        def resid(v):
            q = q_of(v)
            return np.r_[self.grasp_point(q) - target, w * (self.approach(q)[2] - sin_p)]

        v = np.clip(np.asarray(seed, float), lo, hi)
        r = resid(v)
        lam = 1e-3
        for _ in range(25):
            if np.abs(r).max() < 0.05:
                break
            J = np.empty((4, 4))
            for i in range(4):
                dv = np.zeros(4)
                dv[i] = 0.05
                J[:, i] = (resid(v + dv) - r) / 0.05
            step = np.linalg.solve(J.T @ J + lam * np.eye(4), J.T @ r)
            v2 = np.clip(v - step, lo, hi)
            r2 = resid(v2)
            if r2 @ r2 < r @ r:
                v, r, lam = v2, r2, max(lam / 3, 1e-6)
            else:
                lam *= 10
                if lam > 1e4:
                    break
        pe = float(np.linalg.norm(r[:3]))
        de = float(np.rad2deg(abs(np.arcsin(np.clip(r[3] / w + sin_p, -1, 1)) - np.arcsin(sin_p))))
        return q_of(v), pe, de

    def _seeds(self, target, prev):
        pan = -np.rad2deg(np.arctan2(target[1], target[0]))  # +pan turns towards -y
        seeds = [] if prev is None else [np.array([prev[j] for j in SOLVE])]
        seeds += [np.array([pan, 0.0, 0.0, 80.0]), np.array([pan, 30.0, -30.0, 80.0]), np.array([pan, -30.0, 40.0, 60.0])]
        return seeds

    def ik(self, tip_xyz, grip: float, cube_yaw_deg: float | None = None, pitch_deg: float | None = None,
           prev_roll: float | None = None, roll_q: float | None = None, prev_q: dict | None = None,
           tol_deg: float = 2.0) -> IKResult:
        target = np.asarray(tip_xyz, float)
        u = target[:2] / max(np.linalg.norm(target[:2]), 1e-6)
        pitches = [pitch_deg] if pitch_deg is not None else sorted(
            np.arange(min(self.pitch_min, self.pitch_max), max(self.pitch_min, self.pitch_max) + 0.01, 5.0),
            key=lambda p: abs(p - self.pitch_pref))
        reason = "unreachable"
        if np.hypot(*target[:2]) > 480 or target[2] > 400:
            return IKResult({}, float("nan"), False, "out of reach")
        for p in pitches:
            pr = np.deg2rad(p)
            d = np.r_[np.cos(pr) * u, np.sin(pr)]
            roll = roll_q if roll_q is not None else (prev_roll if prev_roll is not None else 0.0)
            for _ in range(3 if roll_q is None and cube_yaw_deg is not None else 1):
                best = None
                for s in self._seeds(target, prev_q or self._last):
                    q, pe, de = self._solve(target, d, roll, grip, s)
                    if best is None or pe + de < best[1] + best[2]:
                        best = (q, pe, de)
                    if pe < 0.5 and de < 0.5:
                        break
                q = best[0]
                if best[1] > 1.5 or best[2] > tol_deg:
                    break  # this pitch does not reach: no point turning the wrist
                if roll_q is None and cube_yaw_deg is not None:
                    new_roll = self.roll_for_yaw(q, cube_yaw_deg, prev_roll)
                    if abs(new_roll - roll) < 0.2:
                        break
                    roll = new_roll
            q, pe, de = best
            if pe > 1.5 or de > tol_deg:
                reason = f"pitch {p:.0f}: error {pe:.1f} mm / {de:.1f} deg"
                continue
            why = self.within(q)
            if not why:
                z = self.fk_points(q)["chain"][3:-2, 2]  # elbow .. wrist joints above the table
                if (z < 5).any():
                    why = "link below table"
            if not why:
                self._last = q
                return IKResult(q, float(p), True)
            reason = why
        return IKResult({}, float("nan"), False, reason)

    def roll_for_yaw(self, q, cube_yaw_deg, prev_roll=None) -> float:
        """wrist_roll that turns the jaws' closing direction onto a cube face normal (cube is
        90-deg symmetric, jaws 180-deg). For a downward tool, +roll turns the jaws counter-clockwise."""
        cur = self.jaw_dir_world_deg(q)
        base = q["wrist_roll"] + _wrap(cube_yaw_deg - cur, 90.0)
        ref = prev_roll if prev_roll is not None else 0.0
        lo, hi = self.limits["wrist_roll"]
        cands = [base + 90 * k for k in range(-4, 5) if lo <= base + 90 * k <= hi]
        if not cands:
            return q["wrist_roll"]

        def tilt(c):
            # when the tool is not vertical, prefer the jaw orientation whose closing axis stays
            # horizontal: otherwise the grasp offset tilts and one finger digs into the table
            qc = {**q, "wrist_roll": c}
            return abs((self.grasp_point(qc) - self._T(qc)[:3, 3])[2])

        return min(cands, key=lambda c: (round(tilt(c) / 3.0), abs(c - ref)))
