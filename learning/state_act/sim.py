"""MuJoCo episodes on top of so101_kinematics (same scene, perception and IK planner as its
scripts/mj_run.py), recording every control tick as (observation.state, action)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

from .common import JOINTS, encode_cubes, use_kin  # noqa: E402

use_kin()

from pickcube import mj_sim  # noqa: E402
from pickcube.config import marker_to_base  # noqa: E402
from pickcube.pipeline import perceive, slot_dark_fraction  # noqa: E402
from pickcube.planner import choose_place_slot, place_slots, place_target, plan_pick_place  # noqa: E402
from pickcube.sim_scene import random_camera, red_zone_from_cfg  # noqa: E402
from pickcube.vision import marker_world_corners  # noqa: E402
from scripts.mj_run import Episode  # noqa: E402

# mj_sim writes the table texture to <ROOT>/outputs/mujoco/table_tex.png on every build: give each
# process its own folder so parallel workers do not read each other's half-written file
# (MJCF, the only other ROOT path, is resolved at import time)
import tempfile  # noqa: E402

mj_sim.ROOT = Path(tempfile.mkdtemp(prefix="state_act_mj_"))


# ------------------------------------------------------------------------------------ layouts
def allowed(cfg, p, min_base=110.0, marker_clear=60.0) -> bool:
    """Same rules as so101_kinematics sim_scene.sample_cubes: not on the red-zone paper, not near a
    marker, not on the robot base."""
    cx, cy, rw, rh = red_zone_from_cfg(cfg)
    if abs(p[0] - cx) < (rh + 60) / 2 + 25 and abs(p[1] - cy) < (rw + 50) / 2 + 25:
        return False
    if any(np.hypot(*(np.asarray(p) - np.asarray(v[:2]))) < marker_clear for v in cfg["markers"]["centers_mm"].values()):
        return False
    return float(np.hypot(*p)) >= min_base


def marker_grid(cfg, step_mm=30.0):
    """Grid points (base frame) every step_mm inside the rectangle of the 4 marker centers, laid out
    along the marker edges. Returns [(x, y)], and the marker-frame -> base yaw offset (deg)."""
    s = cfg["markers"]["size_mm"]
    lay = np.array([v for v in cfg["markers"]["layout_mm"].values()], float) + s / 2  # marker centers
    lo, hi = lay.min(0), lay.max(0)
    axes = []
    for k in range(2):
        n = int((hi[k] - lo[k]) // step_mm)
        start = (lo[k] + hi[k]) / 2 - n * step_mm / 2  # centered in the rectangle
        axes.append(start + step_mm * np.arange(n + 1))
    pts = [marker_to_base(cfg, [a, b]) for a in axes[0] for b in axes[1]]
    return [tuple(map(float, p)) for p in pts if allowed(cfg, p)], float(cfg["markers"].get("base_yaw_deg", 0.0))


# ------------------------------------------------------------------- region (v2: jittered cells)
# The task region = the rectangle of the 4 marker centers. A cube may be anywhere in it except where
# it physically cannot be: on a marker card, on the robot base, on the red-zone paper.
MARKER_CLEAR = 46.0  # marker half size 22.5 + cube half diagonal 21.2 + 2: no overlap at any yaw
BASE_CLEAR = 110.0


def _marker_rect(cfg):
    s = cfg["markers"]["size_mm"]
    lay = np.array([v for v in cfg["markers"]["layout_mm"].values()], float) + s / 2  # marker centers
    return lay.min(0), lay.max(0)


def _to_marker(cfg, p):
    """base -> marker frame (inverse of config.marker_to_base)."""
    o = marker_to_base(cfg, [0.0, 0.0])
    ex, ey = marker_to_base(cfg, [1.0, 0.0]) - o, marker_to_base(cfg, [0.0, 1.0]) - o
    d = np.asarray(p, float)[:2] - o
    return np.array([d @ ex, d @ ey])


def in_region(cfg, p, marker_clear=MARKER_CLEAR, min_base=BASE_CLEAR) -> bool:
    """Can a cube center be at p (base frame)? Inside the marker-center rectangle, clear of the marker
    cards (square distance in the marker frame), the robot base and the red-zone paper."""
    lo, hi = _marker_rect(cfg)
    m = _to_marker(cfg, p)
    if (m < lo).any() or (m > hi).any():
        return False
    s = cfg["markers"]["size_mm"]
    lay = np.array([v for v in cfg["markers"]["layout_mm"].values()], float) + s / 2
    if (np.abs(lay - m).max(1) < marker_clear).any():
        return False
    cx, cy, rw, rh = red_zone_from_cfg(cfg)
    if abs(p[0] - cx) < (rh + 60) / 2 + 25 and abs(p[1] - cy) < (rw + 50) / 2 + 25:
        return False
    return float(np.hypot(*np.asarray(p)[:2])) >= min_base


def region_cells(cfg, cell_mm=30.0):
    """The marker-center rectangle cut into cells of ~cell_mm (marker frame). Returns a list of
    (lo, hi) marker-frame corners, only cells with some allowed area."""
    lo, hi = _marker_rect(cfg)
    n = np.ceil((hi - lo) / cell_mm).astype(int)
    size = (hi - lo) / n
    cells = []
    for i in range(n[0]):
        for j in range(n[1]):
            a = lo + size * [i, j]
            b = a + size
            probe = [marker_to_base(cfg, a + (b - a) * [u, v]) for u in np.linspace(0, 1, 5) for v in np.linspace(0, 1, 5)]
            if any(in_region(cfg, q) for q in probe):
                cells.append((a, b))
    return cells


def sample_in_cell(cfg, rng, cell, tries=200):
    """A uniformly random allowed point (base frame) inside one marker-frame cell, or None."""
    a, b = cell
    for _ in range(tries):
        p = marker_to_base(cfg, rng.uniform(a, b))
        if in_region(cfg, p):
            return tuple(map(float, p))
    return None


def sample_region(cfg, rng, n, min_gap=60.0, avoid=(), tries=2000):
    """n uniformly random cube positions in the task region, >= min_gap apart (and from `avoid`)."""
    lo, hi = _marker_rect(cfg)
    out = []
    for _ in range(tries):
        if len(out) == n:
            break
        p = marker_to_base(cfg, rng.uniform(lo, hi))
        if in_region(cfg, p) and all(np.hypot(*(p - np.asarray(q[:2]))) >= min_gap for q in [*avoid, *out]):
            out.append(tuple(map(float, p)))
    return out


def pick_camera(cfg, rng, tilt_max=30.0):
    """A random camera that sees all 4 markers (as in mj_run)."""
    allpts = np.concatenate(list(marker_world_corners(cfg).values()))
    while True:
        c = random_camera(rng, cfg, tilt_max=tilt_max)
        uv, dep = c.project(allpts)
        if (dep > 0).all() and (uv[:, 0] > 5).all() and (uv[:, 0] < 635).all() and (uv[:, 1] > 5).all() and (uv[:, 1] < 475).all():
            return c


# ------------------------------------------------------------------------------------ episode
class RecEpisode(Episode):
    """mj_run's Episode, recording (state before the tick, commanded joints) at every tick."""

    def __init__(self, cfg, cubes, cam, viewer=False):
        self.states, self.actions = [], []
        self.recording = False
        super().__init__(cfg, cubes, cam, viewer=viewer)

    def cmd(self, q: dict):
        self.command(mj_sim.to_qpos(q, self.kg, self.po), q)

    def command(self, ctrl, q: dict | None = None):
        if self.recording:
            self.states.append([self.state()[j] for j in JOINTS])
            if q is None:
                q = mj_sim.from_qpos(ctrl, self.kg, self.po)
            self.actions.append([float(q[j]) for j in JOINTS])
        self.step_frame(ctrl)

    def hold(self, seconds):
        for _ in range(int(seconds * self.cfg["motion"]["fps"])):
            self.command(self.d.ctrl[:6].copy())

    def execute(self, frames, label=""):
        for f in frames:
            self.cmd({j: f[f"{j}.pos"] for j in JOINTS})

    def success(self) -> tuple[bool, list]:
        half = self.cfg["cube"]["size_mm"] / 2
        final = [(p[:2].round(1).tolist(), bool(mj_sim.in_red_zone(self.cfg, p[:2])), bool(p[2] < half + 5))
                 for p, _, _ in self.cube_poses()]
        return all(z and t for _, z, t in final), final


def scripted_episode(cfg, cubes, cam, method="selfcal", max_picks=3, settle_s=0.5, match_mm=25.0) -> dict:
    """Run the IK planner on one layout (same loop as run_real / record_auto) and record it.
    Returns {success, state (T,6), action (T,6), env_state (10,), cube_true (10,), info}."""
    ep = RecEpisode(cfg, cubes, cam)
    info = {"cubes": [list(map(float, c)) for c in cubes], "camera_f_px": float(cam.K[0, 0]), "picks": []}
    env = None
    try:
        ep.recording = True
        ep.hold(settle_s)  # still start, as in the recorded datasets
        ep.recording = False
        zone_xy, unreachable = None, []
        for _ in range(max_picks):
            img = ep.camera_image()
            per = perceive(img, cfg, ep.kin, ep.state(), method)
            if per.error:
                info["error"] = per.error
                break
            if env is None:  # first frame: what the policy will be told
                env = encode_cubes([(c.xyz[0], c.xyz[1], c.yaw_deg) for c in per.cubes])
                info["detected"] = [[round(float(c.xyz[0]), 1), round(float(c.xyz[1]), 1), round(float(c.yaw_deg), 1)]
                                    for c in per.cubes]
                # the first frame must show every cube (one each, within match_mm): otherwise the
                # policy would be told about fewer cubes than the teacher then picks
                near = [min((float(np.hypot(c.xyz[0] - t[0], c.xyz[1] - t[1])) for c in per.cubes), default=1e9)
                        for t in cubes]
                if len(per.cubes) != len(cubes) or max(near) > match_mm:
                    info["error"] = f"first frame: {len(per.cubes)} cube(s) detected for {len(cubes)}"
                    break
            if zone_xy is None:
                zone_xy = per.place_xy
            todo = [c for c in per.cubes if not mj_sim.in_red_zone(cfg, c.xyz[:2], -15)
                    and not any(np.hypot(*(c.xyz[:2] - b)) < 10 for b in unreachable)]
            if not todo:
                break
            dark = slot_dark_fraction(img, per.calib, cfg, place_slots(cfg, zone_xy))
            slot, free = choose_place_slot(cfg, zone_xy, taken=[f > cfg["place"].get("slot_max_dark", 0.06) for f in dark])
            if not free:
                info["error"] = "red zone full"
                break
            c = min(todo, key=lambda c: np.hypot(*c.xyz[:2]))
            frames, why = plan_pick_place(ep.kin, c.xyz, c.yaw_deg, place_target(cfg, slot), cfg)
            if frames is None:
                unreachable.append(c.xyz[:2])
                info["picks"].append({"plan_error": why})
                continue
            ep.recording = True
            ep.execute(frames)
            ep.hold(0.3)
            ep.recording = False
            info["picks"].append({"cube": c.xyz[:2].round(1).tolist(), "slot": slot.round(1).tolist()})
        ep.recording = True
        ep.hold(settle_s)
        ep.recording = False
    except Exception as e:  # noqa: BLE001  (IK failure inside the planner etc.)
        info["error"] = repr(e)
    ok, final = ep.success()
    info["final"] = final
    ep.close()
    return {"success": bool(ok and env is not None and "error" not in info), "info": info,
            "state": np.asarray(ep.states, np.float32), "action": np.asarray(ep.actions, np.float32),
            "env_state": env if env is not None else np.zeros(10, np.float32),
            "cube_true": encode_cubes(cubes)}
