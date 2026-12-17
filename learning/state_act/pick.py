"""v3: one pick-and-place per episode ("segment").

The outer program (perception + scheduling, no images into ACT) decides which cube and which red-zone
slot; the policy gets that one target and the 6 joint angles, and outputs the 6 joint commands plus
a 7th value, **progress** (0 = leaving the photo pose, 1 = back at the photo pose after the release).
The outer program ends the segment when the highest progress seen so far is >= DONE_PROGRESS and the
arm is back at rest (start and end of a segment look the same to the policy, so only the outer
program, which remembers the progress, can tell them apart).

observation.environment_state (8 floats, ENV_NAMES):
    x_mm, y_mm, sin(4 yaw), cos(4 yaw)  target cube (base frame, detected)
    grasp_roll_deg, place_roll_deg      wrist_roll the IK planner uses at the grasp / the release
    slot_x_mm, slot_y_mm                where to put it (place_target of the chosen red-zone slot)
"""

from __future__ import annotations

import numpy as np

from .common import JOINTS, TASK  # noqa: F401
from .target import (ACTION_NAMES, GripHold, PlaceRollLock, DONE_PROGRESS, ENV_NAMES, PHASE_END, POST_HOLD_S, PRE_HOLD_S,  # noqa: F401
                     SEG_NAMES, TRUE_NAMES, encode_target, features, phase_progress, target_env)
from .sim import (RecEpisode, choose_place_slot, choose_slot, mj_sim, perceive, place_slots, place_target,  # noqa: F401
                  plan_pick_place, slot_dark_fraction)

def plan_target(ep, cfg, per, zone_xy, img, unreachable=()):
    """The outer program's choice (same rules as run_real / record_auto): nearest cube outside the red
    zone, free slot nearest the robot. Returns (cube, slot, frames, why) -- frames None if not
    possible; cube None when nothing is left to do."""
    todo = [c for c in per.cubes if not mj_sim.in_red_zone(cfg, c.xyz[:2], -15)
            and not any(np.hypot(*(c.xyz[:2] - b)) < 10 for b in unreachable)]
    if not todo:
        return None, None, None, "done"
    slot, free, _ = choose_slot(img, per, cfg, zone_xy)
    if not free:
        return None, None, None, "red zone full"
    c = min(todo, key=lambda c: np.hypot(*c.xyz[:2]))
    try:
        frames, why = plan_pick_place(ep.kin, c.xyz, c.yaw_deg, place_target(cfg, slot), cfg)
    except Exception as e:  # noqa: BLE001
        frames, why = None, repr(e)
    return c, slot, frames, why


def nearest_true(ep, xy):
    P = [p for p, _, _ in ep.cube_poses()]
    k = int(np.argmin([np.hypot(*(p[:2] - np.asarray(xy[:2]))) for p in P]))
    return k, float(np.hypot(*(P[k][:2] - np.asarray(xy[:2]))))


def cube_ok(ep, cfg, k) -> bool:
    """Placed = the whole cube inside the red outline (not only its center) and lying flat."""
    p, yaw, _ = ep.cube_poses()[k]
    return bool(mj_sim.cube_in_red_zone(cfg, p[:2], yaw)) and bool(p[2] < cfg["cube"]["size_mm"] / 2 + 5)


def true_yaws(ep):
    """True cube yaw (deg, wrapped to +-45) in cube_poses order."""
    return [float(y) for _, y, _ in ep.cube_poses()]


def record_segments(cfg, cubes, cam, method="selfcal", max_picks=4, match_mm=25.0) -> tuple[list, dict]:
    """Run the IK planner on one layout, one recorded segment per pick. Returns (segments, info);
    segment = {ok, state (T,6), action (T,7), env (8,), cube_true (4,), segment (3,), info}."""
    ep = RecEpisode(cfg, cubes, cam)
    fps = cfg["motion"]["fps"]
    info = {"cubes": [list(map(float, c)) for c in cubes], "camera_f_px": float(cam.K[0, 0]), "segments": []}
    if ep.jaw_speed is not None:
        info["jaw_speed"] = round(ep.jaw_speed, 1)
    segs = []
    try:
        ep.hold(0.5)  # settle
        zone_xy, unreachable = None, []
        for pick in range(max_picks):
            img = ep.camera_image()
            per = perceive(img, cfg, ep.kin, ep.state(), method)
            if per.error:
                info["error"] = per.error
                break
            zone_xy = per.place_xy if zone_xy is None else zone_xy
            c, slot, frames, why = plan_target(ep, cfg, per, zone_xy, img, unreachable)
            if c is None:
                info["end"] = why
                break
            if frames is None:
                unreachable.append(c.xyz[:2])
                info["segments"].append({"plan_error": why})
                continue
            k, err = nearest_true(ep, c.xyz)
            yaw_t = true_yaws(ep)[k]
            pt = ep.cube_poses()[k][0]
            left = sum(not mj_sim.in_red_zone(cfg, p[:2], -15) for p, _, _ in ep.cube_poses())
            env = target_env(cfg, c, slot, frames)
            prog = phase_progress(frames)
            ep.states, ep.actions = [], []
            ep.recording = True
            ep.hold(PRE_HOLD_S)
            n0 = len(ep.actions)
            ep.waits = []
            idx = ep.execute(frames)  # frame index of every tick (gripper waits repeat their frame)
            n1 = len(ep.actions)
            ep.hold(POST_HOLD_S)
            ep.recording = False
            P = np.zeros(len(ep.actions), np.float32)
            P[n0:n1] = prog[np.asarray(idx)]
            P[n1:] = 1.0
            ok = cube_ok(ep, cfg, k) and err <= match_mm
            a = np.radians(4 * yaw_t)
            segs.append({"ok": ok, "state": np.asarray(ep.states, np.float32),
                         "action": np.c_[np.asarray(ep.actions, np.float32), P],
                         "env": env, "cube_true": np.array([pt[0], pt[1], np.sin(a), np.cos(a)], np.float32),
                         "segment": np.array([pick, left, err], np.float32)})
            info["segments"].append({"pick": pick, "ok": bool(ok), "detected": [round(float(v), 1) for v in (*c.xyz[:2], c.yaw_deg)],
                                     **({"fit": c.fit} if hasattr(c, "fit") else {}),
                                     "true": [round(float(pt[0]), 1), round(float(pt[1]), 1), round(yaw_t, 1)],
                                     "detect_err_mm": round(err, 1), "slot": [round(float(v), 1) for v in place_target(cfg, slot)],
                                     "grasp_roll": round(float(env[4]), 1), "place_roll": round(float(env[5]), 1),
                                     "frames": int(len(P)), "seconds": round(len(P) / fps, 1),
                                     **({"gripper_waits": ep.waits} if ep.waits else {})})
    except Exception as e:  # noqa: BLE001
        info["error"] = repr(e)
    # (xy, whole cube inside the red outline, center inside)
    info["final"] = [(p[:2].round(1).tolist(), bool(mj_sim.cube_in_red_zone(cfg, p[:2], yaw)), bool(mj_sim.in_red_zone(cfg, p[:2])))
                     for p, yaw, _ in ep.cube_poses()]
    info["all_placed"] = all(f[1] for f in info["final"])
    ep.close()
    return segs, info

