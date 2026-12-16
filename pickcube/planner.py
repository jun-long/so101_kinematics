"""Pick & place -> joint trajectory (lerobot action dicts, one per control tick).

Transit moves (rest -> above cube, above cube -> above red zone, -> rest) are interpolated in
joint space; the vertical moves near the cube / red zone are straight Cartesian lines solved
by IK with a fixed tool pitch and wrist roll, so the gripper goes straight down and up.

Sequence (per cube):
    rest -> hover above cube -> descend to pre_grasp_z -> open gripper to the max ->
    down to grasp_z -> close -> lift -> hover above red zone -> lower -> open -> up -> rest
"""

from __future__ import annotations

import numpy as np

from .kinematics import ARM, SO101

JOINTS = ARM + ("gripper",)


def _pitches(kin: SO101):
    lo, hi = sorted((kin.pitch_min, kin.pitch_max))
    return sorted(np.arange(lo, hi + 0.01, 2.5), key=lambda p: abs(p - kin.pitch_pref))


def common_pitch(kin: SO101, pts, yaw) -> float | None:
    """The most vertical tool pitch that reaches every point (with margin)."""
    for p in _pitches(kin):
        if all(kin.ik(pt, 0.0, yaw, pitch_deg=p, tol_deg=0.5).ok for pt in pts):
            return float(p)
    return None


def place_slots(cfg, center_xy) -> list[np.ndarray]:
    """Cube positions inside the red outline, laid out along its long side so that placed cubes do
    not touch (and are never stacked). center_xy = the detected red-zone center (base frame)."""
    from .vision import marker_frame

    pc, s = cfg["place"], float(cfg["cube"]["size_mm"])
    margin, gap = float(pc.get("slot_margin_mm", 10.0)), float(pc.get("slot_min_gap_mm", 15.0))
    L, W = pc["size_mm"]  # L along the marker 'up' direction, W along 'right'
    up, right = marker_frame(cfg)

    def along(length):
        n = max(1, int((length - 2 * margin + gap) // (s + gap)))
        if n == 1:
            return [0.0]
        span = length - 2 * margin - s
        return [-span / 2 + span * i / (n - 1) for i in range(n)]

    c = np.asarray(center_xy, float)[:2]
    slots = [c + a * up + b * right for a in along(L) for b in along(W)]
    # first slot (nearest the robot, filled first) / second slot (the other one): moved this much
    # further out along the line from the zone center (+ = towards the red outline's edge, - = inwards)
    if len(slots) > 1:
        i1 = min(range(len(slots)), key=lambda k: float(np.hypot(*slots[k])))
        for k in range(len(slots)):
            shift = float(pc.get("first_slot_shift_mm" if k == i1 else "second_slot_shift_mm", 0.0))
            d = slots[k] - c
            if shift and np.linalg.norm(d) > 1e-6:
                slots[k] = slots[k] + shift * d / np.linalg.norm(d)
    return slots


def place_target(cfg, slot) -> np.ndarray:
    """Where to aim so the cube lands on the slot: slot + config correction.place_xy_offset_mm."""
    return np.asarray(slot, float)[:2] + np.asarray(cfg.get("correction", {}).get("place_xy_offset_mm", [0.0, 0.0]), float)


def in_place_zone(cfg, center_xy, xy, margin_mm: float = 0.0) -> bool:
    """Is xy inside the red outline centred at center_xy (grown by margin_mm)?"""
    from .vision import marker_frame

    L, W = cfg["place"]["size_mm"]
    up, right = marker_frame(cfg)
    d = np.asarray(xy, float)[:2] - np.asarray(center_xy, float)[:2]
    return abs(d @ up) <= L / 2 + margin_mm and abs(d @ right) <= W / 2 + margin_mm


def choose_place_slot(cfg, center_xy, occupied=(), taken=None) -> tuple[np.ndarray, bool]:
    """Free slot nearest the robot; (slot, free). occupied = xy of cubes already placed; taken =
    per-slot flags seen in the image (pipeline.slot_occupied). If every slot is taken, the one
    farthest from the placed cubes is returned with free=False (the caller should not place)."""
    slots = place_slots(cfg, center_xy)
    if taken is not None:
        occupied = [*occupied, *[sl for sl, t in zip(slots, taken) if t]]
    clear = float(cfg["cube"]["size_mm"]) + float(cfg["place"].get("slot_min_gap_mm", 15.0)) * 0.6
    occ = [np.asarray(o, float)[:2] for o in occupied]

    def dmin(sl):
        return min((float(np.hypot(*(sl - o))) for o in occ), default=1e9)

    free = [sl for sl in slots if dmin(sl) >= clear]
    if free:
        return min(free, key=lambda sl: float(np.hypot(*sl))), True
    return max(slots, key=dmin), False


def choose_slot_by_count(cfg, center_xy, cubes_xy) -> tuple[np.ndarray, bool]:
    """place.slot_mode "count": (slot, free) from the cubes already inside the red zone.
    0 cubes -> the slot nearest the robot; 1 cube -> the slot farther from it along the zone's long
    side, pushed further out if it would be closer than size + 0.6 * slot_min_gap_mm (at most until
    the cube's edge is on the red outline; beyond that: no room); as many cubes as slots -> full."""
    from .vision import marker_frame

    pc, s = cfg["place"], float(cfg["cube"]["size_mm"])
    slots = place_slots(cfg, center_xy)
    near = min(slots, key=lambda sl: float(np.hypot(*sl)))
    cubes = [np.asarray(c, float)[:2] for c in cubes_xy]
    if not cubes:
        return near, True
    if len(cubes) >= len(slots):
        return near, False
    up, _ = marker_frame(cfg)
    c0 = np.asarray(center_xy, float)[:2]
    u_cubes = [float((c - c0) @ up) for c in cubes]
    clear = s + float(pc.get("slot_min_gap_mm", 15.0)) * 0.6
    u_max = float(pc["size_mm"][0]) / 2 - s / 2  # cube edge on the outline
    best = None
    for sl in sorted(slots, key=lambda sl: -min(abs(float((sl - c0) @ up) - u) for u in u_cubes)):
        u = float((sl - c0) @ up)
        for uc in u_cubes:  # push away from a cube that is too close
            if abs(u - uc) < clear:
                u = uc + clear * (1.0 if u >= uc else -1.0)
        if abs(u) <= u_max + 1e-6 and all(abs(u - uc) >= clear - 1e-6 for uc in u_cubes):
            best = sl + (u - float((sl - c0) @ up)) * up
            break
    return (best, True) if best is not None else (near, False)


def plan_pick_place(kin: SO101, cube_xyz, cube_yaw, place_xy, cfg, max_step_deg: float = 2.0):
    """Returns (frames, info) or (None, reason). frames: [{'shoulder_pan.pos': .., ..., '_phase', '_tip'}]."""
    m, r = cfg["motion"], cfg["robot"]
    g_open, g_closed = float(r["gripper_open"]), float(r["gripper_closed"])
    fps = m["fps"]
    cx, cy = cube_xyz[:2]
    px, py = place_xy
    P = {
        "hover": np.array([cx, cy, m["hover_z_mm"]]),
        "pre": np.array([cx, cy, m["pre_grasp_z_mm"]]),
        "grasp": np.array([cx, cy, m["grasp_z_mm"]]),
        "lift": np.array([cx, cy, m["lift_z_mm"]]),
        "place_hover": np.array([px, py, m["lift_z_mm"]]),
        "release": np.array([px, py, cfg["place"]["release_z_mm"]]),
    }
    p_pick = common_pitch(kin, [P["hover"], P["pre"], P["grasp"], P["lift"]], cube_yaw)
    if p_pick is None:
        return None, f"cube at ({cx:.0f},{cy:.0f}) not reachable with a straight approach"
    held = kin.holding()  # after closing, the cube sits against the fixed finger
    # place.release_pitch_deg: fixed tool pitch over the red zone (< -90 = the jaw tips lean back
    # towards the robot), so the opening jaw does not drag the cube; if it does not reach, the most
    # vertical pitch that does (as without the setting)
    p_place, rp = None, cfg["place"].get("release_pitch_deg")
    if rp is not None and all(held.ik(pt, 0.0, None, pitch_deg=float(rp), tol_deg=0.5).ok
                              for pt in (P["place_hover"], P["release"])):
        p_place = float(rp)
    if p_place is None:
        p_place = common_pitch(held, [P["place_hover"], P["release"]], None)
    if p_place is None:
        return None, f"red zone at ({px:.0f},{py:.0f}) not reachable"

    rest = {j: float(r["rest_q"][j]) for j in ARM}
    frames: list[dict] = []

    def add(q, phase):
        f = {f"{j}.pos": float(q[j]) for j in JOINTS}
        f["_phase"], f["_tip"] = phase, [float(v) for v in kin.grasp_point(q)]
        frames.append(f)

    def cur():
        return {j: frames[-1][f"{j}.pos"] for j in JOINTS}

    def joint_move(q_to, phase):
        q0 = cur()
        d = max(abs(q_to[j] - q0[j]) for j in ARM)
        n = max(1, int(np.ceil(d / max_step_deg)))
        for i in range(1, n + 1):
            add({j: q0[j] + (q_to[j] - q0[j]) * i / n for j in JOINTS}, phase)

    def cart_move(to, pitch, phase, arm=kin):
        """Straight line of the controlled point, wrist roll held, warm-started frame to frame."""
        q0 = cur()
        a = arm.grasp_point(q0)
        n = max(1, int(np.ceil(np.linalg.norm(to - a) / m["step_mm"])))
        prev = q0
        for i in range(1, n + 1):
            pt = a + (to - a) * i / n
            res = arm.ik(pt, q0["gripper"], pitch_deg=pitch, roll_q=q0["wrist_roll"], prev_q=prev)
            if not res.ok:  # warm start stuck at the pitch tolerance: retry from the default seeds
                res = arm.ik(pt, q0["gripper"], pitch_deg=pitch, roll_q=q0["wrist_roll"], tol_deg=3.0)
                if res.ok and max(abs(res.q[j] - prev[j]) for j in ARM) > 10:
                    res = res.__class__(res.q, res.pitch_deg, False, "fresh IK solution jumps > 10 deg")
            if not res.ok:
                raise RuntimeError(f"IK failed in '{phase}' at {np.round(pt, 1)}: {res.reason}")
            d = max(abs(res.q[j] - prev[j]) for j in ARM)  # split the step if a joint would jump
            k = max(1, int(np.ceil(d / max_step_deg)))
            for s in range(1, k + 1):
                add({j: prev[j] + (res.q[j] - prev[j]) * s / k for j in JOINTS}, phase)
            prev = res.q

    def gripper(to, phase, seconds=0.6):
        q0 = cur()
        n = max(1, int(seconds * fps))
        for i in range(1, n + 1):
            add({**q0, "gripper": q0["gripper"] + (to - q0["gripper"]) * i / n}, phase)

    def ik_point(pt, pitch, yaw=None, roll=None):
        res = kin.ik(pt, g_closed, yaw, pitch_deg=pitch, roll_q=roll, prev_q=cur())
        if not res.ok:
            raise RuntimeError(f"IK failed at {np.round(pt, 1)}: {res.reason}")
        return res.q

    def place_q():
        """Above the red zone. With place.align_to_zone (default), the wrist roll turns the held cube
        so its faces are parallel to the red outline (the jaws close on two opposite faces, so the
        jaw direction = a face normal); otherwise / if that is not reachable, the wrist roll is kept
        (other rolls are tried next, nearest first)."""
        r0 = cur()["wrist_roll"]
        if cfg["place"].get("align_to_zone", True):
            from .vision import marker_frame

            up, _ = marker_frame(cfg)
            zone_yaw = float(np.rad2deg(np.arctan2(up[1], up[0])))
            # 3 deg pitch tolerance, as cart_move's retry: the turned wrist sometimes misses 2 deg
            res = held.ik(P["place_hover"], g_closed, zone_yaw, pitch_deg=p_place, prev_roll=r0, prev_q=cur(),
                          tol_deg=3.0)
            if res.ok and held.ik(P["release"], g_closed, None, pitch_deg=p_place, roll_q=res.q["wrist_roll"],
                                  prev_q=res.q, tol_deg=3.0).ok:
                d = (held.jaw_dir_world_deg(res.q) - zone_yaw + 45) % 90 - 45
                if abs(d) < 3:
                    return res.q
        lo, hi = kin.limits["wrist_roll"]
        rolls = sorted({r0, *[r0 + k * 90 for k in (-2, -1, 1, 2)], 0.0}, key=lambda r: abs(r - r0))
        last = None
        for r in rolls:
            if not lo <= r <= hi:
                continue
            res = held.ik(P["place_hover"], g_closed, None, pitch_deg=p_place, roll_q=r, prev_q=cur())
            if res.ok and held.ik(P["release"], g_closed, None, pitch_deg=p_place, roll_q=r, prev_q=res.q).ok:
                return res.q
            last = res.reason
        raise RuntimeError(f"IK failed above the red zone: {last}")

    add({**rest, "gripper": g_closed}, "rest")
    joint_move(ik_point(P["hover"], p_pick, yaw=cube_yaw), "to_cube")
    cart_move(P["pre"], p_pick, "descend")
    gripper(g_open, "open_max")  # 快到設定高度時夾爪開到最大
    cart_move(P["grasp"], p_pick, "approach")
    gripper(g_closed, "close", 0.8)
    cart_move(P["lift"], p_pick, "lift")
    joint_move(place_q(), "to_place")
    cart_move(P["release"], p_place, "lower", held)
    # place.release_open / release_s: open only part way and slowly, so the jaw does not flick the cube
    # (defaults = the original: to gripper_open in 0.6 s)
    gripper(float(cfg["place"].get("release_open", g_open)), "release", float(cfg["place"].get("release_s", 0.6)))
    cart_move(P["place_hover"], p_place, "retreat", held)
    # place.close_empty_at: close the empty jaw part way back to rest (arm stopped), not above the red
    # zone: closing there passes the gripper value of a held cube at the same pose as arriving with
    # one, and the policy then placed again (v6). None = the original (close above the red zone).
    f_close = cfg["place"].get("close_empty_at")
    if f_close is None:
        gripper(g_closed, "close_empty", 0.4)
        joint_move({**rest, "gripper": g_closed}, "rest")
    else:
        q0 = cur()
        joint_move({j: q0[j] + (rest[j] - q0[j]) * float(f_close) for j in ARM} | {"gripper": q0["gripper"]}, "return")
        gripper(g_closed, "close_empty", 0.4)
        joint_move({**rest, "gripper": g_closed}, "rest")

    q = np.array([[f[f"{j}.pos"] for j in ARM] for f in frames])
    jump = float(np.abs(np.diff(q, axis=0)).max())
    transit_z = min(f["_tip"][2] for f in frames if f["_phase"] in ("to_cube", "to_place"))
    info = {"pitch_pick": p_pick, "pitch_place": p_place, "max_joint_step_deg": round(jump, 2),
            "min_tip_z_in_transit_mm": round(transit_z, 1), "n_frames": len(frames),
            "duration_s": round(len(frames) / fps, 1)}
    if jump > m["max_joint_step_deg"]:
        info["warning"] = f"joint step {jump:.1f} deg > {m['max_joint_step_deg']}"
    if transit_z < 30:
        info["warning_z"] = f"tip dips to {transit_z:.0f} mm during a transit move"
    return frames, info
