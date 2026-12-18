"""v3 target encoding and progress labels: the parts of pick.py that need no simulator (MuJoCo),
so the real-robot program (scripts/run_real_policy.py) can use them. See pick.py for the design."""

from __future__ import annotations

import numpy as np

from .common import JOINTS, use_kin

use_kin()

from pickcube.planner import place_target  # noqa: E402

ENV_NAMES = ["x_mm", "y_mm", "sin4yaw", "cos4yaw", "grasp_roll_deg", "place_roll_deg", "slot_x_mm", "slot_y_mm"]
ACTION_NAMES = [f"{j}.pos" for j in JOINTS] + ["progress"]
TRUE_NAMES = ["true_x_mm", "true_y_mm", "true_sin4yaw", "true_cos4yaw"]
SEG_NAMES = ["pick_index", "cubes_left", "detect_err_mm"]

# progress at the END of each planner phase (plan_pick_place's _phase labels). phase_progress goes by
# the order the phases come in the plan, so the values only have to rise in that order:
#   v3-v7: to_cube, descend, open_max, approach, ...
#   v8 (motion.open_in_transit): to_cube (jaw opening on the way), open_max (wait at the hover point
#          until the jaw is fully open), descend, approach, ...
# Both orders use this one table. v3-v7 datasets were labelled with the old values (descend 0.20,
# open_max 0.25); nothing reads PHASE_END["descend"] / ["open_max"] at run time, so old models are not affected.
PHASE_END_V7 = {"to_cube": 0.15, "descend": 0.20, "open_max": 0.25, "approach": 0.30, "close": 0.35,
                "lift": 0.42, "to_place": 0.60, "lower": 0.65, "release": 0.72, "retreat": 0.78,
                "return": 0.84, "close_empty": 0.88, "rest": 1.00}  # "return": place.close_empty_at (v7)
PHASE_END = {"to_cube": 0.15, "open_max": 0.18, "descend": 0.24, "approach": 0.30, "close": 0.35,
             "lift": 0.42, "to_place": 0.60, "lower": 0.65, "release": 0.72, "retreat": 0.78,
             "return": 0.84, "close_empty": 0.88, "rest": 1.00}
# the run-time guards (GripHold, PlaceRollLock, run_real_policy.py hover / grip check) read only these phase
# ends, which are the same in both tables, so v3-v7 and v8 models are handled alike without knowing which
# table a model was trained with; only "descend" / "open_max" differ (dataset labels, never read at run time)
RUNTIME_PHASES = ("to_cube", "close", "lift", "to_place", "retreat")
assert all(PHASE_END[k] == PHASE_END_V7[k] for k in RUNTIME_PHASES), "a run-time phase end differs between v7 and v8"
DONE_PROGRESS = 0.9
PRE_HOLD_S = 0.3   # still at the photo pose before moving (progress 0)
POST_HOLD_S = 0.5  # still at the photo pose after returning (progress 1)


def features():
    f32 = "float32"
    return {
        "observation.state": {"dtype": f32, "shape": (6,), "names": [f"{j}.pos" for j in JOINTS]},
        "observation.environment_state": {"dtype": f32, "shape": (len(ENV_NAMES),), "names": ENV_NAMES},
        "action": {"dtype": f32, "shape": (len(ACTION_NAMES),), "names": ACTION_NAMES},
        "cube_true": {"dtype": f32, "shape": (len(TRUE_NAMES),), "names": TRUE_NAMES},
        "segment": {"dtype": f32, "shape": (len(SEG_NAMES),), "names": SEG_NAMES},
    }


def encode_target(xy, yaw_deg, grasp_roll, place_roll, slot_xy) -> np.ndarray:
    a = np.radians(4.0 * float(yaw_deg))
    return np.array([xy[0], xy[1], np.sin(a), np.cos(a), grasp_roll, place_roll, slot_xy[0], slot_xy[1]], np.float32)


def phase_progress(frames) -> np.ndarray:
    """Progress label of every planner frame: within a phase linear from the previous phase's end.
    The v8 table when "open_max" comes before "descend" (motion.open_in_transit), else the v3-v7 one."""
    ph = [f["_phase"] for f in frames]
    table = PHASE_END
    if "open_max" in ph and "descend" in ph and ph.index("descend") < ph.index("open_max"):
        table = PHASE_END_V7
    out = np.zeros(len(ph), np.float32)
    i, lo = 0, 0.0
    while i < len(ph):
        j = i
        while j < len(ph) and ph[j] == ph[i]:
            j += 1
        if i == 0 and ph[i] == "rest":  # the planner's first frame = where the arm already is
            out[i:j] = 0.0
        else:
            hi = table.get(ph[i], lo)
            out[i:j] = lo + (hi - lo) * np.arange(1, j - i + 1) / (j - i)
            lo = hi
        i = j
    return out


def target_env(cfg, c, slot, frames) -> np.ndarray:
    """environment_state for one segment, from the detected cube, the slot and the IK plan."""
    roll = lambda ph: next(f["wrist_roll.pos"] for f in frames if f["_phase"] == ph)  # noqa: E731
    return encode_target(c.xyz[:2], c.yaw_deg, roll("close"), roll("release"), place_target(cfg, slot))


class GripHold:
    """Keep the jaw commanded closed from the grasp until the policy is on its way to the slot.

    ACT sees only the present state: right after the grasp (arm just above the cube, jaw at ~16) looks
    like the start of open_max (same place, jaw opening through ~16), and a new action chunk there can
    reopen the jaw and drop the cube. Once the progress (counted after the arm has left rest) reached
    the end of "close" with the jaw reading below `open_below`, every gripper command is replaced by
    `closed` until the progress reaches `release_at` (end of "to_place"). Once per segment."""

    def __init__(self, closed: float, start: float = PHASE_END["close"], release_at: float = PHASE_END["to_place"],
                 open_below: float = 30.0):
        self.closed, self.start, self.release_at, self.open_below = closed, start, release_at, open_below
        self.on = self.done = False
        self.overrides = 0
        self.on_at = None

    def __call__(self, maxp: float, g_state: float, g_cmd: float, k: int | None = None) -> float:
        if not (self.on or self.done) and maxp >= self.start and g_state < self.open_below:
            self.on, self.on_at = True, k
        if self.on and maxp >= self.release_at:
            self.on, self.done = False, True
        if self.on:
            if g_cmd > self.closed + 1.0:
                self.overrides += 1
            return self.closed
        return g_cmd

    def info(self) -> dict:
        return {"hold_on_at": self.on_at, "hold_released": self.done, "hold_overrides": self.overrides}


class PlaceRollLock:
    """Place the cube square to the red outline: from the end of "to_place" (arm above the slot) until
    the end of "retreat" (jaw open, arm going up), every wrist_roll command is replaced by the IK plan's
    place roll (environment_state place_roll_deg, which turns the held cube parallel to the red outline,
    planner place.align_to_zone). Progress counted after the arm has left rest. Once per segment."""

    def __init__(self, place_roll: float, start: float = PHASE_END["to_place"], release_at: float = PHASE_END["retreat"]):
        self.roll, self.start, self.release_at = float(place_roll), start, release_at
        self.on = self.done = False
        self.max_dev = 0.0
        self.on_at = None

    def __call__(self, maxp: float, roll_cmd: float, k: int | None = None) -> float:
        if not (self.on or self.done) and maxp >= self.start:
            self.on, self.on_at = True, k
        if self.on and maxp >= self.release_at:
            self.on, self.done = False, True
        if self.on:
            self.max_dev = max(self.max_dev, abs(roll_cmd - self.roll))
            return self.roll
        return roll_cmd

    def info(self) -> dict:
        return {"roll_lock_on_at": self.on_at, "roll_lock_released": self.done, "roll_lock_max_dev_deg": round(self.max_dev, 1)}
