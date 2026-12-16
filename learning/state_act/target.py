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

# progress at the END of each planner phase (plan_pick_place's _phase labels, in order)
PHASE_END = {"to_cube": 0.15, "descend": 0.20, "open_max": 0.25, "approach": 0.30, "close": 0.35,
             "lift": 0.42, "to_place": 0.60, "lower": 0.65, "release": 0.72, "retreat": 0.78,
             "return": 0.84, "close_empty": 0.88, "rest": 1.00}  # "return": place.close_empty_at (v7)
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
    """Progress label of every planner frame: within a phase linear from the previous phase's end."""
    ph = [f["_phase"] for f in frames]
    out = np.zeros(len(ph), np.float32)
    i, lo = 0, 0.0
    while i < len(ph):
        j = i
        while j < len(ph) and ph[j] == ph[i]:
            j += 1
        if i == 0 and ph[i] == "rest":  # the planner's first frame = where the arm already is
            out[i:j] = 0.0
        else:
            hi = PHASE_END.get(ph[i], lo)
            out[i:j] = lo + (hi - lo) * np.arange(1, j - i + 1) / (j - i)
            lo = hi
        i = j
    return out


def target_env(cfg, c, slot, frames) -> np.ndarray:
    """environment_state for one segment, from the detected cube, the slot and the IK plan."""
    roll = lambda ph: next(f["wrist_roll.pos"] for f in frames if f["_phase"] == ph)  # noqa: E731
    return encode_target(c.xyz[:2], c.yaw_deg, roll("close"), roll("release"), place_target(cfg, slot))
