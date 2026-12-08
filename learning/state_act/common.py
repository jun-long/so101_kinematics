"""Shared bits: where the so101_kinematics repo is, and the cube-state encoding.

observation.environment_state (10 floats) = 2 cube slots x [x_mm, y_mm, sin(4*yaw), cos(4*yaw), present]
  * x, y: cube center in the robot base frame (mm; origin = shoulder_pan axis on the table,
    +x forward, +y robot's left), as DETECTED in the camera image of the episode's first frame
  * yaw is 90-degree symmetric (a cube looks the same every 90 deg), so it is encoded as
    sin/cos of 4*yaw: continuous, no jump at +-45 deg
  * slots sorted by distance from the pan axis (= the order the IK planner picks them in);
    a missing second cube is all zeros (present = 0)
The vector stays the same for the whole episode (first-frame information only).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

N_CUBES = 2
PER_CUBE = ("x_mm", "y_mm", "sin4yaw", "cos4yaw", "present")
ENV_NAMES = [f"cube{i}_{k}" for i in range(N_CUBES) for k in PER_CUBE]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
JOINT_NAMES = [f"{j}.pos" for j in JOINTS]
TASK = "Pick up all the cubes respectively and place it in the red area."
FPS = 30


def kin_root() -> Path:
    """The so101_kinematics checkout: $SO101_KIN_ROOT, else the repo this folder is in (learning/ is part
    of so101_kinematics), else ~/so101_kinematics, else ~/lerobot_new."""
    cands = [os.environ.get("SO101_KIN_ROOT"), str(Path(__file__).resolve().parents[2]), "~/so101_kinematics", "~/lerobot_new"]
    for c in cands:
        if c and (Path(c).expanduser() / "pickcube" / "planner.py").exists():
            return Path(c).expanduser().resolve()
    sys.exit("so101_kinematics repo not found: set SO101_KIN_ROOT=/path/to/so101_kinematics")


def use_kin():
    """Put so101_kinematics on sys.path (its pickcube package and scripts/ are imported from there)."""
    root = kin_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def encode_cubes(cubes) -> np.ndarray:
    """cubes: [(x_mm, y_mm, yaw_deg)] -> the 10-float environment state (nearest first)."""
    cubes = sorted(cubes, key=lambda c: float(np.hypot(c[0], c[1])))[:N_CUBES]
    v = np.zeros((N_CUBES, len(PER_CUBE)), np.float32)
    for i, (x, y, yaw) in enumerate(cubes):
        a = np.deg2rad(4.0 * yaw)
        v[i] = (x, y, np.sin(a), np.cos(a), 1.0)
    return v.ravel()


def decode_cubes(v) -> list[tuple[float, float, float]]:
    v = np.asarray(v, float).reshape(N_CUBES, len(PER_CUBE))
    return [(r[0], r[1], float(np.rad2deg(np.arctan2(r[2], r[3])) / 4.0)) for r in v if r[4] > 0.5]


def dataset_features() -> dict:
    return {
        "observation.state": {"dtype": "float32", "shape": (len(JOINTS),), "names": JOINT_NAMES},
        "observation.environment_state": {"dtype": "float32", "shape": (len(ENV_NAMES),), "names": ENV_NAMES},
        "action": {"dtype": "float32", "shape": (len(JOINTS),), "names": JOINT_NAMES},
        # ground truth of the first frame, same encoding: for analysis only (not an observation.* key,
        # so the policy never sees it)
        "cube_true": {"dtype": "float32", "shape": (len(ENV_NAMES),), "names": ENV_NAMES},
    }


def dataset_settings(model_or_root) -> Path | None:
    """The project.json a dataset was generated with (<root>_project.json, gen_pick_dataset.py), for a
    dataset folder or for a model trained on it (its train_config.json dataset.root). None if unknown."""
    import json

    p = Path(model_or_root)
    tc = p / "train_config.json"
    if tc.exists():
        root = Path(json.loads(tc.read_text())["dataset"]["root"])
        p = root if root.is_absolute() else Path(__file__).resolve().parents[1] / root
    snap = p.parent / f"{p.name}_project.json"
    return snap if snap.exists() else None


SETTINGS_KEYS = [("robot", "grasp_offset_tip_mm"), ("robot", "gripper_open"), ("place", "release_z_mm"),
                 ("place", "release_open"), ("place", "release_s"), ("place", "slot_mode"),
                 ("place", "first_slot_shift_mm"), ("place", "second_slot_shift_mm"), ("motion", "grasp_z_mm")]


def settings_diff(cfg_a: dict, cfg_b: dict) -> list[str]:
    """Differences in the settings that shape the demonstrations (what a policy learned)."""
    out = []
    for sec, k in SETTINGS_KEYS:
        a, b = cfg_a.get(sec, {}).get(k), cfg_b.get(sec, {}).get(k)
        if a != b:
            out.append(f"{sec}.{k}: {a} vs {b}")
    return out
