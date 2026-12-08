"""Load config/project.json (keys starting with '_' are comments).

The marker layout is stored in the marker frame (as measured with a ruler) together with where the
shoulder_pan axis sits in that frame; this derives `markers.centers_mm` in the robot base frame
(origin = pan axis on the table, +x forward, +y robot's left, +z up, mm).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "project.json"


def marker_to_base(cfg: dict, xy_m) -> np.ndarray:
    m = cfg["markers"]
    th = np.deg2rad(m.get("base_yaw_deg", 0.0))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return R.T @ (np.asarray(xy_m, float) - np.asarray(m["pan_axis_in_marker_mm"], float))


def config_path(path: str | Path | None = None) -> Path:
    """path, else $SO101_CONFIG (e.g. a dataset's snapshot learning/data/<name>_project.json; relative
    paths are relative to the repo), else config/project.json."""
    import os

    p = path or os.environ.get("SO101_CONFIG")
    if not p:
        return DEFAULT_CONFIG
    p = Path(p).expanduser()
    return p if p.is_absolute() or p.exists() else ROOT / p


def load_config(path: str | Path | None = None) -> dict:
    p = config_path(path)
    cfg = json.loads(p.read_text())
    m = cfg["markers"]
    if "layout_mm" in m:
        s = m["size_mm"]
        heights = m.get("heights_mm", {})
        m["centers_mm"] = {
            k: [*marker_to_base(cfg, [v[0] + s / 2, v[1] + s / 2]).tolist(), float(heights.get(k, 0.0))]
            for k, v in m["layout_mm"].items()
        }
    r = cfg["robot"]
    if not Path(r["urdf"]).is_absolute():
        r["urdf"] = str(ROOT / r["urdf"])
    # a relative calibration file is relative to the repo (a dataset's snapshot); a ~/.cache one is
    # used if this computer has it, else the copy in the repo
    cf = Path(r["calibration_file"]).expanduser()
    if not cf.is_absolute() and not str(r["calibration_file"]).startswith("~"):
        r["calibration_file"] = str(ROOT / cf)
    if not Path(r["calibration_file"]).expanduser().exists() and r.get("calibration_fallback"):
        fb = Path(r["calibration_fallback"]).expanduser()
        fb = fb if fb.is_absolute() else ROOT / fb
        if fb.exists():
            r["calibration_file"] = str(fb)
    return cfg
