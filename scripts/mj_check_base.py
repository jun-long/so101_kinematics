"""Check the MuJoCo scene against our kinematics: (1) the gripper site in MuJoCo vs the URDF FK used
by the planner, at random joint angles; (2) the base footprint edge vs the ID2-ID3 marker edge
(should be parallel: the real base stands parallel to the markers).

    python scripts/mj_check_base.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pickcube import mj_sim  # noqa: E402
from pickcube.config import load_config  # noqa: E402
from pickcube.vision import marker_frame  # noqa: E402


def check(cfg, verbose=True):
    m, d, info = mj_sim.build(cfg, [])
    kin, po, kg = info["kin"], info["pan_off"], mj_sim.grip_deg_per_unit(cfg)
    rng = np.random.default_rng(0)
    err = []
    sid = m.site("gripperframe").id
    for _ in range(50):
        q = {j: float(rng.uniform(*[v * 0.9 for v in kin.limits[j]])) for j in mj_sim.ARM}
        q["gripper"] = 20.0
        d.qpos[:6] = mj_sim.to_qpos(q, kg, po)
        mujoco.mj_forward(m, d)
        err.append(np.linalg.norm(d.site_xpos[sid] * 1000 - kin._T(q)[:3, 3]))
    # base footprint
    bid = m.body("base").id
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == bid and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            pts.append(m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    P = np.vstack(pts) * 1000
    box = cv2.boxPoints(cv2.minAreaRect(P[P[:, 2] < 5][:, :2].astype(np.float32)))
    edges = [np.degrees(np.arctan2(*(box[(i + 1) % 4] - box[i])[::-1])) % 90 for i in range(4)]
    up, right = marker_frame(cfg)
    mk = np.degrees(np.arctan2(right[1], right[0])) % 90
    diff = min(abs(((e - mk + 45) % 90) - 45) for e in edges)
    if verbose:
        print(f"base turned {po:+.1f} deg (pan joint offset {po:+.1f} deg)")
        print(f"gripper site MuJoCo vs URDF FK: max {max(err):.2f} mm, mean {np.mean(err):.2f} mm (50 random poses)")
        print(f"base footprint edge vs ID2-ID3 marker edge: {diff:.2f} deg")
    return max(err), diff


if __name__ == "__main__":
    check(load_config())
