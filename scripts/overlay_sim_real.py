"""Overlay check: does the simulated arm sit where the real arm is, relative to the markers?

The camera of a real photo is estimated from its 4 markers (selfcal, the same calibration the robot
uses), the MuJoCo scene (arm at the photo's recorded joint state, markers/red zone from the config) is
rendered from exactly that camera, and the two are blended. Markers line up by construction, so any
offset of the arm = error in the arm <-> marker placement in config/project.json (pan axis, base yaw).

    python scripts/overlay_sim_real.py                                   # data/real_frames/ep040_f0000.png
    python scripts/overlay_sim_real.py data/real_frames/ep000_f0263.png  # a grasp frame (arm reaching out)
    -> outputs/overlay_check/<name>_{blend,side,lines}.png
"""

from __future__ import annotations

import json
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
from pickcube.kinematics import SO101  # noqa: E402
from pickcube.sim_scene import Camera  # noqa: E402
from pickcube.vision import calibrate_view, detect_markers  # noqa: E402


def camera_from_P(P, size=(640, 480)) -> Camera:
    K, R, C, *_ = cv2.decomposeProjectionMatrix(P / np.linalg.norm(P[2, :3]))
    K = K / K[2, 2]
    S = np.diag(np.sign(np.diag(K)))  # make focal lengths positive
    K, R = K @ S, S @ R
    if np.linalg.det(R) < 0:
        R = -R
    C = (C[:3] / C[3]).ravel()
    return Camera(K, R, -R @ C, size)


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "real_frames" / "ep040_f0000.png")
    cfg = load_config()
    kin = SO101(cfg)
    img = cv2.imread(str(path))
    idx = json.loads((ROOT / "data" / "real_frames" / "index.json").read_text())
    q = idx[path.name]["state"] if path.name in idx else {**cfg["robot"]["rest_q"]}
    mk = detect_markers(img, cfg)
    if len(mk) < 4 and path.name in idx:  # arm hides a marker: the camera did not move, use frame 0
        first = path.parent / f"ep{idx[path.name]['episode']:03d}_f0000.png"
        mk = detect_markers(cv2.imread(str(first)), cfg)
        print(f"markers hidden in this frame: calibration from {first.name}")
    if len(mk) < 4:
        sys.exit(f"only markers {sorted(mk)} visible")
    calib = calibrate_view(mk, cfg, "selfcal", (img.shape[1], img.shape[0]))
    cam = camera_from_P(calib.P, (img.shape[1], img.shape[0]))
    # MuJoCo renders with a centred principal point and square pixels: report how far off that is
    print(f"camera: f={cam.K[0, 0]:.0f}/{cam.K[1, 1]:.0f}px  principal point ({cam.K[0, 2]:.0f},{cam.K[1, 2]:.0f})  "
          f"reprojection {calib.reproj_px:.2f}px")

    model, data, info = mj_sim.build(cfg, [], cam)
    kg = mj_sim.grip_deg_per_unit(cfg)
    data.qpos[:6] = mj_sim.to_qpos(q, kg, info["pan_off"])
    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, img.shape[0], img.shape[1])
    sim = mj_sim.render(model, data, r, "task")
    r.close()

    # marker check: same marker detector on the render
    mk_sim = detect_markers(sim, cfg)
    d = [np.abs(mk_sim[k] - mk[k]).mean() for k in mk if k in mk_sim]
    print(f"markers sim vs real: mean corner offset {np.mean(d):.1f}px ({len(d)} markers)")

    # arm: URDF joint points projected with the real calibration (green) on the photo
    lines = img.copy()
    fp = kin.fk_points(q)
    uv = calib.world_to_px(fp["chain"])
    for a, b in zip(uv[:-1], uv[1:]):
        cv2.line(lines, tuple(a.astype(int)), tuple(b.astype(int)), (0, 255, 0), 2)
    for p in uv:
        cv2.circle(lines, tuple(p.astype(int)), 4, (0, 0, 255), -1)
    base = calib.world_to_px(np.array([[0.0, 0.0, 0.0]]))[0]
    cv2.drawMarker(lines, tuple(base.astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
    cv2.putText(lines, "green = config arm (URDF FK), magenta + = pan axis on table", (8, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    blend = cv2.addWeighted(img, 0.5, sim, 0.5, 0)
    edges = cv2.Canny(cv2.cvtColor(sim, cv2.COLOR_BGR2GRAY), 60, 160)
    edge_on_real = img.copy()
    edge_on_real[edges > 0] = (0, 0, 255)
    out = ROOT / "outputs" / "overlay_check"
    out.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    cv2.imwrite(str(out / f"{stem}_blend.png"), blend)
    cv2.imwrite(str(out / f"{stem}_side.png"), np.hstack([img, sim]))
    cv2.imwrite(str(out / f"{stem}_lines.png"), lines)
    cv2.imwrite(str(out / f"{stem}_edges.png"), edge_on_real)
    print("->", out)


if __name__ == "__main__":
    main()
