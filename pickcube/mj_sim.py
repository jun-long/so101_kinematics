"""MuJoCo physics simulation of the pick & place, built on the official SO-101 MJCF
(assets/so101/mujoco/so101_new_calib.xml, TheRobotStudio/SO-ARM100).

World frame = our base frame (mm in the config, metres in MuJoCo): origin = shoulder_pan axis on the
table, +x forward, +y robot's left, +z up.

What is added to the official model:
  * table (z = 0) textured with the ArUco cards and the red-zone paper, laid out from config
  * 30 mm black cubes (free bodies)
  * box finger pads for contact: the mesh convex hulls of the two jaws overlap at every jaw angle,
    so they cannot hold anything; the hulls of the gripper/jaw are disabled and thin boxes along the
    inner faces of the fixed and moving fingers do the grasping
  * a 640x480 camera from a sim_scene.Camera (pinhole K/R/t -> MuJoCo fovy + pose)

Joint units: lerobot degrees (use_degrees=True) == MJCF radians of so101_new_calib (same zeros).
Gripper (lerobot RANGE_0_100): angle = GRIP_CLOSED_DEG + pos * deg_per_unit, deg_per_unit from the
calibration file's tick range (135 deg / 100). GRIP_CLOSED_DEG = the MJCF lower limit (-10 deg); with
it, the recorded "holding a 30 mm cube" reading (~15) gives a ~30 mm jaw gap in the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .kinematics import ARM
from .sim_scene import Camera, red_zone_from_cfg, render as render_synthetic

ROOT = Path(__file__).resolve().parents[1]
MJCF = ROOT / "assets" / "so101" / "mujoco" / "so101_new_calib.xml"
JOINTS = ARM + ("gripper",)
GRIP_CLOSED_DEG = -10.0
PAN_SIGN = -1.0  # base turn direction for the pan offset (see build)

# table texture area (world mm) and resolution
TEX_X = (-200.0, 560.0)
TEX_Y = (-420.0, 420.0)
TEX_PPM = 2.0


def grip_deg_per_unit(cfg) -> float:
    d = json.loads(Path(cfg["robot"]["calibration_file"]).expanduser().read_text())["gripper"]
    return (d["range_max"] - d["range_min"]) * 360 / 4096 / 100


def pan_offset_deg(cfg) -> float:
    """The real base stands parallel to the ID2-ID3 marker edge; the fitted base_yaw_deg is the
    shoulder_pan calibration zero (lerobot 0 deg = middle of the pan range, not straight ahead).
    In MuJoCo the base mesh is turned to lie parallel to the markers and the pan joint gets this
    offset, so the arm moves exactly as before (same rotation about the same pan axis)."""
    return float(cfg["markers"].get("base_yaw_deg", 0.0))


def to_qpos(q: dict, k_grip: float, pan_off_deg: float = 0.0) -> np.ndarray:
    """lerobot positions (deg / 0-100) -> MJCF joint angles (rad). pan_off_deg: build()'s info["pan_off"]."""
    v = [np.deg2rad(q[j] + (pan_off_deg if j == "shoulder_pan" else 0.0)) for j in ARM]
    v.append(np.deg2rad(GRIP_CLOSED_DEG + q["gripper"] * k_grip))
    return np.array(v)


def from_qpos(qpos, k_grip: float, pan_off_deg: float = 0.0) -> dict:
    q = {j: float(np.rad2deg(qpos[i])) for i, j in enumerate(ARM)}
    q["shoulder_pan"] -= pan_off_deg
    q["gripper"] = float((np.rad2deg(qpos[5]) - GRIP_CLOSED_DEG) / k_grip)
    return q


# ----------------------------------------------------------------------------------- texture
def table_texture(cfg, path: Path) -> Path:
    """Top-down orthographic picture of the table (cards, ArUco, red-zone paper), world-aligned:
    image column = +y, image row = +x (so the texture is laid out like a map of the base frame)."""
    W = int((TEX_Y[1] - TEX_Y[0]) * TEX_PPM)
    H = int((TEX_X[1] - TEX_X[0]) * TEX_PPM)
    Z = 1.0e5
    R = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # cam x=+y, y=+x, z=down
    C = np.array([(TEX_X[0] + TEX_X[1]) / 2, (TEX_Y[0] + TEX_Y[1]) / 2, Z])
    f = TEX_PPM * Z
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    cam = Camera(K, R, -R @ C, (W, H))
    img = render_synthetic(cam, cfg, [], np.random.default_rng(0), red_zone_from_cfg(cfg), noise=0.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path


# ----------------------------------------------------------------------------------- scene
def cam_pose(cam: Camera):
    """pinhole (OpenCV: x right, y down, z forward) -> MuJoCo camera (x right, y up, looks along -z)."""
    R = cam.R
    Rmj = np.column_stack([R[0], -R[1], -R[2]])  # camera axes in world, as columns
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, Rmj.flatten())
    fovy = float(np.rad2deg(2 * np.arctan(cam.size[1] / 2 / cam.K[1, 1])))
    return cam.center / 1000.0, quat, fovy


def build(cfg, cubes, cam: Camera | None = None, tex_flip: str = "th", cube_mass=0.02, friction=1.2):
    """cubes: [(x_mm, y_mm, yaw_deg)]. Returns (model, data, info)."""
    from .kinematics import SO101

    spec = mujoco.MjSpec.from_file(str(MJCF))
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.quality.shadowsize = 4096

    kin = SO101(cfg)
    # base mesh parallel to the markers: turn it about the pan axis (world z through the origin) by
    # PAN_SIGN * pan offset; the pan joint compensates in to_qpos (info["pan_off"]), checked against
    # the URDF FK in scripts/mj_check_base.py
    po = pan_offset_deg(cfg)
    a = np.deg2rad(PAN_SIGN * po)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    base = spec.body("base")
    base.pos = (Rz @ (-kin.offset) / 1000.0).tolist()
    q0 = np.array(base.quat, float)
    qz = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
    qn = np.zeros(4)
    mujoco.mju_mulQuat(qn, qz, q0)
    base.quat = qn.tolist()
    # keep the full calibrated pan range reachable with the offset
    jp = spec.joint("shoulder_pan")
    jp.range = [jp.range[0] - np.deg2rad(abs(po)), jp.range[1] + np.deg2rad(abs(po))]
    for act in spec.actuators:
        if act.name == "shoulder_pan":
            act.ctrlrange = [act.ctrlrange[0] - np.deg2rad(abs(po)), act.ctrlrange[1] + np.deg2rad(abs(po))]

    # contact groups: bit 1 = world (table, cubes), bit 2 = robot. Robot never collides with itself.
    for g in spec.geoms:
        if g.contype or g.conaffinity:
            body = g.parent.name
            if body in ("gripper", "moving_jaw_so101_v1"):
                g.contype, g.conaffinity = 0, 0  # jaw hulls overlap; pads below do the contact
            else:
                g.contype, g.conaffinity = 2, 0

    pad = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=2, conaffinity=0, condim=4,
               friction=[friction, 0.02, 0.001], solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2],
               rgba=[0.9, 0.3, 0.1, 0.0], group=3)
    # gripper body frame (at q=0): origin offset to the 'gripperframe' site; +z towards the wrist,
    # fixed finger on -x (inner face ~ x=-2.5 mm), moving finger on +x (inner face ~ x=17.5 mm at 0 rad)
    site = spec.site("gripperframe")
    sp = np.array(site.pos)
    grip = spec.body("gripper")
    grip.add_geom(name="pad_fixed", pos=(sp + [-0.0055, 0.0, 0.017]).tolist(), size=[0.003, 0.007, 0.016], **pad)
    # moving pad: same box expressed in the moving-jaw body frame (jaw frame at q=0, see module doc)
    jaw = spec.body("moving_jaw_so101_v1")
    jp, jq = np.array(jaw.pos), np.array(jaw.quat)
    Rj = np.zeros(9)
    mujoco.mju_quat2Mat(Rj, jq)
    Rj = Rj.reshape(3, 3)
    p_g = sp + [0.0205, 0.0, 0.017]
    jaw.add_geom(name="pad_moving", pos=(Rj.T @ (p_g - jp)).tolist(),
                 size=(np.abs(Rj.T) @ np.array([0.003, 0.007, 0.016])).tolist(), **pad)

    # table
    tex_path = ROOT / "outputs" / "mujoco" / "table_tex.png"
    table_texture(cfg, tex_path)
    timg = cv2.imread(str(tex_path))
    if "v" in tex_flip:
        timg = timg[::-1]
    if "h" in tex_flip:
        timg = timg[:, ::-1]
    if "t" in tex_flip:
        timg = np.ascontiguousarray(timg.transpose(1, 0, 2))
    used = ROOT / "outputs" / "mujoco" / "table_tex_used.png"
    cv2.imwrite(str(used), timg)
    spec.add_texture(name="table", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(used))
    mat = spec.add_material(name="table", texrepeat=[1, 1], texuniform=False)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "table"
    spec.add_material(name="floor", rgba=[0.55, 0.55, 0.57, 1])
    wb = spec.worldbody
    cx, cy = (TEX_X[0] + TEX_X[1]) / 2000, (TEX_Y[0] + TEX_Y[1]) / 2000
    hx, hy = (TEX_X[1] - TEX_X[0]) / 2000, (TEX_Y[1] - TEX_Y[0]) / 2000
    wb.add_geom(name="table_vis", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[cx, cy, 0.0002], size=[hx, hy, 0.01],
                material="table", contype=0, conaffinity=0)
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0.2, 0, 0], size=[1.5, 1.5, 0.05],
                material="floor", contype=1, conaffinity=3, friction=[0.6, 0.005, 0.0001])

    # cubes
    s = cfg["cube"]["size_mm"] / 2000.0
    for i, (x, y, yaw) in enumerate(cubes):
        b = wb.add_body(name=f"cube{i}", pos=[x / 1000, y / 1000, s + 0.0005],
                        quat=[np.cos(np.deg2rad(yaw) / 2), 0, 0, np.sin(np.deg2rad(yaw) / 2)])
        b.add_freejoint(name=f"cube{i}")
        b.add_geom(name=f"cube{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[s, s, s], mass=cube_mass,
                   rgba=[0.06, 0.06, 0.07, 1], contype=1, conaffinity=3, condim=4,
                   friction=[friction, 0.02, 0.001], solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])

    # lights + cameras
    wb.add_light(name="sun", pos=[0.3, 0.1, 2.5], dir=[-0.1, 0.0, -1.0], diffuse=[0.55, 0.55, 0.55],
                 specular=[0.05, 0.05, 0.05], castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    if cam is not None:
        pos, quat, fovy = cam_pose(cam)
        wb.add_camera(name="task", pos=pos.tolist(), quat=quat.tolist(), fovy=fovy)
    wb.add_camera(name="side", pos=[0.75, -0.55, 0.45], xyaxes=[0.6, 0.8, 0, -0.33, 0.25, 0.91], fovy=45)

    model = spec.compile()
    data = mujoco.MjData(model)
    # the pan joint turns the arm back by the same angle (its axis is flipped by the base frame), so
    # the joint offset carries the same sign as the base turn
    return model, data, {"kin": kin, "pan_off": PAN_SIGN * po}


def render(model, data, renderer: mujoco.Renderer, camera: str) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    return cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)


def in_red_zone(cfg, xy_mm, margin_mm=0.0) -> bool:
    """Is a point inside the red outline (simulated layout from config)?"""
    from .vision import marker_frame

    cx, cy, w, h = red_zone_from_cfg(cfg)
    up, right = marker_frame(cfg)
    d = np.asarray(xy_mm, float) - [cx, cy]
    return abs(d @ right) <= w / 2 - margin_mm and abs(d @ up) <= h / 2 - margin_mm


def cube_in_red_zone(cfg, xy_mm, yaw_deg, margin_mm=0.0) -> bool:
    """Is the whole cube (all 4 bottom corners, its true yaw) inside the red outline?"""
    s = float(cfg["cube"]["size_mm"]) / 2
    a = np.deg2rad(yaw_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    corners = np.asarray(xy_mm, float)[:2] + np.array([[s, s], [s, -s], [-s, -s], [-s, s]]) @ R.T
    return all(in_red_zone(cfg, c, margin_mm) for c in corners)
