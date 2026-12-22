"""Real SO-101 driven by a v3 ACT policy (no images into the policy): same outer program as
eval_pick_policy.py (simulation) and the same camera / robot / safety code as ../scripts/run_real.py.

Perception = the same as ../scripts/run_real.py (IK):
  * red zone rebuilt from its far edge (camera side) in every photo, so a cube already placed in the
    arm-side slot (hiding that part of the red outline) does not shift it; the last good zone is kept
    in outputs/real_policy/red_zone.json (--reset-red-zone) for photos where the far edge is not found
  * cube yaw from the top face's back edges (sub-pixel), position from the centroid matching with that
    yaw (--cube-fit iou = the original silhouette fit)
The functions come from scripts/run_real.py (perceive_test, refine_cubes). The policy gets the refined
cube x/y/yaw (observation.environment_state) and the IK plan for the wrist rolls uses it as well.

Each segment (one cube):
  1. arm at the rest pose -> photo -> perception (ArUco selfcal + cube detection)
  2. nearest cube outside the red zone + free slot (seen in the photo); the IK planner is run only to
     get the wrist rolls -> observation.environment_state (8 floats, state_act/pick.py)
  3. every control tick: present joint angles -> policy -> 6 joint commands (+ progress)
  4. done when the arm has left rest, the highest progress so far >= 0.9 and it is back at rest for 0.5 s;
     timeout after --segment-seconds (policy time, i.e. at full speed)

    # 0) no robot, no camera: perception + env + one policy call on a saved photo
    python scripts/run_real_policy.py <model> --image ../data/real_frames/ep040_f0000.png
    # 1) camera, robot not moved
    python scripts/run_real_policy.py <model> --camera 0 --dry-run
    # 2) robot: half speed, asks before each cube, stops above the cube (progress 0.15) and asks
    python scripts/run_real_policy.py <model> --port /dev/ttyACM0 --camera 0
    # 3) once trusted
    python scripts/run_real_policy.py <model> --speed 1.0 --yes

<model> = .../checkpoints/<step>/pretrained_model. Defaults (port, camera, speed, ...) come from
config/project.json "real_run", like run_real.py.

Safety: every command is clipped to the joint limits of the calibration and to --max-rel-deg from the
present position (lerobot). After the grasp (progress >= 0.40) the gripper reading is checked: below
robot.gripper_holding_min = nothing grasped -> the segment is stopped and the arm goes back to rest.
Ctrl+C: the arm holds, then (Enter) goes back to rest slowly. Torque OFF on exit unless --keep-torque.
Outputs: outputs/real_policy/<time>/ (photos, overlays with the IK plan for comparison, per-segment
joint/command/progress trajectories, log.json, run.mp4).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # learning/
sys.path.insert(0, str(ROOT))

from state_act.common import JOINTS, kin_root  # noqa: E402
from state_act.target import DONE_PROGRESS, PHASE_END, GripHold, PlaceRollLock, target_env  # noqa: E402  (no MuJoCo; puts the repo root on sys.path)

import cv2  # noqa: E402
from pickcube.config import load_config  # noqa: E402
from pickcube.kinematics import ARM, SO101  # noqa: E402
from pickcube.pipeline import choose_slot, perceive  # noqa: E402
from pickcube.planner import in_place_zone, place_target, plan_pick_place  # noqa: E402
from scripts.run_real import Arm, Camera, draw_plan  # noqa: E402  (the repo root's scripts/)
from scripts.run_real import perceive_test, refine_cubes  # noqa: E402  (far-edge red zone, edge yaw)
from scripts.sim_run import draw_overlay  # noqa: E402

REST_TOL_DEG = 3.0
REST_HOLD_S = 0.5
HOVER_PROGRESS = PHASE_END["to_cube"]        # above the cube, before going down
GRIP_CHECK_PROGRESS = PHASE_END["lift"] - 0.02  # jaws closed, lifting


def load_policy(model, device=None, n_action_steps=None):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    pcfg = PreTrainedConfig.from_pretrained(model)
    pcfg.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if n_action_steps:
        pcfg.n_action_steps = n_action_steps
    env_ft = pcfg.input_features.get("observation.environment_state")
    if env_ft is None or tuple(env_ft.shape) != (8,):
        sys.exit(f"{model}: not a v3 (one pick per segment) model: environment_state {env_ft}")
    policy = get_policy_class(pcfg.type).from_pretrained(model, config=pcfg).to(pcfg.device).eval()
    pre, post = make_pre_post_processors(pcfg, pretrained_path=model,
                                         preprocessor_overrides={"device_processor": {"device": pcfg.device}})
    return policy, pre, post


class Policy:
    def __init__(self, model, device, n_action_steps):
        import torch

        self.torch = torch
        self.policy, self.pre, self.post = load_policy(model, device, n_action_steps)

    def reset(self):
        self.policy.reset()

    def act(self, q: dict, env: np.ndarray) -> np.ndarray:
        torch = self.torch
        s = np.array([q[j] for j in JOINTS], np.float32)
        obs = {"observation.state": torch.from_numpy(s)[None],
               "observation.environment_state": torch.from_numpy(env.astype(np.float32))[None]}
        with torch.inference_mode():
            return self.post(self.policy.select_action(self.pre(obs))).squeeze(0).cpu().numpy()


def ask(prompt, args) -> str:
    if not args.confirm:
        return ""
    return input(prompt).strip().lower()


def clip_to_limits(kin, q: dict) -> dict:
    return {j: float(np.clip(v, *kin.limits[j])) if j in kin.limits else float(v) for j, v in q.items()}


def run_segment(arm, pol, kin, env, rest, args, cfg, min_grip):
    """Drive the arm with the policy. Returns (end, info, trajectory)."""
    hold = GripHold(cfg["robot"]["gripper_closed"]) if args.hold_grip else None
    lock = PlaceRollLock(env[5]) if args.lock_place_roll else None
    fps = cfg["motion"]["fps"]
    dt = 1.0 / (fps * args.speed)
    max_steps = int(args.segment_seconds * fps)
    pol.reset()
    maxp, still, hovered, grip_checked, left = 0.0, 0, False, False, False
    traj = []
    t = time.perf_counter()
    for k in range(max_steps):
        q = arm.q()
        at_rest = max(abs(q[j] - rest[j]) for j in ARM) < REST_TOL_DEG
        # at rest the start and the end of a segment look alike (the policy says progress ~1 there):
        # progress counts only once the arm has moved away from rest
        left = left or not at_rest
        a = pol.act(q, env)
        p = float(a[6])
        if left:
            maxp = max(maxp, p)
        g_policy = float(a[5])
        if hold is not None:
            a[5] = hold(maxp, q["gripper"], g_policy, k)
        r_policy = float(a[4])
        if lock is not None:
            a[4] = lock(maxp, r_policy, k)
        cmd = clip_to_limits(kin, dict(zip(JOINTS, map(float, a[:6]))))
        traj.append({"q": [round(q[j], 2) for j in JOINTS], "cmd": [round(cmd[j], 2) for j in JOINTS], "progress": round(p, 3),
                     **({"g_policy": round(g_policy, 2), "hold": hold.on} if hold is not None else {}),
                     **({"roll_policy": round(r_policy, 2), "roll_lock": lock.on} if lock is not None else {})})
        if arm.robot is not None:
            arm.send(cmd)
        t += dt
        time.sleep(max(0.0, t - time.perf_counter()))

        if args.hover and not hovered and maxp >= HOVER_PROGRESS:
            hovered = True
            arm.hold_here()
            if input(f"  above the cube (progress {maxp:.2f}): aligned? Enter = go down, a = abort (back to rest): ").strip().lower() == "a":
                return "aborted at hover", {"steps": k + 1, "max_progress": maxp}, traj
            t = time.perf_counter()
        if not grip_checked and maxp >= GRIP_CHECK_PROGRESS:
            grip_checked = True
            g = arm.q()["gripper"]
            if arm.robot is not None and g < min_grip:
                print(f"  ! gripper reads {g:.1f} (< {min_grip}) after the grasp: nothing held, back to rest")
                return "grasp missed", {"steps": k + 1, "max_progress": maxp, "gripper_after_close": round(g, 1)}, traj
            print(f"  holding (gripper {g:.1f})")
        still = still + 1 if (left and maxp >= DONE_PROGRESS and at_rest) else 0
        if still >= REST_HOLD_S * fps:
            return "done", {"steps": k + 1, "max_progress": maxp, **(hold.info() if hold else {}), **(lock.info() if lock else {})}, traj
    return "timeout", {"steps": max_steps, "max_progress": maxp, **(hold.info() if hold else {}), **(lock.info() if lock else {})}, traj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="pretrained_model folder of a v3 checkpoint (train_pick.sh)")
    ap.add_argument("--port", default=None)
    ap.add_argument("--id", default=None, help="lerobot robot id (calibration file name)")
    ap.add_argument("--camera", default=None, help="camera index or /dev/videoN")
    ap.add_argument("--image", default=None, help="saved photo instead of the camera (implies --dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="do not connect the robot: perception + env + one policy call")
    ap.add_argument("--method", default=None, choices=["auto", "homography", "selfcal", "dlt"])
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True,
                    help="calibrate the camera view from the ArUco markers in every photo (default); "
                         "--no-calibrate (ablation) = always the fixed P0 view, config/p0_view.json")
    ap.add_argument("--flip-place-roll", action=argparse.BooleanOptionalAction, default=False,
                    help="place with the jaw across the red outline's long side (wrist_roll ~ +47 / +54), so no "
                         "finger goes between the two slots; default = the roll nearest the grasp's (often -43 / -36)")
    ap.add_argument("--max-picks", type=int, default=None, help="max segments")
    ap.add_argument("--speed", type=float, default=None, help="x the config fps (0.5 = half speed)")
    ap.add_argument("--segment-seconds", type=float, default=20.0, help="timeout of one segment (at full speed)")
    ap.add_argument("--n-action-steps", type=int, default=None, help="ACT: actions executed per predicted chunk")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-hover-check", action="store_true", help="do not stop above the cube to ask")
    ap.add_argument("--yes", action="store_true", help="never ask (no confirmation, no hover stop)")
    ap.add_argument("--max-rel-deg", type=float, default=None, help="lerobot clip of one command vs the present position")
    ap.add_argument("--hold-grip", action="store_true",
                    help="keep the jaw commanded closed from the grasp (progress >= end of close, jaw reading < 30) "
                         "until the progress reaches the way to the slot: stops the policy reopening the jaw right "
                         "after the grasp (state_act.pick.GripHold)")
    ap.add_argument("--lock-place-roll", action="store_true",
                    help="place the cube square to the red outline: from above the slot (end of to_place) until the "
                         "retreat ends, wrist_roll = the IK plan's place roll (state_act.target.PlaceRollLock)")
    ap.add_argument("--min-grip", type=float, default=None, help="gripper reading after the grasp below this = nothing held")
    ap.add_argument("--keep-torque", action="store_true", help="keep the motors powered when exiting")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--reset-red-zone", action="store_true",
                    help="forget the last good red zone (outputs/real_policy/red_zone.json)")
    ap.add_argument("--zone-outer-mm", type=float, nargs=2, default=[105.0, 55.0],
                    help="outer size of the red tape outline (long, short); measured ~105 x 55")
    ap.add_argument("--cube-fit", default="edges", choices=["edges", "iou"],
                    help="cube xy/yaw: edges = from the top face's back edges (new); iou = original silhouette fit")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "real_policy"))
    args = ap.parse_args()
    if args.image:
        args.dry_run = True

    cfg = load_config()
    rc = cfg.get("real_run", {})
    for a, key, default in (("port", "port", "/dev/ttyACM0"), ("id", "robot_id", "my_awesome_follower_arm"),
                            ("camera", "camera", "0"), ("method", "method", "selfcal"),
                            ("max_picks", "max_picks", 4), ("speed", "speed", 0.5),
                            ("max_rel_deg", "max_rel_deg", 10.0)):
        if getattr(args, a) is None:
            setattr(args, a, rc.get(key, default))
    args.camera = str(args.camera)
    args.keep_torque = args.keep_torque or bool(rc.get("keep_torque", False))
    args.hover = bool(rc.get("hover_check", True)) and not (args.no_hover_check or args.yes)
    args.confirm = bool(rc.get("confirm_each_pick", True)) and not args.yes
    skip_r = float(rc.get("skip_radius_mm", 15.0))
    kin = SO101(cfg)
    rest = {**cfg["robot"]["rest_q"], "gripper": cfg["robot"]["gripper_closed"]}
    min_grip = args.min_grip if args.min_grip is not None else cfg["robot"].get("gripper_holding_min", 5.0)
    out = Path(args.out) / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log = {"args": vars(args), "repo": str(kin_root()), "segments": []}

    print(f"loading {args.model}")
    pol = Policy(args.model, args.device, args.n_action_steps)
    from state_act.common import dataset_settings, settings_diff

    snap = dataset_settings(args.model)
    if snap is not None:  # the robot uses config/project.json; the policy learned its dataset's settings
        diff = settings_diff(load_config(snap), cfg)
        log["model_settings"] = {"file": str(snap), "differs": diff}
        if diff:
            print(f"! the model was trained with {snap.name}; config/project.json differs (model vs now):")
            for d in diff:
                print("   ", d)
    video = None if (args.image or args.no_video or not rc.get("record_video", True)) else out / "run.mp4"
    cam = Camera(args, cfg, video)
    arm = Arm(args, cfg)
    live = arm.robot is not None
    print(f"robot: {'CONNECTED' if live else 'not connected (dry run)'}   camera: {args.image or args.camera}   "
          f"speed x{args.speed}   outputs -> {out}")

    # red zone: rebuilt from its far edge in every photo (scripts/run_real.py perceive_test); the last good
    # one is kept in red_zone.json for photos where the far edge is not found
    # (own file without calibration: those positions are off when the camera is not at P0)
    zone_file = Path(args.out) / ("red_zone.json" if args.calibrate else "red_zone_nocalib.json")
    zone_xy, unreachable = None, []
    if args.reset_red_zone and zone_file.exists():
        zone_file.unlink()
        print("last good red zone forgotten")
    if zone_file.exists():
        zone_xy = np.array(json.loads(zone_file.read_text())["place_xy"], float)
        print(f"red zone: last good one ({zone_xy[0]:.1f}, {zone_xy[1]:.1f}) mm from {zone_file}")
    log["red_zone_saved"] = None if zone_xy is None else zone_xy.round(1).tolist()
    try:
        if live:
            if ask("Arm will move to the rest pose. Enter = go, q = quit: ", args) == "q":
                return
            arm.move_to(rest)
        for k in range(args.max_picks):
            q_now = arm.q()
            img = cam.grab()
            cv2.imwrite(str(out / f"seg{k + 1}_photo.png"), img)
            per, zone_xy, zone_how = perceive_test(img, cfg, kin, q_now, args.method, zone_file, zone_xy,
                                                   args.zone_outer_mm, args.calibrate)
            if per.error:
                print("perception:", per.error)
                log["segments"].append({"error": per.error})
                break
            refine_cubes(per, cfg, args.cube_fit, img=img)
            print(f"\n[{k + 1}] calibration {per.calib.method}, reprojection {per.calib.reproj_px:.2f}px, "
                  f"red zone {zone_how}, {len(per.cubes)} cube(s)")
            place_xy = zone_xy
            todo = [c for c in per.cubes if not in_place_zone(cfg, place_xy, c.xyz, 15.0)
                    and not any(np.hypot(*(c.xyz[:2] - u)) < skip_r for u in unreachable)]
            for c in todo:
                print(f"  cube ({c.xyz[0]:.1f}, {c.xyz[1]:.1f}) mm  yaw {c.yaw_deg:.1f} deg  [{c.fit}; "
                      f"original IoU fit ({c.iou_xy[0]:.1f}, {c.iou_xy[1]:.1f}) yaw {c.iou_yaw:.0f}]")
            overlay = draw_overlay(img, per.calib, per.markers, per.cubes, per.red_zone, cfg)
            for c in per.cubes:  # outline points used for the top-face edges (cyan)
                if c.edge_px is not None:
                    for q in c.edge_px.astype(int):
                        cv2.circle(overlay, tuple(q), 1, (255, 255, 0), -1)
            if not todo:
                cv2.imwrite(str(out / f"seg{k + 1}_overlay.png"), overlay)
                print("no cube left to pick")
                break
            slot, free, slot_info = choose_slot(img, per, cfg, place_xy)
            if not free:
                cv2.imwrite(str(out / f"seg{k + 1}_overlay.png"), overlay)
                print(f"red zone full ({slot_info}): stop")
                break
            c = min(todo, key=lambda c: np.hypot(*c.xyz[:2]))
            frames, info = plan_pick_place(kin, c.xyz, c.yaw_deg, place_target(cfg, slot), cfg,
                                           flip_place_roll=args.flip_place_roll)
            entry = {"red_zone": np.round(place_xy, 1).tolist(), "red_zone_how": zone_how,
                     "cube_xy": c.xyz[:2].round(1).tolist(), "cube_yaw": round(float(c.yaw_deg), 1),
                     "cube_fit": c.fit, "cube_iou_xy": np.round(c.iou_xy, 1).tolist(), "cube_iou_yaw": c.iou_yaw,
                     "slot": place_target(cfg, slot).round(1).tolist(), **slot_info}
            if frames is None:  # no wrist rolls without an IK plan
                print("  IK plan failed (no wrist roll for the policy):", info)
                entry["plan_error"] = info
                unreachable.append(c.xyz[:2])
                log["segments"].append(entry)
                continue
            env = target_env(cfg, c, slot, frames)
            entry["env"] = [round(float(v), 2) for v in env]
            draw_plan(overlay, per.calib, kin, frames)  # the IK plan: what the teacher would do
            cv2.imwrite(str(out / f"seg{k + 1}_overlay.png"), overlay)
            print(f"  -> cube ({c.xyz[0]:.1f}, {c.xyz[1]:.1f}) yaw {c.yaw_deg:.0f} to slot "
                  f"({entry['slot'][0]:.1f}, {entry['slot'][1]:.1f}); grasp roll {env[4]:.1f}, place roll {env[5]:.1f}")
            log["segments"].append(entry)
            if not live:
                pol.reset()
                a = pol.act(q_now, env)
                entry["first_action"] = [round(float(v), 2) for v in a]
                print("  policy first command:", ", ".join(f"{j} {v:.1f}" for j, v in zip(JOINTS, a[:6])),
                      f"| progress {a[6]:.2f}")
                print("dry run: nothing moved (one segment shown)")
                break
            ans = ask(f"  overlay: {out / f'seg{k + 1}_overlay.png'}\n  Enter = run the policy, s = skip this cube, q = quit: ", args)
            if ans == "q":
                break
            if ans == "s":
                unreachable.append(c.xyz[:2])
                continue
            arm.move_to(rest)
            rest_now = arm.q()
            t0 = time.time()
            end, sinfo, traj = run_segment(arm, pol, kin, env, rest_now, args, cfg, min_grip)
            entry.update(end=end, seconds=round(time.time() - t0, 1), **{k2: (round(v, 2) if isinstance(v, float) else v)
                                                                       for k2, v in sinfo.items()})
            (out / f"seg{k + 1}_traj.json").write_text(json.dumps({"joints": JOINTS, "fps": cfg["motion"]["fps"],
                                                                 "speed": args.speed, "env": entry["env"], "ticks": traj}))
            print(f"  segment {k + 1}: {end} after {entry['seconds']} s, max progress {sinfo['max_progress']:.2f}")
            if end != "done":
                arm.hold_here()
                if end == "grasp missed":
                    unreachable.append(c.xyz[:2])
                arm.move_to(rest, 0.7)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nstopped (Ctrl+C): arm holds its position")
        log["interrupted"] = True
        arm.hold_here()
        if live:
            try:
                if input("Enter = go back to rest slowly, q = stay here: ").strip().lower() != "q":
                    arm.move_to(rest, 0.7)
            except KeyboardInterrupt:
                pass
    finally:
        (out / "log.json").write_text(json.dumps(log, indent=1, default=str))
        if live and not args.keep_torque:
            print("torque will be turned OFF: the arm should be at rest")
        arm.close()
        cam.close()
        print("log ->", out / "log.json")
        if video is not None:
            print("video ->", video)


if __name__ == "__main__":
    main()
