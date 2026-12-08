"""Record a LeRobot dataset (for ACT / VLA) with the IK pipeline driving the arm instead of a leader arm.

Same format as the teleoperated pick_place_P0_backup86 set: 30 fps, observation.state (6 joints),
observation.images.front (640x480), action (6 joint targets), one task string. Per episode:

    you arrange the cubes -> Enter -> [recording] arm at rest -> photo -> IK plan -> pick & place ->
    re-look -> ... -> rest -> [stop] -> save / redo / quit

While the program looks at the photo and plans (arm standing still), no frames are written, so the
episode has no frozen gaps. A missed grasp is recorded as it happens (lift, back to rest, retry):
that is useful recovery data; press r at the end to throw an episode away instead.

    python scripts/record_auto.py                                  # settings: config "record" + "real_run"
    python scripts/record_auto.py --num-episodes 20 --repo-id group1/pick_place_auto
    python scripts/record_auto.py --resume                         # add episodes to an existing dataset
    python scripts/record_auto.py --fake data/real_frames/ep040_f0000.png --root /tmp/x   # test without hardware

The dataset goes to ~/.cache/huggingface/lerobot/<repo_id> (or --root). It is NOT uploaded; train
ACT on it with lerobot-train --dataset.repo_id=<repo_id> as for the recorded set.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pickcube.config import load_config  # noqa: E402
from pickcube.kinematics import ARM, SO101  # noqa: E402
from pickcube.pipeline import choose_slot, perceive  # noqa: E402
from pickcube.planner import (  # noqa: E402
    JOINTS, in_place_zone, place_target, plan_pick_place,
)


# ------------------------------------------------------------------------------------ robot
def make_robot(args, cfg):
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SOFollowerRobotConfig

    src = int(args.camera) if str(args.camera).isdigit() else args.camera
    w, h = cfg["image"]["width"], cfg["image"]["height"]
    cams = {args.camera_key: OpenCVCameraConfig(index_or_path=src, fps=cfg["motion"]["fps"], width=w, height=h)}
    g_rel = cfg.get("real_run", {}).get("gripper_max_rel")  # gripper clip = how hard it squeezes a cube
    max_rel = float(args.max_rel_deg) if g_rel is None else {
        **{j: float(args.max_rel_deg) for j in JOINTS}, "gripper": float(g_rel)}
    robot = SO101Follower(SOFollowerRobotConfig(
        port=args.port, id=args.id, use_degrees=True, cameras=cams, max_relative_target=max_rel,
        disable_torque_on_disconnect=not args.keep_torque))
    robot.connect(calibrate=False)
    if not robot.is_calibrated:
        robot.disconnect()
        sys.exit("calibration in the motors != calibration file: run lerobot calibration first")
    return robot


class FakeRobot:
    """No hardware: joints follow the commands instantly, the camera always shows one photo, the
    gripper stops at 15 when closing (as if holding a cube). For testing the recording only."""

    robot_type = "so_follower"

    def __init__(self, cfg, photo, key):
        self.key = key
        self.pos = {f"{j}.pos": float(v) for j, v in cfg["robot"]["rest_q"].items()}
        img = cv2.imread(photo)
        if img is None:
            sys.exit(f"cannot read {photo}")
        self.img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = self.img.shape[:2]
        self.observation_features = {**{f"{j}.pos": float for j in JOINTS}, key: (h, w, 3)}
        self.action_features = {f"{j}.pos": float for j in JOINTS}

    def get_observation(self):
        return {**self.pos, self.key: self.img.copy()}

    def send_action(self, a):
        for k, v in a.items():
            self.pos[k] = max(v, 15.0) if k == "gripper.pos" else v
        return a

    def disconnect(self):
        pass


# ------------------------------------------------------------------------------------ recorder
class Recorder:
    def __init__(self, robot, dataset, cfg, args):
        self.robot, self.ds, self.cfg, self.args = robot, dataset, cfg, args
        self.dt = 1.0 / (cfg["motion"]["fps"] * args.speed)
        self.n = 0
        self.t_next = None

    def state(self) -> dict:
        o = self.robot.get_observation()
        return {j: float(o[f"{j}.pos"]) for j in JOINTS}

    def image_bgr(self):
        o = self.robot.get_observation()
        return cv2.cvtColor(o[self.args.camera_key], cv2.COLOR_RGB2BGR), {j: float(o[f"{j}.pos"]) for j in JOINTS}

    def pause(self):
        """The arm stands still (looking, planning): stop the frame clock so no frames are written."""
        self.t_next = None

    def step(self, q: dict, record=True):
        """One control tick: observe, command, (record), keep the rate."""
        now = time.perf_counter()
        if self.t_next is None:
            self.t_next = now
        obs = self.robot.get_observation()
        action = {f"{j}.pos": float(q[j]) for j in JOINTS}
        self.robot.send_action(action)
        if record:
            frame = {"observation.state": np.array([obs[f"{j}.pos"] for j in JOINTS], np.float32),
                     f"observation.images.{self.args.camera_key}": obs[self.args.camera_key],
                     "action": np.array([action[f"{j}.pos"] for j in JOINTS], np.float32),
                     "task": self.args.task}
            self.ds.add_frame(frame)
            self.n += 1
        self.t_next += self.dt
        if not self.args.fake:
            time.sleep(max(0.0, self.t_next - time.perf_counter()))

    def play(self, frames, record=True):
        for f in frames:
            self.step({j: f[f"{j}.pos"] for j in JOINTS}, record)

    def move_to(self, q_to, max_step_deg=1.5, record=True):
        q0 = self.state()
        d = max(abs(q_to[j] - q0[j]) for j in ARM)
        n = max(1, int(np.ceil(d / max_step_deg)))
        for i in range(1, n + 1):
            self.step({j: q0[j] + (q_to[j] - q0[j]) * i / n for j in JOINTS}, record)

    def hold(self, q, seconds, record=True):
        for _ in range(max(1, int(seconds * self.cfg["motion"]["fps"]))):
            self.step(q, record)


def run_episode(rec: Recorder, cfg, kin, args, log) -> dict:
    """Pick every cube into the red zone, recording. Returns a short summary."""
    rest = {**cfg["robot"]["rest_q"], "gripper": cfg["robot"]["gripper_closed"]}
    min_grip = cfg["robot"].get("gripper_holding_min", 5.0)
    rc = cfg.get("real_run", {})
    skip_r = float(rc.get("skip_radius_mm", 15.0))
    zone_xy, unreachable, placed, missed = None, [], 0, 0
    rec.hold(rest, args.settle_s)  # a still start, as in the teleop episodes
    for _ in range(args.max_picks):
        rec.pause()
        img, q_now = rec.image_bgr()
        per = perceive(img, cfg, kin, q_now, args.method)
        if per.error:
            log(f"  perception: {per.error}")
            break
        if zone_xy is None:
            zone_xy = per.place_xy
        todo = [c for c in per.cubes if not in_place_zone(cfg, zone_xy, c.xyz, 15.0)
                and not any(np.hypot(*(c.xyz[:2] - u)) < skip_r for u in unreachable)]
        if not todo:
            break
        slot, free, _ = choose_slot(img, per, cfg, zone_xy)
        if not free:
            log("  red zone full")
            break
        c = min(todo, key=lambda c: np.hypot(*c.xyz[:2]))
        frames, info = plan_pick_place(kin, c.xyz, c.yaw_deg, place_target(cfg, slot), cfg)
        if frames is None:
            log(f"  cube ({c.xyz[0]:.0f}, {c.xyz[1]:.0f}) skipped: {info}")
            unreachable.append(c.xyz[:2])
            continue
        log(f"  cube ({c.xyz[0]:.0f}, {c.xyz[1]:.0f}) -> slot ({slot[0]:.0f}, {slot[1]:.0f})")
        if args.hover_check:  # stop above the cube (not recorded) and ask
            i_hover = max(i for i, f in enumerate(frames) if f["_phase"] == "to_cube")
            rec.move_to({j: frames[0][f"{j}.pos"] for j in JOINTS})
            rec.play(frames[:i_hover + 1])
            rec.pause()
            if input("  above the cube: Enter = go down, a = abort: ").strip().lower() == "a":
                rec.move_to(rest)
                unreachable.append(c.xyz[:2])
                continue
            start = i_hover + 1
        else:
            rec.move_to({j: frames[0][f"{j}.pos"] for j in JOINTS})
            start = 0
        i_close = max(i for i, f in enumerate(frames) if f["_phase"] == "close")
        rec.play(frames[start:i_close + 1])
        rec.hold({j: frames[i_close][f"{j}.pos"] for j in JOINTS}, 0.3)
        g = rec.state()["gripper"]
        if g < min_grip:
            log(f"  missed (gripper {g:.1f}): back to rest, retry")
            missed += 1
            rec.play([f for f in frames[i_close + 1:] if f["_phase"] == "lift"])
            rec.move_to(rest)
            continue
        rec.play(frames[i_close + 1:])
        placed += 1
    rec.hold(rest, args.settle_s)
    return {"placed": placed, "missed": missed, "frames": rec.n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--root", default=None, help="dataset folder (default ~/.cache/huggingface/lerobot/<repo_id>)")
    ap.add_argument("--num-episodes", type=int, default=None)
    ap.add_argument("--task", default=None)
    ap.add_argument("--resume", action="store_true", help="append to an existing dataset")
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--max-picks", type=int, default=None)
    ap.add_argument("--hover-check", action="store_true", help="stop above each cube and ask (not recorded)")
    ap.add_argument("--port", default=None)
    ap.add_argument("--id", default=None)
    ap.add_argument("--camera", default=None)
    ap.add_argument("--method", default=None)
    ap.add_argument("--keep-torque", action="store_true")
    ap.add_argument("--fake", default=None, metavar="PHOTO", help="no hardware: fake robot showing this photo")
    args = ap.parse_args()

    cfg = load_config()
    rc, rr = cfg.get("record", {}), cfg.get("real_run", {})
    for a, src, key, default in (
            ("repo_id", rc, "repo_id", "group1/pick_place_auto"), ("num_episodes", rc, "num_episodes", 10),
            ("task", rc, "task", "Pick up all the cubes respectively and place it in the red area."),
            ("speed", rc, "speed", 1.0), ("max_picks", rr, "max_picks", 4), ("port", rr, "port", "/dev/ttyACM0"),
            ("id", rr, "robot_id", "my_awesome_follower_arm"), ("camera", rr, "camera", "0"),
            ("method", rr, "method", "selfcal")):
        if getattr(args, a) is None:
            setattr(args, a, src.get(key, default))
    args.camera_key = rc.get("camera_key", "front")
    args.settle_s = float(rc.get("settle_s", 0.5))
    args.max_rel_deg = float(rr.get("max_rel_deg", 10.0))
    args.keep_torque = args.keep_torque or bool(rr.get("keep_torque", False))
    use_videos = bool(rc.get("use_videos", True))

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.feature_utils import hw_to_dataset_features

    kin = SO101(cfg)
    robot = FakeRobot(cfg, args.fake, args.camera_key) if args.fake else make_robot(args, cfg)
    features = {**hw_to_dataset_features(robot.action_features, "action", use_videos),
                **hw_to_dataset_features(robot.observation_features, "observation", use_videos)}
    if args.resume:
        # newer lerobot versions refuse resume without an explicit root: use the default cache folder
        if args.root is None:
            from lerobot.utils.constants import HF_LEROBOT_HOME
            args.root = HF_LEROBOT_HOME / args.repo_id
        ds = LeRobotDataset.resume(args.repo_id, root=args.root, image_writer_threads=4)
    else:
        ds = LeRobotDataset.create(args.repo_id, cfg["motion"]["fps"], features, root=args.root,
                                   robot_type="so_follower", use_videos=use_videos, image_writer_threads=4)
    print(f"dataset: {ds.root}  ({ds.meta.total_episodes} episodes so far)   speed x{args.speed}")
    print(f"task: {args.task}")
    rec = Recorder(robot, ds, cfg, args)
    rest = {**cfg["robot"]["rest_q"], "gripper": cfg["robot"]["gripper_closed"]}
    saved = 0
    try:
        if not args.fake:
            input("Arm will move to the rest pose (not recorded). Enter = go: ")
        rec.move_to(rest, 1.0, record=False)
        while saved < args.num_episodes:
            a = "" if args.fake else input(
                f"\n[episode {ds.meta.total_episodes}]  put the cubes, hands away. Enter = record, q = stop: ").strip().lower()
            if a == "q":
                break
            rec.n = 0
            t0 = time.time()
            res = run_episode(rec, cfg, kin, args, print)
            rec.pause()
            print(f"  done: {res['placed']} placed, {res['missed']} missed, {res['frames']} frames "
                  f"({res['frames'] / cfg['motion']['fps']:.1f} s of data, {time.time() - t0:.0f} s wall)")
            a = "" if args.fake else input("  Enter = save, r = discard (redo), q = save and stop: ").strip().lower()
            if a == "r" or res["frames"] == 0:
                ds.clear_episode_buffer()
                print("  discarded")
                continue
            ds.save_episode()
            saved += 1
            print(f"  saved episode {ds.meta.total_episodes - 1}")
            if a == "q":
                break
    except KeyboardInterrupt:
        print("\nstopped (Ctrl+C): the current episode is discarded")
        if ds.has_pending_frames():
            ds.clear_episode_buffer()
        if not args.fake:
            try:
                if input("Enter = back to rest slowly, q = stay: ").strip().lower() != "q":
                    rec.move_to(rest, 0.7, record=False)
            except KeyboardInterrupt:
                pass
    finally:
        ds.finalize()
        robot.disconnect()
        print(f"\n{saved} episode(s) saved this run, {ds.meta.total_episodes} in total -> {ds.root}")


if __name__ == "__main__":
    main()
