"""Real SO-101: camera -> ArUco / cubes -> IK plan -> joint commands, cube by cube, into the red zone.
Step-by-step guide and which config field to change for what: RUN_REAL.md. Defaults: config "real_run".

    # 0) no robot, no camera: plan on a saved photo (overlay -> outputs/real_run/)
    python scripts/run_real.py --image data/real_frames/ep040_f0000.png
    # 1) camera only, robot not moved: check detection + plan live
    python scripts/run_real.py --camera 0 --dry-run
    # 2) robot: stops above each cube and asks before going down (default), half speed
    python scripts/run_real.py --port /dev/ttyACM0 --camera 0
    # 3) once trusted
    python scripts/run_real.py --port /dev/ttyACM0 --camera 0 --speed 1.0 --yes

Each round: arm at the rest pose (out of the camera's way) -> photo -> perception (same code as the
MuJoCo simulation) -> nearest reachable cube -> free red-zone slot (seen in the photo) -> plan ->
execute at the config fps x --speed. After closing the jaws, the gripper reading is checked: if it
closed on nothing, the place part is skipped and the arm goes back to rest. Ctrl+C at any time: the
arm stops where it is, then (after Enter) goes back to rest slowly.

!! The torque is turned OFF when the program exits (lerobot default), so the arm must end at the rest
pose resting on itself. Use --keep-torque to keep holding. Keep a hand near the arm the first times. !!

The camera is recorded the whole time to outputs/real_run/<time>/run.mp4 (config real_run.record_video,
or --no-video).
"""

from __future__ import annotations

import argparse
import json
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
from pickcube.planner import JOINTS, in_place_zone, place_target, plan_pick_place  # noqa: E402
from scripts.sim_run import draw_overlay  # noqa: E402


# ------------------------------------------------------------------------------------ devices
class Camera:
    """lerobot OpenCV camera, or a still image (--image) for offline tests. Returns BGR 640x480.

    With video=path, a background thread reads the camera all the time and writes every frame to an
    mp4 (the whole run, arm moving included); grab() then returns the next frame after the call."""

    def __init__(self, args, cfg, video: Path | None = None):
        self.still, self.writer, self.thread = None, None, None
        if args.image:
            self.still = cv2.imread(args.image)
            if self.still is None:
                sys.exit(f"cannot read {args.image}")
            return
        from lerobot.cameras.configs import ColorMode
        from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

        src = int(args.camera) if str(args.camera).isdigit() else args.camera
        w, h = cfg["image"]["width"], cfg["image"]["height"]
        self.fps = 30
        self.cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=src, fps=self.fps, width=w, height=h,
                                                   color_mode=ColorMode.BGR))
        self.cam.connect()
        if video is not None:
            import threading
            self.writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            self.lock, self.stop = threading.Lock(), threading.Event()
            self.last, self.last_t = None, 0.0
            self.thread = threading.Thread(target=self._record, daemon=True)
            self.thread.start()

    def _record(self):
        t0, written = time.perf_counter(), 0
        while not self.stop.is_set():
            try:
                f = self.cam.read()
            except Exception as e:  # keep the run going even if one read fails
                print("camera read failed:", e)
                time.sleep(0.05)
                continue
            now = time.perf_counter()
            with self.lock:
                self.last, self.last_t = f, now
            # keep the video in real time: repeat a frame if the camera delivered late
            n = max(1, int(round((now - t0) * self.fps)) - written)
            for _ in range(n):
                self.writer.write(f)
            written += n

    def grab(self):
        if self.still is not None:
            return self.still.copy()
        if self.thread is None:
            for _ in range(5):  # drop frames buffered while the arm was moving
                self.cam.read()
            return self.cam.read()
        t = time.perf_counter() + 0.2  # a frame taken after the arm has stopped
        while True:
            with self.lock:
                if self.last is not None and self.last_t > t:
                    return self.last.copy()
            time.sleep(0.01)

    def close(self):
        if self.still is None:
            if self.thread is not None:
                self.stop.set()
                self.thread.join(timeout=2)
                self.writer.release()
            self.cam.disconnect()


class Arm:
    """lerobot SO101Follower (use_degrees=True: the units the planner uses), or None in dry runs."""

    def __init__(self, args, cfg):
        self.cfg, self.robot = cfg, None
        self.fps = cfg["motion"]["fps"] * args.speed
        if args.dry_run or args.image:
            return
        from lerobot.robots.so_follower import SO101Follower, SOFollowerRobotConfig

        # per-motor clip: the gripper's (real_run.gripper_max_rel) also caps how hard it squeezes a held cube
        g_rel = cfg.get("real_run", {}).get("gripper_max_rel")
        max_rel = float(args.max_rel_deg) if g_rel is None else {
            **{j: float(args.max_rel_deg) for j in JOINTS}, "gripper": float(g_rel)}
        self.robot = SO101Follower(SOFollowerRobotConfig(
            port=args.port, id=args.id, use_degrees=True, max_relative_target=max_rel,
            disable_torque_on_disconnect=not args.keep_torque))
        self.robot.connect(calibrate=False)
        if not self.robot.is_calibrated:
            self.robot.disconnect()
            sys.exit("calibration in the motors != calibration file: run lerobot calibration first")
        calib = Path(cfg["robot"]["calibration_file"]).expanduser()
        if self.robot.calibration_fpath.resolve() != calib.resolve():
            print(f"warning: lerobot uses {self.robot.calibration_fpath}, config limits come from {calib}")

    def q(self) -> dict:
        if self.robot is None:
            return {**self.cfg["robot"]["rest_q"]}
        obs = self.robot.bus.sync_read("Present_Position")
        return {j: float(obs[j]) for j in JOINTS}

    def send(self, q: dict):
        self.robot.send_action({f"{j}.pos": float(q[j]) for j in JOINTS})

    def play(self, frames):
        """Send the frames at the control rate."""
        dt = 1.0 / self.fps
        t = time.perf_counter()
        for f in frames:
            self.send({j: f[f"{j}.pos"] for j in JOINTS})
            t += dt
            time.sleep(max(0.0, t - time.perf_counter()))

    def move_to(self, q_to: dict, max_step_deg=1.0):
        """Slow joint-space move from the present pose (used to go to / back to rest)."""
        q0 = self.q()
        d = max(abs(q_to[j] - q0[j]) for j in ARM)
        n = max(1, int(np.ceil(d / max_step_deg)))
        self.play([{f"{j}.pos": q0[j] + (q_to[j] - q0[j]) * i / n for j in JOINTS} for i in range(1, n + 1)])
        time.sleep(0.3)

    def hold_here(self):
        if self.robot is not None:
            self.send(self.q())

    def close(self):
        if self.robot is not None:
            self.robot.disconnect()


# ------------------------------------------------------------------------------------ helpers
def ask(prompt, args) -> str:
    if not args.confirm:
        return ""
    return input(prompt).strip().lower()


def draw_plan(img, calib, kin, frames, color=(0, 200, 0)):
    """Planned grasp-point path, and the arm at the grasp moment, projected into the photo."""
    if calib.P is None:
        return img
    tips = np.array([f["_tip"] for f in frames])
    uv = calib.world_to_px(tips).astype(int)
    cv2.polylines(img, [uv.reshape(-1, 1, 2)], False, (255, 160, 0), 1)
    g = next(f for f in frames if f["_phase"] == "close")
    fp = kin.fk_points({j: g[f"{j}.pos"] for j in JOINTS})
    uv = calib.world_to_px(np.vstack([fp["chain"], fp["tip"]]))
    for a, b in zip(uv[:-1], uv[1:]):
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), color, 2)
    cv2.circle(img, tuple(uv[-1].astype(int)), 5, color, 2)
    return img


# ------------------------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # defaults come from config/project.json "real_run"; anything given here overrides it
    ap.add_argument("--port", default=None)
    ap.add_argument("--id", default=None, help="lerobot robot id (calibration file name)")
    ap.add_argument("--camera", default=None, help="camera index or /dev/videoN")
    ap.add_argument("--image", default=None, help="use a saved photo instead of the camera (implies --dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="do not connect the robot: detect + plan only")
    ap.add_argument("--method", default=None, choices=["auto", "homography", "selfcal", "dlt"])
    ap.add_argument("--max-picks", type=int, default=None)
    ap.add_argument("--speed", type=float, default=None, help="x the config fps (0.5 = half speed)")
    ap.add_argument("--no-hover-check", action="store_true",
                    help="do not stop above the cube to ask before going down")
    ap.add_argument("--yes", action="store_true", help="never ask (no confirmation, no hover stop)")
    ap.add_argument("--max-rel-deg", type=float, default=None,
                    help="lerobot safety clip of one command vs the present position (deg)")
    ap.add_argument("--min-grip", type=float, default=None,
                    help="gripper reading after closing below this = nothing grasped "
                         "(default: robot.gripper_holding_min in config, else 5)")
    ap.add_argument("--keep-torque", action="store_true", help="keep the motors powered when exiting")
    ap.add_argument("--no-video", action="store_true", help="do not record the camera to run.mp4")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "real_run"))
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
    warn_px = float(rc.get("warn_reprojection_px", 3.0))
    skip_r = float(rc.get("skip_radius_mm", 15.0))
    kin = SO101(cfg)
    rest = {**cfg["robot"]["rest_q"], "gripper": cfg["robot"]["gripper_closed"]}
    min_grip = args.min_grip if args.min_grip is not None else cfg["robot"].get("gripper_holding_min", 5.0)
    out = Path(args.out) / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log = {"args": vars(args), "picks": []}

    video = None if (args.image or args.no_video or not rc.get("record_video", True)) else out / "run.mp4"
    cam = Camera(args, cfg, video)
    arm = Arm(args, cfg)
    live = arm.robot is not None
    print(f"robot: {'CONNECTED' if live else 'not connected (dry run)'}   "
          f"camera: {args.image or args.camera}   speed x{args.speed}   outputs -> {out}")

    zone_xy, unreachable = None, []
    try:
        if live:
            if ask("Arm will move to the rest pose. Enter = go, q = quit: ", args) == "q":
                return
            arm.move_to(rest)
        for k in range(args.max_picks):
            q_now = arm.q()
            img = cam.grab()
            cv2.imwrite(str(out / f"pick{k + 1}_photo.png"), img)
            per = perceive(img, cfg, kin, q_now, args.method)
            if per.error:
                print("perception:", per.error)
                log["picks"].append({"error": per.error})
                break
            print(f"\n[{k + 1}] calibration {per.calib.method}, reprojection {per.calib.reproj_px:.2f}px, "
                  f"red zone {'seen' if per.red_zone is not None else 'NOT seen (config position)'}, "
                  f"{len(per.cubes)} cube(s)")
            if per.calib.reproj_px > warn_px:
                print(f"  ! marker reprojection > {warn_px} px: marker layout in the config may be wrong")
            if zone_xy is None:
                zone_xy = per.place_xy
            # cubes already in (or sticking out of) the red zone are done
            todo = [c for c in per.cubes if not in_place_zone(cfg, zone_xy, c.xyz, 15.0)
                    and not any(np.hypot(*(c.xyz[:2] - u)) < skip_r for u in unreachable)]
            for c in todo:
                print(f"  cube ({c.xyz[0]:.1f}, {c.xyz[1]:.1f}) mm  yaw {c.yaw_deg:.0f} deg")
            overlay = draw_overlay(img, per.calib, per.markers, per.cubes, per.red_zone, cfg)
            if not todo:
                cv2.imwrite(str(out / f"pick{k + 1}_overlay.png"), overlay)
                print("no cube left to pick")
                break
            slot, free, slot_info = choose_slot(img, per, cfg, zone_xy)
            if not free:
                cv2.imwrite(str(out / f"pick{k + 1}_overlay.png"), overlay)
                print(f"red zone full ({slot_info}): stop")
                break
            c = min(todo, key=lambda c: np.hypot(*c.xyz[:2]))
            frames, info = plan_pick_place(kin, c.xyz, c.yaw_deg, place_target(cfg, slot), cfg)
            entry = {"cube_xy": c.xyz[:2].round(1).tolist(), "cube_yaw": round(float(c.yaw_deg), 1),
                     "slot": slot.round(1).tolist(), **slot_info}
            if frames is None:
                print("  plan failed:", info)
                entry["plan_error"] = info
                unreachable.append(c.xyz[:2])
                log["picks"].append(entry)
                continue
            draw_plan(overlay, per.calib, kin, frames)
            cv2.imwrite(str(out / f"pick{k + 1}_overlay.png"), overlay)
            (out / f"pick{k + 1}_traj.json").write_text(json.dumps({"fps": cfg["motion"]["fps"], "frames": frames}))
            print(f"  -> cube ({c.xyz[0]:.1f}, {c.xyz[1]:.1f}) to slot ({slot[0]:.1f}, {slot[1]:.1f}); "
                  f"pitch {info['pitch_pick']}, {info['duration_s'] / args.speed:.1f} s")
            for w in ("warning", "warning_z"):
                if w in info:
                    print("  !", info[w])
            entry["plan"] = info
            log["picks"].append(entry)
            if not live:
                print("dry run: nothing moved (one plan shown; the robot would re-look after each pick)")
                break
            a = ask(f"  overlay: {out / f'pick{k + 1}_overlay.png'}\n  Enter = pick, s = skip this cube, q = quit: ", args)
            if a == "q":
                break
            if a == "s":
                unreachable.append(c.xyz[:2])
                continue

            # start the plan from where the arm really is
            arm.move_to({j: frames[0][f"{j}.pos"] for j in JOINTS})
            i0 = 0
            if args.hover:
                i_hover = max(i for i, f in enumerate(frames) if f["_phase"] == "to_cube")
                arm.play(frames[:i_hover + 1])
                i0 = i_hover + 1
                if input("  above the cube: aligned? Enter = go down, a = abort (back to rest): ").strip().lower() == "a":
                    entry["aborted_at"] = "hover"
                    arm.move_to(rest)
                    unreachable.append(c.xyz[:2])
                    continue
            # down, close, then check the gripper before carrying anything
            i_close = max(i for i, f in enumerate(frames) if f["_phase"] == "close")
            arm.play(frames[i0:i_close + 1])
            time.sleep(0.3)
            g = arm.q()["gripper"]
            entry["gripper_after_close"] = round(g, 1)
            if g < min_grip:
                print(f"  ! gripper closed to {g:.1f} (< {min_grip}): nothing grasped, back to rest")
                entry["grasp_missed"] = True
                arm.play([f for f in frames[i_close + 1:] if f["_phase"] == "lift"])
                arm.move_to(rest)
                continue
            print(f"  holding (gripper {g:.1f}), placing")
            arm.play(frames[i_close + 1:])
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
