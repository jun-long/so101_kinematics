"""MuJoCo physics simulation of the whole loop: camera image -> ArUco/selfcal -> cubes -> IK plan ->
joint commands to the simulated SO-101 (position servos) -> did the cubes end up in the red zone?

    python scripts/mj_run.py                       # 1 episode, video -> outputs/mujoco/episode_000.mp4
    python scripts/mj_run.py --trials 30 --no-video
    python scripts/mj_run.py --view                # live MuJoCo viewer window (needs a display)
    python scripts/mj_run.py --camera basic        # the real P0 camera pose instead of a random one

Each episode: random camera (tilt <= 30 deg, distance 85-125 cm, f 650-1050 px), 1-2 cubes at random
positions/yaw. The robot re-looks after every placement (the camera image is re-rendered) and picks
any cube still outside the red zone, up to --max-picks times.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pickcube import mj_sim  # noqa: E402
from pickcube.config import load_config  # noqa: E402
from pickcube.pipeline import perceive, slot_dark_fraction  # noqa: E402
from pickcube.planner import choose_place_slot, place_slots, place_target, plan_pick_place  # noqa: E402
from pickcube.sim_scene import basic_camera, random_camera, red_zone_from_cfg, sample_cubes  # noqa: E402
from pickcube.vision import marker_world_corners, work_polygon_world  # noqa: E402
from scripts.sim_run import draw_overlay  # noqa: E402


class Episode:
    def __init__(self, cfg, cubes, cam, video_path=None, viewer=False):
        self.cfg = cfg
        self.m, self.d, info = mj_sim.build(cfg, cubes, cam)
        self.kin = info["kin"]
        self.po = info["pan_off"]
        self.kg = mj_sim.grip_deg_per_unit(cfg)
        self.n_sub = max(1, round(1.0 / cfg["motion"]["fps"] / self.m.opt.timestep))
        self.task_r = mujoco.Renderer(self.m, 480, 640)
        self.vid = None
        self.tick = 0
        if video_path:
            self.side_r = mujoco.Renderer(self.m, 480, 640)
            self.vid = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 480))
        self.viewer = mujoco.viewer.launch_passive(self.m, self.d) if viewer else None
        self.caption = ""
        rest = {**cfg["robot"]["rest_q"], "gripper": cfg["robot"]["gripper_closed"]}
        self.d.qpos[:6] = self.d.ctrl[:6] = mj_sim.to_qpos(rest, self.kg, self.po)
        mujoco.mj_forward(self.m, self.d)
        self.hold(0.5)

    def close(self):
        if self.vid is not None:
            self.vid.release()
        if self.viewer is not None:
            self.viewer.close()
        self.task_r.close()
        if self.vid is not None:
            self.side_r.close()

    # ------------------------------------------------------------------ stepping
    def step_frame(self, ctrl):
        self.d.ctrl[:6] = ctrl
        t0 = time.time()
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)
        self.tick += 1
        if self.viewer is not None:
            self.viewer.sync()
            time.sleep(max(0.0, 1.0 / self.cfg["motion"]["fps"] - (time.time() - t0)))
        if self.vid is not None and self.tick % 1 == 0:
            a = mj_sim.render(self.m, self.d, self.side_r, "side")
            b = mj_sim.render(self.m, self.d, self.task_r, "task")
            cv2.putText(a, self.caption, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)
            self.vid.write(np.hstack([a, b]))

    def hold(self, seconds):
        for _ in range(int(seconds * self.cfg["motion"]["fps"])):
            self.step_frame(self.d.ctrl[:6].copy())

    def state(self):
        return mj_sim.from_qpos(self.d.qpos[:6], self.kg, self.po)

    def cube_poses(self):
        out = []
        for i in range(self.m.nbody):
            if self.m.body(i).name.startswith("cube"):
                p = self.d.xpos[i] * 1000
                R = self.d.xmat[i].reshape(3, 3)
                yaw = np.rad2deg(np.arctan2(R[1, 0], R[0, 0]))
                out.append((p, ((yaw + 45) % 90) - 45, R[2, 2]))
        return out

    def camera_image(self):
        return mj_sim.render(self.m, self.d, self.task_r, "task")

    def execute(self, frames, label):
        for f in frames:
            self.caption = f"{label}: {f['_phase']}"
            self.step_frame(mj_sim.to_qpos({j: f[f"{j}.pos"] for j in mj_sim.JOINTS}, self.kg, self.po))


def run_episode(cfg, rng, args, idx, out: Path):
    poly = work_polygon_world(cfg)
    rz_true = red_zone_from_cfg(cfg)
    cam = basic_camera(cfg) if args.camera == "basic" else None
    while cam is None:
        c = random_camera(rng, cfg, tilt_max=args.tilt_max)
        allpts = np.concatenate(list(marker_world_corners(cfg).values()))
        uv, dep = c.project(allpts)
        if (dep > 0).all() and (uv[:, 0] > 5).all() and (uv[:, 0] < 635).all() and (uv[:, 1] > 5).all() and (uv[:, 1] < 475).all():
            cam = c
    n = args.cubes or int(rng.integers(1, 3))
    cubes = sample_cubes(rng, cfg, n, poly, rz_true)
    video = (out / f"episode_{idx:03d}.mp4") if args.video_every and idx % args.video_every == 0 else None
    ep = Episode(cfg, cubes, cam, video, args.view)
    log = {"episode": idx, "camera_f_px": float(cam.K[0, 0]), "cubes_true": [list(map(float, c)) for c in cubes],
           "picks": []}
    unreachable = []
    zone_xy = None
    try:
        for k in range(args.max_picks):
            img = ep.camera_image()
            per = perceive(img, cfg, ep.kin, ep.state(), args.method)
            if k == 0:
                cv2.imwrite(str(out / f"episode_{idx:03d}_view.png"),
                            draw_overlay(img, per.calib, per.markers, per.cubes, per.red_zone, cfg) if per.calib else img)
            if per.error:
                log["picks"].append({"error": per.error})
                break
            todo = [c for c in per.cubes if not mj_sim.in_red_zone(cfg, c.xyz[:2], -15)
                    and not any(np.hypot(*(c.xyz[:2] - b)) < 10 for b in unreachable)]
            if not todo:
                break
            # perception error vs. the nearest true cube
            true = [p for p, _, _ in ep.cube_poses()]
            c = min(todo, key=lambda c: np.hypot(*c.xyz[:2]))
            j = int(np.argmin([np.hypot(*(t[:2] - c.xyz[:2])) for t in true]))
            entry = {"detected_xy": c.xyz[:2].round(1).tolist(), "detected_yaw": round(float(c.yaw_deg), 1),
                     "true_xy": true[j][:2].round(1).tolist(), "xy_err_mm": round(float(np.hypot(*(true[j][:2] - c.xyz[:2]))), 1),
                     "red_zone_detected": per.red_zone is not None}
            # the red zone does not move: keep its first detection (placed cubes hide part of the
            # outline and would shift the detected center, and with it the slots)
            if zone_xy is None:
                zone_xy = per.place_xy
            # which red-zone slots already hold a cube: seen in the current camera image
            dark = slot_dark_fraction(img, per.calib, cfg, place_slots(cfg, zone_xy))
            taken = [f > cfg["place"].get("slot_max_dark", 0.06) for f in dark]
            slot, free = choose_place_slot(cfg, zone_xy, taken=taken)
            entry["place_slot"], entry["slots_taken"] = slot.round(1).tolist(), taken
            entry["slots_dark"] = [round(f, 3) for f in dark]
            if not free:  # never stack: stop instead
                entry["plan_error"] = "red zone full: no free slot"
                log["picks"].append(entry)
                break
            frames, info = plan_pick_place(ep.kin, c.xyz, c.yaw_deg, place_target(cfg, slot), cfg)
            if frames is None:
                entry["plan_error"] = info
                unreachable.append(c.xyz[:2])
                log["picks"].append(entry)
                continue
            ep.execute(frames, f"ep{idx} pick {k + 1}")
            ep.hold(0.7)

            entry["plan"] = {kk: v for kk, v in info.items() if kk in ("pitch_pick", "duration_s", "max_joint_step_deg")}
            log["picks"].append(entry)
    except Exception as e:  # noqa: BLE001
        log["exception"] = repr(e)
    ep.caption = "done"
    ep.hold(0.5)
    final = ep.cube_poses()
    half = cfg["cube"]["size_mm"] / 2
    from pickcube.vision import marker_frame
    zup, _ = marker_frame(cfg)
    zone_yaw = np.rad2deg(np.arctan2(zup[1], zup[0]))
    log["cubes_final"] = [{"xy": p[:2].round(1).tolist(), "z": round(float(p[2]), 1), "upright": bool(up > 0.95),
                           "yaw_vs_zone_deg": round(float((yaw - zone_yaw + 45) % 90 - 45), 1),
                           "in_red_zone": bool(mj_sim.in_red_zone(cfg, p[:2])),
                           "on_table": bool(p[2] < half + 5)} for p, yaw, up in final]
    # a cube only counts if it stands on the table inside the red zone (not stacked / tipped over)
    log["success"] = all(c["in_red_zone"] and c["on_table"] for c in log["cubes_final"])
    ep.close()
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cubes", type=int, default=0, help="cubes per episode (0 = random 1-2)")
    ap.add_argument("--camera", default="random", choices=["random", "basic"])
    ap.add_argument("--tilt-max", type=float, default=30.0)
    ap.add_argument("--method", default="selfcal", choices=["auto", "homography", "selfcal", "dlt"])
    ap.add_argument("--max-picks", type=int, default=3)
    ap.add_argument("--video-every", type=int, default=None, help="save a video every N episodes (default: only "
                    "the first)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--view", action="store_true", help="open the interactive MuJoCo viewer")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "mujoco"))
    args = ap.parse_args()
    if args.view:
        os.environ["MUJOCO_GL"] = "glfw"
        import mujoco.viewer  # noqa: F401
    if args.no_video:
        args.video_every = 0
    elif args.video_every is None:
        args.video_every = 10**9  # only episode 0
    cfg = load_config()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    logs = []
    for i in range(args.trials):
        t0 = time.time()
        log = run_episode(cfg, rng, args, i, out)
        logs.append(log)
        errs = [p.get("xy_err_mm") for p in log["picks"] if "xy_err_mm" in p]
        print(f"episode {i:3d}: {'OK  ' if log['success'] else 'FAIL'} cubes={len(log['cubes_true'])} "
              f"picks={len(log['picks'])} xy_err={errs} f={log['camera_f_px']:.0f} "
              f"final={[(c['xy'], c['in_red_zone'], 'table' if c['on_table'] else 'STACKED/TIPPED') for c in log['cubes_final']]} "
              f"{log.get('exception', '')} ({time.time() - t0:.0f}s)", flush=True)
    n_ok = sum(l["success"] for l in logs)
    n_cubes = sum(len(l["cubes_final"]) for l in logs)
    n_cubes_ok = sum(c["in_red_zone"] and c["on_table"] for l in logs for c in l["cubes_final"])
    n_stacked = sum(c["in_red_zone"] and not c["on_table"] for l in logs for c in l["cubes_final"])
    summary = {"episodes": len(logs), "episode_success": n_ok, "cubes": n_cubes, "cubes_in_red_zone": n_cubes_ok,
               "cubes_in_red_zone_not_on_table": n_stacked, "episodes_log": logs}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nepisodes fully successful: {n_ok}/{len(logs)}   cubes placed: {n_cubes_ok}/{n_cubes}   "
          f"stacked/tipped in red zone: {n_stacked}   -> {out}")


if __name__ == "__main__":
    main()
