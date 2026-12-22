"""Video of how the training data is collected: the IK planner (the "expert") clearing one layout in
MuJoCo, exactly as gen_pick_dataset.py recorded it, with what is saved at every tick drawn underneath.

The dataset has no images, so the layout is run again from its gen log entry (same cubes, same camera
seed, same jaw speed, same settings) and the replay is checked against the saved episode: the bottom
right of every frame says how far the replayed observation.state is from the dataset (normally 0.00).

    python scripts/demo_video.py                         # 3 layouts: near cube, far cube, two cubes
    python scripts/demo_video.py --episodes 0 4521       # the layouts of these dataset episodes
    python scripts/demo_video.py --layouts c_r0_c0_b2    # gen log ids

Output: <out>/demo_<layout>.mp4 (one per layout) and <out>/demo_all.mp4 (all of them, after a title
card). Needs the dataset's arm calibration: <dataset>_calibration.json, else --calibration
(sim_pick_v8 was made with sim_pick_v7_calibration.json, which is the default here when v8's is missing).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

W, H = 640, 480          # each MuJoCo view
PANEL_H = 340            # data panel under the views
FONT = cv2.FONT_HERSHEY_SIMPLEX
INK, DIM, ACC = (30, 30, 30), (110, 110, 110), (40, 120, 230)  # BGR
PHASE_TEXT = {
    "rest": "at the photo pose", "to_cube": "moving to the cube", "open_max": "waiting for the jaw to open",
    "descend": "descending over the cube", "approach": "final approach", "close": "closing the jaw (grasp)",
    "lift": "lifting the cube", "to_place": "carrying to the red zone", "lower": "lowering into the slot",
    "release": "opening the jaw (release)", "retreat": "moving up and away", "close_empty": "closing the empty jaw",
    "to_rest": "returning to the photo pose",
}


# ------------------------------------------------------------------------------------ settings
def dataset_settings(dataset: Path, calibration: str | None) -> Path:
    """<dataset>_project.json with a calibration file that exists on this computer (a temp copy)."""
    snap = dataset.parent / f"{dataset.name}_project.json"
    cfg = json.loads(snap.read_text())
    cal = Path(calibration).expanduser() if calibration else dataset.parent / f"{dataset.name}_calibration.json"
    if not cal.exists() and not calibration and dataset.name == "sim_pick_v8":
        cal = dataset.parent / "sim_pick_v7_calibration.json"  # v8 was generated with v7's calibration
    if not cal.exists():
        sys.exit(f"arm calibration {cal} not found: give --calibration")
    cfg["robot"]["calibration_file"] = str(cal.resolve())
    tmp = Path(tempfile.mkdtemp(prefix="demo_video_")) / snap.name
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    return tmp


def load_log(dataset: Path) -> list[dict]:
    path = dataset.parent / f"{dataset.name}_gen_log.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def default_layouts(log: list[dict]) -> list[dict]:
    """A near single cube, a far single cube and a two-cube layout, all fully placed."""
    good = [r for r in log if r.get("all_placed") and r["episodes"] and all(s.get("ok") for s in r["segments"])]
    one = [r for r in good if len(r["cubes"]) == 1]
    dist = lambda r: float(np.hypot(*r["cubes"][0][:2]))  # noqa: E731
    near = min((r for r in one if dist(r) > 150), key=lambda r: abs(dist(r) - 170))
    far = min(one, key=lambda r: abs(dist(r) - 270))
    two = next(r for r in good if len(r["cubes"]) == 2 and len(r["episodes"]) == 2)
    return [near, far, two]


def dataset_states(dataset: Path, episodes: list[int]) -> dict[int, np.ndarray]:
    import pandas as pd

    out = {}
    for f in sorted((dataset / "data").rglob("*.parquet")):
        df = pd.read_parquet(f, columns=["episode_index", "observation.state"])
        df = df[df["episode_index"].isin(episodes)]
        for e, g in df.groupby("episode_index"):
            out[int(e)] = np.stack(g["observation.state"].values)
    return out


# ------------------------------------------------------------------------------------ drawing
def text(img, s, xy, scale=0.5, color=INK, thick=1):
    cv2.putText(img, s, xy, FONT, scale, color, thick, cv2.LINE_AA)


def label(img, s):
    (tw, th), _ = cv2.getTextSize(s, FONT, 0.55, 1)
    cv2.rectangle(img, (8, 8), (20 + tw, 18 + th + 6), (255, 255, 255), -1)
    text(img, s, (14, 14 + th), 0.55)


def title_card(lines: list[str], seconds: float, fps: int):
    img = np.full((H + PANEL_H, 2 * W, 3), 250, np.uint8)
    y = 200
    for i, s in enumerate(lines):
        scale, thick = (1.0, 2) if i == 0 else (0.65, 1)
        (tw, _), _ = cv2.getTextSize(s, FONT, scale, thick)
        text(img, s, ((2 * W - tw) // 2, y), scale, INK if i == 0 else DIM, thick)
        y += 60 if i == 0 else 38
    return [img] * int(seconds * fps)


class Overlay:
    """What the dataset records at this tick, drawn under the two views."""

    def __init__(self, dataset_name: str, layout: dict):
        self.ds, self.layout = dataset_name, layout

    def panel(self, st):
        p = np.full((PANEL_H, 2 * W, 3), 250, np.uint8)
        cv2.line(p, (0, 0), (2 * W, 0), (200, 200, 200), 1)
        ep = st["episode"]
        head = (f"{self.ds}  episode {ep}" if ep is not None else f"{self.ds}  (this pick failed: not saved)") \
            + f"   |   layout {self.layout['id']}, pick {st['pick'] + 1}   |   t = {st['t']:.1f} s"
        text(p, head, (14, 26), 0.55, INK, 1)
        # phase + progress bar
        text(p, f"phase: {st['phase']}", (14, 58), 0.6, ACC, 2)
        text(p, PHASE_TEXT.get(st["phase"], ""), (14, 82), 0.5, DIM)
        x0, x1, y = 14, 2 * W - 14, 100
        cv2.rectangle(p, (x0, y), (x1, y + 14), (225, 225, 225), -1)
        cv2.rectangle(p, (x0, y), (x0 + int((x1 - x0) * st["progress"]), y + 14), ACC, -1)
        text(p, f"progress label (action[6]) = {st['progress']:.3f}", (x0, y + 34), 0.5)
        # joints: observation.state vs action
        y0 = 170
        text(p, "joint", (14, y0), 0.5, DIM)
        text(p, "observation.state", (150, y0), 0.5, DIM)
        text(p, "action", (300, y0), 0.5, DIM)
        for i, j in enumerate(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")):
            yy = y0 + 20 * (i + 1)
            text(p, j, (14, yy), 0.48)
            text(p, f"{st['state'][i]:8.2f}", (150, yy), 0.48)
            text(p, f"{st['action'][i]:8.2f}", (300, yy), 0.48)
        # environment_state (constant for the episode)
        env = st["env"]
        x = 680
        text(p, "observation.environment_state (fixed for the episode)", (x, y0), 0.5, DIM)
        yaw = np.degrees(np.arctan2(env[2], env[3])) / 4
        rows = [("cube x, y (detected)", f"{env[0]:.1f}, {env[1]:.1f} mm"), ("cube yaw", f"{yaw:.1f} deg  (sin/cos of 4 yaw)"),
                ("grasp / place roll", f"{env[4]:.1f} / {env[5]:.1f} deg"), ("slot x, y", f"{env[6]:.1f}, {env[7]:.1f} mm")]
        for i, (k, v) in enumerate(rows):
            yy = y0 + 22 * (i + 1)
            text(p, k, (x, yy), 0.48)
            text(p, v, (x + 210, yy), 0.48)
        if st.get("match") is not None:
            text(p, st["match"], (x, PANEL_H - 14), 0.45, DIM)
        return p


# ------------------------------------------------------------------------------------ recording
def record_layout(dataset: Path, layout: dict, fps: int) -> tuple[list[np.ndarray], list]:
    """Replay one gen log layout, drawing every recorded tick. Returns (frames, segments)."""
    from state_act import pick
    from state_act.sim import RecEpisode, mj_sim, pick_camera
    from state_act.target import phase_progress
    from pickcube.config import load_config

    cfg = load_config()
    picks = [s for s in layout["segments"] if "pick" in s]
    ep_of_pick, k = {}, 0
    for s in picks:
        if s["ok"]:
            ep_of_pick[s["pick"]] = layout["episodes"][k]
            k += 1
    overlay = Overlay(dataset.name, layout)
    frames: list[np.ndarray] = []
    env_box = {}

    class DemoEpisode(RecEpisode):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.side = mujoco.Renderer(self.m, H, W)
            self.pick_i, self.cur, self.done_exec, self.pre = -1, ("rest", 0.0), False, True
            self.last_q = None

        def command(self, ctrl, q=None):
            self.last_q = q if q is not None else mj_sim.from_qpos(ctrl, self.kg, self.po)
            super().command(ctrl, q)
            if self.recording:
                self.draw()

        def execute(self, frames_, label=""):
            self.pick_i += 1
            self.done_exec, self.pre = False, False
            prog = phase_progress(frames_)
            idx = []
            for i, f in enumerate(frames_):
                self.cur = (f["_phase"], float(prog[i]))
                self.cmd({j: f[f"{j}.pos"] for j in pick.JOINTS})
                idx.append(i)
                ph = f.get("_phase")
                if self.gripper_wait and ph in ("open_max", "close", "release", "close_empty") and (
                        i + 1 == len(frames_) or frames_[i + 1].get("_phase") != ph):
                    idx += [i] * self.wait_gripper(f, ph)
            self.done_exec = True
            return idx

        def draw(self):
            # pre hold: execute() of this pick has not started yet (pick_i is still the previous one)
            k = self.pick_i + 1 if self.pre else self.pick_i
            n = picks[k]["pick"] if k < len(picks) else k
            st = self.state()
            a = mj_sim.render(self.m, self.d, self.side, "side")
            b = mj_sim.render(self.m, self.d, self.task_r, "task")
            label(a, "side view")
            label(b, "camera view (the image the cube detection uses)")
            info = {"episode": ep_of_pick.get(n), "pick": n, "t": len(self.states) / fps,
                    "phase": self.cur[0], "progress": self.cur[1],
                    "state": [st[j] for j in pick.JOINTS], "action": [self.last_q[j] for j in pick.JOINTS],
                    "env": env_box.get("env", np.zeros(8)), "match": None}
            frames.append(np.vstack([np.hstack([a, b]), overlay.panel(info)]))

        def camera_image(self):  # start of the next pick (the planner takes a new picture)
            self.done_exec, self.pre = False, True
            return super().camera_image()

        def close(self):
            self.side.close()
            super().close()

        def hold(self, seconds):
            if self.recording:  # pre hold (progress 0) or post hold (progress 1)
                self.cur = ("rest", 1.0 if self.done_exec else 0.0)
            super().hold(seconds)

    import mujoco

    orig_env, orig_ep = pick.target_env, pick.RecEpisode

    def capture_env(*a, **kw):
        env_box["env"] = orig_env(*a, **kw)
        return env_box["env"]

    pick.target_env, pick.RecEpisode = capture_env, DemoEpisode
    try:
        cam = pick_camera(cfg, np.random.default_rng(layout["seed"]))
        segs, info = pick.record_segments(cfg, [tuple(c) for c in layout["cubes"]], cam)
    finally:
        pick.target_env, pick.RecEpisode = orig_env, orig_ep
    return frames, segs


def write_mp4(frames: list[np.ndarray], path: Path, fps: int):
    """mp4v with OpenCV, then H.264 with ffmpeg if available (plays everywhere, much smaller)."""
    raw = path.with_suffix(".raw.mp4")
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "23", str(path)])
        if r.returncode == 0:
            raw.unlink()
            return
    os.replace(raw, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(ROOT / "data" / "sim_pick_v8"))
    ap.add_argument("--calibration", default=None, help="arm calibration json (default: <dataset>_calibration.json)")
    ap.add_argument("--episodes", type=int, nargs="*", help="dataset episodes (their whole layout is recorded)")
    ap.add_argument("--layouts", nargs="*", help="gen log layout ids")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "demo_video"))
    ap.add_argument("--no-title", action="store_true")
    args = ap.parse_args()

    dataset = Path(args.dataset).resolve()
    os.environ["SO101_CONFIG"] = str(dataset_settings(dataset, args.calibration))
    log = load_log(dataset)
    if args.episodes:
        want = set(args.episodes)
        layouts = [r for r in log if want & set(r["episodes"])]
    elif args.layouts:
        by_id = {r["id"]: r for r in log}
        layouts = [by_id[i] for i in args.layouts]
    else:
        layouts = default_layouts(log)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fps = 30
    n_eps = sum(len(r["episodes"]) for r in log)

    all_frames = [] if args.no_title else title_card([
        "How the training data is collected (simulation)",
        f"Dataset {dataset.name}: {n_eps:,} pick-and-place episodes from {len(log):,} random layouts, recorded in MuJoCo",
        "Expert = the IK motion planner (no teleoperation); the policy later learns to imitate it",
        "Every tick (30 Hz) saves: 6 joint states, 6 joint commands + progress, and the target (cube, slot)",
        "Failed picks are discarded; each layout below is replayed from its log and checked against the dataset",
    ], 6.0, fps)

    for r in layouts:
        print(f"layout {r['id']}: cubes {[[round(v) for v in c[:2]] for c in r['cubes']]}, episodes {r['episodes']} ...", flush=True)
        frames, segs = record_layout(dataset, r, fps)
        # replay vs dataset
        saved = [s for s in segs if s["ok"]]
        ref = dataset_states(dataset, r["episodes"])
        diffs = []
        for e, s in zip(r["episodes"], saved):
            if e not in ref:
                diffs.append(f"ep {e}: not in the dataset")
                continue
            n = min(len(ref[e]), len(s["state"]))
            off = np.abs(ref[e][:n] - s["state"][:n]).max(1) > 0.05
            same = int(np.argmax(off)) if off.any() else n
            diffs.append(f"ep {e}: identical to the dataset ({same}/{len(ref[e])} ticks)" if same == n == len(ref[e]) else
                         f"ep {e}: identical for the first {same}/{len(ref[e])} ticks (replay {len(s['state'])})")
        print("  " + "; ".join(diffs))
        lines = ["replay check (observation.state within 0.05 deg):", *diffs]
        for f in frames:  # write the check into the panel of every frame
            for i, ln in enumerate(lines):
                text(f, ln, (680, H + PANEL_H - 14 - 20 * (len(lines) - 1 - i)), 0.42, DIM)
        write_mp4(frames, out / f"demo_{r['id']}.mp4", fps)
        all_frames += frames
        print(f"  -> {out / ('demo_' + r['id'] + '.mp4')}  ({len(frames) / fps:.1f} s)")
    write_mp4(all_frames, out / "demo_all.mp4", fps)
    print(f"all -> {out / 'demo_all.mp4'}  ({len(all_frames) / fps:.1f} s)")


if __name__ == "__main__":
    main()
