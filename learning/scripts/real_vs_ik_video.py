"""Two separate videos of the same cube layout, in the style of demo_video.py:

  real_<run>.mp4  a recorded run of the real arm (run_real_policy.py: run.mp4 + segN_traj.json)
  ik_<run>.mp4    the IK planner doing the same picks in MuJoCo: cubes at the positions and yaws
                  detected in the real photos, same slots, seen from the real camera (calibrated from
                  the markers in the run's first photo)

The real video has no time stamps: every segment is placed in it by matching the arm's joint speed
(logged) with the motion in the picture; the match is printed.

    python scripts/real_vs_ik_video.py outputs/run_real_policy/final20/20261217_115824 --preview 0.5
    python scripts/real_vs_ik_video.py outputs/run_real_policy/final20/20261217_115824

    python scripts/real_vs_ik_video.py --episode 25      # a hand-teleoperated episode (LeRobot dataset)

--episode N: instead of a run folder, episode N of --dataset (default pick_place_P0_backup86, 86 episodes
recorded by hand): real_ep025.mp4 / ik_ep025.mp4. Cubes and red zone = detected in its first frame; the IK
planner picks nearest first and chooses its own slots, as now on the real arm (episodes where the operator
picked in another order are refused).

--preview PROGRESS: only one picture per video (preview_real.png / preview_ik.png): the real one at the
first tick of segment --preview-seg where the progress reaches PROGRESS (0 = the start), the IK one at the
tick of that segment whose joints are closest to the real arm's, so both show the same moment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from demo_video import ACC, DIM, H, INK, PANEL_H, PHASE_TEXT, W, label, text, write_mp4  # noqa: E402

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
FPS = 30


# ------------------------------------------------------------------------------------ drawing
def panel(st) -> np.ndarray:
    p = np.full((PANEL_H, 2 * W, 3), 250, np.uint8)
    cv2.line(p, (0, 0), (2 * W, 0), (200, 200, 200), 1)
    text(p, f"{st['head']}   |   pick {st['pick'] + 1} of {st['n']}   |   t = {st['t']:.1f} s", (14, 26), 0.55)
    text(p, f"phase: {st['phase']}", (14, 58), 0.6, ACC, 2)
    text(p, st["phase_text"], (14, 82), 0.5, DIM)
    x0, x1, y = 14, 2 * W - 14, 100
    cv2.rectangle(p, (x0, y), (x1, y + 14), (225, 225, 225), -1)
    cv2.rectangle(p, (x0, y), (x0 + int((x1 - x0) * float(np.clip(st["progress"], 0, 1))), y + 14), ACC, -1)
    text(p, st.get("bar_text") or f"{st['progress_name']} = {st['progress']:.3f}", (x0, y + 34), 0.5)
    y0 = 170
    for s, x in (("joint", 14), (st["names"][0], 150), (st["names"][1], 330)):
        text(p, s, (x, y0), 0.5, DIM)
    for i, j in enumerate(JOINTS):
        yy = y0 + 20 * (i + 1)
        text(p, j, (14, yy), 0.48)
        text(p, f"{st['state'][i]:8.2f}", (150, yy), 0.48)
        text(p, f"{st['action'][i]:8.2f}", (330, yy), 0.48)
    env, x = st["env"], 680
    text(p, st.get("target_title", "target of this pick (fixed for the pick)"), (x, y0), 0.5, DIM)
    yaw = np.degrees(np.arctan2(env[2], env[3])) / 4
    for i, (k, v) in enumerate([("cube x, y", f"{env[0]:.1f}, {env[1]:.1f} mm"), ("cube yaw", f"{yaw:.1f} deg"),
                                ("grasp / place roll", f"{env[4]:.1f} / {env[5]:.1f} deg"),
                                (st.get("slot_name", "slot x, y"), f"{env[6]:.1f}, {env[7]:.1f} mm")]):
        text(p, k, (x, y0 + 22 * (i + 1)), 0.48)
        text(p, v, (x + 210, y0 + 22 * (i + 1)), 0.48)
    for i, s in enumerate(st["notes"]):
        text(p, s, (x, PANEL_H - 14 - 18 * (len(st["notes"]) - 1 - i)), 0.42, DIM)
    return p


def compose(a, b, la, lb, st):
    a, b = a.copy(), b.copy()
    label(a, la)
    label(b, lb)
    return np.vstack([np.hstack([a, b]), panel(st)])


# ------------------------------------------------------------------------------------ real run
class Real:
    source = "real run"

    @property
    def name(self):
        return self.run.name

    def __init__(self, run: Path, cfg):
        from pickcube.kinematics import SO101
        from pickcube.vision import calibrate_view, detect_markers

        self.run, self.cfg, self.kin = run, cfg, SO101(cfg)
        self.log = json.loads((run / "log.json").read_text())
        self.segs = [s for s in self.log["segments"] if s.get("end")]
        self.traj = [json.loads((run / f"seg{k + 1}_traj.json").read_text())["ticks"] for k in range(len(self.segs))]
        self.photos = [cv2.imread(str(run / f"seg{k + 1}_photo.png")) for k in range(len(self.segs))]
        self.calib = calibrate_view(detect_markers(self.photos[0], cfg), cfg, "selfcal", (W, H))
        cap = cv2.VideoCapture(str(run / "run.mp4"))
        self.frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            self.frames.append(f)
        self.start = self._sync()

    def camera(self):
        from pickcube.sim_scene import Camera

        K, R, C = cv2.decomposeProjectionMatrix(self.calib.P)[:3]
        K = K / K[2, 2]
        C = (C[:3] / C[3]).ravel()
        return Camera(K, R, -R @ C, (W, H))

    def _sync(self):
        """First video frame of every segment: best correlation of picture motion and joint speed."""
        g = [cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (320, 240)), cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16)
             for f in self.frames]
        m = np.array([0.0] + [float((np.abs(b - a) > 12).mean()) for a, b in zip(g, g[1:])])
        smooth = lambda v: np.convolve(v, np.ones(5) / 5, "same")  # noqa: E731
        m, out, lo = smooth(np.sqrt(m)), [], 0
        for k, tr in enumerate(self.traj):
            q = np.array([t["q"][:5] for t in tr])
            tips = np.array([self.calib.world_to_px(self.kin.grasp_point(dict(zip(JOINTS, t["q"])))[None])[0] for t in tr])
            v = smooth(np.sqrt(np.r_[0.0, np.linalg.norm(np.diff(tips, axis=0), axis=1)]))
            # room for the segments still to come
            hi = len(m) - sum(len(t) for t in self.traj[k:])
            c = [float(np.corrcoef(m[o:o + len(v)], v)[0, 1]) for o in range(lo, max(lo + 1, hi + 1))]
            o = lo + int(np.argmax(c))
            print(f"  segment {k + 1}: {len(q)} ticks start at video frame {o} (motion correlation {max(c):.3f})")
            out.append(o)
            lo = o + len(q)
        return out

    def target_view(self, k):
        """The photo of this pick with the target the policy was given."""
        from pickcube.vision import marker_frame

        s, img = self.segs[k], self.photos[k].copy()
        px = lambda P: self.calib.world_to_px(np.asarray(P, float)).round().astype(np.int32)  # noqa: E731
        h = self.cfg["cube"]["size_mm"]

        def square(xy, yaw, z):
            a = np.deg2rad(yaw)
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * h / 2 @ R.T + np.asarray(xy)
            return px(np.c_[c, np.full(4, z)])

        up, right = marker_frame(self.cfg)
        L, Wd = self.cfg["place"]["size_mm"]
        z = np.array(s["red_zone"])
        quad = [z + a * up * L / 2 + b * right * Wd / 2 for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        cv2.polylines(img, [px(np.c_[quad, np.zeros(4)])], True, (255, 0, 255), 1, cv2.LINE_AA)
        cv2.polylines(img, [square(s["cube_xy"], s["cube_yaw"], h)], True, (0, 220, 0), 2, cv2.LINE_AA)
        text(img, f"cube {k + 1}", tuple(int(v) for v in square(s["cube_xy"], s["cube_yaw"], h).max(0) + [6, 0]), 0.5, (0, 150, 0), 2)
        if s["slot"] is None:
            return img
        c = px([[*s["slot"], 0.0]])[0]
        cv2.drawMarker(img, tuple(int(v) for v in c), (230, 120, 0), cv2.MARKER_CROSS, 16, 2)
        text(img, "slot", (int(c[0]) + 8, int(c[1]) - 8), 0.5, (230, 120, 0), 2)
        return img

    def picture(self, i, check=False):
        from state_act.target import PHASE_END_V7

        k = max([j for j, o in enumerate(self.start) if i >= o], default=0)
        n = i - self.start[k]
        tr = self.traj[k]
        inside = 0 <= n < len(tr)
        if not inside and n >= len(tr) and k + 1 < len(self.segs):  # photo + detection for the next pick
            k, tr, n = k + 1, self.traj[k + 1], 0
        done = not inside and k + 1 == len(self.segs) and n >= len(tr)
        t = tr[int(np.clip(n, 0, len(tr) - 1))]
        p = t["progress"]
        # at the photo pose the policy cannot tell start from end: count progress once the arm has left it
        q0 = np.array(tr[0]["q"][:5])
        left = inside and any(np.abs(np.array(u["q"][:5]) - q0).max() > 3 for u in tr[:n + 1])
        if not inside:
            ph, tx, p = ("done", "all cubes placed", 1.0) if done else ("photo", "taking the photo, detecting cubes and red zone", 0.0)
        elif not left:
            ph, tx, p = "rest", "at the photo pose, starting", 0.0
        else:
            ph = next((a for a, e in PHASE_END_V7.items() if p <= e), "rest")
            tx = PHASE_TEXT.get(ph, "") if ph != "rest" else "returning to the photo pose"
            tx = "moving back towards the photo pose" if ph == "return" else tx
        live = self.frames[i].copy()
        if check:
            pts = self.kin.fk_points(dict(zip(JOINTS, t["q"])))
            cv2.polylines(live, [self.calib.world_to_px(pts["chain"]).astype(np.int32)], False, (255, 0, 255), 2)
        model = Path(self.log["args"]["model"])
        st = {"head": f"REAL ROBOT  run {self.run.name}", "pick": k, "n": len(self.segs), "t": i / FPS, "phase": ph, "phase_text": tx,
              "progress": p, "progress_name": "progress (policy output, counted once the arm has left the photo pose)", "state": t["q"], "action": t["cmd"],
              "names": ("measured joints", "command sent"), "env": self.segs[k]["env"],
              "notes": [f"driven by the ACT policy {model.parents[2].name}, step {int(model.parent.name)}"
                        + (" (+ hold-grip guard)" if self.log["args"].get("hold_grip") else ""),
                        "phase = estimated from the policy's progress"]}
        return compose(live, self.target_view(k), "real camera (video)", f"photo used for pick {k + 1}: detected cube, red zone, slot", st)


# ------------------------------------------------------------------------------------ teleoperated episode
class Teleop(Real):
    """One episode of the hand-teleoperated dataset (frames, states and actions share the same clock)."""

    source = "teleoperated episode"
    TEXT = {"rest": "at the photo pose", "reach": "operator moves to the cube", "grasp": "closing the jaw (grasp)",
            "carry": "lifting and carrying the cube to the red zone", "release": "opening the jaw (release)",
            "return": "returning to the photo pose"}

    def __init__(self, dataset: Path, episode: int, cfg):
        import pandas as pd

        from pickcube.kinematics import SO101
        from pickcube.pipeline import perceive, zone_cubes_xy
        from scripts.run_real import perceive_test, refine_cubes

        self.ep, self.dataset, self.cfg, self.kin = episode, dataset, cfg, SO101(cfg)
        meta = pd.concat([pd.read_parquet(f) for f in sorted((dataset / "meta" / "episodes").rglob("*.parquet"))])
        r, key = meta.set_index("episode_index").loc[episode], "videos/observation.images.front/"
        df = pd.concat([d[d.episode_index == episode] for d in
                        (pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "action"])
                         for f in sorted((dataset / "data").rglob("*.parquet")))]).sort_values("frame_index")
        self.q, self.a = np.stack(df["observation.state"].values), np.stack(df["action"].values)
        cap = cv2.VideoCapture(str(dataset / key / f"chunk-{int(r[key + 'chunk_index']):03d}" / f"file-{int(r[key + 'file_index']):03d}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(float(r[key + "from_timestamp"]) * FPS))
        self.frames = [cap.read()[1] for _ in range(len(self.q))]

        state = lambda i: dict(zip(JOINTS, map(float, self.q[i])))  # noqa: E731
        # as on the real arm: red zone rebuilt from its far edge (the plain colour detection is up to ~15 mm off here)
        per, zone, how = perceive_test(self.frames[0], cfg, self.kin, state(0), "selfcal",
                                       Path(tempfile.mkdtemp(prefix="real_vs_ik_")) / "zone.json", None, (105.0, 55.0))
        if per.error:
            sys.exit(per.error)
        refine_cubes(per, cfg, "edges", img=self.frames[0])
        print("  red zone", how)
        if "NOT found" in how:
            sys.exit("red zone not found: choose another episode")
        self.calib, self.zone = per.calib, np.asarray(zone, float)

        # picks: the jaw reads "holding a cube" (~14) for more than 1.5 s
        g, holds, i = self.q[:, 5], [], 0
        held = (g > 11) & (g < 18)
        while i < len(g):
            j = i
            while j < len(g) and held[j]:
                j += 1
            if j - i > 45:
                holds.append((i, j))
            i = max(j, i + 1)
        if len(holds) != len(per.cubes):
            sys.exit(f"{len(holds)} grasps for {len(per.cubes)} detected cubes: choose another episode")
        left, placed, self.segs = list(per.cubes), [], []
        for k, (h0, h1) in enumerate(holds):
            tip = self.kin.grasp_point(state(h0))
            c = min(left, key=lambda c: np.hypot(*(c.xyz[:2] - tip[:2])))
            if c is not min(left, key=lambda c: np.hypot(*c.xyz[:2])):
                sys.exit("the operator did not pick the nearest cube first: choose another episode")
            left = [d for d in left if d is not c]
            # where the cube ended up: seen in the last frame before the arm goes for the next one (jaw closed) / the end
            i = len(g) - 1 if k + 1 == len(holds) else min(range(h1, holds[k + 1][0]), key=lambda i: np.hypot(
                *(self.kin.grasp_point(state(i))[:2] - self.kin.grasp_point(state(0))[:2])))
            pi = perceive(self.frames[i], cfg, self.kin, state(i), "selfcal")
            seen = zone_cubes_xy(self.frames[i], pi, cfg, self.zone, margin_mm=20.0) if not pi.error else []
            new = [z for z in seen if all(np.hypot(*(z - o)) > 20 for o in placed)]
            if len(new) != 1:
                sys.exit(f"pick {k + 1}: placed cube not found at frame {i} ({seen})")
            placed.append(new[0])
            a4 = np.deg2rad(4 * c.yaw_deg)
            self.segs.append({"cube_xy": [float(v) for v in c.xyz[:2]], "cube_yaw": float(c.yaw_deg), "hold": (h0, h1),
                              "env": [*c.xyz[:2], np.sin(a4), np.cos(a4), self.q[h0, 4], self.q[h1, 4], *new[0]]})
            print(f"  pick {k + 1}: cube ({c.xyz[0]:.1f}, {c.xyz[1]:.1f}) yaw {c.yaw_deg:.1f}, held {h0 / FPS:.1f}-{h1 / FPS:.1f} s, "
                  f"jaw at the grasp ({tip[0]:.0f}, {tip[1]:.0f}, {tip[2]:.0f}), placed at ({new[0][0]:.1f}, {new[0][1]:.1f})")
        self.ref = self._reference()

    @property
    def name(self):
        return f"ep{self.ep:03d}"

    def _reference(self):
        """First frame with every detected cube, in the order they were picked, and the red zone."""
        self.photos = [self.frames[0]] * len(self.segs)
        for s in self.segs:
            s["red_zone"], s["slot"] = self.zone, None
        return [self.target_view(k) for k in range(len(self.segs))]

    def phase(self, i):
        n, g = len(self.segs), self.q[:, 5]
        for k, s in enumerate(self.segs):
            h0, h1 = s["hold"]
            end = h1 + 20  # the jaw is open by then
            if i < h0:
                if k == 0 and np.abs(self.q[:i + 1, :5] - self.q[0, :5]).max() < 3:
                    return k, "rest"
                return k, "grasp" if g[i] < g[max(0, h0 - 25):h0].max() - 3 and i > h0 - 25 and g[i] <= g[i - 1] else "reach"
            if i < h1:
                return k, "carry"
            if i < end:
                return k, "release"
        return n - 1, "rest" if np.abs(self.q[i:, :5] - self.q[-1, :5]).max() < 3 else "return"

    def picture(self, i, check=False):
        k, ph = self.phase(i)
        live, n = self.frames[i].copy(), len(self.frames)
        if check:
            pts = self.kin.fk_points(dict(zip(JOINTS, map(float, self.q[i]))))
            cv2.polylines(live, [self.calib.world_to_px(pts["chain"]).astype(np.int32)], False, (255, 0, 255), 2)
        st = {"head": f"REAL ROBOT  hand-teleoperated, episode {self.ep}", "pick": k, "n": len(self.segs), "t": i / FPS, "phase": ph,
              "phase_text": self.TEXT[ph], "progress": i / (n - 1),
              "bar_text": f"time in the episode: {i / FPS:.1f} / {(n - 1) / FPS:.1f} s",
              "state": self.q[i], "action": self.a[i], "names": ("measured joints", "leader-arm command"), "env": self.segs[k]["env"],
              "target_title": "this pick (measured from the recording)", "slot_name": "cube placed at x, y",
              "notes": [f"dataset {self.dataset.name}: a person moves the leader arm, no policy, no IK",
                        "phase = estimated from the recorded joints"]}
        return compose(live, self.ref[k], "real camera (video)", f"first frame: detected cube for pick {k + 1}, red zone", st)


# ------------------------------------------------------------------------------------ IK in MuJoCo
def simulate(real: Real, cfg, want=None, states=None):
    """All pictures of the IK run (or only the one of tick `want`). states: a list = only collect
    (segment, joints) of every tick, no pictures."""
    import mujoco

    from state_act.pick import POST_HOLD_S, PRE_HOLD_S, phase_progress, plan_pick_place, target_env
    from state_act.sim import RecEpisode, mj_sim
    from pickcube.planner import choose_slot_by_count, place_target

    segs, frames = real.segs, []
    cubes = [(*s["cube_xy"], s["cube_yaw"]) for s in segs]
    ep = RecEpisode(cfg, cubes, real.camera())
    side = mujoco.Renderer(ep.m, H, W)
    cur = {"k": 0, "phase": "rest", "p": 0.0, "q": None, "env": None}
    ticks = [0]
    own_slots = segs[0]["slot"] is None  # teleoperated episode: the planner chooses, as on the real arm

    class Found(Exception):
        pass

    orig = ep.command

    def command(ctrl, q=None):
        st0 = ep.state()  # before the tick, as in the dataset
        q = q if q is not None else mj_sim.from_qpos(ctrl, ep.kg, ep.po)
        hit = want is not None and ticks[0] == want
        if states is not None:
            states.append((cur["k"], [st0[j] for j in JOINTS]))
        elif want is None or hit:
            a = mj_sim.render(ep.m, ep.d, ep.task_r, "task")
            b = mj_sim.render(ep.m, ep.d, side, "side")
            st = {"head": "SIMULATION (MuJoCo)  IK planner", "pick": cur["k"], "n": len(segs), "t": ticks[0] / FPS, "phase": cur["phase"],
                  "phase_text": PHASE_TEXT.get(cur["phase"], "") if cur["p"] < 0.89 else "returning to the photo pose",
                  "progress": cur["p"], "progress_name": "progress along the plan", "state": [st0[j] for j in JOINTS],
                  "action": [q[j] for j in JOINTS], "names": ("simulated joints", "IK command"), "env": cur["env"],
                  "notes": [f"cubes{'' if own_slots else ' and slots'} = the ones detected in the {real.source} {real.name}",
                            "motion = IK planner (current config, v8), no learned policy"]}
            if cur["phase"] == "return":
                st["phase_text"] = "moving back towards the photo pose"
            frames.append(compose(a, b, "same viewpoint as the real camera", "side view", st))
        ticks[0] += 1
        orig(ctrl, q)
        if hit:
            raise Found

    try:
        for k, s in enumerate(segs):
            s = dict(s)
            if own_slots:
                inside = [p[:2] for p, _, _ in ep.cube_poses() if mj_sim.in_red_zone(cfg, p[:2], -15)]
                slot, free = choose_slot_by_count(cfg, real.zone, inside)
                if not free:
                    sys.exit("no free slot")
                s["slot"] = [float(v) for v in place_target(cfg, slot)]
            c = SimpleNamespace(xyz=np.array([*s["cube_xy"], cfg["cube"]["size_mm"] / 2]), yaw_deg=s["cube_yaw"])
            plan, info = plan_pick_place(ep.kin, c.xyz, c.yaw_deg, np.array(s["slot"]), cfg)
            if plan is None:
                sys.exit(f"IK plan failed for cube {k + 1}: {info}")
            prog = phase_progress(plan)
            env = target_env({**cfg, "correction": {}}, c, np.array(s["slot"]), plan)
            cur.update(k=k, phase="rest", p=0.0, env=env)
            if k == 0:
                ep.command = command
            ep.hold(PRE_HOLD_S)
            for i, f in enumerate(plan):
                cur.update(phase=f["_phase"], p=float(prog[i]))
                ep.cmd({j: f[f"{j}.pos"] for j in JOINTS})
                ph = f["_phase"]
                if ph in ("open_max", "close", "release", "close_empty") and (i + 1 == len(plan) or plan[i + 1]["_phase"] != ph):
                    ep.wait_gripper(f, ph)
            ep.hold(POST_HOLD_S)
            print(f"  IK pick {k + 1}: planned {info['duration_s']} s, ticks so far {ticks[0]}, slot {np.round(s['slot'], 1).tolist()}, "
                  f"env diff to the real one {np.round(np.abs(np.array(s['env']) - env), 2).tolist()}")
        for p, yaw, _ in ep.cube_poses():
            print(f"  final cube ({p[0]:.1f}, {p[1]:.1f}) yaw {yaw:.1f}, inside the red outline: "
                  f"{bool(mj_sim.cube_in_red_zone(cfg, p[:2], yaw))}")
    except Found:
        pass
    finally:
        side.close()
        ep.close()
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="run_real_policy.py output folder (or use --episode)")
    ap.add_argument("--episode", type=int, default=None, help="teleoperated episode of --dataset")
    ap.add_argument("--dataset", default=str(Path.home() / ".cache/huggingface/lerobot/group1/pick_place_P0_backup86"))
    ap.add_argument("--preview", type=float, default=None, metavar="PROGRESS")
    ap.add_argument("--preview-seg", type=int, default=1)
    ap.add_argument("--check-sync", action="store_true", help="draw the logged arm pose (FK) on the real video")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "real_vs_ik"))
    args = ap.parse_args()
    if (args.run is None) == (args.episode is None):
        ap.error("give a run folder or --episode")
    # the arm's calibration used in the real runs and for v7/v8 data, not this computer's older ~/.cache one
    snap = json.loads((ROOT.parent / "config" / "project.json").read_text())
    snap["robot"]["calibration_file"] = str(ROOT / "data" / "sim_pick_v7_calibration.json")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="real_vs_ik_")) / "settings.json"
    tmp.write_text(json.dumps(snap, ensure_ascii=False))
    os.environ["SO101_CONFIG"] = str(tmp.resolve())

    from state_act import sim  # noqa: F401  (puts pickcube on the path)
    from pickcube.config import load_config

    cfg = load_config()
    if args.episode is not None:
        from state_act.sim import _to_marker

        real = Teleop(Path(args.dataset).expanduser(), args.episode, cfg)
        cfg["place"]["center_marker_mm"] = _to_marker(cfg, real.zone).tolist()  # the red zone stood here then
    else:
        real = Real(Path(args.run), cfg)
    print(f"  camera: f {real.calib.info['focal_px']:.0f} px, reprojection {real.calib.reproj_px:.2f} px")
    if args.preview is not None and args.episode is not None:
        i = int(round(args.preview * (len(real.frames) - 1)))
        cv2.imwrite(str(out / "preview_real.png"), real.picture(i, args.check_sync))
        return
    if args.preview is not None:
        k = args.preview_seg - 1
        n = 0 if args.preview <= 0 else next(i for i, t in enumerate(real.traj[k])
                                             if i > 15 and args.preview <= t["progress"] < 0.95)
        states = []
        simulate(real, cfg, states=states)
        q = np.array(real.traj[k][n]["q"])
        d = [float(np.linalg.norm(np.array(s) - q)) if j == k else 1e9 for j, s in states]
        # the start and the end of a pick are the same pose: at the start take the pick's first tick
        tick = next(i for i, (j, _) in enumerate(states) if j == k) if n == 0 else int(np.argmin(d))
        print(f"  same moment: real tick {n} (video {(real.start[k] + n) / FPS:.1f} s), IK tick {tick} ({tick / FPS:.1f} s); "
              f"joint difference {np.round(np.array(states[tick][1]) - q, 1).tolist()}")
        cv2.imwrite(str(out / "preview_real.png"), real.picture(real.start[k] + n, args.check_sync))
        cv2.imwrite(str(out / "preview_ik.png"), simulate(real, cfg, want=tick)[0])
        print("->", out / "preview_real.png", out / "preview_ik.png")
        return
    write_mp4([real.picture(i, args.check_sync) for i in range(len(real.frames))], out / f"real_{real.name}.mp4", FPS)
    write_mp4(simulate(real, cfg), out / f"ik_{real.name}.mp4", FPS)
    print("->", out)


if __name__ == "__main__":
    main()
