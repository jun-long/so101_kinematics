"""Run a v3 (one pick per segment) policy in MuJoCo, with the outer program of a real deployment.

Each trial: random camera + 1-2 cubes uniformly random in the task region (same layouts as
eval_sim_policy.py for the same --seed). Then, until every cube is in the red zone:
  1. take a picture -> perception (ArUco selfcal + cube detection), no image goes to the policy
  2. pick the nearest cube outside the red zone and the free slot nearest the robot; the IK planner
     gives the wrist rolls -> observation.environment_state (state_act/pick.py)
  3. the policy drives the arm (observation.state + environment_state -> 6 joints + progress)
  4. the segment ends when the highest progress so far >= 0.9 and the arm has been back at the photo
     pose for 0.5 s (or after --segment-seconds: timeout)

    python scripts/eval_pick_policy.py outputs/train/act_pick/checkpoints/last/pretrained_model --trials 20
    python scripts/eval_pick_policy.py <model> --trials 3 --video     # mp4 per trial -> outputs/eval_pick/
    python scripts/eval_pick_policy.py <model> --trials 10 --view     # live MuJoCo window, real time
    python scripts/eval_pick_policy.py <model> --start 7 --trials 8 --view   # only trial 7 (same layout as in the 40)
    python scripts/eval_pick_policy.py <model> --layouts data/hard_layouts_v3.json --trials 0   # fixed layouts
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if "--view" in sys.argv:  # the live viewer needs GLFW (a display), set before mujoco is imported
    import os

    os.environ["MUJOCO_GL"] = "glfw"

from state_act.common import JOINTS  # noqa: E402
from state_act.pick import DONE_PROGRESS, GripHold, PlaceRollLock, plan_target, target_env, nearest_true, cube_ok  # noqa: E402
from state_act.sim import RecEpisode, perceive, pick_camera, sample_region  # noqa: E402

ARM = JOINTS[:5]
REST_TOL_DEG = 3.0
REST_HOLD_S = 0.5


def load_policy(model, device=None, n_action_steps=None):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    pcfg = PreTrainedConfig.from_pretrained(model)
    pcfg.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if n_action_steps:
        pcfg.n_action_steps = n_action_steps
    policy = get_policy_class(pcfg.type).from_pretrained(model, config=pcfg).to(pcfg.device).eval()
    pre, post = make_pre_post_processors(pcfg, pretrained_path=model,
                                         preprocessor_overrides={"device_processor": {"device": pcfg.device}})
    return policy, pre, post


def run_segment(ep, policy, pre, post, env, rest, fps, max_s, trace=None, hold=None, lock=None, cube_k=None):
    """Drive the arm with the policy until done (progress + back at rest) or timeout. trace (list):
    gets (present joints, gripper command, height of cube cube_k in mm or None) of every tick. hold: a state_act.pick.GripHold (jaw kept
    closed from the grasp to the way to the slot), as run_real_policy.py --hold-grip."""
    import torch

    policy.reset()
    maxp, still, left, maxp_left = 0.0, 0, False, 0.0
    for k in range(int(max_s * fps)):
        s = np.array([ep.state()[j] for j in JOINTS], np.float32)
        obs = {"observation.state": torch.from_numpy(s)[None], "observation.environment_state": torch.from_numpy(env)[None]}
        with torch.inference_mode():
            a = post(policy.select_action(pre(obs))).squeeze(0).cpu().numpy()
        left = left or max(abs(s[i] - rest[i]) for i in range(len(ARM))) >= REST_TOL_DEG
        if left:
            maxp_left = max(maxp_left, float(a[6]))
        if hold is not None:
            a[5] = hold(maxp_left, float(s[5]), float(a[5]), k)
        if lock is not None:
            a[4] = lock(maxp_left, float(a[4]), k)
        ep.cmd(dict(zip(JOINTS, map(float, a[:6]))))
        if trace is not None:
            trace.append((s, float(a[5]), None if cube_k is None else float(ep.cube_poses()[cube_k][0][2])))
        maxp = max(maxp, float(a[6]))
        at_rest = max(abs(s[i] - rest[i]) for i in range(len(ARM))) < REST_TOL_DEG
        still = still + 1 if (maxp >= DONE_PROGRESS and at_rest) else 0
        if still >= REST_HOLD_S * fps:
            return "done", k + 1, maxp
    return "timeout", int(max_s * fps), maxp


def grasp_error(ep, trace, cube_xy):
    """Where the policy really grasped: the tick the gripper command has dropped to half of its
    maximum so far (the jaw starts closing on the cube), present joints -> forward kinematics grasp
    point, minus the true cube position before the segment. Returns {dx, dy, radial, tangential, mm}
    (tangential > 0 = counter-clockwise from above) or None (the gripper never opened and closed)."""
    g = np.array([t[1] for t in trace])
    if len(g) < 3 or g.max() < 30:
        return None
    imax = int(np.argmax(g >= 0.9 * g.max()))
    drop = np.nonzero(g[imax:] < 0.5 * g[imax:].max())[0]
    if not len(drop):
        return None
    q = trace[imax + int(drop[0])][0]
    p = ep.kin.grasp_point(dict(zip(JOINTS, map(float, q))))
    d = p[:2] - np.asarray(cube_xy[:2], float)
    r = np.asarray(cube_xy[:2], float) / max(np.hypot(*cube_xy[:2]), 1e-6)
    return {"dx": round(float(d[0]), 1), "dy": round(float(d[1]), 1), "radial": round(float(d @ r), 1),
            "tangential": round(float(d @ np.array([-r[1], r[0]])), 1), "mm": round(float(np.hypot(*d)), 1)}


def reopen_after_grasp(ep, trace, slot_xy, open_cmd=30.0, closed_jaw=30.0, near_slot_mm=30.0, drop_mm=20.0) -> dict | None:
    """v8 check (PROJECT.md 5.1): did the policy command the jaw open again while carrying the cube?
    grasp = after the jaw command has been at its maximum, the first tick the command is below
    open_cmd and the jaw reading below closed_jaw (closed on the cube); until = the first tick after
    that the held cube (FK of the present joints) is within near_slot_mm of the slot, horizontally (or
    the end of the segment). Reopened = a gripper command above open_cmd in between; max_cmd = the
    largest gripper command in between. Dropped = at some tick in between the cube (trace height) is
    drop_mm or more further below the held point (FK of the present joints, holding()) than at the
    grasp, after the cube had been lifted drop_mm above where it was grasped: it fell out of the jaw on
    the way. not_lifted = the cube never got drop_mm above where it was grasped. (Not the cube height alone: the planned move
    from the lift top down to above the slot lowers a held cube by 30 mm.) None = no grasp."""
    g = np.array([t[1] for t in trace])
    if len(g) < 3 or g.max() < 50:
        return None
    jaw = np.array([t[0][5] for t in trace])
    i = int(np.argmax(g >= 0.9 * g.max()))
    k = np.nonzero((g[i:] < open_cmd) & (jaw[i:] < closed_jaw))[0]
    if not len(k):
        return None
    t0 = i + int(k[0])
    held = ep.kin.holding()
    t1 = len(g)
    for t in range(t0, len(g)):
        p = held.grasp_point(dict(zip(JOINTS, map(float, trace[t][0]))))
        if np.hypot(*(p[:2] - np.asarray(slot_xy, float))) < near_slot_mm:
            t1 = t
            break
    w = g[t0:t1]
    bad = np.nonzero(w > open_cmd)[0]
    drop = {}
    if len(trace[0]) > 2 and trace[0][2] is not None and t1 > t0:
        z = np.array([t[2] for t in trace[t0:t1]])
        zh = np.array([held.grasp_point(dict(zip(JOINTS, map(float, t[0]))))[2] for t in trace[t0:t1]])
        lag = (zh - z) - (zh[0] - z[0])  # how much further below the jaw the cube is than at the grasp
        up = np.maximum.accumulate(z - z[0]) >= drop_mm  # has been lifted by then
        i_d = np.nonzero((lag >= drop_mm) & up)[0]
        drop = {"dropped": bool(len(i_d)), "not_lifted": bool(not up.any()), "drop_tick": int(t0 + i_d[0]) if len(i_d) else None,
                "max_lift_mm": round(float(z.max() - z[0]), 1), "max_lag_mm": round(float(lag.max()), 1)}
    return {**drop,"grasp_tick": t0, "slot_tick": t1 if t1 < len(g) else None, "reopened": bool(len(bad)),
            "first_open_tick": int(t0 + bad[0]) if len(bad) else None, "open_ticks": int(len(bad)),
            "max_cmd": round(float(w.max()), 1) if len(w) else None, "jaw_at_grasp": round(float(jaw[t0]), 1)}


def reopen_stats(results, split_mm=210.0) -> dict:
    out = {}
    for name, sel in (("near", lambda r: r < split_mm), ("far", lambda r: r >= split_mm)):
        S = [s for t in results for s in t["segments"] if "reopen" in s and sel(float(np.hypot(*s["cube_true_xy"])))]
        G = [s for s in S if s["reopen"] is not None]
        mc = np.array([s["reopen"]["max_cmd"] for s in G if s["reopen"].get("max_cmd") is not None])
        D = [s for s in G if "dropped" in s["reopen"]]
        out[name] = {"segments": len(S), "grasped": len(G), "reopened": sum(s["reopen"]["reopened"] for s in G),
                     "max_cmd_p50_p95_max": [round(float(v), 1) for v in (np.percentile(mc, 50), np.percentile(mc, 95), mc.max())] if len(mc) else None,
                     "dropped": sum(s["reopen"]["dropped"] for s in D), "not_lifted": sum(s["reopen"].get("not_lifted", False) for s in D),
                     "drop_checked": len(D)}
    return out


def error_stats(results, key) -> dict:
    v = [s[key]["mm"] for r in results for s in r["segments"] if s.get(key)]
    if not v:
        return {}
    v = np.array(v)
    return {"n": int(len(v)), "mean_mm": round(float(v.mean()), 2), "p90_mm": round(float(np.percentile(v, 90)), 2),
            "max_mm": round(float(v.max()), 2)}


def evaluate(model, trials=20, cubes_n=0, seed=1000, segment_seconds=20.0, max_segments=4, video=False, out=None,
             device=None, quiet=False, n_action_steps=None, view=False, start=0, layouts=None, hold_grip=False, lock_place_roll=False) -> dict:
    """layouts: optional list of {"cubes": [[x, y, yaw], ...], "seed": camera seed, "id": ...} (e.g.
    make_hard_set.py) used instead of the random layouts of `seed`; trials = how many of them."""
    import torch
    from pickcube.config import load_config

    import os

    from state_act.common import dataset_settings

    policy, pre, post = load_policy(model, device, n_action_steps)
    # the simulation uses the settings the model's dataset was made with (<dataset>_project.json),
    # unless $SO101_CONFIG says otherwise
    snap = None if os.environ.get("SO101_CONFIG") else dataset_settings(model)
    cfg = load_config(snap)
    if not quiet:
        print(f"settings: {snap or os.environ.get('SO101_CONFIG') or 'config/project.json'}")
    fps = cfg["motion"]["fps"]
    out = Path(out or ROOT / "outputs" / "eval_pick")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    results = []
    if layouts is not None:
        trials = min(trials, len(layouts)) if trials else len(layouts)
    for t in range(trials):
        if layouts is not None:  # a given layout: its cubes, and the camera of its generation job seed
            n = len(layouts[t]["cubes"])
            cubes = [tuple(map(float, c)) for c in layouts[t]["cubes"]]
            cam = pick_camera(cfg, np.random.default_rng(layouts[t]["seed"]))
        else:
            n = cubes_n or int(rng.integers(1, 3))  # same draws as eval_sim_policy.py -> same layouts per seed
            cubes = [(x, y, float(rng.uniform(-45, 45))) for x, y in sample_region(cfg, rng, n, min_gap=60.0)]
            cam = pick_camera(cfg, rng)
        if t < start:  # the layouts are drawn in order: skip to trial `start`, same layouts as without it
            continue
        if view:
            import mujoco.viewer  # noqa: F401
        ep = RecEpisode(cfg, cubes, cam, viewer=view)
        if view and not quiet:
            print(f"trial {t}: {len(cubes)} cube(s) at " + ", ".join(f"({c[0]:.0f}, {c[1]:.0f}, yaw {c[2]:.0f})" for c in cubes), flush=True)
        if video:
            import cv2
            import mujoco

            ep.side_r = mujoco.Renderer(ep.m, 480, 640)
            ep.vid = cv2.VideoWriter(str(out / f"trial_{t:03d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 480))
        t0 = time.time()
        ep.hold(0.5)
        rest = np.array([ep.state()[j] for j in JOINTS], np.float32)
        zone_xy, unreachable, segs, end = None, [], [], "max segments"
        for _ in range(max_segments):
            img = ep.camera_image()
            per = perceive(img, cfg, ep.kin, ep.state(), "selfcal")
            if per.error:
                end = f"perception: {per.error}"
                break
            zone_xy = per.place_xy if zone_xy is None else zone_xy
            c, slot, frames, why = plan_target(ep, cfg, per, zone_xy, img, unreachable)
            if c is None:
                end = why
                break
            if frames is None:  # the IK planner cannot reach it: no wrist rolls to give the policy
                unreachable.append(c.xyz[:2])
                segs.append({"plan_error": why})
                continue
            env = target_env(cfg, c, slot, frames)
            k, err = nearest_true(ep, c.xyz)
            cube0 = ep.cube_poses()[k][0][:2].copy()
            trace = []
            hold = GripHold(cfg["robot"]["gripper_closed"]) if hold_grip else None
            lock = PlaceRollLock(env[5]) if lock_place_roll else None
            how, nf, maxp = run_segment(ep, policy, pre, post, env, rest, fps, segment_seconds, trace, hold, lock, cube_k=k)
            yaw_end = ep.cube_poses()[k][1]
            # place error: where the cube ended vs the slot the policy was given (env slot x/y)
            p_end = ep.cube_poses()[k][0][:2]
            dp = p_end - np.asarray(env[6:8], float)
            segs.append({"target": [round(float(v), 1) for v in (*c.xyz[:2], c.yaw_deg)], "detect_err_mm": round(err, 1),
                         "end": how, "seconds": round(nf / fps, 1), "max_progress": round(maxp, 2), **(hold.info() if hold else {}), **(lock.info() if lock else {}),
                         "place_yaw_err": round(float((yaw_end - zone_yaw_deg(cfg) + 45) % 90 - 45), 1),
                         "placed": cube_ok(ep, cfg, k), "cube_true_xy": [round(float(v), 1) for v in cube0],
                         "grasp_err": grasp_error(ep, trace, cube0),
                         "reopen": reopen_after_grasp(ep, trace, env[6:8]),
                         "place_err": {"dx": round(float(dp[0]), 1), "dy": round(float(dp[1]), 1),
                                       "mm": round(float(np.hypot(*dp)), 1)}})
            if view and not quiet:
                sg = segs[-1]
                print(f"   segment {len(segs)}: target {sg['target']} (detect err {sg['detect_err_mm']} mm) -> {how} "
                      f"after {sg['seconds']} s, max progress {sg['max_progress']}, placed {sg['placed']}", flush=True)
        ep.hold(0.5)
        # (xy, whole cube inside the red outline, lying flat, center inside)
        final = [(p[:2].round(1).tolist(), bool(_in_zone(cfg, p, yaw)), bool(p[2] < cfg["cube"]["size_mm"] / 2 + 5),
                  bool(_in_zone(cfg, p)))
                 for p, yaw, _ in ep.cube_poses()]
        ok = all(z and tb for _, z, tb, _ in final)
        r = {"trial": t, "layout_id": layouts[t].get("id") if layouts is not None else None, "success": ok, "cubes_true": [list(map(float, c)) for c in cubes], "final": final,
             "segments": segs, "end": end, "n_segments": len([s for s in segs if "end" in s]),
             "timeouts": len([s for s in segs if s.get("end") == "timeout"]), "wall_s": round(time.time() - t0, 1)}
        results.append(r)
        ep.close()
        if not quiet:
            print(f"trial {t:3d}: {'OK  ' if ok else 'FAIL'} cubes={n} segments={r['n_segments']} timeouts={r['timeouts']} "
                  f"end='{end}' final={[(f[0], f[1]) for f in final]}", flush=True)
    n_ok = sum(r["success"] for r in results)
    n_c = sum(len(r["final"]) for r in results)
    c_ok = sum(z and tb for r in results for _, z, tb, _ in r["final"])
    c_center = sum(zc and tb for r in results for _, _, tb, zc in r["final"])
    n_seg = sum(r["n_segments"] for r in results)
    summary = {"model": str(model), "trials": len(results), "success": n_ok, "cubes": n_c, "cubes_placed": c_ok, "cubes_center_in_zone": c_center,
               "segments": n_seg, "extra_segments": n_seg - c_ok, "timeouts": sum(r["timeouts"] for r in results),
               "grasp_err": error_stats(results, "grasp_err"), "place_err": error_stats(results, "place_err"),
               "reopen": reopen_stats(results), "results": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    if not quiet:
        print(f"\nsuccessful trials {n_ok}/{len(results)}   cubes placed {c_ok}/{n_c} (whole cube in the red zone; "
              f"center only: {c_center}/{n_c})   segments {n_seg} "
              f"(timeouts {summary['timeouts']})   -> {out / 'summary.json'}")
        ro = summary["reopen"]
        print("jaw commanded open (> 30) after the grasp, before above the slot: "
              + ", ".join(f"{k} ({'<' if k == 'near' else '>='}210 mm) {v['reopened']}/{v['grasped']} segments" for k, v in ro.items()))
        print("  max jaw command in that time p50/p95/max: " + ", ".join(f"{k} {v['max_cmd_p50_p95_max']}" for k, v in ro.items())
              + " | cube dropped on the way (lifted >= 20 mm, then >= 20 mm further below the jaw than at the grasp): "
              + ", ".join(f"{k} {v['dropped']}/{v['drop_checked']}" for k, v in ro.items())
              + " | never lifted 20 mm: " + ", ".join(f"{k} {v['not_lifted']}" for k, v in ro.items()))
        for k, name in (("grasp_err", "grasp point - cube"), ("place_err", "cube end - slot")):
            e = summary[k]
            if e:
                print(f"{name}: mean {e['mean_mm']} mm, p90 {e['p90_mm']} mm, max {e['max_mm']} mm ({e['n']} segments)")
    del policy
    torch.cuda.empty_cache()
    return summary


def zone_yaw_deg(cfg) -> float:
    """Direction of the red outline in the base frame (deg): a cube square to it has yaw = this (mod 90)."""
    from pickcube.vision import marker_frame

    up, _ = marker_frame(cfg)
    return float(np.rad2deg(np.arctan2(up[1], up[0])))


def _in_zone(cfg, p, yaw=None):
    """yaw given: the whole cube inside the red outline; else only its center."""
    from state_act.sim import mj_sim

    return mj_sim.in_red_zone(cfg, p[:2]) if yaw is None else mj_sim.cube_in_red_zone(cfg, p[:2], yaw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="pretrained_model folder of a lerobot-train checkpoint")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--cubes", type=int, default=0, help="cubes per trial (0 = random 1-2)")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--segment-seconds", type=float, default=20.0, help="timeout of one segment")
    ap.add_argument("--max-segments", type=int, default=4, help="max pick attempts per trial")
    ap.add_argument("--n-action-steps", type=int, default=None, help="ACT: actions executed per predicted chunk")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--view", action="store_true", help="live MuJoCo viewer window (real time, needs a display)")
    ap.add_argument("--layouts", default=None, help="json with fixed layouts (scripts/make_hard_set.py) instead of --seed; "
                    "--trials 0 = all of them")
    ap.add_argument("--start", type=int, default=0, help="first trial to run (earlier layouts are skipped, not changed)")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval_pick"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--lock-place-roll", action="store_true", help="wrist_roll = the IK place roll from above the slot "
                    "until the retreat ends (state_act.target.PlaceRollLock, as run_real_policy.py --lock-place-roll)")
    ap.add_argument("--hold-grip", action="store_true", help="keep the jaw closed from the grasp to the way to the slot "
                    "(state_act.pick.GripHold, as run_real_policy.py --hold-grip)")
    a = ap.parse_args()
    lay = json.loads(Path(a.layouts).read_text())["layouts"] if a.layouts else None
    evaluate(a.model, a.trials, a.cubes, a.seed, a.segment_seconds, a.max_segments, a.video, a.out, a.device,
             n_action_steps=a.n_action_steps, view=a.view, start=a.start, layouts=lay, hold_grip=a.hold_grip, lock_place_roll=a.lock_place_roll)


if __name__ == "__main__":
    main()
