"""Generate a state-only LeRobot dataset (no images) in MuJoCo with the IK planner as the teacher.

Layouts (--sampling cells, the default; data/sim_state_act_v2):
  * the task region = the rectangle of the 4 marker centers, minus where a cube cannot be (marker
    cards, robot base, red-zone paper), cut into ~--grid-mm cells
  * every round, every cell x every yaw bin (--yaw-bins, 4 = 0-22.5 / 22.5-45 / 45-67.5 / 67.5-90 deg
    vs the marker edges) gets one episode: cube 1 at a uniformly random point in the cell, yaw
    uniformly random in the bin -> the whole region is covered, and every round adds new points
  * with probability --p-two a second cube anywhere in the region (>= --min-gap mm away), random yaw
  * every episode gets a new random camera (pose + focal length), as in so101_kinematics mj_run.py
--sampling grid is the first version (cube 1 exactly on the grid points, --yaws fixed values;
data/sim_state_act).
Only successful episodes (every cube on the table inside the red zone) are saved.

    python scripts/gen_sim_dataset.py --limit 4 --workers 2              # quick test
    python scripts/gen_sim_dataset.py --rounds 8 --workers 8             # 8 x cells x 4 episodes
    python scripts/gen_sim_dataset.py --rounds 8 --workers 8 --resume    # continue after a stop

Output: a LeRobot v3 dataset at --root with observation.state,
observation.environment_state (see state_act/common.py), action, cube_true; and gen_log.jsonl
next to it (every attempted episode, saved or not).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from state_act.common import FPS, TASK, dataset_features, kin_root  # noqa: E402

_CFG = None


def _worker_init():
    global _CFG
    from state_act.sim import use_kin  # noqa: F401  (imports mujoco etc. once per process)
    from pickcube.config import load_config

    _CFG = load_config()


def _run(job):
    from state_act.sim import scripted_episode

    rng = np.random.default_rng(job["seed"])
    from state_act.sim import pick_camera

    cam = pick_camera(_CFG, rng)
    t0 = time.time()
    out = scripted_episode(_CFG, [tuple(c) for c in job["cubes"]], cam)
    out["job"] = job
    out["seconds"] = round(time.time() - t0, 1)
    return out


def make_jobs(cfg, args):
    """'cells' (default): the task region (marker-center rectangle) cut into ~grid_mm cells; every
    round, every cell x every yaw bin gets one cube 1 at a uniformly random allowed point in the cell
    with a uniformly random yaw in the bin. 'grid' (v1): cube 1 exactly on the grid points, fixed yaws."""
    from state_act.sim import marker_grid, region_cells, sample_in_cell, sample_region

    rng = np.random.default_rng(args.seed)
    yaws = [float(v) for v in args.yaws.split(",")]
    yaw0 = float(cfg["markers"].get("base_yaw_deg", 0.0))
    wrap = lambda y: ((y + 45) % 90) - 45  # noqa: E731
    jobs = []

    def second(first_xy):
        if rng.random() >= args.p_two:
            return []
        q = sample_region(cfg, rng, 1, args.min_gap, avoid=[first_xy])
        return [(q[0][0], q[0][1], float(rng.uniform(-45, 45)))] if q else []

    if getattr(args, "sampling", "grid") == "grid":
        grid, _ = marker_grid(cfg, args.grid_mm)
        for r in range(args.rounds):
            for gi, g in enumerate(grid):
                for y in yaws:
                    cubes = [(g[0], g[1], wrap(y + yaw0))]
                    if rng.random() < args.p_two:
                        others = [p for p in grid if np.hypot(p[0] - g[0], p[1] - g[1]) >= args.min_gap]
                        p = others[int(rng.integers(len(others)))]
                        cubes.append((p[0], p[1], float(rng.uniform(-45, 45))))
                    jobs.append({"id": f"r{r}_g{gi}_y{y:g}", "round": r, "grid": gi, "yaw_marker": y,
                                 "cubes": cubes, "seed": int(rng.integers(2**31))})
        return grid, jobs

    cells = region_cells(cfg, args.grid_mm)
    bins = np.linspace(0.0, 90.0, args.yaw_bins + 1)
    for r in range(args.rounds):
        for ci, cell in enumerate(cells):
            for bi in range(args.yaw_bins):
                p = sample_in_cell(cfg, rng, cell)
                if p is None:
                    continue
                y = float(rng.uniform(bins[bi], bins[bi + 1]))  # yaw vs the marker edges
                cubes = [(p[0], p[1], wrap(y + yaw0))] + second(p)
                jobs.append({"id": f"c_r{r}_c{ci}_b{bi}", "round": r, "cell": ci, "yaw_marker": round(y, 2),
                             "cubes": cubes, "seed": int(rng.integers(2**31))})
    return cells, jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampling", choices=["cells", "grid"], default="cells",
                    help="cells: random point in every cell + random yaw in every yaw bin (default); "
                         "grid: v1, cube exactly on the grid points with --yaws")
    ap.add_argument("--root", default=None, help="default data/sim_state_act_v2 (cells) / data/sim_state_act (grid)")
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--grid-mm", type=float, default=30.0, help="cell / grid spacing")
    ap.add_argument("--yaw-bins", type=int, default=4, help="cells: yaw bins over 0-90 deg (4 = 22.5 deg each)")
    ap.add_argument("--yaws", default="22.5,45,67.5,90", help="grid: cube yaw vs the marker edges (deg)")
    ap.add_argument("--p-two", type=float, default=0.5, help="probability of a second cube")
    ap.add_argument("--min-gap", type=float, default=60.0, help="min distance between the 2 cubes (mm)")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only the first N episodes (testing)")
    ap.add_argument("--resume", action="store_true", help="append; skip episodes already in gen_log.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="print the grid / episode count and exit")
    args = ap.parse_args()
    v2 = args.sampling == "cells"
    args.root = args.root or str(ROOT / "data" / ("sim_state_act_v2" if v2 else "sim_state_act"))
    args.repo_id = args.repo_id or ("group1/sim_state_act_v2" if v2 else "group1/sim_state_act")

    _worker_init()
    grid, jobs = make_jobs(_CFG, args)
    root = Path(args.root)
    log_path = root.parent / f"{root.name}_gen_log.jsonl"
    done = set()
    if args.resume and log_path.exists():
        done = {json.loads(line)["id"] for line in log_path.read_text().splitlines() if line.strip()}
    jobs = [j for j in jobs if j["id"] not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"so101_kinematics: {kin_root()}")
    n_yaw = args.yaw_bins if v2 else len(args.yaws.split(","))
    print(f"{args.sampling}: {len(grid)} {'cells' if v2 else 'points'} of {args.grid_mm:g} mm x {n_yaw} yaws x {args.rounds} round(s)"
          f" -> {len(jobs)} episode(s) to run{f' ({len(done)} already done)' if done else ''}")
    if args.dry_run or not jobs:
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if args.resume and (root / "meta" / "info.json").exists():
        ds = LeRobotDataset.resume(args.repo_id, root=root)
    else:
        if root.exists():
            sys.exit(f"{root} exists: use --resume, or another --root")
        ds = LeRobotDataset.create(args.repo_id, FPS, dataset_features(), root=root, robot_type="so_follower",
                                   use_videos=False)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    saved = failed = 0
    t0 = time.time()
    ctx = mp.get_context("spawn")
    try:
        with ctx.Pool(args.workers, initializer=_worker_init) as pool, log_path.open("a") as log:
            for k, out in enumerate(pool.imap_unordered(_run, jobs), 1):
                ok = out["success"] and len(out["state"]) > 0
                if ok:
                    for s, a in zip(out["state"], out["action"]):
                        ds.add_frame({"observation.state": s, "observation.environment_state": out["env_state"],
                                      "action": a, "cube_true": out["cube_true"], "task": TASK})
                    ds.save_episode()
                    saved += 1
                else:
                    failed += 1
                log.write(json.dumps({"id": out["job"]["id"], "saved": bool(ok), "frames": int(len(out["state"])),
                                      "seconds": out["seconds"], **out["info"]}, default=float) + "\n")
                log.flush()
                el = time.time() - t0
                print(f"[{k}/{len(jobs)}] {out['job']['id']:<16} {'saved ' if ok else 'FAILED'} "
                      f"{len(out['state']):4d} frames  {out['info'].get('error', '')}"
                      f"   (saved {saved}, failed {failed}, eta {el / k * (len(jobs) - k) / 60:.0f} min)", flush=True)
    except KeyboardInterrupt:
        print("\nstopped: saved episodes are kept; continue with --resume")
    finally:
        ds.finalize()
        print(f"\n{saved} saved, {failed} failed this run; dataset {ds.meta.total_episodes} episodes, "
              f"{ds.meta.total_frames} frames -> {root}\nlog -> {log_path}")


if __name__ == "__main__":
    main()
