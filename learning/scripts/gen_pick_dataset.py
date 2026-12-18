"""v3 dataset: one pick-and-place per episode (see state_act/pick.py).

Layouts are the same as v2 (gen_sim_dataset.py --sampling cells: every round, every ~30 mm cell of the
task region x every 22.5 deg yaw bin gets a first cube at a random point / random yaw in it, 50% a
second cube anywhere in the region, random camera). The IK planner then clears the table as in
run_real: before every pick it takes a new picture, picks the nearest cube outside the red zone and
the free slot nearest the robot. Every pick is saved as its own episode if that cube ends in the red
zone, with the target the policy is given (detected cube, IK wrist rolls, slot) and progress labels.

    python scripts/gen_pick_dataset.py --limit 4 --workers 2 --root /tmp/pick_test   # quick test
    python scripts/gen_pick_dataset.py --rounds 16 --workers 10                      # full (data/sim_pick_v7)
    python scripts/gen_pick_dataset.py --rounds 16 --workers 10 --resume             # continue after a stop

Every dataset keeps the settings it was made with, next to it: <root>_project.json (a copy of
config/project.json, or --config) and <root>_calibration.json (the arm calibration, or --calibration;
not in git). They are written on the first run and used again by --resume, so a dataset and its
project.json always match. To use a dataset's settings elsewhere (eval, plots):
    SO101_CONFIG=data/sim_pick_v4_project.json python scripts/eval_pick_policy.py ...
"""

from __future__ import annotations

import argparse
import os
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from state_act.common import FPS, TASK, kin_root  # noqa: E402

_CFG = None


def _worker_init():
    global _CFG
    from state_act import pick  # noqa: F401  (mujoco etc. once per process)
    from pickcube.config import load_config

    _CFG = load_config()


def _run(job):
    from state_act.pick import record_segments
    from state_act.sim import pick_camera

    cam = pick_camera(_CFG, np.random.default_rng(job["seed"]))
    t0 = time.time()
    segs, info = record_segments(_CFG, [tuple(c) for c in job["cubes"]], cam)
    return {"job": job, "segs": segs, "info": info, "seconds": round(time.time() - t0, 1)}


def settings_snapshot(root: Path, args) -> Path:
    """<root>_project.json + <root>_calibration.json: written once, then reused (--resume)."""
    import shutil

    from state_act.common import use_kin

    use_kin()
    from pickcube.config import ROOT as REPO, config_path, load_config

    snap = root.parent / f"{root.name}_project.json"
    calib = root.parent / f"{root.name}_calibration.json"
    if snap.exists():
        if not args.resume:
            sys.exit(f"{snap} exists (dataset already started): use --resume, or another --root")
        if args.config or args.calibration:
            print(f"--resume: --config / --calibration ignored, the dataset keeps {snap.name}")
        return snap
    src = config_path(args.config)
    cfg = json.loads(src.read_text())
    cal_src = Path(args.calibration).expanduser() if args.calibration else Path(load_config(src)["robot"]["calibration_file"]).expanduser()
    snap.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cal_src, calib)
    try:
        cal_ref = str(calib.resolve().relative_to(REPO))
    except ValueError:
        cal_ref = str(calib.resolve())
    cfg["robot"]["calibration_file"] = cal_ref
    cfg["robot"]["calibration_fallback"] = "~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json"
    note = (f"{root.name} 是用這份設定產生的 (複製自 {src}，{time.strftime('%Y-%m-%d %H:%M')})；手臂校正檔 = {calib.name} "
            f"(複製自 {cal_src}，不在 git 裡)。用這份資料的設定：SO101_CONFIG={snap}")
    snap.write_text(json.dumps({"_snapshot": note, **cfg}, indent=2, ensure_ascii=False) + "\n")
    return snap


def compact_parquet(root: Path, max_mib: float = 100.0):
    """LeRobotDataset appends every saved episode to the current data file as its own row group
    (thousands per file), which nearly doubles the size (sim_pick_v8: 103.7 MiB per file, over
    GitHub's 100 MiB). Rewrite every data file with more than one row group as one row group: same
    rows in the same files, so meta/ (episode -> file, row ranges) stays valid."""
    import gc

    import pyarrow.parquet as pq

    for f in sorted((root / "data").rglob("*.parquet")):
        with f.open("rb") as fh:
            if pq.ParquetFile(fh).metadata.num_row_groups <= 1:
                continue
        with f.open("rb") as fh:
            t = pq.read_table(fh)
        tmp = f.with_suffix(".parquet.tmp")
        pq.write_table(t, tmp, row_group_size=len(t), compression="snappy")
        with tmp.open("rb") as fh:
            if not pq.read_table(fh).equals(t):
                sys.exit(f"compacting {f} changed its rows: {tmp} left for a look")
        del t
        gc.collect()
        os.replace(tmp, f)  # (Windows: only after every handle on f is closed)
    for f in sorted((root / "data").rglob("*.parquet")):
        mib = f.stat().st_size / 2**20
        print(f"  {f.relative_to(root)}: {mib:.1f} MiB" + ("   ! over GitHub's 100 MiB" if mib >= max_mib else ""))


def v2_jobs(cfg, args):
    spec = importlib.util.spec_from_file_location("gen_sim_dataset", ROOT / "scripts" / "gen_sim_dataset.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    ns = argparse.Namespace(sampling="cells", grid_mm=args.grid_mm, yaw_bins=args.yaw_bins, yaws="22.5,45,67.5,90",
                            p_two=args.p_two, min_gap=args.min_gap, rounds=args.rounds, seed=args.seed)
    return gen.make_jobs(cfg, ns)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "data" / "sim_pick_v7"))
    ap.add_argument("--repo-id", default="group1/sim_pick_v7")
    ap.add_argument("--config", default=None, help="project.json to generate with (default: $SO101_CONFIG or config/project.json)")
    ap.add_argument("--calibration", default=None, help="arm calibration json (default: the config's robot.calibration_file)")
    ap.add_argument("--grid-mm", type=float, default=30.0)
    ap.add_argument("--yaw-bins", type=int, default=4)
    ap.add_argument("--p-two", type=float, default=0.5)
    ap.add_argument("--min-gap", type=float, default=60.0)
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--seed", type=int, default=3, help="layout seed (v2 used 0)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N layouts (testing)")
    ap.add_argument("--resume", action="store_true", help="append; skip layouts already in the gen log")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    snap = settings_snapshot(root, args)
    os.environ["SO101_CONFIG"] = str(snap)  # this process and the (spawned) workers
    print(f"settings: {snap}\ncalibration: {json.loads(snap.read_text())['robot']['calibration_file']}")
    _worker_init()
    cells, jobs = v2_jobs(_CFG, args)
    log_path = root.parent / f"{root.name}_gen_log.jsonl"
    done = set()
    if args.resume and log_path.exists():
        done = {json.loads(line)["id"] for line in log_path.read_text().splitlines() if line.strip()}
    jobs = [j for j in jobs if j["id"] not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"so101_kinematics: {kin_root()}")
    print(f"{len(cells)} cells x {args.yaw_bins} yaw bins x {args.rounds} rounds -> {len(jobs)} layout(s) to run"
          f"{f' ({len(done)} already done)' if done else ''}")
    if args.dry_run or not jobs:
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from state_act.pick import features

    if args.resume and (root / "meta" / "info.json").exists():
        ds = LeRobotDataset.resume(args.repo_id, root=root)
    else:
        if root.exists():
            sys.exit(f"{root} exists: use --resume, or another --root")
        ds = LeRobotDataset.create(args.repo_id, FPS, features(), root=root, robot_type="so_follower", use_videos=False)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    n_lay = saved = failed = 0
    t0 = time.time()
    try:
        with mp.get_context("spawn").Pool(args.workers, initializer=_worker_init) as pool, log_path.open("a") as log:
            for out in pool.imap_unordered(_run, jobs):
                n_lay += 1
                first_ep = ds.meta.total_episodes
                k_ok = 0
                for s in out["segs"]:
                    if not s["ok"]:
                        failed += 1
                        continue
                    for st, a in zip(s["state"], s["action"]):
                        ds.add_frame({"observation.state": st, "observation.environment_state": s["env"], "action": a,
                                      "cube_true": s["cube_true"], "segment": s["segment"], "task": TASK})
                    ds.save_episode()
                    saved += 1
                    k_ok += 1
                info = out["info"]
                log.write(json.dumps({"id": out["job"]["id"], "seed": out["job"]["seed"], "episodes": list(range(first_ep, first_ep + k_ok)),
                                      "seconds": out["seconds"], **info}, default=float) + "\n")
                log.flush()
                el = time.time() - t0
                print(f"[{n_lay}/{len(jobs)}] {out['job']['id']:<16} picks {len(out['segs'])} saved {k_ok}"
                      f"{'' if info['all_placed'] else '  (not all placed: ' + str(info.get('error') or info.get('end')) + ')'}"
                      f"   total: {saved} episodes, {failed} failed picks, eta {el / n_lay * (len(jobs) - n_lay) / 60:.0f} min",
                      flush=True)
    except KeyboardInterrupt:
        print("\nstopped: saved episodes are kept; continue with --resume")
    finally:
        ds.finalize()
        compact_parquet(root)
        print(f"\n{n_lay} layouts, {saved} episodes saved, {failed} failed picks this run; dataset "
              f"{ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames -> {root}\nlog -> {log_path}")


if __name__ == "__main__":
    main()
