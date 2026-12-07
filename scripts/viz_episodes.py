"""Look at dataset episodes (the dataset has no images, so they are re-created in MuJoCo):

  * <out>/episode_XXX.mp4   : the episode's recorded actions replayed in the same scene (same cubes,
                              same camera) -- left: the robot's camera, right: side view, bottom: the
                              observation.environment_state the policy is given + the joint values
  * <out>/joints.png        : observation.state (line) and action (dashed) of every joint, per episode
  * <out>/rerun/*.rrd       : lerobot-dataset-viz recordings (open with: rerun <file>.rrd)

    python scripts/viz_episodes.py                       # 5 episodes picked across the dataset
    python scripts/viz_episodes.py --episodes 0 12 100
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from state_act.common import JOINTS, decode_cubes  # noqa: E402
from state_act.sim import Episode, mj_sim, pick_camera  # noqa: E402


def pick_episodes(first, n=5):
    """1-cube and 2-cube episodes spread over the table."""
    E = np.stack(first["observation.environment_state"].values)
    two = E[:, 9] > 0.5
    idx = first.index.to_numpy()
    order = np.argsort(E[:, 0])  # by distance forward of cube 0
    ones = [i for i in order if not two[i]]
    twos = [i for i in order if two[i]]
    pick = [ones[len(ones) // 5], ones[4 * len(ones) // 5], twos[len(twos) // 6], twos[len(twos) // 2], twos[5 * len(twos) // 6]]
    return [int(idx[i]) for i in pick[:n]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "data" / "sim_state_act"))
    ap.add_argument("--repo-id", default="group1/sim_state_act")
    ap.add_argument("--episodes", type=int, nargs="*")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "viz"))
    ap.add_argument("--no-rerun", action="store_true")
    args = ap.parse_args()

    import pandas as pd
    from pickcube.config import load_config
    import importlib.util  # our scripts/gen_sim_dataset.py ("scripts" is so101_kinematics' package)

    spec = importlib.util.spec_from_file_location("gen_sim_dataset", ROOT / "scripts" / "gen_sim_dataset.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    make_jobs = gen.make_jobs

    cfg = load_config()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data/chunk-*/*.parquet")))])
    df = df.sort_values(["episode_index", "frame_index"])
    first = df[df.frame_index == 0].set_index("episode_index")
    eps = args.episodes or pick_episodes(first)

    # dataset episode k = the k-th saved line of the generation log; its camera = the job's seed
    log = root.parent / f"{root.name}_gen_log.jsonl"
    saved = [json.loads(line) for line in log.read_text().splitlines() if json.loads(line)["saved"]]
    gen_args = argparse.Namespace(grid_mm=30.0, yaws="22.5,45,67.5,90", p_two=0.5, min_gap=60.0, rounds=10, seed=0)
    seeds = {j["id"]: j["seed"] for j in make_jobs(cfg, gen_args)[1]}

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(eps), 1, figsize=(13, 2.6 * len(eps)), squeeze=False)
    colors = ["#2a6fb0", "#e07b39", "#3a9a5b", "#b8443e", "#7b5ea7", "#7a7a7a"]
    for row, ep in enumerate(eps):
        d = df[df.episode_index == ep]
        S, A = np.stack(d["observation.state"].values), np.stack(d["action"].values)
        env = d["observation.environment_state"].iloc[0]
        info = saved[ep]
        cubes = [tuple(c) for c in info["cubes"]]
        cam = pick_camera(cfg, np.random.default_rng(seeds[info["id"]]))
        det = decode_cubes(env)
        txt_env = "  ".join(f"cube{i}: x={c[0]:.0f} y={c[1]:.0f} yaw={c[2]:.0f}" for i, c in enumerate(det))

        # --- replay in MuJoCo
        e = Episode(cfg, cubes, cam)
        side = __import__("mujoco").Renderer(e.m, 480, 640)
        vid = cv2.VideoWriter(str(out / f"episode_{ep:03d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 560))
        for k, a in enumerate(A):
            e.step_frame(mj_sim.to_qpos(dict(zip(JOINTS, map(float, a))), e.kg, e.po))
            frame = np.hstack([mj_sim.render(e.m, e.d, e.task_r, "task"), mj_sim.render(e.m, e.d, side, "side")])
            hud = np.full((80, 1280, 3), 250, np.uint8)
            cv2.putText(hud, f"episode {ep}  ({info['id']})   frame {k}/{len(A)}   t={k / 30:.1f}s", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)
            cv2.putText(hud, "environment_state: " + txt_env, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1)
            cv2.putText(hud, "state: " + " ".join(f"{v:6.1f}" for v in S[k]) + "   action: " + " ".join(f"{v:6.1f}" for v in a),
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
            vid.write(np.vstack([frame, hud]))
        vid.release()
        side.close()
        e.close()
        print(f"episode {ep}: {len(A)} frames, {len(det)} cube(s)  -> {out / f'episode_{ep:03d}.mp4'}")

        # --- joint curves
        ax = axes[row, 0]
        t = np.arange(len(S)) / 30
        for j, (name, c) in enumerate(zip(JOINTS, colors)):
            ax.plot(t, S[:, j], color=c, lw=1.5, label=name)
            ax.plot(t, A[:, j], color=c, lw=1, ls="--")
        ax.set_title(f"episode {ep}  ({len(det)} cube{'s' if len(det) > 1 else ''}: {txt_env})", fontsize=9, loc="left")
        ax.set_ylabel("deg / gripper 0-100")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    axes[0, 0].legend(ncol=6, fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(1, 1.35))
    axes[-1, 0].set_xlabel("time (s)   solid = observation.state, dashed = action")
    fig.tight_layout()
    fig.savefig(out / "joints.png", dpi=110)
    print("->", out / "joints.png")

    if not args.no_rerun:
        (out / "rerun").mkdir(exist_ok=True)
        for ep in eps:
            subprocess.run(["lerobot-dataset-viz", "--repo-id", args.repo_id, "--root", str(root), "--episode-index",
                            str(ep), "--save", "1", "--output-dir", str(out / "rerun")],
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("->", out / "rerun", sorted(p.name for p in (out / "rerun").glob("*.rrd")))


if __name__ == "__main__":
    main()
