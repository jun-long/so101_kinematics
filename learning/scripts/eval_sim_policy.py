"""Run a trained state-only policy (ACT / diffusion trained with lerobot-train) in the MuJoCo scene.

Each trial: random camera + 1-2 cubes uniformly random in the task region (the marker-center
rectangle, minus markers / robot base / red zone; continuous positions and yaw) ->
the first camera image goes through the same perception as the dataset (ArUco selfcal, cube
detection) -> observation.environment_state -> the policy drives the arm at 30 fps from
observation.state + environment_state only -> success = every cube on the table in the red zone.

    python scripts/eval_sim_policy.py outputs/train/act_state/checkpoints/last/pretrained_model --trials 20
    python scripts/eval_sim_policy.py <model> --trials 3 --video     # mp4 per trial -> outputs/eval/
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

from state_act.common import JOINTS, decode_cubes, encode_cubes  # noqa: E402
from state_act.sim import RecEpisode, mj_sim, perceive, pick_camera, sample_region  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="pretrained_model folder of a lerobot-train checkpoint")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--cubes", type=int, default=0, help="cubes per trial (0 = random 1-2)")
    ap.add_argument("--seed", type=int, default=1000, help="different from the dataset seeds")
    ap.add_argument("--seconds", type=float, default=40.0, help="max time per trial")
    ap.add_argument("--true-state", action="store_true", help="give the policy the true cube poses (no perception error)")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-action-steps", type=int, default=None,
                    help="ACT: actions executed per predicted chunk (default: the trained value, 100)")
    ap.add_argument("--temporal-ensemble", type=float, default=None,
                    help="ACT: temporal ensembling coefficient (e.g. 0.01); predicts every step")
    args = ap.parse_args()
    evaluate(args.model, args.trials, args.cubes, args.seed, args.seconds, args.true_state, args.video,
             args.out, args.device, n_action_steps=args.n_action_steps, temporal_ensemble=args.temporal_ensemble)


def evaluate(model, trials=20, cubes_n=0, seed=1000, seconds=40.0, true_state=False, video=False, out=None,
             device=None, quiet=False, n_action_steps=None, temporal_ensemble=None) -> dict:
    """Run `trials` sim trials of the policy in `model`; returns the summary (also -> out/summary.json).
    The same seed gives the same cube layouts and cameras, so checkpoints are compared on equal terms."""
    import torch
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.configs.policies import PreTrainedConfig
    from pickcube.config import load_config

    pcfg = PreTrainedConfig.from_pretrained(model)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pcfg.device = device
    if temporal_ensemble is not None:  # ACT: re-predict every step, average the overlapping chunks
        pcfg.temporal_ensemble_coeff, pcfg.n_action_steps = temporal_ensemble, 1
    elif n_action_steps is not None:  # ACT: re-plan from the current state more often
        pcfg.n_action_steps = n_action_steps
    policy = get_policy_class(pcfg.type).from_pretrained(model, config=pcfg).to(device).eval()
    pre, post = make_pre_post_processors(pcfg, pretrained_path=model,
                                         preprocessor_overrides={"device_processor": {"device": device}})

    cfg = load_config()
    out = Path(out or ROOT / "outputs" / "eval")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fps = cfg["motion"]["fps"]
    results = []
    for t in range(trials):
        n = cubes_n or int(rng.integers(1, 3))
        # uniformly random in the task region (marker-center rectangle), as the training cells
        cubes = [(x, y, float(rng.uniform(-45, 45))) for x, y in sample_region(cfg, rng, n, min_gap=60.0)]
        cam = pick_camera(cfg, rng)
        ep = RecEpisode(cfg, cubes, cam)
        if video:
            import cv2
            import mujoco

            ep.side_r = mujoco.Renderer(ep.m, 480, 640)
            ep.vid = cv2.VideoWriter(str(out / f"trial_{t:03d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 480))
        per = perceive(ep.camera_image(), cfg, ep.kin, ep.state(), "selfcal")
        det = [(c.xyz[0], c.xyz[1], c.yaw_deg) for c in per.cubes] if not per.error else []
        env = encode_cubes(cubes if true_state else det)
        policy.reset()
        t0 = time.time()
        steps = int(seconds * fps)
        still = 0
        for k in range(steps):
            s = np.array([ep.state()[j] for j in JOINTS], np.float32)
            obs = {"observation.state": torch.from_numpy(s)[None],
                   "observation.environment_state": torch.from_numpy(env)[None]}
            with torch.inference_mode():
                a = post(policy.select_action(pre(obs)))
            a = a.squeeze(0).cpu().numpy()
            ep.cmd(dict(zip(JOINTS, map(float, a))))
            # stop early once every cube is placed and the arm has been still for 1 s
            if k % fps == 0 and k > 5 * fps:
                ok, _ = ep.success()
                still = still + 1 if ok and np.abs(a - s).max() < 1.0 else 0
                if still >= 2:
                    break
        ok, final = ep.success()
        ep.hold(0.5)
        ok, final = ep.success()
        r = {"trial": t, "success": ok, "cubes_true": [list(map(float, c)) for c in cubes],
             "detected": [list(map(float, c)) for c in decode_cubes(encode_cubes(det))] if det else [],
             "final": final, "seconds_sim": round((k + 1) / fps, 1), "wall_s": round(time.time() - t0, 1)}
        results.append(r)
        ep.close()
        if not quiet:
            print(f"trial {t:3d}: {'OK  ' if ok else 'FAIL'} cubes={n} detected={len(det)} "
                  f"final={[(f[0], f[1]) for f in final]} ({r['seconds_sim']} s sim)", flush=True)
    n_ok = sum(r["success"] for r in results)
    n_c = sum(len(r["final"]) for r in results)
    c_ok = sum(z and tb for r in results for _, z, tb in r["final"])
    summary = {"model": str(model), "trials": len(results), "success": n_ok, "cubes": n_c, "cubes_placed": c_ok,
               "true_state": true_state, "results": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    if not quiet:
        print(f"\nsuccessful trials {n_ok}/{len(results)}   cubes placed {c_ok}/{n_c}   -> {out / 'summary.json'}")
    del policy
    torch.cuda.empty_cache()
    return summary


if __name__ == "__main__":
    main()
