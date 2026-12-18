"""Gripper reading sweep: does the policy open the jaw when the held-cube reading is lower than in sim?

Takes lift states from the model's dataset (progress label in the lift phase: "mid" = the frame closest to
--mid-progress, "end" = the last lift frame), optionally moves the arm back along its lift motion ("lag":
shoulder_lift --lag-shoulder deg and elbow_flex --lag-elbow deg toward where they came from since the close,
like a real arm tracking behind), sets the gripper reading from --lo to --hi step --step, and runs ONE fresh
chunk inference (policy.reset + predict_action_chunk) per state. Recorded: gripper command of the first action,
max gripper command over the first 50 / 100 actions (only actions whose predicted progress is still
<= --before-place 0.60, i.e. before the slot, so the planned release is not counted), progress of the first action. "Opens" = command > --open-cmd.

    python scripts/grip_sweep.py outputs/train/act_pick_v8_fk0/checkpoints/020000/pretrained_model --episodes 60
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def lift_states(root: Path, n_eps: int, mid_p: float, lift_lo: float, lift_hi: float, split: float, seed: int):
    f = sorted((root / "data").rglob("*.parquet"))[0]
    t = pq.read_table(f, columns=["observation.state", "observation.environment_state", "action", "cube_true",
                                  "episode_index", "frame_index"])
    st = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False))
    env = np.stack(t.column("observation.environment_state").to_numpy(zero_copy_only=False))
    p = np.stack(t.column("action").to_numpy(zero_copy_only=False))[:, 6]
    cube = np.stack(t.column("cube_true").to_numpy(zero_copy_only=False))[:, :2]
    ep = t.column("episode_index").to_numpy()
    o = np.lexsort((t.column("frame_index").to_numpy(), ep))
    st, env, p, cube, ep = st[o], env[o], p[o], cube[o], ep[o]
    eps = np.unique(ep)
    rng = np.random.default_rng(seed)
    r = {e: float(np.hypot(*cube[np.flatnonzero(ep == e)[0]])) for e in eps}
    near = [e for e in eps if r[e] < split]
    far = [e for e in eps if r[e] >= split]
    pick = list(rng.choice(near, min(n_eps // 2, len(near)), replace=False)) + \
        list(rng.choice(far, min(n_eps // 2, len(far)), replace=False))
    out = []
    for e in pick:
        i = np.flatnonzero(ep == e)
        pe = p[i]
        L = i[(pe > lift_lo + 1e-6) & (pe <= lift_hi + 1e-6)]
        if len(L) == 0:
            continue
        c0 = L[0]  # first lift frame (just after the close)
        mid = L[np.argmin(np.abs(p[L] - mid_p))]
        for name, k in (("mid", mid), ("end", L[-1])):
            out.append({"ep": int(e), "r": r[e], "where": name, "state": st[k].copy(), "env": env[k].copy(),
                        "dir": np.sign(st[k] - st[c0]), "p": float(p[k])})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--dataset", default=None, help="default: the model's training dataset")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--mid-progress", type=float, default=0.385)
    ap.add_argument("--lift-lo", type=float, default=0.35)
    ap.add_argument("--lift-hi", type=float, default=0.42)
    ap.add_argument("--split", type=float, default=210.0)
    ap.add_argument("--lag-shoulder", type=float, default=10.0)
    ap.add_argument("--lag-elbow", type=float, default=15.0)
    ap.add_argument("--lag-mode", default="motion", choices=["motion", "fixed"],
                    help="motion: offsets back along the lift (sign from the motion since the close); fixed: add the "
                         "signed --lag-shoulder / --lag-elbow as given")
    ap.add_argument("--lo", type=float, default=10.0)
    ap.add_argument("--hi", type=float, default=17.0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--open-cmd", type=float, default=30.0)
    ap.add_argument("--before-place", type=float, default=0.60,
                    help="count gripper commands only while predicted progress <= this (end of to_place)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import torch
    from eval_pick_policy import load_policy
    from state_act.common import dataset_settings

    readings = np.round(np.arange(args.lo, args.hi + 1e-6, args.step), 2)
    allres = {}
    for model in args.models:
        ds = Path(args.dataset) if args.dataset else dataset_settings(model).with_name(
            dataset_settings(model).name.replace("_project.json", ""))
        S = lift_states(ds, args.episodes, args.mid_progress, args.lift_lo, args.lift_hi, args.split, args.seed)
        policy, pre, post = load_policy(model, n_action_steps=100)
        rows = []
        for s in S:
            for lag in (False, True):
                base = s["state"].astype(np.float32).copy()
                if lag and args.lag_mode == "motion":
                    base[1] -= s["dir"][1] * args.lag_shoulder
                    base[2] -= s["dir"][2] * args.lag_elbow
                elif lag:  # fixed: the signed offsets as given
                    base[1] += args.lag_shoulder
                    base[2] += args.lag_elbow
                for g in readings:
                    x = base.copy()
                    x[5] = g
                    obs = {"observation.state": torch.from_numpy(x)[None],
                           "observation.environment_state": torch.from_numpy(s["env"].astype(np.float32))[None]}
                    policy.reset()
                    with torch.inference_mode():
                        ch = policy.predict_action_chunk(pre(obs))  # (1, T, 7) normalized
                        a = post(ch[0]).cpu().numpy()  # the T actions as one batch
                    # only actions still before the slot (predicted progress <= --before-place): the planned
                    # release over the red zone is not a reopen
                    gm = np.where(a[:, 6] <= args.before_place, a[:, 5], -np.inf)
                    rows.append({"ep": s["ep"], "far": s["r"] >= args.split, "where": s["where"], "lag": lag,
                                 "g": float(g), "cmd0": float(a[0, 5]), "max50": float(gm[:50].max()),
                                 "max100": float(gm[:100].max()), "p0": float(a[0, 6]), "p_label": s["p"]})
        name = Path(model).parents[2].name + "@" + Path(model).parents[0].name
        allres[name] = rows
        print(f"\n{name}  ({len(S) // 2} episodes from {ds.name}; lag = shoulder_lift {args.lag_shoulder:g} deg, "
              f"elbow_flex {args.lag_elbow:g} deg back along the lift)")
        for where in ("mid", "end"):
            for lag in (False, True):
                for far in (False, True):
                    R = [r for r in rows if r["where"] == where and r["lag"] == lag and r["far"] == far]
                    line = []
                    hi50 = hi100 = None
                    for g in readings:
                        X = [r for r in R if r["g"] == g]
                        o50 = sum(r["max50"] > args.open_cmd for r in X)
                        o100 = sum(r["max100"] > args.open_cmd for r in X)
                        if o50 and (hi50 is None or g > hi50):
                            hi50 = g
                        if o100 and (hi100 is None or g > hi100):
                            hi100 = g
                        line.append(f"{g:g}:{o50}/{o100}")
                    n = len(R) // len(readings)
                    p0 = np.median([r["p0"] for r in R])
                    print(f"  {where:3s} {'lag   ' if lag else 'no lag'} {'far ' if far else 'near'} (n={n}, progress out "
                          f"median {p0:.2f}): opens (chunk 50/100 > {args.open_cmd:g}) at reading <= "
                          f"{hi50 if hi50 is not None else '-'} / {hi100 if hi100 is not None else '-'}")
                    print("      " + "  ".join(line))
    if args.json:
        Path(args.json).write_text(json.dumps(allres))


if __name__ == "__main__":
    main()
