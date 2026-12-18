"""Which checkpoint of a training run is best?

Two validation measures per checkpoint:
  1. eval_loss   : L1 action error on the held-out episodes (lerobot-train --dataset.eval_split, the
                   last 10% of the dataset episodes), read from the training log
  2. sim success : the policy drives the MuJoCo arm (v3 one-pick models: with the outer program of
                   eval_pick_policy.py, detected from the 8-value environment_state) on a FIXED validation set of layouts (--trials,
                   --seed: random cube positions/yaw and random cameras, NOT the training grid);
                   identical layouts for every checkpoint
Best = most cubes placed in the sim (ties: more successful trials, then lower eval_loss).

    python scripts/validate_checkpoints.py outputs/train/act_50k --log outputs/train_act_50k.log --trials 30
    python scripts/validate_checkpoints.py outputs/train/act_v7 --log outputs/train_act_v7.log --layouts data/cell_layouts_v7.json
    -> <run>/validation[_<layouts name>]/{summary.json, validation.png, ckpt_XXXXXX/summary.json}

--layouts: a fixed layout set (make_cell_set.py: one cube in every heatmap cell) instead of --trials /
--seed random layouts. Per checkpoint also the grasp error (forward-kinematics grasp point - cube, mm)
and the place error (cube end - slot, mm), and from the training log the held-out grasp_mm / place_mm
(train_act_fk.py "eval_parts:" lines).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))



def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def is_pick_model(model: Path) -> bool:
    """v3 (one pick per segment, state_act/pick.py): 8-value environment_state."""
    feats = json.loads((model / "config.json").read_text())["input_features"]
    return feats["observation.environment_state"]["shape"][0] == 8


def eval_losses(log: Path) -> dict[int, float]:
    if not log or not log.exists():
        return {}
    txt = log.read_text(errors="ignore").replace("\r", "\n")
    return {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"step (\d+): eval_loss=([0-9.]+)", txt)}


def eval_parts(log: Path) -> dict[int, dict]:
    """train_act_fk.py: the "eval_parts: l1=.. grasp_mm=.. place_mm=.." line logged before "step N: eval_loss"."""
    if not log or not log.exists():
        return {}
    txt = log.read_text(errors="ignore").replace("\r", "\n")
    out = {}
    for m in re.finditer(r"eval_parts: ([^\n]*?)\n(?:.*\n)*?.*?step (\d+): eval_loss", txt):
        out[int(m.group(2))] = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", m.group(1))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="lerobot-train output_dir (with checkpoints/)")
    ap.add_argument("--log", default=None, help="stdout log of lerobot-train (for eval_loss)")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2024, help="validation layouts (keep fixed to compare runs)")
    ap.add_argument("--seconds", type=float, default=40.0, help="v2 models: max time per trial")
    ap.add_argument("--layouts", default=None, help="fixed layouts json (make_cell_set.py), all of them; "
                    "replaces --trials / --seed")
    args = ap.parse_args()

    run = Path(args.run)
    lay = json.loads(Path(args.layouts).read_text())["layouts"] if args.layouts else None
    if lay is not None:  # its own folder; "seed" = the layouts file, so results are not mixed
        args.trials, args.seed = len(lay), Path(args.layouts).name
    out = run / ("validation" if lay is None else f"validation_{Path(args.layouts).stem}")
    out.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(p for p in (run / "checkpoints").iterdir() if p.name.isdigit())
    losses = eval_losses(Path(args.log) if args.log else None)
    parts = eval_parts(Path(args.log) if args.log else None)
    prev = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    rows = {r["step"]: r for r in prev.get("checkpoints", []) if r.get("trials") == args.trials and r.get("seed") == args.seed}
    for c in ckpts:
        step = int(c.name)
        if step in rows:  # already validated with the same layouts
            rows[step]["eval_loss"] = losses.get(step, rows[step].get("eval_loss"))
            rows[step]["eval_parts"] = parts.get(step, rows[step].get("eval_parts"))
            continue
        t0 = time.time()
        model = c / "pretrained_model"
        if is_pick_model(model):  # v3: outer program + progress stop (eval_pick_policy.py)
            s = _load("eval_pick_policy").evaluate(model, args.trials, 0, 2024 if lay is not None else args.seed,
                                                    out=out / f"ckpt_{c.name}", quiet=True, layouts=lay)
        else:
            s = _load("eval_sim_policy").evaluate(model, args.trials, 0, args.seed, args.seconds, out=out / f"ckpt_{c.name}", quiet=True)
        rows[step] = {"step": step, "trials": args.trials, "seed": args.seed, "success": s["success"],
                      "cubes": s["cubes"], "cubes_placed": s["cubes_placed"], "cubes_center": s.get("cubes_center_in_zone"),
                      "eval_loss": losses.get(step),
                      "extra_segments": s.get("extra_segments"), "timeouts": s.get("timeouts"),
                      "grasp_err": s.get("grasp_err"), "place_err": s.get("place_err"), "eval_parts": parts.get(step),
                      "reopen": s.get("reopen"),
                      "minutes": round((time.time() - t0) / 60, 1)}
        r = rows[step]
        print(f"step {step:6d}: trials {r['success']}/{r['trials']}  cubes {r['cubes_placed']}/{r['cubes']}  "
              f"(center in zone {r.get('cubes_center')})  "
              f"grasp err mean/max {(r.get('grasp_err') or {}).get('mean_mm')}/{(r.get('grasp_err') or {}).get('max_mm')} mm  "
              f"place err mean/max {(r.get('place_err') or {}).get('mean_mm')}/{(r.get('place_err') or {}).get('max_mm')} mm  "
              f"eval_loss {r['eval_loss']}  "
              + (f"reopened near {r['reopen']['near']['reopened']}/{r['reopen']['near']['grasped']} far "
                 f"{r['reopen']['far']['reopened']}/{r['reopen']['far']['grasped']}  " if r.get("reopen") else "")
              + (f"max jaw cmd p95 near {r['reopen']['near']['max_cmd_p50_p95_max'][1]} far {r['reopen']['far']['max_cmd_p50_p95_max'][1]}  "
                 f"dropped near {r['reopen']['near']['dropped']} far {r['reopen']['far']['dropped']}  "
                 if r.get("reopen") and "dropped" in r["reopen"]["near"] and r["reopen"]["near"].get("max_cmd_p50_p95_max")
                 and r["reopen"]["far"].get("max_cmd_p50_p95_max") else "")
              + f"({r['minutes']} min)", flush=True)
        (out / "summary.json").write_text(json.dumps({"checkpoints": [rows[k] for k in sorted(rows)]}, indent=1))

    R = [rows[k] for k in sorted(rows)]
    best = max(R, key=lambda r: (r["cubes_placed"], r["success"], -(r["eval_loss"] if r["eval_loss"] is not None else 1e9)))
    by_loss = min((r for r in R if r["eval_loss"] is not None), key=lambda r: r["eval_loss"], default=None)
    (out / "summary.json").write_text(json.dumps({"checkpoints": R, "best_step": best["step"],
                                                  "best_by_eval_loss": by_loss and by_loss["step"]}, indent=1))
    print("\n  step   trials ok   cubes placed   grasp err mean/max   place err mean/max   eval_loss   eval grasp/place mm")
    for r in R:
        mark = "  <- best" if r is best else ""
        el = f"{r['eval_loss']:.4f}" if r["eval_loss"] is not None else "   -  "
        ge, pe, ep_ = r.get("grasp_err") or {}, r.get("place_err") or {}, r.get("eval_parts") or {}
        print(f"{r['step']:6d}   {r['success']:3d}/{r['trials']:<3d}    {r['cubes_placed']:3d}/{r['cubes']:<3d}      "
              f"{ge.get('mean_mm', '-'):>5}/{ge.get('max_mm', '-'):<5}         {pe.get('mean_mm', '-'):>5}/{pe.get('max_mm', '-'):<5}         "
              f"{el}      {ep_.get('grasp_mm', '-')}/{ep_.get('place_mm', '-')}{mark}")
    print(f"\nbest checkpoint: {run / 'checkpoints' / f'{best['step']:06d}' / 'pretrained_model'}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    st = [r["step"] / 1000 for r in R]
    ax[0].plot(st, [100 * r["cubes_placed"] / max(r["cubes"], 1) for r in R], "o-", color="#2a6fb0", lw=2, ms=8,
               label="cubes placed")
    ax[0].plot(st, [100 * r["success"] / r["trials"] for r in R], "s--", color="#7a7a7a", lw=1.5, ms=7, label="trials fully successful")
    ax[0].axvline(best["step"] / 1000, color="#c9c9c9", lw=1)
    ax[0].set_ylim(0, 100)
    ax[0].set_title(f"MuJoCo validation ({args.trials} {'layouts of ' + str(args.seed) if lay is not None else 'fixed random layouts'})",
                    fontsize=10, loc="left")
    ax[0].set_ylabel("%")
    ax[0].legend(frameon=False, fontsize=9)
    L = [(r["step"] / 1000, r["eval_loss"]) for r in R if r["eval_loss"] is not None]
    if L:
        ax[1].plot(*zip(*L), "o-", color="#2a6fb0", lw=2, ms=8)
    ax[1].set_title("held-out episodes: eval_loss (L1, normalized actions)", fontsize=10, loc="left")
    for key, col, name in (("grasp_err", "#2a6fb0", "grasp point - cube"), ("place_err", "#d0782a", "cube end - slot")):
        E = [(r["step"] / 1000, r[key]["mean_mm"], r[key]["max_mm"]) for r in R if r.get(key)]
        if E:
            x, mn, mx = zip(*E)
            ax[2].plot(x, mn, "o-", color=col, lw=2, ms=7, label=f"{name}: mean")
            ax[2].plot(x, mx, "o--", color=col, lw=1.2, ms=5, alpha=0.6, label=f"{name}: max")
    ax[2].set_title("MuJoCo: grasp / place error (mm)", fontsize=10, loc="left")
    ax[2].set_ylim(bottom=0)
    if ax[2].lines:
        ax[2].legend(frameon=False, fontsize=8)
    for a in ax:
        a.set_xlabel("training step (k)")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e5e5e5")
    fig.tight_layout()
    fig.savefig(out / "validation.png", dpi=110)
    print("->", out / "validation.png")


if __name__ == "__main__":
    main()
