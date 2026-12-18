"""v8 check: do the frames after the grasp look like the frames before it (PROJECT.md 5.1)?

ACT sees only the present state. If the end of the lift (cube held, jaw ~15) is at the same joints as a
frame before the grasp (e.g. stopped above the cube, jaw opening), a new action chunk there can be
read as "before the grasp" and reopen the jaw. Per episode:

  overlap  every lift-end frame (progress --lift-lo..--lift-hi, default 0.39-0.42): smallest joint
           distance (6 joints incl. the gripper, deg / gripper units; Euclidean = the v7 numbers, and
           also max-abs = every joint within --tol) to ANY frame of the same episode before the grasp
           (progress < --pre-below, default 0.30 = start of "close"); share of lift-end frames under
           --tol (5 deg).
  step 200 progress label at frame --step (200; ACT re-infers at 0, 100, 200): share of episodes
           where it is in --win (0.35-0.45, the lift).

  wait     (v8: "open_max" before "descend") the frames where the arm stands still waiting for the
           jaw to open (progress == --wait-progress, 0.18): every frame of the WHOLE lift (progress
           above 0.35 up to 0.42; the close wait at 0.35 excluded) vs every wait frame, same L2,
           share under --tol; share of episodes whose jaw was still opening on arrival (it moved > 1
           during the wait); jaw reading on arrival p5 / p50 / p95. No wait frames (v7) = not shown.

  rise     (v8, motion.open_above_z_mm) leaving rest with the jaw closed and empty (progress above 0
           up to --rise-hi 0.15 = end of "to_cube", jaw reading below --closed-jaw 5) vs the WHOLE lift
           holding the cube (as in "wait"): smallest distance per episode, 6 joints L2 and arm only
           (5 joints); median and min over the episodes, and how many episodes are under --tol with
           the arm alone (= told apart only by the jaw reading).

All split by the cube's distance from the base (cube_true): < --split mm (210) and >= --split.

    python scripts/check_phase_overlap.py data/sim_pick_v7          # v7: 49.8% / 22.4% (max-abs 61% / 31%), step 200: 64% / 25%
    python scripts/check_phase_overlap.py data/sim_pick_v8_test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def load(root: Path):
    cols = ["observation.state", "action", "cube_true", "episode_index", "frame_index"]
    parts = [pq.read_table(f, columns=cols) for f in sorted((root / "data").rglob("*.parquet"))]
    st = np.concatenate([np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)) for t in parts])
    act = np.concatenate([np.stack(t.column("action").to_numpy(zero_copy_only=False)) for t in parts])
    cube = np.concatenate([np.stack(t.column("cube_true").to_numpy(zero_copy_only=False)) for t in parts])
    ep = np.concatenate([t.column("episode_index").to_numpy() for t in parts])
    fi = np.concatenate([t.column("frame_index").to_numpy() for t in parts])
    o = np.lexsort((fi, ep))
    return st[o], act[o, 6], cube[o, :2], ep[o]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--lift-lo", type=float, default=0.39)
    ap.add_argument("--lift-hi", type=float, default=0.42)
    ap.add_argument("--pre-below", type=float, default=0.30, help="pre-grasp frames: progress below this")
    ap.add_argument("--tol", type=float, default=5.0)
    ap.add_argument("--split", type=float, default=210.0)
    ap.add_argument("--step", type=int, default=200)
    ap.add_argument("--win", type=float, nargs=2, default=[0.35, 0.45])
    ap.add_argument("--wait-progress", type=float, default=0.18, help="progress label of the open_max wait (v8 PHASE_END)")
    ap.add_argument("--rise-hi", type=float, default=0.15, help="end of to_cube (rise frames: progress in (0, this])")
    ap.add_argument("--closed-jaw", type=float, default=5.0, help="rise frames: jaw reading below this (closed, empty)")
    ap.add_argument("--json", default=None, help="also write the numbers here")
    args = ap.parse_args()

    st, prog, cube, ep = load(Path(args.root))
    starts = np.r_[0, np.flatnonzero(np.diff(ep)) + 1]
    ends = np.r_[starts[1:], len(ep)]
    rows = []
    for a, b in zip(starts, ends):
        s, p = st[a:b], prog[a:b]
        lift = s[(p >= args.lift_lo) & (p <= args.lift_hi)]
        # pre-grasp = before the first frame that reaches --pre-below (progress never goes back in the demos)
        k = int(np.argmax(p >= args.pre_below)) if (p >= args.pre_below).any() else len(p)
        pre = s[:k]
        if len(lift) and len(pre):
            D = lift[:, None, :] - pre[None, :, :]
            d = np.linalg.norm(D, axis=-1).min(1)  # per lift frame
            dm = np.abs(D).max(-1).min(1)
        else:
            d = dm = np.zeros(0)
        wi = np.flatnonzero(np.isclose(p, args.wait_progress, atol=1e-4))
        lift_all = s[(p > 0.35 + 1e-6) & (p <= args.lift_hi + 1e-6)]
        wait = {}
        if len(wi) and len(lift_all):
            dw = np.linalg.norm(lift_all[:, None, :] - s[wi][None, :, :], axis=-1).min(1)
            wait = {"w_n": len(dw), "w_close": int((dw < args.tol).sum()), "w_dmin": float(dw.min()),
                    "w_arrive": float(s[wi[0], 5]), "w_waited": bool(s[wi, 5].max() - s[wi[0], 5] > 1.0)}
        ri = np.flatnonzero((p > 1e-6) & (p <= args.rise_hi + 1e-6) & (s[:, 5] < args.closed_jaw))
        if len(ri) and len(lift_all):
            D = lift_all[:, None, :] - s[ri][None, :, :]
            wait.update({"r_d6": float(np.linalg.norm(D, axis=-1).min()), "r_darm": float(np.linalg.norm(D[..., :5], axis=-1).min())})
        rows.append({**wait, "ep": int(ep[a]), "r": float(np.hypot(*cube[a])), "n_lift": len(lift),
                     "n_close": int((d < args.tol).sum()), "n_close_max": int((dm < args.tol).sum()), "dmin": float(d.min()) if len(d) else np.nan,
                     "p_step": float(p[args.step]) if b - a > args.step else np.nan, "frames": int(b - a)})

    out = {"root": args.root, "episodes": len(rows)}
    print(f"{args.root}: {len(rows)} episodes")
    for name, sel in ((f"< {args.split:.0f} mm", lambda r: r["r"] < args.split),
                      (f">= {args.split:.0f} mm", lambda r: r["r"] >= args.split), ("all", lambda r: True)):
        R = [r for r in rows if sel(r)]
        if not R:
            continue
        nl, nc = sum(r["n_lift"] for r in R), sum(r["n_close"] for r in R)
        ncm = sum(r["n_close_max"] for r in R)
        eps_any = sum(r["n_close"] > 0 for r in R)
        dmin = np.array([r["dmin"] for r in R if r["n_lift"]])
        ps = np.array([r["p_step"] for r in R])
        in_win = np.nansum((ps >= args.win[0]) & (ps <= args.win[1]))
        res = {"episodes": len(R), "lift_frames": nl, "overlap_frames": nc, "overlap_frac": nc / max(nl, 1), "overlap_frac_maxabs": ncm / max(nl, 1),
               "episodes_with_overlap": int(eps_any),
               "dmin_median": float(np.median(dmin)) if len(dmin) else None,
               "dmin_p10": float(np.percentile(dmin, 10)) if len(dmin) else None,
               "step_in_win_frac": float(in_win / len(R)), "step_progress_median": float(np.nanmedian(ps)),
               "frames_median": float(np.median([r["frames"] for r in R]))}
        Rw = [r for r in R if "w_n" in r]
        if Rw:
            wn, wc = sum(r["w_n"] for r in Rw), sum(r["w_close"] for r in Rw)
            arr = np.array([r["w_arrive"] for r in Rw])
            res.update({"wait_overlap_frac": wc / max(wn, 1), "wait_dmin_min": min(r["w_dmin"] for r in Rw),
                        "wait_dmin_median": float(np.median([r["w_dmin"] for r in Rw])),
                        "waited_frac": float(np.mean([r["w_waited"] for r in Rw])),
                        "arrive_jaw_p5_p50_p95": np.percentile(arr, [5, 50, 95]).round(1).tolist()})
        Rr = [r for r in R if "r_d6" in r]
        if Rr:
            d6, da = np.array([r["r_d6"] for r in Rr]), np.array([r["r_darm"] for r in Rr])
            res.update({"rise_d6_median": float(np.median(d6)), "rise_d6_min": float(d6.min()),
                        "rise_arm_median": float(np.median(da)), "rise_arm_min": float(da.min()),
                        "rise_arm_under_tol": int((da < args.tol).sum()), "rise_episodes": len(Rr)})
        out[name] = res
        print(f"  {name:>9}: {len(R):5d} eps | lift-end frames within {args.tol:g} of a pre-grasp frame: "
              f"{nc}/{nl} = {100 * res['overlap_frac']:.1f}% (max-abs {100 * res['overlap_frac_maxabs']:.1f}%, "
              f"episodes {eps_any}) | min dist median "
              f"{res['dmin_median']:.1f}, p10 {res['dmin_p10']:.1f} | step {args.step} progress in "
              f"{args.win[0]}-{args.win[1]}: {100 * res['step_in_win_frac']:.0f}% (median {res['step_progress_median']:.2f})"
              f" | frames median {res['frames_median']:.0f}")
        if Rw:
            print(f"  {'':>9}  whole lift vs open_max wait frames within {args.tol:g}: {wc}/{wn} = "
                  f"{100 * res['wait_overlap_frac']:.1f}% (min dist median {res['wait_dmin_median']:.1f}, min "
                  f"{res['wait_dmin_min']:.1f}) | had to wait for the jaw: {100 * res['waited_frac']:.0f}% | jaw on arrival "
                  f"p5/p50/p95 {' / '.join(f'{v:.1f}' for v in res['arrive_jaw_p5_p50_p95'])}")
        if Rr:
            print(f"  {'':>9}  rise (jaw closed, empty) vs whole held lift: 6 joints median {res['rise_d6_median']:.1f} min "
                  f"{res['rise_d6_min']:.1f} | arm only median {res['rise_arm_median']:.1f} min {res['rise_arm_min']:.1f} "
                  f"| episodes with arm only < {args.tol:g}: {res['rise_arm_under_tol']}/{len(Rr)}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
