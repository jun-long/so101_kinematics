"""Where did the real arm actually grasp? Joints read back on the real robot -> forward kinematics ->
grasp point, compared with the cube position (= the plan's grasp point).

    python scripts/ik_grasp_error.py ../outputs/real_run/<time> [more run folders ...]          # IK (run_real.py)
    python scripts/ik_grasp_error.py outputs/real_policy/<time> [...]                           # ACT (run_real_policy.py)

IK runs: pick<N>_traj.json "ticks" (scripts/run_real.py logs every command + the joints read back);
the grasp = the ticks of the "close" phase (+ its wait), where the arm stands still while the jaw closes.
ACT runs: seg<N>_traj.json "ticks"; the grasp = the tick where the gripper command has dropped to half
of its maximum (the jaw starts closing on the cube).

Per pick: cube (x, y), the grasp point error in base frame (dx, dy) and along / across the arm's reach
(radial = farther out, tangential > 0 = counter-clockwise from above = toward +y on the arm's right side),
the joint errors present - command at that moment, and the jaw reading after closing.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root: pickcube
from pickcube.config import load_config  # noqa: E402
from pickcube.kinematics import SO101  # noqa: E402
from pickcube.planner import JOINTS  # noqa: E402


def grasp_ticks_ik(ticks):
    return [t for t in ticks if t["phase"] in ("close", "close_wait")]


def grasp_ticks_act(ticks):
    g = np.array([t["cmd"][5] for t in ticks])
    imax = int(np.argmax(g[:int(len(ticks) * 0.6)]))
    ic = imax + int(np.argmax(g[imax:] < 0.5 * g[imax]))
    return ticks[ic:ic + 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders (outputs/real_run/<time> or outputs/real_policy/<time>)")
    ap.add_argument("--config", default=None, help="project.json (default: config/project.json); "
                    "its grasp_offset_tip_mm defines the grasp point")
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    kin = SO101(cfg)
    gp = lambda v: kin.grasp_point(dict(zip(JOINTS, v)))  # noqa: E731

    rows = []
    for run in map(Path, args.runs):
        log = json.loads((run / "log.json").read_text()) if (run / "log.json").exists() else {}
        if (run / "seg1_traj.json").exists() or "segments" in log:  # ACT
            items = [(f"seg{k}", s, run / f"seg{k}_traj.json", grasp_ticks_act)
                     for k, s in enumerate(log.get("segments", []), 1)]
        else:  # IK: the cube is stored in each pick<N>_traj.json
            items = [(f.stem.split("_")[0], None, f, grasp_ticks_ik)
                     for f in sorted(run.glob("pick*_traj.json"), key=lambda f: int(f.stem[4:].split("_")[0]))]
        for name, e, f, pick in items:
            if not f.exists():
                continue
            tj = json.loads(f.read_text())
            e = e or tj
            ticks = tj.get("ticks")
            if not ticks:
                print(f"{run.name} {name}: no 'ticks' (not executed, or a run from before the joint log)")
                continue
            sel = pick(ticks)
            if not sel:
                print(f"{run.name} {name}: never reached the close phase")
                continue
            q = np.median([t["q"] for t in sel], axis=0)
            cmd = np.median([t["cmd"] for t in sel], axis=0)
            cube = np.array(e["cube_xy"], float)
            p = gp(q)
            d = p[:2] - cube
            r = cube / np.linalg.norm(cube)
            rows.append(dict(run=run.name, name=name, cube=cube, yaw=e.get("cube_yaw"), d=d,
                             rad=float(d @ r), tan=float(d @ np.array([-r[1], r[0]])),
                             dq=q - cmd, grip=e.get("gripper_after_close")))
    if not rows:
        sys.exit("no picks with a joint log found")
    rows.sort(key=lambda r: np.degrees(np.arctan2(r["cube"][1], r["cube"][0])))
    print("grasp point - cube (mm); dq = present - command at the grasp (deg); sorted from the arm's right to its left")
    print(f"{'run':16s} {'pick':6s} {'cube (x, y)':>17s} {'yaw':>6s} | {'dx':>6s} {'dy':>6s} | {'radial':>6s} {'tang':>6s} | "
          + " ".join(f"{j[:6]:>6s}" for j in JOINTS[:5]) + " | jaw")
    for r in rows:
        print(f"{r['run']:16s} {r['name']:6s} ({r['cube'][0]:6.1f},{r['cube'][1]:7.1f}) {r['yaw'] if r['yaw'] is not None else float('nan'):6.1f} | "
              f"{r['d'][0]:+6.1f} {r['d'][1]:+6.1f} | {r['rad']:+6.1f} {r['tan']:+6.1f} | "
              + " ".join(f"{v:+6.1f}" for v in r["dq"][:5]) + f" | {r['grip'] if r['grip'] is not None else ''}")
    d = np.array([r["d"] for r in rows])
    print(f"mean dx {d[:, 0].mean():+.1f} dy {d[:, 1].mean():+.1f}  |  mean |error| {np.linalg.norm(d, axis=1).mean():.1f} mm  ({len(rows)} picks)")


if __name__ == "__main__":
    main()
