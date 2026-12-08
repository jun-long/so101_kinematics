"""A hard test set: the layouts of the generation log where the IK planner (the teacher) failed at least
one pick (the cube did not end in the red zone). Same cubes, same camera (the job seed), so the policy
sees exactly the scene the teacher failed on.

    python scripts/make_hard_set.py                     # data/sim_pick_v3_gen_log.jsonl -> data/hard_layouts_v3.json
    python scripts/eval_pick_policy.py <model> --layouts data/hard_layouts_v3.json --out outputs/eval_pick/hard
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default=str(ROOT / "data" / "sim_pick_v3_gen_log.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "hard_layouts_v3.json"))
    args = ap.parse_args()
    hard = []
    for line in Path(args.log).read_text().splitlines():
        d = json.loads(line)
        failed = [s for s in d["segments"] if "ok" in s and not s["ok"]]
        if not failed:
            continue
        hard.append({"id": d["id"], "seed": d["seed"], "cubes": d["cubes"],
                     "teacher": {"all_placed": d["all_placed"], "cubes_placed": sum(z for _, z in d["final"]),
                                 "failed_picks": [{"pick": s["pick"], "true": s["true"], "detected": s["detected"],
                                                   "detect_err_mm": s["detect_err_mm"]} for s in failed]}})
    Path(args.out).write_text(json.dumps({"source": Path(args.log).name, "layouts": hard}, indent=1))
    n_c = sum(len(h["cubes"]) for h in hard)
    t_ok = sum(h["teacher"]["all_placed"] for h in hard)
    t_c = sum(h["teacher"]["cubes_placed"] for h in hard)
    print(f"{len(hard)} layouts ({n_c} cubes, {sum(len(h['teacher']['failed_picks']) for h in hard)} failed teacher picks); "
          f"teacher: {t_ok}/{len(hard)} layouts fully placed, {t_c}/{n_c} cubes -> {args.out}")


if __name__ == "__main__":
    main()
