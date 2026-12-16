"""lerobot-train with the second loss of state_act/fk_loss.py (grasp / place point distance in mm).

    FK_LAMBDA=0    python scripts/train_act_fk.py <the usual lerobot-train arguments>   # baseline: logged only
    FK_LAMBDA=0.01 python scripts/train_act_fk.py ...                                   # added to the loss

scripts/train_pick.sh runs this (FK_LAMBDA, default 0). The FK uses the settings the dataset was made
with (<dataset.root>_project.json: grasp / held offsets) and the dataset's action / env statistics (the
same normalization lerobot applies). Options (environment): FK_LAMBDA, FK_RADIUS_MM (20), FK_Z_MAX_MM (40).
Checkpoints are plain ACT policies (eval_pick_policy.py etc. load them as before).
"""
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _arg(name):
    for i, a in enumerate(sys.argv):
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
        if a == f"--{name}" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


def main():
    from lerobot.scripts.lerobot_train import main as lerobot_main
    from lerobot.utils.utils import init_logging

    from state_act.fk_loss import install, load_stats  # (puts the repo root, pickcube, on the path)
    from pickcube.config import load_config

    root = Path(_arg("dataset.root") or sys.exit("--dataset.root is needed (the dataset's statistics)"))
    snap = root.parent / f"{root.name}_project.json"
    cfg = load_config(snap if snap.exists() else None)
    init_logging()
    install(cfg, load_stats(root), float(os.environ.get("FK_LAMBDA", "0")),
            float(os.environ.get("FK_RADIUS_MM", "20")), float(os.environ.get("FK_Z_MAX_MM", "40")))
    logging.info(f"fk_loss settings: {snap if snap.exists() else 'config/project.json'}")
    lerobot_main()


if __name__ == "__main__":
    main()
