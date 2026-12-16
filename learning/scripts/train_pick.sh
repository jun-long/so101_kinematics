#!/usr/bin/env bash
# Train ACT on a one-pick dataset (default data/sim_pick_v7). Needs only lerobot.
#
#   bash scripts/train_pick.sh                                  # 100k steps, batch 64, lr 1e-5 -> outputs/train/act_pick
#   STEPS=100000 BATCH=128 LR=1e-4 NAME=act_pick_lr1e-4 bash scripts/train_pick.sh
#   FK_LAMBDA=0.01 NAME=act_pick_v7_fk0.01 bash scripts/train_pick.sh   # + grasp / place point loss (mm)
#
# Runs scripts/train_act_fk.py (= lerobot-train + state_act/fk_loss.py): the grasp / place point distance
# (mm, forward kinematics) is always logged (grasp_mm / place_mm; eval: "eval_parts:" lines), and added
# to the loss with weight FK_LAMBDA (default 0 = the plain ACT loss).
#
# Every SAVE steps a checkpoint; every SAVE steps eval_loss on the held-out 10% of the episodes
# (log: outputs/train_<NAME>.log). Then, on a computer with MuJoCo + so101_kinematics:
#   python scripts/validate_checkpoints.py outputs/train/<NAME> --log outputs/train_<NAME>.log --trials 40
set -euo pipefail
cd "$(dirname "$0")/.."

STEPS=${STEPS:-100000}
BATCH=${BATCH:-64}
LR=${LR:-1e-5}
SAVE=${SAVE:-5000}
NAME=${NAME:-act_pick}
DATA=${DATA:-data/sim_pick_v7}
export FK_LAMBDA=${FK_LAMBDA:-0}
REPO=${REPO:-group1/$(basename "$DATA")}
DEVICE=${DEVICE:-cuda}

if [ -e "outputs/train/$NAME" ]; then
  echo "outputs/train/$NAME exists: pick another NAME=..., or delete it" >&2
  exit 1
fi
mkdir -p outputs

# ENV must be normalized: ACT's default mapping leaves observation.environment_state (mm values) raw.
python scripts/train_act_fk.py \
  --dataset.repo_id="$REPO" --dataset.root="$DATA" \
  --dataset.eval_split=0.1 --eval_steps="$SAVE" \
  --policy.type=act --policy.device="$DEVICE" --policy.push_to_hub=false \
  '--policy.normalization_mapping={"VISUAL": "MEAN_STD", "STATE": "MEAN_STD", "ENV": "MEAN_STD", "ACTION": "MEAN_STD"}' \
  --policy.optimizer_lr="$LR" \
  --batch_size="$BATCH" --steps="$STEPS" --save_freq="$SAVE" --log_freq=1000 \
  --output_dir="outputs/train/$NAME" --job_name="$NAME" 2>&1 | tee "outputs/train_$NAME.log"
