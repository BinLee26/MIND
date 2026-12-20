#!/usr/bin/env bash
# ==============================================================================
# One-click training for MIND (Text Adapter + HIP + IIP + ADiT)
#
# Single-GPU:
#   CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 bash scripts/train_mind.sh
# Multi-GPU (8x GPUs):
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NUM_GPUS=8 bash scripts/train_mind.sh
# Extra Hydra overrides can be appended directly, e.g.:
#   bash scripts/train_mind.sh dataloader.batch_size=256 training.num_epochs=100
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1

NUM_GPUS="${NUM_GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-2025}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/train_mind}"
LMDB_DIR="${LMDB_DIR:-data/lmdb_mind}"
DUMMY_TEXT_PATH="${DUMMY_TEXT_PATH:-data/dummy_text.pkl}"

HYDRA_ARGS=(
  "--config-name=train_mind"
  "dataset.motion_path=${LMDB_DIR}/motion.lmdb"
  "dataset.text_path=${LMDB_DIR}/text.lmdb"
  "dataset.obs_scale_path=${LMDB_DIR}/state"
  "dataset.raw_obs_scale_path=${LMDB_DIR}/raw_state"
  "dataset.action_scale_path=${LMDB_DIR}/action"
  "policy.dummy_text_path=${DUMMY_TEXT_PATH}"
  "hydra.run.dir=${OUTPUT_DIR}"
)

if [[ "${NUM_GPUS}" -gt 1 ]]; then
  echo "[MIND] Launching DDP training on ${NUM_GPUS} GPUs -> ${OUTPUT_DIR}"
  torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${MASTER_PORT}" \
    train_mind.py "${HYDRA_ARGS[@]}" "$@"
else
  echo "[MIND] Launching single-GPU training -> ${OUTPUT_DIR}"
  python3 train_mind.py "${HYDRA_ARGS[@]}" "$@"
fi
