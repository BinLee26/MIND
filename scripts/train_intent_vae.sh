#!/usr/bin/env bash
# ==============================================================================
# Train the Intent Variational Autoencoder (Section 3.2: 32-dim, ds=4, ws=16)
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 bash scripts/train_intent_vae.sh
#   CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 DATA_ROOT=data/intent_vae_data bash scripts/train_intent_vae.sh
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

NUM_GPUS="${NUM_GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-29501}"
CONFIG="${CONFIG:-configs/intent_vae.yaml}"
DATA_ROOT="${DATA_ROOT:-data/intent_vae_data}"
OUT_DIR="${OUT_DIR:-outputs/intent_vae}"
EXP_NAME="${EXP_NAME:-intent_vae_32dim_ws16_ds4}"
BATCH_SIZE="${BATCH_SIZE:-64}"
TOTAL_ITER="${TOTAL_ITER:-2000000}"

echo "[Intent VAE] Training 32-dim, ds=4, ws=16 Intent VAE on ${NUM_GPUS} GPU(s)"

accelerate launch \
  --num_processes "${NUM_GPUS}" \
  --main_process_port "${MASTER_PORT}" \
  train_intent_vae.py \
  --config "${CONFIG}" \
  --data-root "${DATA_ROOT}" \
  --batch-size "${BATCH_SIZE}" \
  --total-iter "${TOTAL_ITER}" \
  --out-dir "${OUT_DIR}" \
  --exp-name "${EXP_NAME}" "$@"
