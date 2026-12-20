#!/usr/bin/env bash
# ==============================================================================
# Prepare data for MIND:
#   1. Generate dummy_text.pkl (null-prompt CLIP embeddings for CFG)
#   2. Extract 358-dim humanoid state sequences & Mean/Std for Intent VAE
#   3. (Optional) Build LMDB dataset once a pretrained 32-dim Intent VAE is ready
#
# Usage:
#   TRAIN_PKL=data/raw/train_val_data.pkl \
#   TEST_PKL=data/raw/test_data.pkl \
#   TEXT_DIR=data/texts \
#   bash scripts/prepare_data.sh
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

TRAIN_PKL="${TRAIN_PKL:-data/raw/train_val_data.pkl}"
TEST_PKL="${TEST_PKL:-}"
TEXT_DIR="${TEXT_DIR:-data/texts}"
VAE_DATA_DIR="${VAE_DATA_DIR:-data/intent_vae_data}"
DUMMY_TEXT_PATH="${DUMMY_TEXT_PATH:-data/dummy_text.pkl}"
LMDB_OUT_DIR="${LMDB_OUT_DIR:-data/lmdb_mind}"
VAE_CKPT="${VAE_CKPT:-}"
DEVICE="${DEVICE:-cuda}"

echo "[1/3] Generating null-prompt CLIP embedding -> ${DUMMY_TEXT_PATH}"
python3 mind/data/create_dummy_text.py \
  --output "${DUMMY_TEXT_PATH}" \
  --device "${DEVICE}"

if [[ -f "${TRAIN_PKL}" ]]; then
  echo "[2/3] Preparing 358-dim Intent VAE data & Mean/Std -> ${VAE_DATA_DIR}"
  EXTRA_ARGS=()
  if [[ -n "${TEST_PKL}" && -f "${TEST_PKL}" ]]; then
    EXTRA_ARGS+=(--test-pkl "${TEST_PKL}")
  fi
  python3 intent_vae/data/prepare_state_data.py \
    --train-pkl "${TRAIN_PKL}" \
    --output-dir "${VAE_DATA_DIR}" \
    "${EXTRA_ARGS[@]}"
else
  echo "[2/3] Skipping Intent VAE data extraction (TRAIN_PKL not found: ${TRAIN_PKL})"
fi

if [[ -n "${VAE_CKPT}" ]]; then
  if [[ ! -f "${VAE_CKPT}" ]]; then
    echo "ERROR: VAE_CKPT not found: ${VAE_CKPT}" >&2
    exit 1
  fi
  echo "[3/3] Building MIND LMDB dataset -> ${LMDB_OUT_DIR}"
  python3 mind/data/build_lmdb.py \
    --motion-path "${TRAIN_PKL}" \
    --text-dir "${TEXT_DIR}" \
    --vae-ckpt "${VAE_CKPT}" \
    --vae-mean "${VAE_DATA_DIR}/mean_std/state/Mean.npy" \
    --vae-std "${VAE_DATA_DIR}/mean_std/state/Std.npy" \
    --output-dir "${LMDB_OUT_DIR}" \
    --obs-length 16 \
    --action-length 4 \
    --device "${DEVICE}"
else
  echo "[3/3] Skipping LMDB build (set VAE_CKPT=<path/to/net_last.pth> after training Intent VAE, or run scripts/build_lmdb.sh)"
fi

echo "Done."
