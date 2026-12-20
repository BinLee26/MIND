#!/usr/bin/env bash
# ==============================================================================
# Build MIND LMDB training dataset using a pretrained 32-dim, ds=4, ws=16 Intent VAE
#
# Usage:
#   TRAIN_PKL=data/raw/train_val_data.pkl \
#   TEXT_DIR=data/texts \
#   VAE_CKPT=checkpoints/intent_vae/net_last.pth \
#   bash scripts/build_lmdb.sh
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

TRAIN_PKL="${TRAIN_PKL:-data/raw/train_val_data.pkl}"
TEXT_DIR="${TEXT_DIR:-data/texts}"
VAE_CKPT="${VAE_CKPT:-checkpoints/intent_vae/net_last.pth}"
VAE_MEAN="${VAE_MEAN:-data/intent_vae_data/mean_std/state/Mean.npy}"
VAE_STD="${VAE_STD:-data/intent_vae_data/mean_std/state/Std.npy}"
OUTPUT_DIR="${OUTPUT_DIR:-data/lmdb_mind}"
BATCH_SIZE="${BATCH_SIZE:-512}"
DEVICE="${DEVICE:-cuda}"

for path in "${TRAIN_PKL}" "${VAE_CKPT}" "${VAE_MEAN}" "${VAE_STD}"; do
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: Required file not found: ${path}" >&2
    exit 1
  fi
done
if [[ ! -d "${TEXT_DIR}" ]]; then
  echo "ERROR: TEXT_DIR directory not found: ${TEXT_DIR}" >&2
  exit 1
fi

python3 mind/data/build_lmdb.py \
  --motion-path "${TRAIN_PKL}" \
  --text-dir "${TEXT_DIR}" \
  --vae-ckpt "${VAE_CKPT}" \
  --vae-mean "${VAE_MEAN}" \
  --vae-std "${VAE_STD}" \
  --output-dir "${OUTPUT_DIR}" \
  --obs-length 16 \
  --action-length 4 \
  --batch-size "${BATCH_SIZE}" \
  --device "${DEVICE}" "$@"
