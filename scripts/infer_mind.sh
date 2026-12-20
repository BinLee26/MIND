#!/usr/bin/env bash
# ==============================================================================
# One-click closed-loop physics-based humanoid inference for MIND (Isaac Gym + PHC)
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 \
#   MIND_CKPT=checkpoints/mind/checkpoint_epoch_50.ckpt \
#   VAE_CKPT=checkpoints/intent_vae/net_last.pth \
#   MOTION_FILE=data/motions/test_standing.pkl \
#   TEXT_DIR=data/texts \
#   bash scripts/infer_mind.sh
#
# Optional overrides:
#   NUM_ENVS=256 HEADLESS=False GUIDANCE_SCALE=3.5 SCHEDULER_TYPE=ddim INFER_STEPS=50
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/phc:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1

MIND_CKPT="${MIND_CKPT:-checkpoints/mind/checkpoint_epoch_50.ckpt}"
VAE_CKPT="${VAE_CKPT:-checkpoints/intent_vae/net_last.pth}"
VAE_MEAN="${VAE_MEAN:-data/intent_vae_data/mean_std/state/Mean.npy}"
VAE_STD="${VAE_STD:-data/intent_vae_data/mean_std/state/Std.npy}"
DUMMY_TEXT_PATH="${DUMMY_TEXT_PATH:-data/dummy_text.pkl}"
MOTION_FILE="${MOTION_FILE:-data/motions/test_standing.pkl}"
TEXT_DIR="${TEXT_DIR:-data/texts}"
SAVE_PATH="${SAVE_PATH:-outputs/infer_results}"
EXP_NAME="${EXP_NAME:-mind_closed_loop}"
NUM_ENVS="${NUM_ENVS:-256}"
HEADLESS="${HEADLESS:-True}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-3.5}"
TEXT_LINE_INDEX="${TEXT_LINE_INDEX:-0}"

for path in "${MIND_CKPT}" "${VAE_CKPT}" "${VAE_MEAN}" "${VAE_STD}" "${DUMMY_TEXT_PATH}" "${MOTION_FILE}"; do
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: Required file not found: ${path}" >&2
    exit 1
  fi
done
if [[ ! -d "${TEXT_DIR}" ]]; then
  echo "ERROR: TEXT_DIR directory not found: ${TEXT_DIR}" >&2
  exit 1
fi

EXTRA_OVERRIDES=()
if [[ -n "${SCHEDULER_TYPE:-}" ]]; then
  EXTRA_OVERRIDES+=("learning.params.config.mind_infer.scheduler_type=${SCHEDULER_TYPE}")
fi
if [[ -n "${INFER_STEPS:-}" ]]; then
  EXTRA_OVERRIDES+=("learning.params.config.mind_infer.num_inference_steps=${INFER_STEPS}")
fi

echo "[MIND] Running closed-loop Isaac Gym inference (num_envs=${NUM_ENVS}, headless=${HEADLESS})"

python3 phc/run_hydra.py \
  learning=im_infer_mind \
  env=env_infer_mind \
  robot=smpl_humanoid_mind \
  epoch=-2 \
  test=True \
  im_eval=True \
  collect_dataset=True \
  env.add_action_noise=False \
  env.action_noise_std=0.0 \
  env.zero_out_far=False \
  robot.real_weight_porpotion_boxes=False \
  env.motion_file="${MOTION_FILE}" \
  env.num_envs="${NUM_ENVS}" \
  headless="${HEADLESS}" \
  learning.params.config.mind_infer.mind_checkpoint_path="${MIND_CKPT}" \
  learning.params.config.mind_infer.intent_vae_path="${VAE_CKPT}" \
  learning.params.config.mind_infer.intent_vae_mean_path="${VAE_MEAN}" \
  learning.params.config.mind_infer.intent_vae_std_path="${VAE_STD}" \
  learning.params.config.mind_infer.dummy_text_path="${DUMMY_TEXT_PATH}" \
  learning.params.config.mind_infer.text_path="${TEXT_DIR}" \
  learning.params.config.mind_infer.save_path="${SAVE_PATH}" \
  learning.params.config.mind_infer.exp_name="${EXP_NAME}" \
  learning.params.config.mind_infer.guidance_scale="${GUIDANCE_SCALE}" \
  learning.params.config.mind_infer.text_line_index="${TEXT_LINE_INDEX}" \
  "${EXTRA_OVERRIDES[@]}" "$@"
