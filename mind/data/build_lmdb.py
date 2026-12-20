"""
Build LMDB training dataset for MIND:
  - Raw state history H_t:     (16, 358)
  - Latent history Z_{hist,t}: (4, 32) encoded by frozen Intent VAE (ds=4, ws=16)
  - Immediate intent Z_{I,t}:  (4, 32) encoded from upcoming 16-frame future state window
  - Holistic intent Z_H:       (4, 32) encoded from 16 uniformly sampled sequence frames
  - Action chunk A_t:          (4, 69)
  - Text features:             CLIP ViT-L/14@336px 77-token & global embeddings
"""
import argparse
import os
import pickle
import random

import lmdb
import numpy as np
import torch
from tqdm import tqdm

from intent_vae.models.intent_vae import IntentVAE
from mind.utils.clip_wrapper import encode_text_tokens, load_clip, tokenize_with_mask


def set_seed(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Build LMDB training dataset for MIND.")
    parser.add_argument("--motion-path", type=str, required=True, help="Path to train_val_data.pkl")
    parser.add_argument("--text-dir", type=str, required=True, help="Directory of HumanML3D text .txt files")
    parser.add_argument("--vae-ckpt", type=str, required=True, help="Path to pretrained 32-dim Intent VAE checkpoint (.pth)")
    parser.add_argument("--vae-mean", type=str, required=True, help="Path to Intent VAE Mean.npy (shape 358)")
    parser.add_argument("--vae-std", type=str, required=True, help="Path to Intent VAE Std.npy (shape 358)")
    parser.add_argument("--output-dir", type=str, default="data/lmdb_mind", help="Output directory for LMDB and stats")
    parser.add_argument("--obs-length", type=int, default=16, help="Raw state history window size (16)")
    parser.add_argument("--action-length", type=int, default=4, help="Action chunk length (4)")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size for Intent VAE encoding")
    parser.add_argument("--map-size-gb", type=int, default=2000, help="LMDB virtual map_size in GB")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    obs_length = args.obs_length
    action_length = args.action_length

    # 1. Load frozen CLIP ViT-L/14@336px
    clip_model = load_clip("ViT-L/14@336px", device=device)

    # 2. Load frozen 32-dim, ds=4, ws=16 Intent VAE (supports both IntentVAE & legacy Causal_HumanTAE checkpoints)
    intent_vae = IntentVAE(
        state_dim=358,
        hidden_size=1024,
        down_t=2,
        stride_t=2,
        depth=3,
        dilation_growth_rate=3,
        activation="relu",
        latent_dim=32,
        clip_range=[-30, 20],
    )
    intent_vae.load_checkpoint(args.vae_ckpt, map_location="cpu", strict=True)
    intent_vae.eval().to(device)

    vae_mean_obs = torch.from_numpy(np.load(args.vae_mean)).float().to(device)
    vae_std_obs = torch.from_numpy(np.load(args.vae_std)).float().to(device)

    with open(args.motion_path, "rb") as f:
        motion_data = pickle.load(f)
    motion_names = list(motion_data.keys())

    state_save_dir = os.path.join(args.output_dir, "state")
    raw_state_save_dir = os.path.join(args.output_dir, "raw_state")
    action_save_dir = os.path.join(args.output_dir, "action")
    os.makedirs(state_save_dir, exist_ok=True)
    os.makedirs(raw_state_save_dir, exist_ok=True)
    os.makedirs(action_save_dir, exist_ok=True)

    map_size = int(args.map_size_gb * (1024 ** 3))
    motion_env = lmdb.open(os.path.join(args.output_dir, "motion.lmdb"), map_size=map_size)
    text_env = lmdb.open(os.path.join(args.output_dir, "text.lmdb"), map_size=map_size)

    file_idx = 0

    for motion_name_i in tqdm(motion_names, desc="Building MIND LMDB"):
        motion_i = motion_data[motion_name_i]

        # Encode text descriptions once per motion
        i_text_path = os.path.join(args.text_dir, f"{motion_name_i}.txt")
        with open(i_text_path, "r", encoding="utf-8") as f:
            lines = [s.partition("#")[0].strip() for s in f.readlines() if s.strip()]

        with torch.no_grad():
            text_tokens, tokens_mask = tokenize_with_mask(lines, truncate=True)
            text_77token_features, text_global_features = encode_text_tokens(
                clip_model, text_tokens.to(device)
            )

        text_data = {
            "text_77tokens_features": text_77token_features.cpu().numpy().astype(np.float16),
            "text_global_features": text_global_features.cpu().numpy().astype(np.float16),
            "mask": tokens_mask.cpu().numpy().astype(np.bool_),
        }
        txn = text_env.begin(write=True)
        txn.put(motion_name_i.encode(), pickle.dumps(text_data))
        txn.commit()

        # Slice state history, future immediate window, and global holistic window
        pad_width = ((obs_length - 1, obs_length - 1), (0, 0))
        motion_obs = np.pad(motion_i["obs"], pad_width, mode="edge").astype(np.float16)
        motion_action = np.pad(motion_i["clean_action"], pad_width, mode="edge").astype(np.float16)

        frame_num = motion_obs.shape[0]
        max_start_idx = frame_num - obs_length - obs_length
        if max_start_idx < 0:
            continue

        obs_all, actions_all, pred_obs_all, pred_global_obs_all = [], [], [], []
        idx_indices = np.linspace(0, frame_num - 1, obs_length, dtype=int)
        idx_pred_global_obs = motion_obs[idx_indices, :358].astype(np.float16)

        for idx in range(0, max_start_idx + 1):
            start_idx = idx
            end_obs_idx = start_idx + obs_length
            start_action_idx = end_obs_idx - 1
            end_action_idx = start_action_idx + action_length

            idx_obs = motion_obs[start_idx:end_obs_idx, :358]
            idx_action = motion_action[start_action_idx:end_action_idx, :]
            idx_pred_obs = motion_obs[end_obs_idx : end_obs_idx + obs_length, :358]

            obs_all.append(idx_obs.astype(np.float16))
            actions_all.append(idx_action.astype(np.float32))
            pred_obs_all.append(idx_pred_obs.astype(np.float16))
            pred_global_obs_all.append(idx_pred_global_obs)

        obs_all = np.stack(obs_all, axis=0)
        pred_all = np.stack(pred_obs_all, axis=0)
        pred_global_obs = np.stack(pred_global_obs_all, axis=0)

        num_samples = obs_all.shape[0]
        batch_size = min(args.batch_size, num_samples)

        txn = motion_env.begin(write=True)
        state_list, action_list, raw_state_list = [], [], []

        for i in range(0, num_samples, batch_size):
            batch_obs = torch.from_numpy(obs_all[i : i + batch_size]).float().to(device)
            batch_pred_obs = torch.from_numpy(pred_all[i : i + batch_size]).float().to(device)
            batch_pred_global = torch.from_numpy(pred_global_obs[i : i + batch_size]).float().to(device)

            batch_obs_norm = (batch_obs - vae_mean_obs) / vae_std_obs
            batch_pred_obs_norm = (batch_pred_obs - vae_mean_obs) / vae_std_obs
            batch_pred_global_norm = (batch_pred_global - vae_mean_obs) / vae_std_obs

            with torch.no_grad():
                # IntentVAE.encode returns (B, T_latent=4, latent_dim=32)
                batch_latent, _, _ = intent_vae.encode(batch_obs_norm)
                batch_pred_latent, _, _ = intent_vae.encode(batch_pred_obs_norm)
                batch_pred_global_latent, _, _ = intent_vae.encode(batch_pred_global_norm)

            batch_latent_np = batch_latent.cpu().numpy()
            batch_pred_latent_np = batch_pred_latent.cpu().numpy()
            batch_pred_global_np = batch_pred_global_latent.cpu().numpy()
            batch_obs_raw_np = batch_obs.cpu().numpy()

            for j in range(batch_latent_np.shape[0]):
                idx_global = i + j
                idx_action = actions_all[idx_global]
                idx_obs_latent = batch_latent_np[j]
                idx_raw_obs = batch_obs_raw_np[j]

                motion_data_dict = {
                    "obs": idx_obs_latent.astype(np.float16),
                    "raw_obs": idx_raw_obs.astype(np.float16),
                    "pred_obs": batch_pred_latent_np[j].astype(np.float16),
                    "pred_global_obs": batch_pred_global_np[j].astype(np.float16),
                    "action": idx_action.astype(np.float16),
                    "motion_id": motion_name_i,
                }
                txn.put(str(file_idx).encode(), pickle.dumps(motion_data_dict))
                file_idx += 1

                state_list.append(idx_obs_latent)
                action_list.append(idx_action)
                raw_state_list.append(idx_raw_obs)

        txn.commit()

        np.save(os.path.join(state_save_dir, f"state_min_{motion_name_i}.npy"), np.min(state_list, axis=0))
        np.save(os.path.join(state_save_dir, f"state_max_{motion_name_i}.npy"), np.max(state_list, axis=0))
        np.save(os.path.join(raw_state_save_dir, f"state_min_{motion_name_i}.npy"), np.min(raw_state_list, axis=0))
        np.save(os.path.join(raw_state_save_dir, f"state_max_{motion_name_i}.npy"), np.max(raw_state_list, axis=0))
        np.save(os.path.join(action_save_dir, f"action_min_{motion_name_i}.npy"), np.min(action_list, axis=0))
        np.save(os.path.join(action_save_dir, f"action_max_{motion_name_i}.npy"), np.max(action_list, axis=0))

    txn = motion_env.begin(write=True)
    txn.put(b"__len__", pickle.dumps(file_idx))
    txn.commit()
    print(f"Finished building MIND LMDB with {file_idx} samples at {args.output_dir}")


if __name__ == "__main__":
    main()
