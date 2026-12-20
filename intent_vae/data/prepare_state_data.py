"""Extract per-motion 358-dim state .npy files, split lists, and Mean/Std for Intent VAE."""
import argparse
import os
import pickle
from os.path import join as pjoin

import numpy as np
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare humanoid state data & Mean/Std for Intent VAE.")
    parser.add_argument("--train-pkl", type=str, required=True, help="Path to train_val_data.pkl")
    parser.add_argument("--test-pkl", type=str, default=None, help="Optional path to test_data.pkl")
    parser.add_argument("--output-dir", type=str, default="data/intent_vae_data", help="Output root directory")
    return parser.parse_args()


def dump_states(pkl_path: str, state_dir: str):
    with open(pkl_path, "rb") as f:
        motion_data = pickle.load(f)
    names = []
    for name, motion in tqdm(motion_data.items(), desc=f"Extracting states from {os.path.basename(pkl_path)}"):
        state = motion["obs"][:, :358].astype(np.float32)
        np.save(pjoin(state_dir, f"{name}.npy"), state)
        names.append(name)
    return names


def main():
    args = parse_args()
    state_dir = pjoin(args.output_dir, "state")
    split_dir = pjoin(args.output_dir, "split")
    meta_dir = pjoin(args.output_dir, "mean_std", "state")
    os.makedirs(state_dir, exist_ok=True)
    os.makedirs(split_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    train_names = dump_states(args.train_pkl, state_dir)
    with open(pjoin(split_dir, "train_val.txt"), "w", encoding="utf-8") as f:
        for name in train_names:
            print(name, file=f)

    if args.test_pkl:
        test_names = dump_states(args.test_pkl, state_dir)
    else:
        test_names = train_names[: min(256, len(train_names))]

    with open(pjoin(split_dir, "test.txt"), "w", encoding="utf-8") as f:
        for name in test_names:
            print(name, file=f)

    all_states = [np.load(pjoin(state_dir, f"{name}.npy")) for name in tqdm(train_names, desc="Computing Mean/Std")]
    stacked = np.concatenate(all_states, axis=0)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    np.save(pjoin(meta_dir, "Mean.npy"), mean)
    np.save(pjoin(meta_dir, "Std.npy"), std)
    print(f"Prepared {len(train_names)} train_val and {len(test_names)} test state sequences in {args.output_dir}")
    print(f"Saved Mean.npy and Std.npy (shape {mean.shape}) to {meta_dir}")


if __name__ == "__main__":
    main()
