import codecs as cs
import random
from os.path import join as pjoin

import numpy as np
import torch
from torch.utils import data
from tqdm import tqdm


class HumanoidStateDataset(data.Dataset):
    """Training dataset for the 358-dim Intent VAE (window_size=16, ds=4)."""

    def __init__(self, data_root: str, window_size: int = 16, unit_length: int = 4, split: str = "train_val"):
        self.window_size = window_size
        self.unit_length = unit_length
        self.data_root = data_root
        self.sample_dir = pjoin(self.data_root, "state")
        self.meta_dir = pjoin(self.data_root, "mean_std", "state")
        split_file = pjoin(self.data_root, "split", f"{split}.txt")

        self.mean = np.load(pjoin(self.meta_dir, "Mean.npy"))
        self.std = np.load(pjoin(self.meta_dir, "Std.npy"))

        with cs.open(split_file, "r") as f:
            id_list = [line.strip() for line in f.readlines() if line.strip()]

        self.data = []
        self.lengths = []
        for name in tqdm(id_list, desc=f"Loading Intent VAE {split} states"):
            path = pjoin(self.sample_dir, f"{name}.npy")
            try:
                sample = np.load(path)
                if sample.shape[0] < self.window_size:
                    continue
                self.lengths.append(sample.shape[0] - self.window_size)
                self.data.append(sample)
            except Exception:
                continue

        print(f"Loaded {len(self.data)} humanoid state sequences for Intent VAE training.")

    def inv_transform(self, x):
        return x * self.std + self.mean

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        sample = self.data[item]
        idx = random.randint(0, len(sample) - self.window_size)
        sample = sample[idx : idx + self.window_size]
        return (sample - self.mean) / self.std


def create_train_loader(
    data_root: str,
    batch_size: int,
    num_workers: int = 8,
    window_size: int = 16,
    unit_length: int = 4,
    split: str = "train_val",
):
    train_set = HumanoidStateDataset(
        data_root=data_root,
        window_size=window_size,
        unit_length=unit_length,
        split=split,
    )
    return torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )


def cycle(iterable):
    while True:
        for x in iterable:
            yield x
