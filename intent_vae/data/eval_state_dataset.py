import codecs as cs
import random
from os.path import join as pjoin

import numpy as np
import torch
from torch.utils import data
from torch.utils.data._utils.collate import default_collate
from tqdm import tqdm


def collate_fn(batch):
    batch.sort(key=lambda x: x[1], reverse=True)
    return default_collate(batch)


class HumanoidStateEvalDataset(data.Dataset):
    """Evaluation dataset for the 358-dim Intent VAE."""

    def __init__(self, data_root: str, is_test: bool = True, unit_length: int = 4):
        self.max_length = 20
        self.pointer = 0
        self.is_test = is_test
        self.unit_length = unit_length
        self.data_root = data_root
        self.motion_dir = pjoin(self.data_root, "state")
        self.meta_dir = pjoin(self.data_root, "mean_std", "state")
        self.max_motion_length = 300

        split_file = pjoin(self.data_root, "split", "test.txt" if is_test else "val.txt")
        self.mean = np.load(pjoin(self.meta_dir, "Mean.npy"))
        self.std = np.load(pjoin(self.meta_dir, "Std.npy"))

        min_motion_len = 60  # 30 fps
        with cs.open(split_file, "r") as f:
            id_list = [line.strip() for line in f.readlines() if line.strip()]

        data_dict = {}
        new_name_list = []
        length_list = []
        for name in tqdm(id_list, desc="Loading Intent VAE eval states"):
            path = pjoin(self.motion_dir, f"{name}.npy")
            try:
                sample = np.load(path)
                if len(sample) < min_motion_len or len(sample) >= self.max_motion_length:
                    continue
                data_dict[name] = {"sample": sample, "length": len(sample)}
                new_name_list.append(name)
                length_list.append(len(sample))
            except Exception:
                continue

        name_list, length_list = zip(*sorted(zip(new_name_list, length_list), key=lambda x: x[1]))
        self.length_arr = np.array(length_list)
        self.data_dict = data_dict
        self.name_list = name_list
        self.reset_max_len(self.max_length)

    def reset_max_len(self, length):
        assert length <= self.max_motion_length
        self.pointer = int(np.searchsorted(self.length_arr, length))
        self.max_length = length

    def inv_transform(self, x):
        return x * self.std + self.mean

    def __len__(self):
        return len(self.data_dict) - self.pointer

    def __getitem__(self, item):
        idx = self.pointer + item
        name = self.name_list[idx]
        entry = self.data_dict[name]
        sample, s_length = entry["sample"], entry["length"]

        coin = np.random.choice(["single", "single", "double"]) if self.unit_length < 10 else "single"
        if coin == "double":
            s_length = (s_length // self.unit_length - 1) * self.unit_length
        else:
            s_length = (s_length // self.unit_length) * self.unit_length

        start = random.randint(0, len(sample) - s_length)
        sample = sample[start : start + s_length]
        sample = (sample - self.mean) / self.std

        if s_length < self.max_motion_length:
            pad = np.zeros((self.max_motion_length - s_length, sample.shape[1]), dtype=sample.dtype)
            sample = np.concatenate([sample, pad], axis=0)

        return sample, s_length


def create_eval_loader(
    data_root: str,
    is_test: bool = True,
    batch_size: int = 32,
    num_workers: int = 8,
    unit_length: int = 4,
    drop_last: bool = True,
):
    eval_set = HumanoidStateEvalDataset(data_root=data_root, is_test=is_test, unit_length=unit_length)
    return torch.utils.data.DataLoader(
        eval_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=drop_last,
    )
