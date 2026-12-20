"""LMDB dataset for MIND multi-scale intent diffusion training."""
import os
import pickle
import random

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset

from mind.utils.data import dict_apply
from mind.utils.normalizer import LinearNormalizer


class MINDLMDBDataset(Dataset):
    """LMDB dataset providing latent history Z_{hist,t}, raw history H_t, immediate/holistic intents, actions, and CLIP tokens."""

    def __init__(
        self,
        motion_path: str,
        text_path: str,
        obs_scale_path: str,
        raw_obs_scale_path: str,
        action_scale_path: str,
        obs_length: int = 4,
        action_length: int = 4,
    ):
        self.motion_env = lmdb.open(motion_path, readonly=True, lock=False)
        self.text_env = lmdb.open(text_path, readonly=True, lock=False)

        self.motion_txn = self.motion_env.begin()
        self.text_txn = self.text_env.begin()

        self.length = pickle.loads(self.motion_txn.get(b"__len__"))

        self.obs_path = obs_scale_path
        self.raw_obs_path = raw_obs_scale_path
        self.action_path = action_scale_path

        self.obs_length = obs_length
        self.action_length = action_length

        self.all_obs = []
        self.all_raw_obs = []
        self.all_action = []

    def get_normalizer(self) -> LinearNormalizer:
        obs_files = sorted(f for f in os.listdir(self.obs_path) if f.endswith(".npy"))
        raw_obs_files = sorted(f for f in os.listdir(self.raw_obs_path) if f.endswith(".npy"))
        action_files = sorted(f for f in os.listdir(self.action_path) if f.endswith(".npy"))

        self.all_obs = [np.load(os.path.join(self.obs_path, f)) for f in obs_files]
        self.all_raw_obs = [np.load(os.path.join(self.raw_obs_path, f)) for f in raw_obs_files]
        self.all_action = [np.load(os.path.join(self.action_path, f)) for f in action_files]

        data = {
            "obs": np.concatenate(self.all_obs, axis=0),
            "raw_obs": np.concatenate(self.all_raw_obs, axis=0),
            "action": np.concatenate(self.all_action, axis=0),
        }

        normalizer = LinearNormalizer()
        normalizer.fit(data=data, mode="limits")
        return normalizer

    def __len__(self) -> int:
        return int(self.length)

    def __getitem__(self, idx: int) -> dict:
        motion_byte = self.motion_txn.get(str(idx).encode())
        motion = pickle.loads(motion_byte)
        motion_id = motion["motion_id"]

        obs = motion["obs"]
        action = motion["action"]
        pred_obs = motion["pred_obs"][: self.action_length]
        raw_obs = motion["raw_obs"]
        pred_global_obs = motion["pred_global_obs"]

        text_byte = self.text_txn.get(motion_id.encode())
        text = pickle.loads(text_byte)

        num_texts = text["text_global_features"].shape[0]
        chosen_idx = random.randint(0, num_texts - 1)

        text_global = text["text_global_features"][chosen_idx]
        text_token = text["text_77tokens_features"][chosen_idx]
        text_mask = text["mask"][chosen_idx]
        padding_mask = ~text_mask

        data = {
            "obs": obs,
            "raw_obs": raw_obs,
            "pred_obs": pred_obs,
            "pred_global_obs": pred_global_obs,
            "action": action,
            "text_global_feature": text_global,
            "text_77token_feature": text_token,
            "77tokens_mask": padding_mask.astype(np.float16),
        }

        data = dict_apply(data, torch.from_numpy)
        data = dict_apply(data, lambda x: x.to(torch.float32))
        return data
