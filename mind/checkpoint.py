"""
Checkpoint loading and deterministic legacy state_dict key conversion for MIND.

Supports checkpoints saved by both:
  1. This repository (`MINDPolicy` / `MINDTransformer` / `MINDWorkspace`)
  2. Legacy `BinLee26/SDP` (`training.sdp.*` targets, DDP `module.` prefix, and
     legacy submodule names such as `global_obs_decoder`, `decoder`, `action_adapter`)
"""
import copy
import re

import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from mind.utils.normalizer import LinearNormalizer

LEGACY_TARGET_MAP = {
    "training.sdp.workspace_token_MoT_global_state.DiffusionPolicyWorkspace": "mind.workspace.MINDWorkspace",
    "training.sdp.workspace_token.DiffusionPolicyWorkspace": "mind.workspace.MINDWorkspace",
    "training.sdp.policy_token_state_tracking_action_cond_raw_obs_global_state.DiffusionPolicy": "mind.model.mind_policy.MINDPolicy",
    "training.sdp.modules_token_state_tracking_action_cond_raw_obs_global_state.TransformerForDiffusion": "mind.model.mind_transformer.MINDTransformer",
    "training.sdp.dataset_build.dataset_from_lmdb_sdp_clip_77token_state_tracking_action_cond_raw_obs_global_state.DiffusionPolicyDataset": "mind.data.lmdb_dataset.MINDLMDBDataset",
    "training.utils.ema_model.EMAModel": "mind.utils.ema_model.EMAModel",
    "mind.workspace.DiffusionPolicyWorkspace": "mind.workspace.MINDWorkspace",
    "mind.model.policy.DiffusionPolicy": "mind.model.mind_policy.MINDPolicy",
    "mind.model.transformer.TransformerForDiffusion": "mind.model.mind_transformer.MINDTransformer",
    "mind.data.lmdb_dataset.DiffusionPolicyDataset": "mind.data.lmdb_dataset.MINDLMDBDataset",
}

# Exact ordered prefix/key rules for mapping legacy TransformerForDiffusion keys -> MINDTransformer keys
_LEGACY_TRANSFORMER_EXACT_MAP = {
    "cond_pos_emb_recent4": "iip.history_pos_emb",
    "raw_cond_pos_emb_recent4": "adit.raw_history_pos_emb",
    "mask": "causal_mask",
}

_LEGACY_TRANSFORMER_PREFIX_MAP = [
    ("input_action_emb.", "adit.input_proj."),
    ("input_obs_emb.", "iip.input_proj."),
    ("input_global_obs_emb.", "hip.input_proj."),
    ("embed_text_global.", "text_global_proj."),
    ("embed_text_77token.", "text_token_proj."),
    ("obs_emb_recent4.", "iip.history_proj."),
    ("raw_obs_emb_recent4.", "adit.raw_history_proj."),
    ("sequence_pos_encoder_time.", "timestep_pos_encoder."),
    ("embed_timestep.", "timestep_embedder."),
    ("out_obs.", "iip.proj_head."),
    ("out_global_obs.", "hip.proj_head."),
    ("out_action.", "adit.out_proj."),
    ("action_adapter.sa_block.", "adit.block.self_attn."),
    ("action_adapter.obs_block.", "adit.block.raw_history_cross_attn."),
    ("action_adapter.pred_obs_block.", "adit.block.iip_cross_attn."),
    ("action_adapter.pred_global_obs_block.", "adit.block.hip_cross_attn."),
    ("action_adapter.text_77token_block.", "adit.block.text_cross_attn."),
    ("action_adapter.action_ffn.", "adit.block.ffn."),
]

_LEGACY_DECODER_BLOCK_RE = re.compile(r"^decoder\.(\d+)\.(y_sa_block|y_obs_block_recent|y_obs_block_global|y_text_77token_block|obs_ffn)\.(.*)$")
_LEGACY_DECODER_SUB_MAP = {
    "y_sa_block": "self_attn",
    "y_obs_block_recent": "history_cross_attn",
    "y_obs_block_global": "hip_cross_attn",
    "y_text_77token_block": "text_cross_attn",
    "obs_ffn": "ffn",
}

_LEGACY_GLOBAL_BLOCK_RE = re.compile(r"^global_obs_decoder\.(\d+)\.(y_sa_block|y_text_77token_block|obs_ffn)\.(.*)$")
_LEGACY_GLOBAL_SUB_MAP = {
    "y_sa_block": "self_attn",
    "y_text_77token_block": "text_cross_attn",
    "obs_ffn": "ffn",
}


def remap_legacy_targets(cfg: OmegaConf) -> OmegaConf:
    """Recursively remap legacy Hydra `_target_` paths to the canonical `mind.*` classes."""
    cfg = copy.deepcopy(cfg)

    def _remap(node):
        if OmegaConf.is_dict(node):
            if "_target_" in node and node["_target_"] in LEGACY_TARGET_MAP:
                with open_dict(node):
                    node["_target_"] = LEGACY_TARGET_MAP[node["_target_"]]
            for k in list(node.keys()):
                _remap(node[k])
        elif OmegaConf.is_list(node):
            for item in node:
                _remap(item)

    _remap(cfg)
    return cfg


def strip_ddp_prefix(state_dict: dict) -> dict:
    """Strip DDP `module.` prefix from state_dict keys if present."""
    return {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def _convert_transformer_key(key: str) -> str:
    """Convert a single `TransformerForDiffusion` parameter/buffer key to `MINDTransformer`."""
    if key in _LEGACY_TRANSFORMER_EXACT_MAP:
        return _LEGACY_TRANSFORMER_EXACT_MAP[key]

    m = _LEGACY_DECODER_BLOCK_RE.match(key)
    if m:
        idx, sub, rest = m.groups()
        return f"iip.blocks.{idx}.{_LEGACY_DECODER_SUB_MAP[sub]}.{rest}"

    m = _LEGACY_GLOBAL_BLOCK_RE.match(key)
    if m:
        idx, sub, rest = m.groups()
        return f"hip.blocks.{idx}.{_LEGACY_GLOBAL_SUB_MAP[sub]}.{rest}"

    for old_prefix, new_prefix in _LEGACY_TRANSFORMER_PREFIX_MAP:
        if key.startswith(old_prefix):
            return new_prefix + key[len(old_prefix) :]

    return key


def convert_legacy_mind_state_dict(state_dict: dict) -> dict:
    """
    Deterministically convert a legacy SDP `DiffusionPolicy` (or bare `TransformerForDiffusion`)
    state_dict into a `MINDPolicy` / `MINDTransformer` state_dict.

    New-format state_dicts pass through untouched without modifying any keys.
    """
    cleaned = strip_ddp_prefix(state_dict)
    converted = {}
    for k, v in cleaned.items():
        if k.startswith("model."):
            sub_k = k[len("model.") :]
            new_k = "model." + _convert_transformer_key(sub_k)
        elif k.startswith("normalizer."):
            new_k = k
        else:
            new_k = _convert_transformer_key(k)
        converted[new_k] = v
    return converted


def _build_placeholder_normalizer(obs_dim: int, raw_obs_dim: int, action_dim: int) -> LinearNormalizer:
    """Create a LinearNormalizer with the exact ParameterDict structure expected by state_dict."""
    normalizer = LinearNormalizer()
    normalizer.fit(
        data={
            "obs": np.zeros((2, obs_dim), dtype=np.float32),
            "raw_obs": np.zeros((2, raw_obs_dim), dtype=np.float32),
            "action": np.zeros((2, action_dim), dtype=np.float32),
        },
        mode="limits",
    )
    return normalizer


def load_mind_checkpoint(
    checkpoint_path: str,
    dummy_text_path: str = None,
    device: str = None,
    use_ema: bool = None,
    scheduler_type: str = None,
    num_inference_steps: int = None,
    guidance_scale: float = None,
):
    """
    Load a trained MINDPolicy from either a new MIND checkpoint or a legacy SDP checkpoint
    with `strict=True` weight verification and zero dependency on training datasets.
    """
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    with open(checkpoint_path, "rb") as f:
        payload = torch.load(f, map_location="cpu", pickle_module=dill)

    cfg = remap_legacy_targets(payload["cfg"])
    policy_cfg = copy.deepcopy(cfg.policy)

    if dummy_text_path is not None:
        with open_dict(policy_cfg):
            policy_cfg.dummy_text_path = dummy_text_path

    if scheduler_type is not None:
        with open_dict(policy_cfg.noise_scheduler):
            if scheduler_type.lower() == "ddim":
                policy_cfg.noise_scheduler._target_ = "diffusers.schedulers.scheduling_ddim.DDIMScheduler"
                if "variance_type" in policy_cfg.noise_scheduler:
                    del policy_cfg.noise_scheduler["variance_type"]
            elif scheduler_type.lower() == "ddpm":
                policy_cfg.noise_scheduler._target_ = "diffusers.schedulers.scheduling_ddpm.DDPMScheduler"

    policy = hydra.utils.instantiate(policy_cfg)
    normalizer = _build_placeholder_normalizer(
        obs_dim=policy.obs_dim,
        raw_obs_dim=policy.raw_obs_dim,
        action_dim=policy.action_dim,
    )
    policy.set_normalizer(normalizer)

    if use_ema is None:
        use_ema = bool(cfg.training.get("use_ema", True))

    state_key = "ema_model" if (use_ema and "ema_model" in payload["state_dicts"]) else "model"
    state_dict = convert_legacy_mind_state_dict(payload["state_dicts"][state_key])
    policy.load_state_dict(state_dict, strict=True)

    if num_inference_steps is not None:
        policy.num_inference_steps = int(num_inference_steps)
    if guidance_scale is not None:
        policy.guidance_scale = float(guidance_scale)

    policy.to(device)
    policy.eval()
    return policy
