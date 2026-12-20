"""
MINDTransformer — Unified Multi-Scale Intent Diffusion Backbone (Section 3.3 & 3.4).

Composes:
  1. TextAdapter                 (shared CLIP 77-token adapter -> c)
  2. HolisticIntentPredictor     (HIP: M_H, P_H -> F_H, Z_hat_H, Eq. 3)
  3. ImmediateIntentPredictor    (IIP: M_I, P_I -> F_{I,t}, Z_hat_{I,t}, Eq. 5)
  4. ActionDiffusionTransformer  (ADiT: M_A -> A_hat_t, Eq. 6)
"""
import logging
import torch
import torch.nn as nn

from mind.model.adit import ActionDiffusionTransformer
from mind.model.blocks import PositionalEncoding, TimestepEmbedder
from mind.model.hip import HolisticIntentPredictor
from mind.model.iip import ImmediateIntentPredictor
from mind.model.text_adapter import TextAdapter

logger = logging.getLogger(__name__)


class MINDTransformer(nn.Module):
    def __init__(
        self,
        action_dim: int = 69,
        horizon: int = 8,
        T_obs: int = 4,
        T_raw_obs: int = 16,
        T_action: int = 4,
        obs_dim: int = 32,
        raw_obs_dim: int = 358,
        n_layer: int = 6,
        n_head: int = 8,
        n_emb: int = 768,
        p_drop_attn: float = 0.1,
        training: bool = False,
        adapter_layers: int = 2,
        adapter_num_head: int = 8,
        clip_dim: int = 768,
    ) -> None:
        super().__init__()

        self.action_dim = action_dim
        self.horizon = horizon
        self.n_emb = n_emb
        self.T_obs = T_obs
        self.T_raw_obs = T_raw_obs
        self.T_action = T_action
        self.obs_dim = obs_dim
        self.raw_obs_dim = raw_obs_dim
        self.training = training

        # Shared text projections & Text Adapter (Section 3.3)
        self.text_global_proj = nn.Linear(clip_dim, n_emb)
        self.text_token_proj = nn.Linear(clip_dim, n_emb)
        self.text_adapter = TextAdapter(
            n_layers=adapter_layers,
            d_model=n_emb,
            n_head=adapter_num_head,
        )

        # Shared positional and diffusion timestep embeddings
        self.sequence_pos_encoder = PositionalEncoding(n_emb, dropout=0.0)
        self.timestep_pos_encoder = PositionalEncoding(n_emb, dropout=0.0)
        self.timestep_embedder = TimestepEmbedder(n_emb, self.timestep_pos_encoder)

        # 1. Holistic Intent Predictor (HIP, Eq. 3)
        self.hip = HolisticIntentPredictor(
            intent_dim=obs_dim,
            n_emb=n_emb,
            n_layer=n_layer,
            n_head=n_head,
            dropout=p_drop_attn,
        )

        # 2. Immediate Intent Predictor (IIP, Eq. 5)
        self.iip = ImmediateIntentPredictor(
            intent_dim=obs_dim,
            history_len=T_obs,
            n_emb=n_emb,
            n_layer=n_layer,
            n_head=n_head,
            dropout=p_drop_attn,
        )

        # 3. Action Diffusion Transformer (ADiT, Eq. 6)
        self.adit = ActionDiffusionTransformer(
            action_dim=action_dim,
            raw_state_dim=raw_obs_dim,
            raw_history_len=T_raw_obs,
            n_emb=n_emb,
            n_layer=n_layer,
            n_head=n_head,
            dropout=p_drop_attn,
        )

        # Causal attention mask for T_action tokens
        sz = self.T_action
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, float(0.0))
        self.register_buffer("causal_mask", mask)

        logger.info("MINDTransformer parameters: %e", sum(p.numel() for p in self.parameters()))

    def get_optim_groups(self, weight_decay: float):
        """Partition parameters into weight-decay and no-weight-decay AdamW groups."""
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, torch.nn.MultiheadAttention)
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)

        for mn, m in self.named_modules():
            for pn, _ in m.named_parameters():
                fpn = f"{mn}.{pn}" if mn else pn
                if pn.endswith("bias") or pn.startswith("bias"):
                    no_decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                    decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, blacklist_weight_modules):
                    no_decay.add(fpn)
                elif fpn in {"text_adapter.gate", "iip.history_pos_emb", "adit.raw_history_pos_emb"}:
                    no_decay.add(fpn)

        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, f"Parameters in both decay and no_decay: {inter_params}"
        assert len(param_dict.keys() - union_params) == 0, (
            f"Unassigned parameters: {param_dict.keys() - union_params}"
        )

        return [
            {"params": [param_dict[pn] for pn in sorted(decay)], "weight_decay": weight_decay},
            {"params": [param_dict[pn] for pn in sorted(no_decay)], "weight_decay": 0.0},
        ]

    def forward(
        self,
        action_sample: torch.Tensor,
        immediate_intent_sample: torch.Tensor,
        holistic_intent_sample: torch.Tensor,
        text_77token: torch.Tensor,
        text_global: torch.Tensor,
        text_77token_mask: torch.Tensor,
        timestep: torch.Tensor,
        latent_history: torch.Tensor,
        raw_state_history: torch.Tensor,
        **kwargs,
    ):
        """
        Args:
            action_sample:           A_t^(k)     (B, 4, 69)
            immediate_intent_sample: Z_{I,t}^(k) (B, 4, 32)
            holistic_intent_sample:  Z_H^(k)     (B, 4, 32)
            text_77token:            CLIP tokens (B, 77, 768)
            text_global:             CLIP EOS    (B, 768)
            text_77token_mask:       key_padding_mask (B, 77) bool (True = padded)
            timestep:                diffusion step k (B,) long
            latent_history:          Z_{hist,t}  (B, 4, 32)
            raw_state_history:       H_t         (B, 16, 358)

        Returns:
            pred_action:           A_hat_t     (B, 4, 69)
            pred_immediate_intent: Z_hat_{I,t} (B, 4, 32)
            pred_holistic_intent:  Z_hat_H     (B, 4, 32)
        """
        _ = self.text_global_proj(text_global)
        time_emb = self.timestep_embedder(timestep)

        # Shared text conditioning tokens c
        text_tokens = self.text_adapter(self.text_token_proj(text_77token), text_77token_mask)

        # 1. Holistic Intent Predictor (HIP, Eq. 3)
        holistic_features, pred_holistic_intent = self.hip(
            holistic_intent_sample,
            self.sequence_pos_encoder,
            time_emb,
            text_tokens,
            text_padding_mask=text_77token_mask,
            attn_mask=self.causal_mask,
        )

        # 2. Immediate Intent Predictor (IIP, Eq. 5)
        immediate_features, pred_immediate_intent = self.iip(
            immediate_intent_sample,
            latent_history,
            holistic_features,
            self.sequence_pos_encoder,
            time_emb,
            text_tokens,
            text_padding_mask=text_77token_mask,
            attn_mask=self.causal_mask,
        )

        # 3. Action Diffusion Transformer (ADiT, Eq. 6)
        pred_action = self.adit(
            action_sample,
            raw_state_history,
            immediate_features,
            holistic_features,
            self.sequence_pos_encoder,
            time_emb,
            text_tokens,
            text_padding_mask=text_77token_mask,
            attn_mask=self.causal_mask,
        )

        return pred_action, pred_immediate_intent, pred_holistic_intent
