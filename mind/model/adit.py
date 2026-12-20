"""
Action Diffusion Transformer (ADiT) — Section 3.4, Eq. (6) of MIND:
    A_hat_t = M_A(A_t^(k), k, c, H_t, F_H, F_{I,t})
"""
import torch
import torch.nn as nn

from mind.model.blocks import (
    AdaLNCrossAttention,
    AdaLNSelfAttention,
    FFN,
    FinalLayer,
    TextTokenCrossAttention,
    zero_module,
)


class ADiTBlock(nn.Module):
    """
    Weight-shared Action Diffusion Transformer block applied for `num_layers` refinement
    iterations: self-attn -> raw state history cross-attn -> text cross-attn
    -> IIP cross-attn -> HIP cross-attn -> FFN.
    """

    def __init__(
        self,
        latent_dim: int = 768,
        num_layers: int = 6,
        num_heads: int = 8,
        ff_size: int = 3072,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.self_attn = AdaLNSelfAttention(latent_dim, num_heads, dropout, latent_dim)
        self.raw_history_cross_attn = AdaLNCrossAttention(latent_dim, latent_dim, num_heads, dropout, latent_dim)
        self.iip_cross_attn = AdaLNCrossAttention(latent_dim, latent_dim, num_heads, dropout, latent_dim)
        self.hip_cross_attn = AdaLNCrossAttention(latent_dim, latent_dim, num_heads, dropout, latent_dim)
        self.text_cross_attn = TextTokenCrossAttention(latent_dim, latent_dim, num_heads, dropout, latent_dim)
        self.ffn = FFN(latent_dim, ff_size, latent_dim, dropout, latent_dim)

    def forward(
        self,
        h: torch.Tensor,
        immediate_features: torch.Tensor,
        holistic_features: torch.Tensor,
        time_emb: torch.Tensor,
        text_tokens: torch.Tensor,
        text_padding_mask=None,
        raw_history_tokens: torch.Tensor = None,
        attn_mask=None,
    ) -> torch.Tensor:
        for _ in range(self.num_layers):
            h = h + self.self_attn(h, time_emb, attn_mask=attn_mask)
            h = h + self.raw_history_cross_attn(h, raw_history_tokens, time_emb)
            h = h + self.text_cross_attn(h, text_tokens, time_emb, key_padding_mask=text_padding_mask)
            h = h + self.iip_cross_attn(h, immediate_features, time_emb)
            h = h + self.hip_cross_attn(h, holistic_features, time_emb)
            h = h + self.ffn(h, time_emb)
        return h


class ActionDiffusionTransformer(nn.Module):
    """
    Action Diffusion Transformer (M_A, Eq. 6).

    Applies dual-path history conditioning by attending directly to raw 16-frame
    humanoid state history H_t alongside multi-scale intent features (F_H, F_{I,t})
    and CLIP text tokens c to denoise executable 69-DoF action chunks A_t.
    """

    def __init__(
        self,
        action_dim: int = 69,
        raw_state_dim: int = 358,
        raw_history_len: int = 16,
        n_emb: int = 768,
        n_layer: int = 6,
        n_head: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(action_dim, n_emb)
        self.raw_history_proj = nn.Sequential(
            nn.Linear(raw_state_dim, 1024),
            nn.Mish(),
            nn.Linear(1024, n_emb),
        )
        self.raw_history_pos_emb = nn.Parameter(torch.zeros(1, raw_history_len, n_emb))
        self.block = ADiTBlock(
            latent_dim=n_emb,
            num_layers=n_layer,
            num_heads=n_head,
            ff_size=4 * n_emb,
            dropout=dropout,
        )
        self.out_proj = zero_module(FinalLayer(n_emb, action_dim))

    def forward(
        self,
        noisy_action: torch.Tensor,
        raw_state_history: torch.Tensor,
        immediate_features: torch.Tensor,
        holistic_features: torch.Tensor,
        pos_encoder: nn.Module,
        time_emb: torch.Tensor,
        text_tokens: torch.Tensor,
        text_padding_mask=None,
        attn_mask=None,
    ) -> torch.Tensor:
        raw_history_tokens = self.raw_history_proj(raw_state_history) + self.raw_history_pos_emb
        h = pos_encoder(self.input_proj(noisy_action))
        h = self.block(
            h,
            immediate_features,
            holistic_features,
            time_emb,
            text_tokens,
            text_padding_mask=text_padding_mask,
            raw_history_tokens=raw_history_tokens,
            attn_mask=attn_mask,
        )
        return self.out_proj(h)
