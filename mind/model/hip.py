"""
Holistic Intent Predictor (HIP) — Section 3.3(b), Eq. (3) of MIND:
    F_H = M_H(Z_H^(k), k, c)
    Z_hat_H = P_H(F_H)
"""
import torch
import torch.nn as nn

from mind.model.blocks import (
    AdaLNSelfAttention,
    FFN,
    FinalLayer,
    TextTokenCrossAttention,
    zero_module,
)


class HIPBlock(nn.Module):
    """Single HIP transformer layer: temporal self-attention -> text cross-attention -> FFN."""

    def __init__(
        self,
        latent_dim: int = 768,
        num_heads: int = 8,
        ff_size: int = 3072,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = AdaLNSelfAttention(latent_dim, num_heads, dropout, latent_dim)
        self.text_cross_attn = TextTokenCrossAttention(latent_dim, latent_dim, num_heads, dropout, latent_dim)
        self.ffn = FFN(latent_dim, ff_size, latent_dim, dropout, latent_dim)

    def forward(
        self,
        h: torch.Tensor,
        time_emb: torch.Tensor,
        text_tokens: torch.Tensor,
        text_padding_mask=None,
        attn_mask=None,
    ) -> torch.Tensor:
        h = h + self.self_attn(h, time_emb, attn_mask=attn_mask)
        h = h + self.text_cross_attn(h, text_tokens, time_emb, key_padding_mask=text_padding_mask)
        h = h + self.ffn(h, time_emb)
        return h


class HolisticIntentPredictor(nn.Module):
    """
    Holistic Intent Predictor (M_H and projection head P_H, Eq. 3).

    Predicts sequence-level latent intent Z_H = E(S_{1:N}) from noisy Z_H^(k),
    diffusion step k, and text tokens c. Returns both rich guidance features F_H
    (for IIP & ADiT) and the projected intent prediction Z_hat_H (for supervision).
    """

    def __init__(
        self,
        intent_dim: int = 32,
        n_emb: int = 768,
        n_layer: int = 6,
        n_head: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(intent_dim, n_emb)
        self.blocks = nn.ModuleList(
            [
                HIPBlock(
                    latent_dim=n_emb,
                    num_heads=n_head,
                    ff_size=4 * n_emb,
                    dropout=dropout,
                )
                for _ in range(n_layer)
            ]
        )
        self.proj_head = zero_module(FinalLayer(n_emb, intent_dim))

    def forward(
        self,
        noisy_holistic_intent: torch.Tensor,
        pos_encoder: nn.Module,
        time_emb: torch.Tensor,
        text_tokens: torch.Tensor,
        text_padding_mask=None,
        attn_mask=None,
    ):
        h = pos_encoder(self.input_proj(noisy_holistic_intent))
        for block in self.blocks:
            h = block(h, time_emb, text_tokens, text_padding_mask=text_padding_mask, attn_mask=attn_mask)
        holistic_features = h
        pred_holistic_intent = self.proj_head(holistic_features)
        return holistic_features, pred_holistic_intent
