"""
Immediate Intent Predictor (IIP) — Section 3.3(c), Eq. (4)–(5) of MIND:
    Z_{hist,t} = E(H_t),   Z_{I,t} = E(S_{t+1:t+L})
    F_{I,t}    = M_I(Z_{I,t}^(k), k, c, Z_{hist,t}, F_H)
    Z_hat_{I,t}= P_I(F_{I,t})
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


class IIPBlock(nn.Module):
    """Single IIP transformer layer: self-attn -> history cross-attn -> text cross-attn -> HIP cross-attn -> FFN."""

    def __init__(
        self,
        latent_dim: int = 768,
        num_heads: int = 8,
        ff_size: int = 3072,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = AdaLNSelfAttention(latent_dim, num_heads, dropout, latent_dim)
        self.history_cross_attn = AdaLNCrossAttention(latent_dim, latent_dim, num_heads, dropout, latent_dim)
        self.hip_cross_attn = AdaLNCrossAttention(latent_dim, latent_dim, num_heads, dropout, latent_dim)
        self.text_cross_attn = TextTokenCrossAttention(latent_dim, latent_dim, num_heads, dropout, latent_dim)
        self.ffn = FFN(latent_dim, ff_size, latent_dim, dropout, latent_dim)

    def forward(
        self,
        h: torch.Tensor,
        holistic_features: torch.Tensor,
        time_emb: torch.Tensor,
        text_tokens: torch.Tensor,
        text_padding_mask=None,
        history_tokens: torch.Tensor = None,
        attn_mask=None,
    ) -> torch.Tensor:
        h = h + self.self_attn(h, time_emb, attn_mask=attn_mask)
        h = h + self.history_cross_attn(h, history_tokens, time_emb)
        h = h + self.text_cross_attn(h, text_tokens, time_emb, key_padding_mask=text_padding_mask)
        h = h + self.hip_cross_attn(h, holistic_features, time_emb)
        h = h + self.ffn(h, time_emb)
        return h


class ImmediateIntentPredictor(nn.Module):
    """
    Immediate Intent Predictor (M_I and projection head P_I, Eq. 5).

    Conditions on encoded state history Z_{hist,t}, text tokens c, and holistic
    features F_H to resolve local phase ambiguity and predict short-horizon intent Z_{I,t}.
    """

    def __init__(
        self,
        intent_dim: int = 32,
        history_len: int = 4,
        n_emb: int = 768,
        n_layer: int = 6,
        n_head: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(intent_dim, n_emb)
        self.history_proj = nn.Sequential(
            nn.Linear(intent_dim, 1024),
            nn.Mish(),
            nn.Linear(1024, n_emb),
        )
        self.history_pos_emb = nn.Parameter(torch.zeros(1, history_len, n_emb))

        self.blocks = nn.ModuleList(
            [
                IIPBlock(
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
        noisy_immediate_intent: torch.Tensor,
        latent_history: torch.Tensor,
        holistic_features: torch.Tensor,
        pos_encoder: nn.Module,
        time_emb: torch.Tensor,
        text_tokens: torch.Tensor,
        text_padding_mask=None,
        attn_mask=None,
    ):
        history_tokens = self.history_proj(latent_history) + self.history_pos_emb
        h = pos_encoder(self.input_proj(noisy_immediate_intent))
        for block in self.blocks:
            h = block(
                h,
                holistic_features,
                time_emb,
                text_tokens,
                text_padding_mask=text_padding_mask,
                history_tokens=history_tokens,
                attn_mask=attn_mask,
            )
        immediate_features = h
        pred_immediate_intent = self.proj_head(immediate_features)
        return immediate_features, pred_immediate_intent
