"""Shared diffusion transformer building blocks (AdaLN, attention, FFN, positional & timestep embeddings)."""
import numpy as np
import torch
from torch import nn


def zero_module(module: nn.Module) -> nn.Module:
    """Zero-initialize all parameters of a module and return it."""
    for p in module.parameters():
        p.detach().zero_()
    return module


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding buffer used for sequence tokens and diffusion timesteps."""

    def __init__(self, d_model: int, dropout: float = 0.0, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.shape[1], :].unsqueeze(0)
        return self.dropout(x)


class TimestepEmbedder(nn.Module):
    """Diffusion timestep embedding k -> emb(k)."""

    def __init__(self, latent_dim: int, sequence_pos_encoder: PositionalEncoding):
        super().__init__()
        self.latent_dim = latent_dim
        self.sequence_pos_encoder = sequence_pos_encoder

        self.time_embed = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim),
            nn.SiLU(),
            nn.Linear(self.latent_dim, self.latent_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.time_embed(self.sequence_pos_encoder.pe[timesteps])


class AdaLN(nn.Module):
    """Adaptive Layer Normalization conditioned on diffusion step embedding."""

    def __init__(self, latent_dim: int, embed_dim: int = None):
        super().__init__()
        if embed_dim is None:
            embed_dim = latent_dim
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            zero_module(nn.Linear(embed_dim, 2 * latent_dim, bias=True)),
        )
        self.norm = nn.LayerNorm(latent_dim, elementwise_affine=False, eps=1e-6)

    def forward(self, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        emb_out = self.emb_layers(emb)
        scale, shift = torch.chunk(emb_out, 2, dim=-1)
        return self.norm(h) * (1 + scale[:, None]) + shift[:, None]


class AdaLNSelfAttention(nn.Module):
    def __init__(self, latent_dim: int, num_head: int, dropout: float, embed_dim: int = None):
        super().__init__()
        self.num_head = num_head
        self.norm = AdaLN(latent_dim, embed_dim)
        self.attention = nn.MultiheadAttention(
            latent_dim,
            num_head,
            dropout=dropout,
            batch_first=True,
            add_zero_attn=True,
        )

    def forward(self, x: torch.Tensor, emb: torch.Tensor, attn_mask=None, key_padding_mask=None) -> torch.Tensor:
        x_norm = self.norm(x, emb)
        return self.attention(
            x_norm,
            x_norm,
            x_norm,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]


class AdaLNCrossAttention(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        xf_latent_dim: int,
        num_head: int,
        dropout: float,
        embed_dim: int = None,
    ):
        super().__init__()
        self.num_head = num_head
        self.norm = AdaLN(latent_dim, embed_dim)
        self.xf_norm = AdaLN(xf_latent_dim, embed_dim)
        self.attention = nn.MultiheadAttention(
            latent_dim,
            num_head,
            kdim=xf_latent_dim,
            vdim=xf_latent_dim,
            dropout=dropout,
            batch_first=True,
            add_zero_attn=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        xf: torch.Tensor,
        emb: torch.Tensor,
        attn_mask=None,
        key_padding_mask=None,
    ) -> torch.Tensor:
        x_norm = self.norm(x, emb)
        xf_norm = self.xf_norm(xf, emb)
        return self.attention(
            x_norm,
            xf_norm,
            xf_norm,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]


class TextTokenCrossAttention(nn.Module):
    """Cross-attention from diffusion tokens to CLIP Text Adapter token features c."""

    def __init__(
        self,
        latent_dim: int,
        xf_latent_dim: int,
        num_head: int,
        dropout: float,
        embed_dim: int = None,
    ):
        super().__init__()
        self.num_head = num_head
        self.norm = AdaLN(latent_dim, embed_dim)
        self.attention = nn.MultiheadAttention(
            latent_dim,
            num_head,
            kdim=xf_latent_dim,
            vdim=xf_latent_dim,
            dropout=dropout,
            batch_first=True,
            add_zero_attn=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        xf: torch.Tensor,
        emb: torch.Tensor,
        key_padding_mask=None,
    ) -> torch.Tensor:
        x_norm = self.norm(x, emb)
        return self.attention(
            x_norm,
            xf,
            xf,
            attn_mask=None,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]


class FFN(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        ffn_dim: int,
        out_dim: int,
        dropout: float,
        embed_dim: int = None,
    ):
        super().__init__()
        self.norm = AdaLN(latent_dim, embed_dim)
        self.linear1 = nn.Linear(latent_dim, ffn_dim, bias=True)
        self.linear2 = zero_module(nn.Linear(ffn_dim, out_dim, bias=True))
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, emb: torch.Tensor = None) -> torch.Tensor:
        x_norm = self.norm(x, emb) if emb is not None else x
        return self.linear2(self.dropout(self.activation(self.linear1(x_norm))))


class FinalLayer(nn.Module):
    """Zero-initialized linear projection head (P_H, P_I, or action output projection)."""

    def __init__(self, latent_dim: int, out_dim: int):
        super().__init__()
        self.linear = zero_module(nn.Linear(latent_dim, out_dim, bias=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)
