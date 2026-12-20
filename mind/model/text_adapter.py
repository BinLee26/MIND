"""Lightweight Text Adapter on top of frozen CLIP ViT-L/14@336px 77-token features (Section 3.3)."""
import torch
from torch import nn


class TextAdapter(nn.Module):
    """Shared Transformer encoder adapter producing conditioned text tokens c for HIP, IIP, and ADiT."""

    def __init__(
        self,
        n_layers: int = 2,
        d_model: int = 768,
        n_head: int = 8,
        ff_mult: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=ff_mult * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            enc_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, hidden_states: torch.Tensor, key_padding_mask=None) -> torch.Tensor:
        x = self.blocks(hidden_states, src_key_padding_mask=key_padding_mask)
        return self.norm(x)
