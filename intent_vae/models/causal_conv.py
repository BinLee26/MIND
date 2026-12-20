"""Causal 1D convolutional encoder E_phi and decoder D_psi for the Intent VAE (Section 3.2)."""
import torch
import torch.nn as nn

from intent_vae.models.causal_resnet import CausalResNet1D


class CausalConv1d(nn.Module):
    """Left-padded 1D convolution guaranteeing zero future information leakage."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation + (1 - stride)
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
        )

    def forward(self, x):
        x = nn.functional.pad(x, (self.pad, 0))
        return self.conv(x)


class CausalConvEncoder(nn.Module):
    """Causal 1D CNN encoder E_phi mapping (B, 358, T) -> (z, mu, logvar) of shape (B, T/4, 32)."""

    def __init__(
        self,
        input_dim: int = 358,
        hidden_size: int = 1024,
        down_t: int = 2,
        stride_t: int = 2,
        width: int = 1024,
        depth: int = 3,
        dilation_growth_rate: int = 3,
        activation: str = "relu",
        norm=None,
        latent_dim: int = 32,
        clip_range=None,
    ):
        super().__init__()
        self.clip_range = [-30, 20] if clip_range is None else clip_range
        self.proj = nn.Linear(width, latent_dim * 2)

        blocks = []
        filter_t = stride_t * 2

        blocks.append(CausalConv1d(input_dim, width, 3, 1, 1))
        blocks.append(nn.ReLU())

        for _ in range(down_t):
            block = nn.Sequential(
                CausalConv1d(width, width, filter_t, stride_t, 1),
                CausalResNet1D(width, depth, dilation_growth_rate, activation=activation, norm=norm),
            )
            blocks.append(block)
        blocks.append(CausalConv1d(width, hidden_size, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        x = self.model(x)
        x = x.transpose(1, 2)
        x = self.proj(x)
        mu, logvar = x.chunk(2, dim=2)
        logvar = torch.clamp(logvar, self.clip_range[0], self.clip_range[1])
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar


class CausalConvDecoder(nn.Module):
    """Causal 1D CNN decoder D_psi reconstructing (B, T/4, hidden_size) -> (B, 358, T)."""

    def __init__(
        self,
        output_dim: int = 358,
        hidden_size: int = 1024,
        down_t: int = 2,
        stride_t: int = 2,
        width: int = 1024,
        depth: int = 3,
        dilation_growth_rate: int = 3,
        activation: str = "relu",
        norm=None,
    ):
        super().__init__()
        blocks = []
        blocks.append(CausalConv1d(hidden_size, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        for _ in range(down_t):
            block = nn.Sequential(
                CausalResNet1D(width, depth, dilation_growth_rate, reverse_dilation=True, activation=activation, norm=norm),
                nn.Upsample(scale_factor=2, mode="nearest"),
                CausalConv1d(width, width, 3, 1, 1),
            )
            blocks.append(block)
        blocks.append(CausalConv1d(width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        blocks.append(CausalConv1d(width, output_dim, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, z):
        z = z.transpose(1, 2)
        return self.model(z)
