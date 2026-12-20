"""
Intent Variational Autoencoder (Section 3.2 of MIND).

Compresses 358-dim humanoid state sequences S_{t1:t2} into 32-dim causal intent
latents Z with 4x temporal downsampling (window_size=16 -> 4 latent tokens).
"""
import torch
import torch.nn as nn

from intent_vae.models.causal_conv import CausalConvDecoder, CausalConvEncoder


def convert_legacy_intent_vae_state_dict(state_dict: dict) -> dict:
    """
    Convert a legacy Causal_HumanTAE checkpoint (`tae.*` keys) to `IntentVAE` (`core.*` keys).
    Passes through already-converted `core.*` state_dicts unchanged.
    """
    converted = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        if k.startswith("tae."):
            k = "core." + k[len("tae.") :]
        converted[k] = v
    return converted


class IntentVAECore(nn.Module):
    """Core causal encoder/decoder pair (E_phi, D_psi) for 358-dim humanoid states."""

    def __init__(
        self,
        state_dim: int = 358,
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
        self.state_dim = state_dim
        self.latent_dim = latent_dim
        self.decode_proj = nn.Linear(latent_dim, width)
        self.encoder = CausalConvEncoder(
            input_dim=state_dim,
            hidden_size=hidden_size,
            down_t=down_t,
            stride_t=stride_t,
            width=width,
            depth=depth,
            dilation_growth_rate=dilation_growth_rate,
            activation=activation,
            norm=norm,
            latent_dim=latent_dim,
            clip_range=clip_range,
        )
        self.decoder = CausalConvDecoder(
            output_dim=state_dim,
            hidden_size=hidden_size,
            down_t=down_t,
            stride_t=stride_t,
            width=width,
            depth=depth,
            dilation_growth_rate=dilation_growth_rate,
            activation=activation,
            norm=norm,
        )

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, D) -> (B, D, T)
        return x.permute(0, 2, 1).float()

    def postprocess(self, x: torch.Tensor) -> torch.Tensor:
        # (B, D, T) -> (B, T, D)
        return x.permute(0, 2, 1)

    def encode(self, x: torch.Tensor):
        """Encode (B, T, 358) -> (z, mu, logvar), each of shape (B, T // 4, 32)."""
        x_in = self.preprocess(x)
        z, mu, logvar = self.encoder(x_in)
        return z, mu, logvar

    def forward(self, x: torch.Tensor):
        x_in = self.preprocess(x)
        z, mu, logvar = self.encoder(x_in)
        x_width = self.decode_proj(z)
        x_decoder = self.decoder(x_width)
        x_out = self.postprocess(x_decoder)
        return x_out, mu, logvar

    def forward_decoder(self, z: torch.Tensor) -> torch.Tensor:
        x_width = self.decode_proj(z)
        x_decoder = self.decoder(x_width)
        return self.postprocess(x_decoder)


class IntentVAE(nn.Module):
    """Top-level Intent Variational Autoencoder (Section 3.2)."""

    def __init__(
        self,
        state_dim: int = 358,
        hidden_size: int = 1024,
        down_t: int = 2,
        stride_t: int = 2,
        depth: int = 3,
        dilation_growth_rate: int = 3,
        activation: str = "relu",
        norm=None,
        latent_dim: int = 32,
        clip_range=None,
    ):
        super().__init__()
        self.core = IntentVAECore(
            state_dim=state_dim,
            hidden_size=hidden_size,
            down_t=down_t,
            stride_t=stride_t,
            width=hidden_size,
            depth=depth,
            dilation_growth_rate=dilation_growth_rate,
            activation=activation,
            norm=norm,
            latent_dim=latent_dim,
            clip_range=clip_range,
        )

    def encode(self, x: torch.Tensor):
        return self.core.encode(x)

    def forward(self, x: torch.Tensor):
        return self.core(x)

    def forward_decoder(self, z: torch.Tensor) -> torch.Tensor:
        return self.core.forward_decoder(z)

    def load_checkpoint(self, ckpt_path: str, map_location="cpu", strict: bool = True):
        """Load either a new `IntentVAE` (`core.*`) or legacy `Causal_HumanTAE` (`tae.*`) checkpoint."""
        ckpt = torch.load(ckpt_path, map_location=map_location)
        raw_sd = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
        sd = convert_legacy_intent_vae_state_dict(raw_sd)
        return self.load_state_dict(sd, strict=strict)
