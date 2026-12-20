"""
Standard openai/CLIP compatibility wrapper for MIND.

Provides:
  - load_clip(model_name="ViT-L/14@336px", device="cpu")
  - tokenize_with_mask(texts, context_length=77, truncate=True) -> (tokens, valid_mask)
  - encode_text_tokens(clip_model, text_tokens) -> (token_features [B, 77, D], global_features [B, D])

Works directly with unmodified upstream `openai/CLIP` (as well as patched forks
whose `clip.tokenize` / `encode_text` already return tuples).
"""
from typing import List, Tuple, Union
import torch
import clip


def load_clip(model_name: str = "ViT-L/14@336px", device: Union[str, torch.device] = "cpu"):
    """Load a frozen CLIP model in eval mode."""
    model, _ = clip.load(model_name, device=device, jit=False)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def tokenize_with_mask(
    texts: Union[str, List[str]],
    context_length: int = 77,
    truncate: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Tokenize text(s) and return (tokens, valid_token_mask).

    Returns:
        tokens:     LongTensor of shape (B, context_length)
        valid_mask: BoolTensor of shape (B, context_length), True for non-padding tokens
                    (tokens != 0). Invert (~valid_mask) for PyTorch MultiheadAttention
                    `key_padding_mask` where True marks padded positions.
    """
    out = clip.tokenize(texts, context_length=context_length, truncate=truncate)
    if isinstance(out, tuple):
        tokens, valid_mask = out
        return tokens, valid_mask.bool()
    tokens = out
    valid_mask = tokens != 0
    return tokens, valid_mask


@torch.no_grad()
def encode_text_tokens(
    clip_model,
    text_tokens: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract both per-token CLIP features and EOS global features from a CLIP model.

    Returns:
        text_77token_features: Tensor of shape (B, 77, clip_dim) (768 for ViT-L/14@336px)
        text_global_features:  Tensor of shape (B, clip_dim)
    """
    x = clip_model.token_embedding(text_tokens).type(clip_model.dtype)
    x = x + clip_model.positional_embedding.type(clip_model.dtype)
    x = x.permute(1, 0, 2)  # NLD -> LND
    x = clip_model.transformer(x)
    x = x.permute(1, 0, 2)  # LND -> NLD
    x = clip_model.ln_final(x).type(clip_model.dtype)

    eot_indices = text_tokens.argmax(dim=-1)
    global_features = x[torch.arange(x.shape[0], device=x.device), eot_indices] @ clip_model.text_projection
    return x, global_features
