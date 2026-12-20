"""Generate dummy_text.pkl for Classifier-Free Guidance (CFG) unconditional conditioning."""
import argparse
import os
import pickle

import numpy as np
import torch

from mind.utils.clip_wrapper import encode_text_tokens, load_clip, tokenize_with_mask


def parse_args():
    parser = argparse.ArgumentParser(description="Create null-prompt CLIP embedding pickle (dummy_text.pkl).")
    parser.add_argument("--output", type=str, default="data/dummy_text.pkl", help="Output path for dummy_text.pkl")
    parser.add_argument(
        "--prompt",
        type=str,
        default="This is a null prompt with no semantic meaning.",
        help="Null prompt text for unconditional CFG branch",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    clip_model = load_clip("ViT-L/14@336px", device=device)

    with torch.no_grad():
        text_tokens, tokens_mask = tokenize_with_mask(args.prompt, truncate=True)
        text_77token_features, text_global_features = encode_text_tokens(clip_model, text_tokens.to(device))

    idx_data = {
        "text_77tokens_features": text_77token_features.cpu().numpy().astype(np.float16),
        "text_global_features": text_global_features.cpu().numpy().astype(np.float16),
        "77tokens_mask_list": tokens_mask.cpu().numpy().astype(np.bool_),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(idx_data, f)

    print(f"Saved dummy text embeddings to {args.output}")


if __name__ == "__main__":
    main()
