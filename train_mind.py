"""Entrypoint for training MIND (single-GPU or multi-GPU via torchrun)."""
import os
import pathlib
import sys

import dill
import hydra
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from mind.checkpoint import remap_legacy_targets

sys.stdout = open(sys.stdout.fileno(), mode="w", buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode="w", buffering=1)


def init_distributed_mode():
    """Initialize DDP when launched via torchrun; otherwise run cleanly on a single GPU/CPU."""
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1 and dist.is_available():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    return 0, 1


@hydra.main(
    version_base=None,
    config_path=os.path.join(str(pathlib.Path(__file__).parent), "configs"),
    config_name="train_mind",
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    rank, _ = init_distributed_mode()

    if cfg.training.resume:
        checkpoint_path = cfg.training.resume_path
        if not checkpoint_path or not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")

        with open(checkpoint_path, "rb") as f:
            payload = torch.load(f, map_location="cpu", pickle_module=dill)

        cfg_load = remap_legacy_targets(payload["cfg"])
        cfg_load.dataset = cfg.dataset
        cfg_load.policy.dummy_text_path = cfg.policy.dummy_text_path
        cfg_load.training.num_epochs = cfg.training.num_epochs
        cfg_load.training.save_checkpoint_every = cfg.training.save_checkpoint_every

        cls = hydra.utils.get_class(cfg_load._target_)
        workspace = cls(cfg_load)
        workspace.load_payload(payload)
        if rank == 0:
            print(
                f"[MIND] Resumed training from {checkpoint_path} "
                f"(epoch={workspace.epoch}, step={workspace.global_step})"
            )
    else:
        cls = hydra.utils.get_class(cfg._target_)
        workspace = cls(cfg)

    try:
        workspace.run()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
