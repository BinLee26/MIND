"""Training workspace for MIND (single-GPU and multi-GPU DDP with EMA & TensorBoard)."""
import copy
import os
import pathlib
import random
import threading
from functools import partial

import dill
import hydra
import numpy as np
import torch
import torch.distributed as dist
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from mind.checkpoint import convert_legacy_mind_state_dict
from mind.utils.common import get_scheduler
from mind.utils.data import dict_apply
from mind.utils.ema_model import EMAModel


class MINDWorkspace:
    include_keys = ["global_step", "epoch"]

    def __init__(self, cfg: OmegaConf):
        if cfg.training.debug:
            cfg.dataloader.num_workers = 0

        self.cfg = cfg

        if dist.is_available() and dist.is_initialized():
            self.rank = dist.get_rank()
            self.local_rank = int(os.environ.get("LOCAL_RANK", self.rank))
            self.world_size = dist.get_world_size()
        else:
            self.rank = 0
            self.local_rank = 0
            self.world_size = 1

        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")

        seed = int(cfg.training.seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # Configure model and optimizer
        self.model = hydra.utils.instantiate(cfg.policy)
        optim_groups = self.model.get_optim_groups(weight_decay=cfg.optimizer.weight_decay)
        self.optimizer = torch.optim.AdamW(optim_groups, **cfg.optimizer)

        # Configure dataset and dataloader
        dataset = hydra.utils.instantiate(cfg.dataset)
        dl_kwargs = OmegaConf.to_container(cfg.dataloader, resolve=True)
        if self.world_size > 1:
            self.train_sampler = DistributedSampler(dataset, num_replicas=self.world_size, rank=self.rank)
            dl_kwargs["shuffle"] = False
            self.train_dataloader = DataLoader(dataset, sampler=self.train_sampler, **dl_kwargs)
        else:
            self.train_sampler = None
            self.train_dataloader = DataLoader(dataset, **dl_kwargs)

        normalizer = dataset.get_normalizer()
        self.model.set_normalizer(normalizer)
        self.ema_model = copy.deepcopy(self.model)
        self.ema_model.set_normalizer(normalizer)

        self.model.to(self.device)
        self.ema_model.to(self.device)

        self.global_step = 0
        self.epoch = 0

        if self.world_size > 1:
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=True,
            )
            self.ema_model = torch.nn.parallel.DistributedDataParallel(
                self.ema_model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=True,
            )

    @property
    def output_dir(self):
        return HydraConfig.get().runtime.output_dir

    @classmethod
    def create_from_checkpoint(cls, path, **kwargs):
        with open(path, "rb") as f:
            payload = torch.load(f, map_location="cpu", pickle_module=dill)
        instance = cls(payload["cfg"])
        instance.load_payload(payload=payload, **kwargs)
        return instance

    def get_checkpoint_path(self, tag="latest"):
        return pathlib.Path(self.output_dir).joinpath("checkpoints", f"{tag}.ckpt")

    def save_checkpoint(self, path=None, tag="latest", use_thread=True):
        def _copy_to_cpu(x):
            if isinstance(x, torch.Tensor):
                return x.detach().to("cpu")
            elif isinstance(x, dict):
                return {k: _copy_to_cpu(v) for k, v in x.items()}
            elif isinstance(x, list):
                return [_copy_to_cpu(k) for k in x]
            return copy.deepcopy(x)

        path = self.get_checkpoint_path(tag=tag) if path is None else pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cfg": self.cfg,
            "state_dicts": {},
            "pickles": {
                "global_step": self.global_step,
                "epoch": self.epoch,
            },
        }
        for key, value in self.__dict__.items():
            if hasattr(value, "state_dict") and hasattr(value, "load_state_dict"):
                sd = value.state_dict()
                payload["state_dicts"][key] = _copy_to_cpu(sd) if use_thread else sd

        def _write():
            with path.open("wb") as f:
                torch.save(payload, f, pickle_module=dill)

        if use_thread:
            self._saving_thread = threading.Thread(target=_write)
            self._saving_thread.start()
        else:
            _write()

        return str(path.absolute())

    def load_payload(self, payload, **kwargs):
        for key, value in payload["state_dicts"].items():
            if key not in self.__dict__:
                continue
            target = self.__dict__[key]
            if isinstance(target, torch.nn.parallel.DistributedDataParallel):
                sd = convert_legacy_mind_state_dict(value)
                target.module.load_state_dict(sd, **kwargs)
            elif isinstance(target, torch.nn.Module):
                sd = convert_legacy_mind_state_dict(value)
                target.load_state_dict(sd, **kwargs)
            else:
                target.load_state_dict(value)

        pickles = payload.get("pickles", {})
        self.global_step = int(pickles.get("global_step", self.global_step))
        self.epoch = int(pickles.get("epoch", self.epoch))

    def load_checkpoint(self, path=None, tag="latest", **kwargs):
        path = self.get_checkpoint_path(tag=tag) if path is None else pathlib.Path(path)
        with path.open("rb") as f:
            payload = torch.load(f, map_location="cpu", pickle_module=dill, **kwargs)
        self.load_payload(payload)
        return payload

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        load_loop = partial(
            tqdm,
            position=1,
            desc="Batch",
            leave=False,
            mininterval=cfg.training.tqdm_interval_sec,
            disable=(self.rank != 0),
        )

        if cfg.training.logging and self.rank == 0:
            self.tb_writer = SummaryWriter(log_dir=str(self.output_dir))

        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=len(self.train_dataloader) * cfg.training.num_epochs,
            last_epoch=self.global_step - 1,
        )

        if cfg.training.use_ema:
            ema: EMAModel = hydra.utils.instantiate(cfg.ema, model=self.ema_model)

        if cfg.training.debug:
            cfg.training.num_epochs = 2
            cfg.training.rollout_every = 1
            cfg.training.save_checkpoint_every = 1

        start_epoch = self.epoch
        for local_epoch_idx in range(start_epoch, cfg.training.num_epochs):
            total_losses = []
            action_losses = []
            immediate_losses = []
            holistic_losses = []

            if self.train_sampler is not None:
                self.train_sampler.set_epoch(local_epoch_idx)

            for batch in load_loop(self.train_dataloader):
                batch = dict_apply(batch, lambda x: x.to(self.device))
                loss_action, loss_immediate, loss_holistic, loss_total = self.model(self.epoch, batch)

                self.optimizer.zero_grad()
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                self.optimizer.step()
                lr_scheduler.step()
                if cfg.training.use_ema:
                    ema.step(self.model)

                total_loss_cpu = loss_total.item()
                action_loss_cpu = loss_action.item()
                immediate_loss_cpu = loss_immediate.item()
                holistic_loss_cpu = loss_holistic.item()

                total_losses.append(total_loss_cpu)
                action_losses.append(action_loss_cpu)
                immediate_losses.append(immediate_loss_cpu)
                holistic_losses.append(holistic_loss_cpu)

                self.global_step += 1
                if cfg.training.logging and self.rank == 0:
                    self.tb_writer.add_scalar("loss/total", total_loss_cpu, self.global_step)
                    self.tb_writer.add_scalar("loss/adit_action", action_loss_cpu, self.global_step)
                    self.tb_writer.add_scalar("loss/iip_immediate_intent", immediate_loss_cpu, self.global_step)
                    self.tb_writer.add_scalar("loss/hip_holistic_intent", holistic_loss_cpu, self.global_step)
                    self.tb_writer.add_scalar("train/lr", lr_scheduler.get_last_lr()[0], self.global_step)
                    self.tb_writer.add_scalar("train/epoch", self.epoch, self.global_step)

            self.epoch += 1
            self.post_step(
                cfg=cfg,
                total_losses=total_losses,
                action_losses=action_losses,
                immediate_losses=immediate_losses,
                holistic_losses=holistic_losses,
            )

    def post_step(self, cfg, total_losses, action_losses, immediate_losses, holistic_losses):
        if cfg.training.logging and self.rank == 0:
            self.tb_writer.add_scalar("epoch/total_loss", float(np.mean(total_losses)), self.epoch)
            self.tb_writer.add_scalar("epoch/adit_action_loss", float(np.mean(action_losses)), self.epoch)
            self.tb_writer.add_scalar("epoch/iip_immediate_intent_loss", float(np.mean(immediate_losses)), self.epoch)
            self.tb_writer.add_scalar("epoch/hip_holistic_intent_loss", float(np.mean(holistic_losses)), self.epoch)

        if (
            self.epoch % cfg.training.save_checkpoint_every == 0
            or self.epoch == cfg.training.num_epochs
        ) and self.rank == 0:
            self.save_checkpoint(tag=f"checkpoint_epoch_{self.epoch}")
