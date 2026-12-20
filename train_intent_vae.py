"""
Train the Intent Variational Autoencoder (Section 3.2 of MIND):
  - Input:  358-dim humanoid state sequences (window_size = 16)
  - Latent: 32-dim causal intent tokens with 4x temporal downsampling (down_t=2, stride_t=2)

Usage:
    accelerate launch --num_processes 1 train_intent_vae.py --config configs/intent_vae.yaml
"""
import argparse
import json
import os
import warnings

import torch
import torch.optim as optim
import yaml
from accelerate import Accelerator
from torch.utils.tensorboard import SummaryWriter

from intent_vae.data.eval_state_dataset import create_eval_loader
from intent_vae.data.state_dataset import create_train_loader, cycle
from intent_vae.models.intent_vae import IntentVAE
from intent_vae.utils.evaluator import evaluate_intent_vae, get_logger
from intent_vae.utils.losses import IntentVAELoss

warnings.filterwarnings("ignore")


def get_args_parser():
    parser = argparse.ArgumentParser(
        description="Train Intent VAE (32-dim, ds=4, ws=16) for MIND.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default="configs/intent_vae.yaml", help="Path to YAML config")
    parser.add_argument("--data-root", type=str, default=None, help="Override data_root")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per-GPU batch size")
    parser.add_argument("--num-workers", type=int, default=None, help="Override dataloader workers")
    parser.add_argument("--window-size", type=int, default=None, help="Override window_size (16)")
    parser.add_argument("--total-iter", type=int, default=None, help="Override total training iterations")
    parser.add_argument("--warm-up-iter", type=int, default=None, help="Override warmup iterations")
    parser.add_argument("--lr", type=float, default=None, help="Override max learning rate")
    parser.add_argument("--lr-scheduler", nargs="+", type=int, default=None, help="Override MultiStepLR milestones")
    parser.add_argument("--gamma", type=float, default=None, help="Override LR decay factor")
    parser.add_argument("--weight-decay", type=float, default=None, help="Override AdamW weight decay")
    parser.add_argument("--pos-rot-loss", type=float, default=None, help="Override auxiliary pos+rot loss weight")
    parser.add_argument("--latent-dim", type=int, default=None, help="Override latent dimension (32)")
    parser.add_argument("--hidden-size", type=int, default=None, help="Override hidden conv width (1024)")
    parser.add_argument("--down-t", type=int, default=None, help="Override downsampling stages (2 -> ds=4)")
    parser.add_argument("--stride-t", type=int, default=None, help="Override stride per stage (2)")
    parser.add_argument("--depth", type=int, default=None, help="Override ResNet depth per stage (3)")
    parser.add_argument("--dilation-growth-rate", type=int, default=None, help="Override dilation growth rate (3)")
    parser.add_argument("--resume-pth", type=str, default=None, help="Optional checkpoint .pth to resume from")
    parser.add_argument("--out-dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--exp-name", type=str, default=None, help="Override experiment name")
    parser.add_argument("--print-iter", type=int, default=None, help="Override logging frequency")
    parser.add_argument("--eval-iter", type=int, default=None, help="Override eval & checkpoint frequency")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")

    cli = parser.parse_args()
    cfg = {}
    if cli.config and os.path.isfile(cli.config):
        with open(cli.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    defaults = {
        "data_root": "data/intent_vae_data",
        "state_dim": 358,
        "batch_size": 64,
        "num_workers": 8,
        "window_size": 16,
        "total_iter": 2000000,
        "warm_up_iter": 1000,
        "lr": 5e-5,
        "lr_scheduler": [1900000],
        "gamma": 0.05,
        "weight_decay": 0.0,
        "pos_rot_loss": 5.0,
        "latent_dim": 32,
        "hidden_size": 1024,
        "down_t": 2,
        "stride_t": 2,
        "depth": 3,
        "dilation_growth_rate": 3,
        "resume_pth": None,
        "out_dir": "outputs/intent_vae",
        "exp_name": "intent_vae_32dim_ws16_ds4",
        "print_iter": 100,
        "eval_iter": 2000,
        "seed": 123,
    }
    defaults.update(cfg)
    for k, v in vars(cli).items():
        if k != "config" and v is not None:
            defaults[k] = v

    return argparse.Namespace(**defaults)


def update_lr_warm_up(optimizer, nb_iter, warm_up_iter, lr):
    current_lr = lr * (nb_iter + 1) / (warm_up_iter + 1)
    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr
    return optimizer, current_lr


def main():
    args = get_args_parser()
    accelerator = Accelerator()
    comp_device = accelerator.device

    torch.manual_seed(args.seed)
    exp_dir = os.path.join(args.out_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    logger = get_logger(exp_dir)
    writer = SummaryWriter(exp_dir)
    if accelerator.is_main_process:
        logger.info(json.dumps(vars(args), indent=4, sort_keys=True))

    unit_length = 2 ** args.down_t
    train_loader = create_train_loader(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        window_size=args.window_size,
        unit_length=unit_length,
    )
    val_loader = create_eval_loader(
        data_root=args.data_root,
        is_test=True,
        batch_size=32,
        num_workers=args.num_workers,
        unit_length=unit_length,
    )

    net = IntentVAE(
        state_dim=args.state_dim,
        hidden_size=args.hidden_size,
        down_t=args.down_t,
        stride_t=args.stride_t,
        depth=args.depth,
        dilation_growth_rate=args.dilation_growth_rate,
        activation="relu",
        latent_dim=args.latent_dim,
        clip_range=[-30, 20],
    )

    if args.resume_pth:
        logger.info(f"Loading Intent VAE checkpoint from {args.resume_pth}")
        net.load_checkpoint(args.resume_pth, map_location="cpu", strict=True)

    net.train().to(comp_device)

    optimizer = optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.lr_scheduler, gamma=args.gamma)

    net, optimizer, train_loader, val_loader = accelerator.prepare(net, optimizer, train_loader, val_loader)
    train_loader_iter = cycle(train_loader)
    loss_fn = IntentVAELoss(state_dim=args.state_dim)

    # Warm-up
    avg_recons = avg_kl = avg_pos = avg_rot = 0.0
    for nb_iter in range(1, args.warm_up_iter):
        optimizer, current_lr = update_lr_warm_up(optimizer, nb_iter, args.warm_up_iter, args.lr)
        gt_motion = next(train_loader_iter).to(comp_device).float()

        pred_motion, mu, logvar = net(gt_motion)
        loss_motion = loss_fn(pred_motion, gt_motion)
        loss_kl = loss_fn.forward_kl(mu, logvar)
        loss_pos = loss_fn.forward_pos(pred_motion, gt_motion)
        loss_rot = loss_fn.forward_rot(pred_motion, gt_motion)
        loss = loss_motion + loss_kl + args.pos_rot_loss * (loss_pos + loss_rot)

        optimizer.zero_grad()
        accelerator.backward(loss)
        optimizer.step()

        avg_recons += loss_motion.item()
        avg_kl += loss_kl.item()
        avg_pos += loss_pos.item()
        avg_rot += loss_rot.item()

        if nb_iter % args.print_iter == 0:
            if accelerator.is_main_process:
                logger.info(
                    f"Warmup Iter {nb_iter}: lr={current_lr:.6f} "
                    f"Recons={avg_recons / args.print_iter:.5f} KL={avg_kl / args.print_iter:.5f} "
                    f"pos={avg_pos / args.print_iter:.5f} rot={avg_rot / args.print_iter:.5f}"
                )
            avg_recons = avg_kl = avg_pos = avg_rot = 0.0

    # Initial evaluation
    eval_model = accelerator.unwrap_model(net)
    best_iter, best_mse, writer, logger = evaluate_intent_vae(
        exp_dir, val_loader, eval_model, logger, writer, 0, best_iter=0, best_mse=1000.0, device=comp_device, accelerator=accelerator
    )

    # Main training loop
    avg_recons = avg_kl = avg_pos = avg_rot = 0.0
    for nb_iter in range(1, args.total_iter + 1):
        gt_motion = next(train_loader_iter).to(comp_device).float()
        pred_motion, mu, logvar = net(gt_motion)

        loss_motion = loss_fn(pred_motion, gt_motion)
        loss_kl = loss_fn.forward_kl(mu, logvar)
        loss_pos = loss_fn.forward_pos(pred_motion, gt_motion)
        loss_rot = loss_fn.forward_rot(pred_motion, gt_motion)
        loss = loss_motion + loss_kl + args.pos_rot_loss * (loss_pos + loss_rot)

        mean_mu = mu.mean()
        mean_sigma = torch.exp(0.5 * logvar).mean()

        optimizer.zero_grad()
        accelerator.backward(loss)
        optimizer.step()
        scheduler.step()

        avg_recons += loss_motion.item()
        avg_kl += loss_kl.item()
        avg_pos += loss_pos.item()
        avg_rot += loss_rot.item()

        if nb_iter % args.print_iter == 0:
            if accelerator.is_main_process:
                lr_now = optimizer.param_groups[0]["lr"]
                writer.add_scalar("./Train/Recon_loss", avg_recons / args.print_iter, nb_iter)
                writer.add_scalar("./Train/pos_loss", avg_pos / args.print_iter, nb_iter)
                writer.add_scalar("./Train/rot_loss", avg_rot / args.print_iter, nb_iter)
                writer.add_scalar("./Train/KL", avg_kl / args.print_iter, nb_iter)
                writer.add_scalar("./Train/LR", lr_now, nb_iter)
                writer.add_scalar("./latent/mu", mean_mu, nb_iter)
                writer.add_scalar("./latent/std", mean_sigma, nb_iter)
                logger.info(
                    f"Train Iter {nb_iter}: Recons={avg_recons / args.print_iter:.5f} "
                    f"KL={avg_kl / args.print_iter:.5f} mu={mean_mu:.4f} std={mean_sigma:.4f}"
                )
            avg_recons = avg_kl = avg_pos = avg_rot = 0.0

        if nb_iter % args.eval_iter == 0:
            eval_model = accelerator.unwrap_model(net)
            best_iter, best_mse, writer, logger = evaluate_intent_vae(
                exp_dir,
                val_loader,
                eval_model,
                logger,
                writer,
                nb_iter,
                best_iter,
                best_mse,
                device=comp_device,
                accelerator=accelerator,
            )

    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
