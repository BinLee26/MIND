"""Validation loop and checkpointing for Intent VAE."""
import logging
import os
import sys

import torch


def get_logger(out_dir: str):
    logger = logging.getLogger("IntentVAE")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    file_hdlr = logging.FileHandler(os.path.join(out_dir, "run.log"))
    file_hdlr.setFormatter(formatter)

    strm_hdlr = logging.StreamHandler(sys.stdout)
    strm_hdlr.setFormatter(formatter)

    logger.addHandler(file_hdlr)
    logger.addHandler(strm_hdlr)
    return logger


def calculate_mse(gt_states, pred_states):
    assert gt_states.shape == pred_states.shape, f"GT shape: {gt_states.shape}, pred shape: {pred_states.shape}"
    mse = torch.linalg.norm(pred_states - gt_states, dim=-1)
    return mse.mean(-1)


@torch.no_grad()
def evaluate_intent_vae(
    out_dir,
    val_loader,
    net,
    logger,
    writer,
    nb_iter,
    best_iter,
    best_mse,
    save=True,
    device=torch.device("cuda"),
    accelerator=None,
):
    net.eval()
    mse = torch.tensor(0.0, device=device)
    num_poses = torch.tensor(0, device=device)

    for sample, s_length in val_loader:
        sample = sample.to(device)
        bs = sample.shape[0]
        for i in range(bs):
            seq_len = int(s_length[i])
            sample_denorm = val_loader.dataset.inv_transform(sample[i : i + 1, :seq_len, :].detach().cpu().numpy())
            pred_sample, _, _ = net(sample[i : i + 1, :seq_len])

            if accelerator is None or accelerator.is_main_process:
                pred_denorm = val_loader.dataset.inv_transform(pred_sample.detach().cpu().numpy())
                sample_t = torch.from_numpy(sample_denorm).float().to(device)
                pred_t = torch.from_numpy(pred_denorm).float().to(device)
                mse += torch.sum(calculate_mse(sample_t.squeeze(0), pred_t.squeeze(0)))
                num_poses += sample_t.shape[0]

    if accelerator is not None:
        accelerator.wait_for_everyone()
        mse = accelerator.reduce(mse, reduction="sum")
        num_poses = accelerator.reduce(num_poses, reduction="sum")

    if accelerator is None or accelerator.is_main_process:
        mean_mse = (mse / torch.clamp(num_poses, min=1)).item()
        logger.info(f"--> Eval Iter {nb_iter}: val mse = {mean_mse:.5f}")
        writer.add_scalar("./val/recon_mse", mean_mse, nb_iter)

        if mean_mse < best_mse:
            logger.info(f"--> --> val mse improved from {best_mse:.5f} to {mean_mse:.5f}!")
            best_mse = mean_mse
            best_iter = nb_iter
            if save:
                torch.save({"net": net.state_dict()}, os.path.join(out_dir, "net_best_mse.pth"))
        if save:
            torch.save({"net": net.state_dict()}, os.path.join(out_dir, "net_last.pth"))

    net.train()
    return best_iter, best_mse, writer, logger
