"""Reconstruction, KL divergence, and auxiliary pose/rotation losses for Intent VAE (Eq. 1)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class IntentVAELoss(nn.Module):
    """Optimal-sigma VAE reconstruction + KL + body position/rotation auxiliary losses for 358-dim state."""

    def __init__(self, state_dim: int = 358):
        super().__init__()
        self.state_dim = state_dim

    def softclip(self, tensor, min_val):
        return min_val + F.softplus(tensor - min_val)

    def gaussian_nll(self, mu, log_sigma, x):
        return 0.5 * torch.pow((x - mu) / log_sigma.exp(), 2) + log_sigma + 0.5 * np.log(2 * np.pi)

    def forward(self, sample_pred, sample_gt):
        log_sigma = ((sample_gt[..., : self.state_dim] - sample_pred[..., : self.state_dim]) ** 2).mean(
            [0, 1, 2], keepdim=True
        ).sqrt().log()
        log_sigma = self.softclip(log_sigma, -6)
        return self.gaussian_nll(
            sample_pred[..., : self.state_dim], log_sigma, sample_gt[..., : self.state_dim]
        ).sum()

    def forward_kl(self, mu, logvar):
        loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=(1, 2))
        return loss.mean()

    def forward_pos(self, sample_pred, sample_gt):
        """Auxiliary loss over body position channels [..., :70]."""
        pos_log_sigma = ((sample_gt[..., :70] - sample_pred[..., :70]) ** 2).mean(
            [0, 1, 2], keepdim=True
        ).sqrt().log()
        pos_log_sigma = self.softclip(pos_log_sigma, -6)
        return self.gaussian_nll(sample_pred[..., :70], pos_log_sigma, sample_gt[..., :70]).sum()

    def forward_rot(self, sample_pred, sample_gt):
        """Auxiliary loss over body 6D rotation channels [..., 70:214]."""
        rot_log_sigma = ((sample_gt[..., 70:214] - sample_pred[..., 70:214]) ** 2).mean(
            [0, 1, 2], keepdim=True
        ).sqrt().log()
        rot_log_sigma = self.softclip(rot_log_sigma, -6)
        return self.gaussian_nll(sample_pred[..., 70:214], rot_log_sigma, sample_gt[..., 70:214]).sum()
