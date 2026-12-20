"""
MINDPolicy — Unified Multi-Scale Intent Diffusion Policy for training and closed-loop inference.

Jointly trains HIP, IIP, and ADiT under a shared diffusion step k with equally weighted
clean-target MSE denoising losses, and runs classifier-free guided (CFG) sampling at test time.
"""
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import reduce

from mind.utils.normalizer import LinearNormalizer


class MINDPolicy(nn.Module):
    def __init__(
        self,
        model,
        noise_scheduler,
        dummy_text_path: str,
        guidance_scale: float = 3.5,
        **kwargs,
    ):
        super().__init__()

        self.model = model
        self.obs_dim = self.model.obs_dim
        self.raw_obs_dim = self.model.raw_obs_dim
        self.action_dim = self.model.action_dim
        self.T_obs = self.model.T_obs
        self.T_raw_obs = self.model.T_raw_obs
        self.T_action = self.model.T_action

        self.noise_scheduler = noise_scheduler
        self.num_inference_steps = self.noise_scheduler.config.num_train_timesteps
        self.guidance_scale = guidance_scale
        self.normalizer = None  # set by set_normalizer

        self.dummy_text_path = dummy_text_path
        with open(self.dummy_text_path, "rb") as f:
            self.dummy_text_data = pickle.load(f)

    @property
    def T_range(self):
        return self.T_obs + self.T_action - 1

    def get_optim_groups(self, weight_decay: float):
        return self.model.get_optim_groups(weight_decay)

    def create_dummy_text(self, text_global_feature: torch.Tensor):
        """Expand the null-prompt CLIP embeddings and key_padding_mask to match batch size."""
        bs = text_global_feature.shape[0]
        device = text_global_feature.device
        dtype = text_global_feature.dtype

        dummy_77token = torch.from_numpy(
            self.dummy_text_data["text_77tokens_features"]
        ).to(device=device, dtype=dtype)

        dummy_global = torch.from_numpy(
            self.dummy_text_data["text_global_features"]
        ).to(device=device, dtype=dtype)

        # Stored 77tokens_mask_list marks valid tokens as True; invert to PyTorch key_padding_mask (True = ignore)
        dummy_mask = ~torch.from_numpy(
            self.dummy_text_data["77tokens_mask_list"]
        ).to(device=device, dtype=torch.bool)

        if dummy_77token.dim() == 2:
            dummy_77token = dummy_77token.unsqueeze(0)
        dummy_77token_batch = dummy_77token.expand(bs, -1, -1)

        if dummy_global.dim() == 1:
            dummy_global = dummy_global.unsqueeze(0)
        dummy_global_batch = dummy_global.expand(bs, -1)

        if dummy_mask.dim() == 1:
            dummy_mask = dummy_mask.unsqueeze(0)
        dummy_mask_batch = dummy_mask.expand(bs, -1)

        return dummy_77token_batch, dummy_global_batch, dummy_mask_batch

    # ========= Closed-Loop Inference ============

    def classifier_free_sample(
        self,
        text_77token_feature: torch.Tensor,
        text_global_feature: torch.Tensor,
        text_77token_mask: torch.Tensor,
        cond_data: torch.Tensor,
        cond_mask: torch.Tensor,
        cond: torch.Tensor = None,
        raw_cond: torch.Tensor = None,
        guidance_scale: float = None,
    ) -> torch.Tensor:
        if guidance_scale is None:
            guidance_scale = self.guidance_scale

        model = self.model
        scheduler = self.noise_scheduler
        trajectory = torch.randn(
            size=cond_data.shape,
            dtype=cond_data.dtype,
            device=cond_data.device,
        )

        dummy_77token, dummy_global, dummy_mask = self.create_dummy_text(text_global_feature)

        scheduler.set_timesteps(self.num_inference_steps, device=cond_data.device)
        for t in scheduler.timesteps:
            trajectory[cond_mask] = cond_data[cond_mask]
            bs = trajectory.shape[0]
            time_step = t.expand(bs).to(device=trajectory.device, dtype=torch.long)

            act_t = trajectory[..., : self.action_dim]
            imm_t = trajectory[..., self.action_dim : self.action_dim + self.obs_dim]
            hol_t = trajectory[..., self.action_dim + self.obs_dim :]

            cond_act, cond_imm, cond_hol = model(
                act_t,
                imm_t,
                hol_t,
                text_77token_feature,
                text_global_feature,
                text_77token_mask,
                time_step,
                cond,
                raw_cond,
            )
            uncond_act, uncond_imm, uncond_hol = model(
                act_t,
                imm_t,
                hol_t,
                dummy_77token,
                dummy_global,
                dummy_mask,
                time_step,
                cond,
                raw_cond,
            )

            cond_output = torch.cat([cond_act, cond_imm, cond_hol], dim=-1)
            uncond_output = torch.cat([uncond_act, uncond_imm, uncond_hol], dim=-1)
            model_output = uncond_output + guidance_scale * (cond_output - uncond_output)

            trajectory = scheduler.step(model_output, t, trajectory).prev_sample

        trajectory[cond_mask] = cond_data[cond_mask]
        return trajectory

    def predict_action(
        self,
        obs_dict: dict,
        raw_obs_dict: dict,
        text_77token_feature: torch.Tensor,
        text_global_feature: torch.Tensor,
        text_77token_mask: torch.Tensor,
        guidance_scale: float = None,
    ) -> dict:
        """
        Args:
            obs_dict:            {"obs": (B, T_obs=4, obs_dim=32)} encoded state history Z_{hist,t}
            raw_obs_dict:        {"raw_obs": (B, T_raw_obs=16, raw_obs_dim=358)} raw state history H_t
            text_77token_feature:(B, 77, 768)
            text_global_feature: (B, 768)
            text_77token_mask:   (B, 77) bool key_padding_mask (True = padded)

        Returns:
            {"action": (B, T_action=4, action_dim=69)} unnormalized motor action chunk A_t.
        """
        assert "obs" in obs_dict, "obs_dict must contain 'obs'"
        assert "raw_obs" in raw_obs_dict, "raw_obs_dict must contain 'raw_obs'"
        assert obs_dict["obs"].shape[1:] == (self.T_obs, self.obs_dim), (
            f"Expected obs shape (*, {self.T_obs}, {self.obs_dim}), got {obs_dict['obs'].shape}"
        )
        assert raw_obs_dict["raw_obs"].shape[1:] == (self.T_raw_obs, self.raw_obs_dim), (
            f"Expected raw_obs shape (*, {self.T_raw_obs}, {self.raw_obs_dim}), got {raw_obs_dict['raw_obs'].shape}"
        )

        nobs = self.normalizer.normalize(obs_dict)["obs"]
        raw_nobs = self.normalizer.normalize(raw_obs_dict)["raw_obs"]
        B = nobs.shape[0]

        cond = nobs[:, : self.T_obs]
        raw_cond = raw_nobs[:, : self.T_raw_obs]
        shape = (B, self.T_action, self.action_dim + self.obs_dim + self.obs_dim)
        cond_data = torch.zeros(size=shape, device=nobs.device, dtype=nobs.dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        nsample_raw = self.classifier_free_sample(
            text_77token_feature,
            text_global_feature,
            text_77token_mask.bool(),
            cond_data,
            cond_mask,
            cond=cond,
            raw_cond=raw_cond,
            guidance_scale=guidance_scale,
        )

        nsample = nsample_raw[..., : self.action_dim]
        return self.normalizer.unnormalize({"action": nsample})

    # ========= Joint Diffusion Training ============

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer = normalizer

    def forward(self, epoch, batch):
        return self.compute_loss(epoch, batch)

    def mask_with_dummy(
        self,
        batch_text_77token_feature: torch.Tensor,
        batch_text_global_feature: torch.Tensor,
        batch_77tokens_mask: torch.Tensor,
        mask_prob: float = 0.1,
    ):
        """Randomly replace text embeddings with null-prompt embeddings for CFG training."""
        bs = batch_text_global_feature.shape[0]
        device = batch_text_global_feature.device

        dummy_77token_batch, dummy_global_batch, dummy_mask_batch = self.create_dummy_text(
            batch_text_global_feature
        )

        replace_mask = torch.bernoulli(mask_prob * torch.ones(bs, device=device)).bool()
        replace_mask_3d = replace_mask.view(bs, 1, 1)
        replace_mask_2d = replace_mask.view(bs, 1)

        mask_77token = torch.where(replace_mask_3d, dummy_77token_batch, batch_text_77token_feature)
        mask_global = torch.where(replace_mask_2d, dummy_global_batch, batch_text_global_feature)
        mask_mask = torch.where(replace_mask_2d, dummy_mask_batch, batch_77tokens_mask.bool())

        return mask_77token, mask_global, mask_mask

    def compute_loss(self, epoch, batch):
        nbatch = self.normalizer.normalize(
            {
                "obs": batch["obs"],
                "action": batch["action"],
                "raw_obs": batch["raw_obs"],
            }
        )
        latent_history = nbatch["obs"]
        action = nbatch["action"]
        raw_state_history = nbatch["raw_obs"]

        immediate_intent = self.normalizer.normalize({"obs": batch["pred_obs"]})["obs"]
        holistic_intent = self.normalizer.normalize({"obs": batch["pred_global_obs"]})["obs"]

        text_77token_masked, text_global_masked, text_mask_masked = self.mask_with_dummy(
            batch["text_77token_feature"],
            batch["text_global_feature"],
            batch["77tokens_mask"],
        )

        trajectory = torch.cat([action, immediate_intent, holistic_intent], dim=2)
        target_action = trajectory[..., : self.action_dim]
        target_immediate = trajectory[..., self.action_dim : self.action_dim + self.obs_dim]
        target_holistic = trajectory[..., self.action_dim + self.obs_dim :]

        noise_action = torch.randn_like(target_action)
        noise_immediate = torch.randn_like(target_immediate)
        noise_holistic = torch.randn_like(target_holistic)

        B = trajectory.shape[0]
        K = self.noise_scheduler.config.num_train_timesteps
        timesteps = torch.randint(0, K, (B,), device=trajectory.device).long()

        noisy_action = self.noise_scheduler.add_noise(target_action, noise_action, timesteps)
        noisy_immediate = self.noise_scheduler.add_noise(target_immediate, noise_immediate, timesteps)
        noisy_holistic = self.noise_scheduler.add_noise(target_holistic, noise_holistic, timesteps)

        pred_action, pred_immediate, pred_holistic = self.model(
            noisy_action,
            noisy_immediate,
            noisy_holistic,
            text_77token_masked,
            text_global_masked,
            text_mask_masked,
            timesteps,
            latent_history,
            raw_state_history,
        )

        loss_action = reduce(F.mse_loss(pred_action, target_action, reduction="none"), "b ... -> b (...)", "mean").mean()
        loss_immediate = reduce(F.mse_loss(pred_immediate, target_immediate, reduction="none"), "b ... -> b (...)", "mean").mean()
        loss_holistic = reduce(F.mse_loss(pred_holistic, target_holistic, reduction="none"), "b ... -> b (...)", "mean").mean()

        loss_total = loss_action + loss_immediate + loss_holistic
        return loss_action, loss_immediate, loss_holistic, loss_total
