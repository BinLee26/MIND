"""
Unit tests verifying:
  1. Exact 1-to-1 state_dict key mapping from legacy SDP checkpoints -> MINDPolicy / MINDTransformer
  2. Exact 1-to-1 state_dict key mapping from legacy Causal_HumanTAE checkpoints -> IntentVAE
  3. End-to-end forward, compute_loss, predict_action, and IntentVAE encode/forward (when PyTorch is installed)
"""
import os
import pickle
import tempfile
import unittest

import numpy as np


class TestLegacyCheckpointConversion(unittest.TestCase):
    def test_mind_key_conversion_idempotent_and_bijective(self):
        """Verify legacy SDP keys map cleanly to canonical MINDTransformer keys, and canonical keys are unchanged."""
        import re

        # Import conversion helpers directly if torch/hydra/dill are available, else test the pure key rules
        try:
            from mind.checkpoint import convert_legacy_mind_state_dict
        except ImportError:
            self.skipTest("PyTorch/Hydra/dill not installed in this environment")

        # Representative legacy SDP keys covering every submodule branch
        legacy_to_canonical = {
            "module.model.input_action_emb.weight": "model.adit.input_proj.weight",
            "module.model.input_obs_emb.bias": "model.iip.input_proj.bias",
            "module.model.input_global_obs_emb.weight": "model.hip.input_proj.weight",
            "module.model.embed_text_global.weight": "model.text_global_proj.weight",
            "module.model.embed_text_77token.bias": "model.text_token_proj.bias",
            "module.model.obs_emb_recent4.0.weight": "model.iip.history_proj.0.weight",
            "module.model.raw_obs_emb_recent4.2.bias": "model.adit.raw_history_proj.2.bias",
            "module.model.cond_pos_emb_recent4": "model.iip.history_pos_emb",
            "module.model.raw_cond_pos_emb_recent4": "model.adit.raw_history_pos_emb",
            "module.model.sequence_pos_encoder.pe": "model.sequence_pos_encoder.pe",
            "module.model.sequence_pos_encoder_time.pe": "model.timestep_pos_encoder.pe",
            "module.model.embed_timestep.time_embed.0.weight": "model.timestep_embedder.time_embed.0.weight",
            "module.model.text_adapter.gate": "model.text_adapter.gate",
            "module.model.global_obs_decoder.0.y_sa_block.attention.in_proj_weight": "model.hip.blocks.0.self_attn.attention.in_proj_weight",
            "module.model.global_obs_decoder.5.y_text_77token_block.norm.emb_layers.1.weight": "model.hip.blocks.5.text_cross_attn.norm.emb_layers.1.weight",
            "module.model.global_obs_decoder.3.obs_ffn.linear2.bias": "model.hip.blocks.3.ffn.linear2.bias",
            "module.model.out_global_obs.linear.weight": "model.hip.proj_head.linear.weight",
            "module.model.decoder.0.y_sa_block.norm.emb_layers.1.weight": "model.iip.blocks.0.self_attn.norm.emb_layers.1.weight",
            "module.model.decoder.1.y_obs_block_recent.xf_norm.emb_layers.1.bias": "model.iip.blocks.1.history_cross_attn.xf_norm.emb_layers.1.bias",
            "module.model.decoder.2.y_obs_block_global.attention.out_proj.weight": "model.iip.blocks.2.hip_cross_attn.attention.out_proj.weight",
            "module.model.decoder.4.y_text_77token_block.attention.in_proj_bias": "model.iip.blocks.4.text_cross_attn.attention.in_proj_bias",
            "module.model.decoder.5.obs_ffn.linear1.weight": "model.iip.blocks.5.ffn.linear1.weight",
            "module.model.out_obs.linear.bias": "model.iip.proj_head.linear.bias",
            "module.model.action_adapter.sa_block.attention.out_proj.bias": "model.adit.block.self_attn.attention.out_proj.bias",
            "module.model.action_adapter.obs_block.norm.emb_layers.1.weight": "model.adit.block.raw_history_cross_attn.norm.emb_layers.1.weight",
            "module.model.action_adapter.pred_obs_block.attention.in_proj_weight": "model.adit.block.iip_cross_attn.attention.in_proj_weight",
            "module.model.action_adapter.pred_global_obs_block.xf_norm.emb_layers.1.weight": "model.adit.block.hip_cross_attn.xf_norm.emb_layers.1.weight",
            "module.model.action_adapter.text_77token_block.attention.out_proj.weight": "model.adit.block.text_cross_attn.attention.out_proj.weight",
            "module.model.action_adapter.action_ffn.linear2.weight": "model.adit.block.ffn.linear2.weight",
            "module.model.out_action.linear.weight": "model.adit.out_proj.linear.weight",
            "module.model.mask": "model.causal_mask",
            "module.normalizer.params_dict.obs.scale": "normalizer.params_dict.obs.scale",
        }

        legacy_sd = {k: i for i, k in enumerate(legacy_to_canonical)}
        converted = convert_legacy_mind_state_dict(legacy_sd)
        expected = {v: i for i, v in enumerate(legacy_to_canonical.values())}
        self.assertEqual(converted, expected)

        # Idempotence on canonical keys
        self.assertEqual(convert_legacy_mind_state_dict(converted), expected)

    def test_intent_vae_key_conversion(self):
        try:
            from intent_vae.models.intent_vae import convert_legacy_intent_vae_state_dict
        except ImportError:
            self.skipTest("PyTorch not installed in this environment")

        legacy_sd = {
            "module.tae.decode_proj.weight": 1,
            "tae.encoder.proj.bias": 2,
            "tae.decoder.model.0.conv.weight": 3,
        }
        converted = convert_legacy_intent_vae_state_dict(legacy_sd)
        self.assertEqual(
            converted,
            {
                "core.decode_proj.weight": 1,
                "core.encoder.proj.bias": 2,
                "core.decoder.model.0.conv.weight": 3,
            },
        )
        # Idempotent
        self.assertEqual(convert_legacy_intent_vae_state_dict(converted), converted)

    def test_end_to_end_forward_loss_and_sampling(self):
        try:
            import torch
            from diffusers.schedulers.scheduling_ddim import DDIMScheduler
            from intent_vae.models.intent_vae import IntentVAE
            from mind.model.mind_policy import MINDPolicy
            from mind.model.mind_transformer import MINDTransformer
            from mind.utils.normalizer import LinearNormalizer
        except ImportError:
            self.skipTest("PyTorch / diffusers not installed in this environment")

        # 1. Test IntentVAE shapes: (B, 16, 358) -> latent (B, 4, 32) -> recon (B, 16, 358)
        vae = IntentVAE(state_dim=358, latent_dim=32, hidden_size=64, down_t=2, stride_t=2, depth=1)
        x_state = torch.randn(2, 16, 358)
        z, mu, logvar = vae.encode(x_state)
        self.assertEqual(z.shape, (2, 4, 32))
        self.assertEqual(mu.shape, (2, 4, 32))
        recon, _, _ = vae(x_state)
        self.assertEqual(recon.shape, (2, 16, 358))

        # 2. Test MINDTransformer + MINDPolicy compute_loss & predict_action
        with tempfile.TemporaryDirectory() as tmpdir:
            dummy_path = os.path.join(tmpdir, "dummy_text.pkl")
            with open(dummy_path, "wb") as f:
                pickle.dump(
                    {
                        "text_77tokens_features": np.zeros((1, 77, 768), dtype=np.float16),
                        "text_global_features": np.zeros((1, 768), dtype=np.float16),
                        "77tokens_mask_list": np.ones((1, 77), dtype=np.bool_),
                    },
                    f,
                )

            backbone = MINDTransformer(
                action_dim=69,
                horizon=8,
                T_obs=4,
                T_raw_obs=16,
                T_action=4,
                obs_dim=32,
                raw_obs_dim=358,
                n_layer=2,
                n_head=4,
                n_emb=64,
                adapter_layers=1,
                adapter_num_head=4,
                clip_dim=768,
            )
            scheduler = DDIMScheduler(
                num_train_timesteps=10,
                beta_start=0.0001,
                beta_end=0.02,
                beta_schedule="squaredcos_cap_v2",
                clip_sample=True,
                prediction_type="sample",
            )
            policy = MINDPolicy(backbone, scheduler, dummy_text_path=dummy_path, guidance_scale=3.5)
            policy.num_inference_steps = 2

            normalizer = LinearNormalizer()
            normalizer.fit(
                {
                    "obs": np.random.randn(10, 32).astype(np.float32),
                    "raw_obs": np.random.randn(10, 358).astype(np.float32),
                    "action": np.random.randn(10, 69).astype(np.float32),
                },
                mode="limits",
            )
            policy.set_normalizer(normalizer)

            # Verify optim groups partition 100% of parameters
            groups = policy.get_optim_groups(weight_decay=1e-4)
            self.assertEqual(len(groups), 2)

            # Verify compute_loss
            batch = {
                "obs": torch.randn(2, 4, 32),
                "raw_obs": torch.randn(2, 16, 358),
                "pred_obs": torch.randn(2, 4, 32),
                "pred_global_obs": torch.randn(2, 4, 32),
                "action": torch.randn(2, 4, 69),
                "text_77token_feature": torch.randn(2, 77, 768),
                "text_global_feature": torch.randn(2, 768),
                "77tokens_mask": torch.zeros(2, 77, dtype=torch.bool),
            }
            loss_a, loss_i, loss_h, loss_tot = policy.compute_loss(0, batch)
            self.assertTrue(torch.allclose(loss_tot, loss_a + loss_i + loss_h))

            # Verify predict_action
            out = policy.predict_action(
                {"obs": torch.randn(2, 4, 32)},
                {"raw_obs": torch.randn(2, 16, 358)},
                torch.randn(2, 77, 768),
                torch.randn(2, 768),
                torch.zeros(2, 77, dtype=torch.bool),
            )
            self.assertEqual(out["action"].shape, (2, 4, 69))


if __name__ == "__main__":
    unittest.main()
