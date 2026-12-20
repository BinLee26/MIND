"""Closed-loop Isaac Gym / PHC inference player driven by MIND (Intent VAE + HIP + IIP + ADiT)."""
import collections
import os
import os.path as osp
import sys
import time
from datetime import datetime

sys.path.append(os.getcwd())

import joblib
import numpy as np
import torch
from tqdm import tqdm

from rl_games.common.tr_helpers import unsqueeze_obs

import phc.learning.amp_players as amp_players
from phc.learning.rollout_utils import load_mind_checkpoint
from phc.utils.flags import flags

from intent_vae.models.intent_vae import IntentVAE
from mind.utils.clip_wrapper import encode_text_tokens, load_clip, tokenize_with_mask

COLLECT_Z = False


class MINDPlayerContinuous(amp_players.AMPPlayerContinuous):
    """Closed-loop Isaac Gym humanoid rollout player driven by MINDPolicy and IntentVAE."""

    def __init__(self, config):
        super().__init__(config)

        self.terminate_state = torch.zeros(self.env.task.num_envs, device=self.device)
        self.terminate_memory = []

        self.mpjpe, self.mpjpe_all = [], []
        self.gt_pos, self.gt_pos_all = [], []
        self.pred_pos, self.pred_pos_all = [], []
        self.curr_steps = 0

        if COLLECT_Z:
            self.zs, self.zs_all = [], []

        humanoid_env = self.env.task
        humanoid_env._termination_distances[:] = 0.5
        humanoid_env._recovery_episode_prob, humanoid_env._fall_init_prob = 0, 0

        if humanoid_env.collect_dataset:
            self.obs_buf, self.obs_buf_all = [], []
            self.env_actions, self.actions_all = [], []
            self.motion_length_all = []
            self.clean_actions, self.clean_actions_all = [], []
            self.keys_all = []
            self.reset_buf, self.reset_buf_all = [], []
            self.terminate_state_buf, self.terminate_buf_all = [], []
            self.rigid_body_pos_buf, self.rigid_body_pos_buf_all = [], []
            self.rigid_body_rot_buf, self.rigid_body_rot_buf_all = [], []

        if flags.im_eval:
            self.success_rate = 0
            num_batches = max(1, humanoid_env._motion_lib._num_unique_motions // humanoid_env.num_envs)
            self.pbar = tqdm(range(num_batches))
            humanoid_env.zero_out_far = False
            humanoid_env.zero_out_far_train = False

            if len(humanoid_env._reset_bodies_id) > 15:
                humanoid_env._reset_bodies_id = humanoid_env._eval_track_bodies_id

            humanoid_env.cycle_motion = False
            self.print_stats = False

            infer_cfg = config["mind_infer"]
            mind_ckpt_path = infer_cfg["mind_checkpoint_path"]
            dummy_text_path = infer_cfg.get("dummy_text_path", "data/dummy_text.pkl")
            scheduler_type = infer_cfg.get("scheduler_type", None)
            num_inference_steps = infer_cfg.get("num_inference_steps", None)
            guidance_scale = infer_cfg.get("guidance_scale", 3.5)

            # 1. Load frozen CLIP ViT-L/14@336px
            self.clip_model = load_clip("ViT-L/14@336px", device=self.device)

            # 2. Load MINDPolicy (supports both canonical MIND and legacy SDP checkpoints)
            self.policy = load_mind_checkpoint(
                checkpoint_path=mind_ckpt_path,
                dummy_text_path=dummy_text_path,
                device=str(self.device),
                scheduler_type=scheduler_type,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
            )

            # 3. Load frozen 32-dim, ds=4, ws=16 Intent VAE (supports both IntentVAE & legacy Causal_HumanTAE checkpoints)
            self.intent_vae_path = infer_cfg["intent_vae_path"]
            self.intent_vae = IntentVAE(
                state_dim=358,
                hidden_size=1024,
                down_t=2,
                stride_t=2,
                depth=3,
                dilation_growth_rate=3,
                activation="relu",
                latent_dim=32,
                clip_range=[-30, 20],
            )
            self.intent_vae.load_checkpoint(self.intent_vae_path, map_location="cpu", strict=True)
            self.intent_vae.eval().to(self.device)

            self.vae_obs_mean_path = infer_cfg.get("intent_vae_mean_path", "data/intent_vae_data/mean_std/state/Mean.npy")
            self.vae_obs_std_path = infer_cfg.get("intent_vae_std_path", "data/intent_vae_data/mean_std/state/Std.npy")
            self.vae_obs_mean = torch.from_numpy(np.load(self.vae_obs_mean_path)).float().to(self.device)
            self.vae_obs_std = torch.from_numpy(np.load(self.vae_obs_std_path)).float().to(self.device)

            # 4. Encode initial batch of text prompts
            self.text_path = infer_cfg["text_path"]
            self.chosen_index = int(infer_cfg.get("text_line_index", 0))
            self._encode_current_batch_texts()

        return

    def _encode_current_batch_texts(self):
        text_file_list = self.env.task._motion_lib.curr_motion_keys
        if isinstance(text_file_list, (str, np.str_)):
            text_file_list = [str(text_file_list)]

        self.batch_texts = []
        for text_i in text_file_list:
            text_file_path = os.path.join(self.text_path, f"{text_i}.txt")
            with open(text_file_path, "r", encoding="utf-8") as f:
                text_lines = [line.strip() for line in f.readlines() if line.strip()]
            idx = min(self.chosen_index, len(text_lines) - 1)
            chosen_text = text_lines[idx].partition("#")[0].strip()
            self.batch_texts.append(chosen_text)

        with torch.no_grad():
            text_tokens, valid_token_mask = tokenize_with_mask(self.batch_texts, truncate=True)
            text_tokens = text_tokens.to(self.device)
            valid_token_mask = valid_token_mask.to(self.device)
            text_77token_features, text_global_features = encode_text_tokens(self.clip_model, text_tokens)

            self.text_77token_features = text_77token_features.to(torch.float32)
            self.text_global_features = text_global_features.to(torch.float32)
            # MultiheadAttention key_padding_mask: True indicates padded/ignored token positions
            self.tokens_mask = ~valid_token_mask.to(torch.bool)

    def _post_step(self, info, done):
        super()._post_step(info)

        if flags.im_eval:
            humanoid_env = self.env.task
            curr_max = humanoid_env._motion_lib.get_motion_num_steps().max()

            if humanoid_env.collect_dataset:
                self.obs_buf.append(info["obs_buf"])
                self.clean_actions.append(info["clean_actions"])
                self.env_actions.append(info["actions"])
                self.reset_buf.append(info["reset_buf"])
                self.terminate_state_buf.append(info["terminate"])
                self.rigid_body_pos_buf.append(info["rigid_body_pos"])
                self.rigid_body_rot_buf.append(info["rigid_body_rot"])

            self.mpjpe.append(info["mpjpe"])
            self.gt_pos.append(info["body_pos_gt"])
            self.pred_pos.append(info["body_pos"])
            if COLLECT_Z:
                self.zs.append(info["z"])
            self.curr_steps += 1

            if self.curr_steps >= curr_max:
                motion_steps = humanoid_env._motion_lib.get_motion_num_steps()
                all_mpjpe = torch.stack(self.mpjpe)
                all_mpjpe = [all_mpjpe[: (i - 1), idx].mean() for idx, i in enumerate(motion_steps)]
                all_body_pos_pred = np.stack(self.pred_pos)
                all_body_pos_pred = [all_body_pos_pred[: (i - 1), idx] for idx, i in enumerate(motion_steps)]
                all_body_pos_gt = np.stack(self.gt_pos)
                all_body_pos_gt = [all_body_pos_gt[: (i - 1), idx] for idx, i in enumerate(motion_steps)]

                if COLLECT_Z:
                    all_zs = torch.stack(self.zs)
                    self.zs_all += [all_zs[: (i - 1), idx] for idx, i in enumerate(motion_steps)]

                if humanoid_env.collect_dataset:
                    all_obs_buf = np.stack(self.obs_buf)
                    all_obs_buf = [all_obs_buf[: (i - 1), idx] for idx, i in enumerate(motion_steps)]
                    self.obs_buf_all += all_obs_buf

                    all_clean_actions = np.stack(self.clean_actions)
                    self.clean_actions_all += [all_clean_actions[: (i - 1), idx] for idx, i in enumerate(motion_steps)]

                    all_actions = np.stack(self.env_actions)
                    self.actions_all += [all_actions[: (i - 1), idx] for idx, i in enumerate(motion_steps)]

                    all_reset_buf = np.stack(self.reset_buf)
                    self.reset_buf_all += [all_reset_buf[: (i - 1), idx] for idx, i in enumerate(motion_steps)]

                    all_terminate_buf = np.stack(self.terminate_state_buf)
                    self.terminate_buf_all += [all_terminate_buf[: (i - 1), idx] for idx, i in enumerate(motion_steps)]

                    all_rigid_body_pos_buf = np.stack(self.rigid_body_pos_buf)
                    self.rigid_body_pos_buf_all += [
                        all_rigid_body_pos_buf[: (i - 1), idx] for idx, i in enumerate(motion_steps)
                    ]

                    all_rigid_body_rot_buf = np.stack(self.rigid_body_rot_buf)
                    self.rigid_body_rot_buf_all += [
                        all_rigid_body_rot_buf[: (i - 1), idx] for idx, i in enumerate(motion_steps)
                    ]

                    self.keys_all += humanoid_env._motion_lib.curr_motion_keys.tolist()
                    self.motion_length_all += [obs.shape[0] for obs in all_obs_buf]

                self.mpjpe_all.append(all_mpjpe)
                self.pred_pos_all += all_body_pos_pred
                self.gt_pos_all += all_body_pos_gt

                if humanoid_env.start_idx + humanoid_env.num_envs >= humanoid_env._motion_lib._num_unique_motions:
                    if humanoid_env.collect_dataset:
                        save_path = self.config["mind_infer"]["save_path"]
                        exp_name = self.config["mind_infer"]["exp_name"]
                        out_folder = osp.join(save_path, exp_name)
                        os.makedirs(out_folder, exist_ok=True)
                        dump_dir = osp.join(out_folder, f"{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}.pkl")
                        print(f"[MIND] Saving rollout results to: {dump_dir}")
                        joblib.dump(
                            {
                                "obs": self.obs_buf_all,
                                "clean_action": self.clean_actions_all,
                                "key_names": self.keys_all,
                                "motion_lengths": self.motion_length_all,
                                "reset": self.reset_buf_all,
                                "terminate": self.terminate_buf_all,
                                "rigid_body_pos": self.rigid_body_pos_buf_all,
                                "rigid_body_rot": self.rigid_body_rot_buf_all,
                            },
                            dump_dir,
                            compress=True,
                        )
                        sys.exit(0)

                done[:] = 1
                humanoid_env.forward_motion_samples()
                self.terminate_state = torch.zeros(self.env.task.num_envs, device=self.device)

                self.pbar.update(1)
                self.pbar.refresh()
                self.mpjpe, self.gt_pos, self.pred_pos = [], [], []
                if humanoid_env.collect_dataset:
                    (
                        self.obs_buf,
                        self.env_actions,
                        self.clean_actions,
                        self.reset_buf,
                        self.terminate_state_buf,
                        self.rigid_body_pos_buf,
                        self.rigid_body_rot_buf,
                    ) = ([], [], [], [], [], [], [])
                if COLLECT_Z:
                    self.zs = []
                self.curr_steps = 0

            mean_mpjpe_mm = np.mean(self.mpjpe_all) * 1000 if self.mpjpe_all else 0.0
            update_str = (
                f"Terminated: {self.terminate_state.sum().item()} | max frames: {curr_max} | "
                f"steps {self.curr_steps} | Start: {humanoid_env.start_idx} | "
                f"Succ rate: {self.success_rate:.3f} | Mpjpe: {mean_mpjpe_mm:.3f}"
            )
            self.pbar.set_description(update_str)

        return done

    def get_z(self, obs_dict):
        obs = obs_dict["obs"]
        if not self.has_batch_dimension:
            obs = unsqueeze_obs(obs)
        obs = self._preproc_obs(obs)
        input_dict = {
            "is_train": False,
            "prev_actions": None,
            "obs": obs,
            "rnn_states": self.states,
        }
        with torch.no_grad():
            return self.model.a2c_network.eval_z(input_dict)

    def run(self):
        n_games = self.games_num * self.n_game_life
        render = self.render_env
        sum_rewards = 0
        sum_steps = 0
        sum_game_res = 0
        games_played = 0

        need_init_rnn = self.is_rnn
        for _ in range(n_games):
            if games_played >= n_games:
                break
            obs_dict = self.env_reset()
            batch_size = self.get_batch_size(obs_dict["obs"], 1)

            if need_init_rnn:
                self.init_rnn()
                need_init_rnn = False

            cr = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
            steps = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
            print_game_res = False

            # Initialize 16-frame raw state history window H_t
            state_obs = obs_dict["obs"][:, :358].detach().cpu().numpy()
            self.obs_hist = collections.deque([state_obs.copy() for _ in range(16)], maxlen=16)

            with torch.no_grad():
                for _ in range(self.max_steps):
                    raw_history = (
                        torch.tensor(np.array(self.obs_hist, dtype=np.float32), device=self.device)
                        .permute(1, 0, 2)
                        .contiguous()
                    )
                    obs_norm = (raw_history - self.vae_obs_mean) / self.vae_obs_std
                    # IntentVAE.encode returns Z_{hist,t} of shape (B, 4, 32)
                    latent_history, _, _ = self.intent_vae.encode(obs_norm)

                    action = self.policy.predict_action(
                        {"obs": latent_history},
                        {"raw_obs": raw_history},
                        self.text_77token_features,
                        self.text_global_features,
                        self.tokens_mask,
                    )["action"][:, 0, :]

                    obs_dict, r, done, info = self.env_step(self.env, action)

                    state_obs = obs_dict[:, :358].detach().cpu().numpy()
                    self.obs_hist.append(state_obs)

                    cr += r
                    steps += 1

                    done = self._post_step(info, done.clone())

                    if self.curr_steps == 0:
                        obs_dict = self.env_reset()
                        state_obs = obs_dict["obs"][:, :358].detach().cpu().numpy()
                        self.obs_hist = collections.deque([state_obs.copy() for _ in range(16)], maxlen=16)
                        self._encode_current_batch_texts()

                    if render:
                        self.env.render(mode="human")
                        time.sleep(self.render_sleep)

                    all_done_indices = done.nonzero(as_tuple=False)
                    done_indices = all_done_indices[:: self.num_agents]
                    done_count = len(done_indices)
                    games_played += done_count

                    if done_count > 0:
                        if self.is_rnn:
                            for s in self.states:
                                s[:, all_done_indices, :] = s[:, all_done_indices, :] * 0.0

                        cur_rewards = cr[done_indices].sum().item()
                        cur_steps = steps[done_indices].sum().item()

                        cr = cr * (1.0 - done.float())
                        steps = steps * (1.0 - done.float())
                        sum_rewards += cur_rewards
                        sum_steps += cur_steps

                        game_res = 0.0
                        if isinstance(info, dict):
                            if "battle_won" in info:
                                print_game_res = True
                                game_res = info.get("battle_won", 0.5)
                            if "scores" in info:
                                print_game_res = True
                                game_res = info.get("scores", 0.5)
                        if self.print_stats:
                            if print_game_res:
                                print("reward:", cur_rewards / done_count, "steps:", cur_steps / done_count, "w:", game_res)
                            else:
                                print("reward:", cur_rewards / done_count, "steps:", cur_steps / done_count)

                        sum_game_res += game_res
                        if games_played >= n_games:
                            break

        if games_played > 0:
            if print_game_res:
                print(
                    "av reward:",
                    sum_rewards / games_played * self.n_game_life,
                    "av steps:",
                    sum_steps / games_played * self.n_game_life,
                    "winrate:",
                    sum_game_res / games_played * self.n_game_life,
                )
            else:
                print(
                    "av reward:",
                    sum_rewards / games_played * self.n_game_life,
                    "av steps:",
                    sum_steps / games_played * self.n_game_life,
                )
        return
