# Copyright (c) 2018-2023, NVIDIA Corporation
# All rights reserved.
#
# Closed-loop Isaac Gym / PHC inference entrypoint for MIND.

import os
import os.path as osp
import sys

os.environ["OMP_NUM_THREADS"] = "1"
REPO_ROOT = osp.abspath(osp.join(osp.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
PHC_DIR = osp.abspath(osp.dirname(__file__))
if PHC_DIR not in sys.path:
    sys.path.insert(0, PHC_DIR)

from phc.utils.config import set_np_formatting, set_seed
from phc.utils.parse_task import parse_task
from isaacgym import gymapi
from isaacgym import gymutil

from rl_games.algos_torch import torch_ext
from rl_games.common import env_configurations, vecenv
from rl_games.common.algo_observer import AlgoObserver
from rl_games.torch_runner import Runner

from phc.utils.flags import flags

import hydra
from omegaconf import DictConfig, OmegaConf
from easydict import EasyDict

from phc.learning import (
    amp_agent,
    amp_models,
    amp_network_builder,
    amp_network_mcp_builder,
    amp_network_pnn_builder,
    amp_players,
    im_amp,
    mind_player,
)
from phc.env.tasks import humanoid_amp_task

cfg = None
cfg_train = None


def parse_sim_params(cfg):
    sim_params = gymapi.SimParams()
    sim_params.dt = eval(cfg.sim.physx.step_dt)
    sim_params.num_client_threads = cfg.sim.slices

    if cfg.sim.use_flex:
        if cfg.sim.pipeline in ["gpu"]:
            print("WARNING: Using Flex with GPU instead of PHYSX!")
        sim_params.use_flex.shape_collision_margin = 0.01
        sim_params.use_flex.num_outer_iterations = 4
        sim_params.use_flex.num_inner_iterations = 10
    else:
        sim_params.physx.solver_type = 1
        sim_params.physx.num_position_iterations = 4
        sim_params.physx.num_velocity_iterations = 1
        sim_params.physx.num_threads = 4
        sim_params.physx.use_gpu = cfg.sim.pipeline in ["gpu"]
        sim_params.physx.num_subscenes = cfg.sim.subscenes
        if flags.test and not flags.im_eval:
            sim_params.physx.max_gpu_contact_pairs = 4 * 1024 * 1024
        else:
            sim_params.physx.max_gpu_contact_pairs = 16 * 1024 * 1024

    sim_params.use_gpu_pipeline = cfg.sim.pipeline in ["gpu"]
    sim_params.physx.use_gpu = cfg.sim.pipeline in ["gpu"]

    if "sim" in cfg:
        gymutil.parse_sim_config(cfg["sim"], sim_params)

    if not cfg.sim.use_flex and cfg.sim.physx.num_threads > 0:
        sim_params.physx.num_threads = cfg.sim.physx.num_threads

    return sim_params


def create_rlgpu_env(**kwargs):
    sim_params = parse_sim_params(cfg)
    args = EasyDict(
        {
            "task": cfg.env.task,
            "device_id": cfg.device_id,
            "rl_device": cfg.rl_device,
            "physics_engine": gymapi.SIM_PHYSX if not cfg.sim.use_flex else gymapi.SIM_FLEX,
            "headless": cfg.headless,
            "device": cfg.device,
        }
    )
    _, env = parse_task(args, cfg, cfg_train, sim_params)
    return env


class RLGPUAlgoObserver(AlgoObserver):
    def __init__(self, use_successes=True):
        self.use_successes = use_successes

    def after_init(self, algo):
        self.algo = algo
        self.consecutive_successes = torch_ext.AverageMeter(1, self.algo.games_to_track).to(self.algo.ppo_device)
        self.writer = self.algo.writer

    def process_infos(self, infos, done_indices):
        if isinstance(infos, dict):
            if (not self.use_successes) and "consecutive_successes" in infos:
                cons_successes = infos["consecutive_successes"].clone()
                self.consecutive_successes.update(cons_successes.to(self.algo.ppo_device))
            if self.use_successes and "successes" in infos:
                successes = infos["successes"].clone()
                self.consecutive_successes.update(successes[done_indices].to(self.algo.ppo_device))

    def after_clear_stats(self):
        self.mean_scores.clear()

    def after_print_stats(self, frame, epoch_num, total_time):
        if self.consecutive_successes.current_size > 0:
            mean_con_successes = self.consecutive_successes.get_mean()
            self.writer.add_scalar("successes/consecutive_successes/mean", mean_con_successes, frame)
            self.writer.add_scalar("successes/consecutive_successes/iter", mean_con_successes, epoch_num)
            self.writer.add_scalar("successes/consecutive_successes/time", mean_con_successes, total_time)


class RLGPUEnv(vecenv.IVecEnv):
    def __init__(self, config_name, num_actors, **kwargs):
        self.env = env_configurations.configurations[config_name]["env_creator"](**kwargs)
        self.use_global_obs = self.env.num_states > 0

        self.full_state = {}
        self.full_state["obs"] = self.reset()
        if self.use_global_obs:
            self.full_state["states"] = self.env.get_state()

    def step(self, action):
        next_obs, reward, is_done, info = self.env.step(action)
        self.full_state["obs"] = next_obs
        if self.use_global_obs:
            self.full_state["states"] = self.env.get_state()
            return self.full_state, reward, is_done, info
        return self.full_state["obs"], reward, is_done, info

    def reset(self, env_ids=None):
        self.full_state["obs"] = self.env.reset(env_ids)
        if self.use_global_obs:
            self.full_state["states"] = self.env.get_state()
            return self.full_state
        return self.full_state["obs"]

    def get_number_of_agents(self):
        return self.env.get_number_of_agents()

    def get_env_info(self):
        info = {
            "action_space": self.env.action_space,
            "observation_space": self.env.observation_space,
            "amp_observation_space": self.env.amp_observation_space,
            "enc_amp_observation_space": self.env.enc_amp_observation_space,
            "task_obs_size": (
                self.env.task.get_task_obs_size()
                if isinstance(self.env.task, humanoid_amp_task.HumanoidAMPTask)
                else 0
            ),
        }
        if self.use_global_obs:
            info["state_space"] = self.env.state_space
        return info


vecenv.register("RLGPU", lambda config_name, num_actors, **kwargs: RLGPUEnv(config_name, num_actors, **kwargs))
env_configurations.register(
    "rlgpu",
    {"env_creator": lambda **kwargs: create_rlgpu_env(**kwargs), "vecenv_type": "RLGPU"},
)


def build_alg_runner(algo_observer):
    runner = Runner(algo_observer)
    runner.algo_factory.register_builder("amp", lambda **kwargs: amp_agent.AMPAgent(**kwargs))
    runner.player_factory.register_builder("amp", lambda **kwargs: amp_players.AMPPlayerContinuous(**kwargs))
    runner.model_builder.model_factory.register_builder(
        "amp", lambda network, **kwargs: amp_models.ModelAMPContinuous(network)
    )
    runner.model_builder.network_factory.register_builder("amp", lambda **kwargs: amp_network_builder.AMPBuilder())
    runner.model_builder.network_factory.register_builder(
        "amp_mcp", lambda **kwargs: amp_network_mcp_builder.AMPMCPBuilder()
    )
    runner.model_builder.network_factory.register_builder(
        "amp_pnn", lambda **kwargs: amp_network_pnn_builder.AMPPNNBuilder()
    )
    runner.algo_factory.register_builder("im_amp", lambda **kwargs: im_amp.IMAmpAgent(**kwargs))
    runner.player_factory.register_builder("im_amp", lambda **kwargs: mind_player.MINDPlayerContinuous(**kwargs))
    return runner


@hydra.main(version_base=None, config_path="data/cfg", config_name="config")
def main(cfg_hydra: DictConfig) -> None:
    global cfg_train, cfg

    cfg = EasyDict(OmegaConf.to_container(cfg_hydra, resolve=True))
    set_np_formatting()

    (
        flags.debug,
        flags.follow,
        flags.fixed,
        flags.divide_group,
        flags.no_collision_check,
        flags.fixed_path,
        flags.real_path,
        flags.show_traj,
        flags.server_mode,
        flags.slow,
        flags.real_traj,
        flags.im_eval,
        flags.no_virtual_display,
        flags.render_o3d,
    ) = (
        cfg.debug,
        cfg.follow,
        False,
        False,
        False,
        False,
        False,
        True,
        cfg.server_mode,
        False,
        False,
        cfg.im_eval,
        cfg.no_virtual_display,
        cfg.render_o3d,
    )
    flags.test = cfg.test
    flags.add_proj = cfg.add_proj
    flags.has_eval = cfg.has_eval
    flags.trigger_input = False

    cfg.train = not cfg.test
    cfg_train = cfg.learning
    cfg_train["params"]["config"]["network_path"] = cfg.output_path
    cfg_train["params"]["config"]["train_dir"] = cfg.output_path
    cfg_train["params"]["config"]["num_actors"] = cfg.env.num_envs
    cfg_train["params"]["seed"] = set_seed(cfg.get("seed", -1), cfg.get("torch_deterministic", False))

    if cfg.epoch == -2:
        print("[MIND] Running closed-loop MIND diffusion policy inference...")

    os.makedirs(cfg.output_path, exist_ok=True)

    algo_observer = RLGPUAlgoObserver()
    runner = build_alg_runner(algo_observer)
    runner.load(cfg_train)
    runner.reset()
    runner.run(cfg)


if __name__ == "__main__":
    main()
