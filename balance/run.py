"""按指定种子训练并评估一个Balance策略。"""

import argparse
import csv
import fcntl
import json
import math
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import ray
import torch
from ray.rllib.agents.callbacks import DefaultCallbacks
from ray.rllib.agents.ppo import PPOTrainer
from ray.rllib.models import ModelCatalog
from ray.rllib.policy.policy import PolicySpec
from ray.tune import register_env
from ray.tune.logger import NoopLogger

from .env import EVAL_SEED, VectorBalance, box_spaces, make_balance, write_evaluation
from .policies import BalanceModel
from .settings import AGENTS, ENVS_PER_WORKER, EXTENDED_HORIZON, HORIZON, ITERATIONS, METHODS
from .settings import PPO_CONFIG, SEEDS, STEPS_PER_ITERATION, WORKERS
from .settings import TARGET_MODES, TARGET_UPDATE_PERIOD, output_directory

ENV_NAME = "vmas_balance"
MODEL_NAME = "vmas_balance_actor_critic"
TRAIN_FIELDS = ("iteration", "env_steps", "episode_reward_mean", "success_rate",
                "fall_rate", "episodes", "iteration_s")


class Metrics(DefaultCallbacks):
    """记录每个回合的团队回报、到达和落地情况。"""

    def on_episode_end(self, *, episode, **kwargs):
        """按参与回合的智能体数折算团队回报。"""
        participants = len(episode.agent_rewards)
        if not participants:
            return
        agent = next(iter(episode.agent_rewards))[0]
        info = episode.last_info_for(agent) or {}
        # RLlib会累加每个智能体收到的共享奖励。CPPO只有一份，MAPPO和IPPO各有四份。
        episode.custom_metrics["team_return"] = episode.total_reward / participants
        episode.custom_metrics["goal"] = float(info.get("goal", False))
        episode.custom_metrics["fall"] = float(info.get("fall", False))


def shared_policy(agent_id, *args, **kwargs):
    """将同质智能体映射到同一个RLlib策略。"""
    return "shared"


def make_logger(config, directory):
    """关闭RLlib默认的训练日志输出。"""
    return NoopLogger(config, str(directory))


def rllib_config(method, seed, gpu, target_mode="full", horizon=HORIZON):
    """配置RLlib的采样进程、共享策略和PPO参数。"""
    env, raw = make_balance(1, seed, horizon)
    obs_size = raw.shape[-1]
    action_size = env.action_space.spaces[0].shape[0]
    obs, action = box_spaces(method, obs_size, action_size, target_mode)
    # CPPO读取联合观测。缺测实验在MAPPO局部观测末尾加一位更新标记。
    actor_size = AGENTS * obs_size if method == "cppo" else obs_size + int(target_mode != "full")
    return {
        **PPO_CONFIG,
        "env_config": {
            "method": method,
            "seed": seed,
            "count": ENVS_PER_WORKER,
            "target_mode": target_mode,
            "horizon": horizon,
        },
        "seed": seed,
        "num_workers": WORKERS,
        "num_envs_per_worker": ENVS_PER_WORKER,
        "num_gpus": gpu,
        "num_cpus_per_worker": 1,
        "num_gpus_per_worker": 0,
        "create_env_on_driver": False,
        "disable_env_checking": True,
        "log_level": "ERROR",
        "metrics_num_episodes_for_smoothing": 1,
        "model": {
            "custom_model": MODEL_NAME,
            "custom_model_config": {"actor_size": actor_size},
        },
        "multiagent": {
            "policies": {"shared": PolicySpec(observation_space=obs, action_space=action)},
            "policy_mapping_fn": shared_policy,
            "count_steps_by": "env_steps",
        },
        "callbacks": Metrics,
    }


def open_history(path, resume_iteration):
    """将训练CSV对齐到最近一次已保存的检查点，并以追加模式打开。

    Args:
        path: 逐轮训练记录的CSV路径。
        resume_iteration: 检查点对应的已完成轮数，从头训练时为0。

    Returns:
        可追加写入的文本流，由调用方关闭。

    Raises:
        RuntimeError: 记录行数与检查点轮数不一致。
    """
    rows = []
    if path.exists() and resume_iteration:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = [row for row in csv.DictReader(stream)
                    if int(row["iteration"]) <= resume_iteration]
    if len(rows) != resume_iteration:
        raise RuntimeError("训练记录与恢复轮数不一致")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRAIN_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path.open("a", encoding="utf-8", newline="")


def training_row(result):
    """提取本轮指标，检查累计环境步数。"""
    iteration = result["training_iteration"]
    steps = result.get("num_env_steps_sampled", result.get("timesteps_total"))
    if steps != iteration * STEPS_PER_ITERATION:
        raise RuntimeError(f"第{iteration}轮的累计环境步数为{steps}")
    metrics = result["custom_metrics"]
    reward = metrics.get("team_return_mean", float("nan"))
    if not math.isfinite(reward):
        raise RuntimeError(f"第{iteration}轮没有有效的回合回报")
    return (
        iteration, steps, reward, metrics["goal_mean"], metrics["fall_mean"],
        result["episodes_this_iter"], result["time_this_iter_s"],
    )


def train(method, seed, output, gpu, target_mode="full", horizon=HORIZON):
    """使用指定随机种子训练并评估策略，支持从最近一次检查点恢复。

    Args:
        method: cppo、mappo或ippo。
        seed: 本次训练的随机种子。
        output: 存放本次训练记录、检查点、评估和权重的目录。
        gpu: 分配给RLlib训练进程的GPU数量，0表示CPU训练。
        target_mode: 完整观测或MAPPO的目标缺测处理方式。
        horizon: 单局训练步数上限，也是主评估的步数上限。

    Raises:
        RuntimeError: CUDA不可用、训练记录不完整或已有记录来自其他回合上限。
    """
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous["horizon"] != horizon:
            raise RuntimeError("输出目录已有不同回合上限的记录，请指定新目录")
    if (output / "complete").exists():
        return
    torch.set_num_threads(1)
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用")
    metadata = {
        "method": method, "seed": seed, "iterations": ITERATIONS,
        "steps_per_iteration": STEPS_PER_ITERATION, "agents": AGENTS,
        "horizon": horizon, "ray": ray.__version__, "torch": str(torch.__version__),
        "hardware": torch.cuda.get_device_name() if gpu else "CPU",
    }
    if target_mode != "full":
        metadata.update(target_mode=target_mode, target_update_period=TARGET_UPDATE_PERIOD,
                        eval_seed=EVAL_SEED)
    config_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    run_label = method if target_mode == "full" else f"{method}_{target_mode}"
    state_dir = output / ".state"
    state_dir.mkdir(exist_ok=True)
    latest = state_dir / "latest.json"
    register_env(ENV_NAME, VectorBalance)
    ModelCatalog.register_custom_model(MODEL_NAME, BalanceModel)

    with tempfile.TemporaryDirectory(prefix="vmas-ray-") as temporary:
        ray.init(num_cpus=WORKERS + 2, num_gpus=gpu, include_dashboard=False,
                 _temp_dir=temporary, log_to_driver=False)
        trainer = None
        try:
            trainer = PPOTrainer(
                env=ENV_NAME, config=rllib_config(method, seed, gpu, target_mode, horizon),
                logger_creator=partial(make_logger, directory=state_dir),
            )
            start = 0
            if latest.exists():
                state = json.loads(latest.read_text(encoding="utf-8"))
                trainer.restore(str((state_dir / state["path"]).resolve()))
                start = state["iteration"]
            with open_history(output / "training.csv", start) as stream:
                writer = csv.writer(stream)
                for _ in range(start, ITERATIONS):
                    row = training_row(trainer.train())
                    iteration = row[0]
                    writer.writerow(row)
                    stream.flush()
                    print(f"{run_label} seed={seed} iteration={iteration} "
                          f"steps={row[1]} return={row[2]:.4f} seconds={row[-1]:.1f}", flush=True)
                    if iteration % 25 == 0 or iteration == ITERATIONS:
                        # 检查点写完后再更新索引，避免中断时读到残缺文件。
                        saved = Path(trainer.save(str(state_dir.resolve())))
                        note = {"iteration": iteration, "path": str(saved.relative_to(state_dir.resolve()))}
                        stage = latest.with_suffix(".tmp")
                        stage.write_text(json.dumps(note), encoding="utf-8")
                        stage.replace(latest)
            policy = trainer.get_policy("shared")
            write_evaluation(output / "evaluation.csv", method, policy, target_mode, horizon)
            if horizon != HORIZON:
                # 单独跑200步评估，便于在同一截止步比较两组策略。
                write_evaluation(output / "evaluation_200.csv", method, policy, target_mode, HORIZON)
            staged = output / "model.tmp"
            weights = {name: data.detach().cpu() for name, data in policy.model.state_dict().items()}
            torch.save(weights, staged)
            staged.replace(output / "model.pt")
            (output / "complete").touch()
        finally:
            if trainer is not None:
                trainer.stop()
            ray.shutdown()


def main():
    """运行单次PPO训练或启发式策略评估。"""
    parser = argparse.ArgumentParser(description="VMAS Balance算法训练与评估")
    parser.add_argument("method", choices=(*METHODS, "heuristic"))
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--horizon", type=int, choices=(HORIZON, EXTENDED_HORIZON),
                        help="单局步数上限，三种基线默认400步，缺测实验默认200步")
    parser.add_argument("--target-mode", choices=("full", *TARGET_MODES), default="full")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    partial = args.target_mode != "full"
    if partial and args.method != "mappo":
        parser.error("缺测目标对照使用MAPPO")
    horizon = args.horizon or (HORIZON if partial else EXTENDED_HORIZON)
    output = args.output or output_directory(horizon, partial)
    if args.method == "heuristic":
        torch.set_num_threads(1)
        directory = output / "heuristic"
        directory.mkdir(parents=True, exist_ok=True)
        write_evaluation(directory / "evaluation.csv", args.method, horizon=horizon)
    else:
        group = f"{args.method}_{args.target_mode}" if partial else args.method
        directory = output / group / f"seed_{args.seed}"
        directory.mkdir(parents=True, exist_ok=True)
        # 同一结果目录只允许一个训练进程写入。
        with (directory / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            train(args.method, args.seed, directory, gpu=int(not args.cpu),
                  target_mode=args.target_mode, horizon=horizon)


if __name__ == "__main__":
    main()
