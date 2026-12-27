"""Balance环境参数和PPO训练配置。"""

from pathlib import Path

METHODS = ("cppo", "mappo", "ippo")
SEEDS = range(10)
ITERATIONS = 400
STEPS_PER_ITERATION = 60000
AGENTS = 4
HORIZON = 200
EXTENDED_HORIZON = 400
WORKERS = 5
ENVS_PER_WORKER = 96
# 每轮环境步数为5 × 96 × 125，四个智能体同时行动算一步。
FRAGMENT_LENGTH = 125
HIDDEN = (256, 256)
TARGET_MODES = ("masked", "memory")
TARGET_UPDATE_PERIOD = 5

PPO_CONFIG = {
    "framework": "torch",
    "rollout_fragment_length": FRAGMENT_LENGTH,
    "train_batch_size": STEPS_PER_ITERATION,
    "sgd_minibatch_size": 4096,
    "num_sgd_iter": 40,
    "batch_mode": "truncate_episodes",
    "lr": 5e-5,
    "gamma": 0.99,
    "lambda": 0.9,
    "clip_param": 0.2,
    "vf_loss_coeff": 1.0,
    "vf_clip_param": float("inf"),
    "entropy_coeff": 0,
    "kl_coeff": 0.01,
    "kl_target": 0.01,
    "use_gae": True,
    "use_critic": True,
}


def output_directory(horizon, target_comparison=False):
    """按实验类型和回合步数上限生成结果目录名。"""
    experiment = "target_comparison" if target_comparison else "baselines"
    return Path("reruns") / f"{experiment}_{horizon}"
