"""使用400步上限重新评估已有策略。"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .env import write_evaluation
from .settings import EXTENDED_HORIZON, HORIZON, METHODS, SEEDS


class SavedActor:
    """在CPU上运行训练好的策略网络。"""

    def __init__(self, path):
        """加载两层隐藏层和高斯分布输出层的权重。"""
        weights = torch.load(path, map_location="cpu", weights_only=True)
        self.layers = [
            (weights[f"actor.{index}._model.0.weight"], weights[f"actor.{index}._model.0.bias"])
            for index in range(3)
        ]
        self.actor_size = self.layers[0][0].shape[1]

    @torch.inference_mode()
    def compute_actions(self, obs, *, explore):
        """返回高斯分布均值，由共用评估器裁剪动作。"""
        if explore:
            raise ValueError("固定场景复评要求关闭动作采样")
        state = torch.from_numpy(obs[:, :self.actor_size]).contiguous()
        for weight, bias in self.layers[:-1]:
            state = F.linear(state, weight, bias).tanh()
        means, _ = F.linear(state, *self.layers[-1]).chunk(2, dim=-1)
        return means.numpy(), [], {}


def main():
    """检查训练配置，用指定算法和种子的权重重新评估。"""
    parser = argparse.ArgumentParser(description="对200步训练的PPO权重做400步复评")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有的400步复评CSV")
    args = parser.parse_args()
    runs = []
    for method in dict.fromkeys(args.methods):
        for seed in dict.fromkeys(args.seeds):
            run = args.results / method / f"seed_{seed}"
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            if (config["method"], config["seed"], config["horizon"],
                    config.get("target_mode", "full")) != (method, seed, HORIZON, "full"):
                parser.error(f"{run.name}的配置与{method}的200步完整观测训练不符")
            weights = run / "model.pt"
            if not weights.is_file():
                parser.error(f"{method}的seed_{seed}缺少model.pt")
            output = run / f"evaluation_{EXTENDED_HORIZON}.csv"
            if output.exists() and not args.overwrite:
                parser.error(f"{method}的seed_{seed}已有400步复评记录，请使用副本或显式指定--overwrite")
            runs.append((method, seed, weights, output))
    torch.set_num_threads(1)
    for method, seed, weights, output in runs:
        write_evaluation(output, method, SavedActor(weights), horizon=EXTENDED_HORIZON)
        print(f"{method} seed={seed}：已写入{output.name}", flush=True)


if __name__ == "__main__":
    main()
