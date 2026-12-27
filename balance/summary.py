"""汇总各随机种子的训练曲线和评估指标。"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .settings import (EXTENDED_HORIZON, HORIZON, ITERATIONS, METHODS, SEEDS,
                       STEPS_PER_ITERATION, TARGET_MODES)

LABELS = {
    "cppo": "CPPO", "mappo": "MAPPO", "ippo": "IPPO",
    "mappo_masked": "MAPPO (zero fill)", "mappo_memory": "MAPPO (cached target)",
}
COLORS = {
    "cppo": "#174781", "mappo": "#21745D", "ippo": "#BA541F",
    "mappo_masked": "#174781", "mappo_memory": "#21745D",
}
EVAL_METRICS = ("episode_return", "success", "fall", "timeout")


def rows(path):
    """读取一次实验的CSV数据。"""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(path, heading, records):
    """按给定表头写入CSV。"""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(heading)
        writer.writerows(records)


def evaluation(path):
    """计算平均回报、到达率、落地率和超时率。"""
    table = rows(path)
    if len(table) != 200 or any(sum(int(row[k]) for k in ("success", "fall", "timeout")) != 1
                                for row in table):
        raise ValueError("评估回合数或结局数据不完整")
    return [np.mean([float(record[key]) for record in table])
            for key in EVAL_METRICS]


def summarize(root, target_comparison=False):
    """对齐十个种子的400轮数据，生成学习曲线与最终评估表。"""
    methods = tuple(f"mappo_{mode}" for mode in TARGET_MODES) if target_comparison else METHODS
    # 训练曲线按种子汇总同一轮的采样回报，评估表单独统计固定场景。
    summary_rows, all_curves = [], []
    endpoints_by_method = {}
    iterations = np.arange(1, ITERATIONS + 1)
    figure, axis = plt.subplots(figsize=(7, 4.3), layout="constrained")
    if not target_comparison:
        heuristic = evaluation(root / "heuristic" / "evaluation.csv")
        summary_rows.append(("heuristic", *heuristic))
        axis.axhline(heuristic[0], color="0.35", linestyle="--", label="Heuristic")
    for method in methods:
        train_return, endpoints = [], []
        for seed in SEEDS:
            run = root / method / f"seed_{seed}"
            table = rows(run / "training.csv")
            if [int(row["env_steps"]) for row in table] != list(iterations * STEPS_PER_ITERATION):
                raise ValueError(f"{method}种子{seed}的采样记录与论文预算不一致")
            train_return.append([float(row["episode_reward_mean"]) for row in table])
            endpoints.append(evaluation(run / "evaluation.csv"))
        mean, std = np.mean(train_return, axis=0), np.std(train_return, axis=0)
        all_curves.extend((method, i, STEPS_PER_ITERATION * i, a, b)
                          for i, a, b in zip(iterations, mean, std))
        summary_rows.append((method, *np.mean(endpoints, axis=0)))
        endpoints_by_method[method] = np.asarray(endpoints)
        color = COLORS[method]
        axis.plot(iterations, mean, color=color, label=LABELS[method])
        axis.fill_between(iterations, mean - std, mean + std, color=color, alpha=0.16)
    axis.set(xlabel="Training iteration", ylabel="Mean episode return", xlim=(0, ITERATIONS))
    axis.grid(axis="y", alpha=0.24)
    axis.legend(frameon=False)
    figure.savefig(root / "learning_curves.png", dpi=180)
    plt.close(figure)
    write_table(root / "learning_curves.csv",
                ("method", "iteration", "env_steps", "mean", "std"), all_curves)
    write_table(root / "summary.csv",
                ("method", *EVAL_METRICS), summary_rows)
    if target_comparison:
        # 同一随机种子下，差值取缓存组减去补零组。
        differences = endpoints_by_method["mappo_memory"] - endpoints_by_method["mappo_masked"]
        write_table(root / "paired_differences.csv",
                    ("seed", *(f"{metric}_delta" for metric in EVAL_METRICS)),
                    ((seed, *delta) for seed, delta in zip(SEEDS, differences)))


def compare_horizons(short_root, long_root):
    """比较不同回合上限下的评估结果。

    Args:
        short_root: 200步训练目录，含400步延长评估。
        long_root: 400步训练目录，含200步独立评估。汇总表写入该目录。
    """
    records = []
    for method in METHODS:
        for limit, root in ((HORIZON, short_root), (EXTENDED_HORIZON, long_root)):
            for deadline in (HORIZON, EXTENDED_HORIZON):
                # IPPO有一局在独立评估和截断长轨迹时结局不同，因此使用各自的评估记录。
                filename = "evaluation.csv" if deadline == limit else f"evaluation_{deadline}.csv"
                values = [evaluation(root / method / f"seed_{seed}" / filename) for seed in SEEDS]
                _, success, fall, timeout = np.mean(values, axis=0)
                records.append((method, limit, deadline, len(values) * 200,
                                round(success, 6), round(timeout, 6), round(fall, 6)))
    write_table(long_root / "horizon_comparison.csv",
                ("method", "training_horizon", "evaluation_horizon", "episodes",
                 "success_rate", "timeout_rate", "fall_rate"), records)


def main():
    """汇总单组实验或比较两种训练回合上限。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--target-comparison", action="store_true")
    group.add_argument("--compare-with", type=Path, help="与200步训练记录配对的400步训练目录")
    args = parser.parse_args()
    root = args.results or Path("results_target_comparison" if args.target_comparison else "results")
    if args.compare_with is not None:
        compare_horizons(root, args.compare_with)
    else:
        summarize(root, args.target_comparison)


if __name__ == "__main__":
    main()
