"""按GPU分配不同算法和随机种子的训练任务。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from .settings import EXTENDED_HORIZON, HORIZON, METHODS, SEEDS, TARGET_MODES, output_directory


def run_lane(jobs, device, output, horizon):
    """在同一块GPU上依次训练，每次单独启动一个RLlib进程。"""
    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": device, "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    for method, seed, target_mode in jobs:
        subprocess.run([
            sys.executable, "-m", "balance.run", method, "--seed", str(seed),
            "--output", str(output), "--target-mode", target_mode, "--horizon", str(horizon),
        ], env=environment, check=True)


def main():
    """并行运行训练任务，全部结束后汇总结果。"""
    parser = argparse.ArgumentParser(description="批量运行Balance复现或间歇目标观测实验")
    parser.add_argument("--devices", nargs="+", default=["0"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--horizon", type=int, choices=(HORIZON, EXTENDED_HORIZON),
                        help="单局步数上限，三种基线默认400步，缺测实验默认200步")
    parser.add_argument("--target-comparison", action="store_true")
    args = parser.parse_args()
    if len(set(args.devices)) != len(args.devices):
        parser.error("GPU设备号不能重复")
    horizon = args.horizon or (HORIZON if args.target_comparison else EXTENDED_HORIZON)
    output = args.output or output_directory(horizon, args.target_comparison)
    if args.target_comparison:
        # 每两个种子调换一次顺序，减少补零和缓存任务固定分配到同一张卡的情况。
        jobs = [
            ("mappo", seed, mode) for seed in SEEDS
            for mode in (TARGET_MODES if seed % 4 < 2 else TARGET_MODES[::-1])
        ]
    else:
        subprocess.run([
            sys.executable, "-m", "balance.run", "heuristic",
            "--output", str(output), "--horizon", str(horizon),
        ], check=True)
        jobs = [(method, seed, "full") for seed in SEEDS for method in METHODS]
    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        tasks = [
            pool.submit(run_lane, jobs[index::len(args.devices)], device, output, horizon)
            for index, device in enumerate(args.devices)
        ]
        for task in tasks:
            task.result()
    command = [sys.executable, "-m", "balance.summary", "--results", str(output)]
    if args.target_comparison:
        command.append("--target-comparison")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
