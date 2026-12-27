"""比较货物随机放置和居中放置时的启发式策略表现。"""

from pathlib import Path

import numpy as np
import torch
from vmas import make_env
from vmas.scenarios.balance import HeuristicPolicy

from .settings import AGENTS, HORIZON


def evaluate_placement(random_position):
    """检查200步基线的回报与横梁支撑状态。

    Args:
        random_position: True沿用主实验的随机放置，False仅将货物移到横梁中心。

    Returns:
        初始横梁及目标坐标(场景数, 4)、逐场景累计回报和到达数。
    """
    env = make_env(
        "balance", num_envs=200, device="cpu", n_agents=AGENTS,
        max_steps=HORIZON, continuous_actions=True, package_mass=5,
        random_package_pos_on_line=random_position,
    )
    obs = env.reset(seed=42719)
    beam = env.scenario.line
    package = env.scenario.package
    layout = torch.cat((beam.state.pos, package.goal.state.pos), dim=1)
    start = (package.state.pos - package.goal.state.pos).norm(dim=1)
    policy = HeuristicPolicy(True)
    active = torch.ones(env.num_envs, dtype=torch.bool)
    total = torch.zeros(env.num_envs, dtype=torch.float64)
    distance = start.clone()
    above = torch.zeros_like(active)
    fallen = torch.zeros_like(active)
    arrived = torch.zeros_like(active)

    for step in range(1, HORIZON + 1):
        actions = [policy.compute_action(o, a.u_range) for o, a in zip(obs, env.agents)]
        obs, rewards, done, infos = env.step(actions)
        total[active] += torch.stack(rewards).mean(dim=0)[active]
        distance[active] = (package.state.pos - package.goal.state.pos).norm(dim=1)[active]
        fallen |= active & (infos[0]["ground_rew"] < 0)
        arrived |= active & env.world.is_overlapping(package, package.goal) & ~fallen

        # 以横梁较高端点为界。所有机器人下缘均高于该点，才能确定无人从下方托举。
        if step in (75, 100, HORIZON) or done.any():
            top = beam.state.pos[:, 1] + beam.shape.length / 2 * beam.state.rot[:, 0].sin().abs()
            bottom = torch.stack([a.state.pos[:, 1] - a.shape.radius for a in env.agents])
            above[active] = (bottom > top).all(dim=0)[active]
        active &= ~done
        if step in (75, 100, HORIZON):
            print(f"第{step}步，平均回报{total.mean():.2f}，全部机器人高于横梁{above.sum()}局")

    # 每步距离差相加后只剩首尾之差，落地时再扣10分。
    expected = 100 * (start - distance) - 10 * fallen.float()
    torch.testing.assert_close(total, expected.double(), rtol=0, atol=1e-3)
    print(f"平均距离从{start.mean():.5f}降至{distance.mean():.5f}，"
          f"到达{arrived.sum()}局，落地{fallen.sum()}局，超时{(~(arrived | fallen)).sum()}局")
    return layout, total.numpy(), int(arrived.sum())


def main():
    """用历史记录校验随机组，并检查两组的横梁和目标坐标是否相同。"""
    torch.set_num_threads(1)
    print("随机放置（主实验）")
    layout, baseline, goals = evaluate_placement(True)
    path = Path(__file__).resolve().parents[1] / "results" / "heuristic" / "evaluation.csv"
    saved = np.genfromtxt(path, names=True, delimiter=",")
    np.testing.assert_array_equal(saved["scenario"], np.arange(len(baseline)))
    # 不同CPU和PyTorch版本的浮点误差会随接触碰撞累积。
    np.testing.assert_allclose(baseline, saved["episode_return"], rtol=0, atol=0.01)
    if goals != saved["success"].sum():
        raise ValueError("随机组到达总数与存档不一致")
    print("居中放置（位置对照）")
    centered, _, _ = evaluate_placement(False)
    torch.testing.assert_close(centered, layout, atol=0, rtol=0)


if __name__ == "__main__":
    main()
