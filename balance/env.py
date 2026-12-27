"""Balance并行环境和固定场景评估。"""

import csv

import gym
import numpy as np
import torch

from ray.rllib.env.base_env import BaseEnv
from vmas import make_env
from vmas.scenarios.balance import HeuristicPolicy

from .goal_observation import GoalObservation
from .settings import AGENTS, HORIZON

EVAL_SEED = 42719
EVAL_FIELDS = ("scenario", "episode_return", "length", "success", "fall", "timeout")


def write_evaluation(path, method, policy=None, target_mode="full", horizon=HORIZON):
    """将200个固定场景的逐局评估结果写入CSV。"""
    staged = path.with_suffix(".tmp")
    with staged.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(EVAL_FIELDS)
        writer.writerows(evaluate_policy(method, EVAL_SEED, 200, policy, target_mode, horizon))
    staged.replace(path)


def make_balance(count, seed, horizon=HORIZON):
    """创建四智能体Balance环境，返回环境和初始观测。"""
    env = make_env(
        "balance", num_envs=count, device="cpu", n_agents=AGENTS,
        max_steps=horizon, continuous_actions=True, package_mass=5,
        random_package_pos_on_line=True,
    )
    # VMAS按智能体返回观测，堆叠后维度为(环境, 智能体, 特征)。
    initial = np.stack([item.numpy() for item in env.reset(seed=seed)], axis=1)
    return env, initial


def observations(raw, method, local=None):
    """生成RLlib策略使用的批量观测。

    Args:
        raw: 原始观测，形状为(环境数, 智能体数, 特征数)。
        method: cppo、mappo或ippo。
        local: MAPPO策略网络的可选局部观测，前两维与raw一致。

    Returns:
        形状为(环境数, 策略条目数, 输入维数)的数组。CPPO每个
        环境只有一个策略条目，MAPPO和IPPO每个智能体各占一条。
    """
    if method == "ippo":
        return raw
    joint = raw.reshape(len(raw), -1)
    if method == "cppo":
        return joint[:, None, :]
    # MAPPO的策略网络读取前面的局部观测，价值网络读取后面的联合观测。
    repeated = np.broadcast_to(joint[:, None, :], (*raw.shape[:2], joint.shape[-1]))
    return np.concatenate((raw if local is None else local, repeated), axis=-1)


def box_spaces(method, obs_size, action_size, target_mode="full"):
    """根据算法确定观测空间和动作空间。"""
    obs = obs_size if method == "ippo" else AGENTS * obs_size
    if method == "mappo":
        obs += obs_size + int(target_mode != "full")
    actions = AGENTS * action_size if method == "cppo" else action_size
    return (gym.spaces.Box(-np.inf, np.inf, shape=(obs,), dtype=np.float32),
            gym.spaces.Box(-1.0, 1.0, shape=(actions,), dtype=np.float32))


def terminal_causes(env, infos):
    """返回到达与落地两个互斥的布尔掩码，形状均为(环境数,)。"""
    # VMAS的ground_rew为负表示货物或支撑杆已落地，同时到达仍计为落地。
    fallen = infos[0]["ground_rew"] < 0
    package = env.scenario.package
    arrived = env.world.is_overlapping(package, package.goal) & ~fallen
    return arrived.numpy(), fallen.numpy()


class VectorBalance(BaseEnv):
    """把一批VMAS环境封装成RLlib的BaseEnv。"""

    def __init__(self, config):
        """初始化各环境的观测、奖励和终止标记。"""
        torch.set_num_threads(1)
        self.method = config["method"]
        self.num_envs = config["count"]
        seed = config["seed"] + 1000 * config.worker_index
        self.env, raw = make_balance(self.num_envs, seed, config.get("horizon", HORIZON))
        self.ids = tuple(range(1 if self.method == "cppo" else AGENTS))
        target_mode = config.get("target_mode", "full")
        self.goal_observation = None if target_mode == "full" else GoalObservation(raw, target_mode)
        self.next_obs = self.observe(raw)
        self.rewards = [None] * self.num_envs
        self.dones = np.zeros(self.num_envs, dtype=np.bool_)
        self.infos = [{} for _ in range(self.num_envs)]
        self._spaces = box_spaces(
            self.method, raw.shape[-1], self.env.action_space.spaces[0].shape[0], target_mode,
        )

    def observe(self, raw, row=None):
        """按回合步数更新MAPPO的局部观测，保留价值网络需要的完整观测。"""
        local = None
        if self.goal_observation is not None:
            steps = self.env.steps.numpy()
            steps = steps if row is None else steps[row:row + 1]
            local = self.goal_observation.local(raw, steps, row)
        return observations(raw, self.method, local)

    @property
    def observation_space(self):
        """返回共享策略的观测空间。"""
        return self._spaces[0]

    @property
    def action_space(self):
        """返回共享策略的动作空间。"""
        return self._spaces[1]

    def get_agent_ids(self):
        """返回RLlib使用的智能体编号集合。"""
        return set(self.ids)

    def poll(self):
        """将本步观测、共享奖励和终止事件转换为RLlib的双层字典。"""
        obs, rewards, dones, info = {}, {}, {}, {}
        for row in range(self.num_envs):
            obs[row] = dict(zip(self.ids, self.next_obs[row]))
            rewards[row] = dict.fromkeys(self.ids, self.rewards[row])
            dones[row] = dict.fromkeys((*self.ids, "__all__"), bool(self.dones[row]))
            info[row] = dict.fromkeys(self.ids, self.infos[row])
        return obs, rewards, dones, info, {}

    def send_actions(self, action_dict):
        """推进所有环境，直到RLlib调用try_reset才重置已结束的回合。"""
        flat = np.asarray([
            [action_dict[row][agent] for agent in self.ids]
            for row in range(self.num_envs)
        ], dtype=np.float32)
        # CPPO输出一组联合动作，VMAS要求按智能体分别传入。
        moves = torch.from_numpy(flat).reshape(self.num_envs, AGENTS, -1)
        obs, rewards, done, infos = self.env.step(list(moves.unbind(dim=1)))
        self.next_obs = self.observe(torch.stack(obs, dim=1).numpy())
        self.rewards = torch.stack(rewards).mean(dim=0).tolist()
        self.dones = done.numpy()
        arrived, fallen = terminal_causes(self.env, infos)
        self.infos = [{"goal": bool(goal), "fall": bool(fall)}
                      for goal, fall in zip(arrived, fallen)]

    def try_reset(self, env_id=None):
        """重置单个环境或整批环境，返回初始观测。"""
        if env_id is None:
            raw = np.stack([item.numpy() for item in self.env.reset()], axis=1)
            batch = enumerate(self.observe(raw))
        else:
            raw = torch.stack(self.env.reset_at(env_id), dim=1).numpy()
            batch = ((env_id, self.observe(raw, env_id)[0]),)
        return {row: dict(zip(self.ids, obs)) for row, obs in batch}


def evaluate_policy(method, seed, count, policy=None, target_mode="full", horizon=HORIZON):
    """用固定种子评估确定性策略或官方启发式策略。

    Args:
        method: 已训练策略的算法名，用于选择观测结构。
        seed: 评估环境的随机种子。
        count: 初始场景数。
        policy: 已训练的RLlib策略，传入None时评估官方启发式策略。
        target_mode: 完整观测、缺测补零或缺测时使用缓存坐标。
        horizon: 单局评估步数上限。

    Returns:
        逐场景迭代器，依次给出场景编号、累计回报、回合长度、
        到达标记、落地标记和超时标记。

    Raises:
        RuntimeError: 仿真行在回合上限处仍未结束。
    """
    env, raw = make_balance(count, seed, horizon)
    heuristic = HeuristicPolicy(True)
    goal_observation = None if target_mode == "full" else GoalObservation(raw, target_mode)
    active = np.ones(count, dtype=np.bool_)
    total = np.zeros(count, dtype=np.float64)
    length = np.zeros(count, dtype=np.int32)
    success = np.zeros(count, dtype=np.bool_)
    fall = np.zeros(count, dtype=np.bool_)
    for _ in range(horizon):
        if policy is None:
            actions = [heuristic.compute_action(torch.from_numpy(raw[:, i]), agent.u_range)
                       for i, agent in enumerate(env.agents)]
        else:
            local = None if goal_observation is None else goal_observation.local(raw, env.steps.numpy())
            seen = observations(raw, method, local)
            action, _, _ = policy.compute_actions(
                seen.reshape(-1, seen.shape[-1]), explore=False,
            )
            moves = torch.as_tensor(action, dtype=torch.float32).reshape(count, AGENTS, -1)
            actions = list(moves.clamp(-1, 1).unbind(dim=1))
        obs, reward, done, infos = env.step(actions)
        raw = torch.stack(obs, dim=1).numpy()
        arrived, fallen = terminal_causes(env, infos)
        # 各环境同步推进，只统计每个场景第一次结束前的奖励和结局，含终止步。
        total += np.where(active, torch.stack(reward).mean(dim=0).numpy(), 0)
        length += active
        success |= active & arrived
        fall |= active & fallen
        active &= ~done.numpy()
        if not active.any():
            break
    if active.any():
        raise RuntimeError("存在未按回合上限结束的仿真行")
    return ((i, total[i], int(length[i]), int(success[i]), int(fall[i]),
             int(not (success[i] or fall[i]))) for i in range(count))
