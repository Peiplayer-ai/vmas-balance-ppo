"""模拟MAPPO每隔几步收到一次目标观测的情况。"""

import numpy as np

from .settings import TARGET_UPDATE_PERIOD

# VMAS Balance观测下标8和9为货物世界坐标减去目标世界坐标。
GOAL = slice(8, 10)


class GoalObservation:
    """在目标观测缺失时，用零值或最近一次目标位置补全。"""

    def __init__(self, raw, mode):
        """按环境和智能体分开存储最近一次收到的目标位置。"""
        self.use_memory = mode == "memory"
        self.goal = np.zeros_like(raw[..., :2])

    def local(self, raw, steps, row=None):
        """构造带目标更新标记的策略局部观测。

        Args:
            raw: 原始观测，形状为(环境数, 智能体数, 观测维数)。
            steps: 各环境的回合步数，重置后为0。
            row: 单环境重置时对应的批次行号，此时raw和steps只含该行。

        Returns:
            dtype与raw相同的局部观测。末维追加标记，1表示本步收到
            目标观测，0表示使用补零或缓存值。
        """
        received = (steps % TARGET_UPDATE_PERIOD == 0)[:, None, None]
        local = raw.copy()
        replacement = 0.0
        if self.use_memory:
            cache = self.goal if row is None else self.goal[row:row + 1]
            # 观测的第4、5列是智能体位置减去货物位置，列号从0开始。
            # 货物会移动，目标固定，因此缓存目标的世界坐标。
            # 每个环境在第0步用新目标覆盖上一回合的缓存。
            package = raw[..., :2] - raw[..., 4:6]
            np.copyto(cache, package - raw[..., GOAL], where=received)
            replacement = package - cache
        local[..., GOAL] = np.where(received, raw[..., GOAL], replacement)
        flag = np.broadcast_to(received, (*raw.shape[:2], 1)).astype(raw.dtype)
        return np.concatenate((local, flag), axis=-1)
