"""CPPO、MAPPO和IPPO的网络结构。"""

from torch import nn
from ray.rllib.models.torch.misc import SlimFC, normc_initializer
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2

from .settings import HIDDEN


def network(input_size, output_size, last_gain):
    """构造带Tanh的两层隐藏网络，按指定增益初始化输出层。"""
    widths = (input_size, *HIDDEN)
    layers = [
        SlimFC(before, after, initializer=normc_initializer(1.0), activation_fn="tanh")
        for before, after in zip(widths, widths[1:])
    ]
    layers.append(SlimFC(HIDDEN[-1], output_size, initializer=normc_initializer(last_gain)))
    return nn.Sequential(*layers)


class BalanceModel(TorchModelV2, nn.Module):
    """策略网络和价值网络各自训练，参数互不共享。"""

    def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs):
        """根据输入维度确定两个网络各自读取的观测范围。"""
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        full_size = obs_space.shape[0]
        actor_size = model_config["custom_model_config"]["actor_size"]
        # 只有MAPPO把局部观测和联合观测拼在一起，价值网络需跳过前一段。
        self.critic_offset = actor_size if actor_size < full_size else 0
        self.actor = network(actor_size, num_outputs, 0.01)
        self.critic = network(full_size - self.critic_offset, 1, 0.01)
        self.actor_size = actor_size
        self.last_obs = None

    def forward(self, input_dict, state, seq_lens):
        """计算每条采样记录的连续动作分布参数。

        Args:
            input_dict: RLlib输入，obs_flat的形状为(批量大小, 输入维数)。
            state: RLlib传入的循环网络状态。
            seq_lens: RLlib传入的序列长度，本模型逐条处理记录。

        Returns:
            动作分布参数和原样传出的state，动作采样由RLlib负责。
        """
        self.last_obs = input_dict["obs_flat"].float()
        return self.actor(self.last_obs[:, :self.actor_size]), state

    def value_function(self):
        """根据最近一次前向传播的观测估计状态价值。"""
        return self.critic(self.last_obs[:, self.critic_offset:]).squeeze(-1)
