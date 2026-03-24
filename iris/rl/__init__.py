"""深度强化学习模块 —— 让 Iris 从用户反馈中持续进化。

通过 DQN 策略网络，Iris 在 LLM 输出之上学习一个决策层：
- 何时直接执行 LLM 的解析结果
- 何时主动向用户确认/澄清
- 何时调整置信度或裁剪操作
- 何时主动请求反馈以加速学习

核心组件：
- experience : SQLite 持久化经验回放缓冲区
- reward     : 从用户反馈推导数值奖励
- state      : 将对话上下文编码为固定维度特征向量
- policy     : DQN 策略网络（NumPy 后端）
- trainer    : 离线批量训练与在线增量更新

Author: Jiangsheng Yu
License: MIT
"""

from iris.rl.experience import ExperienceBuffer
from iris.rl.policy import RLDecision, RLPolicyAgent
from iris.rl.reward import RewardModel
from iris.rl.state import StateEncoder
from iris.rl.trainer import RLTrainer

__all__ = [
    "ExperienceBuffer",
    "RewardModel",
    "StateEncoder",
    "RLPolicyAgent",
    "RLDecision",
    "RLTrainer",
]
