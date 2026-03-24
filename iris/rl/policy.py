"""DQN 策略网络 —— 深度 Q 网络决策层。

在 LLM 输出之上学习一个轻量级决策网络：
- 输入: 状态向量 (STATE_DIM = 64)
- 网络: 64 → 128 → 64 → 5 三层 MLP (ReLU)
- 输出: 各动作的 Q 值 (EXECUTE/CLARIFY/BOOST/REDUCE/SEEK_FEEDBACK)
- 训练: 经验回放 + 目标网络 + epsilon-greedy

使用纯 NumPy 实现，零额外框架依赖（float32 精度 + 数值稳定性保护）。

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np

from iris.rl.state import STATE_DIM

logger = logging.getLogger("iris.rl")


class RLAction(IntEnum):
    """RL 决策动作空间。"""

    EXECUTE = 0            # 直接执行 LLM 输出
    CLARIFY = 1            # 主动向用户确认/澄清
    BOOST_CONFIDENCE = 2   # 提升置信度（利用历史经验强化）
    REDUCE_OPERATIONS = 3  # 裁剪低置信操作
    SEEK_FEEDBACK = 4      # 执行后主动请求用户反馈

    @classmethod
    def size(cls) -> int:
        return len(cls)

    @classmethod
    def describe(cls, action: int) -> str:
        descriptions = {
            0: "直接执行",
            1: "主动确认",
            2: "提升置信",
            3: "裁剪操作",
            4: "请求反馈",
        }
        return descriptions.get(action, "未知")


@dataclass
class RLDecision:
    """RL 策略的输出决策。"""

    action: RLAction
    q_values: list[float]
    state: list[float]
    is_exploring: bool = False  # 是否为探索性决策


# ============================================================
# NumPy DQN 实现（轻量级，零额外深度学习依赖）
# ============================================================


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def _relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(np.float64)


class DQNetwork:
    """基于 NumPy 的 3 层全连接 DQN。

    架构: state_dim → hidden1 → hidden2 → action_dim
    激活: ReLU
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        hidden1: int = 128,
        hidden2: int = 64,
        action_dim: int = RLAction.size(),
        learning_rate: float = 1e-3,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = learning_rate

        # He 初始化（缩小尺度避免溢出）
        scale1 = math.sqrt(2.0 / state_dim) * 0.5
        self.W1 = (np.random.randn(state_dim, hidden1) * scale1).astype(np.float32)
        self.b1 = np.zeros(hidden1, dtype=np.float32)
        scale2 = math.sqrt(2.0 / hidden1) * 0.5
        self.W2 = (np.random.randn(hidden1, hidden2) * scale2).astype(np.float32)
        self.b2 = np.zeros(hidden2, dtype=np.float32)
        scale3 = math.sqrt(2.0 / hidden2) * 0.5
        self.W3 = (np.random.randn(hidden2, action_dim) * scale3).astype(np.float32)
        self.b3 = np.zeros(action_dim, dtype=np.float32)

    def forward(self, state: np.ndarray) -> np.ndarray:
        """前向传播，输出各动作的 Q 值。

        Parameters
        ----------
        state : np.ndarray
            shape (batch, state_dim) 或 (state_dim,)

        Returns
        -------
        np.ndarray
            Q 值，shape 与输入对应。
        """
        if state.ndim == 1:
            state = state.reshape(1, -1)
        state = np.asarray(state, dtype=np.float32)

        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            self._z1 = np.clip(state @ self.W1 + self.b1, -50, 50)
            self._h1 = _relu(self._z1)
            self._z2 = np.clip(self._h1 @ self.W2 + self.b2, -50, 50)
            self._h2 = _relu(self._z2)
            q = self._h2 @ self.W3 + self.b3
        self._input = state
        # 清理可能的 NaN（极端情况）
        q = np.nan_to_num(q, nan=0.0, posinf=50.0, neginf=-50.0)
        return q

    def backward(self, q_pred: np.ndarray, q_target: np.ndarray) -> float:
        """反向传播 + 参数更新（MSE 损失）。

        Returns
        -------
        float
            MSE 损失值。
        """
        batch_size = q_pred.shape[0]
        delta = (q_pred - q_target) / batch_size
        loss = float(np.nanmean((q_pred - q_target) ** 2))

        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            # 第三层
            dW3 = self._h2.T @ delta
            db3 = delta.sum(axis=0)

            # 第二层
            dh2 = delta @ self.W3.T
            dz2 = dh2 * _relu_grad(self._z2)
            dW2 = self._h1.T @ dz2
            db2 = dz2.sum(axis=0)

            # 第一层
            dh1 = dz2 @ self.W2.T
            dz1 = dh1 * _relu_grad(self._z1)
            dW1 = self._input.T @ dz1
            db1 = dz1.sum(axis=0)

        # 梯度裁剪 + NaN 清理
        max_grad = 1.0
        for grad in [dW1, dW2, dW3, db1, db2, db3]:
            np.nan_to_num(grad, copy=False, nan=0.0, posinf=max_grad, neginf=-max_grad)
            np.clip(grad, -max_grad, max_grad, out=grad)

        # SGD 更新
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3

        return loss

    def copy_from(self, other: DQNetwork) -> None:
        """从另一个网络复制权重（用于目标网络更新）。"""
        self.W1 = other.W1.copy()
        self.b1 = other.b1.copy()
        self.W2 = other.W2.copy()
        self.b2 = other.b2.copy()
        self.W3 = other.W3.copy()
        self.b3 = other.b3.copy()

    def save(self, path: str | Path) -> None:
        """保存模型权重。"""
        data = {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
            "W3": self.W3.tolist(),
            "b3": self.b3.tolist(),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "lr": self.lr,
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")
        logger.info("DQN 权重已保存到 %s", path)

    def load(self, path: str | Path) -> None:
        """加载模型权重。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.W1 = np.array(data["W1"])
        self.b1 = np.array(data["b1"])
        self.W2 = np.array(data["W2"])
        self.b2 = np.array(data["b2"])
        self.W3 = np.array(data["W3"])
        self.b3 = np.array(data["b3"])
        logger.info("DQN 权重已从 %s 加载", path)


# ============================================================
# RL 策略智能体
# ============================================================


class RLPolicyAgent:
    """深度 Q 网络策略智能体。

    核心决策逻辑：
    1. 将当前对话状态编码为特征向量
    2. 通过 DQN 计算各动作的 Q 值
    3. 使用 epsilon-greedy 策略选择动作
    4. 收集反馈后更新经验并训练

    Parameters
    ----------
    model_path : str | Path | None
        预训练权重路径，若存在则自动加载。
    epsilon : float
        探索率初始值。
    epsilon_min : float
        探索率下限。
    epsilon_decay : float
        每步探索率衰减因子。
    gamma : float
        折扣因子。
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        epsilon: float = 0.3,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        gamma: float = 0.95,
        learning_rate: float = 1e-3,
    ) -> None:
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.gamma = gamma

        self.policy_net = DQNetwork(learning_rate=learning_rate)
        self.target_net = DQNetwork(learning_rate=learning_rate)
        self.target_net.copy_from(self.policy_net)

        self._steps = 0
        self._target_update_freq = 50  # 每 N 步更新目标网络

        self._model_path = str(model_path) if model_path else None
        if self._model_path and os.path.exists(self._model_path):
            self.policy_net.load(self._model_path)
            self.target_net.copy_from(self.policy_net)

    def select_action(self, state: list[float]) -> RLDecision:
        """根据当前状态选择动作。

        使用 epsilon-greedy 策略在利用和探索之间平衡。
        """
        state_np = np.array(state, dtype=np.float64).reshape(1, -1)
        q_values = self.policy_net.forward(state_np).flatten()
        q_list = q_values.tolist()

        # epsilon-greedy
        is_exploring = False
        if random.random() < self.epsilon:
            action_idx = random.randint(0, RLAction.size() - 1)
            is_exploring = True
        else:
            action_idx = int(np.argmax(q_values))

        action = RLAction(action_idx)
        return RLDecision(
            action=action,
            q_values=q_list,
            state=state,
            is_exploring=is_exploring,
        )

    def decay_epsilon(self) -> None:
        """衰减探索率。"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self._steps += 1

        # 定期同步目标网络
        if self._steps % self._target_update_freq == 0:
            self.target_net.copy_from(self.policy_net)
            logger.debug("目标网络已同步 (step=%d)", self._steps)

    def train_batch(
        self, transitions: list[dict[str, Any]]
    ) -> float:
        """使用一个批次的经验进行训练。

        Parameters
        ----------
        transitions : list[dict]
            每个 dict 包含 state, action, reward, next_state, done。

        Returns
        -------
        float
            批次平均损失。
        """
        if not transitions:
            return 0.0

        batch_size = len(transitions)
        states = np.array([t["state"] for t in transitions])
        actions = [t["action"] for t in transitions]
        rewards = np.array([t["reward"] for t in transitions])
        dones = np.array([t["done"] for t in transitions])

        # 计算当前 Q 值
        q_pred = self.policy_net.forward(states)

        # 计算目标 Q 值
        next_states = []
        has_next = []
        for t in transitions:
            if t["next_state"] is not None:
                next_states.append(t["next_state"])
                has_next.append(True)
            else:
                next_states.append([0.0] * STATE_DIM)
                has_next.append(False)

        next_states_np = np.array(next_states)
        q_next = self.target_net.forward(next_states_np)
        max_q_next = np.max(q_next, axis=1)

        # 构建训练目标
        q_target = q_pred.copy()
        for i in range(batch_size):
            target = rewards[i]
            if not dones[i] and has_next[i]:
                target += self.gamma * max_q_next[i]
            q_target[i, actions[i]] = target

        # 反向传播
        loss = self.policy_net.backward(q_pred, q_target)
        self.decay_epsilon()

        return loss

    def save(self, path: str | Path | None = None) -> None:
        """保存策略网络权重。"""
        save_path = path or self._model_path
        if save_path:
            self.policy_net.save(save_path)

    def load(self, path: str | Path) -> None:
        """加载策略网络权重。"""
        self.policy_net.load(path)
        self.target_net.copy_from(self.policy_net)

    @property
    def stats(self) -> dict[str, Any]:
        """返回当前策略状态统计。"""
        return {
            "epsilon": round(self.epsilon, 4),
            "steps": self._steps,
            "gamma": self.gamma,
        }
