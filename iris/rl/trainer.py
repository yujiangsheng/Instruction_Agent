"""RL 训练器 —— 管理训练循环与模型持久化。

职责：
- 从经验缓冲区采样并训练策略网络
- 定期保存模型权重
- 跟踪训练指标（损失、奖励、epsilon 等）
- 支持在线增量训练和离线批量训练

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from iris.rl.experience import ExperienceBuffer, Transition
from iris.rl.policy import RLPolicyAgent
from iris.rl.reward import FeedbackType, RewardModel
from iris.rl.state import StateEncoder

logger = logging.getLogger("iris.rl")


class RLTrainer:
    """深度强化学习训练管理器。

    Parameters
    ----------
    policy_agent : RLPolicyAgent
        DQN 策略智能体。
    experience_buffer : ExperienceBuffer
        经验回放缓冲区。
    reward_model : RewardModel
        奖励模型。
    state_encoder : StateEncoder
        状态编码器。
    batch_size : int
        训练批次大小。
    train_interval : int
        每 N 次交互后触发一次训练。
    save_interval : int
        每 N 次训练后保存一次权重。
    model_save_path : str | Path
        模型权重保存路径。
    min_buffer_size : int
        缓冲区中最少需要的经验数才开始训练。
    """

    def __init__(
        self,
        policy_agent: RLPolicyAgent,
        experience_buffer: ExperienceBuffer,
        reward_model: RewardModel | None = None,
        state_encoder: StateEncoder | None = None,
        batch_size: int = 32,
        train_interval: int = 5,
        save_interval: int = 20,
        model_save_path: str | Path = "iris_dqn.json",
        min_buffer_size: int = 50,
    ) -> None:
        self.agent = policy_agent
        self.buffer = experience_buffer
        self.reward_model = reward_model or RewardModel()
        self.encoder = state_encoder or StateEncoder()
        self.batch_size = batch_size
        self.train_interval = train_interval
        self.save_interval = save_interval
        self.model_save_path = str(model_save_path)
        self.min_buffer_size = min_buffer_size

        self._interaction_count = 0
        self._train_count = 0
        self._cumulative_reward = 0.0
        self._episode_rewards: list[float] = []

    # ============================================================
    # 在线学习接口
    # ============================================================

    def record_experience(
        self,
        state: list[float],
        action: int,
        reward: float,
        next_state: list[float] | None,
        done: bool = False,
        user_id: str = "default",
        instruction: str = "",
    ) -> None:
        """记录一条在线经验并按需触发训练。"""
        transition = Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            priority=abs(reward) + 0.1,  # TD-error 近似
            user_id=user_id,
            instruction=instruction,
        )
        self.buffer.push(transition)

        self._interaction_count += 1
        self._cumulative_reward += reward
        self._episode_rewards.append(reward)

        # 按间隔触发训练
        if (
            self._interaction_count % self.train_interval == 0
            and len(self.buffer) >= self.min_buffer_size
        ):
            self.train_step()

    def train_step(self) -> float:
        """执行一步训练（从缓冲区采样 + 梯度更新）。

        Returns
        -------
        float
            本步训练损失。
        """
        # 优先级采样
        transitions = self.buffer.sample_prioritized(self.batch_size)
        if not transitions:
            return 0.0

        # 转换为 agent.train_batch 需要的格式
        batch = [
            {
                "state": t.state,
                "action": t.action,
                "reward": t.reward,
                "next_state": t.next_state,
                "done": t.done,
            }
            for t in transitions
        ]
        loss = self.agent.train_batch(batch)

        self._train_count += 1

        # 记录指标
        avg_reward = (
            sum(self._episode_rewards[-100:]) / len(self._episode_rewards[-100:])
            if self._episode_rewards
            else 0.0
        )
        self.buffer.log_metrics(
            episode=self._train_count,
            total_reward=avg_reward,
            avg_loss=loss,
            epsilon=self.agent.epsilon,
            steps=self._interaction_count,
        )

        logger.info(
            "RL 训练 #%d: loss=%.4f, avg_reward=%.3f, epsilon=%.3f, buffer=%d",
            self._train_count,
            loss,
            avg_reward,
            self.agent.epsilon,
            len(self.buffer),
        )

        # 定期保存
        if self._train_count % self.save_interval == 0:
            self.save()

        return loss

    # ============================================================
    # 离线批量训练
    # ============================================================

    def train_offline(self, num_epochs: int = 10) -> list[float]:
        """使用缓冲区中的所有经验进行离线训练。

        Returns
        -------
        list[float]
            每个 epoch 的平均损失。
        """
        losses = []
        buffer_size = len(self.buffer)
        if buffer_size < self.min_buffer_size:
            logger.warning(
                "缓冲区经验不足 (%d < %d)，跳过离线训练",
                buffer_size,
                self.min_buffer_size,
            )
            return losses

        logger.info("开始离线训练: %d epochs, buffer_size=%d", num_epochs, buffer_size)

        for epoch in range(num_epochs):
            # 每个 epoch 多次采样
            epoch_losses = []
            steps_per_epoch = max(buffer_size // self.batch_size, 1)
            for _ in range(steps_per_epoch):
                loss = self.train_step()
                epoch_losses.append(loss)
            avg_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
            losses.append(avg_loss)
            logger.info("Epoch %d/%d: avg_loss=%.4f", epoch + 1, num_epochs, avg_loss)

        self.save()
        return losses

    # ============================================================
    # 从用户反馈快速学习
    # ============================================================

    def learn_from_dialogue(
        self,
        state: list[float],
        action: int,
        feedback_type: FeedbackType,
        confidence: float = 0.8,
        success: bool = True,
        num_operations: int = 0,
        matched_preference: bool = False,
        was_clarify: bool = False,
        turns_to_resolve: int = 1,
        next_state: list[float] | None = None,
        user_id: str = "default",
        instruction: str = "",
    ) -> float:
        """便捷接口：从一轮对话结果中学习。

        自动计算奖励并存入经验缓冲区。

        Returns
        -------
        float
            计算得到的奖励值。
        """
        reward = self.reward_model.compute_reward(
            feedback_type=feedback_type,
            confidence=confidence,
            success=success,
            num_operations=num_operations,
            matched_preference=matched_preference,
            was_clarify=was_clarify,
            turns_to_resolve=turns_to_resolve,
        )
        self.record_experience(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            user_id=user_id,
            instruction=instruction,
        )
        return reward

    # ============================================================
    # 持久化
    # ============================================================

    def save(self) -> None:
        """保存策略网络权重。"""
        self.agent.save(self.model_save_path)

    def load(self) -> None:
        """加载策略网络权重。"""
        if Path(self.model_save_path).exists():
            self.agent.load(self.model_save_path)

    # ============================================================
    # 统计
    # ============================================================

    @property
    def stats(self) -> dict[str, Any]:
        """返回训练统计。"""
        recent = self._episode_rewards[-100:] if self._episode_rewards else []
        return {
            "interactions": self._interaction_count,
            "train_steps": self._train_count,
            "buffer_size": len(self.buffer),
            "avg_reward_100": round(sum(recent) / max(len(recent), 1), 4),
            "cumulative_reward": round(self._cumulative_reward, 4),
            **self.agent.stats,
        }
