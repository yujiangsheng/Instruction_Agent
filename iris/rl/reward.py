"""奖励模型 —— 将用户反馈转化为数值奖励信号。

奖励来源：
- 用户显式反馈（肯定/否定/修正）
- 操作置信度与实际结果的匹配
- 对话效率（减少不必要的澄清轮次）
- 自我一致性（操作与历史偏好的吻合度）

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any

logger = logging.getLogger("iris.rl")


class FeedbackType(Enum):
    """反馈类型枚举。"""

    POSITIVE = "positive"           # 用户表示肯定
    NEGATIVE = "negative"           # 用户表示否定
    CORRECTION = "correction"       # 用户提供修正
    NO_FEEDBACK = "no_feedback"     # 用户未给出反馈（默认视为接受）
    CLARIFY_SUCCESS = "clarify_ok"  # 澄清后成功执行
    CLARIFY_ABANDON = "clarify_no"  # 澄清后用户放弃


@dataclass
class RewardConfig:
    """奖励超参数。"""

    positive_reward: float = 1.0
    negative_reward: float = -1.0
    correction_reward: float = -0.5
    no_feedback_reward: float = 0.3       # 无反馈 = 隐式接受
    clarify_success_reward: float = 0.5
    clarify_abandon_reward: float = -0.3
    parse_failure_penalty: float = -0.8
    unnecessary_clarify_penalty: float = -0.2
    confidence_bonus_scale: float = 0.2   # 高置信且正确时的额外奖励
    preference_match_bonus: float = 0.15  # 操作与用户偏好匹配的奖励
    efficiency_bonus: float = 0.1         # 一次成功执行的效率奖励


class RewardModel:
    """从用户反馈和上下文推导 RL 奖励信号。"""

    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or RewardConfig()

    def compute_reward(
        self,
        feedback_type: FeedbackType,
        confidence: float = 0.8,
        success: bool = True,
        num_operations: int = 0,
        matched_preference: bool = False,
        was_clarify: bool = False,
        turns_to_resolve: int = 1,
    ) -> float:
        """计算综合奖励。

        Parameters
        ----------
        feedback_type : FeedbackType
            用户反馈类型。
        confidence : float
            LLM 输出的置信度。
        success : bool
            是否成功解析。
        num_operations : int
            输出的操作数量。
        matched_preference : bool
            操作是否匹配用户已知偏好。
        was_clarify : bool
            本轮是否为澄清/确认型。
        turns_to_resolve : int
            从指令到最终执行经过的对话轮数。

        Returns
        -------
        float
            综合奖励值。
        """
        cfg = self.config

        if not success:
            return cfg.parse_failure_penalty

        # 基础奖励
        base = self._feedback_to_reward(feedback_type)

        # 置信度加成：高置信且正确时奖励更多
        confidence_bonus = 0.0
        if feedback_type in (FeedbackType.POSITIVE, FeedbackType.NO_FEEDBACK):
            confidence_bonus = confidence * cfg.confidence_bonus_scale

        # 用户偏好匹配加成
        pref_bonus = cfg.preference_match_bonus if matched_preference else 0.0

        # 效率加成：单轮完成更好
        efficiency = cfg.efficiency_bonus / max(turns_to_resolve, 1)

        # 不必要的澄清惩罚
        unnecessary_clarify = 0.0
        if was_clarify and feedback_type == FeedbackType.CLARIFY_ABANDON:
            unnecessary_clarify = cfg.unnecessary_clarify_penalty

        total = base + confidence_bonus + pref_bonus + efficiency + unnecessary_clarify
        logger.debug(
            "奖励计算: base=%.2f conf_bonus=%.2f pref=%.2f eff=%.2f clarify=%.2f → total=%.2f",
            base, confidence_bonus, pref_bonus, efficiency, unnecessary_clarify, total,
        )
        return total

    def _feedback_to_reward(self, feedback_type: FeedbackType) -> float:
        cfg = self.config
        mapping = {
            FeedbackType.POSITIVE: cfg.positive_reward,
            FeedbackType.NEGATIVE: cfg.negative_reward,
            FeedbackType.CORRECTION: cfg.correction_reward,
            FeedbackType.NO_FEEDBACK: cfg.no_feedback_reward,
            FeedbackType.CLARIFY_SUCCESS: cfg.clarify_success_reward,
            FeedbackType.CLARIFY_ABANDON: cfg.clarify_abandon_reward,
        }
        return mapping.get(feedback_type, 0.0)

    @staticmethod
    def infer_feedback_type(
        intent_type: str,
        user_response: str | None = None,
        has_correction: bool = False,
    ) -> FeedbackType:
        """从上下文推断反馈类型。"""
        if has_correction:
            return FeedbackType.CORRECTION

        if intent_type == "feedback_ack" and user_response:
            lowered = user_response.strip().lower()
            positive_keywords = {"对", "好的", "没错", "是的", "嗯", "可以", "行", "ok", "yes", "好"}
            negative_keywords = {"不", "不是", "不对", "算了", "错了", "no", "不行", "重来"}
            if any(kw in lowered for kw in positive_keywords):
                return FeedbackType.POSITIVE
            if any(kw in lowered for kw in negative_keywords):
                return FeedbackType.NEGATIVE

        if intent_type == "clarify":
            if user_response:
                return FeedbackType.CLARIFY_SUCCESS
            return FeedbackType.CLARIFY_ABANDON

        return FeedbackType.NO_FEEDBACK
