"""状态编码器 —— 将对话上下文编码为固定维度特征向量。

编码以下维度的信息（共 64 维）：
- [0:32]  指令文本特征（哈希特征 + 长度 + 关键词指示）
- [32:36] 意图类型 one-hot
- [36:40] LLM 输出特征（置信度、操作数、记忆、轮次）
- [40:48] 会话状态特征（pending、反馈率、修正数、语言指示）
- [48:56] 用户历史特征（操作频率分布哈希）
- [56:64] 保留/填充

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import hashlib
import math
from typing import Any


# 意图类型到 one-hot 编码的映射
_INTENT_TYPES = ["explicit", "implicit", "clarify", "feedback_ack"]

# 状态向量总维度
STATE_DIM = 64


def _hash_features(text: str, dim: int = 32) -> list[float]:
    """将文本哈希到固定维度的特征向量（哈希技巧）。

    使用 MurmurHash 风格的多重哈希，将文本映射到 [-1, 1] 空间。
    """
    features = [0.0] * dim
    if not text:
        return features

    # 对每个字符/词产生哈希
    tokens = list(text)
    for i, ch in enumerate(tokens):
        # 使用 MD5 的不同字节作为多重哈希
        h = hashlib.md5(f"{ch}_{i}".encode()).hexdigest()
        for j in range(min(dim, 16)):
            byte_val = int(h[j * 2: j * 2 + 2], 16)
            bucket = byte_val % dim
            sign = 1.0 if (byte_val // dim) % 2 == 0 else -1.0
            features[bucket] += sign

    # L2 归一化
    norm = math.sqrt(sum(x * x for x in features)) or 1.0
    return [x / norm for x in features]


class StateEncoder:
    """将对话上下文编码为 RL 状态向量。

    输出维度: STATE_DIM (64)
    """

    def __init__(self) -> None:
        self.state_dim = STATE_DIM

    def encode(
        self,
        instruction: str,
        confidence: float = 0.8,
        intent_type: str = "explicit",
        num_operations: int = 0,
        has_memory_context: bool = False,
        conversation_turn: int = 0,
        has_pending: bool = False,
        positive_feedback_count: int = 0,
        negative_feedback_count: int = 0,
        user_top_operations: list[str] | None = None,
        correction_count: int = 0,
    ) -> list[float]:
        """编码当前对话状态为特征向量。

        Returns
        -------
        list[float]
            长度为 STATE_DIM 的特征向量。
        """
        features: list[float] = []

        # [0:32] 指令文本哈希特征
        text_feats = _hash_features(instruction, dim=32)
        features.extend(text_feats)

        # [32:36] 意图类型 one-hot
        intent_onehot = [0.0] * len(_INTENT_TYPES)
        if intent_type in _INTENT_TYPES:
            intent_onehot[_INTENT_TYPES.index(intent_type)] = 1.0
        features.extend(intent_onehot)

        # [36] LLM 置信度
        features.append(confidence)

        # [37] 操作数量（归一化到 0-1）
        features.append(min(num_operations / 10.0, 1.0))

        # [38] 是否有记忆上下文
        features.append(1.0 if has_memory_context else 0.0)

        # [39] 对话轮次（归一化）
        features.append(min(conversation_turn / 20.0, 1.0))

        # [40] 是否有 pending 操作
        features.append(1.0 if has_pending else 0.0)

        # [41] 正向反馈率
        total_fb = positive_feedback_count + negative_feedback_count
        features.append(
            positive_feedback_count / max(total_fb, 1)
        )

        # [42] 负向反馈率
        features.append(
            negative_feedback_count / max(total_fb, 1)
        )

        # [43] 修正次数（归一化）
        features.append(min(correction_count / 20.0, 1.0))

        # [44] 指令长度（归一化）
        features.append(min(len(instruction) / 100.0, 1.0))

        # [45] 是否包含疑问词
        question_words = {"吗", "呢", "么", "?", "？", "什么", "哪", "怎么", "几"}
        features.append(
            1.0 if any(w in instruction for w in question_words) else 0.0
        )

        # [46] 是否包含否定词
        negative_words = {"不", "没", "别", "甭", "勿", "莫", "不要", "算了"}
        features.append(
            1.0 if any(w in instruction for w in negative_words) else 0.0
        )

        # [47] 是否包含情感/抱怨词
        emotion_words = {"热", "冷", "暗", "亮", "吵", "烦", "困", "累", "无聊", "闷"}
        features.append(
            1.0 if any(w in instruction for w in emotion_words) else 0.0
        )

        # [48:56] 用户 Top 操作分布（8 维 padding）
        top_ops = user_top_operations or []
        ops_feats = _hash_features(" ".join(top_ops[:5]), dim=8)
        features.extend(ops_feats)

        # [56:64] 填充到 STATE_DIM
        padding_needed = STATE_DIM - len(features)
        if padding_needed > 0:
            features.extend([0.0] * padding_needed)
        elif padding_needed < 0:
            features = features[:STATE_DIM]

        return features

    def encode_next_state(
        self,
        current_state: list[float],
        reward: float,
        new_feedback_type: str = "none",
    ) -> list[float]:
        """编码转移后的下一个状态。

        基于当前状态加入奖励信号和反馈信息的扰动。
        """
        next_state = list(current_state)
        # 将奖励信号注入状态的最后几个维度
        if len(next_state) >= STATE_DIM:
            next_state[STATE_DIM - 1] = reward
            # 更新反馈率维度
            if new_feedback_type == "positive" and len(next_state) > 41:
                next_state[41] = min(next_state[41] + 0.05, 1.0)
            elif new_feedback_type == "negative" and len(next_state) > 42:
                next_state[42] = min(next_state[42] + 0.05, 1.0)
        return next_state
