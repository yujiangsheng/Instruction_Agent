"""工作记忆 —— 会话内短期上下文。

维护当前对话的滑动窗口，包括：
- 最近 N 轮用户指令及 Iris 的回复
- 每轮解析结果、意图类型、置信度
- 待确认的操作（Iris 提出确认时暂存）

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Turn:
    """一轮对话记录。"""

    # 用户侧
    instruction: str
    # Iris 侧
    reply: str = ""
    intent_type: str = "explicit"  # explicit / implicit / clarify / feedback_ack
    operations: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 1.0
    timestamp: float = field(default_factory=time.time)
    feedback: str | None = None  # 用户对本轮结果的反馈


class WorkingMemory:
    """会话级工作记忆。

    Parameters
    ----------
    max_turns : int
        保留的最大对话轮数。
    """

    def __init__(self, max_turns: int = 20) -> None:
        self._history: deque[Turn] = deque(maxlen=max_turns)
        self._session_start: float = time.time()
        # 待确认的操作（当 Iris 发出 clarify 时暂存提议的操作）
        self._pending_operations: list[dict[str, Any]] = []
        self._pending_instruction: str = ""

    # ---- 写入 ----

    def add_turn(
        self,
        instruction: str,
        operations: list[dict[str, Any]],
        reply: str = "",
        intent_type: str = "explicit",
        confidence: float = 1.0,
        feedback: str | None = None,
    ) -> None:
        self._history.append(
            Turn(
                instruction=instruction,
                operations=operations,
                reply=reply,
                intent_type=intent_type,
                confidence=confidence,
                feedback=feedback,
            )
        )

    def add_feedback_to_last(self, feedback: str) -> None:
        """为最近一轮补充反馈。"""
        if self._history:
            self._history[-1].feedback = feedback

    def set_pending(
        self, instruction: str, operations: list[dict[str, Any]]
    ) -> None:
        """暂存待确认的操作（clarify 场景）。"""
        self._pending_instruction = instruction
        self._pending_operations = list(operations)

    def pop_pending(self) -> tuple[str, list[dict[str, Any]]]:
        """取出并清空待确认操作。"""
        inst = self._pending_instruction
        ops = self._pending_operations
        self._pending_instruction = ""
        self._pending_operations = []
        return inst, ops

    @property
    def has_pending(self) -> bool:
        return bool(self._pending_operations)

    # ---- 读取 ----

    @property
    def turns(self) -> list[Turn]:
        return list(self._history)

    @property
    def last_turn(self) -> Turn | None:
        return self._history[-1] if self._history else None

    def build_chat_messages(self, max_recent: int = 10) -> list[dict[str, str]]:
        """构建用于 LLM 多轮对话的 messages 列表。

        返回 [{"role": "user"/"assistant", "content": "..."}]
        """
        recent = list(self._history)[-max_recent:]
        messages: list[dict[str, str]] = []
        for t in recent:
            messages.append({"role": "user", "content": t.instruction})
            if t.reply:
                messages.append({"role": "assistant", "content": t.reply})
        return messages

    def to_prompt_context(self, max_recent: int = 5) -> str:
        """生成供 prompt 注入的会话上下文文本。"""
        recent = list(self._history)[-max_recent:]
        if not recent:
            return ""
        lines = ["【近期对话记录】"]
        for i, t in enumerate(recent, 1):
            ops_brief = ", ".join(op["action"] for op in t.operations) or "无"
            intent_label = {
                "explicit": "明确指令",
                "implicit": "隐式意图",
                "clarify": "确认中",
                "feedback_ack": "用户反馈",
            }.get(t.intent_type, t.intent_type)
            line = f"{i}. 用户: \"{t.instruction}\""
            if t.reply:
                line += f"\n   Iris: \"{t.reply}\""
            line += f"\n   → [{intent_label}] 操作: [{ops_brief}] 置信度: {t.confidence:.1f}"
            if t.feedback:
                line += f"\n   用户反馈: {t.feedback}"
            lines.append(line)
        return "\n".join(lines)

    def clear(self) -> None:
        self._history.clear()
        self._pending_operations.clear()
        self._pending_instruction = ""
        self._session_start = time.time()
