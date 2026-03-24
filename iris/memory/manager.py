"""统一记忆管理器 —— 协调四层记忆。

MemoryManager 作为 Agent 与记忆系统之间的唯一门面接口，
负责记忆的读写、反馈学习以及上下文组装。

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from iris.memory.external import ExternalMemory
from iris.memory.long_term import LongTermMemory
from iris.memory.persistent import PersistentMemory
from iris.memory.working import WorkingMemory

logger = logging.getLogger("iris.memory")


class MemoryManager:
    """四层记忆统一管理器。

    Parameters
    ----------
    db_path : str | Path
        SQLite 数据库文件路径（长期/持久/外部记忆共用）。
    working_max_turns : int
        工作记忆保留的最大对话轮数。
    """

    def __init__(
        self,
        db_path: str | Path = "iris_memory.db",
        working_max_turns: int = 20,
    ) -> None:
        self.working = WorkingMemory(max_turns=working_max_turns)
        self.long_term = LongTermMemory(db_path=db_path)
        self.persistent = PersistentMemory(db_path=db_path)
        self.external = ExternalMemory(db_path=db_path)

    # ============================================================
    # 会话管理
    # ============================================================

    def new_session(self) -> None:
        """开启新会话，清空工作记忆。"""
        self.working.clear()

    # ============================================================
    # 解析前：组装记忆上下文
    # ============================================================

    def build_memory_context(
        self,
        instruction: str,
        user_id: str = "default",
    ) -> str:
        """为一次指令解析组装所有记忆层的上下文。

        返回待注入 prompt 的综合记忆文本。
        """
        parts: list[str] = []

        # 1) 工作记忆（会话内对话历史）
        working_ctx = self.working.to_prompt_context(max_recent=5)
        if working_ctx:
            parts.append(working_ctx)

        # 2) 长期记忆（用户画像）
        lt_ctx = self.long_term.to_prompt_context(user_id)
        if lt_ctx:
            parts.append(lt_ctx)

        # 3) 持久记忆（经验知识）
        p_ctx = self.persistent.to_prompt_context(instruction)
        if p_ctx:
            parts.append(p_ctx)

        # 4) 外部记忆（RAG + 搜索）
        ext_ctx = self.external.to_prompt_context(instruction, top_k=3)
        if ext_ctx:
            parts.append(ext_ctx)

        return "\n\n".join(parts)

    # ============================================================
    # 解析后：记录到工作记忆 & 更新统计
    # ============================================================

    def after_parse(
        self,
        instruction: str,
        operations: list[dict[str, Any]],
        user_id: str = "default",
    ) -> None:
        """每次产生有效操作后调用，更新长期统计。"""
        actions = [op["action"] for op in operations]
        if actions:
            self.long_term.record_operations(user_id, actions)

    # ============================================================
    # 用户反馈学习
    # ============================================================

    def learn_from_feedback(
        self,
        user_id: str,
        instruction: str,
        wrong_operations: list[dict[str, Any]] | None,
        correct_operations: list[dict[str, Any]],
        feedback_text: str = "",
    ) -> None:
        """从用户反馈中学习，更新长期/持久记忆。

        Parameters
        ----------
        user_id : str
            用户标识。
        instruction : str
            原始指令文本。
        wrong_operations : list | None
            原先的错误解析结果（可为空表示整体错误）。
        correct_operations : list
            用户提供的正确解析结果。
        feedback_text : str
            用户附加的文字反馈。
        """
        # 工作记忆：附加反馈
        self.working.add_feedback_to_last(feedback_text or "用户修正")

        # 持久记忆：记录修正模式
        for op in correct_operations:
            wrong_action = None
            if wrong_operations:
                # 尝试对应找到错误的操作
                for w_op in wrong_operations:
                    if w_op.get("action") != op["action"]:
                        wrong_action = w_op.get("action")
                        break
            self.persistent.record_correction(
                original_text=instruction,
                correct_action=op["action"],
                correct_params=op.get("parameters"),
                wrong_action=wrong_action,
            )

        # 长期记忆：检测口音修正
        if wrong_operations:
            for w_op, c_op in zip(wrong_operations, correct_operations):
                if w_op.get("action") != c_op.get("action"):
                    self.long_term.record_accent_correction(
                        user_id=user_id,
                        misheard=w_op.get("action", ""),
                        corrected=c_op["action"],
                    )

        # 长期记忆：从反馈中提取偏好
        for op in correct_operations:
            params = op.get("parameters", {})
            for key, val in params.items():
                # 记录为用户偏好（如常用温度、音乐类型等）
                pref_key = f"常用_{op['action']}_{key}"
                self.long_term.set_preference(user_id, pref_key, val)

        logger.info(
            "已从反馈中学习: user=%s, instruction='%s', 修正操作数=%d",
            user_id,
            instruction[:50],
            len(correct_operations),
        )

    def learn_from_positive_feedback(
        self,
        user_id: str,
        instruction: str,
        confirmed_operations: list[dict[str, Any]],
    ) -> None:
        """从用户的肯定反馈中学习（如"对"、"没错"）。

        正面确认会强化关联：提升相关消歧规则的置信度。
        """
        for op in confirmed_operations:
            self.persistent.record_disambiguation(
                ambiguous_text=instruction,
                resolved_action=op["action"],
                resolved_params=op.get("parameters"),
            )
        # 更新偏好
        for op in confirmed_operations:
            params = op.get("parameters", {})
            for key, val in params.items():
                pref_key = f"常用_{op['action']}_{key}"
                self.long_term.set_preference(user_id, pref_key, val)

        logger.info(
            "正面反馈学习: user=%s, instruction='%s'",
            user_id,
            instruction[:50],
        )

    def learn_from_negative_feedback(
        self,
        user_id: str,
        instruction: str,
        wrong_operations: list[dict[str, Any]],
    ) -> None:
        """从用户的否定反馈中学习（如"不是"、"不对"）。

        记录错误模式，下次遇到类似指令时避免同样的错误。
        """
        for op in wrong_operations:
            self.persistent.record_correction(
                original_text=instruction,
                correct_action="[待确认]",
                wrong_action=op.get("action"),
            )
        logger.info(
            "负面反馈学习: user=%s, instruction='%s', 错误操作数=%d",
            user_id,
            instruction[:50],
            len(wrong_operations),
        )

    # ============================================================
    # 知识库管理（外部记忆）
    # ============================================================

    def add_knowledge(
        self,
        text: str,
        source: str = "manual",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """添加知识到 RAG 知识库。"""
        return self.external.knowledge_base.add_document(
            text=text, source=source, metadata=metadata
        )

    # ============================================================
    # 资源清理
    # ============================================================

    def close(self) -> None:
        self.long_term.close()
        self.persistent.close()
        self.external.close()
