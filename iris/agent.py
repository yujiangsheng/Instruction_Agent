"""Iris 智能体核心逻辑。

统一协调 LLM 调用、四层记忆、深度强化学习决策层。
对话流程：用户输入 → 记忆组装 → LLM 解析 → RL 决策 → 结果输出。
默认使用本地 Ollama 服务（qwen2.5:7b），也可配合其他小 LLM。

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import OpenAI

from iris.memory.manager import MemoryManager
from iris.operations import OperationRegistry, build_default_registry
from iris.prompt import build_system_prompt
from iris.rl.experience import ExperienceBuffer
from iris.rl.policy import RLAction, RLDecision, RLPolicyAgent
from iris.rl.reward import FeedbackType, RewardModel
from iris.rl.state import StateEncoder
from iris.rl.trainer import RLTrainer

logger = logging.getLogger("iris")


@dataclass
class DialogueResult:
    """一轮对话的完整结果。"""

    # Iris 对用户的自然语言回复
    reply: str
    # 意图类型: explicit / implicit / clarify / feedback_ack
    intent_type: str
    # 结构化操作序列
    operations: list[dict[str, Any]]
    # 置信度 0.0~1.0
    confidence: float
    # 原始模型返回
    raw_response: str
    # 是否成功解析
    success: bool
    error: str | None = None
    # 是否使用了记忆上下文
    memory_context_used: bool = False
    # RL 决策信息
    rl_action: str = ""
    rl_exploring: bool = False


class IrisAgent:
    """Iris — 具有深度强化学习能力的语音指令智能体。

    核心能力：
    - 多轮对话：维护上下文，理解指代和省略
    - 语义理解：同义表达识别、隐式意图推理
    - 深度强化学习：从用户反馈中持续进化决策能力
    - 四层记忆：工作/长期/持久/外部记忆
    - 主动交流：在不确定时主动向用户确认，获取更清晰的指令
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model_name: str = "qwen2.5:7b",
        api_key: str = "EMPTY",
        temperature: float = 0.3,
        max_tokens: int = 2048,
        registry: OperationRegistry | None = None,
        memory_db_path: str | Path = "iris_memory.db",
        working_max_turns: int = 20,
        enable_rl: bool = True,
        rl_model_path: str | Path = "iris_dqn.json",
        rl_epsilon: float = 0.3,
        rl_train_interval: int = 5,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.registry = registry or build_default_registry()

        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
        )

        # 初始化记忆系统
        self.memory = MemoryManager(
            db_path=memory_db_path,
            working_max_turns=working_max_turns,
        )

        # 初始化深度强化学习系统
        self.enable_rl = enable_rl
        self._state_encoder = StateEncoder()
        self._last_rl_state: list[float] | None = None
        self._last_rl_action: int | None = None
        self._last_rl_instruction: str = ""

        if enable_rl:
            self._rl_agent = RLPolicyAgent(
                model_path=rl_model_path,
                epsilon=rl_epsilon,
            )
            self._rl_buffer = ExperienceBuffer(
                db_path=memory_db_path,
            )
            self._reward_model = RewardModel()
            self._rl_trainer = RLTrainer(
                policy_agent=self._rl_agent,
                experience_buffer=self._rl_buffer,
                reward_model=self._reward_model,
                state_encoder=self._state_encoder,
                train_interval=rl_train_interval,
                model_save_path=str(rl_model_path),
            )
            logger.info("深度强化学习模块已启用 (epsilon=%.2f)", rl_epsilon)
        else:
            self._rl_agent = None
            self._rl_buffer = None
            self._reward_model = None
            self._rl_trainer = None

    # -------- 公开接口 --------

    def chat(
        self,
        user_input: str,
        user_id: str = "default",
    ) -> DialogueResult:
        """处理一轮用户对话。

        这是 Iris 的主入口，支持：
        - 明确指令（"打开空调"）
        - 隐式意图（"车里太热了"）
        - 上下文延续（"再高一点"）
        - 肯定/否定反馈（"对"/"不是"）
        - 澄清追问
        - 深度强化学习驱动的决策优化
        """
        # 0) RL: 为上一轮对话计算延迟奖励（基于本轮用户回复推断反馈）
        if self.enable_rl and self._last_rl_state is not None:
            self._rl_delayed_reward(user_input, user_id)

        # 1) 组装记忆上下文
        memory_context = self.memory.build_memory_context(
            instruction=user_input,
            user_id=user_id,
        )

        # 2) 构建 system prompt
        system_prompt = build_system_prompt(
            registry=self.registry,
            memory_context=memory_context,
        )

        # 3) 构建多轮对话消息
        messages = self._build_messages(system_prompt, user_input)

        # 4) 调用模型
        raw = self._call_model(messages)

        # 5) 解析结果
        result = self._parse_dialogue_response(raw)
        result.memory_context_used = bool(memory_context)

        # 6) RL 决策层：在 LLM 输出之上做智能决策
        if self.enable_rl:
            result = self._rl_decide(user_input, user_id, result, memory_context)

        # 7) 后处理：更新记忆、处理反馈学习
        self._post_process(user_input, user_id, result)

        return result

    def feedback(
        self,
        user_id: str,
        instruction: str,
        correct_operations: list[dict[str, Any]],
        wrong_operations: list[dict[str, Any]] | None = None,
        feedback_text: str = "",
    ) -> None:
        """接收用户显式反馈，让 Iris 从中学习。"""
        self.memory.learn_from_feedback(
            user_id=user_id,
            instruction=instruction,
            wrong_operations=wrong_operations,
            correct_operations=correct_operations,
            feedback_text=feedback_text,
        )
        # RL: 显式反馈直接作为强信号学习
        if self.enable_rl and self._last_rl_state is not None:
            has_correction = bool(wrong_operations)
            feedback_type = FeedbackType.CORRECTION if has_correction else FeedbackType.POSITIVE
            self._rl_trainer.learn_from_dialogue(
                state=self._last_rl_state,
                action=self._last_rl_action or 0,
                feedback_type=feedback_type,
                confidence=0.8,
                success=True,
                user_id=user_id,
                instruction=instruction,
            )
            self._last_rl_state = None
            self._last_rl_action = None

    def new_session(self) -> None:
        """开启新会话（清空工作记忆，保留长期/持久记忆）。"""
        self.memory.new_session()

    def add_knowledge(
        self,
        text: str,
        source: str = "manual",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """向 RAG 知识库添加文档。"""
        return self.memory.add_knowledge(text=text, source=source, metadata=metadata)

    def close(self) -> None:
        """释放资源。"""
        if self.enable_rl:
            self._rl_trainer.save()
            self._rl_buffer.close()
        self.memory.close()

    def train_rl_offline(self, num_epochs: int = 10) -> list[float]:
        """离线训练 RL 策略网络。"""
        if not self.enable_rl:
            logger.warning("RL 未启用，跳过离线训练")
            return []
        return self._rl_trainer.train_offline(num_epochs=num_epochs)

    @property
    def rl_stats(self) -> dict[str, Any]:
        """返回 RL 训练统计信息。"""
        if not self.enable_rl:
            return {"enabled": False}
        return {"enabled": True, **self._rl_trainer.stats}

    # -------- 内部实现 --------

    def _build_messages(
        self, system_prompt: str, user_input: str
    ) -> list[dict[str, str]]:
        """构建包含历史对话的 messages 列表。"""
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
        ]
        # 注入历史对话
        history = self.memory.working.build_chat_messages(max_recent=8)
        messages.extend(history)
        # 当前用户输入
        messages.append({"role": "user", "content": user_input})
        return messages

    def _call_model(self, messages: list[dict[str, str]]) -> str:
        """调用 LLM 获取原始响应文本。"""
        logger.debug(
            "发送多轮对话请求到模型 %s, %d 条消息",
            self.model_name,
            len(messages),
        )
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        content = response.choices[0].message.content or ""
        logger.debug("模型原始返回: %s", content)
        return content

    def _parse_dialogue_response(self, raw: str) -> DialogueResult:
        """解析模型返回的对话响应。"""
        cleaned = self._extract_json(raw)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.warning("JSON 解析失败: %s", exc)
            return DialogueResult(
                reply="抱歉，我遇到了一些问题，请再说一次。",
                intent_type="explicit",
                operations=[],
                confidence=0.0,
                raw_response=raw,
                success=False,
                error=f"JSON 解析失败: {exc}",
            )

        reply = data.get("reply", "")
        intent_type = data.get("intent_type", "explicit")
        confidence = float(data.get("confidence", 0.8))
        operations = data.get("operations", [])

        # 验证操作名是否在注册表中
        validated: list[dict[str, Any]] = []
        for op in operations:
            action = op.get("action", "")
            canonical = self.registry.resolve(action)
            if canonical is None:
                logger.warning("未知操作被忽略: %s", action)
                continue
            validated.append(
                {
                    "action": canonical,
                    "parameters": op.get("parameters", {}),
                }
            )

        return DialogueResult(
            reply=reply,
            intent_type=intent_type,
            operations=validated,
            confidence=confidence,
            raw_response=raw,
            success=True,
        )

    def _post_process(
        self,
        user_input: str,
        user_id: str,
        result: DialogueResult,
    ) -> None:
        """解析后的后处理：更新记忆、处理反馈闭环。"""
        if not result.success:
            return

        # 处理反馈确认型意图
        if result.intent_type == "feedback_ack":
            self._handle_feedback_ack(user_input, user_id, result)

        # 处理澄清型意图：暂存提议操作
        if result.intent_type == "clarify" and result.operations:
            self.memory.working.set_pending(user_input, result.operations)

        # 写入工作记忆（每轮都记录）
        self.memory.working.add_turn(
            instruction=user_input,
            operations=result.operations,
            reply=result.reply,
            intent_type=result.intent_type,
            confidence=result.confidence,
        )

        # 有实际操作时更新长期统计
        if result.operations and result.intent_type in (
            "explicit",
            "implicit",
            "feedback_ack",
        ):
            self.memory.after_parse(
                instruction=user_input,
                operations=result.operations,
                user_id=user_id,
            )

    def _handle_feedback_ack(
        self,
        user_input: str,
        user_id: str,
        result: DialogueResult,
    ) -> None:
        """处理用户的肯定/否定反馈。"""
        last = self.memory.working.last_turn

        # 用户否定反馈（operations 为空表示否定）
        if not result.operations and last:
            self.memory.working.add_feedback_to_last("用户否定")
            if last.operations:
                self.memory.learn_from_negative_feedback(
                    user_id=user_id,
                    instruction=last.instruction,
                    wrong_operations=[
                        {"action": op["action"], "parameters": op["parameters"]}
                        for op in last.operations
                    ],
                )
            return

        # 用户肯定反馈
        if result.operations and last:
            self.memory.working.add_feedback_to_last("用户肯定")
            # 如果有待确认操作，从 pending 中恢复
            if self.memory.working.has_pending:
                _, pending_ops = self.memory.working.pop_pending()
                if pending_ops and not result.operations:
                    result.operations = pending_ops
            # 记录为正面反馈以供学习
            self.memory.learn_from_positive_feedback(
                user_id=user_id,
                instruction=last.instruction,
                confirmed_operations=result.operations,
            )

    @staticmethod
    def _extract_json(text: str) -> str:
        """从模型输出中提取 JSON 部分（兼容 markdown 代码块包裹）。"""
        text = text.strip()
        # 去除 ```json ... ``` 包裹
        if text.startswith("```"):
            first_newline = text.index("\n") if "\n" in text else 3
            text = text[first_newline + 1 :]
            if text.endswith("```"):
                text = text[: -3]
            text = text.strip()
        return text

    # ============================================================
    # 深度强化学习决策层
    # ============================================================

    def _rl_encode_state(
        self,
        user_input: str,
        result: DialogueResult,
        memory_context: str,
        user_id: str,
    ) -> list[float]:
        """为当前对话状态编码 RL 特征向量。"""
        working = self.memory.working
        # 统计历史反馈
        pos_count = sum(1 for t in working.turns if t.feedback == "用户肯定")
        neg_count = sum(1 for t in working.turns if t.feedback == "用户否定")
        # 用户 Top 操作
        top_ops = self.memory.long_term.get_top_operations(user_id, limit=5)
        top_op_names = [op["action"] for op in top_ops]
        # 修正次数
        corrections = self.memory.persistent.find_corrections(user_input, limit=10)
        correction_count = sum(c.get("hit_count", 0) for c in corrections)

        return self._state_encoder.encode(
            instruction=user_input,
            confidence=result.confidence,
            intent_type=result.intent_type,
            num_operations=len(result.operations),
            has_memory_context=result.memory_context_used,
            conversation_turn=len(working.turns),
            has_pending=working.has_pending,
            positive_feedback_count=pos_count,
            negative_feedback_count=neg_count,
            user_top_operations=top_op_names,
            correction_count=correction_count,
        )

    def _rl_decide(
        self,
        user_input: str,
        user_id: str,
        result: DialogueResult,
        memory_context: str,
    ) -> DialogueResult:
        """RL 策略层：在 LLM 解析结果之上做智能决策。

        决策空间:
        - EXECUTE: 直接执行 LLM 输出
        - CLARIFY: 主动向用户确认
        - BOOST_CONFIDENCE: 从历史经验提升置信度
        - REDUCE_OPERATIONS: 裁剪低置信操作
        - SEEK_FEEDBACK: 执行后主动请求用户反馈
        """
        if not result.success:
            return result

        # 编码状态
        state = self._rl_encode_state(user_input, result, memory_context, user_id)

        # 策略网络决策
        decision = self._rl_agent.select_action(state)
        action = decision.action

        # 缓存状态用于延迟奖励
        self._last_rl_state = state
        self._last_rl_action = action.value
        self._last_rl_instruction = user_input

        # 标记 RL 信息
        result.rl_action = RLAction.describe(action.value)
        result.rl_exploring = decision.is_exploring

        logger.debug(
            "RL 决策: %s (Q=%s, exploring=%s)",
            RLAction.describe(action.value),
            [f"{q:.3f}" for q in decision.q_values],
            decision.is_exploring,
        )

        # 根据 RL 动作调整结果
        if action == RLAction.EXECUTE:
            # 直接信任 LLM 输出，不做调整
            pass

        elif action == RLAction.CLARIFY:
            # 主动确认：如果置信度较低或操作较多，切换为确认模式
            if result.confidence < 0.7 or len(result.operations) > 3:
                ops_desc = "、".join(op["action"] for op in result.operations[:3])
                result.reply = f"我理解您可能想要{ops_desc}，请确认一下好吗？"
                result.intent_type = "clarify"
                self.memory.working.set_pending(user_input, result.operations)
                logger.info("RL → 主动确认 (confidence=%.2f)", result.confidence)

        elif action == RLAction.BOOST_CONFIDENCE:
            # 从持久记忆中检查是否有经验支撑
            corrections = self.memory.persistent.find_corrections(user_input, limit=1)
            disambiguation = self.memory.persistent.find_disambiguation(user_input)
            if corrections or disambiguation:
                result.confidence = min(result.confidence + 0.15, 1.0)
                logger.info("RL → 置信度提升至 %.2f (历史经验支撑)", result.confidence)

        elif action == RLAction.REDUCE_OPERATIONS:
            # 裁剪低置信度场景下的次要操作
            if len(result.operations) > 1 and result.confidence < 0.6:
                result.operations = result.operations[:1]
                result.reply += "（已精简为最可能的操作，如需更多请告诉我）"
                logger.info("RL → 裁剪操作至 %d 个", len(result.operations))

        elif action == RLAction.SEEK_FEEDBACK:
            # 执行后主动请求反馈
            if result.operations and result.intent_type in ("implicit", "explicit"):
                result.reply += " 这样可以吗？"
                logger.info("RL → 主动请求反馈")

        return result

    def _rl_delayed_reward(self, user_input: str, user_id: str) -> None:
        """基于当前轮的用户回复推断上一轮的反馈奖励。"""
        if self._rl_trainer is None:
            return

        last_turn = self.memory.working.last_turn
        if not last_turn:
            return

        # 推断反馈类型
        feedback_type = RewardModel.infer_feedback_type(
            intent_type=last_turn.intent_type,
            user_response=user_input,
            has_correction=False,
        )

        # 如果是无反馈（用户发了新指令，意味着上一轮被默认接受）
        if feedback_type == FeedbackType.NO_FEEDBACK and last_turn.operations:
            feedback_type = FeedbackType.NO_FEEDBACK  # 隐式接受

        # 编码下一状态
        next_state = self._state_encoder.encode_next_state(
            current_state=self._last_rl_state,
            reward=0.0,
            new_feedback_type=feedback_type.value,
        )

        # 记录经验
        was_clarify = last_turn.intent_type == "clarify"
        self._rl_trainer.learn_from_dialogue(
            state=self._last_rl_state,
            action=self._last_rl_action or 0,
            feedback_type=feedback_type,
            confidence=last_turn.confidence,
            success=True,
            num_operations=len(last_turn.operations),
            was_clarify=was_clarify,
            next_state=next_state,
            user_id=user_id,
            instruction=self._last_rl_instruction,
        )

        # 重置缓存
        self._last_rl_state = None
        self._last_rl_action = None
