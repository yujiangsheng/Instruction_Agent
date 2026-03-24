"""FastAPI REST 服务接口。

提供对话、反馈、记忆管理、RL 训练等 HTTP API，
启动后访问 /docs 查看自动生成的 Swagger 文档。

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from iris.agent import IrisAgent
from iris.config import load_config

logger = logging.getLogger("iris")

app = FastAPI(
    title="Iris - 深度强化学习驱动的智能对话体",
    version="0.4.0",
    description="具有深度强化学习、多轮对话、语义理解、隐式意图推理和四层记忆能力的智能语音指令智能体",
)

# 启动时初始化智能体实例
_agent: IrisAgent | None = None


def _get_agent() -> IrisAgent:
    global _agent
    if _agent is None:
        cfg = load_config()
        model_cfg = cfg.get("model", {})
        memory_cfg = cfg.get("memory", {})
        rl_cfg = cfg.get("rl", {})
        _agent = IrisAgent(
            base_url=model_cfg.get("base_url", "http://localhost:11434/v1"),
            model_name=model_cfg.get("model_name", "qwen2.5:7b"),
            api_key=model_cfg.get("api_key", "EMPTY"),
            temperature=model_cfg.get("temperature", 0.1),
            max_tokens=model_cfg.get("max_tokens", 2048),
            memory_db_path=memory_cfg.get("db_path", "iris_memory.db"),
            working_max_turns=memory_cfg.get("working_max_turns", 20),
            enable_rl=rl_cfg.get("enabled", True),
            rl_model_path=rl_cfg.get("model_path", "iris_dqn.json"),
            rl_epsilon=rl_cfg.get("epsilon", 0.3),
            rl_train_interval=rl_cfg.get("train_interval", 5),
        )
    return _agent


# ---- 请求/响应模型 ----

class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="用户输入的自然语言（支持指令、反馈、闲聊）",
        examples=["帮我打开空调然后把温度调到26度", "车里太热了", "对，就这样"],
    )
    user_id: str = Field(
        default="default",
        max_length=100,
        description="用户标识（用于加载用户记忆）",
    )


class Operation(BaseModel):
    action: str
    parameters: dict[str, str]


class ChatResponse(BaseModel):
    success: bool
    reply: str = Field(description="Iris 的自然语言回复")
    intent_type: str = Field(description="意图类型: explicit/implicit/clarify/feedback_ack")
    operations: list[Operation]
    confidence: float = Field(description="置信度 0.0~1.0")
    memory_context_used: bool = False
    rl_action: str = Field(default="", description="RL 决策动作")
    rl_exploring: bool = Field(default=False, description="是否为探索性决策")
    error: str | None = None


class FeedbackRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=100)
    instruction: str = Field(..., min_length=1, max_length=2000, description="原始指令文本")
    correct_operations: list[Operation] = Field(..., description="正确的操作序列")
    wrong_operations: list[Operation] | None = Field(
        default=None, description="上一次的错误解析结果"
    )
    feedback_text: str = Field(default="", max_length=500, description="附加文字反馈")


class KnowledgeAddRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="知识文本")
    source: str = Field(default="manual", max_length=100, description="来源标识")
    metadata: dict[str, Any] | None = Field(default=None, description="元数据")


class PreferenceRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=100)
    key: str = Field(..., min_length=1, max_length=200)
    value: str = Field(..., min_length=1, max_length=500)


class AccentCorrectionRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=100)
    misheard: str = Field(..., min_length=1, max_length=200, description="语音转写的错误文本")
    corrected: str = Field(..., min_length=1, max_length=200, description="正确的文本")


# ---- 核心路由 ----

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """多轮对话接口——Iris 的主入口。

    支持明确指令、隐式意图、上下文延续、肯定/否定反馈等。
    """
    agent = _get_agent()
    result = agent.chat(req.message, user_id=req.user_id)
    if not result.success:
        raise HTTPException(status_code=422, detail=result.error)
    return ChatResponse(
        success=True,
        reply=result.reply,
        intent_type=result.intent_type,
        operations=[
            Operation(action=op["action"], parameters=op["parameters"])
            for op in result.operations
        ],
        confidence=result.confidence,
        memory_context_used=result.memory_context_used,
        rl_action=result.rl_action,
        rl_exploring=result.rl_exploring,
    )


@app.post("/parse", response_model=ChatResponse, deprecated=True)
def parse_instruction(req: ChatRequest) -> ChatResponse:
    """兼容旧接口，内部调用 /chat。"""
    return chat(req)


# ---- 反馈学习 ----

@app.post("/feedback")
def submit_feedback(req: FeedbackRequest) -> dict:
    """提交用户反馈，Iris 从中学习以改进未来解析。"""
    agent = _get_agent()
    wrong_ops = (
        [{"action": op.action, "parameters": op.parameters} for op in req.wrong_operations]
        if req.wrong_operations
        else None
    )
    correct_ops = [
        {"action": op.action, "parameters": op.parameters}
        for op in req.correct_operations
    ]
    agent.feedback(
        user_id=req.user_id,
        instruction=req.instruction,
        correct_operations=correct_ops,
        wrong_operations=wrong_ops,
        feedback_text=req.feedback_text,
    )
    return {"status": "ok", "message": "反馈已记录，Iris 将从中学习"}


# ---- 记忆管理 ----

@app.post("/memory/knowledge")
def add_knowledge(req: KnowledgeAddRequest) -> dict:
    """向 RAG 知识库添加文档。"""
    agent = _get_agent()
    doc_id = agent.add_knowledge(
        text=req.text, source=req.source, metadata=req.metadata
    )
    return {"status": "ok", "doc_id": doc_id}


@app.post("/memory/preference")
def set_preference(req: PreferenceRequest) -> dict:
    """设置用户偏好。"""
    agent = _get_agent()
    agent.memory.long_term.set_preference(req.user_id, req.key, req.value)
    return {"status": "ok"}


@app.get("/memory/preference/{user_id}")
def get_preferences(user_id: str) -> dict:
    """获取用户所有偏好。"""
    agent = _get_agent()
    prefs = agent.memory.long_term.get_all_preferences(user_id)
    return {"user_id": user_id, "preferences": prefs}


@app.post("/memory/accent-correction")
def add_accent_correction(req: AccentCorrectionRequest) -> dict:
    """手动添加口音/方言修正映射。"""
    agent = _get_agent()
    agent.memory.long_term.record_accent_correction(
        req.user_id, req.misheard, req.corrected
    )
    return {"status": "ok"}


@app.get("/memory/accent-corrections/{user_id}")
def get_accent_corrections(user_id: str) -> dict:
    """获取用户的口音修正映射。"""
    agent = _get_agent()
    corrections = agent.memory.long_term.get_accent_corrections(user_id)
    return {"user_id": user_id, "corrections": corrections}


@app.get("/memory/stats/{user_id}")
def get_user_stats(user_id: str) -> dict:
    """获取用户操作统计。"""
    agent = _get_agent()
    top_ops = agent.memory.long_term.get_top_operations(user_id, limit=20)
    return {"user_id": user_id, "top_operations": top_ops}


@app.post("/session/new")
def new_session() -> dict:
    """开启新会话（清空工作记忆）。"""
    agent = _get_agent()
    agent.new_session()
    return {"status": "ok", "message": "新会话已开始"}


# ---- 操作列表 ----

@app.get("/operations")
def list_operations() -> dict:
    """列出所有支持的预定义操作。"""
    agent = _get_agent()
    ops = []
    for name in agent.registry.action_names:
        op_def = agent.registry.get(name)
        if op_def:
            ops.append(
                {
                    "name": op_def.name,
                    "description": op_def.description,
                    "parameters": op_def.param_names,
                    "aliases": op_def.aliases,
                }
            )
    return {"operations": ops}


@app.get("/health")
def health() -> dict:
    agent = _get_agent()
    rl_info = agent.rl_stats
    return {
        "status": "ok",
        "agent": "Iris",
        "version": "0.4.0",
        "memory": "enabled",
        "dialogue": "multi-turn",
        "rl": rl_info,
    }


# ---- 深度强化学习 ----

@app.get("/rl/stats")
def rl_stats() -> dict:
    """获取 RL 训练统计信息。"""
    agent = _get_agent()
    return agent.rl_stats


@app.post("/rl/train")
def rl_train(num_epochs: int = 10) -> dict:
    """触发离线 RL 训练。"""
    agent = _get_agent()
    losses = agent.train_rl_offline(num_epochs=num_epochs)
    return {
        "status": "ok",
        "epochs": num_epochs,
        "losses": [round(l, 6) for l in losses],
        "stats": agent.rl_stats,
    }


@app.get("/rl/metrics")
def rl_metrics(last_n: int = 50) -> dict:
    """获取最近的 RL 训练指标。"""
    agent = _get_agent()
    if not agent.enable_rl:
        return {"enabled": False, "metrics": []}
    metrics = agent._rl_buffer.get_metrics(last_n=last_n)
    return {"enabled": True, "metrics": metrics}
