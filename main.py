"""Iris 智能体入口 —— CLI 交互模式 / FastAPI 服务模式。

用法:
    python main.py cli [-v]      # 交互式命令行
    python main.py server        # 启动 REST API 服务

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import uvicorn

from iris.agent import IrisAgent
from iris.config import load_config


def _build_agent(config_path: str | None = None) -> IrisAgent:
    cfg = load_config(config_path)
    model_cfg = cfg.get("model", {})
    memory_cfg = cfg.get("memory", {})
    rl_cfg = cfg.get("rl", {})
    return IrisAgent(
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


def run_cli(config_path: str | None = None) -> None:
    """交互式命令行模式（多轮对话）。"""
    agent = _build_agent(config_path)
    user_id = "cli_user"

    print("=" * 56)
    print("  Iris - 深度强化学习驱动的智能对话体")
    print("  与 Iris 自然对话，她会理解你的意图并不断进化")
    print("  输入 /new        开始新会话")
    print("  输入 /user <id>  切换用户")
    print("  输入 /rl         查看 RL 训练状态")
    print("  输入 /train      触发离线 RL 训练")
    print("  输入 quit 或 exit 退出")
    print("=" * 56)

    while True:
        try:
            raw_input = input(f"\n🎤 [{user_id}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not raw_input:
            continue

        # ---- 命令处理 ----
        if raw_input.lower() in ("quit", "exit"):
            print("再见！")
            break

        if raw_input == "/new":
            agent.new_session()
            print("✅ 新会话已开始（工作记忆已清空，长期记忆保留）")
            continue

        if raw_input == "/rl":
            stats = agent.rl_stats
            print(f"🧠 RL 状态: {json.dumps(stats, ensure_ascii=False, indent=2)}")
            continue

        if raw_input == "/train":
            print("🏋️ 正在进行离线 RL 训练...")
            losses = agent.train_rl_offline(num_epochs=10)
            if losses:
                print(f"✅ 训练完成，平均损失: {[f'{l:.4f}' for l in losses]}")
            else:
                print("⚠️ 经验不足，继续对话积累数据后再训练")
            continue

        if raw_input.startswith("/user"):
            parts = raw_input.split(maxsplit=1)
            if len(parts) > 1 and parts[1].strip():
                user_id = parts[1].strip()
                print(f"✅ 已切换到用户: {user_id}")
            else:
                print(f"当前用户: {user_id}")
            continue

        # ---- 多轮对话 ----
        result = agent.chat(raw_input, user_id=user_id)
        if result.success:
            # 始终显示 Iris 的自然语言回复
            print(f"\n🤖 Iris: {result.reply}")

            # 如果有操作结果，附加展示
            if result.operations:
                ops_out = json.dumps(
                    {"operations": result.operations},
                    ensure_ascii=False,
                    indent=2,
                )
                print(f"\n📋 操作序列 ({result.intent_type}, 置信度 {result.confidence:.0%}):")
                print(ops_out)

            if result.memory_context_used:
                print("  💡 (已参考记忆上下文)")
            if result.rl_action:
                print(f"  🧠 RL 决策: {result.rl_action}" + (" (探索)" if result.rl_exploring else ""))
        else:
            print(f"❌ 出错: {result.error}")

    agent.close()


def run_server(config_path: str | None = None) -> None:
    """启动 API 服务。"""
    cfg = load_config(config_path)
    server_cfg = cfg.get("server", {})
    host = server_cfg.get("host", "0.0.0.0")
    port = server_cfg.get("port", 8080)
    uvicorn.run("iris.api:app", host=host, port=port, reload=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Iris - 语音指令解析智能体",
    )
    parser.add_argument(
        "mode",
        choices=["cli", "server"],
        help="运行模式: cli（交互式命令行）或 server（API 服务）",
    )
    parser.add_argument(
        "-c", "--config",
        default=None,
        help="配置文件路径（默认: config.yaml）",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="启用调试日志",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    if args.mode == "cli":
        run_cli(args.config)
    else:
        run_server(args.config)


if __name__ == "__main__":
    main()
