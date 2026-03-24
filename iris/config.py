"""YAML 配置加载模块。

从项目根目录的 config.yaml 加载配置，包括：
- model  : LLM 模型 API 地址、名称、参数
- memory : 数据库路径、工作记忆轮数
- rl     : 强化学习开关、探索率、训练间隔
- server : 服务器主机/端口

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """加载 YAML 配置文件并返回字典。"""
    config_path = Path(path) if path else _DEFAULT_CONFIG_PATH
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
