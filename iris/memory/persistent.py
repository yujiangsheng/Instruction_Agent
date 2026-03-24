"""持久记忆 —— 全局经验与知识积累。

跨用户的全局知识库，基于 SQLite 存储：
- 指令修正模式（从用户反馈中学到的通用纠错规则）
- 意图消歧知识（歧义指令的最佳解释经验）
- 参数归一化规则（从反馈中学到的新映射）

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("iris.memory")

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS correction_patterns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    original_text   TEXT NOT NULL,
    wrong_action    TEXT,
    correct_action  TEXT NOT NULL,
    correct_params  TEXT,
    confidence      REAL NOT NULL DEFAULT 1.0,
    hit_count       INTEGER NOT NULL DEFAULT 1,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    UNIQUE (original_text, correct_action)
);

CREATE TABLE IF NOT EXISTS disambiguation_rules (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ambiguous_text  TEXT NOT NULL UNIQUE,
    resolved_action TEXT NOT NULL,
    resolved_params TEXT,
    confidence      REAL NOT NULL DEFAULT 1.0,
    hit_count       INTEGER NOT NULL DEFAULT 1,
    updated_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS param_normalization (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    raw_expression  TEXT NOT NULL UNIQUE,
    normalized_key  TEXT NOT NULL,
    normalized_val  TEXT NOT NULL,
    hit_count       INTEGER NOT NULL DEFAULT 1,
    updated_at      REAL NOT NULL
);
"""


class PersistentMemory:
    """全局持久经验知识库。"""

    def __init__(self, db_path: str | Path = "iris_memory.db") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ============================================================
    # 修正模式
    # ============================================================

    def record_correction(
        self,
        original_text: str,
        correct_action: str,
        correct_params: dict[str, str] | None = None,
        wrong_action: str | None = None,
    ) -> None:
        """记录一次反馈修正。重复出现时累加 hit_count 并提升 confidence。"""
        import json as _json

        now = time.time()
        params_str = _json.dumps(correct_params, ensure_ascii=False) if correct_params else None
        self._conn.execute(
            "INSERT INTO correction_patterns "
            "(original_text, wrong_action, correct_action, correct_params, confidence, hit_count, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 1.0, 1, ?, ?) "
            "ON CONFLICT(original_text, correct_action) DO UPDATE SET "
            "hit_count=hit_count+1, "
            "confidence=MIN(confidence + 0.1, 5.0), "
            "updated_at=excluded.updated_at",
            (original_text, wrong_action, correct_action, params_str, now, now),
        )
        self._conn.commit()

    def find_corrections(self, text: str, limit: int = 5) -> list[dict[str, Any]]:
        """基于文本模糊匹配查找已知修正模式。"""
        rows = self._conn.execute(
            "SELECT original_text, correct_action, correct_params, confidence, hit_count "
            "FROM correction_patterns "
            "WHERE original_text LIKE ? "
            "ORDER BY confidence DESC, hit_count DESC LIMIT ?",
            (f"%{text}%", limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # ============================================================
    # 消歧规则
    # ============================================================

    def record_disambiguation(
        self,
        ambiguous_text: str,
        resolved_action: str,
        resolved_params: dict[str, str] | None = None,
    ) -> None:
        import json as _json

        now = time.time()
        params_str = _json.dumps(resolved_params, ensure_ascii=False) if resolved_params else None
        self._conn.execute(
            "INSERT INTO disambiguation_rules "
            "(ambiguous_text, resolved_action, resolved_params, confidence, hit_count, updated_at) "
            "VALUES (?, ?, ?, 1.0, 1, ?) "
            "ON CONFLICT(ambiguous_text) DO UPDATE SET "
            "resolved_action=excluded.resolved_action, "
            "resolved_params=excluded.resolved_params, "
            "hit_count=hit_count+1, "
            "confidence=MIN(confidence + 0.1, 5.0), "
            "updated_at=excluded.updated_at",
            (ambiguous_text, resolved_action, params_str, now),
        )
        self._conn.commit()

    def find_disambiguation(self, text: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT ambiguous_text, resolved_action, resolved_params, confidence "
            "FROM disambiguation_rules WHERE ambiguous_text=?",
            (text,),
        ).fetchone()
        return dict(row) if row else None

    # ============================================================
    # 参数归一化规则
    # ============================================================

    def record_param_normalization(
        self, raw_expression: str, normalized_key: str, normalized_val: str
    ) -> None:
        now = time.time()
        self._conn.execute(
            "INSERT INTO param_normalization "
            "(raw_expression, normalized_key, normalized_val, hit_count, updated_at) "
            "VALUES (?, ?, ?, 1, ?) "
            "ON CONFLICT(raw_expression) DO UPDATE SET "
            "normalized_key=excluded.normalized_key, "
            "normalized_val=excluded.normalized_val, "
            "hit_count=hit_count+1, updated_at=excluded.updated_at",
            (raw_expression, normalized_key, normalized_val, now),
        )
        self._conn.commit()

    def get_param_normalizations(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT raw_expression, normalized_key, normalized_val, hit_count "
            "FROM param_normalization ORDER BY hit_count DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ============================================================
    # Prompt 上下文生成
    # ============================================================

    def to_prompt_context(self, instruction: str) -> str:
        """根据当前指令检索相关经验知识。"""
        sections: list[str] = []

        # 查找相关修正模式
        corrections = self.find_corrections(instruction, limit=3)
        if corrections:
            lines = []
            for c in corrections:
                line = f"  - \"{c['original_text']}\" → 正确操作: {c['correct_action']}"
                if c["correct_params"]:
                    line += f" 参数: {c['correct_params']}"
                lines.append(line)
            sections.append("历史修正经验:\n" + "\n".join(lines))

        # 查找消歧规则
        disambiguation = self.find_disambiguation(instruction)
        if disambiguation:
            sections.append(
                f"消歧经验: \"{disambiguation['ambiguous_text']}\" "
                f"通常指 {disambiguation['resolved_action']}"
            )

        # 高频参数归一化
        norms = self.get_param_normalizations(limit=10)
        relevant = [n for n in norms if n["raw_expression"] in instruction]
        if relevant:
            norm_lines = [
                f"  - \"{n['raw_expression']}\" → {n['normalized_key']}={n['normalized_val']}"
                for n in relevant
            ]
            sections.append("参数归一化经验:\n" + "\n".join(norm_lines))

        if not sections:
            return ""
        return "【经验知识】\n" + "\n".join(sections)
