"""长期记忆 —— 用户画像与习惯。

基于 SQLite 的持久化存储，为每个用户维护：
- 偏好设置（常用温度、音乐类型等）
- 口音/方言修正映射（语音转写常见错误 → 正确意图）
- 操作频率统计
- 自定义别名

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("iris.memory")

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id     TEXT PRIMARY KEY,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS user_preferences (
    user_id     TEXT NOT NULL,
    key         TEXT NOT NULL,
    value       TEXT NOT NULL,
    updated_at  REAL NOT NULL,
    PRIMARY KEY (user_id, key),
    FOREIGN KEY (user_id) REFERENCES user_profiles(user_id)
);

CREATE TABLE IF NOT EXISTS accent_corrections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT NOT NULL,
    misheard    TEXT NOT NULL,
    corrected   TEXT NOT NULL,
    count       INTEGER NOT NULL DEFAULT 1,
    updated_at  REAL NOT NULL,
    FOREIGN KEY (user_id) REFERENCES user_profiles(user_id),
    UNIQUE (user_id, misheard)
);

CREATE TABLE IF NOT EXISTS operation_stats (
    user_id     TEXT NOT NULL,
    action      TEXT NOT NULL,
    count       INTEGER NOT NULL DEFAULT 0,
    last_used   REAL NOT NULL,
    PRIMARY KEY (user_id, action),
    FOREIGN KEY (user_id) REFERENCES user_profiles(user_id)
);

CREATE TABLE IF NOT EXISTS custom_aliases (
    user_id     TEXT NOT NULL,
    alias       TEXT NOT NULL,
    action      TEXT NOT NULL,
    created_at  REAL NOT NULL,
    PRIMARY KEY (user_id, alias),
    FOREIGN KEY (user_id) REFERENCES user_profiles(user_id)
);
"""


class LongTermMemory:
    """用户级长期记忆。"""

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
    # 用户管理
    # ============================================================

    def ensure_user(self, user_id: str) -> None:
        now = time.time()
        self._conn.execute(
            "INSERT OR IGNORE INTO user_profiles (user_id, created_at, updated_at) "
            "VALUES (?, ?, ?)",
            (user_id, now, now),
        )
        self._conn.commit()

    # ============================================================
    # 偏好
    # ============================================================

    def set_preference(self, user_id: str, key: str, value: str) -> None:
        self.ensure_user(user_id)
        now = time.time()
        self._conn.execute(
            "INSERT INTO user_preferences (user_id, key, value, updated_at) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(user_id, key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (user_id, key, value, now),
        )
        self._conn.commit()

    def get_preference(self, user_id: str, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM user_preferences WHERE user_id=? AND key=?",
            (user_id, key),
        ).fetchone()
        return row["value"] if row else None

    def get_all_preferences(self, user_id: str) -> dict[str, str]:
        rows = self._conn.execute(
            "SELECT key, value FROM user_preferences WHERE user_id=?",
            (user_id,),
        ).fetchall()
        return {r["key"]: r["value"] for r in rows}

    # ============================================================
    # 口音/方言修正
    # ============================================================

    def record_accent_correction(
        self, user_id: str, misheard: str, corrected: str
    ) -> None:
        """记录一次口音修正。相同映射多次出现时 count 累加。"""
        self.ensure_user(user_id)
        now = time.time()
        self._conn.execute(
            "INSERT INTO accent_corrections (user_id, misheard, corrected, count, updated_at) "
            "VALUES (?, ?, ?, 1, ?) "
            "ON CONFLICT(user_id, misheard) DO UPDATE SET "
            "corrected=excluded.corrected, count=count+1, updated_at=excluded.updated_at",
            (user_id, misheard, corrected, now),
        )
        self._conn.commit()

    def get_accent_corrections(
        self, user_id: str, min_count: int = 1
    ) -> list[dict[str, Any]]:
        """获取该用户的口音修正映射（按出现次数降序）。"""
        rows = self._conn.execute(
            "SELECT misheard, corrected, count FROM accent_corrections "
            "WHERE user_id=? AND count>=? ORDER BY count DESC",
            (user_id, min_count),
        ).fetchall()
        return [dict(r) for r in rows]

    # ============================================================
    # 操作频率统计
    # ============================================================

    def record_operations(self, user_id: str, actions: list[str]) -> None:
        self.ensure_user(user_id)
        now = time.time()
        for action in actions:
            self._conn.execute(
                "INSERT INTO operation_stats (user_id, action, count, last_used) "
                "VALUES (?, ?, 1, ?) "
                "ON CONFLICT(user_id, action) DO UPDATE SET "
                "count=count+1, last_used=excluded.last_used",
                (user_id, action, now),
            )
        self._conn.commit()

    def get_top_operations(
        self, user_id: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT action, count, last_used FROM operation_stats "
            "WHERE user_id=? ORDER BY count DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # ============================================================
    # 自定义别名
    # ============================================================

    def add_alias(self, user_id: str, alias: str, action: str) -> None:
        self.ensure_user(user_id)
        now = time.time()
        self._conn.execute(
            "INSERT INTO custom_aliases (user_id, alias, action, created_at) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(user_id, alias) DO UPDATE SET "
            "action=excluded.action, created_at=excluded.created_at",
            (user_id, alias, action, now),
        )
        self._conn.commit()

    def get_aliases(self, user_id: str) -> dict[str, str]:
        rows = self._conn.execute(
            "SELECT alias, action FROM custom_aliases WHERE user_id=?",
            (user_id,),
        ).fetchall()
        return {r["alias"]: r["action"] for r in rows}

    # ============================================================
    # Prompt 上下文生成
    # ============================================================

    def to_prompt_context(self, user_id: str) -> str:
        """为特定用户生成长期记忆的 prompt 注入文本。"""
        sections: list[str] = []

        # 偏好
        prefs = self.get_all_preferences(user_id)
        if prefs:
            pref_lines = [f"  - {k}: {v}" for k, v in prefs.items()]
            sections.append("用户偏好:\n" + "\n".join(pref_lines))

        # 口音修正（只取高频的）
        corrections = self.get_accent_corrections(user_id, min_count=2)
        if corrections:
            corr_lines = [
                f"  - \"{c['misheard']}\" → \"{c['corrected']}\" (出现{c['count']}次)"
                for c in corrections[:10]
            ]
            sections.append(
                "该用户常见语音转写修正:\n" + "\n".join(corr_lines)
            )

        # 高频操作
        top_ops = self.get_top_operations(user_id, limit=5)
        if top_ops:
            ops_lines = [f"  - {o['action']} ({o['count']}次)" for o in top_ops]
            sections.append("常用操作:\n" + "\n".join(ops_lines))

        # 自定义别名
        aliases = self.get_aliases(user_id)
        if aliases:
            alias_lines = [f"  - \"{a}\" → \"{act}\"" for a, act in aliases.items()]
            sections.append("用户自定义说法映射:\n" + "\n".join(alias_lines))

        if not sections:
            return ""
        return "【用户画像】\n" + "\n".join(sections)
