"""经验回放缓冲区 —— SQLite 持久化。

存储 (state, action, reward, next_state, done) 五元组，
支持随机采样和优先级采样，跨会话持久化。

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import json
import logging
import random
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("iris.rl")

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS rl_experiences (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    state           TEXT NOT NULL,
    action          INTEGER NOT NULL,
    reward          REAL NOT NULL,
    next_state      TEXT,
    done            INTEGER NOT NULL DEFAULT 0,
    priority        REAL NOT NULL DEFAULT 1.0,
    user_id         TEXT NOT NULL DEFAULT 'default',
    instruction     TEXT,
    created_at      REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_exp_priority ON rl_experiences(priority DESC);
CREATE INDEX IF NOT EXISTS idx_exp_created  ON rl_experiences(created_at DESC);

CREATE TABLE IF NOT EXISTS rl_metrics (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    episode         INTEGER NOT NULL,
    total_reward    REAL NOT NULL,
    avg_loss        REAL,
    epsilon         REAL,
    steps           INTEGER NOT NULL DEFAULT 0,
    created_at      REAL NOT NULL
);
"""


@dataclass
class Transition:
    """单条经验转移。"""

    state: list[float]
    action: int
    reward: float
    next_state: list[float] | None = None
    done: bool = False
    priority: float = 1.0
    user_id: str = "default"
    instruction: str = ""


class ExperienceBuffer:
    """SQLite 持久化的经验回放缓冲区。

    Parameters
    ----------
    db_path : str | Path
        数据库路径。
    max_size : int
        缓冲区最大容量（达到上限后淘汰最旧的经验）。
    """

    def __init__(
        self,
        db_path: str | Path = "iris_memory.db",
        max_size: int = 50_000,
    ) -> None:
        self._db_path = str(db_path)
        self._max_size = max_size
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ---- 写入 ----

    def push(self, transition: Transition) -> None:
        """添加一条经验。"""
        now = time.time()
        self._conn.execute(
            "INSERT INTO rl_experiences "
            "(state, action, reward, next_state, done, priority, user_id, instruction, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                json.dumps(transition.state),
                transition.action,
                transition.reward,
                json.dumps(transition.next_state) if transition.next_state else None,
                int(transition.done),
                transition.priority,
                transition.user_id,
                transition.instruction,
                now,
            ),
        )
        self._conn.commit()
        self._evict_if_needed()

    def push_batch(self, transitions: list[Transition]) -> None:
        """批量添加经验。"""
        now = time.time()
        rows = [
            (
                json.dumps(t.state),
                t.action,
                t.reward,
                json.dumps(t.next_state) if t.next_state else None,
                int(t.done),
                t.priority,
                t.user_id,
                t.instruction,
                now,
            )
            for t in transitions
        ]
        self._conn.executemany(
            "INSERT INTO rl_experiences "
            "(state, action, reward, next_state, done, priority, user_id, instruction, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        self._conn.commit()
        self._evict_if_needed()

    # ---- 采样 ----

    def sample(self, batch_size: int = 32) -> list[Transition]:
        """均匀随机采样。"""
        rows = self._conn.execute(
            "SELECT state, action, reward, next_state, done, priority, user_id, instruction "
            "FROM rl_experiences ORDER BY RANDOM() LIMIT ?",
            (batch_size,),
        ).fetchall()
        return [self._row_to_transition(r) for r in rows]

    def sample_prioritized(self, batch_size: int = 32) -> list[Transition]:
        """优先级采样（高 priority 的经验更容易被选中）。"""
        # 取 top 3x 候选，然后按 priority 加权随机
        candidates = self._conn.execute(
            "SELECT state, action, reward, next_state, done, priority, user_id, instruction "
            "FROM rl_experiences ORDER BY priority DESC LIMIT ?",
            (batch_size * 3,),
        ).fetchall()
        if not candidates:
            return []
        transitions = [self._row_to_transition(r) for r in candidates]
        weights = [t.priority for t in transitions]
        k = min(batch_size, len(transitions))
        selected = random.choices(transitions, weights=weights, k=k)
        return selected

    # ---- 查询 ----

    def __len__(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM rl_experiences").fetchone()
        return row[0]

    def get_recent(self, n: int = 100) -> list[Transition]:
        """获取最近 n 条经验。"""
        rows = self._conn.execute(
            "SELECT state, action, reward, next_state, done, priority, user_id, instruction "
            "FROM rl_experiences ORDER BY created_at DESC LIMIT ?",
            (n,),
        ).fetchall()
        return [self._row_to_transition(r) for r in rows]

    # ---- 指标记录 ----

    def log_metrics(
        self,
        episode: int,
        total_reward: float,
        avg_loss: float | None = None,
        epsilon: float | None = None,
        steps: int = 0,
    ) -> None:
        """记录训练指标。"""
        self._conn.execute(
            "INSERT INTO rl_metrics (episode, total_reward, avg_loss, epsilon, steps, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (episode, total_reward, avg_loss, epsilon, steps, time.time()),
        )
        self._conn.commit()

    def get_metrics(self, last_n: int = 50) -> list[dict[str, Any]]:
        """获取最近的训练指标。"""
        rows = self._conn.execute(
            "SELECT episode, total_reward, avg_loss, epsilon, steps, created_at "
            "FROM rl_metrics ORDER BY created_at DESC LIMIT ?",
            (last_n,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ---- 内部 ----

    def _evict_if_needed(self) -> None:
        """超出容量时淘汰最旧的记录。"""
        count = len(self)
        if count > self._max_size:
            excess = count - self._max_size
            self._conn.execute(
                "DELETE FROM rl_experiences WHERE id IN "
                "(SELECT id FROM rl_experiences ORDER BY created_at ASC LIMIT ?)",
                (excess,),
            )
            self._conn.commit()

    @staticmethod
    def _row_to_transition(row: sqlite3.Row) -> Transition:
        return Transition(
            state=json.loads(row["state"]),
            action=row["action"],
            reward=row["reward"],
            next_state=json.loads(row["next_state"]) if row["next_state"] else None,
            done=bool(row["done"]),
            priority=row["priority"],
            user_id=row["user_id"],
            instruction=row["instruction"] or "",
        )
