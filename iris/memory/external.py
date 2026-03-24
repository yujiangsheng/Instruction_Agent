"""外部记忆 —— RAG 检索与网络搜索。

提供两种外部知识增强途径：
1. RAG（检索增强生成）：基于本地知识库的向量检索
2. 网络搜索：实时查询外部信息

RAG 使用轻量级 TF-IDF 向量化作为默认引擎（无需 GPU），
同时预留 Retriever 协议接口以支持更强的语义检索。

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger("iris.memory")


# ============================================================
# 向量检索接口（策略模式）
# ============================================================


class Retriever(Protocol):
    """检索器接口协议。"""

    def add_documents(self, docs: list[dict[str, Any]]) -> None: ...

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]: ...


# ============================================================
# 轻量级 TF-IDF 检索（零额外依赖）
# ============================================================


def _tokenize(text: str) -> list[str]:
    """简单分词：按非字母数字字符和单个中文字符切分。"""
    # 将中文字符用空格隔开以实现字级分词
    spaced = re.sub(r"([\u4e00-\u9fff])", r" \1 ", text)
    tokens = re.findall(r"\w+", spaced.lower())
    return tokens


class TFIDFRetriever:
    """基于 TF-IDF 余弦相似度的简易检索器。"""

    def __init__(self) -> None:
        self._docs: list[dict[str, Any]] = []
        self._tf_vectors: list[dict[str, float]] = []
        self._df: Counter[str] = Counter()

    def add_documents(self, docs: list[dict[str, Any]]) -> None:
        for doc in docs:
            text = doc.get("text", "")
            tokens = _tokenize(text)
            tf = Counter(tokens)
            total = len(tokens) or 1
            tf_norm = {t: c / total for t, c in tf.items()}
            self._docs.append(doc)
            self._tf_vectors.append(tf_norm)
            for t in set(tokens):
                self._df[t] += 1

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if not self._docs:
            return []
        q_tokens = _tokenize(query)
        q_tf = Counter(q_tokens)
        q_total = len(q_tokens) or 1
        n = len(self._docs)

        scores: list[tuple[float, int]] = []
        for idx, doc_tf in enumerate(self._tf_vectors):
            score = 0.0
            for t, cnt in q_tf.items():
                if t in doc_tf:
                    idf = math.log((n + 1) / (self._df.get(t, 0) + 1)) + 1
                    score += (cnt / q_total) * doc_tf[t] * idf * idf
            scores.append((score, idx))

        scores.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, idx in scores[:top_k]:
            if score > 0:
                result = dict(self._docs[idx])
                result["score"] = round(score, 4)
                results.append(result)
        return results


# ============================================================
# 知识库管理（SQLite 持久化 + 检索器）
# ============================================================


class KnowledgeBase:
    """本地 RAG 知识库。"""

    def __init__(self, db_path: str | Path = "iris_memory.db") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._retriever = TFIDFRetriever()
        self._load_into_retriever()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """\
            CREATE TABLE IF NOT EXISTS knowledge_docs (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                text        TEXT NOT NULL,
                metadata    TEXT,
                source      TEXT,
                created_at  REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def _load_into_retriever(self) -> None:
        """启动时将全部文档加载进检索器。"""
        rows = self._conn.execute(
            "SELECT id, text, metadata, source FROM knowledge_docs"
        ).fetchall()
        docs = []
        for r in rows:
            doc: dict[str, Any] = {"id": r["id"], "text": r["text"], "source": r["source"]}
            if r["metadata"]:
                doc["metadata"] = json.loads(r["metadata"])
            docs.append(doc)
        if docs:
            self._retriever.add_documents(docs)
            logger.info("RAG 知识库加载了 %d 篇文档", len(docs))

    def add_document(
        self,
        text: str,
        source: str = "manual",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """添加一篇文档到知识库。"""
        now = time.time()
        meta_str = json.dumps(metadata, ensure_ascii=False) if metadata else None
        cursor = self._conn.execute(
            "INSERT INTO knowledge_docs (text, metadata, source, created_at) VALUES (?, ?, ?, ?)",
            (text, meta_str, source, now),
        )
        self._conn.commit()
        doc_id = cursor.lastrowid
        # 同步到内存检索器
        doc: dict[str, Any] = {"id": doc_id, "text": text, "source": source}
        if metadata:
            doc["metadata"] = metadata
        self._retriever.add_documents([doc])
        return doc_id  # type: ignore[return-value]

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        return self._retriever.search(query, top_k=top_k)

    def close(self) -> None:
        self._conn.close()


# ============================================================
# 网络搜索接口（可扩展）
# ============================================================


class WebSearchResult:
    """一条搜索结果。"""

    def __init__(self, title: str, snippet: str, url: str) -> None:
        self.title = title
        self.snippet = snippet
        self.url = url


class WebSearchProvider(Protocol):
    """网络搜索提供者接口。"""

    def search(self, query: str, max_results: int = 3) -> list[WebSearchResult]: ...


class DummyWebSearch:
    """占位实现，实际使用时替换为真正的搜索 API。"""

    def search(self, query: str, max_results: int = 3) -> list[WebSearchResult]:
        logger.debug("WebSearch 未配置，跳过网络搜索: %s", query)
        return []


# ============================================================
# 外部记忆统一接口
# ============================================================


class ExternalMemory:
    """外部记忆 = RAG + 网络搜索。"""

    def __init__(
        self,
        db_path: str | Path = "iris_memory.db",
        web_search: WebSearchProvider | None = None,
    ) -> None:
        self.knowledge_base = KnowledgeBase(db_path=db_path)
        self.web_search: WebSearchProvider = web_search or DummyWebSearch()

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """综合 RAG 和网络搜索返回相关文档。"""
        results = self.knowledge_base.search(query, top_k=top_k)

        # 网络搜索补充
        web_results = self.web_search.search(query, max_results=top_k)
        for wr in web_results:
            results.append(
                {
                    "text": f"{wr.title}: {wr.snippet}",
                    "source": "web",
                    "url": wr.url,
                    "score": 0.0,
                }
            )
        return results

    def to_prompt_context(self, query: str, top_k: int = 3) -> str:
        """检索外部知识并生成 prompt 注入文本。"""
        results = self.retrieve(query, top_k=top_k)
        if not results:
            return ""
        lines = ["【外部知识参考】"]
        for i, r in enumerate(results, 1):
            source = r.get("source", "unknown")
            lines.append(f"  {i}. [{source}] {r['text']}")
        return "\n".join(lines)

    def close(self) -> None:
        self.knowledge_base.close()
