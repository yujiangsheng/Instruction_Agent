"""Iris 记忆系统。

四层记忆架构，从短期会话上下文到跨用户全局经验：
- WorkingMemory    : 工作记忆（会话内短期上下文，滑动窗口）
- LongTermMemory   : 长期记忆（用户画像、习惯、口音修正）
- PersistentMemory : 持久记忆（全局经验 / 知识积累）
- ExternalMemory   : 外部记忆（RAG 检索 + 网络搜索）

Author: Jiangsheng Yu
License: MIT
"""
