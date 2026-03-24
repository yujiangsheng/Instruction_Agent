# Iris — 深度强化学习驱动的智能对话体

<p align="center">
  <strong>基于 DRL + 本地小 LLM 的多轮对话语音指令智能体</strong><br>
  语义级意图理解 · 四层记忆架构 · 深度强化学习持续进化 · 主动交流
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/Version-0.4.0-orange" alt="Version">
  <img src="https://img.shields.io/badge/LLM-Ollama%2FQwen2.5-purple" alt="LLM">
</p>

---

## 目录

- [项目简介](#项目简介)
- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [使用示例](#使用示例)
- [API 接口文档](#api-接口文档)
- [深度强化学习系统](#深度强化学习系统)
- [记忆系统详解](#记忆系统详解)
- [支持的操作集](#支持的操作集)
- [扩展与定制](#扩展与定制)
- [技术细节](#技术细节)
- [许可证](#许可证)

---

## 项目简介

**Iris** 是一个基于本地小 LLM（默认 **Ollama / qwen2.5:7b**）的智能语音指令智能体，通过**深度强化学习（DRL）**从用户反馈中持续进化决策能力。Iris 能在自然对话中理解用户的显式指令和隐式意图，将其拆解为结构化操作序列，并在不确定时主动与用户交流以获取更清晰的指令。也可配合其他小 LLM（Qwen2.5-7B-Instruct、Llama 3、Gemma 2 等）使用。

**核心理念：** 不只是一个指令解析器——Iris 是一个会思考、会学习、会主动沟通的智能体。

---

## 核心特性

### 🧠 深度强化学习（DRL）

Iris 在 LLM 输出之上叠加了一个 **DQN 策略网络**，通过五种决策动作持续优化行为：

| 决策动作 | 说明 |
|---------|------|
| **EXECUTE** | 直接执行 LLM 的解析结果 |
| **CLARIFY** | 主动向用户确认/澄清，避免误操作 |
| **BOOST** | 从历史经验中提升操作置信度 |
| **REDUCE** | 裁剪低置信操作，精简为最可能的结果 |
| **SEEK_FEEDBACK** | 执行后主动请求用户反馈，加速学习 |

- **奖励模型**：用户正向反馈 → +1.0，否定 → -1.0，修正 → -0.5，无反馈隐式接受 → +0.3
- **经验持久化**：SQLite 存储经验回放，跨会话累积
- **探索与利用**：epsilon-greedy 策略，自动衰减探索率

### 💬 多轮对话

- **上下文理解**：维护对话历史，理解"然后再调高一点"等话语
- **主动澄清**：置信度不足时主动询问——"您是想打开客厅的灯还是卧室的灯？"
- **反馈闭环**：理解"对"（肯定）或"不是"（否定），并从中学习

### 🎯 语义级意图理解

- **同义表达识别**："停止播放"、"关掉音响"、"不要再播了" → 同一意图
- **隐式意图推理**："车里太热了" → 打开空调 + 制冷模式 + 调低温度
- **场景化理解**："有点暗" → 调高亮度，"太吵了" → 调低音量

### 📦 四层记忆系统

- **工作记忆**：维护会话内多轮对话上下文（滑动窗口）
- **长期记忆**：用户画像（偏好、口音修正、操作频率统计）
- **持久记忆**：跨用户全局知识（修正模式、消歧规则、参数归一化）
- **外部记忆**：RAG 知识库检索 + 可扩展网络搜索

### 📈 持续学习机制

- **对话中自然学习**：用户说"对"积累正面经验，说"不是"记录错误模式
- **显式反馈接口**：提交修正后更新口音映射、偏好和消歧规则
- **越用越聪明**：操作频率统计理解习惯；口音修正累积适应语音特征

---

## 系统架构

```
┌──────────────────────────────────────────────────────────────┐
│                       Iris Agent                              │
│                                                               │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐ │
│  │  Prompt   │←─│  Memory  │←─│  Model   │←─│ RL Decision  │ │
│  │ Builder   │  │ Manager  │  │  Client  │  │    Layer     │ │
│  └──────────┘  └────┬─────┘  └──────────┘  └──────┬───────┘ │
│                     │                               │         │
│         ┌───────────┼───────────┐          ┌───────┴───────┐ │
│         ▼           ▼           ▼          ▼               │ │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────────────┐ │ │
│  │  Working  │ │Long-Term │ │Persistent│ │  DQN Policy   │ │ │
│  │  Memory   │ │  Memory  │ │  Memory  │ │   Network     │ │ │
│  │ (会话内)  │ │(用户画像) │ │(全局经验) │ │(64→128→64→5) │ │ │
│  └──────────┘ └──────────┘ └──────────┘ └───────────────┘ │ │
│                     │                     ┌───────────────┐ │ │
│                     ▼                     │  Experience   │ │ │
│              ┌──────────┐                 │   Buffer      │ │ │
│              │ External │                 │  (SQLite)     │ │ │
│              │  Memory  │                 └───────────────┘ │ │
│              │(RAG+搜索) │                 ┌───────────────┐ │ │
│              └──────────┘                 │  Reward Model │ │ │
│                                           └───────────────┘ │ │
│                                           ┌───────────────┐ │ │
│                                           │ State Encoder │ │ │
│                                           │  (64 dim)     │ │ │
│                                           └───────────────┘ │ │
└──────────────────────────────────────────────────────────────┘

对话工作流：
  用户输入 → 记忆组装 → LLM 解析 → RL 决策 → 输出
                                        ↓
                   [直接执行|主动确认|提升置信|裁剪操作|请求反馈]
                                        ↓
                         用户反馈 → 奖励计算 → DQN 训练 → 策略更新
```

---

## 项目结构

```
Instruction_Agent/
├── LICENSE                        # MIT License
├── README.md                      # 项目文档
├── config.yaml                    # 配置文件（模型/记忆/RL/服务器）
├── main.py                        # 入口（CLI / Server 双模式）
├── requirements.txt               # Python 依赖
├── instruction_agent_prompt.txt   # 原始 Prompt 设计参考
│
└── iris/                          # 核心包
    ├── __init__.py                #   包元数据与版本
    ├── agent.py                   #   IrisAgent 核心（LLM + 记忆 + RL）
    ├── api.py                     #   FastAPI REST 服务
    ├── config.py                  #   YAML 配置加载
    ├── operations.py              #   预定义操作注册表
    ├── prompt.py                  #   System Prompt 动态构建
    │
    ├── memory/                    #   四层记忆系统
    │   ├── __init__.py            #     记忆模块入口
    │   ├── working.py             #     工作记忆（会话内对话历史）
    │   ├── long_term.py           #     长期记忆（用户画像与习惯）
    │   ├── persistent.py          #     持久记忆（全局经验知识库）
    │   ├── external.py            #     外部记忆（RAG + 网络搜索）
    │   └── manager.py             #     统一记忆管理器
    │
    └── rl/                        #   深度强化学习模块
        ├── __init__.py            #     RL 模块入口
        ├── experience.py          #     经验回放缓冲区（SQLite 持久化）
        ├── reward.py              #     奖励模型（反馈 → 数值信号）
        ├── state.py               #     状态编码器（对话 → 64 维向量）
        ├── policy.py              #     DQN 策略网络（NumPy 实现）
        └── trainer.py             #     训练管理器（在线/离线）
```

---

## 快速开始

### 环境要求

- Python 3.9+
- 兼容 OpenAI API 格式的模型服务（vLLM / Ollama / LMStudio 等）

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置模型

编辑 `config.yaml` 配置模型 API 地址：

```yaml
model:
  base_url: "http://localhost:11434/v1"  # Ollama 默认地址
  model_name: "qwen2.5:7b"              # Ollama 模型名（也可用其他小 LLM）
  api_key: "EMPTY"                       # 本地部署可填任意值

rl:
  enabled: true    # 启用深度强化学习
  epsilon: 0.3     # 探索率（会自动衰减）
```

### 3. 启动

**交互式命令行：**

```bash
python main.py cli -v    # -v 开启调试日志
```

**API 服务：**

```bash
python main.py server    # 默认 http://localhost:8080
```

### CLI 命令

| 命令 | 说明 |
|------|------|
| 直接输入自然语言 | Iris 理解意图并回复 |
| "对"/"没错" | 肯定反馈，Iris 学习正面经验 |
| "不是"/"不对" | 否定反馈，Iris 记录错误模式 |
| `/new` | 开始新会话 |
| `/user <id>` | 切换用户 |
| `/rl` | 查看 RL 训练状态 |
| `/train` | 触发离线 RL 训练 |
| `quit` / `exit` | 退出 |

---

## 使用示例

### Python SDK

```python
from iris.agent import IrisAgent

agent = IrisAgent()

# 明确指令
r1 = agent.chat("打开空调", user_id="alice")
print(r1.reply)          # "好的，空调已打开。"
print(r1.rl_action)      # "直接执行"

# 隐式意图推理
r2 = agent.chat("车里太热了", user_id="alice")
print(r2.intent_type)    # "implicit"
print(r2.operations)     # [打开空调, 设置模式(制冷), 调低温度]

# 上下文延续
r3 = agent.chat("再高一点", user_id="alice")
# Iris 理解"再"指代上一轮的温度设置

# 反馈学习
r4 = agent.chat("对，就这样", user_id="alice")
print(r4.intent_type)    # "feedback_ack" → RL 获得正向奖励

# 显式反馈修正
agent.feedback(
    user_id="alice",
    instruction="把空条打开",
    correct_operations=[{"action": "打开空调", "parameters": {}}],
    feedback_text="口音：空条→空调"
)

# 添加 RAG 知识
agent.add_knowledge(
    text="'搞起'在四川方言中表示'开始/打开'",
    source="dialect"
)

# 查看 RL 状态
print(agent.rl_stats)

# 离线训练
agent.train_rl_offline(num_epochs=10)

agent.new_session()
agent.close()
```

---

## API 接口文档

启动服务后访问 `http://localhost:8080/docs` 查看完整的 Swagger 文档。

### 核心接口

| 端点 | 方法 | 说明 |
|------|------|------|
| `/chat` | POST | 多轮对话主接口 |
| `/feedback` | POST | 提交反馈学习 |
| `/session/new` | POST | 开启新会话 |
| `/operations` | GET | 列出所有操作 |
| `/health` | GET | 健康检查（含 RL 状态） |

### 记忆管理

| 端点 | 方法 | 说明 |
|------|------|------|
| `/memory/knowledge` | POST | 添加 RAG 知识 |
| `/memory/preference` | POST/GET | 用户偏好管理 |
| `/memory/accent-correction` | POST/GET | 口音修正映射 |
| `/memory/stats/{user_id}` | GET | 用户操作统计 |

### 深度强化学习

| 端点 | 方法 | 说明 |
|------|------|------|
| `/rl/stats` | GET | RL 训练统计 |
| `/rl/train` | POST | 触发离线训练 |
| `/rl/metrics` | GET | 训练指标历史 |

### POST /chat 示例

```json
// 请求
{"message": "车里太热了", "user_id": "user_001"}

// 响应
{
  "success": true,
  "reply": "看起来车里温度太高了，我帮你打开空调并调低温度。",
  "intent_type": "implicit",
  "operations": [
    {"action": "打开空调", "parameters": {}},
    {"action": "设置空调模式", "parameters": {"模式": "制冷"}},
    {"action": "设置温度", "parameters": {"温度": "22"}}
  ],
  "confidence": 0.85,
  "memory_context_used": true,
  "rl_action": "直接执行",
  "rl_exploring": false
}
```

---

## 深度强化学习系统

### 工作原理

```
                    ┌─────────────┐
                    │  用户输入    │
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │  LLM 解析   │  → DialogueResult
                    └──────┬──────┘
                           ▼
              ┌────────────────────────┐
              │   状态编码器 (64 dim)   │
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │  DQN 策略网络           │
              │  64 → 128 → 64 → 5    │
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │   ε-greedy 决策        │
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │   调整并输出结果        │
              └───────────┬────────────┘
                          ▼
                    ┌─────────────┐
                    │  用户反馈    │
                    └──────┬──────┘
                           ▼
              ┌────────────────────────┐
              │   奖励计算             │
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │  经验缓冲区 (SQLite)   │
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │  DQN 训练              │
              └────────────────────────┘
```

### 状态向量（64 维）

| 维度 | 内容 |
|------|------|
| 0-31 | 指令文本哈希特征 |
| 32-35 | 意图类型 one-hot |
| 36 | LLM 置信度 |
| 37 | 操作数量（归一化） |
| 38 | 是否有记忆上下文 |
| 39 | 对话轮次（归一化） |
| 40 | 是否有 pending 操作 |
| 41-42 | 正/负反馈率 |
| 43 | 历史修正次数 |
| 44 | 指令长度 |
| 45-47 | 疑问/否定/情感词指示 |
| 48-55 | 用户 Top 操作分布哈希 |
| 56-63 | 保留/填充 |

### 奖励信号

| 反馈类型 | 基础奖励 | 说明 |
|---------|---------|------|
| 用户肯定 | +1.0 | "对"、"没错"、"好的" |
| 用户否定 | -1.0 | "不是"、"不对"、"算了" |
| 用户修正 | -0.5 | 提供正确操作替代 |
| 无反馈 | +0.3 | 用户直接发新指令 = 隐式接受 |
| 澄清成功 | +0.5 | 确认后成功执行 |
| 解析失败 | -0.8 | JSON 解析错误等 |

额外加成：高置信度正确时 +bonus、匹配偏好 +0.15、单轮完成 +0.1

---

## 记忆系统详解

### 工作记忆（WorkingMemory）

维护当前会话的滑动窗口（默认 20 轮），包含每轮的用户指令、Iris 回复、操作序列、意图类型和反馈。为 LLM 提供上下文以理解指代和省略。

### 长期记忆（LongTermMemory）

基于 SQLite 为每个用户存储：
- **偏好设置**：常用温度=26、音乐类型=轻音乐 等
- **口音修正**：空条→空调、大灯→大灯 等高频纠正
- **操作统计**：各操作使用频率和最近使用时间
- **自定义别名**：用户个人的操作词汇映射

### 持久记忆（PersistentMemory）

跨用户共享的全局经验库：
- **修正模式**：某指令 → 正确操作的映射（confidence 累加）
- **消歧规则**：歧义表述 → 最佳解释
- **参数归一化**：自然语言表述 → 标准参数值

### 外部记忆（ExternalMemory）

- **RAG 检索**：基于 TF-IDF 的轻量级知识库（可替换为向量数据库）
- **网络搜索**：预留 WebSearchProvider 接口

---

## 支持的操作集

### 场景一：智能家居（默认，20 种操作）

空调控制、灯光控制、媒体播放、窗帘、电视、定时器、天气查询等。

### 场景二：智能座舱（100+ 种操作）

覆盖车窗/天窗、温区空调、座椅加热/通风、灯光系统（近光/远光/雾灯/双闪/氛围灯）、导航系统、多媒体、电话通讯、车身控制、驾驶辅助、车辆信息查询等完整车载场景。

**切换操作集：**

```python
from iris.operations import build_cockpit_registry
agent = IrisAgent(registry=build_cockpit_registry())
```

---

## 扩展与定制

### 自定义操作集

```python
from iris.operations import OperationDef, OperationRegistry
from iris.agent import IrisAgent

registry = OperationRegistry()
registry.register(OperationDef(
    name="打开加湿器",
    aliases=["开加湿器"],
    param_names=["湿度"],
    description="设置目标湿度 0-100",
))
agent = IrisAgent(registry=registry)
```

### 替换 RAG 检索引擎

实现 Retriever 协议接口，替换默认的 TF-IDF 检索器：

```python
from iris.memory.external import Retriever

class MyEmbeddingRetriever:
    def add_documents(self, docs): ...
    def search(self, query, top_k=3): ...
```

### 禁用 RL

```yaml
rl:
  enabled: false
```

---

## 技术细节

### 核心设计模式

| 模式 | 应用位置 | 说明 |
|------|---------|------|
| 策略模式 | Retriever Protocol | 可插拔的检索实现 |
| 门面模式 | MemoryManager | 统一记忆接口 |
| 工厂模式 | build_*_registry() | 操作集构建 |
| 装饰器模式 | build_system_prompt() | Prompt 层层增强 |
| 数据类 | DialogueResult, Turn | 类型安全的数据封装 |

### 模型兼容性

Iris 通过 OpenAI 兼容 API 与模型交互，默认使用本地 Ollama，也支持其他小 LLM 服务：
- **Ollama**（默认）：`base_url: "http://localhost:11434/v1"`，模型名如 `qwen2.5:7b`、`llama3:8b`、`gemma2:9b`
- **vLLM**：`base_url: "http://localhost:8000/v1"`
- **LMStudio**：`base_url: "http://localhost:1234/v1"`
- **任何 OpenAI API 兼容服务**

---

## 许可证

本项目采用 [MIT License](LICENSE) 授权。

**作者与维护者：** Jiangsheng Yu

---

> *Iris — 不仅听懂你说什么，更理解你想要什么。*
