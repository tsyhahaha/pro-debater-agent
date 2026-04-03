# Pro-Debater-Agent 项目解析文档

# 1 项目概述

## 1.1 项目目标

**Pro-Debater-Agent** 是一个 **实时语音多智能体辩论系统**。

系统能够：

* 实时语音识别用户发言
* 自动生成辩论反驳
* 进行多角色辩论
* 使用语音合成回复
* 支持打断、实时互动

整体目标：

> 构建一个类似真人辩论赛的 AI 辩论系统。

例如：

用户说话
↓
AI识别语音
↓
AI辩手分析论点
↓
生成反驳
↓
AI语音回复

---

# 2 技术架构

系统采用 **前后端分离 + WebSocket 实时流处理**。

整体架构：

```
用户语音
   │
   ▼
浏览器 Frontend
(Web Audio API)
   │
WebSocket
   │
   ▼
FastAPI Server
   │
   ├── Deepgram STT
   │     语音 → 文本
   │
   ├── DebaterAgent
   │     论证逻辑
   │
   ├── MiniMax LLM
   │     生成反驳
   │
   └── TTS
         文本 → 语音
   │
   ▼
浏览器播放语音
```

核心特点：

* **低延迟 (<1000ms)**
* **实时语音交互**
* **多角色辩论**

---

# 3 项目目录结构

项目核心结构如下：

```
pro-debater-agent
│
├── main.py
│
├── debater_agent
│   ├── app.py
│   ├── agent_logic.py
│   ├── memory.py
│   ├── minimax_client.py
│   └── tts_client.py
│
├── frontend
│   ├── index.html
│   ├── app.js
│   └── audio-processor.js
│
├── tests
│
├── docs
│
├── requirements.txt
│
└── skill.md
```

---

# 4 各模块详细说明

## 4.1 main.py

作用：

```
项目启动入口
```

代码本质：

```python
from debater_agent.app import app
```

启动服务：

```
uvicorn main:app --reload
```

因此：

> 所有核心逻辑在 `debater_agent` 目录。

---

# 5 核心模块解析

## 5.1 app.py

位置：

```
debater_agent/app.py
```

这是 **整个系统的主控制器**。

主要职责：

1. 启动 FastAPI
2. 管理 WebSocket 连接
3. 接收浏览器音频流
4. 调用 STT 识别语音
5. 调用 DebaterAgent 生成反驳
6. 调用 TTS 合成语音
7. 返回音频给浏览器

核心流程：

```
WebSocket连接
     │
接收音频流
     │
Deepgram STT
     │
得到文本
     │
DebaterAgent
     │
生成反驳文本
     │
TTS合成
     │
返回音频
```

---

# 6 Agent系统核心

系统的智能逻辑在：

```
agent_logic.py
```

核心类：

```
DebaterAgent
```

这个类负责：

```
AI辩论逻辑
```

功能包括：

* 生成论点
* 分析对手观点
* 生成反驳
* 控制辩论阶段

---

# 7 辩论阶段系统

系统模拟 **真实辩论赛流程**。

阶段定义：

```
DebateStage
```

常见阶段：

```
OPENING
CROSS_EXAMINATION
FREE_DEBATE
CLOSING
```

流程：

```
一辩立论
↓
攻辩
↓
自由辩
↓
总结陈词
```

每个阶段：

```
Prompt不同
策略不同
```

---

# 8 辩手角色设计

系统模拟 **4v4辩论赛角色**：

| 角色 | 职责   |
| -- | ---- |
| 一辩 | 开篇立论 |
| 二辩 | 攻辩质询 |
| 三辩 | 自由辩  |
| 四辩 | 总结陈词 |

角色定义：

```
DebaterRole
```

不同角色：

```
prompt不同
策略不同
语气不同
```

---

# 9 论证逻辑（图尔敏模型）

系统内部使用 **Toulmin Argument Model（图尔敏论证模型）**。

分析步骤：

1 提取对方主张

```
Claim
```

2 找论据

```
Grounds
```

3 找推理逻辑

```
Warrant
```

4 找漏洞

```
Logical flaw
```

5 生成反驳

```
Rebuttal
```

这使得 AI 的辩论 **更像真人逻辑**。

---

# 10 Memory系统

核心文件：

```
memory.py
```

实现：

```
多层记忆系统
```

记忆结构：

```
短期记忆
↓
对话历史
↓
论点账本
↓
压缩总结
```

作用：

避免：

```
token过多
上下文爆炸
```

同时保持：

```
辩论连贯性
```

---

# 11 LLM 调用层

文件：

```
minimax_client.py
```

作用：

统一管理 **LLM调用**。

支持：

```
MiniMax-M2.5
MiniMax-M2.5-highspeed
```

负责：

* Prompt发送
* Token统计
* Cache优化
* 多模型分工

模型分工：

| 模型         | 用途   |
| ---------- | ---- |
| generation | 生成辩论 |
| judge      | 评分   |
| summary    | 历史压缩 |

---

# 12 TTS系统

文件：

```
tts_client.py
```

作用：

```
文本 → 语音
```

支持：

```
Deepgram
MiniMax TTS
```

流程：

```
AI生成文本
↓
TTS
↓
返回音频
```

---

# 13 前端系统

目录：

```
frontend
```

核心文件：

```
index.html
app.js
audio-processor.js
```

功能：

| 功能    | 实现            |
| ----- | ------------- |
| 麦克风采集 | Web Audio API |
| 音频处理  | AudioWorklet  |
| 实时通信  | WebSocket     |
| 播放语音  | AudioBuffer   |

流程：

```
用户说话
↓
音频采集
↓
WebSocket发送
↓
服务器处理
↓
返回音频
↓
浏览器播放
```

---

# 14 实时语音交互

系统特点：

```
低延迟实时语音
```

关键技术：

### WebSocket

实时双向通信

### VAD

```
Voice Activity Detection
```

用于：

```
打断AI讲话
```

---

# 15 系统完整运行流程

完整流程：

```
用户讲话
   │
   ▼
前端采集音频
   │
   ▼
WebSocket发送
   │
   ▼
Deepgram STT
   │
   ▼
得到文本
   │
   ▼
DebaterAgent分析
   │
   ▼
MiniMax生成反驳
   │
   ▼
TTS生成语音
   │
   ▼
发送回浏览器
   │
   ▼
播放AI语音
```

---

# 16 代码阅读顺序（强烈推荐）

如果你刚接手项目，推荐阅读顺序：

### 第一步

```
README.md
```

理解项目目标

---

### 第二步

```
main.py
```

理解入口

---

### 第三步

```
debater_agent/app.py
```

理解系统架构

---

### 第四步（最重要）

```
agent_logic.py
```

理解：

```
AI辩论逻辑
```

---

### 第五步

```
memory.py
```

理解：

```
记忆管理
```

---

### 第六步

```
minimax_client.py
```

理解：

```
LLM调用
```

---

# 17 如果你要改需求

一般改这里：

### 改 AI 辩论逻辑

```
agent_logic.py
```

---

### 改 prompt

```
skill.md
```

---

### 改记忆策略

```
memory.py
```

---

### 改模型

```
.env
```

---

### 改前端

```
frontend/app.js
```

---

# 18 项目可以扩展的方向

未来可以扩展：

### 1 多 Agent

例如：

```
8v8辩论
```

---

### 2 自动评委

```
Judge Agent
```

自动评分。

---

### 3 RAG知识库

支持：

```
真实数据辩论
```

---

### 4 UI升级

加入：

```
辩论时间轴
观点图谱
实时评分
```

---

# 19 项目本质

这个系统本质是：

```
LLM + Prompt工程 + State Machine + Memory
```

其中：

| 组件            | 作用     |
| ------------- | ------ |
| LLM           | 生成论点   |
| Prompt        | 控制角色   |
| State Machine | 控制辩论流程 |
| Memory        | 保持上下文  |

---

# 20 一句话总结

**Pro-Debater-Agent 是一个实时语音多智能体辩论系统。**

核心能力：

```
语音识别
+
多角色辩论
+
LLM推理
+
语音合成
+
实时交互
```

---

# 21 如果你要深入理解这个项目

下一步建议你重点研究：

```
agent_logic.py
memory.py
app.py
```

因为：

> 90% 的系统逻辑在这里。
