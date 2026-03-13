# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

4v4 专业辩论语音智能体（Voice Agent），支持实时语音辩论交互（<1000ms RTT），具备抢话打断和辩论状态记忆功能。

## 开发命令

```bash
# 安装依赖
pip install -r requirements.txt

# 启动开发服务器（从项目根目录）
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 或直接运行
python main.py
```

访问 http://localhost:8000 打开前端界面。

## 环境变量配置（.env）

```
DEEPGRAM_API_KEY=xxx      # Deepgram STT/TTS
OPENROUTER_API_KEY=xxx    # OpenRouter LLM
LLM_MODEL=anthropic/claude-3.5-sonnet
```

## 架构

```
main.py          → FastAPI WebSocket 主入口，协调 STT/LLM/TTS 流水线
agent_logic.py   → 辩手状态机，角色切换，OpenRouter 流式调用
memory.py        → Markdown 草稿本内存，图尔敏论证模型记录
index.html       → 前端 UI
app.js           → Web Audio API 音频捕获/播放，WebSocket 通信
```

数据流：麦克风 PCM → WebSocket → Deepgram STT → agent_logic LLM → Deepgram TTS → WebSocket → 前端播放

## 核心约束

### 禁止
- 引入 Celery、Redis、消息队列等重型中间件
- 将 STT/LLM/TTS 拆分为独立微服务
- 使用同步阻塞 I/O（必须全程 async/await）
- 在前端做辩论逻辑计算
- 忽略打断（Interruption）机制

### 必须
- WebSocket 二进制流传输音频
- 服务端实现 VAD + Mutex 打断互斥锁
- 每轮发言前读取 memory.py 草稿本
- 所有 API 调用有超时处理和错误日志

## 延迟目标

| 阶段 | 目标 |
|------|------|
| STT | < 300ms |
| LLM 首 token | < 400ms |
| TTS 首字节 | < 250ms |
| 总 RTT | < 1000ms |

## 辩论角色

- 一辩（立论）：图尔敏框架开篇，90-120秒
- 二辩（攻辩）：追问质疑，每问 <15秒
- 三辩（自由辩）：快速反驳，支持打断
- 四辩（总结）：升华收尾，3-4分钟

详细角色提示词见 `skill.md`。
