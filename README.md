# 4v4 专业辩论语音智能体

基于 Deepgram STT/TTS + MiniMax M2.5 的实时语音辩论 AI，支持 <1000ms RTT 低延迟交互、抢话打断、分层辩论记忆和自动历史压缩。

## 技术栈

- **后端**: Python FastAPI + WebSocket
- **语音识别**: Deepgram Nova 2 (STT)
- **语音合成**: Deepgram Aura 2 (TTS)
- **大模型**: MiniMax-M2.5 / MiniMax-M2.5-highspeed
- **前端**: 原生 HTML + JS, Web Audio API

## 快速开始

### 1. 安装依赖

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置环境变量

创建 `.env` 文件：

```env
DEEPGRAM_API_KEY=your_deepgram_api_key
MINIMAX_API_KEY=your_minimax_api_key
MINIMAX_BASE_URL=https://api.minimaxi.com/v1
MINIMAX_GENERATION_MODEL=MiniMax-M2.5-highspeed
MINIMAX_JUDGE_MODEL=MiniMax-M2.5-highspeed
MINIMAX_SUMMARY_MODEL=MiniMax-M2.5-highspeed
TTS_PROVIDER=minimax
MINIMAX_TTS_URL=https://api.minimaxi.com/v1/t2a_v2
MINIMAX_TTS_MODEL=speech-2.8-turbo
MINIMAX_TTS_VOICE_ID=Chinese (Mandarin)_Reliable_Executive
```

> 如果你更看重实时语音交互的首响应速度，建议 generation 也用 `MiniMax-M2.5-highspeed`。

> 未配置 API key 时会进入调试模式，LLM 返回固定示例响应。

### 3. 启动服务

```bash
source venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

访问 http://localhost:8000

## 项目结构

```
├── main.py                     # 兼容入口，保留 uvicorn main:app
├── debater_agent/
│   ├── __init__.py
│   ├── app.py                  # FastAPI WebSocket 主入口
│   ├── agent_logic.py          # 辩手状态机、Judge/Generation/TTS
│   ├── memory.py               # 四层记忆、预算感知压缩、论点账本
│   └── minimax_client.py       # MiniMax 模型分工、usage 统计、cache-friendly 请求
├── frontend/
│   ├── index.html              # 前端 UI
│   ├── app.js                  # Web Audio + WebSocket 通信
│   └── audio-processor.js      # AudioWorklet PCM 处理器
├── docs/
│   └── REAL_ENV_DEBATE_DEMO.md # 真实环境联调脚本
├── tests/                      # 单测与调试脚本
├── skill.md                    # 辩论逻辑与角色配置
└── requirements.txt            # Python 依赖
```

## 核心功能

### 辩手角色

| 角色 | 职责 | 风格 |
|------|------|------|
| 一辩 | 开篇立论，建立定义与三大支柱 | 权威、稳重 |
| 二辩 | 攻辩质询，图尔敏分解攻击 | 犀利、精准 |
| 三辩 | 自由辩论，快速反驳 | 激进、强势 |
| 四辩 | 总结陈词，价值升华 | 宏观、感染力 |

### 图尔敏论证模型

Agent 内部执行五步分析：
1. 提取对方核心主张 (Claim)
2. 识别论据 (Grounds/Data)
3. 推导保证 (Warrant)
4. 漏洞定位（攻击数据或逻辑）
5. 构建反驳 (Rebuttal)

### 谬误检测

自动识别并反制：偷换概念、强词夺理、诉诸情感、复杂问句

## API 端点

| 端点 | 说明 |
|------|------|
| `GET /` | 重定向到前端页面 |
| `GET /health` | 健康检查 |
| `WS /ws/{client_id}` | WebSocket 音频流 |

## WebSocket 消息协议

### 客户端 → 服务端

```json
{"type": "set_stage", "stage": "FREE_DEBATE"}
{"type": "set_role", "role": "3"}
{"type": "interrupt"}
{"type": "export_memory"}
{"type": "ping"}
```

### 服务端 → 客户端

```json
{"type": "transcript", "text": "...", "is_final": true, "speech_final": true}
{"type": "agent_thinking", "transcript": "..."}
{"type": "agent_done"}
{"type": "interrupt"}
{"type": "memory_export", "content": "..."}
{"type": "pong"}
```

## 延迟目标

| 阶段 | 目标 |
|------|------|
| STT 识别 | < 300ms |
| LLM 首 token | < 400ms |
| TTS 首字节 | < 250ms |
| 总 RTT | < 1000ms |

## License

MIT
