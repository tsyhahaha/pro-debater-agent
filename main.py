"""
main.py — FastAPI WebSocket 服务主入口

职责：
- 维护与浏览器客户端的 WebSocket 全双工连接
- 将音频流中转至 Deepgram STT 获取转录文本
- 协调 agent_logic.py 生成驳论并回传 TTS 音频流
- 实现打断检测（VAD）互斥锁逻辑

使用: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager

from deepgram import (
    DeepgramClient,
    DeepgramClientOptions,
    LiveOptions,
    LiveTranscriptionEvents,
)
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from loguru import logger

from agent_logic import DebaterAgent, DebateStage, DebaterRole

load_dotenv()


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI 应用初始化
# ──────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("4v4 辩论语音 Agent 启动中...")
    yield
    logger.info("服务关闭")


app = FastAPI(
    title="4v4 专业辩论语音 Agent",
    description="基于 Deepgram STT/TTS + OpenRouter LLM 的实时辩论 AI",
    version="1.0.0",
    lifespan=lifespan,
)

# 挂载静态文件（前端）- 当前目录结构
static_dir = os.path.dirname(__file__)
app.mount("/static", StaticFiles(directory=static_dir, html=True), name="static")


# ──────────────────────────────────────────────────────────────────────────────
# WebSocket 连接管理器
# ──────────────────────────────────────────────────────────────────────────────

class ConnectionManager:
    """管理 WebSocket 连接与 Agent 实例"""

    def __init__(self):
        self.active_connections: dict[str, WebSocket] = {}
        self.agents: dict[str, DebaterAgent] = {}
        self.speaking_locks: dict[str, asyncio.Lock] = {}

    async def connect(self, ws: WebSocket, client_id: str):
        await ws.accept()
        self.active_connections[client_id] = ws
        self.agents[client_id] = DebaterAgent()
        self.speaking_locks[client_id] = asyncio.Lock()
        logger.info(f"客户端连接: {client_id}")

    def disconnect(self, client_id: str):
        self.active_connections.pop(client_id, None)
        self.agents.pop(client_id, None)
        self.speaking_locks.pop(client_id, None)
        logger.info(f"客户端断开: {client_id}")

    async def send_json(self, client_id: str, data: dict):
        ws = self.active_connections.get(client_id)
        if ws:
            await ws.send_json(data)

    async def send_audio(self, client_id: str, audio_bytes: bytes):
        ws = self.active_connections.get(client_id)
        if ws:
            await ws.send_bytes(audio_bytes)


manager = ConnectionManager()


# ──────────────────────────────────────────────────────────────────────────────
# Deepgram STT 实时转录
# ──────────────────────────────────────────────────────────────────────────────

async def create_deepgram_live_connection(client_id: str, on_transcript_callback):
    """
    创建 Deepgram 实时转录连接。
    每当检测到完整句子（is_final=True）时，触发回调。
    """
    deepgram_key = os.getenv("DEEPGRAM_API_KEY", "")
    if not deepgram_key:
        logger.error("DEEPGRAM_API_KEY 未配置")
        return None

    config = DeepgramClientOptions(options={"keepalive": "true"})
    deepgram = DeepgramClient(deepgram_key, config)

    options = LiveOptions(
        model="nova-2",
        language="zh-CN",       # 中文支持
        smart_format=True,
        interim_results=True,   # 中间结果用于 VAD 检测
        utterance_end_ms=1000,  # 停顿超过1秒认为句子结束
        vad_events=True,
        endpointing=300,        # 端点检测敏感度（毫秒）
        encoding="linear16",
        sample_rate=16000,
        channels=1,
    )

    connection = deepgram.listen.asyncwebsocket.v("1")

    async def on_transcript(self_dg, result, **kwargs):
        try:
            sentence = result.channel.alternatives[0].transcript
            is_final = result.is_final
            speech_final = result.speech_final

            if sentence.strip():
                await manager.send_json(client_id, {
                    "type": "transcript",
                    "text": sentence,
                    "is_final": is_final,
                    "speech_final": speech_final,
                })

            # 仅在句子完全结束时触发 Agent 处理
            if speech_final and sentence.strip():
                logger.info(f"[STT 完整句] {sentence}")
                await on_transcript_callback(sentence)
        except Exception as e:
            logger.error(f"转录回调错误: {e}")

    async def on_utterance_end(self_dg, utterance_end, **kwargs):
        logger.debug("检测到话语结束")

    connection.on(LiveTranscriptionEvents.Transcript, on_transcript)
    connection.on(LiveTranscriptionEvents.UtteranceEnd, on_utterance_end)

    await connection.start(options)
    return connection


# ──────────────────────────────────────────────────────────────────────────────
# 主 WebSocket 端点
# ──────────────────────────────────────────────────────────────────────────────

@app.websocket("/ws/{client_id}")
async def websocket_endpoint(ws: WebSocket, client_id: str):
    await manager.connect(ws, client_id)
    agent = manager.agents[client_id]
    lock = manager.speaking_locks[client_id]

    # 当收到完整 STT 句子时的处理函数
    async def handle_transcript(transcript: str):
        """
        核心处理流程：
        1. 如果 Agent 正在说话 → 打断 + 继续处理
        2. 获取锁 → 生成驳论 → 流式发送 TTS 音频
        """
        # 检测是否需要打断当前 TTS 输出
        if agent.can_interrupt():
            logger.info("检测到打断！停止当前 TTS 输出")
            agent.handle_interrupt()
            # 通知前端停止播放当前音频
            await manager.send_json(client_id, {"type": "interrupt"})

        # 使用锁确保同一时间只有一个 Agent 在处理
        if lock.locked():
            logger.warning("Agent 忙碌，跳过本轮处理")
            return

        async with lock:
            try:
                # 触发 LLM as Judge 语义判断
                await manager.send_json(client_id, {
                    "type": "agent_evaluating"
                })
                
                should_speak = await agent.should_agent_speak(transcript)
                if not should_speak:
                    logger.info("Agent 判定无需接话，跳过此轮。")
                    await manager.send_json(client_id, {
                        "type": "agent_skipped"
                    })
                    return

                # 通知前端 Agent 开始思考
                await manager.send_json(client_id, {
                    "type": "agent_thinking",
                    "transcript": transcript,
                })

                # 流式接收 TTS 音频和文字并发送至前端
                async for chunk_type, chunk_data in agent.process_opponent_speech(transcript):
                    if chunk_type == "audio":
                        await manager.send_audio(client_id, chunk_data)
                    elif chunk_type == "text":
                        await manager.send_json(client_id, {
                            "type": "agent_transcript",
                            "text": chunk_data
                        })

                # 通知前端 Agent 说话结束
                await manager.send_json(client_id, {"type": "agent_done"})

            except Exception as e:
                logger.error(f"处理对方发言时出错: {e}")
                await manager.send_json(client_id, {
                    "type": "error",
                    "message": str(e),
                })

    # 创建 Deepgram STT 连接
    dg_connection = await create_deepgram_live_connection(client_id, handle_transcript)

    try:
        while True:
            message = await ws.receive()

            if "bytes" in message and message["bytes"]:
                # 接收麦克风 PCM 音频流，转发至 Deepgram
                audio_bytes = message["bytes"]
                if dg_connection:
                    await dg_connection.send(audio_bytes)

            elif "text" in message and message["text"]:
                # 处理控制消息
                try:
                    data = json.loads(message["text"])
                    msg_type = data.get("type", "")

                    if msg_type == "set_stage":
                        stage = DebateStage(data.get("stage", "FREE_DEBATE"))
                        agent.set_stage(stage)

                    elif msg_type == "set_role":
                        role_map = {
                            "1": DebaterRole.FIRST,
                            "2": DebaterRole.SECOND,
                            "3": DebaterRole.THIRD,
                            "4": DebaterRole.FOURTH,
                        }
                        role = role_map.get(data.get("role", "3"), DebaterRole.THIRD)
                        agent.set_role(role)

                    elif msg_type == "interrupt":
                        agent.handle_interrupt(data.get("unfinished_text", ""))
                        await manager.send_json(client_id, {"type": "interrupt"})

                    elif msg_type == "export_memory":
                        await manager.send_json(client_id, {
                            "type": "memory_export",
                            "content": agent.memory.export_markdown(),
                        })

                    elif msg_type == "ping":
                        await manager.send_json(client_id, {"type": "pong"})

                except json.JSONDecodeError:
                    logger.warning(f"无效的 JSON 消息: {message['text'][:50]}")

    except WebSocketDisconnect:
        logger.info(f"WebSocket 断开: {client_id}")
    except Exception as e:
        logger.error(f"WebSocket 错误: {e}")
    finally:
        if dg_connection:
            await dg_connection.finish()
        manager.disconnect(client_id)


# ──────────────────────────────────────────────────────────────────────────────
# REST API 端点（辅助调试）
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "4v4 辩论语音 Agent",
        "active_connections": len(manager.active_connections),
    }


@app.get("/")
async def root():
    """重定向到前端页面"""
    return RedirectResponse(url="/static/index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", 8000)),
        reload=True,
        log_level=os.getenv("LOG_LEVEL", "info"),
    )
