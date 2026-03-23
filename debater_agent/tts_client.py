"""
tts_client.py — lightweight TTS provider abstraction for the debate agent.

Keeps the WebSocket/audio contract simple:
- STT can stay on Deepgram
- TTS can switch providers via env without touching frontend code
"""

from __future__ import annotations

import os
from typing import AsyncIterator, Optional

import httpx

from .minimax_client import MiniMaxClient


class BaseTTSClient:
    provider_name = "tts"

    def is_configured(self) -> bool:
        raise NotImplementedError

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        raise NotImplementedError


class DeepgramTTSClient(BaseTTSClient):
    provider_name = "Deepgram"

    def __init__(self) -> None:
        self.api_key = os.getenv("DEEPGRAM_API_KEY", "")
        self.tts_url = os.getenv("DEEPGRAM_TTS_URL", "https://api.deepgram.com/v1/speak")
        self.tts_model = os.getenv("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en")

    def is_configured(self) -> bool:
        return bool(self.api_key)

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "application/json",
        }
        params = {"model": self.tts_model}
        payload = {"text": text}

        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream(
                "POST",
                self.tts_url,
                headers=headers,
                params=params,
                json=payload,
            ) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    if chunk:
                        yield chunk


class MiniMaxTTSClient(BaseTTSClient):
    provider_name = "MiniMax"

    def __init__(self, llm_client: Optional[MiniMaxClient] = None) -> None:
        self.llm_client = llm_client or MiniMaxClient()
        self.tts_url = os.getenv("MINIMAX_TTS_URL", f"{self.llm_client.base_url}/t2a_v2")
        self.tts_model = os.getenv("MINIMAX_TTS_MODEL", "speech-2.8-turbo")
        self.voice_id = os.getenv("MINIMAX_TTS_VOICE_ID", "Chinese (Mandarin)_Reliable_Executive")
        self.language_boost = os.getenv("MINIMAX_TTS_LANGUAGE_BOOST", "Chinese")
        self.audio_format = os.getenv("MINIMAX_TTS_AUDIO_FORMAT", "mp3")
        self.sample_rate = int(os.getenv("MINIMAX_TTS_SAMPLE_RATE", "32000"))
        self.bitrate = int(os.getenv("MINIMAX_TTS_BITRATE", "128000"))
        self.channel = int(os.getenv("MINIMAX_TTS_CHANNEL", "1"))
        self.speed = float(os.getenv("MINIMAX_TTS_SPEED", "1.0"))
        self.volume = float(os.getenv("MINIMAX_TTS_VOLUME", "1.0"))
        self.pitch = int(os.getenv("MINIMAX_TTS_PITCH", "0"))
        self.chunk_size = int(os.getenv("MINIMAX_TTS_CHUNK_SIZE", str(24 * 1024)))

    def is_configured(self) -> bool:
        return self.llm_client.is_configured()

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        payload = {
            "model": self.tts_model,
            "text": text,
            "stream": False,
            "language_boost": self.language_boost,
            "output_format": "hex",
            "voice_setting": {
                "voice_id": self.voice_id,
                "speed": self.speed,
                "vol": self.volume,
                "pitch": self.pitch,
            },
            "audio_setting": {
                "sample_rate": self.sample_rate,
                "bitrate": self.bitrate,
                "format": self.audio_format,
                "channel": self.channel,
            },
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                self.tts_url,
                headers=self.llm_client.build_headers(),
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        base_resp = data.get("base_resp") or {}
        if (base_resp.get("status_code") or 0) not in (0, "0"):
            raise RuntimeError(base_resp.get("status_msg") or "MiniMax TTS failed")

        audio_hex = ((data.get("data") or {}).get("audio")) or ""
        if not audio_hex:
            raise RuntimeError("MiniMax TTS returned empty audio")

        audio_bytes = bytes.fromhex(audio_hex)
        if self.chunk_size <= 0:
            yield audio_bytes
            return

        for start in range(0, len(audio_bytes), self.chunk_size):
            yield audio_bytes[start : start + self.chunk_size]


def build_tts_client(llm_client: Optional[MiniMaxClient] = None) -> BaseTTSClient:
    provider = os.getenv("TTS_PROVIDER", "minimax").strip().lower()
    if provider == "deepgram":
        return DeepgramTTSClient()
    return MiniMaxTTSClient(llm_client=llm_client)
