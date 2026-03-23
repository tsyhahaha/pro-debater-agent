"""
minimax_client.py — MiniMax Chat Completions client helpers.

Centralizes model routing, usage tracking, streaming parsing, and
cache-friendly request construction for the debate agent.
"""

from __future__ import annotations

import json
import re
import math
import os
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Optional

import httpx


def estimate_tokens(text: str) -> int:
    """
    Rough token estimate for mixed Chinese / English text.

    MiniMax pricing docs note that ~1600 Chinese characters are about
    1000 tokens. We use a slightly conservative heuristic so compaction
    triggers before the hard limit.
    """
    if not text:
        return 0

    cjk_chars = 0
    latin_chars = 0
    other_chars = 0

    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            cjk_chars += 1
        elif ch.isascii():
            latin_chars += 1
        else:
            other_chars += 1

    estimate = (cjk_chars * 0.72) + (latin_chars * 0.28) + (other_chars * 0.45)
    return max(1, math.ceil(estimate))


def estimate_message_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        total += 6
        content = message.get("content", "")
        if isinstance(content, str):
            total += estimate_tokens(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    total += estimate_tokens(str(block.get("text", "")))
                else:
                    total += estimate_tokens(str(block))
        else:
            total += estimate_tokens(str(content))
    return total


@dataclass(slots=True)
class MiniMaxUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class MiniMaxClient:
    """Lightweight async client for MiniMax OpenAI-compatible chat API."""

    def __init__(self) -> None:
        self.api_key = os.getenv("MINIMAX_API_KEY", os.getenv("LLM_API_KEY", ""))
        self.base_url = os.getenv("MINIMAX_BASE_URL", os.getenv("LLM_API_URL", "https://api.minimax.io/v1"))
        self.base_url = self.base_url.rstrip("/")
        if self.base_url.endswith("/chat/completions"):
            self.chat_url = self.base_url
            self.base_url = self.base_url[: -len("/chat/completions")]
        else:
            self.chat_url = f"{self.base_url}/chat/completions"

        self.generation_model = os.getenv("MINIMAX_GENERATION_MODEL", os.getenv("LLM_MODEL", "MiniMax-M2.5"))
        self.judge_model = os.getenv("MINIMAX_JUDGE_MODEL", "MiniMax-M2.5-highspeed")
        self.summary_model = os.getenv("MINIMAX_SUMMARY_MODEL", "MiniMax-M2.5-highspeed")
        self.default_timeout = float(os.getenv("MINIMAX_TIMEOUT_SECONDS", "30"))

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def build_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Pro Debater Voice Agent",
        }

    @staticmethod
    def parse_usage(data: dict[str, Any]) -> MiniMaxUsage:
        usage = data.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}

        return MiniMaxUsage(
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            total_tokens=int(usage.get("total_tokens", 0) or 0),
            cached_tokens=int(prompt_details.get("cached_tokens", 0) or 0),
            reasoning_tokens=int(completion_details.get("reasoning_tokens", 0) or 0),
            cache_creation_input_tokens=int(usage.get("cache_creation_input_tokens", 0) or 0),
            cache_read_input_tokens=int(usage.get("cache_read_input_tokens", 0) or 0),
        )

    async def create_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        timeout: Optional[float] = None,
        response_format: Optional[dict[str, Any]] = None,
        stream: bool = False,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if response_format:
            payload["response_format"] = response_format
        if extra_body:
            payload.update(extra_body)

        async with httpx.AsyncClient(timeout=timeout or self.default_timeout) as client:
            response = await client.post(
                self.chat_url,
                headers=self.build_headers(),
                json=payload,
            )
            response.raise_for_status()
            return response.json()

    async def complete_json(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        timeout: Optional[float] = None,
    ) -> tuple[dict[str, Any], MiniMaxUsage, str]:
        data = await self.create_chat_completion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            response_format={"type": "json_object"},
            stream=False,
            extra_body={"reasoning_split": True},
        )
        choice = data["choices"][0]
        raw_content = choice["message"].get("content", "").strip()
        content = self._clean_model_content(raw_content)
        try:
            parsed = self._parse_json_content(content)
        except json.JSONDecodeError as exc:
            finish_reason = choice.get("finish_reason", "")
            reasoning_details = choice["message"].get("reasoning_details") or []
            if finish_reason == "length" and not content and reasoning_details:
                raise json.JSONDecodeError(
                    "Model exhausted tokens in reasoning before emitting final JSON",
                    raw_content,
                    0,
                ) from exc
            raise
        return parsed, self.parse_usage(data), raw_content

    async def stream_text(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        timeout: Optional[float] = None,
        on_usage: Optional[Callable[[MiniMaxUsage], None]] = None,
    ) -> AsyncIterator[str]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "reasoning_split": True,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        think_filter = _ThinkTagFilter()

        async with httpx.AsyncClient(timeout=timeout or self.default_timeout) as client:
            async with client.stream(
                "POST",
                self.chat_url,
                headers=self.build_headers(),
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage = data.get("usage")
                    if usage and on_usage:
                        on_usage(self.parse_usage(data))

                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    token = choices[0].get("delta", {}).get("content", "")
                    if token:
                        filtered = think_filter.feed(token)
                        if filtered:
                            yield filtered

        trailing = think_filter.flush()
        if trailing:
            yield trailing

    @staticmethod
    def _clean_model_content(content: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
        if cleaned.startswith("```json") and cleaned.endswith("```"):
            return cleaned[7:-3].strip()
        if cleaned.startswith("```") and cleaned.endswith("```"):
            return cleaned[3:-3].strip()
        return cleaned

    @classmethod
    def _parse_json_content(cls, content: str) -> dict[str, Any]:
        decoder = json.JSONDecoder()
        cleaned = cls._clean_model_content(content)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        for idx, char in enumerate(cleaned):
            if char not in "{[":
                continue
            try:
                parsed, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

        raise json.JSONDecodeError("No JSON object found in model content", cleaned, 0)


class _ThinkTagFilter:
    """Strip MiniMax reasoning blocks like <think>...</think> from streamed text."""

    def __init__(self) -> None:
        self.in_think = False
        self.buffer = ""

    def feed(self, token: str) -> str:
        self.buffer += token
        output: list[str] = []

        while self.buffer:
            if self.in_think:
                end_idx = self.buffer.find("</think>")
                if end_idx == -1:
                    if self.buffer.endswith("</thin") or self.buffer.endswith("</thi") or self.buffer.endswith("</th") or self.buffer.endswith("</t") or self.buffer.endswith("</"):
                        return "".join(output)
                    self.buffer = ""
                    return "".join(output)
                self.buffer = self.buffer[end_idx + len("</think>") :]
                self.in_think = False
                continue

            start_idx = self.buffer.find("<think>")
            if start_idx == -1:
                partial_idx = self.buffer.find("<")
                if partial_idx == -1:
                    output.append(self.buffer)
                    self.buffer = ""
                else:
                    output.append(self.buffer[:partial_idx])
                    self.buffer = self.buffer[partial_idx:]
                    if self.buffer in {"<", "<t", "<th", "<thi", "<thin"}:
                        return "".join(output)
                    output.append(self.buffer)
                    self.buffer = ""
                return "".join(output)

            output.append(self.buffer[:start_idx])
            self.buffer = self.buffer[start_idx + len("<think>") :]
            self.in_think = True

        return "".join(output)

    def flush(self) -> str:
        if self.in_think:
            self.buffer = ""
            return ""
        if self.buffer.startswith("<"):
            self.buffer = ""
            return ""
        trailing = self.buffer
        self.buffer = ""
        return trailing
