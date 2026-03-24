#!/usr/bin/env python3
"""
Simple MiniMax API smoke test for remote server debugging.

Usage:
  python scripts/test_minimax_api.py
  python scripts/test_minimax_api.py --message "你好，请只回答 OK"
  python scripts/test_minimax_api.py --stream

Reads environment variables:
  MINIMAX_API_KEY
  MINIMAX_BASE_URL
  MINIMAX_GENERATION_MODEL

Falls back to legacy names when present:
  LLM_API_KEY
  LLM_API_URL
  LLM_MODEL
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import httpx
from dotenv import load_dotenv


def mask_key(value: str) -> str:
    if not value:
        return "<missing>"
    if len(value) <= 10:
        return "*" * len(value)
    return f"{value[:6]}...{value[-4:]}"


def build_chat_url() -> str:
    base_url = os.getenv("MINIMAX_BASE_URL", os.getenv("LLM_API_URL", "https://api.minimax.io/v1")).rstrip("/")
    if base_url.endswith("/chat/completions"):
        return base_url
    return f"{base_url}/chat/completions"


def dump_response(response: httpx.Response) -> None:
    print(f"HTTP {response.status_code}")
    print("response headers:")
    for key, value in response.headers.items():
        if key.lower() in {"date", "server", "content-type", "x-request-id"}:
            print(f"  {key}: {value}")
    print("response body:")
    try:
        parsed = response.json()
        print(json.dumps(parsed, ensure_ascii=False, indent=2))
    except Exception:
        print(response.text)


def build_payload(model: str, message: str, stream: bool, max_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant. Reply briefly."},
            {"role": "user", "content": message},
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "stream": stream,
        "reasoning_split": True,
    }


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description="MiniMax API smoke test")
    parser.add_argument("--message", default="你好，请只回答 OK", help="User message to send")
    parser.add_argument("--model", default=os.getenv("MINIMAX_GENERATION_MODEL", os.getenv("LLM_MODEL", "MiniMax-M2.5")))
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--stream", action="store_true", help="Use streaming mode")
    args = parser.parse_args()

    api_key = os.getenv("MINIMAX_API_KEY", os.getenv("LLM_API_KEY", ""))
    chat_url = build_chat_url()

    print("MiniMax smoke test")
    print(f"chat_url: {chat_url}")
    print(f"model: {args.model}")
    print(f"stream: {args.stream}")
    print(f"timeout: {args.timeout}")
    print(f"api_key: {mask_key(api_key)}")

    if not api_key:
        print("\nERROR: MINIMAX_API_KEY is missing.")
        return 2

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "Pro Debater Voice Agent Smoke Test",
    }
    payload = build_payload(
        model=args.model,
        message=args.message,
        stream=args.stream,
        max_tokens=args.max_tokens,
    )

    print("\nrequest payload:")
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    try:
        with httpx.Client(timeout=args.timeout) as client:
            if args.stream:
                with client.stream("POST", chat_url, headers=headers, json=payload) as response:
                    dump_response(response)
                    if response.status_code != 200:
                        return 1
                    print("\nstream chunks:")
                    for line in response.iter_lines():
                        if not line:
                            continue
                        print(line)
            else:
                response = client.post(chat_url, headers=headers, json=payload)
                dump_response(response)
                if response.status_code != 200:
                    return 1
    except httpx.HTTPError as exc:
        print(f"\nHTTP client error: {exc}")
        return 1

    print("\nOK: MiniMax request succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
