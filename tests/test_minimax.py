import asyncio
import httpx
import json
import os

async def match_minimax():
    llm_key = os.getenv("MINIMAX_API_KEY", "")
    llm_url = os.getenv("MINIMAX_BASE_URL", "https://api.minimax.io/v1").rstrip("/") + "/chat/completions"
    if not llm_key:
        print("MINIMAX_API_KEY not configured")
        return
    headers = {
        "Authorization": f"Bearer {llm_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": os.getenv("MINIMAX_GENERATION_MODEL", "MiniMax-M2.5"),
        "messages": [
            {"role": "system", "content": "You are a debater."},
            {"role": "user", "content": "你好"}
        ],
        "stream": True,
        "temperature": 0.7,
        "max_tokens": 100,
    }
    async with httpx.AsyncClient() as client:
        response = await client.post(llm_url, headers=headers, json=payload)
        print(f"Status: {response.status_code}")
        if response.status_code != 200:
            print(response.text)
            return
        async for line in response.aiter_lines():
            print(line)

if __name__ == "__main__":
    asyncio.run(match_minimax())
