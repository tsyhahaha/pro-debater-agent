import asyncio
import httpx
import json

async def match_minimax():
    llm_key = "sk-api-YZBY7dx3gMYG-TSKMpR1fmPDpf0fXRx_C4oXVMGge8iGvnNPG8YgnMCFf21wU_b8FCaAx4mOruZZdTOPARuUU3vgUClP5OxlhO6Um17eM-q9agrpdnzcrws"
    llm_url = "https://api.minimax.chat/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {llm_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "abab6.5s-chat",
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
