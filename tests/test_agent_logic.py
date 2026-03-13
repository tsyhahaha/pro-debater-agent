import asyncio
import os
from agent_logic import DebaterAgent

async def main():
    agent = DebaterAgent()
    print("Testing LLM stream...")
    count = 0
    try:
        async for token in agent._stream_llm("你好"):
            print(token, end="", flush=True)
            count += 1
    except Exception as e:
        print(f"\nError: {e}")
    print(f"\nTotal tokens: {count}")

if __name__ == "__main__":
    asyncio.run(main())
