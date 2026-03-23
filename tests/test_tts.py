import sys
import os
import asyncio
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from debater_agent.agent_logic import DebaterAgent

async def main():
    agent = DebaterAgent()
    print("Testing TTS stream...")
    count = 0
    try:
        async for chunk in agent._stream_tts("这是一个测试句子。"):
            count += len(chunk)
    except Exception as e:
        if hasattr(e, 'response'):
            print(f"\nError text: {e.response.text}")
        else:
            print(f"\nError: {e}")
    print(f"\nTotal audio bytes: {count}")

if __name__ == "__main__":
    asyncio.run(main())
