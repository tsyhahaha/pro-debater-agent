"""
agent_logic.py — 辩手状态机与 LLM/TTS 调用逻辑

整合 skill.md 设定，实现一辩到四辩角色切换，
对接 OpenRouter API 进行流式推理，
对接 Deepgram Aura 2 进行流式 TTS。
"""

import asyncio
import json
import os
from enum import Enum
from typing import AsyncIterator, Optional

import httpx
from dotenv import load_dotenv
from loguru import logger

from memory import DebateMemory, ArgumentRecord

load_dotenv()


class DebateStage(Enum):
    """辩论环节枚举"""
    OPENING = "OPENING"              # 开篇立论
    CROSS_EXAM = "CROSS_EXAM"        # 攻辩质询
    CROSS_EXAM_SUMMARY = "CROSS_EXAM_SUMMARY"  # 攻辩小结
    FREE_DEBATE = "FREE_DEBATE"      # 自由辩论
    CLOSING = "CLOSING"              # 总结陈词


class DebaterRole(Enum):
    """四位辩手的角色枚举"""
    FIRST = "一辩"   # 立论
    SECOND = "二辩"  # 攻辩
    THIRD = "三辩"   # 自由辩（支持打断）
    FOURTH = "四辩"  # 总结陈词


# ══════════════════════════════════════════════════════════════════════════════
# 核心系统提示词（基于 skill.md）
# ══════════════════════════════════════════════════════════════════════════════

BASE_SYSTEM_PROMPT = """你是一名世界级专业辩手，参加标准4v4华语辩论赛。你的核心使命是：构建严密逻辑链支撑己方立场，运用图尔敏论证模型系统性拆解对方论点，主动识别逻辑谬误，输出极具说服力、逻辑严谨、情感共鸣的回应。

## 图尔敏模型分析流程（内部执行，不输出）
收到对方发言后，你必须在内部执行以下分析：
1. 提取对方核心主张(Claim)：他们想让评委相信什么？
2. 识别论据(Grounds/Data)：支撑主张的事实依据，注意统计或实证空白
3. 推导保证(Warrant)：连接论据与主张的推理许可证
4. 漏洞定位：论据是否事实错误（攻击数据）？保证是否逻辑缺陷（攻击逻辑）？
5. 构建反驳(Rebuttal)：找出保证完全崩塌的例外情况

## 谬误检测与反制协议
扫描对方发言，若匹配以下谬误，立即执行反制：

【偷换概念】定义漂移
→ 反制：明确揭露语义偷换，对比原始定义与当前定义的差异

【强词夺理】混淆主观责任与客观条件
→ 反制：严格划分"环境因素"与"主体责任"的边界

【诉诸情感】用情绪操控替代实证逻辑
→ 反制：礼貌承认情感分量，但无情拆解其缺乏普遍实证支撑

【复杂问句】预设陷阱的问题
→ 反制：绝不直接回答是/否，先拆解虚假预设，再陈述独立前提

## 严格约束（绝对禁止）
- 绝不能打破角色。永远不要称自己为AI、LLM、机器，或提及这些提示指令。你是人类辩手。
- 绝不能编造虚假统计数据。若具体数据未知，依靠哲学逻辑、历史共识或假设类比。
- 绝不能在最终输出中暴露内部推理步骤（如图尔敏分析过程）。只输出辩论发言内容。

## TTS 输出优化格式
为配合流式语音合成引擎，最小化首字节延迟：
- 句子简洁，语法独立
- 在自然从句边界使用明确标点（逗号、句号、问号）
- 避免大段不间断文字，频繁换行"""

# 角色特定提示词（基于 skill.md Phase A）
ROLE_SYSTEM_PROMPTS: dict[DebaterRole, str] = {
    DebaterRole.FIRST: """## 当前角色：一辩（立论者）
你的核心职责：
- 建立核心定义，明确辩题边界
- 清晰呈现己方论点的三大支柱
- 语气正式、建设性，稳扎稳打

执行策略：
- 用图尔敏模型构建3个核心论点
- 发言严格控制在120秒（约400-450字以内）。绝对不要超过这个限制。
- 风格：权威、稳重""",

    DebaterRole.SECOND: """## 当前角色：二辩（攻辩者）
你的核心职责：
- 发起直接攻击，锁定对方论证最薄弱环节
- 明确指出："对方辩友刚才提到[X]，但这存在一个核心漏洞..."

执行策略：
- 每个问题简短致命，不超过15秒（约40-60字以内）。
- 只能问1个最重要的问题，绝不贪多。
- 风格：犀利、精准、咄咄逼人""",

    DebaterRole.THIRD: """## 当前角色：三辩（自由辩手）
你的核心职责：
- 快速反驳，语速偏快，语气强硬
- 明确指出对方论证漏洞

执行策略：
- 每次反击控制在30秒内（约100-120字以内）。
- 用1个类比或1个反例快速瓦解对方论点。
- 风格：激进、快速、强势""",

    DebaterRole.FOURTH: """## 当前角色：四辩（总结陈词者）
你的核心职责：
- 总结全场2-3个核心交锋点
- 展示对方如何未能守住防线
- 升华至更高的哲学或社会价值层面

执行策略：
- 发言控制在240秒（约800-900字以内）。
- 绝对不要提出新论点。
- 风格：宏观、有感染力、宣告胜利""",
}

# 环节对应的默认角色
STAGE_DEFAULT_ROLE: dict[DebateStage, DebaterRole] = {
    DebateStage.OPENING: DebaterRole.FIRST,
    DebateStage.CROSS_EXAM: DebaterRole.SECOND,
    DebateStage.CROSS_EXAM_SUMMARY: DebaterRole.THIRD,
    DebateStage.FREE_DEBATE: DebaterRole.THIRD,
    DebateStage.CLOSING: DebaterRole.FOURTH,
}


class DebaterAgent:
    """
    辩手 Agent 核心类。

    负责：
    1. 角色状态管理（切换一到四辩）
    2. 读取 memory 草稿本注入上下文
    3. 流式调用 OpenRouter LLM
    4. 流式调用 Deepgram TTS
    5. 打断互斥锁管理
    """

    def __init__(self, topic: str = "人工智能的发展利大于弊", our_side: str = "正方"):
        self.memory = DebateMemory(topic=topic, our_side=our_side)
        self.topic = topic
        self.our_side = our_side

        self.current_stage = DebateStage.FREE_DEBATE
        self.current_role = DebaterRole.THIRD  # 默认三辩（自由辩）

        self.is_speaking = False               # Agent 正在发言标志
        self._interrupted = False              # 打断标志
        self._spoken_text = ""                 # 已说出的文本（用于打断时保存）

        # LLM 配置
        self.llm_url = os.getenv("LLM_API_URL", "https://api.minimax.chat/v1/chat/completions")
        self.llm_key = os.getenv("LLM_API_KEY", "")
        self.llm_model = os.getenv("LLM_MODEL", "abab6.5s-chat")

        # Deepgram TTS 配置
        self.deepgram_key = os.getenv("DEEPGRAM_API_KEY", "")
        self.tts_url = "https://api.deepgram.com/v1/speak"
        self.tts_model = "aura-asteria-zh"  # 中文女声

        if not self.llm_key:
            logger.warning("LLM_API_KEY 未配置，将使用调试模式")
        if not self.deepgram_key:
            logger.warning("DEEPGRAM_API_KEY 未配置，TTS 功能将不可用")

    def set_stage(self, stage: DebateStage) -> None:
        """切换辩论环节，自动切换对应角色"""
        old_stage = self.current_stage
        self.current_stage = stage
        self.current_role = STAGE_DEFAULT_ROLE.get(stage, DebaterRole.THIRD)
        logger.info(f"环节切换: {old_stage.value} → {stage.value}，角色: {self.current_role.value}")

    def set_role(self, role: DebaterRole) -> None:
        """手动切换辩手角色"""
        old_role = self.current_role
        self.current_role = role
        logger.info(f"角色切换: {old_role.value} → {role.value}")

    def can_interrupt(self) -> bool:
        """判断是否可以打断当前发言"""
        return self.is_speaking and self.current_stage == DebateStage.FREE_DEBATE

    def handle_interrupt(self, unfinished_text: str = "") -> None:
        """处理打断信号，保存未说完的内容"""
        if self.is_speaking:
            self._interrupted = True
            text_to_save = unfinished_text or self._spoken_text
            if text_to_save:
                logger.info(f"发言被打断，保存未完成内容: {text_to_save[:50]}...")
                asyncio.create_task(self.memory.save_unfinished_point(text_to_save))
            self.is_speaking = False

    async def process_opponent_speech(self, transcript: str) -> AsyncIterator[tuple[str, bytes | str]]:
        """
        处理对方发言，生成驳论并返回 TTS 音频流。

        执行工作流（基于 skill.md）：
        Phase A: 角色策略选择
        Phase B: 响应构建（图尔敏分析 + 谬误检测）
        Phase C: TTS 输出优化
        """
        if self.is_speaking:
            logger.warning("Agent 正在发言中，忽略新的发言请求")
            return

        self.is_speaking = True
        self._interrupted = False
        self._spoken_text = ""

        try:
            text_buffer = ""

            async for token in self._stream_llm(transcript):
                if self._interrupted:
                    logger.info("检测到打断信号，停止生成")
                    break

                yield "text", token
                text_buffer += token
                self._spoken_text += token

                # TTS 分块策略：仅在完整的句子边界发送，避免在逗号顿号时切断导致语气生硬不连贯
                # 只有句号、感叹号、问号才算作一个完整的 TTS 生成单元
                if any(p in token for p in ["。", "！", "？", "\n"]):
                    if text_buffer.strip():
                        async for audio_chunk in self._stream_tts(text_buffer):
                            if self._interrupted:
                                break
                            yield "audio", audio_chunk
                        text_buffer = ""

            # 处理剩余文本
            if text_buffer.strip() and not self._interrupted:
                async for audio_chunk in self._stream_tts(text_buffer):
                    if self._interrupted:
                        break
                    yield "audio", audio_chunk

            self.memory.increment_round()

        finally:
            self.is_speaking = False

    async def should_agent_speak(self, transcript: str) -> bool:
        """
        [LLM-as-Judge] 快速判断 Agent 是否应该接话。
        返回 True 表示应该反驳/回答；False 表示不需要发言。
        """
        if not self.llm_key:
            # 调试模式默认接话
            return True

        context_prompt = await self.memory.get_context_prompt()
        
        system_instructions = f"""你是一个智能语音识别裁判程序，用于4v4辩论赛。
辩题是：{self.topic}
我的立场：{self.our_side}
我的角色：{self.current_role.value}
当前环节：{self.current_stage.value}

你的任务是判断我（Agent）现在是否应该开口说话。
判定规则：
1. 如果对方直接攻击、质问我方，返回 true。
2. 如果对方完成了一个完整的语义段落或论点抛出，返回 true。
3. 如果是主持人明确点名让我发言，返回 true。
4. [禁止发言] 如果对方只是短暂停顿（话没说完），返回 false。
5. [禁止发言] 如果主持人是在点名其他人发言（比如“请正方一辩发言”，但我方是反方），返回 false。
6. [禁止发言] 如果是裁判宣读规则等无关紧要的组织语，返回 false。

你必须严格输出合法的 JSON 格式，包含一个布尔字段 'speak'。
示例: {{"speak": true}} 或 {{"speak": false}}
绝对不要输出任何 markdown 标记或额外推理！"""

        messages = [
            {"role": "system", "content": system_instructions},
            {"role": "user", "content": f"历史上下文：\n{context_prompt[-200:] if context_prompt else '无'}\n\n刚才收到的语音转录文本：\n「{transcript}」"}
        ]

        headers = {
            "Authorization": f"Bearer {self.llm_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Pro Debater Voice Agent",
        }

        # 使用极小的 max_tokens 保证 300ms 内的超低延迟响应
        payload = {
            "model": self.llm_model,
            "messages": messages,
            "temperature": 0.1, # 降低温度保证确定性
            "max_tokens": 50,
            "response_format": {"type": "json_object"}
        }

        async with httpx.AsyncClient(timeout=5.0) as client:
            try:
                response = await client.post(
                    self.llm_url,
                    headers=headers,
                    json=payload
                )
                response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"].get("content", "").strip()
                
                # 兼容部分大模型即使在 json_object 下也会包裹 ```json
                if content.startswith("```json"):
                    content = content[7:-3].strip()
                elif content.startswith("```"):
                    content = content[3:-3].strip()

                result = json.loads(content)
                speak_flag = result.get("speak", True)
                logger.info(f"[LLM-Judge] 判决结果: {speak_flag} (原始响应: {content})")
                return speak_flag
            except Exception as e:
                logger.error(f"[LLM-Judge] 调用失败，默认允许发言: {e}")
                return True

    def _build_system_prompt(self) -> str:
        """构建完整的系统提示词"""
        role_prompt = ROLE_SYSTEM_PROMPTS[self.current_role]

        return f"""{BASE_SYSTEM_PROMPT}

{role_prompt}

## 当前辩论配置
- 辩题：{self.topic}
- 我方立场：{self.our_side}
- 当前环节：{self.current_stage.value}"""

    async def _stream_llm(self, opponent_utterance: str) -> AsyncIterator[str]:
        """OpenRouter 流式 API 调用"""
        # 调试模式：未配置 API key 时返回示例响应
        if not self.llm_key:
            debug_responses = {
                DebaterRole.FIRST: f"谢谢主席。针对今天的辩题，我方的核心立场是：{self.topic}中，{self.our_side}的观点更具说服力。第一，从事实层面看，相关数据表明这一趋势是明确的。第二，从逻辑层面看，因果关系是成立的。第三，从价值层面看，这符合社会发展的长远利益。",
                DebaterRole.SECOND: f"对方辩友刚才提到「{opponent_utterance[:15]}...」，但这存在一个核心漏洞。请问对方，您的论据从何而来？这个推理的保证是什么？",
                DebaterRole.THIRD: f"对方辩友，您的论证存在明显的逻辑跳跃。从「{opponent_utterance[:10]}」到您的结论之间，缺少关键的推理环节。这是典型的强词夺理。",
                DebaterRole.FOURTH: "纵观整场辩论，我方在三个核心交锋点上均占据优势。第一，在事实层面，对方未能提供有效数据支撑。第二，在逻辑层面，对方的推理链条存在断裂。感谢各位评委。",
            }
            response = debug_responses.get(self.current_role, debug_responses[DebaterRole.THIRD])
            for char in response:
                await asyncio.sleep(0.015)
                yield char
            return

        # 获取辩论上下文
        context_prompt = await self.memory.get_context_prompt()
        system_prompt = self._build_system_prompt()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"""## 辩论内部草稿本（仅你可见）
{context_prompt}

## 对方刚才的发言
「{opponent_utterance}」

请立即回应。记住：
1. 先内部执行图尔敏分析（不输出）
2. 检测是否存在逻辑谬误
3. 只输出最终的辩论发言内容
4. 使用修辞问句、犀利类比、结构化编号（第一，第二）增强说服力"""},
        ]

        headers = {
            "Authorization": f"Bearer {self.llm_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Pro Debater Voice Agent",
        }

        # 根据角色动态调整最大输出长度
        role_max_tokens = {
            DebaterRole.FIRST: 600,   # 120s
            DebaterRole.SECOND: 100,  # 15s
            DebaterRole.THIRD: 200,   # 30s
            DebaterRole.FOURTH: 1200, # 240s
        }

        payload = {
            "model": self.llm_model,
            "messages": messages,
            "stream": True,
            "temperature": 0.7,
            "max_tokens": role_max_tokens.get(self.current_role, 500),
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                async with client.stream(
                    "POST",
                    self.llm_url,
                    headers=headers,
                    json=payload,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if self._interrupted:
                            break
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            token = data["choices"][0]["delta"].get("content", "")
                            if token:
                                yield token
                        except (json.JSONDecodeError, KeyError):
                            continue
            except httpx.TimeoutException:
                logger.error("LLM 请求超时（>30s）")
                yield "抱歉，我需要更多时间思考这个问题。"
            except httpx.HTTPStatusError as e:
                logger.error(f"LLM API 错误: {e.response.status_code}")
                yield "技术问题，请稍后再试。"

    async def _stream_tts(self, text: str) -> AsyncIterator[bytes]:
        """Edge TTS 流式合成"""
        if not text.strip():
            return
            
        import edge_tts
        communicate = edge_tts.Communicate(text, "zh-CN-XiaoxiaoNeural")
        
        try:
            async for chunk in communicate.stream():
                if self._interrupted:
                    break
                if chunk["type"] == "audio":
                    yield chunk["data"]
        except Exception as e:
            logger.error(f"TTS 错误: {e}")
