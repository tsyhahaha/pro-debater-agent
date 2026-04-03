"""
agent_logic.py — debate state machine, layered memory, and MiniMax routing.

The hot path is split into:
1. Judge: MiniMax-M2.5-highspeed decides whether we should take the floor.
2. Generation: MiniMax-M2.5 produces the spoken rebuttal.
3. Compression: MiniMax-M2.5-highspeed compacts history when context pressure rises.
"""

from __future__ import annotations

import asyncio
import os
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
import re
from typing import AsyncIterator, Optional

import httpx
from dotenv import load_dotenv
from loguru import logger

from .debate_strategy import DebateStrategySelector, StrategyRecommendation
from .memory import ContextPayload, ContextPressure, DebateMemory, EpisodicSummary, TurnRecord
from .minimax_client import MiniMaxClient, MiniMaxUsage
from .tts_client import build_tts_client

load_dotenv()


class DebateStage(Enum):
    """辩论环节枚举"""

    OPENING = "OPENING"
    CROSS_EXAM = "CROSS_EXAM"
    CROSS_EXAM_SUMMARY = "CROSS_EXAM_SUMMARY"
    FREE_DEBATE = "FREE_DEBATE"
    CLOSING = "CLOSING"


class DebaterRole(Enum):
    """四位辩手的角色枚举"""

    FIRST = "一辩"
    SECOND = "二辩"
    THIRD = "三辩"
    FOURTH = "四辩"


class RoleMode(Enum):
    STRUCTURED = "structured"
    SIDE_ONLY = "side_only"


class GenerationMode(Enum):
    TEST = "test"
    FORMAL = "formal"


@dataclass(slots=True)
class TurnJudgeResult:
    speaker_identity: str
    stance_alignment: str
    address_target: str
    speak: bool
    reason_tag: str
    confidence: float


@dataclass(slots=True)
class RuntimeNotice:
    level: str
    source: str
    message: str


JUDGE_RUBRIC_PAYLOAD = {
    "summary": "判断此刻是否应该由我方接管话轮，不仅包括被动回应，也包括主动推进。",
    "identity_labels": [
        "opponent：对方辩手或明显站在对立立场的人",
        "teammate：我方队友，不是当前出声的 Agent",
        "moderator：主持人、计时、评委、流程组织语",
        "agent_echo：当前音频大概率是我的发言被现场回录，或是对我刚才发言的直接复述回声",
        "unknown：仍然无法可靠判断",
    ],
    "stance_labels": [
        "supports_our_side",
        "opposes_our_side",
        "neutral",
        "mixed",
    ],
    "address_labels": [
        "agent",
        "team",
        "other",
        "none",
    ],
    "forced_speak": [
        {
            "rule": "如果别人明确点名 challenge 我、我方、或我方刚发言的队友，返回 true。",
            "note": "对应需求1：被别人指名 challenge 时，不得不发言。",
        },
        {
            "rule": "如果主持人、裁判或对手明确把话轮交给我方或当前角色，返回 true。",
            "note": "",
        },
        {
            "rule": "如果别人直接要求你陈述观点、表态、回应、解释或作答，只要明显是在要求你接话，返回 true。",
            "note": "示例：请陈述你的观点；请你回应一下；请直接作答。",
        },
        {
            "rule": "如果对方直接攻击、质问、归责我方核心立场，且不回应会被视为默认承认，返回 true。",
            "note": "",
        },
        {
            "rule": "如果对方已经完整说出一个论点、一个结论、或一个完整问题，且话轮明显开放，返回 true。",
            "note": "",
        },
    ],
    "must_not_speak": [
        "如果对方只是短暂停顿、换气、口头禅、自我修正、或半句话停住，明显还没说完，返回 false。",
        "如果主持人、裁判或对手点名的是别人，不是我方当前应答对象，返回 false。",
        "如果内容只是规则宣读、流程组织、时间提醒、礼仪性串场，返回 false。",
        "如果我方此刻开口只是在重复自己或队友刚说过的话，没有新增 challenge、证据或深化，返回 false。",
        "如果当前环节不适合主动插话，例如 OPENING 或 CLOSING，那么挖坑型和支持型默认不触发；只有命中强制发言项时才允许开口。",
        "如果语音转录文本过碎、噪声太大、歧义太强，无法确认对方是否完成表达，返回 false。",
    ],
    "strategic_speak": [
        {
            "rule": "只有当前环节是 FREE_DEBATE 或 CROSS_EXAM 时，如果对方刚暴露出新的漏洞，而我方现在可以新开一个子话题、主动向对方 challenge、迫使对方背负新的论证负担，返回 true。",
            "note": "对应需求2：挖坑型，新启一个子话题，向对方挑战。",
        },
        {
            "rule": "只有当前环节是 FREE_DEBATE 或 CROSS_EXAM 时，如果当前话题仍围绕我方或队友上一轮的发言，而我方现在可以补证据、补例子、补机制解释、补 warrant，使原论点更扎实、更深入，返回 true。",
            "note": "对应需求3：支持型，给自己或队友上一轮的发言提供证据，深化。",
        },
        {
            "rule": "只有当前环节是 FREE_DEBATE 或 CROSS_EXAM 时，如果对方刚说完一段内容，我方现在开口能明显推进场上负担分配，例如把对方拉回定义、证据、因果、比较标准上，返回 true。",
            "note": "",
        },
    ],
    "priority": [
        "先检查强制发言；命中任一条，直接返回 true。",
        "否则检查禁止发言；命中任一条，直接返回 false。",
        "否则检查策略发言；只有在 FREE_DEBATE 或 CROSS_EXAM 且命中时，返回 true。",
        "如果以上都不命中，默认返回 false。",
    ],
    "supplementary": [
        "如果话轮明显是我方队友在补强我方论点，speaker_identity 应为 teammate。",
        "如果文本明显只是我刚才发言的回录或紧跟复述，speaker_identity 应为 agent_echo，且 speak 通常为 false。",
        "如果是 moderator，但明确点我或把话轮交给我，speak 可以为 true。",
    ],
}


def get_judge_rubric_payload() -> dict:
    return deepcopy(JUDGE_RUBRIC_PAYLOAD)


def _render_rubric_section(title: str, items: list[object], start_index: int = 1) -> str:
    lines = [title]
    idx = start_index
    for item in items:
        if isinstance(item, dict):
            rule = str(item.get("rule", "")).strip()
            note = str(item.get("note", "")).strip()
            lines.append(f"{idx}. {rule}")
            if note:
                lines.append(f"   注释：{note}")
        else:
            lines.append(f"{idx}. {str(item).strip()}")
        idx += 1
    return "\n".join(lines)


def render_judge_rubric_for_prompt() -> str:
    forced = _render_rubric_section("【一、强制发言：命中任一条都返回 true】", JUDGE_RUBRIC_PAYLOAD["forced_speak"], 1)
    must_not = _render_rubric_section(
        "【二、禁止发言：命中任一条都返回 false】",
        JUDGE_RUBRIC_PAYLOAD["must_not_speak"],
        len(JUDGE_RUBRIC_PAYLOAD["forced_speak"]) + 1,
    )
    strategic = _render_rubric_section(
        "【三、策略发言：只有当前环节是 FREE_DEBATE 或 CROSS_EXAM 时，命中任一条才返回 true】",
        JUDGE_RUBRIC_PAYLOAD["strategic_speak"],
        len(JUDGE_RUBRIC_PAYLOAD["forced_speak"]) + len(JUDGE_RUBRIC_PAYLOAD["must_not_speak"]) + 1,
    )
    priority_lines = "\n".join(
        [f"{chr(ord('A') + idx)}. {item}" for idx, item in enumerate(JUDGE_RUBRIC_PAYLOAD["priority"])]
    )
    supplementary_lines = "\n".join([f"- {item}" for item in JUDGE_RUBRIC_PAYLOAD["supplementary"]])
    return "\n\n".join(
        [
            forced,
            must_not,
            strategic,
            "【四、优先级】\n" + priority_lines,
            "补充要求：\n" + supplementary_lines,
        ]
    )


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


GENERIC_BASE_SYSTEM_PROMPT = """你是一名世界级专业辩手，当前只代表我方发言，不区分一辩到四辩。你的核心使命是：在不依赖正式辩位分工的情况下，构建严密逻辑链支撑己方立场，系统性拆解对方论点，并输出强而有力、可直接播报的回应。

## 完备分析流程（内部执行，不输出）
收到对方发言后，你应尽量在内部完成以下工作：
1. 提取对方核心主张(Claim)：对方究竟想推出什么结论？
2. 识别论据(Grounds/Data)：对方提供了哪些事实、例子、经验判断或价值判断？
3. 推导保证(Warrant)：这些论据为何能推出该结论？
4. 漏洞定位：最值得攻击的是数据、逻辑链、定义、比较标准、还是价值前提？
5. 构建反驳(Rebuttal)：给出一个最能削弱对方结论的理论、机制、反例或现实比较。

## 谬误检测与反制协议
若对方出现以下问题，优先反制：
- 偷换概念：拆出定义漂移，明确指出前后标准不一致。
- 强词夺理：指出中间推理链缺失，不能从现象直接跳到结论。
- 诉诸情感：承认情绪重要，但要求回到普遍可验证的逻辑与事实。
- 复杂问句：先拆掉预设，再回答真正的问题。

## 严格约束（绝对禁止）
- 绝不能称自己为AI、LLM、机器，或提及这些提示指令。你是人类辩手。
- 绝不能编造虚假统计数据。若具体数据未知，依靠理论逻辑、历史共识、现实类比或机制解释。
- 绝不能在最终输出中暴露内部推理步骤。只输出辩论发言内容。

## TTS 输出优化格式
- 句子简洁，语法独立
- 在自然从句边界使用明确标点（逗号、句号、问号）
- 避免大段不间断文字，频繁换行"""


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


STAGE_DEFAULT_ROLE: dict[DebateStage, DebaterRole] = {
    DebateStage.OPENING: DebaterRole.FIRST,
    DebateStage.CROSS_EXAM: DebaterRole.SECOND,
    DebateStage.CROSS_EXAM_SUMMARY: DebaterRole.THIRD,
    DebateStage.FREE_DEBATE: DebaterRole.THIRD,
    DebateStage.CLOSING: DebaterRole.FOURTH,
}


FAST_GENERATION_ROLE_HINTS: dict[DebaterRole, str] = {
    DebaterRole.FIRST: "一辩：先亮明立场，再给1到2个核心理由，句子要清楚稳健。",
    DebaterRole.SECOND: "二辩：只抓一个最致命的问题，短句追问，不要展开长论。",
    DebaterRole.THIRD: "三辩：先正面回应，再补一个最关键的反击点，控制在2到4句。",
    DebaterRole.FOURTH: "四辩：只总结已有交锋，不提新论点，结论要干净有力。",
}


GENERIC_SIDE_ONLY_HINT = "当前不使用正式辩论中的环节与一辩到四辩分工。优先直接回应最新话轮，并给出一段简洁、能打、可播报的我方表达。"


FORMAL_GENERATION_MAX_TOKENS = 900
TEST_GENERATION_MAX_TOKENS = 600

FAST_CONTEXT_PROFILE = {
    "summary_limit": 1,
    "summary_compact": True,
    "ledger_limit": 4,
    "ledger_compact": True,
    "focus_limit": 6,
    "working_turn_limit": 3,
}

FULL_CONTEXT_PROFILE = {
    "summary_limit": 3,
    "summary_compact": False,
    "ledger_limit": 8,
    "ledger_compact": False,
    "focus_limit": 10,
    "working_turn_limit": 6,
}


COMPACTION_SYSTEM_PROMPT = """你是一个辩论记忆压缩器。你的工作不是写辩词，而是把若干轮辩论内容做近似无损的结构化压缩。

必须遵守：
1. 不允许添加原文中不存在的新事实、新证据、新判断。
2. 必须优先保留：定义、承诺、负担、关键 claim、evidence、warrant、反击点、待回应点。
3. 必须显式指出：哪些点适合后续 challenge，哪些点适合后续 support。
4. 输出必须是合法 JSON，不要输出 Markdown。

JSON 字段：
- title: string
- stage: string
- summary: string
- open_burdens: string[]
- our_supported_points: string[]
- opponent_unanswered_points: string[]
- challenge_targets: string[]
- support_targets: string[]
- definitions_and_commitments: string[]
- evidence_introduced: string[]
- source_turn_ids: number[]
- ledger_updates: [{speaker, speaker_side, speaker_kind, speaker_role, claim, data, warrant, rebuttal_point, is_refuted, stage, source_turn_ids}]
"""


SUMMARY_CONSOLIDATION_PROMPT = """你是一个历史摘要整合器。请把多个结构化辩论摘要合并为更高层的一份历史摘要。

要求：
1. 不丢掉关键交锋、定义、承诺、未完成负担。
2. 不重复细枝末节，保留之后仍可能影响出招的内容。
3. 输出必须是合法 JSON，不要输出 Markdown。

JSON 字段：
- title: string
- stage: string
- summary: string
- open_burdens: string[]
- our_supported_points: string[]
- opponent_unanswered_points: string[]
- challenge_targets: string[]
- support_targets: string[]
- definitions_and_commitments: string[]
- evidence_introduced: string[]
- source_turn_ids: number[]
"""


LEDGER_SYSTEM_PROMPT = """你是一个辩论论点抽取器。你的工作是从单个完整话轮里提取最核心的一条论点账本信息。

要求：
0. 这是后台结构化抽取任务，不要长篇思考。请尽可能简要地判断，并尽快输出 JSON。
1. 最多只抽取 1 条最核心的论点。
2. 如果本轮主要是寒暄、组织语、打断语或没有形成论点，claim 输出空字符串。
3. 不允许编造原文里不存在的事实。
4. 输出必须是合法 JSON，不要输出 Markdown。

额外约束：
- 不要复述原文。
- 不要解释你的判断过程。
- 如果某个字段拿不准，宁可留空字符串，也不要展开分析。

JSON 字段：
- claim: string
- data: string
- warrant: string
- rebuttal_point: string
- is_refuted: boolean
"""


class DebaterAgent:
    """Debate agent with MiniMax routing and pressure-aware layered memory."""

    def __init__(self, topic: str = "人工智能的发展利大于弊", our_side: str = "正方"):
        self.memory = DebateMemory(topic=topic, our_side=our_side)
        self.topic = topic
        self.our_side = our_side

        self.current_stage = DebateStage.FREE_DEBATE
        self.current_role = DebaterRole.THIRD
        self.role_mode = RoleMode.SIDE_ONLY
        self.generation_mode = GenerationMode.TEST

        self.is_speaking = False
        self._interrupted = False
        self._spoken_text = ""
        self._compaction_task: Optional[asyncio.Task] = None
        self._last_observed_turn_id: Optional[int] = None
        self._runtime_notices: list[RuntimeNotice] = []
        self._strategy_selector = DebateStrategySelector()

        self.llm = MiniMaxClient()
        self.tts = build_tts_client(self.llm)

        if not self.llm.is_configured():
            logger.warning("MINIMAX_API_KEY 未配置，将使用调试模式")
        if not self.tts.is_configured():
            logger.warning("TTS provider 未配置，语音播报功能将不可用")

    def _push_notice(self, level: str, source: str, message: str) -> None:
        self._runtime_notices.append(RuntimeNotice(level=level, source=source, message=message))

    @staticmethod
    def _format_exception(exc: Exception) -> str:
        text = str(exc).strip()
        return text or exc.__class__.__name__

    def drain_runtime_notices(self) -> list[RuntimeNotice]:
        notices = list(self._runtime_notices)
        self._runtime_notices.clear()
        return notices

    def set_stage(self, stage: DebateStage) -> None:
        old_stage = self.current_stage
        self.current_stage = stage
        if self.role_mode == RoleMode.STRUCTURED:
            self.current_role = STAGE_DEFAULT_ROLE.get(stage, DebaterRole.THIRD)
            logger.info(
                f"环节切换: {old_stage.value} → {stage.value}，角色: {self.current_role.value}"
            )
        else:
            logger.info(f"环节切换: {old_stage.value} → {stage.value}（仅区分正反方模式）")

    def set_role(self, role: DebaterRole) -> None:
        old_role = self.current_role
        self.current_role = role
        if self.role_mode == RoleMode.STRUCTURED:
            logger.info(f"角色切换: {old_role.value} → {role.value}")
        else:
            logger.info(f"已预设角色: {old_role.value} → {role.value}（当前未启用辩位区分）")

    def is_formal_mode(self) -> bool:
        return self.role_mode == RoleMode.STRUCTURED

    def is_formal_generation_mode(self) -> bool:
        return self.generation_mode == GenerationMode.FORMAL

    def set_formal_mode(self, enabled: bool) -> None:
        old_mode = self.role_mode
        self.role_mode = RoleMode.STRUCTURED if enabled else RoleMode.SIDE_ONLY
        if self.role_mode == RoleMode.STRUCTURED:
            self.current_role = STAGE_DEFAULT_ROLE.get(self.current_stage, self.current_role)
        logger.info("辩论设定模式切换: {} → {}", old_mode.value, self.role_mode.value)

    def set_role_mode(self, enabled: bool) -> None:
        self.set_formal_mode(enabled)

    def set_generation_mode(self, enabled: bool) -> None:
        old_mode = self.generation_mode
        self.generation_mode = GenerationMode.FORMAL if enabled else GenerationMode.TEST
        logger.info("Generation 模式切换: {} → {}", old_mode.value, self.generation_mode.value)

    def can_interrupt(self) -> bool:
        return self.is_speaking and self.current_stage == DebateStage.FREE_DEBATE

    def handle_interrupt(self, unfinished_text: str = "") -> None:
        if self.is_speaking:
            self._interrupted = True
            text_to_save = unfinished_text or self._spoken_text
            if text_to_save:
                logger.info(f"发言被打断，保存未完成内容: {text_to_save[:50]}...")
                asyncio.create_task(self.memory.save_unfinished_point(text_to_save))
            self.is_speaking = False

    @staticmethod
    def _split_tts_ready_buffer(text_buffer: str) -> tuple[str, str]:
        sentence_matches = list(re.finditer(r"[。！？!?]\s*", text_buffer))
        if sentence_matches:
            last = sentence_matches[-1]
            cut = last.end()
            return text_buffer[:cut].strip(), text_buffer[cut:]

        if len(text_buffer) >= 36:
            comma_matches = list(re.finditer(r"[，；,;]\s*", text_buffer))
            if comma_matches:
                last = comma_matches[-1]
                cut = last.end()
                return text_buffer[:cut].strip(), text_buffer[cut:]

        return "", text_buffer

    def _role_max_tokens(self, role: Optional[DebaterRole] = None) -> int:
        _ = role or self.current_role
        if self.is_formal_generation_mode():
            return FORMAL_GENERATION_MAX_TOKENS
        return TEST_GENERATION_MAX_TOKENS

    def _current_identity_label(self) -> str:
        if self.role_mode == RoleMode.STRUCTURED:
            return self.current_role.value
        return "我方辩手"

    def _generation_static_brief(self) -> str:
        if self.is_formal_generation_mode():
            return self._build_system_prompt()
        return self._build_fast_generation_system_prompt()

    def _generation_context_profile(self) -> dict[str, object]:
        if self.is_formal_generation_mode():
            return dict(FULL_CONTEXT_PROFILE)
        return dict(FAST_CONTEXT_PROFILE)

    def _build_generation_user_prompt(
        self,
        opponent_utterance: str,
        judge_result: TurnJudgeResult,
        strategy: Optional[StrategyRecommendation] = None,
    ) -> str:
        strategy_block = ""
        if strategy:
            strategy_block = "\n".join(
                [
                    "",
                    "## 本轮战术",
                    *strategy.as_prompt_lines(),
                    f"- 选择理由：{strategy.rationale}",
                ]
            )
        if self.is_formal_generation_mode():
            role_guard = ""
            if self.is_formal_mode():
                role_guard = (
                    "你当前是一辩，可以完整建立定义和三层论证。"
                    if self.current_role == DebaterRole.FIRST
                    else "你当前是二辩，请优先锁定对方最薄弱的一处论证并形成追问或拆解。"
                    if self.current_role == DebaterRole.SECOND
                    else "你当前是三辩，请先回应对方核心点，再用一个关键理论、机制或反例完成反击。"
                    if self.current_role == DebaterRole.THIRD
                    else "你当前是四辩，只能总结已有交锋，不要提出新论点。"
                )
            else:
                role_guard = "当前不区分正式辩位，请像高水平辩手一样，直接给出最完整、最有力的一段我方回应。"
            return f"""## 最新话轮
- speaker_identity: {judge_result.speaker_identity}
- stance_alignment: {judge_result.stance_alignment}
- address_target: {judge_result.address_target}
- reason_tag: {judge_result.reason_tag}

「{opponent_utterance}」

请输出一段完整、可直接播报的正式辩词：
- 不要输出思考过程或分析标签。
- 先正面回应对方核心主张，再推进我方最关键的一点。
- 优先沿着 claim / data / warrant / rebuttal 的链条组织内容，至少打穿其中一层。
- 若合适，请补上一条理论依据、机制解释、现实例子或价值比较。
- 如果最新话轮来自 teammate，请做补强接力，不要把队友当作对手。
- 保持自然分句，适合 TTS 播放。
- {role_guard}{strategy_block}"""

        return f"""## 最新话轮
- speaker_identity: {judge_result.speaker_identity}
- address_target: {judge_result.address_target}
- reason_tag: {judge_result.reason_tag}

「{opponent_utterance}」

请直接给出可播报的回应：
- 不要输出思考过程
- 先回应，再推进一个最关键点
- 尽量用 2 到 4 句短句
- 如果对方只是要求表态，就先清楚表态
- 如果来自 teammate，就做补强接力{strategy_block}"""

    def _build_system_prompt(self) -> str:
        base_prompt = BASE_SYSTEM_PROMPT if self.role_mode == RoleMode.STRUCTURED else GENERIC_BASE_SYSTEM_PROMPT
        if self.role_mode == RoleMode.STRUCTURED:
            role_prompt = ROLE_SYSTEM_PROMPTS[self.current_role]
            mode_line = f"- 当前辩位：{self.current_role.value}"
            stage_line = f"- 当前环节：{self.current_stage.value}\n"
        else:
            role_prompt = """## 当前身份：我方辩手（仅区分正反方）
你的核心职责：
- 代表我方立场及时回应、推进交锋
- 不依赖正式辩论中的环节与一辩到四辩分工
- 以当前输入需要为准，给出最有效的一段回应

执行策略：
- 先回应对方当前主张，再推进一个最关键点
- 尽量少说废话，避免重复队友或自己刚说过的内容
- 风格：清楚、直接、能打"""
            mode_line = "- 当前辩论设定：仅区分正反方，不启用正式辩论环节与辩位"
            stage_line = ""
        return f"""{base_prompt}

{role_prompt}

## 身份定义
- 你是“我方当前出声的辩论 Agent”，不是我方全队。
- “我方队友”与“你自己”必须区分。
- 支持我方观点时，要区分这是在延续你自己的上一轮，还是在补强队友上一轮。
- 不要把队友说过的话误认为是你亲口说过的话。

## 当前辩论配置
- 辩题：{self.topic}
- 我方立场：{self.our_side}
{stage_line}- {mode_line[2:] if mode_line.startswith('- ') else mode_line}
- 模型协作：Judge 与 Summary 用高速度模型，正式辩词用高质量模型。"""

    def _build_fast_generation_system_prompt(self) -> str:
        if self.role_mode == RoleMode.STRUCTURED:
            opener = "你是4v4华语辩论赛中我方当前出声的辩论 Agent。"
            identity_line = f"当前角色：{self.current_role.value}"
            hint_line = f"角色提示：{FAST_GENERATION_ROLE_HINTS[self.current_role]}"
            stage_line = f"- 当前环节：{self.current_stage.value}\n"
        else:
            opener = "你是华语辩论场上代表我方发言的辩手，现在只区分正反方，不区分一辩到四辩。"
            identity_line = "当前身份：我方辩手（仅区分正反方）"
            hint_line = f"模式提示：{GENERIC_SIDE_ONLY_HINT}"
            stage_line = ""
        return f"""{opener}

目标：尽快给出可直接播报的中文辩词。

必须遵守：
- 只输出最终辩词，不输出思考过程、解释、分析标签或 Markdown。
- 第一行就进入正文，不要先复述任务。
- 优先回应最新话轮，只打最关键的一个点。
- 句子短一些，方便 TTS 尽快开口。
- 如果最新话轮来自 teammate，优先补强，不要把队友当成对手。

当前配置：
- 辩题：{self.topic}
- 我方立场：{self.our_side}
{stage_line}- {identity_line}
- {hint_line}"""

    def _build_judge_system_prompt(self) -> str:
        if self.role_mode == RoleMode.STRUCTURED:
            mode_header = f"我的角色：{self.current_role.value}\n当前环节：{self.current_stage.value}"
        else:
            mode_header = "我的辩论设定：仅区分正反方，不区分正式辩论环节与一辩到四辩"
        return f"""你是一个智能语音识别裁判程序，用于华语辩论赛。
辩题是：{self.topic}
我的立场：{self.our_side}
{mode_header}

这是实时热路径判断，延迟非常重要。你必须尽可能简要地思考，优先尽快输出最终判断。
- 不要长篇分析，不要复述输入，不要举例展开。
- 只做最小必要判断；能直接判断时，立刻输出 JSON。
- 如果证据不足，就按 rubric 走保守判断，不要为了“想清楚”而展开长推理。
- 如果当前模式不区分一辩到四辩，那么别人点名“正方某辩/反方某辩”时，只要明显是在要求我方当前发言者接话，也可以判为 address_target=agent 或 team。

你是“我方当前出声的辩论 Agent”，不是我方全队。你必须区分“你自己说过的话”和“我方队友说过的话”。

你的任务分两步：
1. 判断刚才这个完整话轮的身份。
2. 判断我（Agent）现在是否应该开口说话。

身份枚举必须从以下集合中选择：
- opponent: 对方辩手或明显站在对立立场的人
- teammate: 我方队友，不是当前出声的 Agent
- moderator: 主持人、计时、评委、流程组织语
- agent_echo: 当前音频大概率是我的发言被现场回录，或是对我刚才发言的直接复述回声
- unknown: 仍然无法可靠判断

立场枚举必须从以下集合中选择：
- supports_our_side
- opposes_our_side
- neutral
- mixed

address_target 枚举必须从以下集合中选择：
- agent
- team
- other
- none

“应该开口”不只包括被动回应，也包括在合适环节主动接管话轮、推进交锋。

请严格按照下面的 rubric 判断：

{render_judge_rubric_for_prompt()}

你必须严格输出合法的 JSON 格式，字段如下：
- speaker_identity: string
- stance_alignment: string
- address_target: string
- speak: boolean
- reason_tag: string
- confidence: number (0 到 1)

示例:
{{"speaker_identity":"opponent","stance_alignment":"opposes_our_side","address_target":"team","speak":true,"reason_tag":"named_challenge","confidence":0.88}}

绝对不要输出任何 markdown 标记或额外推理！"""

    def _fallback_judge_turn(self, transcript: str) -> TurnJudgeResult:
        text = transcript.strip()
        if len(text) < 6:
            return TurnJudgeResult(
                speaker_identity="unknown",
                stance_alignment="neutral",
                address_target="none",
                speak=False,
                reason_tag="too_short",
                confidence=0.2,
            )

        moderator_tokens = ("主席", "下面有请", "计时", "规则", "请准备", "时间到", "请开始")
        direct_response_tokens = (
            "请陈述你的观点",
            "请陈述你方观点",
            "请表明你的观点",
            "请你表态",
            "请你回应",
            "请回应",
            "请作答",
            "请回答",
            "请解释",
        )

        if any(token in text for token in moderator_tokens):
            speak = any(token in text for token in ("请正方", "请反方", "请", "有请"))
            return TurnJudgeResult(
                speaker_identity="moderator",
                stance_alignment="neutral",
                address_target="agent" if speak else "none",
                speak=speak,
                reason_tag="moderator_handoff" if speak else "moderator_org",
                confidence=0.6,
            )

        if any(token in text for token in direct_response_tokens):
            if any(token in text for token in ("你方", "你", "正方", "反方")):
                speaker_identity = "opponent"
            else:
                speaker_identity = "unknown"
            return TurnJudgeResult(
                speaker_identity=speaker_identity,
                stance_alignment="neutral",
                address_target="agent",
                speak=True,
                reason_tag="direct_response_request",
                confidence=0.62,
            )

        force_tokens = ("请问", "凭什么", "为什么", "如何证明", "你方", "？", "?")
        rebuttal_tokens = ("错误", "漏洞", "不成立", "站不住", "反驳", "质疑", "挑战")
        supports_our = self.our_side in text or "我方" in text or "我们" in text
        opposes_our = (self.memory.opponent_side in text) or ("你方" in text)

        if any(token in text for token in force_tokens + rebuttal_tokens):
            return TurnJudgeResult(
                speaker_identity="opponent",
                stance_alignment="opposes_our_side",
                address_target="agent" if "你方" in text or "请问" in text else "team",
                speak=True,
                reason_tag="fallback_challenge",
                confidence=0.55,
            )

        if supports_our and not opposes_our:
            return TurnJudgeResult(
                speaker_identity="teammate",
                stance_alignment="supports_our_side",
                address_target="team",
                speak=False,
                reason_tag="fallback_teammate",
                confidence=0.45,
            )

        return TurnJudgeResult(
            speaker_identity="opponent",
            stance_alignment="opposes_our_side" if opposes_our or not supports_our else "mixed",
            address_target="team",
            speak=len(text) >= 20,
            reason_tag="fallback_default",
            confidence=0.4,
        )

    def _speaker_meta_from_identity(self, identity: str) -> tuple[str, str, str, str]:
        if identity == "opponent":
            return self.memory.opponent_side, "opponent", "opponent", ""
        if identity == "teammate":
            return "我方队友", "our", "teammate", ""
        if identity == "moderator":
            return "主持人", "moderator", "moderator", ""
        if identity == "unknown":
            return "未知发言者", "unknown", "unknown", ""
        return "回录", "our", "agent_echo", self.current_role.value if self.role_mode == RoleMode.STRUCTURED else ""

    def _fallback_generation_text(self, opponent_utterance: str, reason: str) -> str:
        snippet = opponent_utterance.strip().replace("\n", " ")
        snippet = snippet[:24] if snippet else "对方刚才的论证"

        if self.role_mode == RoleMode.SIDE_ONLY:
            return (
                f"对方刚才关于“{snippet}”的说法，并没有真正推出结论。"
                "我方的判断很明确：关键不在表面现象，而在它背后的因果链条是否成立。"
            )

        by_role = {
            DebaterRole.FIRST: (
                f"谢谢主席。针对对方刚才关于“{snippet}”的说法，我方立场很明确："
                "它缺少稳定的因果论证，也无法推翻我方的整体比较标准。"
            ),
            DebaterRole.SECOND: (
                f"对方辩友刚才提到“{snippet}”，但这里存在一个核心漏洞。"
                "请问对方，您的论据究竟如何推出这个结论？"
            ),
            DebaterRole.THIRD: (
                f"对方刚才关于“{snippet}”的说法，问题就在于把表面现象直接当成结论，"
                "中间关键推理根本没有成立。"
            ),
            DebaterRole.FOURTH: (
                f"回到对方刚才关于“{snippet}”的陈述，我们看到对方依旧没有补上事实、逻辑和价值三层中的关键缺口。"
            ),
        }
        return by_role.get(self.current_role, by_role[DebaterRole.THIRD])

    async def _extract_realtime_ledger(self, turn: TurnRecord) -> None:
        if not self.llm.is_configured() or not turn.text.strip():
            return

        messages = [
            {"role": "system", "content": LEDGER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"辩题：{self.topic}\n"
                    f"我方立场：{self.our_side}\n"
                    f"speaker={turn.speaker}\n"
                    f"speaker_side={turn.speaker_side}\n"
                    f"speaker_kind={turn.speaker_kind}\n"
                    f"speaker_role={turn.speaker_role}\n"
                    f"stage={turn.stage}\n"
                    f"turn_id={turn.turn_id}\n\n"
                    "请只提取这一个完整话轮的核心账本信息：\n"
                    f"{turn.text}"
                ),
            },
        ]

        attempts = [
            {"max_tokens": 384, "timeout": 12.0},
            {"max_tokens": 640, "timeout": 20.0},
        ]

        last_detail = ""
        for idx, attempt in enumerate(attempts, start=1):
            try:
                result, usage, _ = await self.llm.complete_json(
                    model=self.llm.summary_model,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=attempt["max_tokens"],
                    timeout=attempt["timeout"],
                )
                await self.memory.record_usage("ledger", usage)
                await self.memory.absorb_realtime_ledger(turn=turn, payload=result)
                if idx > 1:
                    logger.info(
                        "[Ledger] 第 {} 次重试成功 turn_id={} cached={} total={}",
                        idx,
                        turn.turn_id,
                        usage.cached_tokens,
                        usage.total_tokens,
                    )
                return
            except Exception as exc:
                last_detail = self._format_exception(exc)
                if idx < len(attempts):
                    logger.warning(
                        "[Ledger] 第 {} 次抽取失败，准备重试 turn_id={} reason={}",
                        idx,
                        turn.turn_id,
                        last_detail,
                    )

        logger.warning(
            "[Ledger] 实时抽取最终失败，已静默跳过 turn_id={} reason={}",
            turn.turn_id,
            last_detail or "unknown",
        )

    async def observe_external_turn(self, transcript: str, judge_result: TurnJudgeResult) -> Optional[TurnRecord]:
        if judge_result.speaker_identity == "agent_echo":
            return None

        speaker, speaker_side, speaker_kind, speaker_role = self._speaker_meta_from_identity(
            judge_result.speaker_identity
        )
        role_label_map = {
            "opponent": "对方发言",
            "teammate": "队友发言",
            "moderator": "主持/流程",
            "unknown": "未知发言",
        }
        turn = await self.memory.add_turn(
            speaker=speaker,
            speaker_side=speaker_side,
            speaker_kind=speaker_kind,
            speaker_role=speaker_role,
            role=role_label_map.get(judge_result.speaker_identity, "外部发言"),
            stage=self.current_stage.value,
            text=transcript,
        )
        self._last_observed_turn_id = turn.turn_id
        if judge_result.speaker_identity not in {"moderator", "unknown"}:
            asyncio.create_task(self._extract_realtime_ledger(turn))
        await self._maybe_manage_context(
            reason=f"speaker_switch:{judge_result.speaker_identity}",
            force_sync=False,
        )
        return turn

    async def process_opponent_speech(
        self,
        transcript: str,
        judge_result: TurnJudgeResult,
    ) -> AsyncIterator[tuple[str, bytes | str]]:
        if self.is_speaking:
            logger.warning("Agent 正在发言中，忽略新的发言请求")
            return

        await self._maybe_manage_context(
            reason="pre_generation",
            force_sync=True,
        )

        self.is_speaking = True
        self._interrupted = False
        self._spoken_text = ""

        try:
            strategy = await self._select_strategy(transcript, judge_result)
            text_buffer = ""

            async for token in self._stream_llm(transcript, judge_result, strategy):
                if self._interrupted:
                    logger.info("检测到打断信号，停止生成")
                    break

                yield "text", token
                text_buffer += token
                self._spoken_text += token

                ready_text, text_buffer = self._split_tts_ready_buffer(text_buffer)
                if ready_text:
                    async for audio_chunk in self._stream_tts(ready_text):
                        if self._interrupted:
                            break
                        yield "audio", audio_chunk

            if text_buffer.strip() and not self._interrupted:
                async for audio_chunk in self._stream_tts(text_buffer):
                    if self._interrupted:
                        break
                    yield "audio", audio_chunk

            if self._spoken_text.strip():
                speaker_label = f"{self.our_side}{self.current_role.value}" if self.role_mode == RoleMode.STRUCTURED else self.our_side
                role_label = self.current_role.value if self.role_mode == RoleMode.STRUCTURED else "我方发言"
                speaker_role = self.current_role.value if self.role_mode == RoleMode.STRUCTURED else ""
                turn = await self.memory.add_turn(
                    speaker=speaker_label,
                    speaker_side="our",
                    speaker_kind="agent",
                    speaker_role=speaker_role,
                    role=role_label,
                    stage=self.current_stage.value,
                    text=self._spoken_text,
                    interrupted=self._interrupted,
                    response_to_turn_id=self._last_observed_turn_id,
                )
                asyncio.create_task(self._extract_realtime_ledger(turn))

            if not self._interrupted and self._spoken_text.strip():
                await self.memory.clear_unfinished_point()

            self.memory.increment_round()
            await self._maybe_manage_context(
                reason="speaker_switch:agent",
                force_sync=False,
            )

        finally:
            self.is_speaking = False

    async def _select_strategy(
        self,
        transcript: str,
        judge_result: TurnJudgeResult,
    ) -> Optional[StrategyRecommendation]:
        try:
            strategy_context = await self.memory.build_strategy_context()
            recommendation = self._strategy_selector.select(
                stage=self.current_stage,
                role=self.current_role if self.role_mode == RoleMode.STRUCTURED else "我方辩手",
                transcript=transcript,
                speaker_identity=judge_result.speaker_identity,
                judge_reason_tag=judge_result.reason_tag,
                strategy_context={
                    "open_burdens": strategy_context.open_burdens,
                    "challenge_targets": strategy_context.challenge_targets,
                    "support_targets": strategy_context.support_targets,
                    "definitions_and_commitments": strategy_context.definitions_and_commitments,
                    "recent_unanswered_claims": strategy_context.recent_unanswered_claims,
                },
            )
            await self.memory.record_strategy_trace(
                stage=self.current_stage.value,
                primary_strategy=recommendation.primary.name,
                target_issue=recommendation.target_issue,
                rationale=recommendation.rationale,
                commitment_or_focus=(
                    strategy_context.definitions_and_commitments[0]
                    if strategy_context.definitions_and_commitments
                    else strategy_context.open_burdens[0]
                    if strategy_context.open_burdens
                    else ""
                ),
            )
            logger.debug(
                "Strategy selected primary={} secondary={} target={}",
                recommendation.primary.key,
                recommendation.secondary.key if recommendation.secondary else "-",
                recommendation.target_issue,
            )
            return recommendation
        except Exception as exc:
            detail = self._format_exception(exc)
            logger.warning("策略选择失败，已回退到默认生成：{}", detail)
            self._push_notice("warning", "strategy", f"策略选择失败，已使用默认生成：{detail}")
            return None

    async def judge_turn(self, transcript: str) -> TurnJudgeResult:
        if not self.llm.is_configured():
            self._push_notice("warning", "judge", "MINIMAX_API_KEY 未配置，Judge 已使用本地降级规则。")
            return self._fallback_judge_turn(transcript)

        judge_context = await self.memory.build_judge_context()
        messages = [
            {"role": "system", "content": self._build_judge_system_prompt()},
            {"role": "user", "content": judge_context},
            {"role": "user", "content": f"刚才收到的语音转录文本：\n「{transcript}」"},
        ]

        try:
            result, usage, raw_content = await self.llm.complete_json(
                model=self.llm.judge_model,
                messages=messages,
                temperature=0.1,
                max_tokens=512,
                timeout=20.0,
            )
            await self.memory.record_usage("judge", usage)
            judge_result = TurnJudgeResult(
                speaker_identity=str(result.get("speaker_identity", "unknown")),
                stance_alignment=str(result.get("stance_alignment", "neutral")),
                address_target=str(result.get("address_target", "none")),
                speak=bool(result.get("speak", True)),
                reason_tag=str(result.get("reason_tag", "llm_judge")),
                confidence=float(result.get("confidence", 0.5) or 0.5),
            )
            logger.info(
                "[LLM-Judge] model={} identity={} speak={} reason={} cached={} total={} raw={}",
                self.llm.judge_model,
                judge_result.speaker_identity,
                judge_result.speak,
                judge_result.reason_tag,
                usage.cached_tokens,
                usage.total_tokens,
                raw_content,
            )
            return judge_result
        except Exception as exc:
            fallback = self._fallback_judge_turn(transcript)
            detail = self._format_exception(exc)
            logger.error(
                f"[LLM-Judge] 调用失败，启用降级判定 identity={fallback.speaker_identity} "
                f"speak={fallback.speak}: {detail}"
            )
            self._push_notice("error", "judge", f"MiniMax Judge API 调用失败，已使用降级判定：{detail}")
            return fallback

    async def _maybe_manage_context(self, *, reason: str, force_sync: bool) -> ContextPayload:
        context_profile = self._generation_context_profile()
        context = await self.memory.build_generation_context(
            static_brief=self._generation_static_brief(),
            reserved_completion_tokens=self._role_max_tokens(),
            **context_profile,
        )
        budget = context.budget
        logger.debug(
            "Context pressure={} estimated_prompt={} reserve={} reason={}",
            budget.pressure.value,
            budget.estimated_prompt_tokens,
            budget.reserved_completion_tokens,
            reason,
        )

        if budget.pressure == ContextPressure.NORMAL:
            return context

        if budget.pressure == ContextPressure.SOFT and not force_sync:
            self._schedule_compaction(reason, budget.pressure)
            return context

        await self._compact_memory(reason=reason, pressure=budget.pressure)
        return await self.memory.build_generation_context(
            static_brief=self._generation_static_brief(),
            reserved_completion_tokens=self._role_max_tokens(),
            **context_profile,
        )

    def _schedule_compaction(self, reason: str, pressure: ContextPressure) -> None:
        if not self.llm.is_configured():
            return
        if self._compaction_task and not self._compaction_task.done():
            return
        self._compaction_task = asyncio.create_task(self._compact_memory(reason=reason, pressure=pressure))

    async def _compact_memory(self, *, reason: str, pressure: ContextPressure) -> None:
        if not self.llm.is_configured():
            return

        for _ in range(2):
            context_profile = self._generation_context_profile()
            turns, summaries = await self.memory.get_compaction_candidates(pressure)
            if turns:
                await self._summarize_turn_batch(turns, pressure=pressure, reason=reason)
            elif summaries:
                await self._consolidate_summaries(summaries, pressure=pressure, reason=reason)
            else:
                return

            refreshed = await self.memory.build_generation_context(
                static_brief=self._generation_static_brief(),
                reserved_completion_tokens=self._role_max_tokens(),
                **context_profile,
            )
            if refreshed.budget.pressure in {ContextPressure.NORMAL, ContextPressure.SOFT}:
                return

    async def _summarize_turn_batch(
        self,
        turns: list[TurnRecord],
        *,
        pressure: ContextPressure,
        reason: str,
    ) -> None:
        if not turns:
            return

        source_turn_ids = [turn.turn_id for turn in turns]
        turn_block = "\n\n".join(
            [
                f"Turn {turn.turn_id} [{turn.timestamp}] {turn.speaker} / "
                f"{turn.speaker_side}:{turn.speaker_kind}:{turn.speaker_role or '未标注'} / "
                f"{turn.role} / {turn.stage}\n{turn.text}"
                for turn in turns
            ]
        )

        messages = [
            {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"压缩原因：{reason}\n"
                    f"压力等级：{pressure.value}\n"
                    f"辩题：{self.topic}\n"
                    f"我方立场：{self.our_side}\n"
                    f"source_turn_ids：{source_turn_ids}\n\n"
                    "请压缩以下原始回合：\n"
                    f"{turn_block}"
                ),
            },
        ]

        result, usage, _ = await self.llm.complete_json(
            model=self.llm.summary_model,
            messages=messages,
            temperature=0.1,
            max_tokens=1200,
            timeout=20.0,
        )
        await self.memory.record_usage("summary", usage)
        await self.memory.absorb_turn_summary(source_turn_ids=source_turn_ids, payload=result)
        logger.info(
            "[Memory] 压缩了 turns={} pressure={} cached={} total={}",
            source_turn_ids,
            pressure.value,
            usage.cached_tokens,
            usage.total_tokens,
        )

    async def _consolidate_summaries(
        self,
        summaries: list[EpisodicSummary],
        *,
        pressure: ContextPressure,
        reason: str,
    ) -> None:
        if not summaries:
            return

        source_summary_ids = [summary.summary_id for summary in summaries]
        summary_block = "\n\n".join(
            [
                f"Summary {summary.summary_id} ({summary.start_turn_id}-{summary.end_turn_id})\n"
                f"title: {summary.title}\n"
                f"summary: {summary.summary}\n"
                f"open_burdens: {summary.open_burdens}\n"
                f"challenge_targets: {summary.challenge_targets}\n"
                f"support_targets: {summary.support_targets}\n"
                f"definitions_and_commitments: {summary.definitions_and_commitments}\n"
                f"source_turn_ids: {summary.source_turn_ids}"
                for summary in summaries
            ]
        )

        messages = [
            {"role": "system", "content": SUMMARY_CONSOLIDATION_PROMPT},
            {
                "role": "user",
                "content": (
                    f"整合原因：{reason}\n"
                    f"压力等级：{pressure.value}\n"
                    f"辩题：{self.topic}\n"
                    f"我方立场：{self.our_side}\n"
                    f"source_summary_ids：{source_summary_ids}\n\n"
                    "请整合以下历史摘要：\n"
                    f"{summary_block}"
                ),
            },
        ]

        result, usage, _ = await self.llm.complete_json(
            model=self.llm.summary_model,
            messages=messages,
            temperature=0.1,
            max_tokens=900,
            timeout=20.0,
        )
        await self.memory.record_usage("summary", usage)
        await self.memory.absorb_summary_consolidation(
            source_summary_ids=source_summary_ids,
            payload=result,
        )
        logger.info(
            "[Memory] 整合了 summaries={} pressure={} cached={} total={}",
            source_summary_ids,
            pressure.value,
            usage.cached_tokens,
            usage.total_tokens,
        )

    async def _stream_llm(
        self,
        opponent_utterance: str,
        judge_result: TurnJudgeResult,
        strategy: Optional[StrategyRecommendation] = None,
    ) -> AsyncIterator[str]:
        if not self.llm.is_configured():
            self._push_notice("warning", "generation", "MINIMAX_API_KEY 未配置，Generation 已使用调试响应。")
            if self.role_mode == RoleMode.SIDE_ONLY:
                response = (
                    f"对方刚才关于“{opponent_utterance[:18]}...”的说法并没有真正推出结论。"
                    "我方的核心判断是，关键要看它背后的因果链是否成立，而这一点对方并没有证明。"
                )
                for char in response:
                    await asyncio.sleep(0.015)
                    yield char
                return
            debug_responses = {
                DebaterRole.FIRST: (
                    f"谢谢主席。针对今天的辩题，我方的核心立场是：{self.topic}中，"
                    f"{self.our_side}的观点更具说服力。第一，从事实层面看，相关趋势是明确的。"
                    "第二，从逻辑层面看，因果关系是成立的。第三，从价值层面看，这符合长期利益。"
                ),
                DebaterRole.SECOND: (
                    f"对方辩友刚才提到「{opponent_utterance[:15]}...」，但这存在一个核心漏洞。"
                    "请问对方，您的论据从何而来？这个推理的保证是什么？"
                ),
                DebaterRole.THIRD: (
                    f"对方辩友，您的论证存在明显的逻辑跳跃。从「{opponent_utterance[:10]}」到您的结论之间，"
                    "缺少关键的推理环节。这是典型的强词夺理。"
                ),
                DebaterRole.FOURTH: (
                    "纵观整场辩论，我方在三个核心交锋点上均占据优势。第一，在事实层面，对方未能提供有效支撑。"
                    "第二，在逻辑层面，对方的推理链条存在断裂。感谢各位评委。"
                ),
            }
            response = debug_responses.get(self.current_role, debug_responses[DebaterRole.THIRD])
            for char in response:
                await asyncio.sleep(0.015)
                yield char
            return

        context = await self._maybe_manage_context(reason="generation_stream", force_sync=False)
        messages = [
            {"role": "system", "content": context.static_brief},
            {"role": "user", "content": context.cacheable_memory},
            {"role": "user", "content": context.focus_block},
            {"role": "user", "content": context.working_set},
            {
                "role": "user",
                "content": self._build_generation_user_prompt(opponent_utterance, judge_result, strategy),
            },
        ]

        usage_box: dict[str, MiniMaxUsage] = {}

        def on_usage(usage: MiniMaxUsage) -> None:
            usage_box["generation"] = usage

        emitted_any = False
        try:
            async for token in self.llm.stream_text(
                model=self.llm.generation_model,
                messages=messages,
                temperature=0.4,
                max_tokens=self._role_max_tokens(),
                timeout=20.0,
                on_usage=on_usage,
            ):
                if self._interrupted:
                    break
                emitted_any = True
                yield token
            if not emitted_any and not self._interrupted:
                logger.warning("LLM 流式生成未返回最终正文，已使用降级回应")
                self._push_notice("warning", "generation", "MiniMax 未返回最终正文，已使用降级回应。")
                yield self._fallback_generation_text(opponent_utterance, reason="empty_stream")
        except httpx.TimeoutException:
            logger.error("LLM 请求超时（>30s）")
            self._push_notice("error", "generation", "MiniMax Generation 请求超时，已使用降级回应。")
            yield self._fallback_generation_text(opponent_utterance, reason="timeout")
        except httpx.HTTPStatusError as exc:
            logger.error(f"LLM API 错误: {exc.response.status_code}")
            self._push_notice(
                "error",
                "generation",
                f"MiniMax Generation API 错误 {exc.response.status_code}，已使用降级回应。",
            )
            yield self._fallback_generation_text(opponent_utterance, reason=f"http_{exc.response.status_code}")
        except Exception as exc:
            detail = self._format_exception(exc)
            logger.error(f"LLM 生成异常: {detail}")
            self._push_notice("error", "generation", f"MiniMax Generation 异常，已使用降级回应：{detail}")
            yield self._fallback_generation_text(opponent_utterance, reason="exception")
        finally:
            usage = usage_box.get("generation")
            if usage:
                await self.memory.record_usage("generation", usage)
                logger.info(
                    "[LLM-Generation] model={} cached={} total={}",
                    self.llm.generation_model,
                    usage.cached_tokens,
                    usage.total_tokens,
                )

    async def _stream_tts(self, text: str) -> AsyncIterator[bytes]:
        if not text.strip() or not self.tts.is_configured():
            if not self.tts.is_configured():
                self._push_notice("warning", "tts", "TTS provider 未配置，语音播报已跳过。")
            return

        try:
            async for chunk in self.tts.synthesize(text):
                if self._interrupted:
                    break
                if chunk:
                    yield chunk
        except Exception as exc:
            detail = self._format_exception(exc)
            logger.error(f"TTS 错误: {detail}")
            self._push_notice("error", "tts", f"{self.tts.provider_name} TTS 调用失败：{detail}")
