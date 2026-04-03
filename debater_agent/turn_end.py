"""
turn_end.py - debate-aware end-of-turn heuristics for streaming STT.

The detector is intentionally lightweight:
- no remote calls
- no heavy model inference
- stage-aware grace windows
- tri-state decisions for low-latency turn handling
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import os
import re
from typing import Any


class TurnEndState(Enum):
    CONTINUE = "continue"
    POSSIBLE_END = "possible_end"
    CONFIRMED_END = "confirmed_end"


@dataclass(slots=True)
class TurnEndDecision:
    state: TurnEndState
    reason: str
    grace_ms: int = 0


class DebateTurnEndDetector:
    """Low-latency tri-state detector for debate-like streaming speech."""

    INTERACTIVE_STAGES = {"CROSS_EXAM", "FREE_DEBATE"}
    MONOLOGUE_STAGES = {"OPENING", "CROSS_EXAM_SUMMARY", "CLOSING"}

    STRONG_HANDOFF_TAILS = (
        "请回答",
        "请作答",
        "请回应",
        "请对方回答",
        "请正方回答",
        "请反方回答",
        "请正方三辩回应",
        "请反方三辩回应",
        "我的问题是以上",
        "我方发言完毕",
        "谢谢大家",
        "谢谢",
    )

    MODERATOR_HANDOFF_MARKERS = (
        "请正方",
        "请反方",
        "请双方",
        "有请",
        "时间还剩",
        "请用一句话回应",
        "请开始",
    )

    INCOMPLETE_TAIL_MARKERS = (
        "因为",
        "所以",
        "但是",
        "可是",
        "如果",
        "那么",
        "并且",
        "而且",
        "还有",
        "另外",
        "以及",
        "首先",
        "其次",
        "再次",
        "最后",
        "第一",
        "第二",
        "第三",
        "第四",
        "一方面",
        "另一方面",
        "我补充一点",
        "我再追问一句",
        "换句话说",
        "也就是说",
        "更重要的是",
    )

    def __init__(self) -> None:
        self.speech_final_grace = {
            "OPENING": int(os.getenv("TURN_END_OPENING_GRACE_MS", "260")),
            "CROSS_EXAM": int(os.getenv("TURN_END_CROSS_EXAM_GRACE_MS", "180")),
            "CROSS_EXAM_SUMMARY": int(os.getenv("TURN_END_CROSS_EXAM_SUMMARY_GRACE_MS", "240")),
            "FREE_DEBATE": int(os.getenv("TURN_END_FREE_DEBATE_GRACE_MS", "140")),
            "CLOSING": int(os.getenv("TURN_END_CLOSING_GRACE_MS", "280")),
        }
        self.utterance_end_grace = {
            "OPENING": int(os.getenv("TURN_END_OPENING_UTTERANCE_GRACE_MS", "120")),
            "CROSS_EXAM": int(os.getenv("TURN_END_CROSS_EXAM_UTTERANCE_GRACE_MS", "80")),
            "CROSS_EXAM_SUMMARY": int(os.getenv("TURN_END_CROSS_EXAM_SUMMARY_UTTERANCE_GRACE_MS", "100")),
            "FREE_DEBATE": int(os.getenv("TURN_END_FREE_DEBATE_UTTERANCE_GRACE_MS", "60")),
            "CLOSING": int(os.getenv("TURN_END_CLOSING_UTTERANCE_GRACE_MS", "120")),
        }

    def classify_speech_final(self, text: str, stage: Any) -> TurnEndDecision:
        normalized = self._normalize(text)
        if not normalized:
            return TurnEndDecision(TurnEndState.CONTINUE, "empty_transcript")

        stage_value = self._stage_value(stage)

        if self._is_explicit_handoff(normalized):
            return TurnEndDecision(TurnEndState.CONFIRMED_END, "explicit_handoff")

        if self._looks_incomplete(normalized):
            return TurnEndDecision(TurnEndState.CONTINUE, "incomplete_tail")

        if self._is_strong_question_handoff(normalized, stage_value):
            grace = min(120, self.speech_final_grace.get(stage_value, 180))
            return TurnEndDecision(TurnEndState.POSSIBLE_END, "question_handoff", grace)

        if stage_value in self.MONOLOGUE_STAGES:
            return TurnEndDecision(
                TurnEndState.POSSIBLE_END,
                "monologue_pause_candidate",
                self.speech_final_grace.get(stage_value, 240),
            )

        if self._has_terminal_completion(normalized):
            return TurnEndDecision(
                TurnEndState.POSSIBLE_END,
                "terminal_pause_candidate",
                self.speech_final_grace.get(stage_value, 180),
            )

        return TurnEndDecision(
            TurnEndState.POSSIBLE_END,
            "default_pause_candidate",
            self.speech_final_grace.get(stage_value, 180),
        )

    def classify_utterance_end(self, text: str, stage: Any) -> TurnEndDecision:
        normalized = self._normalize(text)
        if not normalized:
            return TurnEndDecision(TurnEndState.CONTINUE, "empty_buffer")

        stage_value = self._stage_value(stage)

        if self._is_explicit_handoff(normalized):
            return TurnEndDecision(TurnEndState.CONFIRMED_END, "explicit_handoff")

        if self._looks_incomplete(normalized):
            return TurnEndDecision(
                TurnEndState.POSSIBLE_END,
                "utterance_end_but_incomplete",
                self.utterance_end_grace.get(stage_value, 100),
            )

        return TurnEndDecision(TurnEndState.CONFIRMED_END, "utterance_end")

    @staticmethod
    def _stage_value(stage: Any) -> str:
        if hasattr(stage, "value"):
            return str(stage.value)
        return str(stage or "FREE_DEBATE").upper()

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", "", text.strip())

    def _is_explicit_handoff(self, text: str) -> bool:
        if any(text.endswith(marker) for marker in self.STRONG_HANDOFF_TAILS):
            return True
        if any(marker in text for marker in self.MODERATOR_HANDOFF_MARKERS):
            if any(token in text for token in ("回应", "回答", "作答", "发言", "开始")):
                return True
            if "时间还剩" in text:
                return True
        if "有请" in text:
            return True
        return False

    def _is_strong_question_handoff(self, text: str, stage_value: str) -> bool:
        if stage_value not in self.INTERACTIVE_STAGES:
            return False
        if not re.search(r"[？?]$", text):
            return False
        return any(
            marker in text
            for marker in ("你方", "对方", "请问", "凭什么", "如何证明", "到底", "为什么")
        )

    @staticmethod
    def _has_terminal_completion(text: str) -> bool:
        return bool(re.search(r"[。！？?]$", text))

    def _looks_incomplete(self, text: str) -> bool:
        if not text:
            return False

        trimmed = text.rstrip("。！？?；;，,：:")
        if not trimmed:
            return False

        tail = self._tail_clause(trimmed)
        if any(tail.startswith(marker) for marker in self.INCOMPLETE_TAIL_MARKERS):
            return True
        if any(trimmed.endswith(marker) for marker in self.INCOMPLETE_TAIL_MARKERS):
            return True
        if any(trimmed.startswith(marker) for marker in ("第一", "第二", "第三", "第四", "首先", "其次", "再次", "最后")):
            if not self._has_terminal_completion(text):
                return True
        if re.search(r"第[一二三四五六七八九十]$", trimmed):
            return True
        if trimmed.endswith(("的是", "就是", "还有", "以及", "比如")):
            return True
        return False

    @staticmethod
    def _tail_clause(text: str) -> str:
        parts = re.split(r"[。！？?；;，,：:]", text)
        for part in reversed(parts):
            if part:
                return part
        return text
