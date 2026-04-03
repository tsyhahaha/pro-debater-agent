"""
memory.py — budget-aware layered debate memory.

The memory system keeps four active layers in promptable form:
1. Static brief: topic, side, invariant instructions.
2. Working set: recent verbatim turns kept losslessly.
3. Episodic summaries: older turns compacted into structured chunks.
4. Argument ledger: claims, evidence, warrants, burdens, and vulnerabilities.

Older verbatim turns are retained in `archived_turns` for export and audit,
so compaction is logically lossless even when prompt context is compressed.
"""

from __future__ import annotations

import asyncio
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from .minimax_client import MiniMaxUsage, estimate_message_tokens


def _timestamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        output.append(cleaned)
    return output


class ContextPressure(Enum):
    NORMAL = "normal"
    SOFT = "soft"
    HARD = "hard"
    EMERGENCY = "emergency"


@dataclass
class ArgumentRecord:
    """Structured ledger entry for a debate point."""

    round_num: int
    speaker: str
    speaker_side: str
    speaker_kind: str
    speaker_role: str
    claim: str
    data: str
    warrant: str
    rebuttal_point: str
    timestamp: str = field(default_factory=_timestamp)
    is_refuted: bool = False
    stage: str = ""
    source_turn_ids: list[int] = field(default_factory=list)


@dataclass
class TurnRecord:
    """Verbatim turn kept in the active or archived memory buffers."""

    turn_id: int
    round_num: int
    speaker: str
    speaker_side: str
    speaker_kind: str
    speaker_role: str
    role: str
    stage: str
    text: str
    interrupted: bool = False
    response_to_turn_id: Optional[int] = None
    timestamp: str = field(default_factory=_timestamp)
    compressed: bool = False


@dataclass
class EpisodicSummary:
    """Structured summary over older turns."""

    summary_id: int
    stage: str
    title: str
    summary: str
    start_turn_id: int
    end_turn_id: int
    source_turn_ids: list[int]
    open_burdens: list[str] = field(default_factory=list)
    our_supported_points: list[str] = field(default_factory=list)
    opponent_unanswered_points: list[str] = field(default_factory=list)
    challenge_targets: list[str] = field(default_factory=list)
    support_targets: list[str] = field(default_factory=list)
    definitions_and_commitments: list[str] = field(default_factory=list)
    evidence_introduced: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=_timestamp)


@dataclass
class TokenBudgetSnapshot:
    pressure: ContextPressure
    estimated_prompt_tokens: int
    reserved_completion_tokens: int
    context_window: int
    soft_limit: int
    hard_limit: int
    emergency_limit: int
    pressure_reason: str


@dataclass
class ContextPayload:
    static_brief: str
    cacheable_memory: str
    focus_block: str
    working_set: str
    budget: TokenBudgetSnapshot


@dataclass
class StrategyContext:
    open_burdens: list[str]
    challenge_targets: list[str]
    support_targets: list[str]
    definitions_and_commitments: list[str]
    recent_unanswered_claims: list[str]


@dataclass
class StrategyTrace:
    round_num: int
    stage: str
    primary_strategy: str
    target_issue: str
    rationale: str
    commitment_or_focus: str = ""
    timestamp: str = field(default_factory=_timestamp)


class DebateMemory:
    """Layered memory manager with automatic context pressure accounting."""

    def __init__(self, topic: str, our_side: str):
        self.topic = topic
        self.our_side = our_side
        self.opponent_side = "反方" if our_side == "正方" else "正方"

        self.records: list[ArgumentRecord] = []
        self.archived_turns: list[TurnRecord] = []
        self.working_turns: list[TurnRecord] = []
        self.episodic_summaries: list[EpisodicSummary] = []
        self.current_round = 0
        self.unfinished_point: Optional[str] = None
        self.last_usage_by_channel: dict[str, MiniMaxUsage] = {}
        self.strategy_traces: list[StrategyTrace] = []

        self._turn_seq = 1
        self._summary_seq = 1
        self._lock = asyncio.Lock()

        self.context_window = int(os.getenv("MINIMAX_CONTEXT_WINDOW", "204800"))
        self.soft_threshold = float(os.getenv("MEMORY_SOFT_THRESHOLD", "0.60"))
        self.hard_threshold = float(os.getenv("MEMORY_HARD_THRESHOLD", "0.75"))
        self.emergency_threshold = float(os.getenv("MEMORY_EMERGENCY_THRESHOLD", "0.85"))
        self.active_turn_window = int(os.getenv("MEMORY_ACTIVE_TURNS", "6"))
        self.min_turns_to_compact = int(os.getenv("MEMORY_MIN_TURNS_TO_COMPACT", "4"))
        self.max_episodic_summaries = int(os.getenv("MEMORY_MAX_EPISODIC_SUMMARIES", "6"))

    async def add_turn(
        self,
        *,
        speaker: str,
        speaker_side: str,
        speaker_kind: str,
        speaker_role: str,
        role: str,
        stage: str,
        text: str,
        interrupted: bool = False,
        response_to_turn_id: Optional[int] = None,
    ) -> TurnRecord:
        async with self._lock:
            turn = TurnRecord(
                turn_id=self._turn_seq,
                round_num=self.current_round,
                speaker=speaker,
                speaker_side=speaker_side,
                speaker_kind=speaker_kind,
                speaker_role=speaker_role,
                role=role,
                stage=stage,
                text=text.strip(),
                interrupted=interrupted,
                response_to_turn_id=response_to_turn_id,
            )
            self._turn_seq += 1
            self.archived_turns.append(turn)
            self.working_turns.append(turn)
            return turn

    async def save_unfinished_point(self, interrupted_text: str) -> None:
        async with self._lock:
            self.unfinished_point = interrupted_text.strip()

    async def clear_unfinished_point(self) -> Optional[str]:
        async with self._lock:
            point = self.unfinished_point
            self.unfinished_point = None
            return point

    async def record_usage(self, channel: str, usage: MiniMaxUsage) -> None:
        async with self._lock:
            self.last_usage_by_channel[channel] = usage

    async def record_strategy_trace(
        self,
        *,
        stage: str,
        primary_strategy: str,
        target_issue: str,
        rationale: str,
        commitment_or_focus: str = "",
    ) -> None:
        async with self._lock:
            trace = StrategyTrace(
                round_num=self.current_round,
                stage=stage,
                primary_strategy=primary_strategy,
                target_issue=target_issue.strip(),
                rationale=rationale.strip(),
                commitment_or_focus=commitment_or_focus.strip(),
            )
            self.strategy_traces.append(trace)
            self.strategy_traces = self.strategy_traces[-8:]

    def _estimated_turn_window(self, pressure: ContextPressure) -> int:
        if pressure == ContextPressure.EMERGENCY:
            return max(2, math.ceil(self.active_turn_window / 2))
        if pressure == ContextPressure.HARD:
            return max(4, self.active_turn_window - 2)
        return self.active_turn_window

    async def get_budget_snapshot(
        self,
        *,
        static_messages: list[dict[str, Any]],
        dynamic_messages: list[dict[str, Any]],
        reserved_completion_tokens: int,
    ) -> TokenBudgetSnapshot:
        async with self._lock:
            estimated_prompt_tokens = estimate_message_tokens(static_messages + dynamic_messages)
            estimated_total = estimated_prompt_tokens + reserved_completion_tokens
            soft_limit = int(self.context_window * self.soft_threshold)
            hard_limit = int(self.context_window * self.hard_threshold)
            emergency_limit = int(self.context_window * self.emergency_threshold)

            if estimated_total >= emergency_limit:
                pressure = ContextPressure.EMERGENCY
                reason = "estimated_total exceeds emergency threshold"
            elif estimated_total >= hard_limit:
                pressure = ContextPressure.HARD
                reason = "estimated_total exceeds hard threshold"
            elif estimated_total >= soft_limit:
                pressure = ContextPressure.SOFT
                reason = "estimated_total exceeds soft threshold"
            else:
                pressure = ContextPressure.NORMAL
                reason = "within prompt budget"

            return TokenBudgetSnapshot(
                pressure=pressure,
                estimated_prompt_tokens=estimated_prompt_tokens,
                reserved_completion_tokens=reserved_completion_tokens,
                context_window=self.context_window,
                soft_limit=soft_limit,
                hard_limit=hard_limit,
                emergency_limit=emergency_limit,
                pressure_reason=reason,
            )

    async def get_compaction_candidates(
        self,
        pressure: ContextPressure,
    ) -> tuple[list[TurnRecord], list[EpisodicSummary]]:
        async with self._lock:
            preserve_turns = self._estimated_turn_window(pressure)
            compressible_turns = self.working_turns[:-preserve_turns] if len(self.working_turns) > preserve_turns else []

            if len(compressible_turns) >= self.min_turns_to_compact:
                return list(compressible_turns), []
            if len(self.episodic_summaries) > self.max_episodic_summaries or (
                pressure == ContextPressure.EMERGENCY and len(self.episodic_summaries) >= 2
            ):
                take_count = 3 if len(self.episodic_summaries) >= 3 else len(self.episodic_summaries)
                return [], list(self.episodic_summaries[:take_count])
            if compressible_turns:
                return list(compressible_turns), []
            return [], []

    async def absorb_turn_summary(
        self,
        *,
        source_turn_ids: list[int],
        payload: dict[str, Any],
    ) -> None:
        async with self._lock:
            turns = [turn for turn in self.working_turns if turn.turn_id in source_turn_ids]
            if not turns:
                return

            summary = EpisodicSummary(
                summary_id=self._summary_seq,
                stage=payload.get("stage", turns[-1].stage),
                title=payload.get("title", f"第{turns[0].turn_id}-{turns[-1].turn_id}回合摘要"),
                summary=payload.get("summary", "").strip() or "暂无摘要。",
                start_turn_id=turns[0].turn_id,
                end_turn_id=turns[-1].turn_id,
                source_turn_ids=source_turn_ids,
                open_burdens=self._clean_list(payload.get("open_burdens")),
                our_supported_points=self._clean_list(payload.get("our_supported_points")),
                opponent_unanswered_points=self._clean_list(payload.get("opponent_unanswered_points")),
                challenge_targets=self._clean_list(payload.get("challenge_targets")),
                support_targets=self._clean_list(payload.get("support_targets")),
                definitions_and_commitments=self._clean_list(payload.get("definitions_and_commitments")),
                evidence_introduced=self._clean_list(payload.get("evidence_introduced")),
            )
            self._summary_seq += 1
            self.episodic_summaries.append(summary)

            for turn in turns:
                turn.compressed = True
            self.working_turns = [turn for turn in self.working_turns if turn.turn_id not in source_turn_ids]

            ledger_updates = payload.get("ledger_updates") or []
            for item in ledger_updates:
                claim = str(item.get("claim", "")).strip()
                if not claim:
                    continue
                self._append_unique_record(
                    ArgumentRecord(
                        round_num=self.current_round,
                        speaker=str(item.get("speaker", turns[-1].speaker)).strip(),
                        speaker_side=str(item.get("speaker_side", turns[-1].speaker_side)).strip() or turns[-1].speaker_side,
                        speaker_kind=str(item.get("speaker_kind", turns[-1].speaker_kind)).strip() or turns[-1].speaker_kind,
                        speaker_role=str(item.get("speaker_role", turns[-1].speaker_role)).strip() or turns[-1].speaker_role,
                        claim=claim,
                        data=str(item.get("data", "")).strip(),
                        warrant=str(item.get("warrant", "")).strip(),
                        rebuttal_point=str(item.get("rebuttal_point", "")).strip(),
                        is_refuted=bool(item.get("is_refuted", False)),
                        stage=str(item.get("stage", turns[-1].stage)).strip(),
                        source_turn_ids=self._clean_int_list(item.get("source_turn_ids")) or list(source_turn_ids),
                    )
                )

    async def absorb_realtime_ledger(
        self,
        *,
        turn: TurnRecord,
        payload: dict[str, Any],
    ) -> None:
        claim = str(payload.get("claim", "")).strip()
        if not claim:
            return

        async with self._lock:
            self._append_unique_record(
                ArgumentRecord(
                    round_num=turn.round_num,
                    speaker=turn.speaker,
                    speaker_side=turn.speaker_side,
                    speaker_kind=turn.speaker_kind,
                    speaker_role=turn.speaker_role,
                    claim=claim,
                    data=str(payload.get("data", "")).strip(),
                    warrant=str(payload.get("warrant", "")).strip(),
                    rebuttal_point=str(payload.get("rebuttal_point", "")).strip(),
                    is_refuted=bool(payload.get("is_refuted", False)),
                    stage=turn.stage,
                    source_turn_ids=[turn.turn_id],
                )
            )

    async def absorb_summary_consolidation(
        self,
        *,
        source_summary_ids: list[int],
        payload: dict[str, Any],
    ) -> None:
        async with self._lock:
            summaries = [summary for summary in self.episodic_summaries if summary.summary_id in source_summary_ids]
            if not summaries:
                return

            consolidated = EpisodicSummary(
                summary_id=self._summary_seq,
                stage=payload.get("stage", summaries[-1].stage),
                title=payload.get("title", f"历史阶段整合 {summaries[0].summary_id}-{summaries[-1].summary_id}"),
                summary=payload.get("summary", "").strip() or "暂无摘要。",
                start_turn_id=summaries[0].start_turn_id,
                end_turn_id=summaries[-1].end_turn_id,
                source_turn_ids=self._clean_int_list(payload.get("source_turn_ids")) or self._merge_summary_turn_ids(summaries),
                open_burdens=self._clean_list(payload.get("open_burdens")),
                our_supported_points=self._clean_list(payload.get("our_supported_points")),
                opponent_unanswered_points=self._clean_list(payload.get("opponent_unanswered_points")),
                challenge_targets=self._clean_list(payload.get("challenge_targets")),
                support_targets=self._clean_list(payload.get("support_targets")),
                definitions_and_commitments=self._clean_list(payload.get("definitions_and_commitments")),
                evidence_introduced=self._clean_list(payload.get("evidence_introduced")),
            )
            self._summary_seq += 1
            self.episodic_summaries = [
                summary for summary in self.episodic_summaries if summary.summary_id not in source_summary_ids
            ]
            self.episodic_summaries.append(consolidated)

    @staticmethod
    def _merge_summary_turn_ids(summaries: list[EpisodicSummary]) -> list[int]:
        seen: set[int] = set()
        merged: list[int] = []
        for summary in summaries:
            for turn_id in summary.source_turn_ids:
                if turn_id not in seen:
                    seen.add(turn_id)
                    merged.append(turn_id)
        return merged

    @staticmethod
    def _clean_list(values: Any) -> list[str]:
        if not isinstance(values, list):
            return []
        return [str(value).strip() for value in values if str(value).strip()]

    @staticmethod
    def _clean_int_list(values: Any) -> list[int]:
        if not isinstance(values, list):
            return []
        cleaned: list[int] = []
        for value in values:
            try:
                cleaned.append(int(value))
            except (TypeError, ValueError):
                continue
        return cleaned

    def _append_unique_record(self, record: ArgumentRecord) -> None:
        for existing in self.records:
            same_claim = existing.claim == record.claim and existing.speaker == record.speaker
            shared_turn = bool(set(existing.source_turn_ids) & set(record.source_turn_ids))
            if same_claim or shared_turn:
                if record.data and not existing.data:
                    existing.data = record.data
                if record.warrant and not existing.warrant:
                    existing.warrant = record.warrant
                if record.rebuttal_point and not existing.rebuttal_point:
                    existing.rebuttal_point = record.rebuttal_point
                existing.is_refuted = existing.is_refuted or record.is_refuted
                for turn_id in record.source_turn_ids:
                    if turn_id not in existing.source_turn_ids:
                        existing.source_turn_ids.append(turn_id)
                return
        self.records.append(record)

    def _format_usage_lines(self) -> list[str]:
        lines: list[str] = []
        for channel, usage in sorted(self.last_usage_by_channel.items()):
            lines.append(
                f"- {channel}: prompt={usage.prompt_tokens}, completion={usage.completion_tokens}, "
                f"total={usage.total_tokens}, cached={usage.cached_tokens}"
            )
        return lines or ["- 暂无 usage 记录"]

    def _render_focus_lines(self) -> list[str]:
        lines = self._render_identity_lines()
        if self.unfinished_point:
            lines.append(f"- 未完成论点：{self.unfinished_point}")

        for trace in self.strategy_traces[-2:]:
            lines.append(f"- 近期策略：{trace.primary_strategy} -> {trace.target_issue}")
            if trace.commitment_or_focus:
                lines.append(f"- 近期抓点：{trace.commitment_or_focus}")

        recent_summaries = self.episodic_summaries[-2:]
        seen: set[str] = set()
        for summary in recent_summaries:
            for label, items in (
                ("待补强", summary.support_targets),
                ("待挑战", summary.challenge_targets),
                ("开放负担", summary.open_burdens),
            ):
                for item in items[:2]:
                    key = f"{label}:{item}"
                    if key in seen:
                        continue
                    seen.add(key)
                    lines.append(f"- {label}：{item}")

        for record in self.records[-4:]:
            if not record.is_refuted:
                lines.append(f"- 未驳斥论点：{record.claim}")
        return lines or ["- 当前无特殊焦点"]

    def _render_identity_lines(self) -> list[str]:
        self_turn_ids = [str(turn.turn_id) for turn in self.working_turns if turn.speaker_kind == "agent"][-3:]
        teammate_turn_ids = [str(turn.turn_id) for turn in self.working_turns if turn.speaker_kind == "teammate"][-3:]
        lines = [
            "- self_kind：agent",
            f"- self_recent_turns：{', '.join(self_turn_ids) if self_turn_ids else '无'}",
            f"- teammate_recent_turns：{', '.join(teammate_turn_ids) if teammate_turn_ids else '无'}",
        ]
        return lines

    def _render_working_turns(self, limit: Optional[int] = None) -> str:
        turns = self.working_turns[-limit:] if limit else self.working_turns
        if not turns:
            return "*（暂无近期原文）*"
        lines: list[str] = []
        for turn in turns:
            suffix = " [被打断]" if turn.interrupted else ""
            lines.append(
                f"### Turn {turn.turn_id} [{turn.timestamp}] {turn.speaker} / "
                f"{turn.speaker_side}:{turn.speaker_kind}:{turn.speaker_role or '未标注'} / "
                f"{turn.role} / {turn.stage}{suffix}\n"
                f"{turn.text}"
            )
        return "\n\n".join(lines)

    @staticmethod
    def _truncate_text(text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        return text[: max(0, limit - 1)].rstrip() + "…"

    def _render_episodic_summaries(
        self,
        *,
        limit: Optional[int] = None,
        compact: bool = False,
    ) -> str:
        if not self.episodic_summaries:
            return "*（暂无压缩摘要）*"
        lines: list[str] = []
        selected = self.episodic_summaries[-(limit or self.max_episodic_summaries) :]
        for summary in selected:
            if compact:
                parts = [self._truncate_text(summary.summary, 120)]
                if summary.challenge_targets:
                    parts.append(f"挑战：{'；'.join(summary.challenge_targets[:2])}")
                if summary.support_targets:
                    parts.append(f"补强：{'；'.join(summary.support_targets[:2])}")
                if summary.open_burdens:
                    parts.append(f"负担：{'；'.join(summary.open_burdens[:2])}")
                lines.append(
                    f"- S{summary.summary_id} {summary.title}: "
                    + " | ".join(part for part in parts if part and part != "*（暂无压缩摘要）*")
                )
                continue

            lines += [
                f"### S{summary.summary_id} {summary.title} ({summary.start_turn_id}-{summary.end_turn_id})",
                summary.summary,
            ]
            if summary.open_burdens:
                lines.append(f"- 开放负担：{'；'.join(summary.open_burdens)}")
            if summary.challenge_targets:
                lines.append(f"- 待挑战：{'；'.join(summary.challenge_targets)}")
            if summary.support_targets:
                lines.append(f"- 待补强：{'；'.join(summary.support_targets)}")
            if summary.definitions_and_commitments:
                lines.append(f"- 定义/承诺：{'；'.join(summary.definitions_and_commitments)}")
            lines.append("")
        return "\n".join(lines).strip()

    def _render_argument_ledger(
        self,
        *,
        limit: int = 12,
        compact: bool = False,
    ) -> str:
        if not self.records:
            return "*（暂无结构化论点账本）*"
        lines: list[str] = []
        for record in self.records[-limit:]:
            status = "✅ 已驳斥" if record.is_refuted else "⏳ 待回应"
            if compact:
                claim = self._truncate_text(record.claim or "未形成清晰主张", 80)
                rebuttal = self._truncate_text(record.rebuttal_point or "待识别", 60)
                lines.append(f"- {record.speaker_side}:{record.speaker_kind} {status} 主张={claim} | 攻击点={rebuttal}")
                continue
            lines += [
                f"### [{record.timestamp}] {record.speaker} {status}",
                f"- 身份：{record.speaker_side}:{record.speaker_kind}:{record.speaker_role or '未标注'}",
                f"- 主张：{record.claim}",
                f"- 证据：{record.data or '未显式提出'}",
                f"- 保证：{record.warrant or '待补全'}",
                f"- 可攻击点：{record.rebuttal_point or '待识别'}",
                f"- 来源 Turn：{', '.join(map(str, record.source_turn_ids)) or '未知'}",
                "",
            ]
        return "\n".join(lines).strip()

    def _render_strategy_traces(self, *, limit: int = 4) -> str:
        if not self.strategy_traces:
            return "*（暂无策略轨迹）*"
        lines: list[str] = []
        for trace in self.strategy_traces[-limit:]:
            line = (
                f"- [{trace.timestamp}] {trace.stage} / {trace.primary_strategy}: "
                f"{self._truncate_text(trace.target_issue or '未记录焦点', 80)}"
            )
            if trace.commitment_or_focus:
                line += f" | 抓点={self._truncate_text(trace.commitment_or_focus, 40)}"
            lines.append(line)
        return "\n".join(lines).strip()

    async def build_judge_context(self) -> str:
        async with self._lock:
            lines = [
                "## 快速裁判焦点",
                *self._render_focus_lines()[:8],
                "",
                "## 最近原文",
                self._render_working_turns(limit=2),
            ]
            if self.episodic_summaries:
                lines += ["", "## 最近摘要", self._render_episodic_summaries()]
            context = "\n".join(lines).strip()

        if len(context) > 1200:
            return context[-1200:]
        return context

    async def build_generation_context(
        self,
        *,
        static_brief: str,
        reserved_completion_tokens: int,
        summary_limit: int = 1,
        summary_compact: bool = True,
        ledger_limit: int = 4,
        ledger_compact: bool = True,
        focus_limit: int = 6,
        working_turn_limit: Optional[int] = None,
    ) -> ContextPayload:
        async with self._lock:
            cacheable_memory = "\n".join(
                [
                    "## 历史摘要",
                    self._render_episodic_summaries(limit=summary_limit, compact=summary_compact),
                    "",
                    "## 论点账本",
                    self._render_argument_ledger(limit=ledger_limit, compact=ledger_compact),
                    "",
                    "## 策略轨迹",
                    self._render_strategy_traces(limit=3),
                ]
            ).strip()

            focus_block = "\n".join(
                [
                    "## 当前焦点",
                    *self._render_focus_lines()[:focus_limit],
                ]
            ).strip()

            working_set = "\n".join(
                [
                    "## 近期逐字原文",
                    self._render_working_turns(limit=working_turn_limit or self.active_turn_window),
                ]
            ).strip()

            static_messages = [
                {"role": "system", "content": static_brief},
                {"role": "user", "content": cacheable_memory},
            ]
            dynamic_messages = [
                {"role": "user", "content": focus_block},
                {"role": "user", "content": working_set},
            ]
        budget = await self.get_budget_snapshot(
            static_messages=static_messages,
            dynamic_messages=dynamic_messages,
            reserved_completion_tokens=reserved_completion_tokens,
        )

        return ContextPayload(
            static_brief=static_brief,
            cacheable_memory=cacheable_memory,
            focus_block=focus_block,
            working_set=working_set,
            budget=budget,
        )

    async def build_strategy_context(self) -> StrategyContext:
        async with self._lock:
            recent_summaries = self.episodic_summaries[-2:]
            open_burdens: list[str] = []
            challenge_targets: list[str] = []
            support_targets: list[str] = []
            definitions_and_commitments: list[str] = []

            for summary in reversed(recent_summaries):
                open_burdens.extend(summary.open_burdens[:2])
                challenge_targets.extend(summary.challenge_targets[:2])
                support_targets.extend(summary.support_targets[:2])
                definitions_and_commitments.extend(summary.definitions_and_commitments[:2])

            recent_unanswered_claims = [
                record.claim
                for record in reversed(self.records[-6:])
                if not record.is_refuted and record.speaker_kind in {"opponent", "teammate"}
            ][:4]

        return StrategyContext(
            open_burdens=_dedupe_preserve_order(open_burdens),
            challenge_targets=_dedupe_preserve_order(challenge_targets),
            support_targets=_dedupe_preserve_order(support_targets),
            definitions_and_commitments=_dedupe_preserve_order(definitions_and_commitments),
            recent_unanswered_claims=_dedupe_preserve_order(recent_unanswered_claims),
        )

    async def mark_as_refuted(self, claim_keyword: str) -> None:
        async with self._lock:
            for rec in self.records:
                if claim_keyword in rec.claim and not rec.is_refuted:
                    rec.is_refuted = True
                    break

    def increment_round(self) -> int:
        self.current_round += 1
        return self.current_round

    def export_markdown(self) -> str:
        lines = [
            "# 辩论草稿本",
            f"**辩题：** {self.topic}",
            f"**我方立场：** {self.our_side}",
            f"**当前轮次：** 第 {self.current_round} 轮",
            "",
            "## 四层记忆",
            "1. 静态简报：辩题、立场、角色策略",
            "2. 近期原文：保留最新若干回合逐字记录",
            "3. 历史摘要：对更早回合做结构化压缩",
            "4. 论点账本：Claim / Evidence / Warrant / Rebuttal",
            "",
            "## 当前焦点",
            *self._render_focus_lines(),
            "",
            "## 历史压缩摘要",
            self._render_episodic_summaries(),
            "",
            "## 结构化论点账本",
            self._render_argument_ledger(),
            "",
            "## 策略轨迹",
            self._render_strategy_traces(),
            "",
            "## 近期逐字原文",
            self._render_working_turns(limit=self.active_turn_window),
            "",
            "## 全量原始发言归档",
        ]

        if not self.archived_turns:
            lines.append("*（暂无原始归档）*")
        else:
            for turn in self.archived_turns:
                suffix = " [已压缩]" if turn.compressed else ""
                interrupt = " [被打断]" if turn.interrupted else ""
                lines += [
                    f"### Turn {turn.turn_id} [{turn.timestamp}] {turn.speaker} / "
                    f"{turn.speaker_side}:{turn.speaker_kind}:{turn.speaker_role or '未标注'} / "
                    f"{turn.role} / {turn.stage}{suffix}{interrupt}",
                    turn.text,
                    "",
                ]

        lines += [
            "## Token Usage",
            *self._format_usage_lines(),
        ]
        return "\n".join(lines).strip()
