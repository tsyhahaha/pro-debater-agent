"""
debate_strategy.py - lightweight local strategy library and selector.

Keeps strategy selection deterministic and low-latency so it can run on the
hot path without extra remote calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class DebateStrategy:
    key: str
    name: str
    definition: str
    goal: str
    guardrail: str
    stages: tuple[str, ...]
    roles: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StrategyRecommendation:
    primary: DebateStrategy
    secondary: DebateStrategy | None
    rationale: str
    target_issue: str
    role_hint: str

    def as_prompt_lines(self) -> list[str]:
        lines = [
            f"- 推荐主策略：{self.primary.name}",
            f"- 本轮目标：{self.primary.goal}",
            f"- 攻击重点：{self.target_issue}",
            f"- 执行提醒：{self.primary.guardrail}",
            f"- 角色打法：{self.role_hint}",
        ]
        if self.secondary:
            lines.append(f"- 可辅助策略：{self.secondary.name}")
        return lines


STRATEGY_LIBRARY: dict[str, DebateStrategy] = {
    "frame_battleground": DebateStrategy(
        key="frame_battleground",
        name="框定战场",
        definition="先界定争点和比较标准，把讨论收束到我方更有利的核心分歧上。",
        goal="控制比赛到底围绕哪个问题判输赢。",
        guardrail="不要一口气开太多战场，只框一个最关键分歧。",
        stages=("OPENING", "FREE_DEBATE"),
        roles=("一辩", "三辩", "我方辩手"),
    ),
    "definition_trap": DebateStrategy(
        key="definition_trap",
        name="设定义陷阱",
        definition="抓住概念边界、语义含混或关键词偷换，让对方在定义上失分。",
        goal="逼对方把概念讲清楚，并暴露定义矛盾。",
        guardrail="不要替对方把定义说满，先逼他自己表态。",
        stages=("OPENING", "CROSS_EXAM", "FREE_DEBATE"),
        roles=("一辩", "二辩", "三辩", "我方辩手"),
    ),
    "pressure_standard": DebateStrategy(
        key="pressure_standard",
        name="逼标准",
        definition="要求对方明确比较标准、判断门槛或评价依据。",
        goal="让对方承担说清标准的负担。",
        guardrail="问题要具体，不要空泛地问“你标准是什么”。",
        stages=("OPENING", "CROSS_EXAM", "FREE_DEBATE"),
        roles=("一辩", "二辩", "三辩", "我方辩手"),
    ),
    "draw_out_commitment": DebateStrategy(
        key="draw_out_commitment",
        name="引蛇出洞",
        definition="用一个可控问题诱导对方暴露边界、承诺或标准。",
        goal="让对方自己说出后续可被反击的前提。",
        guardrail="一次只套一个承诺，不要同时设两个问题。",
        stages=("CROSS_EXAM", "FREE_DEBATE"),
        roles=("二辩", "三辩", "我方辩手"),
    ),
    "catch_commitment": DebateStrategy(
        key="catch_commitment",
        name="抓承诺",
        definition="锁定对方刚给出的表态、定义或让步，并持续追打。",
        goal="利用对方亲口说出的内容制造约束。",
        guardrail="必须引用对方明确说过的话，不要凭空脑补承诺。",
        stages=("CROSS_EXAM", "CROSS_EXAM_SUMMARY", "FREE_DEBATE", "CLOSING"),
        roles=("二辩", "三辩", "四辩", "我方辩手"),
    ),
    "turn_defense_into_offense": DebateStrategy(
        key="turn_defense_into_offense",
        name="转守为攻",
        definition="先接住对方问题，再把其问题反转成对方的漏洞或负担。",
        goal="避免被动防守，把回应变成反压。",
        guardrail="先回应核心点，再反转，不要完全跳过回应。",
        stages=("CROSS_EXAM", "FREE_DEBATE"),
        roles=("二辩", "三辩", "我方辩手"),
    ),
    "split_battleground": DebateStrategy(
        key="split_battleground",
        name="切分战场",
        definition="把对方一大段论证拆成几个小问题，逐个处理。",
        goal="防止跟着对方的大框架跑，改成我方更易获胜的小交锋。",
        guardrail="一次最多拆成两到三个小点，别切太碎。",
        stages=("FREE_DEBATE", "CROSS_EXAM_SUMMARY"),
        roles=("三辩", "我方辩手"),
    ),
    "reason_over_example": DebateStrategy(
        key="reason_over_example",
        name="以理破例",
        definition="面对个案时，指出个例不能直接推出普遍结论。",
        goal="拆掉对方案例到总论的跳跃。",
        guardrail="不要只说“这是个例”，要补上为什么不能普遍化。",
        stages=("FREE_DEBATE", "CROSS_EXAM_SUMMARY"),
        roles=("三辩", "我方辩手"),
    ),
    "example_over_reason": DebateStrategy(
        key="example_over_reason",
        name="以例破理",
        definition="用现实案例、反例或类比打断对方抽象理论链条。",
        goal="让对方抽象论证在现实中站不住。",
        guardrail="案例要贴题，不要举偏题的炫技例子。",
        stages=("FREE_DEBATE", "CROSS_EXAM", "OPENING"),
        roles=("一辩", "二辩", "三辩", "我方辩手"),
    ),
    "impact_calculus": DebateStrategy(
        key="impact_calculus",
        name="做比较",
        definition="比较双方影响的范围、概率、强度、长期性和可逆性。",
        goal="即使承认对方部分成立，也说明我方仍更应获胜。",
        guardrail="至少抓一个明确比较维度，不要空泛说“我方更重要”。",
        stages=("FREE_DEBATE", "CLOSING"),
        roles=("三辩", "四辩", "我方辩手"),
    ),
    "consolidate_battlefields": DebateStrategy(
        key="consolidate_battlefields",
        name="归并战场",
        definition="把零散交锋归成两到三个核心战场，明确我方胜点。",
        goal="帮助评委快速看清全场胜负结构。",
        guardrail="不要再开新论点，只整理已有交锋。",
        stages=("CROSS_EXAM_SUMMARY", "CLOSING"),
        roles=("三辩", "四辩", "我方辩手"),
    ),
    "value_elevation": DebateStrategy(
        key="value_elevation",
        name="价值升维",
        definition="把局部争议上升到秩序、责任、尊严、自由等更高层价值。",
        goal="让我方胜利标准在价值层面更有吸引力。",
        guardrail="必须建立在前面交锋基础上，不要凭空拔高。",
        stages=("OPENING", "CLOSING"),
        roles=("一辩", "四辩", "我方辩手"),
    ),
    "reinforce_allies": DebateStrategy(
        key="reinforce_allies",
        name="补强接力",
        definition="顺着队友已打下的战场补证据、补机制、补比较，而不是另起炉灶。",
        goal="让队友优势点变成我方稳定胜点。",
        guardrail="不要把队友当成对手，也不要原话重复。",
        stages=("FREE_DEBATE", "CROSS_EXAM_SUMMARY", "CLOSING"),
        roles=("三辩", "四辩", "我方辩手"),
    ),
}


class DebateStrategySelector:
    """Choose a compact strategy recommendation without remote inference."""

    def select(
        self,
        *,
        stage: Any,
        role: Any,
        transcript: str,
        speaker_identity: str,
        judge_reason_tag: str,
        strategy_context: dict[str, list[str]],
    ) -> StrategyRecommendation:
        stage_value = self._enum_value(stage)
        role_value = self._enum_value(role)
        text = transcript.strip()
        role_hint = self._role_hint(stage_value, role_value)

        if speaker_identity == "teammate":
            return self._recommend(
                "reinforce_allies",
                "impact_calculus" if stage_value == "CLOSING" else None,
                rationale="最新话轮来自队友，优先补强我方已经打开的战场。",
                target_issue=self._pick_first(
                    strategy_context.get("support_targets"),
                    strategy_context.get("open_burdens"),
                    default="补足我方已有优势点",
                ),
                role_hint=role_hint,
            )

        if stage_value == "CLOSING" or role_value == "四辩":
            secondary = "impact_calculus"
            if strategy_context.get("open_burdens"):
                secondary = "value_elevation"
            return self._recommend(
                "consolidate_battlefields",
                secondary,
                rationale="当前处于收束阶段，应以整理战场和判准比较为主。",
                target_issue=self._pick_first(
                    strategy_context.get("open_burdens"),
                    strategy_context.get("challenge_targets"),
                    strategy_context.get("recent_unanswered_claims"),
                    default="归并全场交锋点",
                ),
                role_hint=role_hint,
            )

        if stage_value == "CROSS_EXAM":
            if self._has_definition_conflict(text):
                return self._recommend(
                    "definition_trap",
                    "pressure_standard",
                    rationale="对方涉及定义、边界或概念含混，适合先卡定义。",
                    target_issue="逼对方讲清关键词和边界",
                    role_hint=role_hint,
                )
            if self._has_commitment_window(text, judge_reason_tag):
                return self._recommend(
                    "draw_out_commitment",
                    "catch_commitment",
                    rationale="当前是攻辩场景，可先诱导对方表态，再锁定其承诺。",
                    target_issue="让对方说出可追打的标准或边界",
                    role_hint=role_hint,
                )
            return self._recommend(
                "pressure_standard",
                "draw_out_commitment",
                rationale="攻辩默认优先逼对方给出清晰标准，再决定后续追击。",
                target_issue="要求对方明确证明门槛",
                role_hint=role_hint,
            )

        if stage_value == "CROSS_EXAM_SUMMARY":
            return self._recommend(
                "catch_commitment",
                "consolidate_battlefields",
                rationale="攻辩小结阶段应固定对方暴露的承诺，并回收到核心战场。",
                target_issue=self._pick_first(
                    strategy_context.get("definitions_and_commitments"),
                    strategy_context.get("challenge_targets"),
                    default="回收对方刚刚暴露的承诺",
                ),
                role_hint=role_hint,
            )

        if stage_value == "OPENING" or role_value == "一辩":
            if self._has_definition_conflict(text):
                return self._recommend(
                    "definition_trap",
                    "frame_battleground",
                    rationale="立论阶段优先清理概念边界，再框定主战场。",
                    target_issue="重新框定辩题关键词",
                    role_hint=role_hint,
                )
            return self._recommend(
                "frame_battleground",
                "pressure_standard",
                rationale="立论阶段最重要的是先框住评委判断路径。",
                target_issue="明确我方比较标准和主战场",
                role_hint=role_hint,
            )

        if self._has_data_or_examples(text):
            return self._recommend(
                "reason_over_example",
                "split_battleground",
                rationale="对方当前依赖数据或例子，优先拆其能否推出普遍结论。",
                target_issue="打断对方案例到结论之间的推理链",
                role_hint=role_hint,
            )

        if self._has_multiple_issues(text):
            return self._recommend(
                "split_battleground",
                "impact_calculus",
                rationale="对方一次抛出多条线索，先拆战场再逐条比较。",
                target_issue="把大段论证拆成可控制的小交锋",
                role_hint=role_hint,
            )

        if strategy_context.get("definitions_and_commitments"):
            return self._recommend(
                "catch_commitment",
                "turn_defense_into_offense",
                rationale="已有对方承诺可用，优先锁定并反压。",
                target_issue=self._pick_first(
                    strategy_context.get("definitions_and_commitments"),
                    default="追打对方已有承诺",
                ),
                role_hint=role_hint,
            )

        return self._recommend(
            "turn_defense_into_offense",
            "impact_calculus",
            rationale="自由辩默认先回应并反压，再做比较收口。",
            target_issue=self._pick_first(
                strategy_context.get("open_burdens"),
                strategy_context.get("recent_unanswered_claims"),
                default="把对方刚才的攻击转成其自身负担",
            ),
            role_hint=role_hint,
        )

    @staticmethod
    def _enum_value(value: Any) -> str:
        if hasattr(value, "value"):
            return str(value.value)
        return str(value)

    def _recommend(
        self,
        primary_key: str,
        secondary_key: str | None,
        *,
        rationale: str,
        target_issue: str,
        role_hint: str,
    ) -> StrategyRecommendation:
        return StrategyRecommendation(
            primary=STRATEGY_LIBRARY[primary_key],
            secondary=STRATEGY_LIBRARY[secondary_key] if secondary_key else None,
            rationale=rationale,
            target_issue=target_issue,
            role_hint=role_hint,
        )

    @staticmethod
    def _pick_first(*collections: list[str] | None, default: str) -> str:
        for collection in collections:
            if collection:
                return collection[0]
        return default

    @staticmethod
    def _has_definition_conflict(text: str) -> bool:
        markers = ("定义", "标准", "边界", "含义", "算不算", "何谓", "必需品", "核心成因")
        return any(marker in text for marker in markers)

    @staticmethod
    def _has_commitment_window(text: str, judge_reason_tag: str) -> bool:
        if judge_reason_tag in {"named_challenge", "direct_response_request", "fallback_challenge"}:
            return True
        markers = ("请问", "到底", "凭什么", "如何证明", "你方", "对方", "是不是")
        return any(marker in text for marker in markers)

    @staticmethod
    def _has_data_or_examples(text: str) -> bool:
        markers = ("数据", "研究", "调查", "案例", "比如", "例如", "%", "统计", "实验")
        return any(marker in text for marker in markers)

    @staticmethod
    def _has_multiple_issues(text: str) -> bool:
        count = sum(text.count(marker) for marker in ("第一", "第二", "第三", "一方面", "另一方面", "还有"))
        punctuation = text.count("，") + text.count("；")
        return count >= 1 or punctuation >= 3

    @staticmethod
    def _role_hint(stage_value: str, role_value: str) -> str:
        if role_value == "一辩":
            return "像立论者一样，先稳住定义和主战场，再给出核心框架。"
        if role_value == "二辩":
            return "像攻辩手一样，问题要短、准、狠，只追最薄弱的一点。"
        if role_value == "三辩":
            return "像自由辩核心一样，先正面回应，再迅速反压并推进交锋。"
        if role_value == "四辩":
            return "像总结者一样，只收束、比较、升维，不开新点。"
        if stage_value == "CLOSING":
            return "当前以总结视角组织表达，优先归并战场和价值比较。"
        if stage_value == "CROSS_EXAM":
            return "当前以攻辩视角组织表达，优先逼承认和收让步。"
        return "当前以高水平辩手方式作答，先回应，再推进一个关键点。"
