import unittest

from debater_agent.agent_logic import DebateStage, DebaterRole
from debater_agent.debate_strategy import DebateStrategySelector
from debater_agent.memory import DebateMemory


class DebateStrategySelectorTests(unittest.TestCase):
    def setUp(self):
        self.selector = DebateStrategySelector()

    def test_cross_exam_definition_conflict_prefers_definition_trap(self):
        recommendation = self.selector.select(
            stage=DebateStage.CROSS_EXAM,
            role=DebaterRole.SECOND,
            transcript="请问你方今天所谓的必需品到底是什么意思？边界在哪里？",
            speaker_identity="opponent",
            judge_reason_tag="named_challenge",
            strategy_context={
                "open_burdens": [],
                "challenge_targets": [],
                "support_targets": [],
                "definitions_and_commitments": [],
                "recent_unanswered_claims": [],
            },
        )
        self.assertEqual(recommendation.primary.key, "definition_trap")
        self.assertIn("攻辩手", recommendation.role_hint)

    def test_closing_prefers_consolidation(self):
        recommendation = self.selector.select(
            stage=DebateStage.CLOSING,
            role=DebaterRole.FOURTH,
            transcript="请正方四辩总结陈词。",
            speaker_identity="moderator",
            judge_reason_tag="moderator_handoff",
            strategy_context={
                "open_burdens": ["对方没有完成比较"],
                "challenge_targets": [],
                "support_targets": [],
                "definitions_and_commitments": [],
                "recent_unanswered_claims": [],
            },
        )
        self.assertEqual(recommendation.primary.key, "consolidate_battlefields")
        self.assertIn("总结者", recommendation.role_hint)

    def test_teammate_speech_prefers_reinforcement(self):
        recommendation = self.selector.select(
            stage=DebateStage.FREE_DEBATE,
            role="我方辩手",
            transcript="我补充一点，我方刚才不是否认风险，而是说风险可治理。",
            speaker_identity="teammate",
            judge_reason_tag="fallback_teammate",
            strategy_context={
                "open_burdens": [],
                "challenge_targets": [],
                "support_targets": ["补强风险可治理"],
                "definitions_and_commitments": [],
                "recent_unanswered_claims": [],
            },
        )
        self.assertEqual(recommendation.primary.key, "reinforce_allies")

    def test_opening_first_speaker_gets_role_specific_hint(self):
        recommendation = self.selector.select(
            stage=DebateStage.OPENING,
            role=DebaterRole.FIRST,
            transcript="我方今天先界定讨论标准。",
            speaker_identity="opponent",
            judge_reason_tag="fallback_default",
            strategy_context={
                "open_burdens": [],
                "challenge_targets": [],
                "support_targets": [],
                "definitions_and_commitments": [],
                "recent_unanswered_claims": [],
            },
        )
        self.assertIn("立论者", recommendation.role_hint)


class DebateStrategyMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_strategy_trace_stays_compact_and_visible(self):
        memory = DebateMemory(topic="人工智能的发展利大于弊", our_side="正方")
        await memory.record_strategy_trace(
            stage="FREE_DEBATE",
            primary_strategy="抓承诺",
            target_issue="追打对方刚承认的比较标准",
            rationale="对方已暴露标准，可持续追击",
            commitment_or_focus="对方承认风险可治理",
        )

        context = await memory.build_generation_context(
            static_brief="system prompt",
            reserved_completion_tokens=256,
        )
        self.assertIn("策略轨迹", context.cacheable_memory)
        self.assertIn("抓承诺", context.cacheable_memory)

        export = memory.export_markdown()
        self.assertIn("策略轨迹", export)
        self.assertIn("对方承认风险可治理", export)
