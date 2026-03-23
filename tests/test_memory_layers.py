import unittest

from debater_agent.memory import ContextPressure, DebateMemory


class DebateMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_layered_memory_builds_prompt_sections(self):
        memory = DebateMemory(topic="人工智能的发展利大于弊", our_side="正方")

        for idx in range(8):
            await memory.add_turn(
                speaker="反方" if idx % 2 == 0 else "正方三辩",
                speaker_side="opponent" if idx % 2 == 0 else "our",
                speaker_kind="opponent" if idx % 2 == 0 else "agent",
                speaker_role="" if idx % 2 == 0 else "三辩",
                role="对方发言" if idx % 2 == 0 else "三辩",
                stage="FREE_DEBATE",
                text=f"第 {idx} 轮发言内容",
            )

        turns, summaries = await memory.get_compaction_candidates(ContextPressure.SOFT)
        self.assertTrue(turns)
        self.assertFalse(summaries)

        source_turn_ids = [turn.turn_id for turn in turns]
        await memory.absorb_turn_summary(
            source_turn_ids=source_turn_ids,
            payload={
                "title": "自由辩早期交锋",
                "stage": "FREE_DEBATE",
                "summary": "双方围绕定义与因果展开争执。",
                "open_burdens": ["对方尚未证明因果链成立"],
                "our_supported_points": ["我方需要补强长期收益"],
                "opponent_unanswered_points": ["对方回避外部性"],
                "challenge_targets": ["对方把相关性偷换成因果"],
                "support_targets": ["我方长期收益论"],
                "definitions_and_commitments": ["对方承认效率优先"],
                "evidence_introduced": ["对方引用了单个案例"],
                "source_turn_ids": source_turn_ids,
                "ledger_updates": [
                    {
                        "speaker": "反方",
                        "claim": "AI 会系统性削弱就业",
                        "data": "单个行业案例",
                        "warrant": "技术替代一定导致总体失业",
                        "rebuttal_point": "以偏概全",
                        "source_turn_ids": source_turn_ids,
                        "stage": "FREE_DEBATE",
                    }
                ],
            },
        )

        context = await memory.build_generation_context(
            static_brief="system prompt",
            reserved_completion_tokens=256,
        )

        self.assertIn("历史摘要", context.cacheable_memory)
        self.assertIn("论点账本", context.cacheable_memory)
        self.assertIn("近期逐字原文", context.working_set)
        self.assertIn("当前焦点", context.focus_block)
        self.assertLess(len(memory.working_turns), 8)

        export = memory.export_markdown()
        self.assertIn("四层记忆", export)
        self.assertIn("AI 会系统性削弱就业", export)


if __name__ == "__main__":
    unittest.main()
