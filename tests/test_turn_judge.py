import os
import unittest

from debater_agent.agent_logic import DebaterAgent


class TurnJudgeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._old_key = os.environ.get("MINIMAX_API_KEY")
        os.environ["MINIMAX_API_KEY"] = ""

    def tearDown(self):
        if self._old_key is None:
            os.environ.pop("MINIMAX_API_KEY", None)
        else:
            os.environ["MINIMAX_API_KEY"] = self._old_key

    async def test_fallback_detects_teammate_support(self):
        agent = DebaterAgent(our_side="正方")
        result = await agent.judge_turn("我方刚才已经说明，正方的比较标准在长期公共利益。")
        self.assertEqual(result.speaker_identity, "teammate")
        self.assertFalse(result.speak)

    async def test_fallback_detects_opponent_challenge(self):
        agent = DebaterAgent(our_side="正方")
        result = await agent.judge_turn("请问你方凭什么证明这个因果关系成立？")
        self.assertEqual(result.speaker_identity, "opponent")
        self.assertTrue(result.speak)


if __name__ == "__main__":
    unittest.main()
