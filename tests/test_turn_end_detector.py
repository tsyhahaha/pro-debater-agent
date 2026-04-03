import unittest

from debater_agent.agent_logic import DebateStage
from debater_agent.turn_end import DebateTurnEndDetector, TurnEndState


class DebateTurnEndDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = DebateTurnEndDetector()

    def test_opening_incomplete_enumerator_continues(self):
        decision = self.detector.classify_speech_final("第一，我们先看定义", DebateStage.OPENING)
        self.assertEqual(decision.state, TurnEndState.CONTINUE)

    def test_cross_exam_question_becomes_possible_end(self):
        decision = self.detector.classify_speech_final("请问你方到底如何证明这一点？", DebateStage.CROSS_EXAM)
        self.assertEqual(decision.state, TurnEndState.POSSIBLE_END)
        self.assertLessEqual(decision.grace_ms, 120)

    def test_moderator_handoff_confirms_immediately(self):
        decision = self.detector.classify_speech_final(
            "时间还剩二十秒，请正方三辩回应。",
            DebateStage.FREE_DEBATE,
        )
        self.assertEqual(decision.state, TurnEndState.CONFIRMED_END)

    def test_utterance_end_with_incomplete_tail_stays_possible(self):
        decision = self.detector.classify_utterance_end("因为人工智能提升效率，所以", DebateStage.OPENING)
        self.assertEqual(decision.state, TurnEndState.POSSIBLE_END)

    def test_utterance_end_with_complete_question_confirms(self):
        decision = self.detector.classify_utterance_end("你方到底如何证明这一点？", DebateStage.FREE_DEBATE)
        self.assertEqual(decision.state, TurnEndState.CONFIRMED_END)
