import unittest

from debater_agent.app import TurnAggregator


class TurnAggregatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_flush_joins_finalized_fragments_once(self):
        aggregator = TurnAggregator()

        await aggregator.append_final("第一句。")
        await aggregator.append_final("第二句。")
        await aggregator.append_final("第二句。")

        flushed = await aggregator.flush()
        self.assertEqual(flushed, "第一句。第二句。")

        flushed_again = await aggregator.flush()
        self.assertEqual(flushed_again, "")


if __name__ == "__main__":
    unittest.main()
