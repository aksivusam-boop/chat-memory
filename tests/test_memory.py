import unittest

from chat_memory import (
    BufferMemory,
    SummaryMemory,
    TokenWindowMemory,
    WindowMemory,
)


def fill(mem, n):
    for i in range(n):
        mem.add("user" if i % 2 == 0 else "assistant", f"message {i}")


class TestBuffer(unittest.TestCase):
    def test_keeps_everything(self):
        mem = BufferMemory()
        fill(mem, 5)
        self.assertEqual(len(mem.messages()), 5)
        self.assertIsNone(mem.summary())


class TestWindow(unittest.TestCase):
    def test_keeps_last_n(self):
        mem = WindowMemory(max_turns=3)
        fill(mem, 10)
        msgs = mem.messages()
        self.assertEqual(len(msgs), 3)
        self.assertEqual(msgs[-1].content, "message 9")


class TestTokenWindow(unittest.TestCase):
    def test_respects_budget(self):
        mem = TokenWindowMemory(max_tokens=10)  # ~40 chars total
        for i in range(20):
            mem.add("user", "x" * 20)  # ~5 tokens each
        kept = mem.messages()
        # fits ~2 messages within budget, and always keeps at least the latest
        self.assertGreaterEqual(len(kept), 1)
        self.assertLessEqual(len(kept), 3)
        self.assertEqual(kept[-1].content, "x" * 20)


class TestSummary(unittest.TestCase):
    def test_summarizes_overflow_keeps_recent(self):
        mem = SummaryMemory(keep_recent=4)
        fill(mem, 10)
        self.assertEqual(len(mem.messages()), 4)
        summary = mem.summary()
        self.assertIsNotNone(summary)
        # the oldest message should live in the summary, not the verbatim window
        self.assertIn("message 0", summary)
        self.assertNotIn("message 0", " ".join(m.content for m in mem.messages()))

    def test_no_summary_before_overflow(self):
        mem = SummaryMemory(keep_recent=6)
        fill(mem, 4)
        self.assertIsNone(mem.summary())


if __name__ == "__main__":
    unittest.main()
