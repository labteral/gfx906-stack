"""Regression tests for the standalone observer and the public 131 reconciliation."""
import csv
import os
import unittest
from unittest.mock import patch

from maya_stream144 import StreamTiming, begin


class CaptureTests(unittest.TestCase):
    def test_exact_opt_in(self):
        with patch.dict(os.environ):
            os.environ.pop("MAYA_STREAM144", None)
            self.assertIsNone(begin())
            for value in ("0", "", "11", "true", "1 "):
                os.environ["MAYA_STREAM144"] = value
                self.assertIsNone(begin())
            os.environ["MAYA_STREAM144"] = "1"
            self.assertIsInstance(begin(), StreamTiming)
            self.assertIsNot(begin(), begin())

    def test_order_and_gap(self):
        p = StreamTiming()
        p.choice(0.1)  # Role only.
        p.choice(0.2, reasoning=True)
        p.choice(0.3, content=True)
        p.choice(0.4, tool=True, content=True)
        p.choice(0.6, tool=True)
        p.choice(0.7, finish=True)
        p.terminal(0.9, done=True)
        r = p.row(1, pause_end_s=1.42, next_start_s=1.5)
        self.assertEqual((r["payload_choices"], r["finish_choices"], r["done"]), (4, 1, 1))
        for field, seconds in dict(first_payload=0.2, first_text_or_tool=0.3, last_content=0.4,
                                   last_payload=0.6, last_content_to_finish=0.3,
                                   last_payload_to_finish=0.1, finish_to_terminal=0.2,
                                   terminal_to_close=0.1, finish_to_close=0.3,
                                   last_payload_to_close=0.4, gap=0.5, pause=0.42,
                                   after_pause_to_next=0.08).items():
            self.assertAlmostEqual(r[field + "_s"], seconds)
        self.assertTrue(all(type(v) in (float, int) for v in r.values()))

    def test_finish_in_same_choice_and_eof(self):
        p = StreamTiming()
        p.choice(0, content=True, finish=True)
        p.terminal(0, done=False)
        r = p.row(0)
        self.assertEqual(r["done"], 0)
        self.assertEqual(r["first_payload_s"], 0)
        self.assertEqual(r["last_content_to_finish_s"], 0)
        self.assertEqual(r["finish_to_close_s"], 0)
        self.assertIsNone(r["gap_s"])

    def test_non_text_and_no_finish(self):
        for kind in ("reasoning", "tool"):
            p = StreamTiming()
            p.choice(1, **{kind: True})
            p.terminal(2, done=True)
            r = p.row(3, next_start_s=3.1)
            self.assertEqual(r["first_text_or_tool_s"], 1 if kind == "tool" else None)
            self.assertEqual(r["last_payload_to_close_s"], 2)
            self.assertIsNone(r["last_content_s"])
            self.assertIsNone(r["finish_to_close_s"])
            self.assertAlmostEqual(r["gap_s"], 0.1)
            self.assertIsNone(r["after_pause_to_next_s"])

    def test_no_payload(self):
        p = StreamTiming()
        p.choice(1, finish=True)
        p.terminal(2, done=False)
        r = p.row(3, pause_end_s=3.4)
        self.assertIsNone(r["first_payload_s"])
        self.assertIsNone(r["last_payload_to_close_s"])
        self.assertEqual(r["finish_to_close_s"], 2)
        self.assertIsNone(r["after_pause_to_next_s"])

    def test_ambiguous_finish(self):
        for second in (False, True):
            p = StreamTiming()
            p.choice(1, finish=True)
            p.choice(2, content=True, finish=second)
            p.terminal(3, done=True)
            r = p.row(4)
            self.assertEqual(r["finish_choices"], 1 + second)
            self.assertEqual(r["last_finish_s"], 1 + second)
            self.assertIsNone(r["last_payload_to_finish_s"])
            self.assertIsNone(r["finish_to_close_s"])
            self.assertEqual(r["last_payload_to_close_s"], 2)

    def test_equal_timestamps_preserve_choice_order(self):
        for finish_first in (True, False):
            p = StreamTiming()
            p.choice(1, finish=finish_first, content=not finish_first)
            p.choice(1, finish=not finish_first, content=finish_first)
            p.terminal(1, done=True)
            r = p.row(2)
            self.assertEqual(r["last_content_to_finish_s"], None if finish_first else 0)
            self.assertEqual(r["last_payload_to_close_s"], 1)

    def test_invalid_marks_and_no_payload_input(self):
        p = StreamTiming()
        for bad in (float("nan"), float("inf"), -1, True):
            with self.assertRaises(ValueError):
                p.choice(bad)
        with self.assertRaises(TypeError):
            p.choice(1, content=object())
        with self.assertRaises(TypeError):
            p.terminal(1, done=1)
        p.choice(2, content=True)
        with self.assertRaises(ValueError):
            p.terminal(1, done=True)
        with self.assertRaises(ValueError):
            p.row(3)
        p.terminal(3, done=False)
        for action in (lambda: p.choice(4), lambda: p.terminal(4, done=True),
                       lambda: p.row(2), lambda: p.row(4, next_start_s=3),
                       lambda: p.row(4, pause_end_s=5, next_start_s=4)):
            with self.assertRaises(ValueError):
                action()


class PublicTests(unittest.TestCase):
    def test_time_budget(self):
        from maya_stream144_audit import reference
        a, b, failed = reference()
        for row in (a, b):
            total = float(row["task_s"])
            keep = sum(float(row[field]) for field in ("all_first_payload_s", "short_after_first_s",
                       "same_turn_s", "between_turn_s", "task_margins_s"))
            self.assertAlmostEqual(total, keep + float(row["timed_first_to_end_s"]), places=5)
            self.assertAlmostEqual(float(row["scenario30_task_s"]),
                                   keep + int(row["timed_after_first_tokens"]) / 30, places=5)
            self.assertLess(float(row["longest_three_first_s"]), float(row["all_first_payload_s"]))
            self.assertLess(int(row["longest_three_read"]), int(row["first_span_read"]))
        self.assertEqual(failed["scenario30_task_s"], "")

    def test_gap_partition_and_signed_differences(self):
        from maya_stream144_audit import OUT, reference
        rows = reference()
        with OUT.open(newline="") as src:
            self.assertEqual(rows, list(csv.DictReader(src)))
        self.assertEqual([sum(int(r[k]) for r in rows) for k in
                          ("requests", "timed", "resumed_timed", "same_turn_gaps", "turn_changes")],
                         [60, 58, 3, 46, 11])
        for r in rows:
            self.assertEqual(int(r["requests"]) - 1, int(r["same_turn_gaps"]) + int(r["turn_changes"]))
        self.assertEqual(rows[1]["resumed_residual_ms"], "")
        self.assertEqual(rows[2]["quality"], "fail")
        self.assertEqual(rows[2]["single_below_minus_1s"], "2")
        self.assertAlmostEqual(float(rows[2]["below_sum_ms"]), -7132.87)
        self.assertAlmostEqual(float(rows[2]["resumed_residual_ms"]), 40.40)


if __name__ == "__main__":
    unittest.main()
