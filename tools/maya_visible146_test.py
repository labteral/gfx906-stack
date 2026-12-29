"""Offline tests using synthetic JSON and published numeric data only."""
import contextlib
import csv
from decimal import Decimal as D
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import maya_visible146 as m


class ImportTests(unittest.TestCase):
    row = dict(turn="2", prompt="40", output="9", ttft_ms="1000.000", reused="20")
    window = dict(start_s="0", first_s="1", end_s="3")
    record = dict(user_turn=1, prompt=40, out=9, wait_s=1, wait_text_s=2, total_s=3)

    def one(self, **updates):
        source = io.StringIO(json.dumps({"req": [dict(self.record, **updates)]}))
        return m.extract(source, [self.row], [self.window])[0]

    def test_selective_import_and_half_microsecond(self):
        for wait in (0.9999995, 1, 1.0000005):
            self.assertEqual(self.one(wait_s=wait, reused=39, unrelated=["ignored"]), (1, 2, 3))
        for wait in (0.999999499, 1.000000501):
            with self.assertRaises(ValueError):
                self.one(wait_s=wait)

    def test_wrong_session_or_request(self):
        other = dict(self.record, user_turn=2, prompt=41)
        rows = [self.row, dict(self.row, turn="3", prompt="41")]
        for records in ([other, self.record], [self.record], [self.record, self.record]):
            with self.assertRaises(ValueError):
                m.extract(io.StringIO(json.dumps({"req": records})), rows, [self.window] * 2)
        for key in ("user_turn", "prompt", "out"):
            with self.assertRaises(ValueError):
                self.one(**{key: self.record[key] + 1})

    def test_invalid_missing_and_fallback(self):
        for key in self.record:
            bad = {k: v for k, v in self.record.items() if k != key}
            with self.assertRaises(ValueError):
                m.extract(io.StringIO(json.dumps({"req": [bad]})), [self.row], [self.window])
        for bad in (None, "2", True, float("nan"), float("inf"), -1, 0.9, 3, 3.1, 2.9999999):
            with self.assertRaises(ValueError):
                self.one(wait_text_s=bad)
        with self.assertRaises(ValueError):
            self.one(user_turn=True)

    def test_rounded_windows_share_one_origin(self):
        self.one(total_s=3.000009)
        with self.assertRaises(ValueError):
            self.one(total_s=3.000011)
        # Each duration separately fits the start tolerance, but they require disjoint starts.
        with self.assertRaises(ValueError):
            m.check((D(1), D(2), D(3)), self.row,
                    dict(self.window, first_s="1.000009", end_s="2.999991"), False)

    def test_zero_width_and_sensor_coverage(self):
        samples = [(i / 4, 100) for i in range(13)]
        self.assertEqual(m.partition(samples, self.window, self.one(wait_text_s=1)), (0, 200))
        self.assertEqual(m.partition(samples, self.window, self.one()), (100, 100))
        with self.assertRaises(ValueError):
            m.partition(samples[:-1], self.window, self.one())
        with self.assertRaises(ValueError):
            m.partition(samples[:5] + samples[7:], self.window, self.one())


class PublicTests(unittest.TestCase):
    def test_public_and_optional_import(self):
        table, groups = m.audit()
        self.assertEqual(table, m.OUT.read_text())
        self.assertEqual([r["same"] for r in groups], [0, 0, 2])
        self.assertEqual([r["quality"] for r in groups], ["pass", "pass", "fail"])
        self.assertEqual([round(float(r["median_text_or_tool_s"]), 3) for r in groups],
                         [17.724, 11.312, 9.489])
        for r in groups:
            self.assertEqual(r["payload_s"] + r["extra_s"], r["text_or_tool_s"])
            self.assertAlmostEqual(r["payload_wh"] + r["extra_wh"], r["text_or_tool_wh"])
            self.assertTrue(0 < r["extra_pct_of_after_payload"] < 100)
        with tempfile.TemporaryDirectory() as name:
            paths = []
            marks = iter(m.read_public(io.StringIO(table)))
            with (m.DATA / "maya-resume.csv").open() as src:
                ledger = [r for r in csv.DictReader(src) if r["run"] == "131"]
            for task, arm, count in m.GROUPS:
                records = []
                for r in ledger:
                    if (r["task"], r["arm"]) != (task, arm):
                        continue
                    # A continuation can return a different reuse count from the initial span.
                    reused = int(r["prompt"]) - 1 if int(r["generated2"]) else int(r["reused"])
                    records.append(dict(user_turn=int(r["turn"]) - 1, prompt=int(r["prompt"]),
                                        out=int(r["output"]), reused=reused, unrelated="ignored",
                                        **dict(zip(m.FIELDS, map(float, next(marks))))))
                self.assertEqual(len(records), count)
                path = Path(name) / str(count)
                path.write_text(json.dumps({"req": records}))
                paths.append(path)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                m.main(["--import-json", *paths])
            self.assertEqual(output.getvalue(), table)
            malformed = Path(name) / "malformed"
            malformed.write_text("invalid input")
            for files in (paths[::-1], paths[:-1], [*paths[:2], malformed], [*paths[:2], Path(name) / "missing"]):
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    with self.assertRaises(SystemExit) as failure:
                        m.main(["--import-json", *files])
                self.assertEqual(stream.getvalue(), "")
                self.assertNotIn(name, str(failure.exception))
                self.assertNotIn("invalid input", str(failure.exception))

    def test_missing_extra_and_swapped_public_marks(self):
        lines = m.OUT.read_text().splitlines(keepends=True)
        for invalid in (lines[:-1], lines + lines[-1:], [lines[0] + "1,2,3\n"] + lines[2:]):
            with self.assertRaises(ValueError):
                m.read_public(io.StringIO("".join(invalid)))
        marks = m.read_public(io.StringIO("".join(lines)))
        # Even two plausible middle marks cannot be transposed without detection.
        i, j = next((i, j) for i, (a, b, c) in enumerate(marks)
                    for j, (d, e, f) in enumerate(marks) if b != e and a < e < c and d < b < f)
        a, b, c = marks[i]
        d, e, f = marks[j]
        marks[i], marks[j] = (a, e, c), (d, b, f)
        with patch.object(m, "read_public", return_value=marks), self.assertRaises(ValueError):
            m.audit()


if __name__ == "__main__":
    unittest.main()
