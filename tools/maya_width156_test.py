#!/usr/bin/env python3
"""Check timing reconciliation, truncation and confidence accounting without a model."""
import sys
import unittest

sys.dont_write_bytecode = True
from maya_width156_report import MARKER, PREFIX, report

# The first DSpark call misses at position 2. The second keeps both drafts.
EXAMPLE = [
    MARKER + "calls=4 windows=3 generated=7 offered=8 kept=4 decode_ms=121.500 "
             "draft_calls=2 draft_ms=1.200 verify_ms=2.500",
    PREFIX + "time 0 2 4 1 1 0 25.333333",
    PREFIX + "time 1 2 3 1 2 1 24.666667",
    PREFIX + "time 2 4 4 1 1 0 31.000000",
    PREFIX + "time 2 0 1 1 0 1 35.500000",
    PREFIX + "odds 1 9 2 2",
    PREFIX + "odds 2 6 1 0",
    PREFIX + "odds 2 9 1 1",
    PREFIX + "end 1 3 1 1",
]


class WidthTest(unittest.TestCase):
    def test_spans(self):
        times, odds = report(EXAMPLE + ['unrelated'] + EXAMPLE, 2)
        self.assertEqual(times[0, 2, 4], (2, 2, 0, 50666666))
        self.assertEqual(times[2, 0, 1], (2, 0, 2, 71000000))
        self.assertEqual(odds, {(1, 9): (4, 4), (2, 6): (2, 0), (2, 9): (2, 2)})
        self.assertRaises(ValueError, report, EXAMPLE, 2)
        self.assertRaises(ValueError, report, EXAMPLE + EXAMPLE, 1)

    def test_missing(self):
        for i in range(len(EXAMPLE)):
            with self.subTest(line=i):
                self.assertRaises(ValueError, report, EXAMPLE[:i]+EXAMPLE[i+1:], 1)
                self.assertRaises(ValueError, report, EXAMPLE[:i+1]+EXAMPLE[i:], 1)
        self.assertRaises(ValueError, report, [], 0)
        self.assertRaises(ValueError, report, EXAMPLE[:-1]+[PREFIX+"invalid"], 1)

    def test_accounting(self):
        for old, new in (('calls=4', 'calls=5'), ('windows=3', 'windows=4'), ('draft_calls=2', 'draft_calls=3'),
                         ('offered=8', 'offered=7'), ('kept=4', 'kept=5'), ('121.500', '116.499'),
                         ('31.000000', '0.000000'), ('31.000000', 'nan'), ('end 1 3 1 1', 'end 1 3 1 0'),
                         ('time 0 2 4', 'time 0 2 17'), ('time 2 0 1', 'time 2 2 1'),
                         ('time 0 2 4 1 1 0', 'time 0 2 4 1 1 1'), ('odds 1 9 2 2', 'odds 1 9 3 2'),
                         ('odds 2 6 1 0', 'odds 3 6 1 0'), ('odds 2 9 1 1', 'odds 2 9 1 0'),
                         ('odds 2 9 1 1', 'odds 2 9 0 0'), ('odds 1', 'odds 16')):
            with self.subTest(value=new):
                lines = [s.replace(old, new) for s in EXAMPLE]
                self.assertNotEqual(lines, EXAMPLE)
                self.assertRaises(ValueError, report, lines, 1)


if __name__ == '__main__':
    unittest.main()
