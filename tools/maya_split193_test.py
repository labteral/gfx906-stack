#!/usr/bin/env python3
"""Reject audit logs with launches but no completed down transfers."""
import unittest

from maya_split193 import coverage


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.trial = 'ds4: split193 end on=1 visits=81 eligible=19 split=19 copied=16 matrices=30'
        self.base = 'ds4: split193 end on=0 visits=91 eligible=15 split=0 copied=0 matrices=0'

    def test_receipts(self):
        self.assertEqual(coverage(['other row', self.trial+'\n'], True), (81,19,19,16,30))
        self.assertEqual(coverage([self.base], False), (91,15,0,0,0))

    def test_counters(self):
        for old, new in [('eligible=19','eligible=0'), ('visits=81','visits=18'),
                         ('split=19','split=18'), ('copied=16','copied=20'),
                         ('matrices=30','matrices=257'), ('matrices=30','matrices=15'),
                         ('copied=16 matrices=30','copied=0 matrices=0'), ('matrices=30','matrices=-1')]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                coverage([self.trial.replace(old,new)], True)
        with self.assertRaises(ValueError):
            coverage([self.base.replace('matrices=0','matrices=1')], False)

    def test_launch_failures(self):
        for diagnostic in ('glm_fast moe_win_group: invalid argument', 'ds4 gguf win_experts_combine: failed',
                           'gguf win_experts failed', 'split193 grouping failed', 'model state invalid, reload required',
                           'ds4: split193 stream drain failed, stopping pilot',
                           'stderr: ds4: split193 incomplete launch, draining streams'):
            for enabled, audit in ((False, self.base), (True, self.trial)):
                with self.subTest(diagnostic=diagnostic, enabled=enabled), self.assertRaises(ValueError):
                    coverage([audit, diagnostic], enabled)

    def test_invalid_runs(self):
        for rows in ([], [self.base], [self.trial,self.trial], [self.trial+' truncated'],
                     [self.trial,'ds4: split193 incomplete launch, draining streams'],
                     ['ds4: PCIe lane: the device timed out',self.trial],
                     ['ds4 landing: MISMATCH',self.trial],
                     ['ds4: rank131 table rejected',self.trial],
                     ['ds4: PCIe lane: reading a streamed expert failed',self.trial]):
            with self.assertRaises(ValueError):
                coverage(rows, True)


if __name__ == '__main__':
    unittest.main()
