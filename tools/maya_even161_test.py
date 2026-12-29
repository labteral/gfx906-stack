#!/usr/bin/env python3
"""Exercise matched startup logs. Use synthetic values for all private machine details."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import maya_even161 as e
from maya_startup155_test import LAYERS, start


class Startup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.paths = [Path(temp.name)/name for name in ('before', 'trial', 'after')]
        self.base, self.even = e.replay()
        for i in range(3):
            self.write(i)

    def write(self, index, *, k=2, chunk=4096, copies=15611, draft=96*e.IQ2, active=None, skip=None):
        if active is None:
            active = int(index == 1)
        records = [f'synthetic run {index}', *start()]
        for i, n in enumerate(self.even if active else self.base):
            if skip == i:
                continue
            records.append(f'ds4: even161 layer={i} unit={e.UNITS[i]} before={self.base[i]} '
                           f'after={n} slots={n+2} main={n+2-k}')
        records.append(f'ds4: even161 active={active} moved={56*active} k_before={k} k_after={k} '
                       f'tail_bytes={k*e.STEP} chunk={chunk} ram_copies={copies} draft_bytes={draft} '
                       f'recent_bytes_before={e.RECENT} recent_bytes_after={e.RECENT} '
                       f'trunk_bytes_before={e.TRUNK} trunk_bytes_after={e.TRUNK}')
        self.paths[index].write_text('\n'.join(records + LAYERS) + '\n')

    def test_matched(self):
        e.compare(self.paths, self.base, self.even)

    def test_changed_budget_or_arm(self):
        for opts in (dict(k=1), dict(chunk=2048), dict(copies=15610), dict(draft=96*e.IQ1),
                     dict(active=0), dict(skip=17)):
            with self.subTest(opts=opts):
                self.write(1, **opts)
                with self.assertRaises(ValueError):
                    e.compare(self.paths, self.base, self.even)

    def test_reused_or_missing_control(self):
        with self.assertRaises(ValueError):
            e.compare([*self.paths[:2], self.paths[0]], self.base, self.even)
        self.paths[2].write_text('\n'.join(start()+LAYERS)+'\n')
        with self.assertRaises(ValueError):
            e.compare(self.paths, self.base, self.even)

    def test_wrong_order(self):
        for records in ([e.READY], [b'ds4: even161 active=1\n', e.READY]):
            with self.assertRaises(ValueError):
                e.coverage(records, 'active', self.base, self.even)


if __name__ == '__main__':
    unittest.main()
