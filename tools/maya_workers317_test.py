#!/usr/bin/env python3
"""Check matched worker comparisons without relying on real scheduling delays."""
import csv
import io
import os
from pathlib import Path
import subprocess as sp
import tempfile
import unittest

from maya_workers317 import parse, report


class Workers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / 'fixture'
        sp.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror', '-pthread',
                Path(__file__).with_suffix('.cpp'), '-o', cls.exe], check=True)

    def lines(self, mode):
        return sp.run([self.exe, mode], capture_output=True, check=True, text=True).stderr.splitlines()

    def table(self, mode):
        s, rows = parse(self.lines(mode))
        stream = io.StringIO()
        report(s, rows, 'A1', stream)
        return list(csv.DictReader(stream.getvalue().splitlines()))

    def test_matched_peers(self):
        for mode, repeats, peers in (('same', 4, 0), ('swap', 0, 4), ('absent', 1, 0)):
            s, rows = parse(self.lines(mode))
            self.assertEqual((s.batches, s.near, s.caller_visits), (2, 1, 2))
            for r in rows:
                self.assertEqual((r.exposed, r.peers, r.service), (2, 2, 2))
                self.assertEqual((r.matched, r.repeats, r.background), (1, repeats, peers))
                self.assertEqual(r.pairs, 1 if mode == 'absent' else 4)
                self.assertEqual((r.absent, r.peer_absent), (1, 1) if mode == 'absent' else (0, 0))
            out = self.table(mode)
            self.assertEqual(out[0]['repeat_pct'], '0.000000' if mode == 'swap' else '100.000000')
            self.assertEqual(out[1]['peer_pct'], '100.000000' if mode == 'swap' else '0.000000')
            self.assertEqual(out[2]['margin_ms'], '0.001000' if mode == 'swap' else '0.002000')

    def test_boundaries(self):
        self.assertEqual([r['slow'] for r in self.table('cutoffs')], ['5', '3', '1'])
        for r in self.table('far'):
            self.assertEqual((r['near'], r['pairs'], r['repeat_pct'], r['peer_pct']), ('0', '0', '', ''))
        for r in self.table('all'):
            self.assertEqual((r['near'], r['exposed'], r['pairs'], r['repeat_pct']), ('1', '4', '0', ''))

    def test_invalid(self):
        lines = self.lines('same')
        for bad in (self.lines('invalid'), self.lines('partial'), self.lines('tickets'), lines + lines,
                    lines[:-1], lines[1:], lines[:1] + lines[2:4] + lines[1:2] + lines[-1:],
                    lines[:-1] + ['workers317_end 0']):
            with self.assertRaises(ValueError):
                parse(bad)
        for pos in (1, 2, 3, 5, 6, 9, 10, 11, 12, 13):
            row = lines[1].split()
            row[pos] = '999999999'
            with self.assertRaises(ValueError):
                parse(lines[:1] + [' '.join(row)] + lines[2:])


if __name__ == '__main__':
    unittest.main()
