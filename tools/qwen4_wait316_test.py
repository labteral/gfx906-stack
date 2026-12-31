#!/usr/bin/env python3
"""Exercise the gated recorder and independent width check with synthetic stamps."""
import csv
import io
import os
from pathlib import Path
import subprocess as sp
import tempfile
import unittest

from qwen4_wait316 import parse, report, verify_profile


class Capture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / 'fixture'
        source = Path(__file__).resolve().with_suffix('.cpp')
        cmd = [os.getenv('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror', '-pedantic']
        if os.getenv('WAIT316_SANITIZE') == '1':
            cmd += ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all']
        sp.run([*cmd, str(source), '-o', str(cls.exe)], check=True)

    def capture(self, mode, rate=25000, switch='1'):
        env = dict(os.environ, STRATA_TEST_WAIT316=switch)
        p = sp.run([str(self.exe), mode, str(rate)], capture_output=True, check=True, text=True, env=env)
        return p.stderr.splitlines(), p.stdout.splitlines()

    def test_scopes_and_boundaries(self):
        for mode in ('host', 'hits'):
            for rate in (25000, 25001, 100000):
                with self.subTest(mode=mode, rate=rate):
                    lines, profile = self.capture(mode, rate)
                    khz, rows = parse(lines)
                    self.assertEqual((rate, len(rows)), (khz, 160))
                    verify_profile(profile, rows)
                    for detailed in (False, True):
                        output = io.StringIO()
                        report(khz, rows, detailed, output)
                        batch = list(csv.DictReader(output.getvalue().splitlines()))
                        self.assertEqual({r['path'] for r in batch}, {mode})
                        self.assertEqual({r['width'] for r in batch}, {'1', '4'})
                        names = {'response'} if mode == 'hits' else {'response', 'plan', 'stage'}
                        self.assertEqual({r['interval'] for r in batch}, names)
                        response = [r for r in batch if r['interval'] == 'response']
                        if detailed:
                            self.assertEqual(len(response), 80)
                        for kind, n, one, four in (('GDN', 120, 8, 0), ('QSA', 40, 8, 8)):
                            subset = [r for r in response if r['kind'] == kind]
                            self.assertEqual([sum(int(r[key]) for r in subset)
                                              for key in ('visits', 'ge1_count', 'ge4_count')], [n, one, four])
                        self.assertEqual(sum(int(r['ge4_count']) for r in response if r['cpu_experts'] == '0'), 4)
                        self.assertTrue(all(bool(r['mean_pool_on_ge1_ms']) == (int(r['ge1_count']) > 0)
                                            for r in response))

    def test_inactive_and_failed(self):
        for value in ('0', 'true', '11', ''):
            self.assertEqual(self.capture('off', switch=value), ([], []))
        for mode in ('nested', 'unsupported', 'missing', 'abandoned', 'overflow', 'no-plan', 'hit-pull',
                     'stale-slot', 'backward', 'bad-unit', 'no-stamp', 'stale-window', 'truncated', 'short', 'copy'):
            with self.subTest(mode=mode):
                lines, _ = self.capture(mode)
                self.assertEqual(lines[-1], 'wait316_invalid')
                with self.assertRaises(ValueError):
                    parse(lines)

    def test_reject_incomplete_or_mixed_sessions(self):
        lines, profile = self.capture('host')
        _, rows = parse(lines)
        for bad in (lines[1:], lines[:-1], lines + lines, lines[:3] + lines[4:],
                    lines[:-1] + ['wait316_end 5'], ['wait316_begin 0'] + lines[1:]):
            with self.assertRaises(ValueError):
                parse(bad)
        for column, value in ((1, '3'), (2, '0'), (3, '4'), (4, '1'), (5, '8'), (6, '-1'),
                              (7, str(2**64)), (8, '1'), (9, 'bad'), (10, '99999999'), (11, '99999999')):
            fields = lines[2].split()
            fields[column] = value
            with self.assertRaises(ValueError):
                parse(lines[:2] + [' '.join(fields)] + lines[3:])
        for bad in (profile[1:], profile[:-1], profile * 2, profile + profile[-1:],
                    [s.replace('(n=2)', '(n=1)') for s in profile],
                    [s.replace('waitCPU', 'unknown') for s in profile],
                    [s.replace('waitA 0.120', 'waitA 0.121') for s in profile],
                    [s.replace('waitB 0.080', 'waitB 0.079') for s in profile]):
            with self.assertRaises(ValueError):
                verify_profile(bad, rows)


if __name__ == '__main__':
    unittest.main()
