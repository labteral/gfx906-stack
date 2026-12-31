#!/usr/bin/env python3
"""Synthetic CLI output only. Exercise half-accepted windows and a clipped last commit."""
from pathlib import Path
import tempfile
import unittest

from qwen4_windows322 import check, compare, ids

TRACE = (b'0 2047 1 0000000000000001 10\n'
         b'1 2048 4 0000000000000002 20 21 22 23\n'
         b'2 2050 4 0000000000000003 30 31 32 33\n')
PROFILE = (b'speculation              3 rounds of 4, drafts accepted 4 of 6 (0.667), 2.33 tokens per round\n'
           b'follow                   1 of 6 emitted tokens differ from the argmax\n')
FOLLOW = ids(b'10, 20 21\n31 31 32\n')


class Windows(unittest.TestCase):
    def test_commits(self):
        self.assertEqual(check(TRACE, PROFILE, FOLLOW), (3, 4, 6, 1))
        self.assertEqual(check(TRACE, PROFILE.replace(b'4 of 6', b'3 of 6').replace(
            b'(0.667), 2.33', b'(0.500), 2.00'), FOLLOW), (3, 3, 6, 1))

    def test_bad_windows(self):
        for bad in (TRACE[:-1], TRACE.splitlines(keepends=True)[0], TRACE + TRACE,
                    TRACE.replace(b'0 2047', b'0 2046'), TRACE.replace(b'2 2050', b'3 2050'),
                    TRACE.replace(b'2 2050', b'2 2048'), TRACE.replace(b'2 2050', b'2 2053'),
                    TRACE.replace(b'2048 4', b'2048 1'), TRACE.replace(b' 22 ', b' '),
                    TRACE.replace(b' 22 ', b' 2147483648 '), TRACE.replace(b' 30 ', b' 31 '),
                    TRACE.replace(b'0000000000000003', b'3')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(bad, PROFILE, FOLLOW)

    def test_summaries(self):
        for bad in (b'', PROFILE + PROFILE, PROFILE.replace(b'3 rounds', b'4 rounds'),
                    PROFILE.replace(b'0.667', b'0.660'), PROFILE.replace(b'2.33', b'2.34'),
                    PROFILE.replace(b'4 of 6', b'2 of 6'), PROFILE.replace(b'4 of 6', b'5 of 6'),
                    PROFILE.replace(b'4 of 6', b'4 of 7'), PROFILE.replace(b'1 of 6', b'2 of 6'),
                    PROFILE.replace(b'1 of 6', b'1 of 5')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(TRACE, bad, FOLLOW)

    def test_independent_controls(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root) / str(i) for i in range(3)]
            for path in paths:
                path.mkdir()
                (path / 'windows').write_bytes(TRACE)
                (path / 'profile').write_bytes(PROFILE)
                (path / 'status').write_bytes(b'0\n')
            self.assertEqual(compare(paths, FOLLOW), (3, 4, 6, 1))
            with self.assertRaisesRegex(ValueError, 'independent'):
                compare([paths[0], paths[1], paths[0]], FOLLOW)
            for i, message in [(1, 'trial'), (2, 'controls')]:
                # A changed discarded argmax or residual can hide behind identical emitted text.
                for old, new in ((b' 23\n', b' 24\n'), (b'0000000000000001', b'00000000000000ff')):
                    (paths[i] / 'windows').write_bytes(TRACE.replace(old, new))
                    with self.assertRaisesRegex(ValueError, message):
                        compare(paths, FOLLOW)
                    (paths[i] / 'windows').write_bytes(TRACE)
            (paths[1] / 'status').write_bytes(b'1\n')
            with self.assertRaisesRegex(ValueError, 'unsuccessful'):
                compare(paths, FOLLOW)


if __name__ == '__main__':
    unittest.main()
