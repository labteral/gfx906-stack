#!/usr/bin/env python3
"""Check cumulative direct publication coverage without any logs or devices."""
import sys
import unittest

sys.dont_write_bytecode = True
from maya_inline174 import TIMEOUT, coverage


def marker(n, count, experts, late=0, on=1):
    return f'ds4: inline174 on={on} batches={n} eligible={count} experts={experts} late={late}'


class InlineTest(unittest.TestCase):
    def test_control_and_trial(self):
        for on in (0, 1):
            lines = ['other output', marker(1, 0, 0, 0, on), marker(256, 200, 400, 4*on, on),
                     marker(512, 201, 416, 5*on, on)]
            self.assertEqual(coverage(lines, on), (512, 201, 416, 5*on))
            self.assertRaises(ValueError, coverage, lines, 1-on)

    def test_reject(self):
        a, b = marker(1, 1, 4), marker(256, 17, 26, 1)
        for lines in ([], [a], [b], [a, a, b], [a, b, b], [a, b, marker(768, 17, 26, 1)],
                      [a, b, marker(512, 16, 26, 1)], [a, b, marker(512, 20, 28, 1)],
                      [a, b, marker(512, 17, 27, 1)], [a, b, marker(512, 19, 31, 4)],
                      [a, b, marker(512, 19, 45, 0)], [a, marker(256, 257, 512)],
                      [marker(1, 0, 0), marker(256, 0, 0)], [a, b+' extra'],
                      [a, marker(256, 256, 4096)], [a, b, TIMEOUT],
                      [a, 'ds4: PCIe lane: reading a streamed expert failed', b],
                      [a, 'ds4 landing: layer 5 MISMATCH', b], [a, 'ds4: rank131 table rejected', b]):
            with self.subTest(lines=lines):
                self.assertRaises(ValueError, coverage, lines, 1)
        self.assertRaises(ValueError, coverage, [marker(1, 0, 0, 0, 0), marker(256, 1, 2, 1, 0)], 0)


if __name__ == '__main__':
    unittest.main()
