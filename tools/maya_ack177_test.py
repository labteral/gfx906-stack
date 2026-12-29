#!/usr/bin/env python3
"""Check partial, stale and mixed copy-mode audit records."""
import csv
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
from maya_ack177 import coverage
from maya_startup155 import TIMEOUT


def marker(n, count, on=1):
    return f'ds4: ack177 on={on} launches={n} selected={count}'


class AckTest(unittest.TestCase):
    def test_select(self):
        for on in (0, 1):
            lines = ['other output', marker(1, 0, on), marker(256, 193*on, on)+'\n', marker(512, 449*on, on)]
            self.assertEqual(coverage(lines, on), (512, 449*on))
            self.assertRaises(ValueError, coverage, lines, 1-on)

    def test_reject(self):
        a,b = marker(1, 1), marker(256, 155)
        for lines in ([], [a], [b], [a,a,b], [a,b,b], [a,b,marker(768, 180)], [a,b,marker(512, 154)],
                      [a,b,marker(512, 412)], [a,b+' extra'], [a,marker(256, 257)],
                      [a,marker(256, 155, 0)], [marker(1, 0), marker(256, 0)], [a,b,TIMEOUT],
                      [a,b,marker(512, '1'*16)], [a,b,'ds4 landing: layer 1 MISMATCH'],
                      [a,'ds4: PCIe lane: reading a streamed expert failed',b], [a,b,'ds4: rank131 table rejected']):
            with self.subTest(lines=lines):
                self.assertRaises(ValueError, coverage, lines, 1)
        self.assertRaises(ValueError, coverage, [marker(1, 0, 0), marker(256, 1, 0)], 0)

    def test_linux(self):
        data = Path(__file__).resolve().parents[1]/'docs/data'
        with (data/'maya-linux.csv').open() as stream:
            control = next(csv.DictReader(stream))
        with (data/'maya-ack177-linux.csv').open() as stream:
            a,b = csv.DictReader(stream)
        self.assertEqual(a, control)
        self.assertEqual(b['arm'], 'ack177')
        self.assertNotEqual(a['binary_sha256'], b['binary_sha256'])
        self.assertEqual((int(b['device_images']), int(b['descriptors'])), (33,4172))
        self.assertEqual(int(b['binary_bytes'])-int(a['binary_bytes']), 4536)


if __name__ == '__main__':
    unittest.main()
