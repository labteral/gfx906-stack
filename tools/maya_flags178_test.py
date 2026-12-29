#!/usr/bin/env python3
"""Check generation collisions and memory use with no compiler or device."""
import csv
from pathlib import Path
import unittest


class FlagsTest(unittest.TestCase):
    def test_complement(self):
        for bits in (8,16,32):
            mask = (1 << bits)-1
            half = 1 << (bits-1)
            for before, after in ((half-1,half), (half-64,half+63), (0,mask)):
                self.assertEqual(before, mask ^ after)
                self.assertEqual(mask ^ before, after)

    def test_stale(self):
        # Exhaust the smaller sequence space up to (and excluding) wrap.
        # An untouched channel is zero. A nonzero generation cannot have
        # published both outcomes for the same matrix.
        bad_old = bad_new = states = 0
        for seq in range(1,256):
            for ok in range(seq):
                bad_old += ok == (seq ^ 255)
                bad_old += ok != 0 and (ok ^ 255) == seq
                for fail in range(seq):
                    if fail == ok and ok:
                        continue
                    states += 1
                    bad_new += ok == seq or fail == seq
        self.assertEqual((bad_old,bad_new,states), (255,0,5527295))

    def test_extent(self):
        success = set(range(1,49))
        failure = {49+n for n in success}
        self.assertEqual(success | failure | {0,49}, set(range(98)))
        allocation = lambda n: (4*n+255) & ~255
        self.assertEqual(2*(allocation(98)-allocation(50)), 512)

    def test_link(self):
        data = Path(__file__).resolve().parents[1]/'docs/data'
        with (data/'maya-linux.csv').open() as stream:
            control = next(csv.DictReader(stream))
        with (data/'maya-flags178-linux.csv').open() as stream:
            a,b = csv.DictReader(stream)
        self.assertEqual(a, control)
        self.assertEqual(b['arm'], 'flags178')
        for key in ('device_images','descriptors','iq_index'):
            self.assertEqual(b[key], a[key])
        self.assertNotEqual(b['binary_sha256'], a['binary_sha256'])


if __name__ == '__main__':
    unittest.main()
