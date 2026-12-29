#!/usr/bin/env python3
"""Check host replay accounting, linked CLI inventory and mask audit acceptance."""
import contextlib
import csv
import io
import sys
import unittest

sys.dont_write_bytecode = True
from maya_mask208 import HOST, coverage, time_checks


def tag(n, h, on=1):
    return f'ds4: mask208 on={on} checks={n} protected={h}'


class MaskTest(unittest.TestCase):
    def test_control_and_trial(self):
        for on in (0, 1):
            lines = ['other output', tag(1, 0, on), tag(65536, 64000, on), tag(131072, 64409, on)]
            self.assertEqual(coverage(lines, on), (131072, 64409))

    def test_bad_evidence(self):
        a, b = tag(1, 1), tag(65536, 30017)
        for lines in ([], [a], [b], [a, b, b], [a, b, tag(196608, 40000)], [a, tag(65536, 5, 0)],
                      [a, tag(65536, 0)], [a, b, tag(131072, 30016)], [a, b, tag(131072, 100000)],
                      [tag(1, 2), b], [a, b+' extra'], [a, b, 'ds4: mask208 protection mismatch']):
            with self.assertRaises(ValueError):
                coverage(lines, 1)

    def test_work(self):
        with HOST.open() as stream:
            rows = list(csv.DictReader(stream))
        with contextlib.redirect_stderr(io.StringIO()):
            time_checks(rows)
        for key in ('round', 'position', 'policy', 'windows', 'rows', 'host', 'pulls',
                    'admissions', 'cpu_picks', 'wall_ns', 'cpu_ns'):
            broken = [r.copy() for r in rows]
            broken[13][key] = '0' if key in ('wall_ns', 'cpu_ns') else '40000000'
            with self.assertRaises(ValueError):
                time_checks(broken)
        with self.assertRaises(ValueError):
            time_checks(rows[1:])

    def test_build(self):
        with HOST.with_name('maya-linux.csv').open() as stream:
            control = next(csv.DictReader(stream))
        with HOST.with_name('maya-mask208-linux.csv').open() as stream:
            a, b = csv.DictReader(stream)
        self.assertEqual(a, control)
        self.assertEqual(b['arm'], 'mask208')
        self.assertEqual(b['binary_sha256'], 'bb8bf4d8367052ed65d478b8fad9bf4655d772a543eed81837e1ddc15aab1267')
        for k in ('hip_bytes', 'device_images', 'descriptors', 'iq_index'):
            self.assertEqual(a[k], b[k])
        self.assertEqual(int(b['binary_bytes'])-int(a['binary_bytes']), 1312)


if __name__ == '__main__':
    unittest.main()
