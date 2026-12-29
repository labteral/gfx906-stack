#!/usr/bin/env python3
"""Reject incomplete resident/arriving audits and mismatched offline records."""
import csv
import unittest

from maya_resident209 import coverage
from maya_resident209_counts import DATA, joint_bounds, read


def tag(on=1, n=300, eligible=99, dual=99, resident=74, pulled=101, paired=39):
    return (f'ds4: resident209 end on={on} visits={n} eligible={eligible} dual={dual} '
            f'resident={resident} pulled={pulled} paired={paired}')


class ResidentTest(unittest.TestCase):
    def test_intervals(self):
        off = tag(0, dual=0, resident=0, pulled=0, paired=0)
        self.assertEqual(coverage(['other', off], False), (300, 99, 0, 0, 0, 0))
        self.assertEqual(coverage([tag()], True), (300, 99, 99, 74, 101, 39))
        for lines in ([], [off], [tag(), tag()], [tag(n=255)], [tag(eligible=302)], [tag(dual=98)],
                      [tag(dual=100)], [tag(paired=0)], [tag(resident=38)], [tag(pulled=38)],
                      [tag(resident=3564)], [tag(), 'ds4: resident209 plan mismatch'],
                      ['ds4: resident209 incomplete launch, draining streams', tag()]):
            with self.assertRaises(ValueError):
                coverage(lines, True)
        with self.assertRaises(ValueError):
            coverage([tag(0, dual=0)], False)

    def test_histogram_limits(self):
        fields = ('empty', 'one', 'two', 'three', 'four_to_six', 'seven_plus')
        # One fully resident visit and two mixed visits, each with a single pull.
        b = dict.fromkeys(fields, 0)
        b.update(empty=3, layer_windows=3, pull_batches=2)
        limits = joint_bounds(4, b, 70, 70)
        self.assertEqual(limits['both_visits_lo'], 2)
        self.assertEqual(limits['resident_groups_in_both_lo'], 46)
        self.assertEqual(limits['resident_picks_in_both_hi'], 46)
        with self.assertRaises(ValueError):
            joint_bounds(4, b, 71, 71)

    def test_records(self):
        rows = read(DATA.with_name('maya-exact209.csv'))
        main, = [r for r in rows if (r['width_min'], r['width_max']) == ('4', '6')]
        self.assertEqual([int(main[k]) for k in ('visits', 'both_visits', 'resident_groups_in_both',
                                                 'device_groups_in_both')], [22680, 22658, 199154, 282724])
        bounds = read(DATA.with_name('maya-bounds209.csv'))
        self.assertEqual([(r['task'], r['samples']) for r in bounds if r['width'] == '4-6'],
                         [('A1', '351'), ('B1', '478')])

    def test_build(self):
        with DATA.with_name('maya-linux.csv').open() as stream:
            control = next(csv.DictReader(stream))
        a, b = read(DATA.with_name('maya-resident209-linux.csv'))
        self.assertEqual(a, control)
        self.assertEqual(b['arm'], 'resident209')
        self.assertEqual(b['binary_sha256'], '2986a2890da713c55766413f0b425b1d9e160f9139db7230dce9fe4e9a22649c')
        self.assertEqual([int(b[k])-int(a[k]) for k in ('device_images', 'descriptors', 'binary_bytes')],
                         [0, 1, 16840])


if __name__ == '__main__':
    unittest.main()
