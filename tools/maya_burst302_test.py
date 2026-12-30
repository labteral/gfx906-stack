"""Regression cases for grouped PCIe copies, flag prerequisites and static assembly."""
import csv
import unittest

from maya_burst302 import DATA, groups, schedule
from maya_linux import series_for


class BurstTest(unittest.TestCase):
    def test_wave_schedule(self):
        for size, before in ((2304000, 810), (3041280, 1050)):
            control, trial = zip(*schedule(size))
            self.assertEqual(len(control), 240)
            self.assertEqual([sum(v) for v in control], [sum(v) for v in trial])
            self.assertEqual(sum(sum(v) for v in trial) * 1024, size)
            self.assertEqual(sum(1 in v for v in control), 90)
            self.assertEqual(sum(map(len, control)), before)
            self.assertEqual(sum(map(len, trial)), 480)
            self.assertTrue(all(4 <= w <= 7 for v in trial for w in v))

    def test_assembly(self):
        offsets = (-2048, -1024, 0, 1024)
        src = ''.join(f'global_load_dwordx4 v[5:8], v[1:2], off offset:{n}\n' for n in offsets)
        dst = ''.join(f's_waitcnt vmcnt(3)\nglobal_store_dwordx4 v[3:4], v[5:8], off offset:{n}\n'
                      for n in offsets)
        self.assertEqual(groups(src + dst), [4])
        for bad in (src + dst.replace('vmcnt(3)', 'vmcnt(2)', 1), src + dst.replace('-2048', '0'),
                    src + dst[:dst.rindex('global_store')], src + 's_branch .L\n' + dst,
                    src + 's_waitcnt vmcnt(0)\n' + dst, src + '.L:\n' + dst):
            self.assertRaises(ValueError, groups, bad)

    def test_linked_arms(self):
        def read(name):
            with (DATA / f'maya-{name}-linux.csv').open() as f:
                return list(csv.DictReader(f))

        rows = read('burst302')
        self.assertEqual(rows[:2], read('flags178'))
        self.assertEqual([r['arm'] for r in rows], ['block', *series_for('burst302')])
        self.assertEqual(series_for('triple178'), ('flags178', 'triple178'))
        self.assertEqual(len({r['binary_sha256'] for r in rows}), 4)
        self.assertEqual({(r['device_images'], r['descriptors']) for r in rows}, {('33', '4172')})


if __name__ == '__main__':
    unittest.main()
