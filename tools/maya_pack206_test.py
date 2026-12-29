#!/usr/bin/env python3
"""Check DSpark readback accounting and invalidate incomplete audit logs."""
import csv
import sys
import unittest

sys.dont_write_bytecode = True
from maya_pack206 import coverage
from maya_pack206_counts import DATA, FIELDS, check, read


def tag(n,w,on=1,calls=None,size=None):
    if calls is None:
        calls = n if on else 2*n
    if size is None:
        size = 4*w if on else 44*n
    return f'ds4: pack206 on={on} stages={n} words={w} calls={calls} bytes={size}'


class DraftTest(unittest.TestCase):
    def test_control_and_trial(self):
        for on in (0,1):
            lines = ['other output',tag(1,1,on),tag(256,714,on),tag(512,1217,on)]
            self.assertEqual(coverage(lines,on),(512,1217))
            self.assertRaises(ValueError,coverage,lines,1-on)

    def test_bad_log(self):
        a,b = tag(1,1),tag(256,676)
        for lines in ([],[a],[b],[a,a,b],[a,b,b],[a,tag(512,1001)],
                      [a,b,tag(512,931)],[a,b,tag(512,1957)],[tag(1,2),b],[a,b+' x'],
                      [a,tag(256,676,calls=512)],[a,tag(256,676,size=676)],
                      [a,b,'ds4: pack206 draft readback mismatch']):
            with self.subTest(lines=lines):
                self.assertRaises(ValueError,coverage,lines,1)

    def test_stage_model(self):
        rows = read()
        totals = check(rows)
        self.assertEqual([totals['A1'][k] for k in FIELDS[3:]],
                         [3068,1918,7372,14744,7372,324368,78752,86080])
        self.assertEqual([totals['B1'][k] for k in FIELDS[3:]],
                         [3103,1934,7422,14844,7422,326568,78832,86380])
        for bad in [rows[:-1],rows[::-1],[*rows[:-1],rows[-2]]]:
            self.assertRaises(ValueError,check,bad)
        for k in FIELDS[1:]:
            self.assertRaises(ValueError,check,[{**rows[0],k:rows[0][k]+1},*rows[1:]])

    def test_build(self):
        with DATA.with_name('maya-linux.csv').open() as stream:
            control = next(csv.DictReader(stream))
        with DATA.with_name('maya-pack206-linux.csv').open() as stream:
            a,b = csv.DictReader(stream)
        self.assertEqual(a,control)
        self.assertEqual(b['arm'],'pack206')
        self.assertEqual(b['binary_sha256'],'6efbfa4cf0198ab9778cd4f70cac992b09c6ce1e8bb804397070d521460d6a1b')
        for k in ('hip_bytes','device_images','descriptors','iq_index'):
            self.assertEqual(a[k],b[k])
        self.assertEqual(int(b['binary_bytes'])-int(a['binary_bytes']),3200)


if __name__ == '__main__':
    unittest.main()
