#!/usr/bin/env python3
"""Check pairing audits, shape counts and the independent Linux build."""
import csv
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
from maya_pair179 import coverage
from maya_pair179_counts import check, read


def tag(n,e,on=1,saved=None):
    if saved is None:
        saved = on*40*(e-n)
    return f'ds4: pair179 on={on} batches={n} entries={e} saved={saved}'


class PairTest(unittest.TestCase):
    def test_control_and_trial(self):
        flow = 'ds4: CPU flow check (iq): 256 calls, 0 differed'
        for on in (0,1):
            lines = ['other output',tag(1,7,on),tag(256,2093,on),flow]
            self.assertEqual(coverage(lines,on,True), (256,2093,on*73480))
            self.assertRaises(ValueError,coverage,lines,1-on)
            self.assertRaises(ValueError,coverage,lines[:-1],on,True)
            self.assertRaises(ValueError,coverage,[*lines,flow],on)

    def test_malformed(self):
        a,b = tag(1,7),tag(256,2054)
        for lines in ([],[a],[b],[a,a,b],[a,b,b],[a,b,tag(768,6144)],[a,b+' x'],[tag(1,6),b],
                      [a,tag(256,1791)],[a,tag(256,7+128*255+1)],[a,tag(256,2054,1,1)],
                      [a,tag(256,2054,0)],[a,b,'ds4: CPU flow check (iq): 17 calls, 1 differed']):
            with self.subTest(lines=lines):
                self.assertRaises(ValueError,coverage,lines,1)

    def test_counts(self):
        rows = read()
        total = check(rows)
        self.assertEqual([total[k] for k in ('visits','seven_plus','singleton_seven','experts','original','removed')],
                         [72600,21597,19774,201340,48279933,7262640])
        self.assertRaises(ValueError,check,rows[:-1])
        for key in ('down','width','visits','seven_plus','singleton_seven','experts','original','removed'):
            self.assertRaises(ValueError,check,[{**rows[0],key:1 if key != 'width' else 2}, *rows[1:]])

    def test_build(self):
        data = Path(__file__).resolve().parents[1]/'docs/data'
        with (data/'maya-linux.csv').open() as stream:
            control = next(csv.DictReader(stream))
        with (data/'maya-pair179-linux.csv').open() as stream:
            a,b = csv.DictReader(stream)
        self.assertEqual(a,control)
        self.assertEqual(b['arm'],'pair179')
        for k in ('hip_bytes','device_images','descriptors','iq_index'):
            self.assertEqual(a[k],b[k])
        self.assertEqual(int(b['binary_bytes'])-int(a['binary_bytes']),4304)


if __name__ == '__main__':
    unittest.main()
