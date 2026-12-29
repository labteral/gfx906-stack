#!/usr/bin/env python3
"""Check sum204 coverage, replay arithmetic, host timings and Linux link data."""
from collections import Counter
import csv
import sys
import unittest

sys.dont_write_bytecode = True
from maya_sum204 import coverage
from maya_sum204_counts import DATA, GROUPS, add, check, read
import maya_sum204_host as host


def tag(n,e,g,on=1):
    return f'ds4: sum204 on={on} batches={n} entries={e} groups={g}'


class SumTest(unittest.TestCase):
    def test_audit(self):
        for on in (0,1):
            lines = ['unrelated',tag(1,7,2,on),tag(256,2093,845,on),
                     'ds4: CPU flow check (iq): 256 calls, 0 differed',tag(512,4242,1683,on)]
            self.assertEqual(coverage(lines,on),(512,4242,1683))
            self.assertRaises(ValueError,coverage,lines,1-on)

    def test_reject(self):
        a,b = tag(1,7,2),tag(256,2093,845)
        for lines in ([],[a],[b],[a,a,b],[a,b,b],[a,b,tag(1024,8400,3360)],[a,b+' x'],
                      [tag(1,6,2),b],[tag(1,13,2),b],[a,tag(256,1791,800)],[a,tag(256,2100,511)],
                      [a,tag(256,2093,1533)],[a,b,tag(512,4242,1683,0)],
                      [a,b,'ds4: CPU flow check (iq): 256 calls, 1 differed'],
                      [a,b,'ds4: sum204 mismatch before publication']):
            with self.subTest(lines=lines):
                self.assertRaises(ValueError,coverage,lines,1)

    def test_groups(self):
        z = Counter()
        cpu = [1,2,3,12,13,14,15]
        add(z,3,list(range(18)),cpu)
        self.assertEqual(z,Counter(batches=1,slots=7,picks3=1,picks4=1,original=560,fused=160,
                                   buffer_bytes=286720))
        self.assertRaises(ValueError,add,z,3,list(range(18)),cpu+[15])
        self.assertRaises(ValueError,add,z,3,[1]+list(range(1,18)),cpu)

    def test_counts(self):
        rows = read()
        total = check(rows)
        self.assertEqual([total[k] for k in ('visits','batches','slots',*GROUPS,'original','fused','buffer_bytes')],
                         [65680,18821,182318,22656,26813,18893,8607,2501,404,14585440,6389920,7467745280])
        self.assertRaises(ValueError,check,rows[:-1])
        for key in rows[0]:
            v = 'other' if key=='down' else rows[0][key]+1
            self.assertRaises(ValueError,check,[{**rows[0],key:v},*rows[1:]])

    def test_host(self):
        rows = host.read()
        self.assertEqual(list(host.report(rows))[-1],'all,10.203,9.708,-2.96,-4.76,-1.86,371,720')
        for bad in (rows[:-1],rows[::-1],[*rows[:-1],rows[-2]],
                    [(*rows[0][:-1],0),*rows[1:]],[rows[0][:-1],*rows[1:]]):
            self.assertRaises(ValueError,host.validate,bad)
        self.assertEqual(host.stats([(1,19,2,7,0,100,50),(1,19,2,7,1,60,90)])[2:],(0,-50,50,1,2))

    def test_build(self):
        with DATA.with_name('maya-linux.csv').open() as stream:
            control = next(csv.DictReader(stream))
        with DATA.with_name('maya-sum204-linux.csv').open() as stream:
            a,b = csv.DictReader(stream)
        self.assertEqual(a,control)
        self.assertEqual(b['arm'],'sum204')
        self.assertEqual(b['binary_sha256'],'cd28e90d29e4d61eff8367300540864f927bc1da24c7455c390552f803ddb747')
        for k in ('hip_bytes','device_images','descriptors','iq_index'):
            self.assertEqual(a[k],b[k])
        self.assertEqual(int(b['binary_bytes'])-int(a['binary_bytes']),9136)


if __name__ == '__main__':
    unittest.main()
