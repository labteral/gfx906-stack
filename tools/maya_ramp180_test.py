#!/usr/bin/env python3
"""Check shape, accounting, file directions and the fixed-limit references."""
import sys
import unittest

sys.dont_write_bytecode = True
from maya_ramp180 import aggregate,read,check


class ReplayTest(unittest.TestCase):
    def test_grid(self):
        rows = read()
        self.assertEqual(len(check(rows)),144)
        self.assertEqual(len(check([r for r in rows if r['group'] != 'B1-file'],False)),96)
        self.assertRaises(ValueError,check,rows[1:])
        self.assertRaises(ValueError,check,rows+[rows[0]])

    def test_corruption(self):
        rows = read()
        ref = next(i for i,r in enumerate(rows) if r['limit']=='16' and r['selector']=='match')
        for k,v in [('lower',1),('units20',0),('rows',3),('limit','9'),('files',0),('tokens',0),
                    ('kept',1000000),('lookups',100000),('rounds',-1),('mode','other')]:
            with self.subTest(key=k):
                self.assertRaises(ValueError,check,rows[:ref]+[{**rows[ref],k:v}]+rows[ref+1:])

    def test_pairing(self):
        row = ('case',3,15,'policy','control',6,2,1,2,2,0,68)
        other = ('case',3,0,'policy','control',6,2,1,3,2,0,76)
        a,b = aggregate([row,other])
        self.assertEqual((a['limit'],b['limit'],b['higher'],b['rows']), ('16','grow',1,7))
        self.assertRaises(ValueError,aggregate,[other])
        self.assertRaises(ValueError,aggregate,[row,other,other])
        self.assertRaises(ValueError,aggregate,[row,(*other[:5],8,*other[6:])])


if __name__ == '__main__':
    unittest.main()
