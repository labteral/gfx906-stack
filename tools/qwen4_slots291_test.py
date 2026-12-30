#!/usr/bin/env python3
"""Check bounds against integer histograms without assuming expert independence."""
from fractions import Fraction
import unittest

import qwen4_slots291 as slots
import qwen4_batch298 as batch


class SlotsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = slots.recorded()[1]
        cls.batch = batch.recorded()[1]

    def test_histograms(self):
        checked = 0
        for width in range(1,5):
            for fours in range(9 if width==4 else 1):
                for threes in range(9 if width>=3 else 1):
                    for twos in range(17 if width>=2 else 1):
                        ones = 8*width-2*twos-3*threes-4*fours
                        shape = ones,twos,threes,fours
                        if ones<0 or sum(shape)<8:
                            continue
                        before,after = (sum(r['instructions']*n for r,n in zip(self.rows[k:k+4],shape))
                                        for k in (0,4))
                        lo,hi,a,b = slots.bounds(self.rows,width,sum(shape))
                        self.assertTrue(lo<=ones<=hi)
                        self.assertTrue(a<=Fraction(before-after,before)<=b)
                        self.assertEqual(before-after,1933*ones-80*(twos+threes+fours))
                        trial = sum(r['instructions']*n for r,n in zip(self.batch[4:],shape))
                        self.assertEqual(after-trial,4*ones+2257*twos+2712*threes+3078*fours)
                        for base,control in ((before,self.rows[:4]),(after,self.batch[:4])):
                            _,_,lo,hi = slots.bounds(control+self.batch[4:],width,sum(shape))
                            self.assertTrue(lo <= Fraction(base-trial,base) <= hi)
                        checked += 1
        self.assertGreater(checked,300)

    def test_scenarios(self):
        cases = list(slots.mixtures(self.rows))
        self.assertEqual([r['min_single'] for r in cases],['8.000','9.400','10.000','8.200','9.200'])
        self.assertEqual([r['max_single'] for r in cases],['8.000','9.400','13.500','16.133','16.800'])
        for width,groups in [(0,0),(1,9),(3,7),(4,33),(5,30)]:
            self.assertRaises(ValueError,slots.bounds,self.rows,width,groups)

    def test_batch(self):
        self.assertEqual(self.batch[:4],self.rows[4:])
        for i,(before,after) in enumerate(zip(self.batch[:4],self.batch[4:]),1):
            for key in ('positions','outputs','stores','swizzle'):
                self.assertEqual(before[key],after[key])
            self.assertEqual(after['lds_reads'],12*i)
            self.assertEqual(after['dots'],144*i)
            self.assertEqual(after['barriers'],4)
            self.assertEqual(after['lds_writes'],2*((48*i+63)//64))
            self.assertEqual(after['perm'],64)
            if i>1:
                self.assertLess(after['vector_loads'],before['vector_loads']//2)
                self.assertLess(after['waits'],before['waits'])

    def test_guard_cost(self):
        before,after = self.rows[:4],self.rows[4:]
        for n in range(1,5):
            a,b = before[n-1],after[n-1]
            self.assertEqual((a['outputs'],a['stores']),(64*n,32*n))
            for key in ('outputs','stores','swizzle'):
                self.assertEqual(a[key],b[key])
            if n>1:
                for key in ('dots','perm','barriers','vector_loads','lds_reads','lds_writes'):
                    self.assertEqual(a[key],b[key])
                self.assertEqual(b['instructions']-a['instructions'],80)


if __name__=='__main__':
    unittest.main()
