#!/usr/bin/env python3
"""Check bounds against integer histograms without assuming expert independence."""
from fractions import Fraction
import unittest

import qwen4_slots291 as slots


class SlotsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = slots.recorded()[1]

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
                        checked += 1
        self.assertGreater(checked,300)

    def test_scenarios(self):
        cases = list(slots.mixtures(self.rows))
        self.assertEqual([r['min_single'] for r in cases],['8.000','9.400','10.000','8.200','9.200'])
        self.assertEqual([r['max_single'] for r in cases],['8.000','9.400','13.500','16.133','16.800'])
        for width,groups in [(0,0),(1,9),(3,7),(4,33),(5,30)]:
            self.assertRaises(ValueError,slots.bounds,self.rows,width,groups)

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
