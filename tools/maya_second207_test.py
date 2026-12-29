#!/usr/bin/env python3
"""Check second-position selection, score precision and the public opportunity table."""
import sys
import unittest

sys.dont_write_bytecode = True
from maya_second207 import check, eligible, read, uncertain


class SecondTest(unittest.TestCase):
    def test_gate(self):
        for a,b,p,on,near in [(4999,9000,40,False,False),(9000,4999,40,False,False),
                              (5000,9000,40,True,True),(8000,5000,40,True,True),
                              (7000,6000,40,True,False),(7000,6000,45,False,False),
                              (7500,6000,45,True,True),(7500,5999,45,False,False),
                              (6000,6000,35,True,False)]:
            with self.subTest(a=a,b=b,p=p):
                self.assertEqual(eligible(a,b,p),on)
                self.assertEqual(uncertain(a,b,p),near)

    def test_counts(self):
        rows = read()
        check(rows)
        self.assertEqual([(r['attempts'],r['reached']) for r in rows],
                         [(583,325),(568,322),(492,289),(346,215),(174,115),
                          (570,316),(555,309),(478,270),(341,194),(161,95)])
        self.assertEqual([(i,r['uncertain'],r['uncertain_reached']) for i,r in enumerate(rows) if r['uncertain']],
                         [(4,1,1),(5,1,0),(6,1,0)])
        self.assertEqual([rows[i]['zero_cost_tps'] for i in (0,5)],['23.325','24.543'])
        self.assertRaises(ValueError,check,rows[:-1])
        for key in ('attempts','reached','tokens','extra_pct','zero_cost_tps','max_added_ms_per_attempt',
                    'still_needed_s_at30'):
            self.assertRaises(ValueError,check,[{**rows[0],key:1},*rows[1:]])


if __name__ == '__main__':
    unittest.main()
