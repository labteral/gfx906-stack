#!/usr/bin/env python3
"""Check stable CPU reservation, feedback and all repeated-position costs."""
from fractions import Fraction
import sys
import unittest

sys.dont_write_bytecode=True
import maya_cpu250 as m


class HostOnly(unittest.TestCase):
    def test_partition(self):
        group = [(2,{1:2,2:1,3:1,4:2},4),(2,{1:2,2:1,3:1,4:2},4)]
        def visit(mask,split):
            orders=[]
            def planner(step,blob,candidates):
                orders.append(candidates)
                return split
            m.replay_layer((0,5),group,m.IQ1,'lfu',32,True,
                           ordered_planner=planner,cpu_only=mask)
            return orders
        self.assertEqual(visit(frozenset(),1),[(1,4,2,3),(4,2,3)])
        self.assertEqual(visit(frozenset({1,3}),1),[(4,2,1,3),(2,1,3)])
        self.assertEqual(visit(frozenset({1,2,3,4}),0),[(1,4,2,3)]*2)
        for mask,n in (({0},0),({-1},0),({384},0),({1,3},3)):
            self.assertRaises(ValueError,visit,frozenset(mask),n)
        self.assertRaises(ValueError,m.replay_layer,(0,5),group,m.IQ1,'lfu',32,True,cpu_only={1})

    def test_splits(self):
        for blob in (m.IQ1,m.IQ2):
            c,oc,p,op,g=m.COSTS[blob]
            k=3 if blob==m.IQ1 else 2
            per=Fraction(265*k,3)
            for n in range(13):
                for reserved in range(n+1):
                    for h in range(reserved+1):
                        def base(s):
                            return oc+c*(n-s) if n>s else 0
                        def charge(s,cpu):
                            return max(cpu,op+p*s if s else 0)+g*s
                        s=min(range(n-reserved+1),key=lambda j:charge(j,base(j)-h*per/5))
                        self.assertEqual(m.cut(blob,n,reserved,h),s)
                        multi=reserved-h
                        for q in {multi,multi*3}:
                            cases=[base(s)-h*per+100*h*per/r for r in (100,125,150,200)]
                            cases.extend((cases[1]+q*per/2,cases[1]+q*per,
                                          base(s)-reserved*per+(reserved+q)*per*4/5))
                            self.assertEqual(m.costs(blob,n,s,h,multi,q),
                                             tuple(charge(s,x)*m.UNIT for x in cases))
            self.assertEqual(m.cut(blob,96,0,0),16)
            self.assertEqual(m.cut(blob,96,96,0),0)
        self.assertRaises(ValueError,m.cut,m.IQ2,1,2,1)
        self.assertRaises(ValueError,m.costs,m.IQ1,5,1,0,2,1)

    def test_profile(self):
        from unittest.mock import patch
        old={(0,e):100*m.replace.UNIT for e in (1,2,3)}
        # The first half and the scored interval may not affect selection.
        data=[[(2,{1:2},0),(2,{2:2},0),(2,{3:2},0)]]
        with patch.object(m.replace,'train',return_value=(old,old)):
            masks={arm:chosen for arm,chosen,counts in m.masks([(0,4)],data,2)}
        self.assertEqual(masks[1,'repeat'],{(0,1),(0,3)})
        self.assertEqual(masks[1,'priced'],set(old))

    def test_audit(self):
        rows=m.load(m.DATA,m.FIELDS)
        self.assertEqual(len(list(m.summaries(rows))),120)
        for field in ('experts','cost_125','serial_125','extra_positions','changed_visits','pulls','to_cpu'):
            with self.subTest(field=field):
                self.assertRaises(ValueError,m.audit,[dict(rows[0],**{field:rows[0][field]+1})]+rows[1:])
        self.assertRaises(ValueError,m.audit,rows[:-1])
        self.assertRaises(ValueError,m.audit,rows+rows[:1])


if __name__=='__main__':
    unittest.main()
