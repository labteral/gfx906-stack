#!/usr/bin/env python3
"""Check split prices, ordered prefixes, feedback and published controls."""
from fractions import Fraction
import unittest

import maya_choice240 as m


class ReplayTest(unittest.TestCase):
    def test_exact_costs(self):
        for blob in (m.IQ1,m.IQ2):
            c,setup,per,request,tail = m.COSTS[blob]
            for n in range(97):
                self.assertEqual(m.decision(blob,n,0),m.pulls(blob,n))
            for n in range(9):
                for s in range(n+1):
                    for h in range(n-s+1):
                        fast = Fraction(h*(795 if blob==m.IQ1 else 530),3)
                        for rate,price in zip(m.RATES,m.prices(blob,n,s,h)):
                            cpu = (setup+c*(n-s)-fast+fast*100/rate) if s<n else 0
                            link = request+per*s if s else 0
                            self.assertEqual((max(cpu,link)+tail*s)*m.UNIT,price)
        with self.assertRaises(ValueError):
            m.prices(m.IQ1,5,4,2)
        with self.assertRaises(ValueError):
            m.decision(m.IQ2,3,8)

    def test_sorted_prefix(self):
        # The same two copies can lie before or after a planned transfer.
        self.assertEqual(m.eligibility([9,7,3,8],{9:2,7:1,3:1,8:1},{9,7,8}),10)
        for blob in (m.IQ1,m.IQ2):
            for n in range(9):
                for bits in range(1<<n):
                    values = [m.prices(blob,n,s,sum((bits>>j)&1 for j in range(s,n)))[m.TARGET]
                              for s in range(n+1)]
                    self.assertEqual(m.decision(blob,n,bits),values.index(min(values)))
        seen = []
        def select(t,blob,order):
            seen.append((t,blob,order))
            return 1
        args = ([0,1],[(2,{1:1,2:2,3:1},3)]*2,m.IQ1,'lfu',32,True)
        m.replay_layer(*args,ordered_planner=select)
        self.assertEqual(seen,[(0,m.IQ1,(2,1,3)),(1,m.IQ1,(1,3))])
        for bad in (-1,4,True,0.5):
            with self.assertRaises(ValueError):
                m.replay_layer(*args,ordered_planner=lambda *a:bad)
        with self.assertRaises(ValueError):
            m.replay_layer(*args,planner=m.pulls,ordered_planner=select)
        with self.assertRaises(ValueError):
            m.replay_layer(*args[:3],'observed',32,True,ordered_planner=select)

    def test_feedback_and_width_gate(self):
        # With two copied misses, keeping both on CPU wins now but forgoes a hit.
        def run(width,policy,baseline):
            group = [(width,{1:1,2:1},2)]*2
            rows = {m.band(width):[0]*len(m.COUNTS+m.TIMES)}
            w = m.Window(group,[[0]*384]*2,{1,2},m.IQ1,policy,rows,baseline)
            m.replay_layer([0,8],group,m.IQ1,'lfu',32,True,retention=w.rank,
                           promote=w.rank,layout=w,ordered_planner=w.plan)
            return dict(zip(m.COUNTS+m.TIMES,rows[m.band(width)]))
        baseline = {}
        original = run(1,'fixed',baseline)
        changed = run(1,'count',baseline)
        self.assertGreater(original['local_save'],0)
        self.assertGreater(changed['cost_125'],original['cost_125'])
        # Both the original pull and its later GPU hit now execute on CPU.
        self.assertEqual((original['misses'],changed['misses'],changed['changed_picks']),(3,4,2))
        wide = run(7,'fixed',baseline)
        for p in m.POLICIES[1:]:
            self.assertEqual(run(7,p,baseline),wide)

    def test_priority(self):
        group = [(3,{1:2,2:1,3:1},3)]
        for p in m.POLICIES:
            w = m.Window(group,[[10]*384],{1,2},m.IQ1,p,{}, {})
            self.assertEqual(w.rank(0,1,0),w.rank(0,3,0))
            self.assertEqual(w.rank(0,2,0)<w.rank(0,3,0),p in ('order','both','weighted'))
            self.assertEqual(w.rank(0,2,0,0)<w.rank(0,3,0,0),p=='weighted')

    def test_audit(self):
        rows = m.load()
        m.audit(rows)
        fixed = next(r for r in rows if r['policy']=='fixed')
        for field in ('misses','hits','cpu_picks','cost_80','cost_125','changed_visits'):
            changed = [dict(r,**{field:r[field]+1}) if r is fixed else r for r in rows]
            with self.assertRaises(ValueError):
                m.audit(changed)
        for changed in (rows[1:],[rows[0],*rows]):
            with self.assertRaises(ValueError):
                m.audit(changed)


if __name__=='__main__':
    unittest.main()
