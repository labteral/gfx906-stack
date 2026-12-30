#!/usr/bin/env python3
"""Independent overlap, price, budget and crossover checks for experiment 249."""
from collections import Counter
import csv
from fractions import Fraction
from itertools import product
import sys
import unittest

sys.dont_write_bytecode=True
import maya_replace249 as m
from maya_cache_replay import IQ1, IQ2, COSTS, pulls


class Replacement(unittest.TestCase):
    def test_exact_costs(self):
        for blob,n,rate,us in product((IQ1,IQ2),range(97),(100,125,150,200),(0,25)):
            c,oc,p,op,g=COSTS[blob]
            s=pulls(blob,n)
            cpu=(n-s)*c+oc if n>s else 0
            link=s*p+op if s else 0
            k=3 if blob==IQ1 else 2
            for hits,x in ((0,0),(n-s,s),(0,s),(n-s,0),(int(n>s),int(s>0))):
                saving=Fraction(265*k*hits*(rate-100),3*rate)
                cost=Fraction(x*p*14*k*46080,blob)+x*us
                expected=max(cpu,link)+s*g-(max(cpu-saving,link+cost)+s*g)
                self.assertEqual(m.saving({(blob,n,hits,x):1},rate,us),expected*m.UNIT)

    def test_selection(self):
        for blob in (IQ1,IQ2):
            self.assertEqual(m.score(blob,1,1),0)
            self.assertLess(0,m.score(blob,4,1))
            self.assertEqual(m.score(blob,4,1),m.score(blob,4,0)-m.price(blob))
            self.assertEqual(m.score(blob,8,2),2*m.score(blob,4,1))
        self.assertRaises(ValueError,m.terms,IQ1,1,2,0,125)
        self.assertRaises(ValueError,m.terms,IQ1,1,0,2,125)
        self.assertRaises(ValueError,m.saving,{},125,-1)
        self.assertRaises(ValueError,m.plan,({},{}),(4,'unknown'))

    def test_disjoint(self):
        # Even a transfer that cannot occupy a slot incurs a wire charge.
        cpu,gpu=Counter(),Counter()
        group=[(1,Counter({1:1,2:1,3:1,4:2,5:1}),None)]
        observer=m.Census(0,group,profile=(cpu,gpu))
        candidates=list(range(1,6))
        s=pulls(IQ1,len(candidates))
        self.assertGreater(s,0)
        observer.land(0,(),(),candidates,s,[],[])
        self.assertEqual(list(gpu),candidates[:s])
        self.assertEqual(list(cpu),[x for x in candidates[s:] if x!=4])
        self.assertFalse(cpu.keys()&gpu.keys())

    def test_boundary(self):
        hist={(IQ1,6,1,1):1,(IQ2,8,3,0):5}
        for us in (0,1,12,25,44,125,1000):
            s=m.saving(hist,125,us)
            self.assertEqual(m.crossover(hist,s),us)
            self.assertEqual(m.crossover(hist,s-1),us+1)
        self.assertIsNone(m.crossover({(IQ1,4,1,0):1},-1))
        self.assertEqual(m.equal_rate({(100,50):1},0),0)
        self.assertEqual(m.equal_rate({(100,50):1},20),2500)
        self.assertEqual(m.equal_rate({(100,50):1},21),2659)
        self.assertIsNone(m.equal_rate({(100,20):1},21))

    def test_controls(self):
        rows=m.load(m.DATA,m.KEYS+tuple(m.COLUMNS.values()))
        slots=m.load(m.SLOTS,m.SETTINGS)
        out=list(m.summaries(rows,slots))
        with m.DATA.with_name('maya-line246-summary.csv').open() as f:
            old={(r['fold'],r['widths'],int(r['gb'])):r for r in csv.DictReader(f) if r['policy']=='cpu'}
        self.assertEqual(len(out),108)
        for r in out:
            if r['policy']!='duplicate':
                continue
            control=old[r['fold'],r['widths'],r['gb']]
            for field in ('hits','visits','payload_bytes','base_us','saving_pct_125','saving_pct_150','saving_pct_200'):
                self.assertEqual(str(r[field]),control[field])
        for bad in (rows+rows[:1],[dict(rows[0],expanded=17)]+rows[1:],
                    [dict(rows[0],hits=0)]+rows[1:],[dict(rows[0],duplicate_1=0)]+rows[1:]):
            self.assertRaises(ValueError,m.audit,bad,slots)
        self.assertRaises(ValueError,m.audit,rows,[dict(slots[0],full=2000)]+slots[1:])


if __name__=='__main__':
    unittest.main()
