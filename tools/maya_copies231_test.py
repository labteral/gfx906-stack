#!/usr/bin/env python3
"""Lock down static copy selection, the unchanged split and the public evidence."""
from collections import Counter
import itertools
import random
import sys
import unittest

sys.dont_write_bytecode = True
import maya_copies231 as m
from maya_value187 import cost


class Copies(unittest.TestCase):
    def test_exact_budget(self):
        rng = random.Random(231)
        for _ in range(18):
            scores = {(i%5,i):rng.randrange(10) for i in range(8)}
            subsets = []
            for flags in itertools.product((0,1), repeat=len(scores)):
                keys = [k for k,on in zip(scores,flags) if on]
                subsets.append((sum(scores[k] for k in keys),
                                -sum(m.units(m.size(i)) for i,_ in keys)))
            for budget in range(22):
                selected,(a,b) = m.choose(scores,budget)
                self.assertEqual(len(selected),a+b)
                self.assertEqual(sum(m.size(i)==m.IQ1 for i,_ in selected),a)
                self.assertEqual((sum(scores[k] for k in selected),-(3*a+2*b)),
                                 max(s for s in subsets if -s[1]<=budget))
        with self.assertRaises(ValueError):
            m.choose({},-1)
        self.assertEqual(m.choose({(1,2):1,(1,0):1},3)[0],{(1,0)})

    def test_singleton_selection(self):
        # A resident, a shared CPU expert, a streamed expert and singletons.
        counts = Counter([0,1,1,2,2,3,4,5,6,7,8,9])
        candidates = [2,3,4,1,5,6,7,8,9]
        n = len(candidates)
        s = m.pulls(m.IQ1,n)
        self.assertEqual(s,3)
        profile = {p:Counter() for p in m.POLICIES}
        args = (0,[],[],candidates,s,candidates[:s],[])
        m.Census(0,[(2,counts,None)],profile=profile).land(*args)
        self.assertEqual(set(profile['cpu']),{(0,i) for i in range(5,10)})
        self.assertEqual(sum(profile['routes'].values()),36)
        placements = {arm:m.choose(profile[arm[1]],6) for arm in ((1,'cpu'),(1,'routes'))}
        hist = Counter()
        m.Census(0,[(2,counts,None)],view=placements,hist=hist).land(*args)
        self.assertEqual(hist,{((1,'cpu'),'2-6',m.IQ1,n,2):1})
        self.assertEqual(candidates,[2,3,4,1,5,6,7,8,9])

    def test_timing(self):
        for blob in (m.IQ1,m.IQ2):
            c,setup,p,fixed,_ = m.COSTS[blob]
            for n in range(97):
                count,wall,gap = m.timing(blob,n)
                self.assertEqual(wall,cost(blob,n)*m.UNIT)
                s = m.pulls(blob,n)
                self.assertEqual(n-count,s)
                link = fixed+p*s if s else 0
                host = setup+c*count if count else 0
                self.assertEqual(gap,max(host-link,0)*m.UNIT)
                for hits in range(count+1):
                    for rate in (125,150,200):
                        expected = min(gap/m.UNIT,hits*(265 if blob==m.IQ1 else 530/3)*(1-100/rate))
                        self.assertAlmostEqual(m.benefit(blob,n,hits,rate)/m.UNIT,expected)
        self.assertEqual(m.payload(962,417),11999232000)
        self.assertEqual(m.payload(*m.MAX_SLOTS),133423718400)

    def test_compact(self):
        self.check_layout('pack237',62,(1088,468),11999232000,118175293440,
                          {1:12719,4:45516,12:118258,24:203674})

    def test_line246(self):
        self.check_layout('line246',64,(1045,467),11999969280,121987399680,
                          {1:12211,4:44395,12:115470,24:198961})

    def test_trit281(self):
        self.check_layout('trit281',58,(1161,503),11997480960,110551080960,
                          {1:13548,4:48795,12:125163,24:213751})

    def check_layout(self,layout,size,held_slots,held_bytes,total,expected):
        rows = m.load(m.DATA.with_name(f'maya-{layout}-copies.csv'),m.INDEX+tuple(m.COLUMNS.values()))
        slots = m.load(m.DATA.with_name(f'maya-{layout}-slots.csv'),('fold','gb','policy','full','mixed'))
        self.assertRaises(ValueError,m.audit,rows,slots)
        self.assertRaises(ValueError,m.payload,1,1,61)
        original = m.load(m.DATA,m.INDEX+tuple(m.COLUMNS.values()))
        # A partial placement can create its own buckets where the all-copy count is zero.
        def all_copies(data):
            return {tuple(r[k] for k in m.INDEX):r['all'] for r in data if r['all']}
        self.assertEqual(all_copies(original),all_copies(rows))
        chosen, = [r for r in slots if (r['fold'],r['gb'],r['policy'])==('held',12,'cpu')]
        self.assertEqual((chosen['full'],chosen['mixed']),held_slots)
        self.assertEqual(m.payload(*held_slots,size),held_bytes)
        self.assertEqual(m.payload(*m.MAX_SLOTS,size),total)
        out = list(m.summaries(rows,slots,size))
        self.assertEqual(len(out),156)
        for r in out:
            self.assertEqual(r['extra_weight_bytes'],r['projections']*m.PROJECTION*(size-50))
            self.assertLessEqual(r['cpu_later_hits'],r['hits'])
            if r['gb']:
                self.assertLessEqual(r['payload_bytes'],r['gb']*10**9)
        held = {r['gb']:r['hits'] for r in out if r['fold']=='held'
                and r['policy']=='cpu' and r['widths']=='1-6'}
        self.assertEqual(held,expected)

    def test_data(self):
        rows = m.load(m.DATA,m.INDEX+tuple(m.COLUMNS.values()))
        slots = m.load(m.SLOTS,('fold','gb','policy','full','mixed'))
        out = list(m.summaries(rows,slots))
        self.assertEqual(len(out),156)
        for row in out:
            self.assertLessEqual(row['hits'],row['cpu_groups'])
            self.assertLessEqual(row['cpu_later_hits'],row['hits'])
            savings = [float(row[f'saving_pct_{rate}']) for rate in (125,150,200)]
            self.assertTrue(0<=savings[0]<=savings[1]<=savings[2]<=100)
        for fold,_,_ in m.FOLDS:
            group = {r['policy']:r for r in out if r['fold']==fold and r['gb']==12 and r['widths']=='1-6'}
            self.assertEqual(len({r['payload_bytes'] for r in group.values()}),1)
            self.assertGreater(group['cpu']['hits'],group['routes']['hits'])
        for bad in (dict(rows[0],cpu_4=-1),dict(rows[0],all=10**8),dict(rows[0],hits=97)):
            self.assertRaises(ValueError,m.audit,[bad]+rows[1:],slots)
        self.assertRaises(ValueError,m.audit,rows+rows[:1],slots)
        self.assertRaises(ValueError,m.audit,rows,slots[:-1])
        self.assertRaises(ValueError,m.audit,rows,[dict(slots[0],full=0)]+slots[1:])


if __name__ == '__main__':
    unittest.main()
