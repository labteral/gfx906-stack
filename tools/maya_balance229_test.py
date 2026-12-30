#!/usr/bin/env python3
"""Check split arithmetic, changed cache histories and the public replay counts."""
from functools import partial
import unittest

import maya_balance229 as b
from maya_value187 import cost as original


class BalanceTest(unittest.TestCase):
    def test_control_and_bounds(self):
        for blob in (b.IQ1,b.IQ2):
            for n in range(97):
                expected = b.pulls(blob,n)
                self.assertEqual(b.split('control',blob,n),expected)
                self.assertEqual(b.cost('control',blob,n,expected),original(blob,n)*b.UNIT)
                for name in b.RATES:
                    k = b.split(name,blob,n)
                    values = [b.cost(name,blob,n,i) for i in range(min(n,16)+1)]
                    self.assertEqual(k,values.index(min(values)))
        with self.assertRaises(ValueError):
            b.parts('control',b.IQ1,32,17)

    def test_transfer_limit_and_setup(self):
        for blob, us in [(b.IQ1,438.75),(b.IQ2,485.55)]:
            c,oc,p,op,g = b.terms('control',blob)
            self.assertEqual(b.terms('wire',blob)[2],us*b.UNIT)
            self.assertEqual(b.terms('cpu125',blob),(4*c//5,oc,p,op,g))
            self.assertTrue(b.terms('link125',blob)[2] > us*b.UNIT)
            self.assertEqual(b.parts('control',blob,0,0),(0,0,0))
            self.assertEqual(b.parts('control',blob,1,1),(0,op+p,g))
            self.assertEqual(b.parts('control',blob,2,0),(oc+2*c,0,0))

    def test_feedback(self):
        # One permanent expert, two candidates and a slot to keep the first one.
        picks = [(1,{0:1,1:1,2:1},2)]*2
        def replay(choose=None, policy='lfu'):
            return b.replay_layer([0,8],picks,b.IQ1,policy,32,True,planner=choose)
        self.assertEqual(replay(),(3,1,1))
        self.assertEqual(replay(partial(b.split,'cpu125')),(4,0,0))
        for bad in (-1,3,1.0,True):
            with self.assertRaises(ValueError):
                replay(lambda blob,n: bad)
        with self.assertRaises(ValueError):
            replay(b.pulls,'observed')

    def test_bucket_validation(self):
        rows = b.load()
        b.audit(rows)
        for bad in [rows[:-1], [rows[0],*rows],
                    [dict(rows[0],admissions=-1),*rows[1:]], [dict(rows[0],policy='other'),*rows[1:]]]:
            with self.assertRaises(ValueError):
                b.audit(bad)
        changed = [dict(r) for r in rows]
        last = next(r for r in changed if r['policy']=='control' and r['admissions'])
        last['admissions'] -= 1
        with self.assertRaises(ValueError):
            b.audit(changed)

    def test_summary(self):
        results = list(b.summaries(b.load()))
        self.assertEqual(len(results),len(b.FOLDS)*4*len(b.RATES))
        for r in results:
            if r['policy']=='control':
                self.assertEqual(r['changed'],0)
                for field in ('frozen_us','local_us','replay_us','settings_only_us'):
                    self.assertEqual(float(r[field]),r['base_us'])
        for fold,_,_ in b.FOLDS:
            cells = {r['policy']:r for r in results if r['fold']==fold and r['widths']=='1-6'}
            self.assertEqual(cells['both125']['changed'],0)
            for k in ('cpu125','link125','wire'):
                r = cells[k]
                self.assertLess(float(r['replay_us']),float(r['frozen_us']))
                self.assertGreater(r['settings_only_us'],r['base_us'])
        a = cells['control']
        self.assertEqual((a['visits'],a['layer_rows'],a['misses'],a['pulls'],a['admissions'],
                          a['pull_bytes'],a['cpu_picks']), (70920,224040,541195,161389,160401,1155372226560,385740))


if __name__ == '__main__':
    unittest.main()
