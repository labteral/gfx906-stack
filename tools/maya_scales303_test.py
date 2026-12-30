#!/usr/bin/env python3
"""Check packed scale code shape, causal copy counts and exact crossover math."""
import csv
from fractions import Fraction
import unittest

import maya_scale_budget303 as budget
import maya_scales303 as scales
from maya_duo290_test import assembly


class ScaleTests(unittest.TestCase):
    def test_loops(self):
        for clang in (False,True):
            for size in (74,76):
                step = size-64
                src = assembly(True,clang).replace('vpsraw','nop').replace('$6,','$%d,'%step)
                if size==76:
                    src = src.replace('vcvtph2ps','nop')
                scales.duo.inner(src,True,clang,step)
                for bad in (src.replace('nop','vpsraw',1),src.replace('$64,','$66,'),
                            src.replace('vpmaddubsw','nop',1),src.replace('nop','vcvtph2ps',1)):
                    self.assertRaises(ValueError,scales.duo.inner,bad,True,clang,step)

    def test_recorded(self):
        rows = scales.load()
        scales.audit(rows)
        self.assertEqual([(r['cycles9'],r['cycles20']) for r in rows],
                         [(376,793),(361,763),(353,745)]+[(391,820),(374,792),(366,768)]*2)
        for k,v in [('ordered9',1),('loads',0),('stores',1),('loop_sha256','bad'),
                    ('loop_sha256',rows[0]['loop_sha256']),('arm','duo290')]:
            self.assertRaises(ValueError,scales.audit,[rows[0],{**rows[1],k:v},*rows[2:]])
        self.assertRaises(ValueError,scales.audit,rows[:-1])

    def test_crossover(self):
        curve = [(0,60,5),(10,40,2),(90,60,1)]
        # First 25% of work saved on all exposed visits. Then only one remains.
        self.assertEqual(budget.required(curve,0),1)
        self.assertEqual(budget.required(curve,35),Fraction(4,3))
        self.assertEqual(budget.required(curve,50),2)
        self.assertRaises(ValueError,budget.required,curve,80)
        self.assertRaises(ValueError,budget.required,curve,111)

    def test_reference(self):
        data = list(budget.summaries(*budget.public()))
        with budget.c.DATA.with_name('maya-copies231-summary.csv').open() as f:
            original = {(r['fold'],int(r['gb'])):r for r in csv.DictReader(f)
                        if r['widths']=='1-6' and r['policy']=='cpu'}
        self.assertEqual(len(data),3*len(original))
        for r in data[::3]:
            ref = original[r['fold'],r['gb']]
            for k in ref.keys() & r.keys():
                self.assertEqual(str(r[k]),ref[k])
        held = [r for r in data if r['fold']=='held' and r['gb']==12]
        self.assertEqual([r['hits'] for r in held],[106775,102052,100010])
        self.assertEqual([r['needed_pct_150'] for r in held],['0.0000','2.7918','4.2605'])

    def test_reject_invalid_aggregates(self):
        hist, slots = budget.public()
        for k,v in [('hits',0),('blob',0),('misses',80),('b74_1',-1),('b76_24',10**7)]:
            self.assertRaises(ValueError,budget.audit,[{**hist[0],k:v},*hist[1:]],slots)
        self.assertRaises(ValueError,budget.audit,[hist[0],*hist],slots)
        for k,v in [('full',200),('mixed',-1),('bytes',70),('gb',3)]:
            self.assertRaises(ValueError,budget.audit,hist,[{**slots[0],k:v},*slots[1:]])
        self.assertRaises(ValueError,budget.audit,hist,slots[:-1])
        self.assertRaises(ValueError,budget.audit,hist,[slots[0],*slots])


if __name__=='__main__':
    unittest.main()
