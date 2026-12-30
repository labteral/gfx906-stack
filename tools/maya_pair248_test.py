#!/usr/bin/env python3
"""Check the Q8 permutation, lane reconstruction and matched two-pass schedules."""
from itertools import product
import sys
import unittest

sys.dont_write_bytecode = True
from maya_planes232_test import load


class PairedScales(unittest.TestCase):
    def test_halves(self):
        # Source bytes are identified by their index. Two adjacent chunks
        # share a register, with the same scale used for both halves.
        q=[None]*256
        for c,h,i in product(range(8),range(2),range(16)):
            offset=32*(c&~1)+32*h+16*(c&1)+i
            self.assertIsNone(q[offset])
            q[offset]=32*c+16*h+i
        lane=[[] for _ in range(8)]
        for base,h,k in product(range(0,8,2),range(2),range(32)):
            grid=((0,1,4,5),(2,3,6,7))[h][k//8]
            weight=32*base+8*grid+k%8
            activation=q[32*base+32*h+k]
            scale_byte=2*base+2*(k//16)
            self.assertEqual(weight,activation)
            self.assertEqual(scale_byte//2,weight//32)
            lane[4*h+(k%16)//4].append(activation)
        for g,terms in enumerate(lane):
            self.assertCountEqual(terms,[32*c+4*g+j for c in range(8) for j in range(4)])
        self.assertLess(8*2*15*128,32768)

    def test_coverage(self):
        rows=load('maya-iq1-single.csv')
        general=[r for r in rows if r['tokens']=='1' and int(r['blocks'])<=20]
        pilot=[r for r in general if r['blocks'] in ('9','20') and r['pad_blocks']=='0']
        self.assertEqual(sum(int(r['outputs']) for r in general),79556)
        self.assertTrue(all(int(r['modes'])==4 for r in pilot))
        self.assertEqual(sum(int(r['outputs'])//2 for r in pilot),18944)
        self.assertEqual(sum(int(r['block_results'])//2 for r in pilot),243712)

    def test_two_pass(self):
        controls=[r for r in load('maya-planes232.csv') if r['path']=='original']
        rows=load('maya-pair248.csv')
        self.assertEqual(len(rows),8)
        self.assertEqual([{k:r[k] for k in controls[0]} for r in rows if r['path']=='original'],controls)
        table={(r['build'],r['path'],r['delta']):r for r in rows}
        for build,mode,n in product(('attr','broadwell'),('fused','unfused'),('9','20')):
            base=table[build,'original',mode]
            trial=table[build,'pair248',mode]
            self.assertEqual(trial['ymm_maddwd'],'1')
            self.assertLess(int(trial['uops']),int(base['uops']))
            for cost in ('two_pass_'+n,'alias_'+n):
                self.assertGreater(int(trial[cost]),float(trial['cycles_per_block_'+n])*int(n))
                slower=cost.startswith('alias') and (build,mode)==('broadwell','unfused')
                self.assertLess(int(base[cost] if slower else trial[cost]),int(trial[cost] if slower else base[cost]))


if __name__=='__main__':
    unittest.main()
