#!/usr/bin/env python3
"""Check the packed directions across every byte boundary and audit the loop tables."""
import csv
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
from maya_copies231 import PACKED, PROJECTION
from maya_iq1_bench import summary

DATA = Path(__file__).resolve().parents[1]/'docs/data'


def load(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))


class Planes(unittest.TestCase):
    def test_adjacent_bytes(self):
        for word in range(65536):
            for chunk in range(4):
                fields = (word << (6-2*chunk)) & 0xc0c0
                for shift in (0,8):
                    raw = (word >> (2*chunk+shift)) & 3
                    direction = (fields >> shift) & 255
                    if raw != 2:
                        self.assertEqual((0,64,None,192)[raw],direction)

    def test_direction_product(self):
        for trit in (-1,0,1):
            for q in range(-128,128):
                signed = ((q*trit+128)&255)-128
                for shift in (0,2,4,6):
                    code = ((trit&3)<<shift) << (6-shift)
                    simulated = q if code==64 else 0 if code==0 else (-q if q!=-128 else -128)
                    self.assertEqual(signed,simulated)

    def test_footprint(self):
        self.assertEqual(PROJECTION,5120*9)
        self.assertEqual(PROJECTION,2304*20)
        self.assertEqual(PACKED,(64+6)*PROJECTION)
        self.assertEqual(32*PACKED,103219200)
        # A ratio for an isolated body must not enter the worker timing verdict.
        self.assertEqual(summary([(100,80,100)]*8+[(101,86,99)])[0],'inconclusive_noise')

    def test_assembly(self):
        rows = load('maya-planes232.csv')
        self.assertEqual([x for x in rows if x['path']=='original'],
                         [x for x in load('maya-iq1-mca.csv') if x['path']=='original'])
        self.assertEqual(len(rows),8)
        unique = {(r['build'],r['path'],r['delta']):r for r in rows}
        self.assertEqual(len(unique),8)
        for build in ('broadwell','attr'):
            for mode in ('fused','unfused'):
                base,packed = (unique[build,path,mode] for path in ('original','planes232'))
                self.assertEqual(int(packed['ymm_maddwd']),1)
                self.assertEqual(int(packed['loads']),18+(mode=='unfused'))
                self.assertEqual(int(packed['stores']),(build=='attr')+(mode=='unfused'))
                self.assertEqual(float(packed['block_rt'])*4,int(packed['uops']))
                for k in ('cycles_per_block_9','cycles_per_block_20','cycles_per_block_256'):
                    self.assertTrue(0<float(packed[k])<float(base[k]))


if __name__ == '__main__':
    unittest.main()
