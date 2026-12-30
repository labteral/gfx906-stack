#!/usr/bin/env python3
"""Exhaustive small-domain checks for the transposed IQ1_S fixtures."""
from itertools import product
from pathlib import Path
import re
import sys
import unittest

sys.dont_write_bytecode = True
from maya_planes232_test import load

HEADER = Path(__file__).with_name('maya_tile236.hpp').read_text()


def palette(name, count):
    table, = re.findall(rf"uint8_t {name}\[{count}\]=\{{([0-9,]+)\}};", HEADER)
    entries = [int(x) for x in table.split(',')]
    if len(entries)!=count or not all(0<=x<256 for x in entries):
        raise ValueError('bad palette')
    return entries


def trits(v):
    return tuple((0,1,-1,-1)[(v>>s)&3] for s in range(0,8,2))


class Tiles(unittest.TestCase):
    def test_scale_pair(self):
        for byte in range(256):
            for high in (0,1):
                nibble=(byte>>(4*high))&15
                b=byte if high else (byte*16)&255
                signed=(((b+128)%256-128)>>3)|1
                src=nibble if nibble<8 else 23-nibble
                self.assertEqual(signed,(1+2*(src&7))*(-1 if src&8 else 1))

    def test_lanes(self):
        # The 32 terms of each dot lane may be regrouped in integer arithmetic.
        # Neither the lane itself nor its FP32 accumulation order may change.
        for g in range(8):
            src=[(c,4*g+t) for c in range(8) for t in range(4)]
            dst=[(4*side+u,4*g+t) for side,t,u in product(range(2),range(4),range(4))]
            self.assertCountEqual(src,dst)
        for q,trit in product(range(-128,128),range(4)):
            expected=q*(0,1,-1,-1)[trit]
            signed=trit*64 if trit<2 else trit*64-256
            self.assertEqual((expected+128)%256-128,0 if not signed else q if signed>0 else (-(q+128)%256)-128)
        self.assertLess(8*2*15*128,32768)

    def test_palettes(self):
        a,b = palette('paletteA',16),palette('paletteB',8)
        all_codes={trits((x+y)&255) for x,y in product(a,b)}
        self.assertEqual(all_codes,set(product((-1,0,1),repeat=4)))
        for x,y in product(a,b):
            code=(x+y)&255
            self.assertEqual(trits(code|((code>>1)&0x55)),trits(code))

    def test_line246(self):
        bases=palette('starts246',16)
        codes=[trits(b+j) for b in bases[:14] for j in range(8)]
        self.assertEqual(set(codes),set(product((-1,0,1),repeat=4)))
        # A word shift brings in both a metadata bit and the neighboring
        # index. Neither may affect the four trits in the low byte.
        for word in range(65536):
            value=bases[(word>>3)&15]+(word&7)
            self.assertEqual(trits(value),trits(bases[(word&127)//8]+(word%8)))
        for byte in range(256):
            deposited=(((byte&127)*0x0002040810204080)&0x0080808080808080)|((byte&128)<<56)
            self.assertEqual(deposited,sum(((byte>>j)&1)<<(8*j+7) for j in range(8)))

    def test_unpack(self):
        # Each three-byte group is two overlapping 16-bit words. Cover all
        # possible words at both offsets, including unrelated neighboring bits.
        for w in range(65536):
            first=((w&0xfc00)*0x0040>>16)|((w&0x03f0)*0x0010)
            last=((w&0x0fc0)*0x0400>>16)|((w&0x003f)*0x0100)
            self.assertEqual((first&255,first>>8),(w>>10,(w>>4)&63))
            self.assertEqual((last&255,last>>8),((w>>6)&63,w&63))
        touched=[]
        for j in range(32):
            col=j if j<28 else j+24
            self.assertIn(col,range(56))
            for s in (0,1):
                touched.extend(range(8*col+4*s,8*col+4*s+4))
                p=8*28+6*(j^3)+3*s
                touched.extend(range(p,p+3))
        self.assertEqual(sorted(touched),list(range(56*8)))

    def test_trit281(self):
        source=Path(__file__).with_name('maya_trit281.hpp').read_text()
        def table(name):
            values,=re.findall(rf"uint8_t {name}\[16\]=\{{([^}}]+)\}};",source)
            return [int(x,0) for x in values.split(',')]
        starts,extra=table('starts281'),table('extras281')
        triples=[trits(starts[k%16]+k//16)[:3] for k in range(27)]
        self.assertEqual(set(triples),set(product((-1,0,1),repeat=3)))
        # All nine fourth-trit pairs, including the zero pair escaped
        # through a reserved low field. No two inputs collide.
        used=set()
        for i,k in product(range(27),range(9)):
            byte=i+32*k if k<8 else i+36*((30-i)//4)
            self.assertTrue(0<=byte<256 and byte not in used)
            used.add(byte)
            low,high=byte%32,byte//32
            self.assertEqual(low-4*high if low>26 else low,i)
            self.assertEqual(0 if low>26 else extra[high],extra[k])
        self.assertEqual({trits(x)[2:] for x in extra[:9]},set(product((-1,0,1),repeat=2)))
        bits=[]
        for j in range(32):
            pos=j if j<28 else j+26
            offset=(28 if j<16 else 42)*8+(j%16//2)*10+5*(1-j%2)
            bits.extend(range(8*pos,8*pos+8))
            bits.extend(range(offset,offset+5))
        bits.extend(range(38*8,42*8))
        bits.extend(range(52*8,54*8))
        self.assertEqual(sorted(bits),list(range(58*8)))

    def test_schedule(self):
        prev=load('maya-planes232.csv')
        base=[r for r in prev if r['path']=='original']
        table={}
        for name in ('planes232','tile236','pack237','line246','trit281'):
            rows=load(f'maya-{name}.csv')
            self.assertEqual(len(rows),8)
            self.assertEqual([r for r in rows if r['path']=='original'],base)
            for r in rows:
                if r['path']==name:
                    self.assertEqual(r['ymm_maddwd'],'1')
                    self.assertEqual(int(r['uops']),4*float(r['block_rt']))
                table[r['build'],r['path'],r['delta']]=r
        self.assertEqual(len(table),24)
        for build,mode in product(('attr','broadwell'),('fused','unfused')):
            r=table[build,'trit281',mode]
            for field in ('cycles_per_block_9','cycles_per_block_20'):
                self.assertLess(float(table[build,'line246',mode][field]),float(r[field]))
                self.assertLess(float(r[field]),float(table[build,'original',mode][field]))
            for middle in ('planes232','line246'):
                order=['tile236',middle,'pack237','original']
                for field in ('uops','cycles_per_block_9','cycles_per_block_20'):
                    values=[float(table[build,name,mode][field]) for name in order]
                    self.assertTrue(all(0<x<y for x,y in zip(values,values[1:])))


if __name__=='__main__':
    unittest.main()
