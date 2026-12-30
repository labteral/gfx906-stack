#!/usr/bin/env python3
"""Check causal inputs, ring wrap, native decisions and timing aggregation."""
from collections import Counter, defaultdict
from pathlib import Path
import struct
import subprocess as sp
import tempfile
import unittest

import maya_forecast288 as m


class ForecastTests(unittest.TestCase):
    def test_source_only(self):
        src=(1,tuple(range(6)),0)
        dest=(1,tuple(range(6,12)),0)
        other=(1,tuple(range(12,18)),0)
        def events(last):
            probe=m.Probe([src,src],[dest,last],[500,500],m.lead.IQ1,defaultdict(Counter))
            for t,row in enumerate((dest,last)):
                probe.predict(t,{6},383,[0]*384)
                candidates=[e for e in row[1] if e!=6]
                probe.score(candidates,m.lead.pulls(m.lead.IQ1,len(candidates)))
            return probe.events
        a,b=events(dest),events(other)
        self.assertEqual(struct.unpack_from('<H',a[0],2)[0],m.NONE)
        self.assertEqual(struct.unpack_from('<H',a[1],2)[0],7)
        self.assertEqual(a[1][:-12],b[1][:-12])
        self.assertNotEqual(a[1][-12:],b[1][-12:])

    def test_native(self):
        with tempfile.TemporaryDirectory() as name:
            exe=Path(name).resolve()/'forecast'
            m.compile_check(exe,False)
            events=m.synthetic()
            stats,samples=m.run(exe,events)
            self.assertEqual(stats[:2],(39*392,39*49*43))
            self.assertGreater(stats[1],39*2048)
            self.assertGreater(stats[3],0)
            self.assertLess(stats[3],stats[2])
            self.assertEqual(samples,[])
            raw=m.pack(events[:78])
            def bad(offset,value):
                return raw[:offset]+value+raw[offset+len(value):]
            first=8+12+384
            for data in (raw[:-1],raw+b'x',bad(8,b'\0'),bad(9,b'\2'),bad(10,b'\0\0'),
                         bad(20,b'\x21'),bad(first,b'\x80\x01'),
                         bad(first,raw[first+2:first+4]),bad(first+12,b'\xff\xff')):
                result=sp.run([exe,'--check'],input=data,capture_output=True,timeout=10)
                self.assertEqual((result.returncode,result.stdout),(2,b''))

    def test_ledger(self):
        rows=m.load()
        summary=m.audit(rows)
        self.assertEqual([x['proposals'] for x in summary],[15295,17951,53043])
        self.assertTrue(all(x['verdict']=='inconclusive_noise' for x in summary))
        self.assertRaises(ValueError,m.audit,rows[:-1])
        for k in ('proposals','visits','positions','state_bytes','passes','bracket','candidate_ns'):
            self.assertRaises(ValueError,m.audit,[{**rows[0],k:0},*rows[1:]])
        self.assertRaises(ValueError,m.audit,[{**row,'proposals':1} for row in rows])


if __name__=='__main__':
    unittest.main()
