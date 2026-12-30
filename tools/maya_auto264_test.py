#!/usr/bin/env python3
"""Exercise the automatic-reader protocol without benchmarking or opening powercap."""
import csv
import io
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import maya_auto264 as auto


class Auto264(unittest.TestCase):
    def setUp(self):
        self.case = auto.calls.Case('mixed',4,1,16,'parallel')
        self.raw = bytes(self.case.size)

    def transcript(self,pair=(0,2),*,passes=0,energy=0,available=True):
        settings = 'gate=0 down=3' if available else 'gate=-1 down=-1'
        result = ['auto264 layout=mixed workers=4 banks=1 width=2304 iq1rows=1 '+settings]
        for arm in range(3):
            use = 10240 if arm and available else 0
            result.append(f'auto264 dry={arm} jobs=464 chosen={use} original={20480-use}')
        calls = passes or 1
        for i in range(9 if passes else 1):
            for j,arm in enumerate((*pair,pair[0])):
                t = (18_000_000 if j==1 else 20_000_000) if passes else 0
                result.append(f'auto264 bracket={i} arm={arm} calls={calls} jobs={464*calls} ns={t} uj={energy}')
        return result

    def inspect(self,lines,raw=None,*,passes=0,zone=None,limit=None,native=True):
        return auto.verify(self.case,2304,(0,2),passes,zone,limit,lines,self.raw if raw is None else raw,
                           require_native=native)

    def test_schedules(self):
        self.assertEqual(self.inspect(self.transcript())[:2],('native','v1'))
        self.assertEqual(self.inspect(self.transcript(available=False),native=False)[:2],('fallback','fallback'))
        with self.assertRaises(ValueError):
            self.inspect(self.transcript(available=False))
        with self.assertRaises(ValueError):
            self.inspect(self.transcript(passes=64,available=False),passes=64,native=False)

    def test_avx2_limit(self):
        tag='cap268 avx2=1 f16c=1 bmi2=1 wide=0'
        def verify(lines,passes=0):
            return auto.verify(self.case,2304,(0,2),passes,None,None,lines,self.raw,
                               require_native=True,capped=True)
        good=[tag]+self.transcript()
        self.assertEqual(verify(good)[:2],('native','v1'))
        self.assertEqual(verify([tag.replace('bmi2=1','bmi2=0')]+self.transcript())[:2],('native','v1'))
        for old,new in (('wide=0','wide=1'),('avx2=1','avx2=0'),('f16c=1','f16c=0'),
                        ('gate=0','gate=5'),('down=3','down=4')):
            with self.subTest(old=old),self.assertRaises(ValueError):
                verify([s.replace(old,new) for s in good])
        for lines in (good[1:],good+[tag]):
            self.assertRaises(ValueError,verify,lines)
        self.assertRaises(ValueError,self.inspect,good)
        self.assertRaises(ValueError,verify,[tag]+self.transcript(passes=64),64)
        with patch.object(auto.sp,'run') as run:
            with self.assertRaises(ValueError):
                auto.exercise(None,None,{},self.case,2304,capped=True,trial='signs263')
            with self.assertRaises(ValueError):
                auto.exercise(None,None,{auto.cap.KEY:'1'},self.case,2304,trial='signs263')
            run.assert_not_called()
        with patch.object(auto,'exercise',side_effect=[('a','')]*4+[('b','')]*4),self.assertRaises(ValueError):
            auto.matrix(None,None,{},True,compare_avx2=True)

    def test_invalid_selection(self):
        good=self.transcript()
        for old,new in (('down=3','down=8'),('gate=0','gate=99'),('workers=4','workers=1'),
                        ('chosen=10240','chosen=20480'),('original=10240','original=0'),
                        ('iq1rows=1','iq1rows=0'),('jobs=464','jobs=468'),('width=2304','width=4096'),('arm=2','arm=1'),
                        ('ns=0','ns=1'),('uj=0','uj=1')):
            with self.subTest(old=old),self.assertRaises(ValueError):
                self.inspect([s.replace(old,new) for s in good])
        for bad in (good[:-1],good+good[:1],good+['ds4: signs263 mode=1']):
            with self.assertRaises(ValueError):
                self.inspect(bad)
        with self.assertRaises(ValueError):
            self.inspect(good,self.raw[:-1])

    def test_brackets(self):
        good = self.transcript(passes=64,energy=12345)
        for limit in (None,12345,1):
            with self.assertRaises(ValueError):
                self.inspect(good,passes=64,zone=0,limit=limit)
        for bad in (good[:-3],good[:4]+good[-3:]+good[4:-3],
                    [s.replace('ns=18000000','ns=9999999') for s in good]):
            with self.assertRaises(ValueError):
                self.inspect(bad,passes=64,zone=0,limit=12346)
        self.assertEqual(len(self.inspect(good,passes=64,zone=0,limit=12346)[2]),9)

    def test_one_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            exe=root/'test'
            exe.write_bytes(b'fixture')
            for trial,pair in auto.PAIRS.items():
                lines=self.transcript(pair,passes=64,energy=20000)
                output=sp.CompletedProcess([],0,self.raw,'\n'.join(lines).encode())
                with patch.object(auto.sp,'run',return_value=output) as run, patch('sys.stderr',io.StringIO()):
                    _,report=auto.exercise(root,exe,{},self.case,2304,trial=trial,zone=0,limit=30000)
                    self.assertEqual(run.call_count,1)
                    self.assertEqual(run.call_args.args[0][-5:],[*map(str,pair),'64','0','1'])
                    self.assertEqual(run.call_args.kwargs['env'],
                                     dict(DS4_CPU_FLOW='0',DS4_LANE_XQ='0',DS4_LANE_PAR_QUANT='1'))
                rows=list(csv.DictReader(io.StringIO(report)))
                self.assertEqual(len(rows),9)
                self.assertEqual({(r['control'],r['trial']) for r in rows},{tuple(auto.ARMS[i] for i in pair)})
                self.assertEqual({r['iq1_path'] for r in rows},{'native'})
                self.assertEqual({r['automatic_iq2'] for r in rows},{'v1'})
                self.assertEqual({r['iq2_stream_width'] for r in rows},{'2304'})
                self.assertEqual({r['iq1_rows'] for r in rows},{'1'})
                self.assertEqual({r['wins'] for r in rows},{'9'})
                self.assertEqual({r['median_package_saving_pct'] for r in rows},{'0.000'})

    def test_independent_results(self):
        with patch.object(auto,'exercise',side_effect=[('a',''),('b','')]*2),self.assertRaises(ValueError):
            auto.matrix(None,None,{},False)
        with self.assertRaises(ValueError):
            auto.exercise(None,None,{'DS4_IQ_OWN':'1'},self.case,2304)
        with self.assertRaises(ValueError):
            auto.calibration('unrecognized source')


if __name__=='__main__':
    unittest.main()
