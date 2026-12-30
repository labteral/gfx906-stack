#!/usr/bin/env python3
"""Check the packed CPU call controller with synthetic markers and injected errors."""
import csv
from hashlib import sha256
import io
from pathlib import Path
import subprocess as sp
import tempfile
import unittest
from unittest.mock import patch

import maya_calls287 as bench


class PackedCalls(unittest.TestCase):
    def setUp(self):
        self.case = bench.calls.Case('fan-21',4,1,19,'serial')
        self.raw = bytes(self.case.size*2)

    def test_matrix(self):
        cases = list(bench.matrix())
        self.assertEqual({c.schedule for c,_,_ in cases},set(bench.calls.SCHEDULES))
        self.assertEqual([bench.coverage(c,p) for c,p,_ in cases],[(12,12),(4,2),(1,1),(1,1)])
        self.assertEqual(bench.coverage(cases[1][0],'store'),(4,0))
        self.assertEqual(sum(c.size*(c.banks+1) for c,_,_ in cases),6414336)

    def test_markers(self):
        lines = ['ds4: tile238 ready full=3 mixed=0 skipped=0 bytes=29030400',
                 'copies287 policy=all early=1 picked=3',
                 'ds4: tile238 selected gate_up','ds4: tile238 selected down',
                 'calls256 layout=fan-21 workers=4 banks=1 td=19 calls=1 slots=3 inputs=2 '
                 'jobs=351 fma=3 ns=0 uj=0']
        def parse(rows):
            return bench.check(self.case,'tile286','all',True,0,False,rows,self.raw)
        self.assertEqual(parse(lines),(3,0,0))
        for old,new in (('picked=3','picked=1'),('early=1','early=0'),('tile238','line247'),
                        ('29030400','29030401'),('skipped=0','skipped=1'),('jobs=351','jobs=352')):
            self.assertRaises(ValueError,parse,[x.replace(old,new) for x in lines])
        for bad in (lines[1:],lines[:-2]+lines[-1:],lines+[lines[2]],lines+['ds4: stage251 ready']):
            self.assertRaises(ValueError,parse,bad)

    def test_brackets(self):
        for trial,pair in [('copy',('stock','tile238')),('decoder',('tile238','tile286')),
                           ('combined',('stock','tile286'))]:
            with self.subTest(trial=trial):
                rows = self.protocol(trial)
                self.assertEqual(len(rows),9)
                for i,row in enumerate(rows,1):
                    self.assertEqual((row['control'],row['trial']),pair)
                    self.assertEqual((row['copies'],row['picked'],row['policy']),('1','1','first'))
                    self.assertEqual(int(row['bracket']),i)
                    self.assertEqual((row['median_throughput_gain_pct'],row['median_package_saving_pct']),
                                     ('10.000','9.091'))
                    self.assertEqual(row['fma'],'3')
                    self.assertEqual(row['control_binary_sha256'],sha256(b'base').hexdigest())
                    self.assertEqual(row['trial_binary_sha256'],sha256(b'base' if trial=='copy' else b'early').hexdigest())

    def test_paired_reader(self):
        rows = self.protocol('decoder',kind='duo290')
        self.assertEqual(len(rows),9)
        self.assertTrue(all((r['control'],r['trial'])==('tile286','duo290') for r in rows))
        for fault in ('pair','early','mode','output'):
            with self.subTest(fault=fault):
                self.assertRaises(ValueError,self.protocol,'decoder',fault,'duo290')

    def protocol(self,trial,corrupt='',kind='tile286'):
        before,after = bench.PAIRS[trial]
        expected = ['stock','base','early']+9*[before,after,before]
        seen = []
        def run(cmd,**kwargs):
            exe,pol,layout,workers,banks,td,n,zone = cmd
            arm = expected[len(seen)]
            early = int(arm=='early')
            timed = len(seen)>=3
            selected = int(arm!='stock')
            env = kwargs['env']
            self.assertEqual((exe,pol),(bins[early],'first' if selected else 'stock'))
            self.assertEqual((layout,workers,banks,td),('fan-21','4','1','19'))
            self.assertEqual((n,zone),('64','0') if timed else ('0','-1'))
            self.assertEqual(env['DS4_TEST_PLANES233'],str(selected))
            mask = Path(env['DS4_TEST_PLANES233_FILE'])
            self.assertEqual(mask.read_bytes(),b'XS238v1\n\x01'+bytes(15359))
            seen.append(arm)
            ns,uj = ((20_000_000,20) if arm==after else (22_000_000,22)) if timed else (0,0)
            count = 64 if timed else 1
            if len(seen)==5:
                if corrupt=='mask':
                    mask.write_bytes(b'wrong')
                elif corrupt=='exe':
                    exe.write_bytes(b'changed')
                elif corrupt=='range':
                    uj=100
            fma = 1 if corrupt=='mode' and len(seen)==5 else 3
            ready = 'ds4: tile238 ready full=1 mixed=0 skipped=0 bytes=9676800\n' if selected else ''
            rows = 'ds4: tile238 selected gate_up\nds4: tile238 selected down\n' if selected else ''
            marker = f'early={early}'
            if kind=='duo290':
                marker = f'early={int(corrupt!="early")} pair={early ^ int(corrupt=="pair")}'
            log = (ready+f'copies287 policy={pol} {marker} picked={selected}\n'+rows+
                   f'calls256 layout=fan-21 workers=4 banks=1 td=19 calls={count} slots=3 inputs=2 '
                   f'jobs={351*count} fma={fma} ns={ns} uj={uj}')
            result = self.raw if corrupt!='output' or len(seen)!=5 else b'X'*len(self.raw)
            return sp.CompletedProcess(cmd,0,result,log.encode())

        with tempfile.TemporaryDirectory() as path, patch.object(bench.sp,'run',run):
            root=Path(path)
            bins=(root/'control',root/'candidate')
            for path,data in zip(bins,(b'base',b'early'),strict=True):
                path.write_bytes(data)
            out=bench.exercise(root,bins,{},self.case,kind,policy='first',trial=trial,zone=0,limit=100)
        self.assertEqual(seen,expected)
        return list(csv.DictReader(io.StringIO(out)))

    def test_corruption(self):
        for fault in ('mask','exe','mode','range','output'):
            with self.subTest(fault=fault):
                self.assertRaises(ValueError,self.protocol,'decoder',fault)


if __name__=='__main__':
    unittest.main()
