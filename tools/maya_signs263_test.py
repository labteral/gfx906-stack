#!/usr/bin/env python3
"""Check the CPU IQ2_XXS schedule, dispatch and held group totals without the model."""
import csv
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
from maya_signs263 import FAULT, check_fault, linked
from maya_signs263_schedule import FIELDS, through, validate
from unittest.mock import patch

DATA = Path(__file__).resolve().parents[1]/'docs/data'


class Signs(unittest.TestCase):
    def test_denominator(self):
        with (DATA/'maya-reuse.csv').open() as stream:
            rows = [r for r in csv.DictReader(stream)
                    if (r['scope'],r['policy'],r['lane'])==('held','rank131','cpu')]
        self.assertEqual(sum(int(r['n1']) for r in rows),404882)
        self.assertEqual(sum(int(r['n1']) for r in rows if r['down']=='IQ2_XXS'),128285)

    def test_schedule(self):
        with (DATA/'maya-signs263.csv').open() as stream:
            records = csv.DictReader(stream)
            rows = list(records)
            self.assertEqual(tuple(records.fieldnames),FIELDS)
        self.assertEqual([r['arm'] for r in rows],['basic','iq2v263','signs263','prepare'])
        self.assertEqual(len(set(r['loop_sha256'] for r in rows)),4)
        self.assertEqual(rows[2]['object_sha256'],rows[3]['object_sha256'])
        for r in rows:
            self.assertTrue(all(re.fullmatch('[a-f0-9]{64}',r[k]) for k in FIELDS[1:3]))
        self.assertEqual([(int(r['loads']),int(r['stores'])) for r in rows],[(94,1),(98,1),(86,0),(8,8)])
        for k,expected in [('noalias',30666),('ordered',30972)]:
            self.assertEqual(rows[3][k+'576'],'')
            self.assertEqual(int(rows[2][k+'576'])+int(rows[3][k+'9']),expected)
            self.assertLess(expected,int(rows[1][k+'576']))

    def test_branch(self):
        branch = 'jne\t.LBB1_1'
        code = ['vpsignb','vpmaddubsw','vpmaddwd']*8+[
            'vcvtdq2ps','vcvtph2ps','vfmadd231ps','addq\t$66, %r14',branch]
        self.assertEqual(validate('signs263',through(code+['retq'],branch),[branch]),code)
        for bad in (code[1:],code[:-1],code+['callq\tother']):
            self.assertRaises(ValueError,validate,'signs263',bad,[branch])
        self.assertRaises(ValueError,through,code+[branch],branch)

    def test_fault_snapshots(self):
        baseline = ['iq1','iq2','dispatch,1,0,0'],bytes(5961864)
        stride = 5120*4 + 9*292
        start = 129*stride
        with tempfile.TemporaryDirectory() as work:
            for error in ('','unchanged','zero','multi','activation','iq1','fallback','dispatch'):
                def fake(cmd,env,expected_stderr):
                    self.assertEqual(expected_stderr,FAULT)
                    self.assertEqual(env['DS4_TEST_FAULT323'],'1')
                    self.assertEqual(env['DS4_TEST_SIGNS263'],'1')
                    bypass = 'DS4_TEST_BYPASS323' in env
                    data = bytearray(baseline[1])
                    if bypass and error!='unchanged':
                        for k in range(3):
                            base = start + k*43*stride
                            for j in (1,2,3):
                                data[base+j*5120*4]=1
                            data[base+4*stride+6*5120*4]=1
                        for case,index in [('zero',start),('multi',start+11*stride),
                                           ('activation',start+4*5120*4),('iq1',0)]:
                            if error==case:
                                data[index]=1
                    elif not bypass and error=='fallback':
                        data[start+5120*4]=1
                    cmd[-1].write_bytes(data)
                    count = 184320 if bypass or error=='dispatch' else 0
                    return f'iq1\niq2\ndispatch,1,0,{count}\n'
                with self.subTest(error=error):
                    if error:
                        self.assertRaises(ValueError,check_fault,Path(work),fake,{},baseline)
                    else:
                        check_fault(Path(work),fake,{},baseline)

    @patch('maya_signs263.platform.machine',return_value='x86_64')
    def test_linked_selection(self,_):
        with tempfile.TemporaryDirectory() as work:
            for error in ('missing','extra','bytes','both'):
                def fake(cmd,env,expected_stderr):
                    a,b = int(env['DS4_TEST_SIGNS263']),int(env['DS4_TEST_IQ2V263'])
                    mode = (a+2*b) if a!=b else 0
                    self.assertEqual(expected_stderr,f'ds4: signs263 mode={mode}\n' if mode else '')
                    amount = 184320 if mode else 0
                    if error=='missing' and mode==2:
                        amount=0
                    if error=='extra' and mode==1:
                        amount+=1
                    if error=='both' and a and b:
                        amount=184320
                    cmd[-1].write_bytes(bytes([int(error=='bytes' and mode==1)])+bytes(5961863))
                    return 'iq1\niq2\ndispatch,1,0,'+str(amount)+'\n'
                with self.subTest(error=error),self.assertRaises(ValueError):
                    linked(Path(work),fake,{'DS4_LANE_XQ':'0'})


if __name__=='__main__':
    unittest.main()
