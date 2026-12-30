#!/usr/bin/env python3
"""Synthetic timings, capture integrity and public Linux image checks."""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
from maya_cost230 import capture, parse, report
from maya_startup155 import TIMEOUT
from maya_startup155_test import BASE


FIRST = 'cost230_row 1 1 3 2 0 1 3 1000000 2000000 1000000 2000000 0 1'
SECOND = 'cost230_row 2 4 2 1 1 1 4 1500000 1000000 500000 2000000 1 0'
SAMPLE = ['cost230_begin 1', FIRST, SECOND, 'cost230_end 2 0 0 0 0 2']


class Cost(unittest.TestCase):
    def test_startup(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'session.log'
            for session in (BASE, BASE[:-1], BASE+[TIMEOUT], BASE+BASE):
                path.write_text('\n'.join(session + SAMPLE) + '\n')
                if session == BASE:
                    with contextlib.redirect_stderr(io.StringIO()):
                        self.assertEqual(capture(path),parse(SAMPLE)[0])
                else:
                    self.assertRaises(ValueError, capture, path)

    def test_report(self):
        lines = [*SAMPLE[:2],
                 'cost230_row 1 1 4 0 0 2 8 800000 0 0 800000 0 0',
                 'cost230_row 2 2 0 2 0 2 0 0 1000000 0 1000000 0 0',
                 'cost230_row 2 2 1 2 0 1 1 500 1000 0 1700 0 1',
                 SECOND, 'cost230_end 13 3 2 1 0 5']
        rows, end = parse(lines)
        self.assertEqual((end.pending,end.empty,end.excluded), (1,3,2))
        out = io.StringIO()
        report(rows,out)
        a,b,c,d,e = list(csv.DictReader(out.getvalue().splitlines()))
        self.assertEqual([a[k] for k in ('down','width','mean_cpu_us','mean_transfer_us',
                          'mean_overlap_us','mean_span_us','cpu_last','transfer_last')],
                         ['IQ1_S','1','1000.000','2000.000','1000.000','2000.000','0','1'])
        self.assertEqual(e['down'],'IQ2_XXS')
        cpu,link = 'cpu_us_per_entry_after_setup','transfer_us_per_pull_after_setup'
        self.assertEqual([row[cpu] for row in (a,b,c,d,e)],['289.000','66.750','','-131.500',''])
        self.assertEqual([row[link] for row in (a,b,c,d,e)],['986.000','','236.500','-13.000','973.000'])

    def test_damage(self):
        for i in range(len(SAMPLE)):
            self.assertRaises(ValueError,parse,SAMPLE[:i]+SAMPLE[i+1:])
            self.assertRaises(ValueError,parse,SAMPLE[:i+1]+SAMPLE[i:])
        for line in ('cost230_end 3 0 0 0 1 2','cost230_end 4 0 0 2 0 2',
                     'cost230_end 2 0 0 0 0 1','cost230_end 3 0 0 0 0 2',
                     'cost230_end 2 0 0 0 0 2 ','cost230_end 2 0 0 0 0 2 extra'):
            self.assertRaises(ValueError,parse,SAMPLE[:-1]+[line])
        for line in (FIRST+' 1',' '+FIRST, 'cost230_bad 0', *[
                ' '.join((FIRST.split()[:i]+[v]+FIRST.split()[i+1:]))
                for i,v in ((1,'0'), (2,'17'), (3,'-1'), (4,'17'), (5,'1'), (6,'00'), (7,'4'),
                            (8,'1e6'), (9,str(2**64)), (10,'1100000'), (11,'2000001'),
                            (12,'1'), (13,'2'), (8,'0'), (8,'60000000001'))]):
            self.assertRaises(ValueError,parse,[SAMPLE[0],line,*SAMPLE[2:]])
        for line in (FIRST[:-3]+'1 0',FIRST.replace('1000000 2000000 0 1','0 3000000 0 0')):
            self.assertRaises(ValueError,parse,[SAMPLE[0], line, SECOND, SAMPLE[3]])
        self.assertRaises(ValueError,parse,[SAMPLE[0],FIRST,SECOND.replace('2 4 2 1 1','1 4 2 1 1'),SAMPLE[3]])
        self.assertRaises(ValueError,parse,[SAMPLE[0],SECOND,FIRST,SAMPLE[3]])

    def test_link(self):
        docs = Path(__file__).resolve().parents[1]/'docs/data'
        def load(name):
            with (docs/name).open() as file:
                return list(csv.DictReader(file))
        base, observer = load('maya-cost230-linux.csv')
        self.assertEqual(base,load('maya-linux.csv')[0])
        self.assertEqual(observer['arm'],'cost230')
        self.assertNotEqual(base['binary_sha256'],observer['binary_sha256'])
        self.assertEqual(int(observer['binary_bytes']),57165784)
        for k in ('hip_bytes','device_images','descriptors','iq_index'):
            self.assertEqual(observer[k],base[k])


if __name__ == '__main__':
    unittest.main()
