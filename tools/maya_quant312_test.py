#!/usr/bin/env python3
"""Reject silent fallback, missing groups, bad counters and invalid timing brackets."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
import maya_quant312 as q


class Calls(unittest.TestCase):
    def setUp(self):
        self.case = q.calls.Case('fan-21',4,1,19,'serial')
        self.rows = ['audit312 blocks=201',
                     'calls312 layout=fan-21 workers=4 banks=1 td=19 calls=1 slots=3 inputs=2 '
                     'jobs=351 own=0 active=1 ns=0 uj=0']
        self.raw = bytes(self.case.size*2)

    def verify(self, lines, raw=None, **kw):
        with patch.object(q.platform,'machine',return_value=kw.get('host','arm64')):
            return q.inspect(self.case,'quant311',kw.get('passes',0),kw.get('energy',False),
                             lines,self.raw if raw is None else raw,kw.get('audit',True))

    def test_exact_dispatch(self):
        self.assertEqual(self.verify(self.rows),('ggml',0,0))
        for old,new in (('201','200'),('active=1','active=0'),('351','350'),('inputs=2','inputs=3'),
                        ('slots=3','slots=4'),('own=0','own=1'),('ns=0','ns=1'),('uj=0','uj=1')):
            with self.subTest(field=old), self.assertRaises(ValueError):
                self.verify([v.replace(old,new) for v in self.rows])
        for rows in (self.rows[:1],self.rows[1:],self.rows*2):
            with self.assertRaises(ValueError):
                self.verify(rows)
        for data in (self.raw[:-1],self.raw[:-1]+b'!'):
            with self.assertRaises(ValueError):
                self.verify(self.rows,data)

    def test_reader(self):
        lines = [v.replace('own=0','own=1') for v in self.rows]
        self.assertEqual(self.verify(['reader312 fma=3',*lines],host='x86_64'),('maya-3',0,0))
        for prefix in ([],['reader312 fma=4'],['reader312 fma=1']*2):
            with self.assertRaises(ValueError):
                self.verify([*prefix,*lines],host='x86_64')

    def test_timing_without_counters(self):
        row = (self.rows[1].replace('calls=1','calls=64').replace('351','22464')
               .replace('ns=0','ns=12345678').replace('uj=0','uj=56'))
        self.assertEqual(self.verify([row],passes=64,audit=False,energy=True),('ggml',12345678,56))
        for bad in ([row.replace('12345678','9999999')],[row.replace('uj=56','uj=0')],[self.rows[0],row]):
            with self.assertRaises(ValueError):
                self.verify(bad,passes=64,audit=False,energy=True)

    def test_series(self):
        text = q.TABLE.read_text()
        rows = q.summarize(text,True)
        self.assertEqual(len(rows),12)
        self.assertEqual(sum(int(r['wins']) for r in rows),103)
        for data in (text.rsplit('\n',2)[0],text.replace('no_clear_win','faster',1),
                     text.replace('fan-21','fan-1',1),text.replace('arm64','x86_64',1),
                     text.replace(',64,1,',',64,2,',1),text.replace('serial','unknown',1)):
            with self.assertRaises(ValueError):
                q.summarize(data,True)

    def test_plans(self):
        self.assertEqual(len(set(q.matrix())),36)
        self.assertLessEqual(set(q.profile()),set(q.matrix()))
        for case in q.matrix():
            a,b = [q.settings(case,arm) for arm in q.ARMS]
            self.assertEqual({k for k in a if b[k]!=a[k]}, {'DS4_TEST_QUANT311'})

    def test_pool_matrix(self):
        cases = [q.calls.Case(layout, 15, banks, td, 'serial') for layout, banks, td in q.pool_cases()]
        self.assertEqual(len(set(cases)), 12)
        self.assertEqual(sum(c.jobs * c.banks for c in cases), 7488)
        self.assertEqual(sum(c.banks + 1 for c in cases), 30)
        self.assertEqual(sum((c.banks + 1) * c.size for c in cases), 17256448)

    def test_pool_controls(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / 'build').mkdir()
            (root / 'build/quant312').write_bytes(b'fixture')
            for fault in ('none', 'trial', 'last', 'count', 'jobs', 'reader'):
                actual = []

                def fake_run(command, **kw):
                    actual.append(command[3])
                    self.assertEqual(command[1], 'stock')
                    self.assertEqual(kw['env']['DS4_TEST_QUANT311'], '0')
                    count = 15 if fault == 'count' else int(command[3])
                    marker = self.rows[1].replace('workers=4', f'workers={count}').replace('active=1', 'active=0')
                    if fault == 'jobs':
                        marker = marker.replace('jobs=351', 'jobs=350')
                    if fault == 'reader' and len(actual) == 2:
                        marker = marker.replace('own=0', 'own=1')
                    bad = (fault, len(actual)) in (('trial', 2), ('last', 3))
                    output = bytearray(self.raw)
                    if bad:
                        output[0] = output[self.case.size] = 1
                    return q.sp.CompletedProcess(command, 0, bytes(output), (marker+'\nreader312 fma=3').encode())

                with patch.object(q.sp, 'run', side_effect=fake_run), patch.object(sys, 'stderr'), \
                        patch.object(q.platform, 'machine', return_value='x86_64'), \
                        patch.object(q, 'pool_cases', return_value=[('fan-21', 1, 19)]):
                    if fault == 'none':
                        q.pool_check(root, {})
                        self.assertEqual(actual, ['15', '12', '15'])
                    else:
                        with self.subTest(fault=fault), self.assertRaises(ValueError):
                            q.pool_check(root, {})


if __name__ == '__main__':
    unittest.main()
