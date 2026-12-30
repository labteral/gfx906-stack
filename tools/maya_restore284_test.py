#!/usr/bin/env python3
"""Offline checks for linked code, incomplete probes and synthetic timing arithmetic."""
import csv
from fractions import Fraction
import sys
import unittest
sys.dont_write_bytecode=True
import maya_restore284 as build
import maya_restore284_time as probe


def fixture():
    rows=[','.join(probe.FIELDS)]
    for count in (3,2):
        for j in range(1,10):
            for k,ms in enumerate((5.6,6.4,6.0)):
                rows.append(f'2,{count},{j},{k},8,{ms:.6f}')
    log=('PASS  restore284 HIP lds=2 matrices=3 bytes=6912000\n'
         'PASS  restore284 HIP lds=2 matrices=2 bytes=4608000\n'
         'PASS  restore284 4194304 index pairs, 230400 interleaved records, 11520000 bytes, 4 negative controls\n')
    return rows,log


class Restore(unittest.TestCase):
    def test_artifacts(self):
        with build.DATA.open() as f:
            rows=list(csv.DictReader(f))
        build.audit(rows)
        self.assertRaises(ValueError,build.audit,rows[:-1])
        for i,k,v in ((0,'text_bytes','1'),(1,'barriers','1'),(2,'kernel','restore'),
                      (3,'lds','1728'),(5,'global_lookup_sites','1'),(4,'linux_sha256','a'*64)):
            wrong=rows.copy()
            wrong[i]=dict(rows[i],**{k:v})
            self.assertRaises(ValueError,build.audit,wrong)

    def test_timing(self):
        rows,log=fixture()
        mode,stats=probe.read(rows,log)
        self.assertEqual(mode,2)
        for v in stats.values():
            self.assertEqual(v,(700,800,100,Fraction(1,14)))
        for broken in (rows[:-1],rows+rows[1:2],rows[:1]+rows[2:]+rows[1:2]):
            self.assertRaises(ValueError,probe.read,broken,log)
        for replacement in ('nan','0.000000','-1.000000','1.000000,0'):
            self.assertRaises(ValueError,probe.read,[*rows[:1],rows[1].replace('5.600000',replacement),*rows[2:]],log)
        for bad in (log.splitlines()[0],log+'diagnostic\n',log.replace('lds=2','lds=1')):
            self.assertRaises(ValueError,probe.read,rows,bad)

    def test_surcharge_once(self):
        # Substituting exactly the 283 wire increment must recover both
        # published width ranges, with no second charge for bytes moved.
        model=probe.replay
        stats={blob:(0,0,Fraction(model.price(blob,58),model.UNIT),0) for blob in (probe.IQ1,probe.IQ2)}
        estimates=list(probe.estimates(0,stats))
        self.assertEqual(len(estimates),12)
        expected={}
        for name in ('summary','overall'):
            with probe.BASE.with_name('maya-replace283-'+name+'.csv').open() as f:
                for r in csv.DictReader(f):
                    if r['gb']=='4' and r['policy']=='priced':
                        expected[r['fold'],r['widths']]=r
        for row in estimates:
            key='saving_pct_'+str(row['cpu_rate_pct'])
            self.assertEqual(row['modeled_saving_pct'],expected[row['fold'],row['widths']][key])


if __name__=='__main__':
    unittest.main()
