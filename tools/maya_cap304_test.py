#!/usr/bin/env python3
"""Check model bounds, profiles and the host-only table used in the cap304 overlay."""
import csv
import os
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import tempfile
import unittest

import maya_cap304 as a


class TestLimit(unittest.TestCase):
    def test_exact(self):
        for blob in (a.c.IQ1,a.c.IQ2):
            for n in range(37):
                cpu = a.terms(blob,n)[0]
                for b in a.FORMATS:
                    for rate in a.RATES:
                        for mbps in (32000,40000,76800):
                            cap = a.limit(blob,n,b,mbps,rate)
                            values = [a.elapsed(blob,n,k,b,mbps,rate) for k in range(cpu+1)]
                            for h in range(cpu+1):
                                self.assertEqual(min(cap,h),values.index(min(values[:h+1])))
        for i,bad in enumerate((0,37,5,50,0,0)):
            case=[a.c.IQ1,1,1,70,40000,150]
            case[i]=bad
            self.assertRaises(ValueError,a.elapsed,*case)

    def test_aggregate(self):
        with a.DATA.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows),492)
        by_key = {tuple(r[k] for k in tuple(r)[:7]):r for r in rows}
        self.assertEqual(len(by_key),len(rows))
        for r in rows:
            self.assertLessEqual(int(r['used']),int(r['hits']))
            self.assertLessEqual(int(r['used_extra_bytes']),int(r['extra_bytes']))
            if (r['mbps'],r['rate_pct'])==(r['plan_mbps'],r['plan_rate_pct']):
                self.assertEqual(int(r['regressed_visits']),0)
                self.assertGreaterEqual(float(r['limited_pct']),max(0,float(r['always_pct'])))
        def row(mbps,plan):
            return by_key['held','4','70',str(mbps),'150',str(plan),'150']
        self.assertEqual(row(40000,40000)['used'],'27092')
        self.assertEqual(row(40000,40000)['used_extra_bytes'],'65825280000')
        self.assertEqual(row(32000,40000)['limited_pct'],'-1.2850')
        self.assertEqual(row(32000,32000)['limited_pct'],'0.0612')
        self.assertEqual(row(76800,76800)['always_pct'],'1.7027')

    def test_controller(self):
        cc = shlex.split(os.environ.get('CXX','c++'))
        if not shutil.which(cc[0]):
            self.skipTest('C++ compiler unavailable')
        with tempfile.TemporaryDirectory() as name:
            exe = Path(name)/'limit'
            sp.run([*cc,'-std=c++20','-O2','-Wall','-Wextra','-Werror',
                    str(Path(__file__).with_suffix('.cpp')),'-o',exe],check=True)
            for on,bw,rate,mode in [('0','40000','150','off'),('10','40000','150','off'),
                                    ('1','','150','invalid'),('1','40000','1','invalid'),
                                    ('1','40000','150','active')]:
                env = dict(os.environ,DS4_TEST_CAP304=on,DS4_TEST_CAP304_MBPS=bw,DS4_TEST_CAP304_RATE=rate)
                r = sp.run([exe],env=env,capture_output=True,check=True,text=True,timeout=30)
                self.assertEqual(r.stderr,dict(off='',active='ds4: cap304 mbps=40000 rate=150\n',
                                                invalid='ds4: cap304 invalid parameters\n')[mode])
                self.assertEqual(r.stdout,'active\n' if mode=='active' else
                                 'PASS  486336 exact copy limits, 486336 sparse masks and inactive paths\n')


if __name__=='__main__':
    unittest.main()
