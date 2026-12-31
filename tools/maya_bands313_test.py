#!/usr/bin/env python3
"""Independent CPU schedule and instrumentation checks. No external checkout."""
import unittest

from maya_bands313 import audit
from maya_bands313_model import bands, check, coverage, finish, model, POLICIES


def marker(state, count):
    return f'ds4: bands313 on={state} calls={count} jobs={101 if state else 117}'


class TestBands313(unittest.TestCase):
    def test_audit(self):
        for state in (0,1):
            a,b,c = (marker(state,n) for n in (1,256,512))
            self.assertEqual(audit(f'other\n{a}\n{b}\nother\n{c}\n',state),512)
            for log in ('',a,b,f'{a}\n{c}',f'{a}\n{a}\n{b}',f'{a}\n{b}\n{b}',
                        f'{a}\n{b}\n{marker(1-state,512)}',f'{a}\n{b} extra',
                        f'{a}\n{b[:-1]}9',f'{a}\n{b}\nds4: bands313 on=',
                        f'{a}\n{b}\n{marker(state,511)}'):
                with self.assertRaises(ValueError):
                    audit(log,state)

    def test_jobs(self):
        check()
        for phase,n,unit,jobs,span in (
                ('gate-up',2304,4,(36,45,42),(192,156,160)),
                ('down',5120,8,(80,640,58),(384,344,352))):
            for policy,total,critical in zip(POLICIES,jobs,span):
                plan = bands(phase,policy)
                self.assertEqual((len(plan),sum(plan)),(total,n))
                self.assertTrue(all(x>0 and x%unit==0 for x in plan))
                self.assertEqual(finish(plan,0,[100]*15,[0]*15),critical*100)
                for k in range(15):
                    speeds = [90+(i+k)%3*10 for i in range(15)]
                    starts = [64*int(i==k) for i in range(15)]
                    times = [100*t for t in starts]
                    for w in plan:
                        i = times.index(min(times))
                        times[i] += w*speeds[i]+400
                    self.assertEqual(finish(plan,4,speeds,starts),max(times))

    def test_limits(self):
        data = {(r['phase'],r['profile'],r['fee_rows']):r for r in model()}
        self.assertEqual(len(data),24)
        self.assertEqual(data['down','equal',4]['wave_rows'],'516.000')
        self.assertEqual(data['down','equal',4]['bands_rows'],'368.000')
        for phase in ('gate-up','down'):
            for fee in (0,1,4):
                self.assertGreater(float(data[phase,'mixed',fee]['change_from_stock_pct']),0)

    def test_scope(self):
        data = {(r['fold'],r['widths']):r for r in coverage()}
        self.assertEqual(len(data),9)
        for fold in ('dev1','dev2','held'):
            for key in ('active_calls','expert_groups','matched_calls','iq1','iq2','jobs_avoided_max'):
                self.assertEqual(data[fold,'1-6'][key],data[fold,'1'][key]+data[fold,'2-6'][key])
        row = data['held','1-6']
        self.assertEqual([row[k] for k in ('active_calls','expert_groups','iq1','iq2','jobs_avoided_max')],
                         [70504,379806,4649,1205,93664])


if __name__ == '__main__':
    unittest.main()
