"""Synthetic private sidecars and full-window checks for single-session Radeon trials."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from serial327 import compare, published, task


def scenario(root, workload='A1', speeds=None):
    paths = []
    for arm, name in enumerate(('before','trial','after')):
        path = root / (name+'.json')
        paths.append(path)
        samples, windows = [], []
        time = 0.25
        for i in range(7):
            out = 10 if i == 0 else 101
            duration = (speeds[arm][i] if speeds else (3.0 if arm == 1 else 4.0))
            first = time+0.25
            end = first+duration
            windows.append((i+1, time, first, end, out))
            time = end+0.25
            samples.append(dict(request=i+1, turn=min(i+1,5 if workload == 'B1' else 4),
                                input_id='private-in-'+str(i),output_id='private-out-'+str(i),
                                prompt=800, cached=500, out=out, finish='stop', draft=5, acc=3,
                                rounds=out-4, ok=True))
        with path.with_suffix('.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(('time_s','watts'))
            for j in range(151):
                w.writerow((j/4,120))
        with path.with_name(name+'-requests.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(('request','start_s','first_s','end_s','generated'))
            w.writerows(windows)
        path.write_text(json.dumps(dict(session=name,profile='patch' if arm==1 else 'stock',
            workload=workload,fixture='private-label',model='private-build',concurrency=1,task_s=time,
            cpu_s=20,unforced=True,quiet=True,complete=True,quality_ok=True,tools_ok=True,tests_ok=True,
            resources_ok=True,profile_verified=True,warmup_equal=True,same_environment=True,requests=samples)))
    return paths


class Serial(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.root = Path(context.name)

    def test_published(self):
        agent, coding, repeat = published()
        self.assertEqual([x['quality'] for x in (agent,coding,repeat)], ['pass','pass','fail'])
        self.assertEqual([round(x['task_wh'], 6) for x in (agent,coding,repeat)],
                         [28.607695,32.831465,40.173706])
        self.assertEqual((coding['requests'],coding['timed']), (19,18))

    def test_all_workloads(self):
        for workload in ('A1','B1','Qwen4'):
            paths = scenario(self.root, workload)
            report = compare(paths)
            self.assertEqual(report['wins_over_both'],6)
            m = report['phases']['B']
            self.assertAlmostEqual(m['mean_gpu_w'],120)
            self.assertAlmostEqual(m['task_wh']*3600,120*m['task_s'])
            self.assertAlmostEqual(m['other_wh']*3600,120*8*.25)
            self.assertAlmostEqual(m['client_tps'],100/3)
            packet = compare(paths,export=True)
            self.assertNotIn('private-',json.dumps([report,packet]))
            self.assertEqual(packet['arms'][0]['samples'][0]['case'],'2')
            self.assertEqual(packet['policy']['mode'],'measured')
            self.assertGreater(packet['policy']['rounding_tps'],0)
            self.assertAlmostEqual(packet['arms'][1]['gpu_j'],120*m['task_s'])

    def test_intersection_and_rounding(self):
        paths = scenario(self.root, speeds=[[4,2,2,4,4,4,4], [3]*7, [4,4,4,2,2,3.00001,4]])
        self.assertEqual(compare(paths)['wins_over_both'],1)

    def test_unmatched_work_and_short_calls(self):
        paths = scenario(self.root)
        for idx,key in ((1,'output_id'),(2,'input_id')):
            doc = json.loads(paths[idx].read_text())
            doc['requests'][0][key] = 'private-change'
            paths[idx].write_text(json.dumps(doc))
        report = compare(paths)
        self.assertEqual(report['first_difference'],{
            'trial':{'request':1,'field':'output_id'},'controls':{'request':1,'field':'input_id'}})
        self.assertNotIn('wins_over_both',report)
        self.assertNotIn('private-',json.dumps(report))
        with self.assertRaises(ValueError):
            compare(paths,export=True)

    def test_rejects_bad_evidence(self):
        paths = scenario(self.root,'B1')
        base = json.loads(paths[1].read_text())
        for change in (dict(quality_ok=False),dict(tools_ok=False),dict(tests_ok=False),
                       dict(profile_verified=False),dict(unforced=False),dict(concurrency=4),
                       dict(concurrency=True),dict(model='wrong'),dict(profile='stock'),dict(warmup_equal=False),
                       dict(task_s=10),dict(session='before'),dict(requests=base['requests'][:-1])):
            paths[1].write_text(json.dumps({**base, **change}))
            with self.assertRaises(ValueError,msg=str(list(change))):
                compare(paths)
        for change in (dict(out=11), dict(concurrency=2),dict(turn=3),dict(input_id=None),
                       dict(request=7),dict(acc=7),dict(ok=False)):
            doc = {**base, 'requests':[{**base['requests'][0],**change},*base['requests'][1:]]}
            paths[1].write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                compare(paths)

    def test_margin_coverage(self):
        paths = scenario(self.root)
        p = paths[1].with_suffix('.csv')
        rows = p.read_text().splitlines()
        p.write_text('\n'.join([rows[0],*rows[2:]])+'\n')
        with self.assertRaisesRegex(ValueError,'uncovered'):
            task(p,24.75)
        p.write_text('\n'.join([*rows[:15],*rows[17:]])+'\n')
        with self.assertRaisesRegex(ValueError,'gap'):
            task(p,24.75)


if __name__ == '__main__':
    unittest.main()
