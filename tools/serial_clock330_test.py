"""Paired clock checks with delayed payloads and multiple generation spans."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from serial327 import compare
from serial327_test import scenario
from serial_clock330 import historical, maya_spans


def engine_fixture(root, workload='A1', *, resume=False, logs=False):
    paths = scenario(root, workload)
    for path in paths:
        doc = json.loads(path.read_text())
        lines = []
        with path.with_name(path.stem+'-requests.csv').open() as source:
            for t, row in zip(csv.DictReader(source), doc['requests'], strict=True):
                got = 700000000 + round(float(t['start_s'])*1e6)
                first = got + 150000
                end = first + round((float(t['end_s'])-float(t['first_s']))*1e6)
                spans = [dict(got_us=got, first_us=first, end_us=end, generated=row['out'],
                              draft=5, acc=3, rounds=row['rounds'])]
                if resume and row['request'] == 2:
                    spans = [dict(got_us=got, first_us=first, end_us=first+1200000,
                                  generated=51, draft=3, acc=2, rounds=49),
                             dict(got_us=first+1350000, first_us=first+1750000, end_us=end,
                                  generated=50, draft=2, acc=1, rounds=48)]
                if not logs:
                    row['engine_spans'] = spans
                for s in spans:
                    g, f, e = (s[k]/1000 for k in ('got_us','first_us','end_us'))
                    lines += ['unrelated line',
                              f'maya ds4 serve: trace got={g:.1f} parsed={g+1:.1f} read_start={g+2:.1f} '
                              f'read_end={f-1:.1f} first_t={f:.1f} end={e:.1f}',
                              f'maya ds4 serve: rounds142 calls={s["rounds"]} windows=1 generated={s["generated"]} '
                              f'offered={s["draft"]} kept={s["acc"]} decode_ms={e-f+1:.3f} '
                              'draft_calls=4 draft_ms=2.500 verify_ms=65.750']
        if logs:
            path.with_name(path.stem+'-engine.log').write_text('\n'.join(lines)+'\n')
        else:
            path.write_text(json.dumps(doc))
    return paths


class EngineClock(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_historical_counts(self):
        agent, coding, failed = historical()
        for row, counts in ((agent, (17,0)), (coding, (17,3))):
            self.assertEqual(row['quality'], 'pass')
            for n, expected in zip((20,30), counts):
                self.assertEqual(row[f'both_at{n}'], expected)
                self.assertEqual(row[f'only_client_at{n}']+row[f'only_engine_at{n}'], [])
        self.assertEqual(failed['quality'], 'fail')
        self.assertEqual(failed['only_client_at20'], [15])
        self.assertEqual(failed['only_client_at30'], [6,15])

    def test_resumption_gap_and_numeric_logs(self):
        for workload in ('A1','B1','Qwen4'):
            paths = engine_fixture(self.root, workload, resume=True)
            result = compare(paths, engine=True)
            self.assertEqual(result['rate_scope'], 'engine')
            self.assertEqual(result['wins_over_both'], 6)
            self.assertAlmostEqual(result['phases']['B']['engine_tps'], 100/3)
            packet = compare(paths, engine=True, export=True)
            self.assertEqual(packet['rate_scope'], 'engine')
            sample = packet['arms'][1]['samples'][0]
            self.assertAlmostEqual(sample['wall_s'], 3.15)
            self.assertAlmostEqual(sample['tps'], 100/3)
            self.assertAlmostEqual(sample['ttft_s'], 0.15)
            self.assertNotIn('private-', json.dumps([result,packet]))
            self.assertNotIn('got_us', json.dumps([result,packet]))
            if workload != 'Qwen4':
                paths = engine_fixture(self.root, workload, resume=True, logs=True)
                self.assertEqual(packet, compare(paths, engine=True, export=True))

    def test_buffered_delivery_cannot_speed_up_engine(self):
        paths = engine_fixture(self.root)
        for path in (paths[0], paths[2]):
            doc = json.loads(path.read_text())
            for row in doc['requests']:
                row['engine_spans'][0]['end_us'] -= 1000000
            path.write_text(json.dumps(doc))
        request = self.root/'trial-requests.csv'
        with request.open() as f:
            windows = list(csv.DictReader(f))
        windows[1]['first_s'] = str(float(windows[1]['end_s'])-0.00339)
        with request.open('w', newline='') as f:
            out = csv.DictWriter(f, fieldnames=windows[0])
            out.writeheader()
            out.writerows(windows)
        report = compare(paths, engine=True)
        self.assertEqual(report['wins_over_both'], 0)
        self.assertEqual(report['gain_pct']['engine_tps'], 0)
        self.assertEqual(compare(paths)['wins_over_both'], 6)
        marks = report['phases']['B']
        self.assertGreater(marks['client_tps'], marks['engine_tps'])
        self.assertAlmostEqual(marks['engine_tps'], 100/3)
        packet = compare(paths, engine=True, export=True)
        self.assertAlmostEqual(packet['arms'][1]['samples'][0]['tps'], 100/3)
        self.assertEqual(compare(paths, export=True)['rate_scope'], 'client')

    def test_invalid_engine_evidence(self):
        paths = engine_fixture(self.root, 'Qwen4')
        base = json.loads(paths[1].read_text())
        item = base['requests'][1]
        span, = item['engine_spans']
        for values in (dict(first_us=True), dict(got_us=0), dict(end_us=span['first_us']),
                       dict(first_us=span['first_us']+200000), dict(end_us=span['end_us']+200000),
                       dict(generated=99), dict(generated=102), dict(draft=6), dict(rounds=98)):
            item['engine_spans'] = [{**span, **values}]
            paths[1].write_text(json.dumps(base))
            with self.assertRaises(ValueError):
                compare(paths, engine=True, export=True)
        item['engine_spans'] = [span,span]
        paths[1].write_text(json.dumps(base))
        with self.assertRaisesRegex(ValueError, 'extra engine span'):
            compare(paths, engine=True)
        del item['engine_spans']
        paths[1].write_text(json.dumps(base))
        with self.assertRaisesRegex(ValueError, 'partial engine coverage'):
            compare(paths, engine=True)

    def test_changed_continuation_layout(self):
        paths = engine_fixture(self.root, 'B1', resume=True)
        doc = json.loads(paths[1].read_text())
        r = doc['requests'][1]
        a, b = r['engine_spans']
        r['engine_spans'] = [{**a, 'end_us':b['end_us'], 'generated':101, 'rounds':97, 'acc':3, 'draft':5}]
        paths[1].write_text(json.dumps(doc))
        result = compare(paths, engine=True)
        self.assertEqual(result['first_difference'], {'trial':dict(request=2, field='span_layout')})
        self.assertNotIn('wins_over_both', result)
        with self.assertRaisesRegex(ValueError, 'unequal work'):
            compare(paths, engine=True, export=True)

    def test_log_loss_and_orphan_counters(self):
        paths = engine_fixture(self.root, 'A1', logs=True)
        path = self.root/'trial-engine.log'
        lines = path.read_text().splitlines()
        for broken in (lines[2:], lines[:-1], lines[:2]+lines[3:],
                       [*lines[:2], lines[2].replace('3001.000','3011.000'), *lines[3:]]):
            path.write_text('\n'.join(broken))
            with self.assertRaises(ValueError):
                list(maya_spans(path))
        for broken in (lines[:-3], lines+lines[:3]):
            path.write_text('\n'.join(broken))
            with self.assertRaises(ValueError):
                compare(paths, engine=True)

    def test_no_mixed_sources_or_stale_session(self):
        paths = engine_fixture(self.root)
        doc = json.loads(paths[1].read_text())
        last, = doc['requests'][-1]['engine_spans']
        for field in ('got_us','first_us','end_us'):
            last[field] += 10000000
        paths[1].write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, 'exceeds task time'):
            compare(paths, engine=True)
        for row in doc['requests']:
            del row['engine_spans']
        paths[1].write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, 'mixed sources'):
            compare(paths, engine=True)


if __name__ == '__main__':
    unittest.main()
