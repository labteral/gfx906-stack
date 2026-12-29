"""Regression cases for resumed generation, serial attribution, quality and power."""
import csv
from pathlib import Path
import tempfile
import unittest

from maya_power import matched
from maya_rounds142 import (DATA, KEYS, MARKER, audit, bracket, link, parse,
                            requests, selected, workload)


class TestSessions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b, cls.bad = [list(audit(DATA, k)) for k in KEYS]
        cls.spans = selected(DATA, KEYS[0], 'maya-decode.csv')
        cls.rows = requests()[KEYS[0]]

    def test_quality(self):
        for group, n, hits, tps in ((self.a, 4, 17, 22.610), (self.b, 5, 17, 23.923)):
            self.assertEqual(len(group), n + 1)
            whole = group[0]
            self.assertEqual(whole['requests_at20'], hits)
            self.assertEqual(whole['quality'], 'pass')
            self.assertAlmostEqual(whole['engine_tps'], tps, places=3)
            self.assertTrue(all(r['engine_tps'] >= 20 for r in group[1:]))
            for k in ('tokens', 'verified', 'offered', 'kept', 'estimated_rounds', 'requests', 'timed'):
                self.assertEqual(whole[k], sum(r[k] for r in group[1:]))
            self.assertGreater(whole['gpu_wh'], sum(r['gpu_wh'] for r in group[1:]))
        self.assertAlmostEqual(self.bad[0]['engine_tps'], 25.814, places=3)
        self.assertEqual(self.bad[0]['quality'], 'fail')
        self.assertEqual(self.b[0]['timed'], self.b[0]['requests'] - 1)
        self.assertEqual(self.a[0]['spans'], self.a[0]['requests'] + 1)

    def test_bracket(self):
        left = list(audit(DATA, ('108', 'A1', 'solo')))
        right = list(audit(DATA, ('110', 'A1', 'solo')))
        self.assertEqual(workload(DATA, ('108', 'A1', 'solo')), workload(DATA, ('110', 'A1', 'solo')))
        result = list(bracket([left, self.a, right]))
        self.assertEqual([r['control'] for r in result], ['before', 'after'])
        self.assertTrue(all(r['matching_counts'] == 0 and not r['every_request_at30'] for r in result))
        self.assertTrue(all(r['memory_checks'] == 3 for r in result))
        with self.assertRaisesRegex(ValueError, 'allocation failure'):
            list(bracket([left, list(audit(DATA, ('117', 'A1', 'solo'))), right]))
        for groups in ([left, self.a, left], [left, self.b, right], [left, right],
                       [self.b, self.bad, list(audit(DATA, ('123', 'B1', 'solo')))]):
            with self.assertRaises(ValueError):
                list(bracket(groups))

    def test_continuation_and_direct(self):
        direct = []
        for s in self.spans:
            part = '' if s['span'] == '1' else '2'
            ms = self.rows[int(s['request'])-1]['decode_ms'+part]
            calls = int(s['verified']) - int(s['offered'])
            # Synthetic records exercise the join. Published sessions predate patch 142.
            windows = (int(s['offered']) + 14) // 15
            direct.append(parse(MARKER + f"calls={calls} windows={windows} generated={s['generated']} "
                                f"offered={s['offered']} kept={s['kept']} decode_ms={ms}.000 "
                                "draft_calls=0 draft_ms=0.000 verify_ms=0.000"))
        link(self.spans, self.rows, direct)
        resume = next(i for i, s in enumerate(self.spans) if s['span'] == '2')
        for field in ('generated', 'calls', 'decode_ms', 'offered', 'kept'):
            bad = direct.copy()
            bad[resume] = dict(bad[resume], **{field: bad[resume][field] + 1})
            with self.assertRaises(ValueError):
                link(self.spans, self.rows, bad)
        for spans, logs in ((self.spans, direct[:-1]), (self.spans[:-1], direct),
                            (self.spans[::-1], direct)):
            with self.assertRaises(ValueError):
                link(spans, self.rows, logs)
        for invalid in ('calls=0', 'calls=1 windows=2 generated=2 offered=1 kept=0 decode_ms=1.500 '
                        'draft_calls=0 draft_ms=0.000 verify_ms=0.000'):
            with self.assertRaises(ValueError):
                parse(MARKER + invalid)

    def test_power_join(self):
        with self.assertRaisesRegex(ValueError, 'coverage'):
            list(audit(DATA, ('105', 'A1', 'repeat')))
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            power = root/'maya-power-1-a1-solo.csv'
            power.write_text('time_s,watts\n0,50\n0.25,100\n0.5,50\n')
            (root/'maya-resume.csv').write_text('run,task,arm,request,generated,generated2,ttft_ms\n'
                                                '1,A1,solo,1,7,2,100\n')
            with power.with_name(power.stem+'-requests.csv').open('w') as f:
                writer = csv.writer(f)
                writer.writerow('request start_s first_s end_s generated'.split())
                writer.writerow((1, 0, .1, .5, 9))
            self.assertEqual(matched(power)[3][0][-1], 8)
            for record in ('1,0,0.1,0.5,10', '1,0,0.11,0.5,9', '1,0,0.1,inf,9', '1,0,nan,0.5,9'):
                power.with_name(power.stem+'-requests.csv').write_text('request,start_s,first_s,end_s,generated\n'
                                                                      + record + '\n')
                with self.assertRaises(ValueError):
                    matched(power)


if __name__ == '__main__':
    unittest.main()
