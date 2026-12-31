#!/usr/bin/env python3
"""Check cohort boundaries and strict observer handling without a GPU."""
import csv
import io
import unittest

from maya_sample150_test import fixture
from maya_ticks226_test import session
from maya_wait315 import COLUMNS, MS, TAIL, archived, observed, report, stats


def table(rows, by_layer=False):
    output = io.StringIO()
    report([('test', rows)], by_layer, output)
    return list(csv.DictReader(output.getvalue().splitlines()))


class Tails(unittest.TestCase):
    def test_inclusive_and_nearest_rank(self):
        times = [MS - 1, MS, 4 * MS - 1, 4 * MS]
        names = [*COLUMNS[9:], *(f'ge{p}_{key}' for p in (1, 4) for key in TAIL)]
        result = dict(zip(names, stats(times, 10 * MS, 20 * MS), strict=True))
        self.assertEqual((result['ge1_count'], result['ge4_count']), (3, 1))
        self.assertEqual((result['ge1_ms'], result['ge4_ms']), ('8.999999', '4.000000'))
        self.assertEqual((result['ge4_sampled_pct'], result['ge4_session_pct']), ('40.000000', '20.000000'))
        self.assertEqual(result['p50_ms'], '1.000000')
        self.assertEqual(list(stats(range(1, 101), MS, MS))[3:7],
                         ['0.000050', '0.000095', '0.000099', '0.000100'])

    def test_unknown_counts_stay_unknown(self):
        for task, count, fetch, wait in (('A1', 852, 56, 1), ('B1', 1368, 104, 2)):
            rows = table(archived(task))
            self.assertTrue(all(r['cpu_experts'] == r['pulls'] == r['scheduled_bytes'] == 'unknown'
                                for r in rows))
            for stage in ('wait', 'fetch'):
                summary, = [r for r in rows if r['interval'] == stage and r['width'] == 'all']
                widths = [r for r in rows if r['interval'] == stage and r['width'] != 'all']
                self.assertEqual(int(summary['visits']), count)
                self.assertEqual(sum(int(r['visits']) for r in widths), count)
                self.assertEqual(int(summary['ge4_count']), fetch if stage == 'fetch' else 0)
                if stage == 'wait':
                    self.assertEqual(int(summary['ge1_count']), wait)
                for key in ('ge1_count', 'ge4_count'):
                    self.assertEqual(sum(int(r[key]) for r in widths), int(summary[key]))

    def test_cpu_count_is_independent_of_elapsed_time(self):
        lines = fixture((1, 3, 3), zero=True)
        fields = lines[0].split()
        fields[-3] = '4.000000'
        lines[0] = ' '.join(fields)
        observed_rows = observed(lines)
        waits = [r for r in table(observed_rows) if r['interval'] == 'wait']
        self.assertEqual([r['cpu_experts'] for r in waits], ['0', '1-3', '4-6', '0', '1-3', '7+'])
        self.assertEqual((waits[0]['ge4_count'], waits[0]['ge4_interval_pct']), ('1', '100.000000'))
        self.assertTrue(all(r['ge1_interval_pct'] == '' and r['ge1_sampled_pct'] == '0.000000'
                            for r in waits[1:]))
        self.assertEqual(len(table(observed_rows, True)), 18)

    def test_polls_preserve_payload_and_cutoff(self):
        lines = session((3,), khz=25001)
        lines[3] = 'ticks226 1 0 25001 25000 0'
        lines[4] = 'ticks226 1 13 25001 25001 300'
        lines[5] = 'ticks226 1 27 25001 25002 300'
        rows = table(observed(lines, True))
        polls = [r for r in rows if r['interval'] == 'publish_poll']
        self.assertEqual([r['scheduled_bytes'] for r in polls], ['0', '6912000', '7649280'])
        self.assertEqual([r['ge1_count'] for r in polls], ['0', '1', '1'])
        self.assertEqual(sum(float(r['sampled_ms']) for r in polls), 105.12)

    def test_bad_sessions(self):
        lines = fixture()
        for bad in (fixture(legacy=True), lines + lines, lines[:-1], lines[1:], lines + ['sample150_end 24'],
                    session()):
            with self.assertRaises(ValueError):
                observed(bad)
        for bad in (fixture(), session()[:-2], session() * 2):
            with self.assertRaises(ValueError):
                observed(bad, True)


if __name__ == '__main__':
    unittest.main()
