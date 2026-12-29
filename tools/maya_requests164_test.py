"""Fixed-width budgets and request pairing checks, with one synthetic bracket."""
import csv
from pathlib import Path
import shutil
import tempfile
import unittest

from maya_requests164 import DATA, KEYS, compare, compare_rows, describe, percentile10, records


class TestBudget(unittest.TestCase):
    def test_accounting(self):
        for key, n, extra, rate, count in zip(KEYS[:2], (17, 18), (1819, 1967),
                                              (26.609894, 27.782414), (2, 5)):
            g, *turns = describe(DATA, key)
            self.assertEqual((g['timed'], g['rejected'], g['fixed_round_at30']), (n, extra, count))
            self.assertEqual(g['boundary_tokens'], 5)
            self.assertAlmostEqual(g['fixed_round_tps'], rate, places=6)
            for k in ('each_cut_s', 'fixed_each_cut_s', 'tokens', 'rejected', 'effective_s',
                      'fixed_round_at30', 'boundary_tokens'):
                self.assertAlmostEqual(sum(t[k] for t in turns), g[k])
            self.assertTrue(0 < g['fixed_round_cut_pct'] < g['cut_pct'])
            self.assertLess(g['fixed_each_cut_s'], g['each_cut_s'])
            self.assertGreater(g['fixed_each_cut_s'], g['effective_s'] * g['fixed_round_cut_pct'] / 100)
            self.assertEqual(g['timed'], len(list(records(DATA, key))))

    def test_continuation_and_short_request(self):
        a = list(records(DATA, KEYS[0]))
        b = list(records(DATA, KEYS[1]))
        self.assertEqual(a[10]['tokens'], 2482 + 110)
        self.assertAlmostEqual(a[10]['engine'], 2590 / (114.841 + 0.120 + 4.054))
        self.assertEqual(b[0]['request'], 2)

    def test_exclude_failure(self):
        for row in describe(DATA, KEYS[2]):
            self.assertEqual(row['quality'], 'fail')
            self.assertTrue(all(v == '' for k, v in row.items() if k.startswith('fixed_') or 'cut' in k))
        with self.assertRaisesRegex(ValueError, 'failed session'):
            list(compare(DATA, (KEYS[1], KEYS[2], ('123', 'B1', 'solo'))))

    def test_reject_unequal_counts(self):
        with self.assertRaisesRegex(ValueError, 'unequal request'):
            list(compare(DATA, (('108', 'A1', 'solo'), KEYS[0], ('110', 'A1', 'solo'))))

    def test_nearest_rank_and_pair_integrity(self):
        for n in range(1, 25):
            self.assertEqual(percentile10(range(n, 0, -1)), 1 + (n - 1) // 10)
        rows = list(records(DATA, KEYS[0]))
        for bad in (rows[1:], rows[::-1], [dict(r, turn=1) for r in rows],
                    [dict(r, tokens=50) for r in rows], [dict(r, engine=float('nan')) for r in rows]):
            with self.assertRaises(ValueError):
                compare_rows(rows, bad, 'engine')

    def test_long_request_can_hide_regressions(self):
        # Synthetic timings. Speed up only the longest request and slow the other 16.
        keys = [(str(i), 'A1', 'solo') for i in (700, 701, 702)]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with (root / 'maya-outcomes.tsv').open('w') as stream:
                for run, task, arm in keys:
                    print(run, task, arm, 'pass', 'synthetic', sep='\t', file=stream)
                    for suffix in ('.csv', '-requests.csv'):
                        shutil.copyfile(DATA / f'maya-power-131-a1-solo{suffix}',
                                        root / f'maya-power-{run}-a1-solo{suffix}')
            for table in ('maya-resume.csv', 'maya-decode.csv', 'maya-turns.csv'):
                with (DATA / table).open() as source, (root / table).open('w') as out:
                    reader = csv.DictReader(source)
                    writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    rows = [r for r in reader if (r['run'], r['task'], r['arm']) == KEYS[0]]
                    for run, task, arm in keys:
                        for r in rows:
                            item = dict(r, run=run)
                            if run == '701' and table == 'maya-resume.csv':
                                factor = 0.5 if item['request'] == '11' else 1.05
                                item['decode_ms'] = round(int(item['decode_ms']) * factor)
                            writer.writerow(item)
            result = list(compare(root, keys))
            self.assertEqual([r['control'] for r in result], ['before', 'after'])
            for row in result:
                self.assertGreater(row['engine_tps_pct'], 0)
                self.assertLess(row['engine_paired_median_pct'], 0)
                self.assertEqual(row['paired'], 17)
                self.assertEqual(row['engine_paired_wins'], 1)
                self.assertEqual(row['client_paired_median_pct'], 0)


if __name__ == '__main__':
    unittest.main()
