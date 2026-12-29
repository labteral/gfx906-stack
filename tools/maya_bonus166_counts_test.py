"""Public rank-131 window counts and in-memory ledger corruption tests."""
from contextlib import redirect_stdout
import io
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import maya_bonus166_counts as bonus
from maya_bonus166 import coverage


class TestBonusCounts(unittest.TestCase):
    def test_marker(self):
        on = 'ds4: bonus166 on=1 full=1\n'
        reject = on.replace('full=1', 'full=0')
        off = on.replace('on=1', 'on=0')
        self.assertEqual(coverage(['boot', on, reject], 1), (2, 1))
        self.assertEqual(coverage([off], 0), (1, 1))
        for rows in ([], [off], [on, off], [on, 'ds4: bonus166'], [on + 'extra'], [on.replace('full=1', 'full=2')]):
            with self.assertRaises(ValueError):
                coverage(rows, 1)

    def test_sampler_markers_are_exclusive(self):
        on = 'ds4: point167 on=1 full=1\n'
        other = on.replace('point167', 'bonus166')
        self.assertEqual(coverage([on], 1, 'point167'), (1, 1))
        for label in ('point167', 'bonus166'):
            with self.assertRaises(ValueError):
                coverage([on, other], 1, label)

    def test_sessions(self):
        rows = bonus.audit(bonus.read())
        self.assertEqual([(r['task'], r['width']) for r in rows],
                         [(t, w) for t in ('A1', 'B1') for w in range(2, 17)])
        for task, expected in [('A1', (1918, 1141, 102, 70)), ('B1', (1934, 1159, 211, 91))]:
            group = [r for r in rows if r['task'] == task]
            fields = ('dspark_full', 'dspark_rejected', 'lookup_full', 'lookup_rejected')
            self.assertEqual(tuple(sum(r[k] for r in group) for k in fields), expected)
            for r in group:
                self.assertEqual(r['windows'], r['full'] + r['rejected'])
                self.assertEqual(r['full'], r['dspark_full'] + r['lookup_full'])
                self.assertEqual(r['rejected'], r['dspark_rejected'] + r['lookup_rejected'])
                self.assertEqual(r['skippable_second_waits_if_all'], r['full'])
                self.assertEqual(r['unused_draws_if_all'], r['rejected'])
                if r['width'] > 6:
                    self.assertEqual(r['dspark_full'] + r['dspark_rejected'], 0)

    def test_prefix_and_last_position(self):
        rows = {(r['task'], r['width']): r for r in bonus.audit(bonus.read())}
        # A first draft that held in a longer window reached position two.
        self.assertEqual(rows['A1', 2]['dspark_full'], 2379 - 1794)
        for task, ds, lk, full, rejected in [('A1', 518, 4, 522, 90), ('B1', 548, 11, 559, 87)]:
            row = rows[task, 6]
            self.assertEqual((row['dspark_full'], row['lookup_full']), (ds, lk))
            self.assertEqual((row['full'], row['rejected']), (full, rejected))
        # Rejection includes both the first mismatch here and earlier mismatches.
        self.assertEqual(rows['A1', 6]['dspark_rejected'], 39 + 50)
        self.assertEqual(rows['B1', 16]['rejected'], 3)
        self.assertEqual(rows['A1', 10]['full_pct'], '100.00')

    def test_bad_ledgers(self):
        for name, field, value in [
                ('xq134', 'rounds', '10'), ('xq134', 'width', '2'),
                ('calibration157', 'reached', '205'), ('calibration157', 'kept', '207'),
                ('lookup135', 'kept', '2'), ('lookup135', 'rounds', '-1'),
                ('lookup135', 'rounds', '2.0'), ('draft-trim', 'rejections', '71'),
                ('draft-sources', 'lookup_kept', '158'), ('rounds142', 'quality', 'fail'),
                ('rounds142', 'verified', '12098')]:
            with self.subTest(name=name, field=field, value=value):
                data = bonus.read()
                data[name][0][field] = value
                with self.assertRaises(ValueError):
                    bonus.audit(data)

    def test_missing_or_duplicate_cells(self):
        for name in bonus.INPUTS:
            for duplicate in (False, True):
                with self.subTest(name=name, duplicate=duplicate):
                    data = bonus.read()
                    data[name][:1] = data[name][:1] * (2 if duplicate else 0)
                    with self.assertRaises(ValueError):
                        bonus.audit(data)

    def test_impossible_prefix(self):
        data = bonus.read()
        # Each cell is individually valid, yet more drafts reach position two than held at one.
        for cell in data['calibration157']:
            if cell['task'] == 'A1' and cell['position'] == '1':
                cell['kept'] = '0'
        with self.assertRaisesRegex(ValueError, 'prefix'):
            bonus.audit(data)

    def test_csv_and_stale_output(self):
        published = bonus.OUT.read_bytes()
        with patch.object(bonus, 'OUT') as out, redirect_stdout(io.StringIO()) as stream:
            bonus.main(['--csv'])
            out.read_bytes.assert_not_called()
            self.assertEqual(stream.getvalue().encode('ascii'), published)
            out.read_bytes.return_value = published[:-1]
            with self.assertRaisesRegex(ValueError, 'published table'):
                bonus.main([])


if __name__ == '__main__':
    unittest.main()
