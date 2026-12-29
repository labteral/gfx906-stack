"""Check readiness counters without worker threads, weights, routes or model output."""
from collections import Counter
import sys
import unittest

sys.dont_write_bytecode = True
from maya_queue169 import coverage
from maya_ready169 import check, observe, read


def marker(n=1, entries=2, changed=1, moved=2, first=1, on=1):
    return f'ds4: queue169 on={on} batches={n} entries={entries} changed={changed} moved={moved} first={first}\n'


class ReadyTests(unittest.TestCase):
    def test_intervals(self):
        parity = 'ds4: CPU flow check (iq): 256 calls, 0 differed\n'
        lines = ['boot', marker(), marker(256, 512), parity]
        self.assertEqual(coverage(lines, 1, True), (256, 512, 1, 2, 1))
        lines.append(marker(512, 1024, 2, 4, 2))
        self.assertRaises(ValueError, coverage, lines, 1, True)
        self.assertEqual(coverage(lines, 1), (512, 1024, 2, 4, 2))
        self.assertRaises(ValueError, coverage, lines + [parity.replace('0 differed', '1 differed')], 1)
        self.assertRaises(ValueError, coverage, lines + [parity], 1)
        self.assertRaises(ValueError, coverage, lines + [parity.replace('256', '768')], 1)

    def test_invalid(self):
        for bad in ([], [marker(on=0)], [marker() + 'tail'], [marker(first=0)], [marker(entries=129)],
                    [marker(first=2)], [marker(changed=0)], [marker(moved=1)], [marker(256, 512)],
                    [marker(), marker()], [marker(), marker(512, 1200)], [marker(), marker(256, 511)],
                    [marker(), marker(256, 512, 2, 4, 1)], [marker(), marker(256, 512, 0, 0, 0)]):
            self.assertRaises(ValueError, coverage, bad, 1)
        self.assertRaises(ValueError, coverage, [marker(on=0)], 0)

    def test_unchanged(self):
        control = marker(changed=0, moved=0, first=0, on=0)
        self.assertEqual(coverage([control], 0), (1, 2, 0, 0, 0))
        self.assertEqual(coverage([marker(entries=3, first=0)], 1), (1, 3, 1, 2, 0))

    def test_batches(self):
        cells = Counter()
        for widths in ([], [3], [1, 1], [1, 1, 1], [2, 2, 2, 2], [1]*7, [9]):
            observe(cells, widths)
        self.assertEqual([cells[k] for k in ('empty', 'one', 'two', 'three', 'four_to_six', 'seven_plus')],
                         [1, 1, 2, 1, 1, 1])
        self.assertEqual((cells['entries'], cells['picks'], cells['eligible_batches'], cells['eligible_entries'],
                          cells['eligible_picks'], cells['all_singleton_batches'], cells['mixed_batches']),
                         (19, 32, 5, 18, 29, 3, 1))

    def test_marginals(self):
        rows = read()
        sums = check(rows)
        self.assertEqual((sums['eligible_batches'], sums['eligible_entries']), (66077, 406542))
        for key in ('one', 'entries', 'layer_windows', 'picks', 'eligible_batches', 'eligible_entries', 'mixed_batches'):
            bad = [dict(rows[0], **{key: rows[0][key]+1}), *rows[1:]]
            self.assertRaises(ValueError, check, bad)
        self.assertRaises(ValueError, check, rows[1:])
        self.assertRaises(ValueError, check, rows + rows[:1])


if __name__ == '__main__':
    unittest.main()
