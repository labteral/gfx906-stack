"""Synthetic and aggregate-only tests. No model, private archive or NumPy needed."""
import struct
import unittest
from collections import Counter, defaultdict
from unittest.mock import patch

import maya_reuse as reuse
from maya_cache_replay import IQ1, IQ2, replay_layer


class WindowTest(unittest.TestCase):
    def test_passes_round_each_expert_separately(self):
        for width in range(1, 17):
            bins = Counter(range(1, width + 1))
            row = reuse.record('held', 'recorded', width, 1, IQ1, 'resident', bins)
            self.assertEqual(row['groups'], width)
            self.assertEqual(row['picks'], width*(width+1)//2)
            for cap in (4, 8):
                expected = sum(len(range(0, n, cap)) for n in bins)
                self.assertEqual(row[f'passes{cap}'], expected)
        for invalid in ({0: 1}, {3: 1}, {1: -1}):
            with self.assertRaises(ValueError):
                reuse.record('held', 'recorded', 2, 1, IQ1, 'cpu', invalid)

    def test_recorded_flags_and_draft_skip(self):
        # A synthetic trunk with one layer and two visits. The repeated miss
        # comes after several singletons in the input but wins a pull.
        def frame(layer, width, picks, resident):
            k = len(picks) // width
            return (struct.pack(f'<{4+len(picks)}i', 82, layer, width, k, *picks)
                    + bytes(e in resident for e in picks))

        initial = tuple(range(6))
        first = initial + tuple(range(3, 9))
        data = struct.pack('<9i', 80, 0, 6, *initial)
        data += frame(0, 2, first, {4, 5, 8})
        data += frame(40, 1, range(3), set())
        data += frame(0, 1, initial, initial)
        windows = [[(2, Counter(first), 6), (1, Counter(initial), 0)]]
        with patch.multiple(reuse, LAYERS=1, CUT=1):
            full, held = reuse.recorded(data, [initial], windows)
        self.assertEqual(full[2, IQ1, 'resident'], {1: 1, 2: 2})
        self.assertEqual(full[2, IQ1, 'pulled'], {1: 1, 2: 1})
        self.assertEqual(full[2, IQ1, 'cpu'], {1: 4})
        self.assertEqual(held[1, IQ1, 'resident'], {1: 6})
        self.assertEqual(sum(sum(c.values()) for c in held.values()), 6)
        self.assertEqual(sum(sum(c.values()) for c in full.values()), 15)

    def test_staged_pulls_and_next_window_hits(self):
        # One dynamic slot, two transfers per visit. Only one can land.
        counts = Counter({e: 2 if e < 3 else 1 for e in range(9)})
        windows = [(2, counts, 0)] * 2
        hist = defaultdict(Counter)
        probe = reuse.Census(windows, IQ1, hist)
        work = replay_layer([0, 1], windows, IQ1, 'lfu', 32, True, probe=probe)
        self.assertEqual(work, (15, 4, 1))
        self.assertEqual(hist[2, IQ1, 'resident'], {2: 3})
        self.assertEqual(hist[2, IQ1, 'pulled'], {2: 3, 1: 1})
        self.assertEqual(hist[2, IQ1, 'cpu'], {1: 11})
        self.assertEqual(replay_layer([0, 1], windows, IQ1, 'lfu', 32, True), work)


class PublicTest(unittest.TestCase):
    def setUp(self):
        self.rows = reuse.read_public()
        self.rank = [r for r in self.rows if r['policy'] == 'rank131']

    def test_public_references_and_row_denominator(self):
        reuse.check(self.rows)
        t = reuse.totals(self.rank)
        self.assertEqual((t['rows'], t['groups'], t['picks']), (6255, 1077639, 1501200))
        self.assertEqual(t['picks_bytes'], 6255 * 6 * (28*IQ1 + 12*IQ2))
        with self.assertRaises(ValueError):
            reuse.totals(self.rows)

    def test_residual_after_split(self):
        cpu = reuse.totals([r for r in self.rank if r['lane'] == 'cpu'])
        self.assertEqual((cpu['groups'], cpu['n1'], cpu['picks']), (412649, 404882, 420595))
        self.assertEqual(cpu['passes4_bytes'] - cpu['groups_bytes'], 2*IQ1 + IQ2)
        self.assertEqual(cpu['passes8'], cpu['groups'])
        device = next(r for r in reuse.summary(self.rows) if r['policy'] == 'rank131'
                      and r['subset'] == '5-6' and r['lane'] == 'device')
        self.assertEqual(device['passes4'] - device['groups'], 5521)
        self.assertEqual(device['extra_four_MB_row'], '19.947494')

    def test_rejects_bad_geometry_and_arithmetic(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                reuse.check(rows)
        for field in ('rows', 'windows', 'blob_bytes', 'groups', 'n1', 'n2', 'picks', 'passes4', 'passes8'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                reuse.check([dict(self.rows[0], **{field: self.rows[0][field]+1})] + self.rows[1:])

    def test_rejects_changed_routes_even_with_identical_totals(self):
        # Two pairs replace a singleton and a triple. All pass counts survive.
        r = next(r for r in self.rank if r['width'] == 3 and r['lane'] == 'resident')
        r['n1'] -= 1
        r['n2'] += 2
        r['n3'] -= 1
        with self.assertRaisesRegex(ValueError, 'changed multiplicity'):
            reuse.check(self.rows)


if __name__ == '__main__':
    unittest.main()
