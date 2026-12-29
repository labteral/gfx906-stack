"""Synthetic tests for the local reservation replay. No archive or NumPy required."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
from pathlib import Path
import random
import unittest
from unittest.mock import patch

from maya_cache_replay import IQ1, IQ2, LAYERS, replay_layer
from maya_policy import ranking, shortlists, size
from maya_policy_replay import BLOCKS_CSV, Work
from maya_reserve183 import BUDGET, PERCENTAGES, allocation, frequent, main, run_layer


def window(*ids):
    return len(ids)//6, Counter(ids), 0


def tied(t, e, f, last=None):
    return 0


class ReserveTest(unittest.TestCase):
    def test_public_series(self):
        data = Path(__file__).resolve().parents[1] / 'docs/data/maya-reserve183.csv'
        with data.open() as f:
            rows = [{k: v if k in ('policy', 'resident_pct') else int(v) for k, v in r.items()}
                    for r in csv.DictReader(f)]
        with BLOCKS_CSV.open() as f:
            reference = [r for r in csv.DictReader(f) if r['fold'] == 'held']
        widths = (1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 16)
        self.assertEqual([(r['policy'], r['reserve_pct'], r['width']) for r in rows],
                         [(p, v, w) for p in ('rank131', 'votes') for v in PERCENTAGES for w in widths])
        for policy in ('rank131', 'votes'):
            for pct, slots in zip(PERCENTAGES, (0, 191, 383)):
                group = [r for r in rows if r['policy'] == policy and r['reserve_pct'] == pct]
                self.assertEqual(sum(r['windows'] for r in group), 1815)
                self.assertEqual(sum(r['rows'] for r in group), 6255)
                for r in group:
                    self.assertTrue(all(v >= 0 for v in r.values() if isinstance(v, int)))
                    self.assertEqual(r['reserved_slots'], slots)
                    self.assertEqual(r['dynamic_slots'], 767 - slots)
                    self.assertEqual(r['reserved_bytes'] + r['dynamic_bytes'], BUDGET)
                    self.assertLessEqual(100 * r['reserved_bytes'], pct * BUDGET)
                    self.assertEqual(r['rows'], r['windows'] * r['width'])
                    self.assertEqual(r['picks'], 6 * LAYERS * r['rows'])
                    hits = r['fixed_picks'] + r['reserved_picks'] + r['dynamic_picks']
                    self.assertEqual(r['picks'], hits + r['pulled_picks'] + r['cpu_picks'])
                    self.assertEqual(r['resident_pct'], f"{100 * hits / r['picks']:.6f}")
                    self.assertLessEqual(r['landings'], r['pulls'])
                    self.assertLessEqual(r['pulls'], r['host'])
                    self.assertLessEqual(r['host'], r['groups'])
                    self.assertLessEqual(r['staged_picks'], r['pulled_picks'])
                    for count, cost in ((r['host'], r['host_bytes']), (r['pulls'], r['pcie_bytes']),
                                        (r['pulls'] - r['landings'], r['staged_bytes']),
                                        (slots, r['reserved_bytes']), (767 - slots, r['dynamic_bytes'])):
                        self.assertTrue(IQ1 * count <= cost <= IQ2 * count)
                        self.assertEqual((cost - IQ1 * count) % (IQ2 - IQ1), 0)
                if pct:
                    continue
                for band in ('1-6', '7-16'):
                    base = [r for r in reference if r['widths'] == band and r['policy'] == policy]
                    actual = [r for r in group if (r['width'] <= 6) == (band == '1-6')]
                    for key in ('host', 'pulls', 'cpu_picks'):
                        self.assertEqual(sum(r[key] for r in actual), sum(int(r[key]) for r in base))
                    self.assertEqual(sum(r['pcie_bytes'] for r in actual),
                                     sum(int(r['blob']) * int(r['pulls']) for r in base))

    def test_rounding_preserves_both_formats_and_layer_capacity(self):
        slots = [20 if size(i) == IQ1 else 17 for i in range(LAYERS)]
        slots[0] += 1
        slots[2] += 2
        self.assertEqual(sum(size(i)*n for i, n in enumerate(slots)), BUDGET)
        previous = [0]*LAYERS
        for pct in PERCENTAGES:
            layout = allocation(slots, pct)
            for i, k in enumerate(layout):
                self.assertTrue(previous[i] <= k < slots[i])
                self.assertLess(abs(100*k-pct*slots[i]), 100)
            for blob in (IQ1, IQ2):
                indices = [i for i in range(LAYERS) if size(i) == blob]
                self.assertEqual(sum(layout[i] for i in indices), sum(slots[i] for i in indices)*pct//100)
            previous = layout
        self.assertEqual(allocation(slots, 25)[2:6], [5, 5, 5, 4])
        with self.assertRaises(ValueError):
            allocation([1]*LAYERS, 50)

    def test_prefix_repeats_index_ties_and_original_fixed_expert(self):
        train = [window(0, 5, 1, 7, 3, 4, 0, 5, 6, 8, 2, 1)]
        self.assertEqual(frequent(train, 0), [1, 5, 2, 3, 4, 6, 7, 8])
        with self.assertRaises(ValueError):
            frequent([(2, {1: 1}, 0)], 0)
        for reserved in ({0}, {2, 3}):
            with self.assertRaises(ValueError):
                run_layer((0, 1, 2), train, IQ1, reserved, tied)

    def test_all_hits(self):
        group = [window(5, 4, 3, 2, 1, 0)]
        work = run_layer(tuple(range(12)), group, IQ2, set(range(1, 6)), tied)[1]
        self.assertEqual((work['fixed_picks'], work['reserved_picks']), (1, 5))
        self.assertEqual((work['host_bytes'], work['pcie_bytes'], work['cpu_picks']), (0, 0, 0))

    def test_protected_slot_staging_and_router_order(self):
        # Nine wins the single-row tie. Its hits protect the only dynamic slot
        # through both later windows, including all repeated picks at width two.
        following = (0, 8, 9, 1, 2, 3)
        group = [window(8, 9, 3, 4, 5, 0), window(*(following*2)), window(*following)]
        stats = run_layer((0, 1, 2), group, IQ1, {8}, tied)
        self.assertEqual((stats[1]['host'], stats[1]['pulls'], stats[1]['landings']), (7, 2, 1))
        self.assertEqual((stats[1]['dynamic_picks'], stats[1]['cpu_picks']), (1, 5))
        self.assertEqual((stats[2]['dynamic_picks'], stats[2]['cpu_picks']), (2, 4))
        self.assertEqual((stats[2]['staged_picks'], stats[2]['landings']), (2, 0))
        self.assertEqual(stats[2]['pcie_bytes'], stats[2]['staged_bytes'])
        self.assertEqual(stats[2]['host_bytes'], 3*IQ1)

    def test_wide_window_preserves_pull_limit_and_protects_new_landing(self):
        group = [window(*range(1, 97))]
        work = run_layer((0, 1, 2), group, IQ2, {97}, tied)[16]
        self.assertEqual((work['pulls'], work['landings'], work['cpu_picks']), (16, 1, 80))
        self.assertEqual((work['pcie_bytes'], work['staged_bytes']), (16*IQ2, 15*IQ2))

    def test_votes_against_original_engine_and_independent_hit_folding(self):
        rng = random.Random(183)
        group = [window(*(e for _ in range(w) for e in rng.sample(range(21), 6)))
                 for w in (1, 3, 2, 1, 6, 16)*8]
        votes = ranking(group, (row[0] for row in shortlists([group])))
        header = tuple(range(9))
        for pinned in (set(), {4, 5}, {1, 3, 5, 7}):
            result = run_layer(header, group, IQ2, pinned, votes)
            # A second representation folds permanent picks into the engine's
            # single static ID while retaining their multiplicities for Work.
            folded = [(w, Counter(0 if e in pinned else e for e in counts.elements()), 0)
                      for w, counts, _ in group]
            probe = Work(folded, IQ2)
            expected = replay_layer(header, folded, IQ2, 'lfu', 32, True, 8-len(pinned),
                                    probe=probe, retention=votes, promote=votes)
            total = sum(result.values(), Counter())
            self.assertEqual(tuple(total[k] for k in ('host', 'pulls', 'landings')), expected)
            self.assertEqual(total['cpu_picks'], sum(row[3] for row in probe.groups.values()))
            self.assertEqual(total['staged_bytes'], (expected[1]-expected[2])*IQ2)

    def test_cli_requires_explicit_local_input_without_echo(self):
        for args in ([], ['--csv'], ['--trace', 'https://private.invalid/a'],
                     ['--trace', '//private/share'], ['--trace', 'private.bin'],
                     ['--trace', 'input', 'private.bin']):
            err, out = io.StringIO(), io.StringIO()
            with patch('pathlib.Path.is_file', return_value=False) as stat, \
                    redirect_stderr(err), redirect_stdout(out):
                with self.assertRaises(SystemExit) as failure:
                    main(args)
            if args != ['--trace', 'private.bin']:
                stat.assert_not_called()
            self.assertEqual(failure.exception.code, 2)
            self.assertNotIn('private', err.getvalue())
            self.assertEqual(out.getvalue(), '')


if __name__ == '__main__':
    unittest.main()
