#!/usr/bin/env python3
"""Check exact slot optimization independently and reconcile the public evidence."""
from contextlib import redirect_stderr
import io
from itertools import product
from random import Random
import sys
import unittest

sys.dont_write_bytecode = True
import maya_capacity160 as cap


class Optimizer(unittest.TestCase):
    def test_exact_budget(self):
        for curves, budget in (([], 1), ([{}], 1), ([{1: (1, 4), 3: (0, 0)}], 2)):
            with self.assertRaises(ValueError):
                cap.solve(curves, budget)

    def test_ties(self):
        same = {s: (2, 4) for s in (4, 3, 2, 1)}
        self.assertEqual(cap.solve([same]*3, 7), (2, 2, 3))
        self.assertEqual(cap.solve([same, {**same, 1: (2, 3)}], 5), (4, 1))
        self.assertEqual(cap.solve([same, {**same, 1: (1, 99)}], 5), (4, 1))

    def test_small_grids(self):
        rng = Random(160)
        for n in range(1, 6):
            for _ in range(10):
                costs = [{k: (rng.randrange(4), rng.randrange(4, 10))
                          for k in rng.sample(range(1, 7), rng.randrange(1, 5))} for _ in range(n)]
                best = {}
                for sizes in product(*costs):
                    b = sum(sizes)
                    dp, dh = zip(*(row[s] for s, row in zip(sizes, costs)))
                    # Fixed n and b make sum of squares equivalent to spread around the mean.
                    score = (sum(dp), sum(dh), sum(s*s for s in sizes), sizes)
                    best[b] = min(best.get(b, score), score)
                for b in range(n, 6*n + 1):
                    if b in best:
                        self.assertEqual(cap.solve(costs, b), best[b][-1])
                    else:
                        with self.assertRaises(ValueError):
                            cap.solve(costs, b)


class PublicData(unittest.TestCase):
    def setUp(self):
        self.curves, self.counts = cap.load(cap.CURVES), cap.load(cap.COUNTS)

    def audit(self):
        with redirect_stderr(io.StringIO()):
            cap.check(self.curves, self.counts)

    def test_published(self):
        self.audit()
        cap.verify(self.curves, self.counts)
        self.counts[0]['cpu_picks'] += 1
        with self.assertRaises(ValueError):
            cap.verify(self.curves, self.counts)

    def test_curve_size(self):
        self.curves.pop()
        with self.assertRaisesRegex(ValueError, 'curve cells'):
            self.audit()

    def test_training_control(self):
        row = next(r for r in self.curves if (r['fold'], r['layer'], r['slots']) == ('held', 0, 16))
        row['pulls'] += 1
        with self.assertRaisesRegex(ValueError, 'training mismatch'):
            self.audit()

    def test_change_in_capacity(self):
        self.counts[0]['slots'] += 1
        with self.assertRaisesRegex(ValueError, 'invalid evaluation'):
            self.audit()

    def test_unchanged_control(self):
        controls = {(r['layer'], r['policy'].split('_')[0], r['slots']) for r in cap.load(cap.LAYERS_CSV)}
        row = next(r for r in self.counts if r['fold'] == 'held' and
                   (r['layer'], r['policy'], r['slots']) in controls)
        row['cpu_picks'] += 1
        with self.assertRaisesRegex(ValueError, 'unchanged layer mismatch'):
            self.audit()


if __name__ == '__main__':
    unittest.main()
