#!/usr/bin/env python3
"""Exhaustive small cases and integrity checks for the two-format replay."""
from itertools import product
from random import Random
import sys
import unittest

sys.dont_write_bytecode = True
import maya_capacity215 as m


class Capacity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.rows = m.load(m.cap.COUNTS), m.load(m.DATA)
        cls.layouts = m.allocations(cls.base)

    def test_all_slot_totals(self):
        rng = Random(215)
        for layers in range(1, 6):
            for _ in range(16):
                costs = [{n: (rng.randrange(4), rng.randrange(4, 9))
                          for n in rng.sample(range(1, 7), rng.randrange(1, 5))}
                         for _ in range(layers)]
                expected = {}
                for path in product(*costs):
                    total = sum(path)
                    pulls, misses = zip(*(layer[s] for layer, s in zip(costs, path)))
                    key = (sum(pulls), sum(misses), sum(s*s for s in path), path)
                    expected[total] = min(expected.get(total, key), key)
                self.assertEqual(m.frontier(costs), expected)
        for costs in ([], [{}], [{1: (1, 2)}, {}]):
            with self.assertRaises(ValueError):
                m.frontier(costs)

    def test_budget(self):
        exact = [(i, j) for i in range(28*8, 28*32+1) for j in range(12*8, 12*32+1)
                 if i*m.IQ1 + j*m.IQ2 == m.BUDGET]
        self.assertEqual(exact, [(395, 356), (478, 281), (561, 206), (644, 131)])
        for name, slots in self.layouts.items():
            free = m.BUDGET - sum(m.size(i)*s for i, s in enumerate(slots))
            self.assertEqual(free, 368640 if name == 'dev2' else 92160)

    def test_counts(self):
        m.audit(self.base, self.rows, self.layouts)
        totals = [(n, a[1]-b[1], a[2]-b[2]) for _, _, n, _, b, a in m.summary(self.base, self.rows)]
        self.assertEqual([(n, cpu) for n, _, cpu in totals], [
            (3405, 220), (3405, 297), (1893, 472), (1893, 504), (6255, 903), (6255, 634)])
        self.assertEqual([round(link/n/1e6, 4) for n, link, _ in totals],
                         [-0.1872, -0.3467, 0.5817, 0.5995, -0.1813, -0.0616])

    def test_corrupt(self):
        with self.assertRaises(ValueError):
            m.audit(self.base, self.rows[:-1], self.layouts)
        curves = m.load(m.cap.CURVES)
        with self.assertRaises(ValueError):
            m.fit([r for r in curves[1:] if r['fold'] == 'dev1'])
        for key in ('slots', 'rows', 'cpu_picks', 'pulls', 'host'):
            i = next(i for i, (a, b) in enumerate(zip(self.base, self.rows)) if a['slots'] == b['slots'])
            bad = self.rows.copy()
            bad[i] = dict(bad[i], **{key: bad[i][key] + 1})
            with self.assertRaises(ValueError):
                m.audit(self.base, bad, self.layouts)


if __name__ == '__main__':
    unittest.main()
