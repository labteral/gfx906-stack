#!/usr/bin/env python3
"""Check capacity bounds independently on short queues and published counters."""
from itertools import product
from random import Random
import sys
import unittest

sys.dont_write_bytecode = True
import maya_room219 as m


class Capacity(unittest.TestCase):
    def test_priority_queue(self):
        # Exhaust short price prefixes, then keep an unlimited supply of
        # light slots. Try every starting residue in this reduced unit system.
        unit = 92160
        self.assertEqual((75*unit, 83*unit), (m.IQ1, m.IQ2))
        for order in product((75, 83), repeat=5):
            def take(budget):
                slots = set()
                for i, size in enumerate(order + (75,)*8):
                    if size <= budget:
                        slots.add(i)
                        budget -= size
                self.assertLess(budget, 75)
                return slots, budget
            for budget in range(5*75):
                old, slack = take(budget)
                for gain in (83, 166, 249):
                    new, remain = take(budget + gain)
                    lost = old - new
                    self.assertLessEqual(len(lost), 1)
                    self.assertTrue(all((order + (75,)*8)[i] == 75 for i in lost))
                    self.assertTrue(m.eligible(gain*unit, (gain+slack-remain)*unit, len(lost)))
        for lost, size in [(0, m.IQ1), (1, m.IQ2-m.IQ1)]:
            self.assertTrue(m.eligible(0, size-1, lost))
            self.assertFalse(m.eligible(0, size, lost))
            self.assertFalse(m.eligible(m.IQ1, 0, lost))

    def test_independent_extrema(self):
        rng = Random(219)
        for n in range(1, 6):
            costs = [{s: tuple(rng.randrange(-100, 100) for _ in range(3)) for s in range(-1, 4)}
                     for i in range(n)]
            all_states = {}
            for assignment in product(*costs):
                if assignment.count(-1) > 1 or sum(max(0, x) for x in assignment) > 4:
                    continue
                total = tuple(map(sum, zip(*(c[d] for c, d in zip(costs, assignment)))))
                all_states.setdefault((sum(assignment), assignment.count(-1)), []).append(total)
            self.assertEqual(m.bounds(costs, limit=4), {
                k: (tuple(map(min, zip(*v))), tuple(map(max, zip(*v)))) for k, v in all_states.items()})

    def test_counters(self):
        rows = m.reference(m.DATA)
        m.audit(rows)
        limits = list(m.envelope(rows))
        self.assertEqual([r for r, *_ in limits], list(m.RINGS[1:]))
        self.assertEqual([(-hi[-1], -lo[-1]) for r, _, lo, hi in limits if r in (12, 4)],
                         [(971093, 3280665), (1088761, 3833171)])
        for ring, base, lo, hi in limits:
            self.assertEqual(base, (1258915276800, 420595, 130419564))
            self.assertTrue(0 < lo[0] <= hi[0] <= m.LIMIT)
            self.assertTrue(all(-v < a <= b < 0 for v, a, b in zip(base, lo[1:], hi[1:])))
            mib = (ring*m.IQ2 + 2**20 - 1) >> 20
            self.assertEqual(max(4, ((mib << 20) // m.IQ2) // 4 * 4), ring)
        for bad in (rows[1:], rows[::-1], rows+[rows[-1]]):
            with self.assertRaises(ValueError):
                m.audit(bad)
        for k, v in [('delta', 0), ('slots', 42), ('pulls', -1), ('cpu_picks', 10**8), ('split_us', 0)]:
            with self.assertRaises(ValueError):
                m.audit([dict(rows[0], **{k: v})] + rows[1:])


if __name__ == '__main__':
    unittest.main()
