#!/usr/bin/env python3
"""Independent overlap search, causality and forecast count tests."""
import itertools
from random import Random
import sys
import unittest

sys.dont_write_bytecode = True
import maya_look220 as m


class Forecast(unittest.TestCase):
    def test_six_bit_counts(self):
        sets = [sum(1 << x for x in range(64) if x & 1 << j) for j in range(6)]
        self.assertEqual(m.masks(sets), tuple(sum(1 << x for x in range(64) if x.bit_count() == n)
                                             for n in (6, 5, 4, 3)))

    def test_wrap_and_votes(self):
        rng = Random(220)
        history, reference = m.History(), []
        for t in range(m.N*2+10):
            q, dest = tuple(rng.sample(range(21), 6)), tuple(rng.sample(range(384), 6))
            plan = frozenset(dest[::2])
            history.append(q, dest, plan)
            reference.append((q, dest, plan))
            if t % 149 and abs(t-m.N) > 2 and abs(t-2*m.N) > 2:
                continue
            current = tuple(rng.sample(range(21), 6))
            blocked = {1, 21, 33, 75}
            want = {}
            for picks in (current, q):
                ranked = [(len(set(row[0]) & set(picks)), j, row)
                          for j, row in enumerate(reference[-m.N:])]
                top = [(4**(s-3), row) for s, _, row in sorted(ranked, reverse=True) if s >= 3][:8]
                self.assertEqual(list(history.nearest(picks)), top)
                total = sum(v for v, _ in top)
                for weight, (_, out, old) in top:
                    add = (weight*m.UNIT*2+total)//(2*total)
                    for r, e in enumerate(out):
                        if e not in blocked:
                            value = want.setdefault(e, [0, 0, 0])
                            value[0] += add
                            value[1] += (6-r)*add
                            value[2] += add if e in old else 0
            self.assertEqual(history.votes(current+q, blocked), want)

    def test_causality(self):
        q = tuple(range(6))
        dst = tuple(range(10, 16))
        outcomes = []
        for hidden in (dst, tuple(range(23, 29))):
            totals = m.defaultdict(lambda: [0]*len(m.FIELDS))
            src = [(1, q, 0)]*2
            probe = m.Probe(src, [(1, dst, 0), (1, hidden, 0)], m.IQ1, totals)
            past = [0]*384
            probe.predict(0, set(), 300, past)
            self.assertEqual(set(probe.pending.values()), {None})
            with self.assertRaises(ValueError):
                probe.predict(1, set(), 300, past)
            probe.score(dst, m.pulls(m.IQ1, 6))
            probe.predict(1, {10, 11}, 12, past)
            outcomes.append(probe.pending.copy())
            self.assertEqual(probe.pending['recent'], 13)
            self.assertIsNone(probe.pending['support'])
            probe.score(hidden, m.pulls(m.IQ1, 6))
            self.assertEqual(probe.history.pos, 2)
        self.assertEqual(*outcomes)

    def test_gates(self):
        h = m.History()
        a, b = tuple(range(6)), tuple(range(8, 14))
        h.append(a, b, frozenset([8]))
        for width, n in itertools.product((1, 2, 6), range(7)):
            pred = h.predict(a*width, set(b[:n]), [0]*384)
            if n == 6:
                self.assertEqual(set(pred.values()), {None})
            else:
                self.assertEqual(pred['row'], b[n])
                self.assertEqual(pred['joint'] is not None, width*(1+(n == 0)) >= 2.5)
                self.assertEqual(pred['strict'] is not None, width >= 2)

    def test_table(self):
        rows = m.load()
        m.audit(rows)
        held = {p: r for name, p, r in m.summaries(rows) if name == 'held'}
        self.assertEqual([held['recent'][k] for k in ('pulls', 'issued', 'routed', 'on_plan')],
                         [161389, 68854, 45822, 30246])
        self.assertEqual(held['strict']['on_plan'], 3425)
        for bad in (rows[::-1], rows[1:], rows + rows[-1:]):
            with self.assertRaises(ValueError):
                m.audit(bad)
        for key, value in [('issued', -1), ('saved_us', 1), ('routed', 1), ('host', 0), ('replan_us', 1)]:
            with self.assertRaises(ValueError):
                m.audit([dict(rows[0], **{key: value})]+rows[1:])


if __name__ == '__main__':
    unittest.main()
