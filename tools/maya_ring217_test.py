#!/usr/bin/env python3
"""Cross-check ring ownership with explicit slots and an independent swap model."""
from itertools import product
import sys
import unittest

sys.dont_write_bytecode = True
import maya_ring217 as m


class Ring(unittest.TestCase):
    def test_explicit_slots(self):
        # Exhaust short histories including multiple evictions, protected slots,
        # retirement and a second lending period. Expert zero stays static.
        patterns = [(1, [1, 2, 3, 4, 5, 6]), (2, [1, 2, 3, 4, 5, 6]),
                    (3, [5, 6, 7, 8, 9, 10]), (7, [1, 5, 9, 11, 12, 13])]
        for seq in product(patterns, repeat=4):
            rows = [(w, dict.fromkeys(ids, w), 0) for w, ids in seq]
            for blob, mode in product((m.IQ1, m.IQ2), m.MODES):
                def rank(t, e, f, last=None):
                    return 7*f + e % 5

                layout = m.Layout(rows, blob, rank, mode, 'direct52')
                header = [0, 20, 21]
                totals = m.replay_layer(header, rows, blob, 'lfu', 32, True, retention=rank,
                                        promote=rank, layout=layout)
                slots = [None]*2
                past, ages = [0]*384, {}
                misses = streams = landed = retired = 0
                for t, (w, counts, _) in enumerate(rows):
                    active = mode == 'continuous' or 2 <= w <= 6
                    if not active:
                        retired += sum(e is not None for e in slots[2:])
                        slots = slots[:2]
                    elif len(slots) == 2:
                        slots.extend([None]*(2 if blob == m.IQ2 else 1))
                    cold = [e for e in counts if e not in slots]
                    misses += len(cold)
                    n = m.pulls(blob, len(cold))
                    streams += n
                    cold.sort(key=lambda e: -rank(t, e, past[e]))
                    free = [i for i, e in enumerate(slots) if e is None]
                    replace = [i for i, e in enumerate(slots) if e is not None and e not in counts]
                    def priority(i):
                        e = slots[i]
                        return rank(t, e, past[e]), ages[e], e
                    for i, e in zip(free + sorted(replace, key=priority), cold[:n]):
                        slots[i] = e
                        landed += 1
                    for e in counts:
                        past[e] += 1
                        ages[e] = t
                self.assertEqual(totals, (misses, streams, landed))
                self.assertEqual(layout.borrowed, set(slots[2:]) - {None})
                self.assertEqual(sum(r[m.FIELDS.index('retired')] for r in layout.tally.values()), retired)
                if mode == 'continuous':
                    self.assertEqual(totals, m.replay_layer(header, rows, blob, 'lfu', 32, True,
                                                            capacity=len(slots), retention=rank, promote=rank))

    def test_swap(self):
        for p in m.VICTIMS:
            victim = m.Victim(p)
            identity = lambda e: e
            self.assertEqual(victim.update([1, 2], [4, 5], identity), (0, 1))
            self.assertEqual(victim.tag, 4 if p == 'first' else 5)
            self.assertEqual(victim.update([9, victim.tag], [1, 2], identity), (1, 0))
            self.assertEqual(victim.tag, 2)
            self.assertEqual(victim.update([], [], identity), (0, 0))
            self.assertEqual(victim.update([8], [1], identity), (0, int(p != 'rank')))
            self.assertEqual(victim.tag, 2 if p == 'rank' else 1)

    def test_frozen_split(self):
        for blob, missing in product(m.COSTS, range(97)):
            cpu, call, per, request, gpu = m.COSTS[blob]
            n = m.pulls(blob, missing)
            old = (missing-n)*cpu + call*(missing > n)
            link = lambda k: per*k + request*(k > 0)
            saving = m.saving(blob, missing, n)
            self.assertEqual(saving, max(old, link(n)) - max(old, link(max(n-1, 0))))
            self.assertTrue(0 <= saving <= per + request)

    def test_table(self):
        rows = m.load()
        m.audit(rows)
        arms = next(a for f, mode, a in m.groups(rows) if f == 'held' and mode == 'guarded')
        self.assertEqual([arms['control'][k] for k in ('pulls', 'cpu', 'link', 'split')],
                         [175811, 420595, 1258915276800, 130419564])
        self.assertEqual([arms['rank'][k] for k in ('hits', 'saves')], [7915, 20947])
        self.assertEqual([arms['direct52'][k] for k in ('cpu', 'retired')], [410783, 3634])
        for bad in (rows[1:], rows[::-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                m.audit(bad)
        for key, value in [('hits', 1), ('saves', 1), ('retired', 1), ('admissions', -1),
                           ('cpu_picks', 10**9), ('saved_us', 1), ('visits', 0), ('blob', 7)]:
            with self.assertRaises(ValueError):
                m.audit([dict(rows[0], **{key: value})] + rows[1:])


if __name__ == '__main__':
    unittest.main()
