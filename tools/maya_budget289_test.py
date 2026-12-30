#!/usr/bin/env python3
"""Check causal spending, delayed feedback, ideal coverage and the public replay."""
from collections import defaultdict
import random
import sys
import unittest

sys.dont_write_bytecode = True
import maya_budget289 as m


class BudgetTests(unittest.TestCase):
    def test_limit_has_no_future_credit(self):
        rng = random.Random(289)
        for b in (m.IQ1, m.IQ2):
            for policy in ('adaptive1pct', 'vote1pct'):
                h = m.History(b)
                self.assertEqual(h.choose(policy, b, 2*m.lead.UNIT), 0)
                with self.assertRaises(ValueError):
                    h.settle(policy, 1, True, 4096, 2, 1)
                paid = waste = early = 0
                for _ in range(1400):
                    limit = m.lead.prefix(b, rng.randrange(800), 'fixed_pages')
                    votes = rng.randrange(1, 3*m.lead.UNIT)
                    part = h.choose(policy, limit, votes)
                    self.assertLessEqual(part, min(limit, paid//100 - waste))
                    self.assertEqual(part % m.lead.PAGE, 0)
                    hit = rng.random() < 0.6
                    h.settle(policy, votes, hit, part, 2, 1)
                    paid += b
                    waste += 0 if hit else part
                    early += part
                    self.assertLessEqual(100*waste, paid)
                    self.assertLessEqual(h.credit, 100*b)
                self.assertGreater(early, waste)
                self.assertGreater(waste, 0)

    def test_update_after_routing(self):
        b, v = m.IQ1, m.lead.UNIT
        h = m.History(b)
        for _ in range(6):
            self.assertEqual(h.choose('adaptive', b, v), 0)
            h.settle('adaptive', v, True, 0, 2, 1)
        self.assertEqual(h.choose('adaptive', b, v), m.levels(b)[3])
        self.assertEqual(h.choose('adaptive', b, v-1), 0)
        self.assertEqual(h.choose('adaptive', m.levels(b)[0]-1, v), 0)
        self.assertEqual(h.choose('vote256', b, v-1), 0)
        self.assertEqual(h.choose('vote256', b, v), m.levels(b)[3])
        for _ in range(100):
            h.settle('adaptive', v, False, 0, 2, 1)
        self.assertEqual(h.choose('adaptive', b, v), 0)

    def test_target_isolation(self):
        src = (1, tuple(range(6)), 0)
        target = (1, tuple(range(6, 12)), 0)
        def run(last):
            slack = {p: [500, 500] for p in m.POLICIES}
            totals = defaultdict(lambda: [0]*len(m.FIELDS))
            layer = m.Layer([src, src], [target, last], m.IQ1, slack, totals)
            layer.predict(0, set(), 383, [0]*384)
            with self.assertRaises(ValueError):
                layer.predict(1, set(), 383, [0]*384)
            layer.score(target[1], 2)
            layer.predict(1, set(), 383, [0]*384)
            w, _, guess, proposals = layer.pending
            before = w, guess, proposals.copy()
            layer.score(last[1], 2)
            return before, totals['1', m.IQ1, 'fixed_pages'][m.FIELDS.index('used')]
        a, b = run(target), run((1, tuple(range(90, 96)), 0))
        self.assertEqual(a[0], b[0])
        self.assertEqual((a[1], b[1]), (1, 0))

    def test_oracle_dominates_every_prefix(self):
        for b in (m.IQ1, m.IQ2):
            unit, setup = m.COSTS[b][2:4]
            for slack in range(setup+unit+2):
                size = m.lead.prefix(b, slack, 'fixed_pages')
                if size:
                    self.assertLessEqual(setup*b+unit*size, slack*b)
                if size < b:
                    self.assertGreater(setup*b+unit*min(size+m.lead.PAGE, b), slack*b)
            for n in range(37):
                s = m.pulls(b, n)
                if not s:
                    continue
                prev = m.lead.price(b, n, s, 0, 0)
                for size in [*range(m.lead.PAGE, b, m.lead.PAGE), b]:
                    now = m.lead.price(b, n, s, size, 0)
                    self.assertLessEqual(now[0], prev[0])
                    self.assertGreaterEqual(now[1], prev[1])
                    prev = now

    def test_totals(self):
        data = m.load()
        m.audit(data)
        held = {r['policy']:r for r in m.summaries(data) if r['fold']=='held'}
        self.assertEqual(held['fixed_pages']['critical'], 7432)
        self.assertEqual(held['oracle']['saved_us'], 2494698)
        self.assertEqual(held['adaptive1pct']['wasted_bytes'], 8618008576)
        self.assertEqual(held['adaptive1pct']['net_2_15_pct'], '-0.0528')
        self.assertRaises(ValueError, m.audit, data[:-1])
        for p, k, v in [('fixed_pages','used',0), ('oracle','wasted_bytes',1),
                        ('vote256','split_us',0), ('vote1pct','wasted_bytes',10**12),
                        ('adaptive','critical',10**5), ('adaptive1pct','early_bytes',1),
                        ('adaptive1pct','host',2), ('cap256','queries',0)]:
            i = next(i for i, r in enumerate(data) if r['policy']==p and r['used'])
            with self.subTest(p=p, k=k), self.assertRaises(ValueError):
                m.audit(data[:i] + [dict(data[i], **{k:v})] + data[i+1:])


if __name__ == '__main__':
    unittest.main()
