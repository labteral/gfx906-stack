#!/usr/bin/env python3
"""Check causal prediction, transfer debt, cache feedback and the public replay."""

import sys
import unittest

sys.dont_write_bytecode = True
import maya_lead280 as m


class Forecast(unittest.TestCase):
    def test_isolation(self):
        src = [(1, tuple(range(6)), 0)] * 3
        dest = [(1, tuple(range(11, 17)), 0)] * 3
        other = (1, tuple(range(81, 87)), 0)
        a = list(m.forecasts(src, dest))
        b = list(m.forecasts(src, [dest[0], other, other]))
        self.assertEqual(a[:2], b[:2])
        self.assertFalse(a[0])
        self.assertNotEqual(a[2], b[2])
        past = [0] * 384
        self.assertEqual(m.predict(a[1], {11}, 12, past, 'pages'), 13)
        self.assertIsNone(m.predict(a[1], set(range(11, 17)), 200, past, 'pages'))
        self.assertIsNone(m.predict({2: (m.UNIT - 1, 100, 0)}, set(), 5, past, 'supported'))
        with self.assertRaises(ValueError):
            list(m.forecasts(src, [dest[0], (2, other[1] * 2, 0), other]))

    def test_prefix(self):
        for blob, limits in [(m.IQ1, (230, 432, 634)), (m.IQ2, (224, 420, 679))]:
            unit, setup = m.COSTS[blob][2:4]
            for t, v in zip(limits, (m.GATE_UP // 2, m.GATE_UP, blob)):
                self.assertEqual(m.prefix(blob, t, 'matrix'), v)
                self.assertLess(m.prefix(blob, t - 1, 'matrix'), v)
            for t in range(700):
                x = m.prefix(blob, t, 'pages')
                self.assertTrue(x == blob or x % m.PAGE == 0)
                self.assertTrue(x == 0 or setup * blob + unit * x <= t * blob)
                self.assertTrue(x == blob or setup * blob + unit * (x + m.PAGE) > t * blob)
            self.assertEqual(m.prefix(blob, 399, 'wait400'), 0)
            self.assertEqual(m.prefix(blob, 400, 'wait400'), blob)
            with self.assertRaises(ValueError):
                m.schedule(blob, (1,), 1, blob, 1, 'pages')

    def test_exhaustive_split(self):
        for blob in (m.IQ1, m.IQ2):
            c, call, p, req, g = m.COSTS[blob]
            for n in range(37):
                order = tuple(range(n))
                for policy in m.POLICIES:
                    for slack in (0, 199, 400, 526, 681):
                        part = m.prefix(blob, slack, policy)
                        for x in ((n - 1, n) if n and part else (n,) if part else (None,)):
                            assigned, elapsed, tail, debt = m.schedule(blob, order, x, part, slack, policy)
                            prior = max(0, req + (p * part + blob - 1) // blob - slack) if part else 0
                            self.assertEqual(debt, prior)

                            def check(k, taken):
                                host = c * (n - k) + call if n != k else 0
                                left = k * blob - (part if taken else 0)
                                link = prior + (req + (p * left + blob - 1) // blob if left else 0)
                                return max(host, link) + g * k, max(0, host - link)

                            self.assertEqual(
                                (elapsed, tail), check(len(assigned.experts), x in assigned.experts)
                            )
                            if policy in m.FIXED:
                                self.assertEqual(assigned.experts, order[: m.pulls(blob, n)])
                            else:
                                best = min(
                                    check(k, x in order and k > 0)[0]
                                    for k in range(min(n, 16) + 1)
                                    if k or not (part == blob and x in order)
                                )
                                self.assertEqual(elapsed, best)
                            self.assertTrue(set(assigned.experts) <= set(order))
                            self.assertEqual(len(set(assigned.experts)), len(assigned.experts))

    def test_cache(self):
        args = ([0, 5], [(2, {1: 2, 2: 1, 3: 1}, 3)] * 2, m.IQ1, 'lfu', 32, True)
        for bypass, expected in ((None, (1, 2)), (3, (1, 3))):
            seen = []

            def plan(t, blob, order):
                seen.append(order)
                return m.TransferPlan((3, 2), bypass) if not t else 0

            counts = m.replay_layer(*args, ordered_planner=plan)
            self.assertEqual(seen, [(1, 2, 3), expected])
            self.assertEqual(counts, (5, 2, 1))
        for bad in [((2, 2), None), ((4,), None), ((True,), None), ((2,), 1), ((1,), True)]:
            with self.assertRaises(ValueError):
                m.replay_layer(*args, ordered_planner=lambda *a: m.TransferPlan(*bad))
        with self.assertRaises(ValueError):
            m.replay_layer(*args, ordered_planner=lambda *a: m.TransferPlan((1,)), cpu_only={1})

    def test_public(self):
        data = m.load()
        m.audit(data)
        held = {p: r for f, p, r in m.summaries(data) if f == 'held'}
        self.assertEqual(held['rank131']['split_us'], 120707866)
        self.assertEqual(held['fixed_pages']['changed_visits'], 0)
        self.assertEqual(held['pages']['bytes'], 1280189896704)
        self.assertEqual(held['pages']['to_cpu'] + held['pages']['to_gpu'], 23934)
        for bad in (data[::-1], data[1:], data + data[:1]):
            with self.assertRaises(ValueError):
                m.audit(bad)
        for policy, k in [
            ('rank131', 'split_us'),
            ('fixed_pages', 'to_gpu'),
            ('pages', 'residual_us'),
            ('pages', 'changed_visits'),
            ('wait400', 'wasted_bytes'),
            ('always', 'used'),
        ]:
            i = next(i for i, r in enumerate(data) if r['policy'] == policy)
            value = 10**14 if k == 'changed_visits' else data[i][k] + 1
            with self.subTest(policy=policy, k=k), self.assertRaises(ValueError):
                m.audit(data[:i] + [dict(data[i], **{k: value})] + data[i + 1 :])


if __name__ == '__main__':
    unittest.main()
