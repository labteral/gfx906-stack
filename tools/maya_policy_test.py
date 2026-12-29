"""Public synthetic tests. The independent fixed-point control check needs NumPy."""
import random
import unittest
from collections import Counter
from importlib.util import find_spec

from maya_cache_replay import IQ1, IQ2, LAYERS, pulls, replay_layer
from maya_policy import (HISTORY, NEIGHBORS, SCALE, STRIDE, Matcher, balance,
                         ranking, shortlists, signals, size)
from maya_policy_replay import (BLOCKS_CSV, LAYERS_CSV, Work, check, fixed_order,
                                load, traffic)
from maya_retention import CUT, features, forecast


def window(*experts):
    return 1, Counter(experts), 0


def sample(n, layers=9):
    rng = random.Random(731)
    return [[window(*rng.sample(range(19), 6)) for _ in range(n)] for _ in range(layers)]


def direct(layers, t, layer):
    """Slow set-based formula using only the prefix available at (t, layer)."""
    candidates = []
    for j in range(max(0, t-HISTORY), t-3):
        value = 0
        for i in range(0, layer+1, STRIDE):
            query, old = (set(layers[i][k][1]) for k in (t, j))
            dice = 2048 * len(query & old) // (len(query)+len(old))
            value = (3*value + dice)//4 if i else dice
        if value:
            candidates.append((value, j))
    selected = sorted(candidates, reverse=True)[:32]
    unit = max(1, 9 * sum(s**4 for s, _ in selected))
    present = [set(row[1]) for row in layers[layer][:t]]

    def freq(n, e):
        return sum(e in row for row in present[-n:])

    def score(e):
        v = sum(s**4 * (4*(e in present[j+1]) + 3*(e in present[j+2]) + 2*(e in present[j+3]))
                for s, j in selected)
        return 256*v + unit*(4*freq(1, e) + 2*freq(4, e) + freq(32, e))

    return [(freq(32, e), score(e)) for e in range(19)]


class PolicyTest(unittest.TestCase):
    def test_matches_need_three_finished_successors(self):
        matcher = Matcher()
        for _ in range(4):
            self.assertEqual(matcher.visit({0, 7}, None), ([], ()))
        self.assertEqual(matcher.visit({0, 1}, None), ([512], ((0, 512**4),)))
        with self.assertRaisesRegex(ValueError, 'unfinished successor'):
            list(signals([window(1)]*4, [(), (), (), ((0, 1),)]))

    def test_bounded_history_and_tie_order(self):
        matcher = Matcher()
        for _ in range(HISTORY+3):
            _, choices = matcher.visit({383}, None)
        self.assertEqual(len(matcher.past), HISTORY)
        self.assertEqual(choices, tuple((HISTORY-4-i, SCALE**4) for i in range(NEIGHBORS)))
        self.assertLess((256+4+8+32)*9*NEIGHBORS*SCALE**4, 2**63)

    def test_scores_against_direct_formula(self):
        layers = sample(48)
        matches = list(shortlists(layers))
        for i in (0, 3, 4, 7, 8):
            rank = ranking(layers[i], (m[i//STRIDE] for m in matches))
            for t in (0, 1, 3, 4, 5, 31, 32, 33, 47):
                for e, (f, expected) in enumerate(direct(layers, t, i)):
                    self.assertEqual(rank(t, e, f), expected)

    def test_rollover_keeps_keys_and_successors_aligned(self):
        layers = sample(HISTORY+3, 1)
        rank = ranking(layers[0], (m[0] for m in shortlists(layers)))
        for t in (HISTORY, HISTORY+1, HISTORY+2):
            for e, (f, expected) in enumerate(direct(layers, t, 0)):
                self.assertEqual(rank(t, e, f), expected)

    def test_no_later_layers_future_windows_or_residency_flags(self):
        layers = sample(55)
        prefix = [layer[:30] for layer in layers]
        changed = [[(w, c, 99) if t < 29 or (t == 29 and i <= 4) else window(383)
                    for t, (w, c, _) in enumerate(layer)] for i, layer in enumerate(layers)]
        self.assertEqual(list(shortlists(layers))[:30], list(shortlists(prefix)))

        def first_two_groups(x):
            return [row[:2] for row in list(shortlists(x))[:30]]

        self.assertEqual(first_two_groups(changed), first_two_groups(prefix))
        for x in (layers, changed):
            scores = signals(x[4], (m[1] for m in shortlists(x)))
            other = signals(prefix[4], (m[1] for m in shortlists(prefix)))
            self.assertEqual(list(scores)[:30], list(other))

    def test_no_frequency_credit_for_multiplicity(self):
        a = [window(4)] * 7
        b = [window(4, 4, 4)] * 7
        for group in (a, b):
            rank = ranking(group, [()]*len(group))
            self.assertEqual(rank(0, 4, 0), 0)
            self.assertEqual(rank(6, 4, 6), 18)

    def test_multiplicity_protection_and_charged_staging(self):
        # The highest multiplicity wins even against a larger tie score.
        # With one slot the second paid transfer cannot evict this landing.
        windows = [(2, {9: 2, 2: 2, 3: 2, 4: 2, 1: 1, 5: 1, 6: 1, 7: 1}, 0),
                   window(2, 0, 8, 10, 11, 12)]
        probe = Work(windows, IQ1)
        order = []

        def observe(candidates, planned):
            order.append(candidates[:planned])
            Work.score(probe, candidates, planned)

        probe.score = observe
        result = replay_layer([0, 1], windows, IQ1, 'lfu', 32, True, probe=probe,
                              retention=lambda *args: 0, promote=lambda t, e, f: -e)
        self.assertEqual(order[0], [2, 3])
        self.assertEqual(result, (12, pulls(IQ1, 8)+pulls(IQ1, 4), 1))
        self.assertEqual(probe.groups[0, '1-6'], [3, 12, 3, 11])

    def test_accounting_rejects_bad_routes_and_plans(self):
        work = Work([window(0, 1, 2, 3, 4, 5)], IQ1)
        work.predict(0, {1}, 0, [])
        work.score([2, 3, 4, 5], 1)
        for missing, planned in (([3, 4, 5], 1), ([2, 2, 4, 5], 1),
                                 ([1, 2, 3, 4], 1), ([2, 3, 4, 5], 2)):
            with self.assertRaises(ValueError):
                work.score(missing, planned)

    @unittest.skipUnless(find_spec('numpy'), 'NumPy required for refit')
    def test_ridge_matches_original_and_cannot_see_suffix(self):
        train = sample(CUT, 1)[0]
        test = sample(9, 1)[0]
        x = features(train + test)
        control = fixed_order(train, test)
        self.assertEqual(control, forecast(x, x, fixed=True).tolist())
        self.assertEqual(control[:2], fixed_order(train, test[:2]+[window(383)])[:2])


class AggregateTest(unittest.TestCase):
    def setUp(self):
        self.detail, self.blocks = load(LAYERS_CSV), load(BLOCKS_CSV)

    def test_budget(self):
        base = [r['slots'] for r in self.detail if r['policy'] == 'rank131']
        flat = balance(base)
        self.assertEqual(sum(flat), 767)
        self.assertEqual(sum(max(0, a-b) for a, b in zip(flat, base)), 56)
        for blob, count in ((IQ1, 561), (IQ2, 206)):
            group = [flat[i] for i in range(LAYERS) if size(i) == blob]
            self.assertEqual(sum(group), count)
            self.assertEqual(max(group)-min(group), 1)
        self.assertEqual(flat, balance(flat))

    def test_controls_and_both_views(self):
        check(self.detail, self.blocks)
        for rows, field in ((self.detail, 'slots'), (self.detail, 'pulls'),
                            (self.blocks, 'cpu_picks'), (self.blocks, 'rows')):
            item = next(r for r in rows if r.get('fold', 'held') == 'held'
                        and r['policy'] == 'rank131')
            item[field] += 1
            with self.assertRaises(ValueError):
                check(self.detail, self.blocks)
            item[field] -= 1

    def test_held_out_gains_and_tradeoffs(self):
        def by_layer(policy):
            return [r['pulls'] for r in self.detail if r['policy'] == policy]

        for policy, wins in (('votes', 40), ('votes_even', 23)):
            pairs = zip(by_layer(policy), by_layer('rank131'), strict=True)
            self.assertEqual(sum(a < b for a, b in pairs), wins)

        def link(policy, **subset):
            return traffic([r for r in self.blocks if r['fold'] == 'held' and r['policy'] == policy
                            and all(r[k] == v for k, v in subset.items())])[1]

        for b in range(3):
            self.assertLess(link('votes', block=b), link('rank131', block=b))
            self.assertLess(link('votes_even', block=b), link('rank131', block=b))
        self.assertGreater(link('votes', widths='7-16'), link('rank131', widths='7-16'))
        self.assertLess(link('votes_even', widths='7-16'), link('rank131', widths='7-16'))
        self.assertLess(link('votes_even'), link('rank131_even'))

    def test_aggregate_gain_and_rejected_ablation(self):
        for fold in ('dev1', 'dev2', 'held'):
            def totals(policy):
                return traffic([r for r in self.blocks if r['fold'] == fold and r['policy'] == policy])

            for base, votes, even, recent in zip(totals('rank131'), totals('votes'),
                                                  totals('votes_even'), totals('recent')):
                self.assertLess(even, votes)
                self.assertLess(votes, base)
                self.assertLess(base, recent)


if __name__ == '__main__':
    unittest.main()
