#!/usr/bin/env python3
"""Causality, normalization and accounting checks for the development replay."""
import unittest
from collections import Counter

from maya_match329 import (HISTORY, MATCH, SCALE, TABLE, VOTE, adjusted, check, load,
                           matches, passes, shortlists, vote_rank)


def visit(*ids, width=1):
    return width, Counter(ids), 0


class ForecastTests(unittest.TestCase):
    def test_control_and_rollover(self):
        group = [visit(i % 5, (i+1) % 5) for i in range(HISTORY+2)]
        control = list(shortlists([group]))
        self.assertEqual(list(matches([group], 'votes')), control)
        self.assertEqual(control[-1][0][0], (HISTORY-5, SCALE**4))
        for mode in MATCH:
            lists = list(matches([group], mode))
            self.assertEqual(lists[-1][0][0][0], HISTORY-5)
            self.assertTrue(all(j < min(t, HISTORY)-3
                                for t, (best,) in enumerate(lists) for j, _ in best))

    def test_no_future_or_deeper_layer_leak(self):
        prefix = [visit(1)]*5
        group = prefix + [visit(2)]
        for mode in MATCH:
            base = list(matches([prefix], mode))
            self.assertTrue(all(row == [()] for row in base[:4]))
            self.assertEqual(base[4], [((0, SCALE**4),)])
            mixed = list(matches([group]*4 + [[visit(2)]*4 + [visit(3)]*2], mode))
            self.assertEqual([[row[0]] for row in mixed[:5]], base)
            self.assertEqual(mixed[4][1], ((0, (3*SCALE//4)**4),))

    def test_rarity_counts_previous_windows_once(self):
        # Seven prior uses still count as rare, including when repeated in a row.
        group = [visit(1, 1)]*7 + [visit(1, 2)]*2
        lists = list(matches([group], 'rarity'))
        self.assertEqual(dict(lists[7][0])[0], (2*SCALE//3)**4)
        self.assertEqual(dict(lists[8][0])[0], (SCALE//2)**4)

    def test_overlap_floor_and_ceiling(self):
        self.assertEqual(adjusted(96, 96, 23), 0)
        self.assertEqual(adjusted(96, 96, 24), 0)
        self.assertEqual(adjusted(96, 96, 60), SCALE//2)
        self.assertEqual(adjusted(96, 96, 96), SCALE)

    def test_successor_normalization(self):
        # At time 4, key 0 has three completed successors. Expert 1 occurs twice.
        group = [visit(0), visit(1, width=2), visit(1, 2), visit(3), visit(4)]
        choices = [()]*4 + [((0, 10),)]
        for mode, unit, contribution in [('per_row', 70, 50), ('first', 90, 40)]:
            rank = vote_rank(group, choices, policy=mode)
            self.assertEqual(rank(4, 1, 2), 256*contribution + 6*unit)
            self.assertEqual(rank(4, 2, 1), 256*30 + 3*unit)
            self.assertEqual(rank(4, 3, 1), 256*20 + 7*unit)
            self.assertEqual(rank(4, 4, 0), 0)
            self.assertEqual(rank(1, 0, 1), 7)

    def test_incomplete_successor(self):
        for mode in VOTE:
            with self.assertRaisesRegex(ValueError, 'unfinished successor'):
                vote_rank([visit(0)]*4, [()]*3 + [((0, 12),)], policy=mode)

    def test_gate_and_published_inventory(self):
        good = dict(planned_bytes=-1, split_us=-1, cpu_picks=0)
        self.assertTrue(passes(good))
        for k in good:
            self.assertFalse(passes({**good, k: good[k]+1}))
        rows = load(TABLE)
        check(rows)
        for i, patch in [(0, dict(split_us=1)), (4, dict(planned_bytes=123)),
                         (5, dict(cpu_picks=-1)), (22, dict(fold='held'))]:
            with self.assertRaises(ValueError):
                check(rows[:i] + [{**rows[i], **patch}] + rows[i+1:])
        with self.assertRaises(ValueError):
            check(rows[:-1])


if __name__ == '__main__':
    unittest.main()
