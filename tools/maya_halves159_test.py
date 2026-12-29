#!/usr/bin/env python3
"""Check #159 against the public table and synthetic layer observations."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
from maya_halves159 import FIELDS, Sample, capture, compare, emit, main, public
from maya_stages import DATA


def records(rows):
    return [dict(zip(FIELDS, r, strict=True)) for r in rows]


def synthetic(rotations=2, *, empty=False, disjoint=False):
    """Three samples per layer per rotation, with a different width in each."""
    lines = ['unrelated synthetic text']
    for i in range(40 * rotations):
        width = 1 if i < 40 else 7
        for offset in (0, 13, 27):
            layer = (i + offset) % 40
            early = layer < 20
            size = 96 if (early if disjoint else layer < 5) else 64
            pulls = 0 if empty or width == 7 else (3 if layer == 7 else 2 if layer in (5, 6, 20) else 1)
            wait = (2, 1, 4, 8)[pulls] if early else (1, 2, 6)[pulls]
            ms = (1, 2, 0, 9 if early else 3, 5, 6, wait, 8, 2)
            fields = ('sample150', 1 + 8*i, layer, width, 1 if width == 1 else 2, pulls, pulls*size, 0)
            lines.append(' '.join(map(str, fields)) + ' ' + ' '.join(f'{v:.6f}' for v in ms))
    return lines + [f'sample150_end {320 * rotations}']


class HalvesTest(unittest.TestCase):
    def test_public_table(self):
        text = io.StringIO()
        emit(public(), text)
        self.assertEqual(text.getvalue().encode(), (DATA / 'maya-halves159.csv').read_bytes())
        rows = list(csv.DictReader(text.getvalue().splitlines()))
        self.assertEqual(len(rows), 64)
        self.assertEqual({(r['source'], r['phase']) for r in rows}, {('114', 'decode')})
        cases = [('A1', 'all', 436, 416, 435, 411), ('B1', 'all', 683, 685, 657, 662),
                 ('A1', 'assumed_iq1', 174, 416, 174, 411), ('B1', 'assumed_iq1', 275, 685, 265, 662)]
        for task, subset, ne, nl, me, ml in cases:
            for stage in ('wait', 'transfer'):
                selected = [r for r in rows if (r['session'], r['subset'], r['stage']) == (task, subset, stage)]
                raw, matched, *cells = selected
                self.assertEqual([int(r[k]) for r in (raw, matched) for k in ('early_n', 'late_n')], [ne, nl, me, ml])
                self.assertEqual(int(raw['early_layers']), 20 if subset == 'all' else 8)
                self.assertEqual(int(raw['late_layers']), 20)
                self.assertEqual([int(c['width']) for c in cells], list(range(1, 7)))
                for c in cells:
                    self.assertAlmostEqual(float(c['pooled_weight']), (int(c['early_n']) + int(c['late_n']))/(me+ml))

    def test_unbalanced(self):
        rows = [Sample(0, 1, 100, 0)] * 9 + [Sample(20, 1, 25, 0)] * 31
        for w in range(2, 7):
            rows += [Sample(0, w, 10, 0), Sample(20, w, 20, 0)] * 10
        rows.append(Sample(0, 16, 100, 0))
        result = records(compare(rows, 'A1', 'all'))
        raw, matched, first, second = result[:4]
        self.assertAlmostEqual(raw['early_share_pct'], 100 * 1500/3275)
        self.assertAlmostEqual(raw['early_over_late'], (1500/60)/(1775/81))
        self.assertEqual((matched['early_excluded'], matched['late_excluded']), (1, 0))
        self.assertAlmostEqual(first['pooled_weight'], 2/7)
        self.assertAlmostEqual(matched['early_mean_us'], 250/7)
        self.assertAlmostEqual(matched['late_mean_us'], 150/7)
        self.assertAlmostEqual(matched['early_over_late'], 5/3)
        self.assertEqual([r['warning'] for r in (matched, first, second)], ['under_10', 'under_10', ''])
        self.assertIsNone(result[8]['early_share_pct'])
        self.assertIsNone(result[9]['early_over_late'])
        with self.assertRaises(ValueError):
            list(compare([r for r in rows if r.layer != 20 or r.width != 5], 'A1', 'all'))

    def test_observer(self):
        rows = records(capture(synthetic()))
        self.assertEqual({r['phase'] for r in rows}, {'unreported'})
        self.assertEqual({r['stage'] for r in rows}, {'wait', 'fetch'})
        raw, matched, *cells = [r for r in rows if r['stage'] == 'wait']
        self.assertEqual((raw['early_n'], raw['late_n']), (120, 120))
        # Size 96 and three pulls have no late counterpart. Width 7 has no
        # pulls, so the first rotation supplies the observed sizes by layer.
        self.assertEqual([(r['width'], r['pulls'], r['bytes_per_pull'], r['early_n'], r['late_n']) for r in cells],
                         [(1, 1, 64, 36, 57), (1, 2, 64, 6, 3), (7, 0, 64, 45, 60)])
        self.assertEqual((matched['early_excluded'], matched['late_excluded']), (33, 0))
        self.assertAlmostEqual(matched['early_mean_us'], 1000 * (93 + 4*9 + 2*105)/207)
        self.assertAlmostEqual(matched['late_mean_us'], 1000 * (2*93 + 6*9 + 105)/207)
        self.assertEqual(matched['warning'], 'under_10')
        fetch, = [r for r in rows if r['stage'] == 'fetch' and r['comparison'] == 'matched']
        self.assertAlmostEqual(fetch['early_over_late'], 3)
        zero = records(capture(synthetic(1, empty=True)))
        self.assertEqual(zero[2]['bytes_per_pull'], 'unknown')

    def test_incomplete(self):
        lines = synthetic()
        for bad in (lines[:-1], lines[2:], lines + lines, lines[:4] + ['sample150_end 1'],
                    synthetic(disjoint=True), ['sample150 invalid']):
            with self.assertRaises(ValueError):
                list(capture(bad))

    def test_private_cli(self):
        for lines in (synthetic(), ['sample150 invalid'], None):
            out, err = io.StringIO(), io.StringIO()
            stream = io.StringIO('\n'.join(lines)) if lines else OSError('synthetic path')
            with patch.object(Path, 'open', side_effect=[stream]), redirect_stdout(out), redirect_stderr(err):
                try:
                    main(['--log', 'synthetic-path'])
                except SystemExit as exc:
                    err.write(str(exc))
            self.assertNotIn('synthetic', (out.getvalue() + err.getvalue()).lower())
            if lines and len(lines) > 1:
                self.assertIn('WARN', err.getvalue())
                self.assertIn('unreported', out.getvalue())
            else:
                self.assertIn('FAIL', err.getvalue())
                self.assertEqual(out.getvalue(), '')


if __name__ == '__main__':
    unittest.main()
