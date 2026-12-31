#!/usr/bin/env python3
"""Check within-request pairing, weighting, interval units and archived coverage."""
from pathlib import Path
import tempfile
import unittest

from maya_stages import samples, STAGES
from maya_width321 import FIELDS, paired, table


def visit(req, layer, width, fetch, wait=0):
    t = [0.0] * len(STAGES)
    t[STAGES.index('transfer')] = fetch
    t[STAGES.index('wait')] = wait
    return req, 1, layer, width, t


class Widths(unittest.TestCase):
    def test_equal_keys_and_requests(self):
        rows = [visit(1, 0, 2, 1), visit(1, 0, 2, 3), visit(1, 0, 6, 2),
                visit(1, 1, 2, 1), visit(1, 1, 6, 1),
                visit(2, 0, 2, 3), visit(2, 0, 6, 9, 3),
                visit(1, 2, 2, 99), visit(2, 2, 6, 99), visit(1, 0, 3, 99)]
        result = paired(rows, 6)
        self.assertEqual(result[:10], (2, 2, 3, 5, 4, 4, 3, 1, 1, 1))
        self.assertEqual(tuple(x/1_000_000 for x in result[10:16]), (2, 4, 0, 1, 2, 5))
        self.assertEqual(result[16], 1_000_000)
        self.assertEqual(result[17]*6, 5_000_000)
        self.assertEqual(result[18:], (3_000_000, 1_500_000))

    def test_no_cross_request_or_layer_pairs(self):
        for other in (visit(1, 1, 6, 3), visit(2, 0, 6, 3), visit(1, 0, 1, 3)):
            with self.assertRaises(ValueError):
                paired([visit(1, 0, 2, 1), other], 6)

    def test_prefill_is_excluded(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'stages.csv'
            path.write_text('request,turn,window,layer,width,path,phase,' +
                            ','.join(k+'_ms' for k in STAGES) + '\n' +
                            '8,2,1,0,6,2,prefill,' + ','.join(['1']*10) + '\n' +
                            '8,2,4,1,2,2,decode,' + ','.join(['2']*10) + '\n')
            self.assertEqual(list(samples(path, include_request=True)), [(8, 2, 1, 2, [2.0]*10)])
            self.assertEqual(list(samples(path)), [(2, 1, 2, [2.0]*10)])

    def test_archive(self):
        data = [dict(zip(FIELDS, row, strict=True)) for row in table()]
        self.assertEqual(len(data), 8)
        self.assertEqual([(r['session'], r['requests'], r['pairs'], r['longer_fetch'], r['longer_wait'])
                          for r in data if r['wide'] == 6],
                         [('A1-114', 6, 58, 58, 25), ('B1-114', 6, 83, 83, 39)])
        for r in data:
            self.assertLessEqual(r['matched_2'], r['all_2'])
            self.assertLessEqual(r['matched_wide'], r['all_wide'])


if __name__ == '__main__':
    unittest.main()
