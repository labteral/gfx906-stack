#!/usr/bin/env python3
"""Check causal replacement, size classes, attribution and break-even costs."""
from unittest import TestCase, main

import maya_refresh241 as m


def stats(keys,policy):
    visits = [[(m.IQ1,1,(key,))] for key in keys]
    return dict(zip(m.FIELDS,m.run(visits,{1},policy)))


class RefreshTest(TestCase):
    def test_strict_margin_and_format(self):
        mixed = 384*2
        scores = {1:2,2:4,3:10,4:9,mixed:3,mixed+1:24}
        old = {1,2,mixed}
        self.assertEqual(list(m.changes(old,scores,8)),[(mixed,mixed+1)])
        self.assertEqual(list(m.changes(old,scores,7)),[(1,3),(mixed,mixed+1)])
        self.assertEqual(list(m.changes(old,scores,0)),[(1,3),(2,4),(mixed,mixed+1)])
        self.assertEqual(list(m.changes({mixed},{1:80},0)),[])

    def test_causality_and_overwrite(self):
        # The first block finishes before any replacement. Key 2 is then
        # converted, gets no hits, and the original key has to be rebuilt.
        a = stats([2]*32,'last32')
        self.assertEqual((a['added_full'],a['hits']),(0,0))
        b = stats([2]*32+[1]*33,'last32')
        self.assertEqual((b['added_full'],b['hits'],b['unused'],b['once']),(2,1,1,1))
        self.assertEqual((b['gained'],b['lost'],b['uses_new']),(0,32,1))
        self.assertEqual(b['save125'],53*m.UNIT)
        self.assertEqual(stats([2]*32+[1]*33,'since_start')['added_full'],0)
        self.assertEqual(stats([2]*32,'future128')['hits'],32)

    def test_last_or_cumulative(self):
        keys = [2]*128+[1]*128+[1]
        a,b = (stats(keys,p) for p in ('plus8','since_plus8'))
        self.assertEqual((a['added_full'],a['hits']),(2,1))
        self.assertEqual((b['added_full'],b['hits']),(1,0))

    def test_summary(self):
        rows = m.load()
        results = list(m.summaries(rows))
        self.assertEqual(len(results),180)
        for raw,row in zip(rows,results):
            count = 3*raw['added_full']+2*raw['added_mixed']
            if count:
                self.assertAlmostEqual(float(row['limit_us_125'])*count/3000,
                                       float(row['gross_ms_125']),delta=.015)
            else:
                self.assertEqual(row['limit_us_125'],'')
        for field in ('hits','added_full','unused','once','uses_new','save125'):
            bad = [dict(r,**{field:1_000_000_000_000}) if not i else r for i,r in enumerate(rows)]
            with self.assertRaises(ValueError):
                m.audit(bad)
        with self.assertRaises(ValueError):
            m.audit(rows[1:])


if __name__=='__main__':
    main()
