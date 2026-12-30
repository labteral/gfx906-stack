#!/usr/bin/env python3
"""Exercise branch accounting and cross-check two independent compiler reports."""
from collections import Counter
import sys
import unittest

sys.dont_write_bytecode = True
import maya_fold258 as fold
import maya_pick271 as pick
import maya_sign269 as sign
import maya_stop272 as stop272
from maya_dot_loop import dot_loop, dot_paths


def loop(*asm, inspect=dot_loop):
    text = ''.join(f' {op} // {4*i+4096:08X}: {delta & 65535:08X}\n'
                   for i, (op, delta) in enumerate(asm))
    return inspect(text, 4096, 4*len(asm))


dot = ('v_dot4_i32_i8', 0)
stop = ('s_endpgm', 0)


class Loop(unittest.TestCase):
    def test_returning_paths(self):
        # A taken back edge costs one fewer wait. The exit and its trailing
        # instructions never belong to a header-to-header path.
        costs = loop(dot, ('s_cbranch_scc0', -2), ('s_waitcnt', 0), ('s_cbranch_scc1', -4),
                     ('global_load_dword', 0), stop, inspect=dot_paths)
        self.assertEqual(costs, {(1,0,0,0,2,0,1), (1,0,0,0,4,1,2)})
        costs = loop(dot, ('s_cbranch_scc0', 2), ('ds_read_b32', 0), ('s_branch', 1),
                     ('global_load_dwordx4', 0), ('v_fmac_f32_e32', 0), ('s_cbranch_scc0', -7), stop,
                     inspect=dot_paths)
        self.assertEqual(costs, {(1,1,0,1,6,0,3), (1,1,1,0,5,0,2)})

    def test_unbounded_inner_loop(self):
        self.assertRaises(ValueError, loop, dot, dot, ('s_cbranch_scc0', -2), ('s_cbranch_scc0', -4),
                          stop, inspect=dot_paths)

    def test_out_of_line(self):
        # The branch at instruction 5 encloses the dot and misses the FMA
        # at instruction 1. Both paths loop back to the same header.
        got = loop(('s_branch', 2), ('v_fmac_f32_e32', 0), ('s_branch', 0),
                   dot, ('s_cbranch_scc0', -4), ('s_cbranch_scc1', -3), stop)
        self.assertEqual(got, Counter(v_dot4_i32_i8=1, v_fmac_f32_e32=1, s_branch=1,
                                      s_cbranch_scc0=1, s_cbranch_scc1=1))

    def test_nested(self):
        got = loop(('s_waitcnt', 0), dot, ('s_cbranch_scc0', -2), ('s_cbranch_scc1', -4), stop)
        self.assertEqual(got, Counter(v_dot4_i32_i8=1, s_cbranch_scc0=1))
        got = loop(dot, dot, ('s_cbranch_scc0', -2), ('s_cbranch_scc1', -4), stop)
        self.assertEqual(got, Counter(v_dot4_i32_i8=2, s_cbranch_scc0=1, s_cbranch_scc1=1))

    def test_reject(self):
        for asm in ((), (dot, stop), (dot, ('s_branch', 8), stop),
                    (dot, ('s_cbranch_scc0', -2), dot, stop),
                    (dot, ('s_setpc_b64', 0), ('s_cbranch_scc1', -3), stop),
                    (dot, ('s_cbranch_scc0', -2), stop, stop)):
            self.assertRaises(ValueError, loop, *asm)

    def test_controls(self):
        prev = {(r['format'], r['capacity']): r for r in fold.load()
                if r['arm'] == 'block' and r['projection'] == 'down'}
        signs = {r['capacity']: r for r in sign.load() if r['arm'] == 'block'}
        for row in pick.load()[:6]:
            src = prev[row['format'], row['capacity']]
            for field in ('normalized_sha256', 'code_bytes', 'instructions', 'waits', 'vgpr', 'sgpr', 'lds_bytes'):
                self.assertEqual(row[field], src[field])
            if row['format'] == 'IQ2_XXS':
                for field in ('normalized_sha256', 'loop_instructions', 'loop_waits'):
                    self.assertEqual(row[field], signs[row['capacity']][field])

    def test_counts(self):
        rows = pick.load()
        for key in ('spills', 'dots', 'fmac', 'vector_loads', 'lds_reads', 'barriers',
                    'vgpr', 'sgpr', 'lds_bytes', 'format', 'selects', 'normalized_sha256'):
            self.assertRaises(ValueError, pick.validate, rows[:-1] + [dict(rows[-1], **{key: '9'})])

    def test_early(self):
        rows = pick.load('stop272')
        self.assertEqual(len(rows), 8)
        for before, after in zip(rows[:4], rows[4:], strict=True):
            self.assertEqual((int(before['vgpr'])+3)//4, (int(after['vgpr'])+3)//4)
        for key in ('spills', 'dots', 'lds_reads', 'vgpr', 'branches', 'format'):
            self.assertRaises(ValueError, pick.validate, rows[:-1]+[dict(rows[-1], **{key: '999'})], 'stop272')

    def test_weighting(self):
        rows = stop272.load()
        mix = list(stop272.weighted(rows))
        self.assertEqual([(r['groups'], r['picks']) for r in mix], [(338991,338991), (551257,838128)]*3)
        for k in ('instructions', 'waits', 'branches'):
            for scope in (0, 1):
                self.assertLess(float(mix[4+scope][k+'_max']), float(mix[2+scope][k+'_min']))
        for key in rows[-1]:
            self.assertRaises(ValueError, stop272.check, rows[:-1]+[dict(rows[-1], **{key: 9999})])
        self.assertRaises(ValueError, stop272.check, rows[:-1])
        self.assertRaises(ValueError, stop272.check, [rows[1], rows[0], *rows[2:]])


if __name__ == '__main__':
    unittest.main()
