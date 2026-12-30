#!/usr/bin/env python3
"""Exercise branch accounting and cross-check two independent compiler reports."""
from collections import Counter
import sys
import unittest

sys.dont_write_bytecode = True
import maya_fold258 as fold
import maya_pick271 as pick
import maya_sign269 as sign
from maya_dot_loop import dot_loop


def loop(*asm):
    text = ''.join(f' {op} // {4*i+4096:08X}: {delta & 65535:08X}\n'
                   for i, (op, delta) in enumerate(asm))
    return dot_loop(text, 4096, 4*len(asm))


dot = ('v_dot4_i32_i8', 0)
stop = ('s_endpgm', 0)


class Loop(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
