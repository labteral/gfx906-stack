#!/usr/bin/env python3
"""Check the Linux IQ1_S loop boundaries and both memory schedules without a compiler."""
import sys
import unittest

sys.dont_write_bytecode = True
from maya_stage251 import ARMS, SHARED_ARMS, INDEX_ARMS, LOADS, FIELDS, extract, function, normalized
from maya_planes232_test import load


def fixture():
    # Use only the opcodes, branch targets and strides needed to distinguish
    # the stock branch from the paired path. No assembly is executed.
    index = ['vpmovzxbw', 'vpmullw', 'vpshufb']*2 + ['vpor']*8 + [
        'vmovdqa\t%ymm1, -32(%rax)', 'vmovdqa\t%ymm3, (%rax)',
        'addq\t$50, %rax', 'addq\t$64, %rdx', 'cmpq', 'jne\t.LBB8_1']
    dot = (['movzwl', 'vmovq']*32 + ['vpunpcklqdq']*16 + ['vpsignb', 'vpmaddubsw']*8 +
           ['vpsignw', 'vcvtph2ps', 'vpmaddwd', 'vpmaddwd', 'vpshufb',
            'vfmadd231ss', 'vfmadd231ps', 'addq\t$64, %r11', 'addq\t$288, %rax',
            'addq\t$50, %r13', 'cmpq', 'jne\t.LBB8_3'])
    return '\n'.join(['_ZN7pair2484rowsILb1EE:', '.LBB8_1:', *index,
                      'vpxor', 'vpxor', 'xorl', 'movq', 'leaq', '.LBB8_3:', '#APP',
                      '#NO_APP', *dot, 'jmp\t.LBB8_4', '.Lfunc_end8:'])


class LinuxSchedule(unittest.TestCase):
    def test_extract(self):
        body = function(fixture(), True)
        index, middle, dot = extract(body, 'stage251')
        self.assertEqual((len(index), len(middle), dot[-1]), (20, 5, 'jne\t.LBB8_3'))
        for old, new in (('movzwl', 'movslq'), ('vpsignb', 'vpsignw'), ('vpshufb', 'vpermd'),
                         ('vfmadd231ss', 'vmulss'), ('$288,', '$292,'), ('jne\t.LBB8_3', 'jne\t.LBB8_1'),
                         ('jne\t.LBB8_1', 'jne\t.LBB8_3'), ('xorl', 'jmp'), ('vpmullw', 'vpmulhw')):
            with self.subTest(old=old), self.assertRaises(ValueError):
                extract(body.replace(old, new), 'stage251')
        for wrong in ('block', 'pair248', 'early_only', 'shuffle_only'):
            with self.assertRaises(ValueError):
                extract(body, wrong)
        with self.assertRaises(ValueError):
            function(fixture()+'\n'+fixture(), True)

    def test_direct_fields(self):
        body = function(fixture(), True)
        code = body.replace('vpor\n'*8, 'vbroadcasti128\n'+'vpor\nvpand\n'*2)
        ix, mid, dot = extract(code, 'index259')
        self.assertEqual(len(ix),17)
        self.assertEqual((mid,dot),extract(body,'stage251')[1:])
        for bad in (body,code.replace('vbroadcasti128','vpermq'),code.replace('vpand','vpsrlw'),
                    code.replace('vpor','vpaddb'),code.replace('vpshufb','vpshufd')):
            with self.assertRaises(ValueError):
                extract(bad, 'index259')
        with self.assertRaises(ValueError):
            extract(code, 'stage251')

    def test_direct_schedule(self):
        rows = load('maya-index259.csv')
        self.assertEqual(tuple(rows[0]), FIELDS)
        self.assertEqual(tuple(r['arm'] for r in rows), INDEX_ARMS)
        ref = load('maya-stage251.csv')
        self.assertEqual(rows[:2], [ref[0],ref[-1]])
        _, local, direct = rows
        self.assertEqual(direct['index_insns'],'17')
        for key in ('object_sha256','loops_sha256'):
            self.assertRegex(direct[key], '^[0-9a-f]{64}$')
            self.assertNotIn(direct[key], {row[key] for row in ref})
        for key in FIELDS[4:-4]:
            self.assertEqual(local[key],direct[key])
        for key in FIELDS[-4:]:
            self.assertLess(int(direct[key]),int(local[key]))

    def test_grid_reads(self):
        body = function(fixture(), True).replace('vpor\n'*8, 'vbroadcasti128\n'+'vpor\nvpand\n'*2)
        for arm, recipe in LOADS.items():
            ops = ''.join((op+'\n')*n for op,n in recipe.items())
            sample = body.replace('movzwl\nvmovq\n'*32 + 'vpunpcklqdq\n'*16, ops)
            if arm == 'gather64':
                sample = sample.replace('leaq\n', 'leaq\nvpxor\n')
            else:
                sample = sample.replace('vpsignb\n', 'movzwl\n'*32+'vpsignb\n', 1)
            with self.subTest(arm=arm):
                extract(sample, arm)
                for bad in (body, sample.replace(next(iter(recipe))+'\n', 'nop\n', 1)):
                    with self.assertRaises(ValueError):
                        extract(bad, arm)

    def test_grid_costs(self):
        rows = load('maya-load279.csv')
        self.assertEqual(rows[:3], load('maya-index259.csv'))
        self.assertEqual(tuple(r['arm'] for r in rows), (*INDEX_ARMS, *LOADS))
        for key in ('loops_sha256', 'object_sha256'):
            self.assertEqual(len(set(r[key] for r in rows)), len(rows))
            for r in rows:
                self.assertRegex(r[key], '^[0-9a-f]{64}$')
        for key, values in dict(index_insns=[17]*4, bridge_insns=[5,6,5,5],
                                dot_insns=[140,100,155,156], dot_uops=[160,174,159,160],
                                dot_stores=[0]*4, dot_loads=[76,26,77,76]).items():
            self.assertEqual([int(r[key]) for r in rows[3:]], values)
        for r in rows[3:]:
            delta = [int(r[k])-int(rows[2][k]) for k in FIELDS[-4:]]
            if r['arm'] == 'mixed64':
                self.assertEqual(delta, [1,0,0,-1])
            else:
                self.assertGreater(min(delta), 0)

    def test_numeric_labels(self):
        def clean(n, value):
            return normalized([[f'vpand\t.LCPI{n}_4(%rip)', f'jne\t.LBB{n}_3']],
                              f'.LCPI{n}_4:\n\t.short\t{value} # imm\n')
        self.assertEqual(clean(7, 14), clean(12, 14))
        self.assertNotEqual(clean(7, 14), clean(12, 15))

    def test_shared_schedule(self):
        rows = load('maya-share253-loops.csv')
        self.assertEqual(tuple(rows[0]), FIELDS)
        self.assertEqual(tuple(r['arm'] for r in rows), SHARED_ARMS)
        ref = load('maya-stage251.csv')
        self.assertEqual(rows[:2], [ref[0],ref[-1]])
        for key in ('object_sha256','loops_sha256'):
            self.assertRegex(rows[-1][key], '^[0-9a-f]{64}$')
            self.assertNotEqual(rows[-1][key],rows[-2][key])
        for key in FIELDS[3:]:
            self.assertEqual(rows[-1][key],rows[-2][key])

    def test_tables(self):
        rows = load('maya-stage251.csv')
        self.assertEqual(tuple(rows[0]), FIELDS)
        self.assertEqual(tuple(r['arm'] for r in rows), ARMS)
        for key in ('object_sha256', 'loops_sha256'):
            self.assertEqual(len({r[key] for r in rows}), 5)
            for row in rows:
                self.assertRegex(row[key], '^[0-9a-f]{64}$')
        for key, values in dict(index_insns=[20]*5, bridge_insns=[5]*5,
                                dot_stores=[0, 1, 0, 0, 0], dot_vpermd=[0, 4, 4, 0, 0],
                                dot_vpshufb=[0, 0, 0, 1, 1], dot_uops=[178, 169, 168, 160, 160],
                                dot_loads=[80, 77, 78, 76, 76]).items():
            self.assertEqual([int(r[key]) for r in rows], values)
        for key in ('noalias9', 'ordered9', 'noalias20', 'ordered20'):
            original, first, early, shuffle, both = [int(r[key]) for r in rows]
            self.assertTrue(both < shuffle < early < min(original, first))
            self.assertEqual(first > original, key.startswith('ordered'))
        for r in rows:
            self.assertTrue(int(r['dot_cycles20']) < int(r['noalias20']) < int(r['ordered20']))
            self.assertLess(int(r['noalias9']), int(r['ordered9']))


if __name__ == '__main__':
    unittest.main()
