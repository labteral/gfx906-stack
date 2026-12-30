#!/usr/bin/env python3
"""Check equal work, parser guardrails and the recorded IQ1_S loop pairs."""
import unittest
from unittest.mock import patch

import maya_duo290 as duo


def assembly(paired, clang):
    n = 1 + int(paired)
    label = '.LBB7_2' if clang else '.L7'
    start = '_ZN4maya3ds44gguf9planes2324rowsILb1EEEv' if clang else '_ZN9planes2324rowsILb1EEEvX'
    end = '.Lfunc_end7:' if clang else '\t.seh_endproc'
    ops = ['vpsignb'] * (8*n) + ['vpmaddubsw'] * (8*n) + ['vpaddw'] * (7*n)
    ops += ['vpmaddwd'] * (n+1) + ['vcvtph2ps','vpsraw'] + ['vcvtdq2ps'] * (n+1)
    ops += ['vfmadd231ps\t%ymm1, %ymm2, %ymm3'] * n
    ops += ['vfmadd231'+('ps' if paired else 'ss')+'\t%xmm1, %xmm2, %xmm3']
    ops += ['addq\t$%d, %%rdx' % step for step in (6,64,288)] + ['jne\t'+label]
    return start+':\n'+label+':\n\t'+'\n\t'.join(ops)+'\n'+end+'\n'


class PairTests(unittest.TestCase):
    def test_recorded(self):
        rows = duo.load()
        duo.audit(rows)
        self.assertEqual([(r['cycles9'],r['cycles20']) for r in rows],
                         [(414,876),(376,793)]+[(419,882),(391,820)]*2)
        for k, v in [('rows',1),('stores',1),('loads',0),('cycles20',1),('ordered9',1),
                     ('loop_sha256','bad'),('loop_sha256',rows[0]['loop_sha256'])]:
            with self.subTest(field=k,value=v):
                self.assertRaises(ValueError,duo.audit,[rows[0],{**rows[1],k:v},*rows[2:]])
        self.assertRaises(ValueError,duo.audit,rows[:-1])
        self.assertRaises(ValueError,duo.audit,[{**rows[0],'loads':13},*rows[1:]])

    def test_work(self):
        for build in duo.BUILDS:
            for i, arm in enumerate(duo.ARMS):
                with self.subTest(build=build,arm=arm), patch.object(duo,'mca',return_value=(1,1,1,0)) as run:
                    asm = assembly(i==1,build=='linux-clang')
                    row = duo.measure(build,arm,asm,None,{})
                    self.assertEqual([x.args[3]*row['rows'] for x in run.call_args_list],[40,18,18,40])
                    self.assertEqual([x.kwargs.get('ordered',False) for x in run.call_args_list],
                                     [False,False,True,True])

    def test_loop(self):
        for clang in (False,True):
            asm = assembly(True,clang)
            self.assertRaises(ValueError,duo.inner,asm,False,clang)
            for before, after in [('vpsignb','nop'),('vpaddw','nop'),('$288','$256'),
                                  ('addq\t$6','call\tf\n\taddq\t$6'),('vfmadd231ps\t%x','vfmadd231ss\t%x')]:
                with self.subTest(clang=clang,replaced=before):
                    self.assertRaises(ValueError,duo.inner,asm.replace(before,after,1),True,clang)


if __name__=='__main__':
    unittest.main()
