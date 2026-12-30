#!/usr/bin/env python3
"""Check the shape census and the variable-size CPU benchmark without a model."""
from collections import Counter
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import maya_auto264 as auto
import maya_calls256 as calls
import maya_fan270 as fan


class Patterns(unittest.TestCase):
    def test_examples(self):
        for shape in fan.COMMON:
            inputs = Counter({11-2*j:int(n) for j,n in enumerate(shape)})
            name = 'shared' if shape=='4' else 'fan-'+shape
            self.assertEqual(fan.classify(sum(inputs.values()),inputs,inputs),name)
        self.assertEqual(fan.classify(0,Counter(),Counter()),'empty')
        self.assertEqual(fan.classify(4,Counter({2:2}),Counter({9:1,2:3,8:2})),'mixed')
        self.assertEqual(fan.classify(4,Counter({2:1,9:1}),Counter({9:1,2:3,8:2})),'other-multi')
        self.assertEqual(fan.classify(4,Counter('apqr'),Counter('apqr')),'distinct')
        with self.assertRaises(ValueError):
            fan.classify(3,Counter({0:1}),Counter({0:1,1:1,2:1}))
        with self.assertRaises(ValueError):
            fan.classify(7,Counter({0:7}),Counter({0:7}))

    def test_fixtures(self):
        self.assertEqual(len(fan.COMMON),16)
        self.assertEqual(len(calls.LAYOUTS),18)
        for td in (16,19):
            cases = list(calls.common_cases(td))
            self.assertEqual(len({case.layout for case in cases}),16)
            self.assertEqual({case.schedule for case in cases},set(calls.SCHEDULES))
            for case,shape in zip(cases,fan.COMMON,strict=True):
                self.assertEqual(case.td,td)
                self.assertEqual(list(shape),sorted(shape,reverse=True))
                self.assertTrue(all('1'<=ch<='6' for ch in shape))
                groups = sum(map(int,shape))
                self.assertTrue(len(shape)<=4 and 1<=groups<=8)
                self.assertEqual(case.groups,groups)
                self.assertEqual(calls.LAYOUTS[case.layout],(len(shape),groups))
                self.assertEqual(case.jobs,groups*(116+(case.schedule!='parallel'))+
                                 len(shape)*(case.schedule=='tickets'))
            self.assertEqual(sum(case.size for case in cases),9507840)

    @unittest.skipUnless(shutil.which('c++'), 'C++20 compiler unavailable')
    def test_assignments(self):
        # A wrong mapping such as 3+1 in place of 2+2 would still pass a
        # comparison between two readers that use the same synthetic bank.
        source = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>
constexpr int kWin=16, E0=5120, F0=2304;
constexpr float sentinel=-1.f;
struct Native {
    static constexpr int ne=4;
    std::vector<std::array<std::vector<uint8_t>,3>> matrices;
    std::vector<float> x;
    Native(int,uint32_t,int count): matrices(count) {}
    unsigned next(){return 0;}
};
struct LaneEnt { int e,slot0,n,tok[16]; const uint8_t* src[3]; };
#include "maya_banks.hpp"
int main(int argc,char** argv){
    for (int i=1;i<argc;++i) {
        Bank256 bank(19,0,argv[i]);
        int j=0,slot=0;
        std::printf("%d %d",bank.inputs,bank.slots);
        for (auto& e:bank.ents) {
            assert(e.e==j++ && e.slot0==slot);
            slot+=e.n;
            std::putchar(' ');
            for (int k=0;k<e.n;++k) std::printf("%d",e.tok[k]);
        }
        std::putchar('\n');
    }
}
"""
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work)/'bank'
            subprocess.run(['c++','-std=c++20','-I',Path(__file__).resolve().parent,
                            '-x','c++','-','-o',exe],input=source,text=True,check=True)
            lines = subprocess.check_output([exe,*calls.LAYOUTS],text=True).splitlines()
        old = {'shared':'0 0 0 0', 'distinct':'0 1 2 3', 'mixed':'0 0 01 12'}
        for (layout,(inputs,slots)),line in zip(calls.LAYOUTS.items(),lines,strict=True):
            ids = old.get(layout) or ' '.join(str(i) for i,n in enumerate(layout[4:]) for _ in range(int(n)))
            self.assertEqual(line,f'{inputs} {slots} {ids}',layout)

    def test_cover(self):
        rows = fan.load()
        held, = [r for r in fan.summary(rows) if (r['fold'],r['widths'],r['down'])==('held','1-6','both')]
        self.assertEqual([held[k] for k in ('cpu_calls','groups','old_calls','common_calls','union_calls','union_groups')],
                         [70504,379806,1023,42732,42919,154294])
        self.assertRaises(ValueError,fan.audit,rows[1:])
        self.assertRaises(ValueError,fan.audit,rows+rows[:1])
        idx = next(i for i,row in enumerate(rows) if row['layout']=='fan-21')
        for field in fan.FIELDS:
            bad = [*rows]
            bad[idx] = dict(rows[idx])
            bad[idx][field] += 1
            self.assertRaises(ValueError,fan.audit,bad)

    def test_iq2_coverage(self):
        case = calls.Case('fan-3221',4,1,16,'tickets')
        jobs = 8*117+4
        self.assertEqual(case.jobs,jobs)
        lines = ['auto264 layout=fan-3221 workers=4 banks=1 width=2304 iq1rows=1 gate=0 down=3']
        for arm in (0,1,2):
            used = 40960 if arm else 0
            lines.append(f'auto264 dry={arm} jobs={jobs} chosen={used} original={40960-used}')
        for arm in (0,2,0):
            lines.append(f'auto264 bracket=0 arm={arm} calls=1 jobs={jobs} ns=0 uj=0')
        def verify(rows):
            return auto.verify(case,2304,(0,2),0,None,None,rows,bytes(case.size),require_native=True)
        self.assertEqual(verify(lines)[:2],('native','v1'))
        for good,bad in (('40960','20480'),('940','472'),('fan-3221','shared')):
            self.assertRaises(ValueError,verify,[line.replace(good,bad) for line in lines])


if __name__ == '__main__':
    unittest.main()
