#!/usr/bin/env python3
"""Check that the linked CPU comparison cannot pass on a missing reader or changed FMA."""
import sys
import unittest

sys.dont_write_bytecode = True
from maya_lane254 import ARMS, INPUTS, SCHEDULES, SLOTS, TOTAL, inspect, settings


class Lane(unittest.TestCase):
    def test_isolation(self):
        for schedule in SCHEDULES:
            a,b,c = (settings(arm,schedule) for arm in ARMS)
            self.assertEqual(a.keys(),b.keys())
            self.assertEqual(b.keys(),c.keys())
            for one,two,name in ((a,b,'DS4_TEST_STAGE251'),(b,c,'DS4_TEST_SHARE253')):
                self.assertEqual([key for key in one if two[key]!=one[key]],[name])
                self.assertEqual((one[name],two[name]),('0','1'))
            self.assertEqual(a['DS4_IQ1S_ROWS'],'1')
            self.assertEqual(a['DS4_FAST_IQ2XXS'],'0')
            self.assertEqual(a['DS4_FAST_IQ1S'],'0')

    def test_coverage(self):
        inputs=slots=singles=0
        for sizes in ((1,1,1,1),(1,2,3,1),(8,8,8,8)):
            inputs+=len({(j%3+i*5)%16 for j,size in enumerate(sizes) for i in range(size)})
            slots+=sum(sizes)
            singles+=sizes.count(1)
        repeats=2*3*2  # two formats, three worker counts, two input patterns
        self.assertEqual((inputs*repeats,slots*repeats,singles*repeats),(INPUTS,SLOTS,72))
        self.assertEqual(TOTAL,18291024)

    def test_markers(self):
        report='lane254 calls=36 slots=516 inputs=276 single=72 mixed=258 jobs=16848'
        self.assertEqual(inspect([report],'stock'),(0,16848))
        for arm in ARMS[1:]:
            for mode in (1,3):
                ready=f'ds4: {arm} ready'
                a,b=(f'ds4: {arm} selected n={n} fma={mode}' for n in (5120,2304))
                lines=[ready,a,b,report]
                self.assertEqual(inspect(lines,arm),(mode,16848))
                for other in ARMS:
                    if arm!=other:
                        self.assertRaises(ValueError,inspect,lines,other)
                for bad in (lines[1:],lines[:-1],lines+[report],lines+[ready],lines+[a],
                            [ready,a,a,report],[ready,b,a,report],[ready,a,b[:-1]+'2',report],
                            [ready,a,b[:-1]+str(4-mode),report],lines+['ds4: share253 unavailable'],
                            [ready,a,b,report.replace('258','257')]):
                    self.assertRaises(ValueError,inspect,bad,arm)


if __name__=='__main__':
    unittest.main()
