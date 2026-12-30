#!/usr/bin/env python3
"""Check the whole-call bracket controller without timing or reading real counters."""
import csv
import io
from pathlib import Path
import subprocess as sp
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import maya_calls256 as bench


class TestCalls(unittest.TestCase):
    def setUp(self):
        self.case = bench.Case('shared',4,1,19,'serial')
        self.raw = bytes(self.case.size*2)

    def test_protocol(self):
        for name in ('share253','index259','shared259','reuse259'):
            with self.subTest(name=name):
                self.protocol(name)

    def protocol(self,name):
        before,trial=bench.TRIALS[name]
        expected=list(bench.lane.INDEX_ARMS)+9*[before,trial,before]
        calls = []
        def run(cmd,**kwargs):
            exe,path,layout,workers,banks,td,n,zone = cmd
            arm=expected[len(calls)]
            self.assertEqual(path,bench.index.DIRECT.get(arm,arm))
            timed = len(calls)>=len(bench.lane.INDEX_ARMS)
            self.assertEqual((exe,layout,workers,banks,td),(__file__,'shared','4','1','19'))
            self.assertEqual((n,zone),('64','0') if timed else ('0','-1'))
            self.assertEqual(kwargs['env'],bench.lane.settings(arm,bench.SCHEDULES['serial'],indices=True))
            calls.append(arm)
            ns,uj = ((20_000_000,20) if arm==trial else (22_000_000,22)) if timed else (0,0)
            count = 64 if timed else 1
            marker = '' if arm=='stock' else (f'ds4: {path} ready\nindex260 direct={kwargs["env"][bench.index.FLAG]}\n'
                                               f'ds4: {path} selected n=5120 fma=1\nds4: {path} selected n=2304 fma=1\n')
            line = (f'calls256 layout=shared workers=4 banks=1 td=19 calls={count} slots=4 inputs=1 '
                    f'jobs={468*count} fma=1 ns={ns} uj={uj}')
            return sp.CompletedProcess(cmd,0,self.raw,(marker+line).encode())
        with patch.object(bench.sp,'run',run):
            out = bench.exercise('.',__file__,{},self.case,trial=name,zone=0,limit=100)
        self.assertEqual(calls,expected)
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual(len(rows),9)
        for i,row in enumerate(rows,1):
            self.assertEqual((row['control'],row['trial']),(before,trial))
            self.assertEqual(int(row['bracket']),i)
            self.assertEqual(row['median_throughput_gain_pct'],'10.000')
            self.assertEqual(row['median_package_saving_pct'],'9.091')
            self.assertEqual(row['time_verdict'],'faster')
            self.assertEqual(row['wins'],'9')

    def test_buffers(self):
        row = 'calls256 layout=shared workers=4 banks=1 td=19 calls=1 slots=4 inputs=1 jobs=468 fma=3 ns=0 uj=0'
        def decode(lines,raw=self.raw):
            return bench.inspect(self.case,'stock',0,False,lines,raw)
        self.assertEqual(decode([row]),(3,0,0))
        for bad in ([],[row,row],[row.replace('468','469')],[row.replace('ns=0','ns=1')],
                    [row.replace('td=19','td=16')],[row.replace('uj=0','uj=1')],[row.replace('fma=3','fma=2')]):
            self.assertRaises(ValueError,decode,bad)
        self.assertRaises(ValueError,decode,[row],self.raw[:-1])
        self.assertRaises(ValueError,decode,[row],self.raw[:-1]+b'x')
        case = bench.Case('mixed',4,4,16,'tickets')
        raw = b''.join(bytes([j])*case.size for j in (1,2,3,4,4))
        lines = ['ds4: stage251 ready','ds4: stage251 selected n=5120 fma=3','index260 direct=0',
                 'calls256 layout=mixed workers=4 banks=4 td=16 calls=4 slots=6 inputs=3 jobs=1884 fma=3 ns=0 uj=0']
        self.assertEqual(bench.inspect(case,'stage251',0,False,lines,raw),(3,0,0))
        self.assertRaises(ValueError,bench.inspect,case,'stage251',0,False,lines,bytes(len(raw)))
        self.assertRaises(ValueError,bench.inspect,case,'stage251',0,False,[*lines,'ds4: stage251 selected n=2304 fma=3'],raw)
        self.assertRaises(ValueError,bench.inspect,case,'stage251',0,False,[lines[0],lines[1][:-1]+'1',*lines[2:]],raw)
        direct = [*lines[:2],'index260 direct=1',lines[-1]]
        self.assertEqual(bench.inspect(case,'index259',0,False,direct,raw),(3,0,0))
        for arm,bad in (('index259',lines),('stage251',direct),('shared259',direct),
                        ('index259',direct[:2]+direct[-1:]),('index259',direct+direct[2:3]),
                        ('stock',['index260 direct=0',lines[-1]])):
            self.assertRaises(ValueError,bench.inspect,case,arm,0,False,bad,raw)

    def test_isolation(self):
        for schedule in bench.SCHEDULES.values():
            opts={arm:bench.lane.settings(arm,schedule,indices=True) for arm in bench.lane.INDEX_ARMS}
            for name in ('index259','shared259','share253','reuse259'):
                a,b=(opts[k] for k in bench.TRIALS[name])
                self.assertEqual(a.keys(),b.keys())
                flag='DS4_TEST_SHARE253' if name in ('share253','reuse259') else bench.index.FLAG
                self.assertEqual([k for k in a if a[k]!=b[k]],[flag])
                self.assertEqual((a[flag],b[flag]),('0','1'))
            for arm in bench.index.DIRECT:
                self.assertRaises(ValueError,bench.lane.settings,arm,schedule)

    def test_build_reversal(self):
        from maya_iq1_single import add_planes
        with tempfile.TemporaryDirectory() as name:
            root=Path(name).resolve()
            env=bench.lane.build_env(root)
            env['GIT_CEILING_DIRECTORIES']=str(root.parent)
            def run(args):
                return sp.run(args,cwd=root,env=env,check=True,capture_output=True)
            header='maya_pair248.hpp'
            (root/'src/ds4').mkdir(parents=True)
            add_planes(root,'stage251',run)
            (root/'src/ds4'/header).write_bytes((root/header).read_bytes())
            run(['git','apply','--no-index','--include=src/ds4/'+header,bench.lane.TOOLS/'maya-share253.patch'])
            ref=(root/'src/ds4'/header).read_bytes()
            files=[root/header,root/'maya/src/ds4'/header]
            files[1].parent.mkdir(parents=True)
            for path in files:
                path.write_bytes(ref)
            def fail():
                for path in files:
                    text=path.read_text()
                    self.assertEqual(text.count('indices259(x[i],ix+32*i)'),1)
                    self.assertIn('if constexpr (Direct)',text)
                    self.assertIn('std::getenv("'+bench.index.FLAG+'")',text)
                    self.assertIn('direct ? rows<true,true> : rows<true,false>',text)
                raise RuntimeError('failed build')
            self.assertRaisesRegex(RuntimeError,'failed build',bench.index.build,root,env,fail)
            for path in files:
                self.assertEqual(path.read_bytes(),ref)
            direct=(root/'index260'/header).read_text()
            self.assertRaises(ValueError,bench.index.reader,ref.decode(),direct.replace('indices259(x[i]','bad(x[i]'))

    def test_noise(self):
        def report(rows,zone=None):
            data = bench.report(self.case,'stage251',64,zone,1,'x','y',rows)
            return next(csv.DictReader(io.StringIO(data)))
        ok = [((100,0),(95,0),(100,0))]*9
        self.assertRaises(ValueError,report,ok[:-1])
        self.assertRaises(ValueError,report,ok,1)
        noisy = report(ok[:-1]+[((108,0),(95,0),(106,0))])
        self.assertEqual(noisy['time_verdict'],'inconclusive_noise')
        for k in ('median_throughput_gain_pct','median_package_saving_pct','after_uj','rapl_zone'):
            self.assertEqual(noisy[k],'')
        power = report([((100,98),(95,100),(100,99))]*8 + [((100,92),(95,100),(100,99))],2)
        self.assertEqual(power['time_verdict'],'faster')
        self.assertEqual(power['median_package_saving_pct'],'')
        self.assertEqual(power['energy_spread_pct'],'7.609')

    def test_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i,socket in enumerate((2,2,3)):
                topo = root/f'devices/system/cpu/cpu{i}/topology'
                topo.mkdir(parents=True)
                (topo/'physical_package_id').write_text(str(socket))
            zone = root/'class/powercap/intel-rapl:0'
            zone.mkdir(parents=True)
            (zone/'name').write_text('package-2\n')
            (zone/'energy_uj').write_text('3\n')
            (zone/'max_energy_range_uj').write_text('1000\n')
            self.assertEqual(bench.package(0,{0,1},root),1000)
            for cpus in ({2},{0,2},set()):
                self.assertRaises(ValueError,bench.package,0,cpus,root)
            (zone/'name').write_text('core\n')
            self.assertRaises(ValueError,bench.package,0,{0},root)

    def test_opt_in(self):
        args = SimpleNamespace(run_native=None,rapl_zone=None,jobs=4,workers=15)
        self.assertIsNone(bench.preflight(args))
        args.rapl_zone = 0
        self.assertRaises(ValueError,bench.preflight,args)
        args.run_native = 'stage251'
        with patch.object(bench.platform,'machine',return_value='arm64'):
            self.assertRaises(ValueError,bench.preflight,args)


if __name__=='__main__':
    unittest.main()
