#!/usr/bin/env python3
"""Synthetic startup and dispatch records, without model inputs or outputs."""
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import maya_startup155 as m


def start():
    lines = ["ds4: PCIe lane: pin by need: 93.4 of the copies' 93.4 GB pinned, the most-used layers first "
             "(6.5 s): those pulled in place, the rest through the staging", 'ds4: rank131 table ready']
    for i, fmt in enumerate(m.FORMATS):
        lines += ['ds4: cache123 enabled', 'ds4: fixed planner 105: ' + fmt,
                  f'ds4: lane check: {fmt}: an expert on the CPU lane vs streamed to CUDA0: {2000+i} of 20480 '
                  'outputs bit-identical, max |diff| 1e-06 (2.5e-07 of the largest output)']
    lines.append("ds4: PCIe lane: 40 layers on 1 GPU(s) stream some of a token's CPU-lane experts "
                 "(1 reading threads; timed, 404 ms)")
    return lines


LAYERS = [f'ds4: rank131 layer {i}' for i in range(40)]
BASE = start() + LAYERS
VOTES = [f'ds4: vote138 windows={n} resets=0 skipped=0' for n in (1, 256, 512)]
GATE = 'maya ds4 ne143 selected projection=gate_up type=19 capacity=3'
GROUPS = 'maya ds4 groups153 selected capacity=4 blocks=128 full=1920'


class TestStartup(unittest.TestCase):
    def test_automatic_snapshots(self):
        import maya_auto265 as choices
        self.assertEqual(len(list(choices.cases())),10)
        data=bytes(5961864)
        first=['19,9,129,660480,1008','16,9,129,660480,1008']
        for mode in (None,0,1,2,3):
            marker=[] if mode is None else [
                f'ds4: auto265 width={2304 if mode==3 else 4096} gate=4 down=3,1,1 mode={mode}']
            lines=first+[f'dispatch,1,0,{184320 if mode else 0}']
            self.assertEqual(choices.verify(lines,marker,data,mode),(first,data))
            for other,err,raw in ((lines[:-1],marker,data),(lines,marker+['unexpected'],data),
                                  (first+['dispatch,1,0,1'],marker,data),(lines,marker,data[:-1])):
                self.assertRaises(ValueError,choices.verify,other,err,raw,mode)

    def test_automatic_avx2_replay(self):
        import maya_auto265 as choices
        data=bytes(5961864)
        tag='cap268 avx2=1 f16c=1 bmi2=1 wide=0'
        marker='ds4: auto265 width=4096 gate=4 down=3,3,3 mode=1'
        lines=['19,9,129,660480,1008','16,9,129,660480,1008','dispatch,1,0,184320']
        self.assertEqual(choices.verify(lines,[tag,marker],data,1,capped=True),(lines[:2],data))
        for err in ([tag],[marker],[tag,tag,marker],[tag,marker.replace('4 down','5 down')],
                    [tag,marker.replace('3,3,3','3,1,3')],[tag,marker.replace('3,3,3','5,5,5')]):
            self.assertRaises(ValueError,choices.verify,lines,err,data,1,capped=True)

    def test_automatic_control(self):
        import maya_prepare as p
        self.assertEqual(p.AUTO265,m.AUTO265)
        def line(mode=0,gate=4,down='3,1,1'):
            width = 2304 if mode==3 else 4096
            return f'ds4: auto265 width={width} gate={gate} down={down} mode={mode}'
        with tempfile.TemporaryDirectory() as tmp:
            paths=[Path(tmp)/str(i) for i in range(3)]
            def trio(name,before,trial,after):
                for i,(path,v) in enumerate(zip(paths,(before,trial,after))):
                    path.write_text('\n'.join(BASE+[v]).replace('404 ms',f'{405+i} ms')+'\n')
                return m.audit(paths,name)
            for name,mode in m.AUTO265.items():
                active=line(mode)
                result=trio(name,line(),active,line())
                self.assertEqual([r.readers for r in result],[(4,3,1,1)]*3)
                self.assertIn('iq1=4 iq2_auto=3,1,1',result[1].summary())
                for bad in (line(),line(mode,gate=5),active+'\n'+active,line(mode,gate=9),
                            line(mode,down='7,0,0'),line(1 if mode!=1 else 2),''):
                    self.assertRaises(m.Invalid,trio,name,line(),bad,line())
                self.assertRaises(m.Invalid,trio,name,line(),active,line(down='3,1,0'))
                self.assertRaises(m.Invalid,trio,name,active,active,line())
                self.assertRaises(m.Invalid,m.inspect,[active]+BASE,name)
                self.assertRaises(m.Invalid,m.inspect,BASE+[active])
                if mode!=3:
                    self.assertRaises(m.Invalid,trio,name,line(),line(mode,down='2,1,1'),line())
            self.assertRaises(m.Invalid,trio,'width265',line(),line(3).replace('2304','4096'),line())
            result=trio('width265',line(),line(3,down='1,0,0'),line())
            self.assertEqual(result[1].readers,(4,1,0,0))

    def test_down_reader(self):
        for label, number in [('signs263',1), ('iq2v263',2)]:
            marker = f'ds4: signs263 mode={number}'
            valid = BASE + [marker]
            self.assertFalse(m.inspect(valid, label).timeout)
            self.assertRaises(m.Invalid, m.inspect, valid)
            for bad in (BASE, valid+[marker], [marker]+BASE, BASE+[marker+'0'],
                        BASE+[f'ds4: signs263 mode={3-number}'], valid+['ds4: group261 mode=1']):
                self.assertRaises(m.Invalid, m.inspect, bad, label)

    def test_grouping(self):
        for label, number in [('group261',1), ('parallel261',2)]:
            marker = f'ds4: group261 mode={number}'
            valid = BASE + [marker]
            self.assertFalse(m.inspect(valid, label).timeout)
            self.assertRaises(m.Invalid, m.inspect, valid)
            for bad in (BASE, valid+[marker], [marker]+BASE, BASE+[marker+'0'],
                        BASE+[f'ds4: group261 mode={3-number}']):
                self.assertRaises(m.Invalid, m.inspect, bad, label)

    def test_control(self):
        r = m.inspect(BASE)
        self.assertEqual(r.pinned, 93.4)
        self.assertEqual(r.lanes, ((2000, 1e-6, 2.5e-7), (2001, 1e-6, 2.5e-7)))
        self.assertFalse(r.timeout)
        self.assertTrue(m.inspect(BASE + [m.TIMEOUT]).timeout)
        for i in range(len(BASE)):
            self.assertRaises(m.Invalid, m.inspect, BASE[:i] + BASE[i + 1:])
            self.assertRaises(m.Invalid, m.inspect, BASE[:i + 1] + BASE[i:])

    def test_damage(self):
        for old, new in (('93.4 of', '91.4 of'), ('ready', 'rejected'), ('40 layers', '39 layers'),
                         ('1 GPU', '2 GPU'), ('1 reading', '2 reading'), ('timed', "the times file's"),
                         ('404 ms)', '404 ms) - DS4_STREAM_FORCE'), ('IQ2_XXS', 'IQ1_S'),
                         ('CUDA0', 'CUDA1'), ('1e-06', 'nan'), ('1e-06', '1e9999'),
                         ('2.5e-07', 'inf'), ('2000 of', '20481 of'), ('20480 outputs', '15360 outputs'),
                         ('output)', 'output) - a copy FAILED'), ('layer 39', 'layer 40')):
            with self.subTest(damage=new):
                lines = [x.replace(old, new) for x in BASE]
                self.assertNotEqual(lines, BASE)
                self.assertRaises(m.Invalid, m.inspect, lines)
        for line in ('ds4: PCIe lane: reading a streamed expert failed - that token went without it',
                     'ds4: rank131 table rejected', "ds4: PCIe lane: DS4_STREAM_ZC_ALL=1: ordinary routes",
                     'ds4: WARNING: pinning the CPU lane\'s experts in RAM failed'):
            self.assertRaises(m.Invalid, m.inspect, BASE + [line])

    def test_marker(self):
        self.assertEqual(m.inspect(start() + VOTES, 'vote138').vote, 512)
        self.assertEqual(m.inspect(BASE + [GROUPS], 'groups153').capacities, (4,))
        self.assertEqual(m.inspect(BASE + [GATE, GATE[:-1] + '2'], 'gate143').capacities, (2, 3))
        for bad in (VOTES[1:], [VOTES[0], VOTES[2]], VOTES + LAYERS, VOTES + [VOTES[-1]],
                    [VOTES[0].replace('resets=0', 'resets=1')], [VOTES[0].replace('skipped=0', 'skipped=1')]):
            self.assertRaises(m.Invalid, m.inspect, start() + bad, 'vote138')
        for bad in (GATE.replace('gate_up', 'down'), GATE[:-1] + '4', GROUPS):
            self.assertRaises(m.Invalid, m.inspect, BASE + [bad], 'gate143')
        for bad in (GROUPS.replace('128', '1920'), GROUPS.replace('1920', '961'), GATE):
            self.assertRaises(m.Invalid, m.inspect, BASE + [bad], 'groups153')
        for tag, lines in zip(m.TRIALS, (VOTES, [GATE], [GROUPS])):
            self.assertRaises(m.Invalid, m.inspect, BASE, tag)
            self.assertRaises(m.Invalid, m.inspect, BASE + lines)

    def test_shared_activation(self):
        def lines(name,mode=3):
            return start()+[f'ds4: {name} ready']+LAYERS+[
                f'ds4: {name} selected n={n} fma={mode}' for n in (5120,2304)]
        local, shared = lines('stage251'), lines('share253')
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/s for s in ('before','trial','after')]
            def trio(a,b,c):
                for i,(path,v) in enumerate(zip(paths,(a,b,c))):
                    path.write_text('\n'.join(v).replace('404 ms',f'{405+i} ms')+'\n')
                return m.audit(paths,'share253')
            self.assertEqual([r.pair_fma for r in trio(local,shared,local)], [3,3,3])
            for bad in (local,shared[:-1],shared+['ds4: share253 unavailable'],lines('share253',1),
                        shared+[local[-1]],BASE):
                self.assertRaises(m.Invalid,trio,local,bad,local)
            for bad in (BASE,shared,local[:-1],lines('stage251',1)):
                self.assertRaises(m.Invalid,trio,bad,shared,local)
                self.assertRaises(m.Invalid,trio,local,shared,bad)

    def test_paired_scales(self):
        ready = 'ds4: pair248 ready'
        gu, down = (f'ds4: pair248 selected n={n} fma=3' for n in (5120,2304))
        setup = start()+[ready]
        valid = setup+LAYERS+[gu,down]
        for mode in (1,3):
            lines=[s.replace('fma=3',f'fma={mode}') for s in valid]
            self.assertEqual(m.inspect(lines,'pair248').pair_fma,mode)
            self.assertRaises(m.Invalid,m.inspect,lines)
            new=[s.replace('pair248','stage251') for s in lines]
            self.assertEqual(m.inspect(new,'stage251').pair_fma,mode)
            shorter=[s.replace('stage251','index259') for s in new]
            self.assertEqual(m.inspect(shorter,'index259').pair_fma,mode)
            self.assertRaises(m.Invalid,m.inspect,new,'index259')
            self.assertRaises(m.Invalid,m.inspect,shorter,'stage251')
            self.assertRaises(m.Invalid,m.inspect,lines,'stage251')
            self.assertRaises(m.Invalid,m.inspect,new,'pair248')
            self.assertRaises(m.Invalid,m.inspect,new)
            self.assertRaises(m.Invalid,m.inspect,new[:-1]+lines[-1:],'stage251')
        for bad in ([ready]+BASE+[gu,down], BASE+[ready,gu,down], BASE+[gu,down], setup+[ready]+LAYERS+[gu,down],
                    setup+LAYERS+[gu], setup+LAYERS+[down], setup+LAYERS+[gu,gu], valid+[down],
                    valid[:-1]+[down.replace('2304','2048')], valid[:-1]+[down.replace('=3','=1')],
                    valid[:-1]+[down.replace('=3','=2')], start()+[gu,ready]+LAYERS+[down]):
            self.assertRaises(m.Invalid,m.inspect,bad,'pair248')
        with tempfile.TemporaryDirectory() as tmp:
            paths=[Path(tmp)/s for s in ('before','trial','after')]
            for i,(path,lines) in enumerate(zip(paths,(BASE,valid,BASE))):
                path.write_text('\n'.join(lines).replace('404 ms', f'{405+i} ms')+'\n')
            self.assertEqual([r.pair_fma for r in m.audit(paths,'pair248')],[0,3,0])
            paths[0].write_text('\n'.join(valid))
            self.assertRaises(m.Invalid,m.audit,paths,'pair248')

    def test_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / s for s in ('before', 'middle', 'after')]
            for i, path in enumerate(paths):
                path.write_text('\n'.join(BASE).replace('404 ms', f'{405+i} ms') + '\n')
            self.assertEqual(len(m.audit(paths)), 3)
            self.assertRaises(m.Invalid, m.audit, paths, 'groups153')
            body = paths[1].read_text()
            paths[1].write_text(body + GROUPS + '\n')
            self.assertEqual(m.audit(paths, 'groups153')[1].capacities, (4,))
            paths[1].write_text('\n'.join(start() + VOTES))
            self.assertEqual(m.audit(paths, 'vote138')[1].vote, 512)
            for bad in (paths[0].read_text(), body.replace('93.4', '96.6'), body + m.TIMEOUT,
                        body.replace('2000 of', '2001 of'), body.replace('1e-06', '2e-06')):
                paths[1].write_text(bad)
                self.assertRaises(m.Invalid, m.audit, paths)

    def test_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sentinel'
            for result, text in ((1, None), (1, 'ds4: lane check: sentinel'),
                                 (0, '\n'.join(BASE + ['unrelated sentinel']))):
                if text is not None:
                    path.write_text(text)
                p = sp.run([sys.executable, '-B', m.__file__, '--log', path], capture_output=True)
                self.assertEqual(p.returncode, result)
                self.assertNotIn(b'sentinel', p.stdout + p.stderr)
                self.assertNotIn(str(tmp).encode(), p.stdout + p.stderr)


if __name__ == '__main__':
    unittest.main()
