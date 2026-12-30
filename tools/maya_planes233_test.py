#!/usr/bin/env python3
"""Exercise the private mask and the three-process dispatch check with synthetic data."""
from pathlib import Path
import stat
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import maya_planes233 as p
import maya_startup155 as startup
from maya_startup155_test import BASE, LAYERS, start


class Planes(unittest.TestCase):
    def test_mask(self):
        blob,counts = p.encoded([(39,383),(0,0),(2,37)])
        self.assertEqual(counts,(2,1))
        self.assertEqual((len(blob),blob[:8]),(15368,b'XS233v1\n'))
        self.assertEqual([i for i,v in enumerate(blob[8:]) if v], [0,805,15359])
        self.assertEqual(sum(blob[8:]),3)
        for selection in ([],[(1,0)]*2,[(1,-1)],[(1,384)],[(40,1)],[(-1,1)],
                          [(l,e) for l in (0,1) for e in range(384)]):
            self.assertRaises(ValueError,p.encoded,selection)

    def test_private_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)/'mask'
            data,_ = p.encoded([(0,3)])
            p.save(dst,data)
            self.assertEqual(stat.S_IMODE(dst.stat().st_mode),0o600)
            self.assertRaises(FileExistsError,p.save,dst,b'overwrite')
            self.assertEqual(dst.read_bytes(),data)
            indirect = Path(tmp)/'alias'
            indirect.symlink_to(Path(tmp)/'absent')
            self.assertRaises(FileExistsError,p.save,indirect,data)
            self.assertFalse(indirect.exists())

    def test_isolation(self):
        from maya_prepare import COPY_TRIALS
        self.assertEqual(set(p.LAYOUTS)|set(p.COPY_BASES),set(COPY_TRIALS))
        for alias,layout in p.COPY_BASES.items():
            self.assertEqual(p.encoded([(0,3),(39,383)],alias),p.encoded([(0,3),(39,383)],layout))
        self.assertEqual(set(p.LAYOUTS),set(startup.COPY_NAMES))
        blobs=[p.encoded([(39,383),(0,0),(2,37)],kind)[0] for kind in p.LAYOUTS]
        self.assertEqual(len({b[8:] for b in blobs}),1)
        self.assertEqual({b[:8] for b in blobs},{b'XS233v1\n',b'XS238v1\n',b'XS239v1\n',b'XS247v1\n',b'XS282v1\n'})
        # A compact 4 GB selection cannot be applied to the larger records.
        full=[(l,e) for l in range(40) if p.size(l)==p.IQ1 for e in range(384)][:372]
        mixed=[(l,e) for l in range(40) if p.size(l)!=p.IQ1 for e in range(384)][:190]
        self.assertEqual(p.encoded(full+mixed,'trit282')[1],(372,190))
        for kind in ('planes233','tile238','line247','pack239'):
            self.assertRaises(ValueError,p.encoded,full+mixed,kind)
        full,mixed=full[:348],mixed[:178]
        self.assertEqual(p.encoded(full+mixed,'pack239')[1],(348,178))
        self.assertEqual(p.encoded(full[:334]+mixed[:177],'line247')[1],(334,177))
        for kind in ('planes233','tile238','line247'):
            self.assertRaises(ValueError,p.encoded,full+mixed,kind)

    def test_build_comparison(self):
        for kind,layout in p.BUILD_LAYOUTS.items():
            self.assertEqual(p.encoded([(0,3)],kind),p.encoded([(0,3)],layout))
            for gb in (1,4):
                trial = f'{kind}-{gb}gb'
                self.assertEqual(startup.BUILD_TRIALS[trial],f'{layout}-{gb}gb')
                full,mixed = startup.PLANES[startup.BUILD_TRIALS[trial]]
                size = p.payload(full,mixed,p.LAYOUTS[layout][1])
                ready = f'ds4: {layout} ready full={full} mixed={mixed} skipped=0 bytes={size}'
                tail = [ready]+LAYERS+[f'ds4: {layout} selected {s}' for s in ('gate_up','down')]
                def marker(n,us=42):
                    return f'ds4: build242 table={n} us={us}'
                good = start()+[marker(1)]+tail
                self.assertIn('copy_build_us=42',startup.inspect(good,trial).summary())
                for bad in [[],[marker(0)],[marker(10)],[marker(1,0)],[marker(1),marker(1)]]:
                    self.assertRaises(startup.Invalid,startup.inspect,start()+bad+tail,trial)
                self.assertRaises(startup.Invalid,startup.inspect,good,startup.BUILD_TRIALS[trial])
                with tempfile.TemporaryDirectory() as tmp:
                    paths = [Path(tmp)/str(i) for i in range(3)]
                    for i,path in enumerate(paths):
                        path.write_text('\n'.join(start()+[marker(int(i==1),42+i)]+tail))
                    self.assertEqual([x.build_us for x in startup.audit(paths,trial)],[42,43,44])
                    self.assertRaises(startup.Invalid,startup.audit,paths[1:]+paths[:1],trial)

    def test_cap304_profile(self):
        import maya_prepare as prep
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ('maya','llama.cpp'):
                (root/sub).mkdir()
            spec = prep.plan(root,'cap304')
            (root/'plan.json').write_text(prep.encoded(spec))
            paths = [root/str(i) for i in range(3)]
            build = f'ds4: build {prep.build_id(spec,"shared")} (Maya 1.2.35)'
            params = 'ds4: cap304 mbps=40000 rate=150'
            hit = 'ds4: cap304 selected original rows'
            for gb in (1,4):
                trial = f'cap304-{gb}gb'
                full,mixed = startup.PLANES[f'tile238-{gb}gb']
                size = p.payload(full,mixed,70)
                ready = f'ds4: tile238 ready full={full} mixed={mixed} skipped=0 bytes={size}'
                tail = [ready]+LAYERS+[f'ds4: tile238 selected {s}' for s in ('gate_up','down')]
                for i,path in enumerate(paths):
                    lines = [build]+start()+([params] if i==1 else [])+tail+([hit] if i==1 else [])
                    path.write_text('\n'.join(lines+[str(i)]))
                def check(cap=(40000,150)):
                    return startup.audit(paths,trial,plan=root,cap=cap)
                self.assertEqual(len(check()),3)
                for cap in (None,(36000,150),(40000,200)):
                    self.assertRaises(startup.Invalid,check,cap)
                self.assertRaises(startup.Invalid,startup.audit,[paths[1],paths[0],paths[2]],trial,
                                  plan=root,cap=(40000,150))
                valid = paths[1].read_text()
                for marker in (hit,params,build):
                    for replacement in ('',marker+'\n'+marker):
                        paths[1].write_text(valid.replace(marker,replacement))
                        self.assertRaises(startup.Invalid,check)

    def test_two_reader_builds(self):
        import maya_prepare as prep
        for kind in prep.READER_CONTROLS:
            layout = prep.COPY_BASES[kind]
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for sub in ('maya','llama.cpp'):
                    (root/sub).mkdir()
                    (root/sub/'VERSION').write_text('1.2.35\n')
                spec = prep.plan(root,kind)
                (root/'plan.json').write_text(prep.encoded(spec))
                paths = [root/str(i) for i in range(3)]
                def marker(arm):
                    return f'ds4: build {prep.build_id(spec,arm)} (Maya 1.2.35)'
                for gb in (1,4):
                    trial = f'{kind}-{gb}gb'
                    self.assertEqual(startup.READ_TRIALS[trial],f'{layout}-{gb}gb')
                    full,mixed = startup.PLANES[startup.READ_TRIALS[trial]]
                    size = p.payload(full,mixed,p.LAYOUTS[layout][1])
                    ready = f'ds4: {layout} ready full={full} mixed={mixed} skipped=0 bytes={size}'
                    body = start()+[ready]+LAYERS+[f'ds4: {layout} selected {s}' for s in ('gate_up','down')]
                    logs = [[marker(arm)] + body + [f'process {i}'] for i,arm in
                            enumerate(('control','trial','control'))]
                    for path,log in zip(paths,logs,strict=True):
                        path.write_text('\n'.join(log))
                    self.assertEqual(len(startup.audit(paths,trial,plan=root)),3)
                    self.assertRaises(startup.Invalid,startup.audit,paths,trial)
                    swapped = [paths[1],paths[0],paths[2]]
                    self.assertRaises(startup.Invalid,startup.audit,swapped,trial,plan=root)
                    for bad in [body, logs[1][:-2], [marker('control')]+body,
                                [marker('trial'),marker('trial')]+body, body+[marker('trial')],
                                [marker('trial').replace('1.2.35','1.2.34')]+body]:
                        paths[1].write_text('\n'.join(bad))
                        self.assertRaises(startup.Invalid,startup.audit,paths,trial,plan=root)
                paths[1].write_text('\n'.join(logs[1]))
                (root/'maya'/'VERSION').write_text('changed')
                self.assertRaises(startup.Invalid,startup.audit,paths,trial,plan=root)

    def test_budget_and_dispatch(self):
        for kind in p.LAYOUTS:
            with self.subTest(kind=kind):
                self.check_dispatch(kind)

    def check_dispatch(self,kind):
        _,block_bytes,slots=p.LAYOUTS[kind]
        gate,down = [f'ds4: {kind} selected '+s for s in ('gate_up','down')]
        rows = p.load(slots,('fold','gb','policy','full','mixed'))
        for gb in (1,4):
            trial = f'{kind}-{gb}gb'
            row, = [v for v in rows if (v['fold'],v['gb'],v['policy'])==('held',gb,'cpu')]
            full,mixed = startup.PLANES[trial]
            self.assertEqual((row['full'],row['mixed']),(full,mixed))
            size = p.payload(full,mixed,block_bytes)
            ready = f'ds4: {kind} ready full={full} mixed={mixed} skipped=0 bytes={size}'
            good = start()+[ready]+LAYERS+[gate,down]
            self.assertEqual(startup.inspect(good,trial),startup.inspect(BASE))
            self.assertRaises(startup.Invalid,startup.inspect,good)
            for other in startup.PLANES:
                if other!=trial:
                    self.assertRaises(startup.Invalid,startup.inspect,good,other)
            for other in p.LAYOUTS.keys()-{kind}:
                self.assertRaises(startup.Invalid,startup.inspect,good[:-1]+[down.replace(kind,other)],trial)
            for bad in (BASE,BASE+[ready,gate,down],good[:-1],good[:-2]+[down],
                        start()+[gate,ready,down]+LAYERS,good+[gate],good+[ready],
                        start()+[ready,ready,gate,down]+LAYERS,
                        start()+[f'ds4: {kind} unavailable, using original rows']+LAYERS,
                        start()+[ready.replace('skipped=0','skipped=1'),gate,down]+LAYERS,
                        start()+[ready[:-1]+'1',gate,down]+LAYERS):
                self.assertRaises(startup.Invalid,startup.inspect,bad,trial)
            with tempfile.TemporaryDirectory() as tmp:
                paths = [Path(tmp)/str(i) for i in range(3)]
                for path,lines in zip(paths,[BASE,good,BASE+['fresh process']],strict=True):
                    path.write_text('\n'.join(lines)+'\n')
                self.assertEqual(len(startup.audit(paths,trial)),3)
                paths[2].write_text('\n'.join(good+['fresh process']))
                self.assertRaises(startup.Invalid,startup.audit,paths,trial)


if __name__=='__main__':
    unittest.main()
