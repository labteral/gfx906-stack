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

    def test_budget_and_dispatch(self):
        gate,down = ['ds4: planes233 selected '+s for s in ('gate_up','down')]
        rows = p.load(p.SLOTS,('fold','gb','policy','full','mixed'))
        for gb in (1,4):
            trial = f'planes233-{gb}gb'
            row, = [v for v in rows if (v['fold'],v['gb'],v['policy'])==('held',gb,'cpu')]
            full,mixed = startup.PLANES[trial]
            self.assertEqual((row['full'],row['mixed']),(full,mixed))
            size = p.payload(full,mixed)
            ready = f'ds4: planes233 ready full={full} mixed={mixed} skipped=0 bytes={size}'
            good = start()+[ready]+LAYERS+[gate,down]
            self.assertEqual(startup.inspect(good,trial),startup.inspect(BASE))
            self.assertRaises(startup.Invalid,startup.inspect,good)
            self.assertRaises(startup.Invalid,startup.inspect,good,f'planes233-{5-gb}gb')
            for bad in (BASE,BASE+[ready,gate,down],good[:-1],good[:-2]+[down],
                        start()+[gate,ready,down]+LAYERS,good+[gate],good+[ready],
                        start()+[ready,ready,gate,down]+LAYERS,
                        start()+['ds4: planes233 unavailable, using original rows']+LAYERS,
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
