#!/usr/bin/env python3
"""Exercise offline link manifests and ELF framing without a compiler or GPU."""
import csv
from pathlib import Path
import struct
import sys
import unittest

sys.dont_write_bytecode = True
import maya_linux as linux
import maya_perm255 as perm
import maya_fold258 as fold
import maya_step273 as step
import maya_addr276 as addr
import maya_perm292 as grid
import maya_down293 as down
import maya_grid296 as occupancy


def bundle():
    host = b'host-x86_64-unknown-linux-gnu-'
    target = b'hipv4-amdgcn-amd-amdhsa--gfx906:sramecc+:xnack-'
    obj = b'\x7fELF\x02\x01' + bytes(10) + struct.pack('<HH', 3, 224) + bytes(72)
    raw = b'__CLANG_OFFLOAD_BUNDLE__' + struct.pack('<Q', 2)
    raw += struct.pack('<QQQ', 4096, 0, len(host)) + host
    raw += struct.pack('<QQQ', 4096, len(obj), len(target)) + target
    return raw.ljust(4096, b'\0') + obj, obj


class Linux(unittest.TestCase):
    def test_manifest(self):
        names = [r['file'] for r in linux.inputs() + linux.manifest()]
        self.assertEqual(len(set(names)), 15)
        self.assertEqual(len(linux.units()), 96)
        self.assertEqual([r['source'] for r in linux.units() if r['source'].endswith('/ds4_iq.cu')],
                         ['maya/src/ds4/ds4_iq.cu'])
        self.assertFalse(any('HIPBLASLT_AVAILABLE' in r['options'] for r in linux.units()))

    def test_count_and_padding(self):
        raw, obj = bundle()
        self.assertEqual(list(linux.bundles(raw.ljust(8192, b'\0') + raw)), [obj, obj])
        for bad in (raw[:24], raw[:-1], raw + b'X', raw[:200] + b'X' + raw[201:],
                    raw.replace(b'xnack-', b'xnack+'), raw.replace(b'gfx906', b'gfx908'),
                    raw.replace(b'x86_64', b'aarch6'), raw.replace(b'ELF', b'BAD'),
                    raw.replace(struct.pack('<HH', 3, 224), struct.pack('<HH', 3, 62)),
                    raw[:32] + struct.pack('<Q', 4088) + raw[40:]):
            with self.assertRaises(ValueError):
                list(linux.bundles(bad))

    def test_comparison_scope(self):
        head = b'prefix' + struct.pack('<III4s', 4, 20, 3, b'GNU\0')
        def check(prefix=head, ident=b'x', body=b'group', other=b'host', after=b'other'):
            return linux.outside_iq(prefix + ident * 20 + other + body + after, (6, 36), body)
        self.assertEqual(check(), check(ident=b'y', body=b'block'))
        self.assertNotEqual(check(), check(other=b'h0st'))
        self.assertNotEqual(check(), check(after=b'OtheR'))
        self.assertNotEqual(check(), check(body=b'blocks'))
        self.assertRaises(ValueError, check, prefix=head[:-1] + b'Z')
        self.assertRaises(ValueError, check, after=b'group')

    def test_perm255(self):
        folder = Path(__file__).resolve().parents[1] / 'docs/data'
        with (folder / 'maya-linux.csv').open() as f:
            baseline = next(csv.DictReader(f))
        with (folder / 'maya-perm255-linux.csv').open() as f:
            ref, run = csv.DictReader(f)
        self.assertEqual(ref, baseline)
        self.assertEqual(run['arm'], 'perm255')
        for field in ('binary_bytes', 'hip_bytes', 'device_images', 'descriptors', 'iq_index'):
            self.assertEqual(ref[field], run[field])
        for field in ('binary_sha256', 'outside_iq_sha256'):
            self.assertRegex(run[field], r'^[0-9a-f]{64}$')
            self.assertNotEqual(run[field], ref[field])
        with perm.CSV.open() as f:
            rows = list(csv.DictReader(f))
        for key in ('spills', 'vgpr', 'waits', 'permutes', 'dots', 'instructions', 'lds_reads'):
            bad = [*rows[:-1], {**rows[-1], key: '9999'}]
            self.assertRaises(ValueError, perm.validate, bad)

    def test_gate_paths(self):
        rows, paths = step.load()
        self.assertEqual(step.TARGETS.keys(), {k for k, v in fold.targets('gate258').items()
                                              if v[1] == 'IQ1_S' and v[2] in (4, 5, 6)})
        for field in ('capacity', 'spills', 'vgpr', 'permutes', 'barriers', 'waits', 'vector_loads',
                      'loop_waits', 'dots', 'normalized_sha256'):
            value = 'bad' if field == 'normalized_sha256' else 9999
            self.assertRaises(ValueError, step.check, rows[:-1]+[dict(rows[-1], **{field: value})], paths)
        for field in paths[-1]:
            self.assertRaises(ValueError, step.check, rows, paths[:-1]+[dict(paths[-1], **{field: 9999})])
        self.assertRaises(ValueError, step.check, rows, paths[:-1])
        mix = step.weighted()
        self.assertEqual([(r['groups'], r['picks']) for r in mix], [(365896,365896), (605668,936983)]*4)
        for ref, trial in ((0,2), (4,6)):
            for scope in (0,1):
                for field in ('instructions', 'waits', 'branches'):
                    self.assertLess(float(mix[trial+scope][field+'_max']), float(mix[ref+scope][field+'_min']))

    def test_gate_addresses(self):
        rows, paths = addr.load()
        for field in ('capacity', 'spills', 'lds_bytes', 'barriers', 'waits', 'loop_waits', 'vgpr', 'vector_loads'):
            self.assertRaises(ValueError, addr.check, rows[:-1]+[dict(rows[-1], **{field: 9999})], paths)
        self.assertRaises(ValueError, addr.check, [dict(rows[0], code_bytes=1)]+rows[1:], paths)
        self.assertRaises(ValueError, addr.check, rows, paths[:-1])
        self.assertRaises(ValueError, addr.check, rows, paths[:-1]+[dict(paths[-1], signatures=2)])
        data = {(r['arm'],r['scope']): r for r in addr.windows()}
        self.assertEqual(len(data), 12)
        for arm, ctrl in addr.CONTROLS.items():
            self.assertIn(arm, linux.ISOLATED)
            with (perm.DATA / f'maya-{ctrl}-linux.csv').open() as f:
                _, baseline = csv.DictReader(f)
            with (perm.DATA / f'maya-{arm}-linux.csv').open() as f:
                before, after = csv.DictReader(f)
            self.assertEqual(before, baseline)
            self.assertEqual(after['arm'], arm)
            self.assertNotEqual(before['binary_sha256'], after['binary_sha256'])
            for key in ('binary_bytes', 'hip_bytes', 'device_images', 'descriptors', 'iq_index'):
                self.assertEqual(before[key], after[key])
            for scope, groups in [('one', 365896), ('full', 6506), ('all', 605668)]:
                a, b = data[ctrl,scope], data[arm,scope]
                self.assertEqual((a['groups'], b['groups']), (groups, groups))
                self.assertAlmostEqual(float(b['setup']) - float(a['setup']), 8)
                self.assertLess(float(b['instructions']), float(a['instructions']))
        # Five passes on four waves save eight instructions each, minus eight for setup.
        self.assertAlmostEqual(float(data['perm273','one']['instructions']) -
                               float(data['perm276','one']['instructions']), 152)

    def test_gate_tables(self):
        rows, paths = grid.load()
        for field in ('capacity', 'spills', 'lds_bytes', 'private_bytes', 'waits', 'loop_waits', 'vgpr', 'sgpr',
                      'vector_loads', 'loop_instructions', 'instructions', 'code_bytes', 'lds_reads', 'barriers'):
            self.assertRaises(ValueError, grid.check, rows[:-1] + [dict(rows[-1], **{field: 9999})], paths)
        for i in (0, 15, 30, 44, 45, 59):
            bad = paths.copy()
            bad[i] = dict(paths[i], instructions_min=25, instructions_max=25)
            self.assertRaises(ValueError, grid.check, rows, bad)
        data = {(r['arm'], r['grid_blocks']): r for r in grid.scenarios()}
        self.assertEqual(len(data), 12)
        for blocks in (60, 120, 180):
            a, b, c, d = [data[arm, blocks] for arm in grid.ARMS]
            self.assertEqual((a['items'], a['visits']), (174432384, 65680))
            self.assertEqual(b['loop_per_item'], a['loop_per_item'])
            self.assertAlmostEqual(float(b['loop_per_item']) - float(c['loop_per_item']), 24*4*5)
            self.assertEqual([x['fill_per_wave'] for x in (a, b, c, d)], [94, 8, 34, 48])
            self.assertAlmostEqual(float(b['loop_per_item']) - float(d['loop_per_item']), 10*4*5)
            self.assertEqual(d['wait_sites'], b['wait_sites'])
            self.assertTrue(.94 < float(d['instructions']) / float(b['instructions']) < .95)
            self.assertLess(float(b['saving_pct']), 1)
            self.assertTrue(12 < float(c['saving_pct']) < 14)
        for name in (grid.PACKED, grid.WIDE, grid.GATE):
            control = grid.PACKED if name == grid.GATE else grid.BASE
            with (perm.DATA / f'maya-{control}-linux.csv').open() as f:
                _, reference = csv.DictReader(f)
            self.assertIn(name, linux.ISOLATED)
            self.assertEqual(linux.IQ_CONTROLS[name], control)
            with (perm.DATA / f'maya-{name}-linux.csv').open() as f:
                before, after = csv.DictReader(f)
            self.assertEqual(before, reference)
            self.assertEqual(after['arm'], name)
            self.assertRegex(after['binary_sha256'], r'^[0-9a-f]{64}$')
            self.assertNotEqual(before['binary_sha256'], after['binary_sha256'])
            for key in ('binary_bytes', 'hip_bytes', 'device_images', 'descriptors', 'iq_index'):
                self.assertEqual(before[key], after[key])
            # outside_iq includes the unpadded IQ size and the bundle header.
            # gate295 consumes 768 bytes of padding. The linked comparison
            # validates both lengths and every byte outside those regions.
            expected = ('7b1d92d46f995cea44a9c1724bea687341565728e637f217a7e70c03c6c31b33'
                        if name == grid.GATE else before['outside_iq_sha256'])
            self.assertEqual(after['outside_iq_sha256'], expected)

    def test_down_tables(self):
        rows, paths = down.load()
        for field in ('capacity', 'spills', 'lds_bytes', 'private_bytes', 'loop_waits', 'vgpr', 'sgpr',
                      'vector_loads', 'loop_instructions', 'lds_reads', 'barriers', 'dots', 'fmac'):
            self.assertRaises(ValueError, down.check, rows[:-1] + [dict(rows[-1], **{field: 9999})], paths)
        for i in (0, 15, 30, 44, 45, 59):
            bad = paths.copy()
            bad[i] = dict(paths[i], waits_min=1, waits_max=1)
            self.assertRaises(ValueError, down.check, rows, bad)
        bad = paths.copy()
        bad[45] = dict(paths[45], instructions_min=90, instructions_max=90)
        self.assertRaises(ValueError, down.check, rows, bad)
        data = {(r['arm'], r['grid_blocks']): r for r in down.scenarios()}
        self.assertEqual(len(data), 12)
        for blocks in (60, 120, 160):
            a, b, c, d = [data[arm, blocks] for arm in down.ARMS]
            self.assertEqual((a['items'], a['visits']), (68933600, 45976))
            self.assertEqual([x['fill_per_wave'] for x in (a, b, c, d)], [94, 8, 34, 48])
            self.assertEqual(d['wait_sites'], b['wait_sites'])
            self.assertTrue(.95 < float(d['instructions']) / float(b['instructions']) < .96)
            self.assertEqual(b['wait_sites'], c['wait_sites'])
            self.assertLess(float(c['wait_sites']), float(a['wait_sites']))
            self.assertTrue(20 < float(b['saving_pct']) < 21)
            self.assertTrue(28 < float(c['saving_pct']) < 30)
        for name in (down.PACKED, down.WIDE, down.CODE):
            control = down.PACKED if name == down.CODE else down.BASE
            with (perm.DATA / f'maya-{control}-linux.csv').open() as f:
                _, reference = csv.DictReader(f)
            self.assertIn(name, linux.ISOLATED)
            self.assertEqual(linux.IQ_CONTROLS[name], control)
            with (perm.DATA / f'maya-{name}-linux.csv').open() as f:
                before, after = csv.DictReader(f)
            self.assertEqual(before, reference)
            self.assertEqual(after['arm'], name)
            self.assertRegex(after['binary_sha256'], r'^[0-9a-f]{64}$')
            self.assertNotEqual(before['binary_sha256'], after['binary_sha256'])
            for key in ('binary_bytes', 'hip_bytes'):
                self.assertEqual(int(before[key]) - int(after[key]), -4096 if name == down.CODE else 4096)
            for key in ('device_images', 'descriptors', 'iq_index'):
                self.assertEqual(before[key], after[key])

    def test_persistent_grid_caps(self):
        for trial, control in ((occupancy.TRIAL, down.CODE), (occupancy.CAP, grid.GATE)):
            self.assertIn(trial, linux.ISOLATED)
            self.assertEqual(linux.IQ_CONTROLS[trial], control)
            with (perm.DATA / f'maya-{control}-linux.csv').open() as f:
                _, reference = csv.DictReader(f)
            with (perm.DATA / f'maya-{trial}-linux.csv').open() as f:
                before, after = csv.DictReader(f)
            self.assertEqual(before, reference)
            self.assertRegex(after['binary_sha256'], r'^[0-9a-f]{64}$')
            self.assertNotEqual(before['binary_sha256'], after['binary_sha256'])
            self.assertEqual(after, dict(before, arm=trial, binary_sha256=after['binary_sha256']))
        rows = list(occupancy.scenarios())
        self.assertEqual(len(rows), 26)
        for r in rows:
            arm, n = r['arm'], r['capacity']
            expected = 3 if arm in grid.ARMS or arm == down.WIDE else 4
            if arm in (occupancy.TRIAL, down.BASE) and n == 4:
                expected = 5
            self.assertEqual(r['grid_blocks'], 60*expected)
            self.assertEqual(r['table_fills'], r['visits']*60*expected)
        def four(arm):
            return next(r for r in rows if r['arm'] == arm and r['capacity'] == 4)
        a, b = four(down.CODE), four(occupancy.TRIAL)
        self.assertEqual((b['visits'], b['groups'], b['items']), (36260, 296321, 47411360))
        self.assertEqual(b['table_fills'] - a['table_fills'], 2175600)
        self.assertAlmostEqual(float(b['loop_per_item']) - float(a['loop_per_item']), 108)
        a, b = four(grid.GATE), four(occupancy.CAP)
        self.assertEqual((b['visits'], b['groups'], b['items']), (51800, 416743, 120021984))
        self.assertEqual(b['table_fills'] - a['table_fills'], 3108000)
        self.assertAlmostEqual(float(b['loop_per_item']) - float(a['loop_per_item']), 80)
        self.assertEqual(occupancy.limits(65, 82, 8272)['blocks_per_cu'], 3)
        self.assertEqual(occupancy.limits(49, 63, 8272)['blocks_per_cu'], 4)
        self.assertEqual(occupancy.limits(48, 63, 16464)['blocks_per_cu'], 3)
        with self.assertRaises(ValueError):
            occupancy.limits(48, 63, 8272, reserved=52)
        census = [dict(width=2, visits=1, groups=2)]
        stream = bytes([2, 1, 2] + [0]*10)
        occupancy.check_visits(stream, census)
        for bad in (stream[:-1], bytes([2, 1, 3] + [0]*10), bytes([2, 1, 0] + [0]*10), b''):
            with self.assertRaises(ValueError):
                occupancy.check_visits(bad, census)

    def test_split_table_reference(self):
        # Two independent global loads into the low and high table halves.
        data = bytearray(32)
        asm = ''
        for i, delta in [(4, 0x1ffc), (16, 0x2ff0)]:
            struct.pack_into('<I', data, i+4, delta)
            asm += f's_getpc_b64 s[0:1] // {i-4:X}: BE801C00\ns_add_u32 s0, s0, 0x{delta:x} // {i:X}:\n'
        digest = perm.normalized(data, 0, asm, 0x2000, offsets=(0, 4096))
        self.assertRegex(digest, r'^[0-9a-f]{64}$')
        for offsets in ((0,), (0, 4092), (4096, 0)):
            with self.assertRaises(ValueError):
                perm.normalized(data, 0, asm, 0x2000, offsets=offsets)
        data[20] ^= 1
        with self.assertRaises(ValueError):
            perm.normalized(data, 0, asm, 0x2000, offsets=(0, 4096))

    def test_gate_controls(self):
        with (perm.DATA / 'maya-perm255-linux.csv').open() as f:
            baseline = {r['arm']: r for r in csv.DictReader(f)}
        for name, ctrl in step.CONTROLS.items():
            self.assertIn(name, linux.ISOLATED)
            with (perm.DATA / f'maya-{name}-linux.csv').open() as f:
                before, after = csv.DictReader(f)
            self.assertEqual(before, baseline[ctrl])
            self.assertEqual(after['arm'], name)
            for field in ('binary_bytes', 'hip_bytes', 'device_images', 'descriptors', 'iq_index'):
                self.assertEqual(before[field], after[field])
            for field in ('binary_sha256', 'outside_iq_sha256'):
                self.assertRegex(after[field], r'^[0-9a-f]{64}$')
                self.assertNotEqual(before[field], after[field])

    def test_fold258(self):
        gate, down, both = [set(fold.targets(arm)) for arm in fold.ARMS]
        self.assertEqual(len(gate), 8)
        self.assertEqual(len(down), 8)
        self.assertFalse(gate & down)
        self.assertEqual(both, gate | down)
        rows = fold.load()
        for key in ('lanes', 'waits', 'swizzles', 'dpp_adds', 'shift4', 'rotate8',
                    'dots', 'adds', 'vgpr', 'spills', 'nop_slots', 'normalized_sha256'):
            self.assertRaises(ValueError, fold.validate, [*rows[:-1], {**rows[-1], key: '9999'}])
        hashes = set()
        with (fold.CSV.parent / 'maya-linux.csv').open() as f:
            baseline = next(csv.DictReader(f))
        for arm in fold.ARMS:
            with (fold.CSV.parent / ('maya-' + arm + '-linux.csv')).open() as f:
                ref, trial = csv.DictReader(f)
            self.assertEqual(ref, baseline)
            self.assertEqual(trial['arm'], arm)
            for key in ('device_images', 'descriptors', 'iq_index', 'hip_bytes', 'binary_bytes'):
                self.assertEqual(ref[key], trial[key])
            self.assertRegex(trial['binary_sha256'], r'^[0-9a-f]{64}$')
            hashes.add(trial['binary_sha256'])
        self.assertEqual(len(hashes | {baseline['binary_sha256']}), 4)

    def test_perm255_displacement(self):
        def relocated(addr, reg=8, table=0x1000):
            return addr, struct.pack('<III', 0xbe801c00 | (reg << 16), 0x8000ff00 | (reg << 16) | reg,
                                     (table - addr - 4) % 2**32)
        first, second = relocated(0x2300), relocated(0x2000)
        self.assertEqual(perm.unchanged(first, second, {0x1000}), 1)
        for bad in ((0x2000, first[1]), relocated(0x2000, reg=6), relocated(0x2000, table=0x1004)):
            self.assertRaises(ValueError, perm.unchanged, first, bad, {0x1000, 0x1004})
        self.assertRaises(ValueError, perm.unchanged, first, second, {0x1004})

    def test_bonus166(self):
        folder = Path(__file__).resolve().parents[1] / 'docs/data'
        with (folder / 'maya-linux.csv').open() as f:
            baseline = next(csv.DictReader(f))
        with (folder / 'maya-bonus166-linux.csv').open() as f:
            original, candidate = csv.DictReader(f)
        self.assertEqual(original, baseline)
        self.assertEqual(candidate['arm'], 'bonus166')
        self.assertEqual(int(candidate['binary_bytes']), 57163920)
        for field in ('binary_sha256', 'outside_iq_sha256'):
            self.assertRegex(candidate[field], r'^[0-9a-f]{64}$')
            self.assertNotEqual(candidate[field], baseline[field])
        for field in ('hip_bytes', 'device_images', 'descriptors', 'iq_index'):
            self.assertEqual(candidate[field], baseline[field])

    def test_iq_readers(self):
        folder = Path(__file__).resolve().parents[1] / 'docs/data'
        with (folder / 'maya-linux.csv').open() as f:
            baseline = next(csv.DictReader(f))
        sizes = dict(planes233=57176832,tile238=57179984,pack239=57180032,
                     tile242=57198160,pack242=57198304,line247=57195288,trit282=57187384,
                     tile286=57179840,line286=57195080,trit286=57187320,duo290=57180928,cap304=57184112)
        self.assertEqual(set(sizes),set(linux.COPY_TRIALS))
        sizes['pair248']=57167592
        sizes['stage251']=57167544
        sizes['share253']=57170624
        sizes['index259']=57167528
        sizes['signs263']=57167416
        sizes['signs265']=57169424
        records = [baseline]
        for name,size in sizes.items():
            with (folder / f'maya-{name}-linux.csv').open() as f:
                before,after = csv.DictReader(f)
            if name in linux.READER_CONTROLS or name=='cap304':
                layout = 'duo290' if name=='cap304' else linux.READER_CONTROLS[name]
                with (folder / f'maya-{layout}-linux.csv').open() as f:
                    _, reference = csv.DictReader(f)
                self.assertEqual(before,reference)
            else:
                self.assertEqual(before,baseline)
            self.assertEqual(after['arm'],name)
            self.assertEqual(int(after['binary_bytes']),size)
            for k in ('hip_bytes','device_images','descriptors','iq_index'):
                self.assertEqual(after[k],baseline[k])
            records.append(after)
        for key in ('binary_sha256','outside_iq_sha256'):
            self.assertEqual(len({r[key] for r in records}),len(records))
            for row in records:
                self.assertRegex(row[key],r'^[0-9a-f]{64}$')

    def test_quantizers(self):
        from maya_stages import samples, STAGES
        folder = Path(__file__).resolve().parents[1] / 'docs/data'
        with (folder / 'maya-wave222.csv').open() as f:
            rows = list(csv.DictReader(f))
        with (folder / 'maya-linux.csv').open() as f:
            baseline = next(csv.DictReader(f))
        with (folder / 'maya-wave222-linux.csv').open() as f:
            original, live, wave = csv.DictReader(f)
        self.assertEqual(original, baseline)
        for field in ('binary_sha256', 'outside_iq_sha256'):
            self.assertEqual(len({r[field] for r in (original, live, wave)}), 3)
            for r in (live, wave):
                self.assertRegex(r[field], r'^[0-9a-f]{64}$')
        for row, label, size, hip in [(live, 'live152', 57167640, 37073368), (wave, 'wave222', 57163544, 37069272)]:
            self.assertEqual(row['arm'], label)
            self.assertEqual([int(row[k]) for k in ('binary_bytes', 'hip_bytes', 'device_images', 'descriptors',
                                                     'iq_index')], [size, hip, 33, 4173, 4])
        self.assertEqual([r['case'] for r in rows], ['control', 'live', 'enabled'])
        fields = ('code_bytes', 'instructions', 'branches', 'waits', 'barriers', 'vgpr_count',
                  'sgpr_count', 'group_segment_fixed_size')
        self.assertEqual([tuple(int(r[k]) for k in fields) for r in rows],
                         [(2312,485,46,49,2,10,17,64), (2296,478,47,49,2,10,22,64), (1048,182,4,7,0,16,22,0)])
        self.assertEqual(len({r['sha256'] for r in rows}), 3)
        for r in rows:
            self.assertRegex(r['sha256'], r'^[0-9a-f]{64}$')
            self.assertEqual([r[k] for k in ('vgpr_spill_count', 'sgpr_spill_count',
                                             'private_segment_fixed_size')], ['0']*3)
        with (folder / 'maya-slots.csv').open() as f:
            slots = list(csv.DictReader(f))
        self.assertEqual([sum(int(r[k]) for r in slots)
                          for k in ('full_blocks', 'launched_blocks', 'quantizing_blocks')],
                         [17637120, 13227840, 9531792])
        for task, expected in [('a1', (803,852,286.75,3045.60,37.93)), ('b1', (1300,1368,490.90,4968.76,38.22))]:
            events = list(samples(folder / f'maya-stages-114-{task}-solo.csv'))
            grouped = [x[-1] for x in events if x[2] > 1]
            experts = sum(t[STAGES.index('experts')] for t in grouped)
            total = sum(sum(x[-1]) for x in events)
            self.assertEqual((len(grouped), len(events), round(experts, 2), round(total, 2),
                              round(10*total/len(grouped), 2)), expected)

    def test_buffers(self):
        folder = Path(__file__).resolve().parents[1] / 'docs/data'
        with (folder / 'maya-linux.csv').open() as f:
            baseline = next(csv.DictReader(f))
        with (folder / 'maya-buffers-linux.csv').open() as f:
            original, *trials = csv.DictReader(f)
        self.assertEqual(original, baseline)
        self.assertEqual([r['arm'] for r in trials], list(linux.BUFFERS))
        self.assertEqual([int(r['binary_bytes']) for r in trials], [57162888, 57162264, 57162200])
        for field in ('binary_sha256', 'outside_iq_sha256'):
            self.assertEqual(len({r[field] for r in [original, *trials]}), 4)
            for r in trials:
                self.assertRegex(r[field], r'^[0-9a-f]{64}$')
        for field in ('hip_bytes', 'device_images', 'descriptors', 'iq_index'):
            self.assertEqual({r[field] for r in trials}, {baseline[field]})

    def test_poll_clocks(self):
        folder = Path(__file__).resolve().parents[1] / 'docs/data'
        with (folder / 'maya-linux.csv').open() as f:
            baseline = next(csv.DictReader(f))
        with (folder / 'maya-ticks226-linux.csv').open() as f:
            control, clocks = csv.DictReader(f)
        self.assertEqual(control, baseline)
        self.assertEqual(clocks['arm'], 'ticks226')
        self.assertEqual([int(clocks[k]) for k in ('binary_bytes', 'hip_bytes', 'device_images',
                                                   'descriptors', 'iq_index')], [57175840, 37073368, 33, 4172, 4])
        for key in ('binary_sha256', 'outside_iq_sha256'):
            self.assertRegex(clocks[key], r'^[0-9a-f]{64}$')
            self.assertNotEqual(clocks[key], control[key])

    def test_record(self):
        path = Path(__file__).resolve().parents[1] / 'docs/data/maya-linux.csv'
        with path.open() as f:
            a, b, obs = csv.DictReader(f)
        self.assertEqual((a.pop('arm'), b.pop('arm'), obs.pop('arm')), ('block', 'wave', 'observer'))
        for row, size in ((a, 57162040), (b, 57162040), (obs, 57168928)):
            for key in ('binary_sha256', 'outside_iq_sha256'):
                self.assertRegex(row[key], r'^[0-9a-f]{64}$')
            self.assertEqual([int(row[k]) for k in ('binary_bytes', 'hip_bytes', 'device_images',
                                                     'descriptors', 'iq_index')], [size, 37069272, 33, 4172, 4])
        self.assertNotEqual(a['outside_iq_sha256'], obs['outside_iq_sha256'])
        self.assertNotEqual(a.pop('binary_sha256'), b.pop('binary_sha256'))
        self.assertEqual(a, b)


if __name__ == '__main__':
    unittest.main()
