#!/usr/bin/env python3
"""Check generation collisions and memory use with no compiler or device."""
import csv
from pathlib import Path
import unittest

from maya_flags178 import check_banks, check_pauses
from maya_linux import series_for


class FlagsTest(unittest.TestCase):
    def test_peer_sites(self):
        start = 'flat_load_dword v3, v[1:2] glc'
        pause = 's_sleep 1'
        code = [start, pause, start, start]
        for r in range(3):
            ok = f'global_load_dword v5, v11, s[52:53] offset:{4+4*r} glc'
            failed = f'global_load_dword v5, v11, s[52:53] offset:{200+4*r} glc'
            code += [ok, failed, pause, ok, f'flat_load_dword v7, v[5:6] offset:{144+4*r} glc',
                     'flat_load_dword v5, v[5:6] offset:400 glc']
        check_pauses('\n'.join(code))
        for i, op in enumerate(code):
            if op != pause:
                continue
            for substitute in ([], ['s_sleep 2'], [pause, pause], [code[i+1], pause]):
                with self.assertRaises(ValueError):
                    check_pauses('\n'.join(code[:i] + substitute + code[i+1:]))
            with self.assertRaises(ValueError):
                check_pauses('\n'.join(code[:i-1] + [pause, code[i-1]] + code[i+1:]))
        for i in (0, 3, 5, 8, 9):
            with self.assertRaises(ValueError):
                check_pauses('\n'.join(code[:i] + code[i+1:]))

    def test_complement(self):
        for bits in (8,16,32):
            mask = (1 << bits)-1
            half = 1 << (bits-1)
            for before, after in ((half-1,half), (half-64,half+63), (0,mask)):
                self.assertEqual(before, mask ^ after)
                self.assertEqual(mask ^ before, after)

    def test_stale(self):
        # Exhaust the smaller sequence space up to (and excluding) wrap.
        # An untouched channel is zero. A nonzero generation cannot have
        # published both outcomes for the same matrix.
        bad_old = bad_new = states = 0
        for seq in range(1,256):
            for ok in range(seq):
                bad_old += ok == (seq ^ 255)
                bad_old += ok != 0 and (ok ^ 255) == seq
                for fail in range(seq):
                    if fail == ok and ok:
                        continue
                    states += 1
                    bad_new += ok == seq or fail == seq
        self.assertEqual((bad_old,bad_new,states), (255,0,5527295))

    def test_extent(self):
        success = set(range(1,49))
        failure = {49+n for n in success}
        self.assertEqual(success | failure | {0,49}, set(range(98)))
        allocation = lambda n: (4*n+255) & ~255
        self.assertEqual(2*(allocation(98)-allocation(50)), 512)
        banked = {49*bank+n for bank in range(4) for n in success}
        self.assertEqual(set(range(196))-banked, {0,49,98,147})
        self.assertEqual(2*(allocation(196)-allocation(98)), 1024)

    def test_banked_tags(self):
        for bits in (8,16,32):
            span = 1 << (bits-2)
            # Exhaust the smaller sequence spaces and both edges of all four
            # full-size banks. A matching cell index and tag identify one request.
            low = range(span) if bits < 32 else (0, 1, span-2, span-1)
            seen = set()
            for bank in range(4):
                for lo in low:
                    seq = bank*span + lo
                    if not seq:
                        continue
                    for failed in (0,1):
                        tag = (seq & (span-1)) | span | (failed * 2*span)
                        key = (seq >> (bits-2),tag)
                        self.assertTrue(tag and tag < 4*span)
                        self.assertNotIn(key, seen)
                        seen.add(key)
                        self.assertEqual(key[0]*span+(tag % span),seq)
                        self.assertEqual(tag//(2*span),failed)
            self.assertEqual(len(seen),2*(4*len(low)-1))

    def test_bank_sites(self):
        code = ['flat_load_dword v3, v[1:2] glc']*2
        for r in range(3):
            code += [f'global_load_dword v5, v11, s[46:47] offset:{4+4*r} glc',
                     f'flat_load_dword v7, v[5:6] offset:{144+4*r} glc',
                     'flat_load_dword v5, v[5:6] offset:400 glc']
        code += ['buffer_wbinvl1_vol']*11
        check_banks('\n'.join(code))
        for i in range(len(code)):
            with self.assertRaises(ValueError):
                check_banks('\n'.join(code[:i] + code[i+1:]))
            with self.assertRaises(ValueError):
                check_banks('\n'.join(code[:i] + code[i:] + [code[i]]))

    def test_link(self):
        data = Path(__file__).resolve().parents[1]/'docs/data'
        with (data/'maya-linux.csv').open() as stream:
            control = next(csv.DictReader(stream))
        with (data/'maya-flags178-linux.csv').open() as stream:
            a,b = csv.DictReader(stream)
        self.assertEqual(a, control)
        self.assertEqual(b['arm'], 'flags178')
        for key in ('device_images','descriptors','iq_index'):
            self.assertEqual(b[key], a[key])
        self.assertNotEqual(b['binary_sha256'], a['binary_sha256'])
        self.assertEqual(series_for('flags178'), ('flags178',))
        hashes = set()
        for label in ('nap227', 'bank228'):
            self.assertEqual(series_for(label), ('flags178',label))
            with (data/f'maya-{label}-linux.csv').open() as stream:
                orig, flags, trial = csv.DictReader(stream)
            self.assertEqual((orig,flags),(a,b))
            self.assertEqual(trial['arm'],label)
            for key in ('binary_bytes','hip_bytes','device_images','descriptors','iq_index'):
                self.assertEqual(trial[key],b[key])
            for field in ('binary_sha256','outside_iq_sha256'):
                self.assertRegex(trial[field],r'^[0-9a-f]{64}$')
                self.assertNotIn(trial[field],{a[field],b[field]} | hashes)
                hashes.add(trial[field])
        self.assertEqual(series_for('live152'), ('live152',))
        self.assertEqual(series_for('wave222'), ('live152','wave222'))

    def test_simulation_data(self):
        data = Path(__file__).resolve().parents[1]/'docs/data'
        with (data/'maya-bank228.csv').open() as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(rows[0],['case','schedules','flags178_reads','bank228_reads'])
        self.assertEqual([r[0] for r in rows[1:]],['ready','failed','delayed','mixed'])
        self.assertEqual([tuple(map(int,r[1:])) for r in rows[1:]],
                         [(16,48,48),(16,96,48),(1920,81600,42240),(129,8612,5200)])


if __name__ == '__main__':
    unittest.main()
