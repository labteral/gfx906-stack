#!/usr/bin/env python3
"""Exercise offline link manifests and ELF framing without a compiler or GPU."""
import csv
from pathlib import Path
import struct
import sys
import unittest

sys.dont_write_bytecode = True
import maya_linux as linux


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

    def test_record(self):
        path = Path(__file__).resolve().parents[1] / 'docs/data/maya-linux.csv'
        with path.open() as f:
            a, b, obs = csv.DictReader(f)
        self.assertEqual((a.pop('arm'), b.pop('arm'), obs.pop('arm')), ('block', 'wave', 'observer'))
        for row, size in ((a, 57162040), (b, 57162040), (obs, 57169216)):
            for key in ('binary_sha256', 'outside_iq_sha256'):
                self.assertRegex(row[key], r'^[0-9a-f]{64}$')
            self.assertEqual([int(row[k]) for k in ('binary_bytes', 'hip_bytes', 'device_images',
                                                     'descriptors', 'iq_index')], [size, 37069272, 33, 4172, 4])
        self.assertNotEqual(a['outside_iq_sha256'], obs['outside_iq_sha256'])
        self.assertNotEqual(a.pop('binary_sha256'), b.pop('binary_sha256'))
        self.assertEqual(a, b)


if __name__ == '__main__':
    unittest.main()
