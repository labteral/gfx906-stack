#!/usr/bin/env python3
"""Synthetic XS inputs and aggregate-only replay checks."""
from contextlib import redirect_stderr
import csv
import io
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import maya_fixed171 as fixed
import maya_static171 as static
import maya_startup155 as startup
from maya_startup155_test import BASE


class TestPlannerInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.dest = self.root / 'private sentinel'
        self.addCleanup(self.unlock)
        self.profile = self.root / 'profile'
        self.rank = self.root / 'rank'
        self.profile.write_bytes(bytes(40*384*4))
        with self.rank.open('xb') as f:
            f.truncate(fixed.TABLE_BYTES)
        self.env = {'DS4_TEST_RANK131': str(self.dest / fixed.RANK)}

    def unlock(self):
        if self.dest.exists():
            self.dest.chmod(0o700)

    def test_isolated_copy(self):
        fixed.freeze(self.dest, self.profile, self.rank)
        self.assertRaises(FileExistsError, fixed.freeze, self.dest, self.profile, self.rank)
        self.profile.write_bytes(b'changed source')
        self.rank.unlink()
        self.assertEqual(fixed.verify(self.dest, self.env), self.dest / fixed.PROFILE)
        for env in ({}, {'DS4_TEST_RANK131': str(self.profile)}):
            self.assertRaises(ValueError, fixed.verify, self.dest, env)
        self.unlock()
        self.assertRaises(ValueError, fixed.verify, self.dest)
        for name in (fixed.PROFILE, fixed.RANK, fixed.MANIFEST):
            path = self.dest / name
            path.chmod(0o600)
            self.dest.chmod(0o500)
            self.assertRaises(ValueError, fixed.verify, self.dest)
            with path.open('r+b') as out:
                orig = out.read(1)
                out.seek(0)
                out.write(bytes([orig[0] ^ 1]))
            path.chmod(0o400)
            self.assertRaises(ValueError, fixed.verify, self.dest)
            path.chmod(0o600)
            with path.open('r+b') as out:
                out.write(orig)
            path.chmod(0o400)
            fixed.verify(self.dest)

    def test_profile_shape(self):
        # First of two equal maxima. The final three MTP layers do not take part.
        row = struct.pack('<384I', *([0, 4, 4] + [0]*381))
        for n in (40, 43):
            raw = row*n
            self.assertEqual(static.profile(raw), [1]*40)
            self.assertRaises(ValueError, static.profile, raw + b'\0')
            self.assertRaises(ValueError, static.profile, raw[:-1])
        self.assertEqual(static.first([(1, {i: 1 for i in reversed(range(6))}, 0)]), 0)
        self.assertEqual(static.first([(2, {i: 1 for i in range(10)} | {16: 2}, 0)]), 16)
        self.profile.write_bytes(row*43)
        fixed.freeze(self.dest, self.profile, self.rank)
        fixed.verify(self.dest, self.env)

    def test_reject_before_copy(self):
        for size in (0, 40*384*4+1, 43*384*4-1, 43*384*4+4):
            self.profile.write_bytes(bytes(size))
            self.assertRaises(ValueError, fixed.freeze, self.dest, self.profile, self.rank)
        self.profile.write_bytes(bytes(40*384*4))
        for size in (fixed.TABLE_BYTES-1, fixed.TABLE_BYTES+1):
            with self.rank.open('r+b') as f:
                f.truncate(size)
            self.assertRaises(ValueError, fixed.freeze, self.dest, self.profile, self.rank)
        alias = self.root / 'alias'
        alias.symlink_to(self.profile)
        self.assertRaises(OSError, fixed.freeze, self.dest, alias, self.rank)
        self.assertFalse(self.dest.exists())

    def test_profile_logs(self):
        fixed.freeze(self.dest, self.profile, self.rank)
        profile = fixed.verify(self.dest)
        marker = 'ds4: expert profile ' + str(profile)
        paths = [self.root / str(i) for i in range(3)]
        for i, path in enumerate(paths):
            path.write_text('\n'.join([marker, *BASE, f'run {i}']))
        self.assertEqual(len(startup.audit(paths, profile=profile)), 3)
        for lines in ([], [marker]*2, [marker + ' ignored'], [marker.replace('expert', 'no expert')],
                      [marker + ' (the shipped one)'], [marker + '.other']):
            self.assertRaises(startup.Invalid, startup.inspect, lines + BASE, None, profile)
        self.assertRaises(startup.Invalid, startup.inspect, BASE + [marker], None, profile)
        for tool, args, expected in (
                (fixed, ['--verify', self.dest], 0), (fixed, ['--verify', self.root], 1),
                (startup, ['--fixed', self.dest, '--compare', *paths], 0),
                (startup, ['--fixed', self.root, '--log', paths[0]], 1)):
            p = sp.run([sys.executable, '-B', tool.__file__, *args], env={**os.environ, **self.env},
                       capture_output=True)
            self.assertEqual(p.returncode, expected)
            self.assertNotIn(b'sentinel', p.stdout + p.stderr)
            self.assertNotIn(str(self.root).encode(), p.stdout + p.stderr)
            for record in (self.dest / fixed.MANIFEST).read_bytes().splitlines():
                self.assertNotIn(record.split()[0], p.stdout + p.stderr)

    def test_replay_cells(self):
        with static.PUBLIC.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 60)
        with redirect_stderr(io.StringIO()):
            static.check(rows)
            for bad in (rows[:-1], rows + rows[:1],
                        [dict(rows[0], host='0'), *rows[1:]], [dict(rows[0], cpu_picks='0'), *rows[1:]],
                        [dict(rows[0], same_as_header='1'), *rows[1:]], [dict(rows[0], rows='2'), *rows[1:]]):
                self.assertRaises(ValueError, static.check, bad)


if __name__ == '__main__':
    unittest.main()
