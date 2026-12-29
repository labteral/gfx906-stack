#!/usr/bin/env python3
"""Freeze two local XS planning inputs once, then check them before each arm.

Never runs the engine, follows the pack's default path or prints file digests.
"""
import argparse
import hashlib
import os
from pathlib import Path
import stat
import sys

sys.dont_write_bytecode = True
from maya_prepare import TABLE_BYTES

PROFILE = 'expert-profile.bin'
RANK = 'rank131.bin'
MANIFEST = 'SHA256SUMS'
SIZES = {PROFILE: (40*384*4, 43*384*4), RANK: (TABLE_BYTES,)}
ROOT = Path(__file__).resolve().parents[1]


def require(ok):
    if not ok:
        raise ValueError('invalid fixed inputs')


def read(path, sizes, private=False):
    # Reject pipes, symlinks, in-place writes during a read and extra bytes.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and before.st_size in sizes)
        if private:
            require(before.st_nlink == 1 and stat.S_IMODE(before.st_mode) == 0o400)
        data = f.read(before.st_size + 1)
        after = os.fstat(fd)
        require(len(data) == before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
                and before.st_ctime_ns == after.st_ctime_ns)
        return data


def manifest(files):
    return ''.join(f'{hashlib.sha256(files[k]).hexdigest()}  {k}\n' for k in SIZES).encode('ascii')


def verify(root, env=None):
    require(not root.is_symlink() and root.is_dir() and stat.S_IMODE(root.stat().st_mode) == 0o500)
    require({x.name for x in root.iterdir()} == {*SIZES, MANIFEST})
    files = {k: read(root / k, sizes, True) for k, sizes in SIZES.items()}
    expected = manifest(files)
    require(read(root / MANIFEST, (len(expected),), True) == expected)
    if env is not None:
        require(env.get('DS4_TEST_RANK131') == str(root.resolve() / RANK))
    return root.resolve() / PROFILE


def freeze(root, profile, rank):
    # Maya saves via a temporary file and rename. Protect the enclosing
    # directory as well as each file and require --profile-readonly at launch.
    require(ROOT not in root.resolve().parents and root.resolve() != ROOT)
    require(not any(c in str(root.resolve()) for c in '\r\n'))
    files = {k: read(src, SIZES[k]) for k, src in ((PROFILE, profile), (RANK, rank))}
    files[MANIFEST] = manifest(files)
    root.mkdir(mode=0o700)
    for k, data in files.items():
        with (root / k).open('xb') as f:
            f.write(data)
            os.fchmod(f.fileno(), 0o400)
    root.chmod(0o500)
    verify(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze', type=Path, help='new private directory outside the repository')
    mode.add_argument('--verify', type=Path, help='check files and the current DS4_TEST_RANK131 setting')
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--rank', type=Path)
    args = parser.parse_args()
    if args.freeze:
        require(args.profile is not None and args.rank is not None)
        freeze(args.freeze, args.profile, args.rank)
        print('PASS  private XS snapshot created, use --expert-profile and --profile-readonly')
    else:
        require(args.profile is None and args.rank is None)
        verify(args.verify, os.environ)
        print('PASS  both XS inputs and local rank setting match')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError):
        sys.exit('FAIL  check the private snapshot, file sizes, permissions and rank setting')
