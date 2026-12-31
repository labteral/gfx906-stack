#!/usr/bin/env python3
"""Check Q8_K zero blocks against the unmodified quantizer on real Maya CPU projections."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cpu_offline import DATA, LLAMA, TOOLS, public_tree, require, unpack
from maya_hip_build import build_env

PATCH = TOOLS / 'ggml-zero310.patch'
FILE = Path('ggml/src/ggml-quants.c')
ORIGINAL = '07143d7068936ae46b3c528b2f3d4bbb666e74d88992165716174d243573965d'
FIXED = 'b975355b06910d69acff6f667a68238067832991990b2e03673c02e14cda12cc'
TABLE = DATA / 'maya-zero310.csv'
FIELDS = 'down_type projection positions pattern blocks zero_blocks stale_sums outputs bit_differences numeric_differences'.split()


def host_patch(tree, env, file, patch, original, fixed, reverse):
    old, new = (fixed, original) if reverse else (original, fixed)

    def digest():
        return sha256((tree / file).read_bytes()).hexdigest()

    require(digest() == old, 'unexpected input for '+patch.name)
    cmd = ['git', 'apply', '--no-index', '--whitespace=error'] + (['--reverse'] if reverse else [])
    for flags in (['--check'], []):
        sp.run([*cmd, *flags, patch], cwd=tree, env=env, check=True)
    require(digest() == new, 'incorrect output for '+patch.name)


def overlay(llama, env, reverse=False):
    host_patch(llama, env, FILE, PATCH, ORIGINAL, FIXED, reverse)


def expected(fixed):
    for td in (19, 16):
        for projection, blocks, outputs in (('gate-up', 20, 2304), ('down', 9, 5120)):
            for nt in (1, 4):
                for pattern in range(3):
                    zeros = sum(pattern == 0 or (pattern == 1 and (k+t)%3 == 0)
                                for t in range(nt) for k in range(blocks))
                    values = (td, projection, nt, pattern, blocks*nt, zeros, 0 if fixed else 16*zeros,
                              outputs*nt, 0, 0)
                    yield dict(zip(FIELDS, map(str, values), strict=True))


def recorded():
    require(sha256(PATCH.read_bytes()).hexdigest() ==
            '0788d0c149d9db8958cf658c9bea65650fa1e44063fbebb7d6da56c0f380c450', 'changed patch')
    require(sha256((DATA/'maya-zero310-linux.csv').read_bytes()).hexdigest() ==
            '63a06db02854111e54e371dd24616af22b183e2866e0c52e5af3257d3e0a93c8', 'changed link table')
    rows = [dict(arm=arm, **r) for arm in ('base', 'zero310') for r in expected(arm=='zero310')]
    require(list(csv.DictReader(TABLE.read_text().splitlines())) == rows, 'zero block table mismatch')
    return rows


def stage(root, maya, llama):
    env = build_env(root)
    env['GIT_CEILING_DIRECTORIES'] = str(root)
    public_tree(root, maya, env, True)
    source = root / 'llama'
    unpack(llama, LLAMA, source, env, 'ggml', 'cmake')
    shutil.copyfile(TOOLS/'maya_cpu_native.cmake', root/'CMakeLists.txt')
    shutil.copyfile(TOOLS/'maya_zero310.cpp', root/'maya_zero310.cpp')
    return env


def snapshot(root, env, executable, name, fixed):
    file = root / (name+'.bin')
    text = sp.check_output([root/'build'/executable, 'zero310' if fixed else 'base', file],
                           cwd=root, env=env, timeout=180, text=True)
    rows = list(csv.DictReader(text.splitlines(), fieldnames=FIELDS))
    require(rows == list(expected(fixed)), 'unexpected Q8_K sums or changed projection bits in '+name)
    sample = file.read_bytes()
    require(len(sample) == 870*292 + 222720*4, 'incomplete sample')
    return rows, sample


def exercise(root, maya, llama, jobs):
    env = stage(root, maya, llama)
    source = root / 'llama'

    def run(*cmd):
        sp.run(cmd, check=True, env=env, cwd=root, stdout=sys.stderr, timeout=600)

    run('cmake', '-S', '.', '-B', 'build', '-DCMAKE_BUILD_TYPE=Release',
        '-DFETCHCONTENT_FULLY_DISCONNECTED=ON', '-DZERO310=ON')
    reference, results = None, []
    for name in ('base', 'zero310', 'reversed'):
        if name != 'base':
            overlay(source, env, name=='reversed')
        run('cmake', '--build', 'build', '--target', 'zero310', '-j', str(jobs))
        rows, sample = snapshot(root, env, 'zero310', name, name=='zero310')
        if reference is None:
            reference = sample
        require(sample == reference, 'fresh quantization or CPU projection changed')
        if name != 'reversed':
            results.extend(dict(arm=name, **r) for r in rows)
        print('PASS ', name, 'stale sums', sum(int(r['stale_sums']) for r in rows),
              'identical clean bytes', len(sample), file=sys.stderr, flush=True)
    return results


def link_host(root, opt, tree, file, apply, name, define=None):
    """Rebuild one host unit, link the full CLI and check the HIP payload."""
    import maya_linux as linux
    cc, env = linux.seed(root, argparse.Namespace(**vars(opt), isolated=True))
    units = linux.units()
    idx, = [i for i, unit in enumerate(units) if unit['source'] == tree+'/'+str(file)]
    objects = []
    for i, unit in enumerate(units):
        if opt.reuse_block and i != idx:
            path = opt.reuse_block.resolve()/f'unit-{i:02d}-block.o'
            require(path.is_file(), 'missing control object')
        else:
            path = linux.compile_one(root, env, cc, unit, i, 'block')
        objects.append(path)
    original = linux.link(root, env, objects, 'block')
    base, images = linux.inspect(root, env, cc, original)
    expected_base = next(csv.DictReader((DATA/'maya-flags178-linux.csv').read_text().splitlines()))
    require(dict(arm='block', **{k: str(v) for k, v in base.items()}) == expected_base,
            'full CLI differs from the published control')
    apply(root/tree, env)
    prior = objects[idx].rename(root/'original.o')
    unit = units[idx]
    if define:
        disabled = linux.compile_one(root, env, cc, unit, idx, 'block').rename(root/'disabled.o')
        require(disabled.read_bytes() == prior.read_bytes(), 'default build changed')
        unit = dict(unit, options=unit['options']+' -D'+define+'=1')
    objects[idx] = linux.compile_one(root, env, cc, unit, idx, 'block')
    patched = linux.link(root, env, objects, name)
    if define:
        require(define.encode() in patched.read_bytes() and define.encode() not in original.read_bytes(),
                'missing or unexpected runtime switch')
    trial, new_images = linux.inspect(root, env, cc, patched)
    require(images == new_images and base['binary_sha256'] != trial['binary_sha256'],
            'expected a host-only change')
    apply(root/tree, env, reverse=True)
    objects[idx].rename(root/'fixed.o')
    objects[idx] = linux.compile_one(root, env, cc, units[idx], idx, 'block')
    restored = linux.link(root, env, objects, 'restored')
    require(prior.read_bytes() == objects[idx].read_bytes() and original.read_bytes() == restored.read_bytes(),
            'incomplete Linux reversal')
    return [dict(arm='block', **base), dict(arm=name, **trial)]


def link_check(root, opt):
    return link_host(root, opt, 'llama.cpp', FILE, overlay, 'zero310')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--llama', type=Path)
    parser.add_argument('--jobs', type=int, default=3, choices=range(1, 9))
    parser.add_argument('--csv', action='store_true', help='emit the two linked CPU results after reversal')
    parser.add_argument('--linux', action='store_true', help='output the Linux x86-64 link comparison only')
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--link-inputs', type=Path)
    parser.add_argument('--reuse-block', type=Path, help='optional original Linux build directory')
    parser.add_argument('--clang', default='clang++')
    opt = parser.parse_args()
    require(bool(opt.maya) == bool(opt.llama), 'supply both pinned repositories')
    require(not opt.csv or opt.maya, 'CSV requires both source repositories')
    if opt.linux:
        require(opt.maya and opt.inputs and opt.link_inputs and not opt.csv, 'supply source and Linux inputs')
        with tempfile.TemporaryDirectory() as name:
            rows = link_check(Path(name).resolve(), opt)
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        return
    require(not (opt.inputs or opt.link_inputs or opt.reuse_block), 'build inputs require --linux')
    if not opt.maya:
        recorded()
        print('PASS  Q8_K zero block counts and patch digest')
        return
    with tempfile.TemporaryDirectory() as name:
        results = exercise(Path(name).resolve(), opt.maya, opt.llama, opt.jobs)
    if opt.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=['arm', *FIELDS], lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    else:
        require(results == recorded(), 'linked CPU results differ from the table')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, sp.SubprocessError) as err:
        sys.exit('FAIL  '+str(err))
