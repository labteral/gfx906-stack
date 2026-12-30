#!/usr/bin/env python3
"""Compare gfx906 module occupancy with pinned resource bounds. Offline unless --query is explicit."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import shutil
import struct
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import maya_grid296 as grid
import maya_linux as linux
import qwen4_batch298 as batch
import qwen4_iq299 as gate
from maya_anchor135 import require
from qwen4_offline import ROOT

FILE = ROOT / 'docs/data/gfx906-occupancy300.csv'
FAMILIES = ('deepseek-down', 'deepseek-gate', 'qwen-down', 'qwen-gate')
IMAGES = {
    'code294': 'e9e740e101772923f586e0432b4b91a52b3bf3f10f3a54f3a35a01d169ce95a3',
    'grid296': '4cafa14061cd40f24184e5038c5d87adf4abeb0f5fa5be77a6328555cb2cbf35',
    'gate295': '8197404fdfd0591dd61b48a041426caa693c24e40c98ba0299acf5ef42615a79',
    'cap297': 'bd2648584ddd0929c4e5d33a5967ba0c3854acd1fd09e61372e9c58f16c77a2a',
    'slots291': 'f4fa6b71a866ba444a04bae3d9ada19baaed2ace6804346ca82c7264b29160e5',
    'batch298': '4be36441acacb1a52bb7922165c9e4843de3d2f1e2f7f16a9cf87c67681d0eea',
    'fold257': '72711c3d4d78781201f4aeaac9856dd2f4cb1affd630e4ee529f6e95cd664a5f',
    'read299': '0e3241fc535dde6dc01ed456ab64454fded688e4045aa7f516bb0a2cc93190b5',
    'iq299': '494ae892e3357edb0af5762eeb4541c5f57c2a77664be0ccfa48e82486159a46',
}
SYMBOLS = dict(zip(FAMILIES, (next(iter(grid.TARGETS)), next(iter(grid.GATE_TARGETS)),
                             batch.slots.TARGET, gate.iq.TARGET)))


def estimates():
    inputs = (grid.load()[0], grid.load(grid.CAP)[0], batch.recorded()[0], gate.recorded()[0])
    rows = []
    # DeepSeek uses only static LDS. Strata stages four Q8_1 rows even
    # for a one-position group, at 36 bytes per 32 activation values.
    for family, table, width in zip(FAMILIES, inputs, (0, 0, 512, 2048), strict=True):
        for row in table:
            fixed = row['fixed_lds'] if width else row['lds_bytes']
            dynamic = 4 * (width // 32) * 36
            cap = grid.limits(row['vgpr'], row['sgpr'], fixed + dynamic)
            arm = row['arm']
            require(not row['spills'] and not row['private_bytes'], 'unexpected spill or private memory')
            rows.append(dict(family=family, arm=arm, target='gfx906' if width else linux.TARGET,
                             threads=grid.THREADS, vgpr=row['vgpr'], sgpr=row['sgpr'],
                             static_lds=fixed, dynamic_lds=dynamic, blocks_per_cu=cap['blocks_per_cu'],
                             blocks_60cu=cap['grid_blocks'], sha256=IMAGES[arm]))
    require([r['arm'] for r in rows] == list(IMAGES) and
            [r['blocks_per_cu'] for r in rows] == [4, 5, 3, 4, 4, 4, 3, 3, 3], 'occupancy bounds')
    return rows


def recorded():
    rows = estimates()
    require(list(csv.DictReader(FILE.read_text().splitlines())) ==
            [{k: str(v) for k, v in r.items()} for r in rows], 'occupancy table drift')
    return rows


def validate(row, data):
    require(sha256(data).hexdigest() == row['sha256'], 'unexpected image for ' + row['arm'])
    flags = 0x52f if row['target'] == 'gfx906' else 0xe2f
    require(data[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<HH', data, 16) == (3, 224)
            and struct.unpack_from('<I', data, 48)[0] == flags, 'incompatible gfx906 code object')
    symbol = (row.get('symbol') or SYMBOLS[row['family']]).encode()
    require(symbol + b'\0' in data and symbol + b'.kd\0' in data, 'missing device symbol or descriptor')
    return data


def check_abi(root, cc, env, *, source=None, extra=()):
    """Cross-link a probe against the pinned HIP runtime without executing it."""
    source = source or Path(__file__).with_suffix('.cpp').resolve()
    sysroot, lib = root / 'headers', root / 'libs'
    includes = [sysroot / 'usr/include' / name for name in
                ('c++/12', 'x86_64-linux-gnu/c++/12', 'c++/12/backward', 'x86_64-linux-gnu', '')]
    includes.append(sysroot / 'opt/rocm-7.2.4/include')
    obj, exe = root / 'query.o', root / 'query'
    sp.run([cc, '--target=x86_64-linux-gnu', '--sysroot='+str(sysroot), '-O2', '-fPIC', '-std=c++17',
            '-nostdinc++', '-D__HIP_PLATFORM_AMD__=1', '-Wall', '-Wextra', '-Werror',
            *(x for path in includes for x in ('-isystem', path)), '-c', source,
            '-o', obj], env=env, cwd=root, check=True)
    sp.run(['ld.lld', '-m', 'elf_x86_64', '-pie', '--no-undefined', '--threads=1', '--as-needed',
            '--dynamic-linker=/lib64/ld-linux-x86-64.so.2', '-o', exe, *(lib / x for x in linux.START),
            obj, *(lib / x for x in linux.END if not x.startswith('libhipblas'))], env=env, cwd=root, check=True)
    symbols = sp.check_output([cc.with_name('llvm-nm'), '-u', exe], env=env, text=True)
    require({s for s in symbols.split() if s.startswith('hip')} == {
        'hipFuncGetAttribute', 'hipGetDevicePropertiesR0600', 'hipGetErrorName', 'hipModuleGetFunction',
        'hipModuleLoad', 'hipModuleOccupancyMaxActiveBlocksPerMultiprocessor', 'hipModuleUnload',
        'hipRuntimeGetVersion', 'hipSetDevice', *extra}, 'unexpected HIP dependencies')


def maya_images(root, opt, rows):
    # Recompile just ds4_iq.cu with the exact overlay and flags of each
    # published Linux pair. Compare to the complete image in the linked CLI.
    trial = rows[-1]['arm']
    require(linux.IQ_CONTROLS[trial] == rows[0]['arm'], 'unexpected control')
    cc, env = linux.seed(root, argparse.Namespace(**vars(opt), isolated=trial))
    check_abi(root, cc, env)
    units = linux.units()
    index, = [i for i, unit in enumerate(units) if unit['source'].endswith('/ds4_iq.cu')]
    linux.overlay(root, linux.TRIALS[trial])
    result = []
    for row in rows:
        obj = linux.compile_one(root, env, cc, units[index], index, row['arm'])
        fat = obj.with_suffix('.fat')
        sp.run([cc.with_name('llvm-objcopy'), '--dump-section', '.hip_fatbin='+str(fat), obj, os.devnull],
               cwd=root, env=env, check=True)
        data, = linux.bundles(fat.read_bytes())
        result.append(validate(row, data))
    linux.overlay(root, linux.TRIALS[trial], reverse=True)
    return result


def qwen_images(root, opt, rows):
    iq = gate.iq
    cc = Path(shutil.which(opt.clang) or opt.clang).resolve()
    env = iq.staged.environment(root, cc)
    env['GIT_CEILING_DIRECTORIES'] = str(root)
    work = root / 'repo'
    work.mkdir()
    module = batch if rows[0]['family'] == 'qwen-down' else gate
    common = (batch.slots.fold.FLAG, batch.slots.FLAG) if module is batch else (iq.FLAG,)
    _, _, apply = module.restore(work, opt.strata.resolve(), env)
    images = iq.compile_images(root, work, env, cc, opt.inputs.resolve(), apply, module.FLAG,
                               tuple(r['arm'] for r in rows[1:]), common=tuple('-D'+f+'=1' for f in common))
    require(module.compare(*images) == module.recorded(), 'changed Qwen kernel or branch counts')
    return [validate(row, path.read_bytes()) for row, path in zip(rows, images[1:], strict=True)]


def prepare(opt, rows):
    require(not opt.directory.exists(), 'choose a fresh output directory')
    build = maya_images if rows[0]['family'].startswith('deepseek') else qwen_images
    with tempfile.TemporaryDirectory() as tmp:
        images = build(Path(tmp).resolve(), opt, rows)
    # Only export a complete, verified group. Never write into a previous build.
    opt.directory.mkdir(mode=0o700)
    for row, data in zip(rows, images, strict=True):
        with (opt.directory / (row['arm']+'.co')).open('xb') as out:
            out.write(data)


def objects(folder, rows):
    names = {r['arm']+'.co' for r in rows}
    require({p.name for p in folder.iterdir()} == names, 'expected just the selected image group')
    return [validate(r, (folder / (r['arm']+'.co')).read_bytes()) for r in rows]


def observations(rows, output):
    """Match every HIP result to the corresponding verified module, in order."""
    result = []
    lines = output.splitlines()
    require(len(lines) == len(rows), 'incomplete module query')
    for i, (row, line) in enumerate(zip(rows, lines, strict=True)):
        index, arch, *fields = line.split(',')
        version, cus, threads, vgpr, lds, private, dynamic, blocks = map(int, fields)
        require(int(index) == i and (arch == 'gfx906' or arch.startswith('gfx906:')) and
                row['target'] in ('gfx906', arch), 'wrong module or device')
        require((version, cus, dynamic) == (70253211, grid.CUS, row['dynamic_lds']) and
                (i == 0 or arch == result[0]['device_target']), 'unexpected runtime or configuration')
        expected = row['blocks_per_cu']
        matches = (vgpr, lds, private, blocks) == (row['vgpr'], row['static_lds'], 0, expected)
        result.append(dict(family=row['family'], arm=row['arm'], device_target=arch, hip_version=version,
                           compute_units=cus, threads=row['threads'], max_threads=threads, vgpr=vgpr,
                           static_lds=lds, dynamic_lds=dynamic, private_bytes=private, modeled_per_cu=expected,
                           hip_per_cu=blocks, hip_capacity=cus*blocks,
                           match=int(matches and threads >= row['threads']), sha256=row['sha256']))
    return result


def invoke(exe, device, folder, rows, images):
    # Load the bytes already checked in memory, even if the source folder
    # changes between validation and the probe. No user-supplied executable.
    first = rows[0]
    paths = []
    for row, data in zip(rows, images, strict=True):
        path = folder / (row['arm']+'.co')
        with path.open('xb') as out:
            out.write(validate(row, data))
        paths.append(path)
    command = [exe, str(device), first['target'], SYMBOLS[first['family']], str(first['dynamic_lds']), *paths]
    answer = sp.run(command, cwd=folder, check=True, stdout=sp.PIPE, text=True)
    return observations(rows, answer.stdout)


def query(opt, rows, images):
    import platform
    require(sys.platform == 'linux' and platform.machine() == 'x86_64', 'query requires Linux x86-64')
    require(not any(k.startswith('HSA_OVERRIDE_GFX_VERSION') for k in os.environ),
            'use the actual target ID without architecture overrides')
    rocm = opt.rocm.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        exe = folder / 'query'
        source = Path(__file__).with_suffix('.cpp').resolve()
        sp.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-D__HIP_PLATFORM_AMD__=1',
                '-isystem', rocm / 'include', source, '-L'+str(rocm / 'lib'),
                '-Wl,-rpath,'+str(rocm / 'lib'), '-lamdhip64', '-o', exe], cwd=folder, check=True)
        results = invoke(exe, opt.device, folder, rows, images)
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(results)
    require(all(r['match'] for r in results), 'HIP resource or occupancy mismatch, investigate before timing')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', choices=FAMILIES, help='build a fresh directory offline')
    mode.add_argument('--verify', choices=FAMILIES, help='verify local code objects without HIP')
    mode.add_argument('--query', choices=FAMILIES, help='load modules on the specified device without a launch')
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--device', type=int, help='explicit visible HIP device ordinal for --query')
    parser.add_argument('--rocm', type=Path, default=Path('/opt/rocm'))
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--link-inputs', type=Path)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--llama', type=Path)
    parser.add_argument('--strata', type=Path)
    parser.add_argument('--clang', default='clang++')
    opt = parser.parse_args()
    family = opt.prepare or opt.verify or opt.query
    require(bool(family) == bool(opt.directory), 'specify an action with --directory')
    require(bool(opt.query) == (opt.device is not None) and (opt.device is None or opt.device >= 0),
            'specify a nonnegative --device only for --query')
    rows = [r for r in recorded() if r['family'] == family]
    if opt.prepare:
        need = (opt.maya, opt.llama) if family.startswith('deepseek') else (opt.strata,)
        require(opt.inputs and all(need), 'missing cached packages or source checkout')
        prepare(opt, rows)
    else:
        require(not any((opt.inputs, opt.link_inputs, opt.maya, opt.llama, opt.strata)),
                'build inputs require --prepare')
    if not family:
        print('PASS  nine offline occupancy estimates, four independent groups')
        return
    images = objects(opt.directory, rows)
    if opt.query:
        query(opt, rows, images)
    else:
        print('PASS ', family, len(images), 'verified gfx906 code objects, no device access')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, sp.CalledProcessError) as err:
        sys.exit('FAIL  ' + str(err))
