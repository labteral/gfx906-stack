#!/usr/bin/env python3
"""Check synthetic four-slot expert outputs on explicitly selected, idle Radeon VII hardware."""
import argparse
import csv
from hashlib import sha256
import math
import os
from pathlib import Path
import platform
import re
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import gfx906_occupancy as occ
from maya_anchor135 import require

SOURCE = Path(__file__).with_suffix('.cpp').resolve()
BASE = 'f8d4c5d2cdd217037afc94af674bd9e22af48209c71bbd3bb6107942a61ff312'
FAMILIES = ('deepseek-down', 'deepseek-gate')
META = {'deepseek-down': (47, 66, 8208), 'deepseek-gate': (74, 82, 8224)}
TABLE = occ.FILE.with_name('gfx906-probe308.csv')
EXTRA = {'hipMalloc', 'hipFree', 'hipMemcpy', 'hipModuleLaunchKernel', 'hipEventCreate',
         'hipEventDestroy', 'hipEventRecord', 'hipEventSynchronize', 'hipEventElapsedTime'}


def plans(family):
    require(family in FAMILIES, 'unexpected projection')
    rows = [r for r in occ.recorded() if r['family'] == family]
    v, s, lds = META[family]
    limits = occ.grid.limits(v, s, lds)
    base = dict(rows[0], arm='block', vgpr=v, sgpr=s, static_lds=lds, blocks_per_cu=limits['blocks_per_cu'],
                blocks_60cu=limits['grid_blocks'], sha256=BASE)
    return [base, *rows]


def check_layout(tmp, cc, env):
    """Compile the host layout against the pinned engine definition, without HIP."""
    header = (tmp / 'maya/src/ds4/ds4_iq.cuh').read_bytes()
    require(sha256(header).hexdigest() == '435609c02e22dc4d7fbafbba53121236036b5c14f3826cb8d5a7bfd907a6fa65',
            'changed Args header')
    data = header.decode()
    original = data[data.index('struct Args {'):data.index('\n};', data.index('struct Args {'))+3]
    fields = ('plan_ptr grp_ptr grp_start grp_ent n_groups tr n_embd n_ff limit pexp xq xd hq hd h part '
              'tg td act tu').split()
    code = '#include "gfx906_maya.hpp"\nnamespace pinned {\nconstexpr int kActSwiglu=0;\n' + original + '\n}\n'
    code += 'static_assert(sizeof(pinned::Args)==sizeof(MayaArgs));\n'
    for k in fields:
        code += f'static_assert(offsetof(pinned::Args,{k})==offsetof(MayaArgs,{k}));\n'
        code += f'static_assert(std::is_same_v<decltype(pinned::Args::{k}),decltype(MayaArgs::{k})>);\n'
    sp.run([cc, '-std=c++17', '-fsyntax-only', '-I', SOURCE.parent, '-x', 'c++', '-'], cwd=tmp,
           input=code, env=env, text=True, check=True)


def base_image(tmp, opt):
    linux = occ.linux
    cc, env = linux.seed(tmp, argparse.Namespace(**vars(opt), isolated='block'))
    check_layout(tmp, cc, env)
    occ.check_abi(tmp, cc, env, source=SOURCE, extra=EXTRA)
    units = linux.units()
    index, = [i for i, unit in enumerate(units) if unit['source'].endswith('/ds4_iq.cu')]
    obj = linux.compile_one(tmp, env, cc, units[index], index, 'block')
    fat = obj.with_suffix('.fat')
    sp.run([cc.with_name('llvm-objcopy'), '--dump-section', '.hip_fatbin='+str(fat), obj, os.devnull],
           cwd=tmp, env=env, check=True)
    data, = linux.bundles(fat.read_bytes())
    co = obj.with_suffix('.co')
    co.write_bytes(data)
    note = sp.check_output([cc.with_name('llvm-readobj'), '--notes', co], env=env, text=True)
    for family in FAMILIES:
        occ.validate(plans(family)[0], data)
        meta, = [s for s in note.split('  - .args:')[1:] if occ.SYMBOLS[family] in s]
        args = re.findall(r'\.offset:\s+(\d+)\s+\.size:\s+(\d+)\s+\.value_kind:\s+(\w+)', meta)
        require(args[:3] == [('0', '144', 'by_value'), ('144', '4', 'by_value'), ('152', '4', 'hidden_block_count_x')]
                and all(a[2].startswith('hidden_') for a in args[2:]), 'unexpected HIP parameter layout')
        sizes = dict(re.findall(r'^    \.(\w+):\s+(\d+)$', meta, re.M))
        require(tuple(int(sizes[k]) for k in ('vgpr_count', 'sgpr_count', 'group_segment_fixed_size')) == META[family],
                'unexpected reference resources')
    return data


def cases():
    for index in range(6):
        sizes = ([index+1]*6 if index < 4 else [1, 2, 3, 4, 2, 4] if index == 4 else [4])
        yield index, sizes


def configurations(family, rows):
    gate = family == 'deepseek-gate'
    width = 2304 if gate else 5120
    for shape, sizes in cases():
        for row in rows:
            yield dict(family=family, shape=shape, entries_per_expert='/'.join(map(str, sizes)),
                       outputs=sum(sizes)*width, arm=row['arm'], live_items=len(sizes)*width//(8 if gate else 32),
                       blocks=row['blocks_60cu'], threads=row['threads'], sha256=row['sha256'])


def recorded():
    rows = [r for f in FAMILIES for r in configurations(f, plans(f))]
    require(list(csv.DictReader(TABLE.read_text().splitlines())) ==
            [{k: str(v) for k, v in r.items()} for r in rows], 'stale synthetic grid table')
    return rows


def schedule(count, timed):
    for shape, _ in cases():
        for slot in range(count+1):
            yield shape, 0, slot, slot % count
    if timed:
        for shape, _ in cases():
            for r in range(2*count):
                for slot in range(count):
                    yield shape, r+1, slot, (r//2 + (count-1-slot if r%2 else slot)) % count


def observations(family, rows, timed, output, *, table=None):
    """Emit nothing until the child and every expected comparison have succeeded."""
    if table is None:
        table = list(configurations(family, rows))
    result = []
    for expected, line in zip(schedule(len(rows), timed), output.splitlines(), strict=True):
        shape, rnd, slot, arm, blocks, launches, duration = line.split(',')
        key = tuple(map(int, (shape, rnd, slot, arm)))
        require(key == expected, 'missing, repeated or reordered comparison')
        idx, rotation, pos, build = key
        case = table[idx*len(rows)+build]
        n, ms = int(launches), float(duration)
        require(int(blocks) == case['blocks'] and n == (16 if rotation else 1), 'incorrect grid or batch')
        require(math.isfinite(ms) and (ms > 0 if rotation else ms == 0), 'invalid event duration')
        result.append(dict(**case, phase='timing' if rotation else 'parity', rotation=rotation,
                           order=pos, launches=n, device_us_per_launch=f'{1000*ms/n:.6f}' if rotation else ''))
    return result


def invoke(exe, device, folder, family, rows, images, timed, *, mode=None, table=None):
    symbol = rows[0].get('symbol') or occ.SYMBOLS[family]
    if mode is None:
        mode = int(family == 'deepseek-gate')
    command = [exe, str(device), rows[0]['target'], symbol, str(mode), str(int(timed))]
    for row, image in zip(rows, images, strict=True):
        path = folder / (row['arm']+'.co')
        with path.open('xb') as out:
            out.write(occ.validate(row, image))
        command.extend((path, str(row['vgpr']), str(row['static_lds']), str(row['blocks_per_cu'])))
    reply = sp.run(command, cwd=folder, check=True, capture_output=True, text=True)
    return observations(family, rows, timed, reply.stdout, table=table)


def run(opt, family, rows, images, *, source=SOURCE, **options):
    require(sys.platform == 'linux' and platform.machine() == 'x86_64', 'launch requires Linux x86-64')
    require(not any(k.startswith('HSA_OVERRIDE_GFX_VERSION') for k in os.environ),
            'use the actual target ID without architecture overrides')
    rocm = opt.rocm.resolve()
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        exe = tmp / 'probe'
        sp.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-D__HIP_PLATFORM_AMD__=1',
                '-isystem', rocm / 'include', source, '-L'+str(rocm / 'lib'),
                '-Wl,-rpath,'+str(rocm / 'lib'), '-lamdhip64', '-o', exe], cwd=tmp, check=True)
        results = invoke(exe, opt.device, tmp, family, rows, images, bool(opt.time), **options)
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-base', type=Path, help='build the original IQ module offline into a new file')
    mode.add_argument('--verify', choices=FAMILIES, help='check all three modules offline')
    mode.add_argument('--check-output', choices=FAMILIES, help='run the device parity check without timing')
    mode.add_argument('--time', choices=FAMILIES, help='run device parity first, then time matched inputs')
    parser.add_argument('--base', type=Path, help='original IQ code object')
    parser.add_argument('--directory', type=Path, help='control and trial directory from gfx906_occupancy.py')
    parser.add_argument('--device', type=int, help='explicit visible HIP device, required for launches only')
    parser.add_argument('--rocm', type=Path, default=Path('/opt/rocm'))
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--llama', type=Path)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--link-inputs', type=Path)
    parser.add_argument('--clang', default='clang++')
    opt = parser.parse_args()
    family = opt.verify or opt.check_output or opt.time
    require(bool(family) == bool(opt.directory) == bool(opt.base), 'supply a family, --base and --directory together')
    require(bool(opt.check_output or opt.time) == (opt.device is not None)
            and (opt.device is None or 0 <= opt.device <= 65536), 'supply --device for launches only')
    sources = (opt.maya, opt.llama, opt.inputs)
    recorded()
    if opt.prepare_base:
        require(all(sources) and not opt.prepare_base.exists(), 'need both sources, cached packages and a new path')
        with tempfile.TemporaryDirectory() as name:
            data = base_image(Path(name).resolve(), opt)
        with opt.prepare_base.open('xb') as out:
            out.write(data)
        print('PASS  pinned Maya control, host layout and HIP imports')
        return
    require(not any(sources) and not opt.link_inputs, 'build inputs require --prepare-base')
    if not family:
        print('PASS  DeepSeek synthetic launch configurations, no device access')
        return
    rows = plans(family)
    images = [occ.validate(rows[0], opt.base.read_bytes()), *occ.objects(opt.directory, rows[1:])]
    if opt.verify:
        print('PASS ', family, 'reference, paired control and grid trial verified offline')
        return
    run(opt, family, rows, images)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, sp.CalledProcessError) as err:
        detail = err.stderr if isinstance(err, sp.CalledProcessError) and err.stderr else str(err)
        sys.exit('FAIL  ' + detail.strip())
