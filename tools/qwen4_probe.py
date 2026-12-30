#!/usr/bin/env python3
"""Verify Strata experts offline or compare synthetic outputs on a selected idle Radeon VII."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
import gfx906_probe as probe
import qwen4_fold307 as fold
from gfx906_probe import occ, require

SOURCE = Path(__file__).with_suffix('.cpp').resolve()
TABLE = occ.FILE.with_name('qwen4-probe309.csv')
FAMILIES = ('qwen-iq2', 'qwen-iq2-wide', 'qwen-gate', 'qwen-down')
MODULES = {
    'base': '786c5c4b499de6c2f0d447c8d6fd5d30e87a537a07909bd69790a7f78a43e5a6',
    'sign305': '1a3968fd62ca4d1736af6c1a3b6bba8e5bede6afb5615932f1d76207cb454b36',
    'fold307': '059ca659df4d58cc64f105e63eb45ef9fd570c278abd24d0a5545cfc36f9adb9',
    'both307': '22fe0643efebeb706c6ab6eddad40eccf70f4e99e050f09c9ac9893eade6b27a',
}


def plans(family):
    require(family in FAMILIES, 'unknown Qwen projection')
    if family in FAMILIES[:2]:
        inputs = fold.recorded()[0]
        require([r['arm'] for r in inputs] == list(MODULES), 'unexpected IQ2_XXS arms')
        dynamic = (2560 if family == FAMILIES[1] else 2048) // 32 * 36 * 4
        estimates = []
        for r in inputs:
            require(not r['spills'] and not r['private_bytes'], 'unexpected spill or private memory')
            cap = occ.grid.limits(r['vgpr'], r['sgpr'], r['fixed_lds'] + dynamic)
            estimates.append(dict(family=family, arm=r['arm'], symbol=fold.sign.TARGET, target='gfx906',
                                  threads=256, vgpr=r['vgpr'], sgpr=r['sgpr'], static_lds=r['fixed_lds'],
                                  dynamic_lds=dynamic, blocks_per_cu=cap['blocks_per_cu'],
                                  sha256=MODULES[r['arm']]))
        return estimates
    rows = [r for r in occ.recorded() if r['family'] == family]
    # The unmodified IQ4_XS and Q4_K entries share the first trial's occupancy.
    base = dict(rows[0], arm='base', sha256=MODULES['base'])
    return [base, *rows]


def cases():
    # Eight different experts per position. The last two windows have the
    # same size as the fourth, but fewer selections coalesce into one group.
    for count in range(1, 5):
        yield count, 'shared', [count]*8
    yield 4, 'mixed', [4, 4, 4, 3, 1, 3, 1, 2, 2, 2, 2, 1, 1, 1, 1]
    yield 4, 'disjoint', [1]*32


def configurations(family, rows):
    down = family == 'qwen-down'
    width = 2560 if family == FAMILIES[1] else 2048
    tile_count = width//64 if down else 512//32
    weight_bytes = width*512//256*(144 if down else 2*(136 if family == 'qwen-gate' else 66))
    # Count only active, full blocks. Gate counts use the nonzero-maximum
    # path for every block as a common scenario, including the marker block.
    # Leave untraced paths empty rather than extending a different kernel.
    model = {'qwen-iq2': fold, 'qwen-gate': occ.gate, 'qwen-down': occ.batch}.get(family)
    paths = {(r['arm'], r['positions']): r['instructions'] for r in model.recorded()[1]} if model else {}
    for shape, (count, pattern, sizes) in enumerate(cases()):
        require(sum(sizes) == 8*count and max(sizes) <= count, 'unbalanced synthetic window')
        for row in rows:
            arm = row['arm']
            wave = (tile_count*sum(paths[arm, n] for n in sizes) if (arm, 1) in paths else '')
            yield dict(family=family, shape=shape, n_embd=width, n_ff=512, positions=count, pattern=pattern,
                       experts=len(sizes), one=sizes.count(1), two=sizes.count(2), three=sizes.count(3),
                       four=sizes.count(4), arm=row['arm'], active_blocks=len(sizes)*tile_count,
                       blocks=8*count*tile_count, threads=row['threads'], dynamic_lds=row['dynamic_lds'],
                       blocks_per_cu=row['blocks_per_cu'], output_bytes=8*count*(4*width if down else 16*36),
                       unique_weight_bytes=len(sizes)*weight_bytes, modeled_wave_instructions=wave,
                       sha256=row['sha256'])


def recorded():
    rows = [r for family in FAMILIES for r in configurations(family, plans(family))]
    require(list(csv.DictReader(TABLE.read_text().splitlines())) ==
            [{k: str(v) for k, v in r.items()} for r in rows], 'stale Qwen launch table')
    return rows


def layout(work, cc, env):
    header = (work / 'engine/include/strata/kernels/iq_kernels.hpp').read_bytes()
    require(sha256(header).hexdigest() == 'e87dc72094bee427ebc10577d5041ad46243db50717dfb47aa530e96f1aa4ad3',
            'changed NativeExpertLayout header')
    data = header.decode()
    start = data.index('struct NativeExpertLayout {')
    code = '#include "qwen4_layout.hpp"\n' + data[start:data.index('\n};', start)+3]
    code += '\nstatic_assert(sizeof(NativeExpertLayout) == sizeof(QwenLayout));\n'
    for k in ('gu_type d_type n_embd n_ff gu_row d_row up_off down_off bytes tail_off had_block gu_nib d_signs').split():
        code += f'static_assert(offsetof(NativeExpertLayout,{k})==offsetof(QwenLayout,{k}));\n'
        code += f'static_assert(std::is_same_v<decltype(NativeExpertLayout::{k}),decltype(QwenLayout::{k})>);\n'
    sp.run([cc, '-std=c++17', '-fsyntax-only', '-I', SOURCE.parent, '-x', 'c++', '-'], cwd=work,
           input=code, env=env, text=True, check=True)


def check_entries(tool, base):
    entries = fold.iq.elf.image(tool, base, False, expected=887)
    for family, table in zip((FAMILIES[0], *FAMILIES[2:]),
                             (fold.TABLE, fold.iq.TABLE, occ.batch.slots.fold.TABLE), strict=True):
        row = plans(family)[0]
        sym = row.get('symbol') or occ.SYMBOLS[family]
        entry = entries[sym]
        args = re.findall(r'\.offset:\s+(\d+)\s+\.size:\s+(\d+)\s+\.value_kind:\s+(\w+)', entry[2])
        expected = [(str(i), '8', 'global_buffer') for i in range(0, 40, 8)]
        expected += [('40', '88', 'by_value'), ('128', '8', 'global_buffer')]
        require(args == expected and re.search(r'^    \.kernarg_segment_size:\s+136$', entry[2], re.M),
                'unexpected Strata arguments')
        stats = fold.iq.stats(tool, base, entry, 'base', target=sym)
        require(next(csv.DictReader(table.read_text().splitlines())) == {k: str(v) for k, v in stats.items()},
                'different unmodified kernel')
        require((stats['vgpr'], stats['sgpr'], stats['fixed_lds']) ==
                (row['vgpr'], row['sgpr'], row['static_lds']), 'reference resource mismatch')


def prepare(opt):
    dest = opt.directory
    require(not dest.exists(), 'choose a new directory')
    rows = plans(FAMILIES[0])
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        cc = Path(shutil.which(opt.clang) or opt.clang).resolve()
        env = fold.iq.staged.environment(tmp, cc)
        env['GIT_CEILING_DIRECTORIES'] = str(tmp)
        work = tmp / 'repo'
        work.mkdir()
        _, _, apply = fold.restore(work, opt.strata.resolve(), env)
        layout(work, cc, env)
        tool, *paths = fold.build(tmp, work, env, cc, opt.inputs.resolve(), apply)
        require(fold.compare(tool, *paths) == fold.recorded(), 'changed IQ2_XXS control or trial')
        check_entries(tool, paths[0])
        occ.linux.libraries(tmp, opt.link_inputs.resolve(), env)
        occ.check_abi(tmp, cc, env, source=SOURCE, extra=probe.EXTRA)
        images = [occ.validate(row, path.read_bytes()) for row, path in zip(rows, paths, strict=True)]
    dest.mkdir(mode=0o700)
    for row, data in zip(rows, images, strict=True):
        with (dest / (row['arm']+'.co')).open('xb') as out:
            out.write(data)
    print('PASS  four pinned IQ2_XXS modules, three reference kernels, layout and HIP imports')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true', help='build the reference and three IQ2_XXS trials offline')
    mode.add_argument('--verify', choices=FAMILIES, help='verify the complete selected group offline')
    mode.add_argument('--check-output', choices=FAMILIES, help='compare synthetic device results without timing')
    mode.add_argument('--time', choices=FAMILIES, help='compare device results then time the same inputs')
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--base', type=Path, help='base.co from --prepare, required for IQ4_XS and Q4_K only')
    parser.add_argument('--device', type=int)
    parser.add_argument('--rocm', type=Path, default=Path('/opt/rocm'))
    parser.add_argument('--strata', type=Path)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--link-inputs', type=Path)
    parser.add_argument('--clang', default='clang++')
    opt = parser.parse_args()
    family = opt.verify or opt.check_output or opt.time
    require(bool(family or opt.prepare) == bool(opt.directory), 'supply a mode with --directory')
    require((family in FAMILIES[2:]) == bool(opt.base), 'supply --base for qwen-gate or qwen-down only')
    require(bool(opt.check_output or opt.time) == (opt.device is not None)
            and (opt.device is None or 0 <= opt.device <= 65536), 'supply --device for launches only')
    recorded()
    sources = (opt.strata, opt.inputs, opt.link_inputs)
    if opt.prepare:
        require(all(sources), 'supply pinned Strata, compiler inputs and link inputs')
        return prepare(opt)
    require(not any(sources), 'build inputs require --prepare')
    if not family:
        print('PASS  Qwen 4 synthetic launch configurations, no device access')
        return
    rows = plans(family)
    images = ([occ.validate(rows[0], opt.base.read_bytes()), *occ.objects(opt.directory, rows[1:])]
              if opt.base else occ.objects(opt.directory, rows))
    if opt.verify:
        print('PASS ', family, 'reference and all selected variants verified offline')
        return
    probe.run(opt, family, rows, images, source=SOURCE, mode=FAMILIES.index(family),
              table=list(configurations(family, rows)))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, sp.CalledProcessError) as err:
        detail = err.stderr if isinstance(err, sp.CalledProcessError) and err.stderr else str(err)
        sys.exit('FAIL  ' + detail.strip())
