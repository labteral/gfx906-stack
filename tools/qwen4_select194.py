#!/usr/bin/env python3
"""Exercise the Strata 0067 Qwen4 256 x 8 selectors and optionally cross-build gfx906."""
import argparse
import csv
from io import StringIO
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch as scoped

sys.dont_write_bytecode = True
import qwen4_single189 as q
from qwen4_offline import require, run

PATCH = Path(__file__).with_suffix('.patch')
TABLE = PATCH.parents[1]/'docs/data/qwen4-select194.csv'
BLOB = 'e42ab0651411726b76323472ebccb06e09dcc99e'
FLAG = 'STRATA_TEST_SELECT194'
SWITCH = 'STRATA_GFX906_SELECT194'
DPP = PATCH.with_name('qwen4-dpp195.patch')
DPP_BLOB = 'c7582283fc2c82556dd89d0120c54cc88f23a1f3'


def restore(src, work, env, dpp=False):
    with scoped.dict(q.head.BLOBS, q.EXTRA):
        q.head.restore(src, work, env)
    series = [(PATCH.read_bytes(), q.EXTRA[q.ROUTER], BLOB)]
    if dpp:
        series.append((DPP.read_bytes(), BLOB, DPP_BLOB))
    target = work/q.ROUTER
    before = target.read_bytes()
    for data, _, _ in series:
        require(run(work, ['git','apply','--no-index','--numstat','-'], data=data, stage='scope').split()[2:] ==
                [str(q.ROUTER).encode()], 'unexpected files')

    def apply(reverse=False):
        for data, old, new in (reversed(series) if reverse else series):
            run(work, ['git','apply','--no-index','--whitespace=error', *(['-R'] if reverse else []), '-'],
                data=data, stage='reverse' if reverse else 'apply')
            require(q.h.blob(target) == (old if reverse else new), 'unexpected router digest')

    apply()
    after = target.read_text()
    apply(True)
    require(before == target.read_bytes(), 'inexact reversal')
    return before.decode(), after, apply


def extract(work, before, after):
    helper = q.function(after, '__device__ __forceinline__ void select194(')
    body = '{ constexpr int W = WIDTH194; ++visits;\n'+helper.split('{',1)[1]
    call = 'select194<WIDTH194>(s_ex, inv, t, ids, weights);'
    require(after.count(call) == 2, 'missing specialization')
    for label, src in [('base',before),('trial',after)]:
        fast = q.device(q.function(src, '__global__ void router_top10_fast_kernel('))
        plan = q.device(q.function(src, '__global__ void __launch_bounds__(RTP_NT) router_top10_plan_kernel('))
        if label == 'trial':
            require('template <bool FORCE_SERIAL, int WIDTH194 = 0>' in src and
                    'template <int WIDTH194 = 0>' in src, 'specialization signature')
            fast = 'template <bool FORCE_SERIAL, int WIDTH194 = 0>\n' + fast.replace(call,body)
            plan = 'template <int WIDTH194 = 0>\n' + plan.replace(call,body)
        else:
            fast = 'template <bool FORCE_SERIAL>\n'+fast
        (work/(label+'.inc')).write_text(fast+'\n'+plan+'\n')
    host = '\n'.join(q.function(after, tag) for tag in
                     ['int width194(', 'void launch_generic(', 'bool router_top10_plan_gfx906('])
    host, n = re.subn(r'<<<[^\n]+?>>>', '', host)
    require(n == 8, 'unexpected launch count')
    (work/'dispatch.inc').write_text(host+'\n')


def simulate(work, sanitize, dpp=False):
    flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-g'] if sanitize else []
    cxx = os.environ.get('CXX', 'clang++')
    if dpp:
        flags.extend(['-D__gfx906__=1', '-DSTRATA_TEST_DPP195=1', '-include', PATCH.with_name('gfx906_dpp195.hpp')])
    sp.run([cxx,'-std=c++20','-O2','-ffp-contract=off','-fno-strict-aliasing','-I.',*flags,
            PATCH.with_suffix('.cpp'),'-o','check'], cwd=work, check=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith('STRATA_')}
    for flag in (None, '', '0', '1', '32', '64', '64x', '032', '-32'):
        for options in ({}, {'STRATA_GFX906_ROUTE_PLAN':'0'}, {'STRATA_HIP_ROUTER_FAST':'0'},
                        {'STRATA_HIP_ROUTER_FAST':'1'}):
            settings = dict(env, **options)
            if flag is not None:
                settings[SWITCH] = flag
            sp.run([work/'check',flag if flag in ('32','64') else '0'], cwd=work, env=settings, check=True)
    print('PASS  36 independent dispatch checks', flush=True)
    sp.run([work/'check'], cwd=work, env=env, check=True)


def measurements(tool, co):
    from maya_ack177 import fetch_records
    records = fetch_records(tool, co)
    parts = re.split(r'^([0-9a-f]+) <(\w+)>:\s*$', tool('llvm-objdump', '-d', co), flags=re.M)
    for symbol, body in zip(parts[2::3], parts[3::3]):
        if symbol in records:
            records[symbol].update(ds_bpermute_b32=body.count('ds_bpermute_b32'),
                                   lgkm_waits=len(re.findall(r'\bs_waitcnt\b[^\n]*lgkmcnt', body)),
                                   v_readlane_b32=body.count('v_readlane_b32'))
    require(all('lgkm_waits' in r for r in records.values()), 'disassembly scope')
    return records


def build(tmp, work, env, cc, inputs, apply, dpp=False):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, cwd=work, text=True)

    require('clang version 23.1.8' in tool(cc.name, '--version'), 'expected LLVM 23.1.8')
    root = q.hip.headers(tmp, inputs, env)
    device, _ = q.head.flags(root)

    def image(name, enable=False, permutations=False):
        obj = work/'unit.o'
        co = work/(name+'.co')
        sp.run([cc, *device, '-Wno-deprecated-declarations', '-Wno-unused-value', '-cuid=qwen4_select194',
                *(['-DSTRATA_TEST_DPP195=1'] if permutations else []),
                *(['-D'+FLAG+'=1'] if enable else []), '-c', q.ROUTER, '-o', obj],
               check=True, env=env, cwd=work)
        code = obj.read_bytes()
        require((SWITCH.encode()+b'\0' in code) == enable, 'unexpected switch')
        require('elf64-x86-64' in tool('llvm-readobj', '-h', obj), 'host target')
        tool('llvm-objcopy', '--dump-section', '.hip_fatbin='+name+'.fat', obj, os.devnull)
        tool('clang-offload-bundler', '--type=o', '--unbundle', '--targets='+q.h.TARGET,
             '--input='+name+'.fat', '--output='+co.name)
        require('AMDGCN_GFX906' in tool('llvm-readobj', '-h', co) and
                not tool('llvm-nm', '-u', co).strip(), 'unresolved or wrong GPU image')
        return code, co.read_bytes(), measurements(tool, co)

    base = image('control')
    apply()
    off = image('off')
    trial = image('special', True)
    if dpp:
        from gfx906_dpp195 import verify_qwen
        permuted = image('dpp', True, True)
        verify_qwen(tool, work/'special.co', work/'dpp.co', trial[-1], permuted[-1])
    apply(True)
    require(base == off and base != trial, 'compiled-out router drift')
    control, enabled = base[-1], trial[-1]
    require(len(control) == 5 and len(enabled) == 9, 'kernel count')
    for symbol, record in control.items():
        # A template adds a substitution slot in the mangled plan signature.
        name = symbol.replace('plan_kernelEPKf', 'plan_kernelILi0EEEvPKf').replace('PKyxS4_', 'PKyxS5_')
        name = re.sub(r'(fast_kernelILb[01]E)EEvPKf', r'\1Li0EEEvPKf', name)
        require(enabled.get(name) == record, 'changed generic kernel '+name)
    rows = []
    for path, marker in [('fast','fast_kernelILb0E'), ('plan','plan_kernel')]:
        for width in (0,32,64):
            r, = (r for name,r in enabled.items() if marker in name and 'Li%dE' % width in name)
            require(r['vgpr_spill_count'] == r['sgpr_spill_count'] == r['private_segment_fixed_size'] == 0,
                    'unexpected scratch or spills')
            rows.append(dict(path=path, variant=str(width) if width else 'control', **r))
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    print('PASS  identical compiled-out object and five generic kernels, four specializations')
    return out.getvalue()


def check_table():
    with TABLE.open() as f:
        rows = list(csv.DictReader(f))
    require([(r['path'], r['variant']) for r in rows] ==
            [(p,v) for p in ('fast','plan') for v in ('control','32','64')], 'unexpected rows')
    for r in rows:
        require(re.fullmatch('[a-f0-9]{64}', r['sha256']) and
                all(int(r[k]) == 0 for k in ('vgpr_spill_count','sgpr_spill_count','private_segment_fixed_size')),
                'kernel fingerprint or scratch')
        require(all(int(r[k]) > 0 for k in ('text_bytes', 'vgpr_count', 'sgpr_count', 'lgkm_waits')),
                'invalid kernel resource counts')
    print('PASS  selector resource table')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--strata', type=Path)
    parser.add_argument('--csv', type=Path, help='write a new compiler report instead of comparing it')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--dpp', action='store_true', help='also apply the gfx906 DPP selector overlay')
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--clang', type=Path)
    args = parser.parse_args()
    require(bool(args.inputs) == bool(args.clang), 'supply both --inputs and --clang')
    require(not args.csv or args.inputs, '--csv needs cross-build inputs')
    if not args.csv:
        check_table()
    if not args.strata:
        require(not args.inputs and not args.sanitize and not args.dpp, 'supply --strata to compile')
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td).resolve()
        work = tmp/'source'
        work.mkdir()
        cc = args.clang or Path(shutil.which('clang++') or 'clang++')
        env = q.staged.environment(tmp, cc)
        before, after, apply = restore(args.strata.resolve(), work, env, args.dpp)
        print('PASS  pinned 0067 router and byte-exact reversal', flush=True)
        extract(work, before, after)
        simulate(work, args.sanitize, args.dpp)
        if args.inputs:
            report = build(tmp, work, env, cc, args.inputs.resolve(), apply, args.dpp)
            if args.csv:
                with args.csv.open('x') as out:
                    out.write(report)
            else:
                require(report == TABLE.read_text(), 'compiler report drift')
                print('PASS  exact compiler report')


if __name__ == '__main__':
    main()
