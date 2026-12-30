#!/usr/bin/env python3
"""Replay the Qwen 4 mode-8 gate/up reduction with CPU vectors or build HIP offline."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch as scoped

sys.dont_write_bytecode = True
import maya_perm255 as elf
import qwen4_staged154 as staged
from qwen4_offline import ROOT, between, require, run

PATCH = ROOT / 'tools/qwen4-fold257.patch'
TABLE = ROOT / 'docs/data/qwen4-fold257.csv'
IQ = staged.IQ
TRIAL = '434eafe288f66a31e219e8afb54f9d675aedcdcb'
FLAG = 'STRATA_TEST_FOLD257'
GUARD = '#if defined(STRATA_HIP_GFX906) && defined(__gfx906__) && STRATA_TEST_FOLD257 == 1'
TARGET = ('_ZN6strata7kernels22native_gu_fused_kernelILi23ELi256ELb0ELb0ELb0EEEvPKyPKiS5_S5_'
          'PK10block_q8_1NS0_18NativeExpertLayoutEPS6_')


def restore(work, repo, env, *, path=PATCH, blob=TRIAL, guard=GUARD, occurrences=2):
    defaults = Path('engine/src/core/nv_defaults.cpp')
    with scoped.dict(staged.head.BLOBS, {**staged.EXTRA, defaults: '34ceb2f0695e132ff0a0b836c08183936d266f96'}):
        staged.head.restore(repo, work, env)
    require('{"STRATA_EXP_MODE", "8"}' in (work / defaults).read_text().split(
        'constexpr bool kSm90TableByDefault = true;', 1)[1].split('};', 1)[0], 'gfx906 mode table')
    return overlay(work, env, path, staged.EXTRA[IQ], blob, guard, occurrences)


def overlay(work, env, path, prior, blob, guard, occurrences):
    require(staged.h.blob(work / IQ) == prior, 'unexpected patch base')
    diff = path.read_bytes()
    stats = run(work, ['git', 'apply', '--no-index', '--numstat', '-'], data=diff, stage='scope')
    require(re.fullmatch(rb'\d+\t\d+\tengine/src/kernels/cuda/iq_kernels\.cu\n', stats), 'patch scope')

    def apply(reverse=False):
        run(work, ['git', 'apply', '--no-index', '--whitespace=error', *(['-R'] if reverse else []), '-'],
            data=diff, stage=path.stem)
        require(staged.h.blob(work / IQ) == (prior if reverse else blob), 'IQ file mismatch')

    base = (work / IQ).read_text()
    apply()
    trial = (work / IQ).read_text()
    require(trial.count(guard) == occurrences and 'case 23: STRATA_GU_FUSED_PDL(23)' in base, 'dispatch')
    apply(True)
    require(base == (work / IQ).read_text(), 'patch reversal')
    return base, trial, apply


def wave_code(base, trial, guard):
    original = between(base, '__device__ __forceinline__ float warp_sum(float v)', '\n}\n') + '\n}\n'
    helper = between(trial, guard, '#endif').split('\n', 1)[1]
    require('fold257(s0, s1);' in trial and 'if (lane == 0) { res[j][i0] = s0[j];' in trial, 'output lanes')
    return (original + helper).replace('__device__ __forceinline__ ', '').replace('float ', 'Wave ')


def replay(work, base, trial, sanitize, *, guard=GUARD):
    code = wave_code(base, trial, guard)
    source = Path(__file__).with_suffix('.cpp').resolve()
    opt = ['-std=c++17', '-O2', '-ffp-contract=off', '-fno-fast-math', '-I', work]
    if sanitize:
        opt += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    for negative in (False, True):
        # A three-place shift should fail the live lane checks even on one-hot inputs.
        (work / 'fold257.inc').write_text(code.replace('0x104', '0x103') if negative else code)
        exe = work / 'replay'
        sp.run([os.environ.get('CXX', 'c++'), *opt, source, '-o', exe], cwd=work, check=True)
        result = sp.run([exe], cwd=work)
        require(result.returncode == (2 if negative else 0), 'shift mutation' if negative else 'fold257 CPU')
    print('PASS  pinned 0067, byte-exact reversal, wrong shift rejected', flush=True)


def compile_images(tmp, work, env, cc, inputs, apply, flag, variants=('fold',), *, common=()):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=work)

    version = tool(cc.name, '--version').splitlines()[0]
    linker = sp.check_output(['ld.lld', '--version'], env=env, text=True)
    require('clang version 23.1.8' in version and 'LLD 23.1.8' in linker, 'expected LLVM and LLD 23.1.8')
    root = staged.hip.headers(tmp, inputs, env)
    flags = staged.head.flags(root)[0] + ['-I' + str(IQ.parent), '-cuid=iq4257',
                                          '-Wno-deprecated-declarations', '-Wno-unused-value']
    plan = sp.run([cc, *flags, '-###', '-c', IQ], env=env, cwd=work, text=True, check=True, stderr=sp.PIPE)
    for bc in ('ockl.bc', 'ocml.bc', 'oclc_isa_version_906.bc', 'oclc_wavefrontsize64_on.bc'):
        require(str(root / staged.hip.DEVICE / bc) in plan.stderr, 'missing ' + bc)
    print('PASS  nine build inputs and LLVM tools', flush=True)
    if isinstance(flag, tuple):
        require(len(flag) == 2 and len(set(flag)) == 2 and len(variants) == 3, 'expected a two-factor trial')
    for label, macro in (('base', None), ('off', 0), *zip(variants, range(1, len(variants)+1))):
        if label == 'off':
            apply()
        obj = tmp / (label + '.o')
        extra = []
        if macro is not None:
            if isinstance(flag, tuple):
                extra = [f'-D{name}={(macro >> bit) & 1}' for bit, name in enumerate(flag)]
            else:
                extra = [f'-D{flag}={macro}']
        sp.run([cc, *flags, *common, *extra, '-c', IQ, '-o', obj], env=env, cwd=work, check=True)
        if label == 'off':
            require(obj.read_bytes() == (tmp / 'base.o').read_bytes(), 'disabled object differs')
            print('PASS  disabled HIP object byte-identical', flush=True)
            continue
        fat = obj.with_suffix('.fat')
        tool('llvm-objcopy', '--dump-section', '.hip_fatbin=' + str(fat), obj, os.devnull)
        tool('clang-offload-bundler', '--type=o', '--unbundle', '--targets=' + staged.h.TARGET,
             '--input=' + str(fat), '--output=' + str(obj.with_suffix('.co')))
    apply(True)
    return tool, tmp / 'base.co', *(tmp / (v + '.co') for v in variants)


def build(tmp, work, env, cc, inputs, apply):
    return compare(*compile_images(tmp, work, env, cc, inputs, apply, FLAG))


def stats(tool, co, entry, label, *, target=TARGET):
    (pc, code), _, meta = entry
    text = tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols=' + target, co)
    fields = {k: int(v) for k, v in re.findall(r'^    \.(\w+):\s+(\d+)$', meta, re.M)}
    require(fields['wavefront_size'] == 64 and fields['max_flat_workgroup_size'] == 256, 'wave shape')
    ops = Counter()
    end = pc
    pattern = r'^\s*([a-z]\w+)\b.*?// ([\dA-Fa-f]+): ((?:[0-9A-F]{8}\b ?)+)'
    for op, loc, words in re.findall(pattern, text, re.M):
        require(int(loc, 16) == end, 'instruction coverage')
        end += 4 * len(words.split())
        ops[op] += 1
    require(end == pc + len(code) and ops['s_endpgm'] == 1, 'incomplete kernel')
    # Each specialized position adds two reductions to the generic branches.
    reductions = {'fold257': 20, 'fold278': 20, 'dest285': 20, 'slots291': 22, 'batch298': 40,
                  'read299': 20, 'iq299': 20, 'fold307': 20, 'both307': 20}.get(label, 0)
    for control in ('SWAP,16', 'row_ror:8', 'row_shl:4', 'quad_perm:[2,3,0,1]', 'quad_perm:[1,0,3,2]'):
        require(text.count(control) == reductions, 'unexpected lane control')
    require(text.count('row_mask:0xf bank_mask:0xf bound_ctrl:1') == 4 * reductions, 'DPP mask')

    def count(prefix):
        return sum(n for op, n in ops.items() if op.startswith(prefix))

    return dict(arm=label, code_bytes=len(code), instructions=sum(ops.values()), waits=ops['s_waitcnt'],
                nops=ops['s_nop'], bpermute=ops['ds_bpermute_b32'], swizzle=ops['ds_swizzle_b32'],
                dpp_add=ops['v_add_f32_dpp'], dpp_move=ops['v_mov_b32_dpp'], dots=ops['v_dot4_i32_i8'],
                perm=ops['v_perm_b32'], vector_loads=count(('global_load', 'flat_load')),
                lds_reads=count('ds_read'), lds_writes=count('ds_write'), barriers=ops['s_barrier'],
                vgpr=fields['vgpr_count'], sgpr=fields['sgpr_count'], fixed_lds=fields['group_segment_fixed_size'],
                private_bytes=fields['private_segment_fixed_size'],
                spills=fields['vgpr_spill_count'] + fields['sgpr_spill_count'], sha256=sha256(code).hexdigest())


def compare(tool, first, second, *, label='fold257', offsets=(504, 153), target_sgpr=None, target=TARGET,
            target_vgpr=None, baseline='base', target_lds=None):
    host, images, tables = [], [], []
    for co in (first, second):
        obj = co.with_suffix('.o')
        require('AMDGCN_GFX906' in tool('llvm-readobj', '-h', co) and not tool('llvm-nm', '-u', co).strip(),
                'unresolved or wrong device')
        require(target in tool('llvm-nm', obj) and 'elf64-x86-64' in tool('llvm-readobj', '-h', obj),
                'missing Linux HIP stub')
        stripped = obj.with_suffix('.stripped')
        tool('llvm-objcopy', '--update-section', '.hip_fatbin=' + os.devnull, obj, stripped)
        host.append(stripped.read_bytes())
        images.append(elf.image(tool, co, False, expected=887))
        tables.append(elf.constants(tool, co, expected=11))
    a, b = images
    require(host[0] == host[1] and tables[0] == tables[1], 'changed host or codebook')
    require(a.keys() == b.keys() and target in a, 'kernel inventory')
    addresses = {addr for addr, _ in tables[0].values()}
    relocations = []
    for name in a:
        left, right = a[name], b[name]
        meta, kd = left[2], elf.descriptor(left)
        if name == target:
            if target_lds is not None:
                # The first word of the HSA descriptor is the static LDS size.
                old, new = target_lds
                require(kd[:4] == old.to_bytes(4, 'little'), 'unexpected fixed LDS')
                kd = new.to_bytes(4, 'little') + kd[4:]
                meta, edits = re.subn(rf'^(    \.group_segment_fixed_size:\s+){old}$', rf'\g<1>{new}',
                                      meta, flags=re.M)
                require(edits == 1, 'unexpected LDS metadata')
            for kind, change in [('sgpr', target_sgpr), ('vgpr', target_vgpr)]:
                if change is not None:
                    old, new = change
                    meta, edits = re.subn(rf'^(    \.{kind}_count:\s+){old}$', rf'\g<1>{new}', meta, flags=re.M)
                    require(edits == 1, 'unexpected ' + kind + ' count')
            if target_vgpr and (target_vgpr[0]-1)//4 != (target_vgpr[1]-1)//4:
                # On gfx906 the low six bits of COMPUTE_PGM_RSRC1 encode
                # VGPR groups of four minus one. Check every other bit.
                before, after = ((n-1)//4 for n in target_vgpr)
                require(kd[48] & 63 == before and 0 <= after < 64, 'VGPR allocation')
                kd = kd[:48] + bytes([(kd[48] & 192) | after]) + kd[49:]
        require(left[1][0] == right[1][0] and kd == elf.descriptor(right) and meta == right[2],
                'descriptor or launch metadata changed')
        if name != target:
            relocations.append(elf.unchanged(left[0], right[0], addresses))
    require((sum(relocations), sum(bool(r) for r in relocations)) == offsets, 'unexpected table references')
    print(f'PASS  same Linux host and tables, 886 unaffected kernels, {offsets[0]} PC offsets checked')
    return [stats(tool, first, a[target], baseline, target=target),
            stats(tool, second, b[target], label, target=target)]


def validate(data):
    rows = list(csv.DictReader(io.StringIO(data)))
    require([r['arm'] for r in rows] == ['base', 'fold257'], 'expected one pair')
    shared = dict(dots=480, perm=576, vector_loads=74, lds_reads=151, barriers=3, vgpr=79, sgpr=60,
                  fixed_lds=1024, private_bytes=0, spills=0)
    small = dict(code_bytes=25980, instructions=4060, waits=288, nops=17, bpermute=90, swizzle=20,
                 dpp_add=60, dpp_move=20, lds_writes=21)
    large = dict(code_bytes=26924, instructions=4294, waits=367, nops=13, bpermute=190, swizzle=0,
                 dpp_add=0, dpp_move=0, lds_writes=18)
    for row, counts in zip(rows, (large, small)):
        require({k: int(v) for k, v in row.items() if k not in ('arm', 'sha256')} == {**shared, **counts},
                'fold257 instruction or resource drift')
        require(re.fullmatch(r'[0-9a-f]{64}', row['sha256']), 'invalid code digest')
    require(rows[0]['sha256'] != rows[1]['sha256'], 'same body')


def encode(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    validate(out.getvalue())
    return out.getvalue()


def cli(description, validate_table, restore, replay, rebuild):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--strata', type=Path, help='local Git checkout containing the pinned Strata commit')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--inputs', type=Path, help='cached Linux and ROCm headers for offline builds')
    parser.add_argument('--clang', default='clang++')
    args = parser.parse_args()
    validate_table()
    if not args.strata:
        require(not args.inputs and not args.sanitize, 'supply --strata for builds')
        print('PASS  Qwen 4 mode-8 reduction table')
        return
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        work = tmp / 'repo'
        work.mkdir()
        cc = Path(shutil.which(args.clang) or args.clang).resolve()
        env = staged.environment(tmp, cc)
        env['GIT_CEILING_DIRECTORIES'] = str(tmp)
        base, trial, apply = restore(work, args.strata.resolve(), env)
        replay(work, base, trial, args.sanitize)
        if args.inputs:
            rebuild(tmp, work, env, cc, args.inputs.resolve(), apply)


def rebuild(tmp, work, env, cc, inputs, apply):
    csv_text = encode(build(tmp, work, env, cc, inputs, apply))
    require(csv_text == TABLE.read_text(), 'published fold257 table differs')
    print('PASS  gfx906 gate/up, full object pair reproduced')


def main():
    cli(__doc__, lambda: validate(TABLE.read_text()), restore, replay, rebuild)


if __name__ == '__main__':
    main()
