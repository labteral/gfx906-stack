#!/usr/bin/env python3
"""Check rank131 + #140 + #158 in a disposable tree, or validate one stderr capture.

--maya LOCAL_GIT runs the CPU upload simulation. Optional --headers reads the
three pinned GGUF prefixes and --inputs enables HIP syntax checks. No downloads.
--log FILE --scope wo_b|wq_b requires all 40 uploads. off checks absence only.
Markers contain layer, K, N and bytes. They do not prove kernel execution.
"""
import argparse
import ast
import csv
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_anchor135 import HERE, require
from maya_cpu_offline import public_tree
from maya_hip_build import build_env, headers, hip_flags
from maya_ne143 import ARCH
from maya_q6 import PATCH as Q6, function, part
from maya_q6_inventory import OUT, inventory

PATCH = HERE / 'maya-scope158.patch'
FLAG = 'DS4_TEST_Q6140'
SCOPE = FLAG + '_SCOPE'
ROLES = {'wo_b': ('attn_output_b', 8192, 5120), 'wq_b': ('attn_q_b', 1280, 32768)}
COUNT, TOTAL = 40, 1376256000


def coverage(lines, scope, marker='scope158'):
    expected = set()
    if scope != 'off':
        _, k, n = ROLES[scope]
        for layer in range(COUNT):
            expected.add(f'{marker} {layer} {k} {n} {TOTAL//COUNT}\n'.encode())
    for line in lines:
        if any(tag in line for tag in (b'scope158', b'row162', b'row165')):
            require(line in expected, 'malformed, duplicate or unexpected projection marker')
            expected.remove(line)
    require(not expected, f'missing {len(expected)} projection markers')


def mapping(root, source, folder):
    pack = (root / 'tools/ds4/pack_gguf.py').read_text()
    table = ast.literal_eval(part(pack, 'LAYER = {', '\nGLOBAL =').split('=', 1)[1].strip())
    with OUT.open() as f:
        rows = list(csv.reader(f))[1:]
    if folder:
        require(folder.is_dir(), 'need a local GGUF header directory')
        require(rows == [list(map(str, r)) for r in inventory(folder)], 'header inventory changed')
        print('PASS three pinned header hashes and 1,042 descriptors', flush=True)
    require('ck = "layers.%s.%s" % (m.group(1), LAYER[m.group(2)])' in pack and
            'shape = list(reversed(dims))' in pack and 'pk.get(pre + ".weight")' in source and
            'const std::string A = P + "attn.";' in source and
            '"layers." + std::to_string(il) + "."' in source, 'loader name mapping')
    for role, (key, k, n) in ROLES.items():
        name = key + '.weight'
        require(table[name] == 'attn.' + role + '.weight', 'unexpected pack mapping')
        cols = 'true' if role == 'wq_b' else 'false'
        require(f'mat(d, A + "{role}", l.{role}, err, &sp, ha, na, {cols})' in source, 'loader role')
        blocks = k//256 * n * COUNT
        require(blocks*210 == TOTAL and
                [f'blk.*.{name}', *map(str, (k, n, COUNT, blocks, TOTAL)), 'dense'] in rows, 'wrong inventory')
    require(table['indexer.attn_q_b.weight'] == 'attn.indexer.wq_b.weight', 'indexer mapping')


def fixture(tmp, ds, before, src, cxx, env):
    # Extract the real packer, allocation through publication, and the copy error macro.
    # Only the applicable final part of mat_bf16 runs. Earlier conversion/slicing is simulated.
    def tail(text):
        body = part(text, '    bool mat_bf16(', '    // (MAYA_DS4_DENSE_REQ) the ggml type')
        return body[body.rindex('        uint8_t* dp = nullptr;'):]

    orig, code = tail(before), tail(src)
    require(before.replace(orig, '') == src.replace(code, ''), 'change outside upload')
    ex = (tmp / 'maya/include/maya/kernels/exl3.hpp').read_text()
    gg, iq = [(ds / name).read_text() for name in ('ds4_gguf.cuh', 'ds4_iq.cuh')]
    types = [
        part(src, '#define CK(call)', 'namespace {'), function(src, 'struct Tensor {') + ';',
        part(src, 'struct Geo {', '    void from(const Pack& p)') + '};',
        'struct Pack { bool gguf; std::map<std::string, Tensor> t;',
        part(src, '    const Tensor* get(', '    bool read_at('), '};',
        'namespace x3 {', function(ex, 'struct Mat {') + ';', '}',
        'namespace gg {', part(gg, 'constexpr int kFmtBF16', '/// Bytes of an MXFP4 row'),
        'namespace iq {', part(iq, 'constexpr int kQ8_0', '/// The routed experts'),
        'int block_bytes(int t) { return t == 13 ? 176 : 210; } } }',
        part(src, '    static void pack_q6_140(', '#endif')]
    (tmp / 'types.inc').write_text('\n'.join(types))

    def pp(body, flags):
        return sp.check_output([*cxx, '-E', '-P', '-x', 'c++', *['-D'+f for f in flags], '-'],
                               input=body, text=True, env=env, cwd=tmp)

    hip = ['MAYA_USE_HIP=1', 'MAYA_HIP_WAVE64=1']
    arch = 'MAYA_HIP_ARCHS="gfx906"'
    on = [FLAG+'=1']
    off = pp(orig, hip+[arch])
    for flags in ([], [FLAG+'=0'], [FLAG+'=2']):
        require(pp(code, hip+[arch]+flags).split() == off.split(), 'disabled loader changed')
    variants = dict(trial=on+hip+[arch], other=on+hip+['MAYA_HIP_ARCHS="gfx908"'],
                    mixed=on+hip+['MAYA_HIP_ARCHS="gfx906,gfx908"'],
                    nonhip=on+hip[1:]+[arch], wave32=on+hip[:1]+[arch])
    bodies = {'off': off, **{name: pp(code, flags) for name, flags in variants.items()}}
    stride = part(src, '        auto bytes_out =', '        // MAYA_DS4_DENSE_REQ=')
    with (tmp / 'upload.inc').open('w') as f:
        for name, body in bodies.items():
            f.write('bool '+name+'(x3::Mat& m, const Tensor& t) {\n'+stride+body+'\n')


def check_cpu(tmp, ds, before, src, env, sanitize):
    cxx = [*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++20', '-O2', '-Werror=format']
    fixture(tmp, ds, before, src, cxx, env)
    if sanitize:
        cxx += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    exe = tmp / 'probe'
    sp.run([*cxx, '-I', tmp, HERE / 'maya_scope158.cpp', '-o', exe], cwd=tmp, env=env, check=True)
    cases = [(v, role) for v in (None, '', '0', '01', '11', '1 ', 'true', '1') for role in ROLES]
    cases += [('1', v) for v in (None, '', 'all', 'wo_a', 'WO_B', 'wo_b ', 'wq_b,wo_b', 'indexer.wq_b')]
    total = rejected = 0
    for value, role in cases:
        settings = {k: v for k, v in ((FLAG, value), (SCOPE, role)) if v is not None}
        want = role if value == '1' and role in ROLES else 'off'
        proc = sp.run([exe, want], cwd=tmp, env={**env, **settings}, capture_output=True)
        if proc.returncode:
            sys.stderr.buffer.write(proc.stderr)
            raise ValueError('CPU fixture failed')
        lines = proc.stderr.splitlines(keepends=True)
        coverage(lines, want)
        require(len(lines) == (0 if want == 'off' else COUNT), 'unexpected diagnostics')
        checked = int(proc.stdout)
        require(checked == 2*COUNT + (54 if want != 'off' else 0), 'fixture coverage')
        total += checked
        if want != 'off':
            print(f'PASS {want} layers={COUNT} bytes={TOTAL}', flush=True)
            wrong = b'scope158 0 1280 32768 34406400\n' if want == 'wo_b' else b'scope158 0 8192 5120 34406400\n'
            for bad in (lines[:-1], lines+[lines[0]], lines[1:]+[lines[1]], lines+[b'scope158 ?\n'],
                        [wrong]+lines[1:], lines[:-1]+[lines[-1].rstrip()],
                        [lines[0].replace(b'34406400', b'34406401')]+lines[1:]):
                try:
                    coverage(bad, want)
                except ValueError:
                    rejected += 1
                    continue
                raise ValueError('accepted invalid marker coverage')
    print(f'PASS {total} simulated uploads across {len(cases)} settings, {rejected} invalid captures rejected', flush=True)


def verify(opt, tmp):
    env = build_env(tmp)
    env.update(GIT_OPTIONAL_LOCKS='0', GIT_NO_REPLACE_OBJECTS='1', GIT_CEILING_DIRECTORIES=str(tmp.parent),
               CLANG_MODULE_CACHE_PATH=str(tmp / 'cache'), SOURCE_DATE_EPOCH='1')
    model, ds = public_tree(tmp, opt.maya, env, True)
    root = tmp / 'maya'

    def apply(patch, *flags):
        sp.run(['git', 'apply', '--no-index', '--whitespace=error', *flags, patch],
               cwd=root, env=env, check=True)

    def snapshot():
        return {p.name: p.read_bytes() for p in ds.iterdir() if p.is_file()}

    clean = snapshot()
    apply(Q6)
    base = snapshot()
    apply(PATCH)
    require(snapshot() == {**base, model.name: model.read_bytes()}, 'unexpected ds4 change')
    src = model.read_text()
    mapping(root, src, opt.headers)
    check_cpu(tmp, ds, base[model.name].decode(), src, env, opt.sanitize)
    if opt.inputs:
        require(opt.inputs.is_dir(), 'need a local HIP input directory')
        hip, _ = hip_flags(opt.clang, headers(tmp, opt.inputs, env), ARCH)
        for value in (0, 1):
            sp.run([*hip, f'-D{FLAG}={value}', '-Werror=format', '-fsyntax-only', 'src/ds4/ds4_model.cu'],
                   cwd=root, env=env, check=True)
        print('PASS HIP host and gfx906 model syntax, off and on', flush=True)
    apply(PATCH, '-R')
    require(snapshot() == base, 'scope158 reversal')
    apply(Q6, '-R')
    require(snapshot() == clean, 'Q6140 reversal')
    print('PASS original packer and kernels unchanged, both reversals exact')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--maya', type=Path)
    source.add_argument('--log', type=Path)
    parser.add_argument('--scope', choices=['off', *ROLES])
    parser.add_argument('--headers', type=Path, help='local directory containing 1.hdr, 2.hdr and 3.hdr')
    parser.add_argument('--inputs', type=Path, help='local HIP package directory')
    parser.add_argument('--clang', default='clang++')
    parser.add_argument('--sanitize', action='store_true')
    opt = parser.parse_args()
    if opt.log:
        require(opt.scope and not (opt.inputs or opt.headers or opt.sanitize), 'use --log FILE --scope ROLE')
        try:
            with opt.log.open('rb') as f:
                coverage(f, opt.scope)
        except OSError:
            parser.error('cannot read process log')
        except ValueError as exc:
            parser.error(str(exc))
        print('PASS no scope158 markers' if opt.scope == 'off' else f'PASS {opt.scope} layers={COUNT} bytes={TOTAL}')
    else:
        require(not opt.scope, '--scope needs --log')
        require(not Path(tempfile.gettempdir()).resolve().is_relative_to(HERE.parent), 'set TMPDIR outside checkout')
        with tempfile.TemporaryDirectory(prefix='scope158-') as name:
            verify(opt, Path(name).resolve())


if __name__ == '__main__':
    main()
