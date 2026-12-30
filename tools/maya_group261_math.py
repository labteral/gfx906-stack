#!/usr/bin/env python3
"""Execute the pinned grouping kernels with lockstep CPU collectives. No GPU or model."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_cpu_offline import public_tree
from maya_hip_build import build_env
from maya_prepare import HERE, TRIALS, overlay, require
from maya_q6 import function, part


def declaration(text, start):
    return part(text, start, ';') + ';'


def extract(work, maya):
    env = build_env(work)
    env.update(GIT_CEILING_DIRECTORIES=str(work), GIT_NO_REPLACE_OBJECTS='1')
    path, ds = public_tree(work, maya, env, True)
    project = work / 'maya'
    original = path.read_bytes()
    glm = (project / 'include/maya/kernels/glm_fast.hpp').read_text()
    gf = (project / 'src/kernels/cuda/glm_fast.cu').read_text()
    spec = TRIALS['group261']
    overlay(work, spec)
    model = path.read_text()
    overlay(work, spec, reverse=True)
    require(path.read_bytes() == original, 'grouping patch reversal')
    site = part(model, 'pcie::stream_fetch_win(ln_pull', 'if (mi == 0) st.experts')
    pos = 0
    for marker in ('d.plan_ptr, T, LD.blocks, s)', 'graphs::Dyn dyn;', 'mw.plan_ptr = d.plan_ptr;',
                   'mw.T = T;', 'mw.k = l.k_exp;', 'mw.grp_ptr = d.grp_ptr;', 'mw.grp_start = d.grp_start;',
                   'mw.grp_ent = d.grp_ent;', 'mw.n_groups = d.n_groups;', 'if (eligible261)', 'if (mode261 == 1)',
                   'raw_launch(group261_kernel, dim3(1), dim3(64), 0, s, mw);', 'CK(cudaGetLastError());',
                   'gf::moe_win_group(mw, s, true);', 'gf::moe_win_group(mw, s);', 'wa.grp_ptr = d.grp_ptr;',
                   'wa.grp_start = d.grp_start;', 'wa.grp_ent = d.grp_ent;', 'wa.n_groups = d.n_groups;',
                   'gg::win_experts(wa, s)'):
        pos = site.index(marker, pos) + len(marker)
    require('bool par = false' in declaration(glm, 'void moe_win_group(') and
            'glmf_launch_hook(kp, 1, par ? kWinEnt : 32' in gf and
            'moe_win_group_par_kernel<<<1, kWinEnt, 0, s>>>(w);' in gf and
            'moe_win_group_kernel<<<1, 32, 0, s>>>(w);' in gf and
            'graphs::hook(' in function((ds / 'ds4_pdl.cuh').read_text(), 'inline void raw_launch('),
            'launch shape or journal changed')
    (work / 'eligible261.inc').write_text(declaration(site, 'const bool eligible261 =') + '\n')
    code = '\n'.join((
        'namespace gg {', declaration((ds / 'ds4_gguf.cuh').read_text(), 'constexpr int kFmtMXFP4'), '}',
        'namespace gf {', function(glm, 'struct MoeWin {') + ';',
        declaration(glm, 'constexpr int kMaxMvCols'), declaration(glm, 'constexpr int kMaxWinTokens'),
        declaration(gf, 'constexpr int kWinEnt = kMaxWinTokens'),
        function(gf, '__global__ void moe_win_group_kernel('),
        function(gf, '__global__ void __launch_bounds__(kWinEnt) moe_win_group_par_kernel('), '}',
        function(model, 'int select261('), function(model, '__global__ void group261_kernel(')))
    require(code.count('__global__ void') == 3 and code.count('return;') == 1, 'unexpected kernel exits')
    return code.replace('__global__ void', 'Lane').replace('return;', 'co_return;')


def test(work, opt):
    code = extract(work, opt.maya)
    cxx = shlex.split(os.environ.get('CXX', 'c++'))
    flags = ['-std=c++20', '-O2', '-I', work]
    if opt.sanitize:
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    needle = '((unsigned long long)hi << 32)'
    require(code.count(needle) == 1, 'pointer comparison site')
    for negative in (False, True):
        # Drop the top bit while keeping the kernel convergent. This should
        # wrongly join two distinct groups.
        altered = code.replace(needle, '((unsigned long long)(hi & 0x7fffffffu) << 32)')
        altered = altered.replace('bool same = p ==', 'bool same = (p & 0x7fffffffffffffffull) ==')
        (work / 'group261.inc').write_text(altered if negative else code)
        exe = work / 'check'
        sp.run([*cxx, *flags, HERE / 'maya_group261.cpp', '-o', exe], cwd=work, check=True)
        result = sp.run([exe], cwd=work, stderr=sp.PIPE, text=True)
        if negative:
            require(result.returncode == 2 and result.stderr == 'group261: wave tables\n',
                    'high-bit mutation was not rejected by table check')
        else:
            require(result.returncode == 0, result.stderr or 'group261 simulation failed')
            if opt.trace:
                from maya_group261_counts import replay, load
                plans = bytearray()
                rows = replay(opt.trace, plans)
                require(rows == load(), 'replay changed')
                totals = [sum(r[k] for r in rows) for k in ('visits','groups','picks')]
                observed = sp.check_output([exe, '--pipe'], cwd=work, input=plans)
                require(list(map(int,observed.split())) == totals, 'incomplete grouping replay')
                print('PASS  group261 held visits, groups, entries:', *totals)
    print('PASS  group261 launch guards, exact reversal and high-bit mutation rejected')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--trace', type=Path, help='optional private trace for in-memory ordinal replay')
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        test(Path(folder).resolve(), args)
