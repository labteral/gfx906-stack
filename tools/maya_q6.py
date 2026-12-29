"""Reproduce the packed Q6_K tests with a pinned local Maya Git repo. No GPU."""
import argparse
import hashlib
import os
import shlex
import subprocess as sp
import tempfile
from pathlib import Path

from maya_anchor135 import HERE, require
from maya_cpu_offline import public_tree

PATCH = HERE / 'maya-q6-140.patch'
FILES = {
    'ds4_iq.cu': '90b81ef44e8b96693765a1a4834f42efe34e3090926600ed4a70ae8f539396dc',
    'ds4_iq.cuh': '435609c02e22dc4d7fbafbba53121236036b5c14f3826cb8d5a7bfd907a6fa65',
    'ds4_q6k.cuh': 'ffaad9434647dad468a62389c8bae78efc204dce6cddfde19a2d49eb964e4772',
}


def part(text, start, end):
    pos = text.index(start)
    return text[pos:text.index(end, pos + len(start))]


def function(text, start):
    return part(text, start, '\n}') + '\n}\n'


def branches(src, name):
    # Compile both Q6_K arms of the original multi-format templates. Exclude all
    # unrelated quantizers, which require tables and functions from other units.
    template = 'template <int T, bool CT = false>' if name == 'decode' else 'template <int T>'
    body = function(src, template + '\n__device__ __forceinline__ void ' + name + '(')
    head = body[:body.index('    if constexpr')]
    selected = part(body, '    } else if constexpr (T == kQ6Packed140)', '    } else if constexpr (T == kQ8_0)')
    return head + selected.replace('} else if constexpr', 'if constexpr', 1) + '    }\n}\n'


def slices(src, header):
    common = [
        part(header, 'constexpr int kQ8_0 =', '/// The routed experts'),
        part(header, 'struct MvJob {', 'bool mv(const MvJob'),
        part(src, 'constexpr int kMaxJobs =', '// A Q8_0 block'),
        part(src, 'constexpr int kWarps =', '// ----------'),
        'template <int T> struct Ty;\ntemplate <int T> constexpr int kQK = 256;\n',
        part(src, 'template <> struct Ty<kQ6_K>', 'template <> struct Ty<kQ8_0>'),
        part(src, 'struct Sub {', '// IQ1_S / IQ1_M: a sub-block'),
        branches(src, 'decode'), branches(src, 'deq8'),
        part(src, '__device__ __forceinline__ float fadd_no_fma(', '__device__ __forceinline__ float fma_no_contract('),
        'constexpr int kMinMV = -1;\n',
        '__device__ __forceinline__ float min_bar(float v) { return v; }\n',
        part(src, 'template <int T, int MF = -1>\n__device__ __forceinline__ float sub_dot(',
             '// values [8 p, 8 p + 8)'),
        '#ifdef __HIP_DEVICE_COMPILE__\n',
        part(src, '__device__ __forceinline__ float hip_xor16(', '\n#endif'),
        function(src, '__device__ __forceinline__ float warp_sum('),
        function(src, 'template <int RW>\n__device__ __forceinline__ float lanes_sum('),
        '#endif\n',
        '__device__ void decode_q8_wide(const uint8_t*, int, Sub&);\n',
        function(src, 'template <int T, int NC, bool WIDE = false>\n__global__ void __launch_bounds__(kThreads) mv_kernel('),
        function(src, 'template <int T, int NC, int R, bool WIDE = false, bool HOLD = (NC >= 8)>\n'),
        function(src, 'template <int NC, int T>\n__global__ void __launch_bounds__(kThreads, 3) mv_q6k_lpr8_kernel'),
    ]
    return '\n'.join(common)


def prepare(tmp, maya, env):
    model, folder = public_tree(tmp, maya, env, False)
    paths = [model] + [folder / p for p in FILES]
    original = {p.name: p.read_bytes() for p in paths}
    for name, sha in FILES.items():
        require(hashlib.sha256(original[name]).hexdigest() == sha, name)
    git = ['git', 'apply', '--no-index', '--whitespace=error']
    sp.run([*git, PATCH], cwd=folder.parent.parent, env=env, check=True)
    src, header = [(folder / p).read_text() for p in ('ds4_iq.cu', 'ds4_iq.cuh')]
    host = model.read_text()
    ref = original['ds4_q6k.cuh'].decode()
    harness = (part(host, '    static void pack_q6_140(', '#endif') +
               function(ref, 'inline float q5k_f16_host(') + function(ref, 'inline void q6k_values('))
    require('pack_q6_140(w.data(), w.size(), (uintptr_t) dp);' in host and
            'packed140 ? gg::iq::kQ6Packed140' in host, 'missing staging conversion')
    require(src.count('DS4_IQ_PACKED140(F)') == 3 and
            't != kQ6Packed140 && t != kQ6_K' in src, 'packed type dispatch')
    require(src.count('mv_q6k_lpr8_kernel<') == src.count(', T>, g8, kThreads') == 5, '8-lane dispatch')
    (tmp / 'reference.inc').write_text(harness)
    (tmp / 'kernels.inc').write_text(slices(src, header))
    sp.run([*git, '-R', PATCH], cwd=folder.parent.parent, env=env, check=True)
    require(all(p.read_bytes() == original[p.name] for p in paths), 'patch round trip')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path)
    parser.add_argument('--sanitize', action='store_true')
    opt = parser.parse_args()
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GIT_', 'MAYA_', 'DS4_'))}
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d).resolve()
        prepare(tmp, opt.maya.resolve(), env)
        cmd = shlex.split(os.environ.get('CXX', 'c++'))
        flags = ['-std=c++20', '-O2', '-fno-fast-math', '-ffp-contract=off']
        if opt.sanitize:
            flags += ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all']
        sp.run([*cmd, *flags, '-I', tmp, HERE/'maya_q6.cpp', '-o', tmp/'cpu'], check=True, env=env)
        sp.run([tmp/'cpu'], check=True, env=env)


if __name__ == '__main__':
    main()
