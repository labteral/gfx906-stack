#!/usr/bin/env python3
"""CPU-only NE143 regression on pinned, unpatched Maya. No HIP compiler or device.

Run with --maya /path/to/local/git [--sanitize]. The draft only changes launch
selection. Instantiate the arithmetic directly and observe inputs to lanes_sum.
The host supplies the codebooks and serializes the shared entry loads. This
does not exercise selectors, synchronization, reductions or device rounding.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from maya_anchor135 import HERE, PIN, blob, require

FILES = {
    'src/ds4/ds4_iq.cu': '90b81ef44e8b96693765a1a4834f42efe34e3090926600ed4a70ae8f539396dc',
    'src/ds4/ds4_iq.cuh': '435609c02e22dc4d7fbafbba53121236036b5c14f3826cb8d5a7bfd907a6fa65',
    'src/ds4/ds4_iq1_codes.hpp': '51c977f211bd8872c81002149f82f2396fcb507bb6ddc6478245311158bf8efb',
    'third_party/ggml/ggml-common.h': '0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c',
}


def part(text, start, end):
    pos = text.index(start)
    return text[pos:text.index(end, pos + len(start))]


def function(text, start):
    return part(text, start, '\n}') + '\n}\n'


def kernel(src, name):
    # Keep both complete kernels, including group(), NE masking and the PAIR
    # merge. Give each serial lane the table and all entries before it starts.
    pos = src.index('__global__ void __launch_bounds__(kThreads) ' + name + '(')
    body = function(src[src.rindex('template <int T, int NE,', 0, pos):], 'template <int T, int NE,')
    for old, new in (
        ('__shared__ __align__(16) uint32_t tab[kTabW<T, CT>];', 'const uint32_t* tab = nullptr;'),
        ('if ((int) threadIdx.x < ne)', 'for (Dim threadIdx{}; threadIdx.x < ne; ++threadIdx.x)'),
    ):
        require(body.count(old) == 1, f'unexpected {name} setup')
        body = body.replace(old, new)
    require(body.count('for (int kb = lane; kb < nsb; kb += LPR)') == 1 and
            'if (PAIR && odd)' in body and 'lanes_sum<RW>' in body, name)
    return body


def slices(src, header, ggml):
    # Keep the actual IQ2_XXS and IQ1_S branches. Other formats require
    # unrelated device helpers. Include the GPU IQ1 grid alongside the CPU grid.
    decode = 'template <int T, bool CT = false>\n__device__ __forceinline__ void decode('
    iq2 = part(src, '    } else if constexpr (T == kIQ2_XXS)', '    } else if constexpr (T == kIQ2_XS)')
    iq1 = part(src, '    } else if constexpr (T == kIQ1_S || T == kIQ1_M)', '    } else if constexpr (T == kQ6_K)')
    return '\n'.join([
        part(ggml, 'GGML_TABLE_BEGIN(uint32_t, iq1s_grid_gpu,', 'GGML_TABLE_END()') + 'GGML_TABLE_END()',
        part(header, 'constexpr int kQ2_K =', '/// Whether the routed experts'),
        part(header, 'struct Args {', '// Keep Args free'),
        part(src, 'constexpr int kWarps =', "// the type's codebook"),
        part(src, '__device__ __forceinline__ uint32_t ld2(', '__device__ __forceinline__ int2 tab16('),
        function(src, '__device__ __forceinline__ float iq1m_d('),
        part(src, 'struct Sub {', decode),
        part(src, decode, '    if constexpr (T == kMXFP4)') +
        iq2.replace('} else if constexpr', 'if constexpr', 1) + iq1 + '    }\n}\n',
        part(src, '__device__ __forceinline__ float fadd_no_fma(', '// Q6_K unsigned-weight'),
        part(src, 'template <int EPI>\nconstexpr bool kBoth', 'template <int EPI>\n__device__'),
        part(src, 'template <int EPI>\nconstexpr int kRole0', '// ------'),
        part(src, 'constexpr int kGuRW =', "// A block's rows in RP"),
        part(src, 'template <int T, bool PS>\nconstexpr bool kCodes', 'template <int T, bool CT>'),
        function(src, '__device__ __forceinline__ int live_groups('),
        kernel(src, 'gate_up_kernel'), kernel(src, 'down_kernel'),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', required=True, type=Path, help='local Maya Git repository containing ' + PIN)
    parser.add_argument('--sanitize', action='store_true', help='enable ASan and UBSan')
    opt = parser.parse_args()
    require(not Path(tempfile.gettempdir()).resolve().is_relative_to(HERE.parent), 'set TMPDIR outside checkout')
    with tempfile.TemporaryDirectory(prefix='maya-ne143-') as directory:
        tmp = Path(directory).resolve()
        # blob() runs git in this process's environment. Disable lazy fetch too.
        for key in list(os.environ):
            if key.startswith(('GIT_', 'DS4_', 'MAYA_')):
                del os.environ[key]
        os.environ.update(GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1', GIT_CONFIG_GLOBAL=os.devnull,
                          GIT_CONFIG_NOSYSTEM='1', TMPDIR=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp / 'cache'))
        for path, digest in FILES.items():
            raw = blob(opt.maya.resolve(), path)
            require(hashlib.sha256(raw).hexdigest() == digest, f'unexpected {path} at {PIN}')
            (tmp / Path(path).name).write_bytes(raw)
        names = ('ds4_iq.cu', 'ds4_iq.cuh', 'ggml-common.h')
        (tmp / 'kernels.inc').write_text(slices(*[(tmp / name).read_text() for name in names]))
        cxx = shlex.split(os.environ.get('CXX', 'c++'))
        flags = ['-std=c++20', '-O2', '-fno-fast-math', '-ffp-contract=off']
        if opt.sanitize:
            flags += ['-O1', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
        subprocess.run([*cxx, *flags, '-I', tmp, HERE / 'maya_ne143_math.cpp', '-o', 'cpu'], check=True, cwd=tmp)
        subprocess.run([tmp / 'cpu'], check=True, cwd=tmp)


if __name__ == '__main__':
    main()
