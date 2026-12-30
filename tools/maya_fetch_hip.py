"""Audit the PCIe copy in the complete ds4_model.cu for gfx906 with pinned HIP inputs."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

from maya_anchor135 import HERE, blob, require
from maya_cpu_offline import public_tree, slice_code
from maya_fetch_isa import HEADER, SHA, TARGET, MODES, measure
from maya_hip_build import build_env, headers, hip_flags

OUT = HERE.parent / 'docs/data/maya-fetch-hip.csv'
WIDTHS = (2, 3, 4, 5, 6, 8)
LAST = '            const size_t last = 2 * step + blockDim.x - 1;'


def coverage(width, size):
    """Fraction of vectors in complete groups at the 60-CU launch geometry."""
    stride = 60 * 256
    n = (size + 15) // 16
    grouped = 0
    for block in range(60):
        base = block * 256
        while base + (width - 1) * stride + 255 < n:
            grouped += 256 * width
            base += width * stride
    return grouped / n


def specialize(header, width):
    """Only for the compiler sweep. The shipped patch is the three-read case."""
    require(width in WIDTHS and header.count(LAST) == 1, 'triplet loop')
    if width == 3:
        return header
    start = header.index('                const Vec141 a =')
    end = header.index('            }\n', start)
    indices = ['j', 'j + step'] + [f'j + {i} * step' for i in range(2, width)]
    body = ''.join(f'                const Vec141 x{i} = in[{j}];\n' for i, j in enumerate(indices))
    body += ''.join(f'                out[{j}] = x{i};\n' for i, j in enumerate(indices))
    return (header[:start] + body + header[end:]).replace(
        LAST, LAST.replace('2 * step', f'{width - 1} * step')).replace(
            'base += 3 * step', f'base += {width} * step')


def fetch_entry(path):
    asm = path.read_text()
    kernel, = re.findall(r'^(_Z\w+stream_fetch_kernel\w+):', asm, re.M)
    blocks = re.split(r'^  - \.args:', asm, flags=re.M)
    meta, = [b for b in blocks[1:] if re.search(r'^    \.name:\s+' + kernel + '$', b, re.M)]
    body = blocks[0].split(kernel + ':', 1)[1].split('; -- Begin function', 1)[0]
    target, = re.findall(r'^\s*\.amdgcn_target "([^"]+)"', asm, re.M)
    require(target.endswith('-' + TARGET), 'wrong feature bits')
    row = measure(target + '\n' + body + '\n' + meta)
    copies = re.findall(r'^\s*((?:flat|global)_(?:load|store)_dwordx4)\b', body, re.M)
    op, = {s.split('_')[0] for s in copies}
    return row, body, op


def analyze(path):
    row, body, op = fetch_entry(path)
    # Inspect the first full loop only. Tails may use a different wait threshold.
    loop = body[body.index(op + '_load_dwordx4'):].split(op + '_store_dwordx4', 1)[0]
    waits = re.findall(r'\bs_waitcnt\s+vmcnt\((\d+)\)', loop)
    require(waits and loop.count(op + '_load_dwordx4') == row['peak_loads'], 'unexpected main loop')
    return dict(**row, memory=op, first_store_vmcnt=int(waits[-1]))


def fetch_compiler(root, maya, inputs, clang, analyzer=analyze):
    """Compile the full model after each overlay and inspect its fetch entry."""
    from maya_prepare import patch
    env = build_env(root)
    cc = Path(shutil.which(clang) or clang).absolute()
    hip, _ = hip_flags(cc, headers(root, inputs, env), TARGET)
    public_tree(root, maya, env, True)
    patch(root, 'maya-rounds142.patch')

    def build(label, *flags, check=None):
        asm, obj = root / (label + '.s'), root / (label + '.o')
        sp.run([*hip, *flags, '-cuid=maya_linux_1', '--offload-device-only', '-S', 'src/ds4/ds4_model.cu',
                '-o', asm], cwd=root / 'maya', env=env, check=True)
        sp.run([cc.with_name('llvm-mc'), '-triple=amdgcn-amd-amdhsa', '-mcpu=gfx906', '-mattr=+sramecc,-xnack',
                '-filetype=obj', asm, '-o', obj], env=env, check=True)
        require(not sp.check_output([cc.with_name('llvm-nm'), '--undefined-only', obj], env=env).strip(),
                'unresolved model device symbol')
        src = asm.read_text()
        entry, = re.findall(r'^(_Z\w+stream_fetch_kernel\w+):', src, re.M)
        body = slice_code(src, entry + ':', '; -- Begin function')
        if check:
            check(body)
        record = analyzer(asm)
        require(record['group_segment_fixed_size'] == 704 and
                not any(record[k] for k in ('private_segment_fixed_size', 'vgpr_spill_count', 'sgpr_spill_count')),
                'unexpected scratch usage')
        print(label, record, file=sys.stderr)
        return obj.read_bytes()

    return build


def sweep(opt, tmp):
    env = build_env(tmp)
    cc = Path(shutil.which(opt.clang) or opt.clang).resolve()
    version = sp.check_output([cc, '--version'], env=env, text=True).splitlines()[0]
    root = headers(tmp, opt.inputs, env)
    hip, _ = hip_flags(cc, root, TARGET)
    _, ds = public_tree(tmp, opt.maya, env, True)
    project = ds.parent.parent
    path = project / HEADER
    original = path.read_bytes()
    require(hashlib.sha256(original).hexdigest() == SHA, 'unexpected PCIe header')

    def run(*cmd):
        return sp.check_output(cmd, cwd=project, env=env)

    def build(label, *flags):
        asm, obj = tmp / f'{label}.s', tmp / f'{label}.o'
        # Same translation unit across every build. The default CUID incorporates
        # the output path and otherwise changes a symbol even for identical code.
        run(*hip, *flags, '-cuid=ds4_model_hip_probe', '--offload-device-only', '-S', 'src/ds4/ds4_model.cu', '-o', asm)
        run(cc.with_name('llvm-mc'), '-triple=amdgcn-amd-amdhsa', '-mcpu=gfx906',
            '-mattr=+sramecc,-xnack', '-filetype=obj', asm, '-o', obj)
        require(not run(cc.with_name('llvm-nm'), '--undefined-only', obj).strip(), 'unresolved symbols')
        info = run(cc.with_name('llvm-readobj'), '--file-header', obj)
        require(all(v in info for v in (b'AMDGPU_HSA', b'AMDGCN_GFX906', b'SRAMECC_ON', b'XNACK_OFF')),
                'wrong device ELF')
        print('PASS  assembled', label, file=sys.stderr, flush=True)
        return dict(variant=label, compiler=version, **analyze(asm))

    for label, number, mode in MODES:
        if not number:
            yield build(label)
            continue
        patch = HERE / f'maya-pair{number}.patch'
        run('git', 'apply', '--no-index', '--whitespace=error', patch)
        yield build(label, f'-DDS4_TEST_PAIR{number}={mode}')
        run('git', 'apply', '--no-index', '-R', patch)
        require(path.read_bytes() == original, 'pair reversal')
    patch = HERE / 'maya-triple141.patch'
    run('git', 'apply', '--no-index', '--whitespace=error', patch)
    triple = path.read_text()
    build('disabled')
    require((tmp / 'control.o').read_bytes() == (tmp / 'disabled.o').read_bytes(), 'default object drift')
    for width in WIDTHS:
        path.write_text(specialize(triple, width))
        yield build(f'block{width}', '-DDS4_TEST_TRIPLE141=1')
    path.write_text(triple)
    run('git', 'apply', '--no-index', '-R', patch)
    require(path.read_bytes() == original, 'triple reversal')


def check(rows):
    require([r['variant'] for r in rows] == [m[0] for m in MODES] + [f'block{w}' for w in WIDTHS],
            'missing mode')
    require(len({r['compiler'] for r in rows}) == 1, 'mixed compilers')
    for r, width in zip(rows, (1, 2, 2, 2) + WIDTHS, strict=True):
        require(int(r['peak_loads']) == width, 'load grouping')
        require(int(r['group_segment_fixed_size']) == 704, 'shared storage')
        require(all(int(r[name]) == 0 for name in ('sgpr_spill_count', 'vgpr_spill_count',
                                                  'private_segment_fixed_size')), 'unexpected spills')
        require(0 < int(r['occupancy']) <= 10 and int(r['code_bytes']) > 0, 'invalid resources')
        require(r['memory'] == ('global' if r['variant'].startswith('block') else 'flat'), 'memory op')
        expected = width - 1 if r['memory'] == 'global' else 0
        require(int(r['first_store_vmcnt']) == expected, 'wait count')
    for size in (2304000, 3041280):
        require(round(coverage(3, size) * size) == size - 92160, 'triple coverage')


def host(opt, tmp):
    """Compile the typed copy loop, including address space casts, on a CPU."""
    original = blob(opt.maya, HEADER)
    require(hashlib.sha256(original).hexdigest() == SHA, 'unexpected PCIe header')
    path = tmp / HEADER
    path.parent.mkdir(parents=True)
    path.write_bytes(original)
    patch = HERE / 'maya-triple141.patch'
    sp.run(['git', 'apply', '--no-index', '--whitespace=error', patch], check=True, cwd=tmp)
    header = path.read_text()
    start = header.index('            using Vec141')
    end = header.index('#else', start)
    loop = header[start:end]
    require('3 * step' in loop and 'out[j + 2 * step] = c;' in loop, 'wrong body')
    flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all'] if opt.sanitize else []
    exe = tmp / 'copy'
    source = (HERE / 'maya_fetch_host.cpp').read_text()
    require(source.count('/* COPY */') == 1, 'host harness')
    sp.run([opt.clang, '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', *flags, '-x', 'c++',
            '-', '-o', exe], cwd=tmp, input=source.replace('/* COPY */', loop), text=True, check=True)
    sp.run([exe], cwd=tmp, check=True)
    sp.run(['git', 'apply', '--no-index', '-R', patch], check=True, cwd=tmp)
    require(path.read_bytes() == original, 'host reversal')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maya', type=Path)
    parser.add_argument('--clang', default='clang++')
    parser.add_argument('--sanitize', action='store_true', help='use ASan and UBSan with --host')
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--host', action='store_true', help='run the typed triple loop on CPU using Clang')
    sources.add_argument('--inputs', type=Path)
    sources.add_argument('--fetch', action='store_true')
    opt = parser.parse_args()
    require(not opt.sanitize or opt.host, '--sanitize requires --host')
    if opt.host:
        require(opt.maya, 'provide the pinned --maya repository')
        with tempfile.TemporaryDirectory() as name:
            host(opt, Path(name).resolve())
        return
    if not any((opt.maya, opt.inputs, opt.fetch)):
        with OUT.open() as f:
            check(list(csv.DictReader(f)))
        print('PASS  full HIP PCIe compiler table')
        return
    require(opt.maya and (opt.inputs or opt.fetch), 'supply --maya and --inputs or --fetch')
    with tempfile.TemporaryDirectory() as name:
        rows = list(sweep(opt, Path(name).resolve()))
    check(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
