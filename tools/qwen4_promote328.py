#!/usr/bin/env python3
"""Replay the Qwen4 adaptive refill paths on the CPU. Set PROMOTE328_SANITIZE=1 for ASan and UBSan."""
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import qwen4_diag as diag
import qwen4_windows322_check as writer
from qwen4_offline import between, require, run

PATCH = Path(__file__).with_suffix('.patch')
HDR = diag.EXPERT
SRC = Path('engine/src/core/expert_source.cpp')
GEN = writer.SOURCE
DMA = HDR.with_name('dma_batch.hpp')
EXTRA = {**writer.EXTRA, HDR: '11b3c64fbd9e2ac45a085e349f42b34754cfa55f',
         SRC: '9acdcb54a2299d7f4fdbedf50d140a0af10c0db0', DMA: '199cbe89770f42d78530317aedd6ad2a502d0be9'}


def function(text, sig):
    return between(text, sig, '\n}') + '\n}\n'


def extract(w):
    h, s, g, d = [(w / p).read_text() for p in (HDR, SRC, GEN, DMA)]
    # Keep the actual age and sequence policy, locking, publication and reuse.
    parts = [between(h, '    static constexpr uint64_t kStageAge', '    int fetch_threads_'),
             between(h, '    bool staged() const {', '\n'),
             between(s, '#define STAGE_PIN_DEFAULT', 'void FileExpertSource::StageBufFree::')]
    if 'void reserve_adapt_sources(' in h:
        parts.append(between(h, '    template<class Swaps>', '    /// After the GPU copies of every staged swap'))
    for sig in ('bool FileExpertSource::claim_stage(', 'bool FileExpertSource::fill_stage(',
                'void FileExpertSource::publish_stage(', 'const uint8_t* FileExpertSource::staged_blob(',
                'void FileExpertSource::begin_layer(', 'const uint8_t* FileExpertSource::blob_stable(',
                'const uint8_t* FileExpertSource::blob(', 'void FileExpertSource::note_async_read(',
                'void FileExpertSource::stage_free_events('):
        parts.append(function(s, sig))
    # No RAM complement in these cases. There are no RAM exchanges to rotate.
    parts.append(between(s, 'int64_t FileExpertSource::commit_exchanges() {', '    fs_hold_staged(true);')
                 + '    return n;\n}\n')
    body = '\n'.join(parts).replace('FileExpertSource::', '')
    body = body.replace('constexpr uint64_t kStagePinFloor', 'static constexpr uint64_t kStagePinFloor')
    # The out-of-line method takes its default argument from the class declaration.
    body = body.replace('bool claim_stage(int64_t key, size_t& v, bool& fill, bool ahead)',
                        between(h, 'bool claim_stage(int64_t', ';'))
    (w / 'source.inc').write_text(body)
    (w / 'dma.inc').write_text(function(d, 'inline int dma_batch_mode(') +
                               function(d, 'inline cudaError_t copy_blobs('))
    guard = (function(g, 'void check_adapt_event(') + function(g, 'bool adapt_event_ready(')
             if 'void check_adapt_event(' in g else '')
    (w / 'copy.inc').write_text(guard + function(g, 'cudaError_t adapt_copy_h2d('))
    # Copy both complete planner/submit and completion lambdas unchanged.
    mark = '// plan v0.3 P6: swaps in flight - (residency index, slot) admitted when adapt_ev has completed'
    _, serve, cli = g.split(mark)
    out = []
    for server, arm, end in [(True, serve, '        // 0.1.43 STRATA_ADAPT_OVERLAP=1'),
                             (False, cli, '        auto apply_pending =')]:
        out.append('if (serve) {\n' if server else 'else {\n')
        out.append(arm[:arm.index(end)])
        for label in ('        auto apply_pending = [&](bool wait)', '        auto adapt = [&](const std::vector<float>& usage_snap)'):
            out.append(between(arm, label, '\n        };') + '\n        };\n')
        out.append('exercise(adapt, apply_pending, pending);\n}\n')
    (w / 'driver.inc').write_text(''.join(out))


def scope(work, data):
    stat = run(work, ['git', 'apply', '--no-index', '--numstat', '-'], data=data, stage='adaptive patch scope')
    require(stat.decode().splitlines() == [f'16\t0\t{HDR}', f'24\t13\t{SRC}', f'26\t15\t{GEN}'],
            'unexpected adaptive patch scope')
    print('PASS  adaptive source reservations, eviction and landing events')


def build(work, env, cc, flags):
    for src, marker in ((SRC, b'file expert read fence'), (GEN, b'adaptive refill event')):
        obj = work / (src.stem + '.o')
        sp.run([cc, *flags, '-DSTRATA_HAVE_DFLASH2=1', '-DSTRATA_VERSION="0.1.80"',
                '-Wno-unused-value', '-Wno-deprecated-declarations', '-Werror', '-c', src, '-o', obj],
               cwd=work, env=env, check=True)
        data = obj.read_bytes()
        require(data[:6] == b'\x7fELF\x02\x01' and data[16:20] == b'\x01\x00\x3e\x00'
                and marker in data and b'hipEventQuery' in data, 'wrong HIP object')
        print('PASS  Linux x86-64 HIP', obj.name, flush=True)


def replay(work, env, trial):
    extract(work)
    compiler = shutil.which(os.environ.get('CXX', 'c++'), path=env['PATH'])
    require(compiler, 'native C++ compiler required')
    flags = ['-std=c++17', '-DSTRATA_HIP_GFX906=1', '-Wall', '-Wextra', '-Werror', '-pthread', '-I.']
    # Homebrew LLVM can provide a newer libc++ than the system linker selects.
    lib = Path(compiler).resolve().parent.parent / 'lib/c++'
    if sys.platform == 'darwin' and 'clang' in Path(compiler).name and (lib / 'libc++.dylib').is_file():
        flags.extend(['-L' + str(lib), '-Wl,-rpath,' + str(lib)])
    if os.environ.get('PROMOTE328_SANITIZE') == '1':
        flags += ['-O1', '-g', '-fno-omit-frame-pointer', '-fsanitize=address,undefined', '-fno-sanitize-recover=all']
    else:
        flags += ['-O2']
    exe = work / 'refill'
    for q4s in (False, True):
        options = ['-DSTRATA_HAVE_Q4S=1'] if q4s else []
        sp.run([compiler, *flags, *options, f'-DTRIAL={int(trial)}', PATCH.with_suffix('.cpp').resolve(),
                '-o', exe], cwd=work, env=env, check=True)
        for pin, batch in ((0, 0), (1, 0), (0, 1), (1, 1)):
            config = {**env, 'STRATA_STAGE_PIN': str(pin), 'STRATA_DMA_BATCH': str(batch)}
            r = sp.run([exe], cwd=work, env=config, text=True, capture_output=True, timeout=20)
            require(r.returncode == 0, f'adaptive replay failed pin={pin} batch={batch} {r.stderr[-800:]}')
            print(r.stdout.strip(), flush=True)


def exercise(work, env, data, cc, flags):
    def apply(delta, *args):
        run(work, ['git', 'apply', '--no-index', '--whitespace=error', *args, '-'],
            data=delta, stage='adaptive copy patch')

    def snapshot():
        return {p: (work / p).read_bytes() for p in (HDR, SRC, GEN, DMA)}

    base = snapshot()
    apply(data)
    trial = snapshot()
    require(trial[GEN].count(b'src.reserve_adapt_sources(swaps);') == 2 and
            trial[GEN].count(b'check_adapt_event(cudaEventRecord(') == 3 and
            trial[GEN].count(b'!adapt_event_ready(') == 5 and
            trial[GEN].count(b'apply_pending(true);\n        // the last commit') == 1, 'unguarded transfer')
    if cc:
        # Apply the standalone warning fixes only during the strict build.
        apply(diag.PATCH.read_bytes())
        apply(writer.PATCH.read_bytes())
        build(work, env, cc, flags)
        apply(writer.PATCH.read_bytes(), '-R')
        apply(diag.PATCH.read_bytes(), '-R')
        require(snapshot() == trial, 'compiler fixes changed the adaptive patch')
    replay(work, env, True)
    apply(data, '-R')
    require(snapshot() == base, 'adaptive patch reversal')
    print('PASS  pinned Strata through 0067, byte-exact rollback')
    replay(work, env, False)


if __name__ == '__main__':
    try:
        diag.verifier_cli(__doc__, PATCH, scope, exercise, extra_blobs=EXTRA)
    except (OSError, ValueError, sp.SubprocessError) as exc:
        sys.exit(f'FAIL  {exc}')
