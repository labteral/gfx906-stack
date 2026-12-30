#!/usr/bin/env python3
"""Check the Qwen 4 IQ2_XXS sign and reduction trials separately and together."""
import csv
import os
from pathlib import Path
import subprocess as sp
import sys

sys.dont_write_bytecode = True
import qwen4_fold257 as iq
import qwen4_sign305 as sign
from qwen4_offline import ROOT, between, require

PATCH = ROOT / 'tools/qwen4-fold307.patch'
TABLE = ROOT / 'docs/data/qwen4-fold307.csv'
WORK = TABLE.with_name('qwen4-fold307-work.csv')
FLAG = 'STRATA_TEST_FOLD307'
GUARD = iq.GUARD.replace(iq.FLAG, FLAG)
TRIAL = 'dde2f69e126ec47897e20564dbd8eff8f5ac947f'
BOTH = '99a164d03856b79d7d3972f461d927cf4a7c9d0b'
ARMS = (*sign.ARMS, 'fold307', 'both307')


def restore(work, repo, env):
    base, fold, _ = iq.restore(work, repo, env, path=PATCH, blob=TRIAL, guard=GUARD)
    _, single, install = iq.overlay(work, env, sign.PATCH, iq.staged.EXTRA[iq.IQ], sign.TRIAL, sign.GUARD, 7)
    install()
    _, trial, add = iq.overlay(work, env, PATCH, sign.TRIAL, BOTH, GUARD, 2)
    install(True)
    require(sign.extract(work, base, single) == sign.extract(work, base, trial), 'sign reader changed')
    require(between(fold, GUARD, '#endif') == between(trial, GUARD, '#endif'), 'reduction changed')
    for source in (fold, trial):
        scope = between(source, ' native_gu_fused_kernel(', '\n}\n')
        check = between(scope, GUARD, '#endif')
        require(scope.count(GUARD) == 1 and 'TG == 16 && NT == 256 && !SKIP_HOT && !NV64_SUB16 && !SUB16_64' in check
                and check.count('fold257(s0, s1);') == 1 and 'if (lane == 0)' in check, 'IQ2_XXS dispatch')

    def apply(reverse=False):
        for change in ((add, install) if reverse else (install, add)):
            change(reverse)

    return base, trial, apply


def replay(work, base, trial, sanitize):
    sign.replay(work, base, trial, sanitize)
    iq.replay(work, base, trial, sanitize, guard=GUARD)
    # Extract the active accumulation loop and stop before its K-quant fallback.
    # The independent reader and reduction tests end with deliberately bad inputs.
    ref, compact = sign.extract(work, base, trial)
    (work / 'ref305.inc').write_text(ref)
    (work / 'trial305.inc').write_text(compact)
    (work / 'fold257.inc').write_text(iq.wave_code(base, trial, GUARD))

    def body(source):
        kernel = between(source, ' native_gu_fused_kernel(', '\n}\n')
        part = between(kernel, 'auto pass = [&](auto ntc)', '// The fallback')
        loop = between(part, 'for (int j = 0; j < NTC; ++j) { s0[j]', '                        } else {')
        require(loop.count('Split<TG>::apply(') == 2 and 'k += 32' in loop, 'regular split path')
        return loop + '}\n}\n'

    (work / 'base307.inc').write_text(body(base))
    code = body(trial)
    exe = work / 'block307'
    opts = ['-std=c++17', '-O2', '-ffp-contract=off', '-fno-fast-math', '-fno-strict-aliasing', '-I', work]
    if sanitize:
        opts += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    for old, new in (('', ''), ('(size_t) j * xb', '(size_t) 0 * xb'),
                     ('GridReader::template load<kStageSplit>(w1,', 'GridReader::template load<kStageSplit>(w0,')):
        if old:
            require(code.count(old) == 1, 'missing mutation ' + old)
        (work / 'compact307.inc').write_text(code.replace(old, new))
        sp.run([os.environ.get('CXX', 'c++'), *opts, Path(__file__).with_suffix('.cpp').resolve(),
                '-o', exe], cwd=work, check=True)
        result = sp.run([exe], cwd=work)
        require(result.returncode == (8 if old else 0), 'wrong block result ' + old)
    print('PASS  incorrect position and second-row inputs rejected', flush=True)


def build(tmp, work, env, cc, inputs, apply):
    return iq.compile_images(tmp, work, env, cc, inputs, apply, (sign.FLAG, FLAG), ARMS[1:])


def compare(tool, base, compact, fold, both):
    table, paths = sign.compare(tool, base, compact)
    require((table, paths) == sign.recorded(), 'changed 0067 or sign305 control')
    for arm, co in zip(ARMS[2:], (fold, both)):
        changes = dict(target_sgpr=(60, 58), target_lds=(3072, 2560)) if arm == 'both307' else {}
        ref, stats = iq.compare(tool, base, co, target=sign.TARGET, label=arm, offsets=(507, 156), **changes)
        require(ref == table[0], 'base mismatch')
        table.append(stats)
        text = tool('llvm-objdump', '-d', '--no-show-raw-insn', '--disassemble-symbols='+sign.TARGET, co)
        paths.extend(sign.report(text, arm, stats['instructions']))
    return table, paths


def recorded():
    table, work = sign.recorded()
    common = dict(bpermute=90, swizzle=20, dpp_add=60, dpp_move=20)
    table += [
        dict(table[0], arm='fold307', code_bytes=27716, instructions=4354, waits=269, nops=4, lds_writes=22,
             sha256='5f99a9a701b24ad218e2df7af59be5ab79f35668f986cd23eab90e354a9feccc', **common),
        dict(table[1], arm='both307', code_bytes=22864, instructions=3750, waits=260, nops=14, lds_writes=23,
             sha256='e06e5dc13e988840d44584242f91e173faf88be5af1badb744b9ffa54d83b127', **common)]
    for i, (count, waits, nops) in enumerate(zip(
            (8759, 10750, 12797, 14564, 7263, 8934, 10901, 13052),
            (220, 617, 769, 878, 348, 361, 417, 942), (64, 0, 0, 0, 64, 64, 64, 32))):
        work.append(dict(work[i], arm=ARMS[2+i//4], instructions=count, zero_max=count-22*(1+i%4//2),
                         waits=waits, nops=nops))
    for path, data in ((TABLE, table), (WORK, work)):
        require(list(csv.DictReader(path.read_text().splitlines())) ==
                [{k: str(v) for k, v in row.items()} for row in data], path.name)
    return table, work


def rebuild(tmp, work, env, cc, inputs, apply):
    require(compare(*build(tmp, work, env, cc, inputs, apply)) == recorded(), 'IQ2_XXS reduction matrix')
    print('PASS  both IQ2_XXS flags independently and together, zero and nonzero maxima')


if __name__ == '__main__':
    iq.cli(__doc__, recorded, restore, replay, rebuild)
