"""Verify the packed CPU scorer in memory. Persist only timing and count aggregates."""
import ctypes
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns, thread_time_ns

sys.dont_write_bytecode = True
from maya_draft306 import FOLDS, LAYERS, HISTORY, choices, mask, require, write
from maya_policy_cpu_test import compare

TOOLS = Path(__file__).parent
EXTRA = HISTORY*(48+1+2)


def compile_scorer(folder, trial):
    header = (TOOLS/'maya_policy_cpu.hpp').read_text()
    driver = (TOOLS/'maya_policy_cpu.cpp').read_text()

    def replace(src, old, new):
        require(src.count(old) == 1, 'scorer source drift')
        return src.replace(old, new)

    if trial:
        decision = '            context[j] = static_cast<uint16_t>(score);'
        header = replace(header, 'struct Policy {', (TOOLS/'maya_draft306.hpp').read_text() +
                         '\nstruct Policy {\n    Draft306 draft;')
        header = replace(header, 'const int score = layer ?', 'const int raw = layer ?')
        header = replace(header, decision, decision.replace('(score)', '(raw)') +
                         '\n            const int score = draft.mix(j, raw);')
        # Insert one distinct-pick mask per five-position draft cycle. A
        # missing or ineligible cycle is represented by an empty mask.
        spot = '        for (int layer = 0; layer < layers; ++layer) {'
        driver = replace(driver, spot, '''        Bits key;
        std::memcpy(key.data(), input, sizeof(key));
        input += key.size();
        if (count(key) > 45) return 0;
        state->draft.start(key, state->used, state->cursor);
''' + spot)
    folder.mkdir()
    (folder/'maya_policy_cpu.hpp').write_text(header)
    (folder/'run.cpp').write_text(driver)
    lib = folder/'native.so'
    option = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
    subprocess.run([os.environ.get('CXX','c++'), '-O3', '-std=c++17', '-fPIC', option, folder/'run.cpp',
                    '-o', lib], check=True)
    fn = ctypes.CDLL(str(lib)).maya_policy_scores
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn.restype = ctypes.c_size_t
    return fn


def benchmark(windows, keys, timed=True):
    import numpy as np
    if timed:
        _, lo, hi = FOLDS[-1]
        windows = [layer[lo:hi] for layer in windows]
        keys = keys[lo:hi]
    n = len(keys)
    require(n and len(windows) == LAYERS and all(len(w) == n for w in windows), 'native input')
    # The largest scaled score fits in 57 bits. Match the reference dtype
    # so mixed signed and unsigned comparisons cannot promote to float.
    result = np.empty((n, LAYERS, 384), dtype='int64')
    names = ('votes','mix')
    with tempfile.TemporaryDirectory() as tmp:
        funcs, inputs = [], []
        for i, name in enumerate(names):
            funcs.append(compile_scorer(Path(tmp)/name, i))
            words = bytearray()
            for key, *visit in zip(keys, *windows, strict=True):
                if i:
                    words.extend(key.to_bytes(48, 'little'))
                for _, counts, _ in visit:
                    words.extend(mask(counts).to_bytes(48, 'little'))
            buf = np.frombuffer(words, dtype='<u8').astype('uint64', copy=False)
            require(buf.size == n*(LAYERS+i)*6, 'native input length')
            inputs.append(buf)
            memory = funcs[i](buf.ctypes.data, result.ctypes.data, n)
            require(memory == 2563608 + i*EXTRA, 'scorer size')
            compare(windows, result, lists=list(choices(windows, keys, name)))
            print(name, result.size, 'integer scores checked,', memory, 'bytes', file=sys.stderr, flush=True)
        if not timed:
            return

        samples, times = [], [[],[]]
        for pair in range(13):
            for i in ((0,1) if pair%2 == 0 else (1,0)):
                before = perf_counter_ns()
                cpu = thread_time_ns()
                used = funcs[i](inputs[i].ctypes.data, result.ctypes.data, n)
                work = thread_time_ns()-cpu
                elapsed = perf_counter_ns()-before
                require(used == 2563608+i*EXTRA, 'timed scorer failed')
                if pair:
                    times[i].append(elapsed)
                    samples.append(dict(pair=pair, policy=names[i], windows=n, wall_ns=elapsed, thread_ns=work))
        delta = [(b-a)/1000/n for a,b in zip(*times, strict=True)]
        print('Median paired change %.2f us/window, %d/12 slower' %
              (median(delta), sum(x > 0 for x in delta)), file=sys.stderr)
        write(samples)
