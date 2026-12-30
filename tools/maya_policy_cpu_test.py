"""Cross-check every native score in memory. Requires NumPy and a C++17 compiler."""
import argparse
import ctypes
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from maya_cache_replay import LAYERS, read_trace, require
from maya_policy import HISTORY, STRIDE, mask, shortlists, signals
from maya_retention import CUT


def synthetic():
    rng = random.Random(906)
    # Include full-width masks, exact ties and more than a full ring of visits.
    bank = [(w, dict.fromkeys(rng.sample(range(384), 6*w), 1), 0)
            for w in (1, 2, 4, 16)*16]
    return [[rng.choice(bank) for _ in range(HISTORY+16)] for _ in range(LAYERS)]


def compare(layers, result, *, lists=None):
    import numpy as np
    if lists is None:
        lists = list(shortlists(layers))
    for i, group in enumerate(layers):
        freq = np.zeros(384, dtype='int64')
        choices = (m[i//STRIDE] for m in lists)
        for t, (votes, unit) in enumerate(signals(group, choices)):
            expected = np.asarray(votes, dtype='int64') + unit * freq
            require(np.array_equal(result[t, i], expected), 'native score mismatch')
            freq[list(group[t][1])] += 1
            if t >= 32:
                freq[list(group[t-32][1])] -= 1


def run(layers, folder):
    import numpy as np
    source = Path(__file__).with_name('maya_policy_cpu.cpp')
    lib = Path(folder) / 'policy.so'
    mode = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
    subprocess.run(['c++', '-std=c++17', '-O3', '-Wall', '-Wextra', '-pedantic', '-fPIC',
                    mode, str(source), '-o', str(lib)], check=True, capture_output=True)
    score = ctypes.CDLL(str(lib)).maya_policy_scores
    score.restype = ctypes.c_size_t
    score.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    n = len(layers[0])
    require(len(layers) == LAYERS and n > 0, 'test geometry')
    packed = b''.join(mask(c).to_bytes(48, 'little')
                      for visit in zip(*layers, strict=True) for _, c, _ in visit)
    inputs = np.frombuffer(packed, dtype='<u8').astype('uint64', copy=False)
    result = np.empty((n, LAYERS, 384), dtype='int64')
    samples = []
    for _ in range(8):
        start = time.perf_counter_ns()
        memory = score(inputs.ctypes.data, result.ctypes.data, n)
        samples.append((time.perf_counter_ns()-start)/n/1000)
        require(0 < memory < 40*385*384*2, 'invalid mask or excessive policy state')
    compare(layers, result)
    print(f'{result.size} scores match, {memory} bytes of native policy state')
    times = samples[1:]
    print(f'CPU scorer only, microseconds per 40-layer window, seven passes after warmup: '
          f'median {statistics.median(times):.1f}, min {min(times):.1f}, max {max(times):.1f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', nargs='?', type=Path)
    args = parser.parse_args()
    if args.trace:
        layers = [group[CUT:] for group in read_trace(args.trace.read_bytes())[1]]
    else:
        layers = synthetic()
    with tempfile.TemporaryDirectory() as folder:
        run(layers, folder)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        sys.exit(f'CPU check failed ({type(error).__name__}). Check local inputs and compiler.')
