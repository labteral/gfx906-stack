"""Compile the two actual loop bodies as host C++ and audit every vector access."""
from pathlib import Path
import os
import subprocess
import tempfile

patch = Path(__file__).with_name('maya-pair133.patch').read_text()
lines = patch.splitlines()
start, = [i for i, line in enumerate(lines) if line.startswith('+#if defined(__HIP_PLATFORM_AMD__)')]
stop = lines.index('+#endif', start)
loop = '\n'.join(line[1:] for line in lines[start:stop+1])
source = r"""
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <vector>
struct uint4 { size_t index; };
struct Input {
    std::vector<unsigned> reads;
    uint4 operator[](size_t i) { assert(++reads.at(i) == 1); return {i}; }
};
struct Output {
    struct Slot {
        size_t index;
        unsigned &writes;
        void operator=(uint4 v) { assert(index == v.index && ++writes == 1); }
    };
    std::vector<unsigned> writes;
    Slot operator[](size_t i) { return {i,writes.at(i)}; }
};
struct Dim { unsigned x; };
void run(unsigned blocks, size_t n16) {
    Input src{std::vector<unsigned>(n16)};
    Output dst{std::vector<unsigned>(n16)};
    Dim gridDim{blocks}, blockDim{256};
    for (Dim blockIdx{0}; blockIdx.x < blocks; ++blockIdx.x)
        for (unsigned tid = 0; tid < blockDim.x; ++tid) {
            BODY
        }
    for (size_t i = 0; i < n16; ++i)
        assert(src.reads[i] == 1 && dst.writes[i] == 1);
}
int main() {
    unsigned cases = 0;
    for (unsigned blocks : {1, 2, 7, 16, 32, 60, 64}) {
        for (unsigned grids = 0; grids <= 8; ++grids)
            for (int delta : {-1, 0, 1, 63, 255}) {
                int n = int(grids * blocks * 256) + delta;
                if (n >= 0) { run(blocks, n); ++cases; }
            }
        for (unsigned bytes : {6912000, 7649280}) {
            run(blocks, bytes / 16);
            ++cases;
        }
    }
    std::printf("%u host copy cases passed\n", cases);
}
""".replace('BODY', loop)

with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / 'check'
    for mode in (0, 1):
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-x', 'c++',
                        '-D__HIP_PLATFORM_AMD__=1', f'-DDS4_TEST_PAIR133={mode}',
                        '-', '-o', str(exe)], input=source, text=True, check=True)
        subprocess.run([str(exe)], check=True)
