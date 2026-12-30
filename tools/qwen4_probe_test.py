#!/usr/bin/env python3
"""Exercise the Strata argument pack, oracle and event protocol without a driver."""
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import gfx906_probe_test as mock
import qwen4_probe as qwen
from qwen4_probe import probe

HEADER = mock.COMMON + r'''
#include "qwen4_layout.hpp"
#include <vector>

// Convert the nonzero marker values here. They are normal with no halfway ties.
static uint16_t half_marker(float x) {
    int e;
    float f = std::frexp(x, &e);
    return uint16_t((e+13)*1024+int(std::round(f*2048)));
}

static uint16_t pair16(const uint8_t* src) {
    return uint16_t(src[0]+256*src[1]);
}

// Read two adjacent scales at once, as in the paired Q4_K implementation.
// Consume each byte of a 32-byte group once for its low and high nibbles.
static float paired(const uint8_t* p, const QwenBlock* x) {
    int sum = 0;
    for (int b = 0; b < 2; ++b, p+=144, x+=8) {
        if (pair16(p)!=0x1c00 || pair16(p+2)!=0x1800) std::abort();
        for (int i = 0; i < 4; ++i) {
            auto* s = p+4+2*(i&1);
            unsigned a = pair16(s), m = pair16(s+4), extra = pair16(s+8);
            a = i<2 ? a&0x3f3f : (extra&0x0f0f) | ((a&0xc0c0)>>2);
            m = i<2 ? m&0x3f3f : ((extra>>4)&0x0f0f) | ((m&0xc0c0)>>2);
            int lo = 0, hi = 0, lx = 0, hx = 0;
            if (x[2*i].scale != 0x2800 || x[2*i+1].scale != 0x2800) std::abort();
            for (int j = 0; j < 32; ++j) {
                int q = p[16+32*i+j], v = x[2*i].q[j], w = x[2*i+1].q[j];
                lo += v*(q&15);
                hi += w*(q>>4);
                lx += v;
                hx += w;
            }
            sum += 2*(int(a&255)*lo+int(a>>8)*hi) - int(m&255)*lx-int(m>>8)*hx;
        }
    }
    return float(sum)/16384;
}

int hipModuleLaunchKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz,
                          unsigned tx, unsigned ty, unsigned tz, unsigned shared,
                          void* stream, void** a, void** extra) {
    if (!f || gz!=1 || tx!=256 || ty!=1 || tz!=1 || stream || extra || !a) return 1;
    auto* w = *static_cast<unsigned long long**>(a[0]);
    auto* first = *static_cast<int32_t**>(a[1]);
    int live = **static_cast<int32_t**>(a[2]);
    auto* map = *static_cast<int32_t**>(a[3]);
    auto* input = static_cast<QwenBlock*>(*static_cast<void**>(a[4]));
    auto l = *static_cast<QwenLayout*>(a[5]);
    auto* out = *static_cast<uint32_t**>(a[6]);
    bool down = gx == 32;
    if (l.d_type!=12 || (l.gu_type!=16 && l.gu_type!=23) || (l.n_embd!=2048 && l.n_embd!=2560) ||
        l.n_ff!=512 || l.gu_row!=size_t(l.gu_type==16 ? 66 : 136)*size_t(l.n_embd/256) ||
        l.d_row!=288 || l.up_off!=l.gu_row*512 || l.down_off!=2*l.up_off ||
        l.bytes!=l.down_off+288*l.n_embd || l.had_block || l.gu_nib || l.d_signs || l.tail_off ||
        (!down && gx!=16) || (down && l.n_embd!=2048) || shared!=144*(down ? 16 : l.n_embd/32) ||
        live<8 || live>32 || gy<8 || gy>32 || gy%8 || first[0] || first[live]!=int(gy)) return 1;
    int mask = live == 8 ? int(gy)/8-1 : live == 15 ? 4 : live == 32 ? 5 : -1;
    if (mask<0 || (live>8 && gy!=32)) return 1;
    static bool checked = false;
    if (!checked) {
        int blocks = down ? 512 : int(l.n_embd/8);
        for (int i = 0; i < blocks; ++i) {
            int sum = 0;
            for (auto v : input[i].q) sum += v;
            const bool marker = !down && !(i%(l.n_embd/32));
            const float s = std::abs(sum)/(marker ? 1.0f : 32.0f);
            uint16_t bits = sum ? half_marker(s) | (sum < 0 ? 0x8000 : 0) : 0;
            if (input[i].scale!=(marker ? 0x3c00 : 0x2800) || input[i].sum!=bits) return 1;
        }
        checked = true;
    }
    static std::vector<float> results[6];
    auto& saved = results[mask];
    bool populate = down && saved.empty();
    if (populate) saved.resize(gy*2048);
    int histogram[5]{}, uses[4]{};
    for (int g = 0; g < live; ++g) {
        int n = first[g+1]-first[g];
        if (n<1 || n>4 || w[g]!=w[0]+g*l.bytes) return 1;
        ++histogram[n];
        auto* blob = reinterpret_cast<const uint8_t*>(w[g]);
        int visited = 0;
        for (int j = first[g]; j < first[g+1]; ++j) {
            int t = down ? map[j]/8 : map[j];
            if (map[j]<0 || t>=int(gy/8) || (visited&(1<<t))) return 1;
            ++uses[t];
            visited |= 1<<t;
            if (down) {
                if (populate) {
                    for (int r = 0; r < 2048; ++r)
                        saved[2048*map[j]+r] = paired(blob+l.down_off+r*288, input+16*j);
                }
                continue;
            }
            // Only construct the two marker blocks and placeholders for the
            // random region. Actual fused gate arithmetic needs a device.
            auto& x = input[t*(l.n_embd/32)];
            if (x.scale!=0x3c00 || x.q[0]!=32+8*t || x.sum!=half_marker(x.q[0])) return 1;
            for (int offset : {0, int(l.up_off)}) {
                auto p = blob+offset+g*l.gu_row;
                if (pair16(p)!=0x3c00) return 1;
                if (l.gu_type==16 ? pair16(p+2) || pair16(p+6) || pair16(p+8)
                                  : pair16(p+2)!=2 || p[4]!=1 || p[8]!=8) return 1;
            }
            QwenBlock row[16]{};
            float v = float(x.q[0])*x.q[0];
            row[0].scale = half_marker(v/127);
            row[0].sum = half_marker(v);
            row[0].q[g] = 127;
            for (int k = 1; k < (g ? 16 : 15); ++k) {
                row[k].scale = 0x3c00;
                row[k].sum = half_marker(t+k);
                row[k].q[g] = int8_t(t+k);
            }
            if (mode("skip")) continue;
            if (mode("scale")) ++row[0].scale;
            if (mode("sum")) ++row[0].sum;
            if (mode("expert")) --row[0].q[g];
            if (mode("zero-group") && !g) row[15].q[5] = 1;
            if (mode("poison")) row[1].q[11] = -128;
            if (mode("nonfinite")) row[2].sum = 0x7c00;
            if (mode("negative")) row[2].scale |= 0x8000;
            if (mode("wide") && l.n_embd==2560 && std::strstr(f,"sign305.co")) ++row[3].q[19];
            if (mode("late") && live==32 && std::strstr(f,"both307.co")) ++row[9].q[31];
            if (mode("iq4") && std::strstr(f,"iq299.co")) --row[2].q[5];
            if (mode("skip-sum")) std::memcpy(&row[1].sum,
                reinterpret_cast<const uint8_t*>(out+144*j+9)+2, 2);
            std::memcpy(out+144*j, row, sizeof row);
        }
    }
    for (unsigned i = 0; i < gy/8; ++i) if (uses[i]!=8) return 1;
    if (mask==4 && (histogram[1]!=6 || histogram[2]!=4 || histogram[3]!=2 || histogram[4]!=3)) return 1;
    if (mask<4 && histogram[mask+1]!=8) return 1;
    if (mask==5 && histogram[1]!=32) return 1;
    if (down) {
        std::memcpy(out, saved.data(), saved.size()*sizeof(float));
        if (mode("wrong-control")) out[880] ^= 1;
        if (mode("wrong-trial") && std::strstr(f,"batch298.co")) out[64] ^= 1;
    }
    if (mode("prefix")) out[-1]=0;
    if (mode("suffix")) out[(down ? 2048 : 144)*32]=0;
    if (mode("unused")) out[(down ? 2048 : 144)*gy]=0;
    if (mode("routing")) ++map[31];
    if (mode("weights")) reinterpret_cast<uint8_t*>(w[0])[80] = 1;
    return 0;
}
'''


class QwenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name).resolve()
        (cls.root / 'hip').mkdir()
        (cls.root / 'hip/hip_runtime_api.h').write_text(HEADER)
        cls.exe = cls.root / 'probe'
        flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all'] if mock.SANITIZE else []
        sp.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                *flags, '-I', cls.root, '-I', qwen.SOURCE.parent, qwen.SOURCE, '-o', cls.exe], check=True)

    def simulate(self, family, timed, fault=''):
        rows, images = zip(*(mock.fake.sample(r) for r in qwen.plans(family)), strict=True)
        args = dict(mode=qwen.FAMILIES.index(family), table=list(qwen.configurations(family, rows)))
        with tempfile.TemporaryDirectory(dir=self.root) as td, mock.fake_case(fault):
            tmp = Path(td)
            if fault:
                with self.assertRaises(sp.CalledProcessError) as error:
                    probe.invoke(self.exe, 2, tmp, family, rows, images, timed, **args)
                self.assertEqual(error.exception.returncode, 4, error.exception.stderr)
                expected = {
                    'scale': 'wrong Q8_1 scale or sum', 'sum': 'wrong Q8_1 scale or sum',
                    'expert': 'wrong gate lane', 'zero-group': 'nonzero all-zero lane',
                    'skip': 'invalid Q8_1 header', 'poison': 'unwritten Q8_1 lane',
                    'nonfinite': 'invalid Q8_1 header', 'negative': 'invalid Q8_1 header',
                    'skip-sum': 'invalid Q8_1 header',
                    'prefix': 'prefix changed', 'suffix': 'suffix or unused entry changed',
                    'unused': 'suffix or unused entry changed', 'routing': 'read-only input changed',
                    'weights': 'read-only input changed', 'wide': 'output differs from first control',
                    'late': 'output differs from first control', 'iq4': 'output differs from first control',
                    'wrong-control': 'wrong Q4_K result', 'wrong-trial': 'wrong Q4_K result',
                }
                self.assertEqual(error.exception.stderr.strip(), expected[fault])
                result = []
            else:
                try:
                    result = probe.invoke(self.exe, 2, tmp, family, rows, images, timed, **args)
                except sp.CalledProcessError as err:
                    self.fail(f'{family} stopped at {err.stdout.splitlines()[-1:]} with {err.stderr}')
            events = (tmp / 'events').read_text()
            for a, b in ('LU', 'AF', 'ED'):
                self.assertEqual(events.count(a), events.count(b))
            if fault or not timed:
                self.assertNotIn('E', events)
            return result

    def test_schedule(self):
        for family in qwen.FAMILIES:
            n = len(qwen.plans(family))
            parity = 6*(n+1)
            rows = self.simulate(family, True)
            self.assertEqual(len(rows), parity+12*n*n)
            self.assertEqual(sum(r['output_bytes'] for r in rows[:parity] if r['order'] == 0),
                             144*(8192 if family == 'qwen-down' else 576))
            self.assertTrue(all(not r['device_us_per_launch'] for r in rows[:parity]))
            for shape in range(6):
                samples = [r for r in rows[parity:] if r['shape'] == shape]
                self.assertTrue(all(r['device_us_per_launch'] == '125.000000' for r in samples))
                for arm in (r['arm'] for r in qwen.plans(family)):
                    orders = [r['order'] for r in samples if r['arm'] == arm]
                    self.assertEqual(sorted(orders), sorted(list(range(n))*2))

    def test_failures(self):
        for fault in ('scale', 'sum', 'expert', 'zero-group', 'skip', 'skip-sum', 'poison', 'nonfinite', 'negative',
                      'prefix', 'suffix', 'unused', 'routing', 'weights', 'late', 'wide', 'iq4',
                      'wrong-control', 'wrong-trial'):
            with self.subTest(fault=fault):
                family = {'wide': 'qwen-iq2-wide', 'iq4': 'qwen-gate', 'wrong-control': 'qwen-down',
                          'wrong-trial': 'qwen-down'}.get(fault, 'qwen-iq2')
                self.simulate(family, True, fault)


if __name__ == '__main__':
    if mock.SANITIZE:
        sys.argv.remove('--sanitize')
    unittest.main()
