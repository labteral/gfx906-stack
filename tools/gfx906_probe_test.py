#!/usr/bin/env python3
"""Exercise the synthetic launch protocol entirely on the host. No HIP driver or kernels."""
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import gfx906_occupancy_test as fake
import gfx906_probe as probe

# Extend the existing CPU stand-in. Keep the module path for fault injection.
COMMON = fake.HEADER.replace('*f = symbol;', '*f = m;') + r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
using hipEvent_t = int*;
enum hipMemcpyKind { hipMemcpyHostToDevice, hipMemcpyDeviceToHost };
int hipMalloc(void** p, size_t n) {
    if (mode("allocation")) return 1;
    *p = std::malloc(n);
    if (*p) record("A");
    return !*p;
}
int hipFree(void* p) { record("F"); std::free(p); return mode("release"); }
int hipMemcpy(void* out, const void* in, size_t n, hipMemcpyKind k) {
    if (k == hipMemcpyDeviceToHost && mode("readback")) return 1;
    std::memcpy(out, in, n);
    return 0;
}
int hipEventCreate(hipEvent_t* e) { *e = new int(0); record("E"); return 0; }
int hipEventDestroy(hipEvent_t e) { delete e; record("D"); return mode("destroy"); }
int hipEventRecord(hipEvent_t e, void*) { ++*e; return 0; }
int hipEventSynchronize(hipEvent_t e) { return !*e || mode("synchronize"); }
int hipEventElapsedTime(float* t, hipEvent_t a, hipEvent_t b) {
    *t = mode("zero") ? 0.0f : 2.0f;
    return !*a || !*b;
}
'''

HEADER = COMMON + r'''
#include "gfx906_maya.hpp"
static float marker(const uint8_t* row, int x) {
    // Decode the constructed zero grid index independently of the probe.
    if (row[0] || row[1] != 0x3c || row[2] || row[34] || (row[35] & 15)) std::abort();
    int odd = 2*((row[35]>>4)&7)+1;
    return x * odd * (-1.0f + (row[35] & 128 ? -0.125f : 0.125f));
}
int hipModuleLaunchKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz,
                          unsigned tx, unsigned ty, unsigned tz, unsigned shared,
                          void* stream, void** params, void** extra) {
    if (mode("launch") || !f || gx < 180 || gx > 300 || gy != 1 || gz != 1 || tx != 256 ||
        ty != 1 || tz != 1 || shared || stream || extra || !params) return 1;
    auto& a = *static_cast<MayaArgs*>(params[0]);
    if (*static_cast<int*>(params[1]) != 24 || a.n_embd != 5120 || a.n_ff != 2304 ||
        a.tg != 19 || a.td != 19 || a.tr[0] || a.tr[1] != 2304000 || a.tr[2] != 4608000 ||
        !!a.h == !!a.part || *a.n_groups < 1 || *a.n_groups > 6) return 1;
    const bool gate = a.h != nullptr;
    float* dest = gate ? a.h : a.part;
    int width = gate ? a.n_ff : a.n_embd;
    for (int g = 0; g < *a.n_groups; ++g) {
        const auto* w = reinterpret_cast<const uint8_t*>(a.grp_ptr[g]);
        for (int j = a.grp_start[g]; j < a.grp_start[g+1]; ++j) {
            const int e = a.grp_ent[j];
            if (e < 0 || e >= 32) return 1;
            const int t = gate ? e/8 : e;
            int x = gate ? a.xq[t*a.n_embd] : a.hq[t*a.n_ff];
            const float dx = gate ? a.xd[t*a.n_embd/32] : a.hd[t*a.n_ff/32];
            float* row = dest + width*e;
            if (mode("skip")) continue;
            // Only row zero is analytical. The rest checks routing and byte comparison.
            std::fill_n(row+1, width-1, float(1+e+64*g));
            if (gate) {
                float v = dx*marker(w, x);
                row[0] = (v / (1.0f + std::exp(-v))) * dx*marker(w+a.tr[1], x);
            } else {
                row[0] = dx*marker(w+a.tr[2], x);
            }
            if (mode("marker")) row[0] += 1;
            if (mode("nan")) row[2] = NAN;
            if (mode("different") && std::strstr(f, "grid296.co")) row[1] += 1;
            if (mode("late") && std::strstr(f, "cap297.co") && *a.n_groups == 1) row[2] += 1;
        }
    }
    if (mode("prefix")) dest[-1] = 0;
    if (mode("suffix")) dest[32*width] = 0;
    if (mode("unused")) dest[0] = 0;
    if (mode("input")) const_cast<int8_t*>(a.xq)[17] = 1;
    return 0;
}
'''


class Probe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name).resolve()
        (cls.root / 'hip').mkdir()
        (cls.root / 'hip/hip_runtime_api.h').write_text(HEADER)
        cls.exe = cls.root / 'probe'
        flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all'] if SANITIZE else []
        sp.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                *flags, '-I', cls.root, '-I', probe.SOURCE.parent, probe.SOURCE, '-o', cls.exe], check=True)

    def simulate(self, family, timed, fault=''):
        rows, images = zip(*(fake.sample(row) for row in probe.plans(family)), strict=True)
        with tempfile.TemporaryDirectory(dir=self.root) as td, fake_case(fault):
            tmp = Path(td)
            if fault:
                with self.assertRaises(sp.CalledProcessError) as error:
                    probe.invoke(self.exe, 2, tmp, family, rows, images, timed)
                self.assertEqual(error.exception.returncode, 5 if fault == 'release' else 4, error.exception.stderr)
                self.assertTrue(error.exception.stderr)
                result = []
            else:
                result = probe.invoke(self.exe, 2, tmp, family, rows, images, timed)
            events = (tmp / 'events').read_text()
            for a, b in ('LU', 'AF', 'ED'):
                self.assertEqual(events.count(a), events.count(b))
            if fault == 'destroy':
                self.assertEqual(events.count('E'), 2)
            if fault not in ('zero', 'destroy', 'synchronize') and (fault or not timed):
                self.assertNotIn('E', events)
            return result

    def test_schedule(self):
        for family, outputs in zip(probe.FAMILIES, (409600, 184320), strict=True):
            check = self.simulate(family, False)
            self.assertEqual(len(check), 24)
            self.assertEqual(sum(r['outputs'] for r in check if r['order'] == 0), outputs)
            self.assertTrue(all(not r['device_us_per_launch'] for r in check))
            full = self.simulate(family, True)
            self.assertEqual(full[:24], check)
            self.assertEqual(len(full), 132)
            for shape in range(6):
                samples = [r for r in full[24:] if r['shape'] == shape]
                self.assertTrue(all(r['device_us_per_launch'] == '125.000000' for r in samples))
                for arm in (r['arm'] for r in probe.plans(family)):
                    orders = [r['order'] for r in samples if r['arm'] == arm]
                    self.assertEqual(sorted(orders), [0, 0, 1, 1, 2, 2])

    def test_failures(self):
        self.simulate('deepseek-gate', True, 'late')
        for fault in ('marker', 'different', 'skip', 'prefix', 'suffix', 'unused', 'nan', 'input',
                      'allocation', 'readback', 'launch', 'zero', 'synchronize', 'destroy', 'release'):
            with self.subTest(fault=fault):
                self.simulate('deepseek-down', fault != 'release', fault)

    def test_reject_incomplete_reports(self):
        family = 'deepseek-down'
        rows = probe.plans(family)
        table = list(probe.configurations(family, rows))
        lines = [f"{i},{r},{k},{a},{table[3*i+a]['blocks']},{16 if r else 1},{2 if r else 0}"
                 for i,r,k,a in probe.schedule(3, True)]
        for broken in (lines[:-1], lines+lines[:1], lines[::-1], ['0,0,0,0,3,1,0']+lines[1:],
                       lines[:-1]+[lines[-1][:-1]+'nan']):
            with self.assertRaises(ValueError):
                probe.observations(family, rows, True, '\n'.join(broken))


def fake_case(value):
    from unittest.mock import patch
    return patch.dict(os.environ, {'CASE300': value})


SANITIZE = '--sanitize' in sys.argv
if __name__ == '__main__':
    if SANITIZE:
        sys.argv.remove('--sanitize')
    unittest.main()
