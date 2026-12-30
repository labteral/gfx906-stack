#!/usr/bin/env python3
"""Exercise the module query with a host-only HIP stand-in. Never link to the driver."""
from hashlib import sha256
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import gfx906_occupancy as probe

# The stand-in implements only the functions that the query needs. It records
# load/unload order even if lookup, resource inspection or the query fails.
HEADER = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define HIP_VERSION 70253211
using hipError_t = int;
constexpr int hipSuccess = 0;
using hipModule_t = const char*;
using hipFunction_t = const char*;
enum hipFunction_attribute { HIP_FUNC_ATTRIBUTE_NUM_REGS, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES };
struct hipDeviceProp_t { const char* gcnArchName; int multiProcessorCount, warpSize; size_t sharedMemPerMultiprocessor; };
const char* hipGetErrorName(int) { return "simulated"; }
static bool mode(const char* x) {
    auto m = std::getenv("CASE300");
    return m && std::strcmp(m, x) == 0;
}
static void record(const char* event) {
    FILE* f = std::fopen("events", "a");
    if (!f) std::abort();
    std::fputs(event, f);
    std::fclose(f);
}
int hipRuntimeGetVersion(int* version) { *version = HIP_VERSION - mode("version"); return 0; }
int hipGetDeviceProperties(hipDeviceProp_t* p, int device) {
    *p = {mode("target") ? "gfx906:sramecc-:xnack-" : "gfx906:sramecc+:xnack-",
          mode("cus") ? 64 : 60, mode("wave") ? 32 : 64, 65536};
    return device != 2;
}
int hipSetDevice(int device) { return device != 2; }
static int values[4];
int hipModuleLoad(hipModule_t* m, const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return 1;
    std::fseek(f, 64, SEEK_SET);
    int ok = std::fread(values, sizeof(int), 4, f) == 4;
    std::fclose(f);
    if (!ok || mode("load")) return 1;
    *m = path;
    record("L");
    return 0;
}
int hipModuleGetFunction(hipFunction_t* f, hipModule_t m, const char* symbol) {
    if (!m || symbol[0] != '_' || mode("symbol")) return 1;
    *f = symbol;
    return 0;
}
int hipModuleUnload(hipModule_t) { record("U"); return mode("unload"); }
int hipFuncGetAttribute(int* out, hipFunction_attribute attr, hipFunction_t) {
    int answer[] = {values[0], 256, values[1], 0};
    *out = answer[attr];
    return mode("attributes");
}
int hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(int* n, hipFunction_t, int t, size_t dynamic) {
    *n = values[3];
    return mode("occupancy") || t != 256 || dynamic != size_t(values[2]);
}
'''


def sample(row):
    # Synthetic objects exist only in the stand-in's temporary directory.
    body = bytearray(80)
    body[:6] = b'\x7fELF\x02\x01'
    struct.pack_into('<HH', body, 16, 3, 224)
    struct.pack_into('<I', body, 48, 0x52f if row['target'] == 'gfx906' else 0xe2f)
    struct.pack_into('<iiii', body, 64, row['vgpr'], row['static_lds'], row['dynamic_lds'], row['blocks_per_cu'])
    name = (row.get('symbol') or probe.SYMBOLS[row['family']]).encode()
    body += name+b'\0'+name+b'.kd\0'
    return dict(row, sha256=sha256(body).hexdigest()), bytes(body)


class Occupancy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name).resolve()
        (cls.root / 'hip').mkdir()
        (cls.root / 'hip/hip_runtime_api.h').write_text(HEADER)
        cls.binary = cls.root / 'stand-in'
        sp.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', cls.root,
                Path(probe.__file__).with_suffix('.cpp'), '-o', cls.binary], check=True)
        cls.groups = {family: list(zip(*(sample(r) for r in probe.recorded() if r['family'] == family)))
                      for family in probe.FAMILIES}

    def test_control_and_trial_order(self):
        for family, (rows, data) in self.groups.items():
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                out = probe.invoke(self.binary, 2, Path(tmp), rows, data)
                self.assertEqual([x['arm'] for x in out], [r['arm'] for r in rows])
                self.assertEqual([x['hip_capacity'] for x in out], [r['blocks_60cu'] for r in rows])
                self.assertTrue(all(x['match'] for x in out), family)
                self.assertEqual((Path(tmp)/'events').read_text(), 'LU'*len(data))

    def test_failures(self):
        rows, data = self.groups['deepseek-down']
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            image = Path(tmp) / 'one'
            image.write_bytes(data[0])
            log = Path(tmp) / 'events'
            args = [self.binary, '2', rows[0]['target'], probe.SYMBOLS['deepseek-down'], '0', image, image]
            for case in ('version', 'target', 'cus', 'wave', 'load', 'symbol', 'attributes', 'occupancy', 'unload'):
                log.write_text('')
                p = sp.run(args, cwd=tmp, capture_output=True, env=dict(os.environ, CASE300=case))
                self.assertNotEqual(p.returncode, 0, case)
                self.assertEqual(p.stdout, b'')
                self.assertEqual(log.read_text(), 'LU' if case in ('symbol', 'attributes', 'occupancy', 'unload')
                                 else '', case)
            # Strata's images have no SRAM ECC requirement.
            args[2] = 'gfx906'
            p = sp.run(args, cwd=tmp, capture_output=True, env=dict(os.environ, CASE300='target'))
            self.assertEqual(p.returncode, 0)

    def test_wrong_image(self):
        rows, data = self.groups['qwen-gate']
        with self.assertRaisesRegex(ValueError, 'unexpected image'):
            probe.validate(rows[0], data[1])
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            probe.validate(dict(rows[0], target='gfx906:sramecc+:xnack-'), data[0])
        with self.assertRaisesRegex(ValueError, 'symbol'):
            probe.validate(dict(rows[0], family='qwen-down'), data[0])
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            with self.assertRaisesRegex(ValueError, 'expected just'):
                probe.objects(Path(tmp), rows)

    def test_wrong_results(self):
        rows = self.groups['deepseek-gate'][0]
        text = ('0,gfx906:sramecc+:xnack-,70253211,60,256,71,8272,0,0,3\n'
                '1,gfx906:sramecc+:xnack-,70253211,60,256,64,8272,0,0,4\n')
        self.assertEqual([r['match'] for r in probe.observations(rows, text)], [1, 1])
        for before, after in ((',64,8272', ',65,8272'), (',8272,0,0,4', ',8272,0,0,0'),
                              (',8272,0,0,4', ',8272,4,0,4'), (',256,64,', ',128,64,')):
            result = probe.observations(rows, text.replace(before, after))
            self.assertEqual([r['match'] for r in result], [1, 0])
        for bad in (text.splitlines()[0], text.replace('\n1,', '\n0,'), text.replace('0,0,4', '0,32,4')):
            with self.assertRaises(ValueError):
                probe.observations(rows, bad)


if __name__ == '__main__':
    unittest.main()
