#!/usr/bin/env python3
"""Emit the IQ1_S benchmark on stdout from a local Maya 48e7fc22 checkout."""

import sys
import hashlib
from pathlib import Path
import re

root = Path(sys.argv[1])
source = (root / "src/ds4/ds4_iq_cpu.cpp").read_text().splitlines(True)


def lines(a, b):
    return "".join(source[a - 1 : b])


grid = re.findall(
    "0x[0-9a-f]{16}",
    (root / "third_party/ggml/ggml-common.h")
    .read_text()
    .split("GGML_TABLE_BEGIN(uint64_t, iq1s_grid, NGRID_IQ1S)")[1]
    .split("GGML_TABLE_END")[0],
)
assert len(grid) == 2048
packed = []
for v in grid:
    b = int(v, 16).to_bytes(8, "little")
    code = {255: 128, 0: 0, 1: 64}
    p = bytes(code[a] | (code[c] >> 4) for a, c in zip(b[::2], b[1::2]))
    packed.append(str(int.from_bytes(p, "little", signed=True)))
    for x, y in zip(b, [j for a in p for j in (a & 192, (a & 12) << 4)]):
        assert code[x] == y
hdr = (
    """#include <immintrin.h>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <algorithm>
#define IQ_X86 1
#define IQ_AVX2
#define QK_K 256
#define IQ1S_DELTA 0.125f
struct block_iq1_s{uint16_t d;uint8_t qs[32];uint16_t qh[8];};
struct block_q8_K{float d;int8_t qs[256];int16_t bsums[16];};
static_assert(sizeof(block_iq1_s)==50 && sizeof(block_q8_K)==292);
alignas(64) static const uint64_t iq1s_grid[]={"""
    + ",".join(grid)
    + "};\nalignas(64) static const int compressed[]={"
    + ",".join(packed)
    + "};\n"
    + lines(217, 223)
    + lines(716, 720)
)

orig = lines(731, 816)
i = orig.index("template <int NT>")
head = hdr + orig[:i]
base = orig[i:]


def change(v, edit):
    a, b, n = edit
    if v.count(a) != n:
        raise ValueError("unexpected kernel layout")
    return v.replace(a, b)


def variant(name):
    return base.replace("iq1s_rows_avx2", name)


def specialize(name):
    return (
        variant(name)
        .replace("template <int NT>", "template <int NT, int nb>")
        .replace("size_t rb, int nb,", "size_t rb, int,")
        .replace("constexpr int S = 20;", "constexpr int S = nb;")
    )


def gather(v):
    i = v.index("                    const __m256i g1 =")
    j = v.index("                    const __m256i Lh", i)
    return (
        v[:i]
        + """                    const __m128i idx = _mm_loadu_si128((const __m128i*)p);
                    const __m256i g1 = _mm256_i32gather_epi64((const long long*)iq1s_grid,_mm_cvtepu16_epi32(idx),8);
                    const __m256i g2 = _mm256_i32gather_epi64((const long long*)iq1s_grid,_mm_cvtepu16_epi32(_mm_srli_si128(idx,8)),8);
"""
        + v[j:]
    )


def prefetch(v):
    k = "        __m256 accf[NT];"
    return change(
        v,
        (
            k,
            """        if (r+2 < r1) for (size_t pf=0;pf<rb;pf+=64) _mm_prefetch((const char*)(w+(r+2)*rb+pf),_MM_HINT_T0);
"""
            + k,
            1,
        ),
    )


v1 = specialize("fixed")
v2 = gather(specialize("gather"))
v3 = prefetch(specialize("prefetch"))
v4 = specialize("shortseg").replace("constexpr int S = nb;", "constexpr int S = 5;")
v5 = specialize("interleave").replace("#pragma GCC unroll 4", "#pragma GCC unroll 2")
v6 = (
    specialize("tree")
    .replace(
        "                __m256i sumi[NT];",
        "                __m256i sums[4][NT],sumi[NT];",
    )
    .replace(
        "sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));",
        "sums[ib/2][t] = _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2));",
    )
    .replace(
        "                const float dx =",
        """                for(int t=0;t<NT;t++) sumi[t]=_mm256_add_epi32(_mm256_add_epi32(sums[0][t],sums[1][t]),_mm256_add_epi32(sums[2][t],sums[3][t]));
                const float dx =""",
    )
)
main = r"""
template<int NT,int nb> int test() {
 constexpr int rows=1024;
 std::mt19937 rng(1214+NT);
 std::vector<block_iq1_s> w(nb*rows);
 std::vector<block_q8_K> a(nb*NT);
 std::vector<float> x(rows*NT),y(rows*NT);
 const block_q8_K* act[NT];float *l[NT],*r[NT];
 for(int t=0;t<NT;t++){act[t]=a.data()+nb*t;l[t]=x.data()+rows*t;r[t]=y.data()+rows*t;}
 for(auto&z:w){z.d=0x2000+(rng()%4096);for(auto&q:z.qs)q=rng();for(auto&h:z.qh)h=rng();}
 for(auto&z:a){z.d=0.001f*(1+rng()%100);for(int i=0;i<256;i++){z.qs[i]=int(rng()%256)-128;z.bsums[i/16]+=z.qs[i];}}
 using F=decltype(&iq1s_rows_avx2<NT>);
 F f[]={iq1s_rows_avx2<NT>,fixed<NT,nb>,gather<NT,nb>,prefetch<NT,nb>,shortseg<NT,nb>,interleave<NT,nb>,tree<NT,nb>};
 auto call=[&](int v){f[v]((const uint8_t*)w.data(),50*nb,nb,act,v?r:l,0,rows);};
 for(int j=0;j<4;j++){g_iq1_fma=j;call(0);for(int v=1;v<=6;v++){
  std::fill(y.begin(),y.end(),NAN);call(v);for(int k=0;k<rows*NT;k++)if(!std::isfinite(x[k])||memcmp(&x[k],&y[k],4))return 10+v;}}
 printf("parity %d %d %d\n",NT,nb,rows*NT*4*6);
 for(int j=0;j<9;j++)for(int i=0;i<6;i++)for(int v:{0,1+(i+j)%6,0}){
 auto t=std::chrono::steady_clock::now();for(int k=0;k<8;k++)call(v);
 printf("%d %d %d %d %.3f\n",NT,nb,j,v,std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()/8);}
 return 0;
}
int main(){return test<1,20>()||test<1,9>()||test<2,20>()||test<2,9>()||test<4,20>()||test<4,9>();}
"""

code = head + base + v1 + v2 + v3 + v4 + v5 + v6 + main
if (
    hashlib.sha256(code.encode()).hexdigest()
    != "db70340f5d603e9c3d37f96826b81203c292b63e6d2be9456b1b90988e1a1411"
):
    raise ValueError("generated source differs from the measured build")
sys.stdout.write(code)
