#!/bin/bash
# repro.sh [BUILD_DIR] - minimal reproducer of the Vulkan MUL_MAT failure with a batched f16 A view
# whose batch stride is not a multiple of the 8-element load vector (no cooperative-matrix device,
# e.g. AMD Vega / gfx906 with RADV).  Needs a llama.cpp build with tests (test-backend-ops) that
# contains the K=64 case of #34424 (llama.cpp master >= 7ba3a0f95).
B=${1:-build}
"$B/bin/test-backend-ops" test -b Vulkan0 -o MUL_MAT -p "type_a=f16,type_b=f32,m=131,n=137"
# expected on an affected device:
#   MUL_MAT(type_a=f16,type_b=f32,m=131,n=137,k=64,bs=[2,1],nr=[2,1],...,m_v=133,pad=4,...): FAIL  (ERR ~ 1.0)
# with vulkan/0001-vulkan-require-batch-stride-alignment-*.patch: 3/3 tests passed
