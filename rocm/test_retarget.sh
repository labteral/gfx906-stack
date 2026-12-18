#!/bin/bash
# test_retarget.sh - reproduce the TheRock#9127 failure mode (sramecc+-only code
# objects on a sramecc- agent) with our own probe, and show that
# retarget_sramecc.py fixes it.  Also checks that gfx906 and gfx906:sramecc+
# produce identical ISA (the soundness argument of the retarget).
# Steps 1-2 need no GPU; step 3 takes the GPU lock and uses the fake KFD
# topology (bench/bin/fake-kfd-topology) to present the Pro VII as sramecc-.
# Step 2 compares normalised disassembly (isa_norm.py: functions sorted,
# PC-relative constants masked) of gfx906 / gfx906:sramecc+ / gfx906:sramecc-.
# Env: OUT (default $CI_ROOT/retarget-<date>, CI_ROOT default $HOME/gfx906-ci), IMG,
#      LLAMA_SRC (llama.cpp checkout, default $CI_ROOT/work/llama.cpp), DRUN (default ../bench/drun)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); SUP=$(cd "$HERE/.." && pwd)
IMG=${IMG:-mixa3607/rocm-gfx906:10.1-complete}
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
OUT=${OUT:-$CI_ROOT/retarget-$(date +%Y%m%d-%H%M)}
LLAMA_SRC=${LLAMA_SRC:-$CI_ROOT/work/llama.cpp}
export DRUN=${DRUN:-$SUP/bench/drun}
mkdir -p "$OUT"
U="$(id -u):$(id -g)"
export PATH=$SUP/bench/bin:$PATH
LOCK=${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}   # compile steps: CPU lock; GPU runs use gpu-run

echo "== 1. build probe variants"
flock "$LOCK" nice -n 19 docker run --rm --cpuset-cpus=16-29 -u "$U" -v "$SUP":/s:ro -v "$OUT":/o -w /o --entrypoint bash "$IMG" -c '
  set -e
  src=/s/rocm/sramecc_probe.hip
  for t in "gfx906" "gfx906:sramecc+" "gfx906:sramecc-"; do
    tag=$(echo $t | sed "s/:/_/g; s/+/_p/; s/-/_m/")
    hipcc -O3 -w --offload-arch=$t --no-offload-compress $src -o probe_$tag
    hipcc -O3 -w --genco --offload-arch=$t --no-offload-compress $src -o mod_$tag.co
  done
  hipcc -O3 -w --offload-arch=gfx906:sramecc+ --offload-compress $src -o probe_gfx906_sramecc_p_compressed
  # retargeted copies of the sramecc+ binaries
  cp probe_gfx906_sramecc_p probe_gfx906_sramecc_p_retarget; cp mod_gfx906_sramecc_p.co mod_gfx906_sramecc_p_retarget.co
  cp probe_gfx906_sramecc_p_compressed probe_gfx906_sramecc_p_compressed_retarget
  python3 /s/rocm/retarget_sramecc.py probe_gfx906_sramecc_p_retarget mod_gfx906_sramecc_p_retarget.co probe_gfx906_sramecc_p_compressed_retarget
  rm -f *.orig
  python3 /s/rocm/tgtid_scan.py probe_* mod_* > scan.jsonl
' 2>&1 | tee "$OUT/build.log"
python3 - "$OUT/scan.jsonl" <<'EOF' | tee "$OUT/scan.txt"
import json, sys, os
for l in open(sys.argv[1]):
    r = json.loads(l)
    print("%-48s %-20s tids=%-28s loads(sramecc-)=%s loads(sramecc+)=%s" % (os.path.basename(r["path"]), r["type"],
          ",".join(r.get("gfx906_tids") or [r.get("tid", "")]), r["verdict"]["sramecc-"], r["verdict"]["sramecc+"]))
EOF

echo "== 2. ISA identity gfx906 vs gfx906:sramecc+ (device-only, disassembled)"
flock "$LOCK" nice -n 19 docker run --rm --cpuset-cpus=16-29 -u "$U" -v "$SUP":/s:ro -v "$OUT":/o -v "$LLAMA_SRC":/l:ro -w /o --entrypoint bash "$IMG" -c '
  OBJ=/opt/rocm/llvm/bin/llvm-objdump
  dis() { $OBJ -d --no-show-raw-insn --no-leading-addr "$1" | grep -vE "file format|^$|Disassembly of" ; }
  cmp_src() { # name src extra-flags
    local n=$1 s=$2; shift 2
    for t in gfx906 gfx906:sramecc+ gfx906:sramecc-; do
      tag=$(echo $t | sed "s/:/_/g; s/+/_p/; s/-/_m/")
      /opt/rocm/llvm/bin/clang++ -x hip --cuda-device-only --no-gpu-bundle-output -O3 -w --offload-arch=$t "$@" -c "$s" -o isa_${n}_$tag.o 2> isa_${n}_$tag.err || { echo "$n: compile failed for $t"; tail -3 isa_${n}_$tag.err; return; }
      dis isa_${n}_$tag.o > isa_${n}_$tag.s
    done
    for v in gfx906 gfx906_sramecc_p gfx906_sramecc_m; do python3 /s/rocm/isa_norm.py isa_${n}_$v.s > isa_${n}_$v.n; done
    a=$(grep -c "^FN" isa_${n}_gfx906.n); l=$(wc -l < isa_${n}_gfx906.n)
    d1=$(diff isa_${n}_gfx906.n isa_${n}_gfx906_sramecc_p.n | grep -c "^[<>]")
    d2=$(diff isa_${n}_gfx906.n isa_${n}_gfx906_sramecc_m.n | grep -c "^[<>]")
    h=$(grep -c "_d16_hi" isa_${n}_gfx906_sramecc_m.n); h0=$(grep -c "_d16_hi" isa_${n}_gfx906.n)
    echo "$n: $a functions, $l normalised ISA lines; diff(any vs sramecc+)=$d1; diff(any vs sramecc-)=$d2; d16_hi loads any/sramecc-=$h0/$h"
  }
  cmp_src probe /s/rocm/sramecc_probe.hip
  if [ -d /l/ggml/src/ggml-cuda ]; then
    F="-DGGML_USE_HIP -DGGML_CUDA_NO_VMM -I/l/ggml/include -I/l/ggml/src -I/l/ggml/src/ggml-cuda -std=c++17"
    for f in mmvq mmq convert getrows fattn-tile; do
      [ -f /l/ggml/src/ggml-cuda/$f.cu ] && cmp_src llama-$f /l/ggml/src/ggml-cuda/$f.cu $F
    done
  fi
' 2>&1 | tee "$OUT/isa.txt"

echo "== 3. runtime: real agent (sramecc+) and fake sramecc- agent"
fake-kfd-topology --sramecc - "$OUT/topo-minus" 2>/dev/null
gpu-run --max-wait ${MAXWAIT:-1800} -- bash -c '
  OUT=$1; IMG=$2; U=$3
  for topo in real minus; do
    M=""; [ $topo = minus ] && M="-v $OUT/topo-minus:/sys/devices/virtual/kfd/kfd/topology:ro"
    for v in gfx906 gfx906_sramecc_p gfx906_sramecc_m gfx906_sramecc_p_retarget gfx906_sramecc_p_compressed gfx906_sramecc_p_compressed_retarget; do
      mod=mod_${v%_compressed*}.co; [ -f $OUT/$mod ] || mod=mod_gfx906_sramecc_p.co
      [[ $v == *compressed_retarget ]] && mod=mod_gfx906_sramecc_p_retarget.co
      r=$(timeout 60 $DRUN -u $U $M -v $OUT:/o -w /o --entrypoint bash $IMG -c "./probe_$v /o/$mod 2>&1; echo rc=\$?" 2>&1 | tr "\n" " ")
      printf "%-6s %-40s %-36s %s\n" $topo probe_$v $mod "$r"
    done
  done' rt "$OUT" "$IMG" "$U" 2>&1 | tee "$OUT/runtime.txt"
echo "results in $OUT"
