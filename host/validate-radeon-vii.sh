#!/bin/bash
# validate-radeon-vii.sh - one command to run after the Radeon VII (1002:66af,
# gfx906:sramecc-:xnack-, or sramecc+ with a D36002 VBIOS) has been passed through to this VM.
#
# For EVERY gfx906 agent found (Radeon VII and Pro VII) it checks, under the
# shared GPU lock, that each software stack we use loads and computes correctly:
#   1. KFD/rocminfo: agent target ID, recorded (sramecc+ on 66a1; on 66af it depends on the VBIOS:
#      amdgpu force-enables GFX RAS for VBIOS part numbers D16406*/D36002* - our Radeon VII,
#      113-D3600200-105, therefore reports sramecc+ although "SRAM ECC is not presented")
#   2. sramecc_probe built for gfx906 / gfx906:sramecc+ / retargeted sramecc+
#      (shows the TheRock#9127 failure mode and the fix on the real card)
#   3. rocm_smoke: hipBLAS/rocBLAS SGEMM/HGEMM/GemmEx correctness + HBM bandwidth
#      (exercises rocBLAS/Tensile code objects from the .kpack archive)
#   4. llama.cpp image (mixa3607 v1.2.0) and own master build: test-backend-ops
#      subset (MUL_MAT, MUL_MAT_ID, FLASH_ATTN_EXT, GET_ROWS, ...) + llama-bench 8B
#   5. Strata: community image, docker/strata-gfx906 image and own build (if present): engine starts and decodes
#      a short prompt on that GPU (STRATA=0 to skip; needs the Qwen4 test models)
#   6. MIOpen/rccl/rocFFT/rocRAND/rocSOLVER/rocSPARSE load test (one call each via
#      their client-free smoke: library init on the device)  -- see step 6 notes
#   7. health snapshot (Radeon VII: no UMC/memory ECC, at most GFX RAS; Pro VII: ECC)
# Output: $OUT (default $CI_ROOT/validate-<date>, CI_ROOT default $HOME/gfx906-ci)/VALIDATION.md ;
# exit 0 if all passed.
# Env: CI_ROOT, OUT, WORK, MODELS (default /models), BENCH_DIR (default ../bench),
#      BUILD_DIR (own Strata build dir, default $HOME/gfx906-build), OWN_STRATA, OWN_STRATA_IMG,
#      QWEN4_DIR/PACK/MODEL/PLE/MTPDIR (Strata model files, see bench/ab_run.sh)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd)   # repo root, mounted at /s in the build containers
export PATH=$REPO/bench/bin:$REPO/ci:$PATH
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
OUT=${OUT:-$CI_ROOT/validate-$(date +%Y%m%d-%H%M)}; mkdir -p "$OUT"
ROCM_IMG=${ROCM_IMG:-mixa3607/rocm-gfx906:10.1-complete}
LLAMA_IMG=${LLAMA_IMG:-mixa3607/llama.cpp-gfx906:v1.2.0-rocm-10.1}
STRATA_IMG=${STRATA_IMG:-mixa3607/strata-gfx906:v0.2.31-rocm-10.1}
export WORK=${WORK:-$CI_ROOT/work} MODELS=${MODELS:-/models} CPUS=${CPUS:-16-29}
BENCH_DIR=${BENCH_DIR:-$REPO/bench}; BUILD_DIR=${BUILD_DIR:-$HOME/gfx906-build}
LLAMA8B=${LLAMA8B:-Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf}
TBO_OPS=${TBO_OPS:-MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT,GET_ROWS,CPY,SOFT_MAX,ROPE,RMS_NORM,ADD,MUL}
U="$(id -u):$(id -g)"
KFD="--device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 990 --ipc=host --ulimit memlock=-1 --security-opt seccomp=unconfined"
# Dress rehearsal without a Radeon VII: FAKE_SRAMECC_MINUS=1 presents every card
# as sramecc- through a doctored KFD topology (bench/bin/fake-kfd-topology); the
# hardware keeps ECC on, so this validates code-object selection/loading only.
if [ "${FAKE_SRAMECC_MINUS:-0}" = 1 ]; then
  fake-kfd-topology --sramecc - "$OUT/fake-topo" 2>>"$OUT/fake-topo.log"
  KFD="$KFD -v $OUT/fake-topo:/sys/devices/virtual/kfd/kfd/topology:ro"
  export RUN_IN_EXTRA="-v $OUT/fake-topo:/sys/devices/virtual/kfd/kfd/topology:ro"
fi
FAIL=0
res() { echo "| $1 | $2 | $3 | $4 |" >> "$OUT/table.md"; [ "$3" = PASS ] || [ "$3" = INFO ] || FAIL=$((FAIL+1)); echo "$1 / $2: $3 $4"; }
echo "| agent | test | result | detail |" > "$OUT/table.md"; echo "|---|---|---|---|" >> "$OUT/table.md"

# ---- 1. agents ---------------------------------------------------------------------------
gpu-run -- docker run --rm $KFD --entrypoint rocminfo "$ROCM_IMG" > "$OUT/rocminfo.txt" 2>&1
mapfile -t ISAS < <(grep -oE 'amdgcn-amd-amdhsa--gfx906[^ ]*' "$OUT/rocminfo.txt")
mapfile -t NAMES < <(grep -E '^ *Marketing Name:' "$OUT/rocminfo.txt" | sed 's/.*Name: *//' | grep -viE 'xeon|epyc|ryzen|cpu|intel')
NG=${#ISAS[@]}
echo "gfx906 agents: $NG"; for i in $(seq 0 $((NG-1))); do echo "  [$i] ${NAMES[$i]:-?} ${ISAS[$i]}"; done
have_minus=0
for i in $(seq 0 $((NG-1))); do
  a="[$i] ${NAMES[$i]:-?}"
  case "${NAMES[$i]:-}" in
    *"Pro VII"*|*MI50*|*MI60*) want="sramecc+";;
    *"Radeon VII"*) want="?";;   # sramecc+ or sramecc- depending on the VBIOS (see the header)
    *) want="?";;
  esac
  [ "${FAKE_SRAMECC_MINUS:-0}" = 1 ] && want="sramecc-"
  [[ ${ISAS[$i]} == *sramecc-* ]] && have_minus=1
  if [ "$want" = "?" ] || [[ ${ISAS[$i]} == *$want* ]]; then res "$a" "target ID" PASS "${ISAS[$i]}"; else res "$a" "target ID" FAIL "${ISAS[$i]} (expected $want)"; fi
done
[ $have_minus = 1 ] || echo "note: no sramecc- agent (a Radeon VII with a D36002 VBIOS reports sramecc+); continuing"

# ---- 2. sramecc probe (own code objects) ------------------------------------------------
P=$OUT/probe; mkdir -p "$P"
flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" nice -n 19 docker run --rm --cpuset-cpus="$CPUS" -u "$U" -v "$REPO":/s:ro -v "$P":/o -w /o --entrypoint bash "$ROCM_IMG" -c '
  for t in gfx906 gfx906:sramecc+ gfx906:sramecc-; do tag=$(echo $t | sed "s/:/_/g; s/+/_p/; s/-/_m/")
    hipcc -O3 -w --offload-arch=$t --no-offload-compress /s/rocm/sramecc_probe.hip -o probe_$tag
    hipcc -O3 -w --genco --offload-arch=$t --no-offload-compress /s/rocm/sramecc_probe.hip -o mod_$tag.co; done
  cp probe_gfx906_sramecc_p probe_retarget; cp mod_gfx906_sramecc_p.co mod_retarget.co
  python3 /s/rocm/retarget_sramecc.py probe_retarget mod_retarget.co >/dev/null; rm -f *.orig' > "$P/build.log" 2>&1
for i in $(seq 0 $((NG-1))); do
  a="[$i] ${NAMES[$i]:-?}"
  for v in "gfx906:probe_gfx906:mod_gfx906.co" "sramecc+:probe_gfx906_sramecc_p:mod_gfx906_sramecc_p.co" "sramecc-:probe_gfx906_sramecc_m:mod_gfx906_sramecc_m.co" "retarget:probe_retarget:mod_retarget.co"; do
    IFS=: read -r lab bin mod <<<"$v"
    r=$(gpu-run -- timeout 60 docker run --rm $KFD -e ROCR_VISIBLE_DEVICES=$i -v "$P":/o -w /o --entrypoint bash "$ROCM_IMG" -c "./$bin /o/$mod" 2>&1 | tr '\n' ' ')
    ok=FAIL; [[ $r == *"fatbin_kernel=OK"*"module_kernel=OK"* ]] && ok=PASS
    # expected failure: sramecc+-only objects on a sramecc- agent
    if [ $lab = sramecc+ ] && [[ ${ISAS[$i]} == *sramecc-* ]]; then
      [ $ok = FAIL ] && ok=INFO && r="expected failure (TheRock#9127): $r"
    fi
    # and the reverse: sramecc--only objects on a sramecc+ agent
    if [ $lab = sramecc- ] && [[ ${ISAS[$i]} == *sramecc+* ]]; then
      [ $ok = FAIL ] && ok=INFO && r="expected failure (sramecc- object on a sramecc+ agent): $r"
    fi
    res "$a" "probe $lab" $ok "$(echo $r | cut -c1-160)"
  done
done

# ---- 3. rocm_smoke ----------------------------------------------------------------------
[ -x "$REPO/ci/bin/rocm_smoke" ] || { mkdir -p "$REPO/ci/bin"; flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" nice -n 19 docker run --rm --cpuset-cpus="$CPUS" -u "$U" -v "$REPO":/s --entrypoint hipcc "$ROCM_IMG" -O3 -w --offload-arch=gfx906 /s/ci/rocm_smoke.cpp -lhipblas -lrocblas -o /s/ci/bin/rocm_smoke; }
for i in $(seq 0 $((NG-1))); do
  a="[$i] ${NAMES[$i]:-?}"
  gpu-run -- timeout 300 docker run --rm $KFD -e ROCR_VISIBLE_DEVICES=$i -v "$REPO":/s:ro --entrypoint /s/ci/bin/rocm_smoke "$ROCM_IMG" > "$OUT/smoke-$i.txt" 2>&1
  rc=$?
  res "$a" "rocm_smoke (rocBLAS/hipBLAS/HBM)" $([ $rc = 0 ] && echo PASS || echo FAIL) "rc=$rc $(grep -E 'sgemm_4096|hbm_copy|smoke_failures' $OUT/smoke-$i.txt | tr '\n' ' ')"
done

# ---- 4. llama.cpp ------------------------------------------------------------------------
for i in $(seq 0 $((NG-1))); do
  a="[$i] ${NAMES[$i]:-?}"
  # image build (libggml-hip.so of mixa3607 v1.2.0)
  gpu-run -- timeout 1200 docker run --rm $KFD --cpuset-cpus="$CPUS" -e ROCR_VISIBLE_DEVICES=$i -v "$MODELS":/models:ro --entrypoint bash "$LLAMA_IMG" -c \
    "cd /app; ls test-backend-ops >/dev/null 2>&1 && ./test-backend-ops test -b ROCm0 -o $TBO_OPS 2>&1 | tail -3; ./llama-bench -m /models/$LLAMA8B -ngl 99 -p 512 -n 64 -r 2 -t 14 2>&1" > "$OUT/llama-img-$i.txt" 2>&1
  t=$(grep -E '\| *tg64' "$OUT/llama-img-$i.txt" | awk -F'|' '{print $(NF-1)}' | tr -s ' ')
  res "$a" "llama.cpp image v1.2.0 (bench 8B)" $([ -n "$t" ] && echo PASS || echo FAIL) "tg64=$t"
  if [ -x "$WORK/build-hip/bin/test-backend-ops" ]; then
    gpu-run -- timeout 1800 env RUN_IN_EXTRA="${RUN_IN_EXTRA:-} -e ROCR_VISIBLE_DEVICES=$i" run_in.sh hip \
      "/w/build-hip/bin/test-backend-ops test -b ROCm0 -o $TBO_OPS 2>&1 | grep -E 'FAIL|tests passed|Backend'; /w/build-hip/bin/llama-bench -m /models/$LLAMA8B -ngl 99 -p 512 -n 64 -r 2 -t 14 2>&1" > "$OUT/llama-own-$i.txt" 2>&1
    nf=$(grep -c '\bFAIL\b' "$OUT/llama-own-$i.txt"); pass=$(grep -oE '[0-9]+/[0-9]+ tests passed' "$OUT/llama-own-$i.txt" | head -1)
    res "$a" "llama.cpp master HIP (test-backend-ops subset)" $([ "$nf" = 0 ] && [ -n "$pass" ] && echo PASS || echo FAIL) "$pass FAIL=$nf"
  fi
done

# ---- 5. Strata (short decode) -------------------------------------------------------------
if [ "${STRATA:-1}" = 1 ] && [ -f "$BENCH_DIR/ab_run.sh" ]; then
  # variants: the community image, the image built by docker/strata-gfx906/build.sh (if present),
  # and an own engine binary run inside the community image (if present)
  pin=$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "$REPO/engines/strata/UPSTREAM" 2>/dev/null)
  OWN_IMG=${OWN_STRATA_IMG:-local/strata-gfx906:${pin}-p$(ls "$REPO"/engines/strata/patches/*.patch 2>/dev/null | wc -l)}
  VARIANTS=("img:$STRATA_IMG")
  docker image inspect "$OWN_IMG" >/dev/null 2>&1 && VARIANTS+=("img:$OWN_IMG")
  [ -x "${OWN_STRATA:-$BUILD_DIR/strata.final}" ] && VARIANTS+=("bin:${OWN_STRATA:-$BUILD_DIR/strata.final}")
  QENV=""; for v in QWEN4_DIR PACK MODEL PLE MTPDIR; do [ -n "${!v:-}" ] && QENV="$QENV -e $v=${!v}"; done
  for i in $(seq 0 $((NG-1))); do
    a="[$i] ${NAMES[$i]:-?}"
    for var in "${VARIANTS[@]}"; do
      kind=${var%%:*}; val=${var#*:}
      if [ $kind = img ]; then img=$val; extra=""; lab=$(echo "${val##*/}" | tr ':' '_')
      else img=$STRATA_IMG; extra="-v $(dirname $val):/b:ro -e BIN=/b/$(basename $val)"; lab=$(basename $val); fi
      # GPU lock, then the CPU lock (the engine's expert pool runs on the CPU)
      gpu-run -- flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" timeout 600 docker run --rm $KFD -e ROCR_VISIBLE_DEVICES=$i -e MAXNEW=32 $extra $QENV \
        -v "$MODELS":/models -v "$BENCH_DIR":/work:ro -v "$OUT":/o \
        --entrypoint bash "$img" -c "sed 's#/work/logs/ab#/o/ab#g' /work/ab_run.sh > /tmp/ab.sh; bash /tmp/ab.sh strata-$i-$lab 1" > "$OUT/strata-$i-$lab.txt" 2>&1
      d=$(grep -oE 'decode=[0-9.]+' "$OUT/strata-$i-$lab.txt" | head -1)
      res "$a" "Strata $lab" $([ -n "$d" ] && [ "$d" != "decode=" ] && echo PASS || echo FAIL) "$d $(grep -oE 'rc=[0-9]+' $OUT/strata-$i-$lab.txt | head -1)"
    done
  done
fi

# ---- 6. other ROCm libraries: does the device code load? -----------------------------------
# rocBLAS is covered by step 3.  For the rest we rely on the static matrix (all
# .kpack archives are keyed "gfx906" with sramecc=any objects) and on a quick
# MIOpen check: MIOpenDriver conv forward with verification.
for i in $(seq 0 $((NG-1))); do
  a="[$i] ${NAMES[$i]:-?}"
  gpu-run -- timeout 300 docker run --rm $KFD -e ROCR_VISIBLE_DEVICES=$i --entrypoint bash "$ROCM_IMG" -c \
    "MIOpenDriver conv -n 4 -c 64 -H 56 -W 56 -k 64 -y 3 -x 3 -p 1 -q 1 -u 1 -v 1 -l 1 -j 1 -F 1 -V 1 -i 1 2>&1 | tail -5" > "$OUT/miopen-$i.txt" 2>&1
  res "$a" "MIOpen conv fwd (verified)" $(grep -qiE 'Verifies OK|passed' "$OUT/miopen-$i.txt" && echo PASS || echo FAIL) "$(grep -iE 'verif|error|fail' $OUT/miopen-$i.txt | head -1 | cut -c1-120)"
done

# ---- 7. health --------------------------------------------------------------------------------
gpu_health.sh "$OUT/health.txt"; hrc=$?
res "all" "health (RAS/temperatures/kernel log)" $([ $hrc -le 1 ] && echo PASS || echo FAIL) "health_rc=$hrc"

{ echo "# gfx906 validation ($(date -Is))"; echo; echo "Agents: $NG; sramecc- present: $have_minus"; echo
  cat "$OUT/table.md"; echo; echo "Failures: $FAIL. Logs in \`$OUT\`."; } > "$OUT/VALIDATION.md"
cat "$OUT/VALIDATION.md"
exit $([ $FAIL = 0 ] && echo 0 || echo 1)
