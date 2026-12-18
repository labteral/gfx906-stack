#!/bin/bash
# ab_server.sh "armA|build-suffix|ENV=.." "armB|..." ... - interleaved A/B of llama-server builds/settings
# with the 512-token chat (chat512.py, NREQ requests per run, server timings), ROUNDS rounds.
# MODELS_LIST lines: "name|gguf under MODELS|extra llama-server args" (e.g. the MTP args).
# GPU lock then CPU lock per run.  Env: ROUNDS (3), NREQ (2), OUT, WORK, MODELS, CI_ROOT, CTX (8192)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
export WORK=${WORK:-$CI_ROOT/work} MODELS=${MODELS:-/models} CPUS=${CPUS:-0-29}
OUT=${OUT:-$CI_ROOT/llamacpp-abs-$(date +%Y%m%d-%H%M)}; mkdir -p "$OUT"
export PATH=$REPO/bench/bin:$REPO/ci:$PATH
ROUNDS=${ROUNDS:-3}; NREQ=${NREQ:-2}; CTX=${CTX:-8192}
: "${MODELS_LIST:?MODELS_LIST: lines name|gguf|extra llama-server args}"
printf 'round\tmodel\tarm\tdecode_tps\taccept\n' > "$OUT/raw.tsv"
for r in $(seq 1 "$ROUNDS"); do
  while IFS='|' read -r mname gguf extra; do
    [ -n "$mname" ] || continue
    for arm in "$@"; do
      IFS='|' read -r aname suf envs <<<"$arm"
      f=$OUT/r$r-$mname-$aname.txt
      gpu-run -- flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" run_in.sh hip \
        "env $envs /w/build-hip$suf/bin/llama-server -m /models/$gguf -ngl 99 -fa on -c $CTX -np 1 -t 14 --port 18080 --host 127.0.0.1 $extra > /tmp/server.log 2>&1 & sp=\$!
         python3 /s/engines/llama.cpp/bench/chat512.py http://127.0.0.1:18080 $NREQ || tail -20 /tmp/server.log; kill \$sp; wait
         grep -oE 'draft acceptance = [0-9.]+' /tmp/server.log | tail -1" > "$f" 2>&1
      v=$(grep -oE 'decode_tps_median=[0-9.]+' "$f" | cut -d= -f2); a=$(grep -oE 'draft acceptance = [0-9.]+' "$f" | awk '{print $4}')
      printf '%s\t%s\t%s\t%s\t%s\n' "$r" "$mname" "$aname" "${v:-FAIL}" "${a:--}" | tee -a "$OUT/raw.tsv"
    done
  done <<< "$MODELS_LIST"
done
python3 - "$OUT/raw.tsv" <<'EOF' | tee "$OUT/summary.md"
import collections, statistics, sys
d = collections.defaultdict(list); acc = collections.defaultdict(list); arms = []
for l in list(open(sys.argv[1]))[1:]:
    r, m, a, v, ac = l.rstrip("\n").split("\t")
    if a not in arms: arms.append(a)
    if v != "FAIL": d[(m, a)].append(float(v))
    if ac not in ("-", ""): acc[(m, a)].append(float(ac))
print("| model | " + " | ".join("%s chat512 tok/s median [min-max] (n), accept" % a for a in arms) + " |")
print("|---|" + "---:|" * len(arms))
for m in sorted({m for (m, a) in d}):
    cells = []
    for a in arms:
        v = d.get((m, a), [])
        ac = acc.get((m, a), [])
        cells.append(("%.2f [%.2f-%.2f] (%d)" % (statistics.median(v), min(v), max(v), len(v)) if v else "-") +
                     (", %.2f" % statistics.median(ac) if ac else ""))
    print("| %s | %s |" % (m, " | ".join(cells)))
EOF
