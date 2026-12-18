#!/bin/bash
# ab.sh - interleaved A/B of llama.cpp HIP builds/settings with llama-bench.
#   ab.sh "armA|build-suffix|ENV=.. ENV2=.." "armB|..." ...      (arms)
# Each round runs every arm once (llama-bench -r 1, pp512 + tg128) per model, ROUNDS rounds,
# so drift (temperature, other users) spreads over all arms.  Median and range per arm.
# GPU lock then CPU lock per run.  Env: MODELS_LIST ("name|gguf|extra args" lines), ROUNDS (5),
#   OUT (default $CI_ROOT/llamacpp-ab-<date>), WORK, MODELS, CI_ROOT, TESTS ("-p 512 -n 128")
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
CI_ROOT=${CI_ROOT:-$HOME/gfx906-ci}
export WORK=${WORK:-$CI_ROOT/work} MODELS=${MODELS:-/models} CPUS=${CPUS:-0-29}
OUT=${OUT:-$CI_ROOT/llamacpp-ab-$(date +%Y%m%d-%H%M)}; mkdir -p "$OUT"
export PATH=$REPO/bench/bin:$REPO/ci:$PATH
ROUNDS=${ROUNDS:-5}; TESTS=${TESTS:--p 512 -n 128}
: "${MODELS_LIST:?MODELS_LIST: lines name|gguf under MODELS|extra llama-bench args}"
printf 'round\tmodel\tarm\ttest\tts\n' > "$OUT/raw.tsv"
for r in $(seq 1 "$ROUNDS"); do
  while IFS='|' read -r mname gguf extra; do
    [ -n "$mname" ] || continue
    for arm in "$@"; do
      IFS='|' read -r aname suf envs <<<"$arm"
      f=$OUT/r$r-$mname-$aname.txt
      gpu-run -- flock "${GFX906_CPU_LOCK:-/tmp/gfx906-cpu.lock}" run_in.sh hip \
        "env $envs /w/build-hip$suf/bin/llama-bench -m /models/$gguf -ngl 99 -fa 1 $TESTS -r 1 -t 14 $extra -o md 2>&1" > "$f" 2>&1
      grep -E '^\|' "$f" | grep -vE 'model|---' | awk -F'|' -v r=$r -v m=$mname -v a=$aname \
        '{t=$(NF-2); v=$(NF-1); gsub(/ /,"",t); split(v,x,"±"); gsub(/ /,"",x[1]); printf "%s\t%s\t%s\t%s\t%s\n", r, m, a, t, x[1]}' >> "$OUT/raw.tsv"
    done
  done <<< "$MODELS_LIST"
done
python3 - "$OUT/raw.tsv" <<'EOF' | tee "$OUT/summary.md"
import collections, statistics, sys
d = collections.defaultdict(list)
for l in list(open(sys.argv[1]))[1:]:
    r, m, a, t, v = l.split("\t"); d[(m, t, a)].append(float(v))
arms = []
for (m, t, a) in d:
    if a not in arms: arms.append(a)
print("| model | test | " + " | ".join("%s median [min-max] (n)" % a for a in arms) + " | %s vs %s |" % (arms[-1], arms[0]))
print("|---|---|" + "---:|" * len(arms) + "---:|")
for m, t in sorted({(m, t) for (m, t, a) in d}):
    cells, meds = [], []
    for a in arms:
        v = d.get((m, t, a), [])
        if v:
            meds.append(statistics.median(v)); cells.append("%.2f [%.2f-%.2f] (%d)" % (meds[-1], min(v), max(v), len(v)))
        else:
            meds.append(None); cells.append("-")
    delta = "%+.1f%%" % (100 * (meds[-1] / meds[0] - 1)) if meds[0] and meds[-1] else ""
    print("| %s | %s | %s | %s |" % (m, t, " | ".join(cells), delta))
EOF
