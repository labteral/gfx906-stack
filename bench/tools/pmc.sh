#!/bin/bash
# pmc.sh COUNTER... : run fused_gr_bench (T=4, cold 64) once per counter, print the median per kernel
for c in "$@"; do
  rm -rf /tmp/p
  rocprofv3 --pmc $c -d /tmp/p -o r --output-format csv -- /b/build-q4lite/fused_gr_bench 20 4 4 64 > /dev/null 2>&1
  python3 - "$c" <<'PY'
import csv, collections, sys, re
rows=list(csv.DictReader(open("/tmp/p/r_counter_collection.csv")))
agg=collections.defaultdict(list)
for r in rows:
    n=r["Kernel_Name"]
    if "gr_" not in n: continue
    m=re.search(r"(gr_\w+)", n); agg[m.group(1)].append(float(r["Counter_Value"]))
for k,v in sorted(agg.items()):
    v.sort(); print(f"{sys.argv[1]:16s} {k:28s} n={len(v):5d} median={v[len(v)//2]:.1f}")
PY
done
