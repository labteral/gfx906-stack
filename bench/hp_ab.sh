#!/bin/bash
# hp_ab.sh TAG PAGES REPS runner...  -- hugepages A/B: interleave vm.nr_hugepages=0 / PAGES around a runner script
# (e.g. ./run_q4.sh), REPS times; always restores 0 on exit.  Needs sudo.  Env: WORK_DIR (default: this script's directory)
tag=$1; pages=$2; reps=$3; shift 3
trap 'sudo sysctl -q -w vm.nr_hugepages=0; echo "restored: $(grep HugePages_Total /proc/meminfo)"' EXIT
cd "${WORK_DIR:-$(cd "$(dirname "$0")" && pwd)}" || exit 1
for r in $(seq 1 $reps); do for hp in 0 $pages; do
  sudo sysctl -q -w vm.nr_hugepages=$hp
  got=$(grep HugePages_Total /proc/meminfo | awk '{print $2}')
  "$@" ${tag}_hp${hp}_$r > /tmp/hp_run.out 2>&1
  echo "hp=$hp (got $got) $(tail -2 /tmp/hp_run.out | tr "\n" " " | sed -E 's/acc_tpr=\[[^]]*\] //; s/mtp=[0-9.]* //')"
done; done
