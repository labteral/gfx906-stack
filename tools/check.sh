#!/usr/bin/env bash
# check.sh [--patches] - repository checks that need no GPU.
#   default:    shell and Python syntax of every tracked script, patch files well-formed, no private data patterns
#   --patches:  also fetch each pinned upstream commit and check that its patch series applies with `git am`
# Environment: GITHUB_TOKEN (optional, raises the API rate limit used to resolve the short pins).
set -uo pipefail
cd "$(dirname "$0")/.."
fail=0
note() { printf '%s\n' "$*"; }
bad() { printf 'FAIL: %s\n' "$*"; fail=1; }

# 1. syntax
while IFS= read -r f; do
  case "$(head -c 64 "$f" | head -1)" in
    '#!'*bash*|'#!'*/sh*) bash -n "$f" || bad "bash -n $f" ;;
    '#!'*python*) python3 -m py_compile "$f" || bad "py_compile $f" ;;
    *) case "$f" in
         *.sh) bash -n "$f" || bad "bash -n $f" ;;
         *.py) python3 -m py_compile "$f" || bad "py_compile $f" ;;
       esac ;;
  esac
done < <(git ls-files | grep -vE '\.(md|patch|json|txt|hip|cpp|c|cu|rules|conf|service|timer|Dockerfile)$|Dockerfile|LICENSE|UPSTREAM|\.gitignore')
note "syntax: checked"

# 2. patches: every hunk header matches its body
python3 - <<'PY' || fail=1
import re, subprocess, sys
bad = 0
for p in subprocess.check_output(["git", "ls-files", "*.patch"], text=True).split():
    lines = open(p, encoding="utf-8", errors="replace").read().split("\n")
    i = 0
    while i < len(lines):
        m = re.match(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@", lines[i])
        if not m:
            i += 1
            continue
        old = int(m.group(1) or 1)
        new = int(m.group(2) or 1)
        i += 1
        while (old > 0 or new > 0) and i < len(lines):
            c = lines[i][:1]
            if c == " " or lines[i] == "":
                old -= 1
                new -= 1
            elif c == "-":
                old -= 1
            elif c == "+":
                new -= 1
            elif c == "\\":
                pass
            else:
                break
            i += 1
        if old or new:
            print(f"FAIL: malformed hunk in {p} near line {i}")
            bad = 1
sys.exit(bad)
PY
note "patch hunks: checked"

# 3. privacy: private address ranges, home directories and credentials must not be committed
if git grep -nIE '(^|[^0-9.])(10\.[0-9]+\.[0-9]+\.[0-9]+|192\.168\.[0-9]+\.[0-9]+|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]+\.[0-9]+)([^0-9]|$)|/home/[a-z]|gh[opsu]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY' -- . ':!tools/check.sh' | grep -vE '172\.17\.0\.[0-9]+'; then
  bad "private data pattern found (see lines above)"
fi
note "privacy: checked"

# README charts match docs/data
python3 tools/charts.py --check || fail=1
note "charts: checked"
python3 tools/check_deepseek.py || fail=1
python3 tools/maya_rounds142.py || fail=1
python3 tools/maya_rounds142_test.py || fail=1
python3 -B tools/maya_requests164.py || fail=1
python3 -B tools/maya_requests164_test.py || fail=1
python3 -B tools/serial327.py || fail=1
python3 -B tools/serial327_test.py || fail=1
python3 -B tools/serial_clock330_test.py || fail=1
python3 -B tools/maya_bonus166_counts.py || fail=1
python3 -B tools/maya_bonus166_counts_test.py || fail=1
python3 -B tools/maya_queue169_test.py || fail=1
python3 -B tools/maya_pair179_test.py || fail=1
python3 -B tools/maya_sum204_test.py || fail=1
python3 -B tools/maya_pack206_test.py || fail=1
python3 -B tools/maya_second207_test.py || fail=1
python3 -B tools/maya_mask208_test.py || fail=1
python3 -B tools/maya_next184.py || fail=1
python3 -B tools/maya_reserve183_test.py || fail=1
python3 -B tools/maya_ready169.py || fail=1
python3 -B tools/maya_inline174_test.py || fail=1
python3 -B tools/maya_ack177_test.py || fail=1
python3 -B tools/maya_split193_test.py || fail=1
python3 -B tools/maya_resident209_counts.py || fail=1
python3 -B tools/maya_resident209_test.py || fail=1
python3 -B tools/maya_flags178_test.py || fail=1
python3 tools/maya_ne143.py || fail=1
python3 tools/maya_lane145.py || fail=1
python3 -B tools/maya_perm255.py || fail=1
python3 -B tools/maya_sign269.py || fail=1
python3 -B tools/maya_pick271_test.py || fail=1
python3 -B tools/maya_pick271.py --work | cmp - docs/data/maya-pick271-work.csv || fail=1
python3 -B tools/maya_stop272.py | cmp - docs/data/maya-stop272-work.csv || fail=1
python3 -B tools/maya_step273.py | cmp - docs/data/maya-step273-work.csv || fail=1
python3 -B tools/maya_addr276.py | cmp - docs/data/maya-addr276-work.csv || fail=1
python3 -B tools/maya_addr276.py --window | cmp - docs/data/maya-addr276-window.csv || fail=1
python3 -B tools/maya_perm292.py | cmp - docs/data/maya-perm292-work.csv || fail=1
python3 -B tools/maya_down293.py | cmp - docs/data/maya-down293-work.csv || fail=1
python3 -B tools/maya_grid296.py | cmp - docs/data/maya-grid296-work.csv || fail=1
python3 -B tools/gfx906_occupancy.py || fail=1
python3 -B tools/gfx906_probe.py || fail=1
python3 -B tools/qwen4_probe.py || fail=1
python3 -B tools/maya_zero310.py || fail=1
python3 -B tools/maya_quant311.py | cmp - docs/data/maya-quant311.csv || fail=1
python3 -B tools/maya_quant311.py --rounding-table | cmp - docs/data/maya-round314.csv || fail=1
python3 -B tools/maya_quant312.py | cmp - docs/data/maya-quant312.csv || fail=1
python3 -B tools/maya_quant312_test.py || fail=1
python3 -B tools/maya_bands313_model.py | cmp - docs/data/maya-bands313.csv || fail=1
python3 -B tools/maya_bands313_model.py --coverage | cmp - docs/data/maya-bands313-coverage.csv || fail=1
python3 -B tools/maya_bands313_test.py || fail=1
if command -v "${CXX:-c++}" >/dev/null; then
  python3 -B tools/gfx906_occupancy_test.py || fail=1
  python3 -B tools/gfx906_probe_test.py || fail=1
  python3 -B tools/qwen4_probe_test.py || fail=1
  python3 -B tools/qwen4_wait316_test.py || fail=1
  python3 -B tools/maya_workers317_test.py || fail=1
fi
python3 -B tools/maya_fold258.py || fail=1
python3 -B tools/maya_group261.py || fail=1
python3 -B tools/maya_group261_counts.py | cmp - docs/data/maya-group261-work.csv || fail=1
python3 tools/maya_stream144_audit.py || fail=1
python3 tools/maya_stream144_test.py || fail=1
python3 tools/maya_visible146_test.py || fail=1
python3 tools/maya_origin147_report.py || fail=1
python3 tools/maya_prepare_test.py || fail=1
python3 tools/maya_startup155_test.py || fail=1
python3 tools/maya_fixed171_test.py || fail=1
python3 tools/maya_static171.py || fail=1
python3 tools/maya_width156_test.py || fail=1
python3 tools/maya_calibration157.py || fail=1
python3 tools/maya_linux_test.py || fail=1
python3 -B tools/maya_buffers.py || fail=1
python3 tools/maya_slots.py --check || fail=1
python3 tools/maya_groups153.py || fail=1
python3 tools/maya_cache_replay.py > /dev/null || fail=1
python3 tools/maya_cache_oracle.py > /dev/null || fail=1
python3 tools/maya_layer_budget.py > /dev/null || fail=1
python3 -B tools/maya_halves159_test.py || fail=1
python3 -B tools/maya_sample150_test.py || fail=1
python3 -B tools/maya_wait315.py | cmp - docs/data/maya-wait315.csv || fail=1
python3 -B tools/maya_wait315_test.py || fail=1
python3 -B tools/maya_width321.py | cmp - docs/data/maya-width321.csv || fail=1
python3 -B tools/maya_width321_test.py || fail=1
python3 -B tools/host_pressure318_test.py || fail=1
python3 -B tools/maya_ticks226_test.py || fail=1
python3 -B tools/maya_cost230_test.py || fail=1
python3 -B tools/maya_halves159.py | cmp - docs/data/maya-halves159.csv || fail=1
python3 -B tools/maya_capacity160_test.py || fail=1
python3 -B tools/maya_capacity215_test.py || fail=1
python3 -B tools/maya_capacity215.py --csv | cmp - docs/data/maya-capacity215.csv || fail=1
python3 -B tools/maya_ring217_test.py || fail=1
python3 -B tools/maya_ring217.py --csv | cmp - docs/data/maya-ring217.csv || fail=1
python3 -B tools/maya_room219_test.py || fail=1
python3 -B tools/maya_room219.py --csv | cmp - docs/data/maya-room219.csv || fail=1
python3 -B tools/maya_look220_test.py || fail=1
python3 -B tools/maya_look220.py --csv | cmp - docs/data/maya-look220.csv || fail=1
python3 -B tools/maya_lead280_test.py || fail=1
python3 -B tools/maya_lead280.py --csv | cmp - docs/data/maya-lead280.csv || fail=1
python3 -B tools/maya_forecast288_test.py || fail=1
python3 -B tools/maya_forecast288.py --csv | cmp - docs/data/maya-forecast288-summary.csv || fail=1
python3 -B tools/maya_budget289_test.py || fail=1
python3 -B tools/maya_budget289.py | cmp - docs/data/maya-budget289-summary.csv || fail=1
python3 -B tools/maya_balance229_test.py || fail=1
python3 -B tools/maya_balance229.py | cmp - docs/data/maya-balance229-summary.csv || fail=1
python3 -B tools/maya_copies231_test.py || fail=1
python3 -B tools/maya_copies231.py | cmp - docs/data/maya-copies231-summary.csv || fail=1
python3 -B tools/maya_copies231.py --pack237 | cmp - docs/data/maya-pack237-summary.csv || fail=1
python3 -B tools/maya_copies231.py --line246 | cmp - docs/data/maya-line246-summary.csv || fail=1
python3 -B tools/maya_copies231.py --trit281 | cmp - docs/data/maya-trit281-summary.csv || fail=1
python3 -B tools/maya_choice240_test.py || fail=1
python3 -B tools/maya_choice240.py | cmp - docs/data/maya-choice240-summary.csv || fail=1
python3 -B tools/maya_refresh241_test.py || fail=1
python3 -B tools/maya_refresh241.py | cmp - docs/data/maya-refresh241-summary.csv || fail=1
python3 -B tools/maya_planes232_test.py || fail=1
python3 -B tools/maya_tile236_test.py || fail=1
python3 -B tools/maya_pair248_test.py || fail=1
python3 -B tools/maya_stage251_test.py || fail=1
python3 -B tools/maya_read286_test.py || fail=1
python3 -B tools/maya_duo290_test.py || fail=1
python3 -B tools/maya_scales303_test.py || fail=1
python3 -B tools/maya_scale_budget303.py | cmp - docs/data/maya-scales303-budget.csv || fail=1
python3 -B tools/maya_cap304.py | cmp - docs/data/maya-cap304.csv || fail=1
python3 -B tools/maya_cap304_test.py || fail=1
python3 -B tools/qwen4_slots291_test.py || fail=1
python3 -B tools/maya_signs263_test.py || fail=1
python3 -B tools/maya_auto264_test.py || fail=1
python3 -B tools/maya_share253_counts.py | cmp - docs/data/maya-share253-summary.csv || fail=1
python3 -B tools/maya_fan270.py | cmp - docs/data/maya-fan270-summary.csv || fail=1
python3 -B tools/maya_fan270_test.py || fail=1
python3 -B tools/maya_lane254_test.py || fail=1
python3 -B tools/maya_calls256_test.py || fail=1
python3 -B tools/maya_calls287_test.py || fail=1
python3 -B tools/maya_replace249_test.py || fail=1
python3 -B tools/maya_replace249.py | cmp - docs/data/maya-replace249-summary.csv || fail=1
python3 -B tools/maya_replace249.py --trit281 | cmp - docs/data/maya-replace283-summary.csv || fail=1
python3 -B tools/maya_replace249.py --trit281 --overall | cmp - docs/data/maya-replace283-overall.csv || fail=1
python3 -B tools/maya_restore284.py || fail=1
python3 -B tools/maya_restore284_test.py || fail=1
python3 -B tools/maya_cpu250_test.py || fail=1
python3 -B tools/maya_cpu250.py | cmp - docs/data/maya-cpu250-summary.csv || fail=1
python3 -B tools/maya_build242.py | cmp - docs/data/maya-build242-summary.csv || fail=1
python3 -B tools/maya_build242.py --trit281 | cmp - docs/data/maya-build282-summary.csv || fail=1
python3 -B tools/maya_planes233_test.py || fail=1
python3 -B tools/maya_even161_test.py || fail=1
python3 -B tools/maya_query165.py || fail=1
python3 tools/maya_predict.py > /dev/null || fail=1
python3 tools/maya_retention.py > /dev/null || fail=1
python3 tools/maya_policy_test.py || fail=1
python3 tools/maya_vote138.py || fail=1
python3 -B tools/maya_admit172.py || fail=1
python3 -B tools/maya_ties175.py || fail=1
python3 -B tools/maya_value187.py || fail=1
python3 -B tools/maya_cadence197.py || fail=1
python3 -B tools/maya_context198.py || fail=1
python3 -B tools/maya_match329.py || fail=1
python3 -B tools/maya_match329_test.py || fail=1
python3 -B tools/maya_draft306.py || fail=1
python3 tools/maya_q6_inventory.py || fail=1
python3 tools/maya_q6_isa.py || fail=1
python3 -B tools/maya_row162.py || fail=1
python3 tools/maya_hip_build.py || fail=1
python3 tools/maya_policy_replay.py > /dev/null || fail=1
python3 tools/maya_reuse_test.py || fail=1
python3 tools/maya_reuse.py > /dev/null || fail=1
python3 tools/maya_admission.py > /dev/null || fail=1
python3 tools/maya_draft_trim.py > /dev/null || fail=1
python3 tools/maya_anchor135.py || fail=1
python3 -B tools/maya_ramp180_test.py || fail=1
python3 -B tools/maya_rewrite185.py || fail=1
python3 -B tools/maya_rewrite186.py || fail=1
python3 -B tools/maya_session188.py || fail=1
python3 -B tools/maya_overlap192.py || fail=1
python3 tools/maya_pair133.py || fail=1
python3 tools/maya_fetch_hip.py || fail=1
python3 -B tools/maya_burst302.py || fail=1
python3 -B tools/maya_burst302_test.py || fail=1
python3 tools/maya_fetch_isa.py >/dev/null || fail=1
python3 tools/maya_xq134.py > /dev/null || fail=1
python3 tools/qwen4_isa.py >/dev/null || fail=1
python3 tools/qwen4_offline.py || fail=1
python3 tools/qwen4_hip_build.py || fail=1
python3 tools/qwen4_head.py || fail=1
python3 -B tools/qwen4_pair163.py || fail=1
python3 -B tools/qwen4_suffix181.py || fail=1
python3 -B tools/qwen4_reset182.py || fail=1
python3 -B tools/qwen4_select194.py || fail=1
python3 -B tools/qwen4_mapped205.py || fail=1
python3 -B tools/qwen4_fc210.py || fail=1
python3 -B tools/qwen4_wave212.py || fail=1
python3 -B tools/qwen4_mixed216.py || fail=1
python3 -B tools/qwen4_half221.py || fail=1
python3 -B tools/qwen4_hc235.py --check-table || fail=1
python3 -B tools/qwen4_hcq262.py --check-table || fail=1
python3 -B tools/qwen4_hcq262.py --hcf266 --check-table || fail=1
python3 -B tools/qwen4_dense267.py --check-table || fail=1
python3 -B tools/qwen4_barrier274.py || fail=1
python3 -B tools/qwen4_rows275.py || fail=1
python3 -B tools/qwen4_out277.py || fail=1
python3 -B tools/qwen4_lds243.py --check-table || fail=1
python3 -B tools/qwen4_spill245.py || fail=1
python3 -B tools/qwen4_wide252.py --check-table || fail=1
python3 -B tools/gfx906_dpp195.py || fail=1
python3 -B tools/maya_attn199.py || fail=1
python3 -B tools/qwen4_safe173.py || fail=1
python3 tools/qwen4_diag.py || fail=1
python3 -B tools/qwen4_wait316_check.py || fail=1
python3 -B tools/qwen4_windows322_check.py || fail=1
python3 -B tools/qwen4_shadow325.py || fail=1
python3 -B tools/qwen4_issue326.py || fail=1
python3 -B tools/qwen4_promote328.py || fail=1
python3 -B tools/qwen4_upload331.py || fail=1
python3 -B tools/qwen4_windows322_test.py || fail=1
if command -v clang++ >/dev/null; then
  python3 tools/qwen4_alignment.py || fail=1
  python3 -B tools/qwen4_hc235.py || fail=1
  python3 -B tools/qwen4_hcq262.py || fail=1
  python3 -B tools/qwen4_hcq262.py --hcf266 || fail=1
  python3 -B tools/qwen4_dense267.py || fail=1
  python3 -B tools/qwen4_lds243.py || fail=1
  python3 -B tools/qwen4_load244.py || fail=1
  python3 -B tools/qwen4_wide252.py || fail=1
  python3 -B tools/qwen4_fold257.py || fail=1
  python3 -B tools/qwen4_fold278.py || fail=1
  python3 -B tools/qwen4_dest285.py || fail=1
  python3 -B tools/qwen4_slots291.py || fail=1
  python3 -B tools/qwen4_batch298.py || fail=1
  python3 -B tools/qwen4_iq299.py || fail=1
  python3 -B tools/qwen4_sign305.py || fail=1
  python3 -B tools/qwen4_fold307.py || fail=1
  python3 tools/qwen4_q6.py --repack || fail=1
else
  note "Qwen4 vector alignment and Q6_K checks skipped (require Clang++)"
fi

# 4. patch series apply on their pinned upstream commits
if [ "${1:-}" = "--patches" ]; then
  pin() { awk 'NF && $1 !~ /^#/ {print $1; exit}' "$1"; }
  full_sha() {  # repo short-sha
    local auth=()
    [ -n "${GITHUB_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $GITHUB_TOKEN")
    curl -fsSL "${auth[@]}" "https://api.github.com/repos/$1/commits/$2" | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])'
  }
  series() {  # name repo short-sha patch...
    local name=$1 repo=$2 short=$3; shift 3
    local sha w
    sha=$(full_sha "$repo" "$short") || { bad "$name: cannot resolve $short"; return; }
    w=$(mktemp -d)
    git init -q "$w"
    if ! git -C "$w" fetch -q --depth 1 "https://github.com/$repo.git" "$sha"; then bad "$name: fetch $sha"; rm -rf "$w"; return; fi
    git -C "$w" checkout -q FETCH_HEAD
    if git -C "$w" -c user.name=check -c user.email=check@example.invalid am -q "$@" >/dev/null 2>&1; then
      note "$name: $# patch(es) apply on $short"
      if [ "$name" = strata ]; then
        python3 -B tools/qwen4_diag.py --strata "$w" || bad "Qwen4 diagnostic patch checks failed"
        python3 -B tools/qwen4_wait316_check.py --strata "$w" || bad "Qwen4 wait observer mismatch"
        python3 -B tools/qwen4_windows322_check.py --strata "$w" || bad "Qwen4 window writer mismatch"
        python3 -B tools/qwen4_shadow325.py --strata "$w" || bad "Qwen4 shadow publication mismatch"
        python3 -B tools/qwen4_issue326.py --strata "$w" || bad "Qwen4 expert issuer mismatch"
        python3 -B tools/qwen4_promote328.py --strata "$w" || bad "Qwen4 adaptive refill mismatch"
        python3 -B tools/qwen4_upload331.py --strata "$w" || bad "Qwen4 combined upload source mismatch"
      fi
      if [ "$name" = strata ] && command -v clang++ >/dev/null; then
        python3 -B tools/qwen4_head.py --strata "$w" || bad "Qwen4 verifier head or CPU checks failed"
        python3 -B tools/qwen4_pair163.py --strata "$w" || bad "Qwen4 verifier paired reductions failed"
        python3 -B tools/qwen4_staged154.py --strata "$w" || bad "Qwen4 staged expert grid check failed"
        python3 -B tools/qwen4_fold257.py --strata "$w" || bad "Qwen4 fused expert reduction mismatch"
        python3 -B tools/qwen4_fold278.py --strata "$w" || bad "Qwen4 down reduction mismatch"
        python3 -B tools/qwen4_dest285.py --strata "$w" || bad "Qwen4 down destination mismatch"
        python3 -B tools/qwen4_slots291.py --strata "$w" || bad "Qwen4 single-position down mismatch"
        python3 -B tools/qwen4_batch298.py --strata "$w" || bad "Qwen4 multiple-position down mismatch"
        python3 -B tools/qwen4_iq299.py --strata "$w" || bad "Qwen4 IQ4_XS gate/up mismatch"
        python3 -B tools/qwen4_sign305.py --strata "$w" || bad "Qwen4 IQ2_XXS signed table mismatch"
        python3 -B tools/qwen4_fold307.py --strata "$w" || bad "Qwen4 IQ2_XXS reduction mismatch"
        python3 -B tools/qwen4_barrier274.py --strata "$w" || bad "Qwen4 expert LDS barrier mismatch"
        python3 -B tools/qwen4_rows275.py --strata "$w" || bad "Qwen4 activation copy mismatch"
        python3 -B tools/qwen4_out277.py --strata "$w" || bad "Qwen4 down activation copy mismatch"
        python3 -B tools/qwen4_single189.py --strata "$w" || bad "Qwen4 one-row route and plan check failed"
        python3 -B tools/qwen4_select194.py --strata "$w" || bad "Qwen4 selector or plan mismatch"
        python3 -B tools/qwen4_select194.py --strata "$w" --dpp || bad "Qwen4 DPP selector or plan mismatch"
        python3 -B tools/qwen4_finite196.py --strata "$w" || bad "Qwen4 malformed router row check failed"
        python3 -B tools/qwen4_odd201.py --strata "$w" || bad "Qwen4 odd projection or launch mismatch"
        python3 -B tools/qwen4_mapped205.py --strata "$w" || bad "Qwen4 mapped MTP input copy mismatch"
        python3 -B tools/qwen4_fc210.py --strata "$w" || bad "Qwen4 MTP projection or dispatch mismatch"
        python3 -B tools/qwen4_wave212.py --strata "$w" || bad "Qwen4 paired activation or dispatch mismatch"
        python3 -B tools/qwen4_mixed216.py --strata "$w" || bad "Qwen4 three-row mixed reduction mismatch"
        python3 -B tools/qwen4_half221.py --strata "$w" || bad "Qwen4 half-block projection mismatch"
        python3 -B tools/qwen4_pools234.py --strata "$w" || bad "Qwen4 scratch ownership or initialization mismatch"
        python3 -B tools/qwen4_suffix181.py --strata "$w" || bad "Qwen4 suffix checks failed"
        python3 -B tools/qwen4_reset182.py --strata "$w" || bad "Qwen4 reset checks failed"
      fi
    else
      bad "$name: series does not apply on $short"
    fi
    rm -rf "$w"
  }
  # Compile the suffix drafter, IQ planner and native CPU arithmetic from pinned blobs.
  maya_check() (
    local w sha llama
    w=$(mktemp -d) || exit 1
    trap 'rm -rf -- "$w"' EXIT
    sha=$(PYTHONPATH=tools python3 -c 'from maya_anchor135 import PIN; print(PIN)') || exit 1
    llama=$(PYTHONPATH=tools python3 -c 'from maya_cpu_offline import LLAMA; print(LLAMA)') || exit 1
    git init -q "$w" &&
      git -C "$w" fetch -q --depth=1 https://github.com/mw00/project-maya.git "$sha" &&
      python3 tools/maya_anchor135.py --maya "$w" &&
      python3 -B tools/maya_rewrite186.py --maya "$w" &&
      python3 -B tools/maya_session188.py --maya "$w" &&
      python3 tools/maya_cpu_offline.py --maya "$w" &&
      python3 -B tools/maya_queue169.py --maya "$w" &&
      python3 -B tools/maya_pair179.py --maya "$w" &&
      python3 -B tools/maya_bands313.py --maya "$w" &&
      python3 -B tools/maya_workers317_check.py --maya "$w" &&
      python3 -B tools/maya_park320.py --maya "$w" &&
      python3 -B tools/maya_sum204.py --maya "$w" &&
      python3 -B tools/maya_pack206.py --maya "$w" &&
      python3 -B tools/maya_mask208.py --maya "$w" &&
      python3 -B tools/maya_balance229.py --maya "$w" >/dev/null &&
      python3 -B tools/maya_inline174.py --maya "$w" &&
      python3 -B tools/maya_landing324.py --maya "$w" &&
      python3 -B tools/maya_ack177.py --maya "$w" &&
      python3 -B tools/maya_split193.py --maya "$w" &&
      python3 -B tools/maya_resident209.py --maya "$w" &&
      python3 -B tools/maya_flags178.py --maya "$w" &&
      python3 -B tools/maya_flags178.py --maya "$w" --nap227 &&
      python3 -B tools/maya_flags178.py --maya "$w" --bank228 &&
      python3 -B tools/maya_ring213.py --maya "$w" &&
      python3 -B tools/maya_room219.py --maya "$w" &&
      python3 -B tools/maya_lifetime214.py --maya "$w" &&
      python3 -B tools/maya_buffers.py --maya "$w" &&
      python3 -B tools/maya_route190.py --maya "$w" &&
      python3 -B tools/maya_route190.py --maya "$w" --dpp &&
      python3 -B tools/maya_finite191.py --maya "$w" &&
      python3 -B tools/maya_attn199.py --maya "$w" &&
      python3 -B tools/maya_shape200.py --maya "$w" &&
      python3 -B tools/maya_shape200.py --hot --maya "$w" &&
      python3 -B tools/maya_shape200.py --dual --maya "$w" &&
      python3 tools/maya_vote138.py --maya "$w" &&
      python3 -B tools/maya_admit172.py --maya "$w" &&
      python3 -B tools/maya_even161.py --maya "$w" &&
      python3 -B tools/maya_bonus166.py --maya "$w" &&
      python3 -B tools/maya_bonus166.py --maya "$w" --point167 &&
      python3 tools/maya_q6.py --maya "$w" &&
      python3 tools/maya_scope158.py --maya "$w" &&
      python3 -B tools/maya_row165.py --maya "$w" &&
      python3 -B tools/maya_row162.py --maya "$w" &&
      python3 tools/maya_rounds142.py --maya "$w" &&
      python3 tools/maya_origin147.py --maya "$w" &&
      python3 tools/maya_width156.py --maya "$w" &&
      python3 tools/maya_ne143.py --maya "$w" &&
      python3 tools/maya_ne143_math.py --maya "$w" &&
      python3 tools/maya_lane145_math.py --maya "$w" &&
      python3 tools/maya_lane145_math.py --maya "$w" --perm255 &&
      python3 tools/maya_lane145_math.py --maya "$w" --step273 &&
      python3 tools/maya_lane145_math.py --maya "$w" --step273 --perm255 &&
      python3 tools/maya_lane145_math.py --maya "$w" --addr276 &&
      python3 tools/maya_lane145_math.py --maya "$w" --addr276 --perm255 &&
      python3 tools/maya_lane145_math.py --maya "$w" --perm292-fill &&
      python3 tools/maya_lane145_math.py --maya "$w" --perm292 &&
      python3 tools/maya_lane145_math.py --maya "$w" --gate295 &&
      python3 tools/maya_lane145_math.py --maya "$w" --cap297 &&
      python3 -B tools/maya_sign269_math.py --maya "$w" &&
      python3 -B tools/maya_pick271_math.py --maya "$w" &&
      python3 -B tools/maya_pick271_math.py --maya "$w" --stop272 &&
      python3 -B tools/maya_pick271_math.py --maya "$w" --down293-8k &&
      python3 -B tools/maya_pick271_math.py --maya "$w" --down293 &&
      python3 -B tools/maya_pick271_math.py --maya "$w" --code294 &&
      python3 -B tools/maya_pick271_math.py --maya "$w" --grid296 &&
      python3 -B tools/maya_fold258_math.py --maya "$w" &&
      python3 -B tools/maya_group261_math.py --maya "$w" &&
      python3 tools/maya_six149.py --maya "$w" &&
      python3 tools/maya_sample150.py --maya "$w" &&
      python3 -B tools/maya_ticks226.py --maya "$w" &&
      python3 -B tools/maya_cost230.py --maya "$w" &&
      python3 tools/maya_live152.py --maya "$w" &&
      python3 tools/maya_live152.py --wave222 --maya "$w" &&
      python3 tools/maya_groups153.py --maya "$w" &&
      python3 tools/maya_groups153_math.py --maya "$w" &&
      { if command -v clang++ >/dev/null; then python3 tools/maya_fetch_hip.py --host --maya "$w"; fi; } &&
      { if command -v clang++ >/dev/null; then python3 -B tools/maya_burst302.py --host --maya "$w"; fi; } &&
      python3 tools/maya_iq1_single.py --maya "$w" --planes232 > "$w/iq1-single.csv" &&
      python3 tools/maya_iq1_bench.py --maya "$w" --check --workers 15 &&
      python3 tools/maya_iq1_bench.py --maya "$w" --check --workers 15 --simd-delta &&
      python3 tools/maya_iq1_bench.py --maya "$w" --check --workers 15 --planes232 &&
      python3 tools/maya_iq1_single.py --maya "$w" --tile236 | cmp - docs/data/maya-iq1-single.csv &&
      python3 tools/maya_iq1_bench.py --maya "$w" --check --workers 15 --tile236 &&
      python3 tools/maya_iq1_single.py --maya "$w" --pack237 | cmp - docs/data/maya-iq1-single.csv &&
      python3 tools/maya_iq1_bench.py --maya "$w" --check --workers 15 --pack237 &&
      python3 tools/maya_iq1_single.py --maya "$w" --line246 | cmp - docs/data/maya-iq1-single.csv &&
      python3 tools/maya_iq1_bench.py --maya "$w" --check --workers 15 --line246 &&
      python3 tools/maya_iq1_single.py --maya "$w" --trit281 | cmp - docs/data/maya-iq1-single.csv &&
      python3 tools/maya_iq1_bench.py --maya "$w" --check --workers 15 --trit281 &&
      python3 tools/maya_iq1_single.py --maya "$w" --pair248 | cmp - docs/data/maya-iq1-single.csv &&
      python3 tools/maya_iq1_bench.py --maya "$w" --check --workers 15 --pair248 &&
      python3 tools/maya_iq1_single.py --maya "$w" --stage251 | cmp - docs/data/maya-iq1-single.csv &&
      python3 tools/maya_iq1_bench.py --maya "$w" --check --workers 15 --stage251 &&
      python3 tools/maya_iq1_single.py --maya "$w" --index259 | cmp - docs/data/maya-iq1-single.csv &&
      python3 tools/maya_iq1_bench.py --maya "$w" --check --workers 15 --index259 &&
      python3 -B tools/maya_signs263.py --maya "$w" &&
      python3 -B tools/maya_planes233.py --maya "$w" &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial tile238 &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial pack239 &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial line247 &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial trit282 &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial tile286 &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial line286 &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial trit286 &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial duo290 &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial cap304 &&
      python3 -B tools/maya_duo290.py --maya "$w" &&
      python3 -B tools/maya_scales303.py --maya "$w" &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial pair248 &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial stage251 &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial index259 &&
      python3 -B tools/maya_share253.py --maya "$w" &&
      python3 -B tools/maya_build242.py --maya "$w" &&
      python3 -B tools/maya_build242.py --trit281 --maya "$w" &&
      python3 -B tools/maya_restore284.py --maya "$w" &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial tile242 &&
      python3 -B tools/maya_planes233.py --maya "$w" --trial pack242 &&
      git init -q "$w/llama" &&
      git -C "$w/llama" fetch -q --depth=1 https://github.com/ggml-org/llama.cpp.git "$llama" &&
      python3 -B tools/maya_quant311.py --maya "$w" --llama "$w/llama" &&
      python3 -B tools/maya_quant312.py --maya "$w" --llama "$w/llama" --matrix --pool-check &&
      python3 tools/maya_prepare.py --check --maya "$w" --llama "$w/llama" &&
      python3 -B tools/maya_calls256.py --matrix --maya "$w" --llama "$w/llama" &&
      python3 -B tools/maya_calls287.py --reader tile286 --matrix --maya "$w" --llama "$w/llama" &&
      python3 -B tools/maya_calls287.py --reader line286 --matrix --maya "$w" --llama "$w/llama" &&
      python3 -B tools/maya_calls287.py --reader trit286 --matrix --maya "$w" --llama "$w/llama" &&
      python3 -B tools/maya_calls287.py --reader duo290 --matrix --maya "$w" --llama "$w/llama" &&
      python3 -B tools/maya_zero310.py --maya "$w" --llama "$w/llama" &&
      python3 tools/maya_cpu_offline.py --maya "$w" --native "$w/llama" &&
      python3 -B tools/maya_queue169.py --maya "$w" --native "$w/llama" &&
      python3 -B tools/maya_pair179.py --maya "$w" --native "$w/llama" &&
      python3 -B tools/maya_bands313.py --maya "$w" --native "$w/llama" &&
      python3 -B tools/maya_workers317_check.py --maya "$w" --native "$w/llama" &&
      python3 -B tools/maya_park320.py --maya "$w" --native "$w/llama" &&
      python3 -B tools/maya_sum204.py --maya "$w" --native "$w/llama"
  )
  maya_check || bad "Maya patch or host checks failed"
  root=$PWD
  series strata Niko1221/Strata "$(pin engines/strata/UPSTREAM)" "$root"/engines/strata/patches/*.patch
  series strata-dsv41 Niko1221/Strata "$(pin engines/strata-dsv41/UPSTREAM)" "$root"/engines/strata-dsv41/*.patch
  series llama.cpp ggml-org/llama.cpp "$(pin engines/llama.cpp/UPSTREAM)" "$root"/engines/llama.cpp/patches/*.patch
  if [ -f engines/llama.cpp/vulkan/UPSTREAM ]; then
    series llama.cpp-vulkan ggml-org/llama.cpp "$(pin engines/llama.cpp/vulkan/UPSTREAM)" "$root"/engines/llama.cpp/vulkan/*.patch
  fi
fi

[ $fail = 0 ] && note "all checks passed"
exit $fail
