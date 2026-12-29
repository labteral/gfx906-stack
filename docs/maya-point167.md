# Send five draft IDs with the sampler launch

**Experiment 167 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The [optional HIP patch](../tools/maya-point167.patch) replaces two explicit input copies with five integers passed by value. For the selected windows, one kernel evaluates the five proposals and samples the next token in parallel. The host reads six results once. This is an independent alternative to [experiment 166](maya-bonus166.md). Apply one at a time.

## Cost per eligible window

| Host operations | Original | Existing verifier with extra row (166) | By-value kernel (167) |
|---|---:|---:|---:|
| Explicit input copies | 2 | 2 | 0 |
| Bytes in those copies | 3,900 | 4,680 | 0 |
| Draft IDs passed by value | 0 | 0 | 20 bytes |
| Sampler launches when all five survive | 2 | 1 | 1 |
| Stream waits when all five survive | 2 | 1 | 1 |
| Result bytes when all five survive | 24 | 24 | 24 |
| Result bytes on rejection | 20 | 24 | 24 |
| Unused draws on rejection | 0 | 1 | 1 |

A point proposal gives its draft token probability one and every other token zero. The first five rows therefore need only the IDs. The original host code sends five 776-byte lists and five 4-byte IDs. The new launch still has argument traffic. The table counts the explicit API calls and the draft payload, excluding the driver's internal transfers.

Rows 0–4 keep the original acceptance and residual arithmetic. Row 5 takes the plain draw with the original seed and counter plus five. A rejection returns the first mismatch. Later draws cannot advance a shared generator because the sampler uses a counter per row. The original host and sampler paths handle every other shape, multiple sequences, multiple devices, penalties, bias, log probabilities, sampled draft distributions, FLy and greedy decoding.

## Why this is a secondary test

The [archived width counts](data/maya-bonus166.csv) show 522 fully accepted windows out of 612 in A1 and 559 out of 646 in B1 at width six. The archive cannot establish exact eligibility. Even if every one qualified, this one change would have to save the following amounts to reach 30 tok/s on its own.

| One session | [Engine rate](data/maya-requests164.csv) | Decode time to save | Required per full window if savings came only from its second wait |
|---|---:|---:|---:|
| A1 agent | 22.610 tok/s | 112.03 s | 214.61 ms |
| B1 coding | 23.923 tok/s | 103.24 s | 184.68 ms |

For a fixed output, subtract tokens divided by 30 from the measured engine duration. Divide that gap by the full-window count, holding everything else fixed. These required savings exceed the mean duration of a [whole verification round](maya-rounds142.md) across all widths in each task. Width-six rounds can have different costs. Prioritize direct measurements of weight reads, expert work and verification yield. The sampler's contribution requires a separate timed comparison.

## What was verified

Only thread zero needs two 64-element FP64 tables after selection. The new kernel stores one pair per workgroup in shared memory. The original verification kernel declares 1,040 bytes of private storage per thread and 12,824 shared bytes per workgroup. The new one declares zero private bytes and 13,848 shared bytes. It uses 32 vector and 59 scalar registers with zero compiler-reported spills. The binary metadata describes allocations. It cannot determine traffic or stall time.

* The [CPU harness](../tools/maya_bonus166.cpp) exercises the actual dispatch, five-ID argument, launch wrapper, post-selection code and Philox draws. It replaces the GPU radix selection with sorted finite candidates and records stream calls. All 12,480 synthetic windows matched with the flag off and on, including 9,360 eligible completed windows, 3,647 fully accepted windows and 240 injected peer failures. ASan and UBSan passed. These checks cover all prefix lengths, counter wrap, tied scores and fallbacks.
* The [Linux link](data/maya-point167-linux.csv) rebuilds the two affected objects with LLVM 23.1.8 for `gfx906:sramecc+:xnack-`. The 96-unit baseline reproduces the earlier digest. The trial adds 18,856 bytes. The [inspector](../tools/maya_point167.py) requires 32 identical images, matching code and resource counts for all four existing sampler kernels, one new kernel, the 20-byte by-value argument, registration and a launch reference. The CPU check cannot establish device arithmetic parity.

Use [pinned sources and cached compiler inputs](maya-linux.md).

```sh
python3 -B tools/maya_bonus166.py --point167 --maya "$maya"
python3 -B tools/maya_bonus166.py --point167 --maya "$maya" --sanitize --cxx "$clang"
python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link" --clang "$clang" --point167 > point167.csv
cmp point167.csv docs/data/maya-point167-linux.csv
```

## Reversible hardware comparison

Prepare `--trial point167` with the [pilot tool](maya-pilot.md). Compile the model and sampler with `-DDS4_TEST_POINT167=1` on HIP wave64. Run a fixed-seed diagnostic first with `DS4_TEST_POINT167_AUDIT=1`. In separate processes use `DS4_TEST_POINT167=0`, `1`, `0`. Exclude warmup from each complete log.

```sh
python3 -B tools/maya_bonus166.py --point167 --log "$before" --active 0
python3 -B tools/maya_bonus166.py --point167 --log "$trial" --active 1
python3 -B tools/maya_bonus166.py --point167 --log "$after" --active 0
```

Require identical tokens on fixed logits and matching accepted prefixes, residual draws, tool results and output files. Set `DS4_TEST_POINT167_AUDIT=0` before timing. Compare [matched requests](maya-requests164.md), TTFT, wall time and GPU energy with one session each of A1 and B1. Unset the switches and restart with the original executable for rollback. No hardware throughput or power result is available.
