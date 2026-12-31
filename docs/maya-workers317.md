# DeepSeek V4.1 Flash 1214 · Do delays recur on the same CPU worker?

**Diagnostic 317 · Maya-XS · 31 December 2026.** The [earlier single-session measurements](maya-sample150.md#long-fetch-and-response-intervals) found few long waits for a CPU response. Check whether these waits are material on the current build before using this observer. It tests a scheduling hypothesis. Worker delays, speed and energy on the target machine remain unmeasured.

## What the observer measures

Maya already gives the next available ticket to whichever worker claims it first. Its [CPU pool](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_pool.hpp) can run an entire batch without a particular worker. An idle thread that misses a batch might therefore have little impact. A thread that stops running after taking a ticket can hold up the whole batch.

The [optional patch](../tools/maya-workers317.patch) covers the standard IQ flow on one device, one session and one pool of 14 workers plus the service thread. It checks the 40 trunk layers, 5,120 input values, 2,304 hidden values, IQ1_S gate and IQ1_S or IQ2_XXS down projection. It skips unassigned or ineligible calls and includes all eligible calls in the process. It cannot separate prefill from decode. Collect each task in a fresh process.

The [recorder](../tools/maya_workers317.hpp) takes wall and thread CPU times after the first successful claim and before publishing the local completion count. It measures each participant once per batch. A delay is the positive part of wall time minus CPU time. This can include descheduling, blocking and timer error. Active polling consumes CPU time. Delays before the first claim and idle spinning between batches fall outside this interval. The service thread has a separate counter.

The observer reads each worker's slot after Maya's existing completion barrier. It checks that all tickets were accounted for and emits only aggregate counters at normal pool destruction. No worker identifiers, prompt content, routes or absolute timestamps are written.

## Reading the comparison

The [CPU-only parking test](maya-park320.md) uses simulated observations in this format to check pause expiry and wakeup. This observer never changes participation.

Use adjacent eligible batches whose completion times are at most 8 ms apart. At each of three inclusive thresholds (250 µs, 1 ms and 4 ms), split the previous batch's participating workers by whether they experienced a delay. Keep only workers participating again. Form every pair with one member from each group within the same transition. This gives both rates the same workload mix. For example, two previously delayed workers and three peers contribute six pairs.

| CSV fields | Meaning |
|---|---|
| `slow`, `service` | Delayed worker visits and delayed service-thread visits |
| `last`, `margin_ms` | Times a delayed worker finished strictly last with at least two participants, and the sum of its gaps to the second finisher |
| `near`, `matched` | Adjacent batches within 8 ms and the subset retaining both groups |
| `pairs` | Cross-group worker pairs summed over matched transitions |
| `repeat_pct`, `peer_pct` | Pair-weighted percentages delayed again or newly delayed in the next batch |
| `absent_pct`, `peer_absent_pct` | Fractions of previously delayed workers and peers who took no ticket in the next eligible batch within 8 ms |
| `worker_wall_ms`, `worker_cpu_ms` | Sums across participating background workers during their active spans |
| `batch_ms` | Elapsed time across observed dispatches, including work on the service thread |
| `spin_us` | Actual idle spin setting of the pool. The pinned CPU lane defaults to 20,000 µs unless overridden |

Blank rates have no eligible denominator. One worker can occur in multiple pairs. Pairs are dependent and the threshold rows overlap. The margin includes useful work, and GPU work can overlap it. It cannot be interpreted as a speedup or added to the GPU response wait. Worker CPU time alone cannot establish energy consumption.

## Reproduce and reverse

Start with [the pinned Maya and llama.cpp repositories](maya-pilot.md). The tests use generated matrices and leave both checkouts untouched.

```sh
python3 -B tools/maya_workers317_test.py
python3 -B tools/maya_workers317_check.py --maya "$maya"
python3 -B tools/maya_workers317_check.py --maya "$maya" --native "$llama"
python3 -B tools/maya_workers317_check.py --maya "$maya" --sanitize thread --cxx "$clang"
python3 -B tools/maya_workers317_check.py --maya "$maya" --sanitize address,undefined --cxx "$clang"
python3 -B tools/maya_workers317_check.py --maya "$maya" --llama "$llama" --inputs "$cache" --clang "$clang"
python3 -B tools/maya_workers317_check.py --maya "$maya" --device "$cache" --clang "$clang"
```

* The [deterministic fixture](../tools/maya_workers317_test.cpp) tests repeated delays, swapped workers, missing participants, an all-delayed group and the exact 8 ms boundary. The [reader tests](../tools/maya_workers317_test.py) reject incomplete captures and inconsistent counters.
* The [source checks](../tools/maya_workers317_check.py) passed 22 comparisons per setting on the M1 Max. Each setting checked 133,120 output values and the original ticket counts. The observer recorded 12 qualifying calls. The rest included concurrent, draft, second-device, different-geometry and smaller-pool controls. Synthetic projections also passed AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer with LLVM 23. The linked projections used native CPU kernels and ggml on synthetic weights.
* Enabled and disabled HIP syntax checks passed for Linux x86-64 and gfx906. The [full model device build](../tools/maya_fetch_hip.py) produced identical 15,152-byte objects for `ds4_model.cu` in the original, zero and enabled configurations. The source rollback was byte-exact.

After migration, use the [isolated pilot](maya-pilot.md#measure-and-roll-back) and keep the raw logs private. The plan applies the compile definition to both C++ and HIP units because the optional recorder affects the pool layout.

```sh
python3 -B tools/maya_prepare.py --trial workers317 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
python3 -B tools/maya_workers317.py --task A1 --log "$a1_capture"
python3 -B tools/maya_workers317.py --task B1 --log "$b1_capture"
```

Use an unobserved control, one observation and a second control. Retain the same affinity, spin, worker count and workload. Exclude real traffic, interruptions and failed tasks. Check tools, answers, exact files and tests separately for A1 and B1. Test any later scheduling change without observers and compare sustained decode, time to first token, completed task time, GPU Wh and whole-system joules per task when available.

Only consider changing the queue if recurring delays and last-finisher margins repeat in separate runs alongside material [response waits](maya-sample150.md). Keep the original policy if there is little coverage or the pattern disappears. Set `DS4_TEST_WORKERS317=0` to stop recording. Restore the original binary to remove the instrumentation.
