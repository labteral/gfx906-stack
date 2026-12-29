# Maya XS · CPU expert blocks on rank 131

[Opt-in patch](../tools/maya_cpu_hblock.patch) · [Host test](../tools/maya_cpu_offline.cpp) · [Runner](../tools/maya_cpu_offline.py) · [Job counts](data/maya-cpu-offline.csv) · [Native checks](data/maya-cpu-native.csv)

**Result.** Each eligible IQ entry uses 89 pool jobs instead of 117, excluding the existing input jobs. Gate/up completion updates drop from 36 to 9. With the actual Maya CPU operators and ggml on arm64, both schedules produced identical quantized buffers and 2,641,920 identical FP32 outputs across 36 cases. All weights and inputs were generated locally. No Xeon timing, live quality, throughput or energy result follows from these counts.

## Where the time goes

The [row budget calculation](../tools/maya_row_budget.py) joins the public [decode counters](data/maya-decode.csv) and [request totals](data/maya-resume.csv) for requests of at least 32 generated tokens. These are previous 131 measurements in milliseconds per verified row. The CPU and head-wait intervals overlap.

| Session | Verified rows | CPU | Head wait | Effective | Budget at 30 tok/s |
|---|---:|---:|---:|---:|---:|
| A1 solo | 12,097 | 19.83 | 33.47 | 37.60 | 28.33 |
| B1 solo | 14,153 | 19.10 | 32.31 | 36.01 | 28.71 |
| B1 repeat, quality failure | 19,169 | 18.47 | 31.47 | 34.48 | 29.66 |

The two passing sessions need 9.27 and 7.30 ms less per row at unchanged rows per token. Even if every saved CPU millisecond shortened decode by one millisecond, that would take roughly 47% and 38% of CPU time. Job counts alone cannot predict that saving.

## Dependency and change

Line numbers refer to the lab build of rank 131, which also includes optional recoded copies. At 22456–22549 the CPU receives the picks left after streaming. The engine groups them by expert in entries of up to eight slots. Its CPU timer includes the final weighted sum. The dispatcher at 17522–17524 and 16129–16133 sends the two XS formats to `cpu_experts_iq`, including IQ1_S gate/up with IQ2_XXS down. The mixed MXFP4 function is a different branch.

The [133 patch](../tools/maya-pair133.patch) pairs PCIe reads. [134](../tools/maya-xq134.patch) selects how to schedule input quantization based on distinct CPU input rows. This patch applies directly to 131. It changes only the IQ flow after the input mode has been selected. Routing, input jobs, ordering, output slot numbers and reductions stay intact.

With one node, 5,120 input values, 2,304 hidden values and 64-row jobs, lines 16743–16866 schedule 36 gate/up jobs, one whole-entry hidden quantization job and 80 down jobs. Each gate/up job publishes its completion to the same entry counter. Whole-entry quantization waits for all 36 and writes one ready flag. Down jobs wait on that flag.

The patch gives one worker four consecutive 64-row calls. For block `b`, both IQ1_S matrix bases advance by `b * 256 * 1000` bytes. Local row `r` therefore reads the original row `256*b + r`. The worker quantizes that tile immediately into block `b` of each slot's existing output buffer. This uses the independent-block contract in `ds4_gguf_cpu.hpp` and the same offsets as the parallel hidden quantization at 16784–16798. Every 256-value block has one writer. Each producer performs a release increment on the entry's ready counter. All updates are atomic read-modify-writes, so the acquire that observes nine synchronizes with all nine releases. All producers are claimed before down jobs. Workers never enqueue nested pool work.

| Work per eligible entry | 131 | Patched |
|---|---:|---:|
| Gate/up kernel calls | 36 | 36 |
| Pool jobs excluding input | 117 | 89 |
| Completion increments | 36 | 9 |
| Whole-entry quantization jobs | 1 | 0 |
| Down jobs | 80 | 80 |
| Hidden quantizer calls per slot | 1 | 9 |
| Hidden Q8_K blocks per slot | 9 | 9 |

The 9,216-byte FP32 write and subsequent read per slot move from shared `c_xhd` to a worker-local tile of at most 8 KiB. The layer still allocates `c_xhd`. The patch saves no weight bytes. Larger jobs can worsen load balance, adjacent 292-byte blocks can share cache lines, and the extra quantizer calls have a cost.

## Eligibility and scale

Only the exact process setting `DS4_TEST_CPU_HBLOCK=1` opts in. The flow must already be active, with one node, the XS dimensions and types above, 64-row bands, a 1,000-byte gate/up row, nine independent 292-byte Q8_K blocks, no fast-copy table and in-window inputs. Require `9 * entries >= 2 * pool_size`, including the caller. This experimental guard gives at least two producer jobs per worker on average. At 15 workers the cutoff is four **entries**, independent of the window width. All other cases keep the original schedule.

The [published fixed-order replay](data/maya-retention.csv) has 588,460 nonresident groups and 175,811 planned pulls in 40 layers over 1,815 windows and 6,255 rows. This leaves 412,649 CPU groups. Assuming the above configuration, one batch per layer-window and no other exclusions, batches with fewer than four entries can account for at most `3 * 40 * 1815` groups. At least 194,849 groups (47.2%) would qualify. Each group needs at least one entry, giving a conditional lower bound of 5,455,772 fewer jobs, about 872 per replay row. The replay mixes prompt and decode work. The live 131 counters cannot establish actual coverage.

The [batch census in experiment 169](maya-queue169.md) resolves the earlier lower bound under the same grouping assumptions. Batches of four or more account for 45,937 layer and window pairs and 364,554 CPU entries. Experiment 169 separately tests assigning down jobs by readiness while keeping whole-vector quantization.

## Reproduce offline

Use Python 3, Git, tar, a C++20 compiler and CMake 3.24 or newer. The runner reads pinned objects from local clones, even when a different branch is checked out. It reconstructs the public rank 131 source with the 105, 123 and 131 patches, verifies five CPU headers, restricts the diff to the complete `cpu_experts_iq` method and checks byte-exact reversal. A similar mixed-format method has almost the same job loop, so successful patch application alone is insufficient. Git fetches are only needed for the initial clones.

```sh
git init -q "$maya"
git -C "$maya" fetch --depth=1 https://github.com/mw00/project-maya.git 51748ca0ee993e970e7dd15f06bbac624531e102
git init -q "$llama"
git -C "$llama" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git 3cf03257f219afbe7334045ff7c6a06ac68c627d
python3 -B tools/maya_cpu_offline.py --maya "$maya"
python3 -B tools/maya_cpu_offline.py --maya "$maya" --native "$llama"
CXX="$CLANGXX" python3 -B tools/maya_cpu_offline.py --maya "$maya" --sanitize address,undefined
CXX="$CLANGXX" python3 -B tools/maya_cpu_offline.py --maya "$maya" --sanitize thread
```

Set `maya` and `llama` to two distinct new temporary directories for the fetches, or skip the fetches if the objects are already available. No weights, live prompts, GPU or model server are required.

### Real arithmetic

[Native harness](../tools/maya_cpu_native.cpp) · [Build options](../tools/maya_cpu_native.cmake)

The CPU-only build links `ds4_iq_cpu.cpp`, Maya's native expert library and ggml. Both methods run through the extracted pool, flow counters, node dispatch and row selectors. The fixture supplies valid packed IQ blocks with deterministic finite scales, four distinct experts, zero and nonzero inputs, a padded stride, automatic and explicit order, and clamped and unclamped activation. It checks every quantized byte, output, guard region and the job-count difference with assertions enabled in Release. The grouped path must leave the shared hidden FP32 scratch untouched.

| Input schedule | Down weights | Cases | Slots | FP32 values compared | Jobs removed |
|---|---|---:|---:|---:|---:|
| Serial | IQ1_S | 9 | 129 | 660,480 | 1,008 |
| Serial | IQ2_XXS | 9 | 129 | 660,480 | 1,008 |
| Queued | IQ1_S | 9 | 129 | 660,480 | 1,008 |
| Queued | IQ2_XXS | 9 | 129 | 660,480 | 1,008 |

Each row crosses 1, 4 and 15 workers with expert groups of one, mixed lengths from one to three, and eight slots. This isolates the arithmetic and scheduling contract. The fixture replaces affinity and storage, omits the model server, and never invokes the device. Rerun on the target architecture with its build flags before promotion.

### Checking the single-token dispatch

The native check also builds an instrumented copy of [experiment 139](maya-iq1-single.md). It counts active rows at entry to the new AVX2 branch. The eight-block startup fixture cannot contribute to either count. The commands below refer to the same `maya` and `llama` directories.

```sh
python3 -B tools/maya_cpu_offline.py --maya "$maya" --native "$llama"
```

For this additional comparison only, `DS4_IQ_OWN=1`, `DS4_IQ_AVX2=1` and `DS4_FAST_IQ1S=0` select the AVX2 candidate where Maya accepts its ggml parity check. The flags exclude a faster VNNI implementation that can bypass this code. They are test controls. Do not copy them into the serving configuration.

For each input schedule the expected count is 331,776 gate and up rows and 184,320 down rows. There are four singleton entries in the one-token fixture and two in the mixed fixture, three worker counts and two schedules for hidden values. Gate and up apply to both down formats. Only one down format uses IQ1_S. The runner compares 258 output vectors and 258 quantized hidden vectors byte for byte per input schedule, then discards them. If Maya declines the AVX2 path, both counters must remain zero and the result is marked `fallback only`. This was the outcome on arm64. Only a separate [timed test](maya-iq1-bench.md) on the target CPU can establish a speed change.

### Scheduler stress tests

The default harness substitutes small deterministic projections and a 292-byte block quantizer to cover more edge cases quickly. To test the lab source with the optional copy table, pass the path to the model source and the matching `src/ds4` directory as two positional arguments in place of `--maya`.

The standard run used Apple Clang 15 on arm64. Set `CLANGXX` to a local compiler with working sanitizer runtimes. Clang 23 passed both sanitizer runs. Only the ThreadSanitizer fixture adds a 10 µs backoff in `cpu_relax` to limit instrumented spinning. No wall times from the fixture are used.

Across 546 comparisons in the CSV, 412 selected the grouped path. Quantized buffers, padding and down outputs matched byte for byte. The cases cover 1, 4 and 15 workers, both down types, explicit and automatic order, a split expert, 128 entries, alternate bands, two nodes and the original flow check. Seven additional flag controls kept the original schedule. With queued inputs, 815 eligible entries across 103 cases removed 22,820 jobs. The 2,209 eligible slots added 17,672 quantizer calls with unchanged block counts. The CSV counts jobs passed to `run_nodes` only. The flow-check row includes the second evaluation.

A separate negative control injects token index 16. In 131 the IQ input loop collects only indices below 16, yet the extra input would share the hidden slot overwritten during the first evaluation. Both original and patched routines fail their internal repeat comparison for this synthetic case. Decode clamps the width at line 22302. The patch excludes the case and leaves that pre-existing behavior unchanged. No live decode failure was established.

**Rollback.** Unset the switch before process startup to restore the original schedule. The runner checks `git apply --reverse --check` and byte-exact reversal in its disposable tree. Source SHA-256 checks follow.

| Source | Before | After |
|---|---|---|
| Public | `2bbe628d9eca6f487edbe8c9366375c48d957f04ebad158d563fc4a8d1eb28bc` | `8ca24ed76d0e9e5e78e77cd5323baf54339da0dea702c6986a0d06bedf60cf57` |
| Lab | `b591030b2757e5b1fea1c43e567f59ed260102bf5d7ea5e8518b2f5d78f0be21` | `51d5d124fe2fc9f09f8e32fea1510fc784d88af024ddfdb200ce2e2429be9a20` |

Keep the switch off by default. A future target evaluation should compare the original and grouped schedules with identical placement and input policy. First require zero discrepancies with `DS4_CPU_FLOW_CHECK=1` on actual kernels. Then disable the check for alternating timing runs and measure eligible entries, CPU and effective time per verified row, and task correctness separately.

[Linux x86-64 verification](https://github.com/labteral/gfx906-stack/actions/runs/52442091690) recorded both expected counts with queue 0 and queue 1. The separate 15-worker parity check also passed. CI records correctness only.
