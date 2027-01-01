# Preparing one Radeon VII experiment

The [source preparation tool](../tools/maya_prepare.py) makes an isolated directory for **one** candidate and its matched control. It never loads a model, starts a server, installs software or changes a driver. The portable [release recipe](../tools/package-maya.sh) stays on planner 105.

The public control applies [105](../tools/maya-plan105.patch), [123](../tools/maya-cache123.patch), [131](../tools/maya-rank131.patch) and the [serial counter](maya-rounds142.md). It omits the private branch's optional recoded copies. The predictor also needs a private, model-specific coefficient file. Rebuild and measure a fresh control. The historical 22.610 and 23.923 tok/s apply only to the original sessions.

## Prepare offline

Use local repositories containing [Maya 51748ca0](https://github.com/mw00/project-maya/tree/51748ca0ee993e970e7dd15f06bbac624531e102) and [llama.cpp 3cf03257](https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d). Working copies can have local changes. Git exports the exact revisions. Choose a new directory outside the checkouts.

```sh
python3 -B tools/maya_prepare.py --check --maya "$maya" --llama "$llama"
python3 -B tools/maya_prepare.py --trial triple141 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
```

The first command applies and reverses each overlay in turn and checks the restored sources against a clean export. The second writes `maya/`, `llama.cpp/` with the required ggml sources, and `plan.json`. The plan records source and patch digests, the recipe digest, compile definitions, process overrides, the required coefficient file size and the control → trial → control order. Verification rejects a modified plan or tree. The tool refuses to overwrite an existing destination.

## Choose the test

For `grid296` or `cap297`, the [standalone IQ1_S probe](gfx906-probe308.md) compares both controls on fixed synthetic inputs before a live session. It runs only with an explicit device action.

For CPU trials, check the [input sharing patterns](maya-fan270.md) before choosing a layout. The three original four-expert cases match only 1.45% of active calls in the last replay interval at widths 1–6.

For static copies, [check complete CPU calls](maya-read286.md#complete-cpu-calls) with the original, packed and revised readers. Verify resident, partial and bypassed selections before timing the agent.

Before timing `stage251`, `share253` or `index259` with an agent, use the [complete CPU call check](maya-share253.md#isolating-index-calculation) to distinguish input reuse and index calculation from the cost of worker coordination.

For IQ2_XXS down, first run the [whole CPU comparison](maya-signs263.md#comparing-complete-cpu-calls). It tests the XS sessions' IQ1_S setting and the bare HIP default separately. Use `iq2v263` and `signs263` to isolate the reader with fixed tables. Use the 265 plans to test against automatic selection with the XS sessions' IQ1_S setting.

The [CPU and transfer replay](maya-balance229.md) quantifies the risk of changing the split before measuring the new host. Hold the original planner fixed for the first implementation comparison. The [replay with static RAM copies](maya-choice240.md) checks this decision for both reader layouts.

| Name | What changes | Executables | First check |
|---|---|---:|---|
| [sample150](maya-sample150.md) | Sample three layers every eighth eligible forward | 1 | Diagnostic only, check complete triples and observer cost |
| [ticks226](maya-sample150.md#separating-two-waits-inside-fetch) | Time the publication poll and matrix readiness polls within fetch | 1 | Diagnostic only. Check the per-device clock, matching triples and zero-pull windows |
| [cost230](maya-balance229.md#measure-the-two-lanes-together) | Pair warm CPU calls and transfers on the host clock | 1 | Diagnostic only. Check the footer, both formats and the overlap by group |
| [stage251](maya-pair248.md#linux-build) | Keep the paired scale shuffle in a register and move correction earlier | 1 | First Linux reader to time. Require fused correction and both post-setup markers |
| [iq2v263, signs263](maya-signs263.md) | Compare Maya IQ2 v1 and paired Q8 halves for single-position IQ2_XXS down | 1 shared | Test each against the two-table reader. Check the mode, 2,304 columns, exact output and actual row range |
| [width265, iq2v265, signs265](maya-signs263.md#automatic-control-in-the-engine) | Change only IQ2 calibration width or one single-position down reader | 1 shared | Check automatic choices and mode in all three fresh processes. Reject changed control paths |
| [index259](maya-pair248.md#direct-grid-indices) | Place each high field directly at bit 8 in the existing 11-bit index | 1 | Keep Q8 preparation local. Compare to the original and bracket against stage251 separately |
| [share253](maya-share253.md) | Prepare Q8 blocks once across jobs and experts | 1 | Compare against stage251 in the same binary. Match both projections and FMA mode across three starts |
| [pair248](maya-pair248.md) | Pair adjacent Q8 chunks using the original IQ1_S weights | 1 | No extra mask. Require fused correction and both post-setup markers |
| [planes233](maya-copies231.md#isolated-maya-pilot) | Read static copies for single-position IQ1_S groups on the CPU | 1 | Private 1 or 4 GB selection. Check RAM, zero skips and both dispatch markers |
| [tile238](maya-tile236.md#one-activation-for-gate-and-up) | Share one Q8 transpose across gate/up with 70-byte copies | 1 | Use the 238 mask and both projection markers |
| [line247](maya-tile236.md#one-activation-for-gate-and-up) | Interleave gate/up with scales embedded in 64-byte copies | 1 | Use only the 247 mask. Verify both markers and 1 or 4 GB counts |
| [pack239](maya-tile236.md#one-activation-for-gate-and-up) | Use the same interleaving with 62-byte copies | 1 | Use the 239 mask, check the larger selection fits and verify both markers |
| [trit282](maya-tile236.md#one-activation-for-gate-and-up) | Use 58-byte copies with two setup tables | 1 | Use only the 282 mask. Verify both markers and 1 or 4 GB counts |
| [tile286, line286 or trit286](maya-read286.md) | Move scale correction ahead of the dots at 70, 64 or 58 bytes | 2 each | Keep copies enabled. Check both `--verbose` build IDs with `--reader-plan` and the same mask in every process |
| [duo290](maya-read286.md#pairing-adjacent-outputs) | Pair adjacent 70-byte rows with fused correction | 2 | Compare against `tile286` with the same `tile238` mask, FMA mode 1 or 3 and `--reader-plan` |
| [cap304](maya-cap304.md) | Limit CPU copy reads while RAM also feeds PCIe | 1 | Same `duo290` reader, `tile238` mask, bandwidth and rate. Verify the shared build ID and selection marker with `--reader-plan` and `--cap304` |
| [tile242 or pack242](maya-tile236.md#preparing-the-copies-with-a-table) | Build 70-byte or 62-byte copies with a 16 KiB table | 1 each | Keep the reader and mask fixed. Check build time and table modes 0, 1, 0 |
| [width156](maya-width156.md) | Measure serial round time by width, context band and draft source | 1 | Diagnostic only, reconcile each span with the round counters |
| [bonus166](maya-bonus166.md) | Sample the sixth row in the same verification launch | 1 | With the same seed check every prefix and its next token, then disable diagnostic logging |
| [point167](maya-point167.md) | Pass five proposal IDs by value and share two probability tables per block | 1 | Check the sampler object, all six results and the number of eligible windows |
| [pack206](maya-pack206.md) | Return new DSpark IDs and scores together at each confidence check | 1 | Compare both payloads with independent reads and check early stops, then disable the audit |
| [triple141](maya-fetch-hip.md) | Three mapped reads per group | 2 | Same fetched matrix bytes and first landing |
| [triple178](maya-burst302.md) | Three reads per group with separate success and failure flags | 2 | Compare with flags178. Verify success, failure and direct access |
| [burst302](maya-burst302.md) | Copy two contiguous groups per wave at the two Maya-XS sizes | 2 | Compare with triple178. Check matrix bytes, plans and time after readiness |
| [inline174](maya-inline174.md) | The service thread signals fully mapped matrices | 1 | Verify all landing bytes, check eligible and late counts, then disable the audit |
| [ack177](maya-ack177.md) | Start each mapped copy early and wait for its final reader flag | 1 | Check mode counts, slot contents and timeouts with the original reader |
| [split193](maya-split193.md) | Transfer mapped down weights while computing gate/up | 1 | Four to six positions, completed matrix receipts, exact landings and correct stream order |
| [resident209](maya-resident209.md) | Run resident groups during fetch and combine once | 1 | Four to six positions, disjoint plans, exact partials, final order and event reuse |
| [flags178](maya-flags178.md) | Give success and failure separate sequence fields | 2 | Check both channel boundaries in the isolated fetch fixture before timing |
| [nap227](maya-flags178.md#what-peers-do-while-they-wait) | Pause a peer only after a failed poll | 2 | Both builds enable flags178. Check immediate delivery and delayed wakeups |
| [bank228](maya-flags178.md#what-peers-do-while-they-wait) | Pick a flag using the high sequence bits and read both outcomes from it | 2 | Compare against flags178. Check all four banks and restart between builds |
| [ring213](maya-events213.md#prefill-ring) | Check event completion before reusing a prefill slot | 2 | Exercise a wrap in one layer, inspect the counters and compare prefix scores |
| [lifetime214](maya-events213.md#model-teardown) | Release the auxiliary stream and five events during teardown | 2 | Isolated load and unload cycles only. An unknown stream state stops the process |
| [light223](maya-buffers.md#maya-xs-prompt-storage) | Combine int8 rows and their scales in a smaller allocation | 2 | Confirm matching gate/up and down outputs with 384 experts, the original cache size and no allocation errors |
| [scratch224](maya-buffers.md#partial-allocation-failure) | Release successful allocations after a later failure | 2 | Verify successful calls, diagnostics and a clean retry on an isolated test device |
| [limit225](maya-buffers.md#mxfp4-row-coverage) | Use the actual light kernel limit for MXFP4 tiles | 2 | Requires MXFP4 groups. Check every row against the matching reference before any timing |
| [vote138](maya-policy.md) | Expert retention and transfer ties | 1 | No extra capacity or future route data |
| [mask208](maya-mask208.md) | Reuse current expert membership during slot selection | 1 | Audit against the complete six-pick rows, check every transfer destination |
| [even161](maya-even161.md) | Redistribute 56 recent slots within their original formats | 1 | Audit all three allocations, pinned RAM and borrowed prompt space |
| [iq1](maya-iq1-single.md) | Single-token AVX2 IQ1_S dot product | 2 | AVX2 dispatch and exact row output |
| [scope158-wo_b](maya-scope158.md) | Q6_K layout in the second output projection only | 1 | Exactly 40 output matrices packed |
| [row162](maya-row162.md) | Whole rows in the same output projection | 1 | Exact 64-byte alignment and all 40 upload markers |
| [scope158-wq_b](maya-scope158.md) | Q6_K layout in the second query projection only | 1 | Exactly 40 query matrices packed |
| [row165](maya-row165.md) | Align query code planes within each 1,050-byte row | 1 | All 40 query markers with the correct layout and no padding |
| [q6140](maya-q6.md) | All eligible dense Q6_K matrices | 1 | Same allocations and exact prefix scores |
| [gate143](maya-ne143.md) | Two or three entries for gate/up | 1 | Gate selected, down switch off |
| [lane145](maya-lane145.md) | Wave64 exchange of input indices | 2 | Persistent IQ1_S gate/up launch |
| [perm255](maya-perm255.md) | Select four IQ1_S weights per byte permutation | 2 | Verify persistent gate/up launches and check single-position waits separately |
| [step273, perm273](maya-step273.md) | End the two gate/up loops at the first unused position | 2 each | Use the original decoder for step273. Both perm273 builds use perm255. Check the five-slot allocation and the one-position launch separately. |
| [addr276, perm276](maya-addr276.md) | Stage input and scale pointers once per group | 2 each | Compare against step273 and perm273 respectively. Check the wider shared reads and the change to flat loads, especially with just one active input. |
| [perm292-fill, perm292](maya-perm292.md) | Load four IQ1_S entries together, optionally expand both byte selectors | 2 each | Both controls use perm276. Check actual persistent grid sizes, shared traffic and active blocks per compute unit. |
| [down293-8k, down293](maya-down293.md) | Share Q8 row addresses and decode IQ1_S down weights with byte permutations | 2 each | Compare each table against stop272. Test 8 KiB first. Record the grid size and active waves for each build. |
| [code294](maya-down293.md#two-ternary-values-in-one-byte) | Encode both trits in one selector byte at the first fill | 2 | Bracket with down293-8k at the same shared memory size. Check signed products and exact outputs. |
| [gate295](maya-perm292.md#paired-codes-in-gate-and-up-projections) | Use paired trits in gate and up only | 2 | Bracket with perm292-fill. Check scalar register use, occupancy, grid size and exact outputs. |
| [grid296](maya-grid296.md) | Request five waves per SIMD for four-slot IQ1_S down | 2 | Bracket with code294. Check actual blocks per CU, grid sizes, table fills and exact outputs. |
| [cap297](maya-grid296.md#gate-and-up) | Request four waves per SIMD for four-slot IQ1_S gate/up | 2 | Bracket with gate295 alone. Check actual grids, both matrix orders, sparse plans and energy per correct task. |
| [sign269](maya-sign269.md) | Select four signed IQ2_XXS weights per byte permutation | 2 | Check the down projection at capacity four, then extra waits at one, five and six |
| [pick271](maya-pick271.md) | Select the running sum before the FMA in paired down projections | 2 | Check grouped IQ1_S and IQ2_XXS separately. Watch the extra register at IQ2_XXS capacity five |
| [stop272](maya-stop272.md) | Stop at the last active entry in four grouped down kernels | 2 | Compare one live entry with a full group at fixed capacity. Keep pick271 separate. Check IQ1_S at six slots and verify that the two larger IQ2_XXS kernels stay unchanged. |
| [gate258, down258, fold258](maya-fold258.md) | Combine lane transfers with FP32 additions in the gate/up, down or both projections | 2 each | Start with gate258. Check down258 separately for extra delay slots. Keep routing and quantization fixed. |
| [route190](maya-route190.md) | Select six experts in one 64-lane wave | 2 | Publisher coverage and exact distinct picks, weights, plans and CPU requests |
| [dpp195](gfx906-dpp195.md) | Exchange router scores and IDs inside 16-lane rows | 2 | Compare with the original and route190, check the same picks, plans and CPU requests |
| [finite191](maya-finite191.md) | Exclude removed and nonfinite router scores | 2 | Exceptional rows in isolation, exact ordinary winners in all four paths |
| [attn199](maya-attn199.md) | Read each sparse key in two 16-byte segments per lane | 2 | Compare attention output and selection bytes at fixed prefixes, confirm both loads in the actual executable |
| [shape200](maya-shape200.md) | Specialize the fused attention finish for 64 heads of 512 elements | 2 | Verify launches, rotation, rounding, attention output and fallback for other shapes |
| [hot202](maya-shape200.md#rotation-and-rounding-in-registers) | Keep both outputs of each thread together through rotation and FP8 rounding | 2 | Compare with control and shape200 at fixed prefixes, including the scale of every 32 values |
| [dual203](maya-dual203.md) | Share key and value loads between two heads at widths 4 to 7 | 2 | Verify paired launches, separate softmax and rounding, output bytes and single-head fallback |
| [live152](maya-live152.md) | Quantize only active GPU rows | 2 | Compare Q8_K bytes and scales on every assigned GPU slot |
| [wave222](maya-live152.md#one-wave-per-block-of-256-values) | Quantize each active 256-value block in a single wave | 2 | Match the original and live152 on every active byte and scale. Confirm 64 threads per block |
| [groups153](maya-groups153.md) | Reuse blocks for active IQ2_XXS groups | 1 | Paired down marker, original entry order and output bytes |
| [parallel261, group261](maya-group261.md) | Group GPU entries in Maya's parallel kernel or one wave of 64 lanes | 1 shared | Test each against serial search. Check dispatch, all group offsets and original slot order at widths 2–8 |
| [six149](maya-six149.md) | Fixed six-pick sum | 2 | Both launch sites, including a nonzero CPU subtotal |
| [hblock](maya-cpu-offline.md) | CPU producer work in 256-row blocks | 1 | CPU flow parity before timing |
| [quant311](maya-quant311.md) | Convert CPU activations to Q8_K with AVX2 | 1 | Check the [whole CPU call](maya-quant312.md) and exact bytes on the target first. The M1 Max result fell below the promotion threshold |
| [bands313](maya-bands313.md) | Use smaller final jobs for one resident CPU expert | 1 | Check exposed wait, exact outputs and audit coverage with 15 workers. Mixed worker speeds can hurt in the model |
| [workers317](maya-workers317.md) | Check whether CPU workers repeatedly lose execution time | 1 | Use separate A1 and B1 processes. Compare matched pairs, missing participants and the observer cost |
| [queue169](maya-queue169.md) | Assign down jobs to ready CPU experts | 1 | Check order counters and independent CPU flow results, then unset the flow check |
| [pair179](maya-pair179.md) | Give each worker two adjacent output bands on busy RAM batches | 1 | Verify seven distinct singleton experts or more and CPU parity before timing |
| [sum204](maya-sum204.md) | Let each worker finish one band of the weighted sum across CPU experts | 1 | Audit against full rows and the serial sum before timing widths 2–6 |
| [next184](maya-next184.md) | Observe the next router on sampled RAM-backed layers | 1 | Diagnostic only. Require a complete report and separate controls for added cost |
| [xq134](report-maya-gfx906.md) | Queue input quantization at four or more distinct rows | 1 | Hold the queue and flow settings fixed |
| [anchor135](report-maya-gfx906.md#experiment-135--recover-a-code-match-after-repeated-lines) | Recover a displaced code match | 1 | Exact original-file edits including the final newline |
| [rewrite186](maya-rewrite186.md) | Learn a repeated edit within one request | 1 | Anchor on in both arms. Check the selected changes, partial edits and the exact B1 file |
| [origin147](maya-origin147.md) | Count lookup positions by source | 1 | Diagnostic only, verify totals against the serial counters |

Measure the [current stage split](maya-sample150.md) in a separate diagnostic run. Use `--group width-cpu` to check [how much wait remains at each CPU expert count](maya-sample150.md#experiment-176--does-the-wait-cluster-on-busy-cpu-layers). The [older stage sample](img/maya-stages.svg) put about 55% of single-session layer time inside fetch. Use [the clock observer](maya-sample150.md#separating-two-waits-inside-fetch) to separate publication and matrix readiness waits. Compare visits with equal widths and scheduled bytes. If the remaining interval grows with the payload, try the [three-read candidate](maya-fetch-hip.md). Test the vote candidate separately for fewer transfers. The [route replay](maya-policy.md) reduced planned bytes by only 1.39% under its fixed capacity.

## Keep the control comparable

Compare [host load before, during and after each arm](host-pressure318.md). Keep outside traffic and interrupted tasks out of timing comparisons. Take the four snapshots outside the client's timed intervals.

The separate [CPU pool trial](host-pressure318.md#319--actual-cpu-pool-size) changes only the number of participants in an isolated control build. All other comparisons keep the pool size fixed.

The [startup check](maya-startup155.md) documents the shared settings for these plans. One loading thread and one reader for streamed experts have different jobs. Both counts are independent of the 15 CPU workers. Each launch calibrates from scratch. Pinning by need and CPU/GPU lane checks are explicit. Regenerate older trial directories at a fresh path because the plan includes the preparation script's digest.

Freeze the [initial expert profile and the rank131 coefficients](maya-static171.md#keep-the-two-inputs-fixed-for-live-tests) together for a new comparison. Pass `--expert-profile "$fixed/expert-profile.bin" --profile-readonly` to each process and verify the snapshot before and after each arm. The profile controls starting placement. The rank table predicts later use.

## Build on a Linux test host

The [offline link check](maya-linux.md) can first inspect the complete x86-64 Linux command and its gfx906 images without a GPU. It uses a fixed dependency list and discards all executables. Follow the native build steps below for a hardware test.

The explicit build mode requires x86-64 Linux, CMake, Ninja, a compatible ROCm toolchain and `readelf`. It builds only `maya-ds4` and never runs the result. Select an isolated host and directory. Keep the environment free of extra experiment flags. The default parallelism is two.

```sh
python3 -B tools/maya_prepare.py --build "$out" --rocm "$rocm" --jobs 2
(cd "$out/build" && sha256sum -c SHA256SUMS)
```

The build checks the compilation database for all 16 main translation units, the suffix drafter, gfx906, wave64, C++20 HIP and the requested definitions. The post-build checks cover the ELF target, the HIP image, the runtime dependency and embedded build paths. A single executable is `build/shared/maya-ds4`. Two executables use `build/control/maya-ds4` and `build/trial/maya-ds4`. Use a new directory for the next build. The native build mode still needs validation with the target ROCm installation.

## Measure and roll back

**Keep the IQ1_S row switch identical in both processes.** The `iq1`, `pair248`, `stage251`, `share253`, `index259`, `iq2v263`, `signs263`, the three automatic IQ2 trials and packed-copy plans set `DS4_IQ1S_ROWS=1` on both sides. Regenerate older plans for those readers before timing. In this HIP build, `one_gpu_path()` starts off even with `DS4_STREAM_WIN=1` and `DS4_LAND=1`. On Broadwell, `own_nt()` can therefore reject IQ1_S before it checks `DS4_IQ_OWN` or AVX2. A harness that already set the row switch needs no change. Leave `DS4_IQ1_PDEP` unset. The [startup fixture](../tools/maya_planes233.py) uses Maya's own switch handling and tests both missing and disabled settings. Confirm the real dispatch markers separately.

1. Keep the same model, drafter, prompt template, 15 CPU workers, device, memory budget and initial profile. Run one task at a time. Use the same binary for the first and last control. Start a fresh process for every arm, also when the binary is shared.
2. The plan's environment contains overrides for an existing isolated XS harness. Clear inherited test flags and conflicting `MAYA_DS4_*` aliases. Set `DS4_TEST_RANK131` separately to the **same local file** for every arm. Check its local hash and size of 11,827,200 bytes. Never publish routing data or coefficients. A missing file can silently fall back to 123.
3. Check the three fresh process logs with [the startup checker](maya-startup155.md). Confirm the candidate actually ran. For vote138, gate143, groups153, parallel261, group261, iq2v263, signs263, width265, iq2v265, signs265 and every packed-copy trial use the additional dispatch check. Exclude warmup and keep continuous power coverage.
4. Compare fixed prefixes, exact tool results and output bytes. Then score A1 and B1 separately. Reject wrong dates, missing answers, incomplete tests or any unexpected file difference. Separate single-session decode from concurrent totals. Record [round costs](maya-rounds142.md), [client waits](maya-visible146.md), task time, GPU Wh and joules per token. Mark timings with changed work as descriptive. Keep diagnostic timing separate from uninstrumented confirmation.
5. Use the [serial comparison](serial327.md) to check work equality against both controls, paired wins, control spread and full-task energy. Keep short tool exchanges in the equality and cost checks.
6. To revert, select the control executable with the control environment. For complete removal return to the original executable, profile and process environment. Keep the stable installation untouched.
