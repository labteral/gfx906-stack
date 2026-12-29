# Rebalancing expert memory at startup

**Experiment 161 · DeepSeek V4.1 Flash 1214 Maya-XS.** This [pilot](maya-pilot.md) moves dynamic expert slots between layers of the same size, once before allocation. The rank131 predictor, transfer policy and model weights stay fixed. It is an experiment for one Radeon VII with three DSpark blocks and one session. It is disabled by default.

## Why test it separately

The [capacity search](maya-halves159.md) found little advantage in fitting a distribution to past routes. The [route replay](maya-policy.md) gives the following expectations for a simpler split at the original 767-slot budget. It uses 6,255 mixed prompt and verification rows. These aggregate counts cannot predict the speed, answers, TTFT or energy of either live task.

| Replay with rank131 | Original | Even within format |
|---|---:|---:|
| Planned PCIe MB per row | 201.265 | 200.265 |
| Logical host MB per row | 672.717 | 669.097 |
| CPU expert-row assignments | 420,595 | 418,143 |
| Dynamic bytes | 5,453,383,680 | 5,453,383,680 |

The difference is about **0.50% fewer planned transfer bytes**. The larger savings in the voting replay include a change of predictor. This pilot leaves voting off. A placement change can move work between CPU and GPU, so the resulting scores and outputs still need checking.

## What changes

The [patch](../tools/maya-even161.patch) works on the engine's initial allocation after reserves, staging and draft placement. It divides the total recent slots of each format by the layer count. Remainders go to the largest original caches first, breaking ties by layer index.

| Down projection | Layers | Bytes per expert | Dynamic slots | Result |
|---|---:|---:|---:|---|
| IQ1_S | 28 | 6,912,000 | 561 | 27 layers with 20, one with 21 |
| IQ2_XXS | 12 | 7,649,280 | 206 | 10 layers with 17, two with 18 |

With the [public starting allocation](data/maya-policy.csv) this moves 56 slots. Every trunk layer keeps one static expert and one spare. Including those slots gives 847 physical slots and 6,024,038,400 bytes. A tail borrowed for prompts or vision is already included in that count. Each additional slot borrowed across all 40 layers would represent 285,327,360 bytes. The pilot refuses to change that depth or the effective prompt chunk size. It never resizes a live cache.

Both arms check the discrete device, gfx906 build, model layout, profile, RAM copies, stream classes and rank table. Each draft block keeps 32 physical slots, including one spare. There are 40 × 383 + 3 × 97 = 15,611 CPU copies. The original allocator still owns every buffer. An unsupported audited configuration fails startup. If the measured budget or starting profile changes after migration, record that difference and establish a new control before comparing against the replay.

## Offline evidence

The [CPU checker](../tools/maya_even161.py) extracts the actual planner and uses the pinned Maya split function. It compares with the independent [Python rule](../tools/maya_policy.py). Of 2,211 planner cases, 1,562 passed and 649 were rejected with the output unchanged. Those cases cover the replay, 256 random layouts, ties, different formats, byte and slot drift, alignment and prompt limits. The log checks rejected 132 malformed inputs. The [comparison tests](../tools/maya_even161_test.py) also reject a reused control, missing layers and mismatched memory settings.

A full compilation of `ds4_model.cu` with LLVM 23.1.8 and ROCm 7.2.4 headers produced distinct Linux host objects and byte-identical 15,984-byte gfx906 device images. The CPU planner passed ASan and UBSan. No model was loaded. The engine's allocator and startup checks still need a live test.

```sh
python3 -B tools/maya_even161_test.py
python3 -B tools/maya_even161.py --maya "$maya"
# Optional HIP compilation with the nine pinned input packages
CXX="$clang" python3 -B tools/maya_even161.py --maya "$maya" \
  --inputs "$inputs" --clang "$clang" --sanitize
```

## Device check and rollback

Prepare `--trial even161`. Use the same binary and starting profile in three fresh processes. The plan sets `DS4_TEST_EVEN161_AUDIT=1` throughout. Only the middle process has `DS4_TEST_EVEN161=1`. The controls calculate the proposal and log the original allocation without writing any layer state.

```sh
python3 -B tools/maya_even161.py --compare "$before" "$trial" "$after"
```

This combines the [startup checks](maya-startup155.md) with the 40 ordered allocation records and summary from each arm. The reader checks the public starting vector and recomputed capacities, both byte budgets, draft size, host count and borrowed space. A single `--log FILE --mode off` only checks that an unaudited startup reached rank131 without placement markers.

Use A1 and B1 separately. Require all answers and tools, exact B1 files and tests, then compare serial time per round, accepted output per round, client TTFT, wall time and GPU energy with both controls. Unset both switches and restart to remove the audit and restore the standard allocation. Return to the original build to remove the patch.
