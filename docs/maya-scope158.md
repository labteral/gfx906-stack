# Testing one attention projection at a time

**Experiment 158 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** The [layout in experiment 140](maya-q6.md) can change 329 dense matrices together. This [overlay](../tools/maya-scope158.patch) limits conversion to one role in 40 trunk layers. Try output first. Its likely small-window kernels use fewer vector registers at both widths below. The query kernel trades fewer loads for more registers at two columns.

| Pilot | K × N | Matrices | Stored bytes | Share of eligible dense bytes |
|---|---:|---:|---:|---:|
| `scope158-wo_b`, second output projection | 8,192 × 5,120 | 40 | 1,376,256,000 | 23.35% |
| `scope158-wq_b`, second query projection | 1,280 × 32,768 | 40 | 1,376,256,000 | 23.35% |

Both roles have 34,406,400 bytes per layer in the [public tensor inventory](data/maya-q6-inventory.csv). The loader checks the architecture, model geometry, source key, object identity, destination, layout, dimensions, type and unsplit device count. Selecting a query weight by suffix alone would also match an indexer key. Missing or unknown scopes keep the original layout. Each packed matrix retains its size and uses the paired prompt and decode paths. The original files stay unchanged.

## Why separate them

[Static gfx906 counts from the full IQ source](data/maya-q6-isa.csv) show different costs for two dispatch families. The table compares original → packed instructions and register counts per compiled kernel.

| Projection and likely kernel | Columns | Global loads | VM waits | VGPRs | SGPRs |
|---|---:|---:|---:|---:|---:|
| Output, `rows1_hold` | 2 | 16 → 12 | 14 → 12 | 41 → 40 | 28 → 28 |
| Output, `rows1_hold` | 6 | 32 → 28 | 30 → 28 | 45 → 44 | 52 → 51 |
| Query, `lanes8` | 2 | 58 → 42 | 41 → 40 | 51 → 57 | 25 → 30 |
| Query, `lanes8` | 6 | 110 → 94 | 108 → 93 | 77 → 74 | 27 → 56 |

The query reduction has 40 groups of 32 weights, satisfying the HIP eight-lane divisibility rule. Output has 256 groups and goes through the rows selector. Actual dispatch depends on the device, batch, column count and overrides. Widths 2–6 cover 3,183 of 3,240 A1 proposals and 3,211 of 3,405 B1 proposals in the [historical width counts](data/maya-xq134.csv). Those counts omit plain steps and cannot establish kernel frequency, memory traffic or speed.

## Offline validation

The [upload simulation](../tools/maya_scope158.py) runs the loader logic against synthetic buffers with simulated device allocation and copies. It covers 2,028 attempts across 24 settings. The enabled roles produced exactly 40 successful uploads apiece. Allocation and copy failures produced no success markers. The log reader rejected 14 malformed captures. The disabled HIP host object matched the disabled 140 build byte for byte.

The [Linux cross-build](maya-linux.md) linked 96 translation units with ROCm 7.2.4. The [binary digest](data/maya-scope158.csv) covers 33 device images with 4,237 kernel descriptors, 65 more than the baseline. The final IQ image contains all 34 original and 34 packed entry points studied in experiment 140, including the prompt pair. The inspection also checks registration and launch references for all 66 local decode handles. Hardware dispatch, output parity, time and power are open.

```sh
python3 -B tools/maya_scope158.py --maya "$maya"
# Optional pinned GGUF prefixes and HIP packages, with a sanitizer-capable host compiler
CXX="$clang" python3 -B tools/maya_scope158.py --maya "$maya" \
  --headers "$headers" --inputs "$inputs" --clang "$clang" --sanitize
python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link" --clang "$clang" --scope158 > scope158.csv
cmp scope158.csv docs/data/maya-scope158.csv
```

The [whole output row](maya-row162.md) and [whole query row](maya-row165.md) experiments keep one scope each and change how weights are grouped in each row. Each requires its own executable. The layout tags, upload markers and runtime selectors are distinct.

## Device procedure and rollback

Prepare one [pilot](maya-pilot.md) at a time. Both arms use the same executable compiled with `-DDS4_TEST_Q6140=1`. Hold `DS4_TEST_Q6140_SCOPE` fixed at `wo_b` or `wq_b`. Set `DS4_TEST_Q6140` to 0, 1, 0 in three fresh processes. Require a complete startup in every process. Check raw stderr independently.

```sh
python3 -B tools/maya_scope158.py --log "$before" --scope off
python3 -B tools/maya_scope158.py --log "$trial" --scope wo_b
python3 -B tools/maya_scope158.py --log "$after" --scope off
```

Use `wq_b` in the second pilot. A marker establishes successful upload only. Absence alone cannot establish a valid control. Compare prompt scores, fixed-prefix decode, selected kernels, allocations and startup time before live tests. Keep A1 and B1 separate, require every tool and final answer, then compare serial rounds, first output, task time and GPU energy with both controls. Restart with the switch unset or return to the original executable for rollback. Never resume from a live packed allocation with a different reader.
