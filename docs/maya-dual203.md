# Reuse a sparse KV row across two DeepSeek query heads

**Experiment 203 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** This [standalone trial](../tools/maya-dual203.patch) lets one gfx906 block handle two adjacent heads from the same verifier position. For each row, a logical warp reads 512 BF16 keys once for both dot products. The block later reads 512 BF16 values once for both weighted sums. Each head keeps its own query, scores, softmax denominator, sink and FP8 scale. Only the rotary angle is shared in the final transform.

![Per-row instruction requests and the historical time spent in the broader KV stage](img/maya-dual203.svg)

## Which work can change

The [pinned code](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_kernels.cu#L2984-L3170) already has a two-head kernel. Its launch is disabled for HIP. This adaptation loads one key segment at a time with the [ordered 16-byte reads](maya-attn199.md), computes two independent FP32 dot products and [finishes adjacent values in registers](maya-shape200.md#rotation-and-rounding-in-registers). The original HIP kernel remains available. The trial applies directly to the pinned source without the other attention patches.

The host selects it for a gfx906 wave64 build, 64 heads of 512 elements, ordinary contiguous rows after unpacking, 4 to 7 positions and the in-place inverse rotation with FP8 rounding. Tree and generated layouts, other destinations, unsupported rotary widths and shorter windows retain the original route. At four positions the grid shrinks from 256 to 128 blocks. At seven it shrinks from 448 to 224. No concurrent requests are involved.

The figure counts requested bytes for two heads. Two generic blocks each issue 32 sets of 34 key bytes and 256 loads of four value bytes per row. The [single-head change](maya-attn199.md) removes the two-byte overlap in each key segment. The paired kernel uses 32 sets of 32 key bytes and 256 four-byte value loads in total. Query, sink, score and output accesses are excluded. Fewer blocks may expose latency. There is no measured HBM or decode improvement yet.

[Experiment 114](report-maya-gfx906.md#sampled-hip-stage-timing) used an earlier expert policy. The [A1](data/maya-stages-114-a1-solo.csv) and [B1](data/maya-stages-114-b1-solo.csv) shares in the figure divide KV time at widths 4 to 7 by all sampled decode layer time, including the other widths. The sample lacks the new launch predicate and includes work outside the kernel. Even eliminating the entire counted KV interval would save at most 7.75% and 6.27% of those historical layer samples, respectively, holding other work fixed. Those percentages cannot be applied directly to a live task.

## Offline checks

| Clang 23.1.8 on gfx906 | Generic fused | Register pairs 202 | Two heads 203 |
|---|---:|---:|---:|
| Heads per block | 1 | 1 | 2 |
| Vector / scalar registers | 101 / 63 | 53 / 48 | 80 / 43 |
| Fixed shared bytes | 912 | 784 | 1,048 |
| Machine code bytes | 13,720 | 6,392 | 6,912 |
| Reported vector / scalar spills | 0 / 0 | 0 / 0 | 0 / 0 |

* The [CPU harness](../tools/maya_shape200.cpp) ran 896 original blocks and 448 paired blocks. It exercised all 32 head pairs at each width, 1,840 paired tiles, partial tiles, zero to 1,024 selected rows, one to 128 window rows and eight rotary widths. The 458,752 results matched bit for bit, including 416,765 nonzero values. The test counts both types of row reads and checks guard regions, block barriers and fallback selection. Optimized and sanitized host builds passed.
* The [instruction check](../tools/maya_dual203.py) traces both 16-product FP32 chains back to the same two 16-byte loads and to the two queries 2,048 bytes apart. Each chain enters its own reduction. The last two stores write an adjacent pair for each head. All three original single-head loops and trials 199, 200 and 202 were rechecked.
* The [linked Linux binary](data/maya-dual203-linux.csv) adds a single device entry. The 202 existing kernels in that image match after checking 12 PC-relative displacements. The other 32 images match byte for byte. Compiling with the trial disabled reproduces the original device image.

## Reproduce and revert

Use the [pinned build inputs](maya-linux.md). The [pilot tool](maya-pilot.md) enables `DS4_TEST_DUAL203=1` only in the HIP trial build.

```sh
python3 -B tools/maya_shape200.py --dual --maya "$maya"
python3 -B tools/maya_shape200.py --dual --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --dual203 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$libs" > dual203.csv
cmp dual203.csv docs/data/maya-dual203-linux.csv
python3 -B tools/maya_prepare.py --trial dual203 --maya "$maya" --llama "$llama" --out "$out"
python3 -B tools/maya_prepare.py --verify "$out"
```

Verify actual dispatch and compare attention bytes, logits, selected experts and accepted positions on device at fixed prefixes. Include at least one width below four and both full and partial tiles. Stop at any mismatch. Alternate the control and trial with A1 and B1 run separately. Record every failed turn, tool and file check. Compare first payload, decode, elapsed task time, energy per completed task and kernel time by width. Restore the original executable for rollback.
