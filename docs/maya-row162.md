# Aligned Q6_K rows for the DeepSeek output projection

**Experiment 162 · Radeon VII · Offline.** The [output-only pilot](maya-scope158.md) aligns the data inside individual 210-byte Q6_K blocks. The [row overlay](../tools/maya-row162.patch) puts the same fields together across all 32 blocks of an output row. That removes the address-dependent offset from the reader and makes neighboring lanes read consecutive groups. The arithmetic, model files and GPU allocation size stay the same.

![Modeled address regions touched by the block and row layouts](img/maya-row162.svg)

## What the address calculation means

The second attention output projection has 5,120 rows of 8,192 weights. Each row occupies 6,720 bytes. Each of the 40 matrices remains 34,406,400 bytes. A temporary 6,720-byte host array holds the source row while the loader rearranges the existing staging buffer.

| Field in one row | Byte offset | Bytes | Read per 32 weights |
|---|---:|---:|---:|
| Low four bits | 0 | 4,096 | 16 bytes |
| High two bits | 4,096 | 2,048 | 8 bytes |
| Two signed scales | 6,144 | 512 | 2 bytes |
| Shared FP16 multiplier | 6,656 | 64 | 2 bytes shared by 8 lanes |

The [address model](data/maya-row162-loads.csv) follows one 64-lane wave through eight iterations of the one-row kernel. Each half-wave handles one adjacent row. For each of the four weight reads it counts distinct aligned regions across the wave, then sums over instructions and iterations. A region can count several times. Both layouts cover exactly 13,440 distinct weight bytes. At 64 bytes per region the count falls from **420 to 224**. The different region sizes illustrate sensitivity to grouping. They do not model cache hits, memory transactions, latency or bandwidth.

## Compiler measurements

The [102 compiler records](data/maya-row162.csv) cover the original, block and row layouts in 34 specialization families and widths. The original entries have identical metrics in both builds. These use LLVM 23.1.8 and `gfx906:sramecc+:xnack-`, which can differ from [generic gfx906 counts](data/maya-q6-isa.csv). The table shows block → row on the likely `rows1_hold` path. Five columns share the six-column kernel.

| Compiled columns | VGPRs | SGPRs | Global loads | VM waits | Code bytes |
|---:|---:|---:|---:|---:|---:|
| 1 | 31 → 30 | 18 → 18 | 8 → 8 | 8 → 7 | 1,180 → 1,156 |
| 2 | 40 → 39 | 26 → 23 | 12 → 12 | 12 → 11 | 1,732 → 1,724 |
| 3 | 39 → 40 | 34 → 30 | 16 → 16 | 16 → 15 | 2,280 → 2,276 |
| 4 | 41 → 41 | 42 → 42 | 20 → 20 | 20 → 19 | 2,884 → 2,880 |
| 6 | 44 → 43 | 54 → 46 | 28 → 28 | 28 → 27 | 4,068 → 4,036 |

The pilot also specializes the address calculation to the fixed input width and row stride. The first design raised vector spills in two four-row variants. Relaxing the launch bound for those two brought the count to zero, at the cost of more registers. At four columns the four-row reload kernel uses 103 VGPRs instead of 84, and at eight columns the four-row hold kernel uses 113 instead of 84. Both have more VM wait sites. The generic 16-column kernel retains two scalar spills. Some compiled functions, including the eight-lane variant for short rows, are ineligible for this shape. These counts cannot establish device dispatch or predict tok/s.

## Correctness and reproduction

The [CPU harness](../tools/maya_row162.cpp) exercises the extracted packer and kernels on synthetic data. It verifies all 53,760 bit positions via 16 position signatures and two constant inputs, reconstructs the original GGUF blocks, checks signed and unsigned reads and validates the prompt path. The original and row layouts agreed on 2,744,320 codes and prompt values and 1,393,600 FP32 accumulators before the final reduction across 330 cases. The upload fixture exercised 1,316 attempts and rejected all 63 misaligned address residues. ASan and UBSan passed. A [full Linux link](data/maya-row162-linux.csv) inspected 33 embedded device images and 4,237 kernel descriptors.

```sh
python3 -B tools/maya_row162.py
python3 -B tools/maya_row162.py --loads | cmp - docs/data/maya-row162-loads.csv
python3 -B tools/maya_row162.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_row162.py --maya "$maya" \
  --inputs "$inputs" --clang "$clang" --sanitize
python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link" --clang "$clang" --row162 > row162.csv
cmp row162.csv docs/data/maya-row162-linux.csv
```

Use the [pinned link inputs](maya-linux.md). The optional compiler check verifies the entire IQ translation unit in both layouts and the address model's load widths. Exact binary digests require the reference toolchain. The check never launches the CLI.

## Device procedure and rollback

Prepare `--trial row162` with the [pilot tool](maya-pilot.md). It applies 140, 158 and 162 in order. The new private type tag is incompatible with the earlier reader. Use a clean build and never mix objects or resume from packed buffers. Set `DS4_TEST_Q6140_SCOPE=wo_b_row162` throughout and use `DS4_TEST_Q6140=0, 1, 0` in separate processes. The pilot refuses nonaligned uploads and excludes split matrices, queries, indexers and other models.

```sh
python3 -B tools/maya_row162.py --log "$before" --mode off
python3 -B tools/maya_row162.py --log "$trial" --mode active
python3 -B tools/maya_row162.py --log "$after" --mode off
```

Require all 40 upload markers in the trial, successful startup, matching controls, exact prefix scores, identical output files and live tool checks. Keep A1 and B1 independent. Inspect per-request and aggregate rates, round cost, TTFT, wall time and energy. Compare with a separately controlled 158 trial to isolate the additional benefit. A faster kernel can lose through packing cost at startup. Unset the switches and restart with the original build to roll back. The current evidence contains no live results for this layout.
