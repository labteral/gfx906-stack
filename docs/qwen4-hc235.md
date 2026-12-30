# Qwen 4 can verify three positions without repeating the last one

**30 December 2026 · Qwen4-35B-A3B Lite · Offline experiment 235.** The [optional HIP patch](../tools/qwen4-hc235.patch) removes one quarter of the projection products inside an eligible hyper-connection read. It keeps all three verifier positions and the original order of their floating-point sums. The GPU still reads the same weights and launches the same number of blocks. End-to-end speed and energy are unknown.

![Three positions with and without padding, including projection counts, registers and shared memory](img/qwen4-hc235.svg)

## What changes in a single session

The [Q8 output trial](qwen4-hcq262.md) changes the last stores in this reader. Test each overlay separately to distinguish the cost of a padded position from quantization.

The narrow BF16 reader in Strata 0065–0067 handles one to four positions together. For three positions it normally duplicates the last input, computes four slots and discards the fourth result. A position is a row of one verification window. Several clients and [three draft positions in the MTP graph](qwen4-mixed216.md) are separate workloads.

Each slot computes a 256 × 8,192 down projection and an 8,192 × 256 up projection. An optional 4 × 8,192 injection adds 32,768 products. Skipping the repeat therefore removes **4,194,304 products** without injection or **4,227,072** with it. Both kernels still have 64 down and 64 up blocks in a single launch. The main BF16 weight payload remains 8 MiB, plus 64 KiB with injection.

Each lane starts with eight rows of three sums, down from eight rows of four. The XOR exchanges at distances 1, 2 and 4 leave a single row in each lane. At distance 8 the lanes exchange positions zero and two while position one still combines with its partner. The distance 16 exchange retains the original owner for each of the three results. The fourth owner skips its store. The down projection still finishes with distance 32. As a result the workgroup shares storage for three positions and preserves the previous reduction tree for every output.

## What we verified

| One eligible read with injection | Control | Trial |
|---|---:|---:|
| Projection products | 16,908,288 | 12,681,216 |
| Vector registers per thread | 125 | 117 |
| Scalar registers per wave | 57 | 58 |
| Workgroup memory, bytes | 5,184 | 3,904 |
| Code bytes | 13,836 | 12,052 |
| Static 16-byte global load sites | 69 | 61 |
| Spill count and private bytes | 0 | 0 |

[Compiler records and hashes](data/qwen4-hc235.csv) · [Test driver](../tools/qwen4_hc235.py) · [Host simulator](../tools/qwen4_hc235.cpp)

The [full HIP build](qwen4-hip.md) added one kernel and verified its host launch. All 33 original kernel records matched. Compiling out the trial restored the complete control object byte for byte. Static instruction counts and register allocations cannot establish a change in device latency.

The CPU replay ran the extracted down and up functions with simulated shuffles and block barriers. It varied residual updates, injection and Q8_1 output across eight synthetic finite windows. It used different group completion orders in each arm, completed all down blocks before up blocks and checked the counters returned to zero. This ordering tests the arithmetic and ownership. It cannot test the GPU's memory ordering, forward progress or math library.

- **153,744 FP32 outputs** and **24,768 intermediate sums** agreed bit for bit. Guards, output ownership and unused partial slots were checked.
- **768 Q8_1 blocks** matched. An independent pass repacked the final output to check every scale, sum and byte.
- Substituting the wrong exchange operand in the three-position path changed 4,096 of the last window's 6,144 mixed outputs. This negative control runs in the simulator only.

## Reproduction and rollback

The first two commands reconstruct the narrow source from the repository. The last uses the [pinned Strata checkout, headers and LLVM tools](qwen4-hip.md#reproduce-locally). Run with a C++20 compiler supporting coroutines and half precision.

```sh
python3 -B tools/qwen4_hc235.py
python3 -B tools/qwen4_hc235.py --sanitize
python3 -B tools/qwen4_hc235.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

After migration, apply the patch after 0067 in a separate build. Compile `gfx906_narrow.cu` with `STRATA_TEST_HC235=1`. Leave the existing narrow reader enabled. Compare fresh processes with `STRATA_GFX906_HC235=0`, `1`, then `0`. Keep model, prefix, sampling, placement, context, clock settings and other experiments fixed. Do not mix in the dense three-row variant or the scratch trial for this comparison.

First confirm an actual three-position BF16 call launches `nhc::read_kernel<3>` in the trial. A session with no such call is ineligible. Require identical verifier hashes, proposed and accepted tokens, task answers, files and tool arguments. Check widths one, two and four independently. Track per-width frequency, time to first token, task time, decode rate and GPU joules per correct task. Report any concurrent run separately. Unset the runtime flag and restart to disable the variant. To remove it completely, return to the original build or reverse the patch and rebuild.
