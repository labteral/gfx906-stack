# Applying IQ2_XXS signs four bytes at a time

**Offline experiment 269 · DeepSeek V4.1 Flash 1214 · Maya-XS · Radeon VII · 30 December 2026.** The one-position down projection has 18 fewer instructions in its inner loop and two extra wait sites. Capacity four saves 20 instructions there with the same wait count. The CPU check matched 134,217,728 signed bytes. GPU time, task quality, time to first token and energy remain unmeasured for this change.

![Compiled instructions, waits and register counts at four capacities](img/maya-sign269.svg)

[1 January · Fault injection](maya-signs263.md#fault-injection-in-the-iq2-readers) confirms that the CPU replay reads the last staged entry in all four fields with both signs.

## Why it works

The [checkpoint headers](maya-fetch-hip.md) put IQ2_XXS in the final expert projection of 12 of 40 trunk layers. A GPU workgroup copies 2 KiB of magnitudes into shared memory. Every byte in the [pinned grid](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/third_party/ggml/ggml-common.h#L560-L625) is 8, 25 or 43. Their two low bits are distinct. The [patch](../tools/maya-sign269.patch) keeps those bits on the way into shared memory. Adding a sign bit gives one of six indices.

| Magnitude | Positive index | Negative index | Selected signed bytes |
|---:|---:|---:|---|
| 8 | 0 | 4 | +8 or −8 |
| 25 | 1 | 5 | +25 or −25 |
| 43 | 3 | 7 | +43 or −43 |

One multiplication copies seven sign bits into four fields starting at bit positions 2, 9, 16 and 23. The parity of the seven bits supplies sign eight at bit 30. A mask reads bits 2, 10, 18 and 26 for the first four values. A four-bit shift gives the other four. Two [V_PERM_B32 instructions](https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content#page=176) select eight signed bytes from the two registers. The code keeps the 66-byte blocks, four grid reads per sub-block, scales, dot products and FP32 accumulation order. It adds no new buffer, transfer or routing decision.

A preliminary build that formed a negative copy of each word added seven instructions per kernel. A separate sign table needed 1 KiB more shared memory and four more reads. Only the version reusing the grid is included here.

## What the linked code shows

| Capacity | Loop instructions | Loop waits | Whole kernel instructions | Whole kernel waits | VGPRs | SGPRs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 113 to 95 | 7 to 9 | 314 to 299 | 22 to 24 | 35 | 33 |
| 4 | 337 to 317 | 24 | 628 to 611 | 43 | 47 to 45 | 44 to 45 |
| 5 | 411 to 393 | 29 to 31 | 733 to 718 | 50 to 52 | 48 | 46 to 47 |
| 6 | 493 to 474 | 38 to 39 | 846 to 830 | 61 to 62 | 51 to 49 | 48 to 49 |

The [loop counts](data/maya-sign269.csv) include all branches in the innermost natural loop containing every signed dot site. The [control-flow check](../tools/maya_dot_loop.py) developed for [experiment 271](maya-pick271.md) found paths outside the earlier address interval. Recounting the same binaries added 14, 16 and 18 instructions to both columns at capacities four, five and six respectively. The differences and wait counts are unchanged.

All four loops lose eight 32-bit and four 24-bit multiply sites and gain eight byte permutations. Each kernel keeps the same number of vector loads, shared reads and barriers, with zero spills. At capacity six the larger scalar count changes the register allocation encoded in the kernel descriptor. The counts alone cannot predict runtime.

The [pinned dispatch](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_iq.cu#L2351-L2375) uses the ordinary 16 lanes per row for one entry. Eligible groups of two to four, five and six use eight lanes per row with paired accumulators. These are grouped positions of one expert, independent of how many clients connect. Other capacities, gate/up, IQ1_S, CPU paths and alternate dispatches stay unchanged.

## Checks and rollback

The [Linux CPU check](https://github.com/labteral/gfx906-stack/actions/runs/52762687814) passed 4,194,304 sub-blocks and 134,217,728 signed codes. It also checked seven guards, rejected the wrong parity shift and verified the source reversal.

- The [host replay](../tools/maya_sign269_math.cpp) covers all 256 indices × 128 sign masks in each of four fields, at all 16 scale nibbles and eight sub-block offsets. It checks the original Maya decoder, ggml's sign table, the two alignments of successive blocks, scale bits and table boundaries. Neighbours vary together. The test samples combinations across fields. It passed ASan and UBSan and rejected a shift of the parity bit to position 29.
- The [Linux check](maya-linux.md) reused the pinned control objects and recompiled `ds4_iq.cu` twice with Clang 23.1.8. The disabled object and linked control matched byte for byte. Of 33 device images in each [Linux executable](data/maya-sign269-linux.csv), only image 4 changed. The [verifier](../tools/maya_sign269.py) checks the surrounding executable, all seven tables and the other 1,441 kernels in that image after resolving 370 table references.

Use the [build inputs](maya-linux.md) and a fresh output directory. These commands do not run the model.

```sh
set -e
python3 -B tools/maya_sign269_math.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_sign269_math.py --maya "$maya" --sanitize
python3 -B tools/maya_linux.py --sign269 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/sign269.csv"
cmp "$out/sign269.csv" docs/data/maya-sign269-linux.csv
python3 -B tools/maya_prepare.py --trial sign269 --maya "$maya" --llama "$llama" --out "$out/pilot"
python3 -B tools/maya_prepare.py --verify "$out/pilot"
```

After migration, check launches and fixed-prefix outputs in both builds. Time capacity four first, then check one and six for stalls and changes in occupancy. A fallback leaves the affected shape untested. Keep the CPU reader, routing and [reduction trial](maya-fold258.md) fixed at their original settings. Run [control, trial, control](maya-pilot.md#measure-and-roll-back) separately for A1 and B1. Check all tool calls, final answers and files before comparing decode, TTFT, wall time and joules per streamed token. Use the original executable for rollback. `DS4_TEST_SIGN269=1` is a HIP compile definition.
