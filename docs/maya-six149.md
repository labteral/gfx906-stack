# Six selected experts on Radeon VII

**Offline experiment 149, 29 December 2026.** DeepSeek V4.1 Flash 1214 selects six routed experts per position. Maya keeps eight slots per position and supports a variable number of contributions. This [optional patch](../tools/maya-six149.patch) specializes the sum at the end of the layer. It keeps the original eight-slot stride and leaves routing, expert placement, transfer, synchronization and quantization alone.

The candidate requires a single-target wave64 HIP build for gfx906 with `-DDS4_TEST_SIX149=1`. Both `moe_down` and `win_experts_combine` check for exactly six picks and a null per-pick CPU mask. A missing GPU pick still contributes zero to its original fused multiply-add. The kernel adds the CPU subtotal and the shared expert in the original order. Other shapes, per-pick CPU contributions and mixed targets use the generic kernel. The device build rejects a conflicting architecture when the host declares a single gfx906 target.

## What changed in the compiled device image

Homebrew LLVM 23.1.8, ROCm 7.2.4 headers and device libraries, gfx906 with SRAM ECC on and XNACK off. These are counts in the linked code for one kernel. The generic version contains paths that a single invocation never executes together.

| Per kernel | Generic | Six picks |
|---|---:|---:|
| Code bytes | 2,796 | 860 |
| Static instructions | 665 | 186 |
| Branches | 42 | 14 |
| Vector conditional masks | 87 | 0 |
| FP32 fused multiply-add sites | 9 | 6 |
| FP32 addition sites | 2 | 2 |
| Wait instructions | 21 | 12 |
| Scalar load sites | 11 | 15 |
| Vector load sites | 8 | 8 |
| Shared reads / writes | 3 / 2 | 1 / 1 |
| Barriers | 1 | 1 |
| Scalar / vector registers | 42 / 21 | 30 / 12 |
| Shared memory per block | 8 B | 4 B |
| Private scratch / spills | 0 / 0 | 0 / 0 |

The disabled host and device object matched the unpatched object byte for byte. Of 79 original kernel bodies in the enabled build, 67 stayed byte-identical and 12 changed only in verified displacements to the same constant table. One kernel was added. The check verifies its registration and both host launch references.

## Reproduce without a GPU

Use the local Maya Git object from the [pilot guide](maya-pilot.md) and the [pinned HIP inputs](../tools/maya_hip_inputs.csv). The first command only needs a C++20 compiler and Git. The second also checks the device code and runs the CPU comparison with address and undefined behavior sanitizers.

```sh
python3 -B tools/maya_six149.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_six149.py --maya "$maya" \
  --inputs "$inputs" --clang "$clang" --sanitize
```

The [CPU harness](../tools/maya_six149.cpp) uses the source bodies and argument packing from both launch sites. It checks all 64 GPU presence masks at 5,120 columns, variable row counts, absent CPU or shared contributions, poisoned padding and partial blocks. The results matched bit for bit across 657,664 specialized FP32 values and 34,560 fallback values. It also checked 340 other-target or mixed-target dispatches. This simulation cannot establish GPU memory visibility, device rounding or speed.

## Priority and rollback

The earlier [single-session samples](img/maya-stages.svg) put **all** finish work at 0.8% of sampled layer time in both A1 and B1. The share reached 4.0% at width one and fell to 0.7% at larger widths. The older build and observer differ from the current pilot. Measure the current share before spending long sessions here.

Prepare `--trial six149` with the [pilot guide](maya-pilot.md). Compare identical prefixes including a CPU subtotal, then check A1 and B1 separately with a control before and after each trial. Record task checks, first payload, first text or tool, total time and GPU energy. Switch back to the control executable to disable the change. There is no runtime switch or model conversion. No Radeon VII speed, quality or energy result is available for this patch.
