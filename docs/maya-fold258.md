# DeepSeek · Reducing IQ expert outputs on Radeon VII

**Offline experiment 258 · 30 December 2026.** Start the hardware comparison with `gate258`. In all eight gate and up kernels the compiler emits fewer waits and fewer explicit delay slots while keeping every register count. The eight down kernels also lose waits but gain delay slots. The builds are opt-in. The experiment has no new A1 or B1 session, latency, throughput or energy measurements.

![Compiled waits and explicit delay slots for gate and up versus down across four capacities of IQ1_S and IQ2_XXS](img/maya-fold258.svg)

[Instruction table](data/maya-fold258.csv) · [Experimental patch](../tools/maya-fold258.patch) · [CPU replay](../tools/maya_fold258_math.py) · [Linked verifier](../tools/maya_fold258.py)

## What changes

For each expert, gate and up project an input to two rows of partial sums. Activation combines the two outputs before the down projection. The original HIP implementation already uses data parallel primitives (DPP) to add a neighboring lane's value at distances two and one. The trial extends those additions to distances eight and four where needed. It interleaves the two independent gate and up sums, preserving the original `fadd_no_fma` operations, the order within each sum and the final activation.

The [Qwen 4 trial](qwen4-fold257.md) also uses a four-place shift. Here the writer can be the first lane of a group of 8, 16 or 32. For eight lanes, group 0 reads lanes 4–7 into 0–3 and group 1 reads 12–15 into 8–11. The other results of that step are discarded. For a 16-lane group the previous rotation by eight combines the two halves first. For 32 lanes the original XOR-16 exchange runs before that rotation. A caller that needs the sum in every lane must keep its original implementation.

| Projection | Weight format | Lanes per row | Dispatch covered |
|---|---|---:|---|
| Gate and up | IQ1_S | 32 | Persistent, joint activation |
| Gate and up | IQ2_XXS | 16 | Paired accumulators, full grid |
| Down | IQ1_S | 8 | Persistent, paired accumulators |
| Down | IQ2_XXS | 16 or 8 | Ordinary single-entry kernel or paired accumulators for larger groups |

Each row covers compiled capacities 1, 4, 5 and 6. An expert can serve fewer active positions than the launch capacity. Those positions can belong to a single sequence. Neither the number of kernels nor the capacity counts simultaneous users. The switch leaves routing, resident weights, input quantization, dot products, token selection and the 8- and 16-entry fallbacks unchanged.

## Why keep three builds

| Trial and Linux digests | Gate and up | Down | Kernels changed | CPU values on changed paths |
|---|---|---|---:|---:|
| [gate258](data/maya-gate258-linux.csv) | Trial | Original | 8 | 144,384 |
| [down258](data/maya-down258-linux.csv) | Original | Trial | 8 | 191,488 |
| [fold258](data/maya-fold258-linux.csv) | Trial | Trial | 16 | 335,872 |

At capacity four, IQ1_S gate and up go from 60 to 54 wait instructions and 32 to 16 delay slots. IQ2_XXS gate and up go from 57 to 48 waits and 32 to 13 slots. Both down variants at that capacity lose four waits and add one delay slot. A wait can finish immediately. A delay slot counts one repetition encoded by `s_nop`. The two counts cannot be subtracted to predict runtime. See AMD's [DPP lane controls](https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content#page=276) and [S_NOP encoding](https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content#page=118).

The [CPU simulator](../tools/maya_fold258.cpp) executes the extracted reduction helpers and call sites with 64 synthetic lane values. It compares FP32 bits at every writer before activation, tests all live counts from zero through capacity and checks padding. Each build checks 634,880 output values across selected and fallback routes plus 634,880 inactive values. Changing the four-place shift to three fails. AddressSanitizer and UndefinedBehaviorSanitizer passed. The simulator does not model hardware scheduling, device rounding or final answers.

With LLVM 23.1.8 each Linux executable has 33 HIP images and 4,172 kernel descriptors. One IQ image changes. All 16 selected kernels in the combined build match the individual trials after resolving the table addresses. The verifier checks 1,429 unrelated kernels in that image and resolves 476 changed table offsets. It also checks the unchanged host, the other 32 images, kernel registrations and launch references. The disabled HIP object matches the control byte for byte. The smaller code fits in the same padded container.

## Reproduction and hardware sequence

The [Linux CPU checks](https://github.com/labteral/gfx906-stack/actions/runs/52737634705) also passed the gate, down and combined simulations, with 144,384, 191,488 and 335,872 active values respectively.

Use the [pinned Linux build inputs](maya-linux.md). The commands read local repositories, compile in temporary directories and never execute the inference engine. Set `out` to an existing scratch directory.

```sh
set -e
python3 -B tools/maya_fold258_math.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_fold258_math.py --maya "$maya" --sanitize
for arm in gate258 down258 fold258; do
  python3 -B tools/maya_linux.py --"$arm" --maya "$maya" --llama "$llama" \
    --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/$arm.csv"
  cmp "$out/$arm.csv" "docs/data/maya-$arm-linux.csv"
  python3 -B tools/maya_prepare.py --trial "$arm" --maya "$maya" --llama "$llama" --out "$out/$arm"
  python3 -B tools/maya_prepare.py --verify "$out/$arm"
done
```

After migration, check which kernels actually run. Record their launch capacities and active position counts. Compare each single projection with matched controls before trying both. Leave [the byte decoder](maya-perm255.md) and other experiments disabled. Use a fresh process for each arm, hold cache state and the expert profile fixed, and compare identical prefixes before running [the separate A1 and B1 checks](maya-pilot.md#measure-and-roll-back). Record decode, first-token latency, complete task time, GPU Wh and joules per streamed token. Use the original build to revert. The three switches are compile-time definitions.
