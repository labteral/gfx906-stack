# Maya experiment 140 · A reversible layout for dense Q6_K

**Candidate for a device test.** On identical synthetic inputs the packed and original paths agreed on 1,486,848 decoded values and 2,167,440 FP32 operands entering the final lane reduction. In a full gfx906 HIP compilation, 33 of 34 matched kernels had fewer global load instructions and 32 had fewer memory wait instructions. Seven needed more vector registers. This experiment provides no new Radeon throughput, task quality, latency or power measurements.

[Standalone patch](../tools/maya-q6-140.patch) · [Tensor inventory](data/maya-q6-inventory.csv) · [Host checks](../tools/maya_q6.py) · [Compiler measurements](data/maya-q6-isa.csv) · [Cross-build](../tools/maya_hip_build.py)

![Changes across 34 matching HIP kernels](img/maya-q6.svg)

## What the public checkpoint contains

The [pinned Maya manifest](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/tools/ds4/download_1214.json) specifies the [1214 Maya-XS split](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/44a69fda788a7faacb54b71e49fdbe35244bcbaa/Maya-XS). The [inventory tool](../tools/maya_q6_inventory.py) verifies the exact SHA-256 of three header prefixes and reads 1,042 descriptors. The prefixes end before tensor data.

| Q6_K group | Matrices | Stored bytes | Candidate |
|---|---:|---:|---|
| Attention, indexer and shared experts across 40 blocks | 328 | 5,350,195,200 | Dense uploads |
| Vocabulary projection | 1 | 542,976,000 | Dense upload |
| Input embedding | 1 | 542,976,000 | Unchanged host path |

The dense inventory totals 5,893,171,200 bytes. Actual uploads depend on how the loader splits and selects those matrices. This inventory excludes the Engram shards, drafter and vision tower. The [Radeon tests](report-maya-gfx906.md) used substitute IQ4_NL Engram tables. The routed experts use separate kernels. Qwen4's [0012 experiment](qwen4-q6.md) uses its own lane order, with a different fallback memory cost.

## How the layout works

Each 256-weight GGUF block occupies 210 bytes. The original unsigned GEMV path reads nine 32-bit words for the low bits and nine for the high bits of a 32-weight group. Neighboring groups share some of these bytes. The conversion arranges 16 low bytes and eight high bytes for each group, followed by two signed scales per group. The shared FP16 multiplier occupies the first or last two bytes, depending on the destination address. This keeps both bit planes four-byte aligned, including alternating row offsets at widths 1,280 and 2,304.

The original and packed code paths request 76 and 28 weight bytes per lane respectively, counting the two scales and multiplier. These are source-level requests. Cache lines, overlapping loads, compiler transformations and coalescing determine physical traffic. The file, precision, stride, activation quantization and size of the GPU weight allocation stay the same. Conversion uses a 210-byte temporary per block in the existing host staging buffer. It adds load-time work that must be included in cold measurements.

An internal matrix type selects the packed paths for both prompt conversion and generation. It is never written to a GGUF. The selector excludes routed experts. The packing depends on the destination address modulo four. Moving an already packed buffer requires preserving that alignment or packing again from the original bytes.

For the eight-lane GEMV the first implementation interleaved four independent accumulators. At six columns it used 84 vector registers with eight spills and 24 scratch bytes. The revised loop finishes each accumulator's sequence before starting the next, preserving the order of every addition and the final reduction tree. At six columns this uses 74 registers with zero spills and zero scratch bytes. The original GGUF kernel uses 77 registers and zero spills.

## What was checked

The [C++ comparison](../tools/maya_q6.cpp) exercises both alignments, all 1,680 individual bit positions per block at each alignment, odd and even block counts, partial row groups, tail columns and both signs of the FP16 scale. It extracts the actual packing code, Q6_K branches and GEMV bodies. It emulates integer dot operations and records each lane's FP32 sum immediately before the final shuffle. The prompt path also matches Maya's independent host decoder. The test stops before device shuffles, GPU scheduling and model evaluation.

| Generated input check | Coverage | Mismatches |
|---|---:|---:|
| Byte-for-byte block reconstruction | 9,168 blocks | 0 |
| Signed and unsigned code decoding | 1,486,848 values | 0 |
| Prompt FP32 conversion | 1,486,848 values | 0 |
| GEMV, 524 cases | 72,930 row and column pairs | 0 |
| Pre-shuffle FP32 operands | 2,167,440 | 0 |

The [assembly reader](../tools/maya_q6_isa.py) covers 33 decode specializations and one FP16 prompt kernel from the full `ds4_iq.cu` translation unit. Q8_0-only wide dispatches, other head APIs and diagnostics are outside this table. It compares matching templates with the same column cap. A cap of six covers five and six columns. Static counts include activations, bias and metadata reads. Equal dot counts help detect code-generation changes. They cannot establish numerical parity on a GPU.

| Path | Columns | Global loads | VM waits | Vector registers | Vector spills |
|---|---:|---:|---:|---:|---:|
| One row held | 1 | 12 → 8 | 8 → 8 | 39 → 31 | 0 → 0 |
| One row held | 4 | 24 → 20 | 22 → 20 | 43 → 41 | 0 → 0 |
| Two rows held | 4 | 36 → 28 | 43 → 34 | 61 → 60 | 0 → 0 |
| Eight lanes per row | 2 | 58 → 42 | 41 → 40 | 51 → 57 | 0 → 0 |
| Eight lanes per row | 6 | 110 → 94 | 108 → 93 | 77 → 74 | 0 → 0 |
| Four rows held | 8 | 88 → 72 | 124 → 102 | 84 → 84 | 54 → 44 |

Four-row modes can still spill. At six columns the eight-lane path also needs 56 scalar registers versus 27 originally. The table gives no execution frequencies. A different compiler, inlining policy or set of target features can change every resource count.

## Reproduce without a GPU

Use Python 3.10+, Git, a C++20 compiler and a local [Maya](https://github.com/mw00/project-maya/tree/51748ca0ee993e970e7dd15f06bbac624531e102) repository containing that revision. The first commands use local Git objects and generated inputs. The optional last command only requests the three public header prefixes.

```sh
python3 -B tools/maya_q6.py --maya "$MAYA"
CXX=clang++ python3 -B tools/maya_q6.py --maya "$MAYA" --sanitize
python3 -B tools/maya_q6_isa.py
python3 -B tools/maya_q6_inventory.py --fetch-headers
```

For the full cross-build use a local [llama.cpp repository](https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d), `ar`, `tar` and LLVM with the AMDGPU backend. The reference compiler is Homebrew Clang 23.1.8 on arm64 macOS. Set `CLANG` to its `clang++` executable, with `llvm-mc`, `llvm-nm` and `llvm-readobj` alongside. The [nine pinned inputs](../tools/maya_hip_inputs.csv) provide Debian x86-64 headers, ROCm 7.2.4 HIP and BLAS headers, device libraries and AMD's matching Clang declarations for FP16. The script reads only headers and device bitcode from the packages, installs nothing and removes its temporary files. Pass `--inputs DIR` instead of `--fetch` to use the manifest's local filenames.

```sh
python3 -B tools/maya_hip_build.py --maya "$MAYA" --llama "$LLAMA" \
  --clang "$CLANG" --fetch --codegen
```

The check reconstructs the public rank 131 tree. It applies the six independent experiments 135–140, syntax-checks the model, quantization and GGUF HIP sources on host and device, checks the main program and suffix drafter, and compiles the AVX2 CPU object with the test defines off and on. It then reverses the six patches. With `--codegen` it also builds both full device assemblies at `-O3` for gfx906 wave64, assembles relocatable ELF objects, checks for undefined symbols, compares the original entries to a separate baseline and verifies the 68 records. The ROCm device bitcode matters. Omitting it left unresolved workgroup ID calls and changed register allocation in the exploratory build. These checks do not link or execute the serving application.

For the first device trial, [experiment 158](maya-scope158.md) limits packing to 40 output or 40 query matrices. Each role represents 23.35% of the eligible dense bytes. This makes the two effects separable. The procedure below remains available for the full layout.

## Device test and rollback

1. Use a disposable rank 131 build. Apply only `tools/maya-q6-140.patch` and compile the model and IQ translation units with `-DDS4_TEST_Q6140=1`. Rebuild both together.
2. Start separate processes with `DS4_TEST_Q6140=0` for the control and `DS4_TEST_Q6140=1` for the candidate. The setting is read during loading. Keep the files, placement, compiler, clock policy and other experimental flags fixed.
3. Compare selected logits, prompt and decode results at one through eight and 16 columns. Verify a repeated control first. Retain all errors. Check peak VRAM, cold load time and first-token latency. Then bracket A1 and B1 separately with controls, checking all tools, exact outputs, generation time, task time and energy. Keep concurrent work separate.
4. To revert, stop the test process and reload with the variable unset. To remove the experiment entirely, reverse the patch with `git apply -R` in the disposable tree and rebuild. Original model files need no restoration.
