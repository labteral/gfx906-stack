# Qwen4 narrow GEMV load alignment on gfx906

For the separate code used at 9–64 positions, see [wide projection alignment](qwen4-load244.md). The wide path also handles Q6_K.

The [full HIP build](qwen4-hip.md) found changes in 6 of 33 instruction bodies, all IQ4_XS. The matching bodies in the isolated probe below apply only to that probe.

[Standalone patch](../tools/qwen4_alignment.patch) · [Offline runner](../tools/qwen4_alignment.py) · [CPU and compiler results](data/qwen4-alignment.csv)

**Strata 0066 reads Q8_0 and IQ4_XS weights through misaligned `uint4` pointers even when each row starts on a 16-byte boundary.** Clang 23.1.8 UBSan diagnosed both loads on CPU. Three quarters of the Q8_1 payload addresses also miss a 16-byte boundary. Clang retained four-byte alignment for those particular casts in the device IR and gave no host UBSan diagnostic for them.

The optional patch changes only `engine/src/kernels/cuda/gfx906_narrow_dense.cuh`. It copies each packed field into an aligned local value with constant-size `__builtin_memcpy`. The source keeps its own type, a byte pointer for weights and a word pointer for the Q8_1 payload. This removes the vector pointer dereferences without changing the layout, decoder, dot products, reduction or dispatch. The caller must still supply valid four-byte-aligned `Q81` records. The patch adds no switch and stays outside the numbered series.

## Where the alignment changes

The probe checks `alignof(uint4) == 16` and `alignof(uint2) == 8` with Clang vector types. Dereferencing a pointer with an unmet alignment requirement is undefined behavior in C++. The control's weight reads carry the 16-byte assumption into LLVM IR. The table assumes a 16-byte-aligned base and counts source accesses across complete rows. For 2048 and 4096 inputs, all four weight row strides and the Q8_1 column stride are multiples of 16. Let `u` be the lane's 32-value unit, `b = floor(u / 8)` and `j = u % 8`.

| Source | Byte offsets within a row or column | Fraction of `uint4` reads off a 16-byte boundary |
|---|---|---:|
| Q8_0 | `34u + 2` and `34u + 18` | 7/8 |
| IQ4_XS | `136b + 8 + 16j` | 1/2 |
| Q4_K | `144b` and `144b + 16 + 16j` | 0 |
| Q5_K | `176b`, `176b + 16 + 16(u % 2)` and `176b + 48 + 16j` | 0 |
| Q8_1, direct | `36u + 4` and `36u + 20` | 3/4 |
| Q8_1, paired | `36r + 4 + 16(u % 2)` for `r = 2 floor(u / 2)` and the next record | 3/4 |

The Q8_0 two-byte scale and IQ4_XS eight-byte header have sufficient alignment at these bases. The K-format weight loads also rely on base alignment. The patch covers all weight fields because the kernel accepts `const uint8_t*`. The direct Q8_1 path reads both halves of one record. The K formats take the same half from adjacent records. The 36-byte stride cycles the payload through residues 4, 8, 12 and 0 modulo 16.

## Reproduce offline

Run from the stack root with Python 3, Git and C++17 Clang on a little-endian host. Use `--clang` to select an executable. The reference uses Homebrew Clang 23.1.8 on arm64. The compiler probe needs the AMDGPU backend and its results can vary across compiler versions. All reconstructed files and executables live in a temporary directory outside the checkout.

```sh
python3 -B tools/qwen4_alignment.py
python3 -B tools/qwen4_alignment.py --sanitize --compose
python3 -B tools/qwen4_alignment.py --probe
python3 -B tools/qwen4_alignment.py --csv | cmp - docs/data/qwen4-alignment.csv
```

The [reconstructor](../tools/qwen4_offline.py) verifies the three Git blobs from 0065 and 0066. The dense header is `3be2f00e22469b06b6a78b904bc2751f50f1048e`. The runner checks application and rollback with `git apply` and `git apply -R`, then compares every restored byte. Only `--compose` needs the [rows patch](../tools/qwen4_narrow_rows.patch), tested at stack revision `e77cb2e`. It tests both patch orders, identical combined sources and both reverse orders. The default run checks the CPU columns of the CSV. `--probe` checks the full table and `--csv` regenerates it, including the compiler probe.

## CPU evidence

The patched loaders matched **2,454,528 bytes with zero field mismatches** in optimized and ASan/UBSan builds. The runner extracts the actual weight loaders and activation code. Separate non-inlined functions keep these reads distinct from the independent byte comparisons. The negative controls run the original reads in isolated processes with `-fsanitize=alignment`. Their results never supply reference bytes.

- **36,864 weight units** cover every byte offset modulo 16, including odd addresses, in all four formats.
- **33,792 activation units** cover base residues 0, 4, 8 and 12 using arrays of real `Q81` objects. Both addressing modes and all window widths from one through four are included. `TP=4` covers both three columns with the last one repeated and four distinct columns.

Each CSV row describes one format, input width and compiled column count. Counts include repeated fields. The byte test checks every raw weight field, both 16-byte activation halves and the low 16 scale bits consumed from each `ds`. It preserves those bits as an integer-valued float in place of half conversion. The `*_off16` and `*_vecs` columns count only the aligned-base subset, using the reference addresses.

The optional [wave emulator](qwen4-offline.md) keeps packed vectors for the original control and uses naturally aligned vectors for the combined candidate. All four combinations of the rows and depth settings passed. The rows-only setting reproduced the [50-case reference](data/qwen4-offline.csv), including 253,304 bitwise output comparisons and the existing safe control for the Q5_K tail.

## Static gfx906 result

The [device source builder](../tools/qwen4_isa.py) and [minimal HIP declarations](../tools/maya_fetch_probe.hpp) let Clang 23.1.8 compile the actual kernel and fold helpers at `-O3` for `gfx906:sramecc+:xnack-`, one specialization per translation unit. The comparison uses 0066 and the alignment patch alone. Four formats, two input widths and `TP=1,2,4` give 24 pairs.

| Static observation, summed over 24 kernels | Control | Patched |
|---|---:|---:|
| Global LLVM `<4 x i32>` loads with `align 16` | 396 | 0 |
| Same loads with `align 4` | 112 | 112 |
| Same loads with `align 1` | 0 | 396 |
| Assembly `dwordx4` vector memory load sites | 508 | 508 |

The `base_` and `copy_` columns describe the control and patched kernels respectively. The smaller weight headers changed from `align 2` for Q8_0 and `align 8` for IQ4_XS to `align 1`. The K formats use a full vector for the header, so their small-header cells are empty. All **24 assembly bodies matched exactly** between `.cfi_startproc` and `.Lfunc_end0`. Register counts and spill metadata also matched. Q4_K with 4096 inputs and `TP=4` reported two VGPR spills and 12 private bytes on both sides.

These are static instruction sites, without loop counts or timing. The probe substitutes vector types and device intrinsics and omits the ROCm headers, device libraries and host launch. It establishes no GPU execution result, hardware failure, throughput change or production impact.
