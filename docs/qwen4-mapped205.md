# A smaller grid for Qwen 4 draft inputs

**Experiment 205 · Qwen4-35B-A3B · Q4 Lite · 29 December 2026 · Offline.** One launch prepares seven inputs for the MTP draft model. Only the residual needs many blocks. The [optional change](../tools/qwen4_mapped205.patch) sizes each input separately. With capacity four and four rows it schedules 36 blocks instead of 224. No device timing, quality or energy result is available yet.

![Original and compact launch sizes for a single four-row draft graph](img/qwen4-mapped205.svg)

## Which work goes away?

[Strata's single-session graph](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/src/core/mtp.cpp#L1938-L1950) stages inputs before producing the first proposal. This copy also runs when the draft stops early. The [server example](../serve/mkcfg.py) requests `--spec 4 --spec-min-p 0.5`. The graph capacity and actual row count must be checked independently. The [table](data/qwen4-mapped205.csv) covers every combination from one through eight rows. The single-row capacity is a boundary test.

For `T` rows, the original grid assigns `min(8 × T, 32)` blocks of 256 threads to **each** copy. Six transfers need at most 256 words apiece. The trial leaves the residual's 8,192 words per row on the original blocks and grid stride, including multiple passes for scalar or large transfers. It gives each small copy one block. Both paths use the same alignment test, vector and scalar choices and stream.

When `T` equals the graph capacity, the last four step words and 16 position words already appear in the two longer copies. The original launch has two writers to each of those 20 words, reading from the same addresses. The candidate skips the extra writers only after checking both source and destination offsets. No incorrect model answer has been attributed to these duplicates. At partial width both extra rows still need copying.

| Capacity four | Original blocks | Compact blocks | Redundant stores removed |
|---:|---:|---:|---:|
| 1 row | 56 | 14 | 0 |
| 2 rows | 112 | 22 | 0 |
| 3 rows | 168 | 30 | 0 |
| 4 rows | 224 | 36 | 20 words |

The launch count stays at one. Most removed blocks would perform no data transfer. The number of useful residual bytes stays fixed, so the gain may be small. The trial leaves draft probabilities, stopping rules, sampling, target verification and expert placement untouched. Later two-copy MTP steps and concurrent three- or six-copy graphs take the original path.

## What was checked

The [runner](../tools/qwen4_mapped205.py) restores Strata through 0067 in a temporary tree and verifies byte-exact reversal. It uses the actual seven input descriptors, host dispatch and indexing loops. The [CPU test](../tools/qwen4_mapped205.cpp) replaces device memory operations with checked word copies. Each layout runs all 16 source and destination offsets modulo 16 bytes at word granularity, plus one case with every buffer aligned. It compares every address, word, write count and sentinel with an independent map. The tests also exercise 552 offset combinations, invalid shapes, disabled settings and the separate-copy fallback.

- **612 layouts** matched across 16,806,064 unique words. The trial used vector accesses for 1,976,856 words and scalar accesses for 14,829,208. It removed 2,720 duplicate writes. The CPU test passed ASan and UBSan.
- **Linux x86-64 and gfx906** builds checked the MTP caller and HIP unit with Clang and LLD 23.1.8 using [pinned ROCm inputs](qwen4-hip.md). The disabled object matched the original byte for byte. All 23 existing device bodies stayed identical with the test enabled.
- Both kernels use 12 vector and 18 scalar registers with zero spills and zero fixed shared or private bytes. Code size changes from 408 to 444 bytes and the argument segment from 448 to 456 bytes.

## Reproduce and revert

```sh
python3 -B tools/qwen4_mapped205.py
python3 -B tools/qwen4_mapped205.py --strata "$strata"
python3 -B tools/qwen4_mapped205.py --strata "$strata" --sanitize
python3 -B tools/qwen4_mapped205.py --strata "$strata" --inputs "$inputs" --clang "$clangxx"
```

In a separate gfx906 build apply the patch after 0067 and define `STRATA_TEST_MAPPED205=1` when compiling `elementwise.cu`. Leave `STRATA_MTP_MULTI_COPY` unset. Run control, trial, control in fresh processes. Set `STRATA_GFX906_MAPPED205=1` **before graph capture** for the trial only. Confirm `copy_mapped205_kernel`, grid dimensions and correct step and position rows after graph replay. Exercise full and partial windows, scalar fallback and the ordinary seven-input call. Check identical proposals, confidence, acceptance, tool outputs and files on fixed prefixes before timing. Stop on any mismatch.

Measure complete single-session tasks, first payload, decode, wall time and joules per correct task with fixed settings. Check the concurrent path separately. Unset the trial switch and restart to recapture the original graph. Rebuild without the overlay for full rollback.
