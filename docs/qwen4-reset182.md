# Resetting the Qwen4 copy index between requests

**Experiment 182 · CPU timing, 29 December 2026.** A request marker reduced the time to reset the default index and insert 32,768 code tokens from 1.715 ms to 0.969 ms on one Apple M1 Max CPU thread. This is a small part of starting a request. Generation speed, time to first token, task time, energy and accuracy on the Radeon system remain open.

![Median index setup time for two index versions and six prompt sizes](img/qwen4-reset182.svg)

## What changes

For a 262,144-token context, [Strata](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/src/program/generate.cpp#L23815-L23820) clears the index between requests before appending each prompt token. The [default index and V2](qwen4-suffix181.md) clear 48 and 96 MiB of slots respectively, even for a short request. The constructor still allocates and initializes this memory.

The [optional patch](../tools/qwen4-reset182.patch) uses the space available inside each 48-byte slot for a 32-bit generation next to its key. A slot from a previous request ends the current lookup's probe chain. On insertion the old count is set to zero before recording the new position. No position shifts are needed for that first entry. Readers only consider the current count. Cursor, history and Shadow state are reset every time. Before a generation number is reused, the full tables are cleared.

This is logical invalidation. Old hashes and positions can remain allocated until overwritten. Do not rely on it for memory erasure. Keep the existing process isolation. A trial requires a clean rebuild of all users of the C++ header, including the main program and `strata_spec`.

## Paired tests

The [raw timings](data/qwen4-reset182.csv) are nanoseconds. Both implementations run inside the same process, in alternating order with identical input for each pair. The [harness](../tools/qwen4_reset182.cpp) uses four warmup pairs followed by 16 measured pairs per input, index and length. It measures reset alone and reset through the final prompt-length update. Some reset-only deltas are below clock resolution. The chart uses the full interval.

- Apple M1 Max, arm64, Apple Clang 15.0.0, C++20 `-O3`, one CPU thread. No affinity or frequency lock. This host has a different cache and memory system from the Xeon.
- Code uses the 253,272 ordinary Qwen4 tokens from the [95 public files](qwen4-suffix181.md). Read successive tokens from a deterministic random offset per pair and wrap around when necessary. The separate random input draws ordinary token IDs to stress cold insertions.
- The final version took less time in all 384 pairs. The six sizes range from 16 to 262,144 tokens. An earlier prototype cleared all eight positions on first use and placed the marker at the end of the slot. On the largest random V1 case it increased the median paired time by 12.89%. Moving the marker and skipping shifts in empty slots were tested together in the final run. The data cannot isolate their individual effects.
- Both compile paths passed 98,304 individual proposal comparisons each, including lookups with uncommitted extra tokens, short full tables, repeated resets and consensus mode. The gfx906 build also forced generation wrap and collisions across the last slot. With index reuse, all 9,500 file/configuration cases reproduced the [fresh-index aggregate table](data/qwen4-suffix181.csv). The sanitized run passed ASan and UBSan. No model was loaded.

## Reproduce and reverse

Use the same [local inputs as experiment 181](qwen4-suffix181.md#reproduce). The first command checks the published data. The second runs the C++ checks with the pinned sources. The third adds tokenized replay. Run timing separately from instrumentation.

```sh
python3 -B tools/qwen4_reset182.py --summary docs/data/qwen4-reset182.csv
python3 -B tools/qwen4_reset182.py --strata "$strata"
python3 -B tools/qwen4_reset182.py --strata "$strata" --maya "$maya" --tokenizer "$json" --sanitize
python3 -B tools/qwen4_reset182.py --strata "$strata" --maya "$maya" --tokenizer "$json" --bench > paired.csv
python3 -B tools/qwen4_reset182.py --summary paired.csv
```

For the isolated host pilot, apply the patch in a disposable Strata series checkout and rebuild with the usual gfx906 configuration. Only `STRATA_GFX906_RESET182=1` at construction enables lazy reset. The original binary is the timing control, since the patched HIP build also checks the marker when the switch is off. Measure each V1 or V2 configuration separately. Include long prompts, code, new text, alternating clients, exact outputs, peak memory, cold startup, warm TTFT and task energy. Reject any cross-request match or changed output. Unset the variable and restart for full resets. Return to the original build to undo the layout change.
