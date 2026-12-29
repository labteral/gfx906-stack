# Qwen4 code edits and tool arguments

**Experiment 181 · CPU replay, 29 December 2026.** The most useful index depends on the output format. For a plain file rename, the longer index (V2) removed 10.35% of the verification rounds. For the same rename inside a JSON string, searching an escaped copy of the input (Shadow) removed 65.98%. Continuing a file from its first half changed little. These counts come from fixed reference text. The model, accelerator and tools did not run.

![Fewer rounds and positions by output type](img/qwen4-suffix181.svg)

## What is actually available on HIP

[Strata's main executable](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/src/program/generate.cpp#L4714) starts with V1 on HIP. Its [serve path](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/src/program/generate.cpp#L17864-L17882) can enable either feature separately. The standalone Q4 Lite executable has a different entry point.

- `STRATA_SUFFIX_V2=1` remembers eight locations per three-token key, also indexes six-token matches and tries continuing the previous match first. V1 keeps four locations. With `--max-context 262144` the main path requests room for another 4,096 tokens. On a host with 48-byte slots this means 1,048,576 slots per table, or **48 MiB for V1 and 96 MiB for V2** in CPU memory. This excludes history, process overhead and Shadow.
- `STRATA_SUFFIX_SHADOW=1` also searches JSON-escaped or line-prefixed views of up to the last 32,768 prompt tokens when its cue scanner triggers. A raw match wins a tie. A long full raw hit can skip this search. The extra codec, transformed text and indexes cost additional CPU memory and time.
- The [public tokenizer directory](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/tree/7075570aadec5c33168c9295521d032bc2b83c48/tokenizer) contains the BPE vocabulary and merges inside `tokenizer.json`. The pinned [PackBpeCodec](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/src/spec/pack_bpe_codec.cpp#L260-L268) expects separate `vocab.json` and `merges.txt`. We reproduced a missing vocabulary error with the JSON alone. The server silently omits Shadow if loading fails. This concerns the optional copy path. Other packs may already have the files.

The [reset benchmark](qwen4-reset182.md) measures the CPU work of rebuilding each index for a new prompt at the 262,144-token limit.

## One file at a time

| Output | HIP default rounds | Trial | Trial rounds | Positions before → after | Files with fewer / more positions |
|---|---:|---|---:|---:|---:|
| Unchanged file | 37,108 | V2 | 31,786 | 295,462 → 253,272 | 95 / 0 |
| Rename | 41,678 | V2 | 37,365 | 315,520 → 281,442 | 95 / 0 |
| Rename in JSON | 123,242 | Shadow | 41,932 | 505,321 → 314,810 | 95 / 0 |
| Unified diff | 50,905 | Shadow | 36,578 | 263,354 → 231,059 | 92 / 3 |
| Second half | 95,378 | Shadow | 95,374 | 229,606 → 229,651 | 3 / 8 |

Each line totals 95 independent cases at width 8. Every round offers up to seven guesses, accepts the matching prefix and commits that prefix plus one reference token. Positions equal output tokens plus rejected guesses. The drafter sees only the prompt and committed prefix. Reference text never changes, so these checks say nothing about answer quality. There is no learned draft model, cost selector, adaptive limit, padding, full chat template or concurrency here.

The [complete table](data/qwen4-suffix181.csv) covers widths 4, 8, 16, 32 and 64, V1 and V2, each with and without Shadow. For JSON at width 8 the combined trial needed 42,213 rounds, slightly more than Shadow alone. At width 64, V2 alone increased verification positions on 47 continuations. A larger maximum can waste substantial work. Keep the existing width policy fixed for live trials.

## Reproduce

Use the [pinned Strata repository](https://github.com/Niko1221/Strata/tree/53f58154dc32c889d34be7ccd2a0985fc4fa97c7), the [public Maya Python files](https://github.com/mw00/project-maya/tree/51748ca0ee993e970e7dd15f06bbac624531e102/tools) as data, and the [pinned tokenizer](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/7075570aadec5c33168c9295521d032bc2b83c48/tokenizer/tokenizer.json). The script verifies its SHA-256 before use. Full replay used `tokenizers==0.22.2` and a C++20 compiler. The first two commands need no tokenizer package.

```sh
python3 -B tools/qwen4_suffix181.py
python3 -B tools/qwen4_suffix181.py --strata "$strata"
python3 -B tools/qwen4_suffix181.py --strata "$strata" --maya "$maya" --tokenizer "$json"
```

The [runner](../tools/qwen4_suffix181.py) extracts the upstream sources into a temporary directory, runs their unit tests and regenerates the entire table if all inputs are supplied. Add `--sanitize` for ASan and UBSan or `--csv` to print fresh counts. Both normal and sanitized replays matched. Each prompt and target round-tripped through the reference tokenizer and the [C++ harness](../tools/qwen4_suffix181.cpp) checked Strata's decoded bytes and re-encoded IDs against the reference. Role-marker spellings inside source files are ordinary text. The 33 added control tokens are outside this codec check.

Files are 4,096–16,384 bytes. The most frequent identifier with at least six characters gets an `_edited` suffix. The JSON task wraps the result as a single `content` field. The patch uses three context lines. The continuation splits at the middle line. No source file is executed.

## Reversible hardware test

Keep an untouched control pack. If the optional files are missing, build the tokenizer for a **disposable pack copy** with a new, absent tokenizer directory. The command creates only the two derived files and a byte-identical copy of the pinned JSON. Retain any other required pack metadata in that test copy. Existing directories and different tokenizer revisions are rejected.

```sh
python3 -B tools/qwen4_suffix181.py --tokenizer "$json" --prepare "$trial_pack/tokenizer"
```

Keep the same files in all arms. Verify codec activation before timing. Use the main `strata --serve` executable and the same model, quantization, prompt, context, seed, sampler and window policy. Start with both flags at 0, change only one to 1, then restart with both at 0. Check parsed tool arguments, exact final bytes, patch application and tests. Compare per-request decode, first token, total task time, host peak memory and energy per completed task, including cold setup separately. Test new code as a regression case. Measure several simultaneous clients separately. Unset both variables and return to the original pack to roll back. No defaults or published binaries changed.
