# Experiment 147 · Where did the accepted drafts come from?

The passing rank 131 coding session kept 2,440 positions proposed by suffix lookup. **1,559 came during the rename turn.** The logged totals say when lookup helped, but the old logs cannot identify the original text's location. The optional diagnostic below records that location by category while leaving the model in charge of verification.

| Passing task | Lookup positions verified | Kept | Turn with most kept | Kept on that turn |
|---|---:|---:|---|---:|
| A1 agent | 918 | 716 | 4 · Spanish report | 463 |
| B1 coding | 2,810 | 2,440 | 2 · Rename | 1,559 |

[Historical counts per turn](data/maya-draft-sources.csv) · [Measured width histogram](data/maya-lookup135.csv) · [Experiment 135](report-maya-gfx906.md#experiment-135--recover-a-code-match-after-repeated-lines)

The table uses the measured requests from each of the two passing single sessions. The failed B1 repeat stays outside these totals. It kept 4,553 lookup positions in the rename turn alone and still dropped a required final newline.

## What the diagnostic can answer

The [patch](../tools/maya-origin147.patch) retains one source offset inside the suffix drafter. It examines the **verified part** of the winning continuation only. The matched prefix, bonus token, proposals discarded by the cost policy and ordinary DSpark drafts are excluded. The DSpark category still includes its own optional suffix extensions.

* **Prompt** covers the input consumed at the start of this span, including reused history, tool results and previous answers. The offset alone cannot identify a file.
* **Generation** covers positions generated since this span began. A resumed span gets a fresh boundary.
* **Crossing** windows straddle that boundary. The checker counts each window once and allocates its individual verified and accepted positions to the correct side. If the first rejection occurs inside the prompt, no position from the generated side of that window is kept.

The code records aggregate counters without printing tokens, offsets, prompt text, request IDs or filenames. It marks a span invalid after cancellation, tree verification or inconsistent accounting. Acceptance is counted before stream termination and can differ from delivered output. The [report reader](../tools/maya_origin147_report.py) checks one session at a time against the engine's existing lookup totals and the [serial counters](maya-rounds142.md). Its JSON output contains counts only.

## Reproduce offline

Use the [pinned Maya revision](https://github.com/mw00/project-maya/tree/51748ca0ee993e970e7dd15f06bbac624531e102) in a local repository. The optional cross-build also uses the pinned [llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d) and [cached build inputs](../tools/maya_hip_inputs.csv).

```sh
python3 -B tools/maya_origin147_report.py
python3 -B tools/maya_origin147.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_origin147.py --maya "$maya" --sanitize
python3 -B tools/maya_origin147.py --maya "$maya" --llama "$llama" --inputs "$inputs" --clang "$clang"
```

The [CPU fixture](../tools/maya_origin147.cpp) drives the actual lookup policy and serial observation sites with a synthetic model and clock. Each run checks 1,513 synthetic spans. The original, compiled-out and enabled builds passed with rank 131 alone, with 142, and with 135 plus 142. ASan and UBSan passed. Clang 23.1.8 produced identical Linux x86-64 objects for the CLI and suffix drafter with the instrumentation compiled out. Each source combination reversed byte for byte.

## After migration

Use a disposable public rank 131 tree with 142. Apply the origin patch last. **Clean-build all C++ consumers**, including the CLI and the `maya_spec` library, with `-DDS4_TEST_ORIGIN147=1`. The definition changes the class layout. Set `DS4_TEST_ORIGIN147=1` and `DS4_TEST_ROUNDS142=1` in the diagnostic process. Use ordinary serial verification, keep the same settings on both controls and the trial, and exclude warmup. Supply the number of decode spans from an independent ledger, including resumed parts.

```sh
python3 -B tools/maya_origin147_report.py --log "$session_stderr" --spans "$span_count"
```

First compare equivalent instrumented controls, then repeat timing without the observer. The source-offset store remains in the diagnostic build even with reporting disabled. Return to the unmodified binary or reverse the patch and rebuild cleanly without the definition. Compare original-document edits separately from newly written programs, require exact file and tool checks, and track time to first payload, time to text or a tool call, task duration and GPU energy. No origin breakdown or speed change has been measured on the Radeon VII.
