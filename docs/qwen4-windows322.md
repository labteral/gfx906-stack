# Can we trust the Qwen4 verification record?

**31 December 2026 · Qwen4-35B-A3B · Offline check 322.** A simulated transfer error in Strata's `--window-hashes` diagnostic made the original writer report the previous window's residual hash as the new one. The [optional patch](../tools/qwen4_windows322.patch) stops the CLI with a nonzero exit code on a failed transfer, write or close. It also escapes a literal percent sign in the help for `--deterministic`. There is no evidence that a transfer failed in a published run. The patch changes no model computation or default placement.

For unforced timing after verification, use the [serial request and energy comparison](serial327.md#compare-fresh-sessions) with the Qwen4 workload and the same model placement in both controls.

## What we verified offline

The [source check](../tools/qwen4_windows322_check.py) restores [Strata](../engines/strata/README.md) through patch 0067 in a temporary directory. On gfx906 the HIP compatibility header maps `cudaMemcpy` to `hipMemcpy`. The [CPU fixture](../tools/qwen4_windows322_test.cpp) runs the original and modified writer code with a stand-in for that copy. The stand-in leaves the destination unchanged on failure. Two successive windows have the same size and different inputs so reuse is visible.

| Case | Patched writer |
|---|---|
| One single-row window, then two four-row windows | Same bytes as the original |
| Copy failure on the third window | Reports failure before emitting a third record |
| Failed header, argmax or newline write | Rejects all three failures |
| File error flag or buffered error on close | Rejects both failures |
| No hash output requested | No diagnostic copy or file operation |

Clang 23.1.8 compiled the complete Linux x86-64 `generate.cpp` object with HIP headers and the [existing compiler fixes](../tools/qwen4_diag.patch). The object contains the HIP copy import and all three diagnostics. Reversing the writer patch restored the source byte for byte. No GPU ran in this test. It provides no new timing, energy or answer-quality result.

```sh
python3 -B tools/qwen4_windows322_test.py
python3 -B tools/qwen4_windows322_check.py --strata "$strata"
python3 -B tools/qwen4_windows322_check.py --strata "$strata" --inputs "$cache" --clang "$clang"
```

The second command uses the local pinned Git commit and a native C++ compiler. The third adds the [nine cached inputs and LLVM 23](qwen4-head.md) for cross-compilation.

## Where a short check stops being representative

The compiled `q4_lite` geometry groups four cells and budgets 2,048 selected cells. The [selection width](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/include/strata/kernels/qsa.hpp#L131-L140) also allows for three cells in an unfinished block. The ordinary causal path can keep every cell through 2,051. At 2,052 cells it must make a selection. The fixture checks the original width function from 2,048 through 2,054 cells. Device dispatch and the selected indices still require inspection.

For a native pack and exactly 2,048 prompt tokens, the first verifier window processes the last prompt token at position 2,047. With four rows next, the verifier sees 2,049 through 2,052 cells in one window. The rows belong to one conversation. Tree decoding, prompt processing and concurrent clients have different semantics. [DeepSeek's tile boundary](maya-attn199.md#checking-the-rest-of-the-attention-kernel) uses attended rows instead.

## Compare after migration

Apply the patch in isolated copies of the series through 0067. Rebuild the CLI in each arm with identical flags. Use the same writer for the control, candidate and second control. Hold the model, tokenized input, seed, host workers, placement, context, KV format and clocks fixed. Keep the CPU expert path in use if that is the path under test. Adding `--deterministic` can move misses to the GPU.

```sh
patch_file="$PWD/tools/qwen4_windows322.patch"
git -C "$tree" apply --check "$patch_file" && git -C "$tree" apply "$patch_file"
```

Use three fresh processes on an idle device, a new private directory and a fixed continuation of 256 or more token IDs stored in `$follow`. Supply its exact token count as `$count`. Use the [baseline](../bench/bench_qwen4.sh) model arguments in the Bash array `args`, including the 2,048-token prompt and enough context for the last complete window. The example supplies the speculation and output limits separately. Leave tree, batch and serving modes off.

```bash
set -eu
umask 077
record_windows() {
    local dir="$1" exe="$2" rc=0
    mkdir "$dir"
    STRATA_SPEC_T_CYCLE=4 "$exe" "${args[@]}" --spec 4 --adapt-every 0 \
        --max-new "$count" --spec-follow "$follow" --window-hashes "$dir/windows" \
        >"$dir/profile" 2>"$dir/stderr" || rc=$?
    printf '%s\n' "$rc" >"$dir/status"
    return "$rc"
}
record_windows "$out/first" "$control"
record_windows "$out/trial" "$trial"
record_windows "$out/last" "$control"
python3 -B tools/qwen4_windows322.py --follow "$follow" "$out/first" "$out/trial" "$out/last"
```

Keep the files private. The [reader](../tools/qwen4_windows322.py) compares complete window records, including raw argmax IDs before forced substitution. It reconciles committed positions with the CLI draft totals and recomputes how many emitted tokens differed from their original predictions. The final commit may extend beyond the requested output. A failed process, missing row, repeated file or disagreement between controls invalidates the comparison. The reader assumes the same input and build settings in each arm.

These hashes cover final residual rows. They cannot establish equality at every layer. If the records differ, first locate the earliest differing window and compare QSA selections and GDN state on fixed inputs. For quality, require matching free responses, draft acceptance, tools, files and tests separately. Remove diagnostic flags and forced output before measuring per-session decode, time to first token, completed task duration and joules per successful task. Keep concurrent throughput separate. Restore the original executable for rollback and reverse the optional patch with `git -C "$tree" apply -R "$patch_file"`.
