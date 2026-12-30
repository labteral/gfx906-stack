# Maya IQ1_S single-token loops in the Broadwell model

**Keep the [scaled-pair experiment](maya-iq1-single.md) opt-in.** In both delta modes the Broadwell-targeted GCC loop drops six modeled micro-ops per block, yet shuffle port 5 still carries about 44 cycles of work and each load port takes on another cycle. The clearest follow-up to isolate is converting the integer delta in SIMD registers. Neither scale expansion tested here makes a consistent case for a change.

This is an offline instruction scheduling study. No x86 code ran and there are no hardware timings or speedup estimates. The [runner](../tools/maya_iq1_mca.py) makes its variants in a temporary directory. The patch and benchmark are unchanged.

## Full inner block

For a comparison including the index pass, see [pairing Q8 halves](maya-pair248.md#comparing-the-loops). That pilot retains the original weight format and tests a different activation layout. The [Linux replay](maya-pair248.md#linux-build) checks the full translation unit and a revision that avoids a spill seen in the first pairing.

One iteration processes 256 weights. The table uses MinGW GCC 16.2.0 with `-march=broadwell` and LLVM 23.1.8 with `-mcpu=broadwell`. Port columns are modeled cycles of resource use per block over 256 iterations with `-noalias=true`. P2 and P3 each have the listed value. The final column is a median completion gap in the 20-block timeline.

| Delta | Path | Instructions | µops | Loads / stores | P0 | P2, P3 each | P5 | Dot tail |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fused | Original | 153 | 173 | 79 / 0 | 22.00 | 39.5 | 44.02 | 15 |
| Fused | Scaled | 143 | 167 | 81 / 0 | 17.00 | 40.5 | 43.98 | 20 |
| Fused | Scaled + SIMD delta | 141 | 164 | 80 / 0 | 17.98 | 40.0 | 41.68 | 20 |
| Separate | Original | 155 | 177 | 80 / 1 | 23.00 | 40.0 | 44.68 | 15 |
| Separate | Scaled | 145 | 171 | 82 / 1 | 16.99 | 41.0 | 43.99 | 20 |
| Separate | Scaled + SIMD delta | 143 | 168 | 81 / 1 | 17.98 | 40.5 | 41.02 | 20 |

The [24 CSV rows](data/maya-iq1-mca.csv) include a second GCC build, `attr`, using Maya's function targets (`avx2,fma,f16c`) without global `-march=broadwell`. The processor model stays fixed. Register allocation changes. For example, the original scalar accumulator spills in both `attr` modes. In this build scaled pairs remove eight µops per block and add two loads while eliminating one store.

### Where the work goes

- Each loop reads 32 prepared indices with `movzwl`. Those addresses feed 16 `vmovq` and 16 memory-source `vpinsrq` grid reads. Each insert costs a load and a P5 operation. Eight `vinserti128` joins bring grid packing alone to **24 P5 operations**. The unchanged eight Q8 loads bring the running load count to 72.
- The other seven original fused loads cover the high words, two block scales, prepared delta sums and three stack operands. Scaled adds two memory-source `vpshufb` masks. Scale expansion uses 12 P5 operations originally (two unpacks, two inserts and eight dword shuffles) and 11 with scaled pairs (one insert, two byte shuffles and eight dword shuffles). Some other operations can use multiple ports, so assigned P5 totals also depend on scheduling.
- Grid assembly feeds `vpsignb` then `vpmaddubsw`. Originally eight independent YMM `vpmaddwd` operations can overlap with later grid work. Scaled pairs reduce seven times with `vpaddw` before a single `vpmaddwd` with ones. This saves P0 work but puts widening after the reduction. LLVM assigns the register form latency 5 and the stack-source form 11 including the load. Conversion and the loop-carried packed FMA follow. The median gap from the **last completed** byte-pair multiply to packed FMA completion grows by five cycles in both builds. The gap includes scheduling waits.
- The delta chain separately goes through an XMM `vpmaddwd`, two shuffle/add steps, conversion and a scalar accumulator. Modes 1 and 3 use a scalar FMA. Modes 0 and 2 round the product via a volatile stack store and reload it in `vaddss`. The packed FMA stays fused in all modes. The other mode bit affects only the row finish.

P5 has the largest assigned demand in the original and scaled loops. The four-wide dispatch bound drops from 43.25 to 41.75 cycles per block fused and from 44.25 to 42.75 separate in the Broadwell build. The load ports are close behind. LLVM's bottleneck analysis reports zero pressure-increase cycles for those two paths under the default alias assumption. Port demand alone cannot establish a stall cause.

## Probes and decisions

**Keep SIMD delta as a measurement candidate.** After the two horizontal adds all four dwords contain the same correction. Its magnitude is at most `8 × 32 × 128 × 15 = 491520` for valid Q8 sums, exactly representable in FP32. Using `_mm_cvtss_f32(_mm_cvtepi32_ps(ps))` retains the low result. GCC replaces a stack load for a merge operand, an XMM-to-integer move and `vcvtsi2ss` with one XMM `vcvtdq2ps`. LLVM assigns the scalar conversion to P1 and P5 and the packed conversion to P1 alone.

This removes three µops and one load across all four scaled comparisons. In `attr`, P5 falls from 42.01 to 41.27 fused and 43.01 to 41.76 separate. The same change on the original loop also removes three µops, but fused P5 rises to 45.00 in the Broadwell build. The delta completion gap does not always shrink.

**Discard the scale changes.** `direct` uses eight byte shuffles to broadcast scale bytes. Seven masks come from memory. It reduces P5 work but adds five loads and four µops against scaled in both builds, moving the most demand onto P2/P3. `wide` broadcasts the header on load and computes signed scales in YMM registers. GCC keeps the widening ones in a register, shortening the dot tail. The separately rounded simulation gets longer in both builds and `attr` spills the scalar accumulator in both modes.

## Limits and replay

The memory model changes the conclusion for separate rounding. With `-noalias=true`, the add issues before its own product store in **20 of 20** iterations for both main paths. With `-noalias=false`, LLVM links that store to unrelated index loads in the next iteration. For the Broadwell build, simulated cycles per block over 256 iterations move from 46.13 original and 44.15 scaled to 60.08 and 70.05 respectively. In the `attr` build with aliasing allowed, scaled uses 70.05 and scaled with SIMD delta uses 71.05. Neither setting models the exact forwarding dependency. These are sensitivity checks, with no reliable ranking for that mode.

The tool passes GCC's complete labeled block through `cmpq` and the backward `jne` to LLVM, retaining addresses, spills and pointer increments. It excludes the separate index-generation and pair-sum passes, call setup, final horizontal sum and worker scheduling. The model omits actual cache misses, branch prediction, operating frequency and contention. MinGW register allocation may differ from Linux. Repeating the block 9 or 20 times represents the XS trip counts only.

In the CSV, `block_rt` is LLVM's static resource bound before loop-carried dependencies. `cycles_per_block_*` includes simulation fill and drain. `may_alias_256` repeats the 256-block simulation with conservative aliasing. `pressure_cycles_256` counts pressure-increase cycles in the default simulation. `dot_tail` and `delta_to_float` are median within-block completion gaps at 20 iterations, the latter from the XMM multiply-add to delta conversion. `early_adds` counts premature reload issues in separate mode. Stack and shuffle-mask loads are overlapping subsets of all loads.

Use a local Maya checkout containing `51748ca0ee993e970e7dd15f06bbac624531e102` or the matching export. The tool reuses the [pinned extraction and patch checks](../tools/maya_iq1_single.py). Before emitting CSV it runs the expanded [scalar emulation suite](data/maya-iq1-single.csv) and checks integer lanes, dispatch, guards and output bits. All variants passed the arm64 checks across 79,832 single-token and 3,980 multi-token outputs each. The two x86 builds use `-std=c++20 -O3 -fno-fast-math -ffp-contract=off -S` and run serially. The extractor intentionally rejects unfamiliar loop shapes.

```sh
MAYA=/path/to/local/maya
MCA=/opt/homebrew/opt/llvm/bin/llvm-mca
out=$(mktemp -d)
python3 -B tools/maya_iq1_mca.py --maya "$MAYA" > "$out/model.csv"
cmp "$out/model.csv" docs/data/maya-iq1-mca.csv
python3 -B tools/maya_iq1_mca.py --maya "$MAYA" --show broadwell/scaled/unfused > "$out/block.s"
"$MCA" -mtriple=x86_64 -mcpu=broadwell -iterations=256 -noalias=false -bottleneck-analysis "$out/block.s"
"$MCA" -mtriple=x86_64 -mcpu=broadwell -instruction-tables=full "$out/block.s"
```

The optional `--show` takes the first three CSV fields joined by slashes and prints just that assembly stream. It skips emulation and simulation.
