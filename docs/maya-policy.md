# Causal voting for the Maya expert cache

**With every layer's capacity unchanged, voting reduced planned pulls in all 40 layers.** On the reserved 6,255 rows, modeled PCIe traffic fell from 201.265 to 198.473 MB/row (−1.39%) and CPU expert-row assignments fell by 6,053 (−1.44%). Spreading the same slots evenly within each format saved more overall, but increased pulls in 17 layers. Keep both as replay candidates. Reject recency alone.

This is a CPU replay of one mixed prompt and verification archive. No live engine settings or weights changed. It cannot establish end-to-end speed, physical PCIe traffic, energy, numerical equivalence or output quality.

[Policy](../tools/maya_policy.py) · [Replay and checks](../tools/maya_policy_replay.py) · [Layer counts](data/maya-policy.csv) · [Counts by time, width and format](data/maya-policy-blocks.csv)

![Simulated transfer volume and layer wins at a fixed memory budget](img/maya-policy.svg)

[Reserving slots for frequent experts](maya-reserve183.md) increased both CPU assignments and planned transfers under the two ranking policies. Keep those slots replaceable.

[Three starting profiles](maya-static171.md) give the same direction of change for voting. The absolute transfer volumes depend on which expert starts in each fixed slot. For live comparisons use the [same two input files](maya-static171.md#keep-the-two-inputs-fixed-for-live-tests) in every process.

The [admission check](maya-admit172.md) asks whether a paid transfer should displace a resident expert. It saved another 226 transfers on the reserved sequence and added about 14 µs of planner work per window on one M1 Max CPU thread.

## Reserved half

The [draft routing comparison](maya-draft306.md) uses draft picks recorded before the main model starts its window. At the same layer capacities it saved another 97 planned transfers, with mixed results across the three blocks.

All comparisons use the [original planner and simulator](../tools/maya_cache_replay.py). Each row contributes six selections at each of 40 trunk layers. The replay keeps all 1,501,200 selections. A distinct nonresident expert in a layer-window costs one logical host blob. Planned transfers are a subset of those bytes. MB is decimal. CPU groups count misses left after transfers. CPU picks count the corresponding expert-row pairs, including repeated uses within a window. Neither count includes predictor overhead.

| Policy | Host MB/row | PCIe MB/row | Pulls | CPU groups | CPU picks |
|---|---:|---:|---:|---:|---:|
| `rank131` | 672.717 | 201.265 | 175,811 | 412,649 | 420,595 |
| `rank256`, same model with half the frequency weight | 671.330 | 200.739 | 175,359 | 411,909 | 419,884 |
| `recent`, history alone | 693.735 | 207.461 | 181,257 | 425,663 | 434,177 |
| `victims`, voting for eviction only | 666.512 | 199.462 | 174,217 | 408,755 | 416,542 |
| `ties`, voting for transfer ties only | 669.200 | 200.187 | 174,875 | 410,520 | 418,312 |
| `votes`, both decisions | 663.341 | 198.473 | 173,351 | 406,841 | 414,542 |
| `rank131_even`, redistribution alone | 669.097 | 200.265 | 174,948 | 410,379 | 418,143 |
| `votes_even`, both decisions and redistribution | **659.417** | **197.457** | **172,474** | **404,316** | **411,870** |

The combined policy saved 3,337 planned pulls (23.823 GB, 1.89%) and 8,725 CPU picks (2.07%) against rank131. Against rank131 with the **same redistributed layout**, voting saved 1.40% of planned bytes. The two single-decision variants retain rank131 for the other decision. The history-only ablation increased planned bytes by 3.08%.

[The reuse census](maya-reuse.md) explains the workload split. Under rank 131, 98.12% of CPU groups serve a single row. Resident and pulled experts account for 415,615 of the 423,561 repeat picks. The device does more work with voting, so a lower planned transfer count alone is insufficient to select this policy.

An [exact search over fixed layer capacities](maya-halves159.md) improved modeled voting traffic by only 0.027% over the even split on the final interval and increased the CPU workload. The fitted allocation also lost on both earlier intervals.

## Decisions and budget

- Each fold starts with 767 empty dynamic slots, one fixed expert and one spare per layer. As in the original replay, the lowest initial index stands in for the unknown static profile rank. Recorded residency flags do not influence decisions.
- The original split has 561 IQ1 slots of 6,912,000 bytes and 206 IQ2 slots of 7,649,280 bytes. Both layouts use **5,453,383,680 dynamic bytes**. The even layout moves 56 slots once, within format. Divide each format's budget equally, then give spare units to layers with the largest original allocations, breaking ties by layer number. There is no live resizing.
- Vote from a rolling history of up to 1,024 completed windows, empty at each fold boundary. At layers 0, 4, …, 36 compare the current set of experts to past sets in that layer. For a decision at window `t`, only keys `j` with `t − 1024 ≤ j` and `j + 3 < t` are eligible. No current or future visit supplies a successor.
- For each eligible key, compute `D = floor(2048 × intersection_size / (current_size + past_size))`. At layer zero set `S = D`. At each subsequent sampled layer use `S = floor((3 × previous_S + D) / 4)`. This running score resets every window. Select the 32 largest positive scores, preferring newer keys on ties. The following three layers reuse that shortlist. No later layer contributes to an earlier decision.
- For expert `e` at the actual decision layer, each selected key has weight `S⁴`. Give `e` four, three and two votes for presence in that layer at `j+1`, `j+2` and `j+3` respectively, multiplied by that weight. Let `V` be the sum and `U = max(1, 9 × sum of weights)`. Rank by `256V + U × (4F1 + 2F4 + F32)`, where `Fk` counts distinct appearances in the previous `k` windows. With no matches only history contributes. The maximum score is below 2⁵⁷.
- Evict the lowest eligible score first, then the oldest use and lowest index. Protect current hits and new landings. Preserve current multiplicity first for transfers, then prefer the higher score. Keep router order on a single-row tie and index order otherwise. All plan105 transfers are charged, even when staging is the only option. No background fills, speculative transfers, skipped experts or quantization changes.

## Selection and stability

The first 1,815 windows were used for development. The two chronological checks fit each ridge control on the preceding prefix and restart each cache and online predictor at the evaluation boundary. The prefix contains all four targets of every training example. The voting policy has no fitted table or preloaded routes. The final rule was fixed before measuring it on the reserved half. That suffix was used for earlier repository experiments, so this is not independent confirmation.

| Window range, zero based, end excluded | Rows | rank131 PCIe MB/row | votes | votes_even |
|---|---:|---:|---:|---:|
| Development [605, 1210) | 3,405 | 184.768 | 182.614 | 181.937 |
| Development [1210, 1815) | 1,893 | 212.773 | 210.058 | 209.229 |
| Reserved [1815, 2420) | 1,872 | 210.168 | 209.623 | 208.995 |
| Reserved [2420, 3025) | 1,940 | 205.653 | 201.118 | 200.230 |
| Reserved [3025, 3630) | 2,443 | 190.960 | 187.828 | 186.413 |

The three reserved blocks share one continuous cache and history. The benefit was smallest in the first block. Across widths 1–6 (5,601 rows), voting saved 1.54% of planned bytes and the combined policy saved 2.05%. Across widths 7–16 (654 rows), voting **increased** planned bytes by 0.34% and the combined policy saved just 0.11%. Width is not a phase label. The first reserved block has no wide windows. The block CSV omits empty groups and repeats the row count for each format and policy. Sum bytes over both formats and divide by rows counted once.

The [even161 pilot](maya-even161.md) isolates the effect of capacity alone. It leaves rank131 in charge of all retention decisions and checks the original and modified allocations on every launch.

## Experiment 175 · Should earlier rows win transfer ties?

**Keep the original voting rule.** Two variations changed which tied experts were transferred while preserving the number of transfers for the observed miss set. Both lost to voting on the two development intervals. The [screen](../tools/maya_ties175.py) stopped after window 1,814. Neither proposal was evaluated on the reserved interval.

| Policy on the 5,298 development rows | Missed groups | Pulls | CPU assignments | Planned MB/row |
|---|---:|---:|---:|---:|
| Rank 131 | 481,034 | 144,188 | 345,961 | 194.774 |
| Voting | 475,239 | 142,437 | 341,686 | 192.420 |
| Earlier rows first on ties | 475,328 | 142,469 | 341,756 | 192.462 |
| Only the first reuse per match | 475,407 | 142,537 | 341,845 | 192.557 |

Both variations kept all 1,271,520 assignments, multiplicity ordering, cache sizes and the original eviction scores. They changed only the transfer tie break. CPU counts include repeated assignments. The [interval totals](data/maya-ties175.csv) retain the separate decisions.

* **Row position.** Give position `r` a prior `round(32 × 0.8ʳ)` starting at zero. Multiply the original score by 32 and add `U × round(7 × mean prior)` over the expert's positions. Both rounds use half up. This is a fixed hypothesis. The archive has no draft survival or phase labels.
* **First reuse.** For each historical match and expert, credit only its earliest appearance among the three completed successors. Keep that successor's original weight and the original normalizer. Different matches can still vote for the same expert.

A candidate had to beat both controls in pulls, bytes and CPU assignments with no more misses in **each** interval. In the first interval the position rule saved three pulls but added 40 CPU assignments and 31 misses relative to voting. The second interval added 35 pulls. First reuse increased pulls in both intervals. No changes were made to hardware settings or agent behavior.

## Experiment 187 · Which misses would cost the most?

**Keep the original voting rule.** Weighting past observations by the extra modeled cost of a miss increased estimated work, planned bytes and CPU assignments on both development intervals. The [replay](../tools/maya_value187.py) stopped after window 1,814. It never scores the reserved half. The [public histogram](data/maya-value187.csv) records counts by width band, weight format and number of misses. No hardware time or energy was measured.

Maya makes a separate decision for each layer. With background fills disabled there is no cross-layer queue to reorder. Within one layer every candidate costs the same number of bytes, so dividing all scores by that number leaves the order unchanged. The cost of **one extra miss** can still vary. In the fixed planner an IQ1 layer going from two misses to three adds 29 µs to the modeled split. Going from three to four adds 265 µs.

For each previously routed expert, count the other distinct misses `m` in that visit. Compute `C(m+1) − C(m)`, where `C` minimizes the maximum of host and link time plus GPU work over zero to 16 transfers. The expert can be a hit or a miss. Recompute the split in each case. Each arm uses its own cache history. The candidate scales only the three successor votes by that marginal cost divided by the layer mean over completed observations in the last 1,024 visits. It freezes the scores before processing current misses. Frequency terms, the fixed slots, 767 dynamic slots, six expert choices per row, victim protections, transfer order rule and staging charges are unchanged.

| Interval | Width | Rows | Modeled split µs per row, votes → weighted | Planned bytes | CPU picks |
|---|---|---:|---:|---:|---:|
| [605, 1210) | 1–6 | 1,951 | 20,634.8 → 20,661.2 | +0.204% | +0.118% |
| [605, 1210) | 7–16 | 1,454 | 14,772.4 → 14,775.0 | +0.035% | +0.014% |
| [605, 1210) | All | 3,405 | 18,131.5 → 18,147.7 | +0.142% | +0.080% |
| [1210, 1815) | 1–6 | 1,828 | 22,192.3 → 22,209.2 | +0.243% | +0.063% |
| [1210, 1815) | 7–16 | 65 | 15,686.1 → 15,689.1 | −0.148% | +0.027% |
| [1210, 1815) | All | 1,893 | 21,968.9 → 21,985.3 | +0.232% | +0.062% |

The sums cover 40 layers. Each row represents a processed position in mixed prompt and verification work. Window width does not count concurrent users. The candidate needed to reduce the modeled split without increasing either traffic or CPU picks against both rank 131 and voting in both intervals. The only traffic decrease was in a band of 65 rows with more CPU picks. The score calculation itself would add work.

`python3 -B tools/maya_value187.py` checks the marginal costs, history limits, histogram and both controls against the original counts. Add `--trace "$trace"` with the local archive and NumPy to repeat the decisions. The default engine and cache remain unchanged.

## Experiment 197 · Refreshing every eight positions

**Keep updating the forecast at every window.** The [eight-position replay](../tools/maya_cadence197.py) skipped 639 of 1,210 forecast updates but required 1,213 more expert transfers and 2,931 more CPU picks. Both development intervals got worse. The replay stopped at window 1,814 and left the reserved sequence unused.

| Development interval | Processed rows | Forecasts, current / slower | Planned PCIe bytes | CPU assignments | Modeled split cost | Break-even per skipped update |
|---|---:|---:|---:|---:|---:|---:|
| [605, 1210) | 3,405 | 605 / 337 | +0.476% | +0.514% | +0.451% | 1.039 ms |
| [1210, 1815) | 1,893 | 605 / 234 | +1.435% | +1.397% | +1.217% | 1.364 ms |

The clock advances by processed positions, including unaccepted verification rows. At the start of each window, refresh the forecast if the number of completed positions has crossed a multiple of eight. A wide window can cross several boundaries but triggers one update. Only the predicted successor votes are reused. The recent counts, router choices, transfer plan, landing and eviction decisions update on every visit. The simulation computes both forecasts for comparison and charges the same warm-RAM cost model used in experiment 187.

The last column divides the extra modeled cost by skipped updates. It assumes all saved CPU time lies on the critical path. These figures are neither measured host times nor GPU speedups. The [counts by width](data/maya-cadence197.csv) cover 5,298 positions, 40 layers and all 1,271,520 assignments. The archive mixes prompt and verification work with no separate task or concurrency labels.

`python3 -B tools/maya_cadence197.py` checks the table against the per-window controls. Adding `--trace "$trace"` replays the decisions on the local archive. The engine is unchanged.

## Experiment 198 · Matching the last row

**Keep the single-window match.** Two consecutive windows required more PCIe traffic in both development intervals. Giving extra weight to the last row helped in development, but cost 52 additional transfers on the reserved sequence, including 41 at widths 1–6. On that same sequence it saved 741 CPU assignments. [Counts by time and width](data/maya-context198.csv)

| Match | Interval | Planned PCIe bytes | CPU assignments | Modeled split cost |
|---|---|---:|---:|---:|
| Two windows | Development 1 | +0.045% | −0.008% | −0.002% |
| Two windows | Development 2 | +0.140% | −0.064% | −0.019% |
| Last row | Development 1 | −0.101% | −0.048% | −0.050% |
| Last row | Development 2 | −0.148% | −0.255% | −0.234% |
| Last row | Reserved | **+0.034%** | **−0.179%** | **−0.107%** |

All changes are relative to voting at the original 767 dynamic slots. Keep three quarters of the current similarity `D` and add one quarter of a second similarity, rounding down before mixing across layers. The two-window rule compares both predecessors, skipping keys without one. The last-row rule compares just the final six picks in each window. The final row can be an unaccepted draft. Current decisions never use its later acceptance. Both variants keep every pick and the original transfer budget for each miss count. Only the last-row variant advanced to the reserved half. It increased planned traffic in two of the three chronological blocks. The [replay](../tools/maya_context198.py) covers one mixed archive without task labels.

The [native scorer comparison](../tools/maya_context198_cpu.py) verified 27,878,400 integer scores per arm against the Python calculations, including ring wrap. On one Apple M1 Max CPU thread with Apple Clang 15 and `-O3`, median time per window went from 103.47 to 121.43 µs. The last-row variant was slower in [all 12 alternating pairs](data/maya-context198-cpu.csv) by a median paired 17.37 µs. Its additional masks took 491,568 bytes. After a warmup per arm, each call allocated fresh state and wrote all output scores. Input masks, reference checks, cache placement, weight movement and the model were outside the timed interval. The split cost above excludes scoring. Neither measurement determines Xeon or Radeon speed, quality or energy.

`python3 -B tools/maya_context198.py` checks the counts, controls and synthetic cases. Use `--trace "$ROUTE71"` for the full replay. Add `--timing` to run the scorer comparison separately with NumPy and a C++17 compiler.

## Experiment 329 · Five changes to voting

**Keep the original voting rule for the next comparison.** Every alternative increased planned PCIe traffic in the second interval. The first interval alone would have favored two changes. Adjusting for chance saved 567.9 MB there, then required 16 extra transfers in the next interval. Extra weight for rare experts saved 490.4 MB, then added 485.1 MB and 24 CPU assignments.

![Changes in transfer volume, CPU assignments and modeled cost for each predictor and interval](img/maya-match329.svg)

Each cell gives the change from voting in the first and second intervals, in that order. The baseline uses 86,855 and 55,582 transfers. Both intervals have 605 windows, with 3,405 and 1,893 positions respectively. The [underlying counts](data/maya-match329.csv) separate widths 1–6 from 7–16. Width counts evaluated positions in one mixed prompt and verification sequence. It cannot identify concurrency or separate A1 from B1.

| Change | Transfers | CPU assignments | Modeled split time (ms) |
|---|---:|---:|---:|
| Adjust for chance | −78 / +16 | −186 / −9 | −69.88 / −10.42 |
| Favor rare picks | −67 / +64 | −173 / +24 | −46.14 / +0.71 |
| Favor recent keys | +6 / +243 | +29 / +449 | +6.53 / +122.92 |
| Divide by width | +56 / +195 | +300 / +285 | +56.78 / +91.93 |
| First use only | −15 / +35 | +24 / −46 | −9.95 / −22.62 |

The [replay](../tools/maya_match329.py) resets the cache and history at windows 605 and 1,210. It stops before window 1,815. Each change must lower total planned bytes and modeled split time without adding CPU assignments **in each interval**. The [split estimate](../tools/maya_value187.py) sums the longer of CPU and link time, plus GPU time, per layer and window. It excludes the cost of prediction. These differences are small. For example, the 10.42 ms saving from chance adjustment in the second interval is 0.025% of 41.59 modeled seconds. There is no hardware, quality or energy result for these changes.

All variants use the original 767 dynamic slots and every routed expert. Each changes one part of the [voting rule](#decisions-and-budget).

- **Chance** subtracts the expected overlap of independent uniform sets. For sizes `a`, `b` and intersection `c`, use `floor(2048 × max(0, 384c − ab) / (384(a+b) − 2ab))`.
- **Rarity** doubles the weight of an expert in both the overlap and set sizes if it appeared in fewer than eight of the previous 32 windows at that layer.
- **Recency** discounts a key for selection by `1024 / (1024 + age)`, rounding down. The newest key with three complete successors has age zero. The next layer receives the undiscounted score.
- **Per row** divides each weighted successor contribution by its width, rounding down. Use the same adjusted sum to normalize the votes.
- **First use** credits each expert once per key, at its first appearance among the three successors. Keep the original normalization and all frequency counts.

The [tests](../tools/maya_match329_test.py) check rollover, future windows, layer order, weighting and the decision rule. Check the public counts locally with `python3 -B tools/maya_match329.py`. With the original capture, run `python3 -B tools/maya_match329.py --trace "$ROUTE71" | cmp - docs/data/maya-match329.csv`. The output contains aggregate counts only.

## Native integration and decision checks

[Opt-in Maya patch](../tools/maya-vote138.patch) · [Scoring header](../tools/maya_policy_cpu.hpp) · [Decision harness](../tools/maya_vote138.cpp) · [Reproduction](../tools/maya_vote138.py)

Only `DS4_TEST_VOTE138=1` enables the policy. Start from the [rank 131 configuration](report-maya-gfx906.md#predicting-which-transferred-experts-to-keep) with cache 123 enabled. Apply the patch to the model source and copy the header to `src/ds4/maya_policy_cpu.hpp` in a disposable tree. Rebuild the DS4 executable. The switch chooses both eviction and transfer tie breaking. It does not redistribute slots. Leaving the 131 coefficients loaded provides the original ranking on a rejected visit. Without the file the fallback is the 32-window frequency policy. Unset the switch and restart to restore the previous policy, or reverse the patch, remove the added header and rebuild. No production settings or binaries were changed.

The service thread owns the history. It records all 40 trunk layers regardless of misses. A partial window, out-of-order sequence, changed width inside a window, invalid expert ID or duplicate within a row invalidates the history. Only layer zero can start over. Draft visits can separate complete windows. The per-layer vote vector is cleared immediately after synchronous admission decisions. Signed 64-bit comparisons retain negative control scores and full vote precision. Current hits, in-flight fills, pending landings, swap destinations, borrowed memory and direct-reading devices keep the original protections.

The CPU harness extracts the model's actual setting, score lookup, service branch, both ordering rules, landing guard and destination selection. It simulates warm RAM with the existing integer cost model and immediate completion after each layer. For single rows it keeps router order. For wider windows it reconstructs a legal assignment from the observed multiplicities, which are sufficient for the extracted decisions. The oracle checks the ordered transfer list and the set of occupied experts after **every one of 72,600 layer visits per configuration**. Every decision matched for the original and redistributed layouts under both ranking policies, and for voting without a coefficient file. Reversal was byte-exact on both public and lab rank 131 sources.

The synthetic control deliberately includes all-hit windows, repeated ties and small caches. The switch produced 10,410 planned transfers versus 10,401 with history alone. A synthetic regression case is useful for detecting mismatches even when its policy performs worse. Separate checks exercise incomplete histories, malformed inputs, sequence rollover, negative scores and wide score comparisons.

## CPU cost

[All timed passes](data/maya-vote138-cpu.csv) · [Initial implementation](https://github.com/labteral/gfx906-stack/blob/8ca0c233f0ef29619d04027c2acd0be96cae3833/tools/maya_policy_cpu.hpp)

Each pass covers all 1,815 reserved windows. The local Apple M1 Max test used Apple Clang 15, C++20 and `-O3` on one thread. All six orderings ran twice after one untimed pass per policy. The harness times cache lookup, ranking, sorting, simulated placement, history updates and aggregate checks. Generating inputs, fitting the table, per-visit oracle checks and creating the fixture precede or sit outside the timed interval. Weight reads, GPU work, real PCIe traffic, model generation and tool execution are absent.

| CPU replay | Median wall µs/window | Median thread µs/window | Planned pulls |
|---|---:|---:|---:|
| Rank 131 | 101.03 | 100.60 | 175,811 |
| Initial voting | 322.19 | 320.81 | 173,351 |
| Packed voting | 168.42 | 167.65 | 173,351 |

Packed voting used **47.72% less wall time** than the initial implementation by median paired change. It won all 12 comparisons against that implementation, and lost all 12 to rank 131. Its additional median cost over rank 131 was **19.60 µs per evaluated row**. Earlier independent pairs estimated 65.00 µs per row for the initial version and 25.70 for packed voting, with a large change in control time between series. Use the interleaved comparison above for this host. Neither processor time nor transfer savings can be extrapolated to the Xeon or added directly to live decode.

The packed implementation indexes integer similarity scores in 1,025 buckets. It visits equal scores newest first, merges weights from overlapping successor windows once per group of four layers, and stores each visit as up to 24 expert IDs or a 384-bit mask in the same 48 bytes. Sampled layers also retain masks for matching. All **27,878,400** packed scores matched the Python oracle on the reserved sequence, including ring rollover. The scorer alone takes 2,563,608 bytes on this host compared with 2,044,440 for the initial version. Per-layer score vectors take another 122,880 bytes of payload in the service. Keeping the optional 131 fallback table uses 11,827,200 additional bytes. No extra VRAM is required.

The simulation omits synchronization, concurrent traffic, prompt borrowing and background swaps. A different placement can change floating-point results and subsequent routes. A target run must check the emitted window, reset and skip counters before interpreting results. Repeat A1 and B1 separately with fixed profiles, compare the unmodified schedule against voting and back, and record exact task checks, time to first token, task time, decode, energy and all failures.

## Reproduce

From the repository root, Python 3.10+ suffices for public arithmetic and synthetic policy tests. NumPy enables the extra ridge comparison. The native check requires NumPy and a local C++17 compiler and builds only in a temporary directory.

```sh
python3 -B tools/maya_policy_test.py -v
python3 -B tools/maya_ties175.py
python3 -B tools/maya_policy_replay.py | cmp - docs/data/maya-policy.csv
python3 -B tools/maya_policy_replay.py --blocks | cmp - docs/data/maya-policy-blocks.csv
python3 -B tools/maya_policy_cpu_test.py
python3 -B tools/maya_vote138.py
python3 -B tools/maya_vote138.py --maya "$maya"
```

The decision harness uses a C++20 compiler and a [local Maya clone at the pinned revision](maya-cpu-offline.md#reproduce-offline). The default invocation checks the timing CSV with no external source. For the optional private checks set `ROUTE71` locally to the archive. The timing command also requires the stack Git history at `8ca0c23`. All commands keep masks, IDs, scores and coefficients in memory or an anonymous pipe. Only aggregate values are printed.

```sh
python3 -B tools/maya_policy_replay.py --verify "$ROUTE71"
python3 -B tools/maya_policy_cpu_test.py "$ROUTE71"
python3 -B tools/maya_vote138.py --maya "$maya" --trace "$ROUTE71"
CXX="$clang" python3 -B tools/maya_vote138.py --maya "$maya" --trace "$ROUTE71" --sanitize
python3 -B tools/maya_vote138.py --maya "$maya" --trace "$ROUTE71" --timing > comparison.csv
python3 -B tools/maya_ties175.py --trace "$ROUTE71"
```

The replay compares both tables and checks the published [rank131](data/maya-retention.csv) and [half-weight](data/maya-admission.csv) counts in every layer. Public tables alone cannot reproduce private routing decisions.
