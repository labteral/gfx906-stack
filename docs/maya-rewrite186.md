# Can Maya find and repeat an edit inside a conversation?

**29 December 2026 · Single-request CPU replay and Linux link check.** Maya found the source in a synthetic code block and proposed six correct changes in the exact B1 rename. The number of simulated verification rounds fell from **179 to 167**. Escaping only the output as JSON erased that benefit. All answers were fixed before this test. Radeon throughput, answer quality, TTFT, task time and energy remain unmeasured.

![Simulated verification rounds and positions for edits in messages or JSON](img/maya-rewrite186.svg)

The [full B1 replay](maya-session188.md) subsequently checked the original DSML format and all five turns across three passing sessions.

## What the pilot sees

[Experiment 185](maya-rewrite185.md) supplied the start and end of a file. The [new patch](../tools/maya-rewrite186.patch) gets the full prompt and the tokens already committed by the verifier. Maya's suffix search locates a matching stretch in the prompt. After eight identical ordinary tokens the [rule table](../tools/maya_rewrite186.hpp) can follow that source. It learns a change only between matching stretches of at least eight tokens each. The right stretch has to align at a unique local offset. The rule must occur twice before it can modify a draft.

The table holds up to 16 rules, each consuming and producing at most six tokens. It uses at most 1,280 bytes inside the lookup. A copied occurrence cancels the conflicting rule. A different replacement must build evidence again. Losing the alignment beyond the local search or crossing a control token clears the rules. Starting another request resets the whole table. A vocabulary size check by itself cannot authenticate a tokenizer. Use only the tested 1214 tokenizer, where ordinary IDs run from 3 through 127999.

The patch can change one stretch of a lookup proposal, preserving its length. Maya can truncate the proposal or decline it. The model still verifies every selected token. A changed proposal can change the verification schedule. **Fixed answers cannot establish live quality.**

## What changed in the replay

Each row uses the same remembered-offset index in both arms. The maximum is 16 positions. The simulated alternative always delivers three correct tokens when there is room. The cost column uses [Maya's initial relative costs](maya-ramp180.md) and excludes the extra CPU work. A hit or miss refers only to the first changed token, when the verifier reaches it.

| Input and expected output | Rounds, off → on | Verified positions, off → on | Hits / misses | Estimated cost change |
|---|---:|---:|---:|---:|
| B1 file alone | 177 → 165 | 2,369 → 2,300 | 6 / 0 | −3.35% |
| B1 code block | 179 → 167 | 2,377 → 2,308 | 6 / 0 | −3.34% |
| B1 code block to JSON | 811 → 811 | 2,550 → 2,555 | 1 / 0 | +0.12% |
| B1 JSON to JSON | 194 → 188 | 2,628 → 2,607 | 5 / 0 | −1.05% |
| 95 code blocks | 26,655 → 22,586 | 273,824 → 268,010 | 1,185 / 151 | −4.02% |
| Same blocks, stop after two | 16,975 → 17,015 | 256,275 → 256,763 | 0 / 59 | +0.19% |
| 95 code blocks to JSON | 93,226 → 93,073 | 293,719 → 293,942 | 32 / 4 | −0.01% |
| 95 JSON inputs to JSON | 30,536 → 26,509 | 304,277 → 298,276 | 1,116 / 138 | −3.61% |

The B1 rows wrap the same correct file edit in four ways. They are **one file**, with synthetic surrounding messages. The 95 public files use the repeated identifier edit from experiment 185. When only output uses JSON, quotes and line endings differ from the source. Of 997 modified drafts only 39 kept the changed position after selection and 36 reached it. Matching the two formats gives longer exact copies even with rewriting disabled. Across all formats, keeping the original answer available to the verifier ensures a bad proposal costs work.

## Reproduce and inspect

The [driver](../tools/maya_rewrite186.py) tests the patched C++ lookup, including activation, special tokens, request resets and short histories. Use the [pinned sources and tokenizer](maya-ramp180.md). The [96 aggregate rows](data/maya-rewrite186.csv) cover 6,864 file and configuration pairs. The 72 public rows are reproducible without the B1 file. Add `--session` with a complete passing B1 result locally for the other 24. Neither file text nor code tokens are exported.

```sh
python3 -B tools/maya_rewrite186.py
python3 -B tools/maya_rewrite186.py --maya "$maya"
python3 -B tools/maya_rewrite186.py --maya "$maya" --tokenizer "$tokenizer" --sanitize
python3 -B tools/maya_prepare.py --trial rewrite186 --maya "$maya" --llama "$llama" --out "$new"
```

The replay matched under ASan and UBSan. The [Linux link check](maya-linux.md) with `--rewrite186` rebuilt the two affected C++ objects against a verified control. [All 33 GPU images](data/maya-rewrite186-linux.csv) matched byte for byte. The executable has not been run on the target.

## Hardware gate and rollback

Use the [isolated pilot](maya-pilot.md) for a single `--serve` sequence, with linear verification and the same sampling settings in both arms. Build with `-DDS4_TEST_REWRITE186=1`. Keep `DS4_TEST_ANCHOR135=1` and `DS4_TEST_REWRITE186_AUDIT=1` in both. Change only `DS4_TEST_REWRITE186` from `0` to `1` and back to `0` in separate processes. The default is off. To remove the entire experiment, switch back to the original executable.

```sh
python3 -B tools/maya_rewrite186.py --log "$control_log" --control
python3 -B tools/maya_rewrite186.py --log "$trial_log"
```

The audit reports how often alignment was acquired, rules reached two examples, drafts changed and the changed position survived selection in a linear lookup. Tree branches are excluded from the verdict. Require complete logs and at least one selected change to attribute any gain. Reject regressions on partial renames, the final newline, the other four B1 turns, tests or A1 tools. Compare full task time, first payload, visible output and joules along with per-request decode before considering promotion.
