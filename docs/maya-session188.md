# Replaying the lookup across five coding turns

**29 December 2026 · DeepSeek V4.1 Flash 1214 Maya-XS.** In three separate passing B1 sessions, learning repeated edits helped during the rename. With all five turns included, the estimated work fell by **0.85–1.44%** with a three-token alternative. A five-token alternative left very little difference. This is a CPU replay of fixed replies. The [live results](maya-rounds142.md) still describe the original engine.

![Estimated work and target calls across three complete single-client coding tasks](img/maya-schedule188.svg)

## Can we reproduce the original decisions?

The [driver](../tools/maya_session188.py) reconstructs each prompt and completion from the conversation, the original tool definitions, the pinned 1214 encoder and the tokenizer. It checks prompt lengths, response lengths and the prefix at the reply boundary. DeepSeek writes a string parameter directly inside a DSML tool call. The JSON representation in the client log escapes newlines. Treating that representation as the model's output would test a different task.

The [C++ comparison](../tools/maya_session188.cpp) feeds the reconstructed tokens into the original lookup, the [remembered offset](report-maya-gfx906.md#experiment-135--recover-a-code-match-after-repeated-lines) and the [edit pilot](maya-rewrite186.md). At each logged round it freezes all three proposals before reading the next token. It only uses the logged acceptance length afterward. Unlogged steps advance the history. The comparison never infers an unlogged draft or assigns its cost to a lookup.

| Session | Timed requests | Logged lookup rounds | Offered | Recorded and replayed matches | Offset only | Offset plus edits |
|---|---:|---:|---:|---:|---:|---:|
| 105 | 20 | 248 | 2,282 | 1,929 | 1,930 | 1,949 |
| 123 | 23 | 330 | 2,313 | 1,838 | 1,847 | 1,858 |
| 131 | 18 | 302 | 2,810 | 2,440 | 2,440 | 2,449 |

The original matched the **accepted prefix length at all 880 positions**, with the logged proposal width as the limit. Seven lookups ran out of reconstructed reply tokens before the full proposed width. In those cases we can confirm the observed prefix only. The logs do not establish token-for-token equality for unobserved positions. The edited proposals yielded a longer prefix in 12 windows and a shorter one in zero. These isolated changes cannot be added to the engine's token count. A different accepted prefix moves the next window.

There is also a risk in replacing DSpark. In session 131 the offset recovered a longer source **match** at 62 recorded DSpark positions. When allowed up to 15 draft tokens it matched more future tokens than DSpark kept in 51 cases and fewer in 11. The hypothetical windows can overlap. The original selector and verifier remain necessary.

## What if subsequent rounds move?

The [second replay](data/maya-schedule188.csv) starts each span after its first token. The C++ [replay](../tools/maya_rewrite185.cpp) uses Maya's selector, a fresh policy per span, the [initial cost estimates](maya-ramp180.md) and an ideal fallback of one, three or five correct tokens. The model's actual DSpark guesses and elapsed times after a changed decision are unknown. This simulation lets every variant follow its own boundaries without looking ahead. It excludes the added cost of the new CPU code.

| Session | Simulated rounds, original → offset → edits | Positions, original → edits | Cost at 1 | Cost at 3 | Cost at 5 |
|---|---:|---:|---:|---:|---:|
| 105 | 2,689 → 2,654 → 2,639 | 10,551 → 10,508 | −0.62% | −0.85% | 0.00% |
| 123 | 4,211 → 4,156 → 4,143 | 15,215 → 15,102 | −0.70% | −1.02% | +0.02% |
| 131 | 3,471 → 3,281 → 3,267 | 12,671 → 12,747 | −0.86% | −1.44% | −0.01% |

Round and position counts use the three-token fallback. In 131 the combined variant saved 204 simulated calls and evaluated 76 additional positions. The original simulation's 3,471 calls differ from the 3,547 estimated in the real run. All 17 changed positions reached in these three simulations matched the fixed replies. The [stop-after-two test](maya-rewrite186.md) still fails to predict when to stop.

## Coverage and checks

* These are three runs of the **same task**, with different engine settings and replies, each with a single client. The failed 131 repeat is excluded. No A1, Qwen 4 or concurrent result is inferred.
* Each session starts with one short 30-token reply. Both CSVs keep it in turn 0 for auditing. All tables above use the other 61 requests. Session 123 has a resumed response with two spans. Its injected boundary token belongs to the new context. The first token of each span comes from prefill and is excluded from the simulated decode.
* The [fixed table](data/maya-session188.csv) compares position counts by turn with the [request](data/maya-resume.csv) and [span](data/maya-decode.csv) ledgers. In the fixed table `changed` includes proposals that the original schedule never selected. In the second table `hit` and `miss` count only changes reached by the simulated verifier. `units20` is 20 times the sum of the relative cost estimates.
* The CPU harness passed the full replay with ASan and UBSan. No model or GPU was run. The test is insufficient to promote either option. Measure quality, TTFT, task time, joules and sustained decode on both tasks before changing the defaults.

```sh
python3 -B tools/maya_session188.py
python3 -B tools/maya_session188.py --maya "$maya"
python3 -B tools/maya_session188.py --maya "$maya" --tokenizer "$tokenizer" \
  --tools "$schema" --archive "105=$a" --archive "123=$b" --archive "131=$c" --sanitize
```

The first command validates the published aggregates. The second runs a synthetic prefix test and a negative control with the pinned Maya source. The third requires private local inputs. Each directory must contain `session.json` and `rounds.tsv`. The schema is a JSON list of the coding tools in the original order. Individual runs can be checked separately. Use `--csv positions` or `--csv schedule` to print only the aggregate table. No conversation, schema or route trace is distributed.
