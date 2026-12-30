# Predicting the next layer's expert transfers

**Experiment 184 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** This pilot measures whether the next router can identify a useful transfer early. It issues no speculative copies. Its accuracy, cost and energy impact on Radeon VII are unmeasured.

[Earlier predictions](report-maya-gfx906.md#predicting-the-next-layer-without-sending-speculative-copies) used the sequence of expert IDs. This pilot uses a different signal, the next layer's actual gate weights with the current layer's normalized feed-forward input. The [upstream lookahead](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_model.cu#L18531-L18553) anticipates file reads. When all the remaining experts are in RAM there is nothing for that path to read. A historical route archive lacks the hidden vectors needed to test the gate offline.

## What to count

The [historical route predictor](maya-look220.md) uses previous rows and completed transfers without hidden states. It provides a separate comparison for precision and coverage.

The [optional overlay](../tools/maya-next184.patch) samples a request when its mailbox sequence modulo seven equals one, on eligible single-session target passes. The source must have another trunk layer on the same GPU. The pilot runs only when normal file lookahead has no prediction for that layer. It reuses the existing scratch space, matrix-vector kernel, [six-way selection](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_kernels.cu#L5004-L5049) and mailbox. A signed count of −6 marks this observer's entries. The original file reader skips nonpositive counts.

For each sampled request the [service thread](../tools/maya_next184.hpp) chooses at most one nonresident candidate **before** seeing the next route. More predicted rows win, then the best rank in any row, then the lowest expert index. The observer never modifies the actual gate, placement, pull set or CPU assignment. It records counts only, after the next planner has selected its transfers. A model-level output comparison remains essential because additional work can affect scheduling.

| Report field | Interpretation |
|---|---|
| `visits` | Sampled target layer visits, including visits without a candidate |
| `pulls` | Distinct experts scheduled to cross PCIe |
| `top6_overlap` | Scheduled pulls present anywhere in the predicted sets for these rows |
| `candidates` | One hypothetical early transfer per visit with an eligible choice |
| `routed` | Candidate appeared in the next layer's real top six on at least one row |
| `on_plan` | Candidate was an actual scheduled PCIe pull |
| `unused` | Candidate was outside that plan, even if the CPU needed it |
| `precision` | On-plan candidates divided by all candidates |
| `coverage` | On-plan candidates divided by scheduled pulls in the sampled visits |

A correct router prediction can still waste PCIe bandwidth when the current plan assigns that expert to the CPU. Review repeated predictions and single-row ranks separately. A width is the number of positions in one forward pass. It does not measure concurrent users.

## Reproduce the offline tests

```sh
python3 -B tools/maya_next184.py
python3 -B tools/maya_next184.py --sanitize
python3 -B tools/maya_prepare.py --maya "$maya" --llama "$llama" --check
```

The [test](../tools/maya_next184.cpp) checks 9,984 synthetic forecasts against an independent sort and rejects 12 invalid request pairs. The [reader](../tools/maya_next184.py) also rejects mixed runs, missing totals, dropped samples and impossible counts. The CPU test passed ASan and UBSan. The [Linux link comparison](data/maya-next184-linux.csv) uses [the offline build](maya-linux.md) with `--next184`. The diagnostic executable is 57,166,368 bytes and retains all 33 original device images and 4,172 kernel descriptors. The check reused 95 control objects after verifying the linked control against its published digest. This establishes build compatibility only.

## After migration

Prepare `next184` with the [pilot guide](maya-pilot.md). Keep the rank table, profile, prompt, context, clocks and sampler fixed. Use the same clean build with `DS4_TEST_NEXT184_AUDIT=1`. Change only `DS4_TEST_NEXT184` from 0 to 1 and back to 0 in separate processes. Require normal shutdown. Diagnostic rows are aggregated by target layer, width and candidate type. No route, token or response content is written by the observer.

```sh
python3 -B tools/maya_next184.py --log "$before" --control
python3 -B tools/maya_next184.py --log "$trial" --group candidate
python3 -B tools/maya_next184.py --log "$trial" --group width
python3 -B tools/maya_next184.py --log "$trial" --group layer
python3 -B tools/maya_next184.py --log "$after" --control
```

Compare A1 and B1 independently. Require all answers, tool checks, exact file bytes and tests. The two added kernel launches per sample and bookkeeping can slow a request. Measure that penalty alongside TTFT, wall time and joules per task. High precision alone cannot demonstrate that the link has spare time or that prefetching improves throughput. Leave transfers unchanged until there is evidence of both. Disable the switch and restart to remove the work, or restore the original build to remove the observer entirely.
