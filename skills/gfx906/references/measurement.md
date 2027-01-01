# Measurement on gfx906

## A/B discipline

- Interleave arms (A B A B A B), at least 3 repetitions, report median and range. Record sclk, mclk, power and temperature during each run (`bench/ab_run.sh` does this).
- Keep one binary and flip switches when possible: two builds of the same source can differ (different defaults tables, different link order).
- Verify the build you measure: compare a from-scratch build with your incremental one (start-up switch count, prompt-kernel line, window hashes). A CMake configure-order bug once made the two differ by 2x in prompt speed.
- Strata `--stats` costs ~2 % decode; do not compare runs with and without it.
- Speculative decoding changes the speed with the text: compare at equal acceptance, or force the same continuation with `--spec-follow`.
- Without `--deterministic`, Strata's decode text can change between runs (stream and queue timing). Use `--deterministic --window-hashes` for parity checks, not for speed.
- On a shared machine, CPU-heavy jobs (compilers) distort any run that uses the CPU expert pool. Use a lock (`flock /tmp/gfx906-gpu.lock`, then `/tmp/gfx906-cpu.lock`), and pin builds to separate cores with low priority. If a service holds the card, use `serve/gpu-exclusive.sh`.

## Output parity

For a serial fixed-work change, bracket the candidate with two fresh controls. Use the repository's [serial comparison](../../../docs/serial327.md) for DeepSeek A1, B1 and Qwen4 independently. Compare both controls first. A difference in tokens, draft counts or termination, including short tool calls, blocks paired credit. Measure [engine generation](../../../docs/serial327.md#measuring-generation-in-fresh-trials) with `--engine` and check `rate_scope`. Keep the separate client figures for delivery. A late first payload can make that interval misleadingly short. Use free generation for confirmation. Keep concurrent throughput and forced replays separate. Check first-payload delay, elapsed time and whole-task GPU energy, including failed attempts in the cost per success.

1. Bitwise: identical window hashes (`bench/whcmp.py`) and identical text.
2. Not bitwise (different summation order, int8 paths): teacher-forced top-1 agreement over 64 tokens after the prompt, compared with benign changes on the same prompts (`--kv int8` gives 75-93 % on near-tied prompts); KL of the first answer token on `bench/longqa.py` (8K and 17K documents, 20 questions) against the run-to-run noise of the reference; a short quality set (GSM8K, HumanEval, refusals).
3. Keep any lossy change behind a switch.

## Profiling

- `rocprofv3 --kernel-trace` deadlocks with Strata in rocprofiler-sdk 1.4.1 (fixed upstream by #9984). Working recipe: `DEBUG_HIP_FORCE_GRAPH_QUEUES=1 rocprofv3 --kernel-trace --stats -d OUT -o run --output-format csv -- strata ... --serve`, send the requests, wait until the GPU is idle, then `kill -INT` the engine; the CSVs are written from the signal handler. The variable serializes the graph on one queue (decode -7.5 %): per-kernel durations are valid, overlap is not. `profiling/` in the repository has the scripts and a minimal reproducer.
- llama.cpp works with rocprofv3 directly.
- Hardware counters (`rocprofv3 --pmc`) work on microbenchmarks; `bench/tools/` has GEMM, launch-latency, workgroup and memory-layout microbenchmarks.

## Energy

- Sample `hwmon/power1_input` (or `power1_average`) at 4 Hz or faster and integrate; a slow sampler underestimates bursts badly (a 0.25 s reader reported ~55 W for a decode that really drew ~188 W).
- Only board power is visible inside a VM (no RAPL), so CPU-offloaded runs understate their energy.
- `bench/serving-power/` has the sweep and the knob script; always restore `power_dpm_force_performance_level=auto` and the default `power1_cap` afterwards.

## Overdrive

- Enable the interface with `bench/overdrive/od_enable.sh` (overdrive bit in `amdgpu.ppfeaturemask`, module reload, no reboot).
- Validate every point with `bench/overdrive/od_sweep.sh`: deterministic window hashes must equal the stock ones, plus `vram_test` on cards without ECC. Use a 32K-token prompt as well as a short one: the hot prefill load fails 20-60 mV before the decode load, and failures are silent (exit code 0, different hash).
- `echo r` does not restore the voltage curve on Vega 20; write the stock values back explicitly.
- Apply a point only through `serve/od.sh` (on service start, reset on stop) so benchmarks stay at stock. If a reference hash suddenly differs, check the overdrive table before suspecting the code.
- Do not use `pkill -f PATTERN` over ssh with the pattern in the same command line: it kills the ssh session's own shell.

## Read the final build's text

Teacher-forced logits do not use the tokens the engine returns: a build that answered "!!!!" to everything had a normal KL. Always read server answers from the from-scratch build that will be published, and stop a batch when an answer is one repeated character.
