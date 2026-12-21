# bench

Harness used for every number in `docs/`: engine-level A/B runs of Strata on gfx906, bit-exact parity checks with `--window-hashes`, server-level benchmarks and microbenchmarks.

All scripts run the published image `mixa3607/strata-gfx906:v0.2.31-rocm-10.1` (or an own engine binary inside it, so it uses the image's ROCm libraries). Paths are set with environment variables; nothing is tied to a particular machine:

| Variable | Meaning | Default |
|---|---|---|
| `MODELS` | host directory with the models, mounted at `/models` | `/models` |
| `WORK_DIR` | bench working directory (scripts, prompts, logs), mounted at `/work` | this directory (`bench/`) |
| `BUILD_DIR` | host directory with own engine builds (`strata.final`, `build-q4lite/`, `src/`...), mounted at `/b` | `$HOME/gfx906-build` |
| `PORT` | local port of the OpenAI-compatible server | `8000` (llama-server scripts: `8080`) |
| `QWEN4_DIR` | Qwen4-35B-A3B UD-IQ4_XS directory inside the container (`pack/`, `trunk40.gguf`, `mtp/`, `Qwen4-35B-A3B-PLE-Q4.gguf`) | `/models/Qwen4-35B-A3B-UD-IQ4_XS` |
| `QWEN4_SMALL_DIR` | 16 GB variants from `dl_small.sh` (IQ2_S, `.strata` files) | `/models/qwen4-small` |
| `FLASH_DIR`, `FLASH_PACK` | Qwen3.8-Flash-Next IQ3_S GGUF shards (+ MTP `rt/`) and native pack | `/models/Qwen3.8-Flash-Next-IQ3_S`, `/models/qwen3.8-flash-next-iq3s-pack` |
| `FLASH_Q20_DIR`, `FLASH_Q20_PACK` | Qwen3.8-Flash-Next Q2_0 GGUF shards and native pack | `/models/Qwen3.8-Flash-Next-Q2_0`, `/models/qwen3.8-flash-next-q20-pack` |

GPU runs should not overlap: `gdrun` and `bin/gpu-run` take the shared lock `/tmp/gfx906-gpu.lock`.

## Script index

Containers and locking:

| Script | What it does |
|---|---|
| `drun` | `docker run` with `/dev/kfd`, `/dev/dri`, `$MODELS` at `/models` and `$WORK_DIR` at `/work` |
| `gdrun` | `drun` under the shared GPU lock |
| `bin/gpu-run` | run any command under the GPU lock, also waiting until no other process holds `/dev/kfd` |
| `bin/fake-kfd-topology` | copy of the KFD topology that presents the card as `sramecc-` (Radeon VII code-object loading tests) |

Model and prompt preparation:

| Script | What it does |
|---|---|
| `dl_small.sh` | download the Qwen4-35B-A3B variants that fit in 16 GB (GSQ-RCO IQ2_S GGUF from `$IQ2S_REPO`, official Compact / Compact-v3 / MTP `.strata`) |
| `prep_iq2s.sh` | prepare the IQ2_S GGUF for the engine: MTP patch, trunk view, native pack, uniform expert profile, MTP runtime |
| `mkprompt.py` | 8K / 16K / 32K ChatML prompts tokenized with Strata's reference tokenizer (`prompt_*.tok`) |
| `mkchat.py` | the 7 chat prompts of `serve_chat.sh` (`chat7.txt`) |
| `mkcfg.py` | `serve.server` config for Flash-Next IQ3_S |
| `mkq20cfg.py` | `serve.server` config for Flash-Next Q2_0 with the single-RTX-3060 community launch arguments |
| `mkq4cfg.py` | `serve.server` config for Qwen4-35B-A3B (`iq4` = UD-IQ4_XS, `iq2s` = IQ2_S) with an own build |
| `mkbench.py` | `tools/bench.py` config that launches `serve.sh` |

Engine runs (bench mode, inside the image):

| Script | What it does |
|---|---|
| `ab_run.sh` | one standard-arm run (Qwen4, 62-token prompt, 256 tokens, MTP `--spec 4`): tok/s, acceptance, GPU wait, output hash, temperature / power / sclk |
| `matrix.sh` | interleaved A/B of several arms (`name|binary|ENV=..|args`), then a `--window-hashes` parity run per arm |
| `whcmp.py` | argmax agreement between two window-hash files |
| `run_q4.sh` | one standard-arm run with an own build, plus the expert arena line |
| `run_flash.sh` | one Flash-Next IQ3_S bench-mode run with an own build |
| `q4s_run.sh` | `strata-q4-lite` host bench of a `.strata` file (Compact / Compact-v3) |
| `bench_qwen4.sh` | the engine-level bench of the 2x RTX 3060 reference, for gfx906 |
| `serve_run.sh` | one engine in `--serve` mode, N identical `GEN` requests (per-stage profiling) |
| `serve_chat.sh` | one engine in `--serve` mode, the 7 chat prompts of `chat7.txt` |
| `ds_strata_series.sh` | strata-dsv41 (gfx906 port) series on DeepSeek-V4.1-Flash Mix-128G |

Servers and system knobs:

| Script | What it does |
|---|---|
| `serve.sh` | Strata's OpenAI-compatible server in a detached container (`flashsrv`) |
| `run3060.sh` + `c3060.py` | Flash-Next Q2_0 under the single-RTX-3060 community protocol (512 / 4096 / 32768 prompts, engine-log speeds) |
| `ds_llama.sh`, `ds_run.sh`, `ds_quick.sh` | llama-server (gfx906 image) for DeepSeek-V4.1-Flash with experts on the CPU, plus `tools/bench.py` runs |
| `hp_ab.sh` | hugepages A/B around any runner (`vm.nr_hugepages`, restored to 0) |
| `pwr_ab.sh` | `power_dpm_force_performance_level` A/B (restored to `auto`) |

Serving and energy (`serving-power/`, see its README): power-knob sweeps with tokens per joule, concurrent serving with Strata batch slots and `llama-server -np`, one-hold GPU-lock runner.

Tools (`tools/`):

| Script | What it does |
|---|---|
| `bench.py` | OpenAI-API benchmark: c1/cN decode, cold prefill, TTFT, gates; appends to `ledger.jsonl` |
| `build_q4lite.sh` | build the q4_lite `strata` engine for gfx906 exactly like the ML-gfx906 recipe |
| `rebuild.sh` | incremental build of targets in the toolchain container |
| `pmc.sh` | rocprofv3 PMC counters per kernel on `fused_gr_bench` |
| `ktab.py` | median kernel times from a rocprofv3 `--kernel-trace` CSV |
| `ggufsz.py` | bytes per tensor kind and type of a GGUF (roofline estimates) |
| `launchbench.hip`, `wgbench.hip`, `gemmbench.cpp` | graph launch cost and bandwidth, dispatch versus workgroup count, hipBLAS FP16 GEMM |

Optional external dependency: the quality A/B of `docs/report-phase1-gfx906.md` (GSM8K, HumanEval, refusals over the HTTP server) used a separate script, `quality_ab.py`, that is not part of this repository.

## Typical flow

1. **Prepare the model and prompts.** Put the model under `$MODELS` (layout of `QWEN4_DIR` above; for the 16 GB variants run `IQ2S_REPO=<user>/<repo> ./dl_small.sh` and then `./prep_iq2s.sh`). The standard prompt is `qwen4_prompt.tok` (token IDs of the 62-token prompt) and the forced continuation for parity is `follow.tok`, both in `$WORK_DIR`; `mkprompt.py` and `mkchat.py` show how to tokenize with Strata's reference tokenizer (they need the Strata source mounted at `/src`).
2. **Build the engine** with the patch series applied (`engines/strata/patches/`): `tools/build_q4lite.sh` in `local/strata-gfx906-build:rocm10.1`, then `tools/rebuild.sh` for incremental builds. Copy each binary to be compared into `$BUILD_DIR` (for example `strata.base` from the unpatched tree and `strata.final`).
3. **A/B, interleaved:**

        ./matrix.sh TAG 3 "base|strata.base||" "final|strata.final||" "router|strata.final|STRATA_HIP_ROUTER_FAST=1|"

   Each arm runs `ab_run.sh` once per repetition, in the order A, B, C, A, B, C...; the summary lines go to `logs/ab/summary.txt`. Report the median and the range.
4. **Parity with `--window-hashes`:** after the repetitions, `matrix.sh` runs every arm once more with `--spec-follow /work/follow.tok --window-hashes ... --adapt-every 0` and prints the md5 of each window-hash file plus the argmax agreement against `$WH_BASE` (default `logs/wh_m1_base.txt`, the `base` arm of a run tagged `m1`). The same md5 as the baseline means bit-for-bit identical output; for lossy changes `whcmp.py` gives the per-position argmax agreement.
5. **Profile** the arm that matters in `--serve` mode: `./drun ... -e STRATA_VERIFY_PROFILE=1 -e STRATA_DECODE_TIMING=1 ... /work/serve_run.sh NAME 3`.
