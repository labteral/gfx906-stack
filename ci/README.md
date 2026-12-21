# ci - nightly correctness and performance CI on real gfx906 hardware

`nightly.sh` runs, on the machine that has the card(s), and writes a dated results
directory `$CI_ROOT/<YYYYmmdd-HHMM>/` with raw logs, `nightly.log` and `SUMMARY.md`
(plus a `latest` symlink):

| phase | what | lock |
|---|---|---|
| 0 | `gpu_health.sh`: RAS/ECC counters, retired pages, temperatures, clocks, PCIe link, amdgpu kernel-log errors | none (read-only) |
| 1 | ROCm smoke: `rocminfo` + `rocm_smoke` (hipBLAS/rocBLAS SGEMM, HGEMM, GemmEx correctness vs fp64 CPU and throughput, HBM STREAM, PCIe) | yes |
| 2 | `build_llama.sh`: llama.cpp `$LLAMA_REF` (default `origin/master`) for HIP (gfx906) and Vulkan (RADV, `docker/vulkan-build.Dockerfile`) | CPU lock, per backend |
| 3 | `test-backend-ops test` on ROCm0 and Vulkan0 vs CPU, in chunks of `TBO_CHUNK` ops | yes, per chunk |
| 4 | `llama-bench`: Llama-3.1-8B Q4_K_M (FA off/on); Qwen4-35B-A3B UD-Q4_K_XL with `--n-cpu-moe` 16/20/28/99 (first that fits) | yes, per run |
| 5 | Strata: `STRATA_REPS` x `bench/ab_run.sh` (Qwen4-35B-A3B UD-IQ4_XS, 62-token prompt, 256 tokens, MTP `--spec 4`) + one `--deterministic --spec-follow --window-hashes` run compared byte for byte with a stored reference | GPU + CPU lock, per run |
| 6 | health again + amdgpu kernel-log lines that appeared during the run; `summarize_ci.py` -> `SUMMARY.md` | none |

Locks (shared with other users of the machine): every step that uses the GPU goes
through `bench/bin/gpu-run` (`flock /tmp/gfx906-gpu.lock`) and releases it afterwards,
so others can measure in between; compiles take only the CPU lock
`/tmp/gfx906-cpu.lock`; the Strata runs (whose expert pool runs on the CPU) take the
GPU lock and then the CPU lock.  On a machine that also serves a model from the same card,
set `SERVICE`: the GPU phases then run in one batch with the service stopped (see the
table below), instead of competing with it for the VRAM.  Containers are niced (`nice 19`) and pinned to `CPUS`
(default `16-29`), builds use at most 8 jobs.  A full run takes about 70-90 min when the card is shared.

## Configuration (environment)

| variable | default | meaning |
|---|---|---|
| `CI_ROOT` | `$HOME/gfx906-ci` | results, llama.cpp checkout/builds (`$CI_ROOT/work`), Strata parity references (`$CI_ROOT/strata-ref`) |
| `MODELS` | `/models` | host model directory, mounted at `/models` |
| `LLAMA8B`, `QWEN35` | `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`, `Qwen4-35B-A3B-UD-Q4_K_XL/...-00001-of-00002.gguf` | GGUF paths relative to `MODELS` |
| `QWEN4_DIR` (`PACK`, `MODEL`, `PLE`, `MTPDIR`) | `/models/Qwen4-35B-A3B-UD-IQ4_XS` | Strata model files, as in `bench/ab_run.sh` |
| `STRATA_IMG` | `local/strata-gfx906:<UPSTREAM>-p<N>` if built (`docker/strata-gfx906/build.sh`), else the community image | image whose engine is benchmarked |
| `STRATA_REF` | `$CI_ROOT/strata-ref/qwen4-iq4xs-<tag>.wh` | reference window hashes; created on the first run; delete it to re-baseline |
| `STRATA_WORK_DIR` | `bench/` | directory mounted at `/work` for the Strata runs (`ab_run.sh`, `qwen4_prompt.tok`, `follow.tok`) |
| `LLAMA_PATCHES` | empty | directory of `*.patch` (e.g. `engines/llama.cpp/patches`) applied with `git am` by `build_llama.sh`; the patched build goes to `$WORK/build-{hip,vulkan}-p` |
| `SERVICE` | empty | systemd unit of a server that holds the VRAM (e.g. `serve/strata.service` installed as `qwen4-gfx906.service`).  When set, the llama.cpp build runs first while the service keeps serving, then all GPU phases run in one batch under `serve/gpu-exclusive.sh` (GPU lock taken once, service stopped, restarted at the end; the user needs `sudo -n systemctl stop/start` for it) |
| `SKIP` | empty | space-separated phases to skip: `smoke build tbo bench strata` |
| `CPUS`, `THREADS` | `16-29`, `14` | CPU set of the containers, llama.cpp CPU threads |

The parity run needs `bench/follow.tok` (the forced continuation used by
`bench/matrix.sh`); prompts are produced by `bench/mkprompt.py`.

## Installing the systemd timer (prepared, not enabled)

```bash
# 1. put the repo where the service expects it (or edit ExecStart)
sudo git clone https://github.com/labteral/gfx906-stack /opt/gfx906-stack
# 2. adjust User/Group (a user in the docker, video and render groups that may run
#    `sudo -n journalctl`), CI_ROOT and MODELS in the unit
sudoedit /opt/gfx906-stack/ci/systemd/gfx906-ci-nightly.service
# 3. install the units
sudo install -m 0644 /opt/gfx906-stack/ci/systemd/gfx906-ci-nightly.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload
# 4. try one run by hand first
sudo systemctl start gfx906-ci-nightly.service && journalctl -fu gfx906-ci-nightly.service
# 5. only then enable the schedule (daily 04:30, randomized 15 min)
sudo systemctl enable --now gfx906-ci-nightly.timer
systemctl list-timers gfx906-ci-nightly.timer
```

To stop it: `sudo systemctl disable --now gfx906-ci-nightly.timer`.

## Files

| file | what |
|---|---|
| `nightly.sh` | the pipeline above |
| `build_llama.sh` | clone/update and build llama.cpp (HIP + Vulkan) in containers |
| `run_in.sh` | run a command in the HIP, Vulkan or ROCm image (pinned, niced; no lock) |
| `rocm_smoke.cpp` | ROCm smoke test (exit code = number of failed checks) |
| `gpu_health.sh` | read-only health snapshot (exit 0 healthy, 1 warnings, 2 errors) |
| `summarize_ci.py` | `SUMMARY.md` of a results directory |
| `docker/vulkan-build.Dockerfile` | Ubuntu 26.04 + Mesa RADV + glslc build/run image |
| `systemd/` | service + timer |
