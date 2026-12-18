# docker/strata-gfx906 - reproducible Strata image for gfx906

Builds Strata for AMD gfx906 (Radeon VII, Radeon Pro VII, MI50/MI60) from:

- the upstream commit pinned in `engines/strata/UPSTREAM` (Niko1221/Strata),
- this repo's patch series `engines/strata/patches/*.patch`, applied in order with `git am`
  (patch 0001 is the community ML-gfx906 recipe patch),
- the DeepSeek-V4.1 engine `strata-dsv41` from `engines/strata-dsv41` (its own pinned
  commit + patch),

on top of `mixa3607/rocm-gfx906:10.1-complete`, with the same layout, packaging
(`tools/packaging/package_engine.py`, hipBLASLt tuning tables), entrypoint and
acceptance checks as the community image `mixa3607/strata-gfx906` - it is a drop-in
replacement:

| path in the image | content |
|---|---|
| `/opt/strata/components/engine/<ver>-linux-x86_64-hip-gfx906/` | `strata` (default geometry, Qwen3.8-Flash-Next), `strata-vision` (CPU picture reader) |
| `/opt/strata/components/shapes/q4_lite/engine/<ver>-...-gfx906-q4-lite/` | `strata` (q4_lite geometry, Qwen4-35B-A3B GGUF), `strata-q4-lite` (`.strata` tiers), `strata-vision` |
| `/opt/strata/terminal/` | the Terminal (venv in `terminal/python`) |
| `/opt/strata/dsv41/strata-dsv41`, `/usr/local/bin/strata-dsv41` | DeepSeek-V4.1 engine (gfx906 port, experimental) |
| `/opt/strata/SOURCE.txt` | upstream commits and the applied patches (`git log --oneline`) |

All device code is built for the feature-agnostic target `gfx906` (loads on both
`sramecc+` and `sramecc-` cards; check with `rocm/run_matrix.sh`).

## Build

```bash
docker/strata-gfx906/build.sh            # -> local/strata-gfx906:<UPSTREAM>-p<number of patches>
TAG=myrepo/strata-gfx906:test BUILD_DSV41=0 docker/strata-gfx906/build.sh
```

`build.sh` assembles a minimal build context (Dockerfile, `scripts/`, the patches),
fetches and patches the sources without any lock, then compiles under the shared CPU
lock `/tmp/gfx906-cpu.lock` with `nice 19`, at most `JOBS` (8) jobs pinned to `CPUS`
(16-29).  A BuildKit cache mount keeps ccache between builds.  A cold build takes
about 20 min of compile on 8 cores (both engines, `strata-q4-lite`, the CPU picture
reader and `strata-dsv41`).

| variable | default | meaning |
|---|---|---|
| `TAG` | `local/strata-gfx906:<UPSTREAM>-p<N>` | image tag |
| `JOBS`, `CPUS` | `8`, `16-29` | compile parallelism and CPU set |
| `BUILD_DSV41` | `1` | also build `strata-dsv41` |
| `ROCM_IMAGE` | `mixa3607/rocm-gfx906:10.1-complete` | base image |
| `STRATA_REPO` | `https://github.com/Niko1221/Strata.git` | upstream repository |

## Verify

```bash
docker/strata-gfx906/verify.sh local/strata-gfx906:53f58154d-p11
```

Runs `bench/ab_run.sh` (Qwen4-35B-A3B UD-IQ4_XS standard arm: 62-token prompt, 256
tokens, MTP `--spec 4`) with the image's own q4_lite engine, interleaved with the
community image (`BASE_IMAGE`, `none` to skip), `REPS` times each, then one
`--deterministic --spec-follow follow.tok --window-hashes` run per image and compares
the window hashes (with `REF_WH`, a file or an md5 prefix, if given).  Model paths as
in `bench/README.md` (`MODELS`, `WORK_DIR`, `QWEN4_DIR`, ...).  GPU runs take the GPU
lock and then the CPU lock.

Result for `local/strata-gfx906:53f58154d-p11` (Radeon Pro VII, 2026-12-18):

| image | decode tok/s (median of 3, range) | window hashes (`--deterministic`) | output hash |
|---|---:|---|---|
| `local/strata-gfx906:53f58154d-p11` | 92.0 (81.5 cold first run, 92.0, 92.5) | `ba3c82ef` = reference | `46c2b399` |
| `mixa3607/strata-gfx906:v0.2.31-rocm-10.1` | 77.9 (72.7-78.4) | `ba3c82ef` | `46c2b399` |
