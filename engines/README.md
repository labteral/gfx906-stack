# gfx906 engines

Inference engines tuned for the gfx906 family (Radeon VII, Radeon Pro VII, Instinct MI50 / MI60). Each one is a pinned upstream commit plus a patch series, so the source of every difference is visible and a new upstream version means a rebase, not a fork that drifts away.

| Engine | Models | Source | Prebuilt |
|---|---|---|---|
| `strata/` | Qwen4-35B-A3B (`q4_lite` build) and Qwen3.8-Flash-Next (default build) | Strata v0.2.31 + 67 patches | 0001-0045 |
| `strata-dsv41/` | DeepSeek-V4.1-Flash | the engine Strata removed + 9 patches | 0001-0007 |
| [`maya/`](maya/README.md) | DeepSeek V4.1 Flash 1214, Maya-XS | Maya 1.2.35 at 51748ca + fixed planner 105 | [Experimental 1.2.35 gfx906.1](https://github.com/labteral/gfx906-stack/releases/tag/maya-v1.2.35-gfx906.1), A1 failed |
| `llama.cpp/` | any GGUF | llama.cpp + 4 patches | no, build it with `llama.cpp/README.md` |

## Prebuilt engines

[Releases](https://github.com/labteral/gfx906-stack/releases) hold the binaries built from scratch by `docker/strata-gfx906/build.sh` and packed by `tools/package-engines.sh`. They need a ROCm user space with gfx906 libraries: run them inside `mixa3607/rocm-gfx906:10.1-complete` or `mixa3607/strata-gfx906:v0.2.31-rocm-10.1`. To use one with the serving recipe, copy `components/shapes/q4_lite/engine/*/strata` to `$SERVE_DIR/strata` (`serve/README.md`).

Versions read `UPSTREAM-gfx906.N`: the upstream release and our build number on top of it.

## What a Strata release must pass

1. Built from scratch from the pinned commit, no private paths in the files.
2. Start-up log: "11 exact speed switches", int8 prompt kernels (Qwen4).
3. Window hashes of the Qwen4 decode equal to the reference series on the card.
4. Every engine starts and generates on a gfx906 card.
