# Maya DS4 on gfx906

[Project Maya](https://github.com/mw00/project-maya) at
`51748ca0ee993e970e7dd15f06bbac624531e102` plus `tools/maya-plan105.patch`.
The patch adds an opt-in fixed planner for the two Maya-XS expert formats in
[experiment 105](https://github.com/labteral/gfx906-stack/blob/master/docs/report-maya-gfx906.md#fixed-planner-test).
The measurements used a separate experimental tree. Treat this public build
as a new candidate and validate it on the card before use.

This packages the Linux x86-64 HIP **engine only**. Supply a compatible gfx906
ROCm user space (including HIP, hipBLAS and rocBLAS with gfx906 kernels), an
AVX2/FMA/F16C/BMI2 CPU and your own Maya DS4 pack. Check the linked libraries
in `SOURCE.txt`. A ROCm 10.1 build may embed `/opt/rocm/core-10.1/lib` as its sole runtime search path. Weights, Engram tables, DSpark, the tokenizer, the Python
server and ROCm are separate. Check the terms of the model you use.

## Build a candidate

Use a clean Linux ROCm development environment with Git, Bash, CMake 3.24+,
Ninja, a C++20 compiler, GNU tar, gzip, GNU coreutils and binutils. Set
`ROCM_PATH` if ROCm is outside `/opt/rocm`. Use a scratch path without spaces.
From the root of gfx906-stack, set `maya` and `llama` to local Git repositories
containing these exact commits. The second supplies ggml for the CPU and MMQ.

```sh
git -C "$maya" cat-file -e 51748ca0ee993e970e7dd15f06bbac624531e102^{commit}
git -C "$llama" cat-file -e 3cf03257f219afbe7334045ff7c6a06ac68c627d^{commit}
CMAKE_BUILD_PARALLEL_LEVEL=4 tools/package-maya.sh "$maya" "$llama" 1 dist/maya-1
```

The last two arguments are the build number and a fresh output directory.
The packager exports both Git objects into an empty directory, checks the
ggml pin and patch SHA-256, applies that single patch and builds `maya-ds4`.
It accepts no prebuilt executable. It checks the ELF, HIP and planner markers
and scans the payload for common private paths and addresses. Review the
contents separately for site-specific data. The scan cannot certify privacy.

The archive contains both source IDs, the ordered patch and digest, the build
script, licences and per-file checksums. To rebuild independently, export
each commit with `git archive` into sibling directories `maya` and `llama.cpp`,
apply `patches/maya-plan105.patch` with `git apply --no-index` inside `maya`
and run the `Command` in `SOURCE.txt` from their parent with `build.sh` there.
Keep the toolchain and ROCm image digest with your test records. Source
reproduction alone does not guarantee byte-identical output.

## Verify and run

In the fresh output directory, compare the archive digest with a trusted
copy before extracting it. Set `pack` to the absolute path of a prepared
Maya-XS pack with DSpark. Then check the payload and build ID.

```sh
sha256sum -c SHA256SUMS
tar -xzf maya-ds4-*-linux-x86_64.tar.gz
cd maya-ds4-*-linux-x86_64
sha256sum -c SHA256SUMS
cat SOURCE.txt
./run-maya-ds4 --version
./run-maya-ds4 --pack "$pack" --pack-info
```

The launcher preserves the working directory, arguments and environment.
It enables no tuning by default. For the 105 engine settings, use a fresh
process and a new writable file for the round log. Leave `DS4_STREAM_FORCE`
unset. The example uses the stdin/stdout engine protocol. For a generation
check, replace `--serve` with `--ids "@$ids" --n 128` using a known prompt
of token IDs for this pack.

```sh
unset DS4_STREAM_FORCE
HSA_USERPTR_FOR_PAGED_MEM=0 HSA_USE_SVM=0 DS4_SERVE_STATS=1 MAYA_REUSE_CHECK=1 \
DS4_STREAM_WIN=1 DS4_LAND=1 DS4_STREAM_ZC=1 DS4_IQ1S_ROWS=1 MAYA_DS4_EXPERT_MMQ=1 \
DS4_DRAFT_VRAM=32 MAYA_DS4_RESTORE_TAIL_AUTO=0 MAYA_DS4_FLOW_COPY_DMA=0 DS4_FLOW_COPY_DMA=0 \
MAYA_DS4_PIN_BY_NEED=1 DS4_LANE_CHECK=1 DS4_LANE_CAL=none DS4_FAST_GB=0 \
MAYA_DS4_DRAFT_COST=0 DS4_DRAFT_COST=0 DS4_STREAM_THREADS=1 DS4_ATTN_F16_OUT=0 \
MAYA_DS4_LANE_XQ=0 MAYA_DS4_ARENA_THP=0 MAYA_DS4_SFX_EXT=0 DS4_ROUND_LOG="$PWD/rounds.tsv" \
DS4_TEST_PLAN105=1 DS4_STREAM_TOKEN_AB=0 \
./run-maya-ds4 --pack "$pack" --max-context 131072 --tp 1 --threads on \
  --cpu-threads 15 --profile-readonly --dspark on --serve 2>engine.log
```

For the live agent protocol, set `MAYA_GLM_ANSWER_RESERVE=1` on the separate
Maya Python server. Setting it on the engine alone cannot reserve answer
space. This option changes reasoning behaviour.

## Acceptance and rollback

105 targets one conversation, one Radeon VII, 15 CPU workers and XS experts
resident across VRAM and host RAM. The experiment used 157 GB of system RAM
and NVMe for Engram. Its fixed costs do not generalize to other placements,
cards or quantizations. Check for **two** `fixed planner 105` markers, 40
streaming layers, both lane checks and no retiming or lane trials during
decode. Require actual generation, parity checks and correct task outputs
on the target card. Neither a successful build nor these markers establish
throughput or quality.

Keep the previous binary, launch command and environment intact. Stop the
test process, remove `DS4_TEST_PLAN105` and `DS4_STREAM_TOKEN_AB` from the
launch command and unset both in the environment. Restart to restore adaptive
planning. For a full rollback, restore the previous executable and all its
settings, including the server environment, then repeat a known generation.
The packager never replaces a service or changes the driver.
