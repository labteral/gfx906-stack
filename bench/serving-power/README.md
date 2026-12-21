# serving-power

Scripts behind `docs/report-serving-power.md`: energy per token (tok/J) of Strata on a gfx906 card versus power cap,
clock states and fan, and concurrent serving with Strata batch slots (`"parallel": N`, `--batch-mtp`) and
llama.cpp `llama-server -np N`.  Board power comes from `hwmon` sampled at 10 Hz and integrated over each request.

Everything runs from this directory: server configs go to `cfg/`, raw results (one JSON line per block) to `res/`,
power traces and engine logs to `logs/`.

| Script | What it does |
|---|---|
| `knob.sh` | apply one power setting to the GPU (`cap=W`, `lvl=...`, `s=SCLK_STATES`, `m=MCLK_STATES`, `fan=PWM`, `default`); `reset` restores the defaults (cap default, level `auto`, fan auto); `show` prints the state.  Needs passwordless `sudo` |
| `pmon.py` | sample board power, temperatures, fan, sclk/mclk, busy %, cap and level at 10 Hz into a file |
| `client.py` | OpenAI-API load and energy client: `decode` (C concurrent clients x N long chats), `prefill` (fresh synthetic-code prompts), `idle` |
| `mkcfg.py` | Strata `serve.server` config for `iq2` (GSQ-RCO IQ2_S), `iq4` (UD-IQ4_XS) or `q20` (Flash-Next Q2_0) with the RTX 3060 community launch settings |
| `srv.sh` | start / stop Strata's server in the container `ssp-srv` |
| `sweep.sh` | power sweep: one server, then for every `knob.sh` setting a decode block and a prefill block, reverting each setting |
| `serve_batch.sh` | concurrency: one server with `"parallel": N` (optionally `--batch-mtp`), bursts of C concurrent chats |
| `llama_np.sh` | the same bursts against `llama-server -np N` (HIP build with `engines/llama.cpp/patches`) |
| `lockrun.sh` | run one command, or every line of a command file, under a single hold of the shared GPU lock (and the CPU lock with `gpucpu`); resets the knobs at the end |
| `summarize.py` | markdown tables from `res/*.jsonl`: `power TAG...` (with Pareto front) or `serve TAG...` |

Environment (defaults in brackets): `MODELS` [/models], `BUILD_DIR` (own engine builds, mounted at `/b`)
[`$HOME/gfx906-build`], `ENGINE` [/b/strata.final], `PORT` [8000 for Strata, 8080 for `llama_np.sh`], `CARD` [card1],
`QWEN4_DIR`, `QWEN4_SMALL_DIR`, `PLE`, `FLASH_Q20_DIR`, `FLASH_Q20_PACK`, `FLASH_MTP` (model paths inside the container,
see `bench/README.md`), `LLAMA_BIN` (host directory with `llama-server`) [`$HOME/gfx906-ci/work/build-hip/bin`],
`GFX906_GPU_LOCK` / `GFX906_CPU_LOCK` [/tmp/gfx906-gpu.lock, /tmp/gfx906-cpu.lock].  The IQ2_S files come from
`bench/dl_small.sh` and `bench/prep_iq2s.sh`.

## Examples

Power sweep on IQ2_S with interleaved controls (as in the report), then the tables:

    NDEC=3 MAXT=1024 NPF=2 LINES=210 ./lockrun.sh gpu ./sweep.sh iq2 pw_iq2_A default cap=190 cap=150 cap=125 cap=100 default lvl=low lvl=high default
    NDEC=3 MAXT=1024 NPF=2 LINES=210 ./lockrun.sh gpu ./sweep.sh iq2 pw_iq2_B default s=5,m=2 s=4,m=2 s=3,m=2 default s=2,m=2 s=3,m=1 s=4,m=1 fan=255 default
    python3 summarize.py power pw_iq2_A pw_iq2_B

Concurrent serving (4 slots, 4 clients; 8 slots with an 8K context), UD-IQ4_XS needs the CPU lock too:

    ./lockrun.sh gpu ./serve_batch.sh iq2 b_iq2_p4 4 0 "1 4"
    CTX=8192 ./lockrun.sh gpu ./serve_batch.sh iq2 b_iq2_p8_c8k 8 0 "1 4 8"
    SETTING=s=5,m=2 ./lockrun.sh gpu ./serve_batch.sh iq2 b_iq2_p4_s5 4 0 "4"
    ./lockrun.sh gpucpu ./serve_batch.sh iq4 b_iq4_p4 4 0 "1 4"
    python3 summarize.py serve b_iq2_p4 b_iq2_p8_c8k b_iq2_p4_s5 b_iq4_p4

llama.cpp with 8 slots (GGUF path under `$MODELS`):

    LLAMA_BIN=/path/to/llama.cpp/build-hip/bin ./lockrun.sh gpu ./llama_np.sh l_iq2_np8 8 "1 2 4 8" <IQ2_S.gguf> ""

A longer queue of runs goes into a file, one command per line, run with `./lockrun.sh gpu -f runs.txt`.

All settings are applied at runtime and reverted by `knob.sh reset` after every setting and on exit; nothing is
made persistent.
