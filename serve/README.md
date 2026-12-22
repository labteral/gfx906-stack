# Serving Qwen4-35B-A3B on one gfx906 card with systemd

A production recipe: the optimized Strata engine (this repository's patch series) serving an OpenAI-compatible API, run by systemd through Docker.

| File | Purpose |
|---|---|
| `run-strata.sh` | Starts the Strata OpenAI server in the community image with the optimized engine binary mounted in |
| `strata.service` | systemd unit (edit `User=`, `EnvironmentFile=` and the paths) |
| `mkcfg.py` | Writes the server configuration JSON (model files, single GPU, 256K context, INT8 KV, MTP, picture reader on the CPU) |
| `gpu-exclusive.sh` | Runs a command with the GPU to itself: takes the shared GPU lock, stops the service while the command runs and starts it again after the last queued caller; kills a command that holds the card longer than `GPU_HOLD_MAX` |
| `od.sh` | Applies a validated overdrive point when the service starts and writes the stock values back when it stops (reads `od.env`: `CARD`, `STOCK`, `POINT`) |

## Steps

1. Build the engine: `docker/strata-gfx906/build.sh`, or take the `strata` binary of the q4_lite geometry from your own build, and copy it to `$SERVE_DIR/strata` (a pinned copy, so later builds do not change the running service).
2. Prepare the model folder as in Strata's `docs/QWEN4_35B.md` (trunk40.gguf, pack/, mtp/, mmproj, PLE table) and run `MODEL_DIR=... SERVE_DIR=... ./mkcfg.py` to write `$SERVE_DIR/strata-qwen4.json`.
3. Write `/etc/gfx906-serve.env` (mode 600) with `STRATA_API_KEY=...`, `MODELS=...` and `SERVE_DIR=...`, and copy `run-strata.sh` into `$SERVE_DIR`.
4. Install the unit: `sudo cp strata.service /etc/systemd/system/qwen4-gfx906.service && sudo systemctl daemon-reload && sudo systemctl enable --now qwen4-gfx906`.
5. Check: `curl -H "Authorization: Bearer $STRATA_API_KEY" http://127.0.0.1:8080/v1/models`.

The service holds most of the 16 GB of VRAM. Benchmarks or other GPU jobs on the same card must go through `gpu-exclusive.sh`. With several serving units of which one runs at a time (for example two quantizations of the same model), list them in `SERVICES`; the one that was running is the one restarted.

## Settings used

- `--gpu 0`, `--max-context 262144`, `--kv int8 --kv-resident 20480`, `--expert-cache auto` with the calibrated expert profile, MTP with `--spec 4 --spec-min-p 0.5`, `--prefill auto:16384`, `--ple-io ram`, pictures read on the CPU.
- Measured on a Radeon VII (patches 0001-0033), UD-IQ4_XS: about 115 tok/s decode in bench mode, prompt about 1250 tok/s at 4K-32K. Through this service, 512-token chat answers decode at 120-142 tok/s with a 95-96 % expert-cache hit rate (the same model served on two RTX 3060 had a production median of 124 tok/s).
- Optional overdrive point (`od.sh`, `docs/report-overdrive.md`): on the Radeon VII measured here, 1900 MHz / 1200 MHz / 1130 mV gives about +6 % decode and prompt speed for about +14 % board power; validate your own card with `bench/overdrive/od_sweep.sh` first. Without an `od.env` the script leaves the card at stock.
- Optional energy setting (not persistent, see `docs/report-serving-power.md`): sclk level 5 (1683 MHz), mclk 1000 MHz, 190 W cap keeps about 95 % of the decode speed for about +18-21 % tokens per joule.
