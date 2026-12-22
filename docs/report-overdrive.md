---
title: "Overdrive on a Radeon VII: clock and voltage points validated with a bitwise gate"
date: "2026-12-22"
lang: en
---

# Summary

One Radeon VII (gfx906, 16 GB HBM2, no memory ECC), Strata with patches 0001-0033, Qwen4-35B-A3B GSQ-RCO IQ2_S (all experts in VRAM). Every point was accepted only if the engine's deterministic window hashes were identical to the stock ones and a VRAM pattern test reported no wrong bit. Wrong hashes appear before any crash, so this gate catches silent corruption.

| Point (sclk / mclk / voltage of curve point 2) | Decode | Prompt 32K | Board power (decode) | Result |
|---|---:|---:|---:|---|
| Stock: 1801 MHz / 1000 MHz / 1110 mV | 140.3 tok/s | 1148 tok/s | 176-181 W | reference |
| Performance: 1900 / 1200 / 1130 mV | 148.9 tok/s (+6.1 %) | 1225 tok/s (+6.6 %) | 200 W | validated, in production |
| 1900 / 1200 / 1110 mV | 149.4 tok/s | 1232 tok/s | 192-195 W | validated (15-minute hot soak) |
| Efficiency: 1801 / 1200 / 1030 mV | 143.8 tok/s (+2.5 %) | - | 161 W (-10 %) | validated with the short prompt; hot edge 980 mV |
| 1950 / 1200 / 1150 mV | 151.4 tok/s | 1240 tok/s | 215 W, junction 98 C in prefill | passes, but only 20-40 mV above the hot edge: not used |
| 2000 / 1200 / 1160 mV | 154.0 tok/s (+10 %) | not tested hot | 215 W | passes the short prompt only: not used |

The practical gain is about 6 % in decode and prompt speed for about 14 % more board power. The card was already close to its limit; overdrive is the smallest lever in this repository and the only one that trades safety margin for speed.

# Method

- Overdrive interface: `amdgpu.ppfeaturemask` with the overdrive bit (0x4000) added, set in modprobe.d and activated by reloading the module (`bench/overdrive/od_enable.sh`), no reboot. Stock table: sclk 808-1801 MHz, mclk 1000 MHz, curve point 2 = 1801 MHz at 1110 mV; ranges 808-2200 MHz, 800-1200 MHz, 738-1218 mV.
- `bench/overdrive/od_sweep.sh` applies each point and runs the engine with `--deterministic --window-hashes` several times; the hash must equal the stock reference taken in the same sweep. Optional soak: alternating rounds of `vram_test` (13 GiB pseudo-random pattern written, read twice and compared on the device, seed and polarity changed every pass) and deterministic engine runs. A point with a wrong hash, an engine error, a wrong bit or a new amdgpu error in the kernel log stops the sweep. Stock values are written back on exit.
- Two loads: the 62-token prompt with 256 generated tokens (decode, about 180 W, junction 72-85 C) and a 32K-token prompt (prefill, 210-235 W, junction 89-98 C).
- `echo r` does not restore the voltage curve on this card: after a reset the curve still showed the last voltage written. The scripts therefore write the stock values explicitly.

# Voltage edges

Lowest passing and highest failing voltage of curve point 2 (mclk 1200 MHz in the hot rows):

| sclk | Decode load (short prompt) | Prefill load (32K prompt, hot) |
|---|---|---|
| 1801 MHz | 970 mV passes, 950 mV fails | 990 mV passes, 970 mV fails |
| 1900 MHz | - | 1050 mV passes, 1030 mV fails |
| 1950 MHz | 1070 mV passes, 1050 mV fails | 1130 mV passes, 1110 mV fails |
| 2000 MHz | 1160 mV passes, 1110 mV fails | not tested |

- The hot prefill load fails 20-60 mV earlier than the decode load. A point validated only with a short decode run is not validated: 1950 MHz at 1110 mV passed six deterministic decode runs and then produced a wrong hash in the second 32K run.
- Failures are silent: the engine finishes with exit code 0 and plausible text; only the hash differs.
- The stock point has about 130 mV of margin over its hot edge. The production point (1900 MHz at 1130 mV) has about 90 mV over its hot edge (1040 mV).
- The required voltage rises steeply above 1900 MHz (about 1.6 mV per MHz), so the last 50-100 MHz cost a lot of power and heat for 1-3 % of speed.

# Clocks

- Shader clock at the stock voltage: 1850 / 1900 / 1950 MHz give 142.2 / 144.3 / 147.1 tok/s (stock 139.7); 2000 MHz fails.
- Memory clock at the stock shader clock: 1050 / 1100 / 1150 / 1200 MHz give 140.7 / 141.1 / 143.3 / 143.6 tok/s. 1200 MHz is the top of the range the driver allows; it passed every pattern test in the sweeps and soaks, but its own edge could not be measured.
- Undervolting at the stock clocks: 1070 / 1030 / 990 mV keep the speed at 164-170 / 152-162 / 141-145 W against 177-182 W.

# HBM2 timings

`bench/overdrive/hbm_sweep.sh` changes HBM2 timings at run time with `amdmemtweak` (the community build for Vega 20, through debugfs) and gates each point with `vram_test` (sequential and random-order read-back) and the deterministic hashes of a short and a 32K prompt. The card has Hynix HBM2 with the same stock timings as an MI50 (CL 24, RCDRD 16, RC 45, RP 16, RFC 350, RFCPB 120, REF 3900). Measured at the production clocks (1900 / 1200 MHz):

| Timings | Decode | Prompt 32K | Result |
|---|---:|---:|---|
| Stock | 148.6 tok/s | 1222 tok/s | reference |
| REF 4500 | 146.9 tok/s | 1223 tok/s | passes, no gain |
| RFC 340, RFCPB 100 | 146.6 tok/s | 1223 tok/s | passes, no gain |
| RP 15 | 147.3 tok/s | 1222 tok/s | passes, no gain |
| RCDRD 15 | 147.7 tok/s | - | passes, no gain |
| RCDRD 14 | 147.9 tok/s | 1225 tok/s | passes, no gain |

Tighter timings do nothing for this workload: decode of a quantized MoE model is bound by kernel instructions and latency, not by memory timing, and prompt processing is compute-bound. (The community's MI50 study measured +11 % decode on a dense Q8_0 model, which is bandwidth-bound.) The timings stay at stock: there is no reason to take the risk on a card without memory ECC. `RDRDSCL` was never touched (a lower value is reported to hang the GPU).

# Production setting

`serve/od.sh` applies the point when the service starts and writes the stock values back when it stops (`ExecStartPre` and `ExecStopPost` in the unit), so benchmarks that stop the service run at stock. With the performance point the served 512-token chat answers of Qwen4 UD-IQ4_XS decode at 114-152 tok/s (median 139 over six prompts; the first two prompts went from 141.7 and 120.7 to 149.3 and 128.5 tok/s). The IQ2_S model served the same way (all 10 240 experts in VRAM) decodes at 125-171 tok/s, median 161.

Risks, stated plainly: the Radeon VII has no memory ECC, model weights stay in VRAM for the life of the process, and a memory clock above stock cannot be given a measured margin. The mitigations are the bitwise gate above and a one-line switch (`POINT=` empty in `od.env`). A scheduled parity check at the production point is recommended (`ci/nightly.sh` has the parity stage); it is not scheduled in this installation.

# Not verified

- Long-term stability (days) at the production point; behaviour at higher ambient temperature.
- Other cards: every card has its own edges. Do not copy the numbers; run the sweep.
- The memory-clock edge (the driver's range ends at 1200 MHz).
