# Overdrive sweep with a bitwise gate

Tools to find and validate clock and voltage points on a gfx906 card. Results for one Radeon VII are in `docs/report-overdrive.md`. Every card has its own edges: run the sweep, do not copy numbers.

| File | Purpose |
|---|---|
| `od_enable.sh` | Adds the overdrive bit to `amdgpu.ppfeaturemask` in modprobe.d and reloads the module (no reboot; nothing may be using the card) |
| `od_sweep.sh` | Applies each point of a file, runs the Strata engine with `--deterministic --window-hashes` and compares the hash with the stock one; optional soak with `vram_test`; stops at the first bad point and writes the stock values back |
| `hbm_sweep.sh` | HBM2 timing sweep with `amdmemtweak`, gated the same way (on the Radeon VII measured, tighter timings pass and give no gain for MoE inference) |
| `vram_test.hip` | VRAM pattern test for cards without memory ECC: sequential and random-order read-back (`hipcc -O2 --offload-arch=gfx906 vram_test.hip -o vram_test`) |

## Use

```sh
serve/gpu-exclusive.sh bench/overdrive/od_enable.sh
cat > points.txt <<EOF
stock - - -
oc1850 1850 - 1110
oc1900 1900 - 1110
EOF
STOCK="1801 1000 1110" DET=3 SOAK_MIN=5 VRAM_TEST=$PWD/bench/overdrive/vram_test \
  serve/gpu-exclusive.sh bench/overdrive/od_sweep.sh points.txt
```

A points file has one point per line: `NAME SCLK_MHZ MCLK_MHZ VDDC_MV` (`-` keeps the stock value). The first line must be the stock point: its hash is the reference.

## Rules that the measurements taught

- Validate with a hot prefill load (a 32K-token prompt) as well as with decode: the prefill load fails 20-60 mV earlier.
- A failing point is silent: exit code 0, plausible text, different hash.
- `echo r` does not restore the voltage curve; write the stock values back explicitly (the scripts do).
- Keep a margin over the measured hot edge (the stock point has about 130 mV) and soak the final point.
- Apply the point only while serving (`serve/od.sh`), so every benchmark runs at stock.
