# Levers, ordered by measured payoff

## Worked

| Lever | Effect | Notes |
|---|---|---|
| Prompt kernels: int8 weights prepared once or faster, experts decoded once per launch, attention union by bitmap, rows padded off the channel stride (0052-0061) | prompts +51 % / +41 % at 4K / 16K on IQ2_S, +41 % / +47 % on UD-IQ4_XS | rows whose length is a multiple of 512 bytes, end to end, load a few HBM channels only: pad them by 256 bytes |
| 64-token verify windows with shared weight reads (0046-0050) | answers that copy text: 2.0-2.3x (20 file edits 222 -> 440 tok/s on IQ2_S); new text unchanged | widening the window without the kernels gives only 0-6 % |
| Fit all experts in VRAM (Qwen4 GSQ-RCO IQ2_S, 13.4 GB) | served decode 145.7 against 123.5 tok/s for UD-IQ4_XS (+18 %), +25 % with overdrive | no measurable quality loss on the small set |
| Own prefill GEMM: W8A8 `v_dot4` at two waves per SIMD + tiled QSA attention (patches 0027-0032, 0035) | prefill +34-41 % at 4K-32K, 38 TOPS | not bitwise; switches restore FP16 or rocBLAS |
| int8 expert prefill paths (0017, 0018) | short-prompt prefill 2.2-2.6x | not bitwise; switches |
| `--prefill auto:16384` | 32K prompt 426 -> 764 tok/s | chunk size changes rounding slightly |
| Prompt scheduling: grouped int8 launches, three HIP copy streams, four-lane GDN, W8A8 split over K, threaded parking (0038-0043) | Flash-Next prompt 278 / 832 / 942 -> 393 / 1002 / 1087 tok/s at 512 / 4K / 32K together with 0044 and 0045 | bitwise except 0044 and 0045; one HIP stream moves 1.35 MB blobs at only 6.9 GB/s |
| Prefill CPU share (0019, 0020) | 512-token prompts 1.5x on CPU-offloaded models | fixed fraction 0.65 for reproducibility |
| MMVQ two rows per wavefront (0004) | decode +7 % | avoids a gfx906 pathology with thousands of one-row wavefronts |
| Compute-capability-9.0 defaults table on gfx906 (0006, 0007) | decode +6 % | each switch checked bitwise |
| Q6_K / Q5_K head and IQ2_XXS fused expert kernels (0012-0014) | decode +2-4 % each | bitwise |
| Decode launch fusion (0021-0026) | 1249 -> 784 nodes per window, decode +3 % | bitwise |
| llama.cpp rows-per-wavefront MMVQ (llama.cpp 0001-0002) | decode +9-16 %, MTP chat +12-16 % | test-backend-ops green |
| Batch slots (`parallel 4-8`) | 163 tok/s aggregate with 8 users | `--batch-mtp` only for 2 users |
| Lower sclk with mclk at 1000 MHz, 190 W cap | +18-21 % tok/J at 95 % speed | decode does not need full shader clock |
| Overdrive (Radeon VII): 1900 MHz / mclk 1200 MHz / 1130 mV | decode and prompt +6 % for +14 % board power | only after `bench/overdrive/od_sweep.sh` passes on that card with a hot 32K-prompt load; failing points are silent |
| Undervolt at stock clocks (Radeon VII: 1030 mV instead of 1110) | same speed at about 10 % less power | hot edge was 980 mV on the card measured |

## Did not help (do not repeat without a new idea)

- hugepages for the expert arena, `HIP_FORCE_DEV_KERNARG=1`, `GPU_MAX_HW_QUEUES`, `power_dpm_force_performance_level=high` (+1 % at most) or `profile_peak` (slower, 140 W).
- rocBLAS/Tensile solution search: the default solution is already the best of 59 for every prefill shape.
- More decode launch fusion: each graph node costs ~1.5 us; removing all launches would save at most ~1.9 ms of ~18 ms.
- Nine bitwise rewrites of the IQ2/IQ3 grouped-expert gate/up kernel (wave per row, activations in registers, prefetch to LDS or L2, more waves, fewer VGPRs): all slower. Scattered vs contiguous expert reads cost the same (no TLB or fragment-size effect).
- A faster CPU kernel for the expert pool: the GPU is on the critical path; the pool just waits longer.
- HBM2 timing tweaks with `amdmemtweak` (REF, RFC, RP, RCDRD down to 14): pass the correctness gate, no speed change for MoE decode or prefill.
- More overdrive than 1900 MHz on the Radeon VII measured: 1950 MHz needs 1130 mV hot and 2000 MHz more; the voltage rises about 1.6 mV per MHz for 1-3 % of speed.
- `HSA_ENABLE_SDMA=0` saves ~2 ms per round but makes the text vary between runs.

## Open gaps

- Decode: the expert kernels run at 18-27 % of HBM bandwidth and are instruction-bound; a per-format rewrite that decodes a 32-weight sub-block per lane from 16-byte loads, sharing grid lookups across columns under 64 VGPRs, is the next idea.
- Multi-user batch windows cost ~4.6 ms per row: expert weights are not reused across rows that hit the same expert.
- Prefill: Flash-Next at 512 tokens is 0.94x of an RTX 3060; 4K and 32K are 1.14x and 1.11x. llama.cpp HIP prefill trails Vulkan on dense Q4_K/Q2_K MMQ and the gated-delta-net recurrence.
