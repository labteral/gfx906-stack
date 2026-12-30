# Separate success and failure for long-lived expert transfers

**Experiment 178 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline, 29 December 2026.** A device flag in [Maya’s original fetch code](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_pcie.cuh#L98-L116) can give the wrong answer **before** the unsigned counter wraps. The [optional patch](../tools/maya-flags178.patch) preserves all 32 sequence bits and publishes the outcome in one of two channels. This is an engine issue. Nothing here identifies a HIP driver defect or connects this failure to a recorded A1 or B1 session.

## How a peer block can use an old result

Block zero waits for the host to finish a matrix read. It signals other blocks in device memory with the sequence number for success and its bitwise complement for failure. Those words persist across requests. The following two generations give an exact collision.

| Previous sequence | Old result | Word still in memory | New sequence | What a peer can infer too early |
|---|---|---|---|---|
| `0x7fffffff` | Success | `0x7fffffff` | `0x80000000` | Failed read, skip this part of the copy |
| `0x7fffffff` | Failure | `0x80000000` | `0x80000000` | Successful read, copy stale staging bytes |

If the peer reaches the old flag before block zero updates it, the plan can point at an incomplete copy. A previous read error is unnecessary for the first case. Gaps matter too. A slot untouched for intervening requests can carry `0x7fffffc0` into `0x8000003f`. At `0xffffffff` an untouched zero word resembles a failed read.

The counter advances with **mailbox sequences**, not output tokens. A fresh process issuing a short session is far below the first such generation. On an unmodified long-lived worker arrange a drain and restart before `0x80000000`. This change addresses distinct nonzero generations only. Even with the patch, restart before the counter wraps to zero. Zero already has a meaning elsewhere in the engine. Clearing one counter while work is in flight is unsafe.

## Independent tests

The [reproducer](../tools/maya_flags178.cpp) runs the original and modified kernel bodies with the [CPU scheduler](../tools/maya_fetch_sim.hpp). It runs an earlier transfer or uses freshly zeroed memory, then delays the next host publication. Two blocks each own half of three 512-vector matrices. The fixture varies both orders, slots 0, 5, 6 and 15, successes, failures, untouched channels and gaps between sequences. Every test checks all three matrices, the completion counter and token or window destinations.

| Code | Expected result | Valid copy partly skipped | Read before ready |
|---|---:|---:|---:|
| Original | 248 | 40 | 64 |
| Patch compiled out | 248 | 40 | 64 |
| Two channels | 352 | 0 | 0 |

These are deliberately chosen boundary cases. The counts give **no estimate of incidence**. Each affected run missed or read 768 vectors of 16 bytes each. A subsequent read failure can keep prematurely copied bytes out of the plan. A successful host read can expose them.

The same code passed 129 ordinary schedules in each mode. Optimized and ASan/UBSan tests agree. An independent eight-bit enumeration found 255 aliases with the original encoding and zero over 5,527,295 possible stale two-channel states. CPU shims model ordered publication. They cannot establish AMD memory visibility, scheduling or throughput.

## Layout and rollback

The [linked Linux binaries](data/maya-flags178-linux.csv) both contain 4,172 GPU kernels. All 32 other images and four neighboring functions matched. The fetch kernel changed from 3,624 to 3,472 code bytes, 18 to 20 vector registers and 66 to 61 scalar registers. Both builds reported zero spills. These counts give no timing result.

Word 0 still publishes the pull. Success uses words 1–48, the existing completion counter stays at 49 and failures use 50–97. Block zero performs an agent-scope release store to exactly one outcome channel. Peers require the current sequence on an acquire load. The host already zeroes both arrays for calibration and decode. They grow from 200 to 392 bytes apiece, or from 256 to 512 after rounding per allocation. Total extra allocated memory per device is 512 bytes. The kernel signature and host-mapped ring stay unchanged.

```sh
python3 -B tools/maya_flags178_test.py
python3 -B tools/maya_flags178.py --maya "$maya"
python3 -B tools/maya_flags178.py --maya "$maya" --cxx "$clang" --sanitize
python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link" --clang "$clang" --flags178 > flags178.csv
cmp flags178.csv docs/data/maya-flags178-linux.csv
```

Prepare [two independent binaries](maya-pilot.md) with `--trial flags178`. The candidate sets `-DDS4_TEST_FLAGS178=1` in the HIP build. Never swap a kernel into a process with the smaller allocation. Restore the entire original binary and restart to roll back. Keep the [early copy](maya-ack177.md) and [host bypass](maya-inline174.md) disabled. The release build is unchanged.

Before adoption, reproduce the boundary on an isolated GPU fixture with delayed publication. Test the normal control, candidate and control again in fresh processes. Verify all landing bytes and reader flags, check for hangs or timeouts and measure the cost of the second polling channel. Compare [single-session quality and matched requests](maya-requests164.md) for A1 and B1 separately with TTFT, wall time and energy. Keep concurrent results separate.

## What peers do while they wait

**Experiments 227 and 228 · Offline, 30 December 2026.** Block zero polls the host for the request and its matrices. The other workgroups poll flags in GPU memory. With 60 reported compute units that leaves 59 peers. Only thread zero in each group polls. Both candidates keep the host checks, copy order, barriers and completion counter intact. Each uses the two-channel fix above as its own control.

| Clang 23.1.8 · gfx906 | Two channels | Peer pause | Banked flags |
|---|---:|---:|---:|
| Fetch kernel bytes | 3,472 | 3,664 | 3,316 |
| Scalar registers per wave | 61 | 63 | 62 |
| Vector registers per thread | 20 | 20 | 20 |
| Spills | 0 | 0 | 0 |
| Shared bytes per workgroup | 704 | 704 | 704 |
| Static `buffer_wbinvl1_vol` instructions | 14 | 17 | 11 |
| Device flag bytes per device, both rounded allocations | 1,024 | 1,024 | 2,048 |

These are compiler and allocation counts. The [linked pause](data/maya-nap227-linux.csv) and [banked](data/maya-bank228-linux.csv) executables preserve the other 32 images and all four neighboring model kernels. Compiling either patch out and reversing it both restore the two-channel device object byte for byte.

### Pause only on a miss

The [pinned code](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_pcie.cuh#L57-L61) leaves the HIP wait helper empty. The [pause candidate](../tools/maya-nap227.patch) issues `s_sleep 1` only on a peer retry. The [Vega 7 nm instruction manual, page 120](https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content#page=120) gives an approximate delay of 65–128 shader clocks for that operand. The disassembly shows one site for the request and one for each of the three matrix loops. The first check is immediate.

The CPU scheduler advanced each paused lane after 1, 3 or 7 steps. These steps have no conversion to GPU time. Each setting passed 352 boundary transfers, 129 ordinary schedules and 8 immediate publications. The last eight triggered zero pauses. A real device could spend less energy polling or wake later and slow the copy. Both effects require measurement.

### Read one word per attempt

The [banked candidate](../tools/maya-bank228.patch) chooses one of four disjoint sets of 48 words using the two high bits of the sequence. Each 32-bit word carries the remaining 30 bits, a valid bit and a failure bit. The valid bit makes an untouched zero word unambiguous. A reader matching the bank and the 30 low bits has matched the entire sequence. Each matrix still has one release store and uses agent-scope acquire loads. The process must still restart before sequence zero.

![Simulated loads split by publication schedule](img/maya-bank228.svg)

The [table](data/maya-bank228.csv) counts acquire calls made by the extracted fetch code on the CPU. The first two cases cover all 16 slots with the publisher first. Both versions use one load on immediate success. A pending matrix costs two reads per attempt in the control and one in the candidate. The 1,920 delayed transfers vary all slots, both scheduling orders and four error patterns through 15 generations around the bank boundaries. The mixed sample adds empty, mapped, staged and failed picks and grids of 1, 3 and 60 groups. Both arms also passed the 352 original sequence tests. None of these counts measures PCIe traffic, elapsed time or power.

### Reproduce and qualify

```sh
python3 -B tools/maya_flags178_test.py
python3 -B tools/maya_flags178.py --maya "$maya" --nap227 --sanitize --cxx "$clang" --inputs "$inputs" --clang "$clang"
python3 -B tools/maya_flags178.py --maya "$maya" --bank228 --sanitize --cxx "$clang" --inputs "$inputs" --clang "$clang" > reads.csv
cmp reads.csv docs/data/maya-bank228.csv
for name in nap227 bank228; do
  python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" --inputs "$inputs" \
    --link-inputs "$link" --clang "$clang" --"$name" > "$name.csv"
  cmp "$name.csv" "docs/data/maya-$name-linux.csv"
done
```

Use [the isolated build procedure](maya-pilot.md) with `--trial nap227` or `--trial bank228`. The control and trial both set `-DDS4_TEST_FLAGS178=1`. Only the trial defines its extra HIP switch. Keep the two candidates and the [clock observer](maya-sample150.md#separating-two-waits-inside-fetch) separate. If the observer finds negligible waits, give the pause test low priority. A banked flag can also help an already published error, which should disqualify a live quality run.

Start with delayed, successful and failed copies on the isolated device. Verify every destination, guard word and completion status. Then run one session at a time in control, trial, control order. Score A1 tools and all four answers separately from B1 files, tests and all five answers. Compare matched request rates, time to first token, task time, GPU Wh and joules per output token. A lower power reading alone can conceal a longer task. To revert, restart with the complete control binary and its matching allocation. Neither overlay is enabled by default.
