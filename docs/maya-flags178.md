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
