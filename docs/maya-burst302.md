# Can two groups of reads cover a whole expert matrix?

**30 December 2026 · DeepSeek V4.1 Flash 1214 Maya-XS · Offline HIP build for Radeon VII.** A change to the RAM-to-VRAM copy lets each wave issue two groups of reads. The earlier copy takes three to five groups, including a single read at the end for 90 of 240 waves. The new schedule uses more registers. The number of bytes, load and store instructions executed per matrix, and waits before those stores are unchanged. Throughput and energy remain unmeasured.

![Each of two matrix formats has 90 waves with one extra read and 150 with the shorter path. Two groups replace three to five.](img/maya-burst302.svg)

[HIP patch](../tools/maya-burst302.patch) · [Assembly check](../tools/maya_burst302.py) · [Compiler table](data/maya-burst302.csv) · [Linux build hashes](data/maya-burst302-linux.csv)

## How the copy changes

The [earlier diagnostic](maya-sample150.md) put 55.5% of sampled layer time in A1 and 55.0% in B1 inside fetch. That interval also includes waits for the host to publish work and ready flags. It was measured under a different expert policy. Only the time spent copying ready matrices could benefit from this change.

Both arms keep the [separate success and failure flags](maya-flags178.md) and the [three-read loop](maya-fetch-hip.md). The trial specializes the loop when 60 blocks of 256 threads copy either of the two rounded Maya-XS matrix lengths. Other sizes and grids keep the three-read loop. The switch leaves mapped access without a copy, failed reads, expert selection and the final plans alone.

A wave has 64 lanes. Each lane copies 16 bytes per read, giving 1 KiB per wave. The control moves to the next grid stride after each read. The trial assigns one contiguous range to each wave and keeps every lane's original count. For a matrix of `240 × q + 90` KiB, wave `w` starts at `w × q + min(w, 90)` KiB. Adjacent ranges meet exactly. The last wave ends at the original matrix boundary.

| Matrix per expert | Size | Reads per wave, first 90 / other 150 | Control groups per matrix | Trial groups per matrix |
|---|---:|---:|---:|---:|
| IQ1_S gate, up or down | 2,250 KiB | 10 / 9 | 810 | 480 |
| IQ2_XXS down | 2,970 KiB | 13 / 12 | 1,050 | 480 |

The first group reads six or five vectors per lane. The second reads four for IQ1_S or seven for IQ2_XXS. Empty assembly constraints hold two base pointers near the middle of each group. Clang emits signed offsets, a load for each vector, then one VM wait before each store. For groups of four to seven reads the respective wait thresholds run from three to six. These thresholds allow operations to remain outstanding. They cannot establish how many requests reach PCIe at once or when they finish.

## What was checked

| Full model compiled with Clang 23.1.8 | triple178 | burst302 |
|---|---:|---:|
| Peak vector loads before a wait or store | 3 | 7 |
| Vector / scalar registers | 26 / 51 | 39 / 50 |
| Fetch code bytes | 2,688 | 3,596 |
| Compiler waves per SIMD | 9 | 6 |
| Shared bytes per block | 704 | 704 |
| Spills or private bytes | 0 | 0 |

The compiler limit is not measured occupancy. This launch requests just one four-wave block per compute unit on average. Concurrent kernels could still suffer from the larger register allocation. The one- and three-read sites in the trial assembly belong to the fallback.

* On CPU, six specialized cases and 771 fallbacks passed with ASan and UBSan. The [harness](../tools/maya_fetch_host.cpp) enumerates lanes, substitutes an address counter for the empty register constraint and models the wave-uniform index. It checks bounds, duplicate positions, per-lane counts, rounded padding, input integrity and distinct guards on output. The original loop also passed its 751 cases. This isolates indexing and data movement from device synchronization.
* Both gfx906 builds retain the same static poll sites, four barrier sites and eight cache invalidation sites. Disabling the new switch restored the control device object byte for byte. The linked Linux check retained 32 other HIP images, all four other symbols checked in the model image and the fetch argument layout. No engine ran.

## Reproduction and rollback

Use the [pinned Maya and ROCm inputs](maya-q6.md) and [Linux link inputs](maya-linux.md). The Linux table includes the original build and the flag fix so each change can be checked separately.

```sh
python3 -B tools/maya_burst302_test.py
python3 -B tools/maya_burst302.py --maya "$maya" --host --sanitize --clang "$clang"
python3 -B tools/maya_burst302.py --maya "$maya" --inputs "$inputs" --clang "$clang" > burst302.csv
cmp burst302.csv docs/data/maya-burst302.csv
python3 -B tools/maya_linux.py --maya "$maya" --llama "$llama" --inputs "$inputs" \
  --link-inputs "$link" --clang "$clang" --burst302 > burst302-linux.csv
cmp burst302-linux.csv docs/data/maya-burst302-linux.csv
```

Use [isolated builds](maya-pilot.md) with `--trial triple178` first to test the three-read copy against flags178. Then use `--trial burst302` with that three-read copy active in both builds. Restore the complete control binary and restart to undo each change. The original allocation for device flags is smaller, so keep each executable and its kernels together.

After migration, first [separate host waits from copy time](maya-sample150.md#separating-two-waits-inside-fetch). Test only if enough time remains after those waits. Require identical copies and plan entries for success, failure and direct access before timing. Use the same expert policy and matrix counts. Alternate controls and candidates in single sessions, first A1 with four verified turns and tools, then B1 with five turns, file checks and tests. Compare decode, first token, whole task and joules per valid token. A failed task disqualifies its speed. Keep other copy, polling and residency experiments separate.
