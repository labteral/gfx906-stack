# DeepSeek · Grouping GPU experts in one wave

**Offline experiment 261 · 30 December 2026.** Three ways of grouping the same GPU work agreed on all 65,720 replayed layer visits. The new wave64 kernel needs no shared memory or block barrier. Its loop runs once per distinct GPU expert. Device time, energy and agent quality remain unmeasured for these switches.

![Compiled resources of the three grouping kernels and the number of wave iterations by window width](img/maya-group261.svg)

[HIP patch](../tools/maya-group261.patch) · [Resource counts](data/maya-group261.csv) · [Linked binaries and hashes](data/maya-group261-linux.csv) · [Replay table](data/maya-group261-work.csv)

## Where this runs

The [Linux host checks](https://github.com/labteral/gfx906-stack/actions/runs/52745003173) also passed 10,752 synthetic windows, 145,858 groups and 233,746 entries. They rejected a high-bit pointer mutation and verified the source reversal.

After the fetch step, each position has eight slots. Six can hold picks. A nonzero address represents work for the GPU, including any expert just pulled into VRAM. Entries assigned to the CPU remain zero. Before the routed projections, Maya groups equal addresses in order of first appearance and keeps each group's entries in their original order. This step changes neither placement nor weights.

[Upstream Maya](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/kernels/cuda/glm_fast.cu#L8876-L8951) reads the plan cooperatively and leaves one thread to search the group table, compute offsets and fill members. The upstream parallel variant gives each slot a thread and searches a shared table for earlier occurrences. The trial gives each slot one lane in a single wave of 64 threads.

1. Vote once to find all nonzero entries. Choose the first remaining lane, broadcast both halves of its address and vote on 64-bit equality.
2. Each matching lane records the membership mask and the running group and entry counts. One integer holds both counts. At most 64 lanes contribute, so the low byte cannot overflow. Remove every matching lane from the remaining mask.
3. Count matching lanes with lower indices to determine the position within each group. Its first lane writes the address and offset. Lane zero writes the final offset and group count, including for an empty plan.

The [Vega 7 nm instruction reference](https://docs.amd.com/api/khub/documents/QCer_iui4EP~tr~Xlf4VGA/content#page=181) describes lane reads and masked bit counts. All lanes take part in the votes. The call stays on the same stream and uses Maya's graph journal. The helper stream and separate single-token path retain the original dispatch.

## What the compiler emitted

| Method | Threads | Static instructions | Wait sites | Barriers | Shared bytes | VGPR / SGPR |
|---|---:|---:|---:|---:|---:|---:|
| Original | 32 | 768 | 51 | 1 | 3,600 | 28 / 27 |
| Existing parallel | 128 | 348 | 16 | 2 | 1,536 | 17 / 27 |
| One wave | 64 | 87 | 6 | 0 | 0 | 7 / 15 |

All three have zero spills. The wave loop contains 15 instructions, including two lane reads. The table counts code sites once. Different loop trip counts, active lanes and overlap with CPU work prevent conversion to elapsed time. The [linked verifier](../tools/maya_group261.py) checks the original five model kernels, their descriptors and metadata, the 32 other device images, the 152-byte explicit argument, registration and launch. The disabled model object matched the original byte for byte. The two opt-in plans share one executable.

## How often could this matter?

The [held route replay](maya-reuse.md) includes prompt and decode work. Width counts positions in a single sequence. Of 1,815 windows, 1,643 have widths 2–8. The archive has no width-eight example. Applying rank131 placement to those widths across 40 trunk layers gives 938,291 GPU entries and 606,205 groups. These counts model the shape of the work. They do not prove the dispatcher ran on every visit.

The [replay](../tools/maya_group261_counts.py) counted 4,197,109 address comparisons in the serial search, including one comparison per existing group for a first occurrence and up to the matching group for a repeat. The wave loop would make 606,205 passes, each comparing the chosen address across the wave. The two units have different costs. At width six the median was 14 passes, the 95th percentile 18 and the maximum 24.

The [CPU simulator](../tools/maya_group261.cpp) runs the three extracted kernels as C++ coroutines. Each collective receives the actual arguments of its software lanes. It checks every array against an independent stable grouping, including the end offset and unused slots. The 10,752 synthetic plans cover 145,858 groups and 233,746 entries. They include empty plans, holes, poisoned padding, a full 64-lane stress case and addresses differing only in the top bit. Dropping that bit fails the test. The additional replay replaces expert IDs with per-window ordinals in memory. All 65,720 visits passed both normally and under AddressSanitizer and UndefinedBehaviorSanitizer. CPU simulation cannot test wave scheduling or GPU memory visibility.

## Reproduce and roll back

Use the [pinned repositories and link inputs](maya-linux.md). The optional private replay adds `--trace "$trace"` to the first command. Public checks require no routes or model files.

```sh
set -e
python3 -B tools/maya_group261_math.py --maya "$maya"
CXX="$clang" python3 -B tools/maya_group261_math.py --maya "$maya" --sanitize
python3 -B tools/maya_group261_counts.py | cmp - docs/data/maya-group261-work.csv
python3 -B tools/maya_linux.py --group261 --maya "$maya" --llama "$llama" \
  --inputs "$inputs" --link-inputs "$link_inputs" --clang "$clang" > "$out/group261.csv"
cmp "$out/group261.csv" docs/data/maya-group261-linux.csv
for arm in parallel261 group261; do
  python3 -B tools/maya_prepare.py --trial "$arm" --maya "$maya" --llama "$llama" --out "$out/$arm"
  python3 -B tools/maya_prepare.py --verify "$out/$arm"
done
```

The build definition is `DS4_TEST_GROUP261=1`. At runtime use only one selector in a fresh process. Both off, conflicting settings and malformed values keep the original grouping. Eligibility requires one sequence and device, a rank131 trunk layer, six picks, width 2–8 and the 5,120 × 2,304 XS shape.

| Plan | `DS4_TEST_GROUP261` | `DS4_TEST_PAR261` | Required host marker |
|---|---:|---:|---|
| Control | 0 | 0 | None |
| `parallel261` | 0 | 1 | `ds4: group261 mode=2` |
| `group261` | 1 | 0 | `ds4: group261 mode=1` |

Test the upstream parallel path and the wave path separately against controls before and after each trial. Check the [startup markers](maya-startup155.md), device launch and table bytes at identical prefixes. The [stage observer](maya-sample150.md) includes grouping in the gate interval. Measure the grouping kernel separately before attributing any change to it. A faster kernel may expose more of the CPU wait.

Keep other experimental switches off. Run [A1 and B1 separately](maya-pilot.md#measure-and-roll-back) and require all tool results and exact output files before comparing decode, TTFT, task time, GPU Wh and joules per streamed token. Use both switches at zero to revert, or restore the original build and environment. These measurements do not transfer to Qwen 4.
