#!/usr/bin/env python3
"""Model grouped HIP work from rank131 counts. The archive mixes prompt and decode windows."""
import csv
import io
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import LAYERS, MIXED, require
from maya_reuse import check, read_public, OUT as SOURCE

OUT = SOURCE.with_name('maya-slots.csv')


def record(width, entries):
    windows, = {r['windows'] for r in entries}
    layers = windows * LAYERS
    positions = width * layers
    picks = sum(r['picks'] for r in entries)
    assigned = sum(r['picks'] for r in entries if r['lane'] != 'cpu')
    mixed = [r for r in entries if r['down'] == 'IQ2_XXS']
    mixed_layers = windows * len(MIXED)
    groups = sum(r['groups'] for r in mixed if r['lane'] != 'cpu')
    resident = sum(r['groups'] for r in mixed if r['lane'] == 'resident')
    require(len(entries) == 6 and len(mixed) == 3 and picks == 6 * positions, 'pick count')
    require(sum(r['picks'] for r in mixed) == 6 * width * mixed_layers, 'mixed picks')
    # Each row has nine blocks of 256 values, with one or four values per thread.
    # A group's capacity in the second count is separate from allocated rows.
    return dict(width=width, windows=windows, layer_windows=layers,
                allocated_rows=8 * positions, selected_rows=picks, gpu_rows=assigned,
                cpu_rows=picks - assigned, padded_rows=2 * positions,
                full_blocks=72 * positions, launched_blocks=9 * picks, quantizing_blocks=9 * assigned,
                mixed_layer_windows=mixed_layers, mixed_group_limit=6 * width * mixed_layers,
                mixed_resident_groups=resident, mixed_pulled_groups=groups - resident,
                mixed_live_groups=groups)


def calculate():
    src = read_public()
    check(src)
    held = [r for r in src if r['scope'] == 'held' and r['policy'] == 'rank131' and r['width'] > 1]
    result = [record(w, [r for r in held if r['width'] == w]) for w in sorted({r['width'] for r in held})]
    require(sum(r['windows'] for r in result) == 1684 and
            sum(r['width'] * r['windows'] for r in result) == 6124, 'window coverage')
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=result[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(result)
    return out.getvalue()


if __name__ == '__main__':
    data = calculate()
    if sys.argv[1:] == ['--check']:
        require(data == OUT.read_text(), 'stale grouped-work data')
        print('PASS  grouped IQ counts across 1,684 mixed windows of width 2–16')
    elif len(sys.argv) == 1:
        sys.stdout.write(data)
    else:
        sys.exit('Use --check or no arguments')
