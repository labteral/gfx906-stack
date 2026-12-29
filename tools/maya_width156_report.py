#!/usr/bin/env python3
"""Check one serial process's raw round times against #142 and report numeric aggregates."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
from maya_rounds142 import MARKER, parse, require

PREFIX = "maya ds4 serve: width156 "
TIME = re.compile(r"time ([012]) ([0-5]) (\d{1,2}) (\d{1,12}) (\d{1,12}) (\d{1,12}) (\d{1,12}\.\d{6})")
ODDS = re.compile(r"odds (\d{1,2}) (\d) (\d{1,12}) (\d{1,12})")
END = re.compile(r"end (\d{1,12}) (\d{1,12}) (\d{1,12}) (\d{1,12})")
SOURCES = ("step", "draft_unused", "dspark", "lookup_after_draft", "trusted_lookup", "lookup_only")
BANDS = ("lt8192", "8192-65535", "ge65536")


def reconcile(direct, cells, bins, lookup):
    sums = Counter()
    complete = Counter()
    for (_, source, width), (calls, kept, full, ns) in cells.items():
        require(1 <= width <= 16 and (width == 1) == (source < 2), "bad source or width")
        # A partial round keeps at most width - 2 proposals.
        require(calls > 0 and ns > 0 and full <= calls and
                full * (width - 1) <= kept <= calls * (width - 2) + full, "bad acceptance or timing")
        sums.update(calls=calls, kept=kept, windows=calls if width > 1 else 0,
                    offered=(width - 1)*calls, ns=ns)
        if source in (1, 2, 3):
            sums['draft_calls'] += calls
        if source == 2:
            complete[width] += full
            sums.update(ds=calls, accepted=kept)
        if source >= 3:
            sums.update(lookup=calls, proposed=(width - 1)*calls, held=kept, trusted=calls if source == 4 else 0)
    require(all(sums[key] == direct[key] for key in ('calls', 'windows', 'offered', 'kept', 'draft_calls')),
            "width totals disagree with rounds142")
    require(sums['ns'] <= direct['decode_ms'] * 1e6 + 501 + len(cells), "more round time than decode time")
    require(tuple(sums[k] for k in ('lookup', 'proposed', 'held', 'trusted')) == lookup, "lookup mismatch")
    seen, held = Counter(), Counter()
    for (pos, _), (n, k) in bins.items():
        require(1 <= pos <= 15 and 0 < n and k <= n, "bad confidence record")
        seen[pos] += n
        held[pos] += k
    for pos in range(1, 17):
        # To reach position p, p-1 must have held in a window longer than p-1 drafts.
        expected = sums['ds'] if pos == 1 else held[pos-1] - complete[pos]
        require(seen[pos] == expected, "broken chain of reached proposals")
    require(sum(held.values()) == sums["accepted"], "accepted DSpark positions disagree")


def report(lines, spans):
    current = None
    finished = 0
    cells, bins, totals, odds = {}, {}, {}, {}
    for raw in lines:
        if raw.startswith(MARKER):
            require(current is None, "unfinished span")
            current = parse(raw.rstrip('\r\n'))
        elif raw.startswith(PREFIX):
            require(current is not None, "orphan width record")
            line = raw[len(PREFIX):].rstrip('\r\n')
            if m := TIME.fullmatch(line):
                key = tuple(map(int, m.groups()[:3]))
                require(key not in cells, "duplicate time record")
                cells[key] = (*map(int, m.groups()[3:6]), int(m[7].replace('.', '')))
            elif m := ODDS.fullmatch(line):
                key = int(m[1]), int(m[2])
                require(key not in bins, "duplicate confidence record")
                bins[key] = int(m[3]), int(m[4])
            elif m := END.fullmatch(line):
                reconcile(current, cells, bins, tuple(map(int, m.groups())))
                for records, output in ((cells, totals), (bins, odds)):
                    for key, values in records.items():
                        prev = output.get(key, (0,) * len(values))
                        output[key] = tuple(x + y for x, y in zip(prev, values))
                    records.clear()
                finished += 1
                current = None
            else:
                raise ValueError('invalid width record or unsupported span')
    require(current is None and spans == finished and spans > 0, "span count mismatch")
    return totals, odds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', required=True, type=Path)
    parser.add_argument('--spans', required=True, type=int, help='expected serial spans, including resumptions')
    parser.add_argument('--odds', action='store_true', help='show DSpark confidence bins instead of time by width')
    args = parser.parse_args()
    try:
        with args.log.open(errors="replace") as f:
            totals, odds = report(f, args.spans)
    except OSError:
        sys.exit('FAIL  cannot read process log')
    except ValueError:
        sys.exit('FAIL  invalid or incomplete serial timing records')
    out = csv.writer(sys.stdout, lineterminator='\n')
    if args.odds:
        out.writerow(('position', 'confidence_decile', 'reached', 'kept'))
        for key in sorted(odds):
            out.writerow((*key, *odds[key]))
    else:
        out.writerow(('context', 'source', 'width', 'calls', 'kept', 'full', 'total_ms',
                      'ms_per_round', 'ms_per_committed_token'))
        for (band, src, width), (calls, kept, full, ns) in sorted(totals.items()):
            ms = ns / 1e6
            out.writerow((BANDS[band], SOURCES[src], width, calls, kept, full, f'{ms:.6f}',
                          f'{ms/calls:.6f}', f'{ms/(calls + kept):.6f}'))


if __name__ == '__main__':
    main()
