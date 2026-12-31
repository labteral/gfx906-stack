"""Common duration statistics for disjoint samples in one session, in ns."""

MS = 1_000_000
TAIL = ('count', 'ms', 'interval_pct', 'sampled_pct', 'session_pct')
SUMMARY = ('sampled_ms', 'interval_ms', 'interval_pct', 'p50_ms', 'p95_ms', 'p99_ms', 'max_ms')
COLUMNS = (*SUMMARY, *(f'ge{cutoff}_{name}' for cutoff in (1, 4) for name in TAIL))


def pct(part, whole):
    return f'{float(100 * part / whole):.6f}' if whole else ''


def ms(value):
    return f'{float(value / MS):.6f}'


def stats(times, sampled, session):
    ordered = sorted(times)
    elapsed = sum(ordered)
    yield from (ms(sampled), ms(elapsed), pct(elapsed, sampled))
    for p in (50, 95, 99, 100):
        yield ms(ordered[(p * len(ordered) - 1) // 100])
    for cutoff in (1, 4):
        tail = [v for v in ordered if v >= cutoff * MS]
        duration = sum(tail)
        yield from (len(tail), ms(duration), pct(duration, elapsed),
                    pct(duration, sampled), pct(duration, session))
