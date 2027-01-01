#!/usr/bin/env python3
"""Draw the README charts (docs/img/*.svg) from docs/data/. Standard library only.

    tools/charts.py           write the charts
    tools/charts.py --check   fail if a chart on disk does not match the data (run by tools/check.sh)

To record a new milestone, add a line to docs/data/milestones.tsv and run this script. All points of one series
must share the card, the model, the quantization and the benchmark protocol.
"""
import collections
import csv
import os
import statistics
import sys
from xml.sax.saxutils import escape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "docs", "data")
IMG = os.path.join(ROOT, "docs", "img")
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
GREY, RED, ORANGE, BLUE, GREEN = "#9aa4af", "#cf222e", "#f0883e", "#0969da", "#1a7f37"
FONT = "font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif\""


def rows(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip() and not line.startswith("#")]


def text(x, y, s, size=12, color=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(s)}</text>')


def page(w, h, title, subtitle, body):
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" {FONT}>',
            f"<title>{escape(title)}</title>",
            f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="8" fill="#ffffff" stroke="{GRID}"/>',
            text(20, 30, title, 17, weight="600"), text(20, 50, subtitle, 12, MUTED)]
    return "\n".join(head + body + ["</svg>"]) + "\n"


def legend(items, x, y):
    out = []
    for name, color in items:
        out += [f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="2" fill="{color}"/>', text(x + 17, y, name, 12)]
        x += 34 + 6.7 * len(name)
    return out


def num(v):
    return f"{v:.0f}" if v >= 200 else f"{v:.1f}"


def bars(title, subtitle, groups, series, colors):
    """groups: [(label, [value per series])]; the label at the end of a bar gives the gain over the first series."""
    w, left, right, top, bh = 860, 250, 110, 92, 17
    gh = bh * len(series) + 16
    h = top + gh * len(groups) + 12
    scale = (w - left - right) / max(max(v) for _, v in groups)
    out = legend(list(zip(series, colors)), 20, 74)
    for i, (label, vals) in enumerate(groups):
        y = top + i * gh
        out.append(text(left - 12, y + bh * len(series) / 2 + 4, label, 12.5, anchor="end"))
        for j, v in enumerate(vals):
            by = y + j * bh
            tag = num(v) + ("" if j == 0 else f"  ({v / vals[0]:.2f}x)")
            out += [f'<rect x="{left}" y="{by}" width="{v * scale:.1f}" height="{bh - 2}" rx="2" fill="{colors[j]}"/>',
                    text(left + v * scale + 6, by + bh - 5, tag, 11.5, INK if j else MUTED)]
    return page(w, h, title, subtitle, out)


def steps(title, subtitle, labels, lines, refs=(), ymin=0.0):
    """labels: [(line 1, line 2)] per milestone; lines: [(name, color, values)]; refs: [(name, color, value)]."""
    w, h, left, right, top, bottom = 860, 420, 60, 170, 92, 66
    top_v = max(max(max(v) for _, _, v in lines), max([r[2] for r in refs], default=0)) * 1.06
    px = lambda i: left + 30 + i * (w - left - right - 30) / max(1, len(labels) - 1)
    py = lambda v: h - bottom - (v - ymin) / (top_v - ymin) * (h - top - bottom)
    step = next(s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500) if (top_v - ymin) / s <= 7)
    out = legend([(n, c) for n, c, _ in lines], 20, 74) if len(lines) > 1 else []
    t = ymin
    while t <= top_v:
        out += [f'<line x1="{left}" y1="{py(t):.1f}" x2="{w - right}" y2="{py(t):.1f}" stroke="{GRID}"/>',
                text(left - 8, py(t) + 4, f"{t:.0f}", 11, MUTED, "end")]
        t += step
    for name, color, v in refs:
        out += [f'<line x1="{left}" y1="{py(v):.1f}" x2="{w - right}" y2="{py(v):.1f}" stroke="{color}" stroke-width="1.5" stroke-dasharray="6 4"/>',
                text(w - right + 28, py(v) + 4, name, 11.5, color)]
    for i, (a, b) in enumerate(labels):
        out += [text(px(i), h - bottom + 22, a, 11.5, INK, "middle"), text(px(i), h - bottom + 38, b, 11, MUTED, "middle")]
    for k, (name, color, vals) in enumerate(lines):
        pts = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for i, v in enumerate(vals):
            out += [f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="4" fill="{color}"/>',
                    text(px(i), py(v) + (20 if k else -10), num(v), 11.5, color, "middle", "600")]
    return page(w, h, title, subtitle, out)


def maya_live():
    from maya_resume import sessions
    data = list(sessions())
    out = legend([("Passed at ≥20 tok/s", GREEN), ("Passed below 20", BLUE),
                  ("Task failed", "#b45339"), ("Offline review", GREY)], 22, 86)
    y = 116
    for task, title, detail in [
        ("A1", "General agent", "Meeting deadlines, revenue table, client settings and a Spanish report"),
        ("B1", "Coding", "Bug fix, rename, CSV export, tests and a summary"),
    ]:
        group = [r for r in data if r["task"] == task]
        good = sorted((r for r in group if r["status"] == "pass"), key=lambda r: -r["rate"])
        hits = sum(r["rate"] >= 20 for r in good)
        failed = sum(r["status"] == "fail" for r in group)
        recount = sum(r["status"] == "recount" for r in group)
        out += [text(22, y+5, title, 17, INK, "start", "600"),
                text(838, y+5, f"{hits} of {len(group)} passed at ≥20 tok/s", 16, INK, "end", "600"),
                text(22, y+27, detail, 13, MUTED)]
        x = 22
        for n, color in [(hits, GREEN), (len(good)-hits, BLUE), (failed, "#b45339"), (recount, GREY)]:
            if n:
                width = 816*n/len(group)
                out += [f'<rect x="{x:.2f}" y="{y+40}" width="{width-2:.2f}" height="26" fill="{color}"/>',
                        text(x+width/2-1, y+58, str(n), 14, INK if color == GREY else "#fff", "middle", "600")]
                x += width
        y += 92
        out.append(text(22, y, "Verified passes", 13, MUTED, "start", "600"))
        for x, label in [(320, "Decode tok/s"), (492, "Requests ≥20"), (664, "Tool calls"), (836, "Task time")]:
            out.append(text(x, y, label, 13, MUTED, "end", "600"))
        for i, r in enumerate(good):
            y += 25
            seconds = round(r["wall"])
            fields = [(320, f'{r["rate"]:.3f}'), (492, f'{r["hits"]} / {r["count"]}'),
                      (664, str(r["tools"])), (836, f'{seconds//60}m {seconds%60:02d}s')]
            out.append(text(22, y, f'Run {r["run"]} · {r["arm"]}', 14))
            for x, value in fields:
                color = (GREEN if r["rate"] >= 20 else BLUE) if x == 320 else INK
                out.append(text(x, y, value, 14, color, "end", "600" if x == 320 else "normal"))
        y += 42
    out.append(text(22, y, "Task time includes tools and prompt processing. Decode speed excludes both. Cold startup is excluded.", 13, MUTED))
    return page(860, y+20, "DeepSeek V4.1 Flash 1214 on Radeon VII · Task completion with live tools",
                "One bar per workload · Numbers count timed sessions across settings · Only verified passes appear below each bar", out)


def maya_grid():
    import csv
    with open(os.path.join(DATA, "maya-grid.csv"), newline="") as src:
        data = [r for r in csv.DictReader(src) if r["width"] == "0"]
    out = legend([("GPU operation, median", BLUE), ("Full feed, aggregate", ORANGE)], 20, 80)
    for i, row in enumerate(data):
        y = 110 + 49*i
        out.append(text(20, y+10, row["blocks"]+" groups", 13))
        for j, (metric, color) in enumerate([("device_median_pct", BLUE), ("aggregate_pct", ORANGE)]):
            value = float(row[metric])
            extent = value*49
            out += [f'<rect x="{130 + min(0, extent):.2f}" y="{y-11+18*j}" width="{abs(extent):.2f}" height="13" fill="{color}"/>',
                    text(141+max(extent, 0), y+18*j, f"{value:+.3f}%", 12, INK)]
    return page(860, 308, "Radeon VII · Fewer HIP workgroups accelerate only part of each feed",
                "Speed change vs 60 groups · 666 paired feeds per row · The full feed includes stalls and logits readback", out)


def maya_row_budget():
    from maya_row_budget import budgets
    data = sorted(budgets(), key=lambda r: r["name"].split()[1])
    out = legend([("Effective ms", BLUE), ("25 tok/s", ORANGE), ("30 tok/s target", GREEN), ("50 tok/s stretch", MUTED)], 20, 78)
    for i, row in enumerate(data):
        y = 104 + 24*i
        out += [text(20, y+4, row["name"], 13),
                f'<rect x="145" y="{y-6}" width="{13*row["actual"]:.2f}" height="12" fill="{BLUE}"/>',
                text(154 + 13*row["actual"], y+4, f'{row["actual"]:.2f}', 12)]
        for field, color in (("target25", ORANGE), ("target30", GREEN), ("target50", MUTED)):
            x = 145 + 13*row[field]
            out.append(f'<path d="M{x:.2f},{y-9}v18" stroke="{color}" stroke-width="4"/>')
    return page(860, y+25, "Radeon VII · Decode time per verified row",
                "Lower is faster · Markers assume unchanged rows per generated token · Includes failed sessions", out)


def maya_direct():
    import csv
    with open(os.path.join(DATA, "maya-direct.csv"), newline="") as src:
        data = list(csv.DictReader(src))
    metrics = [("aggregate_pct", "Full feed", BLUE), ("device_median_pct", "Device", GREEN),
               ("control_first_pct", "Control first", ORANGE), ("control_last_pct", "Control last", RED)]
    out = []
    for j, (field, label, color) in enumerate(metrics):
        x = 186 + j*188
        extent = max(0.1, max(abs(float(r[field])) for r in data))
        out += [text(x, 82, label, 13, color, "middle", "600"),
                text(x, 100, f"±{extent:.2f}%", 11, MUTED, "middle"),
                f'<path d="M{x},111v220" stroke="{GRID}"/>']
        for i, row in enumerate(data):
            y = 124 + 32*i
            if j == 0:
                out.append(text(20, y+4, "All" if row["width"] == "0" else "Width " + row["width"], 13))
            value = float(row[field])
            span = 64*value/extent
            out += [f'<rect x="{x + min(0, span):.2f}" y="{y-7}" width="{abs(span):.2f}" height="14" fill="{color}"/>',
                    text(x + (-5 if span >= 0 else 5), y+4, f"{value:+.3f}%", 12,
                         INK, "end" if span >= 0 else "start")]
    return page(860, 344, "Mapped reads on Radeon VII · Change in speed by verification width",
                "Right is faster · Separate scales · Full feed uses totals, other columns use paired medians", out)


def maya_turns():
    import csv
    from maya_resume import summaries
    turns = {}
    counts = collections.Counter()
    with open(os.path.join(DATA, "maya-resume.csv")) as f:
        for q in csv.DictReader(f):
            counts[q["run"], q["task"], q["arm"], int(q["turn"])] += 1
    with open(os.path.join(DATA, "maya-turns.csv")) as f:
        for q in csv.DictReader(f):
            key = q["run"], q["task"], q["arm"], int(q["turn"])
            steps = int(q["steps"])
            cap = 6 if q["task"] == "A1" else 10
            if (key in turns or not 1 <= steps <= cap or counts.pop(key) != steps
                    or (q["finish"] == "tool_calls" and steps != cap)):
                raise ValueError(f"invalid turn {key}")
            turns[key] = steps, q["finish"]
    if counts:
        raise ValueError("unaccounted requests")
    out = legend([("Final response", BLUE), ("Tool call at step limit", RED), ("Token limit", ORANGE)], 20, 78)
    data = sorted(summaries(), key=lambda r: (r["task"], int(r["run"])))
    for j in range(5):
        out.append(text(222+132*j, 105, f"Turn {j+1}", 13, INK, "middle"))
    for i, r in enumerate(data):
        y = 124 + i*24
        out.append(text(20, y+5, "{task}   {run} / {arm}".format(**r), 13))
        for j in range(4 if r["task"] == "A1" else 5):
            n, finish = turns.pop((r["run"], r["task"], r["arm"], j+1))
            color = dict(stop=BLUE, tool_calls=RED, length=ORANGE)[finish]
            x = 170 + 132*j
            out += [f'<rect x="{x}" y="{y-7}" width="{8*n}" height="14" fill="{color}"/>',
                    text(x+8*n+6, y+5, str(n), 13)]
    if turns:
        raise ValueError("extra turns")
    return page(860, y+25, "Live tools · Requests per turn and how the turn ended",
                "A1 general agent · 6 requests per turn at most    |    B1 coding · 10 at most    |    Final answers can contain errors", out)


def maya_jobs():
    import csv
    with open(os.path.join(DATA, "maya-jobs.csv"), newline="") as src:
        data = [r for r in csv.DictReader(src) if r["width"] == "0"]
    metrics = [("aggregate_pct", "Full feed", BLUE), ("cpu_median_pct", "CPU", GREEN),
               ("control_first_pct", "Control first", ORANGE), ("control_last_pct", "Control last", RED)]
    out = []
    peak = max(abs(float(r[k])) for r in data for k, _, _ in metrics)
    for j, (field, label, color) in enumerate(metrics):
        x = 186 + j*188
        out += [text(x, 82, label, 13, color, "middle", "600"),
                f'<path d="M{x},94v131" stroke="{GRID}"/>']
        for i, row in enumerate(data):
            y = 110 + 32*i
            if j == 0:
                out.append(text(20, y+4, row["job_rows"] + " rows", 13))
            value = float(row[field])
            span = 72*value/peak
            out += [f'<rect x="{x + min(0, span):.2f}" y="{y-7}" width="{abs(span):.2f}" height="14" fill="{color}"/>',
                    text(x + (-5 if span >= 0 else 5), y+4, f"{value:+.3f}%", 12,
                         INK, "end" if span >= 0 else "start")]
    return page(860, 240, "CPU scheduling · Speed change against 64 rows per job",
                "Right is faster · 666 paired feeds per row · Full feed uses totals, other columns use paired medians", out)


def maya_turn_rates():
    """Aggregate within a turn using the same numerator and timing as the live table."""
    from maya_resume import measure, requests, sessions
    groups = requests()
    out = legend([("Below 20", MUTED), ("20 to <25", BLUE), ("25 or above", GREEN)], 22, 79)
    for i in range(5):
        out.append(text(242 + i*105, 113, f"Turn {i+1}", 13, MUTED, "middle"))
    out.append(text(782, 113, "Session", 13, INK, "middle", "600"))
    y = 124
    for r in sorted(sessions(), key=lambda s: s["task"]):
        if r["status"] != "pass":
            continue
        key = r["run"], r["task"], r["arm"]
        rows = groups[key]
        y += 14
        out += [text(22, y+18, f'{r["task"]}  ·  {r["run"]} {r["arm"]}', 14, weight="600"),
                text(22, y+39, f'{r["wall"]:.1f} s total', 12, MUTED)]
        cells = [[q for q in rows if q["turn"] == turn] for turn in range(1, 6)] + [rows]
        for i, cell in enumerate(cells):
            if not cell:
                continue
            x = 242 + i*105 + (15 if i == 5 else 0)
            samples = [(n, n/v) for n, v in map(measure, cell) if n >= 32]
            wait = sum(q["ttft_ms"] for q in cell) / 1000
            rate = sum(n for n, t in samples) / sum(t for n, t in samples) if samples else 0
            color = GREEN if rate >= 25 else BLUE if rate >= 20 else MUTED
            out += [f'<rect x="{x-48}" y="{y}" width="96" height="51" rx="5" fill="{color}"/>',
                    text(x, y+20, f"{rate:.2f}" if samples else "n/a", 15, "#fff", "middle", "600"),
                    text(x, y+40, f"{wait:.1f} s", 12, "#fff", "middle")]
        y += 51
    out += [text(22, y+31, "Top number: decode tok/s for requests ≥32 tokens. Lower number: sum of first-token waits across all requests.", 13),
            text(22, y+53, "A1 has four turns. B1 has five. Session rates weight by decode time. Task time excludes server startup.", 13, MUTED)]
    return page(860, y+74, "DeepSeek 1214  ·  Does every turn reach 20 tok/s?",
                "A1 general agent · B1 coding · Maya-XS on Radeon VII · Verified sessions only · Colors show speed", out)


def maya_energy():
    from pathlib import Path
    from maya_power import turns
    from maya_resume import sessions

    outcomes = {(r["run"], r["task"], r["arm"]): r["status"] for r in sessions()}

    data = []
    for windows in sorted(Path(DATA).glob("maya-power-*-requests.csv")):
        path = windows.with_name(windows.name.replace("-requests.csv", ".csv"))
        _, _, run, task, arm = path.stem.split("-")
        for turn, tokens, watts, cost, wh in turns(path):
            label = f"{task.upper()} {run} {arm}  ·  Turn {turn}"
            color = BLUE if task == "a1" else GREEN
            if outcomes[run, task.upper(), arm] != "pass":
                label += " (failed run)"
                color = RED
            data.append((label, tokens, watts, cost, wh, color))
    body = [text(x, 81, s, 12, weight="600") for x, s in
            [(20, "Covered turns"), (222, "J/token after first token"), (534, "Tokens"),
             (630, "Mean W"), (730, "Request Wh")]]
    scale = 225 / max(d[3] for d in data)
    for i, (label, tokens, watts, cost, wh, color) in enumerate(data):
        y = 110 + i * 28
        body.extend([text(20, y, label, 13),
                     f'<rect x="222" y="{y-11}" width="{cost*scale:.1f}" height="12" rx="2" fill="{color}"/>',
                     text(460, y, f"{cost:.3f}", 13, weight="600"),
                     text(534, y, f"{tokens:,}", 13), text(630, y, f"{watts:.1f}", 13),
                     text(730, y, f"{wh:.3f}", 13)])
    return page(860, 110 + len(data)*28, "Radeon VII GPU energy by turn · DeepSeek V4.1 Flash 1214",
                "Tokens and mean power exclude the first token of each request. Wh includes the wait for it. Tool gaps excluded.", body)


def maya_dates():
    from maya_dates import read
    data = read()
    out = legend([("Correct year", GREEN), ("Previous year", RED), ("Year omitted", MUTED)], 22, 79)
    for i, label in enumerate(["Cold", *map(str, range(1214, 1222)), "Warm"]):
        out.append(text(212 + 65*i, 110, label, 13, MUTED, "middle"))
    for j, (arm, name) in enumerate([("left", "Staged · first"), ("mapped", "Mapped"), ("right", "Staged · repeat")]):
        y = 133+36*j
        out.append(text(22, y+5, name, 14, INK, "start", "600"))
        for i in range(10):
            r = data[10*j+i]
            color = {"2027": GREEN, "2026": RED}.get(r["year"], MUTED)
            x = 212 + 65*i
            out += [f'<rect x="{x-29}" y="{y-13}" width="58" height="27" rx="4" fill="{color}"/>',
                    text(x, y+5, r["year"], 13, "#fff", "middle", "600")]
    out.append(text(22, 244, "Cold and warm use temperature zero. The eight middle columns use temperature 0.6 and the indicated seed.", 13, MUTED))
    return page(860, 263, "January deadlines · Same meeting notes and tool history in every request",
                "The meeting was in December 2026. Each cell shows the year proposed for the four deadlines.", out)


def maya_stages():
    from maya_stages import DATA as directory, metrics, samples
    files = sorted(directory.glob("maya-stages-114-*.csv"))
    colors = [BLUE, "#7948aa", "#b45112", GREEN, "#667180", "#a9b5c3"]
    labels = ["Attention + entry", "Router + shared", "Transfer", "GPU experts", "CPU wait", "Finish"]
    out = legend(zip(labels, colors), 20, 84)
    for i, path in enumerate(files):
        task, arm = path.stem.split("-")[-2:]
        rows = list(samples(path))
        shares, _ = metrics(rows)
        x, y = 130, 102 + 58 * i
        out += [text(20, y + 15, f"{task.upper()} {arm}", 14, weight="600"),
                text(20, y + 33, f"{len(rows)} samples", 12, MUTED)]
        for share, color in zip(shares, colors):
            w = share * 7.2
            out.append(f'<rect x="{x}" y="{y}" width="{w}" height="38" fill="{color}"/>')
            if w > 55:
                out.append(text(x + w / 2, y + 24, f"{share:.1f}%", 13, "#fff", "middle", "600"))
            x += w
    return page(880, 105 + 58 * len(files), "DeepSeek V4.1 Flash 1214 · Sampled decode time on Radeon VII",
                "Share of summed layer intervals · Transfer includes host handoff · CPU work overlaps GPU execution", out)


def maya_public():
    from maya_public import results
    rows = list(results())
    out = [text(x, 82, label, 12, weight="600") for x, label in
           [(20, "Session"), (145, "Task"), (208, "OOM"), (270, "Turn 1"), (358, "Turn 2"), (446, "Turn 3"),
            (534, "Turn 4"), (622, "Turn 5"), (720, "Session tok/s"), (836, "GPU Wh")]]
    for i, row in enumerate(rows):
        y = 114 + i * 38
        valid = row["status"] == "pass"
        out.extend([text(20, y, f"{row['run']} {row['task']} {row['arm']}", 13),
                    text(145, y, "Passed" if valid else "Failed", 14, GREEN if valid else RED, weight="600"),
                    text(208, y, str(row["oom"]), 13, RED if row["oom"] else MUTED),
                    text(720, y, f"{row['rate']:.2f}", 14, weight="600"),
                    text(836, y, f"{row['wh']:.2f}", 14)])
        for j, rate in enumerate(row["rates"]):
            x = 270 + j * 88
            out.extend([text(x, y, f"{rate:.2f}", 13),
                        f'<rect x="{x}" y="{y+4}" width="{rate*2.35:.2f}" height="4" fill="{BLUE}"/>',
                        f'<path d="M{x+47} {y+1}v10" stroke="{INK}"/>'])
    return page(925, 105 + 38 * len(rows), "Maya 1.2.35 gfx906.1 · DeepSeek V4.1 Flash 1214 on Radeon VII",
                "One live session per row · Turn rates in tok/s · Marker at 20 · Session rate excludes requests below 32 tokens", out)


def strata_refills():
    with open(os.path.join(DATA, "strata-refill129.csv"), encoding="utf-8") as f:
        samples = list(csv.DictReader(f))
    expected = [(n, arm ^ (r & 1), r) for n in (1, 3) for r in range(8) for arm in (0, 1)]
    for row, key in zip(samples, expected, strict=True):
        if (tuple(int(row[k]) for k in ("streams", "event", "round")) != key or
                int(row["verified_slots"]) != 96 or
                not 0 < float(row["enqueue_ms"]) <= float(row["total_ms"]) < 1000):
            raise ValueError("Invalid refill batch")
    out = []
    for left, field, title, scale in [(20, "enqueue_ms", "Host enqueue", 270),
                                      (448, "total_ms", "Through completion", 24)]:
        out.append(text(left, 87, title, 14, weight="600"))
        for event, color, label in [(0, MUTED, "Host wait"), (1, BLUE, "HIP event")]:
            times = [float(r[field]) for r in samples if r["streams"] == "3" and
                     int(r["event"]) == event and int(r["round"]) >= 2]
            value = statistics.median(times)
            y = 104 + event*34
            out += [text(left, y+14, label, 13),
                    f'<rect x="{left+87}" y="{y}" width="{value*scale:.1f}" height="18" rx="3" fill="{color}"/>',
                    text(left+95+value*scale, y+14, f"{value:.3f} ms", 13, weight="600")]
    out.append(text(20, 190, "Separate scales. Total includes enqueue. All 3,072 slots matched across the one- and three-stream tests.", 13, MUTED))
    return page(860, 209, "Strata on Radeon VII · Expert cache refill with three streams",
                "96 MiB per batch · Median of six warm rounds · Alternating order · Synthetic copies, no model inference", out)


def layer_waits():
    from maya_layer_budget import waits
    data = [(waits("a1"), BLUE), (waits("b1"), GREEN)]
    out = [text(60, 83, "A1 general agent", 14, BLUE, weight="600"),
           text(240, 83, "B1 coding", 14, GREEN, weight="600")]
    top = 20 * (1 + int(max(max(v) for v, _ in data) // 20))
    for tick in range(0, top+1, 20):
        y = 282 - 175*tick/top
        out += [text(44, y+4, str(tick), 12, MUTED, "end"),
                f'<path d="M56 {y}H816" stroke="{GRID}"/>']
    for i in range(40):
        for arm, (v, color) in enumerate(data):
            h = 175*v[i]/top
            out.append(f'<rect x="{58+i*19+arm*8}" y="{282-h:.2f}" width="7" height="{h:.2f}" fill="{color}"/>')
        if i % 5 == 0 or i == 39:
            out.append(text(66+i*19, 303, str(i), 12, MUTED, "middle"))
    out.append(text(20, 331, "Layer index · Each bar averages wait per row over sampled decode windows. Samples mix window widths.", 13, MUTED))
    return page(860, 350, "DeepSeek 1214 · GPU wait for CPU results by layer (µs per row)",
                "Radeon VII · One session at a time · Trial 114, before the frequency cache · No concurrent requests", out)


def predicted_pulls():
    with open(os.path.join(DATA, "maya-predict.csv"), encoding="utf-8") as f:
        data = {r["method"]: r for r in csv.DictReader(f) if r["width"] == "1-6"}
    out = [text(20, 86, "Predictor", 14, weight="600"),
           text(240, 86, "Of issued guesses", 14, weight="600"),
           text(630, 86, "Issued", 14, anchor="end", weight="600"),
           text(830, 86, "All planned pulls hit", 14, anchor="end", weight="600")]
    cases = [("frequency32", "Frequency"), ("transition", "Previous layer"),
             ("combined", "Both"), ("gate1.5", "Both · score ≥1.5"), ("gate3.0", "Both · score ≥3")]
    for j, (key, name) in enumerate(cases):
        y = 116 + 34*j
        issued, used, hit, planned = [int(data[key][k]) for k in ("issued", "used", "on_plan", "planned")]
        out += [text(20, y, name, 14), text(630, y, f"{issued:,}", 14, anchor="end"),
                text(830, y, f"{100*hit/planned:.2f}%", 14, anchor="end")]
        x = 240
        for n, color in [(hit, GREEN), (used-hit, BLUE), (issued-used, MUTED)]:
            w = 292*n/issued
            out.append(f'<rect x="{x:.2f}" y="{y-16}" width="{w:.2f}" height="22" fill="{color}"/>')
            if w > 33:
                out.append(text(x+w/2, y, f"{100*n/issued:.0f}%", 12, "#fff", "middle"))
            x += w
    for x, name, color in [(20, "Planned GPU pull", GREEN), (250, "CPU expert", BLUE), (470, "Unused", MUTED)]:
        out.append(text(x, 297, name, 14, color, weight="600"))
    return page(860, 319, "Predicting the next layer · One nonresident expert per opportunity",
                "Offline · 1–6 rows · 69,147 layer windows · 159,708 planned pulls · No added transfers", out)


def retention_chart():
    from maya_retention import OUT, summary
    with OUT.open() as f:
        data = {method: p for method, h, p in summary(list(csv.DictReader(f)))}
    cases = [("prior", "Training frequency only"), ("rolling_order", "32 + 256 windows"),
             ("blend", "Learned eviction"), ("fixed_order", "Fixed point · trial 131"),
             ("blend_order", "Two-layer model + ties")]
    out = [text(20, 84, "Policy", 14, weight="600"),
           text(434, 84, "Change in PCIe traffic", 14, anchor="middle", weight="600"),
           text(810, 84, "MB/row", 14, anchor="end", weight="600")]
    zero = 528
    for j, (key, name) in enumerate(cases):
        y = 113 + 32*j
        value = data[key]
        change = 100*(value/data["lfu32"]-1)
        dx = 70*change
        color = BLUE if dx < 0 else ORANGE
        out += [text(20, y, name, 14),
                f'<rect x="{zero+min(dx,0):.2f}" y="{y-15}" width="{abs(dx):.2f}" height="19" fill="{color}"/>',
                text(zero+dx+(-8 if dx < 0 else 8), y, f"{change:+.2f}%", 13, INK,
                     "end" if dx < 0 else "start"), text(810, y, f"{value:.3f}", 14, anchor="end")]
    out += [f'<path d="M{zero} 92V253" stroke="{INK}"/>',
            text(20, 279, "Left of zero means fewer transferred bytes. The simulation excludes predictor runtime and measures no token speed.", 13, MUTED)]
    return page(860, 298, "Retaining experts in GPU memory · Simulated transfer volume",
                f"6,255 held-out rows · Same 767 slots · Reference: 32-window frequency at {data['lfu32']:.3f} MB/row", out)


def policy_chart():
    from maya_policy_replay import LAYERS_CSV, load, traffic
    rows = load(LAYERS_CSV)
    cases = [("rank131", "Rank 131"), ("recent", "Recent history only"),
             ("ties", "Vote on transfer ties"), ("victims", "Vote on eviction"),
             ("votes", "Vote on both"), ("rank131_even", "Redistribute slots"),
             ("votes_even", "Vote and redistribute")]
    base = [r for r in rows if r["policy"] == "rank131"]
    link = traffic(base)[1]
    out = [text(x, 84, label, 13, weight="600", anchor=anchor) for x, label, anchor in (
        (20, "Policy", "start"), (385, "PCIe change", "middle"), (615, "MB/row", "end"),
        (724, "CPU picks", "end"), (838, "Layers better", "end"))]
    zero = 354
    for j, (key, name) in enumerate(cases):
        y = 114 + j*32
        subset = sorted([r for r in rows if r["policy"] == key], key=lambda r: r["layer"])
        _, p, cpu = traffic(subset)
        delta = 100*(p/link - 1)
        wins = sum(r["pulls"] < b["pulls"] for r, b in zip(subset, base))
        color = BLUE if delta < 0 else ORANGE
        weight = "600" if key == "votes" else "normal"
        out.append(text(20, y, name, 14, weight=weight))
        if j:
            dx = delta * 42
            out += [f'<rect x="{zero+min(dx,0):.2f}" y="{y-15}" width="{abs(dx):.2f}" height="19" fill="{color}"/>',
                    text(zero+dx+(-6 if dx < 0 else 6), y, f"{delta:+.2f}%", 13, INK,
                         "end" if dx < 0 else "start")]
        else:
            out.append(text(zero+8, y, "Reference", 13, MUTED))
        for x, label in ((615, f'{p/subset[0]["rows"]/1e6:.3f}'), (724, f"{cpu:,}"),
                         (838, f"{wins} / 40" if j else "Reference")):
            out.append(text(x, y, label, 14, anchor="end", weight=weight))
    out += [f'<path d="M{zero} 92V315" stroke="{INK}"/>',
            text(20, 343, "Blue means fewer planned bytes. The last two policies move 56 slots between layers with the same format.", 13, MUTED),
            text(20, 363, "Layers better counts layers with fewer pulls. CPU picks include repeated uses. Physical traffic and speed remain open.", 13, MUTED)]
    return page(860, 383, "Maya-XS · Which streamed experts should stay in VRAM?",
                "6,255 held-out rows · Prompt and verification mixed · 767 dynamic slots · Same 5.45 GB · CPU replay", out)


def visible146_chart():
    from maya_visible146 import GROUPS, OUT, read_public
    with OUT.open(newline="") as src:
        marks = read_public(src)
    purple = "#8250df"
    out = legend([("First payload", purple), ("Additional wait until first text or tool call", BLUE)], 20, 85)
    out.append(text(839, 85, "Seconds from request start", 12, MUTED, "end"))
    offset = 0
    for j, (task, arm, n) in enumerate(GROUPS):
        group = marks[offset:offset+n]
        offset += n
        if arm != "solo":
            continue
        x = 20 + j * 421
        left = x + 34
        med1 = statistics.median(float(a) for a, b, c in group)
        med2 = statistics.median(float(b) for a, b, c in group)
        name = "A1 agent" if task == "A1" else "B1 coding"
        out += [text(x, 121, name, 15, weight="600"),
                text(x+398, 121, f"Medians {med1:.2f} s / {med2:.2f} s", 13, MUTED, "end"),
                text(x, 148, "Req.", 12, MUTED), text(x+398, 148, "Total", 12, MUTED, "end")]
        for tick in range(0, 151, 50):
            tx = left + 2*tick
            out += [text(tx, 148, str(tick), 11, MUTED, "middle"),
                    f'<path d="M{tx} 156V{156+20*n}" stroke="{GRID}"/>']
        for k, (first, later, _) in enumerate(group):
            y = 166 + 20*k
            a, b = 2*float(first), 2*float(later-first)
            out += [text(x+21, y+4, str(k+1), 12, MUTED, "end"),
                    f'<rect x="{left}" y="{y-5}" width="{a:.3f}" height="10" fill="{purple}"/>',
                    f'<rect x="{left+a:.3f}" y="{y-5}" width="{b:.3f}" height="10" fill="{BLUE}"/>',
                    text(x+398, y+4, f"{later:.2f}", 12, INK, "end")]
    out += [text(20, 565, "The first payload can contain reasoning. A tool-call fragment counts for the later mark.", 13, MUTED),
            text(20, 585, "Totals end at the first text or tool call. Neither mark establishes when the user saw a completed answer.", 13, MUTED)]
    return page(860, 605, "DeepSeek V4.1 Flash 1214 · How soon does the client get a response?",
                "Radeon VII · Rank 131 · Two passing sessions · All 36 requests in order, including short replies", out)


def task327_chart():
    with open(os.path.join(DATA, "maya-task327.csv"), encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    purple = "#8250df"
    out = legend([("To first payload", purple), ("After first payload", BLUE),
                  ("Between and outside requests", GREY)], 151, 81)
    for x, label in ((20, "Session"), (668, "GPU energy"), (756, "Mean"), (839, "Task time")):
        out.append(text(x, 109, label, 12, MUTED, "start" if x == 20 else "end", "600"))
    for n in range(0, 41, 10):
        x = 151+10.5*n
        out += [f'<path d="M{x} 115V286" stroke="{GRID}" stroke-dasharray="3 3"/>',
                text(x, 109, str(n), 12, MUTED, "middle")]
    for i, row in enumerate(table):
        y = 141+i*59
        label = "A1 agent" if row["task"] == "A1" else "B1 coding" if row["arm"] == "solo" else "B1 repeat"
        ok = row["quality"] == "pass"
        out += [text(20, y, label, 14, weight="600"),
                text(20, y+17, "Passed" if ok else "Failed rename", 12, GREEN if ok else RED)]
        x = 151
        for field, color in (("to_payload_wh", purple), ("after_payload_wh", BLUE), ("other_wh", GREY)):
            wh = float(row[field])
            width = wh*10.5
            out.append(f'<rect x="{x:.2f}" y="{y-11}" width="{width:.2f}" height="30" fill="{color}"/>')
            if width > 60:
                out.append(text(x+width/2, y+9, f"{wh:.2f}", 13, "#fff", "middle", "600"))
            x += width
        out += [text(668, y+9, f"{float(row['task_wh']):.2f} Wh", 14, INK, "end", "600"),
                text(756, y+9, f"{float(row['mean_gpu_w']):.1f} W", 13, INK, "end"),
                text(839, y+9, f"{float(row['task_s']):.1f} s", 13, INK, "end")]
    out.append(text(20, 309, "All tool steps and pauses included. The failed attempt counts toward energy spent. Model loading and host power are excluded.", 12, MUTED))
    return page(860, 328, "DeepSeek V4.1 Flash 1214 · GPU energy per attempt",
                "Radeon VII · One session at a time · Rank 131 · Watt-hours from task start to finish", out)


def stream144_chart():
    with open(os.path.join(DATA, "maya-stream144.csv"), encoding="utf-8") as f:
        valid = [r for r in csv.DictReader(f) if r["quality"] == "pass"]
    ttft = "#8250df"
    out = legend([("Time to first payload", ttft), ("After first payload", BLUE),
                  ("Short responses, gaps and margins", GREY)], 146, 83)
    x = lambda seconds: 145 + seconds * 0.7375
    for n in range(0, 801, 200):
        out += [f'<path d="M{x(n)} 101V173M{x(n)} 224V296" stroke="{GRID}"/>',
                text(x(n), 346, str(n) + " s", 12, MUTED, "middle")]
    for j, r in enumerate(valid):
        top = 117 + 123*j
        first = float(r["all_first_payload_s"])
        stream = float(r["timed_first_to_end_s"])
        task = float(r["task_s"])
        scenario = float(r["scenario30_task_s"])
        other = task - first - stream
        for i, t in enumerate((task, scenario)):
            y = top + i*36
            label = r["task"] + (" · observed" if i == 0 else " · if 30 tok/s")
            out += [text(20, y+5, label, 13, weight="600" if not i else "normal"),
                    text(837, y+5, f"{t:.1f} s", 14, INK if not i else MUTED, "end", "600")]
            start = 0
            for value, color in ((first, ttft), (t-first-other, BLUE), (other, GREY)):
                out.append(f'<rect x="{x(start):.2f}" y="{y-13}" width="{value*.7375:.2f}" height="26" fill="{color}"/>')
                if value > 100:
                    out.append(text(x(start+value/2), y+4, f"{value:.1f} s", 13, "#fff", "middle", "600"))
                start += value
        fraction = float(r["longest_three_first_s"])/first
        out.append(text(146, top+72, f"Three requests accounted for {fraction:.1%} of the initial waits. "
                        f"Reaching 30 tok/s alone would save {task-scenario:.1f} s.", 13, MUTED))
    out.append(text(20, 380, "The scenario holds token counts, initial waits, short responses and all other costs fixed. No energy projection.", 12, MUTED))
    return page(860, 402, "DeepSeek V4.1 Flash 1214 · How much task time could 30 tok/s save?",
                "Radeon VII · One session per task · Passing runs only · The second bar in each pair is hypothetical", out)


def ne143_chart():
    with open(os.path.join(DATA, "maya-ne143.csv"), encoding="utf-8") as f:
        rows143 = list(csv.DictReader(f))
    out = [text(x, 85, s, 13, weight="600", anchor="start" if x == 20 else "middle")
           for x, s in ((20, "Projection"), (209, "Capacity"), (393, "Vector registers"),
                        (595, "Code bytes"), (704, "Wait sites"), (799, "Spills"))]
    for i, (projection, fmt, rw, ps, pair) in enumerate((
            ("gate_up", "IQ1_S", "1", "1", "0"), ("down", "IQ1_S", "4", "1", "1"),
            ("down", "IQ2_XXS", "4", "0", "1"))):
        group = [r for r in rows143 if (r["projection"], r["format"], r["rw"], r["persistent"], r["pair"]) ==
                 (projection, fmt, rw, ps, pair) and r["rp"] == "1" and r["ahead"] == "0"]
        top = 120 + 107 * i
        out += [f'<path d="M20 {top-22}H840" stroke="{GRID}"/>',
                text(20, top+15, ("Gate + up" if not i else "Down"), 14, weight="600"),
                text(20, top+36, fmt, 13, MUTED)]
        ref = int(group[2]["vgpr_count"])
        for j, r in enumerate(reversed(group)):
            y = top + j*30
            regs = int(r["vgpr_count"])
            color = MUTED if not j else (BLUE if regs <= ref else RED)
            w = regs*3
            spill = int(r["vgpr_spill_count"]) + int(r["sgpr_spill_count"])
            out += [text(209, y, r["capacity"] if j else "4 · base", 13, MUTED if not j else INK, "middle"),
                    f'<rect x="270" y="{y-11}" width="{w}" height="12" rx="2" fill="{color}"/>',
                    text(279+w, y, str(regs), 13, color, weight="600"),
                    text(595, y, f'{int(r["code_bytes"]):,}', 13, anchor="middle"),
                    text(704, y, r["waits"], 13, anchor="middle"),
                    text(799, y, str(spill), 13, anchor="middle")]
    out += [text(20, 433, "Gray is the 4-entry control. Blue uses fewer registers and red uses more. All nine have zero spills.", 13, MUTED),
            text(20, 455, "Static compiler counts. Shorter code can remove branches that were already skipped at runtime.", 13, MUTED)]
    return page(860, 475, "DeepSeek V4.1 Flash 1214 · Expert kernels for short windows",
                "gfx906 · Wave64 · Persistent IQ1_S · Paired down projections · Hardware timing pending", out)


def maya_row_chart():
    with open(os.path.join(DATA, "maya-row162-loads.csv"), encoding="utf-8") as f:
        cells = {(int(r["region_bytes"]), r["layout"]): r for r in csv.DictReader(f)}
    out = legend([("Packed by block · 158", MUTED), ("Packed by row · 162", BLUE)], 20, 77)
    for i, size in enumerate((32, 64, 128)):
        y = 104 + i * 58
        out.append(text(20, y+14, f"{size} bytes", 13, weight="600"))
        for j, (layout, color) in enumerate((("block158", MUTED), ("row162", BLUE))):
            row = cells[size, layout]
            assert int(row["distinct_bytes"]) == 13440
            width = int(row["total"])
            out += [f'<rect x="114" y="{y+22*j-7}" width="{width}" height="16" rx="2" fill="{color}"/>',
                    text(122+width, y+22*j+6, str(width), 12, color, weight="600")]
    out.append(text(20, 287, "Both layouts read the same 13,440 distinct weight bytes. Cache hits and physical transfers remain unmeasured.", 12, MUTED))
    return page(860, 308, "DeepSeek 1214 · Address regions touched by output projection reads",
                "Address model · Two adjacent rows · Count each region once per weight instruction and loop iteration", out)


def maya_static_chart():
    with open(os.path.join(DATA, "maya-static171.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = [text(20, 85, "Fixed expert chosen by", 13, weight="600"),
           text(252, 85, "Planned PCIe MB per row", 13, weight="600"),
           text(626, 85, "Change with voting", 13, INK, "middle", "600")]
    for x, label in ((275, "Rank 131"), (392, "Voting"), (507, "All rows"), (634, "Width 1–6"), (766, "Width 7–16")):
        out.append(text(x, 109, label, 12, MUTED, "middle"))
    out.append(f'<path d="M20 121H840 M447 71V252" stroke="{GRID}"/>')
    for i, (name, label) in enumerate((("header", "Lowest initial index"),
                                       ("shipped", "Shipped profile"),
                                       ("prefix", "Earlier 1,815 windows"))):
        y = 148 + 42*i
        out.append(text(20, y, label, 14))
        for j, width in enumerate((None, "1-6", "7-16")):
            values = []
            for mode in ("rank131", "votes"):
                subset = [r for r in rows if r["profile"] == name and r["policy"] == mode
                          and (width is None or r["widths"] == width)]
                n = sum(int(r["rows"]) for r in subset if r["blob"] == "6912000")
                values.append(sum(int(r["pulls"])*int(r["blob"]) for r in subset) / (1e6*n))
            if j == 0:
                for x, v in zip((275, 392), values):
                    out.append(text(x, y, f"{v:.3f}", 14, INK, "middle"))
            pct = 100*(values[1]/values[0]-1)
            x = (507, 634, 766)[j]
            out.append(text(x, y, f"{pct:+.2f}%".replace("-", "−"), 14, BLUE if pct < 0 else RED, "middle", "600"))
    out.extend([f'<path d="M20 252H840" stroke="{GRID}"/>',
                text(20, 279, "Voting reduced planned traffic for widths 1–6 (5,601 rows) and increased it for widths 7–16 (654 rows).", 13),
                text(20, 301, "One fixed expert per layer · 767 dynamic slots · Prompt and decode combined · No hardware timing", 12, MUTED)])
    return page(860, 321, "DeepSeek V4.1 Flash 1214 · How the starting profile affects expert transfers",
                "Maya-XS · The same 6,255 rows in all six replays · Each percentage compares two policies within a profile", out)


def maya_admit_chart():
    def read(name):
        with open(os.path.join(DATA, name), encoding="utf-8") as f:
            return [r for r in csv.DictReader(f) if r.get("fold", "held") == "held"]

    data = read("maya-admit172.csv")
    controls = read("maya-policy-blocks.csv")
    profiles = read("maya-static171.csv")
    out = [text(20, 84, "Starting layout", 13, weight="600"),
           text(225, 84, "Width", 13, INK, "middle", "600"),
           text(665, 84, "Voting", 13, BLUE, "end", "600"),
           text(836, 84, "Voting + admission", 13, GREEN, "end", "600")]
    axis = lambda pct: 516 + pct*135
    for tick in (-1.5, -1, -0.5, 0, 0.5):
        x = axis(tick)
        out.extend([text(x, 84, f"{tick:g}%".replace("-", "−"), 12, MUTED, "middle"),
                    f'<path d="M{x} 98V333" stroke="{MUTED if tick == 0 else GRID}"/>'])
    for i, (name, label) in enumerate((("header", "Original slots"), ("shipped", "Shipped profile"),
                                       ("even", "Even slots"))):
        if name == "shipped":
            base = [r for r in profiles if r["profile"] == name and r["policy"] == "rank131"]
        else:
            base = [r for r in controls if r["policy"] == ("rank131_even" if name == "even" else "rank131")]
        out.append(f'<path d="M20 {99+78*i}H840" stroke="{GRID}"/>')
        for j, width in enumerate(("1-6", "7-16")):
            y = 124 + i*78 + j*35
            if not j:
                out.append(text(20, y+17, label, 14))
            out.append(text(225, y+4, width.replace("-", "–"), 13, INK, "middle"))

            def volume(rows):
                return sum(int(r["pulls"])*int(r["blob"]) for r in rows if r["widths"] == width)

            a, b = [100*(volume(r for r in data if r["profile"] == name and r["policy"] == policy)
                         / volume(base)-1) for policy in ("votes", "admit")]
            out.append(f'<path d="M{axis(a):.2f} {y}H{axis(b):.2f}" stroke="{GREY}" stroke-width="3"/>')
            for value, color, right in ((a, BLUE, 665), (b, GREEN, 836)):
                out.append(f'<circle cx="{axis(value):.2f}" cy="{y}" r="5" fill="{color}"/>')
                out.append(text(right, y+5, f"{value:+.3f}%".replace("-", "−"), 14, color, "end", "600"))
    out.extend([f'<path d="M20 333H840" stroke="{GRID}"/>',
                text(20, 357, "Negative values mean fewer planned bytes than rank 131 with the same slots and fixed experts.", 13),
                text(20, 379, "5,601 rows at widths 1–6 · 654 at widths 7–16 · Prompt and decode combined · CPU replay only", 12, MUTED)])
    return page(860, 400, "DeepSeek V4.1 Flash 1214 · Keeping a resident expert after a transfer",
                "Maya-XS · Change in planned PCIe traffic relative to rank 131 · The transfer is charged even if the cache stays unchanged", out)


def maya_groups176_chart():
    with open(os.path.join(DATA, "maya-ready169.csv"), encoding="utf-8") as f:
        counts = list(csv.DictReader(f))
    with open(os.path.join(DATA, "maya-reuse.csv"), encoding="utf-8") as f:
        cpu = [r for r in csv.DictReader(f) if r["scope"] == "held" and
               r["policy"] == "rank131" and r["lane"] == "cpu"]
    # The ready-queue table groups repeated rows in batches of eight. Only
    # equal counts let us interpret every entry here as a distinct expert.
    if not cpu or any(r["groups"] != r["passes8"] for r in cpu):
        raise ValueError("split entries cannot be counted as distinct experts")
    out = legend([("0 experts", GREY), ("1–3", "#9ac7f3"), ("4–6", BLUE), ("7 or more", "#6639a6")], 20, 84)
    out.extend([text(693, 84, "Layer visits", 12, MUTED, "end"), text(836, 84, "7 or more", 12, MUTED, "end")])
    for i, width in enumerate(range(1, 8)):
        subset = [r for r in counts if min(int(r["width"]), 7) == width]
        bins = [sum(int(r[k]) for r in subset for k in keys)
                for keys in (("empty",), ("one", "two", "three"), ("four_to_six",), ("seven_plus",))]
        n = sum(bins)
        y = 110 + i*35
        out.append(text(20, y+14, f"Width {width}" if width < 7 else "Width 7–16", 13))
        x = 122
        for value, color in zip(bins, (GREY, "#9ac7f3", BLUE, "#6639a6")):
            length = value*454/n
            if value:
                out.append(f'<rect x="{x:.2f}" y="{y}" width="{length:.2f}" height="19" fill="{color}"/>')
            x += length
        out.extend([text(693, y+14, f"{n:,}", 14, INK, "end"),
                    text(836, y+14, f"{100*bins[-1]/n:.1f}%", 14, "#6639a6", "end", "600")])
    out.extend([f'<path d="M20 356H840" stroke="{GRID}"/>',
                text(20, 380, "Width counts positions evaluated together. Each bar shows the distribution within that width.", 13),
                text(20, 402, "Rank 131 · 72,600 layer visits · Mixed prompt and generation · No measured GPU wait times in this archive", 12, MUTED)])
    return page(860, 423, "DeepSeek V4.1 Flash 1214 · How many different experts stay on the CPU?",
                "Maya-XS · Modeled work after transfers · Each expert counts once per layer visit, even when several rows use it", out)


def maya_reserve_chart():
    with open(os.path.join(DATA, "maya-reserve183.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = legend([("Planned PCIe bytes", BLUE), ("CPU expert assignments", ORANGE)], 20, 84)
    out.append(text(840, 84, "Increase vs. 0% reserved · Lower is better", 12, MUTED, "end"))
    for x, label in ((20, "Policy"), (154, "Fixed share"), (292, "Extra work"), (724, "Extra per row")):
        out.append(text(x, 118, label, 13, weight="600"))
    for i, (policy, label) in enumerate((("rank131", "Rank 131"), ("votes", "Voting"))):
        def total(pct, field):
            return sum(int(r[field]) for r in rows if r["policy"] == policy and int(r["reserve_pct"]) == pct)
        for j, pct in enumerate((25, 50)):
            y = 152 + 63 * (2*i+j)
            out += [text(20, y+5, label, 14), text(189, y+5, f"{pct}%", 14, anchor="middle", weight="600")]
            for key, dy, shade in (("pcie_bytes", -9, BLUE), ("cpu_picks", 10, ORANGE)):
                a, b = total(0, key), total(pct, key)
                delta = (b/a-1)*100
                if not 0 <= delta <= 7.5:
                    raise ValueError("update reserved slots chart scale")
                per = (b-a)/total(pct, "rows")
                extra = f"{per/1e6:+.2f} MB" if key == "pcie_bytes" else f"{per:+.2f} picks"
                out += [f'<rect x="292" y="{y+dy-6}" width="{45*delta:.2f}" height="13" rx="2" fill="{shade}"/>',
                        text(692, y+dy+5, f"{delta:+.2f}%", 13, anchor="end"),
                        text(834, y+dy+5, extra, 13, MUTED, "end")]
    out += [f'<path d="M20 247H840 M292 129V366" stroke="{GRID}"/>',
            text(20, 396, "6,255 rows · 767 slots shared by fixed and replaceable experts · Predicted work only", 13, MUTED)]
    return page(860, 414, "DeepSeek · Reserving slots for frequent experts",
                "Maya-XS · One recorded routing sequence · Mixed prompt and verification work · Fixed memory budget", out)


def maya_pair179_chart():
    bins = collections.defaultdict(collections.Counter)
    with open(os.path.join(DATA, "maya-pair179.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bins[min(7, int(r["width"]))].update({k: int(v) for k, v in r.items() if k != "down"})
    total = sum(bins.values(), collections.Counter())
    out = [text(20, 84, "Width", 13, weight="600"),
           text(109, 84, "Potential reduction in CPU jobs", 13, weight="600"),
           text(665, 84, "Qualifying visits", 13, INK, "end", "600"),
           text(837, 84, "Jobs avoided", 13, INK, "end", "600")]
    for pct in range(0, 31, 10):
        x = 110 + 10*pct
        out.extend([text(x, 105, f"{pct}%", 11, MUTED, "middle"),
                    f'<path d="M{x} 112V380" stroke="{GRID}" stroke-dasharray="3 4"/>'])
    for i, (label, r) in enumerate([(str(w) if w < 7 else "7–16", bins[w]) for w in range(1,8)]
                                   + [("All",total)]):
        y = 118 + 33*i + (8 if i == 7 else 0)
        share = 100*r["removed"]/r["original"]
        color = INK if i == 7 else BLUE
        length = 10*share
        out.extend([text(20, y+14, label, 14),
                    f'<rect x="110" y="{y}" width="{length:.2f}" height="18" rx="2" fill="{color}"/>',
                    text(122+length, y+14, f"{share:.1f}%", 13, color, "start", "600"),
                    text(665, y+14, f'{r["singleton_seven"]:,} / {r["visits"]:,}', 13, INK, "end"),
                    text(837, y+14, f'{r["removed"]:,}', 13, INK, "end")])
    out.extend([f'<path d="M20 346H840" stroke="{GRID}"/>',
                text(20, 406, "Assumes all qualifying experts are in RAM. The final expert keeps its original job size.", 13),
                text(20, 428, "Rank 131 replay · Prompt and generation combined · Input quantization excluded · No timing data", 12, MUTED)])
    return page(860, 446, "DeepSeek 1214 Maya-XS · Pairing CPU output bands",
                "Each eligible visit has at least seven distinct CPU experts, each used by exactly one position.", out)


def maya_sum_chart():
    groups = collections.defaultdict(list)
    with open(os.path.join(DATA, "maya-sum204-host.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ratio = int(r["fused_ns"])/int(r["control_ns"])
            groups[int(r["down_type"]), int(r["width"])].append(ratio)
            groups[0, 0].append(ratio)
    jobs = {}
    with open(os.path.join(DATA, "maya-sum204.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            jobs[r["down"], int(r["width"])] = (int(r["original"]), int(r["fused"]))
    jobs["All", 0] = tuple(map(sum, zip(*jobs.values())))
    out = [text(20, 84, "Down / width", 13, weight="600"),
           text(345, 84, "Paired CPU time change", 13, INK, "middle", "600"),
           text(654, 84, "Faster pairs", 13, INK, "end", "600"),
           text(838, 84, "Fewer down jobs¹", 13, INK, "end", "600")]
    for pct in range(-20, 11, 5):
        x = 420 + 11*pct
        out.extend([text(x, 105, f"{pct}%", 11, MUTED, "middle"),
                    f'<path d="M{x} 112V449" stroke="{MUTED if not pct else GRID}" stroke-dasharray="3 4"/>'])
    cases = [(td,label,t) for td,label in [(19,"IQ1_S"),(16,"IQ2_XXS")] for t in range(2,7)]
    for i, (td,label,t) in enumerate(cases+[(0,"All",0)]):
        vals = groups[td,t]
        delta = 100*(statistics.median(vals)-1)
        a,b = jobs[label,t]
        y = 116 + 29*i + 10*(i//5)
        color = INK if not t else BLUE if delta < 0 else RED
        end = 420 + 11*delta
        out.extend([text(20,y+13,f"{label} / {t}" if t else label,14),
                    f'<rect x="{min(420,end):.2f}" y="{y}" width="{abs(11*delta):.2f}" height="16" fill="{color}" rx="2"/>',
                    text(end+(-6 if delta<0 else 6), y+13, f"{delta:+.2f}%", 12, color,
                         "end" if delta<0 else "start", "600"),
                    text(654,y+13,f"{sum(v<1 for v in vals)} / {len(vals)}",13,INK,"end"),
                    text(838,y+13,f"{100*(1-b/a):.1f}%",13,INK,"end")])
    out.extend([f'<path d="M20 260H840M20 415H840" stroke="{GRID}"/>',
                text(20,473,"Left is faster. Median of three runs of 24 pairs per case. The team had 15 workers on 10 cores.",13),
                text(20,495,"¹ Separate rank 131 replay, eligible batches only. Each scheduled job now covers one or more experts.",12,MUTED)])
    return page(860,513,"DeepSeek 1214 Maya-XS · Combining expert outputs on CPU",
                "M1 Max · Synthetic weights with Maya and GGML kernels · One CPU call including its final sum",out)


def maya_ready_chart():
    with open(os.path.join(DATA, "maya-ready169.csv"), encoding="utf-8") as f:
        sums = collections.Counter()
        for r in csv.DictReader(f):
            sums.update({k: int(v) for k, v in r.items() if k != "down"})
    with open(os.path.join(DATA, "maya-queue169.csv"), encoding="utf-8") as f:
        held = list(csv.DictReader(f))
    out = [text(20, 84, "Replay · CPU entries per layer and window", 14, weight="600"),
           text(20, 106, f'{sums["layer_windows"]:,} layer-windows · Prompt and decode combined', 12, MUTED),
           f'<path d="M412 71V326" stroke="{GRID}"/>',
           text(437, 84, "Synthetic delay · Down bands finished", 14, weight="600"),
           text(437, 106, "One producer held back · 15 workers", 12, MUTED)]
    bins = (("0", "empty"), ("1", "one"), ("2", "two"), ("3", "three"),
            ("4–6", "four_to_six"), ("7+", "seven_plus"))
    for i, (label, key) in enumerate(bins):
        y = 138 + 32*i
        x = sums[key]/30000*234
        color = MUTED if i < 2 else BLUE
        out += [text(20, y, label, 13, weight="600"),
                f'<rect x="64" y="{y-13}" width="{x:.2f}" height="16" rx="2" fill="{color}"/>',
                text(73+x, y, f"{sums[key]:,}", 13, color, weight="600")]
    out += legend([("Control", MUTED), ("Ready queue", BLUE)], 437, 132)
    for i, r in enumerate(held):
        y = 157 + 35*i
        out.append(text(437, y+5, f'Held {int(r["held_index"])+1} of {r["entries"]}', 12, weight="600"))
        for j, (field, color) in enumerate((("control_bands", MUTED), ("ready_bands", BLUE))):
            value = int(r[field])
            x = value*.62
            out += [f'<rect x="529" y="{y-12+13*j}" width="{x:.2f}" height="10" rx="2" fill="{color}"/>',
                    text(535+x, y-3+13*j, str(value), 12, color, weight="600")]
    pct = sums["eligible_batches"]/sums["layer_windows"]*100
    out += [text(20, 326, f'{sums["eligible_batches"]:,} have two or more entries ({pct:.1f}%).', 12, BLUE, weight="600"),
            f'<path d="M20 343H840" stroke="{GRID}"/>',
            text(20, 368, "A band covers 64 output rows. The right panel counts work finished before the delayed producer resumes.", 12),
            text(20, 389, "The replay gives batch sizes only. The frequency and duration of real stalls are unknown.", 12, MUTED)]
    return page(860, 408, "DeepSeek 1214 · Can a free CPU worker start the next ready expert?",
                "Maya-XS · Rank 131 placement replay and a separate scheduling test · No throughput measurements", out)


def maya_query_chart():
    with open(os.path.join(DATA, "maya-row165-loads.csv"), encoding="utf-8") as f:
        rows64 = [r for r in csv.DictReader(f) if r["region_bytes"] == "64"]
    with open(os.path.join(DATA, "maya-row165.csv"), encoding="utf-8") as f:
        stats = {(int(r["columns"]), r["variant"]): r for r in csv.DictReader(f) if r["kernel"] == "lanes8"}
    assert [r["layout"] for r in rows64] == ["block158", "row165"]
    fields = [("low", "Low bits", BLUE), ("high", "High bits", "#6639ba"),
              ("scales", "Scales", GREEN), ("factors", "Factors", MUTED)]
    out = legend([(label, color) for _, label, color in fields], 20, 79)
    out.append(text(825, 79, "64-byte regions touched", 12, MUTED, "end"))
    for i, row in enumerate(rows64):
        x, y = 124, 92 + i*35
        out.append(text(20, y+17, ("Block 158", "Row 165")[i], 13, weight="600"))
        for field, _, color in fields:
            w = int(row[field]) * .27
            out += [f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="25" fill="{color}"/>',
                    text(x+w/2, y+17, row[field], 12, "#ffffff", "middle", "600")]
            x += w
        assert int(row["distinct_bytes"]) == 67200
        out.append(text(x+10, y+17, f'{int(row["total"]):,}', 13, weight="600"))
    out += [text(20, 178, "Both read 67,200 distinct bytes over 64 rows. Each field and wave step counts separately.", 12, MUTED),
            f'<path d="M20 194H838" stroke="{GRID}"/>',
            text(20, 218, "Compiled kernels · 8 lanes per row · Block 158 to row 165", 14, weight="600")]
    cols = ((71, "Columns"), (231, "Vector registers"), (409, "Load sites"),
            (586, "VM wait sites"), (758, "Code bytes"))
    for x, label in cols:
        out.append(text(x, 245, label, 12, MUTED, "middle", "600"))
    for i, t in enumerate((1, 2, 3, 4, 6)):
        y = 268 + 23*i
        out.append(text(cols[0][0], y, str(t), 13, INK, "middle"))
        for (x, _), key in zip(cols[1:], ("vgpr_count", "loads", "vm_waits", "code_bytes")):
            a, b = [int(stats[t, r["layout"]][key]) for r in rows64]
            color = BLUE if b < a else RED if b > a else MUTED
            out.append(text(x, y, f"{a:,} to {b:,}", 13, color, "middle", "600" if b != a else "normal"))
    out += [text(20, 393, "Blue marks a decrease and red an increase. Five columns use the six-column kernel.", 12, MUTED),
            text(20, 413, "The address model and compiler counts cannot predict cache hits, latency or power.", 12, MUTED)]
    return page(860, 432, "DeepSeek 1214 · Query projection reads across 1,050-byte rows",
                "gfx906 · Same Q6_K codes and arithmetic · Modeled addresses and static instructions", out)


def maya_capacity_chart():
    from maya_capacity215 import DATA as trial_data, cap, load, summary
    names = {"dev1": "605", "dev2": "1,210", "held": "1,815"}
    predictors = {"rank131": "Rank131", "votes": "Voting"}
    out = [text(x, 81, s, 12, INK, anchor, "600") for x, s, anchor in (
        (20, "Prefix", "start"), (90, "Predictor", "start"), (281, "Layers 0–19", "middle"),
        (525, "Layers 20–39", "middle"), (726, "Net PCIe", "end"), (854, "CPU picks", "end"))]
    center, scale = 403, 78
    for i, (name, policy, n, halves, ref, trial) in enumerate(summary(load(cap.COUNTS), load(trial_data))):
        y = 104 + 32*i
        if i in (2, 4):
            out.append(f'<path d="M20 {y-16}h834" stroke="{GRID}"/>')
        out += [text(20, y+4, names[name]), text(90, y+4, predictors[policy]),
                text(726, y+4, f"{100*(trial[1]/ref[1]-1):+.3f}%", 12, INK, "end", "600"),
                text(854, y+4, f"{trial[2]-ref[2]:+d}", 12, INK, "end")]
        for delta, color in zip(halves, (BLUE, ORANGE)):
            value = delta/n/1e6
            width = abs(value)*scale
            assert 0 < width < 194
            x = center - width if delta < 0 else center
            out += [f'<rect x="{x:.2f}" y="{y-8}" width="{width:.2f}" height="16" fill="{color}"/>',
                    text(center+value*scale+(-6 if delta < 0 else 6), y+4, f"{value:+.2f}", 12,
                         INK, "end" if delta < 0 else "start")]
    out += [f'<path d="M{center} 89v190" stroke="{GRID}"/>',
            text(20, 299, "Prefix counts training windows. CPU picks count extra expert assignments over each evaluation interval.", 12, MUTED)]
    return page(880, 318, "DeepSeek V4.1 Flash 1214 · Moving expert slots between formats",
                "Route replay · Change in planned PCIe MB per input row at the same memory limit · No device timing", out)


def maya_look_chart():
    from maya_look220 import load, ratios, summaries
    labels = {"row": "Row votes", "recent": "Recent counts", "past_pulls": "Add pull history",
              "support": "Support ≥ 1.5", "strict": "Support ≥ 2", "joint": "Joint filter"}
    held = [(key, r) for f, key, r in summaries(load()) if f == "held"]
    out = [text(x, 81, s, 12, INK, anchor, "600") for x, s, anchor in (
        (20, "Method", "start"), (186, "Guesses", "end"), (220, "Precision", "start"),
        (457, "Coverage", "start"), (747, "Extra PCIe", "end"), (858, "Split saved", "end"))]
    for i, (key, r) in enumerate(held):
        y = 105 + i*31 + (7 if i >= 3 else 0)
        _, prec, cov, extra, saved, _ = ratios(r)
        out += [text(20, y+4, labels[key]), text(186, y+4, f"{r['issued']:,}", 12, INK, "end"),
                text(747, y+4, f"{extra:+.2%}", 12, INK, "end"), text(858, y+4, f"{saved:.3%}", 12, INK, "end")]
        for val, x, color in [(prec, 220, BLUE), (cov, 457, ORANGE)]:
            w = 195*val
            out += [f'<rect x="{x}" y="{y-7}" width="{w:.2f}" height="14" rx="2" fill="{color}"/>',
                    text(x+w+6, y+4, f"{val:.2%}", 12, INK)]
    out += [f'<path d="M20 183h838" stroke="{GRID}"/>',
            text(20, 302, "Precision counts correct guesses. Coverage counts planned pulls anticipated. Extra traffic includes unused guesses.", 12, MUTED)]
    return page(880, 320, "DeepSeek V4.1 Flash 1214 · Predicting the next layer’s transfers",
                "Widths 1–6 · 161,389 planned pulls · Fixed assignments · Split savings assume free overlap · No device timing", out)


def maya_budget_chart():
    from maya_budget289 import load, summaries
    data = {r["policy"]:r for r in summaries(load()) if r["fold"]=="held"}
    labels = [("fixed_pages","Largest prefix"), ("cap256","256 µs cap"), ("vote256","Cap + support"),
              ("vote1pct","Cap + support, 1% budget"), ("adaptive","Adaptive length"),
              ("adaptive1pct","Adaptive, 1% budget")]
    out = [text(20,88,"Early transfer rule",14,weight="600"), text(251,88,"Split time saved",14,BLUE,weight="600"),
           text(558,88,"Extra PCIe traffic",14,weight="600")]
    for j,(name,label) in enumerate(labels):
        y = 116 + 34*j
        r = data[name]
        saved,extra = 100*r["saved_us"]/r["base_us"],100*r["wasted_bytes"]/r["planned_bytes"]
        out += [text(20,y,label,14),
                f'<rect x="251" y="{y-11}" width="{saved*265:.1f}" height="12" rx="2" fill="{BLUE}"/>',
                text(509,y,f"{saved:.3f}%",14,BLUE,"end","600"),
                f'<rect x="558" y="{y-11}" width="{extra*19:.1f}" height="12" rx="2" fill="{MUTED}"/>',
                text(834,y,f"{extra:.2f}%",14,INK,"end","600")]
    ideal = 100*data["oracle"]["saved_us"]/data["oracle"]["base_us"]
    r = data["fixed_pages"]
    limit = 100*(1-r["floor_us"]/r["base_us"])
    out += [f'<path d="M20 305 H836" stroke="{GRID}"/>',
            text(20,329,"Upper bounds on time saved with fixed assignments",14,weight="600"),
            text(20,353,f"One perfect prediction per layer when time allows   {ideal:.3f}%",14),
            text(496,353,f"All link time removed   {limit:.3f}%",14)]
    return page(858,375,"DeepSeek XS · Time saved and extra PCIe traffic with fixed assignments",
                "Simulation · final interval · widths 1–6 · 70,920 visits · prediction and submission overhead excluded",out)


def maya_forecast_chart():
    from maya_forecast288 import load, audit
    raw = load()
    panels = audit(raw)
    out = legend([("Faster adjacent control",MUTED),("Skip empty sets and score only experts with votes",BLUE)],20,78)
    y = lambda us: 295-200*(us-0.9)
    for i in range(10,19,2):
        py = y(i/10)
        out += [text(45,py+4,f"{i/10:.1f}",12,MUTED,"end"), f'<path d="M56 {py:.1f}H850" stroke="{GRID}"/>']
    for panel,(label,stats) in enumerate(zip(("Development 1","Development 2","Final interval"),panels)):
        x0 = 81 + 272*panel
        out.append(text(x0+100,104,label,14,weight="600",anchor="middle"))
        for r in (r for r in raw if r["fold"]==stats["fold"]):
            x = x0+25*(r["bracket"]-1)
            unit = 1000*r["passes"]*r["proposals"]
            top = y(min(r["before_ns"],r["after_ns"])/unit)
            bottom = y(r["candidate_ns"]/unit)
            out += [f'<path d="M{x} {top:.2f}V{bottom:.2f}" stroke="{GREY}" stroke-width="2"/>',
                    f'<circle cx="{x}" cy="{top:.2f}" r="4" fill="{MUTED}"/>',
                    f'<circle cx="{x}" cy="{bottom:.2f}" r="4" fill="{BLUE}"/>',
                    text(x,307,str(r["bracket"]),11,MUTED,"middle")]
        out += [text(x0+100,331,f"Median {stats['candidate_us_per_proposal']} µs",14,BLUE,"middle","600"),
                text(x0+100,351,f"{stats['proposals']:,} proposals per pass",12,MUTED,"middle")]
    out += [f'<path d="M20 367 H850" stroke="{GRID}"/>',
            text(20,390,"Includes updates to all 39 histories. Run spread exceeds 3% in every interval. No GPU work or transfers.",13)]
    return page(870,409,"DeepSeek XS · CPU time to predict the next expert",
                "Apple M1 Max · microseconds per proposal · eight passes per point · nine paired comparisons in each interval",out)


def maya_lead_chart():
    from maya_lead280 import load, summaries
    data = {p: r for f, p, r in summaries(load()) if f == "held"}
    rules = [("fixed_matrix", "Same split, matrices"), ("fixed_pages", "Same split, 4 KiB"),
             ("always", "Whole expert, any gap"), ("wait400", "Whole expert, ≥400 µs"),
             ("scratch400", "Same gap, scratch only"), ("matrix", "Replan, matrices"),
             ("pages", "Replan, 4 KiB"), ("supported", "Replan, 4 KiB + filter")]
    out = [text(x, 81, s, 12, INK, a, "600") for x, s, a in (
        (20, "Early transfer", "start"), (224, "Split time", "start"),
        (478, "PCIe bytes", "start"), (731, "Copies", "end"), (898, "Picks changing device", "end"))]
    zero = 354
    out += [f'<path d="M{zero} 90V356" stroke="{GREY}"/>']
    for i, (policy, label) in enumerate(rules):
        y = 106 + i*32 + 9*(i>=2) + 9*(i>=5)
        if i in (2, 5):
            out.append(f'<path d="M20 {y-20}h878" stroke="{GRID}"/>')
        row = data[policy]
        split, traffic = [row[k]/data["rank131"][k]-1 for k in ("split_us", "bytes")]
        x = zero+5500*split
        fill = BLUE if split < 0 else RED
        w = 890*traffic
        out += [text(20, y+4, label), text(731, y+4, f"{row['issued']:,}", 12, INK, "end"),
                text(898, y+4, f"{row['to_cpu']+row['to_gpu']:,}", 12, INK, "end"),
                f'<rect x="{min(x, zero):.2f}" y="{y-7}" width="{abs(x-zero):.2f}" height="14" rx="2" fill="{fill}"/>',
                text(x+(-6 if split<0 else 6), y+4, f"{split:+.2%}", 12, INK, "end" if split<0 else "start"),
                f'<rect x="478" y="{y-7}" width="{w:.2f}" height="14" rx="2" fill="{ORANGE}"/>',
                text(484+w, y+4, f"{traffic:+.2%}")]
    out += [text(20, 380, "Blue bars mark a shorter CPU and transfer phase. Unused copies count toward traffic. Device changes need live quality checks.", 12, MUTED)]
    return page(918, 396, "DeepSeek V4.1 Flash 1214 · Can a copy fit before the next layer?",
                "Modeled change from Rank131 · One sequence · 70,920 layer visits at widths 1–6 · No measured GPU speed or energy", out)


def maya_room_chart():
    from maya_room219 import DATA as measurements, envelope, reductions, reference
    bounds = {n: (-hi[-1]/base[-1], -lo[-1]/base[-1]) for n, base, lo, hi in envelope(reference(measurements))}
    out = [text(x, 81, s, 12, INK, anchor, "600") for x, s, anchor in (
        (20, "Ring slots", "start"), (140, "Modeled split savings", "start"),
        (555, "Batch count", "end"), (607, "Changed FP32 values out of 6,656", "start"))]
    for i, row in enumerate(reductions()):
        n, y = row['slots'], 105 + i*30
        out += [text(20, y+4, str(n) if i else "52 (control)", 12, INK, weight="600"),
                text(555, y+4, str(row["batches"]), 12, INK, "end")]
        if i:
            low, high = bounds[n]
            a, b = 140 + 8800*low, 140 + 8800*high
            out += [f'<path d="M{a:.2f} {y}H{b:.2f}" stroke="{BLUE}" stroke-width="4"/>',
                    text(a-7, y+4, f"{low:.2%}", 12, INK, "end"),
                    text(b+7, y+4, f"{high:.2%}", 12)]
            out += [f'<circle cx="{x:.2f}" cy="{y}" r="4" fill="{BLUE}"/>' for x in (a, b)]
        else:
            out.append(text(140, y+4, "Reference", 12, MUTED))
        width = row['fp32_changed']*.29
        out += [f'<rect x="607" y="{y-7}" width="{width:.2f}" height="14" rx="2" fill="{ORANGE}"/>',
                text(615+width, y+4, str(row['fp32_changed']), 12, INK, weight="600")]
    out += [text(20, 319, "Left uses the 6,255-row routing replay. Right uses one synthetic 312-expert prompt layer with 32 input seeds.", 12, MUTED)]
    return page(880, 337, "DeepSeek V4.1 Flash 1214 · Smaller prompt buffers change the order of sums",
                "Possible cache savings at startup and a separate CPU arithmetic check · No device timing or task quality score", out)


def maya_ring_chart():
    from maya_ring217 import groups, load
    arms = next(a for f, m, a in groups(load()) if f == "held" and m == "guarded")
    ref = arms["control"]
    labels = [("first", "Save first eviction"), ("last", "Save last eviction"), ("rank", "Keep higher score"),
              ("direct40", "40 direct slots"), ("direct52", "52 direct slots")]
    out = [text(x, 81, s, 12, INK, anchor, "600") for x, s, anchor in (
        (20, "Use of spare space", "start"), (179, "PCIe bytes saved", "start"),
        (430, "Split cost saved", "start"), (742, "Fewer CPU picks", "end"), (856, "Extra HBM", "end"))]
    for i, (policy, label) in enumerate(labels):
        y = 104 + i*34 + (8 if i >= 3 else 0)
        a = arms[policy]
        out += [text(20, y+4, label), text(742, y+4, f"{ref['cpu']-a['cpu']:,}", 12, INK, "end"),
                text(856, y+4, f"{a['extra_hbm']/1e9:,.1f} GB", 12, INK, "end")]
        for field, x, color in (("link", 179, BLUE), ("split", 430, GREEN)):
            saved = 1 - a[field]/ref[field]
            assert 0 < saved < .05
            width = 3650*saved
            out += [f'<rect x="{x}" y="{y-8}" width="{width:.2f}" height="16" rx="2" fill="{color}"/>',
                    text(x+width+6, y+4, f"{saved:.3%}", 12, INK, weight="600")]
    out += [f'<path d="M20 193h836" stroke="{GRID}"/>',
            text(20, 281, "Both bars use the same scale. The split model omits swap traffic, synchronization and prompt costs.", 12, MUTED)]
    return page(880, 300, "DeepSeek V4.1 Flash 1214 · Trading prompt storage for expert reuse",
                "6,255 mixed replay rows · Extra slots at widths 2–6 only · Savings against Rank131 · No device timing", out)


def maya_halves_chart():
    with open(os.path.join(DATA, "maya-halves159.csv"), encoding="utf-8") as f:
        cells = {(r["stage"], r["session"]): r for r in csv.DictReader(f)
                 if r["subset"] == "all" and r["comparison"] == "matched"}
    out = legend([("Layers 0–19", BLUE), ("Layers 20–39", MUTED)], 20, 77)
    for x, stage, label, maximum in [(20, "wait", "Final CPU wait", 120), (449, "transfer", "Transfer interval", 2400)]:
        out.append(text(x, 109, label + " · µs", 14, weight="600"))
        start, span = x + 37, 286
        for i in range(4):
            px = start + i * span / 3
            out += [f'<path d="M{px:.1f} 138V267" stroke="{GRID}"/>',
                    text(px, 131, f"{i*maximum//3:,}", 11, MUTED, "middle")]
        for j, session in enumerate(("A1", "B1")):
            row = cells[stage, session]
            y = 144 + j * 69
            out.append(text(x, y + 24, session, 12, weight="600"))
            for k, (side, color) in enumerate((("early", BLUE), ("late", MUTED))):
                value = float(row[side + "_mean_us"])
                end = span * value / maximum
                assert 0 < end <= span
                out += [f'<rect x="{start}" y="{y+24*k}" width="{end:.2f}" height="18" rx="2" fill="{color}"/>',
                        text(start + end + 6, y + 24*k + 13, f"{value:,.1f}", 12, color, weight="600")]
    out.append(text(20, 293, "Mean per sampled layer and verification window. Each panel starts at zero and has its own scale.", 12, MUTED))
    return page(860, 313, "DeepSeek 1214 on Radeon VII · Early and late layers at the same mix of widths",
                "Experiment 114 · One session per task · Widths 1–6 · A1 agent, 846 samples · B1 coding, 1,319 samples", out)


def maya_resident_chart():
    with open(os.path.join(DATA,"maya-bounds209.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = [text(20,88,"Task / rows",13,weight="600"),text(151,88,"Share of sampled decode time",13,weight="600"),
           text(694,88,"Experts",13,INK,"end","600"),text(839,88,"Expanded¹",13,INK,"end","600")]
    for v in range(0,16,3):
        x = 151+30*v
        out.extend([text(x,111,f"{v}%",11,MUTED,"middle"),
                    f'<path d="M{x} 119V319" stroke="{GRID}" stroke-dasharray="3 4"/>'])
    for i, band in enumerate(("4-6","2-6")):
        for j,r in enumerate(row for row in rows if row["width"]==band):
            y = 131 + i*107 + j*44
            a,b = float(r["expert_cap_pct"]),float(r["expert_router_shared_cap_pct"])
            out.extend([text(20,y+16,r["task"]+" / "+band,15),
                        f'<rect x="151" y="{y}" width="{30*b:.2f}" height="22" fill="{GRID}"/>',
                        f'<rect x="151" y="{y}" width="{30*a:.2f}" height="22" fill="{BLUE}"/>',
                        text(694,y+16,f"{a:.2f}%",15,BLUE,"end","600"),
                        text(839,y+16,f"{b:.2f}%",15,INK,"end","600")])
    out.extend([f'<path d="M20 219H840" stroke="{GRID}"/>',
                text(20,346,"The pilot covers 4–6 rows. The wider range illustrates the most a future extension could hide.",13),
                text(20,370,"¹ Includes the whole routing and shared expert interval, even though routing must run first.",13,MUTED)])
    return page(860,390,"DeepSeek 1214 Maya-XS · How much work could overlap a transfer?",
                "Optimistic limits from experiment 114 · One session per task · No speedup measured",out)


def maya_mask_chart():
    with open(os.path.join(DATA, "maya-mask208-host.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pairs = [sorted(rows[i:i+2], key=lambda r:r["position"]) for i in range(0,len(rows),2)]
    changes = []
    for pair in pairs:
        us = {r["policy"]: int(r["wall_ns"])/1000/int(r["windows"]) for r in pair}
        changes.append(us["mask208"]-us["rank131"])
    step = max(1, int(max(abs(v) for v in changes)/3)+1)
    span = 3*step
    out = [text(20,88,"First in pair",13,weight="600"),text(463,88,"Change in time per window (µs)",13,INK,"middle","600"),
           text(839,88,"µs",13,INK,"end","600")]
    for n in range(-3,4):
        x = 463+95*n
        out += [text(x,108,str(n*step),12,MUTED,"middle"),
                f'<path d="M{x} 115V410" stroke="{MUTED if not n else GRID}"/>']
    for i, (pair,delta) in enumerate(zip(pairs,changes)):
        y = 121+i*24
        x = 463+285*delta/span
        c = BLUE if delta<0 else ORANGE
        first = "Scan" if pair[0]["policy"]=="rank131" else "Reuse"
        out += [text(20,y+12,f"{i+1:02d}   {first}",13),
                f'<path d="M463 {y+7}H{x:.2f}" stroke="{c}" stroke-width="10"/>',
                text(839,y+12,f"{delta:+.2f}",13,INK,"end","600")]
    out += [text(20,438,f"Median paired change {statistics.median(changes):+.2f} µs per window. Negative values favor reuse.",14,INK,"start","600"),
            text(20,463,"Each pass replays 1,815 windows with the same 175,811 scheduled transfers. No GPU or PCIe timing.",13,MUTED)]
    return page(860,482,"DeepSeek 1214 Maya-XS · Reusing the current expert set",
                "Apple M1 Max · Single-thread CPU replay · Wall time for reuse minus the original slot scan",out)


def maya_second_chart():
    with open(os.path.join(DATA,"maya-second207.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = [text(20,84,"Task / cut",13,weight="600"),
           text(146,84,"Extra verification rows",13,weight="600"),
           text(685,84,"First held",13,INK,"end","600"),
           text(838,84,"Token limit¹",13,INK,"end","600")]
    for v in range(0,601,150):
        x = 147 + .69*v
        out.extend([text(x,106,f"{v}",11,MUTED,"middle"),
                    f'<path d="M{x} 113V410" stroke="{GRID}" stroke-dasharray="3 4"/>'])
    for i,r in enumerate(rows):
        y = 118+i*29+10*(i//5)
        a,b = int(r['attempts']),int(r['reached'])
        out.extend([text(20,y+13,f"{r['task']} / {int(r['product_pct'])/100:.2f}",14),
                    f'<rect x="147" y="{y}" width="{.69*a:.2f}" height="16" fill="{GRID}" rx="2"/>',
                    f'<rect x="147" y="{y}" width="{.69*b:.2f}" height="16" fill="{BLUE}" rx="2"/>',
                    text(685,y+13,f"{b} / {a}",13,INK,"end"),
                    text(838,y+13,f"+{float(r['extra_pct']):.2f}%",13,INK,"end","600")])
    out.extend([f'<path d="M20 260H840" stroke="{GRID}"/>',
                text(20,438,"¹ Assumes every reachable extra proposal succeeds, with all other recorded rounds unchanged.",13),
                text(20,461,"Blue indicates a correct first proposal. Gray indicates a rejection before the second could count.",12,MUTED)])
    return page(860,479,"DeepSeek 1214 Maya-XS · How often could a second proposal help?",
                "Two valid single sessions · Product cut for position two only · Individual confidence floor 0.50",out)


def maya_calibration_chart():
    with open(os.path.join(DATA, "maya-calibration157.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["position"] == "1"]
    out = [text(20, 85, "Task", 13, weight="600"), text(118, 85, "Score", 13, weight="600"),
           text(245, 85, "Reached", 13, anchor="end", weight="600"),
           text(702, 85, "Mean score", 13, BLUE, "end", "600"), text(790, 85, "Kept", 13, GREEN, "end", "600"),
           text(900, 85, "Gap (pp)", 13, anchor="end", weight="600")]

    def x(rate):
        return 277 + (rate - .4) * 552

    for pct in range(40, 101, 10):
        px = x(pct / 100)
        out += [text(px, 85, f"{pct}%", 12, MUTED, "middle"),
                f'<path d="M{px:.1f} 95V454" stroke="{GRID}" stroke-dasharray="3 4"/>']
    for i, row in enumerate(rows):
        y = 116 + 34*i + (16 if i >= 5 else 0)
        if i in (0, 5):
            task = {"A1": "A1 agent", "B1": "B1 coding"}[row["task"]]
            out += [text(20, y+5, task, 14, weight="600"), f'<path d="M20 {y-20}H902" stroke="{GRID}"/>']
        d = int(row["decile"])
        confidence = float(row["confidence_sum"]) / int(row["reached"])
        kept = int(row["kept"]) / int(row["reached"])
        a, b = x(confidence), x(kept)
        out += [text(118, y+5, f"{10*d}–{10*d+10}%", 14),
                text(245, y+5, f"{int(row['reached']):,}", 14, MUTED, "end"),
                f'<path d="M{a:.2f} {y}H{b:.2f}" stroke="{GREY}" stroke-width="3"/>',
                f'<circle cx="{a:.2f}" cy="{y}" r="6.3" stroke="{BLUE}" stroke-width="2.2" fill="white"/>',
                f'<circle cx="{b:.2f}" cy="{y}" r="4.3" fill="{GREEN}"/>',
                text(702, y+5, f"{confidence:.2%}", 14, BLUE, "end"),
                text(790, y+5, f"{kept:.2%}", 14, GREEN, "end"),
                text(900, y+5, f"{100 * (kept - confidence):+.2f}", 14, INK, "end", "600")]
    out += [text(20, 478, "The gap is the observed acceptance rate minus the mean logged confidence, in percentage points.", 13, MUTED),
            text(20, 499, "Only verified DSpark proposals are included. The results describe these sessions and cannot predict a speedup.", 13, MUTED)]
    return page(924, 520, "DeepSeek V4.1 Flash 1214 · How often was the first draft token accepted?",
                "Radeon VII · One validated rank131 session per task · Requests with at least 32 generated tokens", out)


def maya_slots_chart():
    with open(os.path.join(DATA, "maya-slots.csv"), encoding="utf-8") as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f) if int(r["width"]) <= 6]
    out = [text(20, 84, "Width", 13, weight="600"), text(85, 84, "Windows", 13, weight="600"),
           text(170, 84, "Activation rows · 40 layers", 14, weight="600"),
           text(542, 84, "Expert groups · 12 IQ2_XXS layers", 14, weight="600")]
    out += legend([("GPU", BLUE), ("CPU", "#bf7404"), ("Padding", GRID)], 170, 106)
    out += legend([("Active", BLUE), ("Unused capacity", GRID)], 542, 106)
    for i, r in enumerate(rows):
        y = 142 + i * 49
        out += [f'<path d="M20 {y-23}H876" stroke="{GRID}"/>', text(35, y+5, str(r["width"]), 14, weight="600"),
                text(114, y+5, str(r["windows"]), 14, anchor="middle")]
        for x, total, parts in ((170, "allocated_rows", (("gpu_rows", BLUE), ("cpu_rows", "#bf7404"))),
                                (542, "mixed_group_limit", (("mixed_live_groups", BLUE),))):
            out.append(f'<rect x="{x}" y="{y-8}" width="204" height="16" fill="{GRID}"/>')
            pos = x
            for key, color in parts:
                w = 204 * r[key] / r[total]
                out.append(f'<rect x="{pos:.3f}" y="{y-8}" width="{w:.3f}" height="16" fill="{color}"/>')
                pos += w
            denom = r["layer_windows" if x == 170 else "mixed_layer_windows"]
            val = r[parts[0][0]] / denom
            out.append(text(x+216, y+5, f"{val:.2f} of {r[total] // denom}", 14, weight="600"))
    out += [text(20, 387, "Blue shows the mean per layer and window. Each position has eight slots and six selected experts.", 13, MUTED),
            text(20, 408, "Repeated selections can share one group. An unused group already exits early. Speed and energy remain unmeasured.", 13, MUTED)]
    return page(896, 428, "DeepSeek V4.1 Flash 1214 · Which expert work reaches the GPU?",
                "Modeled rank131 placement · Mixed prompt and decode windows · Width counts positions in one session", out)


def maya_copies_chart():
    with open(os.path.join(DATA, "maya-copies231-summary.csv"), encoding="utf-8") as f:
        rows = {(r["gb"], r["policy"]): r for r in csv.DictReader(f)
                if r["widths"] == "1-6" and r["fold"] == "held"}
    eligible = int(rows["0", "all"]["hits"])
    out = legend([("All routes", MUTED), ("CPU use after placement", BLUE)], 142, 83)
    out.extend([text(20, 83, "Extra RAM", 13, weight="600"),
                text(690, 83, "Groups", 13, anchor="end", weight="600"),
                text(836, 83, "Extra reads*", 13, anchor="end", weight="600")])
    for pct in range(0,51,10):
        x = 142 + 8.25*pct
        out.extend([f'<path d="M{x} 98V311" stroke="{GRID}" stroke-dasharray="3 3"/>',
                    text(x, 329, f"{pct}%", 12, MUTED, "middle")])
    for i, gb in enumerate(("1", "4", "12", "24")):
        y = 124+53*i
        out.append(text(20, y+5, f"{gb} GB", 14, weight="600"))
        for policy, offset, color in (("routes", -16, MUTED), ("cpu", 3, BLUE)):
            r = rows[gb, policy]
            count = int(r["hits"])
            pct = 100*count/eligible
            width = 8.25*pct
            out.append(f'<rect x="142" y="{y+offset}" width="{width:.3f}" height="13" rx="1" fill="{color}"/>')
            out.extend([text(149+width, y+offset+11, f"{pct:.2f}%", 12, color),
                        text(690, y+offset+11, f"{count:,}", 13, color, "end"),
                        text(836, y+offset+11, f"{int(r['extra_weight_bytes'])/1e9:.2f} GB", 13, color, "end")])
    out.append(text(20, 359, "*Additional logical weight bytes across the interval for 70-byte blocks in place of 50-byte blocks.", 13, MUTED))
    out.append(text(20, 380, "The replay keeps all assignments fixed. Actual memory traffic, energy and generation speed remain unmeasured.", 13, MUTED))
    return page(860, 400, "DeepSeek · Which experts should get a second copy in RAM?",
                f"Offline replay · Share of {eligible:,} CPU groups serving one position · Last interval, widths 1 to 6", out)


def maya_read286_chart():
    from maya_read286 import ACTIVE, STEPS, results
    data = results()
    out = [text(20,82,"Reader",13,weight="600")]
    for x,label in [(175,"Clang 23 · Linux reader"),(524,"GCC 16 · MinGW fixture")]:
        out.extend([text(x,82,label,14,weight="600"),
                    text(x,105,"Base",12,MUTED),text(x+58,105,"286",12,MUTED),
                    text(x+219,105,"Change",12,MUTED,"middle"),
                    f'<path d="M{x+219} 114 V266" stroke="{GRID}"/>'])
    for i,layout in enumerate(STEPS):
        y = 133+38*i
        a,b,old,new = data[layout,"fused"]
        name = ACTIVE.get(layout, "probe only")
        out.append(text(20,y+4,f"{a['bytes']} B · {name}",14,weight="600"))
        for x,v,w in [(175,int(a["noalias20"])/20,int(b["noalias20"])/20),
                      (524,float(old["cycles_per_block_20"]),float(new["cycles_per_block_20"]))]:
            delta = 100*(w/v-1)
            color = BLUE if delta<0 else RED
            edge = x+219+delta*5
            out.extend([text(x,y+4,f"{v:.2f}",14),text(x+58,y+4,f"{w:.2f}",14,weight="600"),
                        f'<rect x="{min(x+219,edge):.2f}" y="{y-7}" width="{abs(5*delta):.2f}" height="14" fill="{color}"/>',
                        text(edge+(-5 if delta<0 else 5),y+4,f"{delta:+.1f}%",12,color,
                             "end" if delta<0 else "start","600")])
    out.extend([f'<path d="M20 276 H860" stroke="{GRID}"/>',
                text(20,299,"Compare each pair within its own build. Blue means fewer modeled cycles. Red means more.",13),
                text(20,321,"The estimate excludes input preparation, cache misses and worker synchronization. No hardware timings.",12,MUTED)])
    return page(880,340,"DeepSeek XS · Moving scale correction earlier in the AVX2 loop",
                "Broadwell model · cycles per block over 20 iterations · fused correction · independent memory accesses",out)


def maya_duo290_chart():
    from maya_duo290 import load, audit
    data = load()
    audit(data)
    out = [text(20,88,"Build",13,weight="600"),text(195,88,"Blocks",13,weight="600"),
           text(603,88,"Single",13,MUTED,"end","600"),text(678,88,"Paired",13,BLUE,"end","600"),
           text(779,88,"Change",13,INK,"end","600")]
    for i, size in enumerate((9,20,9,20)):
        base, pair = data[2*(i//2):2*(i//2)+2]
        a,b = (r[f"cycles{size}"] for r in (base,pair))
        y = 116 + 40*i + 10*(i//2)
        if i%2==0:
            out.append(text(20,y+4,["Clang 23 · Linux","GCC 16 · MinGW"][i//2],14,weight="600"))
        out.append(text(195,y+4,f"2 × {size}",14))
        for value,dy,color,x in [(a,-10,GREY,603),(b,1,BLUE,678)]:
            out.extend([f'<rect x="268" y="{y+dy}" width="{value*0.302:.2f}" height="9" fill="{color}"/>',
                        text(x,y+4,str(value),14,BLUE if color==BLUE else INK,"end","600")])
        out.append(text(779,y+4,f"{(b/a-1)*100:+.1f}%",14,INK,"end","600"))
    out.extend([f'<path d="M20 181 H780 M20 271 H780" stroke="{GRID}"/>',
                text(20,294,"The two rows share a Q8 input. Both paths process the same number of 70-byte weight blocks.",13),
                text(20,315,"Estimates exclude row setup, final sums, cache misses and worker scheduling. No generation timings.",12,MUTED)])
    return page(800,333,"DeepSeek XS · Reading two adjacent IQ1_S rows together",
                "Modeled cycles for two outputs · Broadwell · fused correction · single rows (tile286) and paired rows (duo290)",out)


def maya_scales303_chart():
    with open(os.path.join(DATA, "maya-scales303-budget.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["fold"]=="held"]
    out = [text(20,83,"RAM",13,weight="600"), text(93,83,"Block",13,weight="600"),
           text(229,83,"Experts",13,INK,"end","600"), text(353,83,"Groups hit",13,INK,"end","600"),
           text(395,83,"Required projection rate gain over 70 B",13,weight="600")]
    for k in range(6):
        x = 395+62*k
        out += [text(x,105,f"{k}%",12,MUTED,"middle"),
                f'<path d="M{x} 112 V460" stroke="{GRID}" stroke-dasharray="3 4"/>']
    for i,r in enumerate(rows):
        b, g = int(r["block_bytes"]), int(r["gb"])
        y = 128+26*i+9*(i//3)
        val = float(r["needed_pct_150"])
        col = {70:MUTED,74:BLUE,76:"#6945af"}[b]
        if b==70:
            if i:
                out.append(f'<path d="M20 {y-18} H777" stroke="{GRID}"/>')
            out.append(text(20,y+4,f"{g} GB",14,weight="600"))
            out.append(text(395,y+4,"Control",13,MUTED))
        else:
            out += [f'<rect x="395" y="{y-7}" width="{62*val:.2f}" height="14" rx="2" fill="{col}"/>',
                    text(406+62*val,y+4,f"{val:.2f}%",13,col,weight="600")]
        out += [text(93,y+4,f"{b} B",14,col,weight="600"),
                text(229,y+4,f"{int(r['full'])+int(r['mixed']):,}",14,INK,"end"),
                text(353,y+4,f"{int(r['hits']):,}",14,INK,"end")]
    out += [f'<path d="M20 464 H777" stroke="{GRID}"/>',
            text(20,487,"The model assumes the 70 B copy already processes eligible IQ1_S projections at 1.5× the original rate.",13),
            text(20,509,"One sequence, final interval, widths 1–6. Bars show what would break even. No generation timings.",13,MUTED)]
    return page(800,528,"DeepSeek XS · Faster scale decoding has a RAM cost",
                "Equal extra RAM · The larger formats must recover the work lost when fewer experts fit in memory",out)


def maya_width321_chart():
    with open(os.path.join(DATA, "maya-width321.csv"), encoding="utf-8") as f:
        matched = [r for r in csv.DictReader(f) if r["wide"] == "6"]
    colors = (BLUE, "#c8d3e0", ORANGE)
    out = legend(zip(("Fetch", "Other layer work", "Final CPU wait"), colors), 20, 80)
    out.append(text(860, 80, "Bars show mean time per sampled layer visit", 12, MUTED, "end"))
    for x, label in ((20, "Task"), (113, "Width"), (536, "Fetch ms"), (624, "Wait µs"),
                     (716, "Total ms"), (860, "µs / position")):
        out.append(text(x, 112, label, 13, INK, "start" if x == 20 else "middle" if x == 113 else "end", "600"))
    for tick in range(7):
        x = 164 + 46*tick
        out += [text(x, 112, str(tick) if tick != 6 else "6 ms", 12, MUTED, "middle"),
                f'<path d="M{x} 121V280" stroke="{GRID}" stroke-dasharray="3 4"/>']
    for i, row in enumerate(matched):
        y = 139 + i*85
        if i:
            out.append(f'<path d="M20 200H860" stroke="{GRID}"/>')
        out += [text(20, y+15, row["session"][:2], 15, weight="600"),
                text(20, y+34, row["pairs"]+" pairs", 12, MUTED)]
        for j, key in enumerate(("2", "wide")):
            z = y + 37*j
            fetch, wait, total, each = (float(row[f"{field}_{key}_us"])
                                        for field in ("fetch", "wait", "total", "per_position"))
            x = 164
            for value, color in zip((fetch, total-fetch-wait, wait), colors):
                length = 46*value/1000
                out.append(f'<rect x="{x:.2f}" y="{z-9}" width="{length:.2f}" height="18" fill="{color}"/>')
                x += length
            out += [text(113, z+5, ("2", "6")[j], 14, INK, "middle"),
                    text(536, z+5, f"{fetch/1000:.3f}", 14, BLUE, "end", "600"),
                    text(624, z+5, f"{wait:.1f}", 14, INK, "end"),
                    text(716, z+5, f"{total/1000:.3f}", 14, INK, "end", "600"),
                    text(860, z+5, f"{each:,.0f}", 14, INK, "end")]
    out += [text(20, 302, "Each pair matches the same request and layer at widths 2 and 6. Repeated visits are averaged within each width.", 12, MUTED),
            text(20, 322, "Width counts positions verified together in one session. Position cost includes rejected proposals.", 12, MUTED)]
    return page(880, 341, "DeepSeek V4.1 Flash 1214  ·  Verification width on Radeon VII",
                "Maya-XS  ·  Historical diagnostic 114  ·  Single-session decode  ·  Six matched requests per task", out)


def maya_wait315_chart():
    with open(os.path.join(DATA, "maya-wait315.csv"), encoding="utf-8") as f:
        rows315 = {(r["session"], r["interval"]): r for r in csv.DictReader(f) if r["width"] == "all"}
    out = [text(20,85,"Task",13,weight="600"), text(88,85,"Interval",13,weight="600"),
           text(680,85,"Time in visits ≥4 ms",13,INK,"middle","600")]
    for x,label in ((240,"Visits"),(321,"p99 ms"),(400,"Max ms"),(481,"≥1 ms"),(556,"≥4 ms")):
        out.append(text(x,85,label,13,INK,"end","600"))
    for i,task in enumerate(("A1","B1")):
        y = 116 + 78*i
        out.append(text(20,y,task,14,weight="600"))
        for j,(stage,title) in enumerate((("fetch","Fetch"),("wait","Final wait"))):
            r = rows315[task+"-114",stage]
            z = y + 32*j
            out.append(text(88,z,title,14))
            for x,key in ((240,"visits"),(321,"p99_ms"),(400,"max_ms"),(481,"ge1_count"),(556,"ge4_count")):
                v = f"{float(r[key]):.3f}" if key.endswith("_ms") else f"{int(r[key]):,}"
                out.append(text(x,z,v,14,INK,"end"))
            share = float(r["ge4_session_pct"])
            out += [f'<rect x="588" y="{z-11}" width="176" height="12" rx="2" fill="#eef2f6"/>',
                    f'<rect x="588" y="{z-11}" width="{176*share/15:.2f}" height="12" rx="2" fill="{BLUE}"/>',
                    text(837,z,f"{share:.2f}%",14,BLUE,"end","600")]
    out += [f'<path d="M20 169H838" stroke="{GRID}"/>',
            text(20,262,"Counts include each full interval at or above the cutoff. The bars use all sampled layer time per task, on a 0–15% scale.",12,MUTED),
            text(20,283,"Fetch includes host preparation and data movement. Final wait measures the delay left after overlapping work.",12,MUTED)]
    return page(858,302,"DeepSeek V4.1 Flash 1214  ·  Long intervals on Radeon VII",
                "Historical diagnostic 114  ·  One session per task  ·  Sampled decode layers only  ·  All window widths",out)


def maya_bands313_chart():
    with open(os.path.join(DATA, "maya-bands313.csv"), encoding="utf-8") as f:
        rows313 = {(r["phase"],r["profile"],r["fee_rows"]):r for r in csv.DictReader(f)}
    out = [text(20,83,"Workers",13,weight="600"),text(155,83,"Job cost",13,INK,"end","600"),
           text(252,83,"Stock",13,INK,"end","600"),text(342,83,"Wave",13,INK,"end","600"),
           text(435,83,"Bands",13,BLUE,"end","600"),
           text(642,83,"Bands vs stock  ·  Shorter to the left",13,INK,"middle","600")]
    for i,phase in enumerate(("gate-up","down")):
        r = rows313[phase,"equal","0"]
        counts = " / ".join(r[k+"_jobs"] for k in ("stock","wave","bands"))
        y = 110 + 212*i
        out += [text(20,y,("Gate and up","Down")[i]+"    ·    "+counts+" jobs",14,weight="600"),
                f'<line x1="663" y1="{y+10}" x2="663" y2="{y+178}" stroke="{GREY}"/>']
        for j,profile in enumerate(("equal","mixed")):
            for k,fee in enumerate(("0","1","4")):
                v = rows313[phase,profile,fee]
                z = y+30+89*j+27*k
                p = float(v["change_from_stock_pct"])
                color = RED if p>0 else GREEN
                x = 663 + 9.0*p
                if not k:
                    out.append(text(20,z,profile.capitalize(),13,weight="600"))
                out += [text(155,z,fee,13,MUTED,"end"),
                        f'<rect x="{min(663,x):.1f}" y="{z-11}" width="{abs(9*p):.1f}" height="12" rx="2" fill="{color}"/>',
                        text(x+(7 if p>0 else -7),z,f"{p:+.1f}%",13,color,"start" if p>0 else "end","600")]
                for a,key,c in ((252,"stock",INK),(342,"wave",MUTED),(435,"bands",BLUE)):
                    out.append(text(a,z,f"{float(v[key+'_rows']):.1f}",13,c,"end"))
    out += [text(20,527,"Mixed workers take 0.9, 1.0 or 1.1 time units per row. Job cost adds a fixed delay for each assignment.",12,MUTED),
            text(20,548,"One input to one CPU expert matched 8.30% of active calls and 1.54% of expert groups in the held interval.",12,MUTED)]
    return page(858,568,"DeepSeek V4.1 Flash 1214  ·  Smaller final CPU jobs depend on worker speed",
                "Scheduling model  ·  15 workers  ·  Each projection uses its own row as the unit of time  ·  Lower is better",out)


def maya_quant312_chart():
    with open(os.path.join(DATA, "maya-quant312.csv"), encoding="utf-8") as f:
        samples = list(csv.DictReader(f))
    out = [text(20,88,"CPU call",14,weight="600"),text(379,88,"Throughput gain",14,INK,"middle","600"),
           text(645,88,"Control µs",13,INK,"end","600"),text(739,88,"Trial µs",13,INK,"end","600"),
           text(836,88,"Wins",13,INK,"end","600")]
    for v in range(4):
        x = 278+76*v
        out += [text(x,111,f"{v}%",12,MUTED,"middle"),
                f'<path d="M{x} 119 V512" stroke="{BLUE if v==3 else GRID}" stroke-dasharray="4 3"/>']
    labels = {"fan-1":"1", "fan-21":"2+1", "fan-31":"3+1", "mixed":"Mix"}
    for i,r in enumerate(samples):
        y = 136+32*i+10*(i//6)
        if i==6:
            out.append(f'<path d="M20 {y-20} H836" stroke="{GRID}"/>')
        label = f'{r["down"]}   ·   {labels[r["layout"]]}   ·   {r["workers"]}T   ·   {r["banks"]}B'
        out += [text(20,y+4,label,13),text(645,y+4,f'{float(r["control_us"]):,.1f}',13,INK,"end"),
                text(739,y+4,f'{float(r["trial_us"]):,.1f}',13,INK,"end"),
                text(836,y+4,r["wins"]+"/9",13,INK,"end")]
        if r["gain_pct"]:
            value = float(r["gain_pct"])
            x = 278+76*value
            out += [f'<rect x="278" y="{y-5}" width="{x-278:.2f}" height="10" rx="2" fill="{GREEN}"/>',
                    text(x+8,y+4,f"{value:.2f}%",12,GREEN)]
        else:
            out.append(text(289,y+4,"High variation",12,MUTED))
    out += [text(20,537,"T = CPU threads  ·  B = weight banks  ·  2+1 = two experts on one input and one on the next",12,MUTED),
            text(20,557,"Median times per call  ·  Gain uses the faster control in each bracket  ·  Blue line at the 3% threshold",12,MUTED)]
    return page(858,576,"DeepSeek V4.1 Flash 1214  ·  Q8_K conversion inside full CPU expert calls",
                "Apple M1 Max  ·  Synthetic inputs  ·  64 calls per batch  ·  9 control / trial / control brackets per case",out)


def maya_round314_chart():
    with open(os.path.join(DATA,"maya-round314.csv"),encoding="utf-8") as f:
        samples = list(csv.DictReader(f))
    out = [text(20,88,"Values",13,weight="600"),text(316,88,"Median time per call (µs)",14,INK,"middle","600"),
           text(626,88,"ggml",14,MUTED,"end","600"),text(725,88,"NEON",14,BLUE,"end","600"),
           text(836,88,"Speedup",14,INK,"end","600")]
    for i,mode in enumerate(("separate","fused")):
        y = 116+218*i
        out.append(text(20,y,("Separate rounding","Fused rounding")[i],14,weight="600"))
        for mark in range(0,9,2):
            x = 102+54*mark
            out += [text(x,y+21,str(mark),12,MUTED,"middle"),
                    f'<path d="M{x} {y+28} v163" stroke="{GRID}"/>']
        for j,r in enumerate(v for v in samples if v["rounding"]==mode):
            z = y+42+27*j
            out += [text(20,z+4,f'{int(r["values"]):,}',13),
                    text(836,z+4,f'{float(r["paired_speedup"]):.2f}×',13,INK,"end","600")]
            for dy,key,color,x in [(-8,"base_ns",GREY,626),(1,"quant311_ns",BLUE,725)]:
                us = float(r[key])/1000
                out += [f'<rect x="102" y="{z+dy}" width="{54*us:.2f}" height="7" fill="{color}"/>',
                        text(x,z+4,f"{us:.3f}",13,MUTED if color==GREY else BLUE,"end")]
    out.append(text(20,552,"Each SIMD result matches its own ggml build. Each speedup is the median of 16 alternating pairs.",12,MUTED))
    return page(858,574,"DeepSeek V4.1 Flash 1214  ·  Q8_K conversion with both rounding modes",
                "Apple M1 Max  ·  One thread  ·  Synthetic rows in warm buffers  ·  Conversion only, lower time is better",out)


def maya_quant311_chart():
    out = [text(20,88,"Inputs",14,weight="600"),text(310,88,"Median time per call (µs)",14,INK,"middle","600"),
           text(618,88,"Original",14,MUTED,"end","600"),text(722,88,"NEON",14,BLUE,"end","600"),
           text(836,88,"Speedup",14,INK,"end","600")]
    for v in range(0,9,2):
        x = 98+54*v
        out += [text(x,111,str(v),12,MUTED,"middle"),f'<path d="M{x} 118 V368" stroke="{GRID}"/>']
    with open(os.path.join(DATA, "maya-quant311.csv"), encoding="utf-8") as f:
        samples = list(csv.DictReader(f))
    for i, row in enumerate(samples):
        y = 138+42*i
        out += [text(20,y+5,f'{int(row["values"]):,}',14),
                text(836,y+5,f'{float(row["paired_speedup"]):.2f}×',14,INK,"end","600")]
        for dy, key, color, x in [(-9,"base_ns",GREY,618),(2,"quant311_ns",BLUE,722)]:
            us = float(row[key])/1000
            out += [f'<rect x="98" y="{y+dy}" width="{54*us:.2f}" height="8" fill="{color}"/>',
                    text(x,y+5,f"{us:.3f}",14,MUTED if color==GREY else BLUE,"end")]
    out.append(text(20,396,"16 alternating pairs per size  ·  Median paired speedup  ·  Xeon and Radeon VII measurements pending",12,MUTED))
    return page(858,414,"DeepSeek V4.1 Flash 1214  ·  Q8_K input conversion on Apple M1 Max",
                "Maya-XS  ·  One CPU thread  ·  Synthetic rows, warm buffers  ·  Lower time is better",out)


def maya_match329_chart():
    from maya_match329 import DEV, POLICIES, TABLE, changes, check, load
    data = load(TABLE)
    check(data)
    labels = ["Adjust for chance", "Favor rare picks", "Favor recent keys",
              "Divide by width", "First use only"]
    out = [text(20,86,"Change",14,weight="600"), text(191,86,"Set",14,INK,"middle","600"),
           text(383,86,"Planned PCIe traffic (MB)",14,INK,"middle","600"),
           text(703,86,"CPU picks",14,INK,"end","600"), text(836,86,"Split (ms)",14,INK,"end","600")]
    for mb in range(-600,1801,600):
        x = 312+mb*.11
        out += [text(x,108,f"{mb:,}",12,MUTED,"middle"),
                f'<path d="M{x} 116 V445" stroke="{GRID if mb else INK}"/>']
    for i,(policy,label) in enumerate(zip(POLICIES[1:],labels,strict=True)):
        y = 132+68*i
        out.append(text(20,y+18,label,14,weight="600"))
        if i:
            out.append(f'<path d="M20 {y-20} H836" stroke="{GRID}"/>')
        for j,(fold,_,_) in enumerate(DEV):
            diff = changes(data,fold,policy)
            mb = diff["planned_bytes"]/1e6
            end, top = 312+mb*.11, y+28*j
            color = BLUE if mb < 0 else "#a64807"
            out += [text(191,top+5,str(j+1),14,INK,"middle"),
                    f'<rect x="{min(312,end):.2f}" y="{top-7}" width="{abs(end-312):.2f}" height="14" fill="{color}"/>',
                    text(604,top+5,f"{mb:+,.1f}",14,color,"end","600"),
                    text(703,top+5,f'{diff["cpu_picks"]:+,}',14,INK,"end"),
                    text(836,top+5,f'{diff["split_us"]/1000:+.2f}',14,INK,"end")]
    out += [text(20,475,"Each set covers 605 windows. All five changes increased planned traffic in the second set.",13),
            text(20,498,"Split time is a model estimate. The replay excludes predictor cost and does not measure device speed or power.",13,MUTED)]
    return page(858,519,"DeepSeek V4.1 Flash 1214  ·  Five changes to expert prediction",
                "Maya-XS  ·  Difference from voting at the original cache size  ·  Negative values mean less work",out)


def maya_draft306_chart():
    from maya_draft306 import TABLE, check, load, summary
    data = load(TABLE)
    check(data)
    out = [text(20,88,"Interval",14,weight="600"), text(356,88,"Modeled saving (µs per window)",14,INK,"middle","600"),
           text(697,88,"Pulls",14,INK,"end","600"),text(836,88,"CPU picks",14,INK,"end","600")]
    for v in range(-50,151,50):
        x = 278+1.9*v
        out += [text(x,111,str(v),12,MUTED,"middle"),
                f'<path d="M{x} 119 V385" stroke="{INK if not v else GRID}"/>']
    keys = [("dev1",None,"Development 1"),("dev2",None,"Development 2"),
            ("held",0,"Final, first third"),("held",1,"Final, middle"),("held",2,"Final, last third"),
            ("held",None,"Final, total")]
    for i,(fold,block,label) in enumerate(keys):
        a,b = (summary(data,fold,m,block) for m in ("votes","mix"))
        saving = (a["split_us"]-b["split_us"])/a["windows"]
        width, y = abs(saving)*1.9, 137+43*i+(14 if i==5 else 0)
        color = BLUE if saving > 0 else "#a64807"
        end = 278+1.9*saving
        out += [text(20,y+5,label,14,weight="600" if i==5 else "normal"),
                f'<rect x="{min(278,end):.2f}" y="{y-8}" width="{width:.2f}" height="16" rx="2" fill="{color}"/>',
                text(end+(7 if saving > 0 else -7),y+5,f"{saving:+.1f}",13,color,"start" if saving > 0 else "end","600")]
        for field,right in (("pulls",697),("cpu_picks",836)):
            delta = b[field]-a[field]
            out.append(text(right,y+5,f"{delta:+,}",14,INK if delta<=0 else "#a64807","end"))
    out += [f'<path d="M20 340 H836 M20 391 H836" stroke="{GRID}"/>',
            text(20,415,"The middle third needs 79 more CPU assignments despite 14 fewer transfers. The total covers 1,815 final windows.",13),
            text(20,439,"One recorded sequence. The model excludes predictor cost. Radeon VII throughput and energy remain unmeasured.",13,MUTED)]
    return page(858,460,"DeepSeek V4.1 Flash 1214  ·  Using draft routes to keep experts in VRAM",
                "Maya-XS  ·  Change from voting on the main model alone  ·  Positive bars indicate time saved",out)


def maya_cap304_chart():
    with open(os.path.join(DATA,"maya-cap304.csv"),encoding="utf-8") as f:
        rows = {(int(r["mbps"]),int(r["plan_mbps"])):r for r in csv.DictReader(f)
                if (r["fold"],r["gb"],r["block_bytes"],r["rate_pct"])==("held","4","70","150")}
    out = legend([("Use every copy",MUTED),("Limit set for 40 GB/s",ORANGE),("Limit matched to bandwidth",BLUE)],20,82)
    def x(v):
        return 314+v*87
    for i in range(-2,3):
        out += [text(x(i),110,f"{i}%",12,MUTED,"middle"),
                f'<path d="M{x(i)} 119 V389" stroke="{INK if i==0 else GRID}"/>']
    out += [text(20,110,"GB/s",13,weight="600"),text(562,110,"Always",13,MUTED,"end","600"),
            text(658,110,"Fixed",13,INK,"end","600"),text(772,110,"Matched",13,BLUE,"end","600")]
    for i,bw in enumerate((32000,36000,40000,48000,56000,76800)):
        y=140+i*45
        out.append(text(20,y+4,f"{bw/1000:g}",14,weight="600"))
        row = rows[bw,bw]
        for val,dy,col,right in [(row["always_pct"],-11,MUTED,562),
                                 (rows[bw,40000]["limited_pct"],0,ORANGE,658),
                                 (row["limited_pct"],11,BLUE,772)]:
            v=float(val)
            out += [f'<rect x="{min(x(0),x(v)):.2f}" y="{y+dy-4}" width="{abs(87*v):.2f}" height="8" fill="{col}"/>',
                    text(right,y+4,f"{v:+.2f}%",14,INK if col==ORANGE else col,"end","600")]
    out += [f'<path d="M20 394 H778" stroke="{GRID}"/>',
            text(20,417,"Positive values save modeled time against reading the original weights. Negative values add time.",13),
            text(20,438,"One sequence · Final interval · Widths 1–6 · Same CPU and GPU assignments · No session timings",12,MUTED)]
    return page(800,456,"DeepSeek XS · CPU copies and GPU transfers share the RAM channels",
                "Modeled time saved on missing experts · 4 GB of 70-byte copies · Assumed 1.5× rate on eligible projections",out)


def maya_tile_chart():
    def data(name):
        with open(os.path.join(DATA, "maya-" + name + ".csv"), encoding="utf-8") as f:
            return list(csv.DictReader(f))
    loops = {r["path"]: r for table in ("planes232","tile236","pack237","line246","trit281") for r in data(table)
             if r["build"]=="broadwell" and r["delta"]=="fused"}
    line = "#7646ae"
    out = [text(20,82,"Reader",13,weight="600"), text(214,82,"Bytes",13,anchor="end",weight="600"),
           text(240,82,"Cycles per block, 20-block row",13,weight="600"),
           text(678,82,"9-block row",13,anchor="end",weight="600"),
           text(840,82,"Loads / stores",13,anchor="end",weight="600")]
    for i,(name,label,size,color) in enumerate((("original","Original",50,MUTED),
                  ("planes232","Two-bit 232",70,MUTED),("tile236","Transposed 236",70,BLUE),
                  ("line246","One line 246",64,line),
                  ("pack237","Compact 237",62,GREEN),("trit281","Ternary 281",58,"#a44808"))):
        y = 110 + 32*i
        r = loops[name]
        width = 6.05*float(r["cycles_per_block_20"])
        out.extend([text(20,y+4,label,14,color,weight="600"), text(214,y+4,str(size),14,anchor="end"),
                    f'<rect x="240" y="{y-8}" width="{width:.2f}" height="15" rx="2" fill="{color}"/>',
                    text(248+width,y+4,f"{float(r['cycles_per_block_20']):.2f}",14,color,weight="600"),
                    text(678,y+4,f"{float(r['cycles_per_block_9']):.2f}",14,anchor="end"),
                    text(840,y+4,f"{r['loads']} / {r['stores']}",14,anchor="end")])
    out.extend([f'<path d="M20 295 H840" stroke="{GRID}"/>',
                text(20,322,"12 GB of extra RAM",14,weight="600"),
                text(240,322,"Eligible CPU groups covered",13,weight="600"),
                text(678,322,"Groups",13,anchor="end",weight="600"),
                text(840,322,"Extra reads",13,anchor="end",weight="600")])
    for i,(name,label,color) in enumerate((("copies231","70 bytes · 232 and 236",BLUE),
                                           ("line246","64 bytes · 246",line),
                                           ("pack237","62 bytes · 237",GREEN),
                                           ("trit281","58 bytes · 281","#a44808"))):
        rows = {r["gb"]: r for r in data(name+"-summary") if r["fold"]=="held"
                and r["widths"]=="1-6" and r["policy"] in ("cpu","all")}
        picked = rows["12"]
        pct = 100*int(picked["hits"])/int(rows["0"]["hits"])
        width = 9*pct
        y = 352+32*i
        out.extend([text(20,y+4,label,14,color,weight="600"),
                    f'<rect x="240" y="{y-8}" width="{width:.2f}" height="15" rx="2" fill="{color}"/>',
                    text(248+width,y+4,f"{pct:.2f}%",14,color,weight="600"),
                    text(678,y+4,f"{int(picked['hits']):,}",14,anchor="end"),
                    text(840,y+4,f"{int(picked['extra_weight_bytes'])/1e9:.2f} GB",14,anchor="end")])
    out.extend([text(20,484,"Bottom panel · One sequence, last interval, 1 to 6 positions. Extra logical reads relative to 50-byte weights.",13,MUTED),
                text(20,505,"Loop estimates exclude preparation, memory stalls and worker scheduling. Hardware speed and energy are unknown.",13,MUTED)])
    return page(860,526,"DeepSeek · Trading CPU work for smaller expert copies",
                "Offline · AVX2 inner loop on modeled Broadwell cores · Fused correction · Lower cycle counts are better",out)


def maya_pair_chart():
    with open(os.path.join(DATA,"maya-pair248.csv"),encoding="utf-8") as f:
        rows = {(r["path"],r["delta"]):r for r in csv.DictReader(f) if r["build"]=="broadwell"}
    out=[text(20,84,"Correction",13,weight="600"),text(151,84,"Blocks",13,weight="600"),
         text(232,84,"Memory model",13,weight="600"),text(440,84,"Original",13,anchor="end",weight="600"),
         text(524,84,"Paired",13,anchor="end",weight="600"),text(696,84,"Change in cycles",13,anchor="middle",weight="600")]
    for i,mode in enumerate(("fused","unfused")):
        for j,(n,prefix,label) in enumerate(((9,"two_pass_","No alias"),(9,"alias_","Conservative"),
                                             (20,"two_pass_","No alias"),(20,"alias_","Conservative"))):
            y=112+i*135+j*30
            a,b=(int(rows[path,mode][prefix+str(n)]) for path in ("original","pair248"))
            pct=100*(b-a)/a
            x=696+8*pct
            color=RED if pct>0 else BLUE
            out.extend([text(20,y+4,("Separate" if i else "Fused") if not j else "",14,weight="600"),
                        text(172,y+4,str(n),14,anchor="middle"),text(232,y+4,label,14),
                        text(440,y+4,f"{a:,}",14,MUTED,anchor="end"),text(524,y+4,f"{b:,}",14,anchor="end"),
                        f'<rect x="{min(696,x):.1f}" y="{y-7}" width="{abs(8*pct):.1f}" height="14" fill="{color}" rx="2"/>',
                        text(x+(7 if pct>0 else -7),y+4,f"{pct:+.1f}%",13,color,
                             anchor="start" if pct>0 else "end",weight="600")])
    out.extend([f'<path d="M20 224 H869 M696 97 V351 M20 364 H869" stroke="{GRID}"/>',
                text(20,389,"Pilot limited to fused correction. Estimates omit activation setup, row finish and memory stalls.",13,MUTED)])
    return page(890,409,"DeepSeek · Pairing Q8 halves with the original 50-byte IQ1_S weights",
                "Modeled cycles per row · Broadwell · Index loop and dot loop · Lower is better",out)


def maya_stage_chart():
    with open(os.path.join(DATA,"maya-stage251.csv"),encoding="utf-8") as f:
        rows = {r["arm"]:r for r in csv.DictReader(f)}
    with open(os.path.join(DATA,"maya-index259.csv"),encoding="utf-8") as f:
        rows.update((r["arm"],r) for r in csv.DictReader(f) if r["arm"]=="index259")
    out=[text(20,88,"Linux reader",13,weight="600"),text(310,83,"9 blocks",13,anchor="middle",weight="600"),
         text(538,83,"20 blocks",13,anchor="middle",weight="600"),
         text(757,83,"20 blocks, conservative",13,anchor="middle",weight="600"),
         text(757,104,"Change vs original",12,MUTED,anchor="middle")]
    for x in (318,546):
        out.extend([text(x-15,104,"No alias",12,MUTED,anchor="end"),
                    text(x+95,104,"Conservative",12,MUTED,anchor="end")])
    for i,(arm,title) in enumerate((("block","Original"),("pair248","First pairing"),
                                   ("early_only","Early correction"),("shuffle_only","Single shuffle"),
                                   ("stage251","Both changes"),("index259","Both + direct indices"))):
        row=rows[arm]
        y=131+i*35
        weight="600" if i in (0,4,5) else "400"
        out.append(text(20,y+4,title,14,weight=weight))
        for x,key in zip((303,413,531,641),("noalias9","ordered9","noalias20","ordered20")):
            out.append(text(x,y+4,f"{int(row[key]):,}",14,anchor="end",weight=weight))
        pct=100*(int(row["ordered20"])/int(rows["block"]["ordered20"])-1)
        if i:
            x=729+2.55*pct
            color=RED if pct>0 else GREEN
            out.extend([f'<rect x="{min(729,x):.1f}" y="{y-7}" width="{abs(2.55*pct):.1f}" height="14" fill="{color}" rx="2"/>',
                        text(x+(7 if pct>0 else -7),y+4,f"{pct:+.1f}%",13,color,
                             anchor="start" if pct>0 else "end",weight="600")])
    out.extend([f'<path d="M20 115 H890 M729 115 V320 M20 324 H890" stroke="{GRID}"/>',
                text(20,350,"Estimates exclude input preparation, row finish and cache misses. Xeon timings are pending.",13,MUTED)])
    return page(910,370,"DeepSeek · CPU index and dot loops in the Linux build",
                "Modeled cycles for the index and dot loops · Broadwell · Clang 23.1.8 · Fused correction · Lower is better",out)


def maya_signs263_chart():
    with open(os.path.join(DATA,"maya-signs263.csv"),encoding="utf-8") as f:
        rows={r["arm"]:r for r in csv.DictReader(f)}
    out=[text(20,88,"AVX2 reader",13,weight="600")]
    arms=(("basic","Maya two tables"),("iq2v263","Maya IQ2 v1"),("signs263","Paired Q8 halves"))
    for j,(column,label) in enumerate((("noalias","No alias"),("ordered","Conservative ordering"))):
        x=199+344*j
        out.append(text(x,88,label,13,weight="600"))
        for i,(name,title) in enumerate(arms):
            value=int(rows[name][column+"576"])
            if name=="signs263":
                value+=int(rows["prepare"][column+"9"])
            color=(GREY,MUTED,BLUE)[i]
            y=118+35*i
            if j==0:
                out.append(text(20,y+5,title,14,weight="600" if i==2 else "400"))
            out += [f'<rect x="{x}" y="{y-7}" width="{value/245:.2f}" height="14" fill="{color}" rx="2"/>',
                    text(x+304,y+5,f"{value:,}",14,INK,"end","600" if i==2 else "400")]
    charge=[int(rows["prepare"][k]) for k in ("noalias9","ordered9")]
    out += [f'<path d="M20 97 H860 M20 209 H860" stroke="{GRID}"/>',
            text(20,234,f"Paired totals include {charge[0]} and {charge[1]} cycles for one input rearrangement per 64 rows.",13),
            text(20,256,"The model excludes row boundaries, cache misses and worker scheduling. Hardware timing is pending.",13,MUTED)]
    return page(880,277,"DeepSeek V4.1 Flash 1214 · IQ2_XXS output projection on the CPU",
                "Modeled cycles for 64 rows of nine blocks · One position per expert · Broadwell · Lower is better",out)


def maya_group261_chart():
    from maya_group261 import load
    from maya_group261_counts import load as work
    rows = work()
    visits = sum(r['visits'] for r in rows)
    out = [text(x,86,label,13,weight="600") for x,label in (
        (20,"Grouping method"),(187,"Shared memory per block"),(572,"Threads"),(680,"Barriers"),(775,"Wait sites"))]
    for i,(name,r) in enumerate(zip(("Serial search","Parallel search","One wave"),load(),strict=True)):
        y = 116+34*i
        fill = BLUE if i==2 else MUTED
        size = int(r['lds_bytes'])
        out += [text(20,y+5,name,14,weight="600"),
                f'<rect x="187" y="{y-7}" width="{size/13:.1f}" height="14" rx="3" fill="{fill}"/>',
                text(545,y+5,f"{size:,} B",14,fill,"end","600")]
        out += [text(x,y+5,r[key],14,anchor="middle") for x,key in (
            (598,"threads"),(707,"barriers"),(804,"waits"))]
    out += [f'<path d="M20 95 H860 M20 207 H860" stroke="{GRID}"/>',
            text(20,234,"Loop iterations per layer visit",15,weight="600"),
            text(274,234,"One wave · Each distinct GPU expert adds one iteration",13,MUTED),
            text(20,261,"Positions",13,weight="600"),text(131,261,"Visits",13,weight="600"),
            text(623,261,"Median",13,weight="600"),text(708,261,"95th pct.",13,weight="600"),
            text(810,261,"Max",13,weight="600")]
    for i,r in enumerate(rows):
        y=284+25*i
        p,q=map(lambda k:207+21*r[k],("wave_p50","wave_p95"))
        out += [text(48,y+4,str(r["width"]),14,anchor="middle"),
                text(166,y+4,f"{r['visits']:,}",13,anchor="end"),
                f'<path d="M207 {y} H{q}" stroke="{BLUE}" stroke-width="2"/>',
                f'<circle cx="{p}" cy="{y}" r="5" fill="{BLUE}"/>',
                f'<circle cx="{q}" cy="{y}" r="4" fill="white" stroke="{BLUE}" stroke-width="2"/>']
        out += [text(x,y+4,str(r[k]),14,anchor="middle") for x,k in (
            (645,"wave_p50"),(734,"wave_p95"),(824,"wave_max"))]
    out += [f'<path d="M20 425 H860" stroke="{GRID}"/>',
            text(20,449,f"{visits:,} modeled visits · Filled dots show medians, open dots the 95th percentile. Width seven has only one window.",13),
            text(20,470,"Widths count positions in one sequence. The archive mixes prompt and decode. Device timings are pending.",13,MUTED)]
    return page(880,490,"DeepSeek V4.1 Flash 1214 · Grouping GPU experts on Radeon VII",
                "Maya-XS · Compiled gfx906 kernel resources and a replay of rank131 placement",out)


def maya_fold_chart():
    from maya_fold258 import load
    data = {(r["arm"],r["format"],r["projection"],int(r["capacity"])):r for r in load()}
    out = [text(x, 85, name, 13, weight="600") for x,name in (
        (20,"Format"),(125,"Cap."),(203,"Gate / up waits"),(455,"Delay slots"),
        (583,"Down waits"),(778,"Delay slots"))]
    for i, fmt in enumerate(("IQ1_S","IQ2_XXS")):
        for j, n in enumerate((1,4,5,6)):
            y = 116 + 38*j + 167*i
            if not j:
                out.append(text(20, y+5, fmt, 15, weight="600"))
            out.append(text(139,y+5,str(n),14,anchor="middle"))
            for proj, left, count, slots in (("gate",189,414,490),("down",561,748,813)):
                a, b = [data[arm,fmt,proj,n] for arm in ("block","fold258")]
                for r, dy, color in ((a,-10,MUTED),(b,1,BLUE)):
                    w = 1.94 * int(r["waits"])
                    out.append(f'<rect x="{left}" y="{y+dy}" width="{w:.1f}" height="9" fill="{color}"/>')
                out += [text(count,y+5,a['waits']+" to "+b['waits'],14,anchor="end"),
                        text(slots,y+5,a['nop_slots']+" to "+b['nop_slots'],14,
                             GREEN if proj == "gate" else RED,"middle")]
    out += [f'<path d="M20 95 H860 M20 254 H860 M20 422 H860" stroke="{GRID}"/>',
            text(20,448,"Gate and up use fewer explicit delay slots. Down adds one or two. All 16 kernels keep the same register counts.",13),
            text(20,469,"Cap. is the compiled capacity for entries of one expert. Wait counts and delay slots measure different things.",13,MUTED)]
    return page(880,490,"DeepSeek V4.1 Flash 1214 · IQ expert reductions on Radeon VII",
                "Maya-XS · Compiled wave64 code · Gray original, blue trial · Device timing pending",out)


def maya_perm292_chart():
    from maya_perm292 import BASE, PACKED, GATE, WIDE, scenarios
    order = [BASE, PACKED, GATE, WIDE]
    data = {(r["arm"], r["grid_blocks"]): r for r in scenarios()}
    labels = ["Control, 8 KiB", "Vector fill, 8 KiB", "Pair codes, 8 KiB", "Selectors, 16 KiB"]
    colors = [MUTED, "#397c88", "#7b42a4", BLUE]
    out = [text(20, 87, "First use", 14, weight="600"),
           text(200, 87, "Grid fill per wave", 13, weight="600"),
           text(585, 87, "Five passes per item", 13, weight="600"),
           text(840, 87, "Setup", 13, anchor="end", weight="600")]
    for i, arm in enumerate(order):
        y = 116 + 31*i
        r = data[arm, 120]
        cost = r["fill_per_wave"]
        out += [text(20, y+5, labels[i], 14),
                f'<rect x="200" y="{y-7}" width="{cost*3.35}" height="14" rx="2" fill="{colors[i]}"/>',
                text(200+cost*3.35+9, y+5, str(cost), 14, colors[i], weight="600"),
                text(712, y+5, f'{float(r["loop_per_item"]):,.1f}', 14, anchor="end"),
                text(840, y+5, f'{float(r["setup_per_item"]):,.1f}', 14, anchor="end")]
    out += [f'<path d="M20 236 H840" stroke="{GRID}"/>',
            text(20, 267, "Including the first fill, shared across items", 14, weight="600")]
    for i, blocks in enumerate((60, 120, 180)):
        x = 20 + i*280
        out.append(text(x, 296, f"{blocks} blocks per launch", 13, weight="600"))
        for j, arm in enumerate(order):
            y = 322 + j*30
            r = data[arm, blocks]
            count = float(r["instructions"])
            change = f'−{float(r["saving_pct"]):.2f}%' if j else "Control"
            out += [f'<rect x="{x}" y="{y-7}" width="{count*.037}" height="14" rx="2" fill="{colors[j]}"/>',
                    text(x+193, y+4, f"{count:,.0f}", 13, anchor="end"),
                    text(x+264, y+4, change, 13, colors[j], "end", "600")]
    out.append(text(20, 452, "605,668 expert groups in one mixed sequence. Grid sizes are hypothetical. Each item covers eight rows.", 13, MUTED))
    return page(860, 472, "DeepSeek V4.1 Flash 1214  ·  IQ1_S expert tables on gfx906",
                "Modeled instructions for gate and up projections  ·  Four waves per item  ·  GPU timing pending", out)


def gfx906_occupancy_chart():
    from gfx906_occupancy import recorded
    data = recorded()
    out = [text(x, 84, label, 13, weight="600", anchor=anchor) for x, label, anchor in (
        (20, "Projection", "start"), (224, "Build", "start"), (374, "VGPRs", "end"),
        (506, "LDS bytes", "end"), (550, "Blocks per CU", "start"), (842, "60 CUs", "end"))]
    names = {"deepseek-down": "DeepSeek down", "deepseek-gate": "DeepSeek gate/up",
             "qwen-down": "Qwen 4 down", "qwen-gate": "Qwen 4 gate/up"}
    for i, row in enumerate(data):
        y = 114 + 32*i
        first = i == 0 or row["family"] != data[i-1]["family"]
        color = MUTED if first else BLUE
        if first:
            out += [f'<path d="M20 {y-19} H842" stroke="{GRID}"/>',
                    text(20, y+1, names[row["family"]], 14, weight="600")]
        out += [text(224, y+1, row["arm"], 14, color, weight="600"),
                text(374, y+1, str(row["vgpr"]), 14, anchor="end"),
                text(506, y+1, f'{row["static_lds"]+row["dynamic_lds"]:,}', 14, anchor="end"),
                text(842, y+1, str(row["blocks_60cu"]), 14, color, "end", "600")]
        for j in range(5):
            fill = color if j < row["blocks_per_cu"] else GRID
            out.append(f'<rect x="{550+34*j}" y="{y-11}" width="30" height="14" rx="2" fill="{fill}"/>')
        out.append(text(745, y+1, str(row["blocks_per_cu"]), 14, color, "end", "600"))
    out += [text(20, 405, "Gray marks each control. LDS includes the dynamic activation buffer. One square represents one 256-thread block.", 13),
            text(20, 428, "These estimates describe resource limits. HIP queries, active grids and task performance await device testing.", 13, MUTED)]
    return page(862, 448, "Radeon VII  ·  Estimated block capacity for four expert projections",
                "gfx906  ·  ROCm 7.2.4 resource model  ·  60 compute units  ·  Four wave64s per block", out)


def gfx906_probe_chart():
    from gfx906_probe import recorded, FAMILIES
    data = recorded()
    out = [text(x, 86, label, 14, weight="600") for x, label in (
        (20, "Projection"), (158, "Build"), (275, "Six active experts"), (586, "One active expert"))]
    for k, family in enumerate(FAMILIES):
        samples = [r for r in data if r['family'] == family and r['shape'] in (3, 5)]
        y = 116 + 114*k
        out += [f'<path d="M20 {y-16} H850" stroke="{GRID}"/>',
                text(20, y+5, ("Down", "Gate and up")[k], 14, weight="600")]
        for i, (many, one) in enumerate(zip(samples[:3], samples[3:], strict=True)):
            cy = y+34*i
            out.append(text(158, cy+5, many['arm'], 14))
            for x, row in ((275, many), (586, one)):
                total = row["blocks"]
                active = min(total, row["live_items"])
                out += [f'<rect x="{x}" y="{cy-7}" width="{total*.6:.1f}" height="14" fill="{GRID}"/>',
                        f'<rect x="{x}" y="{cy-7}" width="{active*.6:.1f}" height="14" fill="{BLUE}"/>',
                        text(x+192, cy+5, f"{active} / {total}", 13, weight="600")]
    out += legend([("Blocks with row work", BLUE), ("Blocks without row work", GRID)], 20, 338)
    out.append(text(20, 366, "Labels show blocks with work divided by the planned grid. Each expert receives four positions.", 13, MUTED))
    return page(880, 389, "DeepSeek V4.1 Flash 1214 · Synthetic IQ1_S grids for Radeon VII",
                "60 compute units · Fixed group capacity · Projected block assignments · Device timing pending", out)


def maya_grid296_chart():
    from maya_grid296 import scenarios, TRIAL, CAP
    from maya_down293 import BASE, PACKED, CODE, WIDE
    import maya_perm292 as gate
    rows = {r["arm"]: r for r in scenarios() if r["capacity"] == 4}
    out = [text(20, 86, "Down kernel", 14, weight="600"),
           text(195, 86, "Loop instructions per 32 rows", 14, weight="600"),
           text(602, 86, "Blocks per CU", 14, weight="600"),
           text(850, 86, "Fills", 14, anchor="end", weight="600"),
           f'<path d="M20 299 H850" stroke="{GRID}"/>',
           text(20, 326, "Gate and up", 14, weight="600"),
           text(195, 326, "Loop instructions per 8 row pairs", 14, weight="600"),
           text(602, 326, "Blocks per CU", 14, weight="600"),
           text(850, 326, "Fills", 14, anchor="end", weight="600")]
    for j, (key, label, color) in enumerate((
            (BASE, "Original early exit", MUTED), (PACKED, "Staged, 8 KiB", "#397c88"),
            (WIDE, "Staged, 16 KiB", BLUE), (CODE, "Pair codes, 8 KiB", "#7b42a4"),
            (TRIAL, "Pair codes, 48 VGPRs", "#a14c00"),
            (gate.BASE, "Original row staging", MUTED), (gate.PACKED, "Vector fill, 8 KiB", "#397c88"),
            (gate.WIDE, "Vector fill, 16 KiB", BLUE), (gate.GATE, "Pair codes, 8 KiB", "#7b42a4"),
            (CAP, "Pair codes, 64 VGPRs", "#a14c00"))):
        y = 116 + 38*j + 50*(j >= 5)
        r = rows[key]
        count = float(r["loop_per_item"])
        out += [text(20, y+5, label, 14),
                f'<rect x="195" y="{y-7}" width="{count*.06:.1f}" height="14" rx="2" fill="{color}"/>',
                text(558, y+5, f"{count:,.0f}", 14, anchor="end"),
                text(742, y+5, str(r["blocks_per_cu"]), 14, color, "end", "600"),
                text(850, y+5, f'{r["table_fills"]/1e6:.2f} M', 14, anchor="end")]
        for i in range(5):
            fill = color if i < r["blocks_per_cu"] else GRID
            out.append(f'<rect x="{602+i*23}" y="{y-8}" width="19" height="16" rx="2" fill="{fill}"/>')
    out += [f'<path d="M20 539 H850" stroke="{GRID}"/>',
            text(20, 566, "One more block per CU costs 25% more table fills for down and 33% more for gate and up.", 14, weight="600"),
            text(20, 590, "One mixed sequence with 36,260 down and 51,800 gate/up visits. Compare within each projection.", 13, MUTED),
            text(20, 611, "The loop excludes setup, table loads, reductions and writes. All pair codes use an 8 KiB table.", 13, MUTED)]
    return page(870, 632, "DeepSeek V4.1 Flash 1214  ·  Four-slot IQ1_S kernels on Radeon VII",
                "Modeled loop work and block limits  ·  60 compute units  ·  One fill per active block  ·  GPU timing pending", out)


def maya_down293_chart():
    from maya_down293 import BASE, PACKED, CODE, WIDE, scenarios, load
    order = [BASE, PACKED, CODE, WIDE]
    work = {(r["arm"], r["grid_blocks"]): r for r in scenarios()}
    kernels, paths = load()
    labels = ["Control, 8 KiB", "Staged, 8 KiB", "Pair codes, 8 KiB", "Staged, 16 KiB"]
    colors = [MUTED, "#397c88", "#7b42a4", BLUE]
    out = [text(20, 91, "Output projection", 14, weight="600"),
           text(190, 91, "Instructions per 32 rows", 14, weight="600"),
           text(718, 91, "Reduction", 14, anchor="end", weight="600"),
           text(840, 91, "Wait sites", 14, anchor="end", weight="600")]
    for i, arm in enumerate(order):
        y = 124 + i*37
        r = work[arm, 120]
        count = float(r["instructions"])
        change = f'{float(r["saving_pct"]):.1f}%' if i else "Control"
        out += [text(20, y+5, labels[i], 14),
                f'<rect x="190" y="{y-9}" width="{count*.065:.1f}" height="18" rx="2" fill="{colors[i]}"/>',
                text(593, y+5, f"{count:,.0f}", 14, anchor="end", weight="600"),
                text(718, y+5, change, 14, colors[i], "end", "600"),
                text(840, y+5, f'{float(r["wait_sites"]):.1f}', 14, anchor="end")]
    out += [f'<path d="M20 266 H840" stroke="{GRID}"/>',
            text(20, 298, "Compiled kernels at 4 / 5 / 6 slots", 14, weight="600"),
            text(430, 298, "One active slot¹", 13, anchor="end", weight="600"),
            text(603, 298, "VGPRs per thread", 13, anchor="end", weight="600"),
            text(840, 298, "Shared bytes per block", 13, anchor="end", weight="600")]
    for i, arm in enumerate(order):
        y = 330 + 29*i
        rows = [r for r in kernels if r["arm"] == arm]
        costs = [r for r in paths if r["arm"] == arm and r["live"] == 1]
        out.append(text(20, y, labels[i], 14, colors[i], weight="600"))
        for x, data, field in ((430, costs, "instructions_min"), (603, rows, "vgpr"), (840, rows, "lds_bytes")):
            out.append(text(x, y, " / ".join(f"{r[field]:,}" for r in data), 14, anchor="end"))
    out += [text(20, 456, "¹ Instructions per wave per pass. The model includes first fill, setup and nine passes over 430,835 groups.", 13, MUTED),
            text(20, 478, "Register counts come from compiler notes. The 16 KiB descriptors reserve 68 VGPRs at all three capacities.", 13, MUTED)]
    return page(860, 498, "DeepSeek V4.1 Flash 1214  ·  IQ1_S expert output on gfx906",
                "Modeled work with 120 blocks per launch  ·  One mixed sequence  ·  GPU timing pending", out)


def maya_addr276_chart():
    from maya_addr276 import windows
    data = {(r["arm"],r["scope"]): r for r in windows()}
    out = [text(20,86,"Active inputs",13,weight="600"), text(215,86,"Instructions across four waves",13,weight="600")]
    for x,label in ((620,"Control"),(733,"Staged"),(850,"Change")):
        out.append(text(x,86,label,13,anchor="end",weight="600"))
    for i, (ctrl, arm, title) in enumerate((("step273","addr276","Original decoder"),
                                            ("perm273","perm276","Byte selection"))):
        y = 124+164*i
        out.append(text(20,y,f"{title}  ·  {ctrl} and {arm}",14,weight="600"))
        for j, (scope, label) in enumerate((("all","All groups"), ("one","One input"), ("full","At capacity"))):
            line = y + 34 + j*38
            a,b = (float(data[key,scope]["instructions"]) for key in (ctrl,arm))
            out.append(text(20,line+4,f'{label}  ·  {data[ctrl,scope]["groups"]:,}',14))
            for cost,dy,color,x in ((a,-9,MUTED,620),(b,1,BLUE,733)):
                out.append(f'<rect x="215" y="{line+dy}" width="{cost*.042:.1f}" height="8" fill="{color}"/>')
                out.append(text(x,line+5,f"{cost:,.0f}",14,color,anchor="end"))
            out.append(text(850,line+5,f"{100*(b/a-1):.1f}%",14,BLUE,anchor="end",weight="600"))
    out.extend([f'<path d="M20 97H860 M20 258H860 M20 422H860" stroke="{GRID}"/>',
                text(20,449,"Counts include row setup and five passes through the dot loop. Output and scheduling are excluded.",13),
                text(20,471,"One mixed sequence. The subsets overlap with the total. GPU timing and energy are pending.",13)])
    return page(880,493,"DeepSeek V4.1 Flash 1214  ·  Preparing input addresses once per group",
                "Maya-XS on gfx906  ·  Estimated wave instructions per block  ·  Gray control and blue staged pointers",out)


def maya_expert_paths_chart(gate=False):
    if gate:
        import maya_step273 as step
        records = step.weighted()
        arms = (("block","Original",MUTED), ("step273","Early exit",INK),
                ("perm255","Byte selection",INK), ("perm273","Both changes",BLUE))
        heading = "Gate and up projections with partial groups"
        kernels = "three gate/up kernels"
    else:
        import maya_stop272 as stop
        records = stop.weighted(stop.load())
        arms = (("block","Original",MUTED), ("pick271","Select addend",INK), ("stop272","Exit early",BLUE))
        heading = "Exiting the loop after the last active position"
        kernels = "four eligible down kernels"
    data = {(r["arm"],r["scope"]): r for r in records}
    extra = 32*(len(arms)-3)
    out = [text(20, 84, "Kernel", 13, weight="600"),
           text(169, 84, "Weighted instructions per inner iteration", 13, weight="600")]
    for x, label in ((582,"Instructions"), (720,"Wait sites"), (853,"Branches")):
        out.append(text(x,84,label,13,anchor="end",weight="600"))

    def span(r, key):
        a, b = [f'{float(r[key+s]):.1f}' for s in ("_min","_max")]
        return a if a == b else f"{a}–{b}"

    for j, (scope, title) in enumerate((("all","All eligible groups"), ("one","Of these, one active position"))):
        top = 120+(146+extra)*j
        count = data["block", scope]["groups"]
        out.append(text(20, top, f"{title}  ·  {count:,} groups", 14, weight="600"))
        for i, (arm, name, color) in enumerate(arms):
            r = data[arm, scope]
            y = top+30+32*i
            out.append(text(20,y+4,name,14,color,weight="600" if i==len(arms)-1 else "normal"))
            lo, hi = [float(r["instructions_"+suffix])*(1.18 if gate else 1.5) for suffix in ("min","max")]
            out.append(f'<rect x="169" y="{y-7}" width="{lo:.1f}" height="14" fill="{color}"/>')
            if hi > lo:
                out.append(f'<rect x="{169+lo:.1f}" y="{y-7}" width="{hi-lo:.1f}" height="14" fill="{color}" opacity="0.35"/>')
            for x, key in ((582,"instructions"), (720,"waits"), (853,"branches")):
                out.append(text(x, y+5, span(r, key), 14, color, anchor="end"))
    out.extend([f'<path d="M20 95 H860 M20 {239+extra} H860 M20 {384+2*extra} H860" stroke="{GRID}"/>',
                text(20,410+2*extra,"Pale bars extend to the upper bound. Branches may rule out some paths. A wait site may cause no stall.",13),
                text(20,432+2*extra,f"One mixed sequence, {kernels}. Counts omit setup and the final iteration. GPU timing is pending.",13)])
    return page(880,452+2*extra,"DeepSeek V4.1 Flash 1214  ·  "+heading,
                "Maya-XS on gfx906  ·  Static paths weighted by observed expert groups  ·  One client",out)


def maya_pick271_chart():
    from maya_pick271 import load
    data = load()
    out = [text(20, 84, "Format", 13, weight="600"),
           text(109, 84, "Slots", 13, weight="600"),
           text(162, 84, "Instructions in the dot product loop", 13, weight="600")]
    for x, label in ((530,"Count"), (635,"Branches"), (734,"Waits"), (850,"VGPRs")):
        out.append(text(x, 84, label, 13, anchor="end", weight="600"))
    for i, (a, b) in enumerate(zip(data[:6], data[6:], strict=True)):
        y = 116 + 36*i + (8 if i >= 3 else 0)
        out.append(text(20, y+5, a["format"], 14, weight="600"))
        out.append(text(124, y+5, a["capacity"], 14, anchor="middle"))
        for r, dy, color in ((a, -10, MUTED), (b, 1, BLUE)):
            w = 0.53 * int(r["loop_instructions"])
            out.append(f'<rect x="162" y="{y+dy}" width="{w:.1f}" height="9" fill="{color}"/>')
        for x, key in ((530,"loop_instructions"), (635,"branches"), (734,"loop_waits"), (850,"vgpr")):
            color = RED if int(b[key]) > int(a[key]) else INK
            label = a[key] if a[key] == b[key] else a[key] + " to " + b[key]
            out.append(text(x, y+5, label, 14, color, anchor="end"))
    out.extend([f'<path d="M20 94 H858 M20 210 H858 M20 326 H858" stroke="{GRID}"/>',
                text(20, 352, "Slots are the maximum positions per expert in one launch. Both branches count even when only one runs.", 13),
                text(20, 374, "Every pair retains the same signed dot products and vector loads. Red marks an increase in registers.", 13, MUTED)])
    return page(880, 394, "DeepSeek V4.1 Flash 1214 · Selecting the accumulator on Radeon VII",
                "Maya-XS · Compiled wave64 down projections · Gray original, blue trial · Hardware timing pending", out)


def maya_sign269_chart():
    from maya_sign269 import load
    data = {(r["arm"], int(r["capacity"])): r for r in load()}
    out = [text(20, 84, "Positions", 13, weight="600"),
           text(113, 84, "Instructions in the dot product loop", 13, weight="600")]
    for x, label in ((531, "Count"), (637, "Waits"), (747, "VGPRs"), (855, "SGPRs")):
        out.append(text(x, 84, label, 13, anchor="end", weight="600"))
    for i, n in enumerate((1, 4, 5, 6)):
        y = 116 + 38*i
        a, b = data["block", n], data["sign269", n]
        out.append(text(20, y+5, "2 to 4" if n == 4 else str(n), 14, weight="600"))
        for r, dy, color in ((a, -10, MUTED), (b, 1, BLUE)):
            w = 0.63 * int(r["loop_instructions"])
            out.append(f'<rect x="113" y="{y+dy}" width="{w:.1f}" height="9" fill="{color}"/>')
        for x, key in ((531,"loop_instructions"), (637,"loop_waits"), (747,"vgpr"), (855,"sgpr")):
            color = RED if int(b[key]) > int(a[key]) else INK
            label = a[key] if a[key] == b[key] else a[key] + " to " + b[key]
            out.append(text(x, y+5, label, 14, color, anchor="end"))
    out.extend([f'<path d="M20 94 H858 M20 252 H858" stroke="{GRID}"/>',
                text(20, 277, "Positions belong to one expert in one launch. Counts include conditional branches. Red marks increases.", 13),
                text(20, 299, "The trial uses the same 2 KiB grid and eight byte permutations. Each wait may finish immediately.", 13, MUTED)])
    return page(880, 319, "DeepSeek V4.1 Flash 1214 · IQ2_XXS signs on Radeon VII",
                "Maya-XS · Compiled wave64 code · Gray original, blue trial · Hardware timing pending", out)


def maya_perm_chart():
    with open(os.path.join(DATA,"maya-perm255.csv"),encoding="utf-8") as f:
        rows={(r["arm"],int(r["capacity"])):r for r in csv.DictReader(f)}
    out=[text(20,83,"Positions",13,weight="600"),text(118,83,"Fewer instructions",13,weight="600")]
    for x,label in [(555,"Instructions"),(716,"VGPRs"),(865,"Wait sites")]:
        out.append(text(x,83,label,13,anchor="end",weight="600"))
    for i,cap in enumerate((1,4,5,6)):
        base,trial=rows["block",cap],rows["perm255",cap]
        y=114+i*32
        pct=100*(1-int(trial["instructions"])/int(base["instructions"]))
        out.extend([text(23,y+4,"2 to 4" if cap==4 else str(cap),14,weight="600"),
                    f'<rect x="118" y="{y-7}" height="14" width="{50*pct:.2f}" fill="{BLUE}" rx="1"/>',
                    text(388,y+4,f"{pct:.2f}%",14,anchor="end")])
        for x,key in [(555,"instructions"),(716,"vgpr"),(865,"waits")]:
            color=RED if int(trial[key])>int(base[key]) else INK
            out.append(text(x,y+4,f'{int(base[key]):,} to {int(trial[key]):,}',14,color,anchor="end"))
    out.extend([f'<path d="M20 94 H872 M20 229 H872" stroke="{GRID}"/>',
                text(20,253,"One position uses eight fewer vector registers per thread and adds one wait site.",14,weight="600"),
                text(20,278,"Counts cover each compiled kernel. The time spent executing it on Radeon VII remains unmeasured.",13,MUTED)])
    return page(898,299,"DeepSeek · IQ1_S gate and up projections on gfx906",
                "Maya-XS · Original to byte permutation · Linked HIP code · Clang 23.1.8 · Static instruction counts",out)


def maya_fan270_chart():
    from maya_fan270 import load, summary
    data = {r["fold"]:r for r in summary(load()) if r["widths"]=="1-6" and r["down"]=="both"}
    out = [text(20, 85, "Interval", 13, weight="600"),
           text(172, 85, "Calls with CPU work", 13, weight="600"),
           text(533, 85, "CPU expert groups", 13, weight="600")]
    for i, (fold,label) in enumerate((("dev1","Development 1"),("dev2","Development 2"),("held","Final"))):
        y = 124+54*i
        out.append(text(20, y+5, label, 14, weight="600"))
        row = data[fold]
        for x,key,total in ((172,"calls","cpu_calls"),(533,"groups","groups")):
            for value,dy,color in (("old",-13,MUTED),("union",3,BLUE)):
                fraction = row[value+"_"+key]/row[total]
                out.append(f'<rect x="{x}" y="{y+dy}" width="240" height="11" fill="{GRID}"/>')
                out.append(f'<rect x="{x}" y="{y+dy}" width="{240*fraction:.2f}" height="11" fill="{color}"/>')
                out.append(text(x+307, y+dy+10, f"{100*fraction:.2f}%", 13, color, "end"))
    out.extend([f'<path d="M20 96 H861 M20 261 H861" stroke="{GRID}"/>',
                text(20, 285, "Matching input sharing and group sizes in one sequence, widths 1 to 6. Each full bar represents 100%.", 13),
                text(20, 306, "A group is one CPU expert in one layer visit. Large calls account for much of the remaining work.", 13, MUTED)])
    return page(880,326,"DeepSeek V4.1 Flash 1214 · Which CPU calls do the fixtures cover?",
                "Maya-XS · Offline rank131 replay · Gray original three patterns, blue all 18 · No timing",out)


def maya_share_chart():
    with open(os.path.join(DATA,"maya-share253.csv"),encoding="utf-8") as f:
        rows=[r for r in csv.DictReader(f) if r["fold"]=="held" and r["band"] in ("1","2-6")]
    counts=[sum(int(r[f"positions_{n}"]) for r in rows) for n in range(1,7)]
    with open(os.path.join(DATA,"maya-share253-summary.csv"),encoding="utf-8") as f:
        held,=[r for r in csv.DictReader(f) if r["fold"]=="held" and r["widths"]=="1-6"]
    total=int(held["inputs"])
    out=[text(20,83,"CPU experts per input",13,weight="600"),text(562,83,"Inputs",13,anchor="end",weight="600"),
         text(678,83,"Share",13,anchor="end",weight="600"),text(872,83,"Expert groups",13,anchor="end",weight="600")]
    for i,n in enumerate(counts,1):
        y=82+i*32
        width=328*n/max(counts)
        color=GREY if i==1 else BLUE
        out.extend([text(23,y+4,f"{i}",14,weight="600"),
                    f'<rect x="134" y="{y-7}" height="14" width="{width:.2f}" fill="{color}" rx="1"/>',
                    text(562,y+4,f"{n:,}",14,anchor="end"),text(678,y+4,f"{100*n/total:.2f}%",14,anchor="end"),
                    text(872,y+4,f"{n*i:,}",14,anchor="end")])
    out.extend([f'<path d="M20 94 H872 M20 292 H872" stroke="{GRID}"/>',
                text(20,315,f'{int(held["reused_inputs"]):,} of {total:,} inputs feed multiple single-position experts.',
                     14,BLUE,weight="600"),
                text(20,340,f'Preparing Q8 blocks once cuts permutations from {int(held["local_blocks"]):,} to '
                     f'{int(held["shared_blocks"]):,}. CPU timing is pending.',13,MUTED)])
    return page(898,361,"DeepSeek · Where CPU experts can share the input",
                "One sequence · Final interval · 1 to 6 positions per window · Fixed expert placement · 64 rows per job",out)


def maya_replace_chart(block=64):
    experiment = {64:249,58:283}[block]
    with open(os.path.join(DATA,f"maya-replace{experiment}-summary.csv"),encoding="utf-8") as f:
        rows = {(r["fold"],r["policy"]):r for r in csv.DictReader(f) if r["gb"]=="4" and r["widths"]=="1-6"}
    if block==58:
        with open(os.path.join(DATA,"maya-replace283-overall.csv"),encoding="utf-8") as f:
            overall = {r["fold"]:r for r in csv.DictReader(f) if r["gb"]=="4" and r["policy"]=="priced"}
    out=[text(20,84,"Policy",13,weight="600"),text(246,84,"CPU uses",13,anchor="end",weight="600"),
         text(387,84,"Extra PCIe GB",13,anchor="end",weight="600"),
         text(575,84,"Modeled saving",13,anchor="middle",weight="600"),
         text(868,84,"With 25 µs cost",13,anchor="end",weight="600")]
    for i,(policy,title) in enumerate((("duplicate","Keep both"),("frequency","CPU frequency"),("priced","Price transfers"))):
        y=114+34*i
        r=rows["held",policy]
        pct=float(r["saving_pct_125"])
        extra=float(r["saving_pct_125_plus25"])
        x=593+(49 if block==64 else 43)*pct
        color=RED if pct<0 else BLUE
        out.extend([text(20,y+4,title,14,weight="600"),text(246,y+4,f"{int(r['hits']):,}",14,anchor="end"),
                    text(387,y+4,f"{int(r['extra_link_bytes'])/1e9:.2f}",14,anchor="end"),
                    f'<rect x="{min(593,x):.1f}" y="{y-7}" width="{abs(593-x):.1f}" height="14" fill="{color}" rx="2"/>',
                    text(x+(7 if pct>0 else -7),y+4,f"{pct:+.2f}%",13,color,
                         anchor="start" if pct>0 else "end",weight="600"),
                    text(868,y+4,f"{extra:+.2f}%",14,RED if extra<0 else BLUE,anchor="end",weight="600")])
    out.extend([f'<path d="M593 96 V196 M20 209 H868" stroke="{GRID}"/>',
                text(20,235,"Last interval above. The 25 µs charge applies once per expanded pull, on top of the extra bytes.",13,MUTED),
                text(20,273,"When does pricing transfers lose its advantage over keeping both?",15,weight="600"),
                text(20,299,"First whole µs per expanded pull at which the saving falls to or below the duplicate policy",13,MUTED)])
    if block==58:
        out.extend([text(149,327,"Widths 1 to 6",13,MUTED,weight="600"),
                    text(528,327,"Widths 1 to 16",13,BLUE,weight="600")])
    for i,(fold,title) in enumerate((("dev1","Earlier 1"),("dev2","Earlier 2"),("held","Last interval"))):
        y=327+28*i
        limit=int(rows[fold,"priced"]["first_loss_us"])
        if block==58:
            y+=28
            out.append(text(20,y+4,title,14))
            for x,us,c in ((149,limit,MUTED),(528,int(overall[fold]["first_loss_us"]),BLUE)):
                out += [f'<rect x="{x}" y="{y-6}" height="12" width="{us*3.6:.1f}" fill="{c}" rx="2"/>',
                        text(x+us*3.6+9,y+4,f"{us} µs",14,c,weight="600")]
            continue
        out += [text(20,y+4,title,14),f'<rect x="149" y="{y-6}" height="12" width="{limit*9}" fill="{MUTED}" rx="2"/>',
                text(158+limit*9,y+4,f"{limit} µs",14,weight="600")]
    widths = "Top rows at widths 1 to 6" if block==58 else "Widths 1 to 6"
    return page(890,436 if block==58 else 408,f"DeepSeek · Would replacing 50-byte weights with {block}-byte records pay?",
                f"One sequence · {widths} · 4 GB extra RAM · Assume 25% faster selected IQ1_S projections",out)


def maya_cpu250_chart():
    with open(os.path.join(DATA,"maya-cpu250-summary.csv"),encoding="utf-8") as f:
        rows = {(r["fold"],r["policy"],r["widths"]):r for r in csv.DictReader(f) if r["gb"]=="4"}
    out=[text(20,83,"Interval",13,weight="600"),text(115,83,"Selection",13,weight="600"),
         text(329,83,"Moved picks",13,anchor="end",weight="600"),
         text(447,83,"Free repeats",13,anchor="end",weight="600"),
         text(664,83,"Serial repeats",13,anchor="middle",weight="600")]
    for i,(band,description) in enumerate((("1-6","Widths 1 to 6"),("7-16","Widths 7 to 16"))):
        y=110+219*i
        out += [text(20,y,description,14,weight="600"),
                f'<path d="M149 {y-5} H864 M705 {y+5} v176" stroke="{GRID}"/>']
        for j,(fold,title) in enumerate((("dev1","Earlier 1"),("dev2","Earlier 2"),("held","Last"))):
            for k,(policy,label) in enumerate((("priced","Transfer cost"),("repeat","Plus repeats"))):
                r=rows[fold,policy,band]
                cy=y+23+j*61+k*27
                v=float(r["serial_125_pct"])
                x=705+31*v
                color=RED if v<0 else BLUE
                out += [text(20,cy+4,title if not k else "",14,weight="600"),
                        text(115,cy+4,label,14),text(329,cy+4,f"{int(r['changed_picks']):,}",14,anchor="end"),
                        text(447,cy+4,f"{float(r['cost_125_pct']):+.2f}%",14,MUTED,anchor="end"),
                        f'<rect x="{min(705,x):.1f}" y="{cy-7}" width="{abs(705-x):.1f}" height="14" rx="2" fill="{color}"/>',
                        text(x+(7 if v>=0 else -7),cy+4,f"{v:+.2f}%",13,color,
                             anchor="start" if v>=0 else "end",weight="600")]
    out += [text(20,542,"Savings on missing experts only. Each moved pick switches between CPU and GPU. Width counts positions.",13,MUTED)]
    return page(890,561,"DeepSeek · What if selected experts always ran on the CPU?",
                "One sequence · 4 GB extra RAM · Assume 25% faster selected IQ1_S projections · Positive saves time",out)


def maya_build_chart():
    rows = []
    for experiment in (242,282):
        with open(os.path.join(DATA,f"maya-build{experiment}-summary.csv"),encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    out = [text(20,83,"Expert copy",13,weight="600"),text(195,83,"Conversion time in ms",13,weight="600"),
           text(700,83,"Original",13,MUTED,"end","600"),text(786,83,"Table",13,BLUE,"end","600"),
           text(866,83,"Ratio",13,anchor="end",weight="600")]
    for k in range(0,61,10):
        x = 195+6.5*k
        out.extend([text(x,105,str(k),12,MUTED,"middle"),
                    f'<path d="M{x} 111V449" stroke="{GRID}" stroke-dasharray="3,3"/>'])
    for i,r in enumerate(rows):
        y = 138+56*i
        label = "Full" if r["matrices"]=="3" else "Mixed"
        out.append(text(20,y+4,f"{r['block']} bytes · {label}",14,weight="600"))
        for field,color,dy,edge in (("control_us",MUTED,-8,700),("table_us",BLUE,8,786)):
            value = float(r[field])/1000
            out.extend([f'<rect x="195" y="{y+dy-6}" height="12" width="{6.5*value:.2f}" rx="2" fill="{color}"/>',
                        text(edge,y+4,f"{value:.2f}",14,color,"end","600")])
        out.append(text(866,y+4,f"{float(r['median_ratio']):.2f}×",14,anchor="end",weight="600"))
    out.extend([text(20,477,"Nine rounds per row. Compare each conversion with the faster adjacent original. Ratios are medians of paired results.",13,MUTED),
                text(20,498,"Full copies use three matrices and mixed copies use two. The timer excludes allocation, model loading and decode.",13,MUTED)])
    return page(890,519,"DeepSeek · Preparing one CPU expert copy with lookup tables",
                "Measured locally · Apple M1 Max · One thread · Synthetic IQ1_S weights · Same output bytes",out)


def maya_refresh_chart():
    with open(os.path.join(DATA,"maya-refresh241-summary.csv"),encoding="utf-8") as f:
        rows = {r["policy"]:r for r in csv.DictReader(f) if r["fold"]=="held"
                and r["gb"]=="4" and r["block"]=="62"}
    out = [text(20,82,"Lookback and margin",13,weight="600"),
           text(279,82,"Rebuilds",13,anchor="end",weight="600"),
           text(387,82,"Unused",13,anchor="end",weight="600"),
           text(516,82,"Net copy uses",13,anchor="end",weight="600"),
           text(573,82,"Gross saving vs fixed copies",13,weight="600"),
           f'<path d="M695 94V316" stroke="{GREY}" stroke-width="1.5"/>']
    for i,(p,label) in enumerate((("last32","32 windows"),("last128","128 windows"),
                                 ("last512","512 windows"),("plus4","128 · margin 4"),
                                 ("plus8","128 · margin 8"),("plus16","128 · margin 16"))):
        y = 112+38*i
        row = rows[p]
        ms = float(row["gross_ms_125"])
        color = GREEN if ms>0 else RED
        x = 695+ms*.54
        out.extend([text(20,y+4,label,14,weight="600" if p=="plus8" else "normal"),
                    text(279,y+4,f"{int(row['builds']):,}",14,anchor="end"),
                    text(387,y+4,f"{int(row['unused']):,}",14,anchor="end"),
                    text(516,y+4,f"{int(row['net_hits']):+,}",14,anchor="end"),
                    f'<rect x="{min(695,x):.2f}" y="{y-8}" width="{abs(695-x):.2f}" height="15" rx="2" fill="{color}"/>',
                    text(x+(7 if ms>0 else -7),y+4,f"{ms:+.1f} ms",14,color,"start" if ms>0 else "end","600")])
    out.extend([text(20,347,"Replace a copy only when the challenger’s lead in past CPU uses exceeds the margin. Ties keep the current copy.",13,MUTED),
                text(20,368,"Modeled saving assumes 1.25× CPU rate on copies and free conversion. Negative values mean higher cost.",13,MUTED)])
    return page(889,390,"DeepSeek · How often should the CPU replace its expert copies?",
                "Offline · 4 GB of 62-byte copies · One sequence, last interval, 1 to 6 positions · GPU plan unchanged",out)


def maya_choice_chart():
    with open(os.path.join(DATA,"maya-choice240-summary.csv"),encoding="utf-8") as f:
        rows = {r["policy"]:r for r in csv.DictReader(f) if r["fold"]=="held"
                and r["widths"]=="1-6" and r["gb"]=="4" and r["block"]=="62"}
    out = [text(20,83,"Copied CPU rate",13,weight="600"),
           text(222,83,"Higher cost",13,RED,weight="600"),
           text(488,83,"0",13,anchor="middle",weight="600"),
           text(797,83,"Lower cost",13,GREEN,"end","600"),
           f'<path d="M488 94V248" stroke="{GREY}" stroke-width="1.5"/>']
    for i,rate in enumerate((80,100,125,150,200)):
        y = 110+31*i
        pct = float(rows["both"][f"vs_fixed_pct_{rate}"])
        x = 488+129*pct
        color = GREEN if pct>0 else RED
        end = "start" if pct>0 else "end"
        out.extend([text(20,y+4,f"{rate/100:.2f}×",14,weight="600" if rate==125 else "normal"),
                    f'<rect x="{min(488,x):.2f}" y="{y-8}" width="{abs(x-488):.2f}" height="15" rx="2" fill="{color}"/>',
                    text(x+(7 if pct>0 else -7),y+4,f"{pct:+.2f}%",14,color,end,"600")])
    out.extend([text(20,282,"Policy at 1.25×",13,weight="600"),text(310,282,"Copy uses",13,anchor="end",weight="600"),
                text(450,282,"PCIe payload",13,anchor="end",weight="600"),
                text(663,282,"Picks changing backend",13,anchor="end",weight="600"),
                text(828,282,"Extra saving",13,anchor="end",weight="600")])
    for i,(name,label) in enumerate((("fixed","Original split"),("count","Count only"),("order","Order only"),
                                     ("weighted","Weighted scores"),("both","Count and order"))):
        y = 309+27*i
        row = rows[name]
        weight = "600" if name=="both" else "normal"
        out.extend([text(20,y,label,14,weight=weight),
                    text(310,y,f"{int(row['hits']):,}",14,anchor="end",weight=weight),
                    text(450,y,f"{int(row['pull_bytes'])/1e9:,.1f} GB",14,anchor="end",weight=weight),
                    text(663,y,f"{int(row['changed_picks']):,}",14,anchor="end",weight=weight),
                    text(828,y,f"{float(row['vs_fixed_pct_125']):.2f}%",14,anchor="end",weight=weight)])
    out.extend([text(20,452,"Bars compare count and order with the original split at each assumed rate. The plan stays tuned for 1.25×.",13,MUTED),
                text(20,473,"One sequence, last interval, 1 to 6 positions. Percentages describe modeled expert cost. Device timing is open.",13,MUTED)])
    return page(852,494,"DeepSeek · Should CPU copies change which experts go to the GPU?",
                "Offline · 4 GB of 62-byte copies · Same routes and VRAM · Separate cache histories",out)


def maya_balance_chart():
    with open(os.path.join(DATA, "maya-balance229-summary.csv"), encoding="utf-8") as f:
        rows = {r["policy"]: r for r in csv.DictReader(f) if r["widths"] == "1-6" and r["fold"] == "held"}
    series = (("cpu125", "CPU +25%"), ("link125", "Transfer +25%"),
              ("wire", "Transfer at link limit*"), ("both125", "Both +25%"),
              ("cpu150", "CPU +50%"), ("cpu150link125", "CPU +50%, transfer +25%"))
    out = legend([("Original split", MUTED), ("Replanned with cache updates", BLUE)], 230, 82)
    out.append(text(20, 82, "Assumed rate change", 13, weight="600"))
    out.append(text(835, 75, "Cost increase with", 13, anchor="end", weight="600"))
    out.append(text(835, 91, "settings alone", 13, anchor="end", weight="600"))
    for x in range(0,31,10):
        pos = 230 + 13*x
        out.append(f'<path d="M{pos} 99V358" stroke="{GRID}" stroke-dasharray="3 3"/>')
        out.append(text(pos, 374, f"{x}%", 12, MUTED, "middle"))
    for i, (name, title) in enumerate(series):
        y, row = 120+43*i, rows[name]
        base = int(row["base_us"])
        out.append(text(20, y+5, title, 14))
        for field, offset, color in (("frozen_us", -11, MUTED), ("replay_us", 3, BLUE)):
            gain = 100*(1-float(row[field])/base)
            w = gain*13
            out.append(f'<rect x="230" y="{y+offset}" width="{w:.3f}" height="10" rx="2" fill="{color}"/>')
            out.append(text(237+w, y+offset+10, f"{gain:.2f}%", 12, color, weight="600"))
        cost = 100*(int(row["settings_only_us"])/base-1)
        out.append(text(835, y+5, f"+{cost:.2f}%" if cost else "Unchanged", 14,
                        RED if cost else MUTED, "end"))
    out.append(text(20, 401, "*Ideal PCIe 3.0 ×16 payload before packet overhead. All scenarios use the same recorded routes.", 13, MUTED))
    return page(860, 420, "DeepSeek · Modeled reduction in the cost of serving experts from RAM",
                "Offline replay · 70,920 layer visits · Widths 1 to 6 in one sequence · No measured change in tokens per second", out)


def maya_poll_chart():
    with open(os.path.join(DATA, "maya-bank228.csv"), encoding="utf-8") as f:
        cases = {r["case"]: r for r in csv.DictReader(f)}
    out = [text(20, 86, "Publication", 13, weight="600"),
           text(277, 86, "Cases", 13, anchor="end", weight="600"),
           text(387, 86, "Two channels", 13, anchor="end", weight="600"),
           text(475, 86, "Banked", 13, anchor="end", weight="600"),
           text(512, 86, "Reduction in flag reads", 13, weight="600")]
    for i, (name, label) in enumerate((("ready", "Success already visible"), ("failed", "Error already visible"),
                                       ("delayed", "Delayed, two groups"), ("mixed", "Mixed, 1 to 60 groups"))):
        y = 116 + 34*i
        n, a, b = [int(cases[name][k]) for k in ("schedules", "flags178_reads", "bank228_reads")]
        change = 1 - b/a
        out.append(text(20, y, label, 14))
        for x, v in zip((277, 387, 475), (n, a, b)):
            out.append(text(x, y, f"{v:,}", 14, anchor="end"))
        out.append(f'<rect x="512" y="{y-11}" width="246" height="13" rx="2" fill="#eef2f6"/>')
        out.append(f'<rect x="512" y="{y-11}" width="{492*change:.2f}" height="13" rx="2" fill="{BLUE}"/>')
        out.append(text(835, y, f"{100*change:.2f}%", 14, BLUE, "end", weight="600"))
    out.append(text(20, 253, "Bars span 0 to 50%. Timing, cache traffic and GPU energy remain unmeasured.", 13, MUTED))
    return page(860, 273, "DeepSeek expert transfers · Device flag reads in a CPU simulation",
                "Peer workgroups only · Same publication schedule in each comparison · Fewer reads on delayed data", out)


def maya_buffers_chart():
    with open(os.path.join(DATA, "maya-buffers.csv"), encoding="utf-8") as f:
        rows = {(r["case"], r["metric"]): [int(r[k]) for k in ("control", "candidate")]
                for r in csv.DictReader(f)}
    out = legend([("Control", MUTED), ("Candidate", BLUE)], 335, 83)
    out.append(text(20, 84, "Requested or retained memory", 14, weight="600"))
    cases = (("light", "bytes", "223 · XS prompt buffer", "Successful request per stream"),
             ("light", "retained_after_failure", "223 · Failed request", "After the last allocation fails"),
             ("scratch", "bytes", "224 · GGUF scratch", "Successful request per stream"),
             ("scratch", "worst_retained", "224 · Failed request", "After the seventh allocation fails"))
    for i, (case, field, title, caption) in enumerate(cases):
        y = 116 + 63*i
        out.extend([text(20, y+5, title, 15, weight="600"), text(20, y+24, caption, 13, MUTED)])
        for j, (n, color) in enumerate(zip(rows[case, field], (MUTED, BLUE))):
            w, yy = 6*n/2**20, y+21*j
            value = f"{n / 2**20:.2f}" if n else "0"
            out.extend([f'<rect x="335" y="{yy-10}" width="{w:.3f}" height="14" rx="2" fill="{color}"/>',
                        text(343+w, yy+2, value+" MiB", 13, color, weight="600")])
    out.append(text(20, 361, "The failure cases use simulated allocation errors. The rows describe separate scenarios and cannot be added.", 13, MUTED))
    return page(880, 382, "DeepSeek · Temporary memory requested by Maya",
                "CPU replay of the HIP host code · One device and stream · Actual Radeon VRAM usage remains unmeasured", out)


def maya_wave222_chart():
    with open(os.path.join(DATA, "maya-wave222.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(DATA, "maya-slots.csv"), encoding="utf-8") as f:
        slots = list(csv.DictReader(f))
    all_blocks = sum(int(r["full_blocks"]) for r in slots)
    active = sum(int(r["quantizing_blocks"]) for r in slots)
    out = [text(x, 86, title, 13, weight="600") for x, title in (
        (20, "Q8_K kernel"), (225, "Instructions in code"), (517, "Wait sites"), (625, "Barriers"),
        (714, "VGPRs per thread"))]
    for i, (row, label, color) in enumerate(zip(rows, ("All rows", "152 · Active rows", "222 · One wave"),
                                                (MUTED, "#7656a5", BLUE))):
        y = 116 + 46*i
        width = int(row["instructions"])/2
        out += [text(20, y+5, label, 15),
                f'<rect x="225" y="{y-13}" width="{width}" height="26" fill="{color}"/>',
                text(233+width, y+5, row["instructions"], 14, weight="600")]
        for x, k in ((546, "waits"), (648, "barriers"), (770, "vgpr_count")):
            out.append(text(x, y+5, row[k], 14, INK, "middle"))
    out += [text(20, 251, "Modeled waves quantizing activations in 1,684 windows", 14, weight="600")]
    for i, (count, label, color) in enumerate(zip((4*all_blocks, 4*active, active),
            ("All rows", "152 · Active rows", "222 · One wave"), (MUTED, "#7656a5", BLUE))):
        y = 281 + i*37
        width = 478*count/(4*all_blocks)
        out += [text(20, y+5, label, 14),
                f'<rect x="225" y="{y-10}" width="{width:.2f}" height="20" fill="{color}"/>',
                text(233+width, y+5, f"{count:,}", 14, weight="600")]
    out += [text(20, 399, "One sequence with prompt and decode windows. Waves that only check the plan and exit are excluded.", 13, MUTED),
            text(20, 421, "Trial 222 processes four values per thread. Device time, model quality and energy remain unmeasured.", 13, MUTED)]
    return page(880, 441, "DeepSeek V4.1 Flash 1214 · Quantizing expert activations",
                "Maya-XS · Compiled gfx906 instructions and registers · Window widths 2 to 16", out)


def lane145_chart():
    with open(os.path.join(DATA, "maya-lane145.csv"), encoding="utf-8") as f:
        counts = {(int(r["capacity"]), r["mode"]): r for r in csv.DictReader(f)}
    out = [text(20, 86, "Capacity", 13, weight="600")]
    cols = (("ds_loads", "LDS read sites", 16), ("waits", "Wait sites", 60),
            ("vgpr", "Vector registers", 80), ("sgpr", "Scalar registers", 100))
    for j, (field, label, top) in enumerate(cols):
        x = 138 + 180*j
        out.append(text(x, 86, label, 13, weight="600"))
        for i, size in enumerate((4, 3, 2)):
            y = 124 + i*68
            if not j:
                out += [f'<path d="M20 {y-24}H840" stroke="{GRID}"/>',
                        text(20, y+1, f"{size} entries", 14, weight="600"),
                        text(20, y+21, "Base width" if not i else "With 143", 12, MUTED)]
            for idx, (mode, fill) in enumerate((("block", MUTED), ("wave", BLUE))):
                n = counts[size, mode][field]
                w = int(n)*122/top
                z = y + idx*21
                out += [f'<rect x="{x}" y="{z-11}" width="{w:.1f}" height="12" rx="2" fill="{fill}"/>',
                        text(x+w+7, z, n, 13, fill, weight="600")]
    out += [text(20, 320, "Block exchange", 13, MUTED, weight="600"),
            text(150, 320, "Wave exchange", 13, BLUE, weight="600"),
            text(290, 320, "Each panel starts at zero. All six kernels compile without spills.", 13, MUTED),
            text(20, 344, "Each wave fetches its own entry IDs. The extra reads and scalar registers could offset the saved barriers.", 13, MUTED)]
    return page(860, 364, "DeepSeek V4.1 Flash 1214 · Sharing expert indices within a wave",
                "gfx906 · Persistent IQ1_S gate and up · Static compiler counts · Hardware timing pending", out)


def bonus166_chart():
    with open(os.path.join(DATA, "maya-bonus166.csv"), encoding="utf-8") as f:
        rows = {(r["task"], int(r["width"])): r for r in csv.DictReader(f)}
    out = legend([("Every proposal accepted", BLUE), ("At least one rejected", "#a9b5c3")], 20, 84)
    out.append(text(840, 84, "Width includes one target position", 12, MUTED, "end"))
    for i, (task, label) in enumerate((("A1", "A1 agent"), ("B1", "B1 coding"))):
        x = 20 + i * 421
        out += [text(x, 120, label, 15, weight="600"),
                text(x+382, 120, "Full windows", 12, MUTED, "end")]
        for w in range(2, 7):
            r = rows[task, w]
            y = 152 + 40*(w-2)
            if w == 6:
                out.append(f'<rect x="{x-6}" y="{y-17}" width="402" height="34" fill="#ddf4ff" rx="5"/>')
            out.append(text(x, y+5, f"Width {w}", 13, weight="600" if w == 6 else "normal"))
            start = x+66
            for name, color in (("full", BLUE), ("rejected", "#a9b5c3")):
                length = int(r[name]) * .184
                out.append(f'<rect x="{start:.2f}" y="{y-9}" width="{length:.2f}" height="18" fill="{color}"/>')
                start += length
            out.append(text(x+382, y+5, f"{r['full']} / {int(r['windows']):,}", 14, anchor="end", weight="600"))
    out += [text(20, 363, "At width six, 85.29% of A1 and 86.53% of B1 windows accepted all five proposals.", 14, weight="600"),
            text(20, 386, "Wider windows came from lookup alone. Counts cannot establish runtime eligibility or the cost of a wait.", 13, MUTED)]
    return page(860, 408, "DeepSeek V4.1 Flash 1214 · How often is the extra draw needed?",
                "Radeon VII · Passing single-session runs · Window counts from DSpark and lookup combined", out)


def requests164_chart():
    with open(os.path.join(DATA, "maya-requests164.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["quality"] == "pass" and r["turn"] != "0"]
    out = legend([("Current output", BLUE), ("If every rejected draft added a token in the same time", "#8250df")], 20, 84)
    out += [text(20, 119, "Task and turn", 13, weight="600"),
            text(158, 119, "Effective decode seconds to save", 13, weight="600"),
            text(682, 119, "Current", 13, anchor="end", weight="600"),
            text(820, 119, "Hypothetical", 13, anchor="end", weight="600")]
    for j in range(0, 71, 10):
        x = 158 + 6*j
        out += [f'<path d="M{x} 138V496" stroke="{GRID}" stroke-dasharray="3 4"/>',
                text(x, 512, str(j), 12, MUTED, "middle")]
    for i, row in enumerate(rows):
        y = 154 + 39*i + (13 if i >= 4 else 0)
        out += [text(20, y+5, f"{row['task']}  ·  Turn {row['turn']}", 14, weight="600")]
        for field, dy, x, color in (("each_cut_s", -12, 682, BLUE), ("fixed_each_cut_s", 2, 820, "#8250df")):
            v = float(row[field])
            out += [f'<rect x="158" y="{y+dy}" width="{v*6:.2f}" height="10" rx="2" fill="{color}"/>',
                    text(x, y+5, f"{v:.2f} s", 14, color, "end", "600")]
    out += [f'<path d="M20 297H840" stroke="{GRID}"/>',
            text(20, 542, "Each request must reach 30 independently. Faster requests give no credit toward slower ones.", 13, MUTED)]
    return page(860, 562, "DeepSeek V4.1 Flash 1214 · Where is the gap to 30 tok/s?",
                "Radeon VII · One session at a time · Passing agent (A1) and coding (B1) runs · Fixed-round estimates", out)


def rounds142_chart():
    with open(os.path.join(DATA, "maya-rounds142.csv"), encoding="utf-8") as f:
        data = [r for r in csv.DictReader(f) if r["turn"] == "0"]
    x = lambda ms: 56 + (ms - 100) * 5.25
    y = lambda n: 364 - (n - 2) * 72
    out = [text(20, 84, "Tokens per round", 12, MUTED),
           text(263, 407, "Effective ms per round", 12, MUTED, "middle")]
    for n in (2, 3, 4, 5):
        out.extend([text(43, y(n)+4, str(n), 12, MUTED, "end"),
                    f'<path d="M56 {y(n)}H476" stroke="{GRID}"/>'])
    for ms in (100, 120, 140, 160, 180):
        out += [text(x(ms), 385, str(ms), 12, MUTED, "middle"),
                f'<path d="M{x(ms)} 104V364" stroke="{GRID}"/>']
    for rate in (20, 25, 30):
        color = BLUE if rate == 30 else GREY
        out += [f'<path d="M56 {y(rate/10):.1f}L476 {y(.18*rate):.1f}" fill="none" '
                f'stroke="{color}" stroke-width="1.7" stroke-dasharray="6 4"/>',
                text(483, y(.18*rate)+4, str(rate), 13, color, weight="600")]
    out += [text(493, 91, "tok/s", 12, MUTED, "middle")]
    for i, row in enumerate(data):
        t = float(row["effective_ms_per_round"])
        n = float(row["tokens_per_round"])
        v = float(row["engine_tps"])
        label = ("A1 agent", "B1 coding", "B1 repeat")[i]
        color = (GREEN, BLUE, RED)[i]
        cy = 119 + 99*i
        out += [f'<circle cx="{x(t):.1f}" cy="{y(n):.1f}" r="8" fill="{color}" stroke="#fff" stroke-width="2"/>',
                f'<circle cx="550" cy="{cy-5}" r="6" fill="{color}"/>',
                text(566, cy, label, 14, weight="600"), text(836, cy, f"{v:.2f} tok/s", 14, color, "end", "600"),
                text(566, cy+21, f"{n:.3f} tokens in {t:.2f} ms per round", 13, MUTED),
                text(566, cy+42, ("Passed all four turns", "Passed all five turns and 16 tests",
                                  "Failed exact rename · excluded")[i], 12, color)]
    out.append(text(20, 439, "Dashed lines show equal rates. Round counts are reconstructed from verified rows and offered drafts.", 12, MUTED))
    return page(860, 459, "DeepSeek V4.1 Flash 1214 · Why the coding repeat looked faster",
                "Radeon VII · Rank 131 · One session at a time · All three runs used the same engine build", out)


def maya_burst302_chart():
    from maya_burst302 import check, schedule
    with open(os.path.join(DATA, "maya-burst302.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    check(rows)
    out = [text(20, 84, "Matrix", weight="600"), text(123, 84, "Waves", weight="600"),
           text(218, 84, "Control · reads per group", weight="600"),
           text(531, 84, "Trial · reads per group", weight="600")]
    for i, (name, size) in enumerate((("IQ1_S", 2304000), ("IQ2_XXS", 3041280))):
        waves = list(schedule(size))
        y = 116 + 112 * i
        out.append(text(20, y, name, 14, weight="600"))
        for start, count in ((0, 90), (90, 150)):
            cy = y if not start else y + 32
            out.append(text(123, cy, str(count), 13))
            for x, widths, color in zip((218, 531), waves[start], (MUTED, BLUE)):
                for n in widths:
                    width = 21 * n - 3
                    out.append(f'<rect x="{x}" y="{cy-16}" width="{width}" height="22" rx="3" fill="{color}"/>')
                    out.append(text(x + width / 2, cy, str(n), 13, "#ffffff", "middle", "600"))
                    x += 21 * n
        for j, x in enumerate((218, 531)):
            total = sum(len(w[j]) for w in waves)
            out.append(text(x, y + 62, f"{total:,} groups per matrix", 12, (MUTED, BLUE)[j], weight="600"))
    out.append(text(20, 327, "Each read moves 1 KiB across 64 lanes. The total bytes and number of vector waits stay the same.", 12))
    out.append(text(20, 350, f"Vector registers per thread rise from {rows[0]['vgpr_count']} to {rows[1]['vgpr_count']}. "
                    "The effect on bandwidth, power and session speed is unmeasured.", 12, MUTED))
    return page(860, 370, "DeepSeek Maya-XS · Loading one expert matrix from host RAM",
                "Radeon VII · 60 blocks of 256 threads · Predicted schedule from the HIP build · No device timing", out)


def fetch_hip_chart():
    from maya_fetch_hip import check, coverage
    with open(os.path.join(DATA, "maya-fetch-hip.csv"), encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    check(data)
    out = [text(20, 85, "Reads", weight="600"), text(115, 85, "Vector registers", weight="600"),
           text(441, 85, "Waves / SIMD", anchor="middle", weight="600"),
           text(568, 85, "IQ1_S", anchor="middle", weight="600"),
           text(740, 85, "IQ2_XXS", anchor="middle", weight="600")]
    for i, row in enumerate(data[4:]):
        w = int(row["peak_loads"])
        vgprs = int(row["vgpr_count"])
        y = 116 + 37 * i
        color = BLUE if w == 3 else MUTED
        if w == 3:
            out.append(f'<rect x="11" y="{y - 19}" width="838" height="33" rx="4" fill="#ddf4ff"/>')
        out.extend([text(32, y + 3, str(w), 14, color, weight="600"),
                    f'<rect x="115" y="{y - 9}" width="{vgprs * 5}" height="12" rx="2" fill="{color}"/>',
                    text(124 + vgprs * 5, y + 2, str(vgprs), 13, color),
                    text(441, y + 3, row["occupancy"], 14, color, "middle")])
        for x, size in ((568, 2304000), (740, 3041280)):
            out.append(text(x, y + 3, f"{100 * coverage(w, size):.2f}%", 14, color, "middle"))
    out += [text(20, 343, "Blue marks the three-read candidate. Occupancy is the compiler limit per SIMD.", 12, MUTED),
            text(20, 363, "Percentages count vectors handled in complete groups with 60 blocks of 256 threads.", 12, MUTED)]
    return page(860, 386, "Radeon VII · Reading routed experts from host memory",
                "HIP for gfx906 · Static register use and modeled coverage per matrix · No device timing", out)


def q6_chart():
    with open(os.path.join(DATA, "maya-q6-isa.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pairs = list(zip(rows[::2], rows[1::2]))
    colors = [BLUE, "#d3dce6", ORANGE]
    out = [text(20, 86, "Compiler metric", 13, weight="600"),
           text(204, 86, "34 matched kernel pairs", 13, weight="600")]
    for x, label, color in zip((667, 748, 834), ("Lower", "Same", "Higher"), (BLUE, MUTED, "#ad5000")):
        out.append(text(x, 86, label, 13, color, "end", "600"))
    for i, (label, key) in enumerate((
        ("Global load sites", "loads"), ("Memory wait sites", "vm_waits"),
        ("Vector registers", "vgpr_count"), ("Scalar registers", "sgpr_count"),
        ("Vector register spills", "vgpr_spill_count"), ("Code size", "code_bytes"),
        ("Integer dot sites", "dot4"))):
        y = 116 + 34*i
        changes = [int(b[key])-int(a[key]) for a, b in pairs]
        counts = [sum(v < 0 for v in changes), changes.count(0), sum(v > 0 for v in changes)]
        out.append(text(20, y, label, 14))
        left = 204
        for color, count in zip(colors, counts):
            width = count*11.5
            if count:
                out.append(f'<rect x="{left}" y="{y-13}" width="{width-1}" height="16" rx="2" fill="{color}"/>')
            left += width
        for x, color, count in zip((667, 748, 834), (BLUE, MUTED, "#ad5000"), counts):
            out.append(text(x, y, str(count), 14, color, "end", "600"))
    out += [text(20, 356, "Each kernel counts once. The graph gives equal weight to all column counts and dispatch modes.", 13, MUTED),
            text(20, 376, "Static counts only. Measuring decode speed, first-token latency and energy requires the card.", 13, MUTED)]
    return page(860, 396, "DeepSeek V4.1 Flash 1214 · Q6_K layout in Maya",
                "Packed vs original · Full HIP compilation for gfx906 · ROCm 7.2.4 device libraries · Clang 23.1.8", out)


def qwen4_head_chart():
    with open(os.path.join(DATA, "qwen4-head.csv"), encoding="utf-8") as f:
        entries = {(r["kernel"], int(r["columns"])): r for r in csv.DictReader(f) if r["rr"] == "2"}
    out = [text(20, 86, "Requested weight bytes per lane and block", 14, weight="600"),
           text(840, 86, "2,048 inputs · 248,320 rows", 13, MUTED, "end")]
    for j, high in enumerate((16, 8)):
        y = 119 + j*36
        out.append(text(20, y+5, ("0012 control", "Shared reads")[j], 14, weight="600"))
        x = 155
        for label, amount, color in (("Low bits", 16, BLUE), ("High bits", high, "#8250df"), ("Scales", 4, MUTED)):
            out += [f'<rect x="{x}" y="{y-13}" width="{amount*16}" height="27" fill="{color}"/>',
                    text(x+amount*8, y+5, f"{label} {amount}", 13, "#fff", "middle", "600")]
            x += amount*16
        out.append(text(x+13, y+5, f"{20+high} bytes", 14, weight="600"))
    out += [text(20, 196, "Both readers use the same 1,680 bytes per row in VRAM. The high bits move between lanes.", 13, MUTED),
            f'<path d="M20 214H840" stroke="{GRID}"/>']
    for x, name in ((74, "Columns"), (221, "VGPRs"), (385, "16-byte loads"), (565, "VM waits"), (752, "LGKM waits")):
        out.append(text(x, 243, name, 13, anchor="middle", weight="600"))
    for t in range(1, 5):
        a, b = entries["0012", t], entries["share", t]
        y = 247 + t*31
        out.append(text(74, y, str(t), 14, anchor="middle"))
        for x, field in ((221, "vgpr_count"), (385, "loads16"), (565, "vm_waits"), (752, "lgkm_waits")):
            before, after = int(a[field]), int(b[field])
            color = MUTED if before == after else BLUE if after < before else RED
            out.append(text(x, y, f"{before} / {after}", 14, color, "middle", "600"))
    out += [f'<path d="M20 389H840" stroke="{GRID}"/>',
            text(20, 416, "Control / shared · Each kernel adds four register exchanges. A wait can cover more than one counter.", 13, MUTED),
            text(20, 438, "The compiler counts instruction sites. Cache behavior, physical traffic and hardware speed remain unmeasured.", 13, MUTED)]
    return page(860, 458, "Qwen4-35B-A3B · Sharing Q6_K vocabulary reads on gfx906",
                "Verifier head · Native GGUF layout · Two rows per group · Complete HIP translation units", out)


def maya_attn_chart():
    from maya_attn199 import ACCESS
    step = 17
    def x(b):
        return 160 + b*step
    out = [text(20, 86, "Byte offset", 13, weight="600"),
           text(840, 86, "Bytes read", 13, anchor="end", weight="600")]
    for b in (0, 4, 8, 12, 14, 16, 20, 24, 28, 30, 32):
        out += [text(x(b), 86, str(b), 12, MUTED, "middle"),
                f'<path d="M{x(b)} 93V300" stroke="{GRID}" stroke-dasharray="3 4"/>']
    for j,(label,reads) in enumerate(zip(("Original", "Trial 199"), ACCESS)):
        y = 105 + j*127
        out += [text(20, y+18, label, 15, weight="600"),
                text(20, y+40, f"{len(reads)} loads", 13, MUTED),
                text(840, y+18, str(sum(w for _,w in reads)), 16, anchor="end", weight="600")]
        for i,(start,width) in enumerate(reads):
            top = y+33*i
            color = MUTED if not j else BLUE
            out.append(f'<rect x="{x(start)}" y="{top}" width="{step*width}" height="24" rx="3" fill="{color}"/>')
            out.append(text(x(start+width/2), top+17, str(width), 13, "#fff", "middle", "600"))
    out += [f'<rect x="{x(14)}" y="105" width="{step*2}" height="57" fill="#ffb258" fill-opacity="0.88"/>',
            f'<path d="M{x(15)} 162v20h-27" stroke="#995300" fill="none"/>',
            text(x(15)-34, 187, "Bytes 14 and 15 read twice", 13, "#995300", "end", "600"),
            f'<path d="M20 214H840" stroke="{GRID}"/>',
            text(20, 327, "Each lane uses the same 16 BF16 values in the same order. Counts describe the compiled instructions.", 13, MUTED),
            text(20, 348, "Cache misses, HBM traffic and time on Radeon VII remain unmeasured.", 13, MUTED)]
    return page(860, 370, "DeepSeek V4.1 Flash 1214 · Reading one key in sparse attention",
                "gfx906 · One lane of the 512-element dot product · LLVM 23.1.8 · Numbers inside bars are bytes", out)


def maya_hot_chart():
    from maya_shape200 import RESOURCES
    labels = ("Generic", "Fixed shape (200)", "Register pairs (202)")
    out = [text(20, 91, "Attention output", 14, weight="600"),
           text(206, 91, "Vector registers", 14, weight="600"),
           text(521, 91, "Machine code bytes", 14, weight="600")]
    for i, (name, row) in enumerate(zip(labels, RESOURCES)):
        y = 110 + 42*i
        out.append(text(20, y+17, name, 14, weight="600"))
        for x, col, width, end in ((206, 1, 202, 461), (521, 0, 237, 836)):
            color = (MUTED, "#337fb8", "#0550ae")[i]
            w = width*row[col]/RESOURCES[0][col]
            out += [f'<rect x="{x}" y="{y}" width="{w:.1f}" height="23" rx="3" fill="{color}"/>',
                    text(end, y+17, f"{row[col]:,}", 15, anchor="end", weight="600")]
    out += [f'<path d="M20 237H840" stroke="{GRID}"/>',
            text(20, 262, "Output memory operations per 512-value head", 14, weight="600")]
    for i, name in enumerate(labels[1:]):
        y = 278+38*i
        out.append(text(20, y+18, name, 14))
        for j, action in enumerate(("Write 2 KiB", "Block barrier", "Read 2 KiB", "Final write 2 KiB")):
            x = 206 + 159*j
            active = not i or j==3
            shade = ("#ddf4ff" if j==3 else "#eaeef2") if active else "#f6f8fa"
            out += [f'<rect x="{x}" y="{y}" width="151" height="27" rx="4" fill="{shade}"/>',
                    text(x+75, y+18, action if active else "Removed", 13,
                         "#0550ae" if j==3 else MUTED, "middle")]
    out.append(text(20, 372, "Counts describe instructions and requested bytes. Device traffic and decode speed remain unmeasured.", 13, MUTED))
    return page(860, 393, "DeepSeek V4.1 Flash 1214 · Finishing sparse attention in registers",
                "gfx906 · LLVM 23.1.8 · Three kernel builds for a single session · No reported spills", out)


def maya_dual_chart():
    from maya_stages import DATA as stage_dir, samples
    out = [text(20, 91, "Requested KV bytes per row for two heads", 14, weight="600"),
           text(837, 91, "Total", 14, anchor="end", weight="600")]
    for i, (name, keys, values) in enumerate((("Generic", 2176, 2048), ("Two loads (199)", 2048, 2048),
                                              ("Two heads (203)", 1024, 1024))):
        x, y = 173, 106 + i*37
        out += [text(20, y+18, name, 14), text(837, y+18, f"{keys+values:,}", 14, anchor="end", weight="600")]
        for label, amount, shade in (("Key",keys,BLUE), ("Value",values,MUTED)):
            w = amount/8
            out += [f'<rect x="{x}" y="{y}" width="{w}" height="26" fill="{shade}"/>',
                    text(x+w/2, y+18, f"{label} {amount:,}", 13, "#fff", "middle", "600")]
            x += w
    out += [f'<path d="M20 225H840" stroke="{GRID}"/>',
            text(20, 252, "Earlier Radeon VII measurements · Typical scope of the change", 15, weight="600"),
            text(20, 275, "Session", 13, MUTED), text(185, 275, "Samples at widths 4 to 7", 13, MUTED),
            text(450, 275, "KV time at those widths", 13, MUTED), text(836, 275, "Share of all layer time", 13, MUTED, "end")]
    for i,name in enumerate(("A1 agent","B1 coding")):
        rows = list(samples(stage_dir/f"maya-stages-114-{name[:2].lower()}-solo.csv"))
        eligible = [times[2] for _,_,width,times in rows if 4 <= width <= 7]
        share = 100*sum(eligible)/sum(sum(times) for *_,times in rows)
        y = 302 + 29*i
        out += [text(20, y, name, 14, weight="600"),
                text(185, y, f"{len(eligible):,} of {len(rows):,}", 14),
                text(450, y, f"{sum(eligible):,.2f} ms", 14),
                text(836, y, f"{share:.2f}%", 14, anchor="end", weight="600")]
    out += [text(20, 363, "Experiment 114 sampled one layer every third decode window. KV includes preparation, indexing and attention.", 13, MUTED),
            text(20, 384, "The new kernel covers part of that interval. Actual calls, HBM traffic and throughput await hardware tests.", 13, MUTED)]
    return page(860, 404, "DeepSeek V4.1 Flash 1214 · Sharing one KV row across two heads",
                "gfx906 · Compiled access patterns for a single session · 512 BF16 elements per row", out)


def dpp195_chart():
    with open(os.path.join(DATA, "gfx906-dpp195.csv"), encoding="utf-8") as f:
        rows = {(r["route"], r["variant"]): (int(r["waits"]), int(r["vgpr"])) for r in csv.DictReader(f)}
    with open(os.path.join(DATA, "qwen4-select194.csv"), encoding="utf-8") as f:
        common = {r["path"]: (int(r["lgkm_waits"]), int(r["vgpr_count"])) for r in csv.DictReader(f)
                  if r["variant"] == "control"}
    colors = (MUTED, "#8250df", BLUE)
    out = legend(list(zip(("Original", "Specialized", "Specialized with DPP"), colors)), 20, 84)
    out += [text(842, 84, "LLVM 23.1.8 · Complete kernel bodies", 12, MUTED, "end"),
            text(20, 118, "Router", 13, weight="600"),
            text(227, 118, "Wait instructions with an LGKM counter", 13, weight="600"),
            text(771, 118, "Vector registers", 13, anchor="middle", weight="600")]
    cases = (("publish64", "DeepSeek", "Select and publish"),
             ("fast32", "Qwen4 · 32 lanes", "Select"), ("fast64", "Qwen4 · 64 lanes", "Select"),
             ("plan32", "Qwen4 · 32 lanes", "Select and plan"), ("plan64", "Qwen4 · 64 lanes", "Select and plan"))
    for j, (route, model, stage) in enumerate(cases):
        top = 140 + j*71
        orig = rows[route, "block"] if j == 0 else common[route[:-2]]
        trial = rows[route, "route190" if j == 0 else "select194"]
        out += [f'<path d="M20 {top-12}H840" stroke="{GRID}"/>',
                text(20, top+15, model, 14, weight="600"), text(20, top+34, stage, 13, MUTED)]
        for i, ((waits, regs), color) in enumerate(zip((orig, trial, rows[route,"dpp195"]), colors)):
            y = top + i*18
            out += [f'<rect x="227" y="{y-4}" width="{waits*3}" height="11" rx="2" fill="{color}"/>',
                    text(236+waits*3, y+6, str(waits), 13, color, weight="600"),
                    text(771, y+6, str(regs), 13, color, "middle", "600")]
    out += [f'<path d="M20 483H840" stroke="{GRID}"/>',
            text(20, 508, "The original Qwen4 selector is shared by the two lane counts. DPP exchanges values within a 16-lane row.", 13, MUTED),
            text(20, 530, "DeepSeek still has more wait sites than the original. Counts include fallback paths. GPU timing is pending.", 13, MUTED)]
    return page(860, 552, "Expert selection on gfx906 · How many waits remain in the compiled code?",
                "DeepSeek V4.1 Flash 1214 and Qwen4-35B-A3B · Static instruction counts · Lower counts can still run slower", out)


def qwen4_pair_chart():
    with open(os.path.join(DATA, "qwen4-pair163.csv"), encoding="utf-8") as f:
        rows = {(r["kernel"], int(r["columns"])): r for r in csv.DictReader(f) if r["rr"] == "2"}
    out = legend([("Original", MUTED), ("Paired reduction", BLUE)], 20, 84)
    out.append(text(840, 84, "Full HIP build · 2 rows per group · Wave64", 12, MUTED, "end"))
    for x, label in ((20, "Columns"), (109, "Exchange instructions"), (411, "LGKM waits"),
                     (553, "VM waits"), (690, "Vector registers")):
        out.append(text(x, 119, label, 13, weight="600"))
    for t in range(1, 7):
        a, b = rows["0012", t], rows["pair163", t]
        y = 149 + (t - 1) * 47
        out.append(text(46, y + 4, str(t), 14, anchor="middle", weight="600"))
        for offset, r, k, color in ((-9, a, "bpermute", MUTED), (7, b, "swizzle", BLUE)):
            count = int(r[k])
            out += [f'<rect x="109" y="{y+offset-5}" width="{count*1.22:.2f}" height="11" rx="2" fill="{color}"/>',
                    text(117 + count * 1.22, y + offset + 5, str(count), 12, color, weight="600")]
        for x, k in ((448, "lgkm_waits"), (584, "vm_waits"), (740, "vgpr_count")):
            diff = int(b[k]) - int(a[k])
            color = RED if diff > 0 else BLUE if diff < 0 else MUTED
            out.append(text(x, y + 4, f"{a[k]} to {b[k]}", 14, color, "middle", "600" if diff > 0 else "normal"))
    with open(os.path.join(DATA, "qwen4-pair163-schedule.csv"), encoding="utf-8") as f:
        schedules = {(int(r["version"]), int(r["columns"])): r for r in csv.DictReader(f)}
    out += [f'<path d="M20 411H840" stroke="{GRID}"/>',
            text(20, 439, "Two paired schedules · Full rows, four passes", 16, weight="600"),
            text(840, 439, "Earlier (168) to current (170)", 12, MUTED, "end")]
    for i, label in enumerate(("Columns", "All wait instructions", "Of which vmcnt(0)")):
        out.append(text(20, 471 + 28 * i, label, 13, weight="600"))
    for t in range(1, 7):
        x = 225 + (t - 1) * 112
        out.append(text(x, 471, str(t), 13, anchor="middle", weight="600"))
        for i, field in enumerate(("full_waits", "full_vm_zero")):
            old, new = (schedules[v, t][field] for v in (168, 170))
            out.append(text(x, 499 + 28 * i, f"{old} to {new}", 13, BLUE if old != new else MUTED, "middle"))
    out.append(text(20, 560, "A wait can complete immediately. The instruction counts give no measure of time stalled.", 12, MUTED))
    return page(860, 580, "Qwen4-35B-A3B · Paired reductions in the Q6_K vocabulary head",
                "Static instruction sites on gfx906 · The number of global loads stays the same · GPU timing pending", out)


def qwen4_odd_chart():
    stages = ("Normalize", "Down and injection", "Up")
    colors = ("#7755ac", BLUE, "#576778")
    out = [text(22, 89, "Window", 13, weight="600"),
           text(836, 89, "Total blocks", 13, anchor="end", weight="600")]
    for x, name, color in zip((192, 358, 592), stages, colors):
        out += [f'<rect x="{x}" y="77" width="13" height="13" rx="2" fill="{color}"/>',
                text(x+20, 89, name, 13)]
    for idx, t in enumerate((5, 7)):
        for paired in (0, 1):
            y = 110 + 103*idx + paired*39
            blocks = (4*t, 33*((t+1)//2 if paired else t), 128)
            label = "Paired" if paired else "Original"
            out += [text(22, y+18, f"{t} positions", 14, weight="600"),
                    text(112, y+18, label, 13, MUTED),
                    text(836, y+18, str(sum(blocks)), 15, anchor="end", weight="600")]
            x = 192
            for count, color in zip(blocks, colors):
                w = 1.43*count
                out += [f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="27" fill="{color}"/>',
                        text(x+w/2, y+18, str(count), 13, "#fff", "middle", "600")]
                x += w
    out += [text(22, 316, "Each pair shares one weight read. A final unpaired position runs alone. All positions are verified.", 13, MUTED),
            text(22, 337, "Dynamic shared memory rises from 10 to 16 KiB per block. Device timing and energy remain unmeasured.", 13, MUTED)]
    return page(860, 355, "Qwen4-35B-A3B · Projection work per eligible verifier call",
                "gfx906 · One session · Blocks in a single launch · Numbers inside bars count blocks", out)


def qwen4_lds_chart():
    from qwen4_lds243 import table
    data = {(r['kernel'],r['mode']):r for r in table() if r['tn']=='4'}
    out = [text(x, 86, heading, 13, weight="600") for x, heading in (
        (20,"Projection"), (158,"Vector registers per thread"), (512,"Original"), (594,"Trial"),
        (682,"LDS read instructions"))]
    for i, label in enumerate(("BF16","HC-down","HC-up","Q4_K","Q6_K","IQ4_XS","Q5_K","Q8_0")):
        y = 116+i*37
        ctrl = data[label,'0']
        trial = data.get((label,'1'), data.get((label,'2')))
        out += [text(20, y+5, label, 14)]
        for r, dy, color, x in ((ctrl,-10,MUTED,538),(trial,1,BLUE,610)):
            if r:
                w = int(r['vgpr_count'])*2.55
                out += [f'<rect x="158" y="{y+dy}" width="{w:.1f}" height="9" fill="{color}"/>',
                        text(x, y+5, r['vgpr_count'], 14, color, "middle","600")]
        reads = ctrl['read_sites']+" to "+trial['read_sites'] if trial else "Unchanged"
        out += [text(744,y+5,reads,14,INK if trial else MUTED,"middle")]
    out += [text(20, 413, "Each active reader still loads 384 bytes of partial sums. Q5_K and Q8_0 keep their original code at this width.", 13),
            text(20, 434, "Counts from compiled gfx906 code. The device test will measure latency, quality and energy.", 13, MUTED)]
    return page(880,454,"Qwen4-35B-A3B · Sharing partial sums across four waves",
                "One session · 17 to 64 positions · Read counts cover only the final exchange · Gray original, blue trial",out)


def qwen4_hcq262_chart():
    from qwen4_hcq262 import load
    data = load()
    out = [text(x,85,heading,13,weight="600") for x,heading in (
        (20,"Positions"),(130,"Shared bytes per block"),(543,"Wait sites"),(656,"Instructions"),(801,"VGPRs"))]
    for i, (name,a,b) in enumerate(zip(("1","2","3 or 4"),data[:3],data[3:],strict=True)):
        y = 124+52*i
        out.append(text(43,y+4,name,14,weight="600",anchor="middle"))
        for r,dy,color in ((a,-16,MUTED),(b,1,BLUE)):
            size = int(r['group_segment_fixed_size'])
            w = size/15
            out += [f'<rect x="130" y="{y+dy}" width="{w:.1f}" height="15" rx="2" fill="{color}"/>',
                    text(130+w+7,y+dy+12,f"{size:,}",13,color,weight="600")]
        for x,key in ((578,"waits"),(697,"instructions"),(824,"vgpr_count")):
            left,right = [f"{int(r[key]):,}" for r in (a,b)]
            out.append(text(x,y+5,left if left==right else f"{left} to {right}",14,anchor="middle"))
    out += [f'<path d="M20 95 H860 M20 258 H860" stroke="{GRID}"/>',
            text(20,282,"Each trial kernel removes one block barrier and ten shared read instructions. Five lane exchanges sum the Q8 values.",13),
            text(20,305,"Three positions use the four-slot kernel. The timing impact of byte stores on Radeon VII is unknown.",13,MUTED)]
    return page(880,326,"Qwen4-35B-A3B · Writing Q8 blocks in the hyper-connection reader",
                "One sequence · Compiled gfx906 code · Gray original, blue trial · No timing data",out)


def qwen4_hcf266_chart():
    from qwen4_hcq262 import load_fold
    data = load_fold()
    out = [text(x,85,heading,13,weight="600",anchor=anchor) for x,heading,anchor in (
        (20,"Positions","start"),(130,"Wait instructions","start"),(536,"FP32 adds","middle"),
        (675,"All instructions","middle"),(815,"VGPRs","middle"))]
    for i, (name,a,b) in enumerate(zip(("1","2","3 or 4"),data[:3],data[3:],strict=True)):
        y = 124+52*i
        out.append(text(50,y+5,name,14,weight="600",anchor="middle"))
        for r,dy,color in ((a,-16,MUTED),(b,1,BLUE)):
            w = int(r['waits'])*1.55
            out += [f'<rect x="130" y="{y+dy}" width="{w:.1f}" height="15" rx="2" fill="{color}"/>',
                    text(130+w+7,y+dy+12,r['waits'],13,color,weight="600")]
        for x,key in ((536,"adds"),(675,"instructions"),(815,"vgpr_count")):
            left,right = [f"{int(r[key]):,}" for r in (a,b)]
            out.append(text(x,y+5,left if left==right else f"{left} to {right}",14,anchor="middle"))
    out += [f'<path d="M20 95 H860 M20 258 H860" stroke="{GRID}"/>',
            text(20,282,"The trial computes two possible sums per lane and selects one. Four slots also interleave independent reductions.",13),
            text(20,305,"Three positions use four slots. Device latency and energy per token still need measurement.",13,MUTED)]
    return page(880,326,"Qwen4-35B-A3B · Lane exchanges in the hyper-connection reader",
                "One sequence · Static gfx906 instructions · Gray original, blue trial · No timing data",out)


def qwen4_dense267_chart():
    from qwen4_dense267 import load
    data = load()
    pairs = {(a['format'],a['wk'],a['tp']):(a,b) for a,b in zip(data[:24],data[24:],strict=True)}
    out = [text(x,85,heading,13,weight="600",anchor=anchor) for x,heading,anchor in (
        (20,"Format","start"),(147,"Inputs","middle"),(251,"1 position","middle"),
        (372,"2 positions","middle"),(472,"3 or 4 positions","start"),(811,"VGPRs¹","middle"))]
    for i,(fmt,wk) in enumerate(sorted({(k[0], k[1]) for k in pairs})):
        y = 116+i*37
        out += [text(20,y+4,fmt,14,weight="600"),text(147,y+4,f"{2048*int(wk):,}",14,anchor="middle")]
        for x,tp in ((251,'1'),(372,'2')):
            a,b = pairs[fmt,wk,tp]
            out.append(text(x,y+4,f"{a['waits']} to {b['waits']}",14,anchor="middle"))
        a,b = pairs[fmt,wk,'4']
        for r,dy,color in ((a,-13,MUTED),(b,1,BLUE)):
            w = int(r['waits'])*3.9
            out += [f'<rect x="472" y="{y+dy}" width="{w:.1f}" height="12" rx="2" fill="{color}"/>',
                    text(479+w,y+dy+11,r['waits'],12,color,weight="600")]
        out.append(text(811,y+4,a['vgpr_count'],14,anchor="middle"))
    out += [f'<path d="M20 95 H860 M20 396 H860" stroke="{GRID}"/>',
            text(20,421,"¹ Vector registers at four slots. Every layout kept the same register count and number of 16-byte load instructions.",13),
            text(20,443,"Each group of lanes computes extra sums. Only a hardware test can establish the cost per token.",13,MUTED)]
    return page(880,462,"Qwen4-35B-A3B · Wait instructions in the narrow dense projections",
                "24 gfx906 layouts · One sequence · Gray original, blue trial · Static counts",out)


def qwen4_out_chart():
    from qwen4_out277 import table, geometry
    table()
    data = list(geometry())
    out = [text(x,86,label,13,weight="600") for x,label in
           ((20,"Rows"), (111,"Wave loads"), (341,"LDS writes"), (516,"Instructions"), (785,"Bytes"))]
    for pos in range(1,5):
        y = 124+56*(pos-1)
        out.extend([text(32,y+4,str(pos),16,weight="600"),
                    text(837,y+4,f"{pos*576:,}",15,anchor="end")])
        for i, color in enumerate((MUTED, BLUE)):
            row = data[2*(pos-1)+i]
            for x, field, scale in ((111,"loads",18), (341,"stores",12), (516,"instructions",1.08)):
                count = row[field]
                top = y-16+19*i
                out += [f'<rect x="{x}" y="{top}" width="{count*scale:.1f}" height="12" rx="2" fill="{color}"/>',
                        text(x+count*scale+7,top+11,str(count),13,color,weight="600")]
    out += [f'<path d="M20 97H860 M20 321H860" stroke="{GRID}"/>',
            text(20,348,"One 256-thread block. Each load also has a vector memory wait. Payload includes all active rows.",14),
            text(20,371,"Wave instructions between the two barriers only. GPU time and memory transactions remain unmeasured.",13,MUTED)]
    return page(880,392,"Qwen4-35B-A3B  ·  Loading activations for a Q4_K down projection",
                "gfx906  ·  512 values per row  ·  Gray copies one word per lane, blue copies three",out)


def qwen4_rows_chart():
    from qwen4_rows275 import table, wave_loads
    table()
    out = [text(x, 87, title, 13, weight="600") for x, title in (
        (20,"Copy"), (180,"Wave 0"), (311,"Wave 1"), (442,"Wave 2"), (573,"Wave 3"),
        (691,"Loads"), (772,"Row bytes"))]
    for i, (row, label, color) in enumerate(zip(wave_loads(), ("One word", "Three words"), (MUTED, BLUE))):
        y = 122+53*i
        out.append(text(20, y+5, label, 15, weight="600"))
        for wave, count in enumerate(row):
            x = 180+131*wave
            for n in range(count):
                out.append(f'<rect x="{x+25*n}" y="{y-11}" width="21" height="22" rx="3" fill="{color}"/>')
            out.append(text(x+83, y+5, str(count), 14, weight="600"))
        out += [text(710, y+5, str(sum(row)), 16, color, "middle", "600"),
                text(804, y+5, f"{sum(row)*(1+2*i)*64*4:,}", 15, INK, "middle", "600")]
    out += [text(20, 223, "Each mark represents one activation load issued by a 64-lane wave. Token index loads are excluded.", 14),
            text(20, 247, "The fourth wave can skip the copy. All four waves still take part in the dot products.", 14),
            text(20, 276, "Compiled loop and row layout · The device may split a wider load into multiple memory transactions.", 13, MUTED)]
    return page(880, 295, "Qwen4-35B-A3B · Loading one 2,048-value input row for an expert",
                "gfx906 · IQ4_XS gate and up · One live position in one block · GPU timing pending", out)


def qwen4_barrier_chart():
    from qwen4_barrier274 import table
    data = table()
    out = [text(20, 85, "Build", 14, weight="600"),
           text(232, 85, "Barriers per block", 14, weight="600"),
           text(462, 85, "Extra wait instructions per wave", 14, weight="600")]
    for j in range(4):
        out.append(text(511+94*j, 111, f"{j+1} " + ("entry" if not j else "entries"), 13, MUTED, "middle"))
    for i, (row, label, color) in enumerate(zip(data, ("Original", "Keep wait in place", "Let LLVM move it"),
                                               (MUTED, BLUE, ORANGE))):
        y = 141+39*i
        out.append(text(20, y+5, label, 14, weight="600"))
        for k in range(int(row["barriers"])):
            out.append(f'<rect x="{233+47*k}" y="{y-11}" width="43" height="22" rx="3" fill="{color}"/>')
        out.append(text(394, y+5, row["barriers"], 15, weight="600"))
        for j in range(4):
            extra = j if row["arm"] == "free274" else 0
            out.append(text(511+94*j, y+5, f"+{extra}" if extra else "0", 15,
                            "#9a4500" if extra else INK, "middle", "600"))
    out += [text(20, 268, "All three kernels have 367 static wait sites. Moving one inside the entry loop can make it run four times.", 14),
            text(20, 294, "Each entry is a position routed to the same expert. Counts describe one chunk. Device timing is pending.", 13, MUTED)]
    return page(880, 315, "Qwen4-35B-A3B · Removing one block barrier from IQ4_XS gate and up",
                "gfx906 · Mode 8 · Four waves per block · Instruction counts from compiled code", out)


def qwen4_fold_chart(down=False):
    if down:
        from qwen4_fold278 import table
        data = table()
    else:
        from qwen4_fold257 import TABLE, validate
        validate(TABLE.read_text())
        with TABLE.open() as stream:
            data = list(csv.DictReader(stream))
    keys = ("bpermute", "swizzle", "dpp_add", "dpp_move")
    colors = (MUTED, "#8250df", BLUE, "#11695b")
    labels = ("Indexed exchange", "Fixed exchange", "DPP add", "DPP move")
    out = legend(list(zip(labels, colors)), 137, 83)
    for i, (name, row) in enumerate(zip(("Original", "Trial"), data)):
        y = 110 + 37*i
        out.append(text(20, y+5, name, 14, weight="600"))
        x = 137
        for key, color in zip(keys, colors):
            n = int(row[key])
            if n:
                w = 3.75*n
                out += [f'<rect x="{x}" y="{y-13}" width="{w}" height="26" fill="{color}"/>',
                        text(x+w/2, y+5, str(n), 14, "#ffffff", "middle", "600")]
                x += w
    count = data[0]["bpermute"]
    out.append(text(20, 190, f"Both builds contain {count} lane transfers. In the trial, 60 of them also add two partial sums.", 14))
    for x, label, key in ((20,"Instructions","instructions"), (160,"Waits","waits"), (255,"No-ops","nops"),
                          (365,"LDS writes","lds_writes"), (498,"Registers (VGPR)","vgpr"),
                          (675,"Spills","spills"), (755,"Code bytes","code_bytes")):
        a, b = [int(row[key]) for row in data]
        out += [text(x, 227, label, 13, MUTED),
                text(x, 250, str(a) if a == b else f"{a} to {b}", 14, weight="600")]
    out.append(text(20, 287, "All counts cover the full compiled kernel. The paths for different group sizes run separately.", 13, MUTED))
    fmt, projection = ("Q4_K", "down projection") if down else ("IQ4_XS", "gate and up projections")
    return page(880, 308, f"Qwen4-35B-A3B · Combining data movement and addition in {fmt} experts",
                f"gfx906 · Mode 8 {projection} · Offline compiler comparison · GPU timing pending", out)


def qwen4_dest_chart():
    from qwen4_dest285 import geometry, table
    before, after = table()
    out = legend([("Reduction only", MUTED), ("Reuse addresses", BLUE)], 145, 83)
    out.append(text(20, 83, "Positions", 13, weight="600"))
    out.append(text(689, 83, "Extra lane reads", 13, MUTED))
    for i, row in enumerate(geometry()):
        y = 116 + 46 * i
        out.append(text(49, y+5, str(row["positions"]), 15, anchor="middle", weight="600"))
        for key, color, dy in (("original_wave_loads", MUTED, -10), ("shared_wave_loads", BLUE, 8)):
            count = row[key]
            w = count * 460 / 2048
            out += [f'<rect x="145" y="{y+dy-6}" width="{w}" height="12" rx="2" fill="{color}"/>',
                    text(155+w, y+dy+5, f"{count:,}", 13, color, weight="600")]
        out.append(text(733, y+5, f'{row["shared_lane_reads"]:,}', 14, MUTED, "middle"))
    out += [text(20, 298, "Each wave uses eight lane reads to share four 64-bit addresses, even for one position.", 14),
            text(20, 324, f'The kernel goes from {before["waits"]} to {after["waits"]} wait sites, '
                 f'{before["vgpr"]} to {after["vgpr"]} vector registers and '
                 f'{before["sgpr"]} to {after["sgpr"]} scalar registers. No spills.', 13, MUTED)]
    return page(880, 346, "Qwen4-35B-A3B · Wave loads for destination indices in Q4_K",
                "gfx906 · 2,048 output rows · Calculated for full row pairs · GPU timing pending", out)


def qwen4_sign_chart():
    from qwen4_sign305 import recorded
    _, rows = recorded()
    colors = (MUTED, BLUE)
    out = legend(list(zip(("Series 0067", "sign305"), colors)), 119, 85)
    out += [text(20, 85, "Positions", 14, weight="600"),
            text(658, 85, "Change", 14, anchor="end", weight="600"),
            text(760, 85, "Waits", 14, anchor="end", weight="600"),
            text(866, 85, "Change", 14, anchor="end", weight="600")]
    for i, pair in enumerate(zip(rows[:4], rows[4:])):
        y = 124+i*64
        out += [text(52, y+5, str(i+1), 16, INK, "middle", "600")]
        for r, color, dy in zip(pair, colors, (-10, 10)):
            count = r["instructions"]
            width = count*0.025
            waits = r["waits"]
            out += [f'<rect x="119" y="{y+dy-6}" width="{width:.2f}" height="12" rx="2" fill="{color}"/>',
                    text(128+width, y+dy+5, f"{count:,}", 13, color, weight="600"),
                    text(760, y+dy+5, f"{waits:,}", 13, color, "end")]
            if dy > 0:
                delta = 100*(count/pair[0]["instructions"]-1)
                diff = waits-pair[0]["waits"]
                out += [text(658, y+dy+5, f"{delta:+.1f}%", 13, BLUE, "end", "600"),
                        text(866, y+dy+5, f"{diff:+,}", 13, "#a64807" if diff > 0 else INK, "end", "600")]
    out += [f'<path d="M20 352 H866" stroke="{GRID}"/>',
            text(20, 379, "Each block produces 32 gate and up pairs for one expert. Several positions can come from one conversation.", 13),
            text(20, 403, "Counts from compiled code. Each wait can take a different time. Radeon VII speed, quality and energy remain unmeasured.", 13, MUTED)]
    return page(886, 424, "Qwen4-35B-A3B  ·  IQ2_XXS expert weights",
                "gfx906  ·  Wave instructions per full block  ·  2,048 inputs  ·  Nonzero output maxima", out)


def qwen4_probe_chart():
    from qwen4_probe import recorded
    data = recorded()
    out = [text(x, 86, heading, 13, weight="600") for x, heading in (
        (20, "Projection"), (199, "Experts"), (302, "Active wave instructions, millions"),
        (622, "Control to trial"), (765, "Reduction"))]
    for k, (family, label, comparison) in enumerate((
            ("qwen-iq2", "IQ2_XXS gate + up", "0067 to both307"),
            ("qwen-gate", "IQ4_XS gate + up", "fold257 to iq299"),
            ("qwen-down", "Q4_K down", "slots291 to batch298"))):
        y = 116 + 114*k
        out += [f'<path d="M20 {y-16} H863" stroke="{GRID}"/>',
                text(20, y+5, label, 14, weight="600"), text(20, y+26, comparison, 13, MUTED)]
        for i in range(3):
            cy = y+34*i
            samples = [r for r in data if r['family'] == family and r['shape'] == i+3
                       and r['modeled_wave_instructions']]
            control, trial = [r['modeled_wave_instructions']/1e6 for r in (samples[0], samples[-1])]
            out += [text(199, cy+5, str(samples[0]['experts']), 14),
                    f'<rect x="302" y="{cy-9}" width="{control*62:.2f}" height="8" fill="{MUTED}"/>',
                    f'<rect x="302" y="{cy+1}" width="{trial*62:.2f}" height="8" fill="{BLUE}"/>',
                    text(622, cy+5, f"{control:.3f} to {trial:.3f}", 13),
                    text(844, cy+5, f"{100*(1-trial/control):.2f}%", 14, BLUE, "end", "600")]
    out += legend([("Control", MUTED), ("Trial", BLUE)], 20, 461)
    out += [text(240, 461, "8 shared experts, 15 in a mixed window or 32 distinct experts.", 13),
            text(20, 488, "Full blocks with row work only. Gate counts assume nonzero maxima. Device time and energy remain unmeasured.", 13, MUTED)]
    return page(885, 509, "Qwen4-35B-A3B  ·  How expert reuse changes the projected savings",
                "gfx906  ·  One conversation  ·  Four positions  ·  Eight selections each  ·  Embedding width 2,048", out)


def qwen4_fold307_chart():
    from qwen4_fold307 import recorded
    _, rows = recorded()
    labels = ("Series 0067", "Sign table", "Reduction", "Both")
    colors = (MUTED, "#8556a8", "#237b72", BLUE)
    out = [text(x, 86, heading, 13, weight="600") for x, heading in (
        (20, "Positions"), (106, "Build"), (222, "Wave instructions"), (562, "Wait instructions"))]
    out.append(text(858, 86, "Total vs 0067", 13, anchor="end", weight="600"))
    for i in range(4):
        y = 113 + 108*i
        out.append(text(49, y+34, str(i+1), 18, anchor="middle", weight="600"))
        for j, (row, label, color) in enumerate(zip(rows[i::4], labels, colors)):
            cy = y + 23*j
            out.append(text(106, cy+4, label, 13, color, weight="600"))
            for key, x, scale in (("instructions", 222, 266/16500), ("waits", 562, 143/1450)):
                count = row[key]
                width = count*scale
                out += [f'<rect x="{x}" y="{cy-6}" width="{width:.1f}" height="12" rx="2" fill="{color}"/>',
                        text(x+width+7, cy+4, f"{count:,}", 13, color, weight="600")]
            if j:
                delta = 100*(row['instructions']/rows[i]['instructions']-1)
                out.append(text(858, cy+4, f"{delta:.1f}%", 13, color, "end", "600"))
        out.append(f'<path d="M20 {y+88}H860" stroke="{GRID}"/>')
    out += [text(20, 551, "Both changes together give the fewest instructions at every width.", 14, weight="600"),
            text(20, 573, "Wait counts include waits that could finish immediately. GPU timing and energy are pending.", 13, MUTED)]
    return page(880, 594, "Qwen4-35B-A3B · IQ2_XXS gate and up projections",
                "gfx906 · One expert · Four waves per block · Nonzero output maxima · Counts from compiled paths", out)


def qwen4_iq_chart():
    from qwen4_iq299 import recorded
    _, rows = recorded()
    colors = (MUTED, "#397c88", BLUE)
    out = legend(list(zip(("fold257", "read299", "iq299"), colors)), 119, 85)
    out += [text(20, 85, "Positions", 14, weight="600"),
            text(711, 85, "vs 257", 14, anchor="end", weight="600"),
            text(850, 85, "Waits", 14, anchor="end", weight="600")]
    for i, group in enumerate(zip(rows[:4], rows[4:8], rows[8:])):
        y = 131 + i*72
        out.append(text(53, y+5, str(i+1), 16, INK, "middle", "600"))
        for r, color, dy in zip(group, colors, (-18, 0, 18)):
            count = r["instructions"]
            width = count*0.033
            delta = 100*(count/group[0]["instructions"]-1)
            out += [f'<rect x="119" y="{y+dy-6}" width="{width:.2f}" height="12" rx="2" fill="{color}"/>',
                    text(128+width, y+dy+5, f"{count:,}", 13, color, weight="600"),
                    text(711, y+dy+5, f"{delta:+.1f}%" if dy != -18 else "base", 13, color, "end"),
                    text(850, y+dy+5, str(r["waits"]), 13, color, "end")]
    out += [f'<path d="M20 389 H851" stroke="{GRID}"/>',
            text(20, 414, "One group at one expert, four waves per block, nonzero maxima. Both trials request 24 bytes per lane instead of 21.", 13),
            text(20, 438, "Counts from compiled code. Wait duration, task quality, energy and speed on Radeon VII remain unmeasured.", 13, MUTED)]
    return page(871, 458, "Qwen4-35B-A3B  ·  IQ4_XS gate and up projections",
                "gfx906  ·  Wave instructions per full block  ·  2,048 inputs  ·  32 output pairs", out)


def qwen4_batch_chart():
    import qwen4_slots291 as slots
    import qwen4_batch298 as batch
    first = slots.recorded()[1][:4]
    data = batch.recorded()[1]
    colors = (MUTED, "#397c88", BLUE)
    out = legend(list(zip(("fold278", "slots291", "batch298"), colors)), 135, 85)
    out += [text(20, 85, "Positions", 14, weight="600"),
            text(649, 85, "vs 291", 14, anchor="end", weight="600"),
            text(851, 85, "Waits per block", 14, anchor="end", weight="600")]
    for i, group in enumerate(zip(first, data[:4], data[4:])):
        y = 131 + i*72
        out.append(text(53, y+5, str(i+1), 16, INK, "middle", "600"))
        for r, color, dy in zip(group, colors, (-18, 0, 18)):
            count = r["instructions"]
            width = count*0.042
            out += [f'<rect x="135" y="{y+dy-6}" width="{width:.2f}" height="12" rx="2" fill="{color}"/>',
                    text(144+width, y+dy+5, f"{count:,}", 13, color, weight="600")]
        before, after = group[1:]
        delta = 100*(after["instructions"]/before["instructions"]-1)
        out += [text(649, y+5, f"{delta:+.1f}%", 15, BLUE, "end", "600"),
                text(789, y+5, f'{before["waits"]} to {after["waits"]}', 14, INK, "middle")]
    out += [f'<path d="M20 389 H851" stroke="{GRID}"/>',
            text(20, 414, "One to four positions at the same expert in one window. Changes and waits compare batch298 with slots291.", 13),
            text(20, 438, "The count covers four waves and 64 full output rows. Radeon timing, task quality and energy are pending.", 13, MUTED)]
    return page(871, 458, "Qwen4-35B-A3B  ·  Reusing Q4_K weights across positions",
                "gfx906  ·  Compiled wave instructions per active down block  ·  One expert group", out)


def qwen4_slots_chart():
    from qwen4_slots291 import recorded
    _,data = recorded()
    out = legend([("Control",MUTED),("Trial",BLUE)],130,83)
    out.extend([text(20,83,"Positions",13,weight="600"),text(615,83,"Change",13,INK,"end","600"),
                text(833,83,"Vector loads per block",13,INK,"end","600")])
    for i,(before,after) in enumerate(zip(data[:4],data[4:])):
        y = 116+i*46
        out.append(text(50,y+5,str(before["positions"]),15,INK,"middle","600"))
        for row,color,dy in [(before,MUTED,-9),(after,BLUE,9)]:
            count = row["instructions"]
            w = count*0.04
            out.extend([f'<rect x="130" y="{y+dy-6}" width="{w:.2f}" height="12" rx="2" fill="{color}"/>',
                        text(139+w,y+dy+5,f"{count:,}",13,color,weight="600")])
        delta = 100*(after["instructions"]/before["instructions"]-1)
        out.extend([text(615,y+5,f"{delta:+.1f}%",14,BLUE if delta<0 else RED,"end","600"),
                    text(753,y+5,f'{before["vector_loads"]} to {after["vector_loads"]}',14,INK,"middle")])
    out.extend([f'<path d="M20 284 H834" stroke="{GRID}"/>',
                text(20,307,"For one position the loop reuses its input across four passes. Wider weight reads increase bytes per lane.",13),
                text(20,329,"Counts follow the compiled branches for 64 output rows. GPU time, memory traffic and power remain unmeasured.",12,MUTED)])
    return page(854,348,"Qwen4-35B-A3B · Instructions per Q4_K down block",
                "gfx906 · four waves per block · positions routed to one expert · fold278 compared with slots291",out)


def qwen4_wide_chart():
    from qwen4_wide252 import table
    data = {(r['kernel'], int(r['mode'])):r for r in table()}
    out = [text(x, 86, heading, 13, weight="600") for x, heading in (
        (20,"Projection"), (125,"Build"), (323,"VGPRs"), (408,"Spills"),
        (492,"LDS reads"), (626,"Wait instructions"), (809,"Code bytes"))]
    for i, label in enumerate(("Q5_K","Q8_0")):
        for j,(name,color) in enumerate((("Control",MUTED),("Scheduling",BLUE),("With exchange",GREEN))):
            r = data[label,j]
            y = 116 + 119*i + 34*j
            if not j:
                out.append(text(20,y+4,label,14,weight="600"))
            out.append(text(125,y+4,name,14,color,weight="600"))
            for x,key in ((343,"vgpr_count"),(425,"vgpr_spill_count"),(525,"read_sites"),(842,"text_bytes")):
                out.append(text(x,y+4,f'{int(r[key]):,}',14,INK,"middle"))
            w = int(r['waits'])*2.65
            out += [f'<rect x="626" y="{y-7}" width="{w:.1f}" height="14" fill="{color}" rx="2"/>',
                    text(634+w,y+4,r['waits'],14,color,weight="600")]
    out += [f'<path d="M20 209 H884 M20 327 H884" stroke="{GRID}"/>',
            text(20,351,"Reads cover the final exchange. Each reader still loads 384 bytes. Waits cover the entire kernel.",13),
            text(20,373,"One window of 17 to 64 positions. These are compiler counts. Device timings are pending.",13,MUTED)]
    return page(904,394,"Qwen4 · Scheduling and shared memory on Radeon VII",
                "gfx906 · LLVM 23.1.8 · Wide Q5_K and Q8_0 projections · 17 other kernels unchanged",out)


def qwen4_hc_chart():
    from qwen4_hc235 import table
    out = [text(x, 85, heading, 13, weight="600") for x, heading in (
        (20, "HC read"), (137, "Position slots"), (515, "Products"), (645, "VGPRs"), (743, "LDS bytes"))]
    for i, row in enumerate(reversed(table())):
        y = 120 + 51*i
        out += [text(20, y+5, ("Control", "Trial 235")[i], 14)]
        for j in range(int(row["tp"])):
            color = BLUE if j < 3 else "#78569f"
            x = 137 + j*84
            out += [f'<rect x="{x}" y="{y-15}" width="81" height="30" fill="{color}"/>',
                    text(x+40, y+4, ("1", "2", "3", "Repeat 3")[j], 13, "#fff", "middle", "600")]
        out += [text(547, y+5, f'{int(row["products"])/1e6:.2f} M', 14, INK, "middle", "600"),
                text(666, y+5, row["vgpr_count"], 14, INK, "middle"),
                text(774, y+5, f'{int(row["group_segment_fixed_size"]):,}', 14, INK, "middle")]
    out += [text(20, 214, "Each slot computes all three projections. Removing the repeat saves 4,227,072 products per eligible call.", 13),
            text(20, 236, "Compiler counts show vector registers per thread and shared memory per block. Device timing is pending.", 13, MUTED)]
    return page(860, 257, "Qwen4-35B-A3B · Verifying three positions in one session",
                "gfx906 · Hyper-connection read with injection · Both kernels read the same BF16 weights", out)


def qwen4_mixed_chart():
    with open(os.path.join(DATA, "qwen4-mixed216.csv"), encoding="utf-8") as f:
        wave, narrow, mixed = csv.DictReader(f)
    out = [text(x, 83, title, 13, weight="600") for x, title in (
        (20, "MTP graph"), (164, "Logical weight reads"), (577, "Launches"), (690, "VGPRs per thread"))]
    for i, (name, kernels, colors) in enumerate((
            ("Original", (wave, narrow), (MUTED, "#7656a5")), ("Trial 216", (mixed,), (BLUE,)))):
        y = 116 + 52*i
        out.append(text(20, y+5, name, 14))
        total = 0
        for row, color in zip(kernels, colors):
            size = int(row["logical_weight_bytes"])/1048576
            x = 164 + total*36
            out += [f'<rect x="{x}" y="{y-14}" width="{size*36}" height="28" fill="{color}"/>',
                    text(x+size*18, y+4, row["columns"]+" columns", 13, "#fff", "middle", "600")]
            total += size
        calls = sum(int(r["launches_including_quantizer"]) for r in kernels)
        out += [text(164+total*36+8, y+5, f"{total:.2f} MiB", 14, weight="600"),
                text(606, y+5, str(calls), 14, INK, "middle"),
                text(740, y+5, " / ".join(r["vgpr"] for r in kernels), 14, INK, "middle")]
    out += [text(20, 214, "Each projection has a quantization launch. The original kernels use different orders for their floating-point sums.", 12),
            text(20, 235, "The trial keeps both orders. The register counts come from compiled gfx906 code. Device timing is pending.", 12, MUTED)]
    return page(860, 254, "Qwen4-35B-A3B · One weight pass for three draft positions",
                "Q4 Lite · Hidden projection in one session · Four hidden streams per position", out)


def qwen4_half_chart():
    from qwen4_half221 import table
    out = [text(x, 86, title, 13, weight="600") for x, title in (
        (20, "Row layout"), (185, "VGPRs per thread"), (468, "Waves"), (575, "Weights"), (713, "Activations"))]
    for i, (row, label, color) in enumerate(zip(table(), ("216 · 16 lanes", "221 · 32 lanes"), (MUTED, BLUE))):
        y = 116 + 47*i
        width = 2*row["vgpr"]
        waves = row["blocks"] * row["threads"] // 64
        out += [text(20, y+5, label, 15),
                f'<rect x="185" y="{y-13}" width="{width}" height="26" fill="{color}"/>',
                text(193+width, y+5, str(row["vgpr"]), 14, weight="600"),
                text(484, y+5, f"{waves:,}", 14, INK, "middle"),
                text(603, y+5, f'{row["lane_weight_bytes"]/1048576:.2f} MiB', 14, INK, "middle"),
                text(750, y+5, f'{row["activation_bytes"]/1048576:.0f} MiB', 14, INK, "middle")]
    out += [text(20, 212, "Both read each signed weight once. The second layout repeats some scale loads to reduce register use.", 13),
            text(20, 234, "Bytes sum the loads requested by all lanes. Cache traffic, execution time and energy need device tests.", 13, MUTED)]
    return page(860, 253, "Qwen4-35B-A3B · Splitting a weight block between two lanes",
                "gfx906 · One session · Three draft positions · Compiled registers and loads per projection", out)


def qwen4_wave_chart():
    with open(os.path.join(DATA, "qwen4-wave212.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = [text(20,88,"Projection",13,weight="600"), text(191,88,"Weights per round",13,weight="600"),
           text(415,88,"VGPRs per thread",13,weight="600"), text(636,88,"VM waits in code",13,weight="600")]
    for i, (row, label, color) in enumerate(zip(rows, ("Original, 8 + 8", "210, all 16", "212, pairs", "212, groups of 8"),
                                                 (GREY, MUTED, BLUE, "#7956ad"))):
        y = 116 + 39*i
        out.append(text(20,y+4,label,14))
        mb = int(row["weight_bytes"]) / 1048576
        for x, scale, value, caption in [(191,8.5,mb,f"{mb:.2f} MiB"),
                                         (415,127,int(row["vgpr"]),row["vgpr"]),
                                         (636,17,int(row["vm_waits"]),row["vm_waits"])]:
            length = (129 if x == 191 else 155) * value / scale
            out.extend([f'<rect x="{x}" y="{y-8}" width="{length:.2f}" height="15" rx="2" fill="{color}"/>',
                        text(x+length+7,y+4,caption,13,weight="600")])
    out.extend([text(20,274,"Weight reads are logical bytes for one four-row round. Registers and wait instructions refer to one kernel.",13),
                text(20,295,"The original launches the projection twice. The other paths launch it once. Device timing is pending.",13,MUTED)])
    return page(860,314,"Qwen4-35B-A3B · Sharing inputs across two output rows",
                "MTP hidden projection · One session · Compiled for Radeon VII with LLVM 23.1.8",out)


def qwen4_mapped_chart():
    with open(os.path.join(DATA, "qwen4-mapped205.csv"), encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if int(r["capacity"])==4]
    out = [text(20,86,"Rows",13,weight="600"),text(110,86,"Blocks in one launch",13,weight="600"),
           text(668,86,"Original",13,INK,"end","600"),text(753,86,"Trial",13,INK,"end","600"),
           text(838,86,"Fewer",13,INK,"end","600")]
    for v in range(0,225,56):
        x = 110+2*v
        out.extend([text(x,108,str(v),11,MUTED,"middle"),
                    f'<path d="M{x} 116V304" stroke="{GRID}" stroke-dasharray="3 4"/>'])
    for i,r in enumerate(cases):
        y = 124+47*i
        a,b = int(r["control_blocks"]),int(r["trial_blocks"])
        out.extend([text(20,y+18,r["width"],14),
                    f'<rect x="110" y="{y}" width="{2*a}" height="12" rx="2" fill="{GREY}"/>',
                    f'<rect x="110" y="{y+15}" width="{2*b}" height="12" rx="2" fill="{BLUE}"/>',
                    text(668,y+18,str(a),14,INK,"end"),
                    text(753,y+18,str(b),14,BLUE,"end","600"),
                    text(838,y+18,f"{100*(1-b/a):.1f}%",14,INK,"end")])
    out.extend([text(20,327,"The residual keeps its original blocks. The full window also avoids 20 duplicate word stores.",13),
                text(20,349,"Q4 Lite · Static counts checked on CPU · Timing on a Radeon VII is pending",12,MUTED)])
    return page(860,367,"Qwen4-35B-A3B · Copying inputs to the draft model",
                "Four-row capacity · Original grid in gray, compact grid in blue · 256 threads per block",out)


def qwen4_narrow_chart():
    with open(os.path.join(DATA, "qwen4-isa.csv"), encoding="utf-8") as f:
        cells = {(r["format"], r["n_in"], r["variant"]): r for r in csv.DictReader(f) if r["case"] == "three"}
    out = [text(x, 82, name, 13, weight="600", anchor=anchor) for x, name, anchor in (
        (20, "Format", "start"), (156, "Inputs", "end"), (200, "Vector registers", "start"),
        (618, "VGPRs", "end"), (725, "Dot sites", "end"), (834, "Spills", "end"))]
    out += legend([("0066", GREY), ("Three columns", BLUE)], 348, 82)
    for i, (fmt, n) in enumerate([(k, w) for k in ("Q8_0", "Q4_K", "Q5_K", "IQ4_XS")
                                  for w in ("2048", "4096")]):
        y = 110 + 35*i
        a, b = [cells[fmt, n, v] for v in ("base", "trial")]
        out += [text(20, y, fmt, 14), text(156, y, n, 14, anchor="end")]
        for j, (r, color) in enumerate(((a, GREY), (b, BLUE))):
            out.append(f'<rect x="200" y="{y - 14 + 10*j}" width="{int(r["vgpr_count"])*1.5}" '
                       f'height="8" fill="{color}" rx="2"/>')
        for x, col in ((618, "vgpr_count"), (725, "v_dot4_i32_i8"), (834, "vgpr_spill_count")):
            out += [text(x - 39, y, a[col], 14, MUTED, "end"),
                    text(x - 32, y, "/", 14, MUTED, "middle"),
                    text(x, y, b[col], 14, BLUE, "end", "600")]
    out += [text(20, 391, "Each comparison keeps the same weight rows per pass. Compare within a row only.", 13, MUTED),
            text(20, 411, "Dot sites count static signed four-byte dot instructions. Runtime, output quality and energy require device tests.", 13, MUTED)]
    return page(860, 430, "Qwen4 · Removing the duplicate column from three-row verification",
                "Device-only compiler probe · gfx906 wave64 · Clang 23.1.8 · -O3 · Common output widths", out)


def qwen4_reset_chart():
    with open(os.path.join(DATA, "qwen4-reset182.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["input"] == "code"]
    out = legend([("Full clear", MUTED), ("Request marker", BLUE)], 20, 85)
    out.append(text(840, 85, "Median milliseconds · 16 pairs per cell", 12, MUTED, "end"))
    for x, label in ((20, "Input tokens"), (170, "V1 · 48 MiB"), (516, "V2 · 96 MiB")):
        out.append(text(x, 117, label, 14, weight="600"))
    for i, n in enumerate(sorted(set(int(r["tokens"]) for r in rows))):
        y = 149 + i * 46
        out.append(text(20, y+5, f"{n:,}", 14))
        for x, v in ((170, 1), (516, 2)):
            part = [r for r in rows if int(r["tokens"]) == n and int(r["version"]) == v]
            for k, dy, color in (("full_total_ns", -8, MUTED), ("lazy_total_ns", 8, BLUE)):
                val = statistics.median(int(r[k]) for r in part) / 1e6
                if len(part) != 16 or not 0 < val < 30:
                    raise ValueError("update CPU index chart scale")
                out += [f'<rect x="{x}" y="{y+dy-5}" width="{val*8.6:.3f}" height="11" rx="1" fill="{color}"/>',
                        text(x+317, y+dy+4, f"{val:.3f}", 13, color, "end")]
    out += [f'<path d="M170 129V396 M516 129V396" stroke="{GRID}"/>',
            text(20, 425, "One CPU thread · Public Python code · Excludes model prefill, token generation and client latency", 13, MUTED)]
    return page(860, 444, "Qwen4 · Reset and index a prompt on the CPU",
                "Apple M1 Max · Same 262,144-token context limit throughout · Same time scale", out)


def qwen4_suffix_chart():
    with open(os.path.join(DATA, "qwen4-suffix181.csv"), encoding="utf-8") as f:
        rows = {(r["kind"], int(r["version"]), int(r["shadow"])): r
                for r in csv.DictReader(f) if r["width"] == "8"}
    out = legend([("Fewer rounds", BLUE), ("Fewer positions checked", GREEN)], 20, 84)
    out.append(text(840, 84, "Change vs. the HIP default index", 12, MUTED, "end"))
    for i, (kind, label) in enumerate((("copy", "Copy"), ("edit", "Rename"), ("json", "JSON"),
                                       ("diff", "Patch"), ("continuation", "Continue"))):
        y = 116 + 64 * i
        out.append(text(20, y+14, label, 14, weight="600"))
        for j, (v, s, name) in enumerate(((2, 0, "V2"), (1, 1, "Shadow"))):
            by = y + 24*j
            out.append(text(132, by+3, name, 13))
            for x, key, color in ((221, "rounds", BLUE), (546, "rows", GREEN)):
                a, b = (int(r[key]) for r in (rows[kind, 1, 0], rows[kind, v, s]))
                delta = 100 * (1 - b/a)
                if not -1 < delta < 70:
                    raise ValueError("update suffix chart scale")
                length = abs(delta)*3.1
                shade = color if delta >= 0 else RED
                out += [f'<rect x="{x if delta >= 0 else x-length:.2f}" y="{by-9}" width="{length:.2f}" height="13" rx="2" fill="{shade}"/>',
                        text(x+281, by+3, f"{delta:.2f}%", 13, shade, "end")]
        out.append(f'<path d="M20 {y+44}H840" stroke="{GRID}"/>')
    out.append(text(20, 450, "One file per replay · Up to 7 guesses plus one reference token · Negative values mean extra work", 13, MUTED))
    return page(860, 469, "Qwen4 · Copying code from a prompt",
                "CPU simulation on 95 files per task · Fixed output text · No model, timing or energy measurement", out)


def maya_overlap_chart():
    with open(os.path.join(DATA, "maya-overlap192.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["width"] in ("2-3", "4-6", "2-6")]
    if len(rows) != 6:
        raise ValueError("unexpected overlap groups")
    out = [text(20, 85, "Task", 13, weight="600"), text(135, 85, "Positions", 13, weight="600"),
           text(258, 85, "Samples", 13, INK, "end", "600"),
           text(583, 79, "Extra transfer time assumed", 13, INK, "middle", "600")]
    for j, p in enumerate((0, 3, 5, 10)):
        out.append(text(361+147*j, 101, f"+{p}%", 13, MUTED, "middle"))
    for i, r in enumerate(rows):
        y = 130+i*39+(i//3)*12
        if i%3 == 0:
            out.append(text(20, y+5, r["task"]+("  Agent" if i == 0 else "  Coding"), 14, weight="600"))
        weight = "600" if i%3 == 2 else "normal"
        out.extend([text(164, y+5, r["width"].replace("-", "–"), 14, INK, "middle", weight),
                    text(258, y+5, f"{int(r['samples']):,}", 14, INK, "end", weight)])
        for j, p in enumerate((0, 3, 5, 10)):
            val = float(r[f"saving_at_{p}_pct"])
            color = BLUE if val > 0 else RED
            x = 361+147*j
            alpha = min(.19, .035 + abs(val)*.065)
            out += [f'<rect x="{x-70}" y="{y-17}" width="140" height="34" rx="4" fill="{color}" fill-opacity="{alpha:.3f}"/>',
                    text(x, y+5, f"{val:+.2f}%", 15, color, "middle", weight)]
    out += [f'<path d="M20 233H872 M20 366H872" stroke="{GRID}"/>',
            text(20, 391, "Blue saves time", 13, BLUE, weight="600"),
            text(142, 391, "Red adds time", 13, RED, weight="600"),
            text(272, 391, "The 2–6 row combines the two groups above it. Each task has its own total.", 13, MUTED),
            text(20, 415, "Assumes 20 µs overhead per eligible visit and partial overlap only when observed CPU wait is at most 20 µs.", 13, MUTED)]
    return page(892, 435, "DeepSeek on Radeon VII  ·  Could a split transfer save time?",
                "Simulation using 2,220 layer samples · Percent of each session’s sampled layer time saved · No new GPU run", out)


def maya_schedule_chart():
    with open(os.path.join(DATA, "maya-schedule188.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["turn"] != "0" and r["fallback"] == "3"]
    out = legend([("Reduction", BLUE), ("Increase", RED)], 20, 84)
    out.append(text(840, 84, "Original to remembered offset + edit rule", 12, MUTED, "end"))
    out.append(f'<path d="M296 100V399 M20 197H840 M20 300H840" stroke="{GRID}"/>')
    for i, run in enumerate(("105", "123", "131")):
        y = 122 + i*103
        out.append(text(20, y+31, "B1 · "+run, 15, INK))
        for j, (field, label) in enumerate((("rounds", "Rounds"), ("rows", "Positions"), ("units20", "Cost estimate"))):
            before, after = [sum(int(r[field]) for r in rows if r["run"] == run and r["mode"] == mode)
                             for mode in ("original", "rewrite")]
            delta = 100*(1-after/before)
            if not -1 < delta < 6.3:
                raise ValueError("update schedule chart scale")
            yy = y+j*27
            shade = RED if delta < 0 else BLUE
            out += [text(115, yy+4, label, 13),
                    f'<rect x="{296+min(0,delta*41):.2f}" y="{yy-6}" width="{abs(delta)*41:.2f}" height="12" rx="1" fill="{shade}"/>',
                    text(623, yy+4, f"{-delta:+.2f}%", 13, shade, "end"),
                    text(840, yy+4, f"{before:,} to {after:,}", 13, MUTED, "end")]
    out.append(text(20, 424, "Three-token fallback · Model cost in relative units · No measurement of speed, energy or new answers", 12, MUTED))
    return page(860, 444, "DeepSeek · Replaying five coding turns changes the estimate",
                "CPU simulation · Three separate B1 sessions · 61 requests with at least 32 generated tokens", out)


def maya_rewrite_chart(automatic=False):
    source = "maya-rewrite186.csv" if automatic else "maya-rewrite185.csv"
    with open(os.path.join(DATA, source), encoding="utf-8") as f:
        rows = {(r["group"], r["threshold"]): r for r in csv.DictReader(f)
                if r["fallback"] == "3" and r["mode"] == "anchor"}
    out = legend([("Fewer rounds", BLUE), ("Fewer positions", GREEN), ("Extra work", RED)], 20, 84)
    out.append(text(840, 84, "Change vs. the same index", 12, MUTED, "end"))
    labels = [("B1-file", "B1 · one file"), ("substitution", "Append to a name"), ("rename", "Replace a name"),
              ("partial", "Change first half"), ("twice", "Stop after two"), ("thrice", "Stop after three"),
              ("continuation", "Continue code")]
    title = "DeepSeek · Guessing a repeated edit after two examples"
    if automatic:
        title = "DeepSeek · Finding the code in the prompt before drafting edits"
        labels = [("B1-fenced", "B1 · code block"), ("B1-json-out", "B1 · JSON output"),
                  ("B1-json-both", "B1 · JSON both ways"), ("fenced", "Code block"),
                  ("fenced-twice", "Stop after two"), ("json-out", "JSON output"),
                  ("json-both", "JSON both ways")]
    for i, (key, name) in enumerate(labels):
        y = 124 + 51*i
        out.append(text(20, y+5, name, 14))
        for field, dy, shade in (("rounds", -9, BLUE), ("rows", 9, GREEN)):
            before, after = (int(rows[key, level][field]) for level in ("0", "2"))
            delta = 100 * (1 - after / before)
            if not -1 < delta < 16:
                raise ValueError("update rewrite chart scale")
            color = RED if delta < 0 else shade if delta else MUTED
            start = 205 + min(0, delta*21)
            out += [f'<rect x="{start:.2f}" y="{y+dy-6}" width="{abs(delta)*21:.2f}" height="12" rx="1" fill="{color}"/>',
                    text(604, y+dy+4, f"{delta:.2f}%", 13, color, "end"),
                    text(839, y+dy+4, f"{before:,} to {after:,}", 13, MUTED, "end")]
    split = 251 if automatic else 149
    out += [f'<path d="M205 100V451 M20 {split}H840" stroke="{GRID}"/>',
            text(20, 478, "Maya lookup with remembered offset · Three-token fallback · Fixed answers · No speed or energy measurement", 12, MUTED)]
    return page(860, 498, title,
                "CPU replay · One exact B1 rename, then 95 public files per task · Up to 16 positions per round", out)


def anchor_chart():
    with open(os.path.join(DATA, "maya-anchor135.csv"), encoding="utf-8") as f:
        rows135 = {(r["group"], r["mode"]): r for r in csv.DictReader(f)
                   if r["fallback"] == "3" and r["cap"] == "15"}
    out = legend([("Fewer rounds", BLUE), ("Fewer verified rows", GREEN)], 20, 79)
    for i, (key, name) in enumerate([("B1-file", "B1 rename · file only"),
                                    ("substitution", "95 file edits"), ("continuation", "95 continuations")]):
        y = 110 + 56*i
        out.append(text(20, y+14, name, 14))
        def work(mode):
            r = rows135[key, mode]
            return int(r["rounds"]), int(r["tokens"])+int(r["offered"])-int(r["kept"])
        for j, (a, b) in enumerate(zip(work("control"), work("anchor"))):
            by = y + 22*j
            saving = 100*(1-b/a)
            if not 0 <= saving <= 10:
                raise ValueError("update lookup chart scale")
            out += [f'<rect x="208" y="{by-12}" width="{saving*35:.2f}" height="15" fill="{[BLUE,GREEN][j]}"/>',
                    text(623, by, f"{saving:.2f}%", 13, anchor="end"),
                    text(836, by, f"{a:,} → {b:,}", 13, MUTED, "end")]
    out += [f'<path d="M208 93V254" stroke="{GRID}"/>',
            text(20, 278, "Fixed target text · Up to 15 proposals · Three correct tokens per fallback · No timing or energy estimate", 13, MUTED)]
    return page(860, 296, "Recovering a code match · CPU replay of Maya suffix lookup",
                "Reduction relative to the original lookup. Rows count all target tokens and rejected proposals.", out)


def charts():
    yield "maya-q6.svg", q6_chart()
    yield "maya-fetch-hip.svg", fetch_hip_chart()
    yield "maya-burst302.svg", maya_burst302_chart()
    yield "maya-rounds142.svg", rounds142_chart()
    yield "maya-requests164.svg", requests164_chart()
    yield "maya-task327.svg", task327_chart()
    yield "maya-bonus166.svg", bonus166_chart()
    yield "maya-ne143.svg", ne143_chart()
    yield "maya-lane145.svg", lane145_chart()
    yield "maya-slots.svg", maya_slots_chart()
    yield "maya-wave222.svg", maya_wave222_chart()
    yield "maya-buffers.svg", maya_buffers_chart()
    yield "maya-bank228.svg", maya_poll_chart()
    yield "maya-balance229.svg", maya_balance_chart()
    yield "maya-copies231.svg", maya_copies_chart()
    yield "maya-tile236.svg", maya_tile_chart()
    yield "maya-read286.svg", maya_read286_chart()
    yield "maya-duo290.svg", maya_duo290_chart()
    yield "maya-scales303.svg", maya_scales303_chart()
    yield "maya-cap304.svg", maya_cap304_chart()
    yield "maya-match329.svg", maya_match329_chart()
    yield "maya-draft306.svg", maya_draft306_chart()
    yield "maya-quant311.svg", maya_quant311_chart()
    yield "maya-quant312.svg", maya_quant312_chart()
    yield "maya-wait315.svg", maya_wait315_chart()
    yield "maya-width321.svg", maya_width321_chart()
    yield "maya-bands313.svg", maya_bands313_chart()
    yield "maya-round314.svg", maya_round314_chart()
    yield "maya-pair248.svg", maya_pair_chart()
    yield "maya-stage251.svg", maya_stage_chart()
    yield "maya-share253.svg", maya_share_chart()
    yield "maya-fan270.svg", maya_fan270_chart()
    yield "maya-perm255.svg", maya_perm_chart()
    yield "maya-sign269.svg", maya_sign269_chart()
    yield "maya-pick271.svg", maya_pick271_chart()
    yield "maya-stop272.svg", maya_expert_paths_chart()
    yield "maya-step273.svg", maya_expert_paths_chart(gate=True)
    yield "maya-addr276.svg", maya_addr276_chart()
    yield "maya-perm292.svg", maya_perm292_chart()
    yield "maya-down293.svg", maya_down293_chart()
    yield "maya-grid296.svg", maya_grid296_chart()
    yield "gfx906-occupancy300.svg", gfx906_occupancy_chart()
    yield "gfx906-probe308.svg", gfx906_probe_chart()
    yield "maya-fold258.svg", maya_fold_chart()
    yield "maya-group261.svg", maya_group261_chart()
    yield "maya-signs263.svg", maya_signs263_chart()
    yield "maya-replace249.svg", maya_replace_chart()
    yield "maya-replace283.svg", maya_replace_chart(58)
    yield "maya-cpu250.svg", maya_cpu250_chart()
    yield "maya-choice240.svg", maya_choice_chart()
    yield "maya-refresh241.svg", maya_refresh_chart()
    yield "maya-build242.svg", maya_build_chart()
    yield "maya-calibration157.svg", maya_calibration_chart()
    yield "maya-second207.svg", maya_second_chart()
    yield "maya-mask208.svg", maya_mask_chart()
    yield "maya-resident209.svg", maya_resident_chart()
    yield "maya-halves159.svg", maya_halves_chart()
    yield "maya-capacity215.svg", maya_capacity_chart()
    yield "maya-ring217.svg", maya_ring_chart()
    yield "maya-room219.svg", maya_room_chart()
    yield "maya-look220.svg", maya_look_chart()
    yield "maya-lead280.svg", maya_lead_chart()
    yield "maya-forecast288.svg", maya_forecast_chart()
    yield "maya-budget289.svg", maya_budget_chart()
    yield "maya-row162.svg", maya_row_chart()
    yield "maya-row165.svg", maya_query_chart()
    yield "maya-ready169.svg", maya_ready_chart()
    yield "maya-static171.svg", maya_static_chart()
    yield "maya-admit172.svg", maya_admit_chart()
    yield "maya-groups176.svg", maya_groups176_chart()
    yield "maya-pair179.svg", maya_pair179_chart()
    yield "maya-sum204.svg", maya_sum_chart()
    yield "maya-reserve183.svg", maya_reserve_chart()
    yield "maya-rewrite185.svg", maya_rewrite_chart()
    yield "maya-rewrite186.svg", maya_rewrite_chart(automatic=True)
    yield "maya-schedule188.svg", maya_schedule_chart()
    yield "maya-overlap192.svg", maya_overlap_chart()
    yield "maya-stream144.svg", stream144_chart()
    yield "maya-visible146.svg", visible146_chart()
    yield "qwen4-head.svg", qwen4_head_chart()
    yield "qwen4-pair163.svg", qwen4_pair_chart()
    yield "gfx906-dpp195.svg", dpp195_chart()
    yield "maya-attn199.svg", maya_attn_chart()
    yield "maya-hot202.svg", maya_hot_chart()
    yield "maya-dual203.svg", maya_dual_chart()
    yield "qwen4-suffix181.svg", qwen4_suffix_chart()
    yield "qwen4-reset182.svg", qwen4_reset_chart()
    yield "qwen4-narrow.svg", qwen4_narrow_chart()
    yield "qwen4-odd201.svg", qwen4_odd_chart()
    yield "qwen4-mapped205.svg", qwen4_mapped_chart()
    yield "qwen4-wave212.svg", qwen4_wave_chart()
    yield "qwen4-mixed216.svg", qwen4_mixed_chart()
    yield "qwen4-half221.svg", qwen4_half_chart()
    yield "qwen4-hc235.svg", qwen4_hc_chart()
    yield "qwen4-lds243.svg", qwen4_lds_chart()
    yield "qwen4-wide252.svg", qwen4_wide_chart()
    yield "qwen4-fold257.svg", qwen4_fold_chart()
    yield "qwen4-fold278.svg", qwen4_fold_chart(down=True)
    yield "qwen4-dest285.svg", qwen4_dest_chart()
    yield "qwen4-slots291.svg", qwen4_slots_chart()
    yield "qwen4-batch298.svg", qwen4_batch_chart()
    yield "qwen4-iq299.svg", qwen4_iq_chart()
    yield "qwen4-sign305.svg", qwen4_sign_chart()
    yield "qwen4-fold307.svg", qwen4_fold307_chart()
    yield "qwen4-probe309.svg", qwen4_probe_chart()
    yield "qwen4-barrier274.svg", qwen4_barrier_chart()
    yield "qwen4-rows275.svg", qwen4_rows_chart()
    yield "qwen4-out277.svg", qwen4_out_chart()
    yield "qwen4-hcq262.svg", qwen4_hcq262_chart()
    yield "qwen4-hcf266.svg", qwen4_hcf266_chart()
    yield "qwen4-dense267.svg", qwen4_dense267_chart()
    yield "maya-anchor135.svg", anchor_chart()
    yield "maya-retention.svg", retention_chart()
    yield "maya-policy.svg", policy_chart()
    yield "maya-predict.svg", predicted_pulls()
    yield "maya-layer-waits.svg", layer_waits()
    yield "strata-refill129.svg", strata_refills()
    yield "maya-public.svg", maya_public()
    yield "maya-stages.svg", maya_stages()
    yield "maya-date-replay.svg", maya_dates()
    yield "maya-turn-rates.svg", maya_turn_rates()
    yield "maya-energy.svg", maya_energy()
    yield "maya-jobs.svg", maya_jobs()
    yield "maya-turns.svg", maya_turns()
    yield "maya-direct.svg", maya_direct()
    yield "maya-budget.svg", maya_row_budget()
    yield "maya-grid.svg", maya_grid()
    yield "maya-live.svg", maya_live()
    med = lambda d, *k: statistics.median(d[k])
    arms = ("Community image", "Patch series", "Patch series + overdrive")
    colors = (GREY, RED, ORANGE)

    d = collections.defaultdict(list)
    for b, m, arm, _, v in rows("decode-table-2026-12-22.tsv"):
        d[b.split("-")[0], m, arm].append(float(v))
    names = {"q4iq2": "Qwen4 IQ2_S", "q4iq4": "Qwen4 UD-IQ4_XS", "flq20": "Flash-Next Q2_0", "fliq3": "Flash-Next IQ3_S"}
    kinds = {"serve": "chats", "after4k": "after 4K prompt"}
    g = [(f"{names[b]}, {kinds[m]}", [med(d, b, m, a) for a in "ABC"]) for m in kinds for b in names if d.get((b, m, "A"))]
    yield "decode-speedup.svg", bars("Text generation, before and after",
                                     "Radeon VII, tokens per second, median of 3 interleaved runs per bar, 2026-12-22", g, arms, colors)

    d = collections.defaultdict(list)
    for b, n, arm, _, v in rows("prefill-table-2026-12-22.tsv"):
        d[b, n, arm].append(float(v))
    g = [(f"{names[b]}, {n.upper()} tokens", [med(d, b, n, a) for a in "ABC"]) for b in ("q4iq2", "q4iq4") for n in ("512", "4k", "32k")]
    yield "prompt-speedup.svg", bars("Prompt processing, before and after",
                                     "Radeon VII, tokens per second, median of 2 interleaved runs per bar, patches 0001-0037, 2026-12-22", g, arms, colors)

    d = {(r[0], r[1], r[2]): float(r[3]) for r in rows("wide-windows-iq2s-2026-12-23.tsv")[1:]}
    items = [("files", "all", "20 whole-file edits"), ("copy", "code_py", "Python edit"), ("copy", "code_cpp", "C++ edit"),
             ("copy", "json_edit", "JSON edit"), ("copy", "quote", "Quotation"), ("copy", "fresh_code", "New code"), ("copy", "fresh_essay", "New essay")]
    g = [(label, [d[k, n, e] for e in ("0001-0045", "0001-0050")]) for k, n, label in items]
    d4 = {(r[0], r[1], r[2]): float(r[3]) for r in rows("wide-windows-iq4xs-2026-12-23.tsv")[1:]}
    g = [(label + ", IQ2_S", v) for label, v in g] + [(label + ", UD-IQ4_XS", [d4[k, n, e] for e in ("0001-0045", "0001-0050")])
                                                       for k, n, label in items]
    yield "wide-windows.svg", bars("Answers that copy text: 64-token verify windows",
                                   "Radeon VII, Qwen4-35B-A3B, stock clocks, tokens per second, 2026-12-23", g,
                                   ("Patches 0001-0045", "Patches 0001-0050"), (GREY, RED))

    b = collections.defaultdict(list)
    for r in rows("qwen4-iq2s-batch-2026-12-25.tsv")[1:]:
        b[r[0], r[1]].append(float(r[3]))
    yield "batch-users.svg", bars("Several conversations at once: total speed",
                                  "Radeon VII, Qwen4-35B-A3B IQ2_S, stock clocks, tokens per second, new prompts, 2026-12-25",
                                  [(f"{n} users", [statistics.median(b[n, e]) for e in ("0001-0061", "0001-0063")]) for n in ("4", "8", "16")],
                                  ("Patches 0001-0061", "Patches 0001-0063"), (GREY, RED))

    ms = collections.OrderedDict()
    for chart, date, label, metric, v, _ in rows("milestones.tsv"):
        ms.setdefault(chart, collections.OrderedDict()).setdefault((label, date), {})[metric] = float(v)

    def series(chart, metric):
        return [p[metric] for p in ms[chart].values()]

    yield "milestones-flash-prompt.svg", steps(
        "Milestones: prompt speed on Qwen3.8-Flash-Next Q2_0",
        "Radeon VII, single-RTX-3060 community protocol, tokens per second; dashed: the published RTX 3060 12 GB run",
        list(ms["flash-prompt"]), [("4K prompt", RED, series("flash-prompt", "4096")), ("512 prompt", BLUE, series("flash-prompt", "512"))],
        [("RTX 3060, 4K: 882", RED, 882), ("RTX 3060, 512: 418", BLUE, 418)])
    yield "milestones-qwen4-prompt.svg", steps(
        "Milestones: prompt speed on Qwen4-35B-A3B IQ2_S",
        "Radeon VII, stock clocks, server, tokens per second; the axis starts at 1500",
        list(ms["qwen4-prompt"]), [("16K prompt", RED, series("qwen4-prompt", "16384")), ("4K prompt", BLUE, series("qwen4-prompt", "4096"))],
        ymin=1500)
    yield "milestones-qwen4-decode.svg", steps(
        "Milestones: decode on Qwen4-35B-A3B UD-IQ4_XS",
        "Radeon Pro VII, bench mode with MTP, tokens per second; output identical at every step; the axis starts at 70",
        list(ms["qwen4-decode"]), [("decode", RED, series("qwen4-decode", "decode"))], ymin=70)
    yield "milestones-deepseek-decode.svg", deepseek_progress(
        list(ms["deepseek-decode"]), series("deepseek-decode", "decode"))


def deepseek_progress(labels, rates):
    from maya_resume import sessions
    out = [text(22, 87, "Strata  /  Mix-128G", 15, GREEN, weight="600"),
           text(210, 87, "Fixed text · Median decode by batch · 22–24 Dec", 13, MUTED)]
    for tick in (10, 15, 20):
        y = 225 - (tick - 10) * 11
        out += [text(38, y + 4, str(tick), 11, MUTED, "end"),
                f'<path d="M48 {y}H854" stroke="{GRID}"/>']
    points = [(101 + i * 690 / (len(rates) - 1), 225 - (v - 10) * 11)
              for i, v in enumerate(rates)]
    path = " ".join(f"{x},{y}" for x, y in points[:4])
    out.append(f'<polyline points="{path}" stroke="{GREEN}" stroke-width="2" fill="none"/>')
    for (x, y), (label, date), rate in zip(points, labels, rates):
        out += [f'<circle cx="{x}" cy="{y}" r="5" fill="{GREEN}"/>',
                text(x, y - 13, f"{rate:.2f}", 14, GREEN, "middle", "600"),
                text(x, 247, label, 12, INK, "middle"),
                text(x, 265, date[-2:] + " Dec", 11, MUTED, "middle")]
    out += [text(22, 293, "The 22 Dec builds could stall. Zero queue evictions with ROCm flags (6 runs) and patch 0008 (3 separate runs).", 13),
            f'<path d="M22 315H858" stroke="{GRID}"/>',
            text(22, 346, "Maya  /  Maya-XS + DSpark", 15, BLUE, weight="600"),
            text(280, 346, "Live tools · Best session passing live checks · 28 Dec", 13, MUTED),
            text(712, 382, "Passes ≥20 / timed", 13, weight="600")]
    data = list(sessions())
    winners = [max((r for r in data if r["task"] == task and r["status"] == "pass"),
                   key=lambda r: r["rate"]) for task in ("A1", "B1")]
    coverage = "   ·   ".join(f"{r['task']} {r['run']} {r['arm']}   {r['hits']}/{r['count']}" for r in winners)
    x = lambda rate: 146 + rate * 10.8
    out.append(f'<path d="M{x(30)} 397V509" stroke="{GREEN}" stroke-width="3"/>')
    for tick in (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50):
        out += [text(x(tick), 382, str(tick), 12, MUTED, "middle"),
                f'<path d="M{x(tick)} 397V509" stroke="{GREEN if tick == 30 else BLUE if tick == 20 else GRID}" stroke-dasharray="4 3"/>']
    for task, name, y in [("A1", "Agent", 425), ("B1", "Coding", 481)]:
        group = [r for r in data if r["task"] == task]
        good = [r["rate"] for r in group if r["status"] == "pass"]
        best = max(good)
        with open(os.path.join(DATA, f"maya-{task.lower()}.csv")) as f:
            spans = [(int(r["output"]), float(r["decode_tps"])) for r in csv.DictReader(f)
                     if int(r["output"]) >= 32]
        initial = sum(n for n, v in spans) / sum(n / v for n, v in spans)
        out += [text(22, y + 5, f"{task}  {name}", 14, weight="600"),
                f'<rect x="146" y="{y - 7}" width="{x(best) - x(0):.2f}" height="14" rx="3" fill="{BLUE}"/>',
                text(x(best) + 10, y + 5, f"{best:.2f}", 14, BLUE, weight="600"),
                text(775, y + 5, f"{sum(v >= 20 for v in good)} / {len(group)}", 15, INK, "middle", "600"),
                text(146, y + 23, f"25 Dec reference  {initial:.2f} tok/s", 12, MUTED)]
    out += [text(x(30)+9, 456, "Target 30", 13, GREEN, "start", "600"), text(x(50)-5, 456, "Stretch 50", 13, MUTED, "end", "600"),
            text(22, 538, "The 25 Dec references use client timing. Tool paths and settings vary. Offline reviews are excluded from passes.", 13),
            text(22, 561, f"Requests ≥20 tok/s in each best session (≥32 tokens)    {coverage}", 13, weight="600")]
    return page(880, 582, "DeepSeek V4.1 Flash 1214  ·  Decode on Radeon VII + Xeon E5-2697 v4",
                "Tokens per second · Two different quantizations and workloads · Compare within each panel only", out)


def main():
    check = "--check" in sys.argv[1:]
    os.makedirs(IMG, exist_ok=True)
    stale = []
    for name, svg in charts():
        path = os.path.join(IMG, name)
        old = open(path, encoding="utf-8").read() if os.path.exists(path) else None
        if check:
            if old != svg:
                stale.append(name)
        elif old != svg:
            with open(path, "w", encoding="utf-8") as f:
                f.write(svg)
            print("wrote", os.path.relpath(path, ROOT))
    if stale:
        sys.exit("FAIL: stale charts, run tools/charts.py: " + ", ".join(stale))


if __name__ == "__main__":
    main()
