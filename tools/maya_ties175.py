#!/usr/bin/env python3
"""Check two rejected CPU transfer tie breaks. Never score the reserved interval."""
import argparse
from collections import Counter
import csv
import mmap
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import IQ1, IQ2, read_trace, replay_layer, require
from maya_policy import STRIDE, shortlists, signals, size
from maya_policy_replay import BLOCKS_CSV, FOLDS, Work, load

TABLE = BLOCKS_CSV.with_name("maya-ties175.csv")
RULES = ("rank131", "votes", "position", "first")
COST = ("host", "pulls", "planned_bytes", "cpu_picks")
PRIOR = [(32 * 4**r + 5**r//2) // 5**r for r in range(16)]


def bonus(picks, counts):
    weight = Counter()
    for j,e in enumerate(picks):
        weight[e] += PRIOR[j//6]
    return {e: (7*weight[e] + n//2)//n for e,n in counts.items()}


def duplicate_credit(group, matches):
    """The development interval is shorter than the 1,024-window ring."""
    for t, keys in enumerate(matches):
        excess = Counter()
        for j, weight in keys:
            require(0 <= j < t-3 and t < 1024, "incomplete historical successors")
            a,b,c = (group[j+k][1] for k in (1,2,3))
            for e in b:
                if e in a:
                    excess[e] += 256*weight*3
            for e in c:
                if e in a or e in b:
                    excess[e] += 256*weight*2
        yield excess


class Audit(Work):
    changed = 0

    def predict(self, t, cache, static, past):
        super().predict(t, cache, static, past)
        self.freq = past

    def score(self, candidates, planned):
        super().score(candidates, planned)
        width,counts,_ = self.windows[self.t]
        # Compare on the candidate's actual cache, never on a second trajectory.
        reference = sorted((e for e in counts if e in self.misses),
                           key=lambda e: (-counts[e], -self.vote(self.t,e,self.freq[e]), 0 if width == 1 else e))
        self.changed += len(set(candidates[:planned]) - set(reference[:planned]))


def paired(rows):
    return {k:sum(r["blob"]*r["pulls"] if k == "planned_bytes" else r[k] for r in rows) for k in COST}


def fold(headers, windows, lo, hi, reference):
    data, positions = [], []
    for layer in windows:
        group, priors = [], []
        for width,picks,_ in layer[lo:hi]:
            counts = Counter(picks)
            group.append((width,counts,0))
            priors.append(bonus(picks,counts))
        data.append(group)
        positions.append(priors)
    lists = list(shortlists(data))
    total = {rule:Counter() for rule in RULES[1:]}
    controls = Counter()
    for i, initial in enumerate(headers):
        group = data[i]
        choices = [m[i//STRIDE] for m in lists]
        scores = list(signals(group,choices))
        penalties = list(duplicate_credit(group,choices))

        def vote(t,e,f,last=None):
            v,unit = scores[t]
            return v[e] + unit*f

        def position(t,e,f):
            return 32*vote(t,e,f) + scores[t][1]*positions[i][t][e]

        def first(t,e,f):
            return vote(t,e,f) - penalties[t][e]

        for rule, tie in zip(RULES[1:], (vote, position, first)):
            probe = Audit(group,size(i))
            probe.vote = vote
            h,p,_ = replay_layer(initial,group,size(i),"lfu",32,True,
                                 probe=probe,retention=vote,promote=tie)
            total[rule].update(host=h,pulls=p,planned_bytes=p*size(i),
                               cpu_picks=sum(v[3] for v in probe.groups.values()),changed=probe.changed)
            if rule == "votes":
                for (block,widths), values in probe.groups.items():
                    for k,n in zip(("host","pulls","cpu_picks"),values[1:]):
                        controls[block,widths,size(i),k] += n
    require(controls == {(r["block"],r["widths"],r["blob"],k):r[k]
                         for r in reference for k in ("host","pulls","cpu_picks")}, "vote control")
    return total


def check(trace):
    require(PRIOR[0] == 32 and PRIOR[1] == 26 and PRIOR[-1] == 1, "geometric prior")
    require(bonus((1,2,3,4,5,6,1),Counter({1:2}))[1] == 203, "position credit")
    sample = [(1,{0:1},0)]*5
    require(list(duplicate_credit(sample,[[],[],[],[],[(0,1)]]))[-1][0] == 1280, "double credit")
    if trace:
        with trace.open("rb") as stream, mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as data:
            headers, windows, _ = read_trace(data, ordered=True, development=True)
    with TABLE.open() as stream:
        all_rows = list(csv.DictReader(stream))
    reference = load(BLOCKS_CSV)
    require([(r["fold"],r["policy"]) for r in all_rows] ==
            [(name,p) for name,_,_ in FOLDS[:2] for p in RULES], "development intervals")
    for name,lo,hi in FOLDS[:2]:
        expected = {}
        for r in all_rows:
            if r["fold"] != name:
                continue
            policy = r["policy"]
            expected[policy] = cur = {k:int(r[k]) for k in COST}
            n, g = int(r["rows"]), int(r["groups"])
            require((n,g) == {"dev1":(3405,490643),"dev2":(1893,346411)}[name], "coverage")
            h,p,b,c = cur.values()
            mixed, rem = divmod(b - IQ1*p, IQ2-IQ1)
            require(rem == 0 and 0 <= mixed <= p <= h <= g and h-p <= c <= 240*n-p, "traffic")
            if policy in RULES[:2]:
                cells = [x for x in reference if x["fold"] == name and x["policy"] == policy]
                require(not r["changed"] and paired(cells) == cur, "reference mismatch")
            else:
                cur["changed"] = int(r["changed"])
                require(0 < cur["changed"] <= p, "no transfer change")
                for base in RULES[:2]:
                    ref = expected[base]
                    passed = h <= ref["host"] and all(cur[k] < ref[k] for k in COST[1:])
                    require(passed == (base == "rank131"), "review development outcome")
        if trace:
            votes = [r for r in reference if r["fold"] == name and r["policy"] == "votes"]
            actual = fold(headers, windows, lo, hi, votes)
            require(actual["votes"].pop("changed") == 0, "changed reference membership")
            require(actual == {p:expected[p] for p in RULES[1:]}, "replay mismatch")
        print(name, "both tie breaks rejected against voting")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    check(parser.parse_args().trace)
