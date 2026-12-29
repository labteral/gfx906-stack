"""Causal expert ranking from completed occurrences of similar routing windows.

Operate on binary presence at each layer. No weights, tokens, cache flags or
learned table enter the predictor. Only the replay driver needs NumPy.
"""
from collections import Counter, deque
from heapq import nlargest

from maya_cache_replay import IQ1, IQ2, LAYERS, MIXED, require

HISTORY = 1024
STRIDE = 4
NEIGHBORS = 32
DECAY = (4, 3, 2)
SCALE = 1024


def size(layer):
    return IQ2 if layer in MIXED else IQ1


def balance(base):
    """Equalize within format. Give remainders to the largest original caches."""
    require(len(base) == LAYERS and min(base) > 0, 'layer budgets')
    slots = list(base)
    for blob in (IQ1, IQ2):
        group = [i for i in range(LAYERS) if size(i) == blob]
        count, extra = divmod(sum(base[i] for i in group), len(group))
        for j, i in enumerate(sorted(group, key=lambda i: (-base[i], i))):
            slots[i] = count + int(j < extra)
    require(min(slots) > 0 and sum(slots) == sum(base), 'slot budget')
    require(sum(size(i) * (slots[i] - base[i]) for i in range(LAYERS)) == 0, 'byte budget')
    return slots


def mask(counts):
    return sum(1 << e for e in counts)


class Matcher:
    """One history per sampled layer. Context is reset at every window."""

    def __init__(self):
        self.past = deque(maxlen=HISTORY)

    def visit(self, counts, context):
        # The newest usable key has three *completed* successors. Similarity
        # at layer i only uses this layer and earlier layers of this window.
        query = mask(counts)
        scores = []
        eligible = len(self.past) - len(DECAY)
        for j, (bits, n) in enumerate(self.past):
            if j >= eligible:
                break
            value = (2 * SCALE * (query & bits).bit_count()) // (len(counts) + n)
            if context is not None:
                value = (3 * context[j] + value) // 4
            scores.append(value)
        # Newer wins exact ties. Indices are local to the same rolling history
        # at every layer. Append only after scoring.
        best = nlargest(NEIGHBORS, ((s, j) for j, s in enumerate(scores) if s))
        self.past.append((query, len(counts)))
        return scores, tuple((j, s**4) for s, j in best)


def shortlists(layers):
    """Stream windows in order. Memoize only the shortlists for offline reuse."""
    sampled = layers[::STRIDE]
    matchers = [Matcher() for _ in sampled]
    for current in zip(*sampled, strict=True):
        context = None
        lists = []
        for matcher, (_, counts, _) in zip(matchers, current, strict=True):
            context, best = matcher.visit(counts, context)
            lists.append(best)
        yield lists


def signals(windows, choices):
    """Yield the score numerator and the unit for the existing LFU32 count.

    choices contains (past index, similarity**4) pairs for this layer's group.
    The integer score is proportional to 256 times the weighted successor
    fraction plus 4*LFU1 + 2*LFU4 + LFU32. With no matches use history alone.
    """
    past = deque(maxlen=HISTORY)
    recent = Counter()
    for (_, counts, _), best in zip(windows, choices, strict=True):
        votes = [0] * 384
        total = 0
        for j, weight in best:
            require(0 <= j < len(past) - len(DECAY), 'unfinished successor')
            total += weight
            for offset, factor in enumerate(DECAY, 1):
                add = 256 * factor * weight
                for e in past[j + offset]:
                    votes[e] += add
        unit = max(1, total * sum(DECAY))
        for e, n in recent.items():
            votes[e] += 2 * n * unit
        if past:
            for e in past[-1]:
                votes[e] += 4 * unit
        yield votes, unit
        if len(past) >= 4:
            for e in past[-4]:
                recent[e] -= 1
                if not recent[e]:
                    del recent[e]
        past.append(tuple(counts))
        recent.update(past[-1])


def ranking(windows, choices):
    # The replay compares multiple caches with identical route inputs. The
    # row indexed by t was computed without access to any later visit.
    table = list(signals(windows, choices))

    def rank(t, e, freq, last=None):
        votes, unit = table[t]
        return votes[e] + unit * freq

    return rank
