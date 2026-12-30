"""Static natural-loop counts for the linked gfx906 expert projections."""
from collections import Counter, defaultdict, namedtuple
import re

from maya_anchor135 import require


def _dot_graph(body, pc, length):
    """Find the smallest natural loop containing every signed dot site.

    A single address interval can miss a branch arm emitted before the main
    path. Walk predecessors of every back edge to the same loop header.
    Count each instruction once, independently of dynamic branch frequency.
    """
    parsed = re.findall(r'^\s*([a-z]\w+)\b.*?// ([\dA-Fa-f]+): ([0-9A-F]{8})', body, re.M)
    code = [(op, int(loc, 16), int(word, 16)) for op, loc, word in parsed if pc <= int(loc, 16) < pc+length]
    start = {loc: i for i, (_, loc, _) in enumerate(code)}
    require(code and len(start) == len(code) and code[0][1] == pc, 'instruction addresses')
    pred = [set() for _ in code]
    edges = [set() for _ in code]
    for i, (op, loc, word) in enumerate(code):
        require(not op.startswith(('s_setpc', 's_swappc', 's_call', 's_cbranch_i', 's_cbranch_g',
                                   's_rfe', 's_mov_b64_pc')), 'unsupported indirect branch')
        if op == 's_branch' or op.startswith('s_cbranch_'):
            delta = (word & 65535) - (65536 if word & 32768 else 0)
            target = loc + 4 + 4 * delta
            require(target in start, 'branch to unknown address')
            edges[i].add(start[target])
        if op not in ('s_branch', 's_endpgm'):
            require(i+1 < len(code), 'fallthrough past kernel')
            edges[i].add(i+1)
        for j in edges[i]:
            pred[j].add(i)

    reached, pending = {0}, [0]
    while pending:
        for j in edges[pending.pop()] - reached:
            reached.add(j)
            pending.append(j)
    require(len(reached) == len(code), 'unreachable instruction')

    # Bit j in dom[i] means all paths from entry to i pass through j.
    dom = [1] + [(1 << len(code))-1] * (len(code)-1)
    changed = True
    while changed:
        changed = False
        for i in range(1, len(code)):
            common = dom[i]
            for p in pred[i]:
                common &= dom[p]
            new = common | (1 << i)
            if dom[i] != new:
                dom[i] = new
                changed = True

    loops = defaultdict(set)
    for head, incoming in enumerate(pred):
        for tail in incoming:
            if dom[tail] & (1 << head):
                members = loops[head]
                members.add(head)
                pending = [tail]
                while pending:
                    j = pending.pop()
                    if j not in members:
                        members.add(j)
                        pending.extend(pred[j] - members)
    dots = {i for i, (op, _, _) in enumerate(code) if op == 'v_dot4_i32_i8'}
    options = [members for members in loops.values() if dots <= members]
    require(dots and options, 'missing common dot loop')
    inside = min(options, key=len)
    require(all(inside <= other for other in options), 'ambiguous dot loop')
    heads = [head for head, members in loops.items() if members == inside]
    require(len(heads) == 1, 'ambiguous dot header')
    return code, edges, inside, heads[0]


def dot_loop(body, pc, length):
    code, _, inside, _ = _dot_graph(body, pc, length)
    return Counter(code[j][0] for j in inside)


PathCost = namedtuple('PathCost', 'dots updates loads shared instructions waits branches')


def dot_paths(body, pc, length):
    """Cost signatures for header-to-header paths, excluding loop exits.

    Branch predicates are unknown. This is an over-approximation and can
    contain impossible paths, even after filtering by the number of dots.
    Remove back edges to the header and reject any remaining inner cycles.
    """
    code, edges, inside, head = _dot_graph(body, pc, length)
    tails = {i for i in inside if head in edges[i]}
    outgoing = {i: (edges[i] & inside) - {head} for i in inside}
    incoming = defaultdict(set)
    for i, children in outgoing.items():
        for j in children:
            incoming[j].add(i)
    ready = [i for i in inside if not outgoing[i]]
    costs = {}
    while ready:
        i = ready.pop()
        op = code[i][0]
        step = PathCost(int(op == 'v_dot4_i32_i8'), int(op.startswith('v_fmac_f32')),
                        int(op.startswith(('flat_load', 'global_load'))), int(op.startswith('ds_read')),
                        1, int(op == 's_waitcnt'), int(op.startswith(('s_branch', 's_cbranch'))))
        here = {step} if i in tails else set()
        for j in (edges[i] & inside) - {head}:
            here.update(PathCost(*(a+b for a, b in zip(step, rest))) for rest in costs[j])
        require(0 < len(here) <= 8192, 'missing or excessive dot paths')
        costs[i] = here
        for prev in incoming[i]:
            outgoing[prev].remove(i)
            if not outgoing[prev]:
                ready.append(prev)
    require(costs.keys() == inside, 'nested cycle inside dot loop')
    return costs[head]
