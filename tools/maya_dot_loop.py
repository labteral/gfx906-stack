"""Static natural-loop counts for the linked gfx906 expert projections."""
from collections import Counter, defaultdict
import re

from maya_anchor135 import require


def dot_loop(body, pc, length):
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
    return Counter(code[j][0] for j in inside)
