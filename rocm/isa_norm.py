#!/usr/bin/env python3
"""isa_norm.py DISASM.s - normalise llvm-objdump output for comparing two builds:
functions sorted by name, comments/addresses removed, PC-relative constants
(s_add_u32 sX, sX, 0x... after s_getpc_b64) masked.  Prints one block per function."""
import re, sys
funcs, cur = {}, None
for l in open(sys.argv[1]):
    l = l.rstrip("\n")
    m = re.match(r"^\S.*<(.+)>:$", l) or re.match(r"^(\S+):$", l)
    if m:
        cur = m.group(1); funcs[cur] = []; continue
    if cur is None:
        continue
    l = re.sub(r"//.*", "", l)
    l = re.sub(r"<[^>]*\+0x[0-9a-f]+>", "", l).strip()
    l = re.sub(r"^(s_add_u32 s\d+, s\d+, )0x[0-9a-f]+$", r"\1<pcrel>", l)
    if l:
        funcs[cur].append(l)
for k in sorted(funcs):
    print("FN", k)
    print("\n".join(funcs[k]))
