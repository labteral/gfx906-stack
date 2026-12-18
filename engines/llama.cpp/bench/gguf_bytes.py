#!/usr/bin/env python3
"""gguf_bytes.py MODEL.gguf [more shards] - bytes read per decoded token, by tensor type
and role, for a MoE GGUF (experts count with expert_used/expert_count of their size).
Prints JSON: {"by_type": {type: bytes_per_token}, "by_role": {...}, "total": ...}."""
import json, struct, sys

GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
        7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
        12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
        16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
        20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
        29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17)}
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rs(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode(errors="replace")


def rv(f, t):
    if t == 8:
        return rs(f)
    if t == 9:
        at = struct.unpack("<I", f.read(4))[0]; n = struct.unpack("<Q", f.read(8))[0]
        if at == 8:
            return [rs(f) for _ in range(n)]
        f.read(SZ[at] * n); return None
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
    return struct.unpack(fmt, f.read(SZ[t]))[0]


kv, tensors = {}, []
for p in sys.argv[1:]:
    with open(p, "rb") as f:
        f.read(4); f.read(4); nt, nkv = struct.unpack("<QQ", f.read(16))
        for _ in range(nkv):
            k = rs(f); t = struct.unpack("<I", f.read(4))[0]; kv[k] = rv(f, t)
        for _ in range(nt):
            name = rs(f); nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<%dQ" % nd, f.read(8 * nd)); typ = struct.unpack("<I", f.read(4))[0]; f.read(8)
            tensors.append((name, dims, typ))
arch = kv.get("general.architecture")
n_exp = kv.get(arch + ".expert_count", 1); n_used = kv.get(arch + ".expert_used_count", 1)
by_type, by_role, by_tk, total = {}, {}, {}, 0
for name, dims, typ in tensors:
    tname, blk, bsz = GGML.get(typ, ("t%d" % typ, 1, 4))
    n = 1
    for d in dims:
        n *= d
    size = n // blk * bsz
    if name.startswith(("token_embd", "per_layer_token_embd")):
        continue                       # get_rows: a few rows per token, negligible
    if "_exps" in name:
        role = "experts." + name.split(".")[-2]; size = size * n_used / n_exp
    elif "_shexp" in name:
        role = "shared_expert"
    elif ".attn" in name or "ssm" in name or "qkv" in name:
        role = "attention/ssm"
    elif name.startswith("output"):
        role = "lm_head"
    elif name.startswith("blk.") and int(name.split(".")[1]) >= kv.get(arch + ".block_count", 1) - kv.get(arch + ".nextn_predict_layers", 0):
        role = "mtp"; size = 0         # not read by plain decode
    else:
        role = "other"
    by_type[tname] = by_type.get(tname, 0) + size
    tk = "%s|%s" % (tname, "exp" if "_exps" in name else "dense")
    by_tk[tk] = by_tk.get(tk, 0) + size
    by_role[role] = by_role.get(role, 0) + size
    total += size
print(json.dumps({"arch": arch, "experts": [n_used, n_exp], "by_type": {k: int(v) for k, v in by_type.items()},
                  "by_role": {k: int(v) for k, v in by_role.items()},
                  "by_type_kind": {k: int(v) for k, v in by_tk.items()}, "total": int(total)}, indent=1))
