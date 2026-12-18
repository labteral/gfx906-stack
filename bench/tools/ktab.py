# ktab.py kernel_trace.csv -- median duration per kernel (and grid / workgroup / VGPR / SGPR / scratch / LDS) from a
# rocprofv3 --kernel-trace CSV, e.g. of gfx906_mmvq_bench or fused_gr_bench.
import csv, sys, collections, re
rows=list(csv.DictReader(open(sys.argv[1])))
agg=collections.defaultdict(list)
for r in rows:
    n=r["Kernel_Name"]
    m=re.search(r"(\w+_kernel)<(.*?)>\(", n)
    short = (m.group(1)+"<"+re.sub(r"strata::kernels::\(anonymous namespace\)::","",m.group(2))[:60]+">") if m else n[:70]
    key=(short, r["Grid_Size_X"], r["Workgroup_Size_X"], r["VGPR_Count"], r["SGPR_Count"], r["Scratch_Size"], r["LDS_Block_Size"])
    agg[key].append(int(r["End_Timestamp"])-int(r["Start_Timestamp"]))
for k,v in agg.items():
    v.sort(); print(f"{v[len(v)//2]/1000:8.1f} us med  n={len(v):4d}  grid={k[1]:>8} wg={k[2]} vgpr={k[3]} sgpr={k[4]} scratch={k[5]} lds={k[6]}  {k[0]}")
