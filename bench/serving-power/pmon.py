#!/usr/bin/env python3
"""pmon.py OUT [HZ] -- sample the GPU $CARD (default card1) at HZ (default 10) until killed.
Columns: epoch power_W edge_C junction_C mem_C fan_rpm pwm sclk_MHz mclk_MHz busy_pct cap_W level"""
import os, sys, time, glob, re, signal
D = "/sys/class/drm/%s/device" % os.environ.get("CARD", "card1")
H = glob.glob(D + "/hwmon/hwmon*")[0]
out = open(sys.argv[1], "a", buffering=1)
hz = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
def rd(p):
    try:
        with open(p) as f: return f.read()
    except Exception: return ""
def cur(p):
    m = re.search(r"(\d+)Mhz \*", rd(p))
    return m.group(1) if m else "0"
P = H + "/power1_average" if glob.glob(H + "/power1_average") else H + "/power1_input"
dt = 1.0 / hz; nxt = time.time()
while True:
    t = time.time()
    w = rd(P).strip() or "0"
    row = (f"{t:.3f} {int(w)/1e6:.2f} {int(rd(H+'/temp1_input') or 0)/1000:.0f} {int(rd(H+'/temp2_input') or 0)/1000:.0f} "
           f"{int(rd(H+'/temp3_input') or 0)/1000:.0f} {rd(H+'/fan1_input').strip() or 0} {rd(H+'/pwm1').strip() or 0} "
           f"{cur(D+'/pp_dpm_sclk')} {cur(D+'/pp_dpm_mclk')} {rd(D+'/gpu_busy_percent').strip() or 0} "
           f"{int(rd(H+'/power1_cap') or 0)/1e6:.0f} {rd(D+'/power_dpm_force_performance_level').strip()}")
    out.write(row + "\n")
    nxt += dt
    s = nxt - time.time()
    if s > 0: time.sleep(s)
    else: nxt = time.time()
