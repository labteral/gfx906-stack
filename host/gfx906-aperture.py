#!/usr/bin/env python3
"""Read PCI BAR size, supported sizes and amdgpu memory counters on Linux."""
from pathlib import Path
import sys


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def report(device):
    driver = device / "driver"
    print(device.name, driver.resolve().name if driver.is_symlink() else "unbound")
    resource = read(device / "resource")
    if resource:
        start, end, flags = map(lambda x: int(x, 16), resource.splitlines()[0].split())
        if flags and end >= start:
            print("BAR0 MiB", (end - start + 1) >> 20)
    sizes = read(device / "resource0_resize")
    if sizes:
        mask = int(sizes, 16)
        print("Advertised BAR0 sizes in MiB", [1 << i for i in range(mask.bit_length()) if mask & (1 << i)])
    for name in ("current_link_speed", "current_link_width", "max_link_speed", "max_link_width"):
        print(name, read(device / name) or "unknown")
    for kind in ("vram_total", "vram_used", "vis_vram_total", "vis_vram_used"):
        value = read(device / ("mem_info_" + kind))
        if value is not None:
            print(kind, f"{int(value) / 2**20:.1f} MiB")
    counts = read(device / "ras" / "gfx_err_count")
    if counts:
        print("Graphics RAS", *counts.splitlines())


if __name__ == "__main__":
    devices = [d for d in sorted(Path("/sys/bus/pci/devices").glob("*"))
               if read(d / "vendor") == "0x1002" and read(d / "device") in {"0x66af", "0x66a1", "0x66a0", "0x66a3"}]
    if not devices:
        sys.exit("No matching Vega 20 PCI function found")
    for device in devices:
        report(device)
