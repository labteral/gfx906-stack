#!/bin/bash
# od_enable.sh - enable the amdgpu overdrive interface (pp_od_clk_voltage) without rebooting: add the overdrive bit
# to ppfeaturemask in modprobe.d and reload the module. Run under the GPU lock with nothing using the card.
set -u
CARD=${CARD:-card1}
cur=$(cat /sys/module/amdgpu/parameters/ppfeaturemask)
new=$(printf '0x%08x' $(( cur | 0x4000 )))
echo "ppfeaturemask: $cur -> $new"
echo "options amdgpu ppfeaturemask=$new" | sudo tee /etc/modprobe.d/amdgpu-od.conf
if [ -e /sys/class/drm/$CARD/device/pp_od_clk_voltage ]; then echo "already enabled"; exit 0; fi
sudo fuser /dev/kfd /dev/dri/renderD128 2>&1 | head -2
sudo timeout 60 modprobe -r amdgpu; rc=$?
echo "modprobe -r rc=$rc"
[ $rc = 0 ] || { lsmod | grep '^amdgpu'; exit 1; }
sudo timeout 120 modprobe amdgpu; echo "modprobe rc=$?"
sleep 8
ls /sys/class/drm/ | tr '\n' ' '; echo
cat /sys/module/amdgpu/parameters/ppfeaturemask
cat /sys/class/drm/$CARD/device/pp_od_clk_voltage 2>&1
sudo dmesg | tail -40 | grep -iE "amdgpu.*(error|fail|VRAM|initialized)" | tail -6
ls -la /dev/kfd /dev/dri/ | tail -6
