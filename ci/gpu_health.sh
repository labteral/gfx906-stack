#!/bin/bash
# gpu_health.sh [OUTFILE] - read-only health snapshot of every gfx906 card in the VM
# (no GPU work, no lock needed).  Prints key=value lines + a verdict per card.
#   ECC/RAS counters (ras/*), bad pages, temperatures, power, clocks, PCIe link,
#   amdgpu errors in the kernel log since boot, KFD target ID (sramecc+/-).
# Exit 0 = healthy, 1 = warnings, 2 = errors (UE, bad pages, GPU reset/hang...).
OUT=${1:-/dev/stdout}
rc=0
{
echo "date=$(date -Is)"
echo "kernel=$(uname -r)"
for dev in /sys/class/drm/card*/device; do
  [ -r "$dev/vendor" ] && [ "$(cat $dev/vendor)" = 0x1002 ] || continue
  did=$(cat $dev/device); case $did in 0x66af|0x66a1|0x66a0|0x66a2|0x66a3|0x66a7) ;; *) continue ;; esac
  card=$(basename "$(dirname "$dev")"); pci=$(basename "$(readlink -f "$dev")")
  name=$([ $did = 0x66af ] && echo "Radeon VII" || echo "Vega20 $did (Pro VII/MI50)")
  echo "## $card $pci $did $name"
  echo "$card.vbios=$(cat $dev/vbios_version 2>/dev/null)"
  echo "$card.unique_id=$(cat $dev/unique_id 2>/dev/null)"
  echo "$card.pcie_link=$(cat $dev/current_link_speed 2>/dev/null) x$(cat $dev/current_link_width 2>/dev/null) (max $(cat $dev/max_link_speed 2>/dev/null) x$(cat $dev/max_link_width 2>/dev/null))"
  # KFD node -> target ID
  for n in /sys/devices/virtual/kfd/kfd/topology/nodes/*; do
    [ "$(awk '$1=="location_id"{print $2}' $n/properties)" = "$(( (0x${pci:5:2} << 8) | (0x${pci:8:2} << 3) | ${pci:11:1} ))" ] || continue
    cap=$(awk '$1=="capability"{print $2}' $n/properties)
    gfx=$(awk '$1=="gfx_target_version"{print $2}' $n/properties)
    s=$(( (cap >> 26) & 1 ))   # HSA_CAP_SRAM_EDCSUPPORTED (0x04000000) -> ROCr reports sramecc+
    echo "$card.kfd_node=$(basename $n) gfx_target_version=$gfx sramecc=$([ $s = 1 ] && echo + || echo -)"
  done
  if [ -d $dev/ras ]; then
    echo "$card.ras_features=$(cat $dev/ras/features 2>/dev/null | tr -d '\n')"
    for f in umc_err_count gfx_err_count sdma_err_count mmhub_err_count; do
      [ -r $dev/ras/$f ] || continue
      v=$(tr '\n' ' ' < $dev/ras/$f); echo "$card.ras_$f=$v"
      ue=$(grep -o 'ue: [0-9]*' $dev/ras/$f | awk '{print $2}'); ce=$(grep -o 'ce: [0-9]*' $dev/ras/$f | awk '{print $2}')
      [ "${ue:-0}" -gt 0 ] && { echo "$card.ERROR=uncorrectable ECC errors in $f"; rc=2; }
      [ "${ce:-0}" -gt 0 ] && { echo "$card.WARN=correctable ECC errors in $f"; [ $rc -lt 1 ] && rc=1; }
    done
    nbp=$(grep -c . $dev/ras/gpu_vram_bad_pages 2>/dev/null)
    echo "$card.ras_bad_pages=$nbp"
    [ "${nbp:-0}" -gt 0 ] && { echo "$card.WARN=retired VRAM pages present"; [ $rc -lt 1 ] && rc=1; }
  else
    echo "$card.ras=absent (expected on Radeon VII: no ECC)"
  fi
  hw=$(ls -d $dev/hwmon/hwmon* | head -1)
  for t in $hw/temp*_input; do l=$(cat ${t%_input}_label 2>/dev/null); echo "$card.temp_${l:-$(basename $t)}_C=$(( $(cat $t) / 1000 ))"; done
  echo "$card.power_W=$(( $(cat $hw/power1_input 2>/dev/null || cat $hw/power1_average 2>/dev/null || echo 0) / 1000000 )) cap_W=$(( $(cat $hw/power1_cap) / 1000000 ))"
  echo "$card.fan_rpm=$(cat $hw/fan1_input 2>/dev/null)"
  echo "$card.sclk=$(grep '\*' $dev/pp_dpm_sclk | awk '{print $2}') mclk=$(grep '\*' $dev/pp_dpm_mclk | awk '{print $2}') sclk_max=$(tail -1 $dev/pp_dpm_sclk | awk '{print $2}') level=$(cat $dev/power_dpm_force_performance_level)"
  echo "$card.vram_used_MiB=$(( $(cat $dev/mem_info_vram_used) / 1048576 ))"
  jt=$(cat $hw/temp2_input 2>/dev/null || echo 0); [ $((jt/1000)) -ge 100 ] && { echo "$card.WARN=junction temperature >= 100C"; [ $rc -lt 1 ] && rc=1; }
done
# kernel log since boot (needs sudo -n or readable journal)
KLOG=$(sudo -n journalctl -k -b --no-pager 2>/dev/null || dmesg 2>/dev/null)
echo "## kernel log (this boot)"
echo "klog.eeprom_header_fail=$(grep -c 'Failed to read EEPROM table header' <<<"$KLOG")"
echo "klog.ras_ue=$(grep -ciE 'uncorrectable|ue error|poison' <<<"$KLOG")"
echo "klog.gpu_reset=$(grep -ciE 'GPU reset|gpu recover|ring .* timeout|job timed out' <<<"$KLOG")"
echo "klog.vm_fault=$(grep -ciE 'VM_L2_PROTECTION_FAULT|\[gfxhub\] page fault|retry page fault' <<<"$KLOG")"
echo "klog.amdgpu_errors=$(grep -iE 'amdgpu|kfd' <<<"$KLOG" | grep -ciE '\berror\b|\*ERROR\*|failed')"
echo "klog.wq_hogged=$(grep -c 'hogged CPU' <<<"$KLOG")"
grep -iE 'amdgpu|kfd' <<<"$KLOG" | grep -iE '\*ERROR\*|failed|fault|reset|timeout' | grep -viE 'EEPROM|I2C|smu_v11_0_i2c|TX was terminated' | tail -5 | sed 's/^/klog.recent: /'
if grep -qiE 'GPU reset|ring .* timeout|job timed out' <<<"$KLOG"; then rc=2; fi
if grep -qiE 'PROTECTION_FAULT|page fault' <<<"$KLOG"; then [ $rc -lt 1 ] && rc=1; fi
echo "health_rc=$rc"
} > "$OUT"
exit $rc
