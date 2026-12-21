#!/bin/bash
# knob.sh SPEC   -- apply one power setting to the GPU $CARD (default card1; needs passwordless sudo).  SPEC is a comma list of:
#   cap=W            power1_cap in watts
#   lvl=auto|low|high|manual|profile_standard|profile_peak|...
#   s=MASK           pp_dpm_sclk states (e.g. "3" or "0 1 2"), implies lvl=manual
#   m=MASK           pp_dpm_mclk states (e.g. "2"), implies lvl=manual
#   fan=PWM          fixed fan duty 0..255 (pwm1_enable=1)
#   default          nothing (control)
# knob.sh reset  -- back to the defaults: cap 250 W, level auto (clears masks), fan auto (pwm1_enable=2)
# knob.sh show   -- print the current state
D=/sys/class/drm/${CARD:-card1}/device; H=$(ls -d $D/hwmon/hwmon* | head -1)
w() { echo "$1" | sudo -n tee "$2" > /dev/null || echo "knob: FAILED writing '$1' to $2" >&2; }
show() { echo "cap=$(( $(cat $H/power1_cap)/1000000 )) lvl=$(cat $D/power_dpm_force_performance_level) sclk=[$(grep -o '^[0-9]*: [0-9]*Mhz \*' $D/pp_dpm_sclk)] mclk=[$(grep -o '^[0-9]*: [0-9]*Mhz \*' $D/pp_dpm_mclk)] pwm_enable=$(cat $H/pwm1_enable) pwm=$(cat $H/pwm1) fan=$(cat $H/fan1_input) Tj=$(( $(cat $H/temp2_input)/1000 ))"; }
reset() {
  w $(cat $H/power1_cap_default) $H/power1_cap
  w auto $D/power_dpm_force_performance_level
  w 2 $H/pwm1_enable
}
case "$1" in
  reset) reset; show; exit ;;
  show) show; exit ;;
esac
IFS=, read -ra kv <<< "$1"
for x in "${kv[@]}"; do
  k=${x%%=*}; v=${x#*=}
  case $k in
    cap) w $((v*1000000)) $H/power1_cap ;;
    lvl) w $v $D/power_dpm_force_performance_level ;;
    s) w manual $D/power_dpm_force_performance_level; w "$v" $D/pp_dpm_sclk ;;
    m) w manual $D/power_dpm_force_performance_level; w "$v" $D/pp_dpm_mclk ;;
    fan) w 1 $H/pwm1_enable; w $v $H/pwm1 ;;
    default) ;;
    *) echo "knob: unknown $x" >&2; exit 2 ;;
  esac
done
show
