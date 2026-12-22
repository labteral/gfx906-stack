#!/bin/bash
# od.sh apply|reset|show - apply a validated overdrive point to a gfx906 card, or put the stock values back.
# Reads OD_ENV (default: od.env next to this script):
#   CARD=card1            DRM card of the GPU
#   STOCK="1801 1000 1110"  the card's stock sclk (MHz), mclk (MHz) and voltage of curve point 2 (mV)
#   POINT="1950 1200 1150"  the validated point to apply (same three fields); empty or missing = leave stock
# Needs the overdrive bit in amdgpu.ppfeaturemask (pp_od_clk_voltage present) and root.
# Validate a point first with bench/overdrive/od_sweep.sh: bitwise engine output and a VRAM pattern test under load.
set -u
here=$(cd "$(dirname "$0")" && pwd)
OD_ENV=${OD_ENV:-$here/od.env}
[ -f "$OD_ENV" ] && . "$OD_ENV"
CARD=${CARD:-card1}
OD=/sys/class/drm/$CARD/device/pp_od_clk_voltage
[ -e "$OD" ] || { echo "od.sh: no $OD (overdrive not enabled), nothing done"; exit 0; }
w() { echo "$1" > "$OD"; }
point2() { awk '/^OD_VDDC_CURVE:/{f=1;next} /^OD_/{f=0} f && /^2:/{print $2, $3}' "$OD"; }
mclk() { awk '/^OD_MCLK:/{f=1;next} /^OD_/{f=0} f && /^1:/{print $2}' "$OD"; }
set_point() {  # sclk mclk mv
  w "s 1 $1" && w "m 1 $2" && w "vc 2 $1 $3" && w c
}
case "${1:-show}" in
  apply)
    if [ -z "${POINT:-}" ]; then echo "od.sh: no POINT set, leaving stock"; exit 0; fi
    : "${STOCK:?od.sh: STOCK must be set when POINT is set}"
    set_point $POINT || { echo "od.sh: point rejected, restoring stock"; set_point $STOCK; exit 1; }
    echo "od.sh: applied sclk/vddc $(point2), mclk $(mclk)"
    ;;
  reset)
    [ -n "${STOCK:-}" ] || { echo "od.sh: STOCK not set, nothing done"; exit 0; }
    w r; set_point $STOCK
    echo "od.sh: stock restored: $(point2), mclk $(mclk)"
    ;;
  show)
    echo "sclk/vddc $(point2), mclk $(mclk)"
    ;;
  *) echo "usage: od.sh apply|reset|show"; exit 2 ;;
esac
