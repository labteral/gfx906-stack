#!/bin/sh
# strata-dsv41 - DeepSeek-V4.1 engine (gfx906 port, experimental), see engines/strata-dsv41.
# Uses the ROCm libraries of the image; extra libraries of the engine package if any.
E=$(dirname "$(find /opt/strata/components/engine -maxdepth 2 -type f -name strata | head -1)")
export LD_LIBRARY_PATH="${E:+$E:}/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -x /opt/strata/dsv41/strata-dsv41 ] || { echo "this image was built without strata-dsv41 (BUILD_DSV41=0)" >&2; exit 1; }
exec /opt/strata/dsv41/strata-dsv41 "$@"
