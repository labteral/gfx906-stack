#!/bin/bash
# check-image.sh - build-time acceptance checks (no GPU needed), same as the
# community recipe: component manifests verify, every library of every program
# resolves inside the image, the programs start (--version), shape engines name
# their geometry, the q4_lite component carries strata-q4-lite; plus strata-dsv41.
set -e
ign='libcuda\.so|libnvidia|libhsa-runtime64|libdrm_amdgpu'
for d in /opt/strata/components/engine/*/ /opt/strata/components/shapes/*/engine/*/; do
  [ -d "$d" ] || continue
  echo "== $d"
  PYTHONPATH=/opt/strata/terminal /opt/strata/terminal/python/bin/python3 -c \
    'import sys; from pathlib import Path; from strata_control import engine_component as ec; ec.verify(ec.read_manifest_any(Path(sys.argv[1])), full=True)' "$d"
  readers=0
  for f in "$d"strata "$d"strata-q4-lite "$d"strata-vision "$d"strata-vision-hip; do
    [ -f "$f" ] || continue
    miss=$(LD_LIBRARY_PATH="$d:/opt/rocm/lib" ldd "$f" 2>/dev/null | grep 'not found' | grep -v -E "$ign" || true)
    [ -z "$miss" ] || { echo "MISSING LIBS in $f"; echo "$miss"; exit 1; }
    case "${f##*/}" in
      strata-vision|strata-vision-hip) readers=$((readers + 1)); "$f" --version ;;
      *) LD_LIBRARY_PATH="$d:/opt/rocm/lib" "$f" --version ;;
    esac
  done
  case "$d" in */shapes/*/engine/*)
    shape=$(printf '%s' "$d" | sed 's|.*/shapes/\([^/]*\)/engine/.*|\1|')
    said=$(LD_LIBRARY_PATH="$d:/opt/rocm/lib" "$d"strata --geometry 2>/dev/null | head -1)
    [ "$said" = "$shape" ] || { echo "the engine in $d says --geometry '$said', not '$shape'"; exit 1; } ;;
  esac
  case "$d" in */shapes/q4_lite/*)
    [ -f "$d"strata-q4-lite ] || { echo "the q4_lite component has no strata-q4-lite"; exit 1; }
    q4=$(LD_LIBRARY_PATH="$d:/opt/rocm/lib" "$d"strata-q4-lite --version 2>/dev/null | head -1 | cut -d' ' -f1)
    [ "$q4" = strata-q4-lite ] || { echo "${d}strata-q4-lite does not name itself ('$q4')"; exit 1; } ;;
  esac
  [ "$readers" -ge 1 ] || { echo "no picture reader in $d"; exit 1; }
  echo "libraries of $d resolve inside this image, and its programs start"
done
if [ -f /opt/strata/dsv41/strata-dsv41 ]; then
  miss=$(LD_LIBRARY_PATH=/opt/rocm/lib ldd /opt/strata/dsv41/strata-dsv41 | grep 'not found' | grep -v -E "$ign" || true)
  [ -z "$miss" ] || { echo "MISSING LIBS in strata-dsv41"; echo "$miss"; exit 1; }
  echo "strata-dsv41: libraries resolve"
fi
cat /opt/strata/SOURCE.txt
