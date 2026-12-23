#!/usr/bin/env bash
# package-engines.sh IMAGE VERSION [OUTDIR] - take the gfx906 engines out of an image built by
# docker/strata-gfx906/build.sh and pack them for a GitHub release.
#   gfx906-engines-VERSION-linux-x86_64.tar.gz   the engines, their component folders, SOURCE.txt and licences
#   SHA256SUMS
# The engines need the ROCm user space of the ROCm image named in docker/strata-gfx906 (ROCM_IMAGE); the easiest way
# to run them is inside that image or the community Strata image. Refuses to pack a file that holds a private path.
set -euo pipefail
IMAGE=${1:?usage: package-engines.sh IMAGE VERSION [OUTDIR]}
VERSION=${2:?usage: package-engines.sh IMAGE VERSION [OUTDIR]}
OUT=$(mkdir -p "${3:-dist}" && cd "${3:-dist}" && pwd)
REPO=$(cd "$(dirname "$0")/.." && pwd)
name=gfx906-engines-$VERSION-linux-x86_64
work=$(mktemp -d)
cid=$(docker create "$IMAGE")
trap 'docker rm -f "$cid" >/dev/null 2>&1; rm -rf "$work"' EXIT
root=$work/$name
mkdir -p "$root/licenses"
docker cp "$cid:/opt/strata/components" "$root/components"
docker cp "$cid:/opt/strata/dsv41" "$root/dsv41"
docker cp "$cid:/opt/strata/SOURCE.txt" "$root/SOURCE.txt"
docker cp "$cid:/opt/strata/terminal/LICENSE" "$root/licenses/LICENSE.strata" 2>/dev/null ||
  curl -fsSL "https://raw.githubusercontent.com/Niko1221/Strata/HEAD/LICENSE" -o "$root/licenses/LICENSE.strata"
cp "$REPO/LICENSE" "$root/licenses/LICENSE.gfx906-stack"
cp "$REPO/engines/strata/README.md" "$root/PATCHES-strata.md"
if grep -rlaE '/home/[a-z]|/srv/|/vault/|(^|[^0-9.])(10\.[0-9]+\.[0-9]+\.[0-9]+|192\.168\.[0-9]+\.[0-9]+)([^0-9.]|$)' "$root" > "$work/private.txt"; then
  echo "FAIL: private paths or addresses in:"; sed "s#$root/##" "$work/private.txt"; exit 1
fi
tar -C "$work" --owner=0 --group=0 --numeric-owner --sort=name -czf "$OUT/$name.tar.gz" "$name"
(cd "$OUT" && sha256sum "$name.tar.gz" > SHA256SUMS)
find "$root" -type f -name 'strata*' -size +1M -exec ls -la {} \; | awk '{print $5, $9}' | sed "s#$root/##"
ls -la "$OUT"
