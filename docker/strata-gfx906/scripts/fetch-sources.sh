#!/bin/bash
# fetch-sources.sh - (inside the "sources" stage) check out the pinned upstream
# commits and apply the patch series with `git am`.
#   /src   = Niko1221/Strata @ STRATA_COMMIT + /patches/strata/*.patch
#   /dsv41 = Niko1221/Strata @ DSV41_COMMIT  + /patches/dsv41/*.patch   (if BUILD_DSV41=1)
set -euo pipefail
: "${STRATA_REPO:?}" "${STRATA_COMMIT:?}"
GIT=(git -c user.name=gfx906-stack -c user.email=gfx906-stack@localhost -c advice.detachedHead=false)

checkout() {  # dir commit ; abbreviated commits are fine (blobless clone keeps all commits)
  local dir=$1 commit=$2
  "${GIT[@]}" clone --quiet --filter=blob:none --no-checkout "$STRATA_REPO" "$dir"
  "${GIT[@]}" -C "$dir" checkout --quiet --detach "$commit"
}

apply_series() {  # dir patchdir
  local dir=$1 pdir=$2 n=0
  shopt -s nullglob
  local patches=("$pdir"/*.patch)
  for p in "${patches[@]}"; do
    "${GIT[@]}" -C "$dir" am --quiet --keep-cr "$p" || { echo "git am failed on $(basename "$p")" >&2; "${GIT[@]}" -C "$dir" am --show-current-patch=diff | head -40 >&2; exit 1; }
    n=$((n + 1))
  done
  echo "$n"
}

checkout /src "$STRATA_COMMIT"
up=$(git -C /src rev-parse HEAD)
n=$(apply_series /src /patches/strata)
{
  echo "strata upstream: $STRATA_REPO $up"
  echo "strata patches applied: $n"
  git -C /src log --format='  %h %s' -n "$n"
} > /src/SOURCE.txt
# build id written into the engine manifests: upstream commit + patch count
echo "${up:0:9}+p${n}" > /src/SOURCE_COMMIT

mkdir -p /dsv41
if [ "${BUILD_DSV41:-1}" = 1 ]; then
  rm -rf /dsv41
  checkout /dsv41 "${DSV41_COMMIT:?}"
  dup=$(git -C /dsv41 rev-parse HEAD)
  dn=$(apply_series /dsv41 /patches/dsv41)
  { echo "strata-dsv41 upstream: $STRATA_REPO $dup"; echo "strata-dsv41 patches applied: $dn";
    git -C /dsv41 log --format='  %h %s' -n "$dn"; } >> /src/SOURCE.txt
  rm -rf /dsv41/.git
fi
rm -rf /src/.git
cat /src/SOURCE.txt
