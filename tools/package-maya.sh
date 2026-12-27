#!/usr/bin/env bash
# Build a local Maya DS4 HIP candidate from two pinned Git objects. No downloads or installation.
set -euo pipefail
export LC_ALL=C GIT_NO_REPLACE_OBJECTS=1 GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=''
unset CDPATH
umask 022
fail() { echo "FAIL: $*" >&2; exit 1; }
[[ $# == 4 ]] || fail "usage: package-maya.sh MAYA_REPO LLAMA_CPP_REPO BUILD_NUMBER OUTDIR"
[[ $3 =~ ^[1-9][0-9]*$ ]] || fail "use a positive build number"
repo=$(cd "$(dirname "$0")/.." && pwd -P)
maya=51748ca0ee993e970e7dd15f06bbac624531e102
llama=3cf03257f219afbe7334045ff7c6a06ac68c627d
patch=0ea245743c5fc4fe65cee5b492ffa9e61a0f9f4d156cb9ad9a2672ecc8c440a6
id=${maya}-plan105-${patch:0:12}
version=$(git -C "$1" show "$maya:VERSION")
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "unexpected Maya VERSION"
git -C "$2" cat-file -e "$llama^{commit}"
name=maya-ds4-$version-gfx906.$3-linux-x86_64
mkdir -p -- "$4"
out=$(cd "$4" && pwd -P)
for file in "$out/SHA256SUMS" "$out/$name.tar.gz"; do
  [[ ! -e $file && ! -L $file ]] || fail "use a fresh output directory"
done
work=$(mktemp -d)
work=$(cd "$work" && pwd -P)
trap 'rm -rf -- "$work"' EXIT
root=$work/$name
mkdir -p "$work/maya" "$work/llama.cpp" "$root/licenses" "$root/patches"
install -m 644 "$repo/tools/maya-plan105.patch" "$root/patches/"
(cd "$root" && echo "$patch  patches/maya-plan105.patch" | sha256sum -c -)

# Ignore both working trees, including their build caches and untracked files.
git -C "$1" archive "$maya" | tar -xf - -C "$work/maya"
git -C "$2" archive "$llama" | tar -xf - -C "$work/llama.cpp"
cd "$work"
export GIT_CEILING_DIRECTORIES="$work"
grep -q "^$llama " maya/third_party/ggml/VERSION.txt || fail "unexpected ggml pin"
(cd maya && git apply --no-index --whitespace=error "$root/patches/maya-plan105.patch")
install -m 644 "$repo/LICENSE" "$root/licenses/LICENSE.gfx906-stack"
install -m 644 maya/LICENSE "$root/licenses/LICENSE.maya"
install -m 644 maya/LICENSES.md "$root/licenses/"
install -m 644 llama.cpp/LICENSE "$root/licenses/LICENSE.llama.cpp"
for lib in ggml exllamav3 beellama.cpp; do
  install -m 644 "maya/third_party/$lib/LICENSE" "$root/licenses/LICENSE.$lib"
done
for file in "$root"/licenses/*; do [[ -s $file ]] || fail "empty licence"; done

# Keep the actual build recipe with the binary. Run it from the parent of both source trees.
cat > "$root/build.sh" <<'BUILD'
#!/usr/bin/env bash
set -euo pipefail
[[ ! -e build ]] || { echo "Use a fresh build directory" >&2; exit 1; }
rocm=${ROCM_PATH:-/opt/rocm}
map="-ffile-prefix-map=$PWD=."
cmake -S maya -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_SKIP_RPATH=ON \
  -DMAYA_BUILD_ID="${1:?missing build id}" -DMAYA_PORTABLE=ON -DMAYA_BUILD_TESTS=OFF \
  -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON \
  -DMAYA_GGML_DIR="$PWD/llama.cpp" -DCMAKE_HIP_ARCHITECTURES=gfx906 -DQ4_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_PLATFORM=amd -DCMAKE_HIP_COMPILER="$rocm/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$rocm" -DCMAKE_PREFIX_PATH="$rocm" \
  -DCMAKE_C_FLAGS="$map" -DCMAKE_CXX_FLAGS="$map" -DCMAKE_HIP_FLAGS="$map -fno-fast-math" \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build build --target maya-ds4
BUILD
chmod 755 "$root/build.sh"
"$root/build.sh" "$id"
bin=$root/maya-ds4
[[ -f build/maya-ds4 && -x build/maya-ds4 && ! -L build/maya-ds4 ]] || fail "missing executable"
install -m 755 build/maya-ds4 "$bin"
readelf -W -h -S -d "$bin" > elf.txt
grep -Eq 'Machine:.*(X86-64|x86-64)' elf.txt || fail "expected x86-64"
grep -q '\.interp ' elf.txt || fail "missing ELF interpreter"
grep -q '\.hip_fatbin' elf.txt || fail "missing HIP code"
grep -q 'NEEDED.*libamdhip64' elf.txt || fail "missing HIP runtime dependency"
# The ROCm 10.1 HIP linker can add its own system library path even
# with CMake RPATH disabled. Reject lists, relative paths and build trees.
while IFS= read -r entry; do
  [[ $entry == *"[/opt/rocm/core-10.1/lib]" ]] || fail "unexpected runtime search path: $entry"
done < <(grep -E '\((RPATH|RUNPATH)\)' elf.txt)
for marker in gfx906 "$id" DS4_TEST_PLAN105 'fixed planner 105'; do
  grep -aFq "$marker" "$bin" || fail "missing binary marker: $marker"
done

cat > "$root/run-maya-ds4" <<'RUN'
#!/usr/bin/env bash
set -euo pipefail
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
exec "$here/maya-ds4" "$@"
RUN
chmod 755 "$root/run-maya-ds4"
install -m 644 "$repo/engines/maya/README.md" "$root/README.md"
{
  echo "Project Maya https://github.com/mw00/project-maya.git $maya"
  echo "llama.cpp https://github.com/ggml-org/llama.cpp.git $llama"
  echo "Patch 1 patches/maya-plan105.patch SHA256 $patch"
  echo "Build $name"
  echo "Command ./build.sh $id"
  cmake --version | sed -n '1p'
  "${ROCM_PATH:-/opt/rocm}/llvm/bin/clang++" --version | sed -n '1p'
  grep -E '\((NEEDED|RPATH|RUNPATH)\)' elf.txt
} > "$root/SOURCE.txt"
(
  cd "$root"
  sha256sum README.md SOURCE.txt build.sh maya-ds4 run-maya-ds4 licenses/* patches/* > SHA256SUMS
  sha256sum -c SHA256SUMS
)

# Scan binary bytes too. A read error must never count as a clean scan.
private='/(home|Users|root|srv|vault|mnt|media|workspace|private|var/folders|maya/work|tmp|var/tmp)/'
private+='|(^|[^0-9.])(10\.[0-9]+|192\.168|172\.(1[6-9]|2[0-9]|3[01]))\.[0-9]+\.[0-9]+([^0-9.]|$)'
status=0
grep -ralE "$private" "$name" || status=$?
[[ $status == 1 ]] || fail "private path or address in payload, or scan failed"
status=0
grep -ralF -e "$work/" -e "$repo/" "$name" || status=$?
[[ $status == 1 ]] || fail "local build path in payload, or scan failed"
tar --owner=0 --group=0 --numeric-owner --sort=name --mtime=@0 -cf - "$name" | gzip -n > "$name.tar.gz"
sha256sum "$name.tar.gz" > SHA256SUMS
set -C
cat "$name.tar.gz" > "$out/$name.tar.gz"
cat SHA256SUMS > "$out/SHA256SUMS"
(cd "$out" && sha256sum -c SHA256SUMS)
