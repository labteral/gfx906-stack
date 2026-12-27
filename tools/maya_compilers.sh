#!/usr/bin/env bash
# Run in an empty scratch directory with the generated source on stdin.
set -euo pipefail
set -C
for obj in kernel.cpp reference.o tuned.o nativecpu.o llvm.o llvmcpu.o run; do
    test ! -e "$obj"
done
cat > kernel.cpp
gcc=${CXX:-g++}
clang=${CLANGXX:-clang++}
"$gcc" --version >&2
"$clang" --version >&2
flags=(-std=c++20 -O3 -DNDEBUG -fno-fast-math -fPIE -pthread)
compile() {
    local driver=$1 name=$2
    shift 2
    "$driver" "${flags[@]}" "$@" -DMETHOD="$name" -c kernel.cpp -o "$name.o"
}
compile "$gcc" reference
compile "$gcc" tuned -mtune=broadwell
compile "$gcc" nativecpu -march=broadwell
compile "$clang" llvm
compile "$clang" llvmcpu -march=broadwell
"$gcc" "${flags[@]}" kernel.cpp reference.o tuned.o nativecpu.o llvm.o llvmcpu.o -o run
./run
