#!/bin/bash
# rebuild.sh [targets...]  - incremental build in the toolchain container
# Env: BUILD_DIR (host dir mounted at /b with build-q4lite/, default $HOME/gfx906-build)
T=${*:-strata}
docker run --rm -v "${BUILD_DIR:-$HOME/gfx906-build}":/b local/strata-gfx906-build:rocm10.1 bash -c "cd /b/build-q4lite && cmake --build . --target $T 2>&1 | grep -E 'error|FAILED|Linking' | head -30"
