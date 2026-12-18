# Throw-away image: the ROCm 10.1 gfx906 image plus rocprofiler-sdk (and, with
# BUILD_ROCR=1, the ROCr runtime) built from ROCm/rocm-systems at SDK_REF, installed
# in /opt/rocprofiler-sdk-new (the image's own ROCm stays untouched; use it with
# LD_LIBRARY_PATH=/opt/rocprofiler-sdk-new/lib).  Used by test_newer_sdk.sh to check
# whether a newer rocprofiler-sdk (single completion monitor thread,
# rocm-systems#9984, and later fixes) still deadlocks on doorbell_repro / Strata.
#
# Public TheRock nightlies (whl/tarball/deb channels) stop at 2026-08-22, i.e.
# before #9984 (2026-09-15), so the SDK is built from source instead.  #9984 was
# developed on top of ROCr changes (hsa_amd_signal_wait_any), hence BUILD_ROCR.
ARG ROCM_IMAGE=mixa3607/rocm-gfx906:10.1-complete
FROM ${ROCM_IMAGE}
ARG SDK_REF=6cdcc6a08813ca7940f0ba5b5fb48ae70116b712
ARG BUILD_ROCR=1
ARG JOBS=8
ARG CPUS=16-29
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git cmake ninja-build make g++ python3-dev python3-pip \
      libdw-dev libelf-dev libsqlite3-dev libdrm-dev libnuma-dev xxd pkg-config ca-certificates && rm -rf /var/lib/apt/lists/*
RUN git init -q /src && cd /src && git remote add origin https://github.com/ROCm/rocm-systems \
 && git -c protocol.version=2 fetch -q --depth 1 --filter=blob:none origin "$SDK_REF" && git checkout -q FETCH_HEAD \
 && git sparse-checkout set projects/rocprofiler-sdk projects/rocr-runtime \
 && for m in $(git config -f .gitmodules --get-regexp '^submodule\..*\.path$' | awk '{print $2}' | grep '^projects/rocprofiler-sdk/external/' | grep -vE 'googletest|doxygen|pybind11'); do \
      git submodule update -q --init --depth 1 "$m" || exit 1; done \
 && git rev-parse HEAD > /src/SDK_COMMIT
RUN if [ "$BUILD_ROCR" = 1 ]; then cd /src/projects/rocr-runtime \
 && taskset -c ${CPUS} nice -n 19 cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_INSTALL_PREFIX=/opt/rocprofiler-sdk-new \
 && taskset -c ${CPUS} nice -n 19 cmake --build build -j ${JOBS} && cmake --install build; fi
WORKDIR /src/projects/rocprofiler-sdk
RUN taskset -c ${CPUS} nice -n 19 cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="/opt/rocprofiler-sdk-new;/opt/rocm" -DCMAKE_INSTALL_PREFIX=/opt/rocprofiler-sdk-new \
      -DROCPROFILER_BUILD_TESTS=OFF -DROCPROFILER_BUILD_SAMPLES=OFF -DROCPROFILER_BUILD_DOCS=OFF \
      -DROCPROFILER_BUILD_PYTHON=OFF \
 && taskset -c ${CPUS} nice -n 19 cmake --build build -j ${JOBS} && cmake --install build \
 && cp /src/SDK_COMMIT /opt/rocprofiler-sdk-new/SDK_COMMIT \
 && for l in libdw.so.1 libelf.so.1 libnuma.so.1; do cp -L /usr/lib/x86_64-linux-gnu/$l /opt/rocprofiler-sdk-new/lib/ || true; done
ENV ROCPROFV3_NEW=/opt/rocprofiler-sdk-new/bin/rocprofv3
