# Strata for AMD gfx906 (Radeon VII / Radeon Pro VII / MI50 / MI60), built from
# the upstream commit pinned in engines/strata/UPSTREAM plus this repo's patch
# series (engines/strata/patches/*.patch, applied with `git am`), and the
# DeepSeek-V4.1 engine strata-dsv41 (engines/strata-dsv41).
#
# Same layout as the community image (mixa3607/strata-gfx906, ML-gfx906 recipe):
#   /opt/strata/components/engine/<ver>-linux-x86_64-hip-gfx906/          strata (default geometry), strata-vision
#   /opt/strata/components/shapes/q4_lite/engine/<ver>-...-gfx906-q4-lite/ strata (q4_lite), strata-q4-lite, strata-vision
#   /opt/strata/terminal                                                    the Terminal (venv in terminal/python)
# plus (not in the community image):
#   /opt/strata/dsv41/strata-dsv41   (also on PATH)
#   /opt/strata/SOURCE.txt           upstream commits and the applied patch series
#
# Do not call `docker build` on this file directly: docker/strata-gfx906/build.sh
# assembles the build context (patches, pins) and takes the shared GPU/CPU lock.
# Every compile step is pinned to $CPUS with nice 19 and at most $JOBS jobs.

ARG ROCM_IMAGE=mixa3607/rocm-gfx906:10.1-complete

############# base #############
FROM ${ROCM_IMAGE} AS rocm_base
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates libatomic1 libgomp1 python3 tini git python3-venv && \
    rm -rf /var/lib/apt/lists/*
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 LANG=C.UTF-8 LC_ALL=C.UTF-8

############# sources: upstream commit + patch series #############
FROM rocm_base AS sources
ARG STRATA_REPO=https://github.com/Niko1221/Strata.git
ARG STRATA_COMMIT
ARG DSV41_COMMIT
ARG BUILD_DSV41=1
COPY patches/strata/ /patches/strata/
COPY patches/dsv41/ /patches/dsv41/
COPY scripts/fetch-sources.sh /usr/local/bin/fetch-sources.sh
RUN STRATA_REPO="$STRATA_REPO" STRATA_COMMIT="$STRATA_COMMIT" DSV41_COMMIT="$DSV41_COMMIT" \
    BUILD_DSV41="$BUILD_DSV41" bash /usr/local/bin/fetch-sources.sh

############# build #############
FROM rocm_base AS build
ARG ROCM_ARCH=gfx906
ARG JOBS=8
ARG CPUS=16-29
ARG BUILD_DSV41=1
ARG STRATA_PICTURE_READER=cpu
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential cmake ninja-build ccache && \
    rm -rf /var/lib/apt/lists/*
COPY --from=sources /src /src
COPY --from=sources /dsv41 /dsv41
COPY scripts/build-engines.sh /usr/local/bin/build-engines.sh
ENV CCACHE_DIR=/ccache CCACHE_MAXSIZE=8G CCACHE_BASEDIR=/
RUN --mount=type=cache,id=strata-gfx906-ccache,target=/ccache \
    ROCM_ARCH="$ROCM_ARCH" JOBS="$JOBS" CPUS="$CPUS" BUILD_DSV41="$BUILD_DSV41" \
    STRATA_PICTURE_READER="$STRATA_PICTURE_READER" bash /usr/local/bin/build-engines.sh

############# final #############
FROM rocm_base AS final
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      tini ca-certificates libgomp1 libatomic1 python3 python3-venv \
      libdrm2 libdrm-amdgpu1 libelf1t64 libtinfo6 libpci3 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=sources /src/terminal /opt/strata/terminal
COPY --from=build /out/components/engine/ /opt/strata/components/engine/
COPY --from=build /out/components/shapes/ /opt/strata/components/shapes/
COPY --from=build /out/dsv41/ /opt/strata/dsv41/
COPY --from=build /out/SOURCE.txt /opt/strata/SOURCE.txt
COPY --from=sources /src/tools/docker/entrypoint.sh /opt/strata/entrypoint.sh
COPY --from=sources /src/tools/docker/healthcheck.sh /opt/strata/healthcheck.sh
COPY --from=sources /src/tools/docker/strata-wrapper.sh /usr/local/bin/strata
COPY scripts/strata-dsv41-wrapper.sh /usr/local/bin/strata-dsv41
RUN chmod 0755 /opt/strata/entrypoint.sh /opt/strata/healthcheck.sh /usr/local/bin/strata /usr/local/bin/strata-dsv41

# The Terminal's private runtime (upstream ships a pinned CPython; here a venv
# with the pins of terminal/requirements*.txt), as in the community image.
RUN set -eux; cd /opt/strata/terminal; python3 -m venv python; \
    python/bin/pip install --no-cache-dir -r requirements.txt -r requirements-monitor.txt; \
    bin/strata --version

# Same acceptance checks as the community recipe: manifests verify, every library
# resolves inside the image, the programs start, shape engines name their geometry.
COPY scripts/check-image.sh /usr/local/bin/check-strata-image
RUN bash /usr/local/bin/check-strata-image

WORKDIR /opt/strata
ENV STRATA_COMPONENTS_DIR=/opt/strata/components \
    STRATA_INSTALL_DIR=/data/install \
    XDG_STATE_HOME=/data/state \
    XDG_CONFIG_HOME=/data/config \
    HOME=/data/home \
    PORT=8080 \
    PYTHONNOUSERSITE=1 \
    STRATA_IN_DOCKER=1
VOLUME ["/data"]
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=8s --start-period=2h --retries=3 CMD ["/opt/strata/healthcheck.sh"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/strata/entrypoint.sh"]
CMD ["run"]
