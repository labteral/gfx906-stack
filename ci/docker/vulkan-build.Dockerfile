# Build + run image for the llama.cpp Vulkan backend on gfx906 (Mesa RADV).
# Same Ubuntu release as the VM so the RADV in the container == host Mesa 26.0.x.
#   docker build -t local/gfx906-vulkan-build:u2604 -f vulkan-build.Dockerfile .
FROM ubuntu:26.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build ccache git ca-certificates pkg-config \
      libvulkan-dev glslc spirv-headers mesa-vulkan-drivers vulkan-tools \
      libssl-dev python3 && \
    rm -rf /var/lib/apt/lists/*
