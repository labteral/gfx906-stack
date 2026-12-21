# Setup: host, ROCm, validation

## Bare metal

Any recent distribution kernel has `amdgpu` with Vega 20 support. Add the user to the `video` and `render` groups. Install Docker and use the ROCm images below; nothing else is needed on the host.

## Proxmox VE passthrough (tested on Proxmox VE 9.2, kernel 7.0)

Files and details: `host/proxmox/` in the repository.

1. Build and load `vendor-reset` (DKMS) at boot, and add the udev rule `99-vendor-reset.rules` so the card's `reset_method` becomes `device_specific`. Without it a second VM start fails or hangs; with it dmesg shows `AMD_VEGA20: reset result = 0`.
2. Bind the card and its HDMI audio to `vfio-pci` from boot: `options vfio-pci ids=1002:66af,1002:66a1,1002:ab20 disable_vga=1` plus `softdep amdgpu pre: vfio-pci` and `softdep snd_hda_intel pre: vfio-pci`; add `vfio vfio_iommu_type1 vfio_pci` to the initramfs.
3. Add `initcall_blacklist=sysfb_init` to the kernel command line if the card is the boot VGA device: otherwise simpledrm (BOOTFB) keeps a reservation inside BAR0.
4. Pass only the GPU function: `hostpci0: 0000:XX:00,pcie=1`. The card has two PCIe bridges of its own in front of the GPU; passing the bridges fails ("no PCI device found" or `/dev/vfio/N` errors). Do not give it the ROM file of another card (Radeon VII and Pro VII VBIOS differ).
5. Machine type q35 with OVMF works. Inside the guest the PCIe link shows the virtual speed; the real link is in the host's `lspci -vv`.

## ROCm user space

- Images with gfx906 kernels: `mixa3607/rocm-gfx906:<version>-complete`, `mixa3607/llama.cpp-gfx906`, `mixa3607/strata-gfx906` (community, see github.com/mixa3607/ML-gfx906).
- The repository's `docker/strata-gfx906/build.sh` builds Strata at the pinned commit with the gfx906 patch series and `strata-dsv41` on top of the ROCm image (about 20 minutes with 8 jobs).
- Run containers with `--device=/dev/kfd --device=/dev/dri --group-add <video gid> --group-add <render gid> --ipc=host --ulimit memlock=-1 --security-opt seccomp=unconfined`. Pass group IDs as numbers: the image has no `render` group.
- Official llama.cpp ROCm release binaries contain no gfx906 code; they silently fall back to the CPU. Build with `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906` in the ROCm image, or use the Vulkan build (Mesa RADV).

## Validation

1. `host/validate-radeon-vii.sh`: target ID, sramecc probes, rocBLAS/hipBLAS, llama.cpp `test-backend-ops`, Strata engines, MIOpen. Expect 0 failures; the `sramecc-` probe is an expected failure on a `sramecc+` card.
2. `ci/nightly.sh`: bandwidth, GEMM, HIP and Vulkan `test-backend-ops` against the CPU (expect 0 FAIL; one Vulkan f16 MUL_MAT case with padded batch strides fails on llama.cpp master without `engines/llama.cpp/vulkan/` fix), Strata decode and window-hash parity against a stored reference, GPU health.
3. Health: `/sys/class/drm/cardN/device/ras/*_err_count` (Pro VII has UMC counters, Radeon VII only GFX), `dmesg | grep amdgpu`, temperatures and clocks in `hwmon`.
