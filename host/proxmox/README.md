# gfx906 passthrough on Proxmox VE

Tested with Proxmox VE 9.2 (kernel 7.0.14), an X99 board (PCIe 3.0) and a Radeon Pro VII passed through to an Ubuntu 26.04 VM (q35 + OVMF).

1. `vendor-reset` (DKMS) loaded at boot (`/etc/modules-load.d/vendor-reset`) and the udev rule `99-vendor-reset.rules`: the Vega 20 reset becomes `device_specific` (`AMD_VEGA20: reset result = 0` in dmesg when the VM starts).
2. `vfio-gfx906.conf` in `/etc/modprobe.d/`, and `vfio`, `vfio_iommu_type1` and `vfio_pci` in `/etc/initramfs-tools/modules`; then `update-initramfs -u -k all`.
3. Kernel command line (`/etc/kernel/cmdline` and `proxmox-boot-tool refresh`): add `initcall_blacklist=sysfb_init` so that the boot framebuffer (simpledrm, BOOTFB) does not reserve the GPU's BAR0.
4. In the VM: `hostpci0: 0000:XX:00,pcie=1` pointing at the GPU function. According to `lspci -tv`, the card carries two PCIe bridges of its own in front of it: do **not** pass the bridges through. Do not use another card's `romfile`: the Radeon VII BIOS (`113-D3600200-105`) does not work for the Pro VII (`113-D1640600-104`).
5. Check in the VM: `rocminfo` (gfx906:sramecc+ on Pro VII and MI50; on a Radeon VII sramecc- or sramecc+ depending on the VBIOS - ours, 113-D3600200-105, reports sramecc+ because amdgpu force-enables GFX RAS for D36002 VBIOSes), `/sys/class/drm/cardN/device/ras/umc_err_count` and `vulkaninfo --summary`.

Known warning when the VM boots: `Failed to read EEPROM table header` (I2C of the RAS EEPROM). The GPU works; its impact on page retirement is documented in `docs/`.
