// kpack_ls: list the architectures / binaries of a TheRock .kpack archive and
// decode the AMDGPU ELF header (target ID) of every code object inside.
// Build: amdclang -O2 kpack_ls.c -I/opt/rocm/include -L/opt/rocm/lib -lrocm_kpack -o kpack_ls
// Usage: kpack_ls [-x outdir] archive.kpack ...
#include <stdbool.h>  // kpack.h uses bool without including it (C mode)
#include <rocm_kpack/kpack.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/stat.h>

static const char *mach(unsigned m) {
  switch (m) {
    case 0x2f: return "gfx906"; case 0x51: return "gfx9-generic";
    case 0x30: return "gfx908"; case 0x3f: return "gfx90a"; case 0x2c: return "gfx900";
    default: return "other";
  }
}

static void feat(char *out, size_t n, unsigned abiver, unsigned fl) {
  const char *x = "?", *s = "?";
  if (abiver == 1) { x = (fl & 0x100) ? "+" : "-"; s = (fl & 0x200) ? "+" : "-"; }
  else if (abiver >= 2) {
    switch (fl & 0x300) { case 0: x = "unsupported"; break; case 0x100: x = "any"; break; case 0x200: x = "-"; break; default: x = "+"; }
    switch (fl & 0xc00) { case 0: s = "unsupported"; break; case 0x400: s = "any"; break; case 0x800: s = "-"; break; default: s = "+"; }
  }
  snprintf(out, n, "sramecc=%s xnack=%s", s, x);
}

int main(int argc, char **argv) {
  const char *xdir = NULL;
  int i = 1;
  if (argc > 2 && !strcmp(argv[1], "-x")) { xdir = argv[2]; i = 3; mkdir(xdir, 0755); }
  for (; i < argc; i++) {
    kpack_archive_t a;
    kpack_error_t e = kpack_open(argv[i], &a);
    if (e) { printf("%s\tOPEN_ERROR %d\n", argv[i], e); continue; }
    size_t na = 0, nb = 0;
    kpack_get_architecture_count(a, &na);
    kpack_get_binary_count(a, &nb);
    printf("# archive %s archs=%zu binaries=%zu\n", argv[i], na, nb);
    for (size_t ia = 0; ia < na; ia++) {
      const char *arch; kpack_get_architecture(a, ia, &arch);
      printf("#   arch[%zu] = %s\n", ia, arch);
      for (size_t ib = 0; ib < nb; ib++) {
        const char *bin; kpack_get_binary(a, ib, &bin);
        void *d = NULL; size_t sz = 0;
        e = kpack_get_kernel(a, bin, arch, &d, &sz);
        if (e) { printf("%s\t%s\t%s\tMISSING(%d)\n", argv[i], arch, bin, e); continue; }
        const unsigned char *p = d;
        if (sz >= 64 && !memcmp(p, "\177ELF", 4)) {
          uint16_t em; uint32_t fl; memcpy(&em, p + 18, 2); memcpy(&fl, p + 48, 4);
          char f[96]; feat(f, sizeof f, p[8], fl);
          printf("%s\t%s\t%s\t%zu\tELF em=%u cov_abi=%u mach=%s %s\n", argv[i], arch, bin, sz, em, p[8], mach(fl & 0xff), f);
        } else {
          printf("%s\t%s\t%s\t%zu\tNOT_ELF magic=%.4s\n", argv[i], arch, bin, sz, (const char *)p);
        }
        if (xdir) {
          char path[4096]; snprintf(path, sizeof path, "%s/%s__%s.co", xdir, bin, arch);
          for (char *c = path + strlen(xdir) + 1; *c; c++) if (*c == '/' || *c == ':') *c = '_';
          FILE *o = fopen(path, "wb"); if (o) { fwrite(d, 1, sz, o); fclose(o); }
        }
        kpack_free_kernel(d);
      }
    }
    kpack_close(a);
  }
  return 0;
}
