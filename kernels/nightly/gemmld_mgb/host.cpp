// gemmld host: launch, wait, print per-phase cycles and bytes per GPU cycle (see gemmld.h).
#include <nightly/host.h>
#include "gemmld.h"
static void rate(const char *name, uint64_t bytes, uint32_t cycles) {
  nh_puts(name); nh_puts(" bytes="); nh_putu(bytes); nh_puts(" cycles="); nh_putu(cycles);
  nh_puts(" B/cyc="); nh_putfix(cycles ? bytes * 100 / cycles : 0, 2); nh_puts("\n");
}
int main() {
  nh_puts("gemmld: KS="); nh_putu(GEMMLD_KS); nh_puts(" per cluster, clusters="); nh_putu(NIGHTLY_CLUSTERS);
  nh_puts("\n"); nh_flush();
  nightly_host_launch(NIGHTLY_CLUSTERS);
  const int ok = nightly_host_wait(NIGHTLY_CLUSTERS);
  nightly_host_report(NIGHTLY_CLUSTERS);
  uint32_t a = 0, b = 0, c = 0;
  for (uint32_t cl = 0; cl < NIGHTLY_CLUSTERS; cl++) {
    const uint32_t a0 = nightly_pb_read(cl, NIGHTLY_PB_PHASE + GEMMLD_A0), a1 = nightly_pb_read(cl, NIGHTLY_PB_PHASE + GEMMLD_A1);
    const uint32_t b1 = nightly_pb_read(cl, NIGHTLY_PB_PHASE + GEMMLD_B1), c1 = nightly_pb_read(cl, NIGHTLY_PB_PHASE + GEMMLD_C1);
    nh_puts("cluster "); nh_putu(cl); nh_puts(": start="); nh_putu(a0); nh_puts(" A_end="); nh_putu(a1);
    nh_puts(" B_end="); nh_putu(b1); nh_puts(" C_end="); nh_putu(c1); nh_puts("\n");
    rate("  A raw mvin      ", GEMMLD_RAW_BYTES, a1 - a0);
    rate("  B gemm (cold)   ", GEMMLD_RAW_BYTES + GEMMLD_SC_BYTES, b1 - a1);
    rate("  C gemm (warm)   ", GEMMLD_RAW_BYTES + GEMMLD_SC_BYTES, c1 - b1);
    if (a1 - a0 > a) a = a1 - a0;
    if (b1 - a1 > b) b = b1 - a1;
    if (c1 - b1 > c) c = c1 - b1;
  }
  nh_puts("all clusters (slowest cluster's time):\n");
  rate("  A raw mvin      ", (uint64_t)NIGHTLY_CLUSTERS * GEMMLD_RAW_BYTES, a);
  rate("  B gemm (cold)   ", (uint64_t)NIGHTLY_CLUSTERS * (GEMMLD_RAW_BYTES + GEMMLD_SC_BYTES), b);
  rate("  C gemm (warm)   ", (uint64_t)NIGHTLY_CLUSTERS * (GEMMLD_RAW_BYTES + GEMMLD_SC_BYTES), c);
  nh_puts(ok ? "PASS\n" : "FAIL (timeout)\n"); nh_flush();
  exit(ok ? 0 : 1);
}
