// pchase host (Rocket rv64, no FPU: integer arithmetic only).
//
// Launches cluster 0 under the nightly protocol (the FireSim configs hold the
// GPU in reset until the host releases it, so a host that just returns never
// runs the GPU at all), waits for END, then prints exactly ONE kernel_cycles=
// line: the warm-window mcycle delta measured on the chasing lane.  The usual
// per-core START/END rows are printed too, without nightly_host_report() (that
// would print a second, whole-kernel kernel_cycles= including the drain
// epilogue).
#include <stdint.h>
#include <nightly/host.h>
#include "generated/iters.h"
#include "pointerchase.h"

int main() {
    for (uint32_t s = PC_PB_COLD_CYCLES; s <= PC_PB_CHECK_ZEROS; s++)
        nightly_pb_write(0, s, 0);

    nh_puts("pointerchase: nodes=");
    nh_putu(POINTERCHASE_NODES);
    nh_puts(" footprint_bytes=");
    nh_putu(POINTERCHASE_FOOTPRINT_BYTES);
    nh_puts(" iters=");
    nh_putu(POINTERCHASE_ITERS);
    nh_puts(" seed=");
    nh_putu(POINTERCHASE_SEED);
    nh_puts(" clusters=");
    nh_putu(NIGHTLY_CLUSTERS);
    nh_puts(" occ=");
    nh_putu(NIGHTLY_OCC);
    nh_puts("\n");
    nh_flush();

    const uint64_t h0 = nightly_rdcycle();
    nightly_host_launch(NIGHTLY_CLUSTERS);
    const int ok = nightly_host_wait(NIGHTLY_CLUSTERS);
    const uint64_t h1 = nightly_rdcycle();
    nh_puts("wait ok=");
    nh_putu(ok);
    nh_puts(" host_cycles=");
    nh_putu(h1 - h0);
    nh_puts("\n");

    uint32_t t0 = 0xFFFFFFFFu, t1 = 0u;
    for (uint32_t c = 0; c < NIGHTLY_CORES_PER_CLUSTER; c++) {
        const uint32_t s = nightly_pb_read(0, NIGHTLY_PB_START + c);
        const uint32_t e = nightly_pb_read(0, NIGHTLY_PB_END + c);
        if (s < t0)
            t0 = s;
        if (e > t1)
            t1 = e;
        nh_puts("cluster 0 core ");
        nh_putu(c);
        nh_puts(": start=");
        nh_putu(s);
        nh_puts(" end=");
        nh_putu(e);
        nh_puts(" cycles=");
        nh_putu(e - s);
        nh_puts("\n");
    }

    const uint32_t status = nightly_pb_read(0, PC_PB_STATUS);
    const uint32_t cold = nightly_pb_read(0, PC_PB_COLD_CYCLES);
    const uint32_t warm = nightly_pb_read(0, PC_PB_WARM_CYCLES);
    const uint32_t term = nightly_pb_read(0, PC_PB_TERMINAL);
    const uint32_t head = nightly_pb_read(0, PC_PB_HEAD);
    const uint32_t csum = nightly_pb_read(0, PC_PB_CHECK_SUM);
    const uint32_t zeros = nightly_pb_read(0, PC_PB_CHECK_ZEROS);
    const uint32_t flags = status & 0xFFFFu;
    const uint32_t all =
        PC_F_TERMINAL_OK | PC_F_CYCLE_OK | PC_F_SUM_OK | PC_F_RANGE_OK;
    const int magic_ok = (status & PC_STATUS_MASK) == PC_STATUS_MAGIC;
    const int pass =
        ok && magic_ok && (flags & all) == all && warm != 0u && cold != 0u;

    nh_puts("kernel_cycles=");
    nh_putu(warm);
    nh_puts("\n");
    nh_puts("pchase_nodes=");
    nh_putu(POINTERCHASE_NODES);
    nh_puts(" pchase_footprint_bytes=");
    nh_putu(POINTERCHASE_FOOTPRINT_BYTES);
    nh_puts(" pchase_iters=");
    nh_putu(POINTERCHASE_ITERS);
    nh_puts(" pchase_warm_cycles=");
    nh_putu(warm);
    nh_puts(" pchase_warm_cyc_per_hop_x100=");
    nh_putu((uint64_t)warm * 100ull / POINTERCHASE_ITERS);
    nh_puts(" pchase_cold_hops=");
    nh_putu(POINTERCHASE_NODES);
    nh_puts(" pchase_cold_cycles=");
    nh_putu(cold);
    nh_puts(" pchase_cold_cyc_per_hop_x100=");
    nh_putu((uint64_t)cold * 100ull / POINTERCHASE_NODES);
    nh_puts(" whole_kernel_window_cycles=");
    nh_putu(t1 - t0);
    nh_puts("\n");
    nh_puts("pchase_check status=");
    nh_putx(status, 8);
    nh_puts(" terminal=");
    nh_putx(term, 8);
    nh_puts(" head=");
    nh_putx(head, 8);
    nh_puts(" check_sum=");
    nh_putu(csum);
    nh_puts(" check_sum_expected=");
    nh_putu((uint64_t)POINTERCHASE_NODES * (POINTERCHASE_NODES - 1u) / 2u);
    nh_puts(" check_zero_visits=");
    nh_putu(zeros);
    nh_puts(" pchase_pass=");
    nh_putu(pass ? 1u : 0u);
    nh_puts("\n");
    nh_flush();
    return pass ? 0 : 1;
}
