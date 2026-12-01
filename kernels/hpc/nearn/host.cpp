#include <stdint.h>
#include <radiance.h>
#include <nightly/host.h>

#include "generated/config.h"
// The device symbol addresses move when the device code changes size, so
// each ILP variant needs its own header; the build names it.
#ifndef RADIANCE_SYMBOLS_H
#define RADIANCE_SYMBOLS_H "generated/symbols.h"
#endif
#include RADIANCE_SYMBOLS_H
#include "hpc_host.h"

static constexpr HpcGuard kGuardBefore = {NEARN_GUARD_BEFORE_ADDR, 0xA6EA0000u};
static constexpr HpcGuard kGuardAfter = {NEARN_GUARD_AFTER_ADDR, 0x59150000u};

static bool float_less(uint32_t lhs, uint32_t rhs) {
    const uint32_t lhs_magnitude = lhs & 0x7fffffffu;
    const uint32_t rhs_magnitude = rhs & 0x7fffffffu;
    /* Match IEEE-754 `lhs < rhs` without executing an F instruction on the
     * no-FPU Rocket host.  Comparisons involving NaNs are false, and signed
     * zeroes compare equal. */
    if (lhs_magnitude > 0x7f800000u || rhs_magnitude > 0x7f800000u)
        return false;
    if (lhs_magnitude == 0 && rhs_magnitude == 0)
        return false;
    return hpc_ordered_float(lhs) < hpc_ordered_float(rhs);
}

static uint64_t host_hart_id() {
    uint64_t id;
    asm volatile("csrr %0, mhartid" : "=r"(id)::"memory");
    return id;
}

int main() {
    /* The fused Rocket program is entered by every host hart.  Only hart 0 may
     * own the launch/reset/check protocol; secondary harts otherwise clear the
     * shared END slots and relaunch the GPU while hart 0 validates output. */
    if (host_hart_id() != 0)
        for (;;)
            asm volatile("wfi" ::: "memory");

    hpc_fill_guards(kGuardBefore, kGuardAfter);
    asm volatile("fence rw, rw" ::: "memory");
    nightly_host_launch(NIGHTLY_CLUSTERS);
    const int completed = nightly_host_wait(NIGHTLY_CLUSTERS);
    const uint32_t kernel_cycles = nightly_host_report(NIGHTLY_CLUSTERS);
    // Compute axis: one Euclidean distance per record = 2 subtracts + 2
    // multiplies + 1 add + 1 square root.  The square root is one
    // transcendental operation, not expanded into FLOPs.  Every record is
    // visited unconditionally, so executed == useful; the top-K selection is
    // control flow and is excluded by the same rule that excludes addressing.
    {
        const uint64_t records = (uint64_t)NEARN_RECORDS;
        const uint64_t ops_per_record = 6ull; // 2 sub + 2 mul + 1 add + 1 sqrt
        const uint64_t useful_ops = records * ops_per_record;
        nh_puts("nearn_records=");
        nh_putu(records);
        nh_puts("\n");
        nh_puts("nearn_ops_per_record=");
        nh_putu(ops_per_record);
        nh_puts("\n");
        nightly_report_compute_scalar("flop-with-sqrt-as-one-op", useful_ops,
                                      useful_ops, 0, NIGHTLY_CLUSTERS,
                                      kernel_cycles);
    }
    asm volatile("fence rw, rw" ::: "memory");

    volatile uint32_t *got = nightly_gpu_ptr<uint32_t>(NEARN_OUTPUT_ADDR);
    volatile uint32_t *expected =
        nightly_gpu_ptr<uint32_t>(NEARN_EXPECTED_ADDR);
    uint32_t exact = 0;
    uint32_t bad = 0;
    uint32_t nonfinite = 0;
    uint32_t max_ulp = 0;
    uint32_t selected[NEARN_TOP_K];
    uint32_t selected_distance_bits[NEARN_TOP_K];
    for (uint32_t rank = 0; rank < NEARN_TOP_K; ++rank) {
        selected[rank] = 0xffffffffu;
        selected_distance_bits[rank] = 0x7f800000u;
    }
    for (uint32_t i = 0; i < NEARN_RECORDS; ++i) {
        const uint32_t actual = got[i];
        const uint32_t reference = expected[i];
        exact += actual == reference;
        nonfinite += !hpc_finite_word(actual);
        const uint32_t ulp = hpc_ulp_distance(actual, reference);
        if (ulp > max_ulp)
            max_ulp = ulp;
        bad += ulp > NEARN_MAX_ULP;

        /* Keep a stable (distance, input-index) top-k: i increases
         * monotonically and the comparison is strict, so equal distances keep
         * ascending input order, as the generator's sort does. */
        uint32_t insert = NEARN_TOP_K;
        for (uint32_t rank = 0; rank < NEARN_TOP_K; ++rank) {
            if (float_less(actual, selected_distance_bits[rank])) {
                insert = rank;
                break;
            }
        }
        if (insert < NEARN_TOP_K) {
            for (uint32_t rank = NEARN_TOP_K - 1; rank > insert; --rank) {
                selected_distance_bits[rank] = selected_distance_bits[rank - 1];
                selected[rank] = selected[rank - 1];
            }
            selected_distance_bits[insert] = actual;
            selected[insert] = i;
        }
    }

    const uint32_t expected_top[NEARN_TOP_K] = NEARN_EXPECTED_TOP;
    uint32_t top_bad = 0;
    for (uint32_t rank = 0; rank < NEARN_TOP_K; ++rank)
        top_bad += selected[rank] != expected_top[rank];

    const bool guards_ok = hpc_check_guards(kGuardBefore, kGuardAfter);
    nh_puts("NEARN_CHECK n=");
    nh_putu(NEARN_RECORDS);
    nh_puts(" exact=");
    nh_putu(exact);
    nh_puts(" bad=");
    nh_putu(bad);
    nh_puts(" max_ulp=");
    nh_putu(max_ulp);
    nh_puts(" nonfinite=");
    nh_putu(nonfinite);
    nh_puts(" top_bad=");
    nh_putu(top_bad);
    nh_puts(" guards=");
    nh_putu(guards_ok);
    nh_puts("\n");
    const bool passed =
        completed && guards_ok && bad == 0 && nonfinite == 0 && top_bad == 0;
    nh_puts(passed ? "PASS\n" : "FAIL\n");
    nh_flush();
    exit(passed ? 0 : 1);
}
