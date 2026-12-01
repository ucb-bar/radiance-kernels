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

// gen_data.py only accepts whole cache lines, so hpc_line_owner's rounded-up
// line count is the generator's exact division.
static_assert(HOTSPOT3D_COLUMNS % HOTSPOT3D_COLUMNS_PER_LINE == 0u,
              "columns must fill whole cache lines");

int main() {
    hpc_fill_guard(HOTSPOT3D_GUARD_BEFORE_ADDR, HOTSPOT3D_GUARD_BEFORE_PATTERN);
    hpc_fill_guard(HOTSPOT3D_GUARD_MIDDLE_A_ADDR,
                   HOTSPOT3D_GUARD_MIDDLE_A_PATTERN);
    hpc_fill_guard(HOTSPOT3D_GUARD_MIDDLE_B_ADDR,
                   HOTSPOT3D_GUARD_MIDDLE_B_PATTERN);
    hpc_fill_guard(HOTSPOT3D_GUARD_AFTER_ADDR, HOTSPOT3D_GUARD_AFTER_PATTERN);
    volatile uint32_t *output =
        nightly_gpu_ptr<uint32_t>(HOTSPOT3D_OUTPUT_ADDR);
    volatile uint32_t *owners =
        nightly_gpu_ptr<uint32_t>(HOTSPOT3D_OWNERS_ADDR);
    for (uint32_t i = 0u; i < HOTSPOT3D_ELEMENTS; ++i)
        output[i] = HOTSPOT3D_OUTPUT_POISON;
    for (uint32_t i = 0u; i < HOTSPOT3D_COLUMNS; ++i)
        owners[i] = HOTSPOT3D_OWNER_POISON;
    asm volatile("fence rw, rw" ::: "memory");

    int completed = 1;
    uint64_t total_cycles = 0u;
    uint64_t per_core_cycles[NIGHTLY_CLUSTERS][NIGHTLY_CORES_PER_CLUSTER] = {};
    // Compute axis, per launch.  The four iterations are separate
    // host-sequenced launches that the aggregate kernel_cycles= line fuses into
    // one number; the host owns each boundary, so reporting them separately
    // needs no device change.  Each cell update is 9 coefficient products + 8
    // ordered adds; the contracting-cone optimisation is disabled in this
    // build, so every launch updates every cell exactly once and executed ==
    // useful per launch.
    const uint64_t updates_per_launch = (uint64_t)HOTSPOT3D_ELEMENTS;
    const uint64_t ops_per_update = 9ull + 8ull;
    const uint64_t ops_per_launch = updates_per_launch * ops_per_update;
    uint64_t launch_cycles[HOTSPOT3D_ITERATIONS] = {};
    for (uint32_t iteration = 0u; iteration < HOTSPOT3D_ITERATIONS;
         ++iteration) {
#if !NIGHTLY_ROBUST_SPIN_UNTIL_RESET
        if (iteration != 0u)
            hpc_hold_gpu_in_reset();
#endif
        nightly_host_launch(NIGHTLY_CLUSTERS, iteration);
        completed &= nightly_host_wait(NIGHTLY_CLUSTERS);
        const uint64_t stage = hpc_accumulate_launch_cycles(per_core_cycles);
        launch_cycles[iteration] = stage;
        total_cycles += stage;
#if NIGHTLY_ROBUST_SPIN_UNTIL_RESET
        // Robust kernels deliberately keep `finished` low after publishing END.
        // Reset immediately after every completed launch, including the final
        // launch, before either relaunching or reading the checked output.
        hpc_hold_gpu_in_reset();
#endif
        if (!completed)
            break;
    }
    hpc_report_aggregate_cycles(per_core_cycles, total_cycles);
    {
        nh_puts("hotspot3d_launches=");
        nh_putu(HOTSPOT3D_ITERATIONS);
        nh_puts("\n");
        nh_puts("hotspot3d_updates_per_launch=");
        nh_putu(updates_per_launch);
        nh_puts("\n");
        nh_puts("hotspot3d_ops_per_update=");
        nh_putu(ops_per_update);
        nh_puts("\n");
        for (uint32_t iteration = 0u; iteration < HOTSPOT3D_ITERATIONS;
             ++iteration) {
            nightly_report_launch(iteration, launch_cycles[iteration],
                                  ops_per_launch, ops_per_launch);
            nh_puts("launch_");
            nh_putu(iteration);
            nh_puts("_compute_util_bp=");
            nh_putu(nightly_util_bp(
                ops_per_launch,
                nightly_peak_scalar_ops_per_cycle(NIGHTLY_CLUSTERS),
                launch_cycles[iteration]));
            nh_puts("\n");
        }
        const uint64_t useful_ops =
            ops_per_launch * (uint64_t)HOTSPOT3D_ITERATIONS;
        nightly_report_compute_scalar("flop", useful_ops, useful_ops, 0,
                                      NIGHTLY_CLUSTERS, total_cycles);
    }
    asm volatile("fence rw, rw" ::: "memory");

    volatile uint32_t *expected =
        nightly_gpu_ptr<uint32_t>(HOTSPOT3D_EXPECTED_ADDR);
    uint32_t exact = 0u;
    uint32_t bad = 0u;
    uint32_t nonfinite = 0u;
    uint32_t max_ulp = 0u;
    uint64_t output_digest = kHpcFnvBasis;
    uint64_t expected_digest = kHpcFnvBasis;
    for (uint32_t i = 0u; i < HOTSPOT3D_ELEMENTS; ++i) {
        const uint32_t actual = output[i];
        const uint32_t reference = expected[i];
        output_digest = hpc_fnv_word(output_digest, actual);
        expected_digest = hpc_fnv_word(expected_digest, reference);
        exact += actual == reference;
        if (!hpc_finite_word(actual)) {
            ++nonfinite;
            ++bad;
        } else {
            const uint32_t ulp = hpc_ulp_distance(actual, reference);
            if (ulp > max_ulp)
                max_ulp = ulp;
            bad += ulp > HOTSPOT3D_MAX_ULP;
        }
    }

    uint32_t owner_bad = 0u;
    uint64_t owner_digest = kHpcFnvBasis;
    for (uint32_t column = 0u; column < HOTSPOT3D_COLUMNS; ++column) {
        const uint32_t actual = owners[column];
        owner_digest = hpc_fnv_word(owner_digest, actual);
        owner_bad += actual != hpc_line_owner(column, HOTSPOT3D_COLUMNS,
                                              HOTSPOT3D_COLUMNS_PER_LINE);
    }
    const bool guards_ok = hpc_check_guard(HOTSPOT3D_GUARD_BEFORE_ADDR,
                                           HOTSPOT3D_GUARD_BEFORE_PATTERN) &&
                           hpc_check_guard(HOTSPOT3D_GUARD_MIDDLE_A_ADDR,
                                           HOTSPOT3D_GUARD_MIDDLE_A_PATTERN) &&
                           hpc_check_guard(HOTSPOT3D_GUARD_MIDDLE_B_ADDR,
                                           HOTSPOT3D_GUARD_MIDDLE_B_PATTERN) &&
                           hpc_check_guard(HOTSPOT3D_GUARD_AFTER_ADDR,
                                           HOTSPOT3D_GUARD_AFTER_PATTERN);
    const bool expected_digest_ok =
        expected_digest == HOTSPOT3D_EXPECTED_DIGEST;
    const bool owner_digest_ok = owner_digest == HOTSPOT3D_OWNER_DIGEST;

    nh_puts("HOTSPOT3D_CHECK n=");
    nh_putu(HOTSPOT3D_ELEMENTS);
    nh_puts(" exact=");
    nh_putu(exact);
    nh_puts(" bad=");
    nh_putu(bad);
    nh_puts(" max_ulp=");
    nh_putu(max_ulp);
    nh_puts(" nonfinite=");
    nh_putu(nonfinite);
    nh_puts(" owner_bad=");
    nh_putu(owner_bad);
    nh_puts(" guards=");
    nh_putu(guards_ok);
    nh_puts(" output_digest=");
    nh_putx(output_digest, 16);
    nh_puts(" expected_digest_ok=");
    nh_putu(expected_digest_ok);
    nh_puts(" owner_digest=");
    nh_putx(owner_digest, 16);
    nh_puts(" owner_digest_ok=");
    nh_putu(owner_digest_ok);
    nh_puts(" total_kernel_cycles=");
    nh_putu(total_cycles);
    nh_puts("\n");
    const bool passed = completed && bad == 0u && nonfinite == 0u &&
                        owner_bad == 0u && guards_ok && expected_digest_ok &&
                        owner_digest_ok;
    nh_puts(passed ? "PASS\n" : "FAIL\n");
    nh_flush();
    exit(passed ? 0 : 1);
}
