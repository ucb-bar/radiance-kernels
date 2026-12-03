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

static constexpr HpcGuard kGuardBefore = {STENCIL3D_GUARD_BEFORE_ADDR,
                                          0xA53D0000u};
static constexpr HpcGuard kGuardAfter = {STENCIL3D_GUARD_AFTER_ADDR,
                                         0x5AC20000u};

int main() {
    volatile uint32_t *got = nightly_gpu_ptr<uint32_t>(STENCIL3D_OUTPUT_ADDR);
    hpc_fill_guards(kGuardBefore, kGuardAfter);
    // Every reference output is finite. A NaN prefill therefore makes an
    // omitted store fail independently of the prior contents of GPU memory.
    for (uint32_t i = 0; i < STENCIL3D_ELEMENTS; ++i)
        got[i] = 0x7fc00000u;
    asm volatile("fence rw, rw" ::: "memory");
    nightly_host_launch(NIGHTLY_CLUSTERS);
    const int completed = nightly_host_wait(NIGHTLY_CLUSTERS);
    const uint32_t kernel_cycles = nightly_host_report(NIGHTLY_CLUSTERS);
    // Compute axis: 27 ordered adds + 1 divide per output element, over the
    // whole STENCIL3D_SIZE^3 volume.  Boundaries are replicated rather than
    // skipped, so every element runs the identical 27-point gather and there is
    // no interior/exterior split: executed == useful by construction.  The
    // divide counts as one operation, not expanded into FLOPs.
    {
        const uint64_t elements = (uint64_t)STENCIL3D_ELEMENTS;
        const uint64_t ops_per_element = 27ull + 1ull;
        const uint64_t useful_ops = elements * ops_per_element;
        nh_puts("stencil3d_output_elements=");
        nh_putu(elements);
        nh_puts("\n");
        nh_puts("stencil3d_ops_per_element=");
        nh_putu(ops_per_element);
        nh_puts("\n");
        nightly_report_compute_scalar("flop-with-divide-as-one-op", useful_ops,
                                      useful_ops, 0, NIGHTLY_CLUSTERS,
                                      kernel_cycles);
    }
    asm volatile("fence rw, rw" ::: "memory");

    volatile uint32_t *expected =
        nightly_gpu_ptr<uint32_t>(STENCIL3D_EXPECTED_ADDR);
    uint32_t exact = 0;
    uint32_t bad = 0;
    uint32_t nonfinite = 0;
    uint32_t poison = 0;
    uint32_t max_ulp = 0;
    for (uint32_t i = 0; i < STENCIL3D_ELEMENTS; ++i) {
        const uint32_t actual = got[i];
        const uint32_t reference = expected[i];
        exact += actual == reference;
        poison += actual == 0x7fc00000u;
        nonfinite += !hpc_finite_word(actual);
        const uint32_t ulp = hpc_ulp_distance(actual, reference);
        if (ulp > max_ulp)
            max_ulp = ulp;
        bad += ulp > STENCIL3D_MAX_ULP;
    }
    const bool guards_ok = hpc_check_guards(kGuardBefore, kGuardAfter);
    const uint64_t output_digest = hpc_fnv_words(got, STENCIL3D_ELEMENTS);
    const uint64_t reference_digest =
        hpc_fnv_words(expected, STENCIL3D_ELEMENTS);
    const bool reference_digest_ok =
        reference_digest == STENCIL3D_EXPECTED_DIGEST;
    nh_puts("STENCIL3D_CHECK n=");
    nh_putu(STENCIL3D_ELEMENTS);
    nh_puts(" exact=");
    nh_putu(exact);
    nh_puts(" bad=");
    nh_putu(bad);
    nh_puts(" max_ulp=");
    nh_putu(max_ulp);
    nh_puts(" nonfinite=");
    nh_putu(nonfinite);
    nh_puts(" poison=");
    nh_putu(poison);
    nh_puts(" guards=");
    nh_putu(guards_ok);
    nh_puts(" output_digest=");
    nh_putx(output_digest, 16);
    nh_puts(" reference_digest_ok=");
    nh_putu(reference_digest_ok);
    nh_puts("\n");
    // The upstream contract permits six ULP, so output_digest is diagnostic;
    // reference_digest_ok anchors the embedded oracle without strengthening the
    // accepted numerical tolerance to bit identity.
    const bool passed = completed && guards_ok && reference_digest_ok &&
                        bad == 0 && nonfinite == 0 && poison == 0;
    nh_puts(passed ? "PASS\n" : "FAIL\n");
    nh_flush();
    exit(passed ? 0 : 1);
}
