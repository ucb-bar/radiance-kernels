#include <stdint.h>
#include <radiance.h>
#include "generated/config.h"
#include <nightly/host.h>
#if defined(RAD_HOST_TIMING) || defined(STREAM_DIAGNOSTIC_READBACK)
#include <rad_host.h>
#endif

// The device symbol addresses move when the device code changes size, so
// each ILP variant needs its own header; the build names it.
#ifndef RADIANCE_SYMBOLS_H
#define RADIANCE_SYMBOLS_H "generated/symbols.h"
#endif
#include RADIANCE_SYMBOLS_H
#include "hpc_host.h"

static constexpr HpcGuard kGuardBefore = {STREAM_GUARD_BEFORE_ADDR,
                                          0xA5A50000u};
static constexpr HpcGuard kGuardAfter = {STREAM_GUARD_AFTER_ADDR, 0x5A5A0000u};

static uint64_t digest_output() {
    volatile uint32_t *output = nightly_gpu_ptr<uint32_t>(STREAM_OUTPUT_ADDR);
#if STREAM_READBACK_SAMPLES
    uint64_t digest = kHpcFnvBasis;
    for (uint32_t j = 0; j < STREAM_READBACK_SAMPLES; ++j) {
        const uint32_t i =
            STREAM_READBACK_SAMPLES == 1
                ? 0
                : static_cast<uint32_t>(
                      (static_cast<uint64_t>(j) * (STREAM_ELEMENTS - 1u)) /
                      (STREAM_READBACK_SAMPLES - 1u));
        digest = hpc_fnv_word(digest, output[i]);
    }
    return digest;
#else
    return hpc_fnv_words(output, STREAM_ELEMENTS);
#endif
}

int main() {
    hpc_fill_guards(kGuardBefore, kGuardAfter);
    asm volatile("fence rw, rw" ::: "memory");
#ifdef RAD_HOST_TIMING
    const uint64_t release_cycle = nightly_rdcycle();
#endif
    nightly_host_launch(NIGHTLY_CLUSTERS);
    const int completed = nightly_host_wait(NIGHTLY_CLUSTERS);
#ifdef RAD_HOST_TIMING
    const uint64_t completion_cycle = nightly_rdcycle();
#endif
    const uint32_t kernel_cycles = nightly_host_report(NIGHTLY_CLUSTERS);
    // Compute axis.  STREAM's headline unit is the element update, and STREAM
    // Copy performs ZERO arithmetic operations, so for copy the "compute" roof
    // is not a physically meaningful ceiling at all -- it is reported here as a
    // data-movement rate and labelled as such.
    //
    // executed == useful, and that is a property of the partitioning rather
    // than an assumption: mu_contiguous_partition clamps to STREAM_ELEMENTS and
    // the grid-stride loop bound is a strict `< range.end`, so the SM ranges
    // are disjoint, contiguous and exhaustive.  The chunk-cyclic and
    // line-cyclic branches clip their tails the same way.
    {
        const uint64_t elements = (uint64_t)STREAM_ELEMENTS;
        // Source-level FP ops, STREAM 5.10 convention: copy 0, scale 1 mul, add
        // 1 add, triad 1 mul + 1 add.  The Muon back end fuses triad into one
        // FMADD_S_INX, so the executed FP *instruction* count for triad is half
        // this; the source-level count is the one STREAM uses and the one
        // reported as useful_ops.
        const uint64_t fp_per_element = STREAM_KIND == 0   ? 0ull
                                        : STREAM_KIND == 3 ? 2ull
                                                           : 1ull;
        const uint64_t fp_ops = elements * fp_per_element;
        const uint64_t payload_mem_ops_32bit =
            elements * (STREAM_KIND >= 2 ? 3ull : 2ull);
        nh_puts("stream_element_updates=");
        nh_putu(elements);
        nh_puts("\n");
        nh_puts("stream_fp_ops=");
        nh_putu(fp_ops);
        nh_puts("\n");
        nh_puts("stream_fp_instructions=");
        nh_putu(STREAM_KIND == 3 ? elements : fp_ops);
        nh_puts("\n");
        nh_puts("payload_mem_ops_32bit=");
        nh_putu(payload_mem_ops_32bit);
        nh_puts("\n");
        nightly_report_compute_scalar("element-update", elements, elements, 0,
                                      NIGHTLY_CLUSTERS, kernel_cycles);
    }
    asm volatile("fence rw, rw" ::: "memory");
    const bool guards_ok = hpc_check_guards(kGuardBefore, kGuardAfter);
    const uint64_t actual_digest = digest_output();
    const bool passed = completed && guards_ok &&
                        actual_digest == STREAM_EXPECTED_READBACK_DIGEST;
#ifdef STREAM_DIAGNOSTIC_READBACK
    if (!passed) {
        rad_puts("STREAM_DIAG completed=");
        rad_putu(completed);
        rad_puts(" guards=");
        rad_putu(guards_ok);
        rad_puts(" digest_actual=");
        rad_putx(static_cast<uint32_t>(actual_digest >> 32));
        rad_putx(static_cast<uint32_t>(actual_digest));
        rad_puts(" expected=");
        rad_putx(static_cast<uint32_t>(STREAM_EXPECTED_READBACK_DIGEST >> 32));
        rad_putx(static_cast<uint32_t>(STREAM_EXPECTED_READBACK_DIGEST));
        rad_putc('\n');
        if (!guards_ok) {
            volatile uint32_t *before =
                nightly_gpu_ptr<uint32_t>(kGuardBefore.address);
            volatile uint32_t *after =
                nightly_gpu_ptr<uint32_t>(kGuardAfter.address);
            for (uint32_t i = 0; i < kHpcGuardWords; ++i) {
                rad_puts("STREAM_DIAG guard ");
                rad_putu(i);
                rad_puts(" before=");
                rad_putx(before[i]);
                rad_puts(" expected_before=");
                rad_putx(kGuardBefore.pattern ^ i);
                rad_puts(" after=");
                rad_putx(after[i]);
                rad_puts(" expected_after=");
                rad_putx(kGuardAfter.pattern ^ i);
                rad_putc('\n');
            }
        }
        rad_flush();
    }
#endif
#ifdef RAD_HOST_TIMING
    rad_puts("HOST_RELEASE_TO_DONE_CYCLES=");
    rad_putu(completion_cycle - release_cycle);
    rad_putc('\n');
    rad_flush();
#endif
    nh_puts(passed ? "PASS\n" : "FAIL\n");
    nh_flush();
    exit(passed ? 0 : 1);
}
