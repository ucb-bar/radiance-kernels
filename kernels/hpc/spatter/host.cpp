#include <stdint.h>
#include <radiance.h>
#include "generated/config.h"
#include <nightly/host.h>
#if SPATTER_DIAGNOSTIC_READBACK || defined(RAD_HOST_TIMING)
#include <rad_host.h>
#endif

// The device symbol addresses move when the device code changes size, so
// each ILP variant needs its own header; the build names it.
#ifndef RADIANCE_SYMBOLS_H
#define RADIANCE_SYMBOLS_H "generated/symbols.h"
#endif
#include RADIANCE_SYMBOLS_H
#include "parallel_scatter_winner.hpp"
#include "hpc_host.h"

static constexpr HpcGuard kGuardBefore = {SPATTER_GUARD_BEFORE_ADDR,
                                          0xA5A50000u};
static constexpr HpcGuard kGuardAfter = {SPATTER_GUARD_AFTER_ADDR, 0x5A5A0000u};

static uint64_t output_digest() {
    return hpc_fnv_words(nightly_gpu_ptr<uint32_t>(SPATTER_OUTPUT_ADDR),
                         SPATTER_OUTPUT_LENGTH * 2u);
}

static uint64_t output_sample_digest() {
    volatile uint32_t *words = nightly_gpu_ptr<uint32_t>(SPATTER_OUTPUT_ADDR);
    uint64_t digest = kHpcFnvBasis;
    for (uint32_t i = 0; i < SPATTER_READBACK_SAMPLES; ++i) {
        const uint32_t pos =
            SPATTER_READBACK_SAMPLES == 1
                ? 0
                : static_cast<uint32_t>((static_cast<uint64_t>(i) *
                                         (SPATTER_OUTPUT_LENGTH - 1u)) /
                                        (SPATTER_READBACK_SAMPLES - 1u));
        digest = hpc_fnv_word(digest, words[2u * pos]);
        digest = hpc_fnv_word(digest, words[2u * pos + 1u]);
    }
    return digest;
}

#if SPATTER_DIAGNOSTIC_READBACK
static void diagnose_gather_elements() {
#if SPATTER_KIND == 0 && SPATTER_COUNT == 1 && SPATTER_WRAP == 1
    volatile uint32_t *output = nightly_gpu_ptr<uint32_t>(SPATTER_OUTPUT_ADDR);
    volatile uint32_t *source = nightly_gpu_ptr<uint32_t>(SPATTER_SOURCE_ADDR);
    volatile uint32_t *pattern =
        nightly_gpu_ptr<uint32_t>(SPATTER_PATTERN_ADDR);
    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < SPATTER_PATTERN_LENGTH; ++i) {
        const uint32_t source_index = pattern[i];
        const uint32_t actual_lo = output[2u * i];
        const uint32_t actual_hi = output[2u * i + 1u];
        const uint32_t expected_lo = source[2u * source_index];
        const uint32_t expected_hi = source[2u * source_index + 1u];
        if (actual_lo != expected_lo || actual_hi != expected_hi) {
            if (mismatches < 16u) {
                rad_puts("SPATTER_DIAG mismatch output_index=");
                rad_putu(i);
                rad_puts(" source_index=");
                rad_putu(source_index);
                rad_puts(" actual=");
                rad_putx(actual_hi);
                rad_putx(actual_lo);
                rad_puts(" expected=");
                rad_putx(expected_hi);
                rad_putx(expected_lo);
                rad_putc('\n');
            }
            ++mismatches;
        }
    }
    rad_puts("SPATTER_DIAG mismatch_count=");
    rad_putu(mismatches);
    rad_putc('\n');
#endif
}
#endif

static void clear_output() {
    volatile uint32_t *words = nightly_gpu_ptr<uint32_t>(SPATTER_OUTPUT_ADDR);
    for (uint64_t i = 0; i < static_cast<uint64_t>(SPATTER_OUTPUT_LENGTH) * 2u;
         ++i) {
        words[i] = 0;
    }
}

#if SPATTER_ADMISSIBLE_WINNER_CHECK
static bool parallel_scatter_winners_admissible() {
    volatile uint32_t *output = nightly_gpu_ptr<uint32_t>(SPATTER_OUTPUT_ADDR);
    const volatile uint32_t *pattern =
        nightly_gpu_ptr<uint32_t>(SPATTER_PATTERN_ADDR);
    uint32_t admissible = 0u;
    uint32_t illegal = 0u;
    for (uint32_t destination = 0; destination < SPATTER_OUTPUT_LENGTH;
         ++destination) {
        const uint64_t value =
            static_cast<uint64_t>(output[2u * destination]) |
            (static_cast<uint64_t>(output[2u * destination + 1u]) << 32u);
        if (value == 0u)
            continue;
        const spatter::ParallelScatterWinner winner =
            spatter::classify_parallel_scatter_winner(
                value, destination, pattern, SPATTER_PATTERN_LENGTH,
                SPATTER_COUNT, SPATTER_WRAP, SPATTER_DELTA, SPATTER_SOURCE_TAG,
                SPATTER_SOURCE_INDEX_BASE);
        if (winner.status ==
            spatter::ParallelScatterWinnerStatus::kAdmissible) {
            ++admissible;
        } else {
            ++illegal;
#if SPATTER_DIAGNOSTIC_READBACK
            if (illegal <= 16u) {
                rad_puts("SPATTER_WINNER_DIAG destination=");
                rad_putu(destination);
                rad_puts(" value=");
                rad_putx(static_cast<uint32_t>(value >> 32u));
                rad_putx(static_cast<uint32_t>(value));
                rad_puts(" decoded_source=");
                rad_putx(static_cast<uint32_t>(winner.source_index >> 32u));
                rad_putx(static_cast<uint32_t>(winner.source_index));
                rad_puts(" reason=");
                rad_putu(static_cast<uint32_t>(winner.status));
                rad_putc('\n');
            }
#endif
        }
    }
#if SPATTER_DIAGNOSTIC_READBACK
    const uint32_t missing = admissible < SPATTER_EXPECTED_NONZERO_OUTPUTS
                                 ? SPATTER_EXPECTED_NONZERO_OUTPUTS - admissible
                                 : 0u;
    rad_puts("SPATTER_WINNER_DIAG contract=schedule-dependent-non-atomic");
    rad_puts(" admissible=");
    rad_putu(admissible);
    rad_puts(" expected=");
    rad_putu(SPATTER_EXPECTED_NONZERO_OUTPUTS);
    rad_puts(" missing=");
    rad_putu(missing);
    rad_puts(" illegal=");
    rad_putu(illegal);
    rad_putc('\n');
    rad_flush();
#endif
    // Every nonzero output was produced by a legitimate transfer, and the
    // exact number of written destinations is present.  Together these imply
    // that no written destination remains zero/missing and no extra output was
    // fabricated.  No winner order or 64-bit store atomicity is assumed.
    return illegal == 0u && admissible == SPATTER_EXPECTED_NONZERO_OUTPUTS;
}
#endif

int main() {
    hpc_fill_guards(kGuardBefore, kGuardAfter);
    clear_output();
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
    // Compute axis.  Spatter performs ZERO arithmetic operations: its unit is
    // the 64-bit payload transfer, so "% of the compute roof" is a
    // data-movement rate here, not a compute rate.  spatter_ops.hpp's
    // copy_value is the single payload primitive and is exactly 2 x 32-bit
    // loads + 2 x 32-bit stores per transfer.
    //
    // executed == useful for every kind, and that is derived rather than
    // assumed:
    //  - gather kinds: owner o runs i = o/length, o/length + WRAP, ...; each i
    //  in [0, COUNT)
    //    lands in exactly one residue class, so the body runs length*COUNT
    //    times exactly.
    //  - scatter/gs/multi kinds: mu_contiguous_partition over length*COUNT
    //  tasks is disjoint
    //    and exhaustive.
    //  - the ordered collision policy reorders writes into destination groups,
    //  it does not add
    //    transfers: the CSR offsets sum to length*COUNT.
    // What the ordered build does add is metadata reads, and those are reported
    // separately.
    {
        const uint64_t transfers =
            (uint64_t)SPATTER_PATTERN_LENGTH * (uint64_t)SPATTER_COUNT;
#if SPATTER_DESTINATION_OWNER_GROUPS
        const uint64_t metadata_reads =
            transfers * 2ull + (uint64_t)SPATTER_GROUP_COUNT * 2ull;
        const uint64_t collision_writes =
            transfers - (uint64_t)SPATTER_GROUP_COUNT;
#elif SPATTER_KIND == 2 || SPATTER_KIND == 3 || SPATTER_KIND == 4
        const uint64_t metadata_reads =
            transfers * 2ull; // gs / nested indirection
        const uint64_t collision_writes = 0ull;
#else
        const uint64_t metadata_reads = transfers; // plain gather / scatter
        const uint64_t collision_writes = 0ull;
#endif
        nh_puts("spatter_kind=");
        nh_putu(SPATTER_KIND);
        nh_puts("\n");
        nh_puts("spatter_transfers_64bit=");
        nh_putu(transfers);
        nh_puts("\n");
        nh_puts("payload_mem_ops_32bit=");
        nh_putu(transfers * 4ull);
        nh_puts("\n");
        // Source-level metadata reads, not a hardware event count: the compiler
        // may hoist the loop-invariant group_destinations[] read, and the
        // destination-line boundary scan adds a handful of reads per partition
        // edge that this does not count.
        nh_puts("spatter_source_metadata_reads=");
        nh_putu(metadata_reads);
        nh_puts("\n");
        nh_puts("spatter_destination_collision_writes=");
        nh_putu(collision_writes);
        nh_puts("\n");
#if SPATTER_DESTINATION_OWNER_GROUPS
        nh_puts("spatter_distinct_destinations=");
        nh_putu((uint64_t)SPATTER_GROUP_COUNT);
        nh_puts("\n");
#endif
        nightly_report_compute_scalar("transfer-64bit", transfers, transfers, 0,
                                      NIGHTLY_CLUSTERS, kernel_cycles);
    }
    asm volatile("fence rw, rw" ::: "memory");

    const bool guards_ok = hpc_check_guards(kGuardBefore, kGuardAfter);
    bool passed = completed && guards_ok;
#if SPATTER_ADMISSIBLE_WINNER_CHECK
    passed = passed && parallel_scatter_winners_admissible();
#elif SPATTER_EXPLORATORY
    // Collisions make the final values schedule-dependent, but every source
    // payload is nonzero. Check exact destination coverage, not one probe: a
    // wrong SM partition can otherwise skip half the tasks and still pass.
    volatile uint32_t *output = nightly_gpu_ptr<uint32_t>(SPATTER_OUTPUT_ADDR);
    uint32_t nonzero_outputs = 0;
    for (uint32_t i = 0; i < SPATTER_OUTPUT_LENGTH; ++i)
        nonzero_outputs += (output[2u * i] | output[2u * i + 1u]) != 0u;
    passed = passed && nonzero_outputs == SPATTER_EXPECTED_NONZERO_OUTPUTS;
#elif SPATTER_FORCE_FULL_READBACK
    const uint64_t actual_digest = output_digest();
    passed = passed && actual_digest == SPATTER_EXPECTED_DIGEST;
#if SPATTER_DIAGNOSTIC_READBACK
    if (!passed) {
        rad_puts("SPATTER_DIAG completed=");
        rad_putu(completed);
        rad_puts(" guards=");
        rad_putu(guards_ok);
        rad_puts(" full_digest_actual=");
        rad_putx(static_cast<uint32_t>(actual_digest >> 32));
        rad_putx(static_cast<uint32_t>(actual_digest));
        rad_puts(" expected=");
        rad_putx(static_cast<uint32_t>(SPATTER_EXPECTED_DIGEST >> 32));
        rad_putx(static_cast<uint32_t>(SPATTER_EXPECTED_DIGEST));
        rad_putc('\n');
        const uint64_t pattern_digest =
            hpc_fnv_words(nightly_gpu_ptr<uint32_t>(SPATTER_PATTERN_ADDR),
                          SPATTER_PATTERN_LENGTH);
        const uint64_t source_digest =
            hpc_fnv_words(nightly_gpu_ptr<uint32_t>(SPATTER_SOURCE_ADDR),
                          SPATTER_SOURCE_LENGTH * 2u);
        rad_puts("SPATTER_DIAG pattern_digest_actual=");
        rad_putx(static_cast<uint32_t>(pattern_digest >> 32));
        rad_putx(static_cast<uint32_t>(pattern_digest));
        rad_puts(" expected=");
        rad_putx(static_cast<uint32_t>(SPATTER_EXPECTED_PATTERN_DIGEST >> 32));
        rad_putx(static_cast<uint32_t>(SPATTER_EXPECTED_PATTERN_DIGEST));
        rad_putc('\n');
        rad_puts("SPATTER_DIAG source_digest_actual=");
        rad_putx(static_cast<uint32_t>(source_digest >> 32));
        rad_putx(static_cast<uint32_t>(source_digest));
        rad_puts(" expected=");
        rad_putx(static_cast<uint32_t>(SPATTER_EXPECTED_SOURCE_DIGEST >> 32));
        rad_putx(static_cast<uint32_t>(SPATTER_EXPECTED_SOURCE_DIGEST));
        rad_putc('\n');
        diagnose_gather_elements();
        if (!guards_ok) {
            volatile uint32_t *before =
                nightly_gpu_ptr<uint32_t>(kGuardBefore.address);
            volatile uint32_t *after =
                nightly_gpu_ptr<uint32_t>(kGuardAfter.address);
            for (uint32_t i = 0; i < kHpcGuardWords; ++i) {
                rad_puts("SPATTER_DIAG guard ");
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
#elif SPATTER_READBACK_SAMPLES
    const uint64_t actual_sample_digest = output_sample_digest();
    passed = passed && actual_sample_digest == SPATTER_EXPECTED_SAMPLE_DIGEST;
#if SPATTER_DIAGNOSTIC_READBACK
    if (!passed) {
        rad_puts("SPATTER_DIAG completed=");
        rad_putu(completed);
        rad_puts(" guards=");
        rad_putu(guards_ok);
        rad_puts(" actual=");
        rad_putx(static_cast<uint32_t>(actual_sample_digest >> 32));
        rad_putx(static_cast<uint32_t>(actual_sample_digest));
        rad_puts(" expected=");
        rad_putx(static_cast<uint32_t>(SPATTER_EXPECTED_SAMPLE_DIGEST >> 32));
        rad_putx(static_cast<uint32_t>(SPATTER_EXPECTED_SAMPLE_DIGEST));
        rad_putc('\n');
        volatile uint32_t *words =
            nightly_gpu_ptr<uint32_t>(SPATTER_OUTPUT_ADDR);
        for (uint32_t i = 0; i < SPATTER_READBACK_SAMPLES; ++i) {
            const uint32_t pos =
                SPATTER_READBACK_SAMPLES == 1
                    ? 0
                    : static_cast<uint32_t>((static_cast<uint64_t>(i) *
                                             (SPATTER_OUTPUT_LENGTH - 1u)) /
                                            (SPATTER_READBACK_SAMPLES - 1u));
            rad_putu(i);
            rad_putc(' ');
            rad_putu(pos);
            rad_putc(' ');
            rad_putx(words[2u * pos]);
            rad_putc(' ');
            rad_putx(words[2u * pos + 1u]);
            rad_putc('\n');
        }
        rad_flush();
    }
#endif
#else
    passed = passed && output_digest() == SPATTER_EXPECTED_DIGEST;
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
