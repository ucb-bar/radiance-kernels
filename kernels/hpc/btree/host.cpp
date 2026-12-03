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
#include "wire_format.hpp"
#include "hpc_host.h"

int main() {
    hpc_fill_guard(BTREE_GUARD_BEFORE_ADDR, 0xB7EE0000u);
    hpc_fill_guard(BTREE_GUARD_MIDDLE_ADDR, 0xB7DD0000u);
    hpc_fill_guard(BTREE_GUARD_AFTER_ADDR, 0xB7AA0000u);

    volatile uint32_t *point_words =
        nightly_gpu_ptr<uint32_t>(BTREE_POINT_OUTPUTS_ADDR);
    volatile uint32_t *range_words =
        nightly_gpu_ptr<uint32_t>(BTREE_RANGE_OUTPUTS_ADDR);
    for (uint32_t i = 0u; i < BTREE_POINT_QUERY_COUNT * 4u; ++i)
        point_words[i] = 0xeeeeeeeeu;
    for (uint32_t i = 0u; i < BTREE_RANGE_QUERY_COUNT * 4u; ++i)
        range_words[i] = 0xeeeeeeeeu;
    asm volatile("fence rw, rw" ::: "memory");

    nightly_host_launch(NIGHTLY_CLUSTERS);
    const int completed = nightly_host_wait(NIGHTLY_CLUSTERS);
    const uint32_t kernel_cycles = nightly_host_report(NIGHTLY_CLUSTERS);
    // Compute axis, from this build's own fixture shape (generated/config.h).
    // The scan is branchless: every lookup compares all BTREE_ORDER slots at
    // every level whatever the key is, so there is no data-dependent work and
    // executed == useful by construction, not by assumption.  Per lookup: 4
    // comparisons per slot at each of BTREE_HEIGHT internal levels plus 3 per
    // leaf slot.  A point query adds 2 validity comparisons; a range adds 2
    // validity comparisons and one subtract + one add for its length.
    // Address/control/bitwise excluded, matching
    // analysis/hpc-op-byte-model-compute-v1's counting rule.
    {
        const uint64_t points = (uint64_t)BTREE_POINT_QUERY_COUNT;
        const uint64_t ranges = (uint64_t)BTREE_RANGE_QUERY_COUNT;
        const uint64_t lookups = points + 2ull * ranges;
        const uint64_t cmp_per_lookup =
            (uint64_t)BTREE_HEIGHT * BTREE_ORDER * 4ull +
            (uint64_t)BTREE_ORDER * 3ull;
        const uint64_t useful_ops = lookups * cmp_per_lookup + points * 2ull +
                                    ranges * 2ull + ranges * 2ull;
        nh_puts("btree_lookups=");
        nh_putu(lookups);
        nh_puts("\n");
        nh_puts("btree_comparisons_per_lookup=");
        nh_putu(cmp_per_lookup);
        nh_puts("\n");
        nightly_report_compute_scalar("integer-compare-add", useful_ops,
                                      useful_ops, 0, NIGHTLY_CLUSTERS,
                                      kernel_cycles);
    }
    asm volatile("fence rw, rw" ::: "memory");

    volatile int32_t *point_expected =
        nightly_gpu_ptr<int32_t>(BTREE_POINT_EXPECTED_ADDR);
    volatile int32_t *range_expected =
        nightly_gpu_ptr<int32_t>(BTREE_RANGE_EXPECTED_ADDR);
    volatile BTreePointOutput *points =
        reinterpret_cast<volatile BTreePointOutput *>(point_words);
    volatile BTreeRangeOutput *ranges =
        reinterpret_cast<volatile BTreeRangeOutput *>(range_words);

    uint32_t point_bad = 0u;
    uint32_t range_bad = 0u;
    uint64_t point_digest = kHpcFnvBasis;
    uint64_t range_digest = kHpcFnvBasis;
    for (uint32_t i = 0u; i < BTREE_POINT_QUERY_COUNT; ++i) {
        const uint32_t expected_sm = hpc_line_owner(
            i, BTREE_POINT_QUERY_COUNT, BTREE_OUTPUT_RECORDS_PER_LINE);
        point_bad += points[i].value != point_expected[i];
        point_bad += points[i].query_index != i;
        point_bad += points[i].owner_sm != expected_sm;
        point_bad += points[i].tag != (BTREE_POINT_TAG ^ i);
        point_digest = hpc_fnv_word(point_digest, (uint32_t)points[i].value);
        point_digest = hpc_fnv_word(point_digest, points[i].query_index);
        point_digest = hpc_fnv_word(point_digest, points[i].owner_sm);
        point_digest = hpc_fnv_word(point_digest, points[i].tag);
    }
    for (uint32_t i = 0u; i < BTREE_RANGE_QUERY_COUNT; ++i) {
        const uint32_t expected_sm = hpc_line_owner(
            i, BTREE_RANGE_QUERY_COUNT, BTREE_OUTPUT_RECORDS_PER_LINE);
        range_bad += ranges[i].start != range_expected[2u * i];
        range_bad += ranges[i].length != range_expected[2u * i + 1u];
        range_bad += ranges[i].owner_sm != expected_sm;
        range_bad += ranges[i].tag != (BTREE_RANGE_TAG ^ i);
        range_digest = hpc_fnv_word(range_digest, (uint32_t)ranges[i].start);
        range_digest = hpc_fnv_word(range_digest, (uint32_t)ranges[i].length);
        range_digest = hpc_fnv_word(range_digest, ranges[i].owner_sm);
        range_digest = hpc_fnv_word(range_digest, ranges[i].tag);
    }

    const bool guards_ok =
        hpc_check_guard(BTREE_GUARD_BEFORE_ADDR, 0xB7EE0000u) &&
        hpc_check_guard(BTREE_GUARD_MIDDLE_ADDR, 0xB7DD0000u) &&
        hpc_check_guard(BTREE_GUARD_AFTER_ADDR, 0xB7AA0000u);
    const bool point_digest_ok = point_digest == BTREE_POINT_OUTPUT_DIGEST;
    const bool range_digest_ok = range_digest == BTREE_RANGE_OUTPUT_DIGEST;
    nh_puts("BTREE_CHECK point_n=");
    nh_putu(BTREE_POINT_QUERY_COUNT);
    nh_puts(" point_bad=");
    nh_putu(point_bad);
    nh_puts(" point_digest=");
    nh_putx(point_digest, 16);
    nh_puts(" point_digest_ok=");
    nh_putu(point_digest_ok);
    nh_puts(" range_n=");
    nh_putu(BTREE_RANGE_QUERY_COUNT);
    nh_puts(" range_bad=");
    nh_putu(range_bad);
    nh_puts(" range_digest=");
    nh_putx(range_digest, 16);
    nh_puts(" range_digest_ok=");
    nh_putu(range_digest_ok);
    nh_puts(" guards=");
    nh_putu(guards_ok);
    nh_puts("\n");
    const bool passed = completed && point_bad == 0u && range_bad == 0u &&
                        point_digest_ok && range_digest_ok && guards_ok;
    nh_puts(passed ? "PASS\n" : "FAIL\n");
    nh_flush();
    exit(passed ? 0 : 1);
}
