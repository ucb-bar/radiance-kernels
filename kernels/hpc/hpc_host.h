#pragma once

// Host-side (rv64) helpers shared by the HPC kernels' host.cpp: FNV-1a
// digests, guard lines, binary32 comparison on raw bits, cache-line ownership,
// and the cycle bookkeeping of kernels the host runs as several launches.

#include <stdint.h>

#include <nightly/host.h>

// ---- FNV-1a over 32-bit words ---------------------------------------------
//
// gen_data.py computes the expected digests with the same basis and prime.

static constexpr uint64_t kHpcFnvBasis = 0xCBF29CE484222325ULL;
static constexpr uint64_t kHpcFnvPrime = 0x100000001B3ULL;

static inline uint64_t hpc_fnv_word(uint64_t digest, uint32_t word) {
    return (digest ^ word) * kHpcFnvPrime;
}

static inline uint64_t hpc_fnv_words(const volatile uint32_t *words,
                                     uint32_t count) {
    uint64_t digest = kHpcFnvBasis;
    for (uint32_t i = 0; i < count; ++i) {
        digest ^= words[i];
        digest *= kHpcFnvPrime;
    }
    return digest;
}

// ---- guard lines -----------------------------------------------------------
//
// A guard is one cache line of kHpcGuardWords words next to an output array,
// word i holding pattern ^ i.  It is written before the launch (by the host, or
// by gen_data.py in the data) and checked afterwards, so a store outside the
// array is caught.

static constexpr uint32_t kHpcGuardWords = 16u;

static inline void hpc_fill_guard(uint32_t address, uint32_t pattern) {
    volatile uint32_t *guard = nightly_gpu_ptr<uint32_t>(address);
    for (uint32_t i = 0u; i < kHpcGuardWords; ++i)
        guard[i] = pattern ^ i;
}

static inline bool hpc_check_guard(uint32_t address, uint32_t pattern) {
    volatile uint32_t *guard = nightly_gpu_ptr<uint32_t>(address);
    for (uint32_t i = 0u; i < kHpcGuardWords; ++i)
        if (guard[i] != (pattern ^ i))
            return false;
    return true;
}

// Several guards at once, word by word across all of them: word 0 of every
// guard, then word 1, and so on.  Every argument is an HpcGuard.
struct HpcGuard {
    uint32_t address;
    uint32_t pattern;
};

template <typename... Guards>
static inline void hpc_fill_guards(const Guards &...guards) {
    for (uint32_t i = 0u; i < kHpcGuardWords; ++i)
        ((nightly_gpu_ptr<uint32_t>(guards.address)[i] = guards.pattern ^ i),
         ...);
}

template <typename... Guards>
static inline bool hpc_check_guards(const Guards &...guards) {
    for (uint32_t i = 0u; i < kHpcGuardWords; ++i)
        if (((nightly_gpu_ptr<uint32_t>(guards.address)[i] !=
              (guards.pattern ^ i)) ||
             ...))
            return false;
    return true;
}

// ---- binary32 on raw bits --------------------------------------------------

// False for infinities and NaNs.
static inline bool hpc_finite_word(uint32_t bits) {
    return ((bits >> 23u) & 0xffu) != 0xffu;
}

// Maps binary32 bits to an unsigned integer that orders like the float value
// (-0 and +0 adjacent).
static inline uint32_t hpc_ordered_float(uint32_t bits) {
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Distance in units in the last place, counted across the sign boundary.
static inline uint32_t hpc_ulp_distance(uint32_t lhs, uint32_t rhs) {
    const uint32_t a = hpc_ordered_float(lhs);
    const uint32_t b = hpc_ordered_float(rhs);
    return a > b ? a - b : b - a;
}

// ---- cache-line ownership --------------------------------------------------
//
// gen_data.py's contiguous partition: `total` elements form
// ceil(total / per_line) cache lines, dealt out in order, and the first
// (lines % NIGHTLY_CLUSTERS) clusters take one line more than the rest.
// Returns the cluster that owns element `index`.

static inline uint32_t hpc_line_owner(uint32_t index, uint32_t total,
                                      uint32_t per_line) {
    const uint32_t chunks = (total + per_line - 1u) / per_line;
    const uint32_t base = chunks / NIGHTLY_CLUSTERS;
    const uint32_t extra = chunks % NIGHTLY_CLUSTERS;
    const uint32_t chunk = index / per_line;
    uint32_t cursor = 0u;
    for (uint32_t sm = 0u; sm < NIGHTLY_CLUSTERS; ++sm) {
        cursor += base + (sm < extra ? 1u : 0u);
        if (chunk < cursor)
            return sm;
    }
    return 0xffffffffu;
}

// ---- host-sequenced launches -----------------------------------------------
//
// For kernels that run as several launches with the host waiting in between.
// DRAM survives the soft reset between launches.

// Withdraws LAUNCH and puts the GPU back in reset, then lets the reset settle.
static inline void hpc_hold_gpu_in_reset() {
    for (uint32_t cl = 0u; cl < NIGHTLY_CLUSTERS; ++cl)
        nightly_pb_write(cl, NIGHTLY_PB_LAUNCH, 0u);
    asm volatile("fence rw, rw" ::: "memory");
    *reinterpret_cast<volatile uint32_t *>(NIGHTLY_HOST_GPU_RESET) = 1u;
    asm volatile("fence rw, rw" ::: "memory");
    for (volatile uint32_t settle = 0u; settle < 256u; ++settle)
        asm volatile("nop");
}

// Adds each core's END - START of the launch that just finished to per_core,
// and returns the launch's window: latest END - earliest START over all cores.
static inline uint64_t hpc_accumulate_launch_cycles(
    uint64_t per_core[NIGHTLY_CLUSTERS][NIGHTLY_CORES_PER_CLUSTER]) {
    uint32_t first = 0xffffffffu;
    uint32_t last = 0u;
    for (uint32_t cl = 0u; cl < NIGHTLY_CLUSTERS; ++cl) {
        for (uint32_t core = 0u; core < NIGHTLY_CORES_PER_CLUSTER; ++core) {
            const uint32_t start = nightly_pb_read(cl, NIGHTLY_PB_START + core);
            const uint32_t end = nightly_pb_read(cl, NIGHTLY_PB_END + core);
            per_core[cl][core] += static_cast<uint32_t>(end - start);
            if (start < first)
                first = start;
            if (end > last)
                last = end;
        }
    }
    return static_cast<uint32_t>(last - first);
}

// The summed launches in nightly_host_report()'s format: one row per core with
// start=0 and end=<its summed cycles>, then kernel_cycles=total.
static inline void hpc_report_aggregate_cycles(
    const uint64_t per_core[NIGHTLY_CLUSTERS][NIGHTLY_CORES_PER_CLUSTER],
    uint64_t total) {
    for (uint32_t cl = 0u; cl < NIGHTLY_CLUSTERS; ++cl) {
        for (uint32_t core = 0u; core < NIGHTLY_CORES_PER_CLUSTER; ++core) {
            nh_puts("cluster ");
            nh_putu(cl);
            nh_puts(" core ");
            nh_putu(core);
            nh_puts(": start=0 end=");
            nh_putu(per_core[cl][core]);
            nh_puts(" cycles=");
            nh_putu(per_core[cl][core]);
            nh_puts("\n");
        }
    }
    nh_puts("kernel_cycles=");
    nh_putu(total);
    nh_puts("\n");
    nh_flush();
}
