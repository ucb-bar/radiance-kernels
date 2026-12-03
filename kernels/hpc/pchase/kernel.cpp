// pchase: dependent-load latency vs footprint, under the nightly launch
// protocol.
//
// Exactly ONE thread in the whole GPU chases: cluster 0 (the host launches only
// cluster 0), threadblock warp 0 (core 0), lane 0.  Every other warp goes
// straight to nightly_kernel_end and waits at its barrier, so nothing else
// touches the memory system during the timed windows.
//
// Timing is mcycle on the chasing lane itself (see pointerchase.h for the three
// passes).
#include <mu_intrinsics.h>
#include <mu_schedule.h>
#include <nightly/device.h> // defines __mu_num_warps = NIGHTLY_OCC

#include <stdint.h>

#include "generated/iters.h" // POINTERCHASE_ITERS / _NODES / _FOOTPRINT_BYTES
#include "pointerchase.h"

#ifndef POINTERCHASE_UNROLL
#define POINTERCHASE_UNROLL 16
#endif

static_assert(NIGHTLY_CLUSTERS == 1, "pointerchase launches cluster 0 only");
static_assert(POINTERCHASE_ITERS > 0);
static_assert((POINTERCHASE_ITERS % POINTERCHASE_UNROLL) == 0);
static_assert((POINTERCHASE_NODES % POINTERCHASE_UNROLL) == 0);
static_assert((POINTERCHASE_ITERS % POINTERCHASE_NODES) == 0,
              "the chase must land back on node 0");

// One node per 64-byte line, ALIGNED to a line, so each hop is a distinct line
// (in both the 64 B L0d and the 32 B L1) and the footprint is exactly NODES *
// 64 bytes.
struct alignas(64) PointerChaseNode {
    __global PointerChaseNode *next;
    uint32_t payload;
    uint32_t pad[14];
};
static_assert(sizeof(PointerChaseNode) == 64, "node must be one cache line");
static_assert(alignof(PointerChaseNode) == 64, "node must be line aligned");

typedef volatile __global PointerChaseNode *pc_ptr;

#include "generated/nodes.h"

static inline __attribute__((always_inline)) pc_ptr
pointerchase_next(pc_ptr node) {
    __global PointerChaseNode *next = node->next;
    asm volatile("" : "+r"(next)::"memory");
    return reinterpret_cast<pc_ptr>(next);
}

// `hops` dependent loads.  hops must be a multiple of POINTERCHASE_UNROLL.
static inline __attribute__((always_inline)) pc_ptr
pointerchase_run(pc_ptr node, uint32_t hops) {
#pragma unroll 1
    for (uint32_t i = 0; i < hops; i += POINTERCHASE_UNROLL) {
#pragma unroll
        for (uint32_t u = 0; u < POINTERCHASE_UNROLL; ++u)
            node = pointerchase_next(node);
    }
    return node;
}

// An instruction that reads the last load's destination register: in-order
// issue stalls here until that load has returned, so an mcycle read placed
// after it closes the window correctly.
static inline __attribute__((always_inline)) void
pointerchase_consume(pc_ptr &node) {
    asm volatile("addi %0, %0, 0" : "+r"(node)::"memory");
}

static void entry(void *, uint32_t tid, uint32_t tpb, uint32_t) {
    if (tid == 0u) {
        pc_ptr const head = reinterpret_cast<pc_ptr>(&pointerchase_nodes[0]);
        pc_ptr node = head;

        // Cold lap: NODES hops from cache-cold state (LoadMem wrote DRAM
        // directly).
        const uint32_t t0 = nightly_mcycle();
        node = pointerchase_run(node, POINTERCHASE_NODES);
        pointerchase_consume(node);
        const uint32_t t1 = nightly_mcycle();

        // Warm window: constant ITERS hops.  This is kernel_cycles.
        const uint32_t t2 = nightly_mcycle();
        node = pointerchase_run(node, POINTERCHASE_ITERS);
        pointerchase_consume(node);
        const uint32_t t3 = nightly_mcycle();

        const pc_ptr terminal = node;

        // Untimed check lap: node 0 must be reached exactly once, on the last
        // hop, and the visited indices must sum to NODES*(NODES-1)/2 -- i.e.
        // ONE cycle over every node.
        const uint32_t base = (uint32_t)(uintptr_t)head;
        uint32_t zeros = 0u, sum = 0u, range_ok = 1u, zero_early = 0u;
        for (uint32_t k = 1; k <= POINTERCHASE_NODES; ++k) {
            node = pointerchase_next(node);
            const uint32_t off = (uint32_t)(uintptr_t)node - base;
            if (off >= POINTERCHASE_NODES * 64u || (off & 63u) != 0u)
                range_ok = 0u;
            const uint32_t idx = off >> 6;
            sum += idx;
            if (idx == 0u) {
                zeros++;
                if (k != POINTERCHASE_NODES)
                    zero_early = 1u;
            }
        }
        const uint32_t want_sum =
            (uint32_t)((POINTERCHASE_NODES * (POINTERCHASE_NODES - 1u)) / 2u);

        uint32_t flags = 0u;
        if (terminal == head)
            flags |= PC_F_TERMINAL_OK;
        if (zeros == 1u && !zero_early)
            flags |= PC_F_CYCLE_OK;
        if (sum == want_sum)
            flags |= PC_F_SUM_OK;
        if (range_ok)
            flags |= PC_F_RANGE_OK;

        nightly_pb_put(PC_PB_COLD_CYCLES, t1 - t0);
        nightly_pb_put(PC_PB_WARM_CYCLES, t3 - t2);
        nightly_pb_put(PC_PB_TERMINAL, (uint32_t)(uintptr_t)terminal);
        nightly_pb_put(PC_PB_HEAD, base);
        nightly_pb_put(PC_PB_CHECK_SUM, sum);
        nightly_pb_put(PC_PB_CHECK_ZEROS, zeros);
        nightly_pb_put(PC_PB_STATUS,
                       PC_STATUS_MAGIC | flags); // last: the host's ready flag
    } else {
        asm volatile("nop");
    }
    nightly_kernel_end(tid, tpb);
}

int main() { return nightly_main(entry, nullptr); }
