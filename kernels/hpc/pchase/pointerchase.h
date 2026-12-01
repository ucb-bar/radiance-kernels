/*
 * pointerchase.h (pchase): printBuf slots shared by the Muon kernel and the
 * Rocket host. Integer-only, no Muon intrinsics: host.cpp includes it too.
 *
 * The device (cluster 0, core 0, warp 0, lane 0) runs:
 *   cold pass   POINTERCHASE_NODES hops starting from node 0 with cold caches
 * (timed) warm pass   POINTERCHASE_ITERS hops (timed)  -> kernel_cycles check
 * pass  POINTERCHASE_NODES hops, untimed, counting returns to node 0 and
 * summing indices Both timed windows read mcycle on that lane immediately
 * before the first load and after an instruction that consumes the last load's
 * result, so the window closes only once it returned.
 */
#ifndef POINTERCHASE_H
#define POINTERCHASE_H

#include <nightly/pb.h>

/* Kernel-owned printBuf slots (nightly/pb.h: 16..63 minus the optional ones
 * this build uses). */
#define PC_PB_BASE 21u
#define PC_PB_COLD_CYCLES (PC_PB_BASE + 0u) /* 21 */
#define PC_PB_WARM_CYCLES (PC_PB_BASE + 1u) /* 22 */
#define PC_PB_STATUS (PC_PB_BASE + 2u)      /* 23 */
#define PC_PB_TERMINAL                                                         \
    (PC_PB_BASE + 3u)                /* 24: device address after cold+warm */
#define PC_PB_HEAD (PC_PB_BASE + 4u) /* 25: device address of node 0 */
#define PC_PB_CHECK_SUM                                                        \
    (PC_PB_BASE + 5u) /* 26: sum of node indices, check pass */
#define PC_PB_CHECK_ZEROS                                                      \
    (PC_PB_BASE + 6u) /* 27: visits to node 0, check pass */

#define PC_STATUS_MAGIC 0x9C0D0000u
#define PC_STATUS_MASK 0xFFFF0000u
#define PC_F_TERMINAL_OK 0x0001u /* back on node 0 after NODES + ITERS hops */
#define PC_F_CYCLE_OK                                                          \
    0x0002u /* check pass: node 0 seen exactly once, at the end */
#define PC_F_SUM_OK 0x0004u /* check pass: index sum == NODES*(NODES-1)/2 */
#define PC_F_RANGE_OK                                                          \
    0x0008u /* check pass: every node pointer inside the array, aligned */

#endif
