/*
 * nightly/pb.h: printBuf mailbox shared by the Rocket host and the Muon kernels (nightly RTL).
 *
 * printBuf is a small uncached SRAM in every cluster: cluster-local 0x80000 on the GPU
 * (lw.shared / sw.shared), 0x4008_0000 + 0x10_0000 * cluster on the host.  Neither side caches
 * it, so it is the one channel both sides see immediately.  Slots are 8 bytes; the GPU writes
 * each 32-bit value to both halves so a 64-bit host read sees it whichever half it takes.
 *
 * Slot map (per cluster):
 *   0      LAUNCH    host -> GPU: NIGHTLY_LAUNCH_MAGIC starts the kernel
 *   1      ARG       host -> GPU: optional 32-bit argument (device address of an argument block)
 *   2, 3   START     GPU -> host: mcycle at kernel start, per core
 *   4, 5   END       GPU -> host: mcycle after the kernel's final barrier, per core
 *   6      STATUS    GPU -> host: kernel-defined status word (0 = none)
 *   7      CLUSTER   host -> GPU: NIGHTLY_CLUSTER_TAG | cluster index, written before LAUNCH (see
 *                    nightly_cluster_id: the cluster-ID CSR is 1 bit wide in the RTL)
 *   8..15  PHASE    GPU -> host: kernel-defined phase stamps (mcycle), cluster core 0
 *   16..26 VERIFY   GPU -> host: nightly/verify.h result block (NV_SLOT, NV_GO, NV_LOC_*)
 *   28     FENCE_EPOCH    device only: warp-to-warp fence hand-off of the robust completion path
 *                         (nightly/device.h, NIGHTLY_ROBUST_SERIAL_FENCE)
 *   29, 30 INSTRET_START  GPU -> host: minstret at kernel start, per core (NIGHTLY_INSTRET)
 *   31, 32 INSTRET_END    GPU -> host: minstret beside the END stamp, per core (NIGHTLY_INSTRET)
 *   48     HEARTBEAT kernel progress
 * The slots marked with an option are used only when the kernel is built with that option; a
 * kernel that leaves the option off may use them for its own results.  Everything else in
 * 16..63 is free for kernel-defined use.
 */
#ifndef NIGHTLY_PB_H
#define NIGHTLY_PB_H

#include <stdint.h>

#define NIGHTLY_PB_DEV_BASE      0x80000u
#define NIGHTLY_PB_HOST_BASE(cl) (0x40080000ull + 0x100000ull * (uint64_t)(cl))

#define NIGHTLY_PB_LAUNCH  0u
#define NIGHTLY_PB_ARG     1u
#define NIGHTLY_PB_START   2u   /* + core */
#define NIGHTLY_PB_END     4u   /* + core */
#define NIGHTLY_PB_STATUS  6u
#define NIGHTLY_PB_CLUSTER 7u
#define NIGHTLY_PB_PHASE   8u   /* + phase index, 0..7 */
/* Optional slots, each used only when its build option is on (see the map above).  They sit above
 * nightly/verify.h's block, so a kernel may combine any of them with the GPU-side verify. */
#define NIGHTLY_PB_FENCE_EPOCH   28u
#define NIGHTLY_PB_INSTRET_START 29u  /* + core */
#define NIGHTLY_PB_INSTRET_END   31u  /* + core */
#define NIGHTLY_PB_HEARTBEAT 48u /* kernel progress value, printed by the host while it waits */

#define NIGHTLY_LAUNCH_MAGIC 0x6E1A0C11u
#define NIGHTLY_CLUSTER_TAG  0xC1D00000u   /* | cluster index in the low 16 bits */

/* Build options shared by both halves of a kernel.  The host must be compiled with the same values
 * as the device, because it reads (and clears) the slots the device writes for them. */
#ifndef NIGHTLY_INSTRET
#define NIGHTLY_INSTRET 0       /* per-core minstret stamps beside START/END */
#endif

#endif
