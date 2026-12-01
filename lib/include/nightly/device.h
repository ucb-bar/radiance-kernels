/*
 * nightly/device.h: Muon-side launch, timing and identity helpers for the nightly RTL
 * (see lib/include/nightly/README.md for the RTL versions).
 *
 * Launch protocol, shared with nightly/host.h:
 *   1. every core's boot warp waits in nightly_wait_launch() until the host writes
 *      NIGHTLY_LAUNCH_MAGIC to its cluster's printBuf LAUNCH slot;
 *   2. the kernel runs under mu_schedule(); its entry ends with nightly_kernel_end(), which
 *      synchronises the threadblock, writes the core's L0d back with `fence`, and posts the
 *      core's end mcycle to printBuf;
 *   3. the host waits for every core's END slot, then reads the results from GPU DRAM.
 * Posting END after the fence is what makes the host read safe: the per-core `finished` signal
 * has no memory-drain term, so all_finished alone does not prove the stores left the L0d.
 */
#ifndef NIGHTLY_DEVICE_H
#define NIGHTLY_DEVICE_H

#include <stdint.h>
#include <mu_intrinsics.h>
#include <mu_schedule.h>
#include <nightly/pb.h>

/* ---- robust completion (opt-in) ----------------------------------------------------------
 *
 * The default nightly_kernel_end() fences one warp per core and, on an incoherent L1, flushes it.
 * NIGHTLY_ROBUST_GMEM_END=1 selects a stricter epilogue for long, write-heavy kernels whose END
 * could otherwise become visible before their last dirty lines: every warp's store queue is
 * retired, then the per-core L0d and the shared L1 are evicted by capacity (three passes over a
 * scratch window, rad_tapeout.h geometry), and only then is END published.  The drain runs inside
 * the timed interval.  The HPC kernels (kernels/hpc) build with it; nothing else does.
 *
 *   NIGHTLY_ROBUST_SERIAL_FENCE=1      fence one warp at a time, handing an uncached printBuf
 *                                      epoch (NIGHTLY_PB_FENCE_EPOCH) from warp to warp, instead
 *                                      of letting every warp fence at once.
 *   NIGHTLY_ROBUST_SPIN_UNTIL_RESET=1  after END, spin instead of returning, so the tile never
 *                                      raises `finished` (and its L0d flush) while the host reads
 *                                      results; the host soft-resets the GPU once every END is in
 *                                      (nightly/host.h, built with the same define).  Leave it off
 *                                      on a model without the reset MMIO (cyclotron).
 *   NIGHTLY_ROBUST_POST_SPIN           register-only pause after the last drain, in cycles. */
#ifndef NIGHTLY_ROBUST_GMEM_END
#define NIGHTLY_ROBUST_GMEM_END 0
#endif
#ifndef NIGHTLY_ROBUST_SPIN_UNTIL_RESET
#define NIGHTLY_ROBUST_SPIN_UNTIL_RESET 0
#endif
#ifndef NIGHTLY_ROBUST_SERIAL_FENCE
#define NIGHTLY_ROBUST_SERIAL_FENCE 0
#endif
#if NIGHTLY_ROBUST_SPIN_UNTIL_RESET && !NIGHTLY_ROBUST_GMEM_END
#error "NIGHTLY_ROBUST_SPIN_UNTIL_RESET requires NIGHTLY_ROBUST_GMEM_END"
#endif
#if NIGHTLY_ROBUST_SERIAL_FENCE && !NIGHTLY_ROBUST_GMEM_END
#error "NIGHTLY_ROBUST_SERIAL_FENCE requires NIGHTLY_ROBUST_GMEM_END"
#endif
#if NIGHTLY_ROBUST_GMEM_END
#include <rad_tapeout.h>
#ifndef NIGHTLY_ROBUST_POST_SPIN
#define NIGHTLY_ROBUST_POST_SPIN RAD_EPI_POST_SPIN
#endif
#endif

/* Number of clusters (SMs) the kernel uses on RadianceHBMConfig (2 clusters): 1 = cluster 0 only
 * (the host does not launch cluster 1), 2 = both.  Set by the kernel Makefile per ELF. */
#ifndef NIGHTLY_CLUSTERS
#define NIGHTLY_CLUSTERS 1
#endif

/* Warps per core the kernel runs (set by nightly.mk from OCC, which also caps the compiler's
 * allocatable GPRs to 256/OCC).  The boot code spawns exactly this many warps, so no idle warp
 * holds physical registers. */
#ifndef NIGHTLY_OCC
#define NIGHTLY_OCC 8
#endif
extern "C" uint32_t __mu_num_warps = NIGHTLY_OCC;
/* mu_start.S: take the cluster index for the warp stacks from printBuf (see mu_cluster_id) */
extern "C" uint32_t __mu_cluster_from_pb = 1;

/* Barrier ids: mu_schedule uses 0.  nightly_kernel_end uses 15.  Kernels use 1..14. */
#define NIGHTLY_BAR_END 15u

static inline uint32_t nightly_mcycle(void) {
  uint32_t c;
  asm volatile("csrr %0, mcycle" : "=r"(c) :: "memory");
  return c;
}

/* ---- per-core retired instructions (NIGHTLY_INSTRET, nightly/pb.h) ------------------------
 *
 * With NIGHTLY_INSTRET=1 every core also publishes minstret (CSR 0xB02) beside its START and END
 * mcycle stamps, and nightly_host_report() prints instructions and IPC per core.  minstret counts
 * instructions accepted by the core's execute stage, summed over all warps on the core: a warp
 * instruction counts once however many lanes were active, so the ratio bounds issue efficiency and
 * says nothing about lane occupancy. */
#define NIGHTLY_CSR_MINSTRET 0xB02

static inline uint32_t nightly_minstret(void) {
  uint32_t c;
  asm volatile("csrr %0, %1" : "=r"(c) : "i"(NIGHTLY_CSR_MINSTRET) : "memory");
  return c;
}

static inline void nightly_pb_put(uint32_t slot, uint32_t v) {
  const uint32_t a = NIGHTLY_PB_DEV_BASE + slot * 8u;
  asm volatile("sw.shared %0, 0(%1)" :: "r"(v), "r"(a) : "memory");
  asm volatile("sw.shared %0, 4(%1)" :: "r"(v), "r"(a) : "memory");
}

static inline uint32_t nightly_pb_get(uint32_t slot) {
  const uint32_t a = NIGHTLY_PB_DEV_BASE + slot * 8u;
  uint32_t v;
  asm volatile("lw.shared %0, 0(%1)" : "=r"(v) : "r"(a) : "memory");
  return v;
}

/* Cluster index.  The cluster-ID CSR is only 1 bit wide in the RTL (radiance subsystem/Configs.scala
 * builds every core with numClusters = 2), so clusters 2 and 3 read 0 and 1 and redo clusters 0 and
 * 1's work.  nightly_host_launch writes each cluster's index to its own printBuf slot
 * NIGHTLY_PB_CLUSTER before LAUNCH; without the tag (another host) fall back to the CSR.
 * This strong definition overrides mu_schedule.cpp's weak one, so threadblock_id is right too
 * (every nightly kernel is one device translation unit, so the definition is emitted once). */
extern "C" __attribute__((noinline)) uint32_t mu_cluster_id(void) {
  const uint32_t v = nightly_pb_get(NIGHTLY_PB_CLUSTER);
  if ((v & 0xFFFF0000u) == NIGHTLY_CLUSTER_TAG) return v & 0xFFFFu;
  uint32_t c;
  asm volatile("csrr %0, %1" : "=r"(c) : "i"(MU_CSR_CLUSTER_ID));
  return c;
}

static inline uint32_t nightly_cluster_id(void) { return mu_cluster_id(); }

/* Called by the boot warp (one thread) of every core, before mu_schedule(). */
static inline void nightly_wait_launch(void) {
  while (nightly_pb_get(NIGHTLY_PB_LAUNCH) != NIGHTLY_LAUNCH_MAGIC) {
    asm volatile("nop");
  }
#if NIGHTLY_INSTRET
  /* The host treats the cycle slot as the ready flag for the pair, so publish the instruction
   * stamp first. */
  const uint32_t core = (uint32_t)vx_core_id();
  const uint32_t cyc = nightly_mcycle();
  nightly_pb_put(NIGHTLY_PB_INSTRET_START + core, nightly_minstret());
  nightly_pb_put(NIGHTLY_PB_START + core, cyc);
#else
  nightly_pb_put(NIGHTLY_PB_START + (uint32_t)vx_core_id(), nightly_mcycle());
#endif
}

/* Kernel-defined phase stamp (cluster core 0, one thread). */
static inline void nightly_phase(uint32_t idx) {
  nightly_pb_put(NIGHTLY_PB_PHASE + (idx & 7u), nightly_mcycle());
}

/* Progress value for the host's wait loop (one thread; e.g. (tile << 16) | block).  RTL simulation
 * shows no output until the host finishes, so this is how a hang becomes visible while it runs. */
static inline void nightly_heartbeat(uint32_t v) { nightly_pb_put(NIGHTLY_PB_HEARTBEAT, v); }

#if NIGHTLY_ROBUST_GMEM_END
/* rad_tapeout.h keys its drain scratch by core only (a one-cluster part).  Offset it by cluster as
 * well, so the clusters' epilogues walk disjoint lines. */
static inline void nightly_l0d_drain(void) {
  const uint32_t cluster_base = RAD_DRAIN_SCRATCH +
      nightly_cluster_id() * MU_NUM_CORES * RAD_L0D_BYTES;
  rad_l0d_drain_at(cluster_base, RAD_L0D_LINES);
}

static inline void nightly_l1_drain(void) {
  const uint32_t global_core =
      nightly_cluster_id() * MU_NUM_CORES + (uint32_t)vx_core_id();
  volatile uint32_t *p = (volatile uint32_t *)(
      RAD_DRAIN_SCRATCH + 0x00100000u +
      global_core * (RAD_L1_DRAIN_MULT * RAD_L1_BYTES));
  const uint32_t n = (RAD_L1_DRAIN_MULT * RAD_L1_BYTES) / RAD_L1_LINE_BYTES;
  for (uint32_t i = 0; i < n; ++i)
    p[i * (RAD_L1_LINE_BYTES / 4u)] = i + 1u;
  mu_fence();
}
#endif

#if NIGHTLY_ROBUST_GMEM_END || NIGHTLY_INSTRET
/* END for the calling core, with its optional companions.  Both counters are sampled back to back,
 * and everything the host reads is published before the END cycle slot, which the host polls as
 * the completion flag. */
static inline void nightly_publish_end_stamps(void) {
  const uint32_t core = (uint32_t)vx_core_id();
  const uint32_t cyc = nightly_mcycle();
#if NIGHTLY_INSTRET
  const uint32_t ins = nightly_minstret();
  nightly_pb_put(NIGHTLY_PB_INSTRET_END + core, ins);
#endif
  nightly_pb_put(NIGHTLY_PB_END + core, cyc);
}
#endif

/* End of a kernel entry: every thread of the threadblock must call this exactly once.
 * noinline + convergent: inlined, clang tail-duplicated its barrier into both arms of a preceding
 * `if (lead) ... else nop` (FA v2: `if (lead) mx::fence()`), so warp 0 ran barrier 15 twice and
 * hung.  A convergent call is not duplicated into divergent paths. */
__attribute__((noinline, convergent))
static void nightly_kernel_end(uint32_t tid_in_threadblock, uint32_t threads_per_threadblock) {
  const uint32_t warps = threads_per_threadblock / MU_NUM_THREADS;
  mu_barrier(NIGHTLY_BAR_END, warps);
#if NIGHTLY_ROBUST_GMEM_END
  const uint32_t warp = tid_in_threadblock / MU_NUM_THREADS;
  const uint32_t lane = tid_in_threadblock % MU_NUM_THREADS;
#if NIGHTLY_ROBUST_SERIAL_FENCE
  /* A barrier proves every warp issued its stores; mu_fence() drains only the issuing warp's queue.
   * Fence the warps one at a time: lane 0 of warp `round` fences and advances the epoch, the other
   * warps' lane 0 wait for it, and the remaining lanes stay on the divergent path until their warp
   * reconverges. */
  if (tid_in_threadblock == 0u) {
    nightly_pb_put(NIGHTLY_PB_FENCE_EPOCH, 0u);
  } else {
    asm volatile("nop");
  }
  mu_barrier(NIGHTLY_BAR_END - 1u, warps);
  for (uint32_t round = 0; round < warps; ++round) {
    if (warp == round && lane == 0u) {
      mu_fence();
      nightly_pb_put(NIGHTLY_PB_FENCE_EPOCH, round + 1u);
    } else if (lane == 0u) {
      while (nightly_pb_get(NIGHTLY_PB_FENCE_EPOCH) < round + 1u) {
        asm volatile("nop");
      }
    } else {
      asm volatile("nop");
    }
  }
#endif
  /* warp_id_rr = warp_in_core * ncores + core, so the first MU_NUM_CORES threadblock warps put one
   * executor on each core.  Three capacity passes over L0d and L1, with settle pauses between them.
   * Keep the explicit else: LLVM has cloned a following barrier into both arms without it. */
  if (warp < MU_NUM_CORES && lane == 0u) {
    rad_pause(RAD_EPI_QUEUE_SPIN);
    mu_fence();
    nightly_l0d_drain();
    nightly_l1_drain();
    rad_pause(RAD_EPI_SETTLE);
    nightly_l0d_drain();
    nightly_l1_drain();
    rad_pause(RAD_EPI_SETTLE);
    nightly_l0d_drain();
    nightly_l1_drain();
    rad_pause(NIGHTLY_ROBUST_POST_SPIN);
  } else {
    asm volatile("nop");
  }
  mu_barrier(NIGHTLY_BAR_END - 1u, warps);
#if MU_L1_BANKS > 0
  /* incoherent cluster L1: after the capacity drains, also use the explicit writeback */
  if (tid_in_threadblock == 0u) {
    mu_l1_flush();
  } else {
    asm volatile("nop");
  }
  mu_barrier(NIGHTLY_BAR_END - 1u, warps);
#endif
  if (warp < MU_NUM_CORES && lane == 0u) {
    nightly_publish_end_stamps();
  } else {
    asm volatile("nop");
  }
#if NIGHTLY_ROBUST_SPIN_UNTIL_RESET
  /* Never return: returning lets the tile raise `finished`, whose L0d flush must not race the
   * host's readback.  The host soft-resets the GPU after it has seen every END. */
  for (;;) asm volatile("" ::: "memory");
#endif
#else
  /* threadblock warp w runs on core (w % MU_NUM_CORES): warps 0..MU_NUM_CORES-1 cover each core once */
  if (tid_in_threadblock < MU_NUM_CORES * MU_NUM_THREADS) mu_fence();
  else asm volatile("nop");
#if MU_L1_BANKS > 0
  /* incoherent cluster L1: once every core's L0d is written back into it, write it back too, so the
   * END stamp means the results are in the GPU L2 (mu_l1_flush) */
  mu_barrier(NIGHTLY_BAR_END, warps);
  if (tid_in_threadblock == 0) mu_l1_flush();
  else asm volatile("nop");
  mu_barrier(NIGHTLY_BAR_END, warps);
#endif
  if (tid_in_threadblock < MU_NUM_CORES * MU_NUM_THREADS && (tid_in_threadblock % MU_NUM_THREADS) == 0)
#if NIGHTLY_INSTRET
    nightly_publish_end_stamps();
#else
    nightly_pb_put(NIGHTLY_PB_END + (uint32_t)vx_core_id(), nightly_mcycle());
#endif
  else asm volatile("nop");
#endif
}

/* Standard GPU main(): wait for the host, run `entry` at NIGHTLY_OCC warps per core. */
static inline int nightly_main(mu_schedule_callback entry, void *arg) {
  nightly_wait_launch();
  mu_schedule(entry, arg, NIGHTLY_OCC);
  return 0;
}

#endif
