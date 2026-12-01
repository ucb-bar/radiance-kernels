// Rodinia pathfinder on Muon: a dynamic-programming sweep down the wall.
//
// PATHFINDER_ILP is the unroll factor; kernel.cpp builds the ILP=1 baseline and
// kernel_ilp{2,4,8}.cpp the unrolled variants, the same arrangement as
// kernels/vecadd.  Unrolling is not about wider loads -- Muon has no vector
// instructions at all, and a warp's 16 lanes already cover 16 consecutive
// elements. It gives the cluster several independent chains to keep in flight,
// which is what these kernels actually run short of.
//
// PATHFINDER_SMEM=1 (the kernel_smem variant) keeps the two ping-pong DP rows in the
// cluster's shared memory (SMEM) instead of in global pathfinder_scratch, with
// the same algorithm, partition, data and result check.  The per-row
// synchronisation then only has to order SMEM traffic, so it is `fence.s`
// (wait for this warp's shared queues to drain) plus the cluster barrier,
// instead of `fence` (wait for every global AND shared queue of the core, then
// sweep the whole L0d) plus the barrier.  See pathfinder_row_sync.
#ifndef PATHFINDER_KERNEL_IMPL_HPP
#define PATHFINDER_KERNEL_IMPL_HPP

#include <stdint.h>

#include "generated/config.h"
#include "mu_partition.h"
#include <nightly/device.h>

// hpc.mk picks NIGHTLY_CLUSTERS from the preset; HPC_SM_COUNT is the cluster
// count the generated data was partitioned for.  A mismatch means the ELF
// would read someone else's share, so fail the build rather than the run.
static_assert(NIGHTLY_CLUSTERS == HPC_SM_COUNT,
              "preset cluster count must match the generated data");

#ifndef PATHFINDER_ILP
#define PATHFINDER_ILP 1
#endif
#ifndef PATHFINDER_SMEM
#define PATHFINDER_SMEM 0
#endif
static_assert(PATHFINDER_COLS % PATHFINDER_INTS_PER_LINE == 0u,
              "rows and per-SM scratch must remain cache-line aligned");

// mu_schedule owns 0; robust completion owns 14; END owns 15.
// Pathfinder exclusively reuses 12 after every uniformly reached phase.
static constexpr uint32_t kPathfinderPhaseBarrier = 12u;
static_assert(kPathfinderPhaseBarrier == PATHFINDER_PHASE_BARRIER_ID,
              "generated barrier metadata and kernel disagree");
static_assert(kPathfinderPhaseBarrier > 0u &&
                  kPathfinderPhaseBarrier < NIGHTLY_BAR_END - 1u,
              "Pathfinder phase barrier collides with runtime barriers");

extern "C" {
extern __global const int32_t pathfinder_wall[];
// The SMEM variant shares the generated data, scratch included, but never
// touches pathfinder_scratch.
extern __global int32_t pathfinder_scratch[];
extern __global int32_t pathfinder_output[];
extern __global uint32_t pathfinder_owners[];
}

static inline int32_t minimum3(int32_t left, int32_t up, int32_t right) {
    int32_t value = left < up ? left : up;
    return right < value ? right : value;
}

#if PATHFINDER_SMEM
// ---- SMEM row buffers -------------------------------------------------------
// SMEM is per cluster (= per SM = per threadblock), shared by the cluster's two
// cores.  Each SM advances only its own dependency cone, so the rows never need
// to be seen by the other SM and a cluster-private buffer is exactly the right
// scope.  Both rows are indexed by the absolute column, as the global scratch
// rows were, so the arithmetic below is unchanged.
//
// Footprint.  The widest row an SM writes is its row-1 cone,
//   [owned.begin - (ROWS-2), owned.end + (ROWS-2)) clamped to [0, COLS),
// and the seed row is [owned.begin - (ROWS-1), owned.end + (ROWS-1)) clamped,
// so the halo never leaves [0, COLS): the missing left/right neighbours at the
// wall edges are handled by the column==0 / column+1==COLS tests, not by
// padding.  Two full-width rows therefore cover every halo column.  bench
// (1024 x 4096) needs 2 * 4096 * 4 B = 32 KiB of the 128 KiB.
//
// Nothing else in this image uses SMEM: printBuf and the L1 flush registers are
// cluster-local MMIO at 0x80000 / 0x82000 (outside the 128 KiB array), the warp
// stacks are in global memory, and the runtime (mu_schedule,
// nightly_kernel_end) keeps no SMEM state.  The cluster matrix unit, which also
// maps the SMEM, is not used by this kernel.
static constexpr uint32_t kPathfinderSmemRowBytes =
    PATHFINDER_COLS * (uint32_t)sizeof(int32_t);
static constexpr uint32_t kPathfinderSmemRow0 = 0u;
static constexpr uint32_t kPathfinderSmemRow1 =
    kPathfinderSmemRow0 + kPathfinderSmemRowBytes;
static constexpr uint32_t kPathfinderSmemBytes =
    kPathfinderSmemRow1 + kPathfinderSmemRowBytes;
static_assert(kPathfinderSmemBytes <= (uint32_t)MU_SMEM_SIZE_BYTES,
              "kernel_smem: two DP rows (PATHFINDER_COLS int32 each, "
              "halo included) do not fit in the cluster's 128 KiB SMEM");
// Rows start on 64-byte boundaries, like the global scratch rows did.
static_assert(kPathfinderSmemRowBytes % CACHE_LINE_BYTES == 0u,
              "SMEM rows must stay 64-byte aligned");

// The widest cone any SM computes must fit in one row (it does by
// construction, because it is clamped to [0, COLS); this states it).
static constexpr uint32_t pathfinder_max_cone_cols() {
    uint32_t widest = 0u;
    for (uint32_t sm = 0u; sm < NIGHTLY_CLUSTERS; ++sm) {
        const MuPartition o = mu_contiguous_partition(
            PATHFINDER_COLS, NIGHTLY_CLUSTERS, sm, PATHFINDER_INTS_PER_LINE);
        const uint32_t halo = PATHFINDER_ROWS - 1u;
        const uint32_t b = o.begin > halo ? o.begin - halo : 0u;
        uint32_t e = o.end + halo;
        if (e > PATHFINDER_COLS)
            e = PATHFINDER_COLS;
        if (e - b > widest)
            widest = e - b;
    }
    return widest;
}
static_assert(pathfinder_max_cone_cols() * sizeof(int32_t) <=
                  kPathfinderSmemRowBytes,
              "an SM's dependency cone (owned columns + halo) exceeds a row");
using PathfinderRow = __shared int32_t;
#else
using PathfinderRow = __global int32_t;
#endif

__attribute__((noinline, convergent)) static void
pathfinder_phase_sync(uint32_t warps) {
    // Every scheduled warp executes both instructions.  The fence publishes
    // that warp's global stores to the cluster-shared hierarchy; the local
    // barrier prevents any warp from consuming the row or reusing the
    // alternate ping-pong buffer until every warp has published its phase.
    // The SMEM variant uses it once, after the final row is written to global
    // pathfinder_output and pathfinder_owners.
    mu_fence();
    mu_barrier(kPathfinderPhaseBarrier, warps);
}

#if PATHFINDER_SMEM
__attribute__((noinline, convergent)) static void
pathfinder_row_sync(uint32_t warps) {
    // Every scheduled warp executes both instructions; the helper is
    // branch-free so the barrier can never be duplicated onto divergent arms.
    //
    // What has to be ordered: warp W's `sw.shared` of row r (column c) before
    // any warp's `lw.shared` of row r (columns c-1, c, c+1) in the next phase,
    // on EITHER core of the cluster; and every warp's `lw.shared` of the row it
    // read before any warp overwrites that ping-pong buffer one phase later.
    //
    // Why the barrier alone is not enough: with smemDoesntReorder a shared
    // store leaves the LSU's logical head as soon as it is SENT to the SMEM
    // fabric, so the warp can reach vx_bar while its stores are still queued in
    // the per-warp shared store queue or in flight in the SMEM crossbar; the
    // other core's loads use a different path, and SMEM reads and writes use
    // separate ports.  A barrier only proves that every warp ISSUED its stores.
    //
    // fence.s (Muon MISC_MEM f3=2, IsFenceS) stalls only the issuing warp until
    // ITS per-warp shared load and store queues are empty
    // (LSU warpSharedQueuesEmpty: physicalHead == tail, and a store entry is
    // freed only when the SMEM AccessAck for every packet has returned; the
    // SMEM acks a write when its SRAM write port accepts it, and the write
    // lands the next cycle -- long before an ack can travel back, the fence
    // retire, the barrier release and another warp's load arrive).  It does
    // not wait for global queues and does not start the L0d flush -- only
    // IsFenceD/IsFenceI do (SFUPipe FenceUnit).  So after fence.s + barrier
    // every row-r SMEM store of every warp of both cores has been performed and
    // every row-(r-1) SMEM load has returned, which covers both RAW and WAR on
    // the ping-pong buffers.  It is the lightest fence that gives that.
    mu_fence_smem();
    mu_barrier(kPathfinderPhaseBarrier, warps);
}
#else
__attribute__((always_inline)) static inline void
pathfinder_row_sync(uint32_t warps) {
    pathfinder_phase_sync(warps);
}
#endif

template <uint32_t ILP>
static inline void pathfinder_kernel(uint32_t tid, uint32_t threads_per_block,
                                     uint32_t block_id) {
    // A final-row cache line belongs to exactly one physical SM.  Cross-SM
    // barriers are unavailable, so each SM cooperatively advances the complete
    // dependency cone for its own final-row interval in private ping-pong
    // scratch.  Neighboring SMs intentionally recompute overlapping halo
    // columns; they never exchange intermediate state or overlap final writes.
    const MuPartition owned = mu_contiguous_partition(
        PATHFINDER_COLS, NIGHTLY_CLUSTERS, block_id, PATHFINDER_INTS_PER_LINE);
#if PATHFINDER_SMEM
    // Cluster-local SMEM rows: every SM uses the same SMEM offsets, but each
    // cluster has its own SMEM, so no per-block_id offset is needed.
    PathfinderRow *prev = reinterpret_cast<PathfinderRow *>(kPathfinderSmemRow0);
    PathfinderRow *next = reinterpret_cast<PathfinderRow *>(kPathfinderSmemRow1);
#else
    const uint32_t scratch_stride = 2u * PATHFINDER_COLS;
    PathfinderRow *prev = pathfinder_scratch + block_id * scratch_stride;
    PathfinderRow *next = prev + PATHFINDER_COLS;
#endif
    const uint32_t warps = threads_per_block / MU_NUM_THREADS;

    const uint32_t halo = PATHFINDER_ROWS - 1u;
    const uint32_t initial_begin = owned.begin > halo ? owned.begin - halo : 0u;
    uint32_t initial_end = owned.end + halo;
    if (initial_end > PATHFINDER_COLS)
        initial_end = PATHFINDER_COLS;
    mu_grid_stride<ILP>(initial_begin, initial_end, tid, threads_per_block,
                        [&](uint32_t column) {
                            prev[column] = pathfinder_wall[column];
                        });
    pathfinder_row_sync(warps);

    for (uint32_t row = 1u; row < PATHFINDER_ROWS; ++row) {
        const uint32_t remaining = PATHFINDER_ROWS - 1u - row;
        const uint32_t begin =
            owned.begin > remaining ? owned.begin - remaining : 0u;
        uint32_t end = owned.end + remaining;
        if (end > PATHFINDER_COLS)
            end = PATHFINDER_COLS;
        const uint32_t wall_base = row * PATHFINDER_COLS;
        mu_grid_stride<ILP>(
            begin, end, tid, threads_per_block, [&](uint32_t column) {
                const int32_t up = prev[column];
                const int32_t left = column == 0u ? up : prev[column - 1u];
                const int32_t right =
                    column + 1u == PATHFINDER_COLS ? up : prev[column + 1u];
                next[column] = pathfinder_wall[wall_base + column] +
                               minimum3(left, up, right);
            });
        pathfinder_row_sync(warps);
        PathfinderRow *temporary = prev;
        prev = next;
        next = temporary;
    }

    mu_grid_stride<ILP>(owned.begin, owned.end, tid, threads_per_block,
                        [&](uint32_t column) {
                            pathfinder_output[column] = prev[column];
                            pathfinder_owners[column] = block_id;
                        });
    pathfinder_phase_sync(warps);
}

static void kernel_body(void *, uint32_t tid, uint32_t threads_per_block,
                        uint32_t block_id) {
    pathfinder_kernel<PATHFINDER_ILP>(tid, threads_per_block, block_id);
    nightly_kernel_end(tid, threads_per_block);
}

int main() { return nightly_main(kernel_body, nullptr); }

#endif
