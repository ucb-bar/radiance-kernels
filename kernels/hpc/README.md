# HPC kernels

Scalar SIMT ports of HPC benchmarks for the nightly Radiance RTL (`lib/include/nightly`), plus
a pointer-chase latency probe. They run on the Muon cores only (no Gemmini, no vector unit) and
check their own results on the host.

| Kernel | Origin | What it is |
|---|---|---|
| [btree](btree) | Rodinia (Vortex port) | B+tree point and range lookups |
| [gaussian](gaussian) | Rodinia | Gaussian elimination, Fan1 + Fan2 per stage |
| [hotspot3d](hotspot3d) | Rodinia | 3D thermal stencil, column sweep |
| [nearn](nearn) | Rodinia | nearest neighbour, one distance per record |
| [pathfinder](pathfinder) | Rodinia | dynamic-programming wall traversal (+ a shared-memory variant) |
| [sfilter](sfilter) | Vortex | 3x3 spatial filter |
| [spatter](spatter) | Spatter | Gather, Scatter, GS, MultiGather, MultiScatter |
| [spmv_jds](spmv_jds) | Parboil | sparse matrix-vector product, JDS format |
| [stencil3d](stencil3d) | Vortex | 27-point box stencil |
| [stream](stream) | STREAM | Copy, Scale, Add, Triad (+ a destination-touch Copy) |
| [stream_dot](stream_dot) | BabelStream | dot product with a shared-memory tree |
| [pchase](pchase) | -- | dependent-load latency against footprint |

## Building

Each kernel directory builds like any other kernel here, through [`hpc.mk`](hpc.mk), which
includes `../common.mk`:

```sh
cd kernels/hpc/stream
make PRESET=2sm_hbm_v3_deepmem OCC=8 binaries                 # every variant, smoke size
make PRESET=2sm_hbm_v3_deepmem OCC=8 HPC_SIZE=bench binaries  # DRAM-sized working set
make print-preset                                             # what the settings expand to
```

`make data` (or `make -C kernels data` for every kernel) runs only the generator.

**Presets** ([`presets.mk`](presets.mk), mirrored for the generators in
[`hpc_presets.py`](hpc_presets.py); `python3 -m unittest test_hpc_presets` checks they agree). A
preset names the bitstream and fixes what the build must match about it: the cluster count, an
incoherent L1 and its bank count, and the GPU address hash.

| Preset | Clusters | Memory | L1 | Address hash |
|---|---:|---|---|---|
| `1sm_pipe`, `2sm_pipe`, `4sm_pipe` | 1, 2, 4 | fixed-latency pipe, no DRAM model | coherent | off |
| `2sm_ddr3`, `2sm_hbm` | 2 | DDR3 / HBM2 | coherent | off |
| `2sm_ddr3_v2`, `2sm_hbm_v2` | 2 | DDR3 QuadRank / HBM2 QuadChannel | coherent | off |
| `2sm_ddr3_v3`, `2sm_hbm_v3` | 2 | 64-byte transactions | incoherent, 4 banks | 64-byte granule |
| `2sm_hbm_v3_deepmem` | 2 | as `2sm_hbm_v3`, 32 bytes per beat | incoherent, 4 banks | 64-byte granule |

The cluster count varies only on the latency-pipe presets, which have no DRAM model, so a
cluster-scaling sweep and a real-memory measurement cannot be the same run. The generated data
is partitioned for the preset's cluster count, and every kernel `static_assert`s that the two
agree.

**Sizes.** `HPC_SIZE=smoke` (default) is the small fixture each kernel was ported at; its working
set fits in the cluster L1. `HPC_SIZE=bench` picks generator arguments (per kernel, in its
Makefile) for a working set of several MB, so every access is a DRAM fill.

**Variants.** Each kernel has one source, `kernel.cpp`. `kernel_ilpN` is that source built with
`-D<KERNEL>_ILP=N` (`HPC_ILPS` in the Makefile, the `MU_VARIANTS` mechanism of `kernels/common.mk`): N = 2, 4, 8, 16, except
pathfinder (up to 8). Unrolling is not vectorization -- the
device is `rv32im_zfinx_zhinx` and a warp's 16 lanes already cover 16 consecutive elements -- it
gives each thread N independent loads in flight, which is what these memory-bound loops are short
of. `mu_grid_stride<ILP>` and `mu_block_width()` in
[`mu_partition.h`](mu_partition.h) are the shared walk. Every
variant gets its own host object (see `hpc.mk`), because the host reads and writes device arrays
at addresses taken from that variant's symbol table.

**Other knobs.** `OCC` (warps per core, default 4); `HPC_GEN_EXTRA="..."` passes extra generator
arguments (e.g. an ownership policy); `HPC_DATA_SKEW=<bytes>` pads array k by k x HPC_DATA_SKEW bytes in
the kernels that allow it ([`apply_data_skew.py`](apply_data_skew.py)), which separates arrays
whose sizes are multiples of the L0d and L1 set strides.

## How work is divided

Every ownership policy in `mu_partition.h` hands a cluster whole 64-byte lines, so no line is
shared between two cluster-private L1s. `MuOwnedSpace` maps a cluster's elements onto a dense
`[0, count)` range and the kernel walks it with an ordinary grid-stride loop: `kContiguous` (one
run per cluster, the default), `kCyclicLines` (lines round-robin) or `kCyclicChunks` (runs of N
lines round-robin). `spmv_jds` and `sfilter` take their boundaries from the
generator instead (balanced nonzeros, whole rows).

## Checking

The host half (`host.cpp`, rv64) prefills guards and outputs, launches the GPU through the
nightly protocol, waits for every core's END stamp, prints `kernel_cycles=` (latest END minus
earliest START over all cores), then checks the output against the generator's expected digest or
golden arrays, prints `PASS` or `FAIL`, and exits 0 on PASS. The device builds with
`NIGHTLY_ROBUST_GMEM_END`, `NIGHTLY_ROBUST_SERIAL_FENCE` and `NIGHTLY_ROBUST_SPIN_UNTIL_RESET`
(`lib/include/nightly/README.md`), so END is published only after every store has drained, and
`NIGHTLY_INSTRET` for per-core instruction counts. The drain is inside the timed interval; for
small working sets it dominates `kernel_cycles`, so subtract a smoke-size run of the same build
when timing a bench-size one.

To run a device ELF on cyclotron, which has no GPU soft-reset, build with
`HPC_ROBUST_SPIN_UNTIL_RESET=0`.

## Generators

`gen_data.py` in each kernel writes `data.S` (the arrays) and `generated/` (`config.h` and the
binary blobs), deterministically (fixed seeds; inputs drawn with glibc's `rand()` use the
pure-Python port in [`glibc_rand.py`](glibc_rand.py)). Generated files are not committed. The
optional `spmv_jds` test on Parboil's 1138_bus matrix reads it from a Vortex checkout: set
`VORTEX_ROOT` to a clone of https://github.com/vortexgpgpu/vortex containing commit
`b447578d9f3bb116d658c614cf3407153f0536da` ([`vortex_root.py`](vortex_root.py)).
