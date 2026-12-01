# pathfinder

The **Rodinia Pathfinder** dynamic program (as in Vortex's `tests/opencl/pathfinder`): the
cheapest path from the top row of a wall of costs to every column of the bottom row, moving down
one row per step to the same column or a neighbour.

```
cost[0][c] = wall[0][c]
cost[r][c] = wall[r][c] + min(cost[r-1][c-1], cost[r-1][c], cost[r-1][c+1])
output     = cost[rows-1][*]      (a missing neighbour at either edge counts as cost[r-1][c])
```

Ported from `vortexgpgpu/vortex` revision `b447578d9f3bb116d658c614cf3407153f0536da`, with its
input (`srand(9)`, `rand() % 10`, reproduced with a pure-Python port of glibc's generator) and
its integer recurrence. The final row is split into 64-byte lines, one cluster each. Clusters
cannot barrier with each other inside a launch, so each cluster advances the whole dependency
cone of its own columns in private ping-pong rows (the cone shrinks by one column per side per
row), recomputing the halo columns its neighbours also compute; after every row all warps fence
and meet at local barrier 12. The work is integer-only and the kernel is built without loop or
SLP vectorization.

`kernel_smem` (ILP 1, built with `-DPATHFINDER_SMEM=1`) is the same algorithm, partition, data and check with the two ping-pong
rows in the cluster's shared memory instead of global scratch, so each row only needs `fence.s`
(this warp's shared-memory queues) and the barrier rather than a full `fence`. Two full rows must
fit in the 128 KiB of shared memory: `cols <= 16384` (a `static_assert`).

**Self-check.** The generator computes the expected final row with a plain full-row dynamic
program and refuses to write data unless a model of the per-cluster cones agrees with it. The
host compares every final-row value exactly, checks that each value was written by the cluster
that owns it, checks FNV-1a digests of both arrays and three guard lines, and prints `PASS` and
exits 0, or `FAIL` and exits 1.

**Build.** `gen_data.py` runs from `make`:

```sh
make PRESET=2sm_hbm_v3_deepmem OCC=8 binaries                    # smoke: 16 x 64 (Vortex default)
make PRESET=2sm_hbm_v3_deepmem OCC=8 HPC_SIZE=bench binaries     # 1024 x 4096
make HPC_GEN_EXTRA="--fixture meaningful" PRESET=2sm_hbm_v3_deepmem binaries   # 256 x 4096
```

`kernel_ilpN.soc.elf` (N = 2, 4, 8) is the global-scratch kernel unrolled N ways, `kernel_smem.soc.elf` the
shared-memory variant; `HPC_DATA_SKEW` is supported (see `../README.md` for presets, sizes and
the other build axes).
