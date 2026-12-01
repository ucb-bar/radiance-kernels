# pchase

Dependent-load **latency against footprint**: one lane chases a pointer through a random
permutation of 64-byte lines, so exactly one load is in flight and no prefetcher can predict the
next address.

```
node = nodes[0]
repeat ITERS times:  node = node->next          (one 64-byte, line-aligned node per hop)
cycles per hop = (mcycle after the last hop - mcycle before the first) / ITERS
```

`gen_data.py` builds one random single cycle through `PC_NODES` nodes (fixed seed), so the
footprint is `PC_NODES * 64` bytes; sweeping it walks the chase through L0d, L1, L2 and DRAM.
Cluster 0, warp 0, lane 0 does all the work; every other warp goes straight to the end barrier so
nothing else touches memory. The device times two windows on the chasing lane: a cold lap of
`PC_NODES` hops from cache-cold state, then a warm window of a fixed `ITERS` = 65536 hops (the same
for every footprint, and a multiple of every node count, so the chase ends on node 0). The host
prints the warm window as `kernel_cycles=` and both per-hop figures.

**Self-check.** After the timed windows the device walks one more, untimed lap and checks that it
visits node 0 exactly once (on the last hop), that the visited indices sum to
`NODES * (NODES - 1) / 2`, that every pointer stays inside the array and is line-aligned, and that
the chase landed back on node 0. The host requires all four flags, prints them, and exits 0 on
pass (`pchase_pass=1`), 1 otherwise.

**Build.** The preset supplies the L1 mode and address hash (`../presets.mk`, default
`2sm_hbm_v3_deepmem`); only cluster 0 is launched.

```sh
make PC_NODES=64 binaries                 # 4 KiB footprint
make PC_NODES=32768 binaries              # 2 MiB footprint
make PRESET=2sm_hbm_v2 PC_NODES=1024 binaries
```

`PC_NODES` is a power of two from 16 to 65536.
