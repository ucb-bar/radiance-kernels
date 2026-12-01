# gaussian

**Gaussian elimination** without pivoting (Rodinia `gaussian`, Fan1 + Fan2), float32, ported
from the Vortex OpenCL test `tests/opencl/guassian` at vortexgpgpu/vortex revision
`b447578d9f3bb116d658c614cf3407153f0536da`.

```
for t = 0 .. n-2:
  Fan1(t):  m[r][t]  = a[r][t] / a[t][t]                                 r > t
  Fan2(t):  a[r][c] -= m[r][t] * a[t][c];   b[r] -= m[r][t] * b[t]      r > t, c >= t
```

The two kernels of each step are separate GPU launches, `2(n-1)` in all: **the host sequences
them**, waiting for every core of every cluster (a device-wide barrier) and holding the GPU in
reset between launches, while A, b and m stay in GPU DRAM. Rows are owned in 16-row (one 64-byte
line of `b`) blocks, round-robin over the clusters; Fan2's 2-D work-items are flattened inside
each owned block, and only the `c == t` item updates `b`. Floating-point contraction is off.

Inputs: `canary` is the reference's 4x4 example matrix; `meaningful` is the reference generator
at n = 64 (`srand(7)`, `rand() / RAND_MAX`, n added to the diagonal), reproduced bit-for-bit by
`../glibc_rand.py`.

**Self-check.** `gen_data.py` runs an independent binary32 oracle of every stage and requires
its solution to meet the backward-error bound below. On the device output, the host
(`actual_checker.h`, integer-only IEEE-754 arithmetic: the Rocket host has no FPU) back-substitutes
the transformed A and b, and certifies with outward-rounded fixed point that
`||A x - b||inf <= 64 n u ||b||inf` (u = 2^-24) against the untouched original system. It also
requires every stage to have run with the right row ownership, finite A, b and m, unchanged
inputs and intact guards, and reports the per-word comparison with the oracle's trajectory as a
diagnostic. It prints `PASS` and exits 0, or `FAIL` and exits 1.

**Build.**

```sh
make PRESET=2sm_hbm_v3_deepmem OCC=4 binaries                  # smoke: 4x4, 6 launches
make PRESET=2sm_hbm_v3_deepmem OCC=4 HPC_SIZE=bench binaries   # 64x64, 126 launches
```

The working set stays cache-sized at both sizes (the oracle is O(n^3) Python and the per-stage
reference arrays grow as n^3). See `../README.md` for presets, ILP variants and the other build
axes.
