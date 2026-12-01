# hotspot3d

**Hotspot3D** (Rodinia `hotspot3D`, the `hotspotOpt1` kernel), float32, ported from the Vortex
OpenCL test `tests/opencl/hotspot3D` at vortexgpgpu/vortex revision
`b447578d9f3bb116d658c614cf3407153f0536da`: a transient thermal update with six clamped
neighbours and a fixed ambient term, one GPU launch per timestep.

```
t'[x,y,z] = cc*t[x,y,z] + cw*t[x-1] + ce*t[x+1] + cn*t[y-1] + cs*t[y+1] + cb*t[z-1] + ct*t[z+1]
            + step_div_cap * p[x,y,z] + ct * ambient          (neighbours clamped at the edges)
```

Coefficients, the `srand(7)` temperature and power fields (reproduced bit-for-bit by
`../glibc_rand.py`) and the per-column z sweep follow the reference. One thread owns one `(x, y)`
column and sweeps every z layer; columns are split into contiguous groups of 16 (one 64-byte
line) per cluster. **The host sequences the timesteps**: one launch per iteration, ping-ponging
between the output and a scratch field in GPU DRAM, with the GPU held in reset between launches.
Floating-point contraction is off, so the device rounds at the same points as the oracle.

Profiles: `canary` 16x16x4 x2 iterations (the reference defaults), `meaningful` 64x64x8 x4,
`bench` 256x256x8 x2.

**Self-check.** `gen_data.py` computes every state with an independent binary32 oracle that
indexes all six neighbours directly. The host compares every output cell with it, allowing
`max(32, 16 * iterations)` ULP per cell (each update is seventeen rounded positive terms) and
rejecting any non-finite value, and also checks the per-column owner tags and four guard regions.
It prints `PASS` and exits 0, or `FAIL` and exits 1.

**Build.**

```sh
make PRESET=2sm_hbm_v3_deepmem OCC=4 binaries                  # smoke: 16x16x4
make PRESET=2sm_hbm_v3_deepmem OCC=4 HPC_SIZE=bench binaries   # 256x256x8, 8 MiB per sweep
```

`HPC_GEN_EXTRA="--profile meaningful"` selects the middle size. See `../README.md` for presets,
ILP variants and the other build axes.
