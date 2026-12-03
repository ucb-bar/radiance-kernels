# stencil3d

The **Vortex `stencil3d`** regression test: a 27-point box average over a cubic float32 volume,
with boundary replication.

```
out[z][y][x] = (sum_{dz,dy,dx in {-1,0,1}} in[clamp(z+dz)][clamp(y+dy)][clamp(x+dx)]) / 27
```

Ported from `vortexgpgpu/vortex` revision `b447578d9f3bb116d658c614cf3407153f0536da`
(`tests/regression/stencil3d`), with its input (`srand(50)`, `float(rand()) / RAND_MAX`,
reproduced with a pure-Python port of glibc's generator) and its six-ulp tolerance. Each cluster
owns whole 64-byte lines of the output (`MuOwnedSpace`, contiguous); the unrolled variants
compute `ILP` independent output cells at once, so their 27 loads overlap.

**Self-check.** Before launch the host fills the output with NaN and writes guard words around
it. Afterwards it compares every output with the generator's float32 reference (within
`STENCIL3D_MAX_ULP`, default 6; `--max-ulp`), counts any NaN left behind, re-digests the embedded
reference against `STENCIL3D_EXPECTED_DIGEST`, checks the guards, and prints `PASS` and exits 0,
or `FAIL` and exits 1.

**Build.** `gen_data.py` runs from `make`:

```sh
make PRESET=2sm_hbm_v3_deepmem OCC=8 binaries                    # smoke: 8^3 cells
make PRESET=2sm_hbm_v3_deepmem OCC=8 HPC_SIZE=bench binaries     # 128^3 cells
```

`kernel_ilpN.soc.elf` is the same kernel unrolled N ways (see `../README.md` for presets, sizes
and the other build axes).
