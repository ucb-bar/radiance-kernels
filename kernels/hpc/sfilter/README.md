# sfilter

The **Vortex** `tests/opencl/sfilter` 3x3 spatial filter (vortexgpgpu/vortex
`b447578d9f3bb116d658c614cf3407153f0536da`), float32, on the scalar SIMT lanes.

```
dst[x, y] = sum_{dy,dx in -1..1} src[x+dx, y+dy] * m[dy, dx]     (interior pixels; border = 0)
```

The nine products are summed left to right with FP contraction off, as Vortex writes them. Inputs
are uniform in [0, 100) (`random.Random(0)`), the mask is all ones; at `--size 48` the data equals
that of `kernels/sfilter`. Each cluster owns a contiguous run of whole interior rows; the edge is a
multiple of 16 floats, so every row and every ownership boundary is a whole 64-byte line.

**Self-check.** The host prefills guards and poisons the interior output, then checks every output
word against the generated oracle (at most 4 ULP, finite, border exactly zero), both guards and the
oracle digest, and prints `PASS` and exits 0, or `FAIL` and exits 1.

**Build.**

```sh
make PRESET=2sm_hbm_v3_deepmem OCC=8 binaries                  # smoke: 48 x 48
make PRESET=2sm_hbm_v3_deepmem OCC=8 HPC_SIZE=bench binaries   # 1536 x 1536 (18 MiB)
make test                                                      # generator unit tests
```

`kernel_ilpN.soc.elf` computes N independent pixels per step. See `../README.md` for presets,
sizes and the other build axes.
