# stream

The four **STREAM** elemental kernels (McCalpin, STREAM v5.10), float32, one operation per ELF.

```
Copy   c[i] = a[i]                 Add    c[i] = a[i] + b[i]
Scale  b[i] = 3 * c[i]             Triad  a[i] = b[i] + 3 * c[i]
```

Each cluster owns whole 64-byte lines of the index space (`MuOwnedSpace`, contiguous by
default; `--block-cyclic-lines` / `--block-cyclic-chunk-lines N` round-robin them) and walks
them with a grid-stride loop that issues `ILP` independent loads before any store. One operation
runs per ELF, so these are the STREAM elemental equations, not the STREAM benchmark's
ten-iteration sequence or its bandwidth score.

`kernel_touch` and `kernel_touch_ilp4` (Copy only, `-DSTREAM_TOUCH_DEST=1`) also loads each destination line before storing to it, so the
store hits in the L0d instead of waiting for a line fill; DRAM traffic is the same.

**Self-check.** The inputs are small exact integers, so every result is exact. The host checks
an FNV-1a digest of the output (whole array up to 1024 elements, 64 evenly spaced samples above
that; `--full-host-check` for all) and guard words on both sides of it, then prints `PASS` and
exits 0, or `FAIL` and exits 1.

**Build.** `gen_data.py` runs from `make`:

```sh
make PRESET=2sm_hbm_v3_deepmem OCC=8 binaries                    # smoke: Copy, 256 elements
make PRESET=2sm_hbm_v3_deepmem OCC=8 HPC_SIZE=bench binaries     # Copy, 2 Mi elements (16 MiB)
make HPC_GEN_EXTRA="--kind triad" PRESET=2sm_hbm_v3_deepmem binaries
```

`kernel_ilpN.soc.elf` is the same kernel unrolled N ways; `--array-offset-bytes N` pads array
k by k*N bytes (see `../README.md` for presets, sizes and the other build axes).
