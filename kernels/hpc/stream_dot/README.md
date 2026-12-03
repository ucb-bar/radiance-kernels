# stream_dot

The **BabelStream** Dot kernel, float32: a strided per-thread partial sum, a shared-memory tree
per cluster, and the cluster partials summed on the host.

```
sum = sum_i a[i] * b[i]          a[i] = 0.1f, b[i] = 0.2f
```

Ported from `UoB-HPC/BabelStream` revision `5cb9445483786f3502b12b8faab8414f8c5873b1`
(`src/cuda/CUDAStream.cu`, `dot_kernel`), keeping its two-stage structure: one partial per
device block (here, per cluster), combined by the host in block order. Each cluster owns whole
64-byte input lines (one contiguous range, or `--block-cyclic-chunk-elements N` round-robin
chunks) and writes its partial to a line of its own. The unrolled variants keep a single
accumulator per thread, so the float32 summation order -- and the result -- does not change with
ILP. Report results as "BabelStream-derived Dot", not as official BabelStream results.

**Self-check.** The generator emulates the device's exact float32 operation order for the chosen
cluster count and `OCC`, so the host checks every cluster partial bit for bit, their digest, the
final scalar (summed in software binary32 on the integer-only host,
`softfloat_positive_f32.h`), and guard words on both sides of the partials; it prints `PASS` and
exits 0, or `FAIL` and exits 1.

**Build.** `gen_data.py` runs from `make`:

```sh
make PRESET=2sm_hbm_v3_deepmem OCC=8 binaries                    # smoke: 256 elements
make PRESET=2sm_hbm_v3_deepmem OCC=8 HPC_SIZE=bench binaries     # 2 Mi elements (16 MiB)
make PRESET=2sm_hbm_v3_deepmem OCC=8 HPC_SIZE=bench HPC_DATA_SKEW=4096 binaries
```

`kernel_ilpN.soc.elf` is the same kernel unrolled N ways; `HPC_DATA_SKEW` moves `b` off `a`'s L0d
sets (see `../README.md` for presets, sizes and the other build axes). `python3 -m unittest -v
test_gen_data` tests the oracle.
