# nearn

The **Rodinia nearest-neighbour** kernel (as in Vortex's `tests/opencl/nearn`): one Euclidean
distance per record, float32, then the K nearest records.

```
dist[i] = sqrt((qlat - lat[i])^2 + (qlng - lng[i])^2)       top-5 = argsort(dist)[:5]
```

Each cluster owns whole 64-byte lines of the output (`MuOwnedSpace`, contiguous) and walks them
with a grid-stride loop that issues `ILP` record loads before any arithmetic. The selection of
the nearest records is done on the host, as in the original.

**Self-check.** The generator computes every expected distance in the device's float32 operation
order (fused multiply-add, correctly rounded square root). The host compares all distances
(within `NEARN_MAX_ULP`, default 1 ulp; `--max-ulp`), recomputes the top 5 from the device output
and compares them with the generator's, checks guard words on both sides of the output, and
prints `PASS` and exits 0, or `FAIL` and exits 1.

**Build.** `gen_data.py` runs from `make`:

```sh
make PRESET=2sm_hbm_v3_deepmem OCC=8 binaries                    # smoke: 4096 records
make PRESET=2sm_hbm_v3_deepmem OCC=8 HPC_SIZE=bench binaries     # 1 Mi records
```

`kernel_ilpN.soc.elf` is the same kernel unrolled N ways; `HPC_DATA_SKEW` is supported (see
`../README.md` for presets, sizes and the other build axes).
