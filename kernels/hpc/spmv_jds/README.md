# spmv_jds

**Parboil** `spmv` (JDS format, the naive kernel), as packaged in Vortex `tests/opencl/spmv`
(vortexgpgpu/vortex `b447578d9f3bb116d658c614cf3407153f0536da`), float32 on the scalar SIMT lanes.

```
for each JDS row r:  sum = 0
  for k < group_bound[r / 32]:  j = jds_ptr[k] + r;  sum += data[j] * x[index[j]]
  y[perm[r]] = sum
```

The matrix is laid out exactly as Parboil's `convert_dataset.c` does (rows sorted by descending
nonzero count, groups of 32, zero padding), except that a padding term indexes `x[0]` instead of
`x[-1]`. The default input is a deterministic symmetric fixture (`--fixture-rows`,
`--fixture-seed`); `--matrix/--vector/--gold` loads a Parboil MatrixMarket matrix instead and
checks the generated oracle against its gold output. Each cluster owns a contiguous range of output
rows balanced by nonzeros and cut on 16-row (64-byte) boundaries; `--block-cyclic-rows N` deals
N-row chunks round-robin instead.

**Self-check.** The kernel keeps Parboil's accumulation order with FP contraction off, so the
generator's float32 oracle is exact. The host poisons the output, then checks every element against
it, the full-output FNV-1a digest and both guard bands, and prints `PASS` and exits 0, or `FAIL`
and exits 1.

**Build.**

```sh
make PRESET=2sm_hbm_v3_deepmem OCC=4 binaries                   # smoke: 257 rows
make PRESET=2sm_hbm_v3_deepmem OCC=4 HPC_SIZE=bench binaries    # 262144 rows (~13.5 MiB)
make test                                                       # generator unit tests
```

`kernel_ilpN.soc.elf` processes N independent rows per step. `HPC_DATA_SKEW=N` pads array k by
k*N bytes. See `../README.md` for presets, sizes and the other build axes.
