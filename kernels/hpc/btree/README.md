# btree

**B+Tree** point and range lookups, ported from the Vortex OpenCL `btree` test (Rodinia
`b+tree`: `findK` and `findRangeK`), vortexgpgpu/vortex revision
`b447578d9f3bb116d658c614cf3407153f0536da`.

```
point:  out[q] = record[k_q]                 if key k_q is in the tree, else -1
range:  out[q] = (start, end - start + 1)    for the inclusive range [k_q0, k_q1], else (-1, 0)
```

An order-16 tree over sorted even keys (odd queries miss), record payload `key + 100000`, and one
`srand(23)`/`rand()` query stream reproduced bit-for-bit from glibc (`../glibc_rand.py`). Each
thread walks the tree for one query. The node layout is the OpenCL `knode` with its `bool` and
padding made one explicit `uint32_t` (`wire_format.hpp`, 148 bytes, checked at compile time on
both sides). Every output is a 16-byte record (result plus query/owner tags), four per 64-byte
line, and each cluster owns whole lines.

**Self-check.** `gen_data.py` computes the expected results with `bisect_left`, independently of
the tree, and refuses to generate if a walk of the flattened tree disagrees. The host checks every
field of every output record, three guard regions and an FNV-1a digest of each output array, then
prints `PASS` and exits 0, or `FAIL` and exits 1.

**Build.**

```sh
make PRESET=2sm_hbm_v3_deepmem OCC=8 binaries                  # smoke: the reference fixture
make PRESET=2sm_hbm_v3_deepmem OCC=8 HPC_SIZE=bench binaries   # 1 Mi keys, 384 Ki queries
```

`--keys`, `--point-queries`, `--range-queries` and `--range-span` (through `HPC_GEN_EXTRA`) set
a custom size; see `../README.md` for presets, ILP variants and the other build axes.
