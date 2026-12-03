# spatter

The five [Spatter](https://github.com/hpcgarage/spatter) transfer families (Lavin et al.,
hpcgarage/spatter), on 64-bit elements, one configuration per ELF.

```
Gather        dense[j + L*(i % wrap)]  = sparse[pattern[j] + delta*i]
Scatter       sparse[pattern[j] + delta*i] = dense[j + L*(i % wrap)]
GS            sparse_scatter[scatter[j] + delta_s*i] = sparse_gather[gather[j] + delta_g*i]
MultiGather   dense[j + L*(i % wrap)]  = sparse[pattern[gather[j]] + delta*i]
MultiScatter  sparse[pattern[scatter[j]] + delta*i] = dense[j + L*(i % wrap)]
              for i in [0, count), j in [0, L)
```

**Configurations.** `gen_data.py` reads a Spatter JSON suite (a list of configurations in
Spatter's own format) and generates one entry: `--suite FILE --case N`. Patterns can be index
lists, Spatter's `UNIFORM`, `MS1` and `LAPLACIAN` generators, or a u32le file; `--count` rescales
a configuration. `smoke.json` covers every family; `bench.json` is its first entry (a stride-2
Gather) at 16 MiB of source. The decks of Spatter's
[standard suite](https://github.com/hpcgarage/spatter/tree/ec8923711f8dc21eedff7189f12b02eb06845d2f/standard-suite)
work as they are, e.g. `HPC_GEN_EXTRA="--suite <spatter>/standard-suite/basic-tests/gpu-stream.json
--case 0 --count 4096"`. `plan.py` describes
each family as a source address map, a destination address map and a schedule; the device
operations are in `spatter_ops.hpp`.

**Mapping.** Gather and MultiGather give each output slot one owner, which runs the iterations
that wrap onto it in order (so the last iteration wins, as in Spatter); the other families
split the `count * L` transfers over clusters in contiguous, line-aligned ranges. Every transfer
is two 32-bit loads and two 32-bit stores; there is no arithmetic. A Scatter whose destinations
repeat has no single answer when run in parallel: `--collision-policy ordered` or
`--parallel-destination-owner` group the transfers by destination so one lane owns each, and
without them the host checks that every written value came from one of its admissible writers.

**Self-check.** Every payload is a 64-bit hash of its source index. The host checks guard words
around the output and an FNV-1a digest of the output (all of it
up to 1024 elements, 64 evenly spaced samples above that unless built with
`EXTRA_HOST_CXXFLAGS=-DSPATTER_FORCE_FULL_READBACK=1`), then prints `PASS` and exits 0, or
`FAIL` and exits 1.

**Build.** `gen_data.py` runs from `make`:

```sh
make PRESET=2sm_hbm_v3_deepmem OCC=4 binaries                    # smoke.json case 0
make PRESET=2sm_hbm_v3_deepmem OCC=4 HPC_SIZE=bench binaries     # bench.json case 0
make HPC_GEN_EXTRA="--case 2" PRESET=2sm_hbm_v3_deepmem binaries # GS from smoke.json
```

`kernel_ilpN.soc.elf` is the same kernel unrolled N ways (see `../README.md` for presets, sizes
and the other build axes).
