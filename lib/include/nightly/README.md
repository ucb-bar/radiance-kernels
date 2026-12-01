# Nightly RTL kernel headers

These headers support Muon + MxGemmini kernels on the "nightly" Radiance RTL. The kernels are in
`kernels/nightly`. Do not use them on the taped-out part.

## RTL

The nightly RTL is:

* Radiance: branch `main` (the split host/GPU L2, one DRAM channel per L2 slice, and the config
  `RadianceHBMConfig` (2 SMs)). `RadianceHBMConfig` hashes GPU memory over
  the 4 L2 slices at 32 B granularity, so a kernel ELF must be scrambled before `+loadmem` (see
  "Build and run"). Its Gemmini is the E4M3 MxGemmini: E4M3 inputs only, with SPAD_REQUANT
  (`fa_mxfp8_sr`) and the loop retire counter. MXFP4 kernels (`gemm_mx FMT=fp4`) run on
  `RadianceFP4HBMConfig`: the same memory system with an MXFP4-only Gemmini.
  The kernels need these fixes, which are on `main`:
  * Muon FPPipe: the shared CVFPU returns packets of different operation groups out of order.
    The fix tags the fp32-to-bf16 convert and allows one operation group in flight per pipe.
  * Muon SFUPipe: `fence.s` waits for the shared-memory queue of its own warp only.
  * CollectorNode: one request fires when all 16 lanes are valid (no per-source state).
  * GemminiTile requantizer input: a beat is valid only when its request fires.
* Radiance branch `firesim-debug` adds the Muon store fixes that `llama_e2e` needs on FireSim:
  * Coalescer: merge sub-word stores from several lanes into one word byte by byte (68c74ef).
  * L0d: per-byte dirty mask, write-backs as PutPartialData (579df5a).
  * Shared memory: forward a same-cycle write to a read of the same address (ac454ac).
* Gemmini: branch `firesim-hbm` (`gemmini-mx-cleanup` with these fixes):
  * Scratchpad: back-pressure shared-memory reads on room in the DMA queue.
  * ExecuteController: pop each operand read response when the mesh accepts it.
  * LoopMatmulStCSpad: the store's row step comes from its own loop, not the global bounds.
  * StoreController: a DRAM store may carry its own J bound in rs1[63:56] (MXFP4 C stores).
  * LoopMatmul: do not force the A/B load loops when they are idle.

## Headers

| Header | Contents |
|---|---|
| `pb.h` | printBuf mailbox, shared by the host and the GPU |
| `device.h` | GPU launch, per-core start and end timestamps, barriers |
| `host.h` | Host launch, result wait, integer helpers (the host Rocket has no FPU) |
| `mx.h` | MxGemmini commands: loads, loops, scale memory, requantizer, stores |
| `verify.h` | GPU-side comparison of a result tensor with a golden |

### Optional build flags

All default to 0; a kernel that sets none of them builds exactly as before.  Define each one for
both halves of the kernel (device and host), because the host reads and clears the slots the
device writes for them (slot numbers in `pb.h`).

| Flag | Effect |
|---|---|
| `NIGHTLY_INSTRET=1` | every core also stamps `minstret` beside START/END; the host prints instructions and IPC per core |
| `NIGHTLY_ROBUST_GMEM_END=1` | stricter epilogue: retire every warp's store queue, evict L0d and L1 by capacity (three passes), then publish END. The drain is part of the timed interval |
| `NIGHTLY_ROBUST_SERIAL_FENCE=1` | with the above, fence one warp at a time through a printBuf epoch instead of all at once |
| `NIGHTLY_ROBUST_SPIN_UNTIL_RESET=1` | with the above, spin after END instead of returning, so `finished` (and its L0d flush) never races the host's readback; the host soft-resets the GPU once every END is in. Not for cyclotron, which has no reset MMIO |

The HPC kernels (`kernels/hpc`) build with `NIGHTLY_INSTRET=1` and all three robust flags.

## Build and run

1. Use the muon LLVM toolchain with the stack word stride (`llvm/llvm-muon`).
2. In a kernel directory, run `make`. The build writes `build/1sm/<kernel>.soc.elf` and
   `build/2sm/<kernel>.soc.elf`.
3. Run both ELFs on `RadianceHBMConfig` with `+loadmem`. The 1sm ELF launches cluster 0 only.
   The host prints the mesh utilization and the result check.

The build scrambles the GPU load segments into the hashed DRAM layout (`MU_ADDR_HASH=1`, the
default; `soc/scramble_gpu_elf.py`). Use `MU_ADDR_HASH=0` only to load through TSI
(`RadianceHBMTSIConfig`) or to run on a config without the hash. A scrambled ELF fails on a config
without the hash.
