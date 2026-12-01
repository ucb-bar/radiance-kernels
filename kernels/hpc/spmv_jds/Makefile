PROJECT = spmv_jds
MU_SRCS = kernel.cpp
HPC_ILP_MACRO = SPMV_JDS_ILP
HPC_ILPS = 2 4 8 16
HOST_SRCS = host.cpp

# Scalar port; no contraction, so the generated float32 oracle is bit-reproducible.
HPC_MU_CFLAGS = -ffp-contract=off -fno-vectorize -fno-slp-vectorize

# ~5.25 nonzeros per row, 8 B each (value + column), plus x, row_to_jds and y at 4 B per row:
# smoke 257 rows (~16 KiB); bench 262144 rows (~13.5 MiB, x gathered across 1 MiB)
HPC_GEN_smoke = --fixture-rows 257 --fixture-seed 7
HPC_GEN_bench = --fixture-rows 262144 --fixture-seed 7
HPC_GENERATED = generated/ops.h generated/data.bin generated/indices.bin \
                generated/row_to_jds.bin generated/x.bin generated/jds_ptr.bin \
                generated/group_bounds.bin generated/expected.bin
HPC_SKEWABLE := 1

# Device arrays the host reads and writes, exported to generated/symbols-<variant>.h.
# spmv_jds_group_bounds is host-only: the checker counts the executed multiply-accumulates from
# the per-32-row group bounds.
HPC_SYMBOLS = spmv_jds_output \
              spmv_jds_expected \
              spmv_jds_guard_before \
              spmv_jds_guard_after \
              spmv_jds_group_bounds

include ../hpc.mk
