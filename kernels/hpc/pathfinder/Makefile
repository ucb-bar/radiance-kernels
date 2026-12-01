PROJECT = pathfinder
# kernel_smem keeps the two DP rows in cluster shared memory (see README.md).
# No ILP-16 variant: it gives a wrong final row (cyclotron) and does not compile at OCC=8.
MU_SRCS = kernel.cpp
HPC_ILP_MACRO = PATHFINDER_ILP
HPC_ILPS = 2 4 8
MU_VARIANTS += kernel_smem
kernel_smem.mu.o: MU_CFLAGS += -DPATHFINDER_SMEM=1
HOST_SRCS = host.cpp

# smoke: the 16 x 64 Vortex default; bench: 1024 x 4096 (16 MiB wall)
HPC_GEN_smoke = --fixture upstream-canary
HPC_GEN_bench = --fixture custom --rows 1024 --cols 4096
HPC_GENERATED = generated/wall.bin generated/expected.bin
HPC_MU_CFLAGS = -fno-vectorize -fno-slp-vectorize
HPC_SKEWABLE := 1

# Device arrays the host reads and writes, exported to generated/symbols-<variant>.h.
HPC_SYMBOLS = pathfinder_expected \
              pathfinder_guard_before \
              pathfinder_output \
              pathfinder_guard_middle \
              pathfinder_owners \
              pathfinder_guard_after

include ../hpc.mk
