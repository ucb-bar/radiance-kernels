PROJECT = stencil3d
MU_SRCS = kernel.cpp
HPC_ILP_MACRO = STENCIL3D_ILP
HPC_ILPS = 2 4 8 16
HOST_SRCS = host.cpp

# smoke: 8^3 cells; bench: 128^3 cells (2 x 8 MiB)
HPC_GEN_smoke = --size 8
HPC_GEN_bench = --size 128
HPC_GENERATED = generated/input.bin generated/expected.bin

# Device arrays the host reads and writes, exported to generated/symbols-<variant>.h.
HPC_SYMBOLS = stencil3d_output \
              stencil3d_expected \
              stencil3d_guard_before \
              stencil3d_guard_after

include ../hpc.mk
