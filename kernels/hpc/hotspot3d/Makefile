PROJECT = hotspot3d
MU_SRCS = kernel.cpp
HPC_ILP_MACRO = HOTSPOT3D_ILP
HPC_ILPS = 2 4 8 16
HOST_SRCS = host.cpp

# The device touches power + initial + output + scratch = 16 B per cell.
# smoke: canary 16x16x4, 2 iterations (16 KiB); bench: 256x256x8, 2 iterations (8 MiB)
HPC_GEN_smoke = --profile canary
HPC_GEN_bench = --profile bench
HPC_GENERATED = generated/power.bin generated/initial.bin generated/expected.bin \
                generated/model_inputs.bin
HPC_MU_CFLAGS = -fno-vectorize -fno-slp-vectorize

# Device arrays the host reads and writes, exported to generated/symbols-<variant>.h.
HPC_SYMBOLS = hotspot3d_output \
              hotspot3d_expected \
              hotspot3d_owners \
              hotspot3d_guard_before \
              hotspot3d_guard_middle_a \
              hotspot3d_guard_middle_b \
              hotspot3d_guard_after

include ../hpc.mk
