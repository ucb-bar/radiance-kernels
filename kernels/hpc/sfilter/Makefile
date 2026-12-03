PROJECT = sfilter
MU_SRCS = kernel.cpp
HPC_ILP_MACRO = SFILTER_ILP
HPC_ILPS = 2 4 8 16
HOST_SRCS = host.cpp

# --size is the image edge: smoke 2 x 48^2 x 4 B = 18 KiB; bench 2 x 1536^2 x 4 B = 18 MiB
HPC_GEN_smoke = --size 48
HPC_GEN_bench = --size 1536
HPC_GENERATED = generated/input.bin generated/expected.bin

# Device arrays the host reads and writes, exported to generated/symbols-<variant>.h.
HPC_SYMBOLS = sfilter_output \
              sfilter_expected \
              sfilter_guard_before \
              sfilter_guard_after

include ../hpc.mk
