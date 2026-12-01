PROJECT = nearn
MU_SRCS = kernel.cpp
HPC_ILP_MACRO = NEARN_ILP
HPC_ILPS = 2 4 8 16
HOST_SRCS = host.cpp

# smoke: 4096 records (48 KiB with output); bench: 1 Mi records (12 MiB)
HPC_GEN_smoke = --records 4096
HPC_GEN_bench = --records 1048576
HPC_GENERATED = generated/input.bin generated/expected.bin
HPC_SKEWABLE := 1

# Device arrays the host reads and writes, exported to generated/symbols-<variant>.h.
HPC_SYMBOLS = NEARN_OUTPUT_ADDR=nearn_distances \
              nearn_expected \
              nearn_guard_before \
              nearn_guard_after

include ../hpc.mk
