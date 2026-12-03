PROJECT = stream_dot
MU_SRCS = kernel.cpp
HPC_ILP_MACRO = STREAM_DOT_ILP
HPC_ILPS = 2 4 8 16
HOST_SRCS = host.cpp

# smoke: 2 x 256 x 4 B = 2 KiB; bench: 2 x 2 Mi x 4 B = 16 MiB
HPC_GEN_smoke = --elements 256
HPC_GEN_bench = --elements 2097152
HPC_GENERATED = generated/a.bin generated/b.bin
HPC_SKEWABLE := 1

# Device arrays the host reads and writes, exported to generated/symbols-<variant>.h.
HPC_SYMBOLS = stream_dot_partial stream_dot_guard_before stream_dot_guard_after

include ../hpc.mk
