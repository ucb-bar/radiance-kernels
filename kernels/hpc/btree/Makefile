PROJECT = btree
MU_SRCS = kernel.cpp
HPC_ILP_MACRO = BTREE_ILP
HPC_ILPS = 2 4 8 16
HOST_SRCS = host.cpp

# smoke: the reference fixture, 256 keys (~8 KiB); bench: 1 Mi keys, 256 Ki point and
# 128 Ki range queries (~18.5 MiB, the tree walked at random)
HPC_GEN_smoke =
HPC_GEN_bench = --profile performance
HPC_GENERATED = generated/nodes.bin generated/records.bin generated/point_queries.bin \
                generated/range_queries.bin generated/point_expected.bin \
                generated/range_expected.bin
HPC_SKEWABLE := 1
HPC_MU_CFLAGS = -fno-vectorize -fno-slp-vectorize

# Device arrays the host reads and writes, exported to generated/symbols-<variant>.h.
HPC_SYMBOLS = btree_point_expected \
              btree_range_expected \
              btree_guard_before \
              btree_point_outputs \
              btree_guard_middle \
              btree_range_outputs \
              btree_guard_after

include ../hpc.mk
