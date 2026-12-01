PROJECT = spatter
MU_SRCS = kernel.cpp
HPC_ILP_MACRO = SPATTER_ILP
HPC_ILPS = 2 4 8 16
HOST_SRCS = host.cpp

# The size lives in the suite: smoke.json case 0 is UNIFORM:8:2:NR Gather, count 2 (248 B of
# source); bench.json is the same Gather with count 131072 (16 MiB source, 8 MiB gathered).
HPC_GEN_smoke = --suite smoke.json --case 0
HPC_GEN_bench = --suite bench.json --case 0
HPC_GEN_DEPS = plan.py smoke.json bench.json
HPC_GENERATED = generated/pattern.bin generated/pattern_gather.bin generated/pattern_scatter.bin \
                generated/source.bin generated/group_destinations.bin generated/group_offsets.bin \
                generated/group_tasks.bin

include ../hpc.mk
