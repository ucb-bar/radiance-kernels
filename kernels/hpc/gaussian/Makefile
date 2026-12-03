PROJECT = gaussian
MU_SRCS = kernel.cpp
HPC_ILP_MACRO = GAUSSIAN_ILP
HPC_ILPS = 2 4 8 16
HOST_SRCS = host.cpp

# smoke: the reference 4x4 matrix; bench: 64x64 (the host oracle is O(n^3) Python, and the
# per-stage model arrays grow as n^3, so the matrix stays cache-sized either way)
HPC_GEN_smoke = --profile canary
HPC_GEN_bench = --profile meaningful
HPC_GENERATED = generated/original_a.bin generated/original_b.bin generated/expected_a.bin \
                generated/expected_b.bin generated/expected_m.bin \
                generated/expected_solution.bin generated/model_a.bin \
                generated/model_b.bin generated/model_m.bin
HPC_MU_CFLAGS = -fno-vectorize -fno-slp-vectorize

# Device arrays the host reads and writes, exported to generated/symbols-<variant>.h.
HPC_SYMBOLS = gaussian_original_a \
              gaussian_original_b \
              gaussian_a \
              gaussian_b \
              gaussian_m \
              gaussian_expected_a \
              gaussian_expected_b \
              gaussian_expected_m \
              gaussian_model_a \
              gaussian_model_b \
              gaussian_model_m \
              gaussian_owners \
              gaussian_guard_before \
              gaussian_guard_middle \
              gaussian_guard_model \
              gaussian_guard_after

include ../hpc.mk
