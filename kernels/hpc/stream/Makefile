PROJECT = stream
MU_SRCS = kernel.cpp
HPC_ILP_MACRO = STREAM_ILP
HPC_ILPS = 2 4 8 16
MU_VARIANTS += kernel_touch
kernel_touch.mu.o: MU_CFLAGS += -DSTREAM_TOUCH_DEST=1
MU_VARIANTS += kernel_touch_ilp4
kernel_touch_ilp4.mu.o: MU_CFLAGS += -DSTREAM_TOUCH_DEST=1 -DSTREAM_ILP=4
HOST_SRCS = host.cpp

# smoke: 2 x 256 x 4 B = 2 KiB (fits in one cluster L1); bench: 2 x 2 Mi x 4 B = 16 MiB
HPC_GEN_smoke = --kind copy --elements 256
HPC_GEN_bench = --kind copy --elements 2097152
HPC_GENERATED = generated/a.bin generated/b.bin generated/c.bin

include ../hpc.mk
