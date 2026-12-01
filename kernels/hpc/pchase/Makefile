PROJECT = pchase
MU_SRCS = kernel.cpp
HOST_SRCS = host.cpp

# Footprint = PC_NODES * 64 B: a power of two, 16..65536.
PC_NODES ?= 64
# The bitstream sets the L1 mode and the address hash (../presets.mk).  The chase itself runs on
# cluster 0 only, so the preset's cluster count does not matter.
PRESET ?= 2sm_hbm_v3_deepmem
PC_OCC ?= 4
PYTHON ?= python3

RK_ROOT := $(realpath ../../..)
include ../presets.mk
RADIANCE_LIB_PATH ?= $(RK_ROOT)/lib
GEMMINI_SW_PATH ?= $(RK_ROOT)/lib/mxgemmini
SOC_DIR ?= $(RK_ROOT)/soc
LLVM_MUON ?= $(RK_ROOT)/llvm/llvm-muon
include $(RK_ROOT)/kernels/common.mk

# The HPC kernels' end-of-kernel protocol (../hpc.mk), with one launched cluster.
PC_DEFS := -DNIGHTLY_CLUSTERS=1 -DNIGHTLY_OCC=$(PC_OCC) -DMU_L1_BANKS=$(HPC_L1_BANKS) \
  -DNIGHTLY_ROBUST_GMEM_END=1 -DNIGHTLY_ROBUST_SPIN_UNTIL_RESET=1 \
  -DNIGHTLY_ROBUST_SERIAL_FENCE=1 -DNIGHTLY_ROBUST_POST_SPIN=20000u -DNIGHTLY_INSTRET=1
PC_GPRS := $(if $(filter 1 2,$(PC_OCC)),128,$(if $(filter 3 4,$(PC_OCC)),64,32))
MU_CFLAGS += $(PC_DEFS) -mllvm -riscv-max-allocatable-gprs=$(PC_GPRS)
MU_CFLAGS += -isystem $(LLVM_MUON)/include/c++/v1
HOST_CXXFLAGS += $(PC_DEFS) -O2

# PC_NODES, the preset and the defines change no source file, so stamp them.
PC_STAMP := .pc_nodes.stamp
PC_STAMP_TEXT := PC_NODES=$(PC_NODES) PRESET=$(PRESET) HASH=$(MU_ADDR_HASH) HASHUNIT=$(MU_ADDR_HASH_UNIT) $(PC_DEFS) GPRS=$(PC_GPRS)
$(shell printf '%s\n' "$(PC_STAMP_TEXT)" | cmp -s - $(PC_STAMP) || printf '%s\n' "$(PC_STAMP_TEXT)" > $(PC_STAMP))

.PHONY: data binaries clean-generated
binaries: $(BINARIES)
data: generated/nodes.h generated/iters.h

generated/nodes.h generated/iters.h &: gen_data.py $(PC_STAMP)
	$(PYTHON) gen_data.py --nodes $(PC_NODES)

kernel.mu.o: generated/nodes.h generated/iters.h pointerchase.h $(PC_STAMP)
host.host.o: generated/iters.h pointerchase.h $(PC_STAMP)
$(SOC_TARGETS) $(patsubst %.elf,%.hashed.elf,$(RADIANCE_TARGETS)): $(PC_STAMP)

clean: clean-generated
clean-generated:
	rm -f $(PC_STAMP)
	rm -rf generated
