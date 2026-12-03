# hpc.mk -- build rules for the HPC kernels (kernels/hpc/<kernel>).
#
# A kernel Makefile names its sources and its generator's arguments, then includes this file:
#
#   PROJECT       = stream
#   MU_SRCS       = kernel.cpp
#   HPC_ILP_MACRO = STREAM_ILP                # the kernel's unroll macro
#   HPC_ILPS      = 2 4 8 16                  # -> kernel_ilp2 ... kernel_ilp16
#   HOST_SRCS     = host.cpp
#   HPC_GEN_smoke = --elements 256          # gen_data.py arguments, per HPC_SIZE
#   HPC_GEN_bench = --elements 2097152
#   include ../hpc.mk
#
# kernel.cpp is the baseline device ELF. kernel_ilpN is the same source built with
# -D$(HPC_ILP_MACRO)=N, and a kernel adds other variants the way common.mk does (MU_VARIANTS += name,
# name.mu.o: MU_CFLAGS += -D...); no variant has a source file of its own. Every ELF gets its
# own host object: the host prefills and checks memory at addresses taken from that ELF's symbol
# table (generated/symbols-<variant>.h), and a variant's code size moves its data. A kernel lists
# those arrays in HPC_SYMBOLS (`symbol` -> SYMBOL_ADDR, or MACRO=symbol), or, when the choice
# depends on the generated config, provides an emit_symbols.py (see hpc_symbols.py).
#
# Build axes, all independent:
#
#   PRESET=<name>      the bitstream (presets.mk): cluster count, L1 mode, address hash
#   OCC=<warps>        warps per core (1, 2, 4, 8); caps the allocatable registers to 256/OCC
#   HPC_SIZE=<size>    smoke (default): a tiny working set that fits in the cluster L1
#                      bench: several MB, so that every access is a DRAM fill
#   HPC_GEN_EXTRA=...  extra gen_data.py arguments (e.g. an ownership policy)
#   HPC_DATA_SKEW=<B>  pad array k of the generated data by k*B bytes (apply_data_skew.py), for
#                      the kernels that set HPC_SKEWABLE; 0 (default) leaves the layout alone
#
#   make PRESET=2sm_hbm_v3_deepmem OCC=8 HPC_SIZE=bench binaries
#   make print-preset
#
# Optional per-kernel settings: HPC_MU_CFLAGS / HPC_HOST_CXXFLAGS (extra flags), HPC_GENERATED
# (every file gen_data.py writes besides data.S and generated/config.h), HPC_GEN_DEPS (inputs of
# gen_data.py), HPC_SKEWABLE := 1, HPC_GEN_ARGS (replaces the default --preset/--warps-per-core).

HPC_DIR := $(realpath $(dir $(lastword $(MAKEFILE_LIST))))
RK_ROOT := $(realpath $(HPC_DIR)/../..)

# Before common.mk: it sets MU_ADDR_HASH, which common.mk reads while parsing.
include $(HPC_DIR)/presets.mk

# common.mk finds these relative to a kernels/<kernel> directory; these kernels sit one deeper.
RADIANCE_LIB_PATH ?= $(RK_ROOT)/lib
GEMMINI_SW_PATH ?= $(RK_ROOT)/lib/mxgemmini
SOC_DIR ?= $(RK_ROOT)/soc
LLVM_MUON ?= $(RK_ROOT)/llvm/llvm-muon

MU_BIN_OBJS += data.mu.o
# Unrolled variants: kernel_ilp<n> is kernel.cpp built with -D$(HPC_ILP_MACRO)=<n>.
$(foreach n,$(HPC_ILPS),$(eval MU_VARIANTS += kernel_ilp$(n))$(eval kernel_ilp$(n).mu.o: MU_CFLAGS += -D$(HPC_ILP_MACRO)=$(n)))
$(addsuffix .mu.o,$(MU_VARIANTS)): kernel.cpp

include $(RK_ROOT)/kernels/common.mk

# End-of-kernel protocol (lib/include/nightly/README.md): END is published only after every warp's
# store queue is retired and L0d and L1 are drained, one fence at a time, and the device then spins
# until the host resets it.  Every recorded cycle count assumes these values.
HPC_ROBUST_GMEM_END         ?= 1
HPC_ROBUST_SPIN_UNTIL_RESET ?= 1
HPC_ROBUST_SERIAL_FENCE     ?= 1
HPC_ROBUST_POST_SPIN        ?= 20000

# Register budget.  Muon's renamer allocates a physical register on a warp's first write of an
# architectural register and never frees it, and a core has 256, so warps_per_core *
# registers_per_warp must stay <= 256.  Same rule as kernels/nightly/nightly.mk.
OCC ?= 4
HPC_GPRS := $(if $(filter 1 2,$(OCC)),128,$(if $(filter 3 4,$(OCC)),64,32))

HPC_SIZE ?= smoke
HPC_SIZES := smoke bench
ifeq ($(filter $(HPC_SIZE),$(HPC_SIZES)),)
$(error HPC_SIZE=$(HPC_SIZE) is not one of: $(HPC_SIZES))
endif

HPC_DATA_SKEW ?= 0
ifneq ($(HPC_DATA_SKEW),0)
ifneq ($(HPC_SKEWABLE),1)
$(error HPC_DATA_SKEW is not supported by this kernel)
endif
endif

HPC_DEFS := \
  -DNIGHTLY_CLUSTERS=$(HPC_CLUSTERS) \
  -DNIGHTLY_OCC=$(OCC) \
  -DMU_L1_BANKS=$(HPC_L1_BANKS) \
  -DNIGHTLY_ROBUST_GMEM_END=$(HPC_ROBUST_GMEM_END) \
  -DNIGHTLY_ROBUST_SPIN_UNTIL_RESET=$(HPC_ROBUST_SPIN_UNTIL_RESET) \
  -DNIGHTLY_ROBUST_SERIAL_FENCE=$(HPC_ROBUST_SERIAL_FENCE) \
  -DNIGHTLY_ROBUST_POST_SPIN=$(HPC_ROBUST_POST_SPIN)u \
  -DHPC_PRESET_NAME=\"$(PRESET)\" \
  -DNIGHTLY_INSTRET=1

MU_CFLAGS += $(HPC_DEFS) -mllvm -riscv-max-allocatable-gprs=$(HPC_GPRS)
MU_CFLAGS += -isystem $(LLVM_MUON)/include/c++/v1 -I$(HPC_DIR) $(HPC_MU_CFLAGS)
HOST_CXXFLAGS += $(HPC_DEFS) -O3 -I$(HPC_DIR) $(HPC_HOST_CXXFLAGS) $(EXTRA_HOST_CXXFLAGS)
MU_NM ?= $(LLVM_MUON)/bin/llvm-nm

# ---- stamps ---------------------------------------------------------------------------------
#
# A preset, OCC or size change edits no file, so record the settings in a stamp that the objects
# and the data depend on.  The data needs more than that, because every make invocation (`make
# clean` included) rewrites the stamp while parsing and so can consume a change: generated/config.h
# is also checked directly against the cluster count, and against a size witness that is written
# only in the step that deletes config.h.
$(shell [ -f generated/config.h ] && \
  ! grep -qx "\#define HPC_SM_COUNT $(HPC_CLUSTERS)u" generated/config.h && \
  rm -f generated/config.h)

HPC_SIZE_WITNESS := generated/hpc-size.witness
$(shell [ "$$(cat $(HPC_SIZE_WITNESS) 2>/dev/null)" = "$(HPC_SIZE)" ] || \
  { mkdir -p generated && rm -f generated/config.h && \
    printf '%s\n' "$(HPC_SIZE)" > $(HPC_SIZE_WITNESS); })

HPC_STAMP := .hpc_preset.stamp
HPC_STAMP_TEXT := $(PRESET) OCC=$(OCC) SKEW=$(HPC_DATA_SKEW) HASH=$(MU_ADDR_HASH) HASHUNIT=$(MU_ADDR_HASH_UNIT) GENEXTRA=$(HPC_GEN_EXTRA) SIZE=$(HPC_SIZE) $(HPC_DEFS)
$(shell printf '%s\n' "$(HPC_STAMP_TEXT)" | cmp -s - $(HPC_STAMP) || printf '%s\n' "$(HPC_STAMP_TEXT)" > $(HPC_STAMP))

# The fused ELF's name does not change with the address-hash settings, so stamp those too.
HPC_HASH_STAMP := generated/address-hash.stamp
HPC_HASH_SETTINGS := MU_ADDR_HASH=$(MU_ADDR_HASH) MU_ADDR_HASH_SIZE=$(MU_ADDR_HASH_SIZE) MU_ADDR_HASH_UNIT=$(MU_ADDR_HASH_UNIT) MU_ADDR_HASH_SLICES=$(MU_ADDR_HASH_SLICES)
$(shell mkdir -p generated; printf '%s\n' '$(HPC_HASH_SETTINGS)' | cmp -s - $(HPC_HASH_STAMP) || printf '%s\n' '$(HPC_HASH_SETTINGS)' > $(HPC_HASH_STAMP))

HPC_VARIANTS := $(basename $(MU_SRCS)) $(MU_VARIANTS)
HPC_MU_OBJS := $(addsuffix .mu.o,$(HPC_VARIANTS))
HPC_HEADERS := $(wildcard *.hpp *.h)

$(HPC_MU_OBJS): $(HPC_STAMP) generated/config.h $(HPC_HEADERS)
$(patsubst %.elf,%.hashed.elf,$(RADIANCE_TARGETS)) $(SOC_TARGETS): $(HPC_HASH_STAMP)

# ---- data -----------------------------------------------------------------------------------
#
# gen_data.py writes data.S (the arrays, linked into .data/.bss) and generated/ (config.h, the
# binary blobs data.S includes, and anything the host needs).  It is partitioned for the preset's
# cluster count, so it is regenerated whenever the stamp changes.
HPC_GEN_ARGS ?= --preset $(PRESET) --warps-per-core $(OCC)
HPC_GENERATED ?=
PYTHON ?= python3

.PHONY: data
data: data.S

data.S generated/config.h $(HPC_GENERATED) &: gen_data.py $(HPC_GEN_DEPS) $(HPC_STAMP)
	$(PYTHON) gen_data.py $(HPC_GEN_$(HPC_SIZE)) $(HPC_GEN_EXTRA) $(HPC_GEN_ARGS)
ifeq ($(HPC_SKEWABLE),1)
	$(PYTHON) $(HPC_DIR)/apply_data_skew.py data.S $(HPC_DATA_SKEW)
endif

data.mu.o: data.S generated/config.h $(HPC_GENERATED)
	$(MU_CXX) $(MU_CFLAGS) -x assembler-with-cpp -c $< -o $@

# ---- one host object per variant ------------------------------------------------------------
.SECONDARY: $(addsuffix .hostsym.o,$(HPC_VARIANTS)) \
            $(addprefix generated/symbols-,$(addsuffix .h,$(HPC_VARIANTS)))

HPC_EMIT := $(wildcard emit_symbols.py)
generated/symbols-%.h: %.radiance.elf generated/config.h $(HPC_EMIT) $(HPC_DIR)/hpc_symbols.py Makefile
ifneq ($(HPC_EMIT),)
	$(PYTHON) emit_symbols.py $(MU_NM) $< $@
else
	$(PYTHON) $(HPC_DIR)/hpc_symbols.py $(MU_NM) $< $@ $(PROJECT)_ $(HPC_SYMBOLS)
endif

%.hostsym.o: host.cpp generated/symbols-%.h generated/config.h $(HPC_HEADERS) $(HPC_STAMP) \
             $(HPC_DIR)/hpc_host.h
	$(HOST_CXX) $(HOST_CXXFLAGS) -DRADIANCE_SYMBOLS_H='"generated/symbols-$*.h"' -c host.cpp -o $@

# An explicit (static pattern) rule, so it takes precedence over common.mk's %.soc.elf, which
# links one shared host object into every variant.  The fuse script writes start.o into its
# working directory, so each variant fuses in its own, or parallel links race on that file.
$(SOC_TARGETS): %.soc.elf: %$(SOC_FUSE_INPUT) %.hostsym.o $(SOC_DIR)/fuse_rv32_into_rv64.sh $(SOC_DIR)/start.S
	mkdir -p .fuse/$*
	cd .fuse/$* && RV32_ELF="$(CURDIR)/$<" OUT="$(CURDIR)/$@" \
	RV64_START="$(SOC_DIR)/start.S" RV64_MAIN= \
	RV64_OBJS="$(CURDIR)/$*.hostsym.o" RV64_CFLAGS="$(HOST_CFLAGS)" \
	RV64_LDFLAGS="$(HOST_LDFLAGS)" RV64_LIBS="$(HOST_LIBS)" \
	CC="$(HOST_CC)" LD="$(HOST_LD)" RV64_LINK="$(HOST_LINK)" OBJCOPY="$(HOST_OBJCOPY)" READELF="$(HOST_READELF)" \
	$(SOC_DIR)/fuse_rv32_into_rv64.sh
ifeq ($(MU_ADDR_HASH),1)
	echo "unit=$(MU_ADDR_HASH_UNIT) slices=$(MU_ADDR_HASH_SLICES) size=$(MU_ADDR_HASH_SIZE) gpu_base=0x100000000" > $@.addrhash
	$(HOST_OBJCOPY) --add-section .radiance_addr_hash=$@.addrhash $@
	rm -f $@.addrhash
endif

# ---- convenience ----------------------------------------------------------------------------

# `make` (all) also disassembles every ELF, data sections included, which at HPC_SIZE=bench is
# hundreds of MB of text; `make binaries` stops at the ELFs.
.PHONY: binaries print-preset test clean-generated
binaries: $(BINARIES)

print-preset:
	@echo "preset=$(PRESET) clusters=$(HPC_CLUSTERS) occ=$(OCC) gprs=$(HPC_GPRS) l1_banks=$(HPC_L1_BANKS) addr_hash=$(MU_ADDR_HASH) addr_hash_unit=$(MU_ADDR_HASH_UNIT) size=$(HPC_SIZE)"

# Host-side unit tests of the generator (python3 only, no toolchain).
test:
	@set -e; for t in $(wildcard test_*.py); do $(PYTHON) -m unittest -v $${t%.py}; done

clean: clean-generated
clean-generated:
	rm -rf generated data.S $(HPC_STAMP) *.hostsym.o .fuse
