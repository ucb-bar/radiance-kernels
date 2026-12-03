# presets.mk -- the hardware presets of the HPC kernels: what bitstream an ELF is built for.
#
# A preset fixes everything about the build that is a property of the bitstream rather than a
# choice the kernel makes: the cluster count, whether the cluster L1 is incoherent (and how many
# banks it has), and whether and how the GPU address hash scrambles memory.  hpc.mk includes this
# file BEFORE ../../common.mk, because common.mk reads MU_ADDR_HASH while it parses (to pick the
# fused input and to add the .radiance_addr_hash section); set any later and it would do nothing.
#
# hpc_presets.py carries the same table for the data generators; test_hpc_presets.py checks that
# the two agree.
ifndef HPC_PRESETS_MK_INCLUDED
HPC_PRESETS_MK_INCLUDED := 1

PRESET ?= 2sm_ddr3_v2

HPC_PRESETS := 1sm_pipe 2sm_pipe 4sm_pipe 2sm_ddr3 2sm_hbm \
               2sm_ddr3_v2 2sm_hbm_v2 2sm_ddr3_v3 2sm_hbm_v3 \
               2sm_hbm_v3_deepmem

ifeq ($(filter $(PRESET),$(HPC_PRESETS)),)
$(error PRESET=$(PRESET) is not one of: $(HPC_PRESETS))
endif

HPC_CLUSTERS_1sm_pipe    := 1
HPC_CLUSTERS_2sm_pipe    := 2
HPC_CLUSTERS_4sm_pipe    := 4
HPC_CLUSTERS_2sm_ddr3    := 2
HPC_CLUSTERS_2sm_hbm     := 2
HPC_CLUSTERS_2sm_ddr3_v2 := 2
HPC_CLUSTERS_2sm_hbm_v2  := 2
HPC_CLUSTERS_2sm_ddr3_v3 := 2
HPC_CLUSTERS_2sm_hbm_v3  := 2
HPC_CLUSTERS_2sm_hbm_v3_deepmem := 2

# The v3 cluster L1 is incoherent and 4-banked (radiance L1IncoherentKey, L1BanksKey); a kernel
# there publishes results with mu_l1_flush.  0 means a coherent L1 and no flush.
HPC_L1_BANKS_2sm_ddr3_v3 := 4
HPC_L1_BANKS_2sm_hbm_v3  := 4
HPC_L1_BANKS_2sm_hbm_v3_deepmem := 4

# The v3 bitstreams hash GPU memory over their DRAM channels (radiance WithGPUAddressHash) with a
# 64-byte granule, the GPU L2 line -- the same contract as kernels/nightly/nightly.mk's V3=1.  The
# fused image must be scrambled to match: an unscrambled image on a hashing bitstream puts every
# GPU load on the wrong channel, and the kernel never starts.  The granule and the flag go
# together; common.mk's defaults (32, 0) are right for the earlier presets.
HPC_ADDR_HASH_2sm_ddr3_v3 := 1
HPC_ADDR_HASH_2sm_hbm_v3  := 1
HPC_ADDR_HASH_2sm_hbm_v3_deepmem := 1
HPC_ADDR_HASH_UNIT_2sm_ddr3_v3 := 64
HPC_ADDR_HASH_UNIT_2sm_hbm_v3  := 64
HPC_ADDR_HASH_UNIT_2sm_hbm_v3_deepmem := 64

HPC_CLUSTERS := $(HPC_CLUSTERS_$(PRESET))
HPC_L1_BANKS := $(or $(HPC_L1_BANKS_$(PRESET)),0)
MU_ADDR_HASH_UNIT := $(or $(HPC_ADDR_HASH_UNIT_$(PRESET)),32)
MU_ADDR_HASH := $(or $(HPC_ADDR_HASH_$(PRESET)),0)

endif
