# gemmld_mgb: the memory traffic of one decode weight GEMM through llama_e2e's gemm() (see gemmld.h).
#   make [DEFS=-DGEMMLD_KS=8]   -> build/{1,2}sm/gemmld.soc.elf
PROJECT   = gemmld
MU_SRCS   = kernel.cpp
HOST_SRCS = host.cpp
DEPS      = gemmld.h
OCC       = 4
include ../nightly.mk
