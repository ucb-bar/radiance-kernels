// gemmld_mg: llama_e2e's best decode weight-GEMM path (FPGA session: LL_MANAGED + LL_CMD_ELIDE + no READY poll,
// TN = 128) on a qkv-like slice: M = 16, TK = 256, TN = 128, per cluster GEMMLD_TPC n-tiles x GEMMLD_KS k-steps.
// Phases (cluster thread 0): A = nothing (stamp only), B = gemm cold, C = gemm again on another copy (warm code).
#pragma once
#ifndef GEMMLD_KS
#define GEMMLD_KS 16u
#endif
#define GEMMLD_TPC 2u
#define GEMMLD_TM 16u
#define GEMMLD_TK 256u
#define GEMMLD_TN 128u
#define GEMMLD_NT (2u * GEMMLD_TPC)            // n-tiles, split over the 2 clusters
#define GEMMLD_N (GEMMLD_NT * GEMMLD_TN)
#define GEMMLD_COPY(c) (0x30000000u + (c) * 0x01000000u)
#define GEMMLD_W(c)   (GEMMLD_COPY(c))                  // [KS][NT][TK][TN], pre-tiled
#define GEMMLD_WSC(c) (GEMMLD_COPY(c) + 0x00400000u)    // [NT][KS][TK*TN/32]
#define GEMMLD_A(c)   (GEMMLD_COPY(c) + 0x00600000u)    // [KS][TM][TK]
#define GEMMLD_ASC(c) (GEMMLD_COPY(c) + 0x00700000u)
#define GEMMLD_C(c)   (GEMMLD_COPY(c) + 0x00800000u)
// bytes per cluster per GEMM phase (weights + activations; scales separately)
#define GEMMLD_RAW_BYTES (GEMMLD_TPC * GEMMLD_KS * (GEMMLD_TK * GEMMLD_TN + GEMMLD_TM * GEMMLD_TK))
#define GEMMLD_SC_BYTES (GEMMLD_TPC * GEMMLD_KS * (GEMMLD_TK * GEMMLD_TN / 32 + GEMMLD_TM * GEMMLD_TK / 32))
#define GEMMLD_A0 0
#define GEMMLD_A1 1
#define GEMMLD_B1 2
#define GEMMLD_C1 3
