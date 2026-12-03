// gemmld_mg kernel (see gemmld.h).  gemm() = the FPGA session's llama_e2e LL_MANAGED + LL_CMD_ELIDE path, verbatim
// apart from the descriptor plumbing; no NIGHTLY_MX_WAIT_READY (LL_NO_WAIT_READY=1).
#include <nightly/device.h>
#define NIGHTLY_MX_RETIRE
#define NIGHTLY_MX_LOOPS_SMEM (8000u * 16u)
#include <nightly/mx.h>
#include "gemmld.h"
#ifndef LL_CMD_ELIDE
#define LL_CMD_ELIDE 1
#endif
constexpr uint32_t NC = NIGHTLY_CLUSTERS;

static uint32_t acc_parity_cl[NC * 16] __attribute__((aligned(64)));
static inline uint32_t &acc_par(uint32_t tb) { return acc_parity_cl[tb * 16]; }

struct GemmDesc {
  uint32_t a, asc, a_bs, asc_bs, b, bsc, b_bs, bsc_bs, c, c_bs, c_rs, c_ms, batch, MT, NT, KS, TM, TK;
  uint32_t TN, VR;
};

__attribute__((always_inline)) static inline void gemm_mvout(const GemmDesc &q, uint32_t t, uint32_t half) {
  // verbatim from the FPGA session's kernel.cpp; always_inline matters: out of line, q is read through a pointer to
  // gemm()'s (per-thread, word-strided) stack with lw.global and comes back as garbage (TN = 0, TM -> endless loop)
  const uint32_t nt = t % q.NT, mt = (t / q.NT) % q.MT, bt = t / (q.NT * q.MT);
  const uint64_t base = mx::host_addr(q.c + bt * q.c_bs + mt * q.c_ms + nt * q.TN * 2);
  const uint32_t JG = q.TN / 64;
  for (uint32_t i = 0; i < q.TM / 16; i++) {
    const uint32_t rows = q.VR == 0 || q.VR >= 16 * (i + 1) ? 16u : q.VR > 16 * i ? q.VR - 16 * i : 0u;
    if (rows == 0) break;
    for (uint32_t jg = 0; jg < JG; jg++) {
      const uint64_t d = base + (uint64_t)i * 16 * q.c_rs + jg * 128;
      const uint32_t r = half * mx::ACC_HALF + (i * JG + jg) * 16;
      mx::mvout_acc(d, r, rows, 16, 0);
      mx::mvout_acc(d + 64, r, rows, 16, 1);
    }
  }
}

__attribute__((noinline)) static void gemm(const volatile uint32_t *d, uint32_t tb) {
  GemmDesc q;
  q.a = d[2]; q.asc = d[3]; q.a_bs = d[4]; q.asc_bs = d[5]; q.b = d[6]; q.bsc = d[7]; q.b_bs = d[8];
  q.bsc_bs = d[9]; q.c = d[10]; q.c_bs = d[11]; q.c_rs = d[12]; q.c_ms = d[13]; q.batch = d[14];
  q.MT = d[15]; q.NT = d[16]; q.KS = d[17]; q.TM = d[18]; q.TK = d[19]; q.TN = d[30] ? d[30] : GEMMLD_TN; q.VR = d[28];
  uint32_t &acc_parity = acc_par(tb);
  const uint32_t total = q.batch * q.MT * q.NT;
  const uint32_t t0 = total * tb / NC, t1 = total * (tb + 1) / NC;
  if (t0 == t1) return;
  const uint32_t I = q.TM / 16, J = q.TN / 16, KT = q.TK / 16;
  const uint32_t A_ROWS = q.TM * q.TK / 16, B_ROWS = q.TK * q.TN / 16;
  mx::config_ld(q.TK, 0); mx::config_ld(q.TN, 1); mx::config_st(q.c_rs);
  const uint32_t G = (t1 - t0) * q.KS, NB = 2;
  auto tile_tail = [&](uint32_t g, uint32_t s) {
    if (s == 0 && g > 0) { const uint32_t t = t0 + g / q.KS - 1; gemm_mvout(q, t, (acc_parity + (t - t0)) & 1u); }
  };
  for (uint32_t g = 0, buf = 0; g < G; g++, buf ^= 1u) {
    const uint32_t s = g % q.KS; const bool last = s == q.KS - 1;
    const uint32_t t = t0 + g / q.KS, nt = t % q.NT, mt = (t / q.NT) % q.MT, bt = t / (q.NT * q.MT);
    const uint32_t asc_step = q.TM * q.TK / 32, bsc_step = q.TK * q.TN / 32;
    const uint64_t a_h  = mx::host_addr(q.a + bt * q.a_bs + (mt * q.KS + s) * q.TM * q.TK);
    const uint64_t b_h  = mx::host_addr(q.b + bt * q.b_bs + (s * q.NT + nt) * q.TK * q.TN);
    const uint64_t as_h = mx::host_addr(q.asc + bt * q.asc_bs + (mt * q.KS + s) * asc_step);
    const uint64_t bs_h = mx::host_addr(q.bsc + bt * q.bsc_bs + (nt * q.KS + s) * bsc_step);
    const bool full_cfg = !LL_CMD_ELIDE || g < 2;
    if (full_cfg) {
      mx::set_ab_dram(a_h, b_h, q.TK, q.TN);
      mx::loop_scales(as_h, bs_h, q.TM, q.TN);
      mx::loop_ws_spad(I, J, KT, buf * A_ROWS, 2048u + (buf + 1) * B_ROWS /* B END row: buf0 rows 2048-4095 (bank 1), buf1 4096-6143 (bank 2); A stays in bank 0 */, 0, s > 0, last,
                       {false, false, true, false, true});
    } else {
      mx::cmd(mx::LOOP_WS_CONFIG_ADDRS_AB, a_h, b_h);
      mx::cmd(mx::LOOP_WS_CONFIG_SCALES, as_h, bs_h);
      mx::cmd(mx::LOOP_WS, (uint64_t)(s > 0),
              (1ull << 9) | ((uint64_t)last << 8) | mx::skip_bits({false, false, true, false, true}));
      mx::st32(NIGHTLY_MX_LOOPS_SMEM, mx::ld32(NIGHTLY_MX_LOOPS_SMEM) + 1);
    }
    tile_tail(g, s);
  }
  gemm_mvout(q, t1 - 1, (acc_parity + (t1 - 1 - t0)) & 1u);
  mx::fence();
  acc_parity ^= (t1 - t0) & 1u;
}

static uint32_t desc[2][32] __attribute__((aligned(64)));

static void fill_desc(uint32_t *d, uint32_t c) {
  for (uint32_t i = 0; i < 32; i++) d[i] = 0;
  d[2] = GEMMLD_A(c); d[3] = GEMMLD_ASC(c); d[6] = GEMMLD_W(c); d[7] = GEMMLD_WSC(c);
  d[10] = GEMMLD_C(c); d[12] = GEMMLD_N * 2; d[13] = GEMMLD_TM * GEMMLD_N * 2;
  d[14] = 1; d[15] = 1; d[16] = GEMMLD_NT; d[17] = GEMMLD_KS; d[18] = GEMMLD_TM; d[19] = GEMMLD_TK;
  d[28] = 0; d[30] = GEMMLD_TN;
}

static void entry(void *, uint32_t tid, uint32_t tpb, uint32_t tb) {
  const uint32_t warps = tpb / MU_NUM_THREADS;
  if (tid == 0) {
    mx::loops_reset(); mx::flush_tlb(); mx::lut_disable(); mx::config_ex(mx::FP8, mx::FP8, mx::BF16);
    fill_desc(desc[0], 1); fill_desc(desc[1], 2);
    nightly_phase(GEMMLD_A0);
    nightly_phase(GEMMLD_A1);
    gemm(desc[0], tb);
    nightly_phase(GEMMLD_B1);
    gemm(desc[1], tb);
    nightly_phase(GEMMLD_C1);
  } else asm volatile("nop");
  mu_barrier(1, warps);
  nightly_kernel_end(tid, tpb);
}

int main() { return nightly_main(entry, nullptr); }
