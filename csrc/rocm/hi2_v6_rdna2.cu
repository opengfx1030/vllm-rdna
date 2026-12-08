// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// HI2 v6.0 (hi2v6) RDNA2 (gfx1030) kernels.
//
// Design:
//   * Uniform-codec tensors (16x16 tiles, 33 normative codecs 0..32) are
//     repacked once at load time into coalesced SoA layout:
//       codes_soa[slice, n_rt, n_words, n_kt]  (int32)
//     so 64-thread CTAs achieve 100% coalesced 128B HBM2 loads with zero LDS
//     lookup tables and zero register spills on the primary codecs.
//   * All-plain8 dense tensors use the existing W8A8 prequant sdot4 GEMM.
//   * Non-plain8 dense and MoE stages use:
//       - Zero-LDS Wave32 / half-wave / 2-wave decode GEMV (split-K / multi-rt)
//       - BM=32 x BN=64 (4 rt) x BK=256 (16 kt) LDS-tiled prefill GEMM
//       - General per-tile 33-codec fallback when uniform_cid < 0 (mixed-codec)
//   * MoE fused pipeline reuses hi2_moe_transform_i8_rdna2,
//     hi2_moe_swiglu_transform_i8_rdna2, and hi2_moe_reduce_rdna2.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

#include "ops.h"

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__V6_RDNA2__
#endif

namespace vllm {
namespace hi2v6 {

constexpr int kTileH = 16;
constexpr int kTileW = 16;

#if defined(__HIP__V6_RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

struct V6CodeMeta {
  int n_words;
  int ks_c;
  int f_bits;
  int fam;
  int delta;
  int cb_pct;
};

__device__ __forceinline__ V6CodeMeta get_code_meta(int cid) {
  // Exact mirror of _CODE_DEFS in hi2_v6_utils.py (33 normative codecs 0..32).
  switch (cid) {
    case 0:
      return {12, 6, 0, 0, 0, 100};  // u24_tri_k1p5
    case 1:
      return {16, 8, 0, 0, 0, 100};  // u24_tri_k2
    case 2:
      return {20, 10, 0, 0, 0, 100};  // u24_tri_k2p5
    case 3:
      return {20, 6, 1, 0, 4, 100};  // u24_tri_f1_k2p5
    case 4:
      return {20, 6, 1, 0, 6, 100};  // u24_tri_f1_k2p5_d6
    case 5:
      return {22, 7, 1, 0, 4, 100};  // u24_tri_f1_k2p75_d4
    case 6:
      return {24, 8, 1, 0, 3, 100};  // u24_tri_f1_k3_d3
    case 7:
      return {24, 8, 1, 0, 6, 100};  // u24_tri_f1_k3
    case 8:
      return {24, 12, 0, 0, 0, 100};  // u24_tri_k3
    case 9:
      return {32, 8, 2, 0, 2, 100};  // u24_tri_f2_k4_d2
    case 10:
      return {34, 9, 2, 0, 2, 100};  // u24_tri_f2_k4p25_d2
    case 11:
      return {28, 6, 2, 1, 3, 100};  // u24_ih4s_k3p5_d3
    case 12:
      return {28, 6, 2, 1, 4, 100};  // u24_ih4s_k3p5
    case 13:
      return {32, 8, 2, 2, 4, 100};  // u24_q2z_k4
    case 14:
      return {16, 8, 0, 3, 0, 100};  // u24_p3sum_k2
    case 15:
      return {22, 7, 1, 3, 16, 100};  // u24_p3sum_k2p75
    case 16:
      return {24, 8, 1, 3, 20, 100};  // u24_p3sum_k3
    case 17:
      return {26, 9, 1, 3, 16, 100};  // u24_p3sum_k3p25
    case 18:
      return {30, 7, 2, 3, 10, 100};  // u24_p3sum_k3p75
    case 19:
      return {24, 8, 1, 4, 20, 100};  // u24_p4sum_k3
    case 20:
      return {26, 9, 1, 4, 16, 100};  // u24_p4sum_k3p25
    case 21:
      return {34, 9, 2, 4, 10, 100};  // u24_p4sum_k4p25
    case 22:
      return {48, 0, 0, 5, 0, 100};  // plain6
    case 23:
      return {64, 0, 0, 6, 0, 100};  // plain8
    case 24:
      return {40, 8, 3, 3, 6, 100};  // u24_p3sum_f3
    case 25:
      return {40, 8, 3, 4, 8, 100};  // u24_p4sum_f3
    case 26:
      return {42, 9, 3, 3, 6, 125};  // u24_p3sum_f3_k5p25
    case 27:
      return {42, 9, 3, 4, 8, 100};  // u24_p4sum_f3_k5p25
    case 28:
      return {48, 8, 4, 3, 3, 100};  // u24_p3sum_f4
    case 29:
      return {48, 8, 4, 4, 4, 100};  // u24_p4sum_f4
    case 30:
      return {56, 8, 5, 3, 2, 150};  // u24_p3sum_f5
    case 31:
      return {56, 8, 5, 4, 2, 100};  // u24_p4sum_f5
    case 32:
      return {56, 0, 0, 7, 0, 100};  // plain7
    default:
      return {64, 0, 0, 6, 0, 100};
  }
}

static constexpr uint32_t kU24K0[4] = {0x9C08B7u, 0x21C301u, 0xBE79B1u,
                                       0x93FDEDu};
static constexpr uint32_t kU24K1[4] = {0xA3BAE7u, 0x541CA5u, 0x64AA37u,
                                       0xB0A0D3u};

static constexpr uint32_t kP3A_100_W0 = 0x3D362C1Au;
static constexpr uint32_t kP3A_100_W1 = 0x66544A43u;
static constexpr uint32_t kP3B_100_W0 = 0x3F3B352Bu;
static constexpr uint32_t kP3B_100_W1 = 0x554B4541u;

static constexpr uint32_t kP3A_125_W0 = 0x3C342710u;
static constexpr uint32_t kP3A_125_W1 = 0x70594C44u;
static constexpr uint32_t kP3B_125_W0 = 0x3F3A3226u;
static constexpr uint32_t kP3B_125_W1 = 0x5A4E4641u;

static constexpr uint32_t kP3A_150_W0 = 0x3C312207u;
static constexpr uint32_t kP3A_150_W1 = 0x795E4F44u;
static constexpr uint32_t kP3B_150_W0 = 0x3E383020u;
static constexpr uint32_t kP3B_150_W1 = 0x60504842u;

static constexpr uint32_t kP4A_W0 = 0x2922180Au;
static constexpr uint32_t kP4A_W1 = 0x3E39342Fu;
static constexpr uint32_t kP4A_W2 = 0x514C4742u;
static constexpr uint32_t kP4A_W3 = 0x76685E57u;
static constexpr uint32_t kP4B_W0 = 0x36322E26u;
static constexpr uint32_t kP4B_W1 = 0x3F3D3B39u;
static constexpr uint32_t kP4B_W2 = 0x47454341u;
static constexpr uint32_t kP4B_W3 = 0x5A524E4Au;

static constexpr int8_t kCb4A_Vals[16] = {-54, -40, -30, -23, -17, -12, -7, -2,
                                          2,   7,   12,  17,  23,  30,  40, 54};
static constexpr int8_t kCb4B_Vals[16] = {-26, -18, -14, -10, -7, -5, -3, -1,
                                          1,   3,   5,   7,   10, 14, 18, 26};

template <int CID>
struct CodeCfg;

template <>
struct CodeCfg<1> {
  static constexpr int NWORDS = 16, KSC = 8, FBITS = 0, FAM = 0, DELTA = 0,
                       CBPCT = 100;
};
template <>
struct CodeCfg<6> {
  static constexpr int NWORDS = 24, KSC = 8, FBITS = 1, FAM = 0, DELTA = 3,
                       CBPCT = 100;
};
template <>
struct CodeCfg<7> {
  static constexpr int NWORDS = 24, KSC = 8, FBITS = 1, FAM = 0, DELTA = 6,
                       CBPCT = 100;
};
template <>
struct CodeCfg<9> {
  static constexpr int NWORDS = 32, KSC = 8, FBITS = 2, FAM = 0, DELTA = 2,
                       CBPCT = 100;
};
template <>
struct CodeCfg<10> {
  static constexpr int NWORDS = 34, KSC = 9, FBITS = 2, FAM = 0, DELTA = 2,
                       CBPCT = 100;
};
template <>
struct CodeCfg<11> {
  static constexpr int NWORDS = 28, KSC = 6, FBITS = 2, FAM = 1, DELTA = 3,
                       CBPCT = 100;
};
template <>
struct CodeCfg<12> {
  static constexpr int NWORDS = 28, KSC = 6, FBITS = 2, FAM = 1, DELTA = 4,
                       CBPCT = 100;
};
template <>
struct CodeCfg<13> {
  static constexpr int NWORDS = 32, KSC = 8, FBITS = 2, FAM = 2, DELTA = 4,
                       CBPCT = 100;
};
template <>
struct CodeCfg<14> {
  static constexpr int NWORDS = 16, KSC = 8, FBITS = 0, FAM = 3, DELTA = 0,
                       CBPCT = 100;
};
template <>
struct CodeCfg<16> {
  static constexpr int NWORDS = 24, KSC = 8, FBITS = 1, FAM = 3, DELTA = 20,
                       CBPCT = 100;
};
template <>
struct CodeCfg<18> {
  static constexpr int NWORDS = 30, KSC = 7, FBITS = 2, FAM = 3, DELTA = 10,
                       CBPCT = 100;
};
template <>
struct CodeCfg<19> {
  static constexpr int NWORDS = 24, KSC = 8, FBITS = 1, FAM = 4, DELTA = 20,
                       CBPCT = 100;
};
template <>
struct CodeCfg<21> {
  static constexpr int NWORDS = 34, KSC = 9, FBITS = 2, FAM = 4, DELTA = 10,
                       CBPCT = 100;
};
template <>
struct CodeCfg<22> {
  static constexpr int NWORDS = 48, KSC = 0, FBITS = 0, FAM = 5, DELTA = 0,
                       CBPCT = 100;
};
template <>
struct CodeCfg<23> {
  static constexpr int NWORDS = 64, KSC = 0, FBITS = 0, FAM = 6, DELTA = 0,
                       CBPCT = 100;
};
template <>
struct CodeCfg<24> {
  static constexpr int NWORDS = 40, KSC = 8, FBITS = 3, FAM = 3, DELTA = 6,
                       CBPCT = 100;
};
template <>
struct CodeCfg<25> {
  static constexpr int NWORDS = 40, KSC = 8, FBITS = 3, FAM = 4, DELTA = 8,
                       CBPCT = 100;
};
template <>
struct CodeCfg<28> {
  static constexpr int NWORDS = 48, KSC = 8, FBITS = 4, FAM = 3, DELTA = 3,
                       CBPCT = 100;
};
template <>
struct CodeCfg<29> {
  static constexpr int NWORDS = 48, KSC = 8, FBITS = 4, FAM = 4, DELTA = 4,
                       CBPCT = 100;
};
template <>
struct CodeCfg<30> {
  static constexpr int NWORDS = 56, KSC = 8, FBITS = 5, FAM = 3, DELTA = 2,
                       CBPCT = 150;
};
template <>
struct CodeCfg<31> {
  static constexpr int NWORDS = 56, KSC = 8, FBITS = 5, FAM = 4, DELTA = 2,
                       CBPCT = 100;
};
template <>
struct CodeCfg<32> {
  static constexpr int NWORDS = 56, KSC = 0, FBITS = 0, FAM = 7, DELTA = 0,
                       CBPCT = 100;
};

__device__ __forceinline__ int32_t sdot4_acc(uint32_t q, uint32_t a,
                                             int32_t c) {
  return __builtin_amdgcn_sdot4(static_cast<int32_t>(q),
                                static_cast<int32_t>(a), c, false);
}

__device__ __forceinline__ uint32_t swar_mux4(uint32_t lo, uint32_t hi,
                                              uint32_t sel) {
  uint32_t b = (sel >> 3) & 0x01010101u;
  uint32_t x = (b << 4) - b;
  uint32_t mask = (x << 4) + x;
  return lo ^ ((lo ^ hi) & mask);
}

// Fast template SoA decoder for standard codebooks (no custom cb3 override).
template <int FAM, int FBITS, int DELTA, int CBPCT, int PHASE>
__device__ __forceinline__ uint32_t decode_u24_step_fast(uint32_t x_win,
                                                         uint32_t fw) {
  uint32_t a = __umul24(x_win, kU24K0[PHASE]);
  if constexpr (FAM == 0) {
    uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
    uint32_t lo = a & 0x0F0F0F0Fu;
    if constexpr (FBITS == 0) {
      return (((hi | 0x80808080u) - lo) ^ 0x80808080u);
    } else {
      constexpr uint32_t sym = (1u << FBITS) - 1u;
      constexpr uint32_t kBias =
          0x80808080u - uint32_t(DELTA * sym) * 0x01010101u;
      uint32_t t = hi + fw * uint32_t(2 * DELTA) + kBias;
      return (t - lo) ^ 0x80808080u;
    }
  } else if constexpr (FAM == 1) {
    uint32_t b = __umul24(x_win, kU24K1[PHASE]);
    uint32_t pos = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
    uint32_t neg = (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
    constexpr uint32_t sym = (FBITS > 0) ? ((1u << FBITS) - 1u) : 0u;
    constexpr uint32_t kBias =
        0x80808080u - uint32_t(DELTA * sym) * 0x01010101u;
    uint32_t t = pos + fw * uint32_t(2 * DELTA) + kBias;
    return (t - neg) ^ 0x80808080u;
  } else if constexpr (FAM == 2) {
    uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
    uint32_t r = c + (fw << 2);
    return (((r | 0x80808080u) - 0x15151515u) ^ 0x80808080u);
  } else if constexpr (FAM == 3) {
    constexpr uint32_t a0 = (CBPCT == 125)
                                ? kP3A_125_W0
                                : ((CBPCT == 150) ? kP3A_150_W0 : kP3A_100_W0);
    constexpr uint32_t a1 = (CBPCT == 125)
                                ? kP3A_125_W1
                                : ((CBPCT == 150) ? kP3A_150_W1 : kP3A_100_W1);
    constexpr uint32_t b0 = (CBPCT == 125)
                                ? kP3B_125_W0
                                : ((CBPCT == 150) ? kP3B_150_W0 : kP3B_100_W0);
    constexpr uint32_t b1 = (CBPCT == 125)
                                ? kP3B_125_W1
                                : ((CBPCT == 150) ? kP3B_150_W1 : kP3B_100_W1);
    uint32_t pa = __builtin_amdgcn_perm(a1, a0, (a >> 5) & 0x07070707u);
    uint32_t pb = __builtin_amdgcn_perm(b1, b0, (a >> 1) & 0x07070707u);
    uint32_t sum_b128 = pa + pb;
    if constexpr (FBITS == 0) {
      return sum_b128 ^ 0x80808080u;
    } else if constexpr (FBITS < 3) {
      constexpr uint32_t sym = (1u << FBITS) - 1u;
      return (sum_b128 + fw * uint32_t(2 * DELTA) -
              uint32_t(DELTA * sym) * 0x01010101u) ^
             0x80808080u;
    } else {
      constexpr uint32_t bias_asym = 1u << (FBITS - 1);
      return (sum_b128 + fw * uint32_t(DELTA) -
              uint32_t(DELTA * bias_asym) * 0x01010101u) ^
             0x80808080u;
    }
  } else {
    // FAM == 4: zero-LDS SWAR p4sum
    uint32_t sA = (a >> 4) & 0x0F0F0F0Fu;
    uint32_t sA3 = sA & 0x07070707u;
    uint32_t pa = swar_mux4(__builtin_amdgcn_perm(kP4A_W1, kP4A_W0, sA3),
                            __builtin_amdgcn_perm(kP4A_W3, kP4A_W2, sA3), sA);
    uint32_t sB = a & 0x0F0F0F0Fu;
    uint32_t sB3 = sB & 0x07070707u;
    uint32_t pb = swar_mux4(__builtin_amdgcn_perm(kP4B_W1, kP4B_W0, sB3),
                            __builtin_amdgcn_perm(kP4B_W3, kP4B_W2, sB3), sB);
    uint32_t sum_b128 = pa + pb;
    if constexpr (FBITS == 0) {
      return sum_b128 ^ 0x80808080u;
    } else if constexpr (FBITS < 3) {
      constexpr uint32_t sym = (1u << FBITS) - 1u;
      return (sum_b128 + fw * uint32_t(2 * DELTA) -
              uint32_t(DELTA * sym) * 0x01010101u) ^
             0x80808080u;
    } else {
      constexpr uint32_t bias_asym = 1u << (FBITS - 1);
      return (sum_b128 + fw * uint32_t(DELTA) -
              uint32_t(DELTA * bias_asym) * 0x01010101u) ^
             0x80808080u;
    }
  }
}

template <int PHASE>
__device__ __forceinline__ uint32_t decode_u24_cid9_step(uint32_t x_win,
                                                         uint32_t fw) {
  uint32_t a = __umul24(x_win, kU24K0[PHASE]);
  uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
  uint32_t lo = a & 0x0F0F0F0Fu;
  uint32_t fw4;
  if constexpr (PHASE == 0) {
    fw4 = (fw << 2) & 0x0C0C0C0Cu;
  } else if constexpr (PHASE == 1) {
    fw4 = fw & 0x0C0C0C0Cu;
  } else if constexpr (PHASE == 2) {
    fw4 = (fw >> 2) & 0x0C0C0C0Cu;
  } else {
    fw4 = (fw >> 4) & 0x0C0C0C0Cu;
  }
  return ((hi + fw4 + 0x7A7A7A7Au) - lo) ^ 0x80808080u;
}

template <int CID, int PHASE>
__device__ __forceinline__ uint32_t decode_ksc8_step(uint32_t x_win,
                                                     uint32_t fw) {
  if constexpr (CID == 9) {
    return decode_u24_cid9_step<PHASE>(x_win, fw);
  } else {
    constexpr int FBITS = CodeCfg<CID>::FBITS;
    uint32_t fstep = (FBITS == 2) ? ((fw >> (2 * PHASE)) & 0x03030303u) : fw;
    return decode_u24_step_fast<CodeCfg<CID>::FAM, FBITS, CodeCfg<CID>::DELTA,
                                CodeCfg<CID>::CBPCT, PHASE>(x_win, fstep);
  }
}

__device__ __forceinline__ int clamp_i8_127(int v) {
  return (v < -127) ? -127 : ((v > 127) ? 127 : v);
}

// Generic step decoder covering all 33 codecs (0..32) + arbitrary cb3_a/cb3_b
// overrides.
__device__ __forceinline__ uint32_t
decode_u24_step_generic(const V6CodeMeta& meta, uint32_t x_win, uint32_t fw,
                        int phase, const int8_t* cb3_a, const int8_t* cb3_b) {
  uint32_t a = __umul24(x_win, kU24K0[phase]);
  if (meta.fam == 0) {
    uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
    uint32_t lo = a & 0x0F0F0F0Fu;
    uint32_t sym = (meta.f_bits > 0) ? ((1u << meta.f_bits) - 1u) : 0u;
    uint32_t hi_t = hi + fw * uint32_t(2 * meta.delta) + 0x80808080u;
    uint32_t lo_t = lo + uint32_t(meta.delta * sym) * 0x01010101u;
    return (hi_t - lo_t) ^ 0x80808080u;
  }
  if (meta.fam == 1) {
    uint32_t b = __umul24(x_win, kU24K1[phase]);
    uint32_t pos = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
    uint32_t neg = (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
    uint32_t sym = (meta.f_bits > 0) ? ((1u << meta.f_bits) - 1u) : 0u;
    uint32_t hi_t = pos + fw * uint32_t(2 * meta.delta) + 0x80808080u;
    uint32_t lo_t = neg + uint32_t(meta.delta * sym) * 0x01010101u;
    return (hi_t - lo_t) ^ 0x80808080u;
  }
  if (meta.fam == 2) {
    uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
    uint32_t r = c + (fw << 2);
    return (((r | 0x80808080u) - 0x15151515u) ^ 0x80808080u);
  }
  // fam == 3 or 4 with optional arbitrary int8 cb3 override + exact [-127, 127]
  // clamp
  uint32_t out = 0u;
  int fb = meta.f_bits;
  int sym = (fb > 0) ? ((1 << fb) - 1) : 0;
  int bias_asym = (fb >= 3) ? (1 << (fb - 1)) : 0;
  #pragma unroll
  for (int lane = 0; lane < 4; ++lane) {
    uint32_t bk = (a >> (8 * lane)) & 0xFFu;
    int val = 0;
    if (meta.fam == 3) {
      int ia = static_cast<int>((bk >> 5) & 7u);
      int ib = static_cast<int>((bk >> 1) & 7u);
      if (cb3_a != nullptr) {
        val += static_cast<int>(cb3_a[ia]);
      } else {
        uint32_t w =
            (ia < 4)
                ? ((meta.cb_pct == 125)
                       ? kP3A_125_W0
                       : ((meta.cb_pct == 150) ? kP3A_150_W0 : kP3A_100_W0))
                : ((meta.cb_pct == 125)
                       ? kP3A_125_W1
                       : ((meta.cb_pct == 150) ? kP3A_150_W1 : kP3A_100_W1));
        val += static_cast<int>((w >> (8 * (ia & 3))) & 0xFFu) - 64;
      }
      if (cb3_b != nullptr) {
        val += static_cast<int>(cb3_b[ib]);
      } else {
        uint32_t w =
            (ib < 4)
                ? ((meta.cb_pct == 125)
                       ? kP3B_125_W0
                       : ((meta.cb_pct == 150) ? kP3B_150_W0 : kP3B_100_W0))
                : ((meta.cb_pct == 125)
                       ? kP3B_125_W1
                       : ((meta.cb_pct == 150) ? kP3B_150_W1 : kP3B_100_W1));
        val += static_cast<int>((w >> (8 * (ib & 3))) & 0xFFu) - 64;
      }
    } else {
      val = static_cast<int>(kCb4A_Vals[(bk >> 4) & 15u]) +
            static_cast<int>(kCb4B_Vals[bk & 15u]);
    }
    int f_lane = static_cast<int>((fw >> (8 * lane)) & 0xFFu);
    if (fb >= 3) {
      val += meta.delta * (f_lane - bias_asym);
    } else if (fb > 0) {
      val += meta.delta * (2 * f_lane - sym);
    }
    uint8_t b = static_cast<uint8_t>(static_cast<int8_t>(clamp_i8_127(val)));
    out |= static_cast<uint32_t>(b) << (8 * lane);
  }
  return out;
}

template <int NWORDS>
__device__ __forceinline__ uint32_t load_soa_w(
    const uint32_t* __restrict__ codes, int rt, int kt, int n_kt, int w) {
  return codes[(static_cast<size_t>(rt) * NWORDS + w) * n_kt + kt];
}

template <int NWORDS>
__device__ __forceinline__ uint4 load_soa_u4(const uint32_t* __restrict__ codes,
                                             int rt, int kt4, int n_kt,
                                             int word_idx) {
  return *reinterpret_cast<const uint4*>(
      codes + (static_cast<size_t>(rt) * NWORDS + word_idx) * n_kt +
      (kt4 << 2));
}

template <int CID>
__device__ __forceinline__ void decode_ksc8_u4_row(const uint4& prev,
                                                   const uint4& cw,
                                                   const uint4& fw,
                                                   uint32_t (&q)[4][4]) {
  q[0][0] = decode_ksc8_step<CID, 0>((prev.x << 8) | (cw.x >> 24), fw.x);
  q[0][1] = decode_ksc8_step<CID, 1>((prev.x << 16) | (cw.x >> 16), fw.x);
  q[0][2] = decode_ksc8_step<CID, 2>(cw.x >> 8, fw.x);
  q[0][3] = decode_ksc8_step<CID, 3>(cw.x, fw.x);

  q[1][0] = decode_ksc8_step<CID, 0>((prev.y << 8) | (cw.y >> 24), fw.y);
  q[1][1] = decode_ksc8_step<CID, 1>((prev.y << 16) | (cw.y >> 16), fw.y);
  q[1][2] = decode_ksc8_step<CID, 2>(cw.y >> 8, fw.y);
  q[1][3] = decode_ksc8_step<CID, 3>(cw.y, fw.y);

  q[2][0] = decode_ksc8_step<CID, 0>((prev.z << 8) | (cw.z >> 24), fw.z);
  q[2][1] = decode_ksc8_step<CID, 1>((prev.z << 16) | (cw.z >> 16), fw.z);
  q[2][2] = decode_ksc8_step<CID, 2>(cw.z >> 8, fw.z);
  q[2][3] = decode_ksc8_step<CID, 3>(cw.z, fw.z);

  q[3][0] = decode_ksc8_step<CID, 0>((prev.w << 8) | (cw.w >> 24), fw.w);
  q[3][1] = decode_ksc8_step<CID, 1>((prev.w << 16) | (cw.w >> 16), fw.w);
  q[3][2] = decode_ksc8_step<CID, 2>(cw.w >> 8, fw.w);
  q[3][3] = decode_ksc8_step<CID, 3>(cw.w, fw.w);
}

template <int FAM, int DELTA, int CBPCT, int BIT_OFF>
__device__ __forceinline__ void decode_f1_u4_row(const uint4& prev,
                                                 const uint4& cw,
                                                 const uint4& f,
                                                 uint32_t (&q)[4][4]) {
  q[0][0] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 0>(
      (prev.x << 8) | (cw.x >> 24), (f.x >> (BIT_OFF + 0)) & 0x01010101u);
  q[0][1] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 1>(
      (prev.x << 16) | (cw.x >> 16), (f.x >> (BIT_OFF + 1)) & 0x01010101u);
  q[0][2] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 2>(
      cw.x >> 8, (f.x >> (BIT_OFF + 2)) & 0x01010101u);
  q[0][3] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 3>(
      cw.x, (f.x >> (BIT_OFF + 3)) & 0x01010101u);

  q[1][0] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 0>(
      (prev.y << 8) | (cw.y >> 24), (f.y >> (BIT_OFF + 0)) & 0x01010101u);
  q[1][1] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 1>(
      (prev.y << 16) | (cw.y >> 16), (f.y >> (BIT_OFF + 1)) & 0x01010101u);
  q[1][2] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 2>(
      cw.y >> 8, (f.y >> (BIT_OFF + 2)) & 0x01010101u);
  q[1][3] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 3>(
      cw.y, (f.y >> (BIT_OFF + 3)) & 0x01010101u);

  q[2][0] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 0>(
      (prev.z << 8) | (cw.z >> 24), (f.z >> (BIT_OFF + 0)) & 0x01010101u);
  q[2][1] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 1>(
      (prev.z << 16) | (cw.z >> 16), (f.z >> (BIT_OFF + 1)) & 0x01010101u);
  q[2][2] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 2>(
      cw.z >> 8, (f.z >> (BIT_OFF + 2)) & 0x01010101u);
  q[2][3] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 3>(
      cw.z, (f.z >> (BIT_OFF + 3)) & 0x01010101u);

  q[3][0] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 0>(
      (prev.w << 8) | (cw.w >> 24), (f.w >> (BIT_OFF + 0)) & 0x01010101u);
  q[3][1] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 1>(
      (prev.w << 16) | (cw.w >> 16), (f.w >> (BIT_OFF + 1)) & 0x01010101u);
  q[3][2] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 2>(
      cw.w >> 8, (f.w >> (BIT_OFF + 2)) & 0x01010101u);
  q[3][3] = decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 3>(
      cw.w, (f.w >> (BIT_OFF + 3)) & 0x01010101u);
}

// Extract fine word for step t in 0..63 given generic wf pointer.
__device__ __forceinline__ uint32_t extract_fine_word(const uint32_t* wf,
                                                      int fb, int t) {
  if (fb <= 0) return 0u;
  int bit_pos = t * fb;
  int wi = bit_pos >> 3;
  int sb = bit_pos & 7;
  int lo_b = (fb < (8 - sb)) ? fb : (8 - sb);
  uint32_t lo_m = ((1u << lo_b) - 1u) * 0x01010101u;
  uint32_t val = (wf[wi] >> sb) & lo_m;
  if (lo_b < fb) {
    uint32_t hi_m = (((1u << (fb - lo_b)) - 1u) << lo_b) * 0x01010101u;
    val |= (wf[wi + 1] << lo_b) & hi_m;
  }
  return val;
}

// Fast template tile dot product (SoA layout) updating acc[16].
template <int CID>
__device__ __forceinline__ void dot_tile_soa(const uint32_t* __restrict__ codes,
                                             int rt, int kt, int n_kt,
                                             uint32_t x0, uint32_t x1,
                                             uint32_t x2, uint32_t x3,
                                             int32_t (&acc)[16]) {
  constexpr int NWORDS = CodeCfg<CID>::NWORDS;
  constexpr int KSC = CodeCfg<CID>::KSC;
  constexpr int FBITS = CodeCfg<CID>::FBITS;
  constexpr int FAM = CodeCfg<CID>::FAM;
  constexpr int DELTA = CodeCfg<CID>::DELTA;
  constexpr int CBPCT = CodeCfg<CID>::CBPCT;

  if constexpr (FAM == 6) {
  #pragma unroll
    for (int r = 0; r < 16; ++r) {
      acc[r] = sdot4_acc(load_soa_w<NWORDS>(codes, rt, kt, n_kt, 4 * r + 0), x0,
                         acc[r]);
      acc[r] = sdot4_acc(load_soa_w<NWORDS>(codes, rt, kt, n_kt, 4 * r + 1), x1,
                         acc[r]);
      acc[r] = sdot4_acc(load_soa_w<NWORDS>(codes, rt, kt, n_kt, 4 * r + 2), x2,
                         acc[r]);
      acc[r] = sdot4_acc(load_soa_w<NWORDS>(codes, rt, kt, n_kt, 4 * r + 3), x3,
                         acc[r]);
    }
  } else if constexpr (FAM == 5) {
  #pragma unroll
    for (int r = 0; r < 16; ++r) {
      uint32_t w0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 3 * r + 0);
      uint32_t w1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 3 * r + 1);
      uint32_t w2 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 3 * r + 2);
      uint32_t u0 = w0 & 0x3F3F3F3Fu;
      uint32_t u1 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x0F0F0F0Fu) << 2);
      uint32_t u2 = ((w1 >> 4) & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4);
      uint32_t u3 = (w2 >> 2) & 0x3F3F3F3Fu;
      acc[r] = sdot4_acc((((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x0,
                         acc[r]);
      acc[r] = sdot4_acc((((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x1,
                         acc[r]);
      acc[r] = sdot4_acc((((u2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x2,
                         acc[r]);
      acc[r] = sdot4_acc((((u3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x3,
                         acc[r]);
    }
  } else if constexpr (FAM == 7) {
  #pragma unroll
    for (int g = 0; g < 8; ++g) {
      int b = 7 * g;
      uint32_t w0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 0);
      uint32_t w1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 1);
      uint32_t w2 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 2);
      uint32_t w3 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 3);
      uint32_t w4 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 4);
      uint32_t w5 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 5);
      uint32_t w6 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 6);
      int r0 = 2 * g, r1 = 2 * g + 1;
      acc[r0] = sdot4_acc(
          (((w0 & 0x7F7F7F7Fu) | 0x80808080u) - 0x40404040u) ^ 0x80808080u, x0,
          acc[r0]);
      acc[r0] =
          sdot4_acc((((((w0 >> 7) & 0x01010101u) | ((w1 & 0x3F3F3F3Fu) << 1)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x1, acc[r0]);
      acc[r0] =
          sdot4_acc((((((w1 >> 6) & 0x03030303u) | ((w2 & 0x1F1F1F1Fu) << 2)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x2, acc[r0]);
      acc[r0] =
          sdot4_acc((((((w2 >> 5) & 0x07070707u) | ((w3 & 0x0F0F0F0Fu) << 3)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x3, acc[r0]);
      acc[r1] =
          sdot4_acc((((((w3 >> 4) & 0x0F0F0F0Fu) | ((w4 & 0x07070707u) << 4)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x0, acc[r1]);
      acc[r1] =
          sdot4_acc((((((w4 >> 3) & 0x1F1F1F1Fu) | ((w5 & 0x03030303u) << 5)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x1, acc[r1]);
      acc[r1] =
          sdot4_acc((((((w5 >> 2) & 0x3F3F3F3Fu) | ((w6 & 0x01010101u) << 6)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x2, acc[r1]);
      acc[r1] =
          sdot4_acc(((((w6 >> 1) & 0x7F7F7F7Fu) | 0x80808080u) - 0x40404040u) ^
                        0x80808080u,
                    x3, acc[r1]);
    }
  } else if constexpr (KSC == 8) {
    constexpr int WC = 16;
    uint32_t prev = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 15);
    if constexpr (FBITS == 0) {
  #pragma unroll 4
      for (int r = 0; r < 16; ++r) {
        uint32_t cw = load_soa_w<NWORDS>(codes, rt, kt, n_kt, r);
        uint32_t s0 = (prev << 8) | (cw >> 24);
        uint32_t s1 = (prev << 16) | (cw >> 16);
        uint32_t s2 = cw >> 8;
        uint32_t s3 = cw;
        prev = cw;
        acc[r] =
            sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(s0, 0u),
                      x0, acc[r]);
        acc[r] =
            sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(s1, 0u),
                      x1, acc[r]);
        acc[r] =
            sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(s2, 0u),
                      x2, acc[r]);
        acc[r] =
            sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(s3, 0u),
                      x3, acc[r]);
      }
    } else if constexpr (FBITS == 1) {
  #pragma unroll 4
      for (int g = 0; g < 8; ++g) {
        uint32_t c0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 2 * g + 0);
        uint32_t c1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 2 * g + 1);
        uint32_t f = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + g);
        uint32_t s0 = (prev << 8) | (c0 >> 24);
        uint32_t s1 = (prev << 16) | (c0 >> 16);
        uint32_t s2 = c0 >> 8;
        uint32_t s3 = c0;
        uint32_t s4 = (c0 << 8) | (c1 >> 24);
        uint32_t s5 = (c0 << 16) | (c1 >> 16);
        uint32_t s6 = c1 >> 8;
        uint32_t s7 = c1;
        prev = c1;
        int r0 = 2 * g, r1 = 2 * g + 1;
        acc[r0] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
                                s0, (f >> 0) & 0x01010101u),
                            x0, acc[r0]);
        acc[r0] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
                                s1, (f >> 1) & 0x01010101u),
                            x1, acc[r0]);
        acc[r0] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
                                s2, (f >> 2) & 0x01010101u),
                            x2, acc[r0]);
        acc[r0] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
                                s3, (f >> 3) & 0x01010101u),
                            x3, acc[r0]);
        acc[r1] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
                                s4, (f >> 4) & 0x01010101u),
                            x0, acc[r1]);
        acc[r1] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
                                s5, (f >> 5) & 0x01010101u),
                            x1, acc[r1]);
        acc[r1] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
                                s6, (f >> 6) & 0x01010101u),
                            x2, acc[r1]);
        acc[r1] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
                                s7, (f >> 7) & 0x01010101u),
                            x3, acc[r1]);
      }
    } else if constexpr (FBITS == 2) {
  #pragma unroll 4
      for (int r = 0; r < 16; ++r) {
        uint32_t cw = load_soa_w<NWORDS>(codes, rt, kt, n_kt, r);
        uint32_t fw = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + r);
        uint32_t s0 = (prev << 8) | (cw >> 24);
        uint32_t s1 = (prev << 16) | (cw >> 16);
        uint32_t s2 = cw >> 8;
        uint32_t s3 = cw;
        prev = cw;
        acc[r] = sdot4_acc(decode_ksc8_step<CID, 0>(s0, fw), x0, acc[r]);
        acc[r] = sdot4_acc(decode_ksc8_step<CID, 1>(s1, fw), x1, acc[r]);
        acc[r] = sdot4_acc(decode_ksc8_step<CID, 2>(s2, fw), x2, acc[r]);
        acc[r] = sdot4_acc(decode_ksc8_step<CID, 3>(s3, fw), x3, acc[r]);
      }
    } else if constexpr (FBITS == 3) {
  #pragma unroll 2
      for (int g = 0; g < 8; ++g) {
        uint32_t c0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 2 * g + 0);
        uint32_t c1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 2 * g + 1);
        uint32_t f0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + 3 * g + 0);
        uint32_t f1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + 3 * g + 1);
        uint32_t f2 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + 3 * g + 2);
        uint32_t s0 = (prev << 8) | (c0 >> 24);
        uint32_t s1 = (prev << 16) | (c0 >> 16);
        uint32_t s2 = c0 >> 8;
        uint32_t s3 = c0;
        uint32_t s4 = (c0 << 8) | (c1 >> 24);
        uint32_t s5 = (c0 << 16) | (c1 >> 16);
        uint32_t s6 = c1 >> 8;
        uint32_t s7 = c1;
        prev = c1;
        int r0 = 2 * g, r1 = 2 * g + 1;
        acc[r0] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
                                s0, f0 & 0x07070707u),
                            x0, acc[r0]);
        acc[r0] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
                                s1, (f0 >> 3) & 0x07070707u),
                            x1, acc[r0]);
        acc[r0] = sdot4_acc(
            decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
                s2, ((f0 >> 6) & 0x03030303u) | ((f1 << 2) & 0x04040404u)),
            x2, acc[r0]);
        acc[r0] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
                                s3, (f1 >> 1) & 0x07070707u),
                            x3, acc[r0]);
        acc[r1] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
                                s4, (f1 >> 4) & 0x07070707u),
                            x0, acc[r1]);
        acc[r1] = sdot4_acc(
            decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
                s5, ((f1 >> 7) & 0x01010101u) | ((f2 << 1) & 0x06060606u)),
            x1, acc[r1]);
        acc[r1] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
                                s6, (f2 >> 2) & 0x07070707u),
                            x2, acc[r1]);
        acc[r1] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
                                s7, (f2 >> 5) & 0x07070707u),
                            x3, acc[r1]);
      }
    } else if constexpr (FBITS == 4) {
  #pragma unroll 4
      for (int r = 0; r < 16; ++r) {
        uint32_t cw = load_soa_w<NWORDS>(codes, rt, kt, n_kt, r);
        uint32_t f0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + 2 * r + 0);
        uint32_t f1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + 2 * r + 1);
        uint32_t s0 = (prev << 8) | (cw >> 24);
        uint32_t s1 = (prev << 16) | (cw >> 16);
        uint32_t s2 = cw >> 8;
        uint32_t s3 = cw;
        prev = cw;
        acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
                               s0, f0 & 0x0F0F0F0Fu),
                           x0, acc[r]);
        acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
                               s1, (f0 >> 4) & 0x0F0F0F0Fu),
                           x1, acc[r]);
        acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
                               s2, f1 & 0x0F0F0F0Fu),
                           x2, acc[r]);
        acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
                               s3, (f1 >> 4) & 0x0F0F0F0Fu),
                           x3, acc[r]);
      }
    } else {
      // FBITS == 5
      uint32_t wf[40];
  #pragma unroll
      for (int i = 0; i < 40; ++i) {
        wf[i] = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + i);
      }
  #pragma unroll 1
      for (int r = 0; r < 16; ++r) {
        uint32_t cw = load_soa_w<NWORDS>(codes, rt, kt, n_kt, r);
        uint32_t s0 = (prev << 8) | (cw >> 24);
        uint32_t s1 = (prev << 16) | (cw >> 16);
        uint32_t s2 = cw >> 8;
        uint32_t s3 = cw;
        prev = cw;
        int t = 4 * r;
        acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
                               s0, extract_fine_word(wf, 5, t + 0)),
                           x0, acc[r]);
        acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
                               s1, extract_fine_word(wf, 5, t + 1)),
                           x1, acc[r]);
        acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
                               s2, extract_fine_word(wf, 5, t + 2)),
                           x2, acc[r]);
        acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
                               s3, extract_fine_word(wf, 5, t + 3)),
                           x3, acc[r]);
      }
    }
  } else {
    // Non-8 ks_c (6, 7, 9, 10, 12): wc = 2 * KSC <= 24 coarse words.
    constexpr int WC = 2 * KSC;
    constexpr int BC = 64 * KSC;
    uint32_t wc_arr[WC];
  #pragma unroll
    for (int i = 0; i < WC; ++i) {
      wc_arr[i] = load_soa_w<NWORDS>(codes, rt, kt, n_kt, i);
    }
    constexpr int NF = NWORDS - WC;
    uint32_t wf_arr[(NF > 0) ? NF : 1];
    if constexpr (NF > 0) {
  #pragma unroll
      for (int i = 0; i < NF; ++i) {
        wf_arr[i] = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + i);
      }
    }
    auto get_xwin = [&](int t) -> uint32_t {
      int s = (t + 1) * KSC - 24;
      if (s < 0) s += BC;
      int wi = s >> 5;
      int sb = s & 31;
      uint32_t w_hi = wc_arr[wi];
      if (sb <= 8) return (w_hi >> (8 - sb)) & 0xFFFFFFu;
      uint32_t w_lo = wc_arr[(wi + 1 < WC) ? (wi + 1) : 0];
      return ((w_hi << (sb - 8)) | (w_lo >> (40 - sb))) & 0xFFFFFFu;
    };
  #pragma unroll 1
    for (int r = 0; r < 16; ++r) {
      int t = 4 * r;
      uint32_t fw0 = (FBITS > 0) ? extract_fine_word(wf_arr, FBITS, t + 0) : 0u;
      uint32_t fw1 = (FBITS > 0) ? extract_fine_word(wf_arr, FBITS, t + 1) : 0u;
      uint32_t fw2 = (FBITS > 0) ? extract_fine_word(wf_arr, FBITS, t + 2) : 0u;
      uint32_t fw3 = (FBITS > 0) ? extract_fine_word(wf_arr, FBITS, t + 3) : 0u;
      acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
                             get_xwin(t + 0), fw0),
                         x0, acc[r]);
      acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
                             get_xwin(t + 1), fw1),
                         x1, acc[r]);
      acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
                             get_xwin(t + 2), fw2),
                         x2, acc[r]);
      acc[r] = sdot4_acc(decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
                             get_xwin(t + 3), fw3),
                         x3, acc[r]);
    }
  }
}

// Fast template tile decoder writing 16 rows x 4 uint32s directly to LDS (for
// prefill). lds_tile_ptr points to lds_w[(r_loc*16) * LDS_STRIDE + kt_loc * 4],
// stride = LDS_STRIDE.
template <int CID, int LDS_STRIDE>
__device__ __forceinline__ void decode_tile_soa_to_lds(
    const uint32_t* __restrict__ codes, int rt, int kt, int n_kt,
    uint32_t* __restrict__ lds_tile_ptr) {
  constexpr int NWORDS = CodeCfg<CID>::NWORDS;
  constexpr int KSC = CodeCfg<CID>::KSC;
  constexpr int FBITS = CodeCfg<CID>::FBITS;
  constexpr int FAM = CodeCfg<CID>::FAM;
  constexpr int DELTA = CodeCfg<CID>::DELTA;
  constexpr int CBPCT = CodeCfg<CID>::CBPCT;

  if constexpr (FAM == 6) {
  #pragma unroll
    for (int r = 0; r < 16; ++r) {
      uint32_t* dst = lds_tile_ptr + r * LDS_STRIDE;
      dst[0] = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 4 * r + 0);
      dst[1] = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 4 * r + 1);
      dst[2] = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 4 * r + 2);
      dst[3] = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 4 * r + 3);
    }
  } else if constexpr (FAM == 5) {
  #pragma unroll
    for (int r = 0; r < 16; ++r) {
      uint32_t w0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 3 * r + 0);
      uint32_t w1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 3 * r + 1);
      uint32_t w2 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 3 * r + 2);
      uint32_t u0 = w0 & 0x3F3F3F3Fu;
      uint32_t u1 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x0F0F0F0Fu) << 2);
      uint32_t u2 = ((w1 >> 4) & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4);
      uint32_t u3 = (w2 >> 2) & 0x3F3F3F3Fu;
      uint32_t* dst = lds_tile_ptr + r * LDS_STRIDE;
      dst[0] = (((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
      dst[1] = (((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
      dst[2] = (((u2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
      dst[3] = (((u3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    }
  } else if constexpr (FAM == 7) {
  #pragma unroll
    for (int g = 0; g < 8; ++g) {
      int b = 7 * g;
      uint32_t w0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 0);
      uint32_t w1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 1);
      uint32_t w2 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 2);
      uint32_t w3 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 3);
      uint32_t w4 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 4);
      uint32_t w5 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 5);
      uint32_t w6 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, b + 6);
      uint32_t* d0 = lds_tile_ptr + (2 * g) * LDS_STRIDE;
      uint32_t* d1 = lds_tile_ptr + (2 * g + 1) * LDS_STRIDE;
      d0[0] = (((w0 & 0x7F7F7F7Fu) | 0x80808080u) - 0x40404040u) ^ 0x80808080u;
      d0[1] = (((((w0 >> 7) & 0x01010101u) | ((w1 & 0x3F3F3F3Fu) << 1)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d0[2] = (((((w1 >> 6) & 0x03030303u) | ((w2 & 0x1F1F1F1Fu) << 2)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d0[3] = (((((w2 >> 5) & 0x07070707u) | ((w3 & 0x0F0F0F0Fu) << 3)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d1[0] = (((((w3 >> 4) & 0x0F0F0F0Fu) | ((w4 & 0x07070707u) << 4)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d1[1] = (((((w4 >> 3) & 0x1F1F1F1Fu) | ((w5 & 0x03030303u) << 5)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d1[2] = (((((w5 >> 2) & 0x3F3F3F3Fu) | ((w6 & 0x01010101u) << 6)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d1[3] = ((((w6 >> 1) & 0x7F7F7F7Fu) | 0x80808080u) - 0x40404040u) ^
              0x80808080u;
    }
  } else if constexpr (KSC == 8) {
    constexpr int WC = 16;
    uint32_t prev = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 15);
    if constexpr (FBITS == 0) {
  #pragma unroll 4
      for (int r = 0; r < 16; ++r) {
        uint32_t cw = load_soa_w<NWORDS>(codes, rt, kt, n_kt, r);
        uint32_t s0 = (prev << 8) | (cw >> 24);
        uint32_t s1 = (prev << 16) | (cw >> 16);
        uint32_t s2 = cw >> 8;
        uint32_t s3 = cw;
        prev = cw;
        uint32_t* dst = lds_tile_ptr + r * LDS_STRIDE;
        dst[0] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(s0, 0u);
        dst[1] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(s1, 0u);
        dst[2] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(s2, 0u);
        dst[3] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(s3, 0u);
      }
    } else if constexpr (FBITS == 1) {
  #pragma unroll 4
      for (int g = 0; g < 8; ++g) {
        uint32_t c0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 2 * g + 0);
        uint32_t c1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 2 * g + 1);
        uint32_t f = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + g);
        uint32_t s0 = (prev << 8) | (c0 >> 24);
        uint32_t s1 = (prev << 16) | (c0 >> 16);
        uint32_t s2 = c0 >> 8;
        uint32_t s3 = c0;
        uint32_t s4 = (c0 << 8) | (c1 >> 24);
        uint32_t s5 = (c0 << 16) | (c1 >> 16);
        uint32_t s6 = c1 >> 8;
        uint32_t s7 = c1;
        prev = c1;
        uint32_t* d0 = lds_tile_ptr + (2 * g) * LDS_STRIDE;
        uint32_t* d1 = lds_tile_ptr + (2 * g + 1) * LDS_STRIDE;
        d0[0] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
            s0, (f >> 0) & 0x01010101u);
        d0[1] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
            s1, (f >> 1) & 0x01010101u);
        d0[2] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
            s2, (f >> 2) & 0x01010101u);
        d0[3] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
            s3, (f >> 3) & 0x01010101u);
        d1[0] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
            s4, (f >> 4) & 0x01010101u);
        d1[1] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
            s5, (f >> 5) & 0x01010101u);
        d1[2] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
            s6, (f >> 6) & 0x01010101u);
        d1[3] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
            s7, (f >> 7) & 0x01010101u);
      }
    } else if constexpr (FBITS == 2) {
  #pragma unroll 4
      for (int r = 0; r < 16; ++r) {
        uint32_t cw = load_soa_w<NWORDS>(codes, rt, kt, n_kt, r);
        uint32_t fw = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + r);
        uint32_t s0 = (prev << 8) | (cw >> 24);
        uint32_t s1 = (prev << 16) | (cw >> 16);
        uint32_t s2 = cw >> 8;
        uint32_t s3 = cw;
        prev = cw;
        uint32_t* dst = lds_tile_ptr + r * LDS_STRIDE;
        dst[0] = decode_ksc8_step<CID, 0>(s0, fw);
        dst[1] = decode_ksc8_step<CID, 1>(s1, fw);
        dst[2] = decode_ksc8_step<CID, 2>(s2, fw);
        dst[3] = decode_ksc8_step<CID, 3>(s3, fw);
      }
    } else if constexpr (FBITS == 3) {
  #pragma unroll 2
      for (int g = 0; g < 8; ++g) {
        uint32_t c0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 2 * g + 0);
        uint32_t c1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, 2 * g + 1);
        uint32_t f0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + 3 * g + 0);
        uint32_t f1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + 3 * g + 1);
        uint32_t f2 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + 3 * g + 2);
        uint32_t s0 = (prev << 8) | (c0 >> 24);
        uint32_t s1 = (prev << 16) | (c0 >> 16);
        uint32_t s2 = c0 >> 8;
        uint32_t s3 = c0;
        uint32_t s4 = (c0 << 8) | (c1 >> 24);
        uint32_t s5 = (c0 << 16) | (c1 >> 16);
        uint32_t s6 = c1 >> 8;
        uint32_t s7 = c1;
        prev = c1;
        uint32_t* d0 = lds_tile_ptr + (2 * g) * LDS_STRIDE;
        uint32_t* d1 = lds_tile_ptr + (2 * g + 1) * LDS_STRIDE;
        d0[0] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
            s0, f0 & 0x07070707u);
        d0[1] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
            s1, (f0 >> 3) & 0x07070707u);
        d0[2] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
            s2, ((f0 >> 6) & 0x03030303u) | ((f1 << 2) & 0x04040404u));
        d0[3] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
            s3, (f1 >> 1) & 0x07070707u);
        d1[0] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
            s4, (f1 >> 4) & 0x07070707u);
        d1[1] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
            s5, ((f1 >> 7) & 0x01010101u) | ((f2 << 1) & 0x06060606u));
        d1[2] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
            s6, (f2 >> 2) & 0x07070707u);
        d1[3] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
            s7, (f2 >> 5) & 0x07070707u);
      }
    } else if constexpr (FBITS == 4) {
  #pragma unroll 4
      for (int r = 0; r < 16; ++r) {
        uint32_t cw = load_soa_w<NWORDS>(codes, rt, kt, n_kt, r);
        uint32_t f0 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + 2 * r + 0);
        uint32_t f1 = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + 2 * r + 1);
        uint32_t s0 = (prev << 8) | (cw >> 24);
        uint32_t s1 = (prev << 16) | (cw >> 16);
        uint32_t s2 = cw >> 8;
        uint32_t s3 = cw;
        prev = cw;
        uint32_t* dst = lds_tile_ptr + r * LDS_STRIDE;
        dst[0] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
            s0, f0 & 0x0F0F0F0Fu);
        dst[1] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
            s1, (f0 >> 4) & 0x0F0F0F0Fu);
        dst[2] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
            s2, f1 & 0x0F0F0F0Fu);
        dst[3] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
            s3, (f1 >> 4) & 0x0F0F0F0Fu);
      }
    } else {
      uint32_t wf[40];
  #pragma unroll
      for (int i = 0; i < 40; ++i) {
        wf[i] = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + i);
      }
  #pragma unroll 1
      for (int r = 0; r < 16; ++r) {
        uint32_t cw = load_soa_w<NWORDS>(codes, rt, kt, n_kt, r);
        uint32_t s0 = (prev << 8) | (cw >> 24);
        uint32_t s1 = (prev << 16) | (cw >> 16);
        uint32_t s2 = cw >> 8;
        uint32_t s3 = cw;
        prev = cw;
        int t = 4 * r;
        uint32_t* dst = lds_tile_ptr + r * LDS_STRIDE;
        dst[0] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
            s0, extract_fine_word(wf, 5, t + 0));
        dst[1] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
            s1, extract_fine_word(wf, 5, t + 1));
        dst[2] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
            s2, extract_fine_word(wf, 5, t + 2));
        dst[3] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
            s3, extract_fine_word(wf, 5, t + 3));
      }
    }
  } else {
    constexpr int WC = 2 * KSC;
    constexpr int BC = 64 * KSC;
    uint32_t wc_arr[WC];
  #pragma unroll
    for (int i = 0; i < WC; ++i) {
      wc_arr[i] = load_soa_w<NWORDS>(codes, rt, kt, n_kt, i);
    }
    constexpr int NF = NWORDS - WC;
    uint32_t wf_arr[(NF > 0) ? NF : 1];
    if constexpr (NF > 0) {
  #pragma unroll
      for (int i = 0; i < NF; ++i) {
        wf_arr[i] = load_soa_w<NWORDS>(codes, rt, kt, n_kt, WC + i);
      }
    }
    auto get_xwin = [&](int t) -> uint32_t {
      int s = (t + 1) * KSC - 24;
      if (s < 0) s += BC;
      int wi = s >> 5;
      int sb = s & 31;
      uint32_t w_hi = wc_arr[wi];
      if (sb <= 8) return (w_hi >> (8 - sb)) & 0xFFFFFFu;
      uint32_t w_lo = wc_arr[(wi + 1 < WC) ? (wi + 1) : 0];
      return ((w_hi << (sb - 8)) | (w_lo >> (40 - sb))) & 0xFFFFFFu;
    };
  #pragma unroll 1
    for (int r = 0; r < 16; ++r) {
      int t = 4 * r;
      uint32_t fw0 = (FBITS > 0) ? extract_fine_word(wf_arr, FBITS, t + 0) : 0u;
      uint32_t fw1 = (FBITS > 0) ? extract_fine_word(wf_arr, FBITS, t + 1) : 0u;
      uint32_t fw2 = (FBITS > 0) ? extract_fine_word(wf_arr, FBITS, t + 2) : 0u;
      uint32_t fw3 = (FBITS > 0) ? extract_fine_word(wf_arr, FBITS, t + 3) : 0u;
      uint32_t* dst = lds_tile_ptr + r * LDS_STRIDE;
      dst[0] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 0>(
          get_xwin(t + 0), fw0);
      dst[1] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 1>(
          get_xwin(t + 1), fw1);
      dst[2] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 2>(
          get_xwin(t + 2), fw2);
      dst[3] = decode_u24_step_fast<FAM, FBITS, DELTA, CBPCT, 3>(
          get_xwin(t + 3), fw3);
    }
  }
}

// Generic tile decoder for arbitrary codec (0..32) + AoS or SoA + optional cb3.
template <bool IS_SOA>
__device__ __forceinline__ void dot_tile_generic(
    const uint32_t* __restrict__ tile_ptr, int n_kt, int cid,
    const int8_t* __restrict__ cb3_a, const int8_t* __restrict__ cb3_b,
    uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, int32_t (&acc)[16]) {
  const V6CodeMeta meta = get_code_meta(cid);
  const int stride = IS_SOA ? n_kt : 1;
  auto load_w = [&](int w) -> uint32_t { return tile_ptr[w * stride]; };

  if (meta.fam == 6) {
    for (int r = 0; r < 16; ++r) {
      acc[r] = sdot4_acc(load_w(4 * r + 0), x0, acc[r]);
      acc[r] = sdot4_acc(load_w(4 * r + 1), x1, acc[r]);
      acc[r] = sdot4_acc(load_w(4 * r + 2), x2, acc[r]);
      acc[r] = sdot4_acc(load_w(4 * r + 3), x3, acc[r]);
    }
    return;
  }
  if (meta.fam == 5) {
    for (int r = 0; r < 16; ++r) {
      uint32_t w0 = load_w(3 * r + 0), w1 = load_w(3 * r + 1),
               w2 = load_w(3 * r + 2);
      uint32_t u0 = w0 & 0x3F3F3F3Fu;
      uint32_t u1 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x0F0F0F0Fu) << 2);
      uint32_t u2 = ((w1 >> 4) & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4);
      uint32_t u3 = (w2 >> 2) & 0x3F3F3F3Fu;
      acc[r] = sdot4_acc((((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x0,
                         acc[r]);
      acc[r] = sdot4_acc((((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x1,
                         acc[r]);
      acc[r] = sdot4_acc((((u2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x2,
                         acc[r]);
      acc[r] = sdot4_acc((((u3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x3,
                         acc[r]);
    }
    return;
  }
  if (meta.fam == 7) {
    for (int g = 0; g < 8; ++g) {
      int b = 7 * g;
      uint32_t w0 = load_w(b + 0), w1 = load_w(b + 1), w2 = load_w(b + 2),
               w3 = load_w(b + 3), w4 = load_w(b + 4), w5 = load_w(b + 5),
               w6 = load_w(b + 6);
      int r0 = 2 * g, r1 = 2 * g + 1;
      acc[r0] = sdot4_acc(
          (((w0 & 0x7F7F7F7Fu) | 0x80808080u) - 0x40404040u) ^ 0x80808080u, x0,
          acc[r0]);
      acc[r0] =
          sdot4_acc((((((w0 >> 7) & 0x01010101u) | ((w1 & 0x3F3F3F3Fu) << 1)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x1, acc[r0]);
      acc[r0] =
          sdot4_acc((((((w1 >> 6) & 0x03030303u) | ((w2 & 0x1F1F1F1Fu) << 2)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x2, acc[r0]);
      acc[r0] =
          sdot4_acc((((((w2 >> 5) & 0x07070707u) | ((w3 & 0x0F0F0F0Fu) << 3)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x3, acc[r0]);
      acc[r1] =
          sdot4_acc((((((w3 >> 4) & 0x0F0F0F0Fu) | ((w4 & 0x07070707u) << 4)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x0, acc[r1]);
      acc[r1] =
          sdot4_acc((((((w4 >> 3) & 0x1F1F1F1Fu) | ((w5 & 0x03030303u) << 5)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x1, acc[r1]);
      acc[r1] =
          sdot4_acc((((((w5 >> 2) & 0x3F3F3F3Fu) | ((w6 & 0x01010101u) << 6)) |
                      0x80808080u) -
                     0x40404040u) ^
                        0x80808080u,
                    x2, acc[r1]);
      acc[r1] =
          sdot4_acc(((((w6 >> 1) & 0x7F7F7F7Fu) | 0x80808080u) - 0x40404040u) ^
                        0x80808080u,
                    x3, acc[r1]);
    }
    return;
  }

  const int wc = 2 * meta.ks_c;  // max 24
  const int bc = 64 * meta.ks_c;
  const int nf = meta.n_words - wc;  // max 40
  uint32_t wc_arr[24];
  uint32_t wf_arr[40];
  for (int i = 0; i < wc; ++i) wc_arr[i] = load_w(i);
  for (int i = 0; i < nf; ++i) wf_arr[i] = load_w(wc + i);

  for (int r = 0; r < 16; ++r) {
    uint32_t xs[4] = {x0, x1, x2, x3};
    for (int p = 0; p < 4; ++p) {
      int t = 4 * r + p;
      int s = (t + 1) * meta.ks_c - 24;
      if (s < 0) s += bc;
      int wi = s >> 5;
      int sb = s & 31;
      uint32_t w_hi = wc_arr[wi];
      uint32_t x_win;
      if (sb <= 8) {
        x_win = (w_hi >> (8 - sb)) & 0xFFFFFFu;
      } else {
        uint32_t w_lo = wc_arr[(wi + 1 < wc) ? (wi + 1) : 0];
        x_win = ((w_hi << (sb - 8)) | (w_lo >> (40 - sb))) & 0xFFFFFFu;
      }
      uint32_t fw = extract_fine_word(wf_arr, meta.f_bits, t);
      uint32_t q = decode_u24_step_generic(meta, x_win, fw, p, cb3_a, cb3_b);
      acc[r] = sdot4_acc(q, xs[p], acc[r]);
    }
  }
}

template <bool IS_SOA, int LDS_STRIDE>
__device__ __forceinline__ void decode_tile_generic_to_lds(
    const uint32_t* __restrict__ tile_ptr, int n_kt, int cid,
    const int8_t* __restrict__ cb3_a, const int8_t* __restrict__ cb3_b,
    uint32_t* __restrict__ lds_tile_ptr) {
  const V6CodeMeta meta = get_code_meta(cid);
  const int stride = IS_SOA ? n_kt : 1;
  auto load_w = [&](int w) -> uint32_t { return tile_ptr[w * stride]; };

  if (meta.fam == 6) {
    for (int r = 0; r < 16; ++r) {
      uint32_t* dst = lds_tile_ptr + r * LDS_STRIDE;
      dst[0] = load_w(4 * r + 0);
      dst[1] = load_w(4 * r + 1);
      dst[2] = load_w(4 * r + 2);
      dst[3] = load_w(4 * r + 3);
    }
    return;
  }
  if (meta.fam == 5) {
    for (int r = 0; r < 16; ++r) {
      uint32_t w0 = load_w(3 * r + 0), w1 = load_w(3 * r + 1),
               w2 = load_w(3 * r + 2);
      uint32_t u0 = w0 & 0x3F3F3F3Fu;
      uint32_t u1 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x0F0F0F0Fu) << 2);
      uint32_t u2 = ((w1 >> 4) & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4);
      uint32_t u3 = (w2 >> 2) & 0x3F3F3F3Fu;
      uint32_t* dst = lds_tile_ptr + r * LDS_STRIDE;
      dst[0] = (((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
      dst[1] = (((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
      dst[2] = (((u2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
      dst[3] = (((u3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    }
    return;
  }
  if (meta.fam == 7) {
    for (int g = 0; g < 8; ++g) {
      int b = 7 * g;
      uint32_t w0 = load_w(b + 0), w1 = load_w(b + 1), w2 = load_w(b + 2),
               w3 = load_w(b + 3), w4 = load_w(b + 4), w5 = load_w(b + 5),
               w6 = load_w(b + 6);
      uint32_t* d0 = lds_tile_ptr + (2 * g) * LDS_STRIDE;
      uint32_t* d1 = lds_tile_ptr + (2 * g + 1) * LDS_STRIDE;
      d0[0] = (((w0 & 0x7F7F7F7Fu) | 0x80808080u) - 0x40404040u) ^ 0x80808080u;
      d0[1] = (((((w0 >> 7) & 0x01010101u) | ((w1 & 0x3F3F3F3Fu) << 1)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d0[2] = (((((w1 >> 6) & 0x03030303u) | ((w2 & 0x1F1F1F1Fu) << 2)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d0[3] = (((((w2 >> 5) & 0x07070707u) | ((w3 & 0x0F0F0F0Fu) << 3)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d1[0] = (((((w3 >> 4) & 0x0F0F0F0Fu) | ((w4 & 0x07070707u) << 4)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d1[1] = (((((w4 >> 3) & 0x1F1F1F1Fu) | ((w5 & 0x03030303u) << 5)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d1[2] = (((((w5 >> 2) & 0x3F3F3F3Fu) | ((w6 & 0x01010101u) << 6)) |
                0x80808080u) -
               0x40404040u) ^
              0x80808080u;
      d1[3] = ((((w6 >> 1) & 0x7F7F7F7Fu) | 0x80808080u) - 0x40404040u) ^
              0x80808080u;
    }
    return;
  }

  const int wc = 2 * meta.ks_c;
  const int bc = 64 * meta.ks_c;
  const int nf = meta.n_words - wc;
  uint32_t wc_arr[24];
  uint32_t wf_arr[40];
  for (int i = 0; i < wc; ++i) wc_arr[i] = load_w(i);
  for (int i = 0; i < nf; ++i) wf_arr[i] = load_w(wc + i);

  for (int r = 0; r < 16; ++r) {
    uint32_t* dst = lds_tile_ptr + r * LDS_STRIDE;
    for (int p = 0; p < 4; ++p) {
      int t = 4 * r + p;
      int s = (t + 1) * meta.ks_c - 24;
      if (s < 0) s += bc;
      int wi = s >> 5;
      int sb = s & 31;
      uint32_t w_hi = wc_arr[wi];
      uint32_t x_win;
      if (sb <= 8) {
        x_win = (w_hi >> (8 - sb)) & 0xFFFFFFu;
      } else {
        uint32_t w_lo = wc_arr[(wi + 1 < wc) ? (wi + 1) : 0];
        x_win = ((w_hi << (sb - 8)) | (w_lo >> (40 - sb))) & 0xFFFFFFu;
      }
      uint32_t fw = extract_fine_word(wf_arr, meta.f_bits, t);
      dst[p] = decode_u24_step_generic(meta, x_win, fw, p, cb3_a, cb3_b);
    }
  }
}

// ---------------------------------------------------------------------------
// 1. Multi-rt Decode GEMV / Small-Batch Kernel (SoA uniform OR generic
// fallback)
// ---------------------------------------------------------------------------
// Supports both Dense and MoE direct decode (USE_MOE_DIRECT=true).
// RT_PER_CTA in {1, 2, 4}:
//   RT_PER_CTA=4 -> 16 threads/rt (0 LDS, 16-lane __shfl_xor)
//   RT_PER_CTA=2 -> 32 threads/rt (0 LDS, 32-lane __shfl_xor)
//   RT_PER_CTA=1 -> 64 threads/rt (16x2 int LDS Wave0+Wave1)
template <int CID, int RT_PER_CTA, bool USE_MOE_DIRECT>
__global__ void __launch_bounds__(64, 4) hi2v6_decode_soa_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int x_src_div, const int32_t* __restrict__ eids_flat,
    const uint32_t* __restrict__ codes, const float* __restrict__ row_scale,
    __half* __restrict__ out, const int M_or_pairs, const int n_rt,
    const int n_kt, const int k, const int out_stride, const int out_col_off,
    const int num_experts, const int num_parts, const int rows_per_part,
    const bool apply_row_scale) {
  __shared__ int32_t smem_red[16][2];

  const int tid = threadIdx.x;
  const int g_idx = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int part = USE_MOE_DIRECT ? static_cast<int>(blockIdx.z) : 0;

  if (m >= M_or_pairs) return;

  int slice_idx = 0;
  int part_row_base = 0;
  int out_part_off = out_col_off;
  int xid = m;

  if constexpr (USE_MOE_DIRECT) {
    const int e = eids_flat[m];
    out_part_off = part * rows_per_part;
    if (e < 0 || e >= num_experts) {
      for (int r_loc = 0; r_loc < RT_PER_CTA; ++r_loc) {
        const int rt = g_idx * RT_PER_CTA + r_loc;
        if (rt < n_rt && tid < 16) {
          out[static_cast<int64_t>(m) * out_stride + out_part_off + rt * 16 +
              tid] = __float2half(0.0f);
        }
      }
      return;
    }
    slice_idx = e * num_parts + part;
    part_row_base = slice_idx * rows_per_part;
    xid = m / x_src_div;
  }

  constexpr int kGroupThreads = 64 / RT_PER_CTA;
  const int rt_local = (RT_PER_CTA == 1) ? 0 : (tid / kGroupThreads);
  const int ktid = (RT_PER_CTA == 1) ? tid : (tid & (kGroupThreads - 1));
  const int rt = g_idx * RT_PER_CTA + rt_local;
  if (rt >= n_rt) return;

  const uint32_t* slice_codes = codes + static_cast<size_t>(slice_idx) * n_rt *
                                            CodeCfg<CID>::NWORDS * n_kt;
  const uint32_t* x_i8x4 =
      reinterpret_cast<const uint32_t*>(x_i8 + static_cast<int64_t>(xid) * k);

  int32_t acc[16];
  #pragma unroll
  for (int r = 0; r < 16; ++r) acc[r] = 0;

  for (int kt = ktid; kt < n_kt; kt += kGroupThreads) {
    const uint32_t* xp = x_i8x4 + kt * 4;
    dot_tile_soa<CID>(slice_codes, rt, kt, n_kt, xp[0], xp[1], xp[2], xp[3],
                      acc);
  }

  if constexpr (RT_PER_CTA == 1) {
    const int wave = tid >> 5;
    const int lane = tid & 31;
  #pragma unroll
    for (int r = 0; r < 16; ++r) {
      int32_t v = acc[r];
  #pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
      if (lane == 0) smem_red[r][wave] = v;
    }
    __syncthreads();
    if (tid < 16) {
      const int row = rt * 16 + tid;
      const float xs = x_sc[xid];
      const float rs = apply_row_scale ? row_scale[part_row_base + row] : 1.0f;
      const float val =
          static_cast<float>(smem_red[tid][0] + smem_red[tid][1]) * (xs * rs);
      out[static_cast<int64_t>(m) * out_stride + out_part_off + row] =
          __float2half_rn(val);
    }
  } else if constexpr (RT_PER_CTA == 2) {
    // kGroupThreads = 32 -> pure Wave32 butterfly, zero LDS.
    const float xs = x_sc[xid];
    const int row_base = rt * 16;
  #pragma unroll
    for (int r = 0; r < 16; ++r) {
      int32_t v = acc[r];
  #pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
      if (ktid == r) {
        const float rs =
            apply_row_scale ? row_scale[part_row_base + row_base + r] : 1.0f;
        out[static_cast<int64_t>(m) * out_stride + out_part_off + row_base +
            r] = __float2half_rn(static_cast<float>(v) * (xs * rs));
      }
    }
  } else {
    // RT_PER_CTA == 4, kGroupThreads = 16 -> 16-lane subwave butterfly, zero
    // LDS!
    const float xs = x_sc[xid];
    const int row_base = rt * 16;
  #pragma unroll
    for (int r = 0; r < 16; ++r) {
      int32_t v = acc[r];
  #pragma unroll
      for (int off = 8; off > 0; off >>= 1) v += __shfl_xor(v, off, 16);
      if (ktid == r) {
        const float rs =
            apply_row_scale ? row_scale[part_row_base + row_base + r] : 1.0f;
        out[static_cast<int64_t>(m) * out_stride + out_part_off + row_base +
            r] = __float2half_rn(static_cast<float>(v) * (xs * rs));
      }
    }
  }
}

// Generic decode kernel supporting ALL 33 codecs (uniform OR mixed) + custom
// cb3.
template <bool USE_MOE_DIRECT>
__global__ void __launch_bounds__(64, 4) hi2v6_decode_generic_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int x_src_div, const int32_t* __restrict__ eids_flat,
    const uint32_t* __restrict__ codes, const int32_t* __restrict__ tile_off,
    const uint8_t* __restrict__ tile_code_id,
    const float* __restrict__ row_scale, const int8_t* __restrict__ cb3_a,
    const int8_t* __restrict__ cb3_b, const int uniform_cid,
    __half* __restrict__ out, const int M_or_pairs, const int n_rt,
    const int n_kt, const int k, const int out_stride, const int out_col_off,
    const int num_experts, const int num_parts, const int rows_per_part,
    const bool has_cb3_a, const bool has_cb3_b, const bool apply_row_scale) {
  __shared__ int32_t smem_red[16][2];

  const int tid = threadIdx.x;
  const int rt = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int part = USE_MOE_DIRECT ? static_cast<int>(blockIdx.z) : 0;
  if (rt >= n_rt || m >= M_or_pairs) return;

  int slice_idx = 0;
  int part_row_base = 0;
  int out_part_off = out_col_off;
  int xid = m;

  if constexpr (USE_MOE_DIRECT) {
    const int e = eids_flat[m];
    out_part_off = part * rows_per_part;
    if (e < 0 || e >= num_experts) {
      if (tid < 16) {
        out[static_cast<int64_t>(m) * out_stride + out_part_off + rt * 16 +
            tid] = __float2half(0.0f);
      }
      return;
    }
    slice_idx = e * num_parts + part;
    part_row_base = slice_idx * rows_per_part;
    xid = m / x_src_div;
  }

  const int8_t* cb_a_ptr =
      has_cb3_a ? (cb3_a + (USE_MOE_DIRECT ? slice_idx * 8 : 0)) : nullptr;
  const int8_t* cb_b_ptr =
      has_cb3_b ? (cb3_b + (USE_MOE_DIRECT ? slice_idx * 8 : 0)) : nullptr;
  const uint32_t* x_i8x4 =
      reinterpret_cast<const uint32_t*>(x_i8 + static_cast<int64_t>(xid) * k);

  int32_t acc[16];
  #pragma unroll
  for (int r = 0; r < 16; ++r) acc[r] = 0;

  if (uniform_cid >= 0) {
    const int nw = get_code_meta(uniform_cid).n_words;
    const uint32_t* slice_codes =
        codes + static_cast<size_t>(slice_idx) * n_rt * nw * n_kt;
    for (int kt = tid; kt < n_kt; kt += 64) {
      const uint32_t* xp = x_i8x4 + kt * 4;
      const uint32_t* tp =
          slice_codes + static_cast<size_t>(rt) * nw * n_kt + kt;
      dot_tile_generic<true>(tp, n_kt, uniform_cid, cb_a_ptr, cb_b_ptr, xp[0],
                             xp[1], xp[2], xp[3], acc);
    }
  } else {
    const int base_tile = (slice_idx * n_rt + rt) * n_kt;
    for (int kt = tid; kt < n_kt; kt += 64) {
      const int tidx = base_tile + kt;
      const uint32_t* xp = x_i8x4 + kt * 4;
      const uint32_t* tp = codes + tile_off[tidx];
      const int cid = static_cast<int>(tile_code_id[tidx]);
      dot_tile_generic<false>(tp, 1, cid, cb_a_ptr, cb_b_ptr, xp[0], xp[1],
                              xp[2], xp[3], acc);
    }
  }

  const int wave = tid >> 5;
  const int lane = tid & 31;
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    int32_t v = acc[r];
  #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    if (lane == 0) smem_red[r][wave] = v;
  }
  __syncthreads();
  if (tid < 16) {
    const int row = rt * 16 + tid;
    const float xs = x_sc[xid];
    const float rs = apply_row_scale ? row_scale[part_row_base + row] : 1.0f;
    const float val =
        static_cast<float>(smem_red[tid][0] + smem_red[tid][1]) * (xs * rs);
    out[static_cast<int64_t>(m) * out_stride + out_part_off + row] =
        __float2half_rn(val);
  }
}

// ---------------------------------------------------------------------------
// 2. LDS-Tiled Prefill / Grouped GEMM Kernel (BM=32 x BN=64 (4 rt) x BK=256 (16
// kt))
// ---------------------------------------------------------------------------
// Works identically for:
//   USE_MOE_ALIGNED=false -> Dense prefill (blocks over (n_rt+3)/4 and
//   (M+31)/32) USE_MOE_ALIGNED=true  -> MoE grouped / prefill via sorted_ids +
//   cta_info
//     (and also handles BM <= 8 aligned blocks cleanly via ci.z <= 32).
template <int CID, bool USE_MOE_ALIGNED>
__global__ void __launch_bounds__(64, 4) hi2v6_prefill_soa_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int x_src_div, const int32_t* __restrict__ sorted_ids,
    const int4* __restrict__ cta_info, const uint32_t* __restrict__ codes,
    const float* __restrict__ row_scale, __half* __restrict__ out,
    const int M_or_pairs, const int num_experts, const int num_parts,
    const int rows_per_part, const int n_rt, const int n_kt, const int k,
    const int out_stride, const int out_col_off, const bool apply_row_scale) {
  constexpr int kBM = 32;
  constexpr int kBN_RT = 4;   // 64 rows per CTA
  constexpr int kBK_KT = 16;  // 256 K-elements = 64 uint32s
  constexpr int kLdsAStride =
      68;  // +4 padding -> 16B aligned & bank-conflict free
  constexpr int kLdsWStride = 65;  // +1 padding -> zero 16-way bank conflicts

  __shared__ uint32_t lds_a[kBM][kLdsAStride];
  __shared__ uint32_t lds_w[kBN_RT * 16][kLdsWStride];
  __shared__ int sh_id[kBM];
  __shared__ int sh_xrow[kBM];
  __shared__ float sh_xsc[kBM];

  const int tid = threadIdx.x;
  int slice_idx = 0;
  int part_row_base = 0;
  int out_part_off = out_col_off;
  int rt_base = 0;
  int m_count = 0;

  if constexpr (USE_MOE_ALIGNED) {
    const int4 ci = cta_info[blockIdx.x];
    if (ci.z <= 0 || ci.x < 0 || ci.x >= num_experts) return;
    const int e = ci.x;
    const int part = static_cast<int>(blockIdx.z);
    slice_idx = e * num_parts + part;
    part_row_base = slice_idx * rows_per_part;
    out_part_off = part * rows_per_part;
    rt_base = static_cast<int>(blockIdx.y) * kBN_RT;
    m_count = ci.z;
    if (rt_base >= n_rt) return;
    if (tid < kBM) {
      const int pid = (tid < ci.z) ? sorted_ids[ci.y + tid] : -1;
      const bool ok = (pid >= 0 && pid < M_or_pairs);
      const int xrow = ok ? (pid / x_src_div) : -1;
      sh_id[tid] = ok ? pid : -1;
      sh_xrow[tid] = xrow;
      sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
    }
  } else {
    rt_base = static_cast<int>(blockIdx.x) * kBN_RT;
    const int m_base = static_cast<int>(blockIdx.y) * kBM;
    if (rt_base >= n_rt || m_base >= M_or_pairs) return;
    m_count = min(kBM, M_or_pairs - m_base);
    if (tid < kBM) {
      const int m = m_base + tid;
      const bool ok = (m < M_or_pairs);
      sh_id[tid] = ok ? m : -1;
      sh_xrow[tid] = ok ? m : -1;
      sh_xsc[tid] = ok ? x_sc[m] : 0.0f;
    }
  }
  __syncthreads();

  const uint32_t* slice_codes = codes + static_cast<size_t>(slice_idx) * n_rt *
                                            CodeCfg<CID>::NWORDS * n_kt;

  // 64 threads partitioned as 4 token-groups (8 tokens each) x 16 row-groups (4
  // rows each = 64 rows).
  const int tw = tid >> 4;      // 0..3 -> tokens tw*8 .. tw*8+7
  const int tc = tid & 15;      // 0..15 -> rows tc*4 .. tc*4+3
  const int r_loc = tid >> 4;   // 0..3 for tile decode
  const int kt_loc = tid & 15;  // 0..15 for tile decode

  int32_t acc[8][4];
  #pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j] = 0;
  }

  const int nrg = min(4, (m_count + 7) >> 3);
  const int a_iters = nrg * 2;

  for (int kt_base = 0; kt_base < n_kt; kt_base += kBK_KT) {
    // Load active rows of A tile (nrg * 8 rows * 16 uint4s = a_iters * 64
    // uint4s -> a_iters iterations per thread).
    for (int i = 0; i < a_iters; ++i) {
      const int idx = tid + i * 64;
      const int mr = idx >> 4;  // 0 .. nrg*8-1
      const int ch = idx & 15;  // 0..15 (1 uint4 = 16 int8s = 1 kt)
      const int xrow = sh_xrow[mr];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (xrow >= 0 && (kt_base + ch) < n_kt) {
        v = *reinterpret_cast<const uint4*>(
            x_i8 + static_cast<int64_t>(xrow) * k + (kt_base + ch) * 16);
      }
      *reinterpret_cast<uint4*>(&lds_a[mr][ch * 4]) = v;
    }

    // Decode 64 weight tiles (4 rt x 16 kt): 1 tile per thread!
    const int rt_t = rt_base + r_loc;
    const int kt_t = kt_base + kt_loc;
    uint32_t* lds_t_ptr = &lds_w[r_loc * 16][kt_loc * 4];
    if (rt_t < n_rt && kt_t < n_kt) {
      decode_tile_soa_to_lds<CID, kLdsWStride>(slice_codes, rt_t, kt_t, n_kt,
                                               lds_t_ptr);
    } else {
  #pragma unroll
      for (int r = 0; r < 16; ++r) {
        uint32_t* d = lds_t_ptr + r * kLdsWStride;
        d[0] = 0u;
        d[1] = 0u;
        d[2] = 0u;
        d[3] = 0u;
      }
    }
    __syncthreads();

    if (tw < nrg) {
      const int k_words = min(64, (n_kt - kt_base) * 4);
      const int r_off = tc * 4;
      const int m_off = tw * 8;
  #pragma unroll 4
      for (int kw = 0; kw < k_words; ++kw) {
        const uint32_t w0 = lds_w[r_off + 0][kw];
        const uint32_t w1 = lds_w[r_off + 1][kw];
        const uint32_t w2 = lds_w[r_off + 2][kw];
        const uint32_t w3 = lds_w[r_off + 3][kw];
  #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
          const uint32_t av = lds_a[m_off + mi][kw];
          acc[mi][0] = sdot4_acc(w0, av, acc[mi][0]);
          acc[mi][1] = sdot4_acc(w1, av, acc[mi][1]);
          acc[mi][2] = sdot4_acc(w2, av, acc[mi][2]);
          acc[mi][3] = sdot4_acc(w3, av, acc[mi][3]);
        }
      }
    }
    __syncthreads();
  }

  if (tw >= nrg) return;
  const int row0 = rt_base * 16 + tc * 4;
  const int total_rows = n_rt * 16;
  if (row0 >= total_rows) return;
  float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  if (apply_row_scale) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (row0 + j < total_rows) sc[j] = row_scale[part_row_base + row0 + j];
    }
  }
  const int m_off = tw * 8;
  const bool full4 = (row0 + 4 <= total_rows) && ((out_stride & 3) == 0) &&
                     (((out_part_off + row0) & 3) == 0);
  #pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    const int pid = sh_id[m_off + mi];
    if (pid >= 0) {
      const float xm = sh_xsc[m_off + mi];
      const int64_t dst_row =
          static_cast<int64_t>(pid) * out_stride + out_part_off + row0;
      if (full4) {
        const __half2 h01 = __halves2half2(
            __float2half_rn(static_cast<float>(acc[mi][0]) * (sc[0] * xm)),
            __float2half_rn(static_cast<float>(acc[mi][1]) * (sc[1] * xm)));
        const __half2 h23 = __halves2half2(
            __float2half_rn(static_cast<float>(acc[mi][2]) * (sc[2] * xm)),
            __float2half_rn(static_cast<float>(acc[mi][3]) * (sc[3] * xm)));
        uint2 u;
        u.x = __builtin_bit_cast(uint32_t, h01);
        u.y = __builtin_bit_cast(uint32_t, h23);
        *reinterpret_cast<uint2*>(out + dst_row) = u;
      } else {
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (row0 + j < total_rows) {
            out[dst_row + j] =
                __float2half_rn(static_cast<float>(acc[mi][j]) * (sc[j] * xm));
          }
        }
      }
    }
  }
}

// Generic prefill / grouped GEMM kernel covering all 33 codecs + mixed-codec +
// custom cb3.
template <bool USE_MOE_ALIGNED>
__global__ void __launch_bounds__(64, 4) hi2v6_prefill_generic_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int x_src_div, const int32_t* __restrict__ sorted_ids,
    const int4* __restrict__ cta_info, const uint32_t* __restrict__ codes,
    const int32_t* __restrict__ tile_off,
    const uint8_t* __restrict__ tile_code_id,
    const float* __restrict__ row_scale, const int8_t* __restrict__ cb3_a,
    const int8_t* __restrict__ cb3_b, const int uniform_cid,
    __half* __restrict__ out, const int M_or_pairs, const int num_experts,
    const int num_parts, const int rows_per_part, const int n_rt,
    const int n_kt, const int k, const int out_stride, const int out_col_off,
    const bool has_cb3_a, const bool has_cb3_b, const bool apply_row_scale) {
  constexpr int kBM = 32;
  constexpr int kBN_RT = 4;
  constexpr int kBK_KT = 16;
  constexpr int kLdsAStride = 68;
  constexpr int kLdsWStride = 65;

  __shared__ uint32_t lds_a[kBM][kLdsAStride];
  __shared__ uint32_t lds_w[kBN_RT * 16][kLdsWStride];
  __shared__ int sh_id[kBM];
  __shared__ int sh_xrow[kBM];
  __shared__ float sh_xsc[kBM];

  const int tid = threadIdx.x;
  int slice_idx = 0;
  int part_row_base = 0;
  int out_part_off = out_col_off;
  int rt_base = 0;
  int m_count = 0;

  if constexpr (USE_MOE_ALIGNED) {
    const int4 ci = cta_info[blockIdx.x];
    if (ci.z <= 0 || ci.x < 0 || ci.x >= num_experts) return;
    const int e = ci.x;
    const int part = static_cast<int>(blockIdx.z);
    slice_idx = e * num_parts + part;
    part_row_base = slice_idx * rows_per_part;
    out_part_off = part * rows_per_part;
    rt_base = static_cast<int>(blockIdx.y) * kBN_RT;
    m_count = ci.z;
    if (rt_base >= n_rt) return;
    if (tid < kBM) {
      const int pid = (tid < ci.z) ? sorted_ids[ci.y + tid] : -1;
      const bool ok = (pid >= 0 && pid < M_or_pairs);
      const int xrow = ok ? (pid / x_src_div) : -1;
      sh_id[tid] = ok ? pid : -1;
      sh_xrow[tid] = xrow;
      sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
    }
  } else {
    rt_base = static_cast<int>(blockIdx.x) * kBN_RT;
    const int m_base = static_cast<int>(blockIdx.y) * kBM;
    if (rt_base >= n_rt || m_base >= M_or_pairs) return;
    m_count = min(kBM, M_or_pairs - m_base);
    if (tid < kBM) {
      const int m = m_base + tid;
      const bool ok = (m < M_or_pairs);
      sh_id[tid] = ok ? m : -1;
      sh_xrow[tid] = ok ? m : -1;
      sh_xsc[tid] = ok ? x_sc[m] : 0.0f;
    }
  }
  __syncthreads();

  const int8_t* cb_a_ptr =
      has_cb3_a ? (cb3_a + (USE_MOE_ALIGNED ? slice_idx * 8 : 0)) : nullptr;
  const int8_t* cb_b_ptr =
      has_cb3_b ? (cb3_b + (USE_MOE_ALIGNED ? slice_idx * 8 : 0)) : nullptr;
  const int nw_unif =
      (uniform_cid >= 0) ? get_code_meta(uniform_cid).n_words : 0;
  const uint32_t* slice_codes_soa =
      (uniform_cid >= 0)
          ? (codes + static_cast<size_t>(slice_idx) * n_rt * nw_unif * n_kt)
          : nullptr;

  const int tw = tid >> 4;
  const int tc = tid & 15;
  const int r_loc = tid >> 4;
  const int kt_loc = tid & 15;

  int32_t acc[8][4];
  #pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j] = 0;
  }

  const int nrg = min(4, (m_count + 7) >> 3);

  for (int kt_base = 0; kt_base < n_kt; kt_base += kBK_KT) {
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = tid + i * 64;
      const int mr = idx >> 4;
      const int ch = idx & 15;
      const int xrow = sh_xrow[mr];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (xrow >= 0 && (kt_base + ch) < n_kt) {
        v = *reinterpret_cast<const uint4*>(
            x_i8 + static_cast<int64_t>(xrow) * k + (kt_base + ch) * 16);
      }
      *reinterpret_cast<uint4*>(&lds_a[mr][ch * 4]) = v;
    }

    const int rt_t = rt_base + r_loc;
    const int kt_t = kt_base + kt_loc;
    uint32_t* lds_t_ptr = &lds_w[r_loc * 16][kt_loc * 4];
    if (rt_t < n_rt && kt_t < n_kt) {
      if (uniform_cid >= 0) {
        const uint32_t* tp =
            slice_codes_soa + static_cast<size_t>(rt_t) * nw_unif * n_kt + kt_t;
        decode_tile_generic_to_lds<true, kLdsWStride>(
            tp, n_kt, uniform_cid, cb_a_ptr, cb_b_ptr, lds_t_ptr);
      } else {
        const int tidx = (slice_idx * n_rt + rt_t) * n_kt + kt_t;
        const uint32_t* tp = codes + tile_off[tidx];
        const int cid = static_cast<int>(tile_code_id[tidx]);
        decode_tile_generic_to_lds<false, kLdsWStride>(tp, 1, cid, cb_a_ptr,
                                                       cb_b_ptr, lds_t_ptr);
      }
    } else {
  #pragma unroll
      for (int r = 0; r < 16; ++r) {
        uint32_t* d = lds_t_ptr + r * kLdsWStride;
        d[0] = 0u;
        d[1] = 0u;
        d[2] = 0u;
        d[3] = 0u;
      }
    }
    __syncthreads();

    if (tw < nrg) {
      const int k_words = min(64, (n_kt - kt_base) * 4);
      const int r_off = tc * 4;
      const int m_off = tw * 8;
  #pragma unroll 4
      for (int kw = 0; kw < k_words; ++kw) {
        const uint32_t w0 = lds_w[r_off + 0][kw];
        const uint32_t w1 = lds_w[r_off + 1][kw];
        const uint32_t w2 = lds_w[r_off + 2][kw];
        const uint32_t w3 = lds_w[r_off + 3][kw];
  #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
          const uint32_t av = lds_a[m_off + mi][kw];
          acc[mi][0] = sdot4_acc(w0, av, acc[mi][0]);
          acc[mi][1] = sdot4_acc(w1, av, acc[mi][1]);
          acc[mi][2] = sdot4_acc(w2, av, acc[mi][2]);
          acc[mi][3] = sdot4_acc(w3, av, acc[mi][3]);
        }
      }
    }
    __syncthreads();
  }

  if (tw >= nrg) return;
  const int row0 = rt_base * 16 + tc * 4;
  const int total_rows = n_rt * 16;
  if (row0 >= total_rows) return;
  float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  if (apply_row_scale) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (row0 + j < total_rows) sc[j] = row_scale[part_row_base + row0 + j];
    }
  }
  const int m_off = tw * 8;
  #pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    const int pid = sh_id[m_off + mi];
    if (pid >= 0) {
      const float xm = sh_xsc[m_off + mi];
      const int64_t dst_row =
          static_cast<int64_t>(pid) * out_stride + out_part_off + row0;
  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (row0 + j < total_rows) {
          out[dst_row + j] =
              __float2half_rn(static_cast<float>(acc[mi][j]) * (sc[j] * xm));
        }
      }
    }
  }
}

// Grouped MoE decode kernel (for BM=1..8 via sorted_ids + expert_ids + ntpp)
__global__ void __launch_bounds__(64, 4) hi2v6_moe_grouped_decode_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int x_src_div, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ ntpp,
    const uint32_t* __restrict__ codes, const int32_t* __restrict__ tile_off,
    const uint8_t* __restrict__ tile_code_id,
    const float* __restrict__ row_scale, const int8_t* __restrict__ cb3_a,
    const int8_t* __restrict__ cb3_b, const int uniform_cid,
    __half* __restrict__ out, const int block_size_m, const int pairs,
    const int num_experts, const int num_parts, const int rows_per_part,
    const int n_rt, const int n_kt, const int k, const bool has_cb3_a,
    const bool has_cb3_b) {
  __shared__ int32_t smem_red[16][2];
  const int bid = static_cast<int>(blockIdx.x);
  if (bid * block_size_m >= ntpp[0]) return;
  const int e = expert_ids[bid];
  const int tid = threadIdx.x;
  const int rt = static_cast<int>(blockIdx.y);
  const int part = static_cast<int>(blockIdx.z);
  if (rt >= n_rt) return;

  const int out_stride = num_parts * rows_per_part;
  const int out_part_off = part * rows_per_part;
  if (e < 0 || e >= num_experts) {
    if (tid < 16) {
      for (int m = 0; m < block_size_m; ++m) {
        const int pid = sorted_ids[bid * block_size_m + m];
        if (pid >= 0 && pid < pairs) {
          out[static_cast<int64_t>(pid) * out_stride + out_part_off + rt * 16 +
              tid] = __float2half(0.0f);
        }
      }
    }
    return;
  }

  const int slice_idx = e * num_parts + part;
  const int part_row_base = slice_idx * rows_per_part;
  const int8_t* cb_a_ptr = has_cb3_a ? (cb3_a + slice_idx * 8) : nullptr;
  const int8_t* cb_b_ptr = has_cb3_b ? (cb3_b + slice_idx * 8) : nullptr;

  int pids[8];
  int xids[8];
  const uint32_t* xap[8];
  for (int m = 0; m < block_size_m; ++m) {
    const int pid = sorted_ids[bid * block_size_m + m];
    pids[m] = pid;
    const bool ok = (pid >= 0 && pid < pairs);
    const int xid = ok ? (pid / x_src_div) : -1;
    xids[m] = xid;
    xap[m] = ok ? reinterpret_cast<const uint32_t*>(
                      x_i8 + static_cast<int64_t>(xid) * k)
                : nullptr;
  }

  const int nw_unif =
      (uniform_cid >= 0) ? get_code_meta(uniform_cid).n_words : 0;
  const uint32_t* slice_codes_soa =
      (uniform_cid >= 0)
          ? (codes + static_cast<size_t>(slice_idx) * n_rt * nw_unif * n_kt)
          : nullptr;

  for (int m = 0; m < block_size_m; ++m) {
    if (xap[m] == nullptr) continue;
    int32_t acc[16];
  #pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0;
    if (uniform_cid >= 0) {
      for (int kt = tid; kt < n_kt; kt += 64) {
        const uint32_t* xp = xap[m] + kt * 4;
        const uint32_t* tp =
            slice_codes_soa + static_cast<size_t>(rt) * nw_unif * n_kt + kt;
        dot_tile_generic<true>(tp, n_kt, uniform_cid, cb_a_ptr, cb_b_ptr, xp[0],
                               xp[1], xp[2], xp[3], acc);
      }
    } else {
      const int base_tile = (slice_idx * n_rt + rt) * n_kt;
      for (int kt = tid; kt < n_kt; kt += 64) {
        const int tidx = base_tile + kt;
        const uint32_t* xp = xap[m] + kt * 4;
        const uint32_t* tp = codes + tile_off[tidx];
        const int cid = static_cast<int>(tile_code_id[tidx]);
        dot_tile_generic<false>(tp, 1, cid, cb_a_ptr, cb_b_ptr, xp[0], xp[1],
                                xp[2], xp[3], acc);
      }
    }
    const int wave = tid >> 5;
    const int lane = tid & 31;
  #pragma unroll
    for (int r = 0; r < 16; ++r) {
      int32_t v = acc[r];
  #pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
      if (lane == 0) smem_red[r][wave] = v;
    }
    __syncthreads();
    if (tid < 16) {
      const int row = rt * 16 + tid;
      const float val =
          static_cast<float>(smem_red[tid][0] + smem_red[tid][1]) *
          (x_sc[xids[m]] * row_scale[part_row_base + row]);
      out[static_cast<int64_t>(pids[m]) * out_stride + out_part_off + row] =
          __float2half_rn(val);
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 1b. K-4 Vectorized Row-Streaming Decode Kernel (zero LDS, zero barriers)
// ---------------------------------------------------------------------------
// Supports KSC == 8, FBITS <= 2, (n_kt & 3) == 0, n_kt <= 128, 16B-aligned SoA.
template <int CID, int RT_PER_CTA, int K4_THREADS, bool USE_MOE_DIRECT>
__global__ void __launch_bounds__(RT_PER_CTA* K4_THREADS, 6)
    hi2v6_decode_vec4_soa_kernel(
        const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
        const int x_src_div, const int32_t* __restrict__ eids_flat,
        const uint32_t* __restrict__ codes, const float* __restrict__ row_scale,
        __half* __restrict__ out, const int M_or_pairs, const int n_rt,
        const int n_kt, const int k, const int out_stride,
        const int out_col_off, const int num_experts, const int num_parts,
        const int rows_per_part, const bool apply_row_scale) {
  constexpr int NWORDS = CodeCfg<CID>::NWORDS;
  constexpr int FBITS = CodeCfg<CID>::FBITS;
  [[maybe_unused]] constexpr int FAM = CodeCfg<CID>::FAM;
  [[maybe_unused]] constexpr int DELTA = CodeCfg<CID>::DELTA;
  [[maybe_unused]] constexpr int CBPCT = CodeCfg<CID>::CBPCT;
  [[maybe_unused]] constexpr int WC = 16;

  const int tid = threadIdx.x;
  const int g_idx = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int part = USE_MOE_DIRECT ? static_cast<int>(blockIdx.z) : 0;
  if (m >= M_or_pairs) return;

  const int rt_local = tid / K4_THREADS;
  const int ktid = tid & (K4_THREADS - 1);
  const int rt = g_idx * RT_PER_CTA + rt_local;

  int slice_idx = 0;
  int part_row_base = 0;
  int out_part_off = out_col_off;
  int xid = m;

  if constexpr (USE_MOE_DIRECT) {
    const int e = eids_flat[m];
    out_part_off = part * rows_per_part;
    if (e < 0 || e >= num_experts) {
      if (rt < n_rt) {
        if constexpr (K4_THREADS == 8) {
          out[static_cast<int64_t>(m) * out_stride + out_part_off + rt * 16 +
              ktid] = __float2half(0.0f);
          out[static_cast<int64_t>(m) * out_stride + out_part_off + rt * 16 +
              ktid + 8] = __float2half(0.0f);
        } else if (ktid < 16) {
          out[static_cast<int64_t>(m) * out_stride + out_part_off + rt * 16 +
              ktid] = __float2half(0.0f);
        }
      }
      return;
    }
    slice_idx = e * num_parts + part;
    part_row_base = slice_idx * rows_per_part;
    xid = m / x_src_div;
  }

  if (rt >= n_rt) return;

  const int n_kt4 = n_kt >> 2;
  const bool active_k = (ktid < n_kt4);
  uint4 xa0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xa1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xa2 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xa3 = make_uint4(0u, 0u, 0u, 0u);
  if (active_k) {
    const uint4* xp = reinterpret_cast<const uint4*>(
        x_i8 + static_cast<int64_t>(xid) * k + ktid * 64);
    xa0 = xp[0];
    xa1 = xp[1];
    xa2 = xp[2];
    xa3 = xp[3];
  }
  const uint32_t* slice_codes =
      codes + static_cast<size_t>(slice_idx) * n_rt * NWORDS * n_kt;

  int32_t my_val0 = 0;
  [[maybe_unused]] int32_t my_val1 = 0;

  auto finish_row = [&](int r, int32_t v) {
  #pragma unroll
    for (int off = K4_THREADS >> 1; off > 0; off >>= 1) {
      v += __shfl_xor(v, off, K4_THREADS);
    }
    if constexpr (K4_THREADS == 8) {
      if (ktid == (r & 7)) {
        if (r < 8)
          my_val0 = v;
        else
          my_val1 = v;
      }
    } else {
      if (ktid == r) my_val0 = v;
    }
  };

  auto dot_f1_phase = [&](uint32_t p_w, uint32_t c_w, uint32_t f_w, int bit_off,
                          const uint4& xa, int32_t v) {
    v = sdot4_acc(
        decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 0>(
            (p_w << 8) | (c_w >> 24), (f_w >> (bit_off + 0)) & 0x01010101u),
        xa.x, v);
    v = sdot4_acc(
        decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 1>(
            (p_w << 16) | (c_w >> 16), (f_w >> (bit_off + 1)) & 0x01010101u),
        xa.y, v);
    v = sdot4_acc(decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 2>(
                      c_w >> 8, (f_w >> (bit_off + 2)) & 0x01010101u),
                  xa.z, v);
    v = sdot4_acc(decode_u24_step_fast<FAM, 1, DELTA, CBPCT, 3>(
                      c_w, (f_w >> (bit_off + 3)) & 0x01010101u),
                  xa.w, v);
    return v;
  };

  auto dot_ksc8_phase = [&](uint32_t p_w, uint32_t c_w, uint32_t f_w,
                            const uint4& xa, int32_t v) {
    v = sdot4_acc(decode_ksc8_step<CID, 0>((p_w << 8) | (c_w >> 24), f_w), xa.x,
                  v);
    v = sdot4_acc(decode_ksc8_step<CID, 1>((p_w << 16) | (c_w >> 16), f_w),
                  xa.y, v);
    v = sdot4_acc(decode_ksc8_step<CID, 2>(c_w >> 8, f_w), xa.z, v);
    v = sdot4_acc(decode_ksc8_step<CID, 3>(c_w, f_w), xa.w, v);
    return v;
  };

  uint4 prev = active_k ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt, 15)
                        : make_uint4(0u, 0u, 0u, 0u);
  if constexpr (FBITS == 1) {
  #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
      uint4 c0 =
          active_k ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt, 2 * g + 0)
                   : make_uint4(0u, 0u, 0u, 0u);
      uint4 c1 =
          active_k ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt, 2 * g + 1)
                   : make_uint4(0u, 0u, 0u, 0u);
      uint4 f = active_k
                    ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt, WC + g)
                    : make_uint4(0u, 0u, 0u, 0u);
      int32_t v0 = 0;
      if (active_k) {
        v0 = dot_f1_phase(prev.x, c0.x, f.x, 0, xa0, v0);
        v0 = dot_f1_phase(prev.y, c0.y, f.y, 0, xa1, v0);
        v0 = dot_f1_phase(prev.z, c0.z, f.z, 0, xa2, v0);
        v0 = dot_f1_phase(prev.w, c0.w, f.w, 0, xa3, v0);
      }
      finish_row(2 * g + 0, v0);

      int32_t v1 = 0;
      if (active_k) {
        v1 = dot_f1_phase(c0.x, c1.x, f.x, 4, xa0, v1);
        v1 = dot_f1_phase(c0.y, c1.y, f.y, 4, xa1, v1);
        v1 = dot_f1_phase(c0.z, c1.z, f.z, 4, xa2, v1);
        v1 = dot_f1_phase(c0.w, c1.w, f.w, 4, xa3, v1);
      }
      finish_row(2 * g + 1, v1);
      prev = c1;
    }
  } else {
  #pragma unroll 2
    for (int r = 0; r < 16; ++r) {
      uint4 cw = active_k ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt, r)
                          : make_uint4(0u, 0u, 0u, 0u);
      uint4 fw = (FBITS == 2 && active_k)
                     ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt, WC + r)
                     : make_uint4(0u, 0u, 0u, 0u);
      int32_t v = 0;
      if (active_k) {
        v = dot_ksc8_phase(prev.x, cw.x, fw.x, xa0, v);
        v = dot_ksc8_phase(prev.y, cw.y, fw.y, xa1, v);
        v = dot_ksc8_phase(prev.z, cw.z, fw.z, xa2, v);
        v = dot_ksc8_phase(prev.w, cw.w, fw.w, xa3, v);
      }
      prev = cw;
      finish_row(r, v);
    }
  }

  const float xs = x_sc[xid];
  if constexpr (K4_THREADS == 8) {
    const int row0 = rt * 16 + ktid;
    const int row1 = row0 + 8;
    const float rs0 = apply_row_scale ? row_scale[part_row_base + row0] : 1.0f;
    const float rs1 = apply_row_scale ? row_scale[part_row_base + row1] : 1.0f;
    out[static_cast<int64_t>(m) * out_stride + out_part_off + row0] =
        __float2half_rn(static_cast<float>(my_val0) * (xs * rs0));
    out[static_cast<int64_t>(m) * out_stride + out_part_off + row1] =
        __float2half_rn(static_cast<float>(my_val1) * (xs * rs1));
  } else {
    if (ktid < 16) {
      const int row = rt * 16 + ktid;
      const float rs = apply_row_scale ? row_scale[part_row_base + row] : 1.0f;
      out[static_cast<int64_t>(m) * out_stride + out_part_off + row] =
          __float2half_rn(static_cast<float>(my_val0) * (xs * rs));
    }
  }
}

// ---------------------------------------------------------------------------
// 1c. K-4 Vectorized Zero-lds_w Small-M MoE Prefill & Grouped Kernel (BM <= 8)
// ---------------------------------------------------------------------------
template <int CID, int RT_PER_CTA, int K4_THREADS, bool USE_CTA_INFO>
__global__ void __launch_bounds__(64, 4) hi2v6_moe_vec4_lds_a_soa_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int x_src_div, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ ntpp,
    const int4* __restrict__ cta_info, const uint32_t* __restrict__ codes,
    const float* __restrict__ row_scale, __half* __restrict__ out,
    const int block_size_m, const int pairs, const int num_experts,
    const int num_parts, const int rows_per_part, const int n_rt,
    const int n_kt, const int k) {
  constexpr int NWORDS = CodeCfg<CID>::NWORDS;
  constexpr int FBITS = CodeCfg<CID>::FBITS;
  [[maybe_unused]] constexpr int FAM = CodeCfg<CID>::FAM;
  [[maybe_unused]] constexpr int DELTA = CodeCfg<CID>::DELTA;
  [[maybe_unused]] constexpr int CBPCT = CodeCfg<CID>::CBPCT;
  [[maybe_unused]] constexpr int WC = 16;

  __shared__ uint4 lds_a[8][4][K4_THREADS];
  __shared__ __half sh_out[RT_PER_CTA][8][16];
  __shared__ int sh_id[8];
  __shared__ int sh_xrow[8];
  __shared__ float sh_xsc[8];

  const int bid = static_cast<int>(blockIdx.x);
  const int g_idx = static_cast<int>(blockIdx.y);
  const int part = static_cast<int>(blockIdx.z);
  if (g_idx * RT_PER_CTA >= n_rt) return;

  const int tid = threadIdx.x;
  int e = -1;
  int total_count = 0;
  int base_off = 0;
  if constexpr (USE_CTA_INFO) {
    const int4 ci = cta_info[bid];
    e = ci.x;
    total_count = ci.z;
    base_off = ci.y;
    if (total_count <= 0 || e < 0 || e >= num_experts) return;
  } else {
    if (bid * block_size_m >= ntpp[0]) return;
    e = expert_ids[bid];
    total_count = block_size_m;
    base_off = bid * block_size_m;
  }

  const int out_stride = num_parts * rows_per_part;
  const int out_part_off = part * rows_per_part;

  if constexpr (!USE_CTA_INFO) {
    if (e < 0 || e >= num_experts) {
      if (tid < RT_PER_CTA * 8) {
        const int rloc = tid >> 3;
        const int r2 = tid & 7;
        const int rt_ep = g_idx * RT_PER_CTA + rloc;
        if (rt_ep < n_rt) {
          const int col_off = out_part_off + rt_ep * 16 + r2 * 2;
          const __half2 z2 =
              __halves2half2(__float2half(0.0f), __float2half(0.0f));
          for (int m = 0; m < block_size_m; ++m) {
            const int pid = sorted_ids[base_off + m];
            if (pid >= 0 && pid < pairs) {
              *reinterpret_cast<__half2*>(
                  out + static_cast<int64_t>(pid) * out_stride + col_off) = z2;
            }
          }
        }
      }
      return;
    }
  }

  const int rt_local = tid / K4_THREADS;
  const int ktid = tid & (K4_THREADS - 1);
  const int rt = g_idx * RT_PER_CTA + rt_local;
  const int n_kt4 = n_kt >> 2;
  const bool valid_rt = (rt < n_rt);
  const bool active_w = valid_rt && (ktid < n_kt4);

  const int slice_idx = e * num_parts + part;
  const int part_row_base = slice_idx * rows_per_part;
  const uint32_t* slice_codes =
      codes + static_cast<size_t>(slice_idx) * n_rt * NWORDS * n_kt;

  for (int m_base = 0; m_base < total_count; m_base += 8) {
    const int rem = total_count - m_base;
    const int m_cnt = (rem < 8) ? rem : 8;
    if (tid < 8) {
      const int pid = (tid < m_cnt) ? sorted_ids[base_off + m_base + tid] : -1;
      const bool ok = (pid >= 0 && pid < pairs);
      const int xrow = ok ? (pid / x_src_div) : -1;
      sh_id[tid] = ok ? pid : -1;
      sh_xrow[tid] = xrow;
      sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
    }
    __syncthreads();

    for (int m = 0; m < m_cnt; ++m) {
      const int xrow = sh_xrow[m];
      if (xrow >= 0) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            x_i8 + static_cast<int64_t>(xrow) * k);
        for (int idx = tid; idx < n_kt; idx += 64) {
          lds_a[m][idx & 3][idx >> 2] = xp[idx];
        }
      }
    }
    __syncthreads();

    auto dot_row_all_m = [&](int r, const uint32_t (&q)[4][4]) {
      const float rs = valid_rt ? row_scale[part_row_base + rt * 16 + r] : 0.0f;
      for (int m = 0; m < m_cnt; ++m) {
        if (sh_id[m] < 0) continue;
        int32_t v = 0;
        if (active_w) {
  #pragma unroll
          for (int s = 0; s < 4; ++s) {
            const uint4 a = lds_a[m][s][ktid];
            v = sdot4_acc(q[s][0], a.x, v);
            v = sdot4_acc(q[s][1], a.y, v);
            v = sdot4_acc(q[s][2], a.z, v);
            v = sdot4_acc(q[s][3], a.w, v);
          }
        }
  #pragma unroll
        for (int off = K4_THREADS >> 1; off > 0; off >>= 1) {
          v += __shfl_xor(v, off, K4_THREADS);
        }
        if (ktid == 0 && valid_rt) {
          sh_out[rt_local][m][r] =
              __float2half_rn(static_cast<float>(v) * (sh_xsc[m] * rs));
        }
      }
    };

    uint4 prev = active_w ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt, 15)
                          : make_uint4(0u, 0u, 0u, 0u);
    if constexpr (FBITS == 1) {
  #pragma unroll 1
      for (int g = 0; g < 8; ++g) {
        uint4 c0 = active_w ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt,
                                                  2 * g + 0)
                            : make_uint4(0u, 0u, 0u, 0u);
        uint4 c1 = active_w ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt,
                                                  2 * g + 1)
                            : make_uint4(0u, 0u, 0u, 0u);
        uint4 f = active_w
                      ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt, WC + g)
                      : make_uint4(0u, 0u, 0u, 0u);
        uint32_t q[4][4];
        decode_f1_u4_row<FAM, DELTA, CBPCT, 0>(prev, c0, f, q);
        dot_row_all_m(2 * g + 0, q);
        decode_f1_u4_row<FAM, DELTA, CBPCT, 4>(c0, c1, f, q);
        dot_row_all_m(2 * g + 1, q);
        prev = c1;
      }
    } else {
  #pragma unroll 1
      for (int r = 0; r < 16; ++r) {
        uint4 cw = active_w
                       ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt, r)
                       : make_uint4(0u, 0u, 0u, 0u);
        uint4 fw =
            (FBITS == 2 && active_w)
                ? load_soa_u4<NWORDS>(slice_codes, rt, ktid, n_kt, WC + r)
                : make_uint4(0u, 0u, 0u, 0u);
        uint32_t q[4][4];
        decode_ksc8_u4_row<CID>(prev, cw, fw, q);
        prev = cw;
        dot_row_all_m(r, q);
      }
    }

    __syncthreads();
    if (tid < RT_PER_CTA * 8) {
      const int rloc = tid >> 3;
      const int r2 = tid & 7;
      const int rt_ep = g_idx * RT_PER_CTA + rloc;
      if (rt_ep < n_rt) {
        const int col_off = out_part_off + rt_ep * 16 + r2 * 2;
        for (int m = 0; m < m_cnt; ++m) {
          const int pid = sh_id[m];
          if (pid >= 0) {
            const __half2 h2 = __halves2half2(sh_out[rloc][m][r2 * 2],
                                              sh_out[rloc][m][r2 * 2 + 1]);
            *reinterpret_cast<__half2*>(
                out + static_cast<int64_t>(pid) * out_stride + col_off) = h2;
          }
        }
      }
    }
    if (m_base + 8 < total_count) __syncthreads();
  }
}

__global__ void __launch_bounds__(32)
    hi2v6_moe_reduce_vec8_kernel(const __half* __restrict__ rows,
                                 const float* __restrict__ topk_w,
                                 const int32_t* __restrict__ expert_ids_flat,
                                 __half* __restrict__ out, const int T,
                                 const int top_k, const int H) {
  const int h8 = (static_cast<int>(blockIdx.x) * 32 + threadIdx.x) * 8;
  const int t = static_cast<int>(blockIdx.y);
  if (t >= T || h8 >= H) return;

  const __half* base_rows = rows + static_cast<int64_t>(t) * top_k * H + h8;
  const float* tw = topk_w + static_cast<int64_t>(t) * top_k;
  const int32_t* eid_t =
      (expert_ids_flat != nullptr)
          ? (expert_ids_flat + static_cast<int64_t>(t) * top_k)
          : nullptr;

  typedef _Float16 v2h __attribute__((ext_vector_type(2)));
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int j = 0; j < top_k; ++j) {
    if (eid_t != nullptr && eid_t[j] < 0) continue;
    const float w = tw[j];
    const uint4 rv = *reinterpret_cast<const uint4*>(
        base_rows + static_cast<int64_t>(j) * H);
    const v2h h01 = __builtin_bit_cast(v2h, rv.x);
    const v2h h23 = __builtin_bit_cast(v2h, rv.y);
    const v2h h45 = __builtin_bit_cast(v2h, rv.z);
    const v2h h67 = __builtin_bit_cast(v2h, rv.w);
    acc[0] += static_cast<float>(h01[0]) * w;
    acc[1] += static_cast<float>(h01[1]) * w;
    acc[2] += static_cast<float>(h23[0]) * w;
    acc[3] += static_cast<float>(h23[1]) * w;
    acc[4] += static_cast<float>(h45[0]) * w;
    acc[5] += static_cast<float>(h45[1]) * w;
    acc[6] += static_cast<float>(h67[0]) * w;
    acc[7] += static_cast<float>(h67[1]) * w;
  }
  uint4 packed;
  packed.x = __builtin_bit_cast(
      uint32_t,
      __halves2half2(__float2half_rn(acc[0]), __float2half_rn(acc[1])));
  packed.y = __builtin_bit_cast(
      uint32_t,
      __halves2half2(__float2half_rn(acc[2]), __float2half_rn(acc[3])));
  packed.z = __builtin_bit_cast(
      uint32_t,
      __halves2half2(__float2half_rn(acc[4]), __float2half_rn(acc[5])));
  packed.w = __builtin_bit_cast(
      uint32_t,
      __halves2half2(__float2half_rn(acc[6]), __float2half_rn(acc[7])));
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(t) * H + h8) = packed;
}

__global__ void __launch_bounds__(32)
    hi2v6_moe_reduce_scalar_kernel(const __half* __restrict__ rows,
                                   const float* __restrict__ topk_w,
                                   const int32_t* __restrict__ expert_ids_flat,
                                   __half* __restrict__ out, const int T,
                                   const int top_k, const int H) {
  const int h = static_cast<int>(blockIdx.x) * 32 + threadIdx.x;
  const int t = static_cast<int>(blockIdx.y);
  if (t >= T || h >= H) return;

  const __half* base_rows = rows + static_cast<int64_t>(t) * top_k * H + h;
  const float* tw = topk_w + static_cast<int64_t>(t) * top_k;
  const int32_t* eid_t =
      (expert_ids_flat != nullptr)
          ? (expert_ids_flat + static_cast<int64_t>(t) * top_k)
          : nullptr;
  float acc = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    if (eid_t != nullptr && eid_t[j] < 0) continue;
    acc += __half2float(base_rows[static_cast<int64_t>(j) * H]) * tw[j];
  }
  out[static_cast<int64_t>(t) * H + h] = __float2half_rn(acc);
}

#else  // non-gfx1030 HIP device pass stubs

template <int CID, int RT_PER_CTA, bool USE_MOE_DIRECT>
__global__ void hi2v6_decode_soa_kernel(const int8_t*, const float*, const int,
                                        const int32_t*, const uint32_t*,
                                        const float*, __half*, const int,
                                        const int, const int, const int,
                                        const int, const int, const int,
                                        const int, const int, const bool) {}

template <int CID, int RT_PER_CTA, int K4_THREADS, bool USE_MOE_DIRECT>
__global__ void hi2v6_decode_vec4_soa_kernel(
    const int8_t*, const float*, const int, const int32_t*, const uint32_t*,
    const float*, __half*, const int, const int, const int, const int,
    const int, const int, const int, const int, const int, const bool) {}

template <int CID, int RT_PER_CTA, int K4_THREADS, bool USE_CTA_INFO>
__global__ void hi2v6_moe_vec4_lds_a_soa_kernel(
    const int8_t*, const float*, const int, const int32_t*, const int32_t*,
    const int32_t*, const int4*, const uint32_t*, const float*, __half*,
    const int, const int, const int, const int, const int, const int, const int,
    const int) {}

template <bool USE_MOE_DIRECT>
__global__ void hi2v6_decode_generic_kernel(
    const int8_t*, const float*, const int, const int32_t*, const uint32_t*,
    const int32_t*, const uint8_t*, const float*, const int8_t*, const int8_t*,
    const int, __half*, const int, const int, const int, const int, const int,
    const int, const int, const int, const int, const bool, const bool,
    const bool) {}

template <int CID, bool USE_MOE_ALIGNED>
__global__ void hi2v6_prefill_soa_kernel(const int8_t*, const float*, const int,
                                         const int32_t*, const int4*,
                                         const uint32_t*, const float*, __half*,
                                         const int, const int, const int,
                                         const int, const int, const int,
                                         const int, const int, const int,
                                         const bool) {}

template <bool USE_MOE_ALIGNED>
__global__ void hi2v6_prefill_generic_kernel(
    const int8_t*, const float*, const int, const int32_t*, const int4*,
    const uint32_t*, const int32_t*, const uint8_t*, const float*,
    const int8_t*, const int8_t*, const int, __half*, const int, const int,
    const int, const int, const int, const int, const int, const int, const int,
    const bool, const bool, const bool) {}

__global__ void hi2v6_moe_grouped_decode_kernel(
    const int8_t*, const float*, const int, const int32_t*, const int32_t*,
    const int32_t*, const uint32_t*, const int32_t*, const uint8_t*,
    const float*, const int8_t*, const int8_t*, const int, __half*, const int,
    const int, const int, const int, const int, const int, const int, const int,
    const bool, const bool) {}

__global__ void hi2v6_moe_reduce_vec8_kernel(const __half*, const float*,
                                             const int32_t*, __half*, const int,
                                             const int, const int) {}

__global__ void hi2v6_moe_reduce_scalar_kernel(const __half*, const float*,
                                               const int32_t*, __half*,
                                               const int, const int,
                                               const int) {}

#endif  // __HIP__V6_RDNA2__ || !__HIP_DEVICE_COMPILE__

namespace {

inline bool can_use_stream_ksc8(int cid, bool has_cb3_a, bool has_cb3_b) {
  if (has_cb3_a || has_cb3_b) return false;
  switch (cid) {
    case 1:
    case 6:
    case 7:
    case 9:
    case 13:
    case 14:
    case 16:
    case 19:
      return true;
    default:
      return false;
  }
}

template <bool USE_MOE_DIRECT>
bool dispatch_decode_vec4_soa_fast(
    int cid, hipStream_t stream, const int8_t* x_p, const float* xsc_p,
    int x_src_div, const int32_t* eids_p, const uint32_t* c_p,
    const float* rs_p, __half* o_p, int m_or_pairs, int n_rt, int n_kt, int k,
    int out_stride, int out_col_off, int num_experts, int num_parts,
    int rows_per_part, bool apply_row_scale) {
  auto launch_cfg = [&]<int C>() -> bool {
#define HI2V6_VEC4_DEC(RT, K4)                                               \
  do {                                                                       \
    dim3 grid(static_cast<unsigned>((n_rt + (RT) - 1) / (RT)),               \
              static_cast<unsigned>(m_or_pairs),                             \
              USE_MOE_DIRECT ? static_cast<unsigned>(num_parts) : 1u);       \
    hi2v6_decode_vec4_soa_kernel<C, RT, K4, USE_MOE_DIRECT>                  \
        <<<grid, dim3((RT) * (K4)), 0, stream>>>(                            \
            x_p, xsc_p, x_src_div, eids_p, c_p, rs_p, o_p, m_or_pairs, n_rt, \
            n_kt, k, out_stride, out_col_off, num_experts, num_parts,        \
            rows_per_part, apply_row_scale);                                 \
    return true;                                                             \
  } while (0)
    if (n_kt <= 32) HI2V6_VEC4_DEC(8, 8);
    if (n_kt <= 64) HI2V6_VEC4_DEC(4, 16);
    if (n_kt <= 128) HI2V6_VEC4_DEC(2, 32);
    return false;
#undef HI2V6_VEC4_DEC
  };
  switch (cid) {
    case 9:
      return launch_cfg.template operator()<9>();
    case 6:
      return launch_cfg.template operator()<6>();
    case 1:
      return launch_cfg.template operator()<1>();
    case 7:
      return launch_cfg.template operator()<7>();
    case 13:
      return launch_cfg.template operator()<13>();
    case 14:
      return launch_cfg.template operator()<14>();
    case 16:
      return launch_cfg.template operator()<16>();
    case 19:
      return launch_cfg.template operator()<19>();
    default:
      return false;
  }
}

template <bool USE_CTA_INFO>
bool dispatch_moe_vec4_lds_a_fast(
    int cid, int n_blocks_or_ctas, hipStream_t stream, const int8_t* x_p,
    const float* xsc_p, int x_src_div, const int32_t* s_p, const int32_t* e_p,
    const int32_t* nt_p, const int4* ci_p, const uint32_t* c_p,
    const float* rs_p, __half* o_p, int block_size_m, int pairs,
    int num_experts, int num_parts, int rows_per_part, int n_rt, int n_kt,
    int k) {
  auto launch_cfg = [&]<int C>() -> bool {
#define HI2V6_VEC4_BM8(RT, K4)                                                 \
  do {                                                                         \
    dim3 grid(static_cast<unsigned>(n_blocks_or_ctas),                         \
              static_cast<unsigned>((n_rt + (RT) - 1) / (RT)),                 \
              static_cast<unsigned>(num_parts));                               \
    hi2v6_moe_vec4_lds_a_soa_kernel<C, RT, K4, USE_CTA_INFO>                   \
        <<<grid, dim3(64), 0, stream>>>(x_p, xsc_p, x_src_div, s_p, e_p, nt_p, \
                                        ci_p, c_p, rs_p, o_p, block_size_m,    \
                                        pairs, num_experts, num_parts,         \
                                        rows_per_part, n_rt, n_kt, k);         \
    return true;                                                               \
  } while (0)
    if (n_kt <= 32) HI2V6_VEC4_BM8(8, 8);
    if (n_kt <= 64) HI2V6_VEC4_BM8(4, 16);
    if (n_kt <= 128) HI2V6_VEC4_BM8(2, 32);
    return false;
#undef HI2V6_VEC4_BM8
  };
  switch (cid) {
    case 9:
      return launch_cfg.template operator()<9>();
    case 6:
      return launch_cfg.template operator()<6>();
    case 1:
      return launch_cfg.template operator()<1>();
    case 7:
      return launch_cfg.template operator()<7>();
    case 13:
      return launch_cfg.template operator()<13>();
    case 14:
      return launch_cfg.template operator()<14>();
    case 16:
      return launch_cfg.template operator()<16>();
    case 19:
      return launch_cfg.template operator()<19>();
    default:
      return false;
  }
}

inline bool can_use_fast_template(int cid, bool has_cb3_a, bool has_cb3_b) {
  if (has_cb3_a || has_cb3_b) return false;
  switch (cid) {
    case 1:
    case 6:
    case 7:
    case 9:
    case 10:
    case 11:
    case 12:
    case 13:
    case 14:
    case 16:
    case 18:
    case 19:
    case 21:
    case 22:
    case 23:
    case 24:
    case 25:
    case 28:
    case 29:
    case 30:
    case 31:
    case 32:
      return true;
    default:
      return false;
  }
}

template <int RT_PER_CTA, bool USE_MOE_DIRECT>
bool dispatch_decode_soa_fast(int cid, dim3 grid, hipStream_t stream,
                              const int8_t* x_p, const float* xsc_p,
                              int x_src_div, const int32_t* eids_p,
                              const uint32_t* c_p, const float* rs_p,
                              __half* o_p, int m_or_pairs, int n_rt, int n_kt,
                              int k, int out_stride, int out_col_off,
                              int num_experts, int num_parts, int rows_per_part,
                              bool apply_row_scale) {
#define HI2V6_LAUNCH_DEC(C)                                                \
  hi2v6_decode_soa_kernel<C, RT_PER_CTA, USE_MOE_DIRECT>                   \
      <<<grid, dim3(64), 0, stream>>>(                                     \
          x_p, xsc_p, x_src_div, eids_p, c_p, rs_p, o_p, m_or_pairs, n_rt, \
          n_kt, k, out_stride, out_col_off, num_experts, num_parts,        \
          rows_per_part, apply_row_scale);                                 \
  return true

  switch (cid) {
    case 9:
      HI2V6_LAUNCH_DEC(9);
    case 10:
      HI2V6_LAUNCH_DEC(10);
    case 6:
      HI2V6_LAUNCH_DEC(6);
    case 1:
      HI2V6_LAUNCH_DEC(1);
    case 7:
      HI2V6_LAUNCH_DEC(7);
    case 11:
      HI2V6_LAUNCH_DEC(11);
    case 12:
      HI2V6_LAUNCH_DEC(12);
    case 13:
      HI2V6_LAUNCH_DEC(13);
    case 14:
      HI2V6_LAUNCH_DEC(14);
    case 16:
      HI2V6_LAUNCH_DEC(16);
    case 18:
      HI2V6_LAUNCH_DEC(18);
    case 19:
      HI2V6_LAUNCH_DEC(19);
    case 21:
      HI2V6_LAUNCH_DEC(21);
    case 22:
      HI2V6_LAUNCH_DEC(22);
    case 23:
      HI2V6_LAUNCH_DEC(23);
    case 24:
      HI2V6_LAUNCH_DEC(24);
    case 25:
      HI2V6_LAUNCH_DEC(25);
    case 28:
      HI2V6_LAUNCH_DEC(28);
    case 29:
      HI2V6_LAUNCH_DEC(29);
    case 30:
      HI2V6_LAUNCH_DEC(30);
    case 31:
      HI2V6_LAUNCH_DEC(31);
    case 32:
      HI2V6_LAUNCH_DEC(32);
    default:
      return false;
  }
#undef HI2V6_LAUNCH_DEC
}

template <bool USE_MOE_ALIGNED>
bool dispatch_prefill_soa_fast(
    int cid, dim3 grid, hipStream_t stream, const int8_t* x_p,
    const float* xsc_p, int x_src_div, const int32_t* s_p, const int4* ci_p,
    const uint32_t* c_p, const float* rs_p, __half* o_p, int m_or_pairs,
    int num_experts, int num_parts, int rows_per_part, int n_rt, int n_kt,
    int k, int out_stride, int out_col_off, bool apply_row_scale) {
#define HI2V6_LAUNCH_PRE(C)                                                    \
  hi2v6_prefill_soa_kernel<C, USE_MOE_ALIGNED><<<grid, dim3(64), 0, stream>>>( \
      x_p, xsc_p, x_src_div, s_p, ci_p, c_p, rs_p, o_p, m_or_pairs,            \
      num_experts, num_parts, rows_per_part, n_rt, n_kt, k, out_stride,        \
      out_col_off, apply_row_scale);                                           \
  return true

  switch (cid) {
    case 9:
      HI2V6_LAUNCH_PRE(9);
    case 10:
      HI2V6_LAUNCH_PRE(10);
    case 6:
      HI2V6_LAUNCH_PRE(6);
    case 1:
      HI2V6_LAUNCH_PRE(1);
    case 7:
      HI2V6_LAUNCH_PRE(7);
    case 11:
      HI2V6_LAUNCH_PRE(11);
    case 12:
      HI2V6_LAUNCH_PRE(12);
    case 13:
      HI2V6_LAUNCH_PRE(13);
    case 14:
      HI2V6_LAUNCH_PRE(14);
    case 16:
      HI2V6_LAUNCH_PRE(16);
    case 18:
      HI2V6_LAUNCH_PRE(18);
    case 19:
      HI2V6_LAUNCH_PRE(19);
    case 21:
      HI2V6_LAUNCH_PRE(21);
    case 22:
      HI2V6_LAUNCH_PRE(22);
    case 23:
      HI2V6_LAUNCH_PRE(23);
    case 24:
      HI2V6_LAUNCH_PRE(24);
    case 25:
      HI2V6_LAUNCH_PRE(25);
    case 28:
      HI2V6_LAUNCH_PRE(28);
    case 29:
      HI2V6_LAUNCH_PRE(29);
    case 30:
      HI2V6_LAUNCH_PRE(30);
    case 31:
      HI2V6_LAUNCH_PRE(31);
    case 32:
      HI2V6_LAUNCH_PRE(32);
    default:
      return false;
  }
#undef HI2V6_LAUNCH_PRE
}

}  // namespace

}  // namespace hi2v6
}  // namespace vllm

void hi2v6_dense_gemm_a8_rdna2(torch::Tensor x_i8, torch::Tensor x_sc,
                               torch::Tensor codes, torch::Tensor tile_off,
                               torch::Tensor tile_code_id,
                               torch::Tensor row_scale, torch::Tensor cb3_a,
                               torch::Tensor cb3_b, int64_t uniform_cid,
                               torch::Tensor out, int64_t out_col_off,
                               bool apply_row_scale) {
  namespace hv6 = vllm::hi2v6;
  TORCH_CHECK(x_i8.is_cuda() && x_i8.is_contiguous() && x_i8.dim() == 2 &&
                  x_i8.scalar_type() == torch::kChar,
              "hi2v6_dense_gemm_a8_rdna2: x_i8 must be [M, K] int8");
  TORCH_CHECK(x_sc.is_cuda() && x_sc.is_contiguous() && x_sc.dim() == 1 &&
                  x_sc.scalar_type() == torch::kFloat32,
              "hi2v6_dense_gemm_a8_rdna2: x_sc must be [M] float32");
  TORCH_CHECK(codes.is_cuda() && codes.is_contiguous() &&
                  codes.scalar_type() == torch::kInt32,
              "hi2v6_dense_gemm_a8_rdna2: codes must be int32");
  TORCH_CHECK(row_scale.is_cuda() && row_scale.is_contiguous() &&
                  row_scale.dim() == 1 &&
                  row_scale.scalar_type() == torch::kFloat32,
              "hi2v6_dense_gemm_a8_rdna2: row_scale must be [R] float32");
  TORCH_CHECK(
      out.is_cuda() && out.dim() == 2 && out.stride(1) == 1 &&
          out.scalar_type() == torch::kFloat16,
      "hi2v6_dense_gemm_a8_rdna2: out must be row-contiguous [M, N] fp16");

  const int64_t M = x_i8.size(0);
  const int64_t K = x_i8.size(1);
  const int64_t R = row_scale.size(0);
  TORCH_CHECK(x_sc.size(0) == M && out.size(0) == M && out_col_off >= 0 &&
                  out_col_off + R <= out.size(1),
              "hi2v6_dense_gemm_a8_rdna2: M/R shape mismatch");
  TORCH_CHECK(
      K > 0 && (K % hv6::kTileW) == 0 && R > 0 && (R % hv6::kTileH) == 0,
      "hi2v6_dense_gemm_a8_rdna2: R and K must be positive multiples of 16");

  const bool has_cb3_a = cb3_a.numel() > 0;
  const bool has_cb3_b = cb3_b.numel() > 0;
  if (has_cb3_a) {
    TORCH_CHECK(cb3_a.is_cuda() && cb3_a.is_contiguous() &&
                    cb3_a.numel() == 8 && cb3_a.scalar_type() == torch::kChar,
                "hi2v6_dense_gemm_a8_rdna2: cb3_a must be [8] int8");
  }
  if (has_cb3_b) {
    TORCH_CHECK(cb3_b.is_cuda() && cb3_b.is_contiguous() &&
                    cb3_b.numel() == 8 && cb3_b.scalar_type() == torch::kChar,
                "hi2v6_dense_gemm_a8_rdna2: cb3_b must be [8] int8");
  }

  const int n_rt = static_cast<int>(R / hv6::kTileH);
  const int n_kt = static_cast<int>(K / hv6::kTileW);
  const int cid = static_cast<int>(uniform_cid);
  if (cid < 0) {
    const int64_t n_tiles = static_cast<int64_t>(n_rt) * n_kt;
    TORCH_CHECK(tile_off.is_cuda() && tile_off.is_contiguous() &&
                    tile_off.numel() == n_tiles + 1 &&
                    tile_off.scalar_type() == torch::kInt32 &&
                    tile_code_id.is_cuda() && tile_code_id.is_contiguous() &&
                    tile_code_id.numel() == n_tiles &&
                    tile_code_id.scalar_type() == torch::kByte,
                "hi2v6_dense_gemm_a8_rdna2: invalid tile_off/tile_code_id");
  }
  if (M == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_i8));
  auto stream = at::cuda::getCurrentCUDAStream();

  const auto* x_p = x_i8.data_ptr<int8_t>();
  const auto* xsc_p = x_sc.data_ptr<float>();
  const auto* c_p =
      reinterpret_cast<const uint32_t*>(codes.data_ptr<int32_t>());
  const auto* rs_p = row_scale.data_ptr<float>();
  auto* o_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const int out_stride = static_cast<int>(out.stride(0));
  const auto* cba_p = has_cb3_a ? cb3_a.data_ptr<int8_t>() : nullptr;
  const auto* cbb_p = has_cb3_b ? cb3_b.data_ptr<int8_t>() : nullptr;

  if (M <= 8) {
    if (hv6::can_use_stream_ksc8(cid, has_cb3_a, has_cb3_b) &&
        (n_kt & 3) == 0 && n_kt <= 128 &&
        ((reinterpret_cast<uintptr_t>(c_p) | reinterpret_cast<uintptr_t>(x_p)) &
         15) == 0 &&
        hv6::dispatch_decode_vec4_soa_fast<false>(
            cid, stream, x_p, xsc_p, 1, nullptr, c_p, rs_p, o_p,
            static_cast<int>(M), n_rt, n_kt, static_cast<int>(K), out_stride,
            static_cast<int>(out_col_off), 1, 1, static_cast<int>(R),
            apply_row_scale)) {
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    const bool use_fast = hv6::can_use_fast_template(cid, has_cb3_a, has_cb3_b);
    if (use_fast && cid >= 0) {
      if (n_kt <= 16) {
        dim3 grid(static_cast<unsigned>((n_rt + 3) / 4),
                  static_cast<unsigned>(M));
        if (hv6::dispatch_decode_soa_fast<4, false>(
                cid, grid, stream, x_p, xsc_p, 1, nullptr, c_p, rs_p, o_p,
                static_cast<int>(M), n_rt, n_kt, static_cast<int>(K),
                out_stride, static_cast<int>(out_col_off), 1, 1,
                static_cast<int>(R), apply_row_scale)) {
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          return;
        }
      } else if (n_kt <= 32) {
        dim3 grid(static_cast<unsigned>((n_rt + 1) / 2),
                  static_cast<unsigned>(M));
        if (hv6::dispatch_decode_soa_fast<2, false>(
                cid, grid, stream, x_p, xsc_p, 1, nullptr, c_p, rs_p, o_p,
                static_cast<int>(M), n_rt, n_kt, static_cast<int>(K),
                out_stride, static_cast<int>(out_col_off), 1, 1,
                static_cast<int>(R), apply_row_scale)) {
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          return;
        }
      } else {
        dim3 grid(static_cast<unsigned>(n_rt), static_cast<unsigned>(M));
        if (hv6::dispatch_decode_soa_fast<1, false>(
                cid, grid, stream, x_p, xsc_p, 1, nullptr, c_p, rs_p, o_p,
                static_cast<int>(M), n_rt, n_kt, static_cast<int>(K),
                out_stride, static_cast<int>(out_col_off), 1, 1,
                static_cast<int>(R), apply_row_scale)) {
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          return;
        }
      }
    }
    dim3 grid(static_cast<unsigned>(n_rt), static_cast<unsigned>(M));
    const int32_t* to_p = (cid < 0) ? tile_off.data_ptr<int32_t>() : nullptr;
    const uint8_t* tc_p =
        (cid < 0) ? tile_code_id.data_ptr<uint8_t>() : nullptr;
    hv6::hi2v6_decode_generic_kernel<false><<<grid, dim3(64), 0, stream>>>(
        x_p, xsc_p, 1, nullptr, c_p, to_p, tc_p, rs_p, cba_p, cbb_p, cid, o_p,
        static_cast<int>(M), n_rt, n_kt, static_cast<int>(K), out_stride,
        static_cast<int>(out_col_off), 1, 1, static_cast<int>(R), has_cb3_a,
        has_cb3_b, apply_row_scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Prefill path (M > 8): BM=32 x 4 rt
  dim3 grid(static_cast<unsigned>((n_rt + 3) / 4),
            static_cast<unsigned>((M + 31) / 32));
  if (hv6::can_use_fast_template(cid, has_cb3_a, has_cb3_b) && cid >= 0) {
    if (hv6::dispatch_prefill_soa_fast<false>(
            cid, grid, stream, x_p, xsc_p, 1, nullptr, nullptr, c_p, rs_p, o_p,
            static_cast<int>(M), 1, 1, static_cast<int>(R), n_rt, n_kt,
            static_cast<int>(K), out_stride, static_cast<int>(out_col_off),
            apply_row_scale)) {
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  const int32_t* to_p = (cid < 0) ? tile_off.data_ptr<int32_t>() : nullptr;
  const uint8_t* tc_p = (cid < 0) ? tile_code_id.data_ptr<uint8_t>() : nullptr;
  hv6::hi2v6_prefill_generic_kernel<false><<<grid, dim3(64), 0, stream>>>(
      x_p, xsc_p, 1, nullptr, nullptr, c_p, to_p, tc_p, rs_p, cba_p, cbb_p, cid,
      o_p, static_cast<int>(M), 1, 1, static_cast<int>(R), n_rt, n_kt,
      static_cast<int>(K), out_stride, static_cast<int>(out_col_off), has_cb3_a,
      has_cb3_b, apply_row_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2v6_moe_gemm_a8_rdna2(
    torch::Tensor x_i8, torch::Tensor x_sc, int64_t x_src_div,
    torch::Tensor flat_expert_ids, torch::Tensor sorted_ids,
    torch::Tensor expert_ids, torch::Tensor ntpp, torch::Tensor codes,
    torch::Tensor tile_off, torch::Tensor tile_code_id, torch::Tensor row_scale,
    torch::Tensor part_off, torch::Tensor cb3_a, torch::Tensor cb3_b,
    int64_t uniform_cid, int64_t block_size_m, int64_t num_experts,
    int64_t num_parts, int64_t rows_per_part, int64_t k, torch::Tensor out) {
  namespace hv6 = vllm::hi2v6;
  TORCH_CHECK(x_i8.is_cuda() && x_i8.is_contiguous() && x_i8.dim() == 2 &&
                  x_i8.scalar_type() == torch::kChar,
              "hi2v6_moe_gemm_a8_rdna2: x_i8 invalid");
  TORCH_CHECK(x_sc.is_cuda() && x_sc.is_contiguous() && x_sc.dim() == 1 &&
                  x_sc.scalar_type() == torch::kFloat32,
              "hi2v6_moe_gemm_a8_rdna2: x_sc invalid");
  TORCH_CHECK(codes.is_cuda() && codes.is_contiguous() &&
                  codes.scalar_type() == torch::kInt32,
              "hi2v6_moe_gemm_a8_rdna2: codes invalid");
  TORCH_CHECK(row_scale.is_cuda() && row_scale.is_contiguous() &&
                  row_scale.scalar_type() == torch::kFloat32,
              "hi2v6_moe_gemm_a8_rdna2: row_scale invalid");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16,
              "hi2v6_moe_gemm_a8_rdna2: out invalid");
  TORCH_CHECK(x_src_div > 0 && num_experts > 0 &&
                  (num_parts == 1 || num_parts == 2) && rows_per_part > 0 &&
                  (rows_per_part % hv6::kTileH) == 0 && k > 0 &&
                  (k % hv6::kTileW) == 0,
              "hi2v6_moe_gemm_a8_rdna2: invalid dims");

  const int64_t P = out.size(0);
  TORCH_CHECK(out.size(1) == num_parts * rows_per_part && x_i8.size(1) == k,
              "hi2v6_moe_gemm_a8_rdna2: output/k shape mismatch");
  TORCH_CHECK(row_scale.numel() == num_experts * num_parts * rows_per_part,
              "hi2v6_moe_gemm_a8_rdna2: row_scale length mismatch");

  if (P == 0) return;

  const bool has_cb3_a = cb3_a.numel() > 0;
  const bool has_cb3_b = cb3_b.numel() > 0;
  const int n_rt = static_cast<int>(rows_per_part / hv6::kTileH);
  const int n_kt = static_cast<int>(k / hv6::kTileW);
  const int cid = static_cast<int>(uniform_cid);
  const int out_stride = static_cast<int>(out.stride(0));

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_i8));
  auto stream = at::cuda::getCurrentCUDAStream();

  const auto* x_p = x_i8.data_ptr<int8_t>();
  const auto* xsc_p = x_sc.data_ptr<float>();
  const auto* c_p =
      reinterpret_cast<const uint32_t*>(codes.data_ptr<int32_t>());
  const auto* rs_p = row_scale.data_ptr<float>();
  auto* o_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const auto* cba_p = has_cb3_a ? cb3_a.data_ptr<int8_t>() : nullptr;
  const auto* cbb_p = has_cb3_b ? cb3_b.data_ptr<int8_t>() : nullptr;
  const int32_t* to_p = (cid < 0) ? tile_off.data_ptr<int32_t>() : nullptr;
  const uint8_t* tc_p = (cid < 0) ? tile_code_id.data_ptr<uint8_t>() : nullptr;

  const bool use_direct = (sorted_ids.numel() == 0);
  if (use_direct) {
    TORCH_CHECK(flat_expert_ids.is_cuda() && flat_expert_ids.is_contiguous() &&
                    flat_expert_ids.numel() == P &&
                    flat_expert_ids.scalar_type() == torch::kInt32,
                "hi2v6_moe_gemm_a8_rdna2: flat_expert_ids must be [P] int32");
    const auto* eids_p = flat_expert_ids.data_ptr<int32_t>();
    if (hv6::can_use_stream_ksc8(cid, has_cb3_a, has_cb3_b) &&
        (n_kt & 3) == 0 && n_kt <= 128 &&
        ((reinterpret_cast<uintptr_t>(c_p) | reinterpret_cast<uintptr_t>(x_p)) &
         15) == 0 &&
        hv6::dispatch_decode_vec4_soa_fast<true>(
            cid, stream, x_p, xsc_p, static_cast<int>(x_src_div), eids_p, c_p,
            rs_p, o_p, static_cast<int>(P), n_rt, n_kt, static_cast<int>(k),
            out_stride, 0, static_cast<int>(num_experts),
            static_cast<int>(num_parts), static_cast<int>(rows_per_part),
            true)) {
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (hv6::can_use_fast_template(cid, has_cb3_a, has_cb3_b) && cid >= 0) {
      if (n_kt <= 16) {
        dim3 grid(static_cast<unsigned>((n_rt + 3) / 4),
                  static_cast<unsigned>(P), static_cast<unsigned>(num_parts));
        if (hv6::dispatch_decode_soa_fast<4, true>(
                cid, grid, stream, x_p, xsc_p, static_cast<int>(x_src_div),
                eids_p, c_p, rs_p, o_p, static_cast<int>(P), n_rt, n_kt,
                static_cast<int>(k), out_stride, 0,
                static_cast<int>(num_experts), static_cast<int>(num_parts),
                static_cast<int>(rows_per_part), true)) {
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          return;
        }
      } else if (n_kt <= 32) {
        dim3 grid(static_cast<unsigned>((n_rt + 1) / 2),
                  static_cast<unsigned>(P), static_cast<unsigned>(num_parts));
        if (hv6::dispatch_decode_soa_fast<2, true>(
                cid, grid, stream, x_p, xsc_p, static_cast<int>(x_src_div),
                eids_p, c_p, rs_p, o_p, static_cast<int>(P), n_rt, n_kt,
                static_cast<int>(k), out_stride, 0,
                static_cast<int>(num_experts), static_cast<int>(num_parts),
                static_cast<int>(rows_per_part), true)) {
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          return;
        }
      } else {
        dim3 grid(static_cast<unsigned>(n_rt), static_cast<unsigned>(P),
                  static_cast<unsigned>(num_parts));
        if (hv6::dispatch_decode_soa_fast<1, true>(
                cid, grid, stream, x_p, xsc_p, static_cast<int>(x_src_div),
                eids_p, c_p, rs_p, o_p, static_cast<int>(P), n_rt, n_kt,
                static_cast<int>(k), out_stride, 0,
                static_cast<int>(num_experts), static_cast<int>(num_parts),
                static_cast<int>(rows_per_part), true)) {
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          return;
        }
      }
    }
    dim3 grid(static_cast<unsigned>(n_rt), static_cast<unsigned>(P),
              static_cast<unsigned>(num_parts));
    hv6::hi2v6_decode_generic_kernel<true><<<grid, dim3(64), 0, stream>>>(
        x_p, xsc_p, static_cast<int>(x_src_div), eids_p, c_p, to_p, tc_p, rs_p,
        cba_p, cbb_p, cid, o_p, static_cast<int>(P), n_rt, n_kt,
        static_cast<int>(k), out_stride, 0, static_cast<int>(num_experts),
        static_cast<int>(num_parts), static_cast<int>(rows_per_part), has_cb3_a,
        has_cb3_b, true);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  TORCH_CHECK(block_size_m >= 1 && block_size_m <= 8,
              "hi2v6_moe_gemm_a8_rdna2: block_size_m must be in [1, 8]");
  const int64_t n_blocks = expert_ids.numel();
  if (n_blocks == 0) {
    out.zero_();
    return;
  }
  if (hv6::can_use_stream_ksc8(cid, has_cb3_a, has_cb3_b) && (n_kt & 3) == 0 &&
      n_kt <= 128 &&
      ((reinterpret_cast<uintptr_t>(c_p) | reinterpret_cast<uintptr_t>(x_p)) &
       15) == 0 &&
      hv6::dispatch_moe_vec4_lds_a_fast<false>(
          cid, static_cast<int>(n_blocks), stream, x_p, xsc_p,
          static_cast<int>(x_src_div), sorted_ids.data_ptr<int32_t>(),
          expert_ids.data_ptr<int32_t>(), ntpp.data_ptr<int32_t>(), nullptr,
          c_p, rs_p, o_p, static_cast<int>(block_size_m), static_cast<int>(P),
          static_cast<int>(num_experts), static_cast<int>(num_parts),
          static_cast<int>(rows_per_part), n_rt, n_kt, static_cast<int>(k))) {
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  dim3 grid(static_cast<unsigned>(n_blocks), static_cast<unsigned>(n_rt),
            static_cast<unsigned>(num_parts));
  hv6::hi2v6_moe_grouped_decode_kernel<<<grid, dim3(64), 0, stream>>>(
      x_p, xsc_p, static_cast<int>(x_src_div), sorted_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(), ntpp.data_ptr<int32_t>(), c_p, to_p, tc_p,
      rs_p, cba_p, cbb_p, cid, o_p, static_cast<int>(block_size_m),
      static_cast<int>(P), static_cast<int>(num_experts),
      static_cast<int>(num_parts), static_cast<int>(rows_per_part), n_rt, n_kt,
      static_cast<int>(k), has_cb3_a, has_cb3_b);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2v6_moe_prefill_a8_rdna2(
    torch::Tensor x_i8, torch::Tensor x_sc, int64_t x_src_div,
    torch::Tensor sorted_ids, torch::Tensor cta_info, torch::Tensor codes,
    torch::Tensor tile_off, torch::Tensor tile_code_id, torch::Tensor row_scale,
    torch::Tensor part_off, torch::Tensor cb3_a, torch::Tensor cb3_b,
    int64_t uniform_cid, int64_t num_experts, int64_t num_parts,
    int64_t rows_per_part, int64_t k, torch::Tensor out) {
  namespace hv6 = vllm::hi2v6;
  TORCH_CHECK(x_i8.is_cuda() && x_i8.is_contiguous() && x_i8.dim() == 2 &&
                  x_i8.scalar_type() == torch::kChar,
              "hi2v6_moe_prefill_a8_rdna2: x_i8 invalid");
  TORCH_CHECK(x_sc.is_cuda() && x_sc.is_contiguous() && x_sc.dim() == 1 &&
                  x_sc.scalar_type() == torch::kFloat32,
              "hi2v6_moe_prefill_a8_rdna2: x_sc invalid");
  TORCH_CHECK(sorted_ids.is_cuda() && sorted_ids.is_contiguous() &&
                  sorted_ids.scalar_type() == torch::kInt32 &&
                  cta_info.is_cuda() && cta_info.is_contiguous() &&
                  cta_info.dim() == 2 && cta_info.size(1) == 4 &&
                  cta_info.scalar_type() == torch::kInt32,
              "hi2v6_moe_prefill_a8_rdna2: invalid sorted_ids/cta_info");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16,
              "hi2v6_moe_prefill_a8_rdna2: out invalid");

  const int64_t P = out.size(0);
  const int64_t n_ctas = cta_info.size(0);
  if (P == 0 || n_ctas == 0) {
    if (P > 0) out.zero_();
    return;
  }

  const bool has_cb3_a = cb3_a.numel() > 0;
  const bool has_cb3_b = cb3_b.numel() > 0;
  const int n_rt = static_cast<int>(rows_per_part / hv6::kTileH);
  const int n_kt = static_cast<int>(k / hv6::kTileW);
  const int cid = static_cast<int>(uniform_cid);
  const int out_stride = static_cast<int>(out.stride(0));

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_i8));
  auto stream = at::cuda::getCurrentCUDAStream();

  const auto* x_p = x_i8.data_ptr<int8_t>();
  const auto* xsc_p = x_sc.data_ptr<float>();
  const auto* s_p = sorted_ids.data_ptr<int32_t>();
  const auto* ci_p =
      reinterpret_cast<const int4*>(cta_info.data_ptr<int32_t>());
  const auto* c_p =
      reinterpret_cast<const uint32_t*>(codes.data_ptr<int32_t>());
  const auto* rs_p = row_scale.data_ptr<float>();
  auto* o_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  if (P <= num_experts * 3 &&
      hv6::can_use_stream_ksc8(cid, has_cb3_a, has_cb3_b) && (n_kt & 3) == 0 &&
      n_kt <= 128 &&
      ((reinterpret_cast<uintptr_t>(c_p) | reinterpret_cast<uintptr_t>(x_p)) &
       15) == 0 &&
      hv6::dispatch_moe_vec4_lds_a_fast<true>(
          cid, static_cast<int>(n_ctas), stream, x_p, xsc_p,
          static_cast<int>(x_src_div), s_p, nullptr, nullptr, ci_p, c_p, rs_p,
          o_p, 8, static_cast<int>(P), static_cast<int>(num_experts),
          static_cast<int>(num_parts), static_cast<int>(rows_per_part), n_rt,
          n_kt, static_cast<int>(k))) {
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  dim3 grid(static_cast<unsigned>(n_ctas),
            static_cast<unsigned>((n_rt + 3) / 4),
            static_cast<unsigned>(num_parts));

  if (hv6::can_use_fast_template(cid, has_cb3_a, has_cb3_b) && cid >= 0) {
    if (hv6::dispatch_prefill_soa_fast<true>(
            cid, grid, stream, x_p, xsc_p, static_cast<int>(x_src_div), s_p,
            ci_p, c_p, rs_p, o_p, static_cast<int>(P),
            static_cast<int>(num_experts), static_cast<int>(num_parts),
            static_cast<int>(rows_per_part), n_rt, n_kt, static_cast<int>(k),
            out_stride, 0, true)) {
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  const auto* cba_p = has_cb3_a ? cb3_a.data_ptr<int8_t>() : nullptr;
  const auto* cbb_p = has_cb3_b ? cb3_b.data_ptr<int8_t>() : nullptr;
  const int32_t* to_p = (cid < 0) ? tile_off.data_ptr<int32_t>() : nullptr;
  const uint8_t* tc_p = (cid < 0) ? tile_code_id.data_ptr<uint8_t>() : nullptr;
  hv6::hi2v6_prefill_generic_kernel<true><<<grid, dim3(64), 0, stream>>>(
      x_p, xsc_p, static_cast<int>(x_src_div), s_p, ci_p, c_p, to_p, tc_p, rs_p,
      cba_p, cbb_p, cid, o_p, static_cast<int>(P),
      static_cast<int>(num_experts), static_cast<int>(num_parts),
      static_cast<int>(rows_per_part), n_rt, n_kt, static_cast<int>(k),
      out_stride, 0, has_cb3_a, has_cb3_b, true);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2v6_moe_forward_a8_rdna2(
    torch::Tensor x, torch::Tensor flat_expert_ids, torch::Tensor topk_w,
    torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor ntpp,
    torch::Tensor cta_info, torch::Tensor w13_codes, torch::Tensor w13_tile_off,
    torch::Tensor w13_tile_code_id, torch::Tensor w13_row_scale,
    torch::Tensor w13_part_off, torch::Tensor w13_cb3_a,
    torch::Tensor w13_cb3_b, int64_t w13_uniform_cid, torch::Tensor w2_codes,
    torch::Tensor w2_tile_off, torch::Tensor w2_tile_code_id,
    torch::Tensor w2_row_scale, torch::Tensor w2_part_off,
    torch::Tensor w2_cb3_a, torch::Tensor w2_cb3_b, int64_t w2_uniform_cid,
    int64_t w13_col_off, int64_t w13_act_offset, int64_t w2_col_off,
    int64_t w2_act_offset, int64_t block_size_m, int64_t num_experts,
    int64_t inter_dim, int64_t hidden_dim, int64_t k13, int64_t k2,
    double gate_cap, double up_cap, int64_t act_mode, torch::Tensor act_i8,
    torch::Tensor act_sc, torch::Tensor inter_f16, torch::Tensor out) {
  const int64_t T = x.size(0);
  const int64_t top_k = topk_w.size(1);
  const int64_t P = T * top_k;
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                  x.scalar_type() == torch::kFloat16 && x.size(1) == hidden_dim,
              "hi2v6_moe_forward_a8_rdna2: x must be [T, H] fp16");
  TORCH_CHECK(topk_w.is_cuda() && topk_w.is_contiguous() && topk_w.dim() == 2 &&
                  topk_w.scalar_type() == torch::kFloat32 &&
                  topk_w.size(0) == T,
              "hi2v6_moe_forward_a8_rdna2: topk_w must be [T, top_k] fp32");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16 && out.size(0) == T &&
                  out.size(1) == hidden_dim,
              "hi2v6_moe_forward_a8_rdna2: out must be [T, H] fp16");
  if (T == 0) return;

  const bool use_prefill = cta_info.numel() > 0;
  const bool use_direct = !use_prefill && (sorted_ids.numel() == 0);
  if (!use_direct &&
      (expert_ids.numel() == 0 || (use_prefill && cta_info.size(0) == 0))) {
    out.zero_();
    return;
  }

  const int64_t need_i8 = std::max(T * k13, P * k2);
  const int64_t need_sc = std::max(T, P);
  const int64_t need_f16 = std::max(P * 2 * inter_dim, P * hidden_dim);
  TORCH_CHECK(act_i8.numel() >= need_i8 && act_sc.numel() >= need_sc &&
                  inter_f16.numel() >= need_f16,
              "hi2v6_moe_forward_a8_rdna2: workspace buffers too small");

  auto empty_i32 = flat_expert_ids.narrow(0, 0, 0);
  auto empty_f16 = x.narrow(0, 0, 0).reshape({0});

  auto xp_i8 = act_i8.narrow(0, 0, T * k13).view({T, k13});
  auto xp_sc = act_sc.narrow(0, 0, T);
  auto gu = inter_f16.narrow(0, 0, P * 2 * inter_dim).view({P, 2 * inter_dim});
  auto hp_i8 = act_i8.narrow(0, 0, P * k2).view({P, k2});
  auto hp_sc = act_sc.narrow(0, 0, P);
  auto y = inter_f16.narrow(0, 0, P * hidden_dim).view({P, hidden_dim});

  // 1. x -> FWHT-128 + per-token sym INT8
  hi2_moe_transform_i8_rdna2(x, 1, empty_i32, empty_f16, w13_col_off,
                             w13_act_offset, xp_i8, xp_sc);

  // 2. w13 GEMM -> gate_up fp16 [P, 2*inter_dim]
  if (use_prefill) {
    hi2v6_moe_prefill_a8_rdna2(
        xp_i8, xp_sc, top_k, sorted_ids, cta_info, w13_codes, w13_tile_off,
        w13_tile_code_id, w13_row_scale, w13_part_off, w13_cb3_a, w13_cb3_b,
        w13_uniform_cid, num_experts, 2, inter_dim, k13, gu);
  } else {
    hi2v6_moe_gemm_a8_rdna2(xp_i8, xp_sc, top_k, flat_expert_ids, sorted_ids,
                            expert_ids, ntpp, w13_codes, w13_tile_off,
                            w13_tile_code_id, w13_row_scale, w13_part_off,
                            w13_cb3_a, w13_cb3_b, w13_uniform_cid, block_size_m,
                            num_experts, 2, inter_dim, k13, gu);
  }

  // 3. Fused SwiGLU + FWHT-128 + per-token sym INT8
  hi2_moe_swiglu_transform_i8_rdna2(gu, flat_expert_ids, empty_f16, w2_col_off,
                                    w2_act_offset, gate_cap, up_cap, hp_i8,
                                    hp_sc, act_mode);

  // 4. w2 GEMM -> y fp16 [P, hidden_dim]
  if (use_prefill) {
    hi2v6_moe_prefill_a8_rdna2(hp_i8, hp_sc, 1, sorted_ids, cta_info, w2_codes,
                               w2_tile_off, w2_tile_code_id, w2_row_scale,
                               w2_part_off, w2_cb3_a, w2_cb3_b, w2_uniform_cid,
                               num_experts, 1, hidden_dim, k2, y);
  } else {
    hi2v6_moe_gemm_a8_rdna2(hp_i8, hp_sc, 1, flat_expert_ids, sorted_ids,
                            expert_ids, ntpp, w2_codes, w2_tile_off,
                            w2_tile_code_id, w2_row_scale, w2_part_off,
                            w2_cb3_a, w2_cb3_b, w2_uniform_cid, block_size_m,
                            num_experts, 1, hidden_dim, k2, y);
  }

  // 5. Weighted top-k reduction (masking remote EP experts < 0) -> out [T, H]
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* y_p = reinterpret_cast<const __half*>(y.data_ptr<at::Half>());
  const auto* tw_p = topk_w.data_ptr<float>();
  const auto* eids_p = flat_expert_ids.data_ptr<int32_t>();
  auto* out_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  if ((hidden_dim & 7) == 0) {
    dim3 rgrid(static_cast<unsigned>(((hidden_dim / 8) + 31) / 32),
               static_cast<unsigned>(T));
    vllm::hi2v6::hi2v6_moe_reduce_vec8_kernel<<<rgrid, dim3(32), 0, stream>>>(
        y_p, tw_p, eids_p, out_p, static_cast<int>(T), static_cast<int>(top_k),
        static_cast<int>(hidden_dim));
  } else {
    dim3 rgrid(static_cast<unsigned>((hidden_dim + 31) / 32),
               static_cast<unsigned>(T));
    vllm::hi2v6::hi2v6_moe_reduce_scalar_kernel<<<rgrid, dim3(32), 0, stream>>>(
        y_p, tw_p, eids_p, out_p, static_cast<int>(T), static_cast<int>(top_k),
        static_cast<int>(hidden_dim));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
