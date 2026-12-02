// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Compile-time KV storage policy traits for FA-RDNA2 kernels.
// Replaces boolean template explosion (<KV_T, IS_FP8, IS_INT8, IS_INT4>) and
// runtime layout branches with concrete zero-overhead trait types:
//   - Fp16SlotInnermostVTraits : 5D x-packed K + 4D slot-innermost V (fast
//   path)
//   - Fp16Paged5DTraits         : generic 5D x-packed K/V (arbitrary x_dim/bs)
//   - Bf16SlotInnermostVTraits : BF16 equivalent of Fp16SlotInnermostVTraits
//   - Bf16Paged5DTraits         : BF16 generic 5D K/V
//   - Int4BlockTraits          : [pages, heads, slots, rec] INT4 + RHT policy

#ifndef _FA_RDNA2_KV_TRAITS_CUH
#define _FA_RDNA2_KV_TRAITS_CUH

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

#include "fa_rdna2_common.cuh"
#include "int4_kv_layout_common.cuh"

namespace vllm {
namespace fa_rdna2 {

struct Paged5DParams {
  int stride_kc0, stride_kc1, stride_kc2, stride_kc3, stride_kc4;
  int stride_vc0, stride_vc1, stride_vc2, stride_vc3, stride_vc4;
  int block_size;
  int x_dim;
  bool bs_pow2;
  int bs_shift;
  int bs_mask;
};

inline Paged5DParams make_paged_5d_params(const at::Tensor& key_cache,
                                          const at::Tensor& value_cache,
                                          int block_size, int x_dim) {
  Paged5DParams p{};
  p.stride_kc0 = static_cast<int>(key_cache.stride(0));
  p.stride_kc1 = static_cast<int>(key_cache.stride(1));
  p.stride_kc2 = static_cast<int>(key_cache.stride(2));
  p.stride_kc3 = static_cast<int>(key_cache.stride(3));
  p.stride_kc4 = static_cast<int>(key_cache.stride(4));
  p.stride_vc0 = static_cast<int>(value_cache.stride(0));
  p.stride_vc1 = static_cast<int>(value_cache.stride(1));
  p.stride_vc2 = static_cast<int>(value_cache.stride(2));
  p.stride_vc3 = static_cast<int>(value_cache.stride(3));
  p.stride_vc4 = static_cast<int>(value_cache.stride(4));
  p.block_size = block_size;
  p.x_dim = x_dim;
  p.bs_pow2 = (block_size & (block_size - 1)) == 0;
  p.bs_shift = p.bs_pow2 ? __builtin_ctz(block_size) : 0;
  p.bs_mask = block_size - 1;
  return p;
}

__device__ __forceinline__ void resolve_blk_slot(int n_global,
                                                 const int* seq_block_table,
                                                 const Paged5DParams& p,
                                                 int& blk, int& slot) {
  if (p.bs_pow2) {
    blk = seq_block_table[n_global >> p.bs_shift];
    slot = n_global & p.bs_mask;
  } else {
    blk = seq_block_table[n_global / p.block_size];
    slot = n_global % p.block_size;
  }
}

template <typename T>
__device__ __forceinline__ half to_fp16_elem(T v) {
  if constexpr (std::is_same_v<T, __hip_bfloat16>) {
    return __float2half_rn(__bfloat162float(v));
  } else {
    return v;
  }
}

template <typename T>
__device__ __forceinline__ uint4 raw_u4_to_fp16_u4(const uint4& raw) {
  if constexpr (std::is_same_v<T, __hip_bfloat16>) {
    const __hip_bfloat16* bf = reinterpret_cast<const __hip_bfloat16*>(&raw);
    uint32_t out_w[4];
    half* hp = reinterpret_cast<half*>(out_w);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      hp[j] = __float2half_rn(__bfloat162float(bf[j]));
    }
    return make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
  } else {
    return raw;
  }
}

// Layout policies for 5D K/V caches (`T` is `half` or `__hip_bfloat16`):
//   - kSlotInnermostV : 5D x-packed K (`stride_kc4 == 1`) + 4D-derived V
//                       (`stride_vc3 == 1`, `x_dim == 8`, `(block_size & 7) ==
//                       0`), enabling 16B K-along-D and 16B V-along-slot loads.
//   - kSymmetricX8    : symmetric 5D x-packed K and V (`stride_kc4 == 1`,
//                       `stride_vc4 == 1`, `x_dim == 8`), enabling 16B
//                       `uint4` loads for both K and V along D.
//   - kGeneric        : arbitrary strides / `x_dim`, using compact
//                       non-unrolled gather loops (zero register spill).
enum class Paged5DLayout { kSlotInnermostV, kSymmetricX8, kGeneric };

template <typename T, Paged5DLayout LAYOUT>
struct Paged5DKVTraits {
  using ElemT = T;
  using IoT = T;
  using Params = Paged5DParams;

  static constexpr bool kSlotInnermostV =
      (LAYOUT == Paged5DLayout::kSlotInnermostV);
  static constexpr bool kSymmetricX8 = (LAYOUT == Paged5DLayout::kSymmetricX8);
  static constexpr bool kNeedsQTransform = false;

  template <int BC_LOC>
  struct DecodeTileMeta {
    int s_blk[BC_LOC];
    int s_slot[BC_LOC];
  };

  template <int ROWS, int HEAD_DIM, int THREADS, int DSK>
  __device__ __forceinline__ static void transform_q_shared(half* sQ, int t,
                                                            const Params& p) {}

  __device__ __forceinline__ static void resolve_tile_slots(
      int n_global, const int* seq_block_table, const Params& p, int& blk,
      int& slot) {
    resolve_blk_slot(n_global, seq_block_table, p, blk, slot);
  }

  // Fetch 8 halves along D for prefill K tile.
  __device__ __forceinline__ static uint4 load_k8(const ElemT* key_cache,
                                                  int h_kv, int blk, int slot,
                                                  int d8_idx, const Params& p) {
    if constexpr (kSlotInnermostV || kSymmetricX8) {
      const ElemT* kp = key_cache + static_cast<int64_t>(blk) * p.stride_kc0 +
                        static_cast<int64_t>(h_kv) * p.stride_kc1 +
                        static_cast<int64_t>(d8_idx) * p.stride_kc2 +
                        static_cast<int64_t>(slot) * p.stride_kc3;
      return raw_u4_to_fp16_u4<ElemT>(*reinterpret_cast<const uint4*>(kp));
    } else {
      const ElemT* kp_base = key_cache +
                             static_cast<int64_t>(blk) * p.stride_kc0 +
                             static_cast<int64_t>(h_kv) * p.stride_kc1 +
                             static_cast<int64_t>(slot) * p.stride_kc3;
      uint32_t out_w[4];
      half* hp = reinterpret_cast<half*>(out_w);
#pragma nounroll
      for (int j = 0; j < 8; ++j) {
        const int d = d8_idx * 8 + j;
        const int d_sub = d / p.x_dim;
        const int x_idx = d % p.x_dim;
        const ElemT* kp = kp_base + static_cast<int64_t>(d_sub) * p.stride_kc2 +
                          static_cast<int64_t>(x_idx) * p.stride_kc4;
        hp[j] = to_fp16_elem(*kp);
      }
      return make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
  }

  // Fetch 8 halves along D for prefill V tile (used when !kSlotInnermostV).
  __device__ __forceinline__ static uint4 load_v8(const ElemT* value_cache,
                                                  int h_kv, int blk, int slot,
                                                  int d8_idx, const Params& p) {
    if constexpr (kSymmetricX8) {
      const ElemT* vp = value_cache + static_cast<int64_t>(blk) * p.stride_vc0 +
                        static_cast<int64_t>(h_kv) * p.stride_vc1 +
                        static_cast<int64_t>(d8_idx) * p.stride_vc2 +
                        static_cast<int64_t>(slot) * p.stride_vc3;
      return raw_u4_to_fp16_u4<ElemT>(*reinterpret_cast<const uint4*>(vp));
    } else {
      uint32_t out_w[4];
      half* hp = reinterpret_cast<half*>(out_w);
      const ElemT* vp_base = value_cache +
                             static_cast<int64_t>(blk) * p.stride_vc0 +
                             static_cast<int64_t>(h_kv) * p.stride_vc1 +
                             static_cast<int64_t>(slot) * p.stride_vc3;
#pragma nounroll
      for (int j = 0; j < 8; ++j) {
        const int d = d8_idx * 8 + j;
        const int d_sub = d / p.x_dim;
        const int x_idx = d % p.x_dim;
        const ElemT* vp = vp_base + static_cast<int64_t>(d_sub) * p.stride_vc2 +
                          static_cast<int64_t>(x_idx) * p.stride_vc4;
        hp[j] = to_fp16_elem(*vp);
      }
      return make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
  }

  // Fetch 8 consecutive slots for one V channel `vd_ch` (slot-innermost fast
  // path).
  __device__ __forceinline__ static void load_v8_along_slot(
      const ElemT* value_cache, int h_kv, int n_global_start, int n_end,
      int vd_ch, const int* seq_block_table, const Params& p, uint4& out_u4) {
    if (n_global_start >= n_end) {
      out_u4 = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const int64_t chan_off = static_cast<int64_t>(h_kv) * p.stride_vc1 +
                             static_cast<int64_t>(vd_ch / 8) * p.stride_vc2 +
                             static_cast<int64_t>(vd_ch % 8) * p.stride_vc4;
    int blk, slot;
    resolve_blk_slot(n_global_start, seq_block_table, p, blk, slot);
    if ((slot & 7) == 0 && n_global_start + 8 <= n_end) {
      const ElemT* vp = value_cache + static_cast<int64_t>(blk) * p.stride_vc0 +
                        chan_off + static_cast<int64_t>(slot) * p.stride_vc3;
      out_u4 = raw_u4_to_fp16_u4<ElemT>(*reinterpret_cast<const uint4*>(vp));
    } else {
      uint16_t hs[8];
#pragma nounroll
      for (int j = 0; j < 8; ++j) {
        if (n_global_start + j < n_end) {
          int bj, sj;
          resolve_blk_slot(n_global_start + j, seq_block_table, p, bj, sj);
          const ElemT* vp = value_cache +
                            static_cast<int64_t>(bj) * p.stride_vc0 + chan_off +
                            static_cast<int64_t>(sj) * p.stride_vc3;
          const half hval = to_fp16_elem(*vp);
          hs[j] = __builtin_bit_cast(uint16_t, hval);
        } else {
          hs[j] = 0u;
        }
      }
      out_u4 = make_uint4(
          static_cast<uint32_t>(hs[0]) | (static_cast<uint32_t>(hs[1]) << 16),
          static_cast<uint32_t>(hs[2]) | (static_cast<uint32_t>(hs[3]) << 16),
          static_cast<uint32_t>(hs[4]) | (static_cast<uint32_t>(hs[5]) << 16),
          static_cast<uint32_t>(hs[6]) | (static_cast<uint32_t>(hs[7]) << 16));
    }
  }

  // Decode Stage 1 tile metadata resolution.
  template <int BC_LOC>
  __device__ __forceinline__ static void resolve_decode_tile(
      DecodeTileMeta<BC_LOC>& tm, int n, int blk_size, const int* my_bt,
      const ElemT* kc, const ElemT* vc, int h_kv, const Params& p, int t) {
    if (t < BC_LOC) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      tm.s_blk[t] = ok ? my_bt[n_global / p.block_size] : 0;
      tm.s_slot[t] = ok ? (n_global % p.block_size) : 0;
    }
  }

  // Decode Stage 1 cooperative smem K/V load.
  template <int HEAD_DIM, int BC_LOC, int THREADS, int DSK, int BC_TM>
  __device__ __forceinline__ static void load_decode_kv_to_smem(
      half* sK, half* sV, const ElemT* key_cache, const ElemT* value_cache,
      int h_kv, const DecodeTileMeta<BC_TM>& tm, int blk_size, const Params& p,
      int t) {
    if constexpr (kSlotInnermostV) {
      // K is x-packed: 8 consecutive d contiguous per (slot, d_sub).
      constexpr int NX = HEAD_DIM / 8;
      for (int i = t; i < BC_LOC * NX; i += THREADS) {
        const int n_local = i % BC_LOC;
        const int d_sub = i / BC_LOC;
        if (n_local < blk_size) {
          const ElemT* kp =
              key_cache +
              static_cast<int64_t>(tm.s_blk[n_local]) * p.stride_kc0 +
              static_cast<int64_t>(h_kv) * p.stride_kc1 +
              static_cast<int64_t>(d_sub) * p.stride_kc2 +
              static_cast<int64_t>(tm.s_slot[n_local]) * p.stride_kc3;
          *reinterpret_cast<uint4*>(&sK[n_local * DSK + d_sub * 8]) =
              raw_u4_to_fp16_u4<ElemT>(*reinterpret_cast<const uint4*>(kp));
        }
      }
      // V is slot-innermost: 8 consecutive slots contiguous per d.
      constexpr int NSG = BC_LOC / 8;
      for (int i = t; i < HEAD_DIM * NSG; i += THREADS) {
        const int sg = i % NSG;
        const int d = i / NSG;
        const int n_local = sg * 8;
        if (n_local < blk_size) {
          const ElemT* vp =
              value_cache +
              static_cast<int64_t>(tm.s_blk[n_local]) * p.stride_vc0 +
              static_cast<int64_t>(h_kv) * p.stride_vc1 +
              static_cast<int64_t>(d / 8) * p.stride_vc2 +
              static_cast<int64_t>(d % 8) * p.stride_vc4 +
              static_cast<int64_t>(tm.s_slot[n_local]) * p.stride_vc3;
          if ((tm.s_slot[n_local] & 7) == 0) {
            const uint4 v4 =
                raw_u4_to_fp16_u4<ElemT>(*reinterpret_cast<const uint4*>(vp));
            const half* vv = reinterpret_cast<const half*>(&v4);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              sV[(n_local + j) * DSK + d] = vv[j];
            }
          } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int nl = n_local + j;
              if (nl < blk_size) {
                sV[nl * DSK + d] = to_fp16_elem(
                    *(value_cache +
                      static_cast<int64_t>(tm.s_blk[nl]) * p.stride_vc0 +
                      static_cast<int64_t>(h_kv) * p.stride_vc1 +
                      static_cast<int64_t>(d / 8) * p.stride_vc2 +
                      static_cast<int64_t>(d % 8) * p.stride_vc4 +
                      static_cast<int64_t>(tm.s_slot[nl]) * p.stride_vc3));
              }
            }
          }
        }
      }
    } else {
      for (int i = t; i < BC_LOC * HEAD_DIM; i += THREADS) {
        const int n_local = i / HEAD_DIM;
        const int d = i % HEAD_DIM;
        if (n_local < blk_size) {
          const int d_sub = d / p.x_dim;
          const int x_idx = d % p.x_dim;
          const ElemT* k_ptr =
              key_cache +
              static_cast<int64_t>(tm.s_blk[n_local]) * p.stride_kc0 +
              static_cast<int64_t>(h_kv) * p.stride_kc1 +
              static_cast<int64_t>(d_sub) * p.stride_kc2 +
              static_cast<int64_t>(tm.s_slot[n_local]) * p.stride_kc3 +
              static_cast<int64_t>(x_idx) * p.stride_kc4;
          const ElemT* v_ptr =
              value_cache +
              static_cast<int64_t>(tm.s_blk[n_local]) * p.stride_vc0 +
              static_cast<int64_t>(h_kv) * p.stride_vc1 +
              static_cast<int64_t>(d_sub) * p.stride_vc2 +
              static_cast<int64_t>(tm.s_slot[n_local]) * p.stride_vc3 +
              static_cast<int64_t>(x_idx) * p.stride_vc4;
          sK[n_local * DSK + d] = to_fp16_elem(*k_ptr);
          sV[n_local * DSK + d] = to_fp16_elem(*v_ptr);
        }
      }
    }
  }
};

using Fp16SlotInnermostVTraits =
    Paged5DKVTraits<half, Paged5DLayout::kSlotInnermostV>;
using Fp16SymmetricX8Traits =
    Paged5DKVTraits<half, Paged5DLayout::kSymmetricX8>;
using Fp16Paged5DTraits = Paged5DKVTraits<half, Paged5DLayout::kGeneric>;
using Bf16SlotInnermostVTraits =
    Paged5DKVTraits<__hip_bfloat16, Paged5DLayout::kSlotInnermostV>;
using Bf16SymmetricX8Traits =
    Paged5DKVTraits<__hip_bfloat16, Paged5DLayout::kSymmetricX8>;
using Bf16Paged5DTraits =
    Paged5DKVTraits<__hip_bfloat16, Paged5DLayout::kGeneric>;

struct Int4Params {
  vllm::int4_kv::Int4KvLayout int4;
  int block_size;
  bool bs_pow2;
  int bs_shift;
  int bs_mask;
};

inline Int4Params make_int4_params(const vllm::int4_kv::Int4KvLayout& layout,
                                   int block_size) {
  Int4Params p{};
  p.int4 = layout;
  p.block_size = block_size;
  p.bs_pow2 = (block_size & (block_size - 1)) == 0;
  p.bs_shift = p.bs_pow2 ? __builtin_ctz(block_size) : 0;
  p.bs_mask = block_size - 1;
  return p;
}

struct Int4BlockTraits {
  using ElemT = uint8_t;
  using IoT = half;
  using Params = Int4Params;

  static constexpr bool kSlotInnermostV = false;
  static constexpr bool kNeedsQTransform = true;

  template <int BC_LOC>
  struct DecodeTileMeta {
    int s_blk[BC_LOC];
    int s_slot[BC_LOC];
    uint64_t s_data[2][BC_LOC];
    uint64_t s_scales[2][BC_LOC];
  };

  template <int ROWS, int HEAD_DIM, int THREADS, int DSK>
  __device__ __forceinline__ static void transform_q_shared(half* sQ, int t,
                                                            const Params& p) {
    if (p.int4.use_rht) {
      constexpr int GROUPS = HEAD_DIM / 32;
      const int wid = t >> 5;
      const int lane = t & 31;
      for (int item = wid; item < ROWS * GROUPS; item += THREADS / 32) {
        const int row = item / GROUPS;
        const int g = item % GROUPS;
        half* q_ptr = sQ + row * DSK + g * 32 + lane;
        *q_ptr = __float2half_rn(
            vllm::int4_kv::rdna2_rht32_lane(__half2float(*q_ptr), lane, g));
      }
      __syncthreads();
    }
  }

  __device__ __forceinline__ static void resolve_tile_slots(
      int n_global, const int* seq_block_table, const Params& p, int& blk,
      int& slot) {
    if (p.bs_pow2) {
      blk = seq_block_table[n_global >> p.bs_shift];
      slot = n_global & p.bs_mask;
    } else {
      blk = seq_block_table[n_global / p.block_size];
      slot = n_global % p.block_size;
    }
  }

  __device__ __forceinline__ static uint4 load_side8(const ElemT* cache,
                                                     int side, int h_kv,
                                                     int blk, int slot,
                                                     int d8_idx,
                                                     const Params& p) {
    const uint8_t* data_row =
        cache + static_cast<int64_t>(blk) * p.int4.data_stride[side][0] +
        static_cast<int64_t>(h_kv) * p.int4.data_stride[side][1] +
        static_cast<int64_t>(slot) * p.int4.data_stride[side][2];
    const uint8_t* scale_row =
        p.int4.scales[side] +
        static_cast<int64_t>(blk) * p.int4.scale_stride[side][0] +
        static_cast<int64_t>(h_kv) * p.int4.scale_stride[side][1] +
        static_cast<int64_t>(slot) * p.int4.scale_stride[side][2];
    if (p.int4.vector8) {
      return vllm::int4_kv::int4_eight_from_rows(
          data_row, scale_row, p.int4.scale_stride[side][3], d8_idx * 8);
    }
    uint32_t ps[4];
#pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
      const half2 h = vllm::int4_kv::int4_pair_from_rows(
          data_row, scale_row, p.int4.data_stride[side][3],
          p.int4.scale_stride[side][3], d8_idx * 8 + pr * 2);
      __builtin_memcpy(&ps[pr], &h, 4);
    }
    return make_uint4(ps[0], ps[1], ps[2], ps[3]);
  }

  __device__ __forceinline__ static uint4 load_k8(const ElemT* key_cache,
                                                  int h_kv, int blk, int slot,
                                                  int d8_idx, const Params& p) {
    return load_side8(key_cache, 0, h_kv, blk, slot, d8_idx, p);
  }

  __device__ __forceinline__ static uint4 load_v8(const ElemT* value_cache,
                                                  int h_kv, int blk, int slot,
                                                  int d8_idx, const Params& p) {
    return load_side8(value_cache, 1, h_kv, blk, slot, d8_idx, p);
  }

  // Unused when kSlotInnermostV == false; declared so generic template parses.
  __device__ __forceinline__ static void load_v8_along_slot(
      const ElemT*, int, int, int, int, const int*, const Params&, uint4&) {}

  template <int BC_LOC>
  __device__ __forceinline__ static void resolve_decode_tile(
      DecodeTileMeta<BC_LOC>& tm, int n, int blk_size, const int* my_bt,
      const ElemT* kc, const ElemT* vc, int h_kv, const Params& p, int t) {
    if (t < BC_LOC) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      const int64_t physical_block = ok ? my_bt[n_global / p.block_size] : 0;
      const int64_t slot = ok ? (n_global % p.block_size) : 0;
      tm.s_blk[t] = static_cast<int>(physical_block);
      tm.s_slot[t] = static_cast<int>(slot);
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const auto& ds = p.int4.data_stride[side];
        const auto& ss = p.int4.scale_stride[side];
        const uint8_t* data = (side == 0) ? kc : vc;
        tm.s_data[side][t] = reinterpret_cast<uint64_t>(
            data + physical_block * ds[0] + static_cast<int64_t>(h_kv) * ds[1] +
            slot * ds[2]);
        tm.s_scales[side][t] = reinterpret_cast<uint64_t>(
            p.int4.scales[side] + physical_block * ss[0] +
            static_cast<int64_t>(h_kv) * ss[1] + slot * ss[2]);
      }
    }
  }

  template <int HEAD_DIM, int BC_LOC, int THREADS, int DSK, int BC_TM>
  __device__ __forceinline__ static void load_decode_kv_to_smem(
      half* sK, half* sV, const ElemT* key_cache, const ElemT* value_cache,
      int h_kv, const DecodeTileMeta<BC_TM>& tm, int blk_size, const Params& p,
      int t) {
    if (p.int4.vector8) {
      for (int i = t; i < BC_LOC * (HEAD_DIM / 8); i += THREADS) {
        const int n_local = i / (HEAD_DIM / 8);
        const int d = (i % (HEAD_DIM / 8)) * 8;
        if (n_local < blk_size) {
          *reinterpret_cast<uint4*>(sK + n_local * DSK + d) =
              vllm::int4_kv::int4_eight_from_rows(
                  reinterpret_cast<const uint8_t*>(tm.s_data[0][n_local]),
                  reinterpret_cast<const uint8_t*>(tm.s_scales[0][n_local]),
                  p.int4.scale_stride[0][3], d);
          *reinterpret_cast<uint4*>(sV + n_local * DSK + d) =
              vllm::int4_kv::int4_eight_from_rows(
                  reinterpret_cast<const uint8_t*>(tm.s_data[1][n_local]),
                  reinterpret_cast<const uint8_t*>(tm.s_scales[1][n_local]),
                  p.int4.scale_stride[1][3], d);
        }
      }
    } else {
      for (int i = t; i < BC_LOC * (HEAD_DIM / 2); i += THREADS) {
        const int n_local = i / (HEAD_DIM / 2);
        const int d = (i % (HEAD_DIM / 2)) * 2;
        if (n_local < blk_size) {
          *reinterpret_cast<half2*>(sK + n_local * DSK + d) =
              vllm::int4_kv::int4_pair_from_rows(
                  reinterpret_cast<const uint8_t*>(tm.s_data[0][n_local]),
                  reinterpret_cast<const uint8_t*>(tm.s_scales[0][n_local]),
                  p.int4.data_stride[0][3], p.int4.scale_stride[0][3], d);
          *reinterpret_cast<half2*>(sV + n_local * DSK + d) =
              vllm::int4_kv::int4_pair_from_rows(
                  reinterpret_cast<const uint8_t*>(tm.s_data[1][n_local]),
                  reinterpret_cast<const uint8_t*>(tm.s_scales[1][n_local]),
                  p.int4.data_stride[1][3], p.int4.scale_stride[1][3], d);
        }
      }
    }
  }
};

}  // namespace fa_rdna2
}  // namespace vllm

#endif  // _FA_RDNA2_KV_TRAITS_CUH
