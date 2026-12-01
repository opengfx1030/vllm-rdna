// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Packed asymmetric per-32-channel INT8 + half2(scale, zero) KV cache layout
// and Wave32 sdot4 helpers for RDNA2 (gfx1030).
//
// Record layout (one (block, slot, head) record):
//   [ D signed int8_t payload bytes , D/32 uint32_t metadata words ]
//   * record_bytes = D + 4 * (D / 32)  (144 B for D=128, 288 B for D=256)
//   * payload: D signed int8 codes in [-127, 127]
//   * metadata word: half2(scale, zero)
//     - low 16 bits  = half(scale)
//     - high 16 bits = half(zero)
//   * one metadata word covers 32 contiguous head-dimension channels
//   * dequant: value = float(q) * scale + zero
//
// The metadata words are NOT a separate allocation: they are a view onto the
// tail of the same physical pages, so the descriptor carries the payload
// pointer and the metadata pointer with independent byte strides.

#ifndef _INT8_KV_LAYOUT_RDNA2_CUH
#define _INT8_KV_LAYOUT_RDNA2_CUH

#include <cstdint>
#include <type_traits>

#include <hip/hip_fp16.h>
#include <torch/all.h>

namespace vllm {
namespace int8_kv {

// Byte strides, per side (0 = K, 1 = V), per dimension:
//   [0] block   [1] head   [2] slot   [3] channel / group
// A packed INT8 cache is always viewed as [pages, heads, slots, channels]
// and a metadata tensor as [pages, heads, slots, channel_groups] (int32).
// `scales[side]` points at the first metadata word of side `side`.
struct Int8KvLayout {
  bool vector16;  // 16-byte (uint4) K/V payload loads are legal
  bool vector4;   // 4-byte aligned K/V payload loads are legal
  const uint8_t* scales[2];
  int64_t data_stride[2][4];   // payload bytes
  int64_t scale_stride[2][4];  // metadata bytes
};

struct NoInt8KvLayout {};

template <bool Enabled>
using Int8KvArg = std::conditional_t<Enabled, Int8KvLayout, NoInt8KvLayout>;

// Signed 4x int8 dot product: c + sum_{i=0..3} int8(a[i]) * int8(b[i]).
__device__ __forceinline__ int sdot4(int a, int b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
  return __builtin_amdgcn_sdot4(a, b, c, false);
#else
  const uint32_t ua = static_cast<uint32_t>(a);
  const uint32_t ub = static_cast<uint32_t>(b);
  const int a0 = static_cast<int8_t>(ua & 0xffu);
  const int a1 = static_cast<int8_t>((ua >> 8) & 0xffu);
  const int a2 = static_cast<int8_t>((ua >> 16) & 0xffu);
  const int a3 = static_cast<int8_t>((ua >> 24) & 0xffu);
  const int b0 = static_cast<int8_t>(ub & 0xffu);
  const int b1 = static_cast<int8_t>((ub >> 8) & 0xffu);
  const int b2 = static_cast<int8_t>((ub >> 16) & 0xffu);
  const int b3 = static_cast<int8_t>((ub >> 24) & 0xffu);
  return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

// 16-lane row-group DPP xor (no ds_bpermute round trip).
template <int M>
__device__ __forceinline__ float int8_row_xor(float v) {
  static_assert(M > 0 && M < 16, "row_xmask stays inside a row of 16 lanes");
  return __int_as_float(__builtin_amdgcn_update_dpp(
      0, __float_as_int(v), 0x160 + M, 0xF, 0xF, false));
}

// Broadcast lane N of a 16-lane row group to all 16 lanes via DPP row_share.
template <int N>
__device__ __forceinline__ int int8_row_share_i32(int v) {
  static_assert(N >= 0 && N < 16, "row_share picks a lane of a row of 16");
  return __builtin_amdgcn_update_dpp(0, v, 0x150 + N, 0xF, 0xF, false);
}

// Pack 4 values in [0, 127] from 4 consecutive lanes into a 4x int8 word
// using single-cycle RDNA2 DPP quad_perm (zero ds_bpermute round trips).
__device__ __forceinline__ int pack_u8x4_from_lanes(int q_byte) {
  const uint32_t b0 = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(
                          0, q_byte, 0x00, 0xF, 0xF, false)) &
                      0xffu;
  const uint32_t b1 = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(
                          0, q_byte, 0x55, 0xF, 0xF, false)) &
                      0xffu;
  const uint32_t b2 = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(
                          0, q_byte, 0xAA, 0xF, 0xF, false)) &
                      0xffu;
  const uint32_t b3 = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(
                          0, q_byte, 0xFF, 0xF, 0xF, false)) &
                      0xffu;
  return static_cast<int>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Pack (h_scale, h_zero) into a 32-bit half2 word (scale in low 16 bits).
__device__ __forceinline__ uint32_t pack_scale_zero(half h_scale, half h_zero) {
  const half2 sm = __halves2half2(h_scale, h_zero);
  uint32_t word;
  __builtin_memcpy(&word, &sm, 4);
  return word;
}

// Unpack a 32-bit half2 metadata word into FP32 scale (low) and zero (high).
__device__ __forceinline__ void unpack_scale_zero(uint32_t word, float& scale,
                                                  float& zero) {
  half2 sm;
  __builtin_memcpy(&sm, &word, 4);
  scale = __half2float(__low2half(sm));
  zero = __half2float(__high2half(sm));
}

// One channel of one INT8 record, dequantized to half.
__forceinline__ __device__ half int8_half_from_rows(
    const uint8_t* data_row, const uint8_t* scale_row,
    int64_t data_channel_stride, int64_t scale_channel_stride, int d) {
  using GlobalByte = const uint8_t __attribute__((address_space(1)));
  using GlobalDword = const uint32_t __attribute__((address_space(1)));
  const auto* data = reinterpret_cast<GlobalByte*>(
      reinterpret_cast<uint64_t>(data_row) +
      static_cast<int64_t>(d) * data_channel_stride);
  const auto* sp = reinterpret_cast<GlobalDword*>(
      reinterpret_cast<uint64_t>(scale_row) +
      static_cast<int64_t>(d / 32) * scale_channel_stride);
  float sc, zp;
  unpack_scale_zero(*sp, sc, zp);
  const int8_t q = static_cast<int8_t>(*data);
  return __float2half_rn(static_cast<float>(q) * sc + zp);
}

// Eight adjacent channels of one INT8 record, dequantized to a uint4 of halves.
__forceinline__ __device__ uint4
int8_eight_from_rows(const uint8_t* data_row, const uint8_t* scale_row,
                     int64_t scale_channel_stride, int d) {
  using GlobalDword = const uint32_t __attribute__((address_space(1)));
  const auto* data =
      reinterpret_cast<GlobalDword*>(reinterpret_cast<uint64_t>(data_row) + d);
  const auto* sp = reinterpret_cast<GlobalDword*>(
      reinterpret_cast<uint64_t>(scale_row) +
      static_cast<int64_t>(d / 32) * scale_channel_stride);
  const uint32_t words[2] = {data[0], data[1]};
  float sc, zp;
  unpack_scale_zero(*sp, sc, zp);
  uint32_t pairs[4];
#pragma unroll
  for (int w = 0; w < 2; ++w) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int8_t q0 = static_cast<int8_t>((words[w] >> (p * 16)) & 0xffu);
      const int8_t q1 = static_cast<int8_t>((words[w] >> (p * 16 + 8)) & 0xffu);
      const half2 val = __floats2half2_rn(static_cast<float>(q0) * sc + zp,
                                          static_cast<float>(q1) * sc + zp);
      __builtin_memcpy(&pairs[w * 2 + p], &val, sizeof(half2));
    }
  }
  return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// Build an Int8KvLayout descriptor from [pages, heads, slots, D] payload views
// and [pages, heads, slots, D/32] int32 metadata views. Caller owns shape
// validation.
inline Int8KvLayout make_layout(const at::Tensor& key_cache,
                                const at::Tensor& value_cache,
                                const at::Tensor& k_scale,
                                const at::Tensor& v_scale) {
  Int8KvLayout layout{};
  layout.vector16 = true;
  layout.vector4 = true;
  const at::Tensor caches[2] = {key_cache, value_cache};
  const at::Tensor metas[2] = {k_scale, v_scale};
  for (int side = 0; side < 2; ++side) {
    const auto& data = caches[side];
    const auto& meta = metas[side];
    layout.vector16 = layout.vector16 && data.stride(3) == 1 &&
                      (reinterpret_cast<uint64_t>(data.data_ptr()) & 15) == 0;
    layout.vector4 = layout.vector4 && data.stride(3) == 1 &&
                     (reinterpret_cast<uint64_t>(data.data_ptr()) & 3) == 0;
    for (int dim = 0; dim < 3; ++dim) {
      layout.vector16 = layout.vector16 && (data.stride(dim) % 16 == 0);
      layout.vector4 = layout.vector4 && (data.stride(dim) % 4 == 0);
    }
    layout.scales[side] = reinterpret_cast<const uint8_t*>(meta.data_ptr());
    for (int dim = 0; dim < 4; ++dim) {
      layout.data_stride[side][dim] = data.stride(dim);
      layout.scale_stride[side][dim] = meta.stride(dim) * 4;
    }
  }
  return layout;
}

}  // namespace int8_kv
}  // namespace vllm

#endif  // _INT8_KV_LAYOUT_RDNA2_CUH
