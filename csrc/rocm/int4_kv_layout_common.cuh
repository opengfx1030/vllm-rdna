// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Packed INT4 + FP16 block-(scale, min) KV cache layout for RDNA2 (gfx1030).
//
// Record layout (one (block, slot, head) record):
//   [ D/2 payload bytes , D/32 little-endian uint32_t metadata words ]
//   * record_bytes = D/2 + 4 * (D/32)  (80 B for D=128, 160 B for D=256)
//   * payload: two unsigned 4-bit codes (0..15) per byte, low nibble first
//   * metadata word: half2(scale, min)
//     - low 16 bits  = half(scale)
//     - high 16 bits = half(min)
//   * one metadata word covers 32 contiguous head-dimension channels
//     (groups = D/32)
//   * dequant: value = code * scale + min (via native half2 FMA)
//   * optional Wave32 Randomized Hadamard Transform (RHT) on Key (use_rht)
//
// The metadata words are NOT a separate allocation: they are a view onto the
// tail of the same physical pages, so the descriptor carries the payload
// pointer and the metadata pointer with independent byte strides.
//
// Used by:
//   * csrc/rocm/int4_fp16_kv_cache.cu    (KV cache writer)
//   * csrc/rocm/fa_rdna2.cu              (RDNA_ATTN decode + prefill)
//   * csrc/rocm/qsa_rdna2.cu             (QSA sparse decode)
//   * csrc/rocm/mono_qsa_decode_rdna2.cu (MonoKernel QSA decode)
//
// Every consumer must identify the layout positively (the descriptor says
// which format it was handed); never infer it from a dtype. A kernel that
// reads these bytes as FP16 produces finite, plausible, silently wrong
// numbers rather than a fault.

#ifndef _INT4_KV_LAYOUT_RDNA2_CUH
#define _INT4_KV_LAYOUT_RDNA2_CUH

#include <cstdint>
#include <type_traits>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <torch/all.h>

namespace vllm {
namespace int4_kv {

// ---------------------------------------------------------------------------
// Layout descriptor
// ---------------------------------------------------------------------------

// Byte strides, per side (0 = K, 1 = V), per dimension:
//   [0] block   [1] head   [2] slot   [3] channel
// The dimension order is fixed for every consumer: a packed cache is always
// viewed as [pages, heads, slots, channels] and a metadata tensor as
// [pages, heads, slots, channel_groups] (int32).
// `scales[side]` points at the first metadata word of side `side`.
struct Int4KvLayout {
  bool vector8;  // 8-channel (uint4) loads are legal
  bool use_rht = false;
  const uint8_t* scales[2];
  int64_t data_stride[2][4];   // payload bytes
  int64_t scale_stride[2][4];  // metadata bytes
};

// Empty placeholder so a kernel can take the descriptor as a defaulted
// template argument without carrying the INT4 layout when it is unused.
struct NoInt4KvLayout {};

template <bool Enabled>
using Int4KvArg = std::conditional_t<Enabled, Int4KvLayout, NoInt4KvLayout>;

// ---------------------------------------------------------------------------
// Wave32 Randomized Hadamard Transform (RHT) helpers
// ---------------------------------------------------------------------------

// Orthonormal 32-channel RHT in registers across one Wave32.
// Deterministic Rademacher sign flip followed by a 5-stage Walsh-Hadamard
// butterfly and 1/sqrt(32) scaling. Because RHT^T * RHT = I, applying the
// same transform to Q and K preserves dot products while smoothing outliers.
__device__ __forceinline__ float rdna2_rht32_lane(float x, int lane,
                                                  int group_idx) {
  const uint32_t mask =
      0x9E3779B9u ^ (static_cast<uint32_t>(group_idx) * 0x85EBCA6Bu);
  x = ((mask >> lane) & 1u) ? -x : x;
#pragma unroll
  for (int s = 1; s < 32; s <<= 1) {
    const float other = __shfl_xor(x, s, 32);
    x = (lane & s) ? (other - x) : (x + other);
  }
  return x * 0.1767766952966369f;
}

// In-place RHT over a shared-memory query vector sQ[0..D-1].
// Caller must pass nthreads as a multiple of 32 (e.g. 128 or 256) and D as a
// multiple of 32 so all 32 lanes in each group execute together.
__device__ __forceinline__ void rdna2_rht32_shared(half* sQ, int D, int tid,
                                                   int nthreads) {
  for (int base = 0; base < D; base += nthreads) {
    if (base + tid < D) {
      const int d = base + tid;
      const int lane = d & 31;
      const int group = d >> 5;
      float x = __half2float(sQ[d]);
      x = rdna2_rht32_lane(x, lane, group);
      sQ[d] = __float2half_rn(x);
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// Dequant helpers
//
// The payload and the metadata tail live in different allocations only in the
// sense that the metadata is a window into the same page: the row helpers
// below therefore take the two row bases separately and apply the channel
// strides themselves.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void unpack_meta_word(uint32_t word, half2& scale_h2,
                                                 half2& min_h2) {
  half2 sm;
  __builtin_memcpy(&sm, &word, sizeof(half2));
  scale_h2 = __half2half2(__low2half(sm));
  min_h2 = __half2half2(__high2half(sm));
}

// Dequantize two packed 4-bit codes (low nibble, high nibble) using native
// FP16 magic-1024 conversion and half2 FMA: value = code * scale + min.
__device__ __forceinline__ half2 int4_pair_from_meta(uint8_t packed,
                                                     half2 scale_h2,
                                                     half2 min_h2) {
  const uint32_t u2 = 0x64006400u | static_cast<uint32_t>(packed & 0x0Fu) |
                      (static_cast<uint32_t>((packed >> 4) & 0x0Fu) << 16);
  half2 h_magic;
  __builtin_memcpy(&h_magic, &u2, sizeof(half2));
  const half2 q_h2 = __hsub2(h_magic, __float2half2_rn(1024.0f));
  return __hfma2(q_h2, scale_h2, min_h2);
}

// One channel of one record, dequantized to half.
__forceinline__ __device__ half int4_load_half(const uint8_t* cache,
                                               const Int4KvLayout& layout,
                                               int side, int block, int head,
                                               int slot, int d) {
  const auto& ds = layout.data_stride[side];
  const auto& ss = layout.scale_stride[side];
  const int64_t data_offset = int64_t(block) * ds[0] + int64_t(head) * ds[1] +
                              int64_t(slot) * ds[2] + int64_t(d / 2) * ds[3];
  const int64_t scale_offset = int64_t(block) * ss[0] + int64_t(head) * ss[1] +
                               int64_t(slot) * ss[2] + int64_t(d / 32) * ss[3];
  const uint8_t* sp = layout.scales[side] + scale_offset;
  const uint32_t word = uint32_t(sp[0]) | (uint32_t(sp[1]) << 8) |
                        (uint32_t(sp[2]) << 16) | (uint32_t(sp[3]) << 24);
  half2 sm;
  __builtin_memcpy(&sm, &word, sizeof(half2));
  const int q = (cache[data_offset] >> ((d & 1) * 4)) & 15;
  return __float2half_rn(static_cast<float>(q) * __half2float(__low2half(sm)) +
                         __half2float(__high2half(sm)));
}

// One channel of one record, dequantized to half, from precomputed row bases.
// The scalar fallback for records whose payload is not 4-byte aligned.
__forceinline__ __device__ half int4_half_from_rows(
    const uint8_t* data_row, const uint8_t* scale_row,
    int64_t data_channel_stride, int64_t scale_channel_stride, int d) {
  using GlobalByte = const uint8_t __attribute__((address_space(1)));
  using GlobalDword = const uint32_t __attribute__((address_space(1)));
  const auto* data =
      reinterpret_cast<GlobalByte*>(reinterpret_cast<uint64_t>(data_row) +
                                    int64_t(d / 2) * data_channel_stride);
  const auto* sp =
      reinterpret_cast<GlobalDword*>(reinterpret_cast<uint64_t>(scale_row) +
                                     int64_t(d / 32) * scale_channel_stride);
  const uint32_t word = *sp;
  half2 sm;
  __builtin_memcpy(&sm, &word, sizeof(half2));
  const uint8_t packed = *data;
  const int code = (d & 1) ? (packed >> 4) : (packed & 15);
  return __float2half_rn(static_cast<float>(code) *
                             __half2float(__low2half(sm)) +
                         __half2float(__high2half(sm)));
}

// Two adjacent channels of one record, dequantized to half2.
// `data_row` / `scale_row` are the record bases; the channel strides carry
// the per-channel step inside the record.
__forceinline__ __device__ half2 int4_pair_from_rows(
    const uint8_t* data_row, const uint8_t* scale_row,
    int64_t data_channel_stride, int64_t scale_channel_stride, int d) {
  // Shared integer row bases otherwise lose global address-space provenance.
  using GlobalByte = const uint8_t __attribute__((address_space(1)));
  using GlobalDword = const uint32_t __attribute__((address_space(1)));
  const auto* data =
      reinterpret_cast<GlobalByte*>(reinterpret_cast<uint64_t>(data_row) +
                                    int64_t(d / 2) * data_channel_stride);
  const auto* sp =
      reinterpret_cast<GlobalDword*>(reinterpret_cast<uint64_t>(scale_row) +
                                     int64_t(d / 32) * scale_channel_stride);
  // Metadata is a 32-bit tensor view, so every metadata address is aligned.
  half2 scale_h2, min_h2;
  unpack_meta_word(*sp, scale_h2, min_h2);
  return int4_pair_from_meta(*data, scale_h2, min_h2);
}

// Eight adjacent channels of one record, dequantized to a uint4 of halves.
__forceinline__ __device__ uint4
int4_eight_from_rows(const uint8_t* data_row, const uint8_t* scale_row,
                     int64_t scale_channel_stride, int d) {
  using GlobalDword = const uint32_t __attribute__((address_space(1)));
  const auto* data = reinterpret_cast<GlobalDword*>(
      reinterpret_cast<uint64_t>(data_row) + d / 2);
  const auto* sp =
      reinterpret_cast<GlobalDword*>(reinterpret_cast<uint64_t>(scale_row) +
                                     int64_t(d / 32) * scale_channel_stride);
  const uint32_t packed = *data;
  const uint32_t word = *sp;
  half2 scale_h2, min_h2;
  unpack_meta_word(word, scale_h2, min_h2);
  uint32_t pairs[4];
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    const uint8_t byte_val =
        static_cast<uint8_t>((packed >> (pair * 8)) & 0xFFu);
    const half2 value = int4_pair_from_meta(byte_val, scale_h2, min_h2);
    __builtin_memcpy(&pairs[pair], &value, sizeof(half2));
  }
  return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// ---------------------------------------------------------------------------
// Host-side layout builder
//
// The payload and the metadata tail are two views of the same physical pages:
// the metadata tensor is [pages, heads, slots, D/32] int32 and aliases the
// tail of the packed record, so it carries its own strides. Every consumer
// derives the descriptor here so the stride convention cannot drift between
// them.
//
// The caller owns the shape checks; this only fills the descriptor.
// ---------------------------------------------------------------------------
inline Int4KvLayout make_layout(const at::Tensor& key_cache,
                                const at::Tensor& value_cache,
                                const at::Tensor& k_scale,
                                const at::Tensor& v_scale,
                                bool use_rht = false) {
  Int4KvLayout layout{};
  layout.vector8 = true;
  layout.use_rht = use_rht;
  const at::Tensor caches[2] = {key_cache, value_cache};
  const at::Tensor metas[2] = {k_scale, v_scale};
  for (int side = 0; side < 2; ++side) {
    const auto& data = caches[side];
    const auto& meta = metas[side];
    // The 8-channel path loads 4 payload bytes per 8 channels, so every
    // record base has to be 4-byte aligned and the channel stride has to be
    // one byte per two channels.
    layout.vector8 = layout.vector8 && data.stride(3) == 1 &&
                     (reinterpret_cast<uint64_t>(data.data_ptr()) & 3) == 0;
    for (int dim = 0; dim < 3; ++dim) {
      layout.vector8 = layout.vector8 && data.stride(dim) % 4 == 0;
    }
    layout.scales[side] = reinterpret_cast<const uint8_t*>(meta.data_ptr());
    for (int dim = 0; dim < 4; ++dim) {
      layout.data_stride[side][dim] = data.stride(dim);
      layout.scale_stride[side][dim] = meta.stride(dim) * 4;
    }
  }
  return layout;
}

}  // namespace int4_kv
}  // namespace vllm

#endif  // _INT4_KV_LAYOUT_RDNA2_CUH
