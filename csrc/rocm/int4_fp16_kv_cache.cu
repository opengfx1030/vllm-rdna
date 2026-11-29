// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>

#include "int4_kv_layout_common.cuh"

namespace {

constexpr int kPrefillThreads = 128;

// Quantize one 32-channel Wave32 group to unsigned 4-bit codes with FP16
// (scale, min) metadata and store the 16-byte payload + 4-byte metadata word.
__device__ __forceinline__ void quantize_and_store_group32(float x, int lane,
                                                           int group, int kind,
                                                           bool use_rht,
                                                           uint8_t* row,
                                                           int64_t dim) {
  if (use_rht && kind == 0) {
    x = vllm::int4_kv::rdna2_rht32_lane(x, lane, group);
  }
  float lo = x;
  float hi = x;
#pragma unroll
  for (int distance = 16; distance > 0; distance >>= 1) {
    lo = fminf(lo, __shfl_down(lo, distance, 32));
    hi = fmaxf(hi, __shfl_down(hi, distance, 32));
  }
  lo = __shfl(lo, 0, 32);
  hi = __shfl(hi, 0, 32);

  const float scale_f = fmaxf((hi - lo) * (1.0f / 15.0f), 1.0e-6f);
  const half h_scale = __float2half_rn(scale_f);
  const half h_min = __float2half_rn(lo);
  const float s = __half2float(h_scale);
  const float m = __half2float(h_min);
  const float inv = __builtin_amdgcn_rcpf(s);
  const int code = min(15, max(0, static_cast<int>(rintf((x - m) * inv))));

  const half2 sm = __halves2half2(h_scale, h_min);
  uint32_t meta_word;
  __builtin_memcpy(&meta_word, &sm, sizeof(uint32_t));

  const int even = __shfl(code, lane * 2, 32);
  const int odd = __shfl(code, lane * 2 + 1, 32);
  const uint32_t byte_val = static_cast<uint32_t>(even | (odd << 4));
  const uint32_t b0 = __shfl(byte_val, lane * 4 + 0, 32);
  const uint32_t b1 = __shfl(byte_val, lane * 4 + 1, 32);
  const uint32_t b2 = __shfl(byte_val, lane * 4 + 2, 32);
  const uint32_t b3 = __shfl(byte_val, lane * 4 + 3, 32);
  const uint32_t w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

  if ((reinterpret_cast<uintptr_t>(row) & 3) == 0) {
    if (lane < 4) {
      reinterpret_cast<uint32_t*>(row + group * 16)[lane] = w;
    }
    if (lane == 0) {
      *reinterpret_cast<uint32_t*>(row + dim / 2 + group * 4) = meta_word;
    }
  } else {
    if (lane < 16) {
      row[group * 16 + lane] = static_cast<uint8_t>(byte_val);
    }
    if (lane == 0) {
      uint8_t* meta_ptr = row + dim / 2 + group * 4;
      meta_ptr[0] = static_cast<uint8_t>(meta_word & 0xffu);
      meta_ptr[1] = static_cast<uint8_t>((meta_word >> 8) & 0xffu);
      meta_ptr[2] = static_cast<uint8_t>((meta_word >> 16) & 0xffu);
      meta_ptr[3] = static_cast<uint8_t>((meta_word >> 24) & 0xffu);
    }
  }
}

// Four independent Wave32 groups per CTA; no LDS, atomics or grid barriers.
__global__ __launch_bounds__(128) void write_int4_fp16_block_kernel(
    const half* __restrict__ key, const half* __restrict__ value,
    uint8_t* __restrict__ cache, const int64_t* __restrict__ slots,
    int64_t tokens, int64_t heads, int64_t dim, int64_t num_blocks,
    int64_t block_size, bool use_rht, int64_t key_s0, int64_t key_s1,
    int64_t key_s2, int64_t value_s0, int64_t value_s1, int64_t value_s2,
    int64_t cache_s0, int64_t cache_s1, int64_t cache_s2, int64_t cache_s3) {
  const int lane = threadIdx.x & 31;
  const int64_t wave =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int64_t groups = dim / 32;
  const int64_t groups_per_kind = tokens * heads * groups;
  if (wave >= 2 * groups_per_kind) return;
  const int kind = static_cast<int>(wave / groups_per_kind);
  const int64_t local = wave % groups_per_kind;
  const int group = static_cast<int>(local % groups);
  const int64_t head = (local / groups) % heads;
  const int64_t token = local / (groups * heads);
  const int64_t slot = slots[token];
  if (slot < 0 || slot / block_size >= num_blocks) return;
  const half* source = kind == 0 ? key : value;
  const int64_t s0 = kind == 0 ? key_s0 : value_s0;
  const int64_t s1 = kind == 0 ? key_s1 : value_s1;
  const int64_t s2 = kind == 0 ? key_s2 : value_s2;
  const float x =
      __half2float(source[token * s0 + head * s1 + (group * 32 + lane) * s2]);
  uint8_t* row = cache + kind * cache_s0 + (slot / block_size) * cache_s1 +
                 (slot % block_size) * cache_s2 + head * cache_s3;
  quantize_and_store_group32(x, lane, group, kind, use_rht, row, dim);
}

// Large writes amortize CTA scheduling and page/slot calculations over all
// heads of one token. Head dimension specialization removes integer division
// from the group-to-head mapping; four Wave32 waves walk independent groups.
template <int Dim, int Threads>
__global__ __launch_bounds__(Threads) void write_int4_fp16_prefill_kernel(
    const half* __restrict__ key, const half* __restrict__ value,
    uint8_t* __restrict__ cache, const int64_t* __restrict__ slots,
    int64_t heads, int64_t num_blocks, int64_t block_size, int block_shift,
    bool use_rht, int64_t key_s0, int64_t key_s1, int64_t key_s2,
    int64_t value_s0, int64_t value_s1, int64_t value_s2, int64_t cache_s0,
    int64_t cache_s1, int64_t cache_s2, int64_t cache_s3) {
  const int64_t token = blockIdx.x;
  const int64_t slot = slots[token];
  if (slot < 0) return;
  const int64_t page =
      block_shift >= 0 ? slot >> block_shift : slot / block_size;
  const int64_t page_slot =
      block_shift >= 0 ? slot & (block_size - 1) : slot % block_size;
  if (page >= num_blocks) return;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  constexpr int groups = Dim / 32;
  constexpr int waves_per_cta = Threads / 32;
  for (int kind = 0; kind < 2; ++kind) {
    const half* source = kind == 0 ? key : value;
    const int64_t s0 = kind == 0 ? key_s0 : value_s0;
    const int64_t s1 = kind == 0 ? key_s1 : value_s1;
    const int64_t s2 = kind == 0 ? key_s2 : value_s2;
    uint8_t* token_cache =
        cache + kind * cache_s0 + page * cache_s1 + page_slot * cache_s2;
    for (int64_t item = wave; item < heads * groups; item += waves_per_cta) {
      const int64_t head = item / groups;
      const int group = static_cast<int>(item % groups);
      const int64_t offset = token * s0 + head * s1 + (group * 32 + lane) * s2;
      const float x = __half2float(source[offset]);
      uint8_t* row = token_cache + head * cache_s3;
      quantize_and_store_group32(x, lane, group, kind, use_rht, row, Dim);
    }
  }
}

}  // namespace

// Cache record: [D/2 payload bytes, D/32 little-endian half2(scale, min)
// words]. Invalid slots are skipped; callers supply unique slots and finite
// FP16 input.
void reshape_and_cache_int4_fp16_rdna2(torch::Tensor key, torch::Tensor value,
                                       torch::Tensor cache,
                                       torch::Tensor slot_mapping,
                                       bool use_rht) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && cache.is_cuda() &&
                  slot_mapping.is_cuda(),
              "INT4 FP16 KV writer requires HIP tensors");
  TORCH_CHECK(key.device() == value.device() &&
                  key.device() == cache.device() &&
                  key.device() == slot_mapping.device(),
              "KV tensors must share a device");
  TORCH_CHECK(key.scalar_type() == at::kHalf &&
                  value.scalar_type() == at::kHalf &&
                  cache.scalar_type() == at::kByte &&
                  slot_mapping.scalar_type() == at::kLong,
              "invalid INT4 FP16 KV dtypes");
  TORCH_CHECK(key.dim() == 3 && value.sizes() == key.sizes(),
              "key/value must have equal [tokens, heads, dim] shapes");
  const int64_t tokens = key.size(0), heads = key.size(1), dim = key.size(2);
  TORCH_CHECK(heads > 0 && dim > 0 && dim % 32 == 0,
              "head dimension must be a positive multiple of 32");
  const int64_t record_bytes = dim / 2 + 4 * (dim / 32);
  TORCH_CHECK(cache.dim() == 5 && cache.size(0) == 2 && cache.size(2) > 0 &&
                  cache.size(3) == heads && cache.size(4) == record_bytes,
              "cache must be [2, pages, block_size, heads, record_bytes]");
  TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.numel() == tokens &&
                  slot_mapping.is_contiguous(),
              "slots must be contiguous int64[tokens]");
  const int64_t page_span = cache.size(2) * cache.stride(2);
  const bool side_outer = cache.stride(1) >= page_span &&
                          cache.stride(0) >= cache.size(1) * cache.stride(1);
  const bool page_outer =
      cache.stride(0) >= page_span && cache.stride(1) >= 2 * cache.stride(0);
  // BLNHC (e.g. Qwen4Exp QSA) interleaves the two sides per slot:
  // [blocks, slots, side, heads, record_bytes]. Both HIP kernels receive all
  // four strides and address this layout generically.
  const bool slot_outer = cache.stride(0) >= heads * cache.stride(3) &&
                          cache.stride(2) >= 2 * cache.stride(0) &&
                          cache.stride(1) >= page_span;
  TORCH_CHECK(cache.stride(4) == 1 && cache.stride(3) >= record_bytes &&
                  cache.stride(2) >= heads * cache.stride(3) &&
                  (side_outer || page_outer || slot_outer),
              "cache records must not overlap");
  const at::cuda::OptionalCUDAGuard guard(device_of(key));
  const auto* props = at::cuda::getDeviceProperties(key.get_device());
  TORCH_CHECK(props->warpSize == 32, "INT4 FP16 KV writer requires Wave32");
  if (tokens == 0) return;
  const int64_t waves = 2 * tokens * heads * (dim / 32);
  const int64_t blocks = (waves + 3) / 4;
  TORCH_CHECK(blocks <= std::numeric_limits<int>::max(),
              "KV writer grid is too large");
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (tokens >= 32 && (dim == 128 || dim == 256)) {
    TORCH_CHECK(tokens <= std::numeric_limits<int>::max(),
                "KV writer grid is too large");
    const int64_t page_size = cache.size(2);
    const int block_shift =
        (page_size & (page_size - 1)) == 0
            ? __builtin_ctzll(static_cast<unsigned long long>(page_size))
            : -1;
#define LAUNCH_PREFILL(Dim)                                                   \
  write_int4_fp16_prefill_kernel<Dim, kPrefillThreads>                        \
      <<<static_cast<unsigned>(tokens), kPrefillThreads, 0, stream>>>(        \
          reinterpret_cast<const half*>(key.data_ptr()),                      \
          reinterpret_cast<const half*>(value.data_ptr()),                    \
          cache.data_ptr<uint8_t>(), slot_mapping.data_ptr<int64_t>(), heads, \
          cache.size(1), cache.size(2), block_shift, use_rht, key.stride(0),  \
          key.stride(1), key.stride(2), value.stride(0), value.stride(1),     \
          value.stride(2), cache.stride(0), cache.stride(1), cache.stride(2), \
          cache.stride(3))
    if (dim == 128) {
      LAUNCH_PREFILL(128);
    } else {
      LAUNCH_PREFILL(256);
    }
#undef LAUNCH_PREFILL
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  write_int4_fp16_block_kernel<<<static_cast<unsigned>(blocks), 128, 0,
                                 stream>>>(
      reinterpret_cast<const half*>(key.data_ptr()),
      reinterpret_cast<const half*>(value.data_ptr()),
      cache.data_ptr<uint8_t>(), slot_mapping.data_ptr<int64_t>(), tokens,
      heads, dim, cache.size(1), cache.size(2), use_rht, key.stride(0),
      key.stride(1), key.stride(2), value.stride(0), value.stride(1),
      value.stride(2), cache.stride(0), cache.stride(1), cache.stride(2),
      cache.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
