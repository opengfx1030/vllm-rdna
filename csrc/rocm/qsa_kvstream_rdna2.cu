// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-authoritative QSA KV streaming kernels for AMD RDNA2 (gfx1030).
//
// Architecture adapted from Radiance's kv-resident design (docs/KV-STREAMING.md
// and libr4d/r4d_kv_resolve.hip), optimized for gfx1030 with a 1024-thread
// parallel CLOCK victim sweep + multi-CU scattered PCIe miss copy while keeping
// bit-exact parity with the deterministic serial reference contract.
//
// Ops:
//   - alloc_mapped_host_kv_rdna2: hipHostMallocMapped allocation with
//     MemAvailable safety gate.
//   - qsa_kv_store_streamed_int4_rdna2 / qsa_kv_store_streamed_fp16_rdna2:
//     dual-write to host mirror always + VRAM ring/stage conditionally.
//   - qsa_kv_resolve_raw_rdna2: pure block-id -> ring-slot resolver (contract
//     entry point for oracle tests and reuse).
//   - qsa_kv_resolve_indices_rdna2: vLLM QSA bridge resolving logical_indices
//     [M, width] via block_table into 4-token ring slots [M, width].
//   - qsa_kv_stage_copy_rdna2: single-launch compacted H2D copy for the aliased
//     1-layer prefill stage.

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#include "int4_kv_layout_common.cuh"

namespace {

constexpr int kResolveThreads = 1024;
constexpr int kCopyThreads = 256;
constexpr int kPrefillThreads = 128;

typedef unsigned int kv_v16 __attribute__((ext_vector_type(4)));

// ---------------------------------------------------------------------------
// Host RAM availability check (/proc/meminfo MemAvailable)
// ---------------------------------------------------------------------------
static int64_t read_mem_available_bytes() {
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream iss(line.substr(13));
      int64_t kb = 0;
      if (iss >> kb) return kb * 1024LL;
    }
  }
  return -1;
}

// ---------------------------------------------------------------------------
// INT4 FP16-block quantization helpers (bit-identical to int4_fp16_kv_cache.cu)
// Record layout: [D/2 payload bytes, D/32 little-endian half2(scale, min)
// words]
// ---------------------------------------------------------------------------
__device__ __forceinline__ void kv_quantize_group32(
    float x, int lane, int group, int kind, bool use_rht, uint32_t& packed_word,
    uint32_t& byte_val_out, uint32_t& meta_word_out) {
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
  __builtin_memcpy(&meta_word_out, &sm, sizeof(uint32_t));

  const int even = __shfl(code, lane * 2, 32);
  const int odd = __shfl(code, lane * 2 + 1, 32);
  const uint32_t byte_val = static_cast<uint32_t>(even | (odd << 4));
  const uint32_t b0 = __shfl(byte_val, lane * 4 + 0, 32);
  const uint32_t b1 = __shfl(byte_val, lane * 4 + 1, 32);
  const uint32_t b2 = __shfl(byte_val, lane * 4 + 2, 32);
  const uint32_t b3 = __shfl(byte_val, lane * 4 + 3, 32);
  packed_word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  byte_val_out = byte_val;
}

__device__ __forceinline__ void kv_store_group32(uint8_t* row, int64_t dim,
                                                 int group, int lane,
                                                 uint32_t packed_word,
                                                 uint32_t byte_val,
                                                 uint32_t meta_word) {
  if ((reinterpret_cast<uintptr_t>(row) & 3) == 0) {
    if (lane < 4) {
      reinterpret_cast<uint32_t*>(row + group * 16)[lane] = packed_word;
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

// ---------------------------------------------------------------------------
// Streamed INT4 KV store (host mirror always + VRAM ring/stage conditionally)
// Layout (BLNHC): [num_subblocks, 4, 2, heads, record_bytes]
//   mode == 0 (ring):  map_table[subblock] -> vram ring slot (-1 = not cached)
//   mode == 1 (stage): map_table[hma_block] -> compacted stage hma slot
// ---------------------------------------------------------------------------
__device__ __forceinline__ int64_t
resolve_vram_subblock(int64_t slot, int64_t subblock, int64_t n_host_subblocks,
                      int64_t n_vram_subblocks, int64_t page_size, int mode,
                      const int32_t* __restrict__ map_table, int64_t map_len) {
  if (mode == 0) {
    if (subblock < 0 || subblock >= map_len) return -1;
    const int32_t rslot = map_table[subblock];
    return (rslot >= 0 && rslot < n_vram_subblocks) ? (int64_t)rslot : -1;
  } else {
    const int64_t hma_block = slot / page_size;
    const int64_t page_off = slot - hma_block * page_size;
    if (hma_block < 0 || hma_block >= map_len) return -1;
    const int32_t stage_hma = map_table[hma_block];
    if (stage_hma < 0) return -1;
    const int64_t dst_sub =
        (int64_t)stage_hma * (page_size >> 2) + (page_off >> 2);
    return (dst_sub >= 0 && dst_sub < n_vram_subblocks) ? dst_sub : -1;
  }
}

__global__ __launch_bounds__(128) void write_streamed_int4_decode_kernel(
    const half* __restrict__ key, const half* __restrict__ value,
    uint8_t* __restrict__ host_mirror, uint8_t* __restrict__ vram_cache,
    const int64_t* __restrict__ slots, const int32_t* __restrict__ map_table,
    int64_t tokens, int64_t heads, int64_t dim, int64_t n_host_subblocks,
    int64_t n_vram_subblocks, int64_t page_size, int64_t map_len, int mode,
    bool use_rht, int64_t key_s0, int64_t key_s1, int64_t key_s2,
    int64_t value_s0, int64_t value_s1, int64_t value_s2,
    int64_t record_bytes) {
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
  if (slot < 0) return;
  const int64_t subblock = slot >> 2;
  const int64_t sub_off = slot & 3;
  if (subblock >= n_host_subblocks) return;

  const half* source = kind == 0 ? key : value;
  const int64_t s0 = kind == 0 ? key_s0 : value_s0;
  const int64_t s1 = kind == 0 ? key_s1 : value_s1;
  const int64_t s2 = kind == 0 ? key_s2 : value_s2;
  const float x =
      __half2float(source[token * s0 + head * s1 + (group * 32 + lane) * s2]);

  uint32_t packed_word, byte_val, meta_word;
  kv_quantize_group32(x, lane, group, kind, use_rht, packed_word, byte_val,
                      meta_word);

  const int64_t side_stride = heads * record_bytes;
  const int64_t tok_stride = 2 * side_stride;
  const int64_t sub_stride = 4 * tok_stride;
  const int64_t inner_off =
      sub_off * tok_stride + kind * side_stride + head * record_bytes;

  uint8_t* h_row = host_mirror + subblock * sub_stride + inner_off;
  kv_store_group32(h_row, dim, group, lane, packed_word, byte_val, meta_word);

  const int64_t v_sub =
      resolve_vram_subblock(slot, subblock, n_host_subblocks, n_vram_subblocks,
                            page_size, mode, map_table, map_len);
  if (v_sub >= 0) {
    uint8_t* v_row = vram_cache + v_sub * sub_stride + inner_off;
    kv_store_group32(v_row, dim, group, lane, packed_word, byte_val, meta_word);
  }
}

template <int Dim, int Threads>
__global__ __launch_bounds__(Threads) void write_streamed_int4_prefill_kernel(
    const half* __restrict__ key, const half* __restrict__ value,
    uint8_t* __restrict__ host_mirror, uint8_t* __restrict__ vram_cache,
    const int64_t* __restrict__ slots, const int32_t* __restrict__ map_table,
    int64_t heads, int64_t n_host_subblocks, int64_t n_vram_subblocks,
    int64_t page_size, int64_t map_len, int mode, bool use_rht, int64_t key_s0,
    int64_t key_s1, int64_t key_s2, int64_t value_s0, int64_t value_s1,
    int64_t value_s2, int64_t record_bytes) {
  constexpr int groups = Dim / 32;
  constexpr int rec_dwords = (Dim / 2 + 4 * groups) / 4;
  constexpr int rec_vec16 = rec_dwords / 4;
  constexpr int waves_per_cta = Threads / 32;
  __shared__ alignas(16) uint32_t s_rec[rec_dwords];

  const int64_t token = blockIdx.x;
  const int64_t slot = slots[token];
  if (slot < 0) return;
  const int64_t subblock = slot >> 2;
  const int64_t sub_off = slot & 3;
  if (subblock >= n_host_subblocks) return;

  const int64_t v_sub =
      resolve_vram_subblock(slot, subblock, n_host_subblocks, n_vram_subblocks,
                            page_size, mode, map_table, map_len);

  const int64_t side_stride = heads * record_bytes;
  const int64_t tok_stride = 2 * side_stride;
  const int64_t sub_stride = 4 * tok_stride;

  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  for (int kind = 0; kind < 2; ++kind) {
    const half* source = kind == 0 ? key : value;
    const int64_t s0 = kind == 0 ? key_s0 : value_s0;
    const int64_t s1 = kind == 0 ? key_s1 : value_s1;
    const int64_t s2 = kind == 0 ? key_s2 : value_s2;
    const int64_t base_off = sub_off * tok_stride + kind * side_stride;
    uint8_t* h_tok = host_mirror + subblock * sub_stride + base_off;
    uint8_t* v_tok =
        (v_sub >= 0) ? (vram_cache + v_sub * sub_stride + base_off) : nullptr;
    for (int64_t head = 0; head < heads; ++head) {
      for (int group = wave; group < groups; group += waves_per_cta) {
        const int64_t offset =
            token * s0 + head * s1 + (group * 32 + lane) * s2;
        const float x = __half2float(source[offset]);
        uint32_t packed_word, byte_val, meta_word;
        kv_quantize_group32(x, lane, group, kind, use_rht, packed_word,
                            byte_val, meta_word);
        if (lane < 4) s_rec[group * 4 + lane] = packed_word;
        if (lane == 0) s_rec[Dim / 8 + group] = meta_word;
      }
      __syncthreads();
      uint8_t* h_row = h_tok + head * record_bytes;
      uint8_t* v_row = v_tok ? (v_tok + head * record_bytes) : nullptr;
      const uintptr_t align_bits =
          reinterpret_cast<uintptr_t>(h_row) |
          (v_row ? reinterpret_cast<uintptr_t>(v_row) : 0u);
      if ((align_bits & 15u) == 0u) {
        if (threadIdx.x < rec_vec16) {
          const kv_v16 v = reinterpret_cast<const kv_v16*>(s_rec)[threadIdx.x];
          reinterpret_cast<kv_v16*>(h_row)[threadIdx.x] = v;
          if (v_row) reinterpret_cast<kv_v16*>(v_row)[threadIdx.x] = v;
        }
      } else {
        const uint8_t* s_bytes = reinterpret_cast<const uint8_t*>(s_rec);
        for (int b = threadIdx.x; b < rec_dwords * 4; b += Threads) {
          h_row[b] = s_bytes[b];
          if (v_row) v_row[b] = s_bytes[b];
        }
      }
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// Streamed FP16 KV store (BLNHC: [num_subblocks, 4, 2, heads, head_dim] fp16)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void write_streamed_fp16_kernel(
    const half* __restrict__ key, const half* __restrict__ value,
    half* __restrict__ host_mirror, half* __restrict__ vram_cache,
    const int64_t* __restrict__ slots, const int32_t* __restrict__ map_table,
    int64_t heads, int64_t dim, int64_t n_host_subblocks,
    int64_t n_vram_subblocks, int64_t page_size, int64_t map_len, int mode,
    int64_t key_s0, int64_t key_s1, int64_t key_s2, int64_t value_s0,
    int64_t value_s1, int64_t value_s2, bool vec8) {
  const int64_t token = blockIdx.x;
  const int64_t slot = slots[token];
  if (slot < 0) return;
  const int64_t subblock = slot >> 2;
  const int64_t sub_off = slot & 3;
  if (subblock >= n_host_subblocks) return;

  const int64_t v_sub =
      resolve_vram_subblock(slot, subblock, n_host_subblocks, n_vram_subblocks,
                            page_size, mode, map_table, map_len);

  const int64_t side_stride = heads * dim;
  const int64_t tok_stride = 2 * side_stride;
  const int64_t sub_stride = 4 * tok_stride;
  const int64_t h_tok_base = subblock * sub_stride + sub_off * tok_stride;
  const int64_t v_tok_base =
      (v_sub >= 0) ? (v_sub * sub_stride + sub_off * tok_stride) : -1;

  if (vec8) {
    const int64_t n8 = dim >> 3;
    const int64_t total = heads * n8;
    for (int64_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
      const int64_t head = idx / n8;
      const int64_t d = (idx % n8) << 3;
      const uint4 kv = *reinterpret_cast<const uint4*>(key + token * key_s0 +
                                                       head * key_s1 + d);
      const uint4 vv = *reinterpret_cast<const uint4*>(
          value + token * value_s0 + head * value_s1 + d);
      const int64_t k_off = head * dim + d;
      const int64_t v_off = side_stride + k_off;
      *reinterpret_cast<uint4*>(host_mirror + h_tok_base + k_off) = kv;
      *reinterpret_cast<uint4*>(host_mirror + h_tok_base + v_off) = vv;
      if (v_tok_base >= 0) {
        *reinterpret_cast<uint4*>(vram_cache + v_tok_base + k_off) = kv;
        *reinterpret_cast<uint4*>(vram_cache + v_tok_base + v_off) = vv;
      }
    }
  } else {
    const int64_t total = heads * dim;
    for (int64_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
      const int64_t head = idx / dim;
      const int64_t d = idx % dim;
      const half kv = key[token * key_s0 + head * key_s1 + d * key_s2];
      const half vv = value[token * value_s0 + head * value_s1 + d * value_s2];
      const int64_t k_off = head * dim + d;
      const int64_t v_off = side_stride + k_off;
      host_mirror[h_tok_base + k_off] = kv;
      host_mirror[h_tok_base + v_off] = vv;
      if (v_tok_base >= 0) {
        vram_cache[v_tok_base + k_off] = kv;
        vram_cache[v_tok_base + v_off] = vv;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Parallel CLOCK kv_resolve helpers (bit-exact vs serial Radiance contract)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int kv_heat_up(int h) {
  return h < 0 ? 1 : (h < 3 ? h + 1 : 3);
}
__device__ __forceinline__ int kv_heat_down(int h) {
  return h > 0 ? (h >> 1) : 0;
}

__device__ __forceinline__ void kv_sort_claims(int* list, int n, int tid) {
  int n2 = 1;
  while (n2 < n) n2 <<= 1;
  for (int i = n + tid; i < n2; i += kResolveThreads) list[i] = INT32_MAX;
  __syncthreads();
  for (int k = 2; k <= n2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < n2; i += kResolveThreads) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const int a = list[i], b = list[ixj];
          const bool up = (i & k) == 0;
          if (up ? a > b : a < b) {
            list[i] = b;
            list[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ int kv_prefix_sum_1024(int val, int* s_warp,
                                                  int tid) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
  int x = val;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int y = __shfl_up(x, d, 32);
    if (lane >= d) x += y;
  }
  if (lane == 31) s_warp[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int w = s_warp[lane];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int y = __shfl_up(w, d, 32);
      if (lane >= d) w += y;
    }
    s_warp[lane] = w;
  }
  __syncthreads();
  return x - val + (warp > 0 ? s_warp[warp - 1] : 0);
}

// Shared Steps 4 & 5: bit-exact parallel victim selection (identity prefix ->
// parallel free-slot scan -> parallel 1024-slot CLOCK scan).
__device__ __forceinline__ void kv_assign_victims_parallel(
    int32_t* __restrict__ res, int32_t* __restrict__ slot_block,
    int32_t* __restrict__ slot_state, int32_t* __restrict__ ctl,
    int32_t* __restrict__ miss_block, int32_t* __restrict__ miss_slot,
    int* s_warp, int* s_gather, int& s_hand, int& s_free, int& s_placed,
    int& s_overflow, int& s_rem_k, int& s_wc, int& s_found_in_win, int blocks,
    int slots, int sst_ld, int epoch, int want, int tid) {
  // Count free slots in parallel
  int nf = 0;
  for (int s = tid; s < slots; s += kResolveThreads)
    if (slot_block[s] < 0 && slot_state[(size_t)s * sst_ld] != epoch) ++nf;
  int nf_pref = kv_prefix_sum_1024(nf, s_warp, tid);
  if (tid == kResolveThreads - 1) s_free = nf_pref + nf;
  __syncthreads();

  for (int k = tid; k < want; k += kResolveThreads) miss_slot[k] = -1;
  __syncthreads();

  // Pass A: startup-only b < slots prefix when free slots remain
  int start_k = 0;
  if (s_free > 0 && miss_block[0] < slots) {
    if (tid == 0) {
      int hand = s_hand;
      int free_left = s_free;
      int placed = 0;
      int k = 0;
      for (; k < want && miss_block[k] < slots; ++k) {
        const int b = miss_block[k];
        int victim = -1;
        if (slot_state[(size_t)b * sst_ld] != epoch &&
            (slot_block[b] < 0 || slot_block[b] == b)) {
          victim = b;
        }
        if (victim < 0 && free_left > 0) {
          int h = hand;
          for (int sc = 0; sc < slots; ++sc) {
            const int s = h;
            h = (h + 1 == slots) ? 0 : h + 1;
            if (slot_state[(size_t)s * sst_ld] == epoch) continue;
            if (slot_block[s] >= 0) continue;
            victim = s;
            hand = h;
            break;
          }
          if (victim < 0) free_left = 0;
        }
        if (victim < 0) {
          for (long long sc = 0; sc < 3LL * slots; ++sc) {
            const int s = hand;
            hand = (hand + 1 == slots) ? 0 : hand + 1;
            if (slot_state[(size_t)s * sst_ld] == epoch) continue;
            const int old = slot_block[s];
            if (old >= 0 && old < blocks &&
                slot_state[(size_t)s * sst_ld + 1] > 0) {
              slot_state[(size_t)s * sst_ld + 1] =
                  kv_heat_down(slot_state[(size_t)s * sst_ld + 1]);
              continue;
            }
            victim = s;
            break;
          }
        }
        if (victim < 0) {
          s_overflow = 1;
          break;
        }
        const int s = victim;
        const int old = slot_block[s];
        if (old < 0 && free_left > 0) --free_left;
        if (old >= 0 && old < blocks) res[old] = -1;
        slot_block[s] = b;
        slot_state[(size_t)s * sst_ld] = epoch;
        slot_state[(size_t)s * sst_ld + 1] =
            kv_heat_up(slot_state[(size_t)s * sst_ld + 1]);
        res[b] = s;
        miss_slot[k] = s;
        ++placed;
      }
      s_hand = hand;
      s_free = free_left;
      s_placed = placed;
      s_rem_k = k;
    }
    __syncthreads();
    start_k = s_rem_k;
  }

  // Pass B + C: full parallel free-slot & CLOCK scan (100% of steady state)
  if (start_k < want && !(s_overflow && s_placed < start_k)) {
    int k_cursor = start_k;
    int hand = s_hand;
    int free_left = s_free;
    bool stop_overflow = false;

    while (k_cursor < want && !stop_overflow) {
      const int batch_end = (k_cursor + kResolveThreads < want)
                                ? (k_cursor + kResolveThreads)
                                : want;
      const int my_k = k_cursor + tid;
      const int need_flag = (my_k < batch_end && miss_slot[my_k] < 0) ? 1 : 0;
      const int pos = kv_prefix_sum_1024(need_flag, s_warp, tid);
      if (need_flag) s_gather[pos] = my_k;
      if (tid == kResolveThreads - 1) s_rem_k = pos + need_flag;
      __syncthreads();
      const int need = s_rem_k;
      k_cursor = batch_end;
      if (need == 0) continue;

      int assigned = 0;

      // Pass B: parallel free-slot windows
      int free_scanned = 0;
      while (assigned < need && free_left > 0 && free_scanned < slots) {
        int win = slots - free_scanned;
        if (win > kResolveThreads) win = kResolveThreads;
        const int s = (hand + tid) % slots;
        const int ok = (tid < win && slot_state[(size_t)s * sst_ld] != epoch &&
                        slot_block[s] < 0)
                           ? 1
                           : 0;
        const int vpos = kv_prefix_sum_1024(ok, s_warp, tid);
        const int take = need - assigned;
        if (ok && vpos < take) {
          const int k_idx = s_gather[assigned + vpos];
          const int b = miss_block[k_idx];
          slot_block[s] = b;
          slot_state[(size_t)s * sst_ld] = epoch;
          slot_state[(size_t)s * sst_ld + 1] =
              kv_heat_up(slot_state[(size_t)s * sst_ld + 1]);
          res[b] = s;
          miss_slot[k_idx] = s;
        }
        if (tid == kResolveThreads - 1) {
          const int total_ok = vpos + ok;
          s_wc = (total_ok < take) ? total_ok : take;
          if (s_wc == 0) s_found_in_win = win;
        }
        __syncthreads();
        const int got = s_wc;
        if (got > 0 && ok && vpos == got - 1) s_found_in_win = tid + 1;
        __syncthreads();
        const int adv = s_found_in_win;
        hand = (hand + adv) % slots;
        free_scanned += (got < take ? win : adv);
        assigned += got;
        free_left -= got;
        if (free_left < 0) free_left = 0;
      }
      if (free_scanned >= slots) free_left = 0;

      // Pass C: parallel CLOCK windows
      long long no_prog = 0;
      const long long max_clock = 3LL * slots;
      while (assigned < need && no_prog < max_clock) {
        const long long rem_scan = max_clock - no_prog;
        int win = (rem_scan < (long long)kResolveThreads) ? (int)rem_scan
                                                          : kResolveThreads;
        if (win > slots) win = slots;
        const int s = (hand + tid) % slots;
        const bool active = (tid < win);
        const bool stamped =
            active ? (slot_state[(size_t)s * sst_ld] == epoch) : true;
        const int old = active ? slot_block[s] : -1;
        const int heat = active ? slot_state[(size_t)s * sst_ld + 1] : 0;
        const bool is_victim =
            active && !stamped && !(old >= 0 && old < blocks && heat > 0);
        const int vpos = kv_prefix_sum_1024(is_victim ? 1 : 0, s_warp, tid);
        const int take = need - assigned;

        if (tid == kResolveThreads - 1) {
          const int total_v = vpos + (is_victim ? 1 : 0);
          s_wc = (total_v < take) ? total_v : take;
          if (s_wc == 0) s_found_in_win = win;
        }
        __syncthreads();
        const int got = s_wc;
        if (got > 0 && is_victim && vpos == got - 1) s_found_in_win = tid + 1;
        __syncthreads();
        const int adv = s_found_in_win;

        if (tid < adv) {
          if (is_victim && vpos < take) {
            const int k_idx = s_gather[assigned + vpos];
            const int b = miss_block[k_idx];
            if (old >= 0 && old < blocks) res[old] = -1;
            slot_block[s] = b;
            slot_state[(size_t)s * sst_ld] = epoch;
            slot_state[(size_t)s * sst_ld + 1] = kv_heat_up(heat);
            res[b] = s;
            miss_slot[k_idx] = s;
          } else if (!stamped && old >= 0 && old < blocks && heat > 0) {
            slot_state[(size_t)s * sst_ld + 1] = kv_heat_down(heat);
          }
        }
        __syncthreads();
        hand = (hand + adv) % slots;
        if (got > 0) {
          no_prog = 0;
        } else {
          no_prog += adv;
        }
        assigned += got;
      }
      if (assigned < need) stop_overflow = true;
      if (tid == 0) s_placed += assigned;
      __syncthreads();
    }
    if (tid == 0) {
      s_hand = hand;
      if (stop_overflow) s_overflow = 1;
    }
    __syncthreads();
  }

  if (tid == 0) {
    ctl[1] = s_hand;
    ctl[2] = s_placed;
    if (s_overflow) ctl[3] = 1;
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// Kernel 1A: Pure Radiance-contract metadata resolve (sel [M, pitch] in-place)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kResolveThreads) void kv_resolve_raw_meta_kernel(
    int32_t* __restrict__ sel, const int32_t* __restrict__ nsel,
    int32_t* __restrict__ res, int32_t* __restrict__ slot_block,
    int32_t* __restrict__ slot_state, int32_t* __restrict__ ctl,
    int32_t* __restrict__ miss_block, int32_t* __restrict__ miss_slot, int M,
    int blocks, int slots, int pitch, int sst_ld, int cap, int ecache) {
  __shared__ int s_epoch, s_lookups, s_distinct, s_placed, s_overflow, s_claims,
      s_hits;
  __shared__ int s_hand, s_free, s_wc, s_rem_k, s_found_in_win;
  __shared__ int s_warp[32];
  __shared__ int s_gather[kResolveThreads];
  extern __shared__ int s_dyn[];
  int* const s_list = s_dyn;
  int* const s_ent = s_dyn + cap;

  const int tid = (int)threadIdx.x;
  if (tid == 0) {
    s_epoch = ctl[0] + 1;
    const int h = ctl[1];
    s_hand = (h >= 0 && h < slots) ? h : 0;
    s_lookups = 0;
    s_claims = 0;
    s_hits = 0;
    s_distinct = 0;
    s_placed = 0;
    s_overflow = 0;
    s_free = 0;
    ctl[2] = 0;
  }
  __syncthreads();
  const int epoch = s_epoch;

  int lookups = 0, hits = 0;
  for (int q = 0; q < M; ++q) {
    int n = nsel[q];
    if (n < 0) n = 0;
    if (n > pitch) n = pitch;
    lookups += n;
    for (int i = tid; i < n; i += kResolveThreads) {
      const size_t e = (size_t)q * pitch + i;
      const int b = sel[e];
      if ((unsigned)b >= (unsigned)blocks) continue;
      const int s = res[b];
      if (ecache > 0) s_ent[e] = s;
      if (s >= 0 && s < slots) {
        if (atomicExch(&slot_state[(size_t)s * sst_ld], epoch) != epoch) {
          slot_state[(size_t)s * sst_ld + 1] =
              kv_heat_up(slot_state[(size_t)s * sst_ld + 1]);
          ++hits;
        }
      } else if (s == -1) {
        if (atomicCAS(&res[b], -1, -2) == -1) {
          const int k = atomicAdd(&s_claims, 1);
          if (k < cap) s_list[k] = b;
        }
      }
    }
  }
  const int tot_hits = kv_prefix_sum_1024(hits, s_warp, tid);
  if (tid == kResolveThreads - 1) {
    s_hits = tot_hits + hits;
    s_lookups = lookups;
    s_distinct = s_claims;
  }
  __syncthreads();

  const int claims = s_distinct;
  const int want = (claims < slots) ? claims : slots;
  if (claims > 0) {
    if (claims <= cap) {
      kv_sort_claims(s_list, claims, tid);
      for (int i = tid; i < want; i += kResolveThreads)
        miss_block[i] = s_list[i];
    } else if (claims <= slots) {
      if (tid == 0) s_wc = 0;
      __syncthreads();
      for (int q = 0; q < M; ++q) {
        int n = nsel[q];
        if (n < 0) n = 0;
        if (n > pitch) n = pitch;
        for (int i = tid; i < n; i += kResolveThreads) {
          const int b = sel[(size_t)q * pitch + i];
          if ((unsigned)b >= (unsigned)blocks) continue;
          if (atomicCAS(&res[b], -2, -3) == -2) {
            const int k = atomicAdd(&s_wc, 1);
            if (k < slots) miss_block[k] = b;
          }
        }
      }
      __syncthreads();
      for (int q = 0; q < M; ++q) {
        int n = nsel[q];
        if (n < 0) n = 0;
        if (n > pitch) n = pitch;
        for (int i = tid; i < n; i += kResolveThreads) {
          const int b = sel[(size_t)q * pitch + i];
          if ((unsigned)b >= (unsigned)blocks) continue;
          if (res[b] == -3) res[b] = -2;
        }
      }
      __syncthreads();
      kv_sort_claims(miss_block, claims, tid);
    } else {
      const int chunk = (blocks + kResolveThreads - 1) / kResolveThreads;
      const int lo = (int)((long long)tid * chunk);
      const int hi = (lo + chunk < blocks) ? (lo + chunk) : blocks;
      int c = 0;
      for (int b = lo; b < hi; ++b) c += (res[b] == -2);
      int pos = kv_prefix_sum_1024(c, s_warp, tid);
      for (int b = lo; b < hi; ++b)
        if (res[b] == -2 && pos < slots) miss_block[pos++] = b;
      __syncthreads();
    }
    if (tid == 0) s_overflow = (claims > slots) ? 1 : 0;
    __syncthreads();

    kv_assign_victims_parallel(
        res, slot_block, slot_state, ctl, miss_block, miss_slot, s_warp,
        s_gather, s_hand, s_free, s_placed, s_overflow, s_rem_k, s_wc,
        s_found_in_win, blocks, slots, sst_ld, epoch, want, tid);

    if (s_placed < want) {
      for (int k = tid; k < want; k += kResolveThreads)
        if (miss_slot[k] < 0 && res[miss_block[k]] == -2)
          res[miss_block[k]] = -1;
    }
    if (s_distinct > slots) {
      for (int q = 0; q < M; ++q) {
        int n = nsel[q];
        if (n < 0) n = 0;
        if (n > pitch) n = pitch;
        for (int i = tid; i < n; i += kResolveThreads) {
          const int b = sel[(size_t)q * pitch + i];
          if ((unsigned)b >= (unsigned)blocks) continue;
          if (res[b] == -2) res[b] = -1;
        }
      }
    }
    __syncthreads();
  }

  for (int q = 0; q < M; ++q) {
    int n = nsel[q];
    if (n < 0) n = 0;
    if (n > pitch) n = pitch;
    for (int i = tid; i < n; i += kResolveThreads) {
      const size_t e = (size_t)q * pitch + i;
      const int b = sel[e];
      if ((unsigned)b >= (unsigned)blocks) continue;
      int s = (ecache > 0) ? s_ent[e] : -1;
      if (s < 0) s = res[b];
      sel[e] = (s >= 0) ? s : 0;
    }
  }

  if (tid == 0) {
    const int placed = s_placed;
    const int uni = s_hits + s_distinct;
    if (uni > ctl[10]) ctl[10] = uni;
    if (placed > ctl[11]) ctl[11] = placed;
    if (s_distinct > ctl[12]) ctl[12] = s_distinct;
    uint64_t* const ctr = reinterpret_cast<uint64_t*>(ctl + 4);
    ctr[0] += (uint64_t)placed;
    ctr[1] += (uint64_t)s_lookups;
    ctr[2] += 1u;
    ctl[0] = epoch;
  }
}

// ---------------------------------------------------------------------------
// Kernel 1B: Direct vLLM QSA bridge
// Resolves logical_indices [M, width] via block_table into 4-token physical
// sub-blocks, runs parallel-CLOCK resolve, and writes out_ring_indices
// [M, width] = ring_slot * 4 + (tok & 3) (or -1 for masked slots).
// ---------------------------------------------------------------------------
__device__ __forceinline__ int logical_tok_to_subblock(
    int tok, int req, int num_reqs, const int32_t* __restrict__ block_table,
    int table_stride, int table_width, int page_size, int sub_per_page,
    int total_subblocks) {
  if (tok < 0 || req < 0 || req >= num_reqs) return -1;
  const int lpage = tok / page_size;
  if (lpage >= table_width) return -1;
  const int ppage = block_table[(size_t)req * table_stride + lpage];
  if (ppage < 0) return -1;
  const int off = tok - lpage * page_size;
  const int pb = ppage * sub_per_page + (off >> 2);
  return ((unsigned)pb < (unsigned)total_subblocks) ? pb : -1;
}

__global__
__launch_bounds__(kResolveThreads) void kv_resolve_indices_meta_kernel(
    const int32_t* __restrict__ logical_indices,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_req, int32_t* __restrict__ res,
    int32_t* __restrict__ slot_block, int32_t* __restrict__ slot_state,
    int32_t* __restrict__ ctl, int32_t* __restrict__ miss_block,
    int32_t* __restrict__ miss_slot, int32_t* __restrict__ out_ring_indices,
    int M, int width, int idx_stride, int out_stride, int num_reqs,
    int table_stride, int table_width, int page_size, int blocks, int slots,
    int sst_ld, int cap) {
  __shared__ int s_epoch, s_lookups, s_distinct, s_placed, s_overflow, s_claims,
      s_hits;
  __shared__ int s_hand, s_free, s_wc, s_rem_k, s_found_in_win;
  __shared__ int s_warp[32];
  __shared__ int s_gather[kResolveThreads];
  extern __shared__ int s_dyn[];
  int* const s_list = s_dyn;

  const int tid = (int)threadIdx.x;
  const int sub_per_page = page_size >> 2;

  if (tid == 0) {
    s_epoch = ctl[0] + 1;
    const int h = ctl[1];
    s_hand = (h >= 0 && h < slots) ? h : 0;
    s_lookups = 0;
    s_claims = 0;
    s_hits = 0;
    s_distinct = 0;
    s_placed = 0;
    s_overflow = 0;
    s_free = 0;
    ctl[2] = 0;
  }
  __syncthreads();
  const int epoch = s_epoch;

  // Step 2: deduplicate consecutive tokens sharing the same 4-token block
  int lookups = 0, hits = 0;
  for (int q = 0; q < M; ++q) {
    const int req = token_to_req[q];
    const int32_t* row_in = logical_indices + (size_t)q * idx_stride;
    for (int col = tid; col < width; col += kResolveThreads) {
      const int tok = row_in[col];
      if (tok < 0) continue;
      if (col > 0) {
        const int prev = row_in[col - 1];
        if (prev >= 0 && (prev >> 2) == (tok >> 2)) continue;
      }
      const int pb =
          logical_tok_to_subblock(tok, req, num_reqs, block_table, table_stride,
                                  table_width, page_size, sub_per_page, blocks);
      if (pb < 0) continue;
      ++lookups;
      const int s = res[pb];
      if (s >= 0 && s < slots) {
        if (atomicExch(&slot_state[(size_t)s * sst_ld], epoch) != epoch) {
          slot_state[(size_t)s * sst_ld + 1] =
              kv_heat_up(slot_state[(size_t)s * sst_ld + 1]);
          ++hits;
        }
      } else if (s == -1) {
        if (atomicCAS(&res[pb], -1, -2) == -1) {
          const int k = atomicAdd(&s_claims, 1);
          if (k < cap) s_list[k] = pb;
        }
      }
    }
  }
  const int tot_hits = kv_prefix_sum_1024(hits, s_warp, tid);
  const int tot_lookups = kv_prefix_sum_1024(lookups, s_warp, tid);
  if (tid == kResolveThreads - 1) {
    s_hits = tot_hits + hits;
    s_lookups = tot_lookups + lookups;
    s_distinct = s_claims;
  }
  __syncthreads();

  const int claims = s_distinct;
  const int want = (claims < slots) ? claims : slots;
  if (claims > 0) {
    if (claims <= cap) {
      kv_sort_claims(s_list, claims, tid);
      for (int i = tid; i < want; i += kResolveThreads)
        miss_block[i] = s_list[i];
    } else if (claims <= slots) {
      if (tid == 0) s_wc = 0;
      __syncthreads();
      for (int q = 0; q < M; ++q) {
        const int req = token_to_req[q];
        const int32_t* row_in = logical_indices + (size_t)q * idx_stride;
        for (int col = tid; col < width; col += kResolveThreads) {
          const int tok = row_in[col];
          if (tok < 0) continue;
          if (col > 0) {
            const int prev = row_in[col - 1];
            if (prev >= 0 && (prev >> 2) == (tok >> 2)) continue;
          }
          const int pb = logical_tok_to_subblock(
              tok, req, num_reqs, block_table, table_stride, table_width,
              page_size, sub_per_page, blocks);
          if (pb < 0) continue;
          if (atomicCAS(&res[pb], -2, -3) == -2) {
            const int k = atomicAdd(&s_wc, 1);
            if (k < slots) miss_block[k] = pb;
          }
        }
      }
      __syncthreads();
      for (int k = tid; k < s_wc && k < slots; k += kResolveThreads) {
        const int pb = miss_block[k];
        if (res[pb] == -3) res[pb] = -2;
      }
      __syncthreads();
      kv_sort_claims(miss_block, claims, tid);
    } else {
      const int chunk = (blocks + kResolveThreads - 1) / kResolveThreads;
      const int lo = (int)((long long)tid * chunk);
      const int hi = (lo + chunk < blocks) ? (lo + chunk) : blocks;
      int c = 0;
      for (int b = lo; b < hi; ++b) c += (res[b] == -2);
      int pos = kv_prefix_sum_1024(c, s_warp, tid);
      for (int b = lo; b < hi; ++b)
        if (res[b] == -2 && pos < slots) miss_block[pos++] = b;
      __syncthreads();
    }
    if (tid == 0) s_overflow = (claims > slots) ? 1 : 0;
    __syncthreads();

    kv_assign_victims_parallel(
        res, slot_block, slot_state, ctl, miss_block, miss_slot, s_warp,
        s_gather, s_hand, s_free, s_placed, s_overflow, s_rem_k, s_wc,
        s_found_in_win, blocks, slots, sst_ld, epoch, want, tid);

    if (s_placed < want) {
      for (int k = tid; k < want; k += kResolveThreads)
        if (miss_slot[k] < 0 && res[miss_block[k]] == -2)
          res[miss_block[k]] = -1;
    }
    if (s_distinct > slots) {
      for (int q = 0; q < M; ++q) {
        const int req = token_to_req[q];
        const int32_t* row_in = logical_indices + (size_t)q * idx_stride;
        for (int col = tid; col < width; col += kResolveThreads) {
          const int tok = row_in[col];
          if (tok < 0) continue;
          const int pb = logical_tok_to_subblock(
              tok, req, num_reqs, block_table, table_stride, table_width,
              page_size, sub_per_page, blocks);
          if (pb >= 0 && res[pb] == -2) res[pb] = -1;
        }
      }
    }
    __syncthreads();
  }

  // Step 7: write out_ring_indices [M, width] = ring_slot * 4 + (tok & 3)
  for (int q = 0; q < M; ++q) {
    const int req = token_to_req[q];
    const int32_t* row_in = logical_indices + (size_t)q * idx_stride;
    int32_t* row_out = out_ring_indices + (size_t)q * out_stride;
    for (int col = tid; col < width; col += kResolveThreads) {
      const int tok = row_in[col];
      if (tok < 0) {
        row_out[col] = -1;
        continue;
      }
      const int pb =
          logical_tok_to_subblock(tok, req, num_reqs, block_table, table_stride,
                                  table_width, page_size, sub_per_page, blocks);
      if (pb < 0) {
        row_out[col] = -1;
        continue;
      }
      const int s = res[pb];
      row_out[col] = ((s >= 0) ? s : 0) * 4 + (tok & 3);
    }
  }

  if (tid == 0) {
    const int placed = s_placed;
    const int uni = s_hits + s_distinct;
    if (uni > ctl[10]) ctl[10] = uni;
    if (placed > ctl[11]) ctl[11] = placed;
    if (s_distinct > ctl[12]) ctl[12] = s_distinct;
    uint64_t* const ctr = reinterpret_cast<uint64_t*>(ctl + 4);
    ctr[0] += (uint64_t)placed;
    ctr[1] += (uint64_t)s_lookups;
    ctr[2] += 1u;
    ctl[0] = epoch;
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Multi-CU parallel miss copy (100% graph-recordable, reads ctl[2])
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kCopyThreads) void kv_copy_misses_multicu_kernel(
    const int32_t* __restrict__ ctl, const int32_t* __restrict__ miss_block,
    const int32_t* __restrict__ miss_slot, const uint8_t* __restrict__ host,
    uint8_t* __restrict__ cache, int bbytes) {
  const int placed = ctl[2];
  if (placed <= 0) return;
  const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int num_warps = (gridDim.x * blockDim.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (bbytes >= 16 && (bbytes & 15) == 0) {
    const int vec = bbytes >> 4;
    for (int k = global_warp; k < placed; k += num_warps) {
      const int dst_s = miss_slot[k];
      if (dst_s < 0) continue;
      const kv_v16* __restrict__ src =
          reinterpret_cast<const kv_v16*>(host) + (size_t)miss_block[k] * vec;
      kv_v16* __restrict__ dst =
          reinterpret_cast<kv_v16*>(cache) + (size_t)dst_s * vec;
      int i = lane;
      for (; i + 96 < vec; i += 128) {
        const kv_v16 a = src[i], b = src[i + 32], c = src[i + 64],
                     d = src[i + 96];
        dst[i] = a;
        dst[i + 32] = b;
        dst[i + 64] = c;
        dst[i + 96] = d;
      }
      for (; i < vec; i += 32) dst[i] = src[i];
    }
  } else {
    for (int k = global_warp; k < placed; k += num_warps) {
      const int dst_s = miss_slot[k];
      if (dst_s < 0) continue;
      const uint8_t* src = host + (size_t)miss_block[k] * bbytes;
      uint8_t* dst = cache + (size_t)dst_s * bbytes;
      for (int i = lane; i < bbytes; i += 32) dst[i] = src[i];
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Single-launch compacted 1-layer stage H2D copy (28 GB/s on V620)
// Copies host_mirror[active_hma_blocks[i]] -> vram_stage[i] for i in
// [0, num_active). Launch on a side HIP stream for full compute overlap.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kCopyThreads) void kv_stage_copy_compact_kernel(
    const uint8_t* __restrict__ host_mirror, uint8_t* __restrict__ vram_stage,
    const int32_t* __restrict__ active_hma_blocks, int64_t num_active,
    int64_t hma_block_bytes) {
  const int64_t vec_per_block = hma_block_bytes >> 4;
  const int64_t total_vecs = num_active * vec_per_block;
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const kv_v16* __restrict__ h16 = reinterpret_cast<const kv_v16*>(host_mirror);
  kv_v16* __restrict__ d16 = reinterpret_cast<kv_v16*>(vram_stage);
  for (int64_t idx = tid; idx < total_vecs; idx += stride) {
    const int64_t stage_idx = idx / vec_per_block;
    const int64_t off = idx - stage_idx * vec_per_block;
    const int32_t hma_blk = active_hma_blocks[stage_idx];
    if (hma_blk >= 0) {
      d16[stage_idx * vec_per_block + off] =
          h16[(int64_t)hma_blk * vec_per_block + off];
    }
  }
}

static int64_t kv_pow2ceil(int64_t n) {
  int64_t p = 1;
  while (p < n && p <= (1LL << 30)) p <<= 1;
  return p;
}

static int calc_resolve_lds_cap(int device, int64_t bound, int& room_out) {
  const auto* pr = at::cuda::getDeviceProperties(device);
  // Static shared: s_gather[1024] + s_warp[32] + scalars (~4.3 KiB)
  const size_t stat = (size_t)kResolveThreads * sizeof(int) + 512;
  if (pr->sharedMemPerBlock <= stat) {
    room_out = 0;
    return 0;
  }
  size_t r = (pr->sharedMemPerBlock - stat) / sizeof(int);
  size_t p = 1;
  while (p * 2 <= r) p *= 2;
  room_out = (int)p;
  int top = 1;
  while (top <= room_out / 2) top *= 2;
  int cap = 1;
  while ((int64_t)cap < bound && cap < top) cap <<= 1;
  return cap;
}

}  // namespace

// ===========================================================================
// Public C++ entry points (bound in csrc/rocm/torch_bindings.cpp)
// ===========================================================================

torch::Tensor alloc_mapped_host_kv_rdna2(int64_t nbytes,
                                         int64_t headroom_bytes) {
  TORCH_CHECK(nbytes > 0, "alloc_mapped_host_kv_rdna2: nbytes must be > 0");
  TORCH_CHECK(headroom_bytes >= 0,
              "alloc_mapped_host_kv_rdna2: headroom_bytes must be >= 0");
  const int64_t avail = read_mem_available_bytes();
  if (avail >= 0 && nbytes + headroom_bytes > avail) {
    TORCH_CHECK(false, "alloc_mapped_host_kv_rdna2: requested ",
                (double)nbytes / (1024.0 * 1024.0 * 1024.0), " GiB + ",
                (double)headroom_bytes / (1024.0 * 1024.0 * 1024.0),
                " GiB headroom exceeds host MemAvailable (",
                (double)avail / (1024.0 * 1024.0 * 1024.0), " GiB)");
  }
  const int dev = at::cuda::current_device();
  const at::cuda::CUDAGuard guard(dev);
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;
  hipError_t err = hipHostMalloc(&host_ptr, static_cast<size_t>(nbytes),
                                 hipHostMallocMapped);
  TORCH_CHECK(err == hipSuccess, "alloc_mapped_host_kv_rdna2: hipHostMalloc(",
              nbytes, ") failed: ", hipGetErrorString(err));
  err = hipHostGetDevicePointer(&dev_ptr, host_ptr, 0);
  if (err != hipSuccess) {
    (void)hipHostFree(host_ptr);
    TORCH_CHECK(false, "alloc_mapped_host_kv_rdna2: hipHostGetDevicePointer ",
                "failed: ", hipGetErrorString(err));
  }
  std::memset(host_ptr, 0, static_cast<size_t>(nbytes));
  auto options =
      at::TensorOptions().dtype(at::kByte).device(at::Device(at::kCUDA, dev));
  return torch::from_blob(
      dev_ptr, {nbytes}, [host_ptr](void*) { (void)hipHostFree(host_ptr); },
      options);
}

torch::Tensor map_fd_host_kv_rdna2(int64_t fd, int64_t nbytes,
                                   int64_t headroom_bytes, bool zero_init) {
  TORCH_CHECK(fd >= 0, "map_fd_host_kv_rdna2: invalid fd");
  TORCH_CHECK(nbytes > 0, "map_fd_host_kv_rdna2: nbytes must be > 0");
  TORCH_CHECK(headroom_bytes >= 0,
              "map_fd_host_kv_rdna2: headroom_bytes must be >= 0");
  if (headroom_bytes > 0) {
    const int64_t avail = read_mem_available_bytes();
    if (avail >= 0 && nbytes + headroom_bytes > avail) {
      TORCH_CHECK(false, "map_fd_host_kv_rdna2: requested ",
                  (double)nbytes / (1024.0 * 1024.0 * 1024.0), " GiB + ",
                  (double)headroom_bytes / (1024.0 * 1024.0 * 1024.0),
                  " GiB headroom exceeds host MemAvailable (",
                  (double)avail / (1024.0 * 1024.0 * 1024.0), " GiB)");
    }
  }
  const int dev = at::cuda::current_device();
  const at::cuda::CUDAGuard guard(dev);
  const size_t sz = static_cast<size_t>(nbytes);
  void* host_ptr = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED,
                        static_cast<int>(fd), 0);
  TORCH_CHECK(host_ptr != MAP_FAILED, "map_fd_host_kv_rdna2: mmap(", nbytes,
              ") failed");
  if (zero_init) {
    std::memset(host_ptr, 0, sz);
  }
  hipError_t err = hipHostRegister(host_ptr, sz, hipHostRegisterMapped);
  if (err != hipSuccess) {
    munmap(host_ptr, sz);
    TORCH_CHECK(false, "map_fd_host_kv_rdna2: hipHostRegister(", nbytes,
                ") failed: ", hipGetErrorString(err));
  }
  void* dev_ptr = nullptr;
  err = hipHostGetDevicePointer(&dev_ptr, host_ptr, 0);
  if (err != hipSuccess) {
    (void)hipHostUnregister(host_ptr);
    munmap(host_ptr, sz);
    TORCH_CHECK(false, "map_fd_host_kv_rdna2: hipHostGetDevicePointer ",
                "failed: ", hipGetErrorString(err));
  }
  auto options =
      at::TensorOptions().dtype(at::kByte).device(at::Device(at::kCUDA, dev));
  return torch::from_blob(
      dev_ptr, {nbytes},
      [host_ptr, sz](void*) {
        (void)hipHostUnregister(host_ptr);
        munmap(host_ptr, sz);
      },
      options);
}

void qsa_kv_store_streamed_int4_rdna2(
    torch::Tensor key, torch::Tensor value, torch::Tensor host_mirror,
    torch::Tensor vram_cache, torch::Tensor slot_mapping,
    torch::Tensor map_table, int64_t page_size, int64_t mode, bool use_rht) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && host_mirror.is_cuda() &&
                  vram_cache.is_cuda() && slot_mapping.is_cuda() &&
                  map_table.is_cuda(),
              "qsa_kv_store_streamed_int4_rdna2 requires HIP tensors");
  TORCH_CHECK(key.scalar_type() == at::kHalf &&
                  value.scalar_type() == at::kHalf &&
                  host_mirror.scalar_type() == at::kByte &&
                  vram_cache.scalar_type() == at::kByte &&
                  slot_mapping.scalar_type() == at::kLong &&
                  map_table.scalar_type() == at::kInt,
              "qsa_kv_store_streamed_int4_rdna2: invalid tensor dtypes");
  TORCH_CHECK(key.dim() == 3 && value.sizes() == key.sizes(),
              "key/value must be [tokens, heads, dim]");
  TORCH_CHECK(host_mirror.is_contiguous() && vram_cache.is_contiguous() &&
                  slot_mapping.is_contiguous() && map_table.is_contiguous(),
              "host_mirror, vram_cache, slot_mapping, map_table must be "
              "contiguous");
  TORCH_CHECK(mode == 0 || mode == 1, "mode must be 0 (ring) or 1 (stage)");
  TORCH_CHECK(page_size > 0 && (page_size % 4) == 0,
              "page_size must be a positive multiple of 4");

  const int64_t tokens = key.size(0), heads = key.size(1), dim = key.size(2);
  TORCH_CHECK(heads > 0 && dim > 0 && (dim % 32) == 0,
              "dim must be a positive multiple of 32");
  const int64_t record_bytes = dim / 2 + 4 * (dim / 32);
  const int64_t sub_bytes = 4 * 2 * heads * record_bytes;
  TORCH_CHECK(host_mirror.numel() % sub_bytes == 0 &&
                  vram_cache.numel() % sub_bytes == 0,
              "mirror/vram_cache byte sizes must be multiples of subblock "
              "bytes");
  const int64_t n_host_sub = host_mirror.numel() / sub_bytes;
  const int64_t n_vram_sub = vram_cache.numel() / sub_bytes;
  TORCH_CHECK(slot_mapping.numel() == tokens,
              "slot_mapping length must match tokens");

  const at::cuda::OptionalCUDAGuard guard(device_of(key));
  const auto* props = at::cuda::getDeviceProperties(key.get_device());
  TORCH_CHECK(props->warpSize == 32,
              "qsa_kv_store_streamed_int4_rdna2 requires Wave32");
  if (tokens == 0) return;

  const auto stream = at::cuda::getCurrentCUDAStream();
  if (tokens >= 32 && (dim == 128 || dim == 256)) {
#define LAUNCH_STREAMED_INT4_PREFILL(Dim)                                   \
  write_streamed_int4_prefill_kernel<Dim, kPrefillThreads>                  \
      <<<static_cast<unsigned>(tokens), kPrefillThreads, 0, stream>>>(      \
          reinterpret_cast<const half*>(key.data_ptr()),                    \
          reinterpret_cast<const half*>(value.data_ptr()),                  \
          host_mirror.data_ptr<uint8_t>(), vram_cache.data_ptr<uint8_t>(),  \
          slot_mapping.data_ptr<int64_t>(), map_table.data_ptr<int32_t>(),  \
          heads, n_host_sub, n_vram_sub, page_size, map_table.numel(),      \
          static_cast<int>(mode), use_rht, key.stride(0), key.stride(1),    \
          key.stride(2), value.stride(0), value.stride(1), value.stride(2), \
          record_bytes)
    if (dim == 128) {
      LAUNCH_STREAMED_INT4_PREFILL(128);
    } else {
      LAUNCH_STREAMED_INT4_PREFILL(256);
    }
#undef LAUNCH_STREAMED_INT4_PREFILL
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const int64_t waves = 2 * tokens * heads * (dim / 32);
  const int64_t grid = (waves + 3) / 4;
  write_streamed_int4_decode_kernel<<<static_cast<unsigned>(grid), 128, 0,
                                      stream>>>(
      reinterpret_cast<const half*>(key.data_ptr()),
      reinterpret_cast<const half*>(value.data_ptr()),
      host_mirror.data_ptr<uint8_t>(), vram_cache.data_ptr<uint8_t>(),
      slot_mapping.data_ptr<int64_t>(), map_table.data_ptr<int32_t>(), tokens,
      heads, dim, n_host_sub, n_vram_sub, page_size, map_table.numel(),
      static_cast<int>(mode), use_rht, key.stride(0), key.stride(1),
      key.stride(2), value.stride(0), value.stride(1), value.stride(2),
      record_bytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_kv_store_streamed_fp16_rdna2(torch::Tensor key, torch::Tensor value,
                                      torch::Tensor host_mirror,
                                      torch::Tensor vram_cache,
                                      torch::Tensor slot_mapping,
                                      torch::Tensor map_table,
                                      int64_t page_size, int64_t mode) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && host_mirror.is_cuda() &&
                  vram_cache.is_cuda() && slot_mapping.is_cuda() &&
                  map_table.is_cuda(),
              "qsa_kv_store_streamed_fp16_rdna2 requires HIP tensors");
  TORCH_CHECK(key.scalar_type() == at::kHalf &&
                  value.scalar_type() == at::kHalf &&
                  host_mirror.scalar_type() == at::kHalf &&
                  vram_cache.scalar_type() == at::kHalf &&
                  slot_mapping.scalar_type() == at::kLong &&
                  map_table.scalar_type() == at::kInt,
              "qsa_kv_store_streamed_fp16_rdna2: invalid tensor dtypes");
  TORCH_CHECK(key.dim() == 3 && value.sizes() == key.sizes(),
              "key/value must be [tokens, heads, dim]");
  TORCH_CHECK(host_mirror.is_contiguous() && vram_cache.is_contiguous() &&
                  slot_mapping.is_contiguous() && map_table.is_contiguous(),
              "host_mirror, vram_cache, slot_mapping, map_table must be "
              "contiguous");
  TORCH_CHECK(mode == 0 || mode == 1, "mode must be 0 (ring) or 1 (stage)");
  TORCH_CHECK(page_size > 0 && (page_size % 4) == 0,
              "page_size must be a positive multiple of 4");

  const int64_t tokens = key.size(0), heads = key.size(1), dim = key.size(2);
  const int64_t sub_elems = 4 * 2 * heads * dim;
  TORCH_CHECK(host_mirror.numel() % sub_elems == 0 &&
                  vram_cache.numel() % sub_elems == 0,
              "mirror/vram_cache sizes must be multiples of subblock elements");
  const int64_t n_host_sub = host_mirror.numel() / sub_elems;
  const int64_t n_vram_sub = vram_cache.numel() / sub_elems;
  TORCH_CHECK(slot_mapping.numel() == tokens,
              "slot_mapping length must match tokens");
  if (tokens == 0) return;

  const at::cuda::OptionalCUDAGuard guard(device_of(key));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const bool vec8 =
      ((dim & 7) == 0) && key.stride(2) == 1 && value.stride(2) == 1 &&
      ((key.stride(0) & 7) == 0) && ((key.stride(1) & 7) == 0) &&
      ((value.stride(0) & 7) == 0) && ((value.stride(1) & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(key.data_ptr()) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(value.data_ptr()) & 15u) == 0);
  write_streamed_fp16_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
      reinterpret_cast<const half*>(key.data_ptr()),
      reinterpret_cast<const half*>(value.data_ptr()),
      reinterpret_cast<half*>(host_mirror.data_ptr()),
      reinterpret_cast<half*>(vram_cache.data_ptr()),
      slot_mapping.data_ptr<int64_t>(), map_table.data_ptr<int32_t>(), heads,
      dim, n_host_sub, n_vram_sub, page_size, map_table.numel(),
      static_cast<int>(mode), key.stride(0), key.stride(1), key.stride(2),
      value.stride(0), value.stride(1), value.stride(2), vec8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_kv_resolve_raw_rdna2(torch::Tensor sel, torch::Tensor nsel,
                              torch::Tensor res, torch::Tensor slot_block,
                              torch::Tensor slot_state, torch::Tensor ctl,
                              torch::Tensor host_mirror,
                              torch::Tensor vram_ring, torch::Tensor miss_block,
                              torch::Tensor miss_slot) {
  TORCH_CHECK(sel.is_cuda() && nsel.is_cuda() && res.is_cuda() &&
                  slot_block.is_cuda() && slot_state.is_cuda() &&
                  ctl.is_cuda() && host_mirror.is_cuda() &&
                  vram_ring.is_cuda() && miss_block.is_cuda() &&
                  miss_slot.is_cuda(),
              "qsa_kv_resolve_raw_rdna2 requires HIP tensors");
  TORCH_CHECK(
      sel.dim() == 2 && sel.stride(1) == 1 && sel.scalar_type() == at::kInt,
      "sel must be row-contiguous int32 [M, pitch]");
  TORCH_CHECK(nsel.scalar_type() == at::kInt && res.scalar_type() == at::kInt &&
                  slot_block.scalar_type() == at::kInt &&
                  slot_state.scalar_type() == at::kInt &&
                  ctl.scalar_type() == at::kInt &&
                  miss_block.scalar_type() == at::kInt &&
                  miss_slot.scalar_type() == at::kInt,
              "metadata tensors must be int32");
  TORCH_CHECK(host_mirror.is_contiguous() && vram_ring.is_contiguous(),
              "host_mirror and vram_ring must be contiguous");

  const int M = static_cast<int>(sel.size(0));
  const int pitch = static_cast<int>(sel.stride(0));
  const int blocks = static_cast<int>(res.numel());
  const int slots = static_cast<int>(slot_block.numel());
  TORCH_CHECK(M > 0 && pitch > 0 && blocks > 0 && slots > 0,
              "invalid resolve dimensions");
  TORCH_CHECK(slot_state.dim() == 2 && slot_state.size(0) >= slots &&
                  slot_state.stride(1) == 1 && slot_state.stride(0) >= 2,
              "slot_state must be [slots, >=2]");
  TORCH_CHECK(ctl.numel() >= 16 && ctl.is_contiguous(),
              "ctl must be contiguous int32[>=16]");
  const int64_t host_total_bytes =
      host_mirror.numel() * host_mirror.element_size();
  const int64_t ring_total_bytes = vram_ring.numel() * vram_ring.element_size();
  TORCH_CHECK(host_total_bytes % blocks == 0 && ring_total_bytes % slots == 0,
              "host_mirror/vram_ring byte size mismatch with blocks/slots");
  const int bbytes = static_cast<int>(host_total_bytes / blocks);
  TORCH_CHECK(ring_total_bytes / slots == bbytes,
              "host_mirror and vram_ring block byte sizes disagree");
  TORCH_CHECK(
      miss_block.numel() >= kv_pow2ceil(slots) && miss_slot.numel() >= slots,
      "miss scratch buffers too small (miss_block needs "
      "next_pow2(slots), miss_slot needs slots)");

  const at::cuda::OptionalCUDAGuard guard(device_of(sel));
  const int dev = sel.get_device();
  const auto* props = at::cuda::getDeviceProperties(dev);
  TORCH_CHECK(props->warpSize == 32,
              "qsa_kv_resolve_raw_rdna2 requires Wave32");

  int room = 0;
  const int cap = calc_resolve_lds_cap(dev, (int64_t)M * pitch, room);
  TORCH_CHECK(cap >= 1, "insufficient LDS for qsa_kv_resolve_raw_rdna2");
  const int64_t entries = (int64_t)M * pitch;
  const int ecache =
      (entries <= (int64_t)(room - cap)) ? static_cast<int>(entries) : 0;

  const auto stream = at::cuda::getCurrentCUDAStream();
  kv_resolve_raw_meta_kernel<<<1, kResolveThreads,
                               (size_t)(cap + ecache) * sizeof(int), stream>>>(
      sel.data_ptr<int32_t>(), nsel.data_ptr<int32_t>(),
      res.data_ptr<int32_t>(), slot_block.data_ptr<int32_t>(),
      slot_state.data_ptr<int32_t>(), ctl.data_ptr<int32_t>(),
      miss_block.data_ptr<int32_t>(), miss_slot.data_ptr<int32_t>(), M, blocks,
      slots, pitch, static_cast<int>(slot_state.stride(0)), cap, ecache);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const unsigned num_cus =
      static_cast<unsigned>(std::max(1, props->multiProcessorCount));
  kv_copy_misses_multicu_kernel<<<num_cus, kCopyThreads, 0, stream>>>(
      ctl.data_ptr<int32_t>(), miss_block.data_ptr<int32_t>(),
      miss_slot.data_ptr<int32_t>(),
      reinterpret_cast<const uint8_t*>(host_mirror.data_ptr()),
      reinterpret_cast<uint8_t*>(vram_ring.data_ptr()), bbytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_kv_resolve_indices_rdna2(
    torch::Tensor logical_indices, torch::Tensor block_table,
    torch::Tensor token_to_req, torch::Tensor res, torch::Tensor slot_block,
    torch::Tensor slot_state, torch::Tensor ctl, torch::Tensor host_mirror,
    torch::Tensor vram_ring, torch::Tensor miss_block, torch::Tensor miss_slot,
    torch::Tensor out_ring_indices, int64_t page_size) {
  TORCH_CHECK(logical_indices.is_cuda() && block_table.is_cuda() &&
                  token_to_req.is_cuda() && res.is_cuda() &&
                  slot_block.is_cuda() && slot_state.is_cuda() &&
                  ctl.is_cuda() && host_mirror.is_cuda() &&
                  vram_ring.is_cuda() && miss_block.is_cuda() &&
                  miss_slot.is_cuda() && out_ring_indices.is_cuda(),
              "qsa_kv_resolve_indices_rdna2 requires HIP tensors");
  TORCH_CHECK(logical_indices.dim() == 2 && logical_indices.stride(1) == 1 &&
                  logical_indices.scalar_type() == at::kInt,
              "logical_indices must be row-contiguous int32 [M, width]");
  TORCH_CHECK(out_ring_indices.sizes() == logical_indices.sizes() &&
                  out_ring_indices.stride(1) == 1 &&
                  out_ring_indices.scalar_type() == at::kInt,
              "out_ring_indices must match logical_indices");
  TORCH_CHECK(block_table.dim() == 2 && block_table.stride(1) == 1 &&
                  block_table.scalar_type() == at::kInt,
              "block_table must be row-contiguous int32 [num_reqs, max_blks]");
  TORCH_CHECK(token_to_req.scalar_type() == at::kInt &&
                  token_to_req.numel() >= logical_indices.size(0),
              "token_to_req must be int32 [>=M]");
  TORCH_CHECK(page_size > 0 && (page_size % 4) == 0,
              "page_size must be a positive multiple of 4");
  TORCH_CHECK(host_mirror.is_contiguous() && vram_ring.is_contiguous(),
              "host_mirror and vram_ring must be contiguous");

  const int M = static_cast<int>(logical_indices.size(0));
  const int width = static_cast<int>(logical_indices.size(1));
  if (M == 0 || width == 0) return;

  const int blocks = static_cast<int>(res.numel());
  const int slots = static_cast<int>(slot_block.numel());
  const int64_t host_total_bytes =
      host_mirror.numel() * host_mirror.element_size();
  const int64_t ring_total_bytes = vram_ring.numel() * vram_ring.element_size();
  TORCH_CHECK(host_total_bytes % blocks == 0 && ring_total_bytes % slots == 0,
              "host_mirror/vram_ring byte size mismatch with blocks/slots");
  const int bbytes = static_cast<int>(host_total_bytes / blocks);
  TORCH_CHECK(ring_total_bytes / slots == bbytes,
              "host_mirror and vram_ring block byte sizes disagree");
  TORCH_CHECK(
      miss_block.numel() >= kv_pow2ceil(slots) && miss_slot.numel() >= slots,
      "miss scratch buffers too small (miss_block needs "
      "next_pow2(slots), miss_slot needs slots)");

  const at::cuda::OptionalCUDAGuard guard(device_of(logical_indices));
  const int dev = logical_indices.get_device();
  const auto* props = at::cuda::getDeviceProperties(dev);
  TORCH_CHECK(props->warpSize == 32,
              "qsa_kv_resolve_indices_rdna2 requires Wave32");

  // Upper bound on distinct 4-token blocks per row is (width + 3) / 4 + 1
  const int64_t max_sub_per_row = (width + 3) / 4 + 1;
  int room = 0;
  const int cap = calc_resolve_lds_cap(dev, (int64_t)M * max_sub_per_row, room);
  TORCH_CHECK(cap >= 1, "insufficient LDS for qsa_kv_resolve_indices_rdna2");

  const auto stream = at::cuda::getCurrentCUDAStream();
  kv_resolve_indices_meta_kernel<<<1, kResolveThreads,
                                   (size_t)cap * sizeof(int), stream>>>(
      logical_indices.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
      token_to_req.data_ptr<int32_t>(), res.data_ptr<int32_t>(),
      slot_block.data_ptr<int32_t>(), slot_state.data_ptr<int32_t>(),
      ctl.data_ptr<int32_t>(), miss_block.data_ptr<int32_t>(),
      miss_slot.data_ptr<int32_t>(), out_ring_indices.data_ptr<int32_t>(), M,
      width, static_cast<int>(logical_indices.stride(0)),
      static_cast<int>(out_ring_indices.stride(0)),
      static_cast<int>(block_table.size(0)),
      static_cast<int>(block_table.stride(0)),
      static_cast<int>(block_table.size(1)), static_cast<int>(page_size),
      blocks, slots, static_cast<int>(slot_state.stride(0)), cap);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const unsigned num_cus =
      static_cast<unsigned>(std::max(1, props->multiProcessorCount));
  kv_copy_misses_multicu_kernel<<<num_cus, kCopyThreads, 0, stream>>>(
      ctl.data_ptr<int32_t>(), miss_block.data_ptr<int32_t>(),
      miss_slot.data_ptr<int32_t>(),
      reinterpret_cast<const uint8_t*>(host_mirror.data_ptr()),
      reinterpret_cast<uint8_t*>(vram_ring.data_ptr()), bbytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_kv_stage_copy_rdna2(torch::Tensor host_mirror,
                             torch::Tensor vram_stage,
                             torch::Tensor active_hma_blocks,
                             int64_t num_active, int64_t hma_block_bytes) {
  TORCH_CHECK(host_mirror.is_cuda() && vram_stage.is_cuda() &&
                  active_hma_blocks.is_cuda(),
              "qsa_kv_stage_copy_rdna2 requires HIP tensors");
  TORCH_CHECK(host_mirror.is_contiguous() && vram_stage.is_contiguous() &&
                  active_hma_blocks.is_contiguous() &&
                  active_hma_blocks.scalar_type() == at::kInt,
              "invalid stage copy tensor layout/dtype");
  TORCH_CHECK(hma_block_bytes > 0 && (hma_block_bytes % 16) == 0,
              "hma_block_bytes must be a positive multiple of 16");
  if (num_active <= 0) return;
  TORCH_CHECK(active_hma_blocks.numel() >= num_active,
              "active_hma_blocks shorter than num_active");
  TORCH_CHECK(vram_stage.numel() * vram_stage.element_size() >=
                  num_active * hma_block_bytes,
              "vram_stage buffer too small for num_active blocks");

  const at::cuda::OptionalCUDAGuard guard(device_of(vram_stage));
  const auto stream = at::cuda::getCurrentCUDAStream();
  // 16 CUs saturates PCIe 4.0 x16 (28.2 GB/s) while leaving 20 CUs for compute.
  kv_stage_copy_compact_kernel<<<16, kCopyThreads, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(host_mirror.data_ptr()),
      reinterpret_cast<uint8_t*>(vram_stage.data_ptr()),
      active_hma_blocks.data_ptr<int32_t>(), num_active, hma_block_bytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
