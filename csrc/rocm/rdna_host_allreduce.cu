// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Rank-ordered all-reduce through host memory for TP groups without GPU P2P
// (2..8 ranks, one process per rank). Opt-in: VLLM_RDNA_HOST_AR=1, see
// vllm/distributed/device_communicators/rdna_host_all_reduce.py.
//
// rdna_ar (rdna_allreduce.cu) pushes into the peers' VRAM, so it needs P2P and
// covers messages up to its one-shot gate. On hosts where P2P is off (or
// unreliable) every all-reduce otherwise goes to RCCL. This op moves the
// partials through one POSIX shared-memory segment that each rank registers as
// mapped pinned memory, entirely on the GPU: no host copies or host waits per
// call, and no per-call host-visible arguments, so it can be captured in a
// CUDA/HIP graph. The sum is ((x0 + x1) + x2) + ... in rank order, rounded to
// the value dtype after every add (as a chain of torch add_), so every rank
// gets the same bits and the result does not depend on timing or message size.
//
// Segment (the same pages in every process; each passes its own device
// pointer):
//   [0, 4096)  header: int64 ready[j] at byte 64*j, int64 done[j] at byte
//              1024 + 64*j (separate 64-byte lines)
//   [4096, ..) 2 slot sets x world ranks x slot_bytes
// Per process: int64 seq[1] in GPU memory (the call counter, advanced by the
// kernels), int32 err[1].
//
// Call n = seq + 1 on rank r, partial x:
//   K1 (many blocks): wait done[j] >= n - 2 for all j (slot set n % 2 is free),
//      store x to slot[n % 2][r], __threadfence_system().
//   K2 (1 thread):    seq = n; ready[r] = n (system-scope release).
//   K3 (many blocks): wait ready[j] >= n for all j (system-scope acquire), then
//      out = ordered sum; own partial from VRAM, the peers' from their slots.
//   K4 (1 thread):    done[r] = n (release).
// Every spin is bounded by a clock budget. A timeout sets err = 1 + (which
// wait) and the call returns wrong values instead of hanging the GPU; the host
// checks err outside graph capture (rdna_host_ar_error).
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>

namespace {
constexpr int kMaxWorld = 8;
constexpr int64_t kHeader = 4096;
constexpr int64_t kDoneOffset = 1024;
constexpr int kThreads = 256;
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int64_t load_acquire(const int64_t* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void store_release(int64_t* p, int64_t v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Thread 0 spins until counters[8*j] >= target for every rank j, bounded by
// `budget` wall-clock ticks; the block waits for it.
__device__ __forceinline__ void block_wait(const int64_t* counters, int world,
                                           int64_t target, int64_t budget,
                                           int* err, int code) {
  if (threadIdx.x == 0) {
    const int64_t start = wall_clock64();
    for (int j = 0; j < world; ++j) {
      while (load_acquire(counters + 8 * j) < target) {
        if (wall_clock64() - start > budget) {
          atomicExch(err, code);
          break;
        }
        __builtin_amdgcn_s_sleep(1);
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ uint8_t* slot_ptr(uint8_t* seg, int64_t n, int world,
                                             int j, int64_t slot_bytes) {
  return seg + kHeader + ((n & 1) * world + j) * slot_bytes;
}

__global__ void k1_publish(const uint4* __restrict__ x, int64_t n16,
                           uint8_t* seg, int64_t slot_bytes, int rank,
                           int world, const int64_t* seq, int64_t budget,
                           int* err) {
  const int64_t n = seq[0] + 1;
  block_wait(reinterpret_cast<const int64_t*>(seg + kDoneOffset), world, n - 2,
             budget, err, 1);
  uint4* dst =
      reinterpret_cast<uint4*>(slot_ptr(seg, n, world, rank, slot_bytes));
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16;
       i += (int64_t)gridDim.x * blockDim.x) {
    const uint4 t = x[i];
    const u32x4 w = {t.x, t.y, t.z, t.w};
    __builtin_nontemporal_store(w, reinterpret_cast<u32x4*>(dst + i));
  }
  __threadfence_system();
}

__global__ void k2_ready(uint8_t* seg, int rank, int64_t* seq) {
  const int64_t n = seq[0] + 1;
  seq[0] = n;
  __threadfence_system();
  store_release(reinterpret_cast<int64_t*>(seg) + 8 * rank, n);
}

__device__ __forceinline__ float bf2f(uint32_t v) {
  return __uint_as_float(v << 16);
}
__device__ __forceinline__ uint32_t f2bf(float f) {  // RNE, quiet NaN
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ((u >> 16) | 0x40) & 0xffffu;
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}
__device__ __forceinline__ float h2f(uint32_t v) {
  return __half2float(__ushort_as_half((unsigned short)v));
}
__device__ __forceinline__ uint32_t f2h(float f) {
  return __half_as_ushort(__float2half_rn(f));
}

// 0 = fp32, 1 = bf16, 2 = fp16. 16-bit types: each add in fp32, then rounded
// to the value dtype, as torch's add_ does.
template <int DT>
__device__ __forceinline__ uint32_t add_word(const uint32_t* w, int world) {
  if constexpr (DT == 0) {
    float s = __uint_as_float(w[0]);
    for (int j = 1; j < world; ++j) s = __fadd_rn(s, __uint_as_float(w[j]));
    return __float_as_uint(s);
  } else {
    uint32_t lo = w[0] & 0xffffu, hi = w[0] >> 16;
    for (int j = 1; j < world; ++j) {
      if constexpr (DT == 1) {
        lo = f2bf(bf2f(lo) + bf2f(w[j] & 0xffffu));
        hi = f2bf(bf2f(hi) + bf2f(w[j] >> 16));
      } else {
        lo = f2h(h2f(lo) + h2f(w[j] & 0xffffu));
        hi = f2h(h2f(hi) + h2f(w[j] >> 16));
      }
    }
    return lo | (hi << 16);
  }
}

template <int DT>
__global__ void k3_sum(const uint4* __restrict__ x, uint4* __restrict__ out,
                       int64_t n16, const uint8_t* seg, int64_t slot_bytes,
                       int rank, int world, const int64_t* seq, int64_t budget,
                       int* err) {
  const int64_t n = seq[0];
  block_wait(reinterpret_cast<const int64_t*>(seg), world, n, budget, err, 2);
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16;
       i += (int64_t)gridDim.x * blockDim.x) {
    uint32_t w[4][kMaxWorld];
    for (int j = 0; j < world; ++j) {
      uint4 v;
      if (j == rank) {
        v = x[i];
      } else {
        const u32x4 t = __builtin_nontemporal_load(
            reinterpret_cast<const u32x4*>(
                slot_ptr(const_cast<uint8_t*>(seg), n, world, j, slot_bytes)) +
            i);
        v = make_uint4(t.x, t.y, t.z, t.w);
      }
      w[0][j] = v.x;
      w[1][j] = v.y;
      w[2][j] = v.z;
      w[3][j] = v.w;
    }
    out[i] = make_uint4(add_word<DT>(w[0], world), add_word<DT>(w[1], world),
                        add_word<DT>(w[2], world), add_word<DT>(w[3], world));
  }
}

__global__ void k4_done(uint8_t* seg, int rank, const int64_t* seq) {
  __threadfence_system();
  store_release(reinterpret_cast<int64_t*>(seg + kDoneOffset) + 8 * rank,
                seq[0]);
}
}  // namespace

// Register host memory [addr, addr + size) (already mmapped) as mapped pinned
// memory and return its device pointer.
int64_t rdna_host_ar_register(int64_t addr, int64_t size) {
  void* p = reinterpret_cast<void*>(addr);
  hipError_t rc = hipHostRegister(
      p, (size_t)size, hipHostRegisterMapped | hipHostRegisterPortable);
  TORCH_CHECK(rc == hipSuccess || rc == hipErrorHostMemoryAlreadyRegistered,
              "rdna_host_ar: hipHostRegister failed: ", hipGetErrorString(rc));
  void* dev = nullptr;
  rc = hipHostGetDevicePointer(&dev, p, 0);
  TORCH_CHECK(rc == hipSuccess,
              "rdna_host_ar: hipHostGetDevicePointer: ", hipGetErrorString(rc));
  return reinterpret_cast<int64_t>(dev);
}

void rdna_host_ar_unregister(int64_t addr) {
  (void)hipHostUnregister(reinterpret_cast<void*>(addr));
}

// value: contiguous fp32/bf16/fp16, numel * element_size a multiple of 16 and
// at most slot_bytes. seg_dev: this process's device pointer of the segment.
// seq: int64[1], err: int32[1], both on the value's device.
torch::Tensor rdna_host_ar_all_reduce(const torch::Tensor& value,
                                      int64_t seg_dev, int64_t slot_bytes,
                                      int64_t rank, int64_t world,
                                      torch::Tensor& seq, torch::Tensor& err,
                                      int64_t budget, int64_t blocks) {
  TORCH_CHECK(value.is_cuda() && value.is_contiguous(),
              "rdna_host_ar: contiguous GPU tensor");
  const auto dt = value.scalar_type();
  TORCH_CHECK(dt == at::kFloat || dt == at::kBFloat16 || dt == at::kHalf,
              "rdna_host_ar: fp32, bf16 or fp16");
  const int64_t nbytes = value.numel() * value.element_size();
  TORCH_CHECK(nbytes % 16 == 0 && nbytes <= slot_bytes,
              "rdna_host_ar: size must be a multiple of 16 bytes and fit the "
              "slot");
  TORCH_CHECK(world >= 2 && world <= kMaxWorld && rank >= 0 && rank < world,
              "rdna_host_ar: rank/world");
  TORCH_CHECK(seq.is_cuda() && seq.scalar_type() == at::kLong &&
                  err.is_cuda() && err.scalar_type() == at::kInt,
              "rdna_host_ar: seq int64 / err int32 on the GPU");
  const at::cuda::OptionalCUDAGuard guard(value.device());
  auto out = torch::empty_like(value);
  if (nbytes == 0) return out;
  const cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const int64_t n16 = nbytes / 16;
  auto* seg = reinterpret_cast<uint8_t*>(seg_dev);
  const int g = (int)std::max<int64_t>(
      1, std::min<int64_t>(blocks, (n16 + kThreads - 1) / kThreads));
  const auto* xs = reinterpret_cast<const uint4*>(value.const_data_ptr());
  auto* os = reinterpret_cast<uint4*>(out.mutable_data_ptr());
  auto* sq = seq.mutable_data_ptr<int64_t>();
  auto* er = err.mutable_data_ptr<int>();
  const int r = (int)rank, w = (int)world;
  k1_publish<<<g, kThreads, 0, s>>>(xs, n16, seg, slot_bytes, r, w, sq, budget,
                                    er);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  k2_ready<<<1, 1, 0, s>>>(seg, r, sq);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (dt == at::kBFloat16)
    k3_sum<1><<<g, kThreads, 0, s>>>(xs, os, n16, seg, slot_bytes, r, w, sq,
                                     budget, er);
  else if (dt == at::kHalf)
    k3_sum<2><<<g, kThreads, 0, s>>>(xs, os, n16, seg, slot_bytes, r, w, sq,
                                     budget, er);
  else
    k3_sum<0><<<g, kThreads, 0, s>>>(xs, os, n16, seg, slot_bytes, r, w, sq,
                                     budget, er);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  k4_done<<<1, 1, 0, s>>>(seg, r, sq);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
