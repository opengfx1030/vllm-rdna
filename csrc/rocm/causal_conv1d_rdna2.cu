// SPDX-License-Identifier: Apache-2.0
// causal_conv1d_update kernel for AMD RDNA2 (gfx1030).
//
// Single-token decode path: per-batch depthwise FIR filter with state
// (conv_state) update. One program per (batch, dim_block).
//
// Layout:
//   x:            [batch, dim, seqlen=1] fp16 (channel-last)
//   conv_state:   [num_cache_lines, dim, state_len] fp16, any strides
//                 (vLLM passes a transpose(-1, -2) view of the paged
//                 [num_cache_lines, state_len, dim] cache, so time is
//                 usually NOT the contiguous dimension)
//   weight:       [dim, width] fp16 (channel-last)
//   bias:         [dim] fp16 or None
//   out:          [batch, dim, seqlen=1] fp16
//
// Per-program work:
//   1. Load state_len prior tokens from conv_state[slot, :, :]
//   2. Shift-left and append x[b, :, 0] to form the new state
//   3. Store the updated state back to conv_state[slot, :, :]
//   4. Compute out[b, :, 0] = sum_j weight[:, j] * state_at_offset_j + bias
//   5. Apply SiLU activation if requested
//
// fp16 in/out, fp32 accumulation. One warp (32 threads) per dim_block of
// 32 channels. dim must be a multiple of 32; state_len is small (width-1,
// typically 3 or 4 for GDN).
//
// This kernel is cudagraph-safe: all scratch is in registers, no global
// memory allocation, no Triton JIT scratch pointers.

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace {

constexpr int CONV1D_WARP_SIZE = 32;
// Upper bound for the register-cached history (GDN uses state_len 3).
constexpr int CONV1D_UPDATE_MAX_STATE_LEN = 8;

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

// One program per (batch_idx, dim_block_idx).
// BLOCK_DIM channels per program, one warp.
__global__ void causal_conv1d_update_kernel(
    const __half* __restrict__ x,       // [batch, dim, 1]
    __half* __restrict__ conv_state,    // [num_cache_lines, dim, state_len]
    const __half* __restrict__ weight,  // [dim, width]
    const __half* __restrict__ bias,    // [dim] or nullptr
    __half* __restrict__ out,           // [batch, dim, 1]
    const int32_t* __restrict__ conv_state_indices,  // [batch]
    const int batch, const int dim, const int state_len, const int width,
    const int num_cache_lines, const int64_t stride_x_batch,
    const int64_t stride_x_dim, const int64_t stride_o_batch,
    const int64_t stride_o_dim, const int64_t stride_w_dim,
    const int64_t stride_w_width, const int64_t stride_state_seq,
    const int64_t stride_state_dim, const int64_t stride_state_token,
    const int null_block_id, const bool has_bias, const bool silu_activation) {
  const int batch_idx = blockIdx.x;
  if (batch_idx >= batch) return;

  const int dim_block_idx = blockIdx.y;
  const int tid = threadIdx.x;  // 0..31
  const int c = dim_block_idx * CONV1D_WARP_SIZE + tid;

  // Load conv_state slot for this batch
  const int32_t slot = conv_state_indices[batch_idx];
  if (c >= dim) return;

  // x/out are [batch, dim, 1]. The host wrapper passes their strides so a
  // non-unit dim stride cannot silently read the wrong channel.
  const __half* x_ptr = x + batch_idx * stride_x_batch + c * stride_x_dim;
  __half* out_ptr = out + batch_idx * stride_o_batch + c * stride_o_dim;
  // Null block (padding): no state access and a zero output row, as in the
  // Triton kernel. Without it the paged cache's null block is updated.
  if (slot == null_block_id) {
    out_ptr[0] = __float2half(0.0f);
    return;
  }
  if (slot < 0 || slot >= num_cache_lines) return;

  // conv_state is indexed through its real strides. With the default SD
  // layout the GDN layer passes kv_cache[0].transpose(-1, -2): storage is
  // [num_cache_lines, state_len, dim], so time is strided by dim and a
  // packed slot*dim*state_len + c*state_len + k index reads another
  // channel (and past the slot), which turns the next token into NaN.
  __half* state_ptr =
      conv_state + slot * stride_state_seq + c * stride_state_dim;
  const __half* w_ptr = weight + c * stride_w_dim;

  // Match causal_conv1d_fwd_kernel: FIR on the pre-shift state, then shift.
  // state[k] = x[t-state_len+k] (oldest at k=0), x[t] is the new token.
  // out = sum_{k=0}^{state_len-1} w[k]*state[k] + w[state_len]*x[t]
  // The history is cached in registers before the shift so the update never
  // reads a slot it has already overwritten, whatever the strides are.
  // Triton computes `acc += matrix_x * matrix_w` with two fp16 operands, so
  // every product is rounded to fp16 before the fp32 accumulate. Multiplying
  // in fp32 here is off by up to 1 fp16 ulp against the Triton path.
  const __half new_x = x_ptr[0];
  __half hist[CONV1D_UPDATE_MAX_STATE_LEN];
  float acc = has_bias ? __half2float(bias[c]) : 0.0f;
#pragma unroll
  for (int k = 0; k < CONV1D_UPDATE_MAX_STATE_LEN; ++k) {
    if (k < state_len) {
      hist[k] = state_ptr[k * stride_state_token];
      acc += __half2float(__hmul(w_ptr[k * stride_w_width], hist[k]));
    }
  }
  acc += __half2float(__hmul(w_ptr[state_len * stride_w_width], new_x));
  if (silu_activation) {
    acc = silu_f32(acc);
  }
  out_ptr[0] = __float2half(acc);

#pragma unroll
  for (int t = 0; t < CONV1D_UPDATE_MAX_STATE_LEN - 1; ++t) {
    if (t < state_len - 1) {
      state_ptr[t * stride_state_token] = hist[t + 1];
    }
  }
  state_ptr[(state_len - 1) * stride_state_token] = new_x;
}

}  // namespace

void causal_conv1d_update_rdna2(
    torch::Tensor x,                   // [batch, dim, 1] fp16
    torch::Tensor conv_state,          // [num_cache_lines, dim, state_len] fp16
    torch::Tensor weight,              // [dim, width] fp16
    torch::Tensor bias,                // [dim] fp16 or None
    torch::Tensor out,                 // [batch, dim, 1] fp16
    torch::Tensor conv_state_indices,  // [batch] int32
    bool silu_activation, int64_t null_block_id) {
  TORCH_CHECK(x.is_cuda(), "x must be CUDA");
  TORCH_CHECK(conv_state.is_cuda(), "conv_state must be CUDA");
  TORCH_CHECK(weight.is_cuda(), "weight must be CUDA");
  TORCH_CHECK(out.is_cuda(), "out must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf, "x must be fp16");
  TORCH_CHECK(conv_state.scalar_type() == at::kHalf, "conv_state must be fp16");
  TORCH_CHECK(weight.scalar_type() == at::kHalf, "weight must be fp16");
  TORCH_CHECK(out.scalar_type() == at::kHalf, "out must be fp16");

  const int batch = x.size(0);
  const int dim = x.size(1);
  const int width = weight.size(1);
  // MTP sizes the conv state as width - 1 + num_spec; the convolution only ever
  // consumes the first width - 1 columns, exactly like the Triton kernel's
  // effective state_len, so the extra capacity is ignored here too.
  const int state_len = width - 1;
  const int num_cache_lines = conv_state.size(0);
  // Python may pass torch.empty(0, dtype=...) for None bias. Such tensors
  // have defined()==true but numel()==0; data_ptr() returns a pointer to
  // a 0-byte allocation that any read overflows. Gate the kernel pointer
  // on numel() > 0 to avoid OOB reads.
  const bool has_bias = bias.defined() && bias.numel() > 0;

  TORCH_CHECK(dim % CONV1D_WARP_SIZE == 0,
              "causal_conv1d_update_rdna2 requires dim % 32 == 0, got ", dim);
  TORCH_CHECK(conv_state.size(2) >= width - 1,
              "causal_conv1d_update_rdna2 requires conv_state.size(2) >= width "
              "- 1, got "
              "capacity=",
              conv_state.size(2), " width=", width);
  TORCH_CHECK(state_len > 0 && state_len <= CONV1D_UPDATE_MAX_STATE_LEN,
              "causal_conv1d_update_rdna2 supports state_len 1..",
              CONV1D_UPDATE_MAX_STATE_LEN, ", got ", state_len);
  TORCH_CHECK(x.dim() == 3 && out.dim() == 3 && conv_state.dim() == 3 &&
                  weight.dim() == 2,
              "causal_conv1d_update_rdna2 expects x/out [batch, dim, 1], "
              "conv_state [lines, dim, state_len], weight [dim, width]");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();

  dim3 grid(batch, dim / CONV1D_WARP_SIZE);
  dim3 block(CONV1D_WARP_SIZE);

  causal_conv1d_update_kernel<<<grid, block, 0, stream.stream()>>>(
      reinterpret_cast<const __half*>(x.data_ptr()),
      reinterpret_cast<__half*>(conv_state.data_ptr()),
      reinterpret_cast<const __half*>(weight.data_ptr()),
      has_bias ? reinterpret_cast<const __half*>(bias.data_ptr()) : nullptr,
      reinterpret_cast<__half*>(out.data_ptr()),
      conv_state_indices.data_ptr<int32_t>(), batch, dim, state_len, width,
      num_cache_lines, x.stride(0), x.stride(1), out.stride(0), out.stride(1),
      weight.stride(0), weight.stride(1), conv_state.stride(0),
      conv_state.stride(1), conv_state.stride(2), (int)null_block_id, has_bias,
      silu_activation);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =============================================================================
// causal_conv1d_fwd kernel for AMD RDNA2 (gfx1030).
//
// Varlen prefill path. One program per (sequence, dim_block).
//   x:           [dim, cu_seqlen] fp16 (channel-last: stride_dim=1)
//   weight:      [dim, width] fp16 (channel-last: stride_dim=width)
//   bias:        [dim] fp16 or None
//   conv_state:  [num_cache_lines, dim, state_len] fp16
//   query_start_loc: [batch+1] int32
//   cache_indices:   [batch] int32
//   has_initial_state: [batch] bool or None
//   out:         [dim, cu_seqlen] fp16 (in-place)
//   silu_activation: bool
//
// Per-sequence work:
//   1. Load state_len prior tokens from conv_state[slot, :, :] if
//   has_initial_state
//   2. For each token: shift state left, append x, compute out (FIR + bias +
//   SiLU)
//   3. (Optional) write back the last state_len tokens to conv_state[slot, :,
//   :]
//      Skipped when cache_indices == -1 (writeback disabled) — caller is
//      responsible for managing conv_state in that case (matches eager
//      semantics when conv_state is None). We always copy back when
//      cache_indices is valid.
//
// fp16 in/out, fp32 accumulation. One warp (32 threads) per dim_block of
// 32 channels. dim must be a multiple of 32; width in [2..5] (GDN widths).
//
// Cudagraph-safe: scratch state lives in shared memory, no global allocations,
// no Triton JIT scratch pointers.

namespace {

constexpr int CONV1D_FWD_MAX_WIDTH = 5;

__global__ void causal_conv1d_fwd_kernel(
    const __half* __restrict__ x,       // [dim, cu_seqlen]
    const __half* __restrict__ weight,  // [dim, width]
    const __half* __restrict__ bias,    // [dim] or nullptr
    __half* __restrict__ conv_state,    // [num_cache_lines, dim, state_len]
                                        // (transposed view)
    __half* __restrict__ out,           // [dim, cu_seqlen]
    const int32_t* __restrict__ query_start_loc,  // [batch+1]
    const int32_t* __restrict__ cache_indices,    // [batch]
    const bool* __restrict__ has_initial_state,   // [batch] or nullptr
    const int batch, const int dim, const int width, const int state_len,
    const int num_cache_lines, const int64_t stride_istate_seq,
    const int64_t stride_istate_dim, const int64_t stride_istate_token,
    const int64_t stride_x_token, const int64_t stride_o_token,
    const int null_block_id, const bool has_bias, const bool silu_activation) {
  const int seq_idx = blockIdx.x;
  if (seq_idx >= batch) return;

  const int dim_block_idx = blockIdx.y;
  const int tid = threadIdx.x;  // 0..31
  const int c = dim_block_idx * CONV1D_WARP_SIZE + tid;
  if (c >= dim) return;

  extern __shared__ __half smem[];
  __half* state = smem + tid * state_len;  // [warp_size, state_len]

  // Sequence bounds in cu_seqlen
  const int32_t seq_start = query_start_loc[seq_idx];
  const int32_t seq_end = query_start_loc[seq_idx + 1];
  const int seqlen = seq_end - seq_start;
  if (seqlen <= 0) return;

  // Load conv_state slot. The conv_state layout is [num_cache_lines, dim,
  // state_len] but vLLM stores it as [num_cache_lines, state_len, dim]
  // (state_len is the middle axis) and transposes(-1, -2) before passing to the
  // kernel. So the actual memory layout has:
  //   stride_istate_seq = stride(0)   (e.g. 802816 for dim=5120, state_len=3)
  //   stride_istate_dim = stride(1)   (e.g. 1 — dim is contiguous)
  //   stride_istate_token = stride(2) (e.g. 5120 — state_len has stride dim)
  // Strides are passed at runtime because the layout is non-contiguous.
  const int32_t slot = cache_indices[seq_idx];
  // Null block (padding): no conv state is read or written. The caller's
  // `out` is torch.empty_like(x), so store zeros for this sequence rather
  // than leave the allocator's bytes in its rows (the Triton kernel does the
  // same).
  if (slot == null_block_id) {
    __half* out_ptr = out + c + seq_start * stride_o_token;
    for (int t = 0; t < seqlen; ++t) {
      out_ptr[t * stride_o_token] = __float2half(0.0f);
    }
    return;
  }
  __half* slot_base = nullptr;
  bool load_initial = false;
  if (slot >= 0 && slot < num_cache_lines) {
    slot_base = conv_state + slot * stride_istate_seq + c * stride_istate_dim;
    load_initial = (has_initial_state != nullptr) && has_initial_state[seq_idx];
  }

  // Load initial state (state_len prior tokens) or zero it.
  // The conv_state is stored as (num_cache_lines, state_len, dim) in memory
  // and passed to us as (num_cache_lines, dim, state_len) via transpose(-1,-2).
  // So slot_base[t * stride_istate_token] reads conv_state[slot, c, t] in the
  // transposed view (where c is already baked into slot_base's offset).
  if (load_initial) {
    for (int t = 0; t < state_len; ++t) {
      state[t] = slot_base[t * stride_istate_token];
    }
  } else {
    for (int t = 0; t < state_len; ++t) {
      state[t] = __float2half(0.0f);
    }
  }

  // Load bias (broadcast across threads — each thread handles one channel)
  const float bias_val = has_bias ? __half2float(bias[c]) : 0.0f;

  // Load weights into registers
  float w[CONV1D_FWD_MAX_WIDTH];
  for (int j = 0; j < width; ++j) {
    w[j] = __half2float(weight[c * width + j]);
  }

  // Process each token in the sequence
  // Channel-last: x[d, t] = x_ptr[d * 1 + t * stride_x_token]. The stride
  // is passed at runtime — it's typically the next power of 2 >= dim to
  // satisfy torch's alignment requirements (e.g. dim=5120 → stride=8192).
  // Note: x_ptr must also skip past the tokens of preceding sequences in
  // the cu_seqlen-flattened token buffer. seq_idx=0 reads from x[d, 0];
  // seq_idx=k reads from x[d, cu_seqlen[k]] = x[d, seq_start].
  const __half* x_ptr = x + c + seq_start * stride_x_token;
  __half* out_ptr = out + c + seq_start * stride_o_token;

  // State layout BEFORE the FIR: state[k] = init[k] for k in [0..state_len-1]
  // (newest at high index, NO shift yet). The canonical causal-conv1d formula
  // pairs w[j] with x[t-j] for j in [0..width-1]. With width=state_len+1:
  //   j=0:               w[0] * init[0]            (x[t-3])
  //   j=1:               w[1] * init[1]            (x[t-2])
  //   ...
  //   j=state_len-1:     w[state_len-1] * init[state_len-1]   (x[t-1])
  //   j=state_len:       w[state_len] * x[t]       (the fresh token, not in
  //   state)
  // So state[k] pairs with w[k] (NOT w[k+1]!), and w[state_len] reads x[t].
  // Then for the next iteration, shift state left by 1 and append x[t] at
  // state[state_len-1] so the layout is preserved.
  for (int t = 0; t < seqlen; ++t) {
    // Compute out[d, t] = w[0..state_len-1] * state[0..state_len-1] +
    // w[state_len] * x[t]
    float acc = bias_val;
    for (int k = 0; k < state_len; ++k) {
      acc += w[k] * __half2float(state[k]);
    }
    acc += w[state_len] * __half2float(x_ptr[t * stride_x_token]);
    if (silu_activation) {
      acc = silu_f32(acc);
    }
    out_ptr[t * stride_o_token] = __float2half(acc);

    // Shift state left and append x[d, t] for the next iteration.
    // (For the last token, this produces the post-convolution conv_state.)
    for (int s = 0; s < state_len - 1; ++s) {
      state[s] = state[s + 1];
    }
    state[state_len - 1] = x_ptr[t * stride_x_token];
  }

  // Write back the last state_len tokens to conv_state[slot, :, :]
  // using the transposed-view stride_istate_token.
  if (slot_base != nullptr) {
    for (int t = 0; t < state_len; ++t) {
      slot_base[t * stride_istate_token] = state[t];
    }
  }
}

}  // namespace

void causal_conv1d_fwd_rdna2(
    torch::Tensor x,                  // [dim, cu_seqlen] fp16
    torch::Tensor weight,             // [dim, width] fp16
    torch::Tensor bias,               // [dim] fp16 or None
    torch::Tensor conv_state,         // [num_cache_lines, dim, state_len] fp16
    torch::Tensor query_start_loc,    // [batch+1] int32
    torch::Tensor cache_indices,      // [batch] int32
    torch::Tensor has_initial_state,  // [batch] bool or None
    torch::Tensor out,                // [dim, cu_seqlen] fp16
    bool silu_activation, int64_t null_block_id) {
  TORCH_CHECK(x.is_cuda(), "x must be CUDA");
  TORCH_CHECK(weight.is_cuda(), "weight must be CUDA");
  TORCH_CHECK(out.is_cuda(), "out must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf, "x must be fp16");
  TORCH_CHECK(weight.scalar_type() == at::kHalf, "weight must be fp16");
  TORCH_CHECK(out.scalar_type() == at::kHalf, "out must be fp16");
  TORCH_CHECK(conv_state.scalar_type() == at::kHalf, "conv_state must be fp16");

  TORCH_CHECK(
      x.dim() == 2,
      "causal_conv1d_fwd_rdna2: x must be [dim, cu_seqlen], got dim=", x.dim());
  TORCH_CHECK(x.stride(0) == 1,
              "causal_conv1d_fwd_rdna2: x must be channel-last (stride[0]==1), "
              "got stride[0]=",
              x.stride(0));
  TORCH_CHECK(
      weight.stride(1) == 1,
      "causal_conv1d_fwd_rdna2: weight must be channel-last (stride[1]==1)");

  const int dim = x.size(0);
  const int width = weight.size(1);
  // MTP sizes the conv state as width - 1 + num_spec; only the first width - 1
  // columns are read and written, matching the Triton kernel's state_len.
  const int state_len = width - 1;
  const int num_cache_lines = conv_state.size(0);
  const int batch = query_start_loc.size(0) - 1;
  // Python may pass torch.empty(0, dtype=...) for None bias/has_initial_state.
  // Such tensors have defined()==true but numel()==0; data_ptr() returns a
  // pointer to a 0-byte allocation that any read overflows. Gate the kernel
  // pointer on numel() > 0 to avoid OOB reads.
  const bool has_bias = bias.defined() && bias.numel() > 0;
  const bool has_init =
      has_initial_state.defined() && has_initial_state.numel() > 0;

  TORCH_CHECK(dim % CONV1D_WARP_SIZE == 0,
              "causal_conv1d_fwd_rdna2 requires dim % 32 == 0, got ", dim);
  TORCH_CHECK(width >= 2 && width <= CONV1D_FWD_MAX_WIDTH,
              "causal_conv1d_fwd_rdna2 requires 2 <= width <= ",
              CONV1D_FWD_MAX_WIDTH, ", got ", width);
  TORCH_CHECK(
      conv_state.size(2) >= width - 1,
      "causal_conv1d_fwd_rdna2 requires conv_state.size(2) >= width - 1, got "
      "capacity=",
      conv_state.size(2), " width=", width);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();

  dim3 grid(batch, dim / CONV1D_WARP_SIZE);
  dim3 block(CONV1D_WARP_SIZE);
  const size_t smem_bytes = CONV1D_WARP_SIZE * state_len * sizeof(__half);

  // stride_x_token: row stride of x (and out) along the token dim. The
  // vLLM weight loader allocates x with stride[1] = next_pow2(dim) for
  // alignment (e.g. dim=5120 → stride=8192). Hardcoding dim here would
  // index the wrong memory lane.
  const int64_t stride_x_token = (int64_t)x.stride(1);
  // The `out` buffer (torch.empty_like(x) in the caller) can have a
  // different token stride than `x` (x is often allocated with an
  // alignment-padded row). The Triton reference takes a separate
  // stride_o_token; use it for the output write.
  const int64_t stride_o_token = (int64_t)out.stride(1);

  if (std::getenv("VLLM_CONV1D_DEBUG")) {
    printf(
        "[CONV1D-CPP] x.ptr=%p weight.ptr=%p bias.ptr=%p conv_state.ptr=%p "
        "out.ptr=%p\n",
        x.data_ptr(), weight.data_ptr(), has_bias ? bias.data_ptr() : nullptr,
        conv_state.data_ptr(), out.data_ptr());
    printf(
        "[CONV1D-CPP] x.stride=(%ld,%ld) weight.stride=(%ld,%ld) "
        "conv_state.stride=(%ld,%ld,%ld) out.stride=(%ld,%ld)\n",
        x.stride(0), x.stride(1), weight.stride(0), weight.stride(1),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        out.stride(0), out.stride(1));
    printf(
        "[CONV1D-CPP] dim=%d width=%d state_len=%d batch=%d num_cache_lines=%d "
        "stride_x_token=%ld\n",
        dim, width, state_len, batch, num_cache_lines, stride_x_token);
    printf(
        "[CONV1D-CPP] query_start_loc.ptr=%p cache_indices.ptr=%p "
        "has_init_state.ptr=%p has_bias=%d\n",
        query_start_loc.data_ptr<int32_t>(), cache_indices.data_ptr<int32_t>(),
        has_init ? has_initial_state.data_ptr<bool>() : nullptr, has_bias);
  }

  causal_conv1d_fwd_kernel<<<grid, block, smem_bytes, stream.stream()>>>(
      reinterpret_cast<const __half*>(x.data_ptr()),
      reinterpret_cast<const __half*>(weight.data_ptr()),
      has_bias ? reinterpret_cast<const __half*>(bias.data_ptr()) : nullptr,
      reinterpret_cast<__half*>(conv_state.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      query_start_loc.data_ptr<int32_t>(), cache_indices.data_ptr<int32_t>(),
      has_init ? has_initial_state.data_ptr<bool>() : nullptr, batch, dim,
      width, state_len, num_cache_lines, (int64_t)conv_state.stride(0),
      (int64_t)conv_state.stride(1), (int64_t)conv_state.stride(2),
      stride_x_token, stride_o_token, (int)null_block_id, has_bias,
      silu_activation);
}

// =============================================================================
// causal_conv1d_update_spec for AMD RDNA2 (gfx1030).
//
// Varlen / speculative-decoding update path, the IS_VARLEN /
// IS_SPEC_DECODING cases of _causal_conv1d_update_kernel
// (vllm/model_executor/layers/mamba/ops/causal_conv1d.py). One warp per
// (sequence, 32-channel block); the FIR history window and the whole
// convolution stay in registers, only the revised conv_state is written back.
//
// Three behaviours of the Triton kernel matter here and are reproduced
// exactly:
//  1. fp16 products. `acc` is fp32, but `acc += matrix_x * matrix_w` multiplies
//     two fp16 loads, so every product is rounded to fp16 before the fp32
//     accumulate. Computing the products in fp32 (as the single-token
//     causal_conv1d_update_rdna2 kernel used to) is off by up to 1 fp16 ulp.
//  2. The rolling window. `conv_state_token_offset = num_accepted_tokens - 1`
//     selects the first history column and the same offset - 1 shift is used
//     when the new state is written, so the state is neither a plain shift nor
//     a plain append.
//  3. The varlen revision
//     `state_len -= seqlen - (query_end - query_start)`, which shortens both
//     the write-back and the `idx_tokens + seqlen < state_len` carry mask for
//     a request that carries fewer tokens than max_query_len.
//
// fp16 in/out, fp32 accumulation. dim % 32 == 0; 2 <= width <= 6; the history
// reads are unmasked by the Triton kernel, so the wrapper requires
// conv_state.size(2) >= state_len (the Python-side effective state length).
// Cudagraph-safe: all scratch is in registers, no global allocations.

namespace {

constexpr int CONV1D_SPEC_MAX_WIDTH = 6;

// One warp per (seq_idx, dim_block_idx), one channel per thread.
__global__ void causal_conv1d_update_spec_kernel(
    const __half* x,       // [batch, dim, seq] or [dim, cu_seqlen]
    __half* conv_state,    // [num_cache_lines, dim, capacity]
    const __half* weight,  // [dim, width]
    const __half* bias,    // [dim] or nullptr
    __half* out,
    const int32_t* __restrict__ conv_state_indices,   // [batch]
    const int32_t* __restrict__ num_accepted_tokens,  // [batch] or nullptr
    const int32_t* __restrict__ query_start_loc,      // [batch+1] or nullptr
    const int batch, const int dim, const int state_len, const int width,
    const int num_cache_lines, const int max_query_len, const int null_block_id,
    const int64_t stride_x_seq, const int64_t stride_x_dim,
    const int64_t stride_x_token, const int64_t stride_o_seq,
    const int64_t stride_o_dim, const int64_t stride_o_token,
    const int64_t stride_w_dim, const int64_t stride_w_width,
    const int64_t stride_state_seq, const int64_t stride_state_dim,
    const int64_t stride_state_token, const int64_t stride_indices,
    const bool has_bias, const bool silu_activation, const bool is_varlen) {
  const int seq_idx = blockIdx.x;
  if (seq_idx >= batch) return;
  const int c = blockIdx.y * CONV1D_WARP_SIZE + threadIdx.x;
  if (c >= dim) return;

  int query_start, query_end;
  if (is_varlen) {
    query_start = query_start_loc[seq_idx];
    query_end = query_start_loc[seq_idx + 1];
  } else {
    query_start = seq_idx * max_query_len;
    query_end = query_start + max_query_len;
  }
  const int seqlen = query_end - query_start;
  if (seqlen <= 0) return;
  // Only the varlen branch of the Triton kernel revises state_len.
  const int eff_state_len =
      is_varlen ? state_len - (max_query_len - seqlen) : state_len;

  const int32_t slot = conv_state_indices[seq_idx * stride_indices];
  __half* out_ptr = out + seq_idx * stride_o_seq +
                    (int64_t)query_start * stride_o_token + c * stride_o_dim;
  // HAS_NULL_BLOCK: padded rows neither read nor write the state. `out` need
  // not alias `x`, so store zeros (as the Triton kernel does) instead of
  // leaving the rows unwritten.
  if (slot == null_block_id || slot < 0 || slot >= num_cache_lines) {
    for (int t = 0; t < seqlen; ++t) {
      out_ptr[t * stride_o_token] = __float2half(0.0f);
    }
    return;
  }
  const int offset = num_accepted_tokens ? num_accepted_tokens[seq_idx] - 1 : 0;
  if (offset < 0) return;

  __half* state_ptr =
      conv_state + slot * stride_state_seq + c * stride_state_dim;
  const __half* x_ptr = x + seq_idx * stride_x_seq +
                        (int64_t)query_start * stride_x_token +
                        c * stride_x_dim;

  // STEP 1: the FIR history window, unmasked exactly like Triton.
  __half cols[CONV1D_SPEC_MAX_WIDTH - 1];
#pragma unroll
  for (int j = 0; j < CONV1D_SPEC_MAX_WIDTH - 1; ++j) {
    if (j < width - 1) cols[j] = state_ptr[(offset + j) * stride_state_token];
  }
  const float bias_val = has_bias ? __half2float(bias[c]) : 0.0f;
  __half w[CONV1D_SPEC_MAX_WIDTH];
#pragma unroll
  for (int j = 0; j < CONV1D_SPEC_MAX_WIDTH; ++j) {
    if (j < width) w[j] = weight[c * stride_w_dim + j * stride_w_width];
  }

  // STEP 2: write the revised state before any output is stored: `out` may
  // alias `x` (the caller writes in place), and Triton reads the tokens for
  // the new state before it overwrites them with `o`. The write of column k
  // reads column offset + k + 1 (> k), so the in-place update never clobbers
  // a source.
  for (int k = 0; k < eff_state_len; ++k) {
    __half v;
    if (k + seqlen < eff_state_len) {
      v = state_ptr[(offset + k + 1) * stride_state_token];
    } else {
      // k >= eff_state_len - seqlen, so this index is in [0, seqlen).
      v = x_ptr[(k - (eff_state_len - seqlen)) * stride_x_token];
    }
    state_ptr[k * stride_state_token] = v;
  }

  // STEP 5: one token at a time, sliding the window in registers.
  for (int t = 0; t < seqlen; ++t) {
    const __half xt = x_ptr[t * stride_x_token];
    float acc = bias_val;
#pragma unroll
    for (int j = 0; j < CONV1D_SPEC_MAX_WIDTH - 1; ++j) {
      if (j < width - 1) acc += __half2float(__hmul(w[j], cols[j]));
    }
    acc += __half2float(__hmul(w[width - 1], xt));
    if (silu_activation) acc = acc / (1.0f + __expf(-acc));
    out_ptr[t * stride_o_token] = __float2half(acc);
#pragma unroll
    for (int j = 0; j < CONV1D_SPEC_MAX_WIDTH - 2; ++j) {
      if (j < width - 2) cols[j] = cols[j + 1];
    }
    cols[width - 2] = xt;
  }
}

}  // namespace

void causal_conv1d_update_spec_rdna2(
    torch::Tensor x, torch::Tensor conv_state, torch::Tensor weight,
    torch::Tensor bias, torch::Tensor out, torch::Tensor conv_state_indices,
    torch::Tensor num_accepted_tokens, torch::Tensor query_start_loc,
    int64_t state_len, int64_t max_query_len, int64_t null_block_id,
    bool silu_activation) {
  TORCH_CHECK(
      x.is_cuda() && conv_state.is_cuda() && weight.is_cuda() && out.is_cuda(),
      "causal_conv1d_update_spec_rdna2: tensors must be CUDA");
  TORCH_CHECK(
      x.scalar_type() == at::kHalf && conv_state.scalar_type() == at::kHalf &&
          weight.scalar_type() == at::kHalf && out.scalar_type() == at::kHalf,
      "causal_conv1d_update_spec_rdna2 is fp16-only");

  const bool is_varlen =
      query_start_loc.defined() && query_start_loc.numel() > 0;
  TORCH_CHECK(conv_state_indices.defined() && conv_state_indices.dim() == 1,
              "causal_conv1d_update_spec_rdna2 requires 1-D indices");
  TORCH_CHECK(is_varlen ? (x.dim() == 2 && out.dim() == 2)
                        : (x.dim() == 3 && out.dim() == 3),
              "causal_conv1d_update_spec_rdna2: x/out must be [dim, cu_seqlen] "
              "when varlen, else [batch, dim, seqlen]");

  const int batch = conv_state_indices.size(0);
  const int dim = x.size(1);
  const int width = weight.size(1);
  const int capacity = conv_state.size(2);
  const int num_cache_lines = conv_state.size(0);
  const int maxq = (int)max_query_len;
  const bool has_bias = bias.defined() && bias.numel() > 0;

  TORCH_CHECK(dim % CONV1D_WARP_SIZE == 0,
              "causal_conv1d_update_spec_rdna2 requires dim % 32 == 0, got ",
              dim);
  TORCH_CHECK(width >= 2 && width <= CONV1D_SPEC_MAX_WIDTH,
              "causal_conv1d_update_spec_rdna2 requires 2 <= width <= ",
              CONV1D_SPEC_MAX_WIDTH, ", got ", width);
  TORCH_CHECK(
      !is_varlen || query_start_loc.stride(0) == 1,
      "causal_conv1d_update_spec_rdna2 requires a unit-stride query_start_loc");
  TORCH_CHECK(!num_accepted_tokens.defined() ||
                  num_accepted_tokens.numel() == 0 ||
                  num_accepted_tokens.stride(0) == 1,
              "causal_conv1d_update_spec_rdna2 requires a unit-stride "
              "num_accepted_tokens");
  TORCH_CHECK(state_len >= 1 && state_len <= capacity,
              "causal_conv1d_update_spec_rdna2 requires state_len <= "
              "conv_state.size(2) (unmasked history reads), got state_len=",
              state_len, " capacity=", capacity);
  TORCH_CHECK(maxq >= 1, "max_query_len must be >= 1");
  TORCH_CHECK(out.sizes() == x.sizes(),
              "causal_conv1d_update_spec_rdna2 writes `out` in place; shapes "
              "must match");

  if (batch == 0) return;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();

  int64_t stride_x_seq, stride_x_dim, stride_x_token;
  int64_t stride_o_seq, stride_o_dim, stride_o_token;
  if (is_varlen) {
    stride_x_token = x.stride(0);
    stride_x_dim = x.stride(1);
    stride_x_seq = 0;
    stride_o_token = out.stride(0);
    stride_o_dim = out.stride(1);
    stride_o_seq = 0;
  } else {
    stride_x_seq = x.stride(0);
    stride_x_dim = x.stride(1);
    stride_x_token = x.stride(2);
    stride_o_seq = out.stride(0);
    stride_o_dim = out.stride(1);
    stride_o_token = out.stride(2);
  }

  dim3 grid(batch, dim / CONV1D_WARP_SIZE);
  dim3 block(CONV1D_WARP_SIZE);
  causal_conv1d_update_spec_kernel<<<grid, block, 0, stream.stream()>>>(
      reinterpret_cast<const __half*>(x.data_ptr()),
      reinterpret_cast<__half*>(conv_state.data_ptr()),
      reinterpret_cast<const __half*>(weight.data_ptr()),
      has_bias ? reinterpret_cast<const __half*>(bias.data_ptr()) : nullptr,
      reinterpret_cast<__half*>(out.data_ptr()),
      conv_state_indices.data_ptr<int32_t>(),
      (num_accepted_tokens.defined() && num_accepted_tokens.numel() > 0)
          ? num_accepted_tokens.data_ptr<int32_t>()
          : nullptr,
      is_varlen ? query_start_loc.data_ptr<int32_t>() : nullptr, batch, dim,
      (int)state_len, width, num_cache_lines, maxq, (int)null_block_id,
      stride_x_seq, stride_x_dim, stride_x_token, stride_o_seq, stride_o_dim,
      stride_o_token, weight.stride(0), weight.stride(1), conv_state.stride(0),
      conv_state.stride(1), conv_state.stride(2), conv_state_indices.stride(0),
      has_bias, silu_activation, is_varlen);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
