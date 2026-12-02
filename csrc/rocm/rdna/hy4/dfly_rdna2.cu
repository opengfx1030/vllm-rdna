// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Zero-Triton Wave32 RDNA2 HIP kernels for DFly speculative decoding input
// preparation, query KV slot mapping, and target sparse top-k index reuse.

#include <torch/all.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__RDNA2__
#endif

namespace vllm {
namespace rdna {
namespace hy4 {

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

__device__ __forceinline__ int64_t read_int(const void* ptr, int64_t idx,
                                            bool is_i64) {
  return is_i64
             ? reinterpret_cast<const int64_t*>(ptr)[idx]
             : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ void write_int(void* ptr, int64_t idx, int64_t val,
                                          bool is_i64) {
  if (is_i64) {
    reinterpret_cast<int64_t*>(ptr)[idx] = val;
  } else {
    reinterpret_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(val);
  }
}

__global__ __launch_bounds__(256) void prepare_dfly_inputs_kernel(
    int32_t* __restrict__ input_ids, void* __restrict__ positions,
    bool positions_i64, bool* __restrict__ is_padding,
    int32_t* __restrict__ query_start_loc, int32_t* __restrict__ seq_lens,
    bool* __restrict__ active_out, void* __restrict__ source_rows,
    bool source_rows_i64, void* __restrict__ anchors, bool anchors_i64,
    uint8_t* __restrict__ hidden_out, int64_t hidden_out_stride,
    void* __restrict__ mrope_positions, bool mrope_positions_i64,
    int64_t mrope_stride, int mrope_dims, void* __restrict__ draft_idx_mapping,
    bool draft_idx_mapping_i64, float* __restrict__ out_temperature,
    void* __restrict__ out_seeds, bool out_seeds_i64,
    const int32_t* __restrict__ target_query_start_loc,
    const void* __restrict__ target_positions, bool target_positions_i64,
    const void* __restrict__ idx_mapping, bool idx_mapping_i64,
    const void* __restrict__ num_sampled_ptr, bool num_sampled_i64,
    const void* __restrict__ num_rejected_ptr, bool num_rejected_i64,
    const void* __restrict__ last_sampled, bool last_sampled_i64,
    int64_t last_sampled_stride, const uint8_t* __restrict__ hidden_in,
    int64_t hidden_in_stride, const void* __restrict__ mrope_delta,
    bool mrope_delta_i64, bool has_mrope_delta,
    const float* __restrict__ temperature, const void* __restrict__ seeds,
    bool seeds_i64, const void* __restrict__ max_model_len_ptr,
    bool max_model_len_i64, int32_t mask_token_id, int hidden_size,
    int hidden_elem_bytes, int num_reqs, int padded_batch, int query_width) {
  const int req_idx = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const bool is_real = req_idx < num_reqs;
  const int64_t max_model_len =
      read_int(max_model_len_ptr, 0, max_model_len_i64);

  const int64_t req_state_idx =
      is_real ? read_int(idx_mapping, req_idx, idx_mapping_i64) : -1;
  const int64_t query_end =
      is_real ? static_cast<int64_t>(target_query_start_loc[req_idx + 1]) : 0;
  const int64_t num_rejected =
      is_real ? read_int(num_rejected_ptr, req_idx, num_rejected_i64) : 0;
  const int64_t source_row = is_real ? (query_end - num_rejected - 1) : 0;
  const int64_t anchor =
      is_real
          ? (read_int(target_positions, source_row, target_positions_i64) + 1)
          : 0;
  const int64_t num_sampled =
      is_real ? read_int(num_sampled_ptr, req_idx, num_sampled_i64) : 0;
  const bool active =
      is_real && (num_sampled > 0) && (anchor + query_width <= max_model_len);
  const int32_t bonus =
      active ? static_cast<int32_t>(
                   read_int(last_sampled, req_state_idx * last_sampled_stride,
                            last_sampled_i64))
             : 0;

  if (tid == 0) {
    if (is_real && req_state_idx >= 0) {
      out_temperature[req_state_idx] = temperature[req_state_idx];
      write_int(out_seeds, req_state_idx,
                read_int(seeds, req_state_idx, seeds_i64), out_seeds_i64);
    }
    active_out[req_idx] = active;
    write_int(source_rows, req_idx, source_row, source_rows_i64);
    write_int(anchors, req_idx, anchor, anchors_i64);
    write_int(draft_idx_mapping, req_idx, active ? req_state_idx : -1,
              draft_idx_mapping_i64);
    seq_lens[req_idx] =
        static_cast<int32_t>((active ? anchor : 0) + query_width);
    query_start_loc[req_idx] = req_idx * query_width;
    if (req_idx == padded_batch - 1) {
      query_start_loc[padded_batch] = padded_batch * query_width;
    }
  }

  const int64_t delta =
      (mrope_dims > 0 && has_mrope_delta && is_real && req_state_idx >= 0)
          ? read_int(mrope_delta, req_state_idx, mrope_delta_i64)
          : 0;

  for (int offset = tid; offset < query_width; offset += blockDim.x) {
    const int64_t token_idx =
        static_cast<int64_t>(req_idx) * query_width + offset;
    const int64_t pos =
        active ? (anchor + offset) : static_cast<int64_t>(offset);
    input_ids[token_idx] = (offset == 0) ? bonus : mask_token_id;
    write_int(positions, token_idx, pos, positions_i64);
    is_padding[token_idx] = !active;
    if (mrope_positions != nullptr && mrope_dims > 0) {
      const int64_t rope_pos = active ? (pos + delta) : 0;
      for (int dim = 0; dim < mrope_dims; ++dim) {
        write_int(mrope_positions,
                  static_cast<int64_t>(dim) * mrope_stride + token_idx,
                  rope_pos, mrope_positions_i64);
      }
    }
  }

  const int64_t byte_stride_out = hidden_out_stride * hidden_elem_bytes;
  const int64_t byte_stride_in = hidden_in_stride * hidden_elem_bytes;
  uint8_t* dst = hidden_out + static_cast<int64_t>(req_idx) * byte_stride_out;
  const uint8_t* src = hidden_in + source_row * byte_stride_in;
  if (hidden_elem_bytes == 2) {
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst);
    const uint16_t* src16 = reinterpret_cast<const uint16_t*>(src);
    for (int i = tid; i < hidden_size; i += blockDim.x) {
      dst16[i] = is_real ? src16[i] : static_cast<uint16_t>(0);
    }
  } else {
    float* dst32 = reinterpret_cast<float*>(dst);
    const float* src32 = reinterpret_cast<const float*>(src);
    for (int i = tid; i < hidden_size; i += blockDim.x) {
      dst32[i] = is_real ? src32[i] : 0.0f;
    }
  }
}

__global__ __launch_bounds__(32) void dfly_query_slots_kernel(
    void* __restrict__ slot_mapping, bool slot_mapping_i64,
    const void* __restrict__ positions, bool positions_i64,
    const bool* __restrict__ active_in, const int32_t* __restrict__ block_table,
    int64_t block_table_stride, int num_blocks_per_req, int block_size,
    const void* __restrict__ max_model_len_ptr, bool max_model_len_i64,
    int query_width, int64_t pad_slot_id) {
  const int req_idx = static_cast<int>(blockIdx.x);
  const bool active = active_in[req_idx];
  const int64_t max_model_len =
      read_int(max_model_len_ptr, 0, max_model_len_i64);
  const int32_t* bt_row =
      block_table + static_cast<int64_t>(req_idx) * block_table_stride;

  for (int offset = static_cast<int>(threadIdx.x); offset < query_width;
       offset += blockDim.x) {
    const int64_t token_idx =
        static_cast<int64_t>(req_idx) * query_width + offset;
    const int64_t pos = read_int(positions, token_idx, positions_i64);
    const int64_t block_idx = pos / block_size;
    bool valid = active && (pos >= 0) && (pos < max_model_len) &&
                 (block_idx < num_blocks_per_req);
    const int64_t clamped_block =
        valid ? block_idx
              : ((block_idx < 0) ? 0
                                 : ((block_idx >= num_blocks_per_req)
                                        ? (num_blocks_per_req - 1)
                                        : block_idx));
    const int32_t block_id = valid ? bt_row[clamped_block] : 0;
    // Block 0 is the null block and is never a writable slot.
    valid = valid && (block_id != 0);
    const int64_t slot =
        valid
            ? (static_cast<int64_t>(block_id) * block_size + (pos % block_size))
            : pad_slot_id;
    write_int(slot_mapping, token_idx, slot, slot_mapping_i64);
  }
}

__global__ __launch_bounds__(256) void build_dfly_reuse_indices_kernel(
    int32_t* __restrict__ out, int64_t out_layer_stride, int64_t out_row_stride,
    const int32_t* __restrict__ snapshots, int64_t snapshot_slot_stride,
    int64_t snapshot_row_stride,
    const int32_t* __restrict__ layer_snapshot_slots,
    const bool* __restrict__ active_in, const void* __restrict__ source_rows,
    bool source_rows_i64, const void* __restrict__ anchors, bool anchors_i64,
    int target_topk, int local_window, int query_width, int out_width) {
  const int req_idx = static_cast<int>(blockIdx.x);
  const int query_offset = static_cast<int>(blockIdx.y);
  const int layer = static_cast<int>(blockIdx.z);

  const bool active = active_in[req_idx];
  const int64_t anchor = read_int(anchors, req_idx, anchors_i64);
  const int64_t source_row = read_int(source_rows, req_idx, source_rows_i64);
  const int64_t slot = static_cast<int64_t>(layer_snapshot_slots[layer]);
  const int32_t* history_ptr = snapshots + slot * snapshot_slot_stride +
                               source_row * snapshot_row_stride;
  int32_t* out_row =
      out + static_cast<int64_t>(layer) * out_layer_stride +
      (static_cast<int64_t>(req_idx) * query_width + query_offset) *
          out_row_stride;
  const int64_t window_start = anchor - local_window;

  for (int col = static_cast<int>(threadIdx.x); col < out_width;
       col += blockDim.x) {
    int32_t value = -1;
    if (active) {
      if (col < target_topk) {
        const int32_t h = history_ptr[col];
        value = (h >= 0 && static_cast<int64_t>(h) < window_start) ? h : -1;
      } else {
        const int window_col = col - target_topk;
        if (window_col < local_window) {
          const int64_t w = window_start + window_col;
          value = (w >= 0) ? static_cast<int32_t>(w) : -1;
        } else {
          const int block_col = window_col - local_window;
          value = (block_col <= query_offset)
                      ? static_cast<int32_t>(anchor + block_col)
                      : -1;
        }
      }
    }
    out_row[col] = value;
  }
}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

}  // namespace hy4
}  // namespace rdna
}  // namespace vllm

static bool check_int_scalar_type(const torch::Tensor& t, const char* name) {
  auto st = t.scalar_type();
  TORCH_CHECK(st == at::kInt || st == at::kLong, name,
              " must be int32 or int64");
  return st == at::kLong;
}

void dfly_prepare_inputs_rdna2(
    torch::Tensor input_ids, torch::Tensor positions, torch::Tensor is_padding,
    torch::Tensor query_start_loc, torch::Tensor seq_lens, torch::Tensor active,
    torch::Tensor source_rows, torch::Tensor anchors,
    torch::Tensor target_hidden_out,
    c10::optional<torch::Tensor> mrope_positions,
    torch::Tensor draft_idx_mapping, torch::Tensor out_temperature,
    torch::Tensor out_seeds, torch::Tensor target_query_start_loc,
    torch::Tensor target_positions, torch::Tensor idx_mapping,
    torch::Tensor num_sampled, torch::Tensor num_rejected,
    torch::Tensor last_sampled, torch::Tensor target_hidden,
    c10::optional<torch::Tensor> mrope_delta, torch::Tensor temperature,
    torch::Tensor seeds, torch::Tensor max_model_len, int64_t mask_token_id,
    int64_t query_width, int64_t num_reqs, int64_t padded_batch) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  if (padded_batch <= 0 || query_width <= 0) return;

  TORCH_CHECK(input_ids.scalar_type() == at::kInt && input_ids.is_contiguous());
  TORCH_CHECK(positions.is_contiguous());
  TORCH_CHECK(is_padding.scalar_type() == at::kBool &&
              is_padding.is_contiguous());
  TORCH_CHECK(query_start_loc.scalar_type() == at::kInt &&
              query_start_loc.is_contiguous());
  TORCH_CHECK(seq_lens.scalar_type() == at::kInt && seq_lens.is_contiguous());
  TORCH_CHECK(active.scalar_type() == at::kBool && active.is_contiguous());
  TORCH_CHECK(target_hidden_out.dim() == 2 && target_hidden.dim() == 2);
  TORCH_CHECK(target_hidden_out.stride(1) == 1 && target_hidden.stride(1) == 1);
  TORCH_CHECK(target_hidden_out.scalar_type() == target_hidden.scalar_type());
  TORCH_CHECK(target_hidden_out.size(1) == target_hidden.size(1));
  TORCH_CHECK(out_temperature.scalar_type() == at::kFloat &&
              temperature.scalar_type() == at::kFloat);
  TORCH_CHECK(target_query_start_loc.scalar_type() == at::kInt &&
              target_query_start_loc.is_contiguous());
  const int elem_bytes = static_cast<int>(target_hidden_out.element_size());
  TORCH_CHECK(elem_bytes == 2 || elem_bytes == 4,
              "dfly_prepare_inputs_rdna2: hidden must be fp16/bf16/fp32");

  const bool positions_i64 = check_int_scalar_type(positions, "positions");
  const bool source_rows_i64 =
      check_int_scalar_type(source_rows, "source_rows");
  const bool anchors_i64 = check_int_scalar_type(anchors, "anchors");
  const bool draft_idx_i64 =
      check_int_scalar_type(draft_idx_mapping, "draft_idx_mapping");
  const bool out_seeds_i64 = check_int_scalar_type(out_seeds, "out_seeds");
  const bool target_pos_i64 =
      check_int_scalar_type(target_positions, "target_positions");
  const bool idx_map_i64 = check_int_scalar_type(idx_mapping, "idx_mapping");
  const bool num_sampled_i64 =
      check_int_scalar_type(num_sampled, "num_sampled");
  const bool num_rejected_i64 =
      check_int_scalar_type(num_rejected, "num_rejected");
  const bool last_sampled_i64 =
      check_int_scalar_type(last_sampled, "last_sampled");
  const bool seeds_i64 = check_int_scalar_type(seeds, "seeds");
  const bool max_model_len_i64 =
      check_int_scalar_type(max_model_len, "max_model_len");

  void* mrope_ptr = nullptr;
  bool mrope_pos_i64 = true;
  int64_t mrope_stride = 0;
  int mrope_dims = 0;
  if (mrope_positions.has_value() && mrope_positions->defined()) {
    TORCH_CHECK(mrope_positions->dim() == 2 && mrope_positions->stride(1) == 1);
    mrope_pos_i64 = check_int_scalar_type(*mrope_positions, "mrope_positions");
    mrope_ptr = mrope_positions->data_ptr();
    mrope_stride = mrope_positions->stride(0);
    mrope_dims = static_cast<int>(mrope_positions->size(0));
  }

  const void* delta_ptr = nullptr;
  bool delta_i64 = true;
  bool has_delta = false;
  if (mrope_delta.has_value() && mrope_delta->defined()) {
    delta_i64 = check_int_scalar_type(*mrope_delta, "mrope_delta");
    delta_ptr = mrope_delta->data_ptr();
    has_delta = true;
  }

  const at::cuda::CUDAGuard device_guard(input_ids.device());
  auto stream = at::cuda::getCurrentCUDAStream();

  vllm::rdna::hy4::prepare_dfly_inputs_kernel<<<
      static_cast<unsigned>(padded_batch), 256, 0, stream>>>(
      input_ids.data_ptr<int32_t>(), positions.data_ptr(), positions_i64,
      is_padding.data_ptr<bool>(), query_start_loc.data_ptr<int32_t>(),
      seq_lens.data_ptr<int32_t>(), active.data_ptr<bool>(),
      source_rows.data_ptr(), source_rows_i64, anchors.data_ptr(), anchors_i64,
      reinterpret_cast<uint8_t*>(target_hidden_out.data_ptr()),
      target_hidden_out.stride(0), mrope_ptr, mrope_pos_i64, mrope_stride,
      mrope_dims, draft_idx_mapping.data_ptr(), draft_idx_i64,
      out_temperature.data_ptr<float>(), out_seeds.data_ptr(), out_seeds_i64,
      target_query_start_loc.data_ptr<int32_t>(), target_positions.data_ptr(),
      target_pos_i64, idx_mapping.data_ptr(), idx_map_i64,
      num_sampled.data_ptr(), num_sampled_i64, num_rejected.data_ptr(),
      num_rejected_i64, last_sampled.data_ptr(), last_sampled_i64,
      last_sampled.dim() > 1 ? last_sampled.stride(0) : 1,
      reinterpret_cast<const uint8_t*>(target_hidden.data_ptr()),
      target_hidden.stride(0), delta_ptr, delta_i64, has_delta,
      temperature.data_ptr<float>(), seeds.data_ptr(), seeds_i64,
      max_model_len.data_ptr(), max_model_len_i64,
      static_cast<int32_t>(mask_token_id),
      static_cast<int>(target_hidden_out.size(1)), elem_bytes,
      static_cast<int>(num_reqs), static_cast<int>(padded_batch),
      static_cast<int>(query_width));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "dfly_prepare_inputs_rdna2 requires gfx1030");
#endif
}

void dfly_write_query_slots_rdna2(torch::Tensor slot_mapping,
                                  torch::Tensor positions, torch::Tensor active,
                                  torch::Tensor block_table, int64_t block_size,
                                  torch::Tensor max_model_len,
                                  int64_t query_width, int64_t padded_batch,
                                  int64_t pad_slot_id) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  if (padded_batch <= 0 || query_width <= 0) return;

  TORCH_CHECK(active.scalar_type() == at::kBool && active.is_contiguous());
  TORCH_CHECK(block_table.scalar_type() == at::kInt && block_table.dim() == 2 &&
              block_table.stride(1) == 1);
  TORCH_CHECK(block_size > 0);
  const bool slot_i64 = check_int_scalar_type(slot_mapping, "slot_mapping");
  const bool pos_i64 = check_int_scalar_type(positions, "positions");
  const bool max_len_i64 =
      check_int_scalar_type(max_model_len, "max_model_len");

  const at::cuda::CUDAGuard device_guard(slot_mapping.device());
  auto stream = at::cuda::getCurrentCUDAStream();

  vllm::rdna::hy4::dfly_query_slots_kernel<<<
      static_cast<unsigned>(padded_batch), 32, 0, stream>>>(
      slot_mapping.data_ptr(), slot_i64, positions.data_ptr(), pos_i64,
      active.data_ptr<bool>(), block_table.data_ptr<int32_t>(),
      block_table.stride(0), static_cast<int>(block_table.size(1)),
      static_cast<int>(block_size), max_model_len.data_ptr(), max_len_i64,
      static_cast<int>(query_width), pad_slot_id);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "dfly_write_query_slots_rdna2 requires gfx1030");
#endif
}

void dfly_build_reuse_indices_rdna2(torch::Tensor out, torch::Tensor snapshots,
                                    torch::Tensor layer_snapshot_slots,
                                    torch::Tensor active,
                                    torch::Tensor source_rows,
                                    torch::Tensor anchors, int64_t target_topk,
                                    int64_t local_window, int64_t query_width,
                                    int64_t padded_batch) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  TORCH_CHECK(out.dim() == 3 && out.scalar_type() == at::kInt &&
              out.stride(-1) == 1);
  TORCH_CHECK(snapshots.dim() == 3 && snapshots.scalar_type() == at::kInt &&
              snapshots.stride(-1) == 1);
  TORCH_CHECK(layer_snapshot_slots.scalar_type() == at::kInt &&
              layer_snapshot_slots.is_contiguous());
  TORCH_CHECK(active.scalar_type() == at::kBool && active.is_contiguous());
  const bool src_i64 = check_int_scalar_type(source_rows, "source_rows");
  const bool anchor_i64 = check_int_scalar_type(anchors, "anchors");

  const int num_layers = static_cast<int>(out.size(0));
  const int out_width = static_cast<int>(out.size(2));
  if (padded_batch <= 0 || query_width <= 0 || num_layers <= 0) return;

  const at::cuda::CUDAGuard device_guard(out.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(padded_batch),
            static_cast<unsigned>(query_width),
            static_cast<unsigned>(num_layers));

  vllm::rdna::hy4::build_dfly_reuse_indices_kernel<<<grid, 256, 0, stream>>>(
      out.data_ptr<int32_t>(), out.stride(0), out.stride(1),
      snapshots.data_ptr<int32_t>(), snapshots.stride(0), snapshots.stride(1),
      layer_snapshot_slots.data_ptr<int32_t>(), active.data_ptr<bool>(),
      source_rows.data_ptr(), src_i64, anchors.data_ptr(), anchor_i64,
      static_cast<int>(target_topk), static_cast<int>(local_window),
      static_cast<int>(query_width), out_width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "dfly_build_reuse_indices_rdna2 requires gfx1030");
#endif
}
