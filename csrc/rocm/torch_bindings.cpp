#include "core/registration.h"
#include "rocm/ops.h"

bool rdna2_expert_cache_copy(const std::vector<torch::Tensor>&,
                             const std::vector<torch::Tensor>&,
                             const std::vector<int64_t>&,
                             const std::vector<int64_t>&);

void moe_fixedpoint_to_half_rdna2(const torch::Tensor&, torch::Tensor&);

void mono_k2_offload_rdna2(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&,
    torch::Tensor&, torch::Tensor&, torch::Tensor&, const torch::Tensor&,
    int64_t, int64_t, int64_t, int64_t, double, double);

// Note on op signatures:
// The X_meta signatures are for the meta functions corresponding to op X.
// They must be kept in sync with the signature for X. Generally, only
// functions that return Tensors require a meta function.
//
// See the following links for detailed docs on op registration and function
// schemas.
// https://docs.google.com/document/d/1_W62p8WJOQQUzPsJYa7s701JXt0qf2OfLub2sbkHOaU/edit#heading=h.ptttacy8y1u9
// https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#annotations

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, rocm_ops) {
  rocm_ops.def(
      "rdna2_expert_cache_copy(Tensor[] sources, Tensor(a!)[] destinations, "
      "int[] experts, int[] slots) -> bool");
  rocm_ops.impl("rdna2_expert_cache_copy", torch::kCUDA,
                &rdna2_expert_cache_copy);

  // vLLM custom ops for rocm

// The skinny GEMM sources (LLMM1/wvSplitK/wvSplitKrc/wvSplitKQ,
// csrc/rocm/skinny_gemms*.cu) are excluded on gfx1250 (gfx9/gfx11 ISA,
// unsupported there); skip these registrations to avoid undefined symbols. vLLM
// uses default/Triton GEMM for these ops on gfx1250.
#ifndef VLLM_SKIP_SKINNY_GEMMS
  // Custom gemm op for matrix-vector multiplication
  rocm_ops.def(
      "LLMM1(Tensor in_a, Tensor in_b, int rows_per_block) -> "
      "Tensor");
  rocm_ops.impl("LLMM1", torch::kCUDA, &LLMM1);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitK(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitK", torch::kCUDA, &wvSplitK);

  // W4A16 grouped skinny GEMM: packed int4 weights, per-group scales,
  // optional zero points [M/8, K/group_size] int32 for asymmetric
  // quantization
  rocm_ops.def(
      "wvSplitK_int4_g(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_zero_points, Tensor? in_bias, int CuCount, "
      "int group_size) -> Tensor");
  rocm_ops.impl("wvSplitK_int4_g", torch::kCUDA, &wvSplitK_int4_g);

  // Sequential-layout W4A16 MoE skinny GEMV (Triton moe_wna16 packing).
  rocm_ops.def(
      "moe_skinny_int4_decode(Tensor input, Tensor w13, Tensor w13_scale, "
      "Tensor w2, Tensor w2_scale, Tensor topk_weights, Tensor topk_ids, "
      "Tensor! act_buf, Tensor! output, int group_size, Tensor? expert_map) "
      "-> ()");
  rocm_ops.impl("moe_skinny_int4_decode", torch::kCUDA,
                &moe_skinny_int4_decode);

  // Native resident-layout W4A16 MoE skinny GEMV.
  rocm_ops.def(
      "moe_resident_int4_decode(Tensor input, Tensor w13, Tensor w13_scale, "
      "Tensor w2, Tensor w2_scale, Tensor topk_weights, Tensor topk_ids, "
      "Tensor! act_buf, Tensor! output, int group_size, Tensor? expert_map) "
      "-> ()");
  rocm_ops.impl("moe_resident_int4_decode", torch::kCUDA,
                &moe_resident_int4_decode);

  // gfx1030 fp16/int8 skinny GEMM for decode-sized M (T43/T45).
  rocm_ops.def("gemv_f16_rdna2(Tensor x, Tensor w, Tensor? bias) -> Tensor");
  rocm_ops.impl("gemv_f16_rdna2", torch::kCUDA, &gemv_f16_rdna2);
  // gfx10x bf16/fp16 skinny GEMM, fp32 FMA in a fixed order (deterministic,
  // M-invariant), output in the input dtype or fp32 (MoE router logits).
  rocm_ops.def(
      "gemv_f32acc_rdna2(Tensor x, Tensor w, Tensor? bias, bool out_fp32) -> "
      "Tensor");
  rocm_ops.impl("gemv_f32acc_rdna2", torch::kCUDA, &gemv_f32acc_rdna2);
  rocm_ops.def(
      "gemv_i8_rdna2(Tensor x, Tensor w, Tensor scale, Tensor? bias) -> "
      "Tensor");
  rocm_ops.impl("gemv_i8_rdna2", torch::kCUDA, &gemv_i8_rdna2);

  // T46 fused decode glue (hyper-connection mix, shared expert).
  rocm_ops.def(
      "rdna_gemv_act(Tensor x, Tensor w, Tensor? scale, int act_cols, "
      "float act_scale, int inj_cols) -> (Tensor, Tensor)");
  rocm_ops.impl("rdna_gemv_act", torch::kCUDA, &rdna_gemv_act);
  rocm_ops.def(
      "rdna_hc_up_gate_mix(Tensor lora, Tensor w, Tensor? scale, Tensor xn, "
      "int hc_count) -> Tensor");
  rocm_ops.impl("rdna_hc_up_gate_mix", torch::kCUDA, &rdna_hc_up_gate_mix);
  #ifdef VLLM_ROCM_GFX1030
  // Native W8A8 sdot4 dense prefill GEMM (M >= 64, per-channel int8 weights).
  rocm_ops.def(
      "gemm_w8a8_i8_rdna2(Tensor x, Tensor w_i8, Tensor w_scale, Tensor? bias, "
      "int design=-1, Tensor? w_colsum=None, bool asym=False, "
      "Tensor? shift=None) -> Tensor");
  rocm_ops.impl("gemm_w8a8_i8_rdna2", torch::kCUDA, &gemm_w8a8_i8_rdna2);
  rocm_ops.def(
      "gemm_w8a8_i8_prequant_rdna2(Tensor x_i8, Tensor x_sc, Tensor w_i8, "
      "Tensor w_scale_f32, Tensor! out, int out_col_off=0, int design=-1) "
      "-> ()");
  rocm_ops.impl("gemm_w8a8_i8_prequant_rdna2", torch::kCUDA,
                &gemm_w8a8_i8_prequant_rdna2);
  rocm_ops.def(
      "gemm_w8a8_i8_prequant_multiseg_rdna2(Tensor x_i8_all, Tensor x_sc_all, "
      "Tensor w_i8, Tensor w_scale_f32, Tensor! out, int end0, int end1) "
      "-> ()");
  rocm_ops.impl("gemm_w8a8_i8_prequant_multiseg_rdna2", torch::kCUDA,
                &gemm_w8a8_i8_prequant_multiseg_rdna2);
  // int8 shadow -> fp16 for the VLLM_RDNA_DENSE_INT8_ONLY prefill dequant.
  rocm_ops.def(
      "dequant_i8_f16_rdna2(Tensor weight_i8, Tensor scale, Tensor! out) "
      "-> ()");
  rocm_ops.impl("dequant_i8_f16_rdna2", torch::kCUDA, &dequant_i8_f16_rdna2);
  rocm_ops.def(
      "gemm_w8a8_i8_prequant_act_rdna2(Tensor a_i8, Tensor a_scale, Tensor "
      "a_base, "
      "Tensor w_i8, Tensor w_scale, Tensor? bias, int design=-1, "
      "Tensor? w_colsum=None, bool asym=False) -> Tensor");
  rocm_ops.impl("gemm_w8a8_i8_prequant_act_rdna2", torch::kCUDA,
                &gemm_w8a8_i8_prequant_act_rdna2);
  rocm_ops.def(
      "w8a8_quant_act_rdna2(Tensor x, bool asym=False, "
      "Tensor? shift=None) -> (Tensor, Tensor, Tensor)");
  rocm_ops.impl("w8a8_quant_act_rdna2", torch::kCUDA, &w8a8_quant_act_rdna2);
  rocm_ops.def(
      "gdn_gated_rms_norm_quant_rdna2(Tensor x, Tensor z, Tensor weight, "
      "float eps, int act_is_sigmoid=0, bool asym=False, "
      "Tensor? shift=None) -> (Tensor, Tensor, Tensor)");
  rocm_ops.impl("gdn_gated_rms_norm_quant_rdna2", torch::kCUDA,
                &gdn_gated_rms_norm_quant_rdna2);
  rocm_ops.def(
      "qsa_gate_mul_quant_rdna2(Tensor x, Tensor gate, bool asym=False, "
      "Tensor? shift=None) -> (Tensor, Tensor, Tensor)");
  rocm_ops.impl("qsa_gate_mul_quant_rdna2", torch::kCUDA,
                &qsa_gate_mul_quant_rdna2);
  rocm_ops.def("qsa_gate_mul_f16_rdna2(Tensor x, Tensor gate) -> Tensor");
  rocm_ops.impl("qsa_gate_mul_f16_rdna2", torch::kCUDA,
                &qsa_gate_mul_f16_rdna2);
  rocm_ops.def(
      "rdna_hc_up_gate_mix_prefill_i8(Tensor dai, Tensor w_up_i8, "
      "Tensor w_up_scale, Tensor xn, int lora_rank, int hc_count, "
      "Tensor? w_colsum=None, bool asym=False, Tensor? shift=None, "
      "Tensor? bias=None, int rot=0, Tensor(a!)? inj_out=None) -> Tensor");
  rocm_ops.impl("rdna_hc_up_gate_mix_prefill_i8", torch::kCUDA,
                &rdna_hc_up_gate_mix_prefill_i8);
  rocm_ops.def(
      "rdna_hc_down_up_mix_prefill_i8(Tensor y_i8, Tensor y_scale, "
      "Tensor y_base, Tensor w_down_i8, Tensor w_down_scale, "
      "Tensor? w_down_bias, Tensor? w_down_colsum, bool asym_down, "
      "Tensor w_up_i8, Tensor w_up_scale, Tensor xn, int lora_rank, "
      "int hc_count, Tensor? w_up_colsum=None, bool asym_up=False, "
      "Tensor? up_shift=None, Tensor? up_bias=None, int rot=0, "
      "Tensor(a!)? inj_out=None) -> Tensor");
  rocm_ops.impl("rdna_hc_down_up_mix_prefill_i8", torch::kCUDA,
                &rdna_hc_down_up_mix_prefill_i8);
  rocm_ops.def(
      "se_gate_mul_f16_rdna2(Tensor x, Tensor w_gate, Tensor(a!) out) -> ()");
  rocm_ops.impl("se_gate_mul_f16_rdna2", torch::kCUDA, &se_gate_mul_f16_rdna2);
  rocm_ops.def(
      "se_prefill_w8a8_rdna2(Tensor x, Tensor w1_i8, Tensor s1, Tensor? b1, "
      "Tensor? w1_colsum, Tensor? shift1, Tensor w2_i8, Tensor s2, "
      "Tensor? b2, Tensor? w2_colsum, Tensor? shift2, Tensor w_gate, "
      "bool asym=False, Tensor(a!)? x_i8_out=None, "
      "Tensor(b!)? x_scale_out=None, Tensor(c!)? x_base_out=None) -> Tensor");
  rocm_ops.impl("se_prefill_w8a8_rdna2", torch::kCUDA, &se_prefill_w8a8_rdna2);
  rocm_ops.def(
      "gemm_skinny_n_f16_rdna2(Tensor x, Tensor w, Tensor? bias=None) -> "
      "Tensor");
  rocm_ops.impl("gemm_skinny_n_f16_rdna2", torch::kCUDA,
                &gemm_skinny_n_f16_rdna2);
  // HC prefill (M > 8): fused silu/up/sigmoid/mix, optional split-K down.
  rocm_ops.def(
      "rdna_hc_up_gate_mix_prefill(Tensor dai, Tensor w_up, Tensor xn, "
      "int lora_rank, int hc_count) -> Tensor");
  rocm_ops.impl("rdna_hc_up_gate_mix_prefill", torch::kCUDA,
                &rdna_hc_up_gate_mix_prefill);
  rocm_ops.def(
      "rdna_hc_mix_prefill(Tensor xn, Tensor w_down, Tensor w_up, "
      "int lora_rank, int hc_count) -> (Tensor, Tensor)");
  rocm_ops.impl("rdna_hc_mix_prefill", torch::kCUDA, &rdna_hc_mix_prefill);
  rocm_ops.def(
      "rdna_hc_mix_prefill_i8(Tensor xn, Tensor w_down_i8, Tensor s_down, "
      "Tensor w_up_i8, Tensor s_up, int lora_rank, int hc_count) -> (Tensor, "
      "Tensor)");
  rocm_ops.impl("rdna_hc_mix_prefill_i8", torch::kCUDA,
                &rdna_hc_mix_prefill_i8);
  // Dense GEMM for up to 32 rows, single-kernel ticketed split-K.
  rocm_ops.def("rdna_gemm_smallm(Tensor x, Tensor w) -> Tensor");
  rocm_ops.impl("rdna_gemm_smallm", torch::kCUDA, &rdna_gemm_smallm);
  // Dense W8A16 GEMM (exact fp16 A x int8 W) for up to 64 rows.
  rocm_ops.def(
      "rdna_gemm_w8a16_smallm(Tensor x, Tensor w_i8, Tensor scale, "
      "Tensor? bias) -> Tensor");
  rocm_ops.impl("rdna_gemm_w8a16_smallm", torch::kCUDA,
                &rdna_gemm_w8a16_smallm);
  // Shared-expert gate_up + silu*mul + expert gate for 8 < M <= 32, one
  // ticketed split-K launch.
  rocm_ops.def(
      "rdna_se_gate_up_tile(Tensor x, Tensor w, Tensor w_gate) -> (Tensor, "
      "Tensor)");
  rocm_ops.impl("rdna_se_gate_up_tile", torch::kCUDA, &rdna_se_gate_up_tile);
  rocm_ops.def(
      "rdna_se_gate_up_tile_i8(Tensor x, Tensor w_i8, Tensor scale, "
      "Tensor w_gate) -> (Tensor, Tensor)");
  rocm_ops.impl("rdna_se_gate_up_tile_i8", torch::kCUDA,
                &rdna_se_gate_up_tile_i8);
  // Shared-expert down projection x expert gate for 8 < M <= 32, one split-K
  // launch (the gate multiply is the epilogue).
  rocm_ops.def(
      "rdna_se_down_tile(Tensor act, Tensor w, Tensor gate) -> Tensor");
  rocm_ops.impl("rdna_se_down_tile", torch::kCUDA, &rdna_se_down_tile);
  rocm_ops.def(
      "rdna_se_down_tile_i8(Tensor act, Tensor w_i8, Tensor scale, "
      "Tensor gate) -> Tensor");
  rocm_ops.impl("rdna_se_down_tile_i8", torch::kCUDA, &rdna_se_down_tile_i8);
  // MoE routing for the fused W4A16 MoE at <= 1024 routed entries:
  // moe_align_block_size + count_and_sort + zero fill of both accumulators in
  // one launch.
  rocm_ops.def(
      "rdna_moe_route_zero(Tensor topk_ids, int block_size, int num_experts, "
      "Tensor? expert_map, Tensor! zero1, Tensor! zero2) -> (Tensor, Tensor, "
      "Tensor)");
  rocm_ops.impl("rdna_moe_route_zero", torch::kCUDA, &rdna_moe_route_zero);
  // EPLB load counters (opt-in, VLLM_RDNA_EPLB_STATS_DIR): the route op above
  // plus one counter CTA in the same launch, and the counters alone for the
  // calls that route elsewhere. See rdna_fused_glue.cu for the state layout.
  rocm_ops.def(
      "rdna_moe_route_zero_stats(Tensor topk_ids, int block_size, "
      "int num_experts, Tensor? expert_map, Tensor! zero1, Tensor! zero2, "
      "Tensor? is_padding, Tensor! state, Tensor!? ring, Tensor!? gseq, "
      "Tensor!? hist, Tensor owner, Tensor edges, int layer_pos, "
      "int sample_mask, int ranks) -> (Tensor, Tensor, Tensor)");
  rocm_ops.impl("rdna_moe_route_zero_stats", torch::kCUDA,
                &rdna_moe_route_zero_stats);
  rocm_ops.def(
      "rdna_eplb_stats(Tensor topk_ids, Tensor? is_padding, Tensor! state, "
      "Tensor!? ring, Tensor!? gseq, Tensor!? hist, Tensor owner, "
      "Tensor edges, int layer_pos, int sample_mask, int ranks, "
      "int num_experts) -> ()");
  rocm_ops.impl("rdna_eplb_stats", torch::kCUDA, &rdna_eplb_stats);
  // Qwen4Exp RDNA2 MonoKernel (vllm/models/qwen4_exp/amd/mono/rdna2/): K1 + K2.
  rocm_ops.def(
      "mono_k2_rdna2_workspace_bytes(int H, int R, int ND, int E, int Ise, "
      "int I) -> int");
  rocm_ops.impl("mono_k2_rdna2_workspace_bytes",
                &mono_k2_rdna2_workspace_bytes);
  rocm_ops.def(
      "mono_k2_rdna2(Tensor res, Tensor blk, Tensor inj, Tensor norm_w, "
      "Tensor wd, Tensor wu, Tensor wr, Tensor se_w1, Tensor se_w2, "
      "Tensor se_wg, Tensor w13, Tensor s13, Tensor z13, Tensor w2, Tensor s2, "
      "Tensor z2, Tensor! res_out, Tensor! inj_out, Tensor! out, "
      "Tensor! workspace, int expert_base, int zero_offset, int num_wg, "
      "float eps, float timeout_ms, bool reset_control=False, "
      "bool dense_mtp=False, bool preserve_fault=False) -> ()");
  rocm_ops.impl("mono_k2_rdna2", torch::kCUDA, &mono_k2_rdna2);
  rocm_ops.def(
      "mono_k2_offload_rdna2(Tensor res, Tensor blk, Tensor inj, Tensor "
      "norm_w, "
      "Tensor wd, Tensor wu, Tensor wr, Tensor se_w1, Tensor se_w2, "
      "Tensor se_wg, Tensor w13, Tensor s13, Tensor z13, Tensor w2, Tensor s2, "
      "Tensor z2, Tensor! res_out, Tensor! inj_out, Tensor! out, "
      "Tensor! workspace, Tensor! route_ids, Tensor! route_weights, "
      "Tensor local_to_slot, int stage, int expert_base, int zero_offset, "
      "int num_wg, float eps, float timeout_ms) -> ()");
  rocm_ops.impl("mono_k2_offload_rdna2", torch::kCUDA, &mono_k2_offload_rdna2);
  rocm_ops.def("mono_k2_rdna2_error(Tensor workspace) -> Tensor");
  rocm_ops.impl("mono_k2_rdna2_error", torch::kCUDA, &mono_k2_rdna2_error);
  rocm_ops.def("mono_k2_rdna2_mark(Tensor! stats, int kind, int width) -> ()");
  rocm_ops.impl("mono_k2_rdna2_mark", torch::kCUDA, &mono_k2_rdna2_mark);
  rocm_ops.def(
      "mono_k2_rdna2_workspace_alloc(int nbytes, int device) -> Tensor");
  rocm_ops.impl("mono_k2_rdna2_workspace_alloc",
                &mono_k2_rdna2_workspace_alloc);
  rocm_ops.def("mono_k2_rdna2_mem_flags(Tensor t) -> int");
  rocm_ops.impl("mono_k2_rdna2_mem_flags", &mono_k2_rdna2_mem_flags);
  rocm_ops.def("mono_k2_rdna2_set_ar(int handle, int device) -> int");
  rocm_ops.impl("mono_k2_rdna2_set_ar", &mono_k2_rdna2_set_ar);
  rocm_ops.def(
      "mono_k1_rdna2(Tensor res, Tensor blk, Tensor inj, Tensor norm_w, Tensor "
      "wd, "
      "Tensor wu, Tensor! res_out, Tensor! inj_out, Tensor! out, Tensor! "
      "workspace, "
      "int num_wg, float eps, float timeout_ms, bool reset_control=False, "
      "bool preserve_fault=False) -> ()");
  rocm_ops.impl("mono_k1_rdna2", torch::kCUDA, &mono_k1_rdna2);
  rocm_ops.def(
      "mono_k2_rdna2_e1a(Tensor res, Tensor blk, Tensor inj, Tensor norm_w, "
      "Tensor wd, "
      "Tensor wu, Tensor wq, Tensor wba, Tensor convw, Tensor convb, "
      "Tensor! conv_state, Tensor! ssm_state, Tensor alog, Tensor dtb, Tensor "
      "gnorm_w, "
      "Tensor wo, Tensor sidx, Tensor! res_out, Tensor! inj_out, Tensor! out, "
      "Tensor! workspace, int num_wg, float eps, float gn_eps, int gn_sigmoid, "
      "float scale, float timeout_ms) -> ()");
  rocm_ops.impl("mono_k2_rdna2_e1a", torch::kCUDA, &mono_k2_rdna2_e1a);
  rocm_ops.def(
      "mono_gdn_rdna2(Tensor qkvz, Tensor ba, Tensor conv_w, Tensor conv_b, "
      "Tensor! conv_state, Tensor! ssm_state, Tensor A_log, Tensor dt_bias, "
      "Tensor norm_w, Tensor sidx, Tensor nacc, Tensor qsl, Tensor! y, "
      "Tensor! scratch, int num_k_heads, float scale, float eps, "
      "int gate_sigmoid) -> ()");
  rocm_ops.impl("mono_gdn_rdna2", torch::kCUDA, &mono_gdn_rdna2);
  rocm_ops.def(
      "mono_gdn_lq_rdna2(Tensor qkvz, Tensor ba, Tensor conv_w, Tensor conv_b, "
      "Tensor! conv_state, Tensor! blob, Tensor A_log, Tensor dt_bias, "
      "Tensor norm_w, Tensor sidx, Tensor nacc, Tensor qsl, Tensor! y, "
      "Tensor! scratch, int num_k_heads, float scale, float eps, "
      "int gate_sigmoid, int num_comp, int capacity, int window) -> ()");
  rocm_ops.impl("mono_gdn_lq_rdna2", torch::kCUDA, &mono_gdn_lq_rdna2);
  rocm_ops.def("mono_gdn_rdna2_scratch_bytes(int M, int HV, int H) -> int");
  rocm_ops.impl("mono_gdn_rdna2_scratch_bytes", &mono_gdn_rdna2_scratch_bytes);
  rocm_ops.def(
      "mono_qsa_decode_rdna2(Tensor q, Tensor k_cache, Tensor v_cache, Tensor "
      "indices, "
      "Tensor block_table, Tensor token_to_req, Tensor! out, Tensor! scratch, "
      "Tensor! counters, int splits) -> ()");
  rocm_ops.impl("mono_qsa_decode_rdna2", torch::kCUDA, &mono_qsa_decode_rdna2);
  rocm_ops.def("mono_qsa_decode_rdna2_splits(int M, int KVH, int W) -> int");
  rocm_ops.impl("mono_qsa_decode_rdna2_splits", &mono_qsa_decode_rdna2_splits);
  rocm_ops.def(
      "mono_qsa_store3_rdna2(Tensor! c_cache, Tensor c_slots, Tensor c_rows, "
      "Tensor! r_cache, Tensor r_slots, Tensor r_rows, Tensor! p_cache, "
      "Tensor p_rows) -> ()");
  rocm_ops.impl("mono_qsa_store3_rdna2", torch::kCUDA, &mono_qsa_store3_rdna2);
  rocm_ops.def(
      "mono_qsa_k_store_rdna2(Tensor pooled, Tensor weight, Tensor "
      "cos_sin_cache, "
      "Tensor positions, float eps, float norm_beta, int rotary_dim, int "
      "mrope_h, "
      "int mrope_w, Tensor! c_cache, Tensor c_slots, Tensor! r_cache, "
      "Tensor r_slots, Tensor r_rows, Tensor! p_cache, Tensor p_rows) -> ()");
  rocm_ops.impl("mono_qsa_k_store_rdna2", torch::kCUDA,
                &mono_qsa_k_store_rdna2);
  rocm_ops.def(
      "mono_qsa_mqa_rdna2(Tensor q, Tensor k_cache, Tensor page_table, "
      "Tensor token_to_req, Tensor query_positions, Tensor sequence_lengths, "
      "Tensor! logits, Tensor! visible_blocks, int compress_ratio, "
      "float score_divisor, int group, int waves, int tiles, "
      "int lanes_per_key, int unroll, bool q_lds) -> ()");
  rocm_ops.impl("mono_qsa_mqa_rdna2", torch::kCUDA, &mono_qsa_mqa_rdna2);
  rocm_ops.def(
      "mono_qsa_epilogue_rdna2(Tensor qk, Tensor! q_out, Tensor q_w, Tensor "
      "k_w, "
      "float q_eps, float k_eps, float norm_beta, Tensor cos_sin_cache, "
      "Tensor positions, int rotary_dim, int mrope_h, int mrope_w, "
      "Tensor state_table, Tensor token_to_req, Tensor query_start_loc, "
      "Tensor end_positions, int compress_ratio, Tensor! c_cache, "
      "Tensor c_slots, Tensor! r_cache, Tensor r_slots, Tensor! p_cache) -> "
      "()");
  rocm_ops.impl("mono_qsa_epilogue_rdna2", torch::kCUDA,
                &mono_qsa_epilogue_rdna2);
  #endif
  rocm_ops.def(
      "rdna_se_gate_up_silu(Tensor x, Tensor w, Tensor? scale, Tensor w_gate) "
      "-> (Tensor, Tensor)");
  rocm_ops.impl("rdna_se_gate_up_silu", torch::kCUDA, &rdna_se_gate_up_silu);
  rocm_ops.def(
      "rdna_se_down_gated(Tensor act, Tensor w, Tensor? scale, Tensor gate) "
      "-> Tensor");
  rocm_ops.impl("rdna_se_down_gated", torch::kCUDA, &rdna_se_down_gated);

  // T44: push-based one-shot all-reduce for small TP messages on gfx1030
  rocm_ops.def(
      "rdna_ar_init(int rank, int world, Tensor device_ids, int max_bytes, "
      "str shm_name, int gate_bytes=0) -> Tensor");
  rocm_ops.impl("rdna_ar_init", torch::kCPU, &rdna_ar_init);
  rocm_ops.def("rdna_ar_connect(int handle, Tensor handles) -> ()");
  rocm_ops.impl("rdna_ar_connect", torch::kCPU, &rdna_ar_connect);
  rocm_ops.def("rdna_ar_can(int handle, Tensor t) -> bool");
  rocm_ops.impl("rdna_ar_can", torch::kCUDA, &rdna_ar_can);
  rocm_ops.def("rdna_ar_all_reduce(int handle, Tensor t) -> Tensor");
  rocm_ops.impl("rdna_ar_all_reduce", torch::kCUDA, &rdna_ar_all_reduce);
  rocm_ops.def(
      "rdna_ar_hier_init(int handle, Tensor island_of_rank, int owners, "
      "int min_kb, int algo, int blocks, int gate_kb) -> ()");
  rocm_ops.impl("rdna_ar_hier_init", torch::kCPU, &rdna_ar_hier_init);
  rocm_ops.def(
      "rdna_ar_all_reduce_algo(int handle, Tensor t, int algo, int blocks) -> "
      "Tensor");
  rocm_ops.impl("rdna_ar_all_reduce_algo", torch::kCUDA,
                &rdna_ar_all_reduce_algo);
  rocm_ops.def("rdna_ar_can_all_gather(int handle, Tensor t) -> bool");
  rocm_ops.impl("rdna_ar_can_all_gather", torch::kCUDA,
                &rdna_ar_can_all_gather);
  rocm_ops.def("rdna_ar_all_gather(int handle, Tensor t) -> Tensor");
  rocm_ops.impl("rdna_ar_all_gather", torch::kCUDA, &rdna_ar_all_gather);
  rocm_ops.def(
      "rdna_ar_can_argmax(int handle, Tensor vals, Tensor idx) -> bool");
  rocm_ops.impl("rdna_ar_can_argmax", torch::kCUDA, &rdna_ar_can_argmax);
  rocm_ops.def("rdna_ar_argmax(int handle, Tensor vals, Tensor idx) -> Tensor");
  rocm_ops.impl("rdna_ar_argmax", torch::kCUDA, &rdna_ar_argmax);
  // no tensor arguments -> no dispatch key; register as catch-all
  rocm_ops.def("rdna_ar_timed_out(int handle) -> bool", &rdna_ar_timed_out);
  // T44b abort record; leapdragon/vllm-rdna2-qwen (Aron Hsiao).
  rocm_ops.def("rdna_ar_timeout_info(int handle) -> int",
               &rdna_ar_timeout_info);
  rocm_ops.def("rdna_ar_slow_info(int handle) -> int", &rdna_ar_slow_info);
  rocm_ops.def("rdna_ar_fast_calls(int handle) -> int", &rdna_ar_fast_calls);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitKrc(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitKrc", torch::kCUDA, &wvSplitKrc);

  // wvSplitK for fp8
  rocm_ops.def(
      "wvSplitKQ(Tensor in_a, Tensor in_b, Tensor? in_bias, Tensor! out_c, "
      "Tensor scale_a, "
      "          Tensor scale_b, int CuCount) -> ()");
  rocm_ops.impl("wvSplitKQ", torch::kCUDA, &wvSplitKQ);
#endif  // VLLM_SKIP_SKINNY_GEMMS

#ifdef VLLM_ROCM_GFX1030
  // W4A16 GPTQ kernel for AMD RDNA2 (gfx1030).
  rocm_ops.def(
      "gptq_gemm_rdna2(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, Tensor b_g_idx, bool use_v2_format, bool "
      "deterministic=False) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna2", torch::kCUDA, &gptq_gemm_rdna2);

  rocm_ops.def(
      "gptq_gemm_rdna2_prefill(Tensor a, Tensor b_q_weight, "
      "Tensor b_qzeros, Tensor b_scales, Tensor b_g_idx, "
      "bool use_v2_format, bool deterministic=False) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna2_prefill", torch::kCUDA,
                &gptq_gemm_rdna2_prefill);

  // W4A8 (int4 weights, int8 activations) prefill GEMM for gfx1030. Opt-in
  // drop-in for the dense W4A16 prefill path; the gemm entry returns a
  // populated [M, N] fp16 tensor whether the W4A8 fast path fired or the
  // W4A16 prefill fallback ran, so the dispatcher never branches on
  // shape/LDS at runtime. Fake kernels live in _custom_ops.py (register_fake);
  // there are no C++ meta stubs.
  rocm_ops.def(
      "w4a8_act_quant_rdna2(Tensor x, int group_size, Tensor(a!) a_i8, "
      "Tensor(a!) a_scale, Tensor(a!) a_asum) -> Tensor");
  rocm_ops.impl("w4a8_act_quant_rdna2", torch::kCUDA, &w4a8_act_quant_rdna2);

  rocm_ops.def(
      "w4a8_gemm_rdna2(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, Tensor b_g_idx, bool use_v2_format) -> Tensor");
  rocm_ops.impl("w4a8_gemm_rdna2", torch::kCUDA, &w4a8_gemm_rdna2);

  // FA-RDNA2: Flash-Attention v2 hand-port for AMD RDNA2 (gfx1030), used by
  // the RDNA_ATTN backend. The fa_rdna2_* ops write into `out`.
  rocm_ops.def(
      "fa_rdna2_decode_paged(Tensor Q, Tensor key_cache, Tensor value_cache, "
      "Tensor block_table, Tensor seq_lens, int block_size, int kv_splits, "
      "int sliding_window, float scale, Tensor(a!) out, "
      "Tensor? cu_query_lens=None) -> ()");
  rocm_ops.impl("fa_rdna2_decode_paged", torch::kCUDA, &fa_rdna2_decode_paged);

  rocm_ops.def(
      "fa_rdna2_paged_int4_fp16_block(Tensor Q, Tensor key_cache, "
      "Tensor value_cache, Tensor k_scale, Tensor v_scale, Tensor block_table, "
      "Tensor cu_query_lens, Tensor seq_lens, int block_size, int kv_splits, "
      "int sliding_window, float scale, bool decode, Tensor(a!) out, "
      "bool use_rht=True) -> ()",
      {at::Tag::needs_exact_strides});
  rocm_ops.impl("fa_rdna2_paged_int4_fp16_block", torch::kCUDA,
                &fa_rdna2_paged_int4_fp16_block);

  rocm_ops.def(
      "fa_rdna2_paged_int8_fp16_block(Tensor Q, Tensor key_cache, "
      "Tensor value_cache, Tensor k_scale, Tensor v_scale, Tensor block_table, "
      "Tensor cu_query_lens, Tensor seq_lens, int block_size, int kv_splits, "
      "int sliding_window, float scale, bool decode, Tensor(a!) out) -> ()",
      {at::Tag::needs_exact_strides});
  rocm_ops.impl("fa_rdna2_paged_int8_fp16_block", torch::kCUDA,
                &fa_rdna2_paged_int8_fp16_block);

  // GDN packed single-token decode for AMD RDNA2 (gfx1030). Dispatched
  // from Qwen3NextGatedDeltaNet._forward_core_decode_non_spec on gfx10x.
  rocm_ops.def(
      "gdn_decode_rdna2(Tensor mixed_qkv, Tensor a, Tensor b, "
      "Tensor A_log, Tensor dt_bias, Tensor! out, Tensor! initial_state, "
      "Tensor ssm_state_indices, float scale, bool use_qk_l2norm) -> ()");
  rocm_ops.impl("gdn_decode_rdna2", torch::kCUDA, &gdn_decode_rdna2);

  // GDN speculative-decoding verify for AMD RDNA2 (gfx1030): the MTP-2
  // spec-verify step of fused_sigmoid_gating_delta_rule_update_kernel.
  rocm_ops.def(
      "gdn_spec_verify_rdna2(Tensor q, Tensor k, Tensor v, Tensor a, "
      "Tensor b, Tensor A_log, Tensor dt_bias, Tensor! out, "
      "Tensor! initial_state, Tensor cu_seqlens, Tensor ssm_state_indices, "
      "Tensor num_accepted_tokens, float scale) -> ()");
  rocm_ops.impl("gdn_spec_verify_rdna2", torch::kCUDA, &gdn_spec_verify_rdna2);

  // LeapQuant INT8 GDN recurrent state for AMD RDNA2 (gfx1030); selected by
  // --replayssm-state-dtype leapquant. blob = uint8 [blocks, HV, nbytes].
  // layer_offsets: optional int64 [layers] byte offsets of same-shape blobs
  // from `blob`; one launch then normalizes every layer of the group.
  rocm_ops.def(
      "gdn_lq_normalize_rdna2(Tensor! blob, Tensor state_indices, "
      "Tensor? num_accepted, int head_v_dim, int num_comp, int capacity, "
      "int window, int power_iters, Tensor? layer_offsets=None) -> ()");
  rocm_ops.impl("gdn_lq_normalize_rdna2", torch::kCUDA,
                &gdn_lq_normalize_rdna2);
  rocm_ops.def(
      "gdn_lq_decode_rdna2(Tensor q, Tensor k, Tensor v, Tensor a, Tensor b, "
      "Tensor A_log, Tensor dt_bias, Tensor! out, Tensor! blob, "
      "Tensor cu_seqlens, Tensor state_indices, float scale, int num_comp, "
      "int capacity, int window) -> ()");
  rocm_ops.impl("gdn_lq_decode_rdna2", torch::kCUDA, &gdn_lq_decode_rdna2);
  rocm_ops.def(
      "gdn_lq_materialize_rdna2(Tensor blob, Tensor! state, "
      "Tensor state_indices, int num_comp, int capacity, int window) -> ()");
  rocm_ops.impl("gdn_lq_materialize_rdna2", torch::kCUDA,
                &gdn_lq_materialize_rdna2);
  rocm_ops.def(
      "gdn_lq_store_rdna2(Tensor state, Tensor! blob, Tensor state_indices, "
      "int num_comp, int capacity, int window, int power_iters) -> ()");
  rocm_ops.impl("gdn_lq_store_rdna2", torch::kCUDA, &gdn_lq_store_rdna2);

  // causal_conv1d_update single-token decode for AMD RDNA2 (gfx1030).
  // Replaces the Triton kernel that captured scratch buffer pointers and
  // page-faulted on cudagraph replay.
  rocm_ops.def(
      "causal_conv1d_update_rdna2(Tensor x, Tensor conv_state, "
      "Tensor weight, Tensor bias, Tensor out, "
      "Tensor conv_state_indices, bool silu_activation, "
      "int null_block_id=-1) -> ()");
  rocm_ops.impl("causal_conv1d_update_rdna2", torch::kCUDA,
                &causal_conv1d_update_rdna2);
  // causal_conv1d_update varlen / speculative-decoding for AMD RDNA2
  // (gfx1030). Replaces the IS_VARLEN / IS_SPEC_DECODING cases of the same
  // Triton kernel (MTP-2 passes num_accepted_tokens and query_start_loc).
  rocm_ops.def(
      "causal_conv1d_update_spec_rdna2(Tensor x, Tensor conv_state, "
      "Tensor weight, Tensor bias, Tensor out, Tensor conv_state_indices, "
      "Tensor num_accepted_tokens, Tensor query_start_loc, int state_len, "
      "int max_query_len, int null_block_id, bool silu_activation) -> ()");
  rocm_ops.impl("causal_conv1d_update_spec_rdna2", torch::kCUDA,
                &causal_conv1d_update_spec_rdna2);

  // causal_conv1d_fwd varlen prefill for AMD RDNA2 (gfx1030). Replaces the
  // _causal_conv1d_fwd_kernel Triton kernel that captured scratch buffer
  // pointers and page-faulted on cudagraph replay. cudagraph-safe (per-warp
  // scratch in shared memory, no global allocations, no Triton JIT scratch).
  rocm_ops.def(
      "causal_conv1d_fwd_rdna2(Tensor x, Tensor weight, Tensor bias, "
      "Tensor conv_state, Tensor query_start_loc, Tensor cache_indices, "
      "Tensor has_initial_state, Tensor out, bool silu_activation, "
      "int null_block_id=0, int pad_slot_id=-1) -> ()");
  rocm_ops.impl("causal_conv1d_fwd_rdna2", torch::kCUDA,
                &causal_conv1d_fwd_rdna2);

  rocm_ops.def(
      "mrope_forward_rdna2(Tensor q, Tensor k, Tensor cos, Tensor sin, "
      "int num_tokens, int n_qh, int n_kh, int hd, int rd, "
      "int sec_t, int sec_h, int sec_w, bool is_interleaved, "
      "bool is_neox_style) -> ()");
  rocm_ops.impl("mrope_forward_rdna2", torch::kCUDA, &mrope_forward_rdna2);

  rocm_ops.def(
      "fused_qk_rmsnorm_rope_gate_rdna2(Tensor q_gate, Tensor k, "
      "Tensor(a!) q_out, Tensor(b!) k_out, Tensor(c!) gate_out, "
      "Tensor q_weight, Tensor k_weight, Tensor cos_sin_cache, "
      "Tensor positions, float eps, float norm_beta, int num_q_heads, "
      "int num_kv_heads, int head_dim, int rotary_dim, bool has_mrope, "
      "int mrope_section_h, int mrope_section_w) -> ()");
  rocm_ops.impl("fused_qk_rmsnorm_rope_gate_rdna2", torch::kCUDA,
                &fused_qk_rmsnorm_rope_gate_rdna2);

  rocm_ops.def(
      "fa_rdna2_prefill_paged_varlen(Tensor Q, Tensor key_cache, "
      "Tensor value_cache, Tensor block_table, Tensor cu_query_lens, "
      "Tensor seq_lens, int block_size, int causal, int sliding_window, "
      "float scale, Tensor(a!) out) -> ()");
  rocm_ops.impl("fa_rdna2_prefill_paged_varlen", torch::kCUDA,
                &fa_rdna2_prefill_paged_varlen);

  rocm_ops.def(
      "fa_rdna2_prefill_paged_varlen_short(Tensor Q, Tensor key_cache, "
      "Tensor value_cache, Tensor block_table, Tensor cu_query_lens, "
      "Tensor seq_lens, int block_size, int causal, int sliding_window, "
      "float scale, Tensor(a!) out) -> ()");
  rocm_ops.impl("fa_rdna2_prefill_paged_varlen_short", torch::kCUDA,
                &fa_rdna2_prefill_paged_varlen_short);

  // GDN prefill kernels for AMD RDNA2 (gfx1030). 5-kernel chain matching
  // chunk.py:23-86: prep -> kkt -> solve_wy -> delta_h -> o. Optional
  // cu_seqlens/chunk_indices/chunk_offsets for varlen (B == 1).
  rocm_ops.def(
      "gdn_prefill_prep_rdna2(Tensor mixed_qkv, Tensor a, Tensor b, "
      "Tensor A_log, Tensor dt_bias, Tensor! q, Tensor! k_out, Tensor! v, "
      "Tensor! g_cumsum, Tensor! beta, Tensor cu_seqlens, "
      "Tensor chunk_indices) -> ()");
  rocm_ops.impl("gdn_prefill_prep_rdna2", torch::kCUDA,
                &gdn_prefill_prep_rdna2);

  rocm_ops.def(
      "gdn_prefill_conv_prep_rdna2(Tensor x, Tensor conv_weight, "
      "Tensor? conv_bias, Tensor! conv_state, Tensor a, Tensor b, "
      "Tensor A_log, Tensor dt_bias, Tensor! q, Tensor! k_out, Tensor! v, "
      "Tensor! g_cumsum, Tensor! beta, Tensor cu_seqlens, "
      "Tensor chunk_indices, Tensor cache_indices, Tensor? has_initial_state, "
      "bool silu_activation=True, int null_block_id=-1, "
      "int pad_slot_id=-1) -> ()");
  rocm_ops.impl("gdn_prefill_conv_prep_rdna2", torch::kCUDA,
                &gdn_prefill_conv_prep_rdna2);

  rocm_ops.def(
      "gdn_prefill_kkt_rdna2(Tensor k, Tensor beta, Tensor g, Tensor! A, "
      "Tensor cu_seqlens, Tensor chunk_indices) -> ()");
  rocm_ops.impl("gdn_prefill_kkt_rdna2", torch::kCUDA, &gdn_prefill_kkt_rdna2);

  rocm_ops.def(
      "gdn_prefill_solve_wy_rdna2(Tensor A, Tensor k, Tensor v, Tensor beta, "
      "Tensor g, Tensor! A_inv, Tensor! w, Tensor! u, Tensor cu_seqlens, "
      "Tensor chunk_indices) -> ()");
  rocm_ops.impl("gdn_prefill_solve_wy_rdna2", torch::kCUDA,
                &gdn_prefill_solve_wy_rdna2);

  rocm_ops.def(
      "gdn_prefill_kkt_solve_wy_rdna2(Tensor k, Tensor v, Tensor beta, "
      "Tensor g, Tensor! w, Tensor! u, Tensor cu_seqlens, "
      "Tensor chunk_indices) -> ()");
  rocm_ops.impl("gdn_prefill_kkt_solve_wy_rdna2", torch::kCUDA,
                &gdn_prefill_kkt_solve_wy_rdna2);

  rocm_ops.def(
      "gdn_prefill_delta_h_rdna2(Tensor k, Tensor u, Tensor w, Tensor g, "
      "Tensor! h, Tensor! v_new, Tensor? initial_state, Tensor? final_state, "
      "Tensor? cu_seqlens, Tensor? chunk_offsets, int chunk_size) -> ()");
  rocm_ops.impl("gdn_prefill_delta_h_rdna2", torch::kCUDA,
                &gdn_prefill_delta_h_rdna2);

  rocm_ops.def(
      "gdn_prefill_delta_h_inplace_rdna2(Tensor k, Tensor u, Tensor w, "
      "Tensor g, Tensor! h, Tensor! v_new, Tensor! ssm_state, "
      "Tensor state_indices, Tensor? has_initial_state, Tensor cu_seqlens, "
      "Tensor chunk_offsets, int chunk_size) -> ()");
  rocm_ops.impl("gdn_prefill_delta_h_inplace_rdna2", torch::kCUDA,
                &gdn_prefill_delta_h_inplace_rdna2);

  rocm_ops.def(
      "gdn_prefill_o_rdna2(Tensor q, Tensor k, Tensor v, Tensor h, "
      "Tensor g, Tensor! o, float scale, Tensor cu_seqlens, "
      "Tensor chunk_offsets) -> ()");
  rocm_ops.impl("gdn_prefill_o_rdna2", torch::kCUDA, &gdn_prefill_o_rdna2);

  rocm_ops.def(
      "fa_rdna2_prefill_paged_varlen_splitk(Tensor Q, Tensor key_cache, "
      "Tensor value_cache, Tensor block_table, Tensor cu_query_lens, "
      "Tensor seq_lens, int block_size, int causal, int kv_splits, "
      "int sliding_window, float scale, Tensor(a!) out) -> ()");
  rocm_ops.impl("fa_rdna2_prefill_paged_varlen_splitk", torch::kCUDA,
                &fa_rdna2_prefill_paged_varlen_splitk);

  // int8 KV split-K prefill: only tests call it (RDNA_ATTN rejects
  // quantized KV caches).
  rocm_ops.def(
      "fa_rdna2_prefill_paged_varlen_int8(Tensor Q, Tensor key_cache, "
      "Tensor value_cache, Tensor block_table, Tensor cu_query_lens, "
      "Tensor seq_lens, int block_size, int causal, int sliding_window, "
      "int kv_splits, Tensor k_scale, Tensor v_scale) -> Tensor");
  rocm_ops.impl("fa_rdna2_prefill_paged_varlen_int8", torch::kCUDA,
                &fa_rdna2_prefill_paged_varlen_int8);
  // Test hook; no tensor arguments -> no dispatch key; register as catch-all.
  rocm_ops.def("fa_rdna2_prefill_splitk_workspaces(bool int8) -> Tensor[]",
               &fa_rdna2_prefill_splitk_workspaces);

  rocm_ops.def(
      "fa_rdna2_prefill_paged_varlen_gqa(Tensor Q, Tensor key_cache, "
      "Tensor value_cache, Tensor block_table, Tensor cu_query_lens, "
      "Tensor seq_lens, int block_size, int causal, "
      "int sliding_window, float scale, Tensor(a!) out) -> ()");
  rocm_ops.impl("fa_rdna2_prefill_paged_varlen_gqa", torch::kCUDA,
                &fa_rdna2_prefill_paged_varlen_gqa);

  rocm_ops.def(
      "moe_gptq_gemm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor(a) b_scales, Tensor b_qzeros, Tensor(a) topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk, bool fp32_accum=True, "
      "bool use_v2_format=False) -> ()");
  rocm_ops.impl("moe_gptq_gemm_rdna2", torch::kCUDA, &moe_gptq_gemm_rdna2);
  rocm_ops.def(
      "moe_fixedpoint_to_half_rdna2(Tensor accumulator, Tensor! output) -> ()");
  rocm_ops.impl("moe_fixedpoint_to_half_rdna2", torch::kCUDA,
                &moe_fixedpoint_to_half_rdna2);

  // W4A8 (int4 weights, int8 activations) fused MoE for gfx1030. Drop-in for
  // moe_gptq_gemm_rdna2 (same args plus the trailing use_v2_format); owns the
  // shape/LDS eligibility and the internal W4A16 fallback, so the Python
  // forward never branches on an op result. Fake kernel lives in
  // _custom_ops.py (register_fake).
  rocm_ops.def(
      "moe_w4a8_gemm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor(a) b_scales, Tensor b_qzeros, Tensor(a) topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk=0, bool use_v2_format=False, "
      "bool fp32_accum=True, bool fused_silu_mul=False) -> ()");
  rocm_ops.impl("moe_w4a8_gemm_rdna2", torch::kCUDA, &moe_w4a8_gemm_rdna2);

  // W8A16 (INT8 weight + fp16 act) fused MoE kernel for RDNA2.
  rocm_ops.def(
      "moe_w8a16_gemm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor(a) b_scales, Tensor b_qzeros, Tensor(a) topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_w8a16_gemm_rdna2", torch::kCUDA, &moe_w8a16_gemm_rdna2);

  // W4A4 MXFP4 (DeepSeek V4 native: E2M1 + UE8M0) fused MoE kernel for
  // RDNA2 (gfx1030). Native V_DOT2 path; no Marlin/CUTLASS fallback.
  rocm_ops.def(
      "moe_mxfp4_gemm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_mxfp4_gemm_rdna2", torch::kCUDA, &moe_mxfp4_gemm_rdna2);

  // Inkling-2-Mini expert formats on RDNA2 (gfx1030): modelopt NVFP4
  // (E2M1 + E4M3 block scales + per-expert amax/2688) and MXFP8
  // (E4M3 + UE8M0).  fp16 activations, on-the-fly dequant into V_DOT2.
  rocm_ops.def(
      "moe_nvfp4_gemm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor b_globals, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_nvfp4_gemm_rdna2", torch::kCUDA, &moe_nvfp4_gemm_rdna2);

  rocm_ops.def(
      "moe_mxfp8_gemm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_mxfp8_gemm_rdna2", torch::kCUDA, &moe_mxfp8_gemm_rdna2);

  // Prefill-sized variants (32-row blocks, whole K): work list + the two
  // formats.
  rocm_ops.def(
      "moe_prefill_cta_rdna2(Tensor expert_ids, Tensor num_tokens_post_padded, "
      "int num_experts, int block_size_m) -> Tensor");
  rocm_ops.impl("moe_prefill_cta_rdna2", torch::kCUDA, &moe_prefill_cta_rdna2);

  rocm_ops.def(
      "moe_nvfp4_bm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor b_globals, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor cta_info, "
      "int top_k, bool mul_topk_weight, int output_topk) -> ()");
  rocm_ops.impl("moe_nvfp4_bm_rdna2", torch::kCUDA, &moe_nvfp4_bm_rdna2);

  rocm_ops.def(
      "moe_mxfp8_bm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor cta_info, "
      "int top_k, bool mul_topk_weight, int output_topk) -> ()");
  rocm_ops.impl("moe_mxfp8_bm_rdna2", torch::kCUDA, &moe_mxfp8_bm_rdna2);

  rocm_ops.def("moe_prefill_act_quant_rdna2(Tensor a) -> (Tensor, Tensor)");
  rocm_ops.impl("moe_prefill_act_quant_rdna2", torch::kCUDA,
                &moe_prefill_act_quant_rdna2);

  rocm_ops.def(
      "moe_nvfp4_bm_i8_rdna2(Tensor a8, Tensor sa, Tensor! c, "
      "Tensor b_q_weight, Tensor b_scales, Tensor b_globals, "
      "Tensor topk_weights, Tensor sorted_token_ids, Tensor cta_info, "
      "int top_k, bool mul_topk_weight, int output_topk) -> ()");
  rocm_ops.impl("moe_nvfp4_bm_i8_rdna2", torch::kCUDA, &moe_nvfp4_bm_i8_rdna2);

  rocm_ops.def(
      "moe_nvfp4_gemm_swiglu_rdna2(Tensor gate_up, Tensor! c, "
      "Tensor b_q_weight, Tensor b_scales, Tensor b_globals, "
      "Tensor topk_weights, Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk, float gate_cap, float up_cap) -> ()");
  rocm_ops.impl("moe_nvfp4_gemm_swiglu_rdna2", torch::kCUDA,
                &moe_nvfp4_gemm_swiglu_rdna2);

  rocm_ops.def(
      "moe_mxfp8_gemm_swiglu_rdna2(Tensor gate_up, Tensor! c, "
      "Tensor b_q_weight, Tensor b_scales, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk, float gate_cap, float up_cap) -> ()");
  rocm_ops.impl("moe_mxfp8_gemm_swiglu_rdna2", torch::kCUDA,
                &moe_mxfp8_gemm_swiglu_rdna2);

  rocm_ops.def(
      "moe_nvfp4_gemm_hybrid_rdna2(Tensor a, Tensor! c, "
      "Tensor dev_q_weight, Tensor dev_scales, Tensor dev_globals, "
      "Tensor host_q_weight, Tensor host_scales, Tensor host_globals, "
      "Tensor resident_map, Tensor topk_weights, Tensor sorted_token_ids, "
      "Tensor expert_ids, Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_nvfp4_gemm_hybrid_rdna2", torch::kCUDA,
                &moe_nvfp4_gemm_hybrid_rdna2);

  rocm_ops.def(
      "moe_nvfp4_gemm_swiglu_hybrid_rdna2(Tensor gate_up, Tensor! c, "
      "Tensor dev_q_weight, Tensor dev_scales, Tensor dev_globals, "
      "Tensor host_q_weight, Tensor host_scales, Tensor host_globals, "
      "Tensor resident_map, Tensor topk_weights, Tensor sorted_token_ids, "
      "Tensor expert_ids, Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk, float gate_cap, float up_cap) -> ()");
  rocm_ops.impl("moe_nvfp4_gemm_swiglu_hybrid_rdna2", torch::kCUDA,
                &moe_nvfp4_gemm_swiglu_hybrid_rdna2);

  rocm_ops.def(
      "moe_mxfp8_gemm_hybrid_rdna2(Tensor a, Tensor! c, "
      "Tensor dev_q_weight, Tensor dev_scales, "
      "Tensor host_q_weight, Tensor host_scales, "
      "Tensor resident_map, Tensor topk_weights, Tensor sorted_token_ids, "
      "Tensor expert_ids, Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_mxfp8_gemm_hybrid_rdna2", torch::kCUDA,
                &moe_mxfp8_gemm_hybrid_rdna2);

  rocm_ops.def(
      "moe_mxfp8_gemm_swiglu_hybrid_rdna2(Tensor gate_up, Tensor! c, "
      "Tensor dev_q_weight, Tensor dev_scales, "
      "Tensor host_q_weight, Tensor host_scales, "
      "Tensor resident_map, Tensor topk_weights, Tensor sorted_token_ids, "
      "Tensor expert_ids, Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk, float gate_cap, float up_cap) -> ()");
  rocm_ops.impl("moe_mxfp8_gemm_swiglu_hybrid_rdna2", torch::kCUDA,
                &moe_mxfp8_gemm_swiglu_hybrid_rdna2);

  // Inkling-2-Mini attention core on RDNA2 (gfx1030): paged short convs,
  // K/V prep and attention with learned relative bias + sink logit.
  rocm_ops.def(
      "inkling2_sconv_static(Tensor x, Tensor weight, Tensor! out, "
      "Tensor! conv_cache, Tensor block_table, Tensor seq_idx, "
      "Tensor query_start_loc, Tensor seq_lens, int stream_offset, "
      "int num_kv_heads, int block_size, bool write_state) -> ()");
  rocm_ops.impl("inkling2_sconv_static", torch::kCUDA, &inkling2_sconv_static);

  rocm_ops.def(
      "inkling2_sconv_dynamic(Tensor x, Tensor static_weight, Tensor dyn, "
      "Tensor! out, Tensor! conv_cache, Tensor block_table, "
      "Tensor seq_idx, Tensor query_start_loc, Tensor seq_lens, "
      "int stream_offset, int num_kv_heads, int block_size, "
      "bool write_state) -> ()");
  rocm_ops.impl("inkling2_sconv_dynamic", torch::kCUDA,
                &inkling2_sconv_dynamic);

  rocm_ops.def(
      "inkling2_conv_state_write(Tensor x, Tensor! conv_cache, "
      "Tensor block_table, Tensor seq_idx, Tensor query_start_loc, "
      "Tensor seq_lens, int stream_offset, int num_kv_heads, "
      "int block_size) -> ()");
  rocm_ops.impl("inkling2_conv_state_write", torch::kCUDA,
                &inkling2_conv_state_write);

  rocm_ops.def(
      "inkling2_kv_prep(Tensor xk, Tensor xv, Tensor k_weight, "
      "Tensor v_weight, Tensor? k_dyn, Tensor? v_dyn, Tensor! conv_cache, "
      "Tensor conv_block_table, Tensor seq_idx, "
      "Tensor query_start_loc, Tensor seq_lens, Tensor! kv_cache, "
      "Tensor kv_slot_mapping, int k_stream_offset, int v_stream_offset, "
      "int conv_block_size, bool write_state, "
      "float k_clip, float rms_eps) -> ()");
  rocm_ops.impl("inkling2_kv_prep", torch::kCUDA, &inkling2_kv_prep);

  rocm_ops.def(
      "inkling2_attention(Tensor q, Tensor rel, Tensor sink, Tensor? gate, "
      "Tensor q_scale, Tensor rel_scale, Tensor rel_proj_t, Tensor positions, "
      "Tensor kv_cache, Tensor block_table, Tensor seq_lens, "
      "Tensor query_start_loc, Tensor! out, Tensor! workspace, int window, "
      "int rel_extent, bool log_scale, float log_alpha, float log_n_floor, "
      "float q_clip, float rel_clip, int max_query_len, "
      "int splits_decode, int splits_tile, int tile_impl) -> ()");
  rocm_ops.impl("inkling2_attention", torch::kCUDA, &inkling2_attention);

  // Inkling-2-Mini DSpark draft kernels (csrc/rocm/inkling2_dspark_rdna2.cu).
  rocm_ops.def(
      "inkling2_dspark_store_taps(Tensor[] srcs, Tensor! dst, int num_rows) "
      "-> ()");
  rocm_ops.impl("inkling2_dspark_store_taps", torch::kCUDA,
                &inkling2_dspark_store_taps);
  rocm_ops.def(
      "inkling2_dspark_mix_rms(Tensor taps, Tensor fuse_weight, Tensor "
      "norm_w, Tensor! out, Tensor? qsl, Tensor? num_rejected, int num_rows, "
      "int alpha_row0, float eps) -> ()");
  rocm_ops.impl("inkling2_dspark_mix_rms", torch::kCUDA,
                &inkling2_dspark_mix_rms);
  rocm_ops.def(
      "inkling2_dspark_embed_block(Tensor ids, Tensor embed, Tensor "
      "embed_norm_w, Tensor mask_embed, Tensor in_norm_w, Tensor! resid, "
      "Tensor! xn, int num_rows, int block, float eps) -> ()");
  rocm_ops.impl("inkling2_dspark_embed_block", torch::kCUDA,
                &inkling2_dspark_embed_block);
  rocm_ops.def(
      "inkling2_dspark_add_rmsnorm(Tensor! resid, Tensor delta, Tensor "
      "norm_w, Tensor! out, int num_rows, int splits, float eps) -> ()");
  rocm_ops.impl("inkling2_dspark_add_rmsnorm", torch::kCUDA,
                &inkling2_dspark_add_rmsnorm);
  rocm_ops.def(
      "inkling2_dspark_silu_mul(Tensor gu, Tensor! out, int num_rows) -> ()");
  rocm_ops.impl("inkling2_dspark_silu_mul", torch::kCUDA,
                &inkling2_dspark_silu_mul);
  rocm_ops.def(
      "inkling2_dspark_gather_rows(Tensor src, Tensor idx, Tensor! dst, int "
      "num_rows) -> ()");
  rocm_ops.impl("inkling2_dspark_gather_rows", torch::kCUDA,
                &inkling2_dspark_gather_rows);
  void inkling2_dspark_gemv_v2(
      torch::Tensor x, torch::Tensor w, torch::Tensor out,
      std::optional<torch::Tensor> x_index, int64_t num_rows, int64_t splits,
      int64_t variant, std::optional<torch::Tensor> w_row_ids);
  rocm_ops.def(
      "inkling2_dspark_gemv(Tensor x, Tensor w, Tensor! out, Tensor? "
      "x_index, int num_rows, int splits=0, int variant=0, Tensor? "
      "w_row_ids=None) -> ()");
  rocm_ops.impl("inkling2_dspark_gemv", torch::kCUDA, &inkling2_dspark_gemv_v2);
  void inkling2_dspark_gemm_v2(
      torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t num_rows,
      int64_t design, std::optional<torch::Tensor> w_row_ids);
  rocm_ops.def(
      "inkling2_dspark_gemm(Tensor x, Tensor w, Tensor! out, int num_rows, "
      "int design, Tensor? w_row_ids=None) -> ()");
  rocm_ops.impl("inkling2_dspark_gemm", torch::kCUDA, &inkling2_dspark_gemm_v2);
  rocm_ops.def(
      "inkling2_dspark_qkv_prep(Tensor qkv, Tensor positions, Tensor slots, "
      "Tensor q_norm_w, Tensor k_norm_w, Tensor inv_freq, Tensor!? q_out, "
      "Tensor! kv_cache, int num_tokens, int q_heads, int kv_heads, float "
      "eps) -> ()");
  rocm_ops.impl("inkling2_dspark_qkv_prep", torch::kCUDA,
                &inkling2_dspark_qkv_prep);
  rocm_ops.def(
      "inkling2_dspark_attention(Tensor q, Tensor kv_cache, Tensor "
      "block_table, Tensor seq_lens, Tensor! out, Tensor! part, int "
      "num_reqs, int window, int splits) -> ()");
  rocm_ops.impl("inkling2_dspark_attention", torch::kCUDA,
                &inkling2_dspark_attention);
  rocm_ops.def(
      "inkling2_dspark_markov_step(Tensor prev, int prev_stride, Tensor! "
      "state, Tensor w1, Tensor wt, Tensor bias, Tensor ctx_h, Tensor ctx_f, "
      "Tensor! latent, int num_reqs, int step, int nsteps, bool first) -> "
      "()");
  rocm_ops.impl("inkling2_dspark_markov_step", torch::kCUDA,
                &inkling2_dspark_markov_step);
  rocm_ops.def(
      "inkling2_dspark_head_logits(Tensor base, Tensor latent, Tensor "
      "fold_w, Tensor fold_b, Tensor! logits, int num_reqs, int step, int "
      "nsteps, float softcap) -> ()");
  rocm_ops.impl("inkling2_dspark_head_logits", torch::kCUDA,
                &inkling2_dspark_head_logits);
  rocm_ops.def(
      "inkling2_dspark_fold_bias(Tensor head, Tensor b, Tensor! out) -> ()");
  rocm_ops.impl("inkling2_dspark_fold_bias", torch::kCUDA,
                &inkling2_dspark_fold_bias);
  void inkling2_dspark_argmax_v2(torch::Tensor logits, torch::Tensor out,
                                 int64_t num_rows, int64_t vocab,
                                 std::optional<torch::Tensor> token_map);
  rocm_ops.def(
      "inkling2_dspark_argmax(Tensor logits, Tensor! out, int num_rows, int "
      "vocab, Tensor? token_map=None) -> ()");
  rocm_ops.impl("inkling2_dspark_argmax", torch::kCUDA,
                &inkling2_dspark_argmax_v2);
  void inkling2_dspark_argmax_partial_v2(
      torch::Tensor logits, torch::Tensor part, int64_t num_rows, int64_t vocab,
      int64_t first_id, std::optional<torch::Tensor> token_map);
  rocm_ops.def(
      "inkling2_dspark_argmax_partial(Tensor logits, Tensor! part, int "
      "num_rows, int vocab, int first_id, Tensor? token_map=None) -> ()");
  rocm_ops.impl("inkling2_dspark_argmax_partial", torch::kCUDA,
                &inkling2_dspark_argmax_partial_v2);
  rocm_ops.def(
      "inkling2_dspark_prepare_inputs(Tensor! input_ids, Tensor! positions, "
      "Tensor! is_padding, Tensor! query_start_loc, Tensor! seq_lens, "
      "Tensor! query_slot_mapping, Tensor! context_positions, Tensor! "
      "context_slot_mapping, Tensor! sample_indices, Tensor! sample_pos, "
      "Tensor! sample_idx_mapping, Tensor! out_temperature, Tensor! "
      "out_seeds, Tensor target_positions, Tensor target_query_start_loc, "
      "Tensor idx_mapping, Tensor last_sampled, Tensor next_prefill_tokens, "
      "Tensor num_sampled, Tensor num_rejected, Tensor temperature, Tensor "
      "seeds, Tensor block_table, int block_size, int "
      "parallel_drafting_token_id, int num_query_per_req, int "
      "num_speculative_steps, int max_num_reqs, int max_num_tokens, int "
      "max_model_len, int num_reqs, int max_tokens_per_req, bool "
      "sample_from_anchor) -> ()");
  rocm_ops.impl("inkling2_dspark_prepare_inputs", torch::kCUDA,
                &inkling2_dspark_prepare_inputs);

  // W4A4 MXFP4 dense (non-MoE) GEMM kernel for RDNA2 (gfx1030).
  // Used for MXFP4 attention and shared experts.
  rocm_ops.def(
      "mxfp4_gemm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, "
      "int size_m, int size_n, int size_k) -> ()");
  rocm_ops.impl("mxfp4_gemm_rdna2", torch::kCUDA, &mxfp4_gemm_rdna2);

  // W8A16-FP8 (FP8 weight + fp16 act) fused MoE kernel for RDNA2.
  // Disabled 2026-08-05: moe_w8a16_fp8_rdna2.cu excluded from gfx1030 build
  // (namespace parser error). MoE experts fall back to existing
  // CompressedTensorsWNA16MoEMethod (INT4) or scaled_mm dispatch.
  // rocm_ops.def(
  //     "moe_w8a16_fp8_gemm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
  //     "Tensor(a) b_scales, Tensor b_qzeros, Tensor(a) topk_weights, "
  //     "Tensor sorted_token_ids, Tensor expert_ids, "
  //     "Tensor num_tokens_post_padded, "
  //     "int top_k, int block_size_m, bool mul_topk_weight, "
  //     "int output_topk) -> ()");
  // rocm_ops.impl("moe_w8a16_fp8_gemm_rdna2", torch::kCUDA,
  //               &moe_w8a16_fp8_gemm_rdna2);

  // W8A16-FP8 dense linear kernel for RDNA2 (gfx1030). Per-tile FP8->fp16
  // conversion via constant-memory LUT, then v_dot2_f32_f16. Atomic-add
  // epilogue into a pre-zeroed fp16 output.
  rocm_ops.def(
      "gemm_w8a16_fp8_dense(Tensor a, Tensor b_q_weight, Tensor b_scales, "
      "Tensor(a!) c, int group_size) -> ()");
  rocm_ops.impl("gemm_w8a16_fp8_dense", torch::kCUDA, &gemm_w8a16_fp8_dense);

  // Paged MQA logits for DeepSeek V4 Lightning Indexer (gfx1030).
  // Replaces the AITER-only decode path of rocm_aiter_sparse_attn_indexer.
  rocm_ops.def(
      "paged_mqa_logits_decode_rdna2(Tensor q_fp8, Tensor kv_cache, "
      "Tensor weights, Tensor context_lens, Tensor block_tables, "
      "int max_model_len, bool block_flat=False) -> Tensor");
  rocm_ops.impl("paged_mqa_logits_decode_rdna2", torch::kCUDA,
                &paged_mqa_logits_decode_rdna2);
  // Ragged prefill MQA logits for the same indexer (fused, tiled).
  rocm_ops.def(
      "mqa_logits_prefill_rdna2(Tensor q, Tensor k, Tensor k_scale, "
      "Tensor weights, Tensor ks, Tensor ke) -> Tensor");
  rocm_ops.impl("mqa_logits_prefill_rdna2", torch::kCUDA,
                &mqa_logits_prefill_rdna2);

  // W8A8-FP8 dense linear kernel for RDNA2 (gfx1030). DeepSeek V4 Flash
  // attention / shared experts: FP8 weights + FP8 activations, per-tile
  // FP8->fp16 dequant (no LUT, inline bit-trick), then v_dot2_f32_f16.
  // a_scale: [1] / [M] / [M, K/gs] (per-block-K dynamic act quant).
  // a_scale_K_groups: number of K-blocks in a_scale (1 for per-row/tensor).
  rocm_ops.def(
      "gemm_w8a8_fp8_dense(Tensor a_q, Tensor a_scale, Tensor b_q_weight, "
      "Tensor b_scales, Tensor(a!) c, int group_size, int a_scale_K_groups) -> "
      "()");
  rocm_ops.impl("gemm_w8a8_fp8_dense", torch::kCUDA, &gemm_w8a8_fp8_dense);

  // Sparse MLA decode for DeepSeek V4 (gfx1030). Replaces the Triton
  // _sparse_attn_decode_ragged_kernel path on gfx1030 (the AITER MLA
  // path is CDNA-only and does not run on gfx1030). 1 CTA per query,
  // 32 threads (wave32), 2 heads per thread; online softmax with
  // full acc_nope/acc_rope state in registers. FP8 (E4M3 OCP) K_nope
  // with E8M0 block scales, bf16 K_rope. q/out may be fp16 (gfx1030)
  // or bf16 (RDNA3+). Gated by VLLM_USE_RDNA2_MLA=1 and on_gfx10x().
  rocm_ops.def(
      "sparse_mla_decode_rdna2(Tensor q, Tensor main_cache, "
      "Tensor main_indices, Tensor main_indptr, "
      "Tensor extra_cache, Tensor extra_indices, Tensor extra_indptr, "
      "int main_block_size, int main_num_rows, "
      "int extra_block_size, int extra_num_rows, float scale, "
      "Tensor attn_sink, Tensor(a!) out) -> ()");
  rocm_ops.impl("sparse_mla_decode_rdna2", torch::kCUDA,
                &sparse_mla_decode_rdna2);

  // Sparse MLA prefill for DeepSeek V4 (gfx1030). Replaces the Triton
  // `_sparse_attn_prefill_ragged_kernel` path on gfx1030. Same
  // online-softmax structure as sparse_mla_decode_rdna2 but kv rows are
  // plain fp16/bf16 (no fp8 slots, no E8M0 scales). q/out may be fp16
  // (gfx1030) or bf16 (RDNA3+). Gated by VLLM_USE_RDNA2_MLA=1 and
  // on_gfx10x().
  rocm_ops.def(
      "sparse_mla_prefill_rdna2(Tensor q, Tensor kv, "
      "Tensor indices, Tensor indptr, int num_kv, float scale, "
      "Tensor attn_sink, Tensor(a!) out) -> ()");
  rocm_ops.impl("sparse_mla_prefill_rdna2", torch::kCUDA,
                &sparse_mla_prefill_rdna2);

  // DeepSeek-V4 q-norm + RoPE + fp8_ds_mla KV insert for RDNA
  // (csrc/rocm/rdna/dsv4/kv_insert.cu). RDNA counterpart of
  // _C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert that accepts fp16
  // as well as bf16 q/kv; writes the same V4 cache row (RoPE dims as bf16).
  rocm_ops.def(
      "dsv4_qnorm_rope_kv_insert_rdna(Tensor q_in, Tensor kv, "
      "Tensor(a!) k_cache, Tensor slot_mapping, Tensor position_ids, "
      "Tensor cos_sin_cache, int q_head_padded, float eps, "
      "int cache_block_size, bool apply_q_norm=True, "
      "bool apply_q_rope=True) -> Tensor");
  rocm_ops.impl("dsv4_qnorm_rope_kv_insert_rdna", torch::kCUDA,
                &dsv4_qnorm_rope_kv_insert_rdna);

  // DeepSeek-V4 mHC pre (everything after the x @ fn^T GEMM) and post for
  // RDNA (csrc/rocm/rdna/dsv4/mhc.cu); replaces the torch reference.
  rocm_ops.def(
      "dsv4_mhc_pre_rdna(Tensor residual, Tensor mixes, Tensor hc_scale, "
      "Tensor hc_base, float rms_eps, float pre_eps, float sinkhorn_eps, "
      "float post_mult, int sinkhorn_repeat) -> Tensor[]");
  rocm_ops.impl("dsv4_mhc_pre_rdna", torch::kCUDA, &dsv4_mhc_pre_rdna);
  rocm_ops.def(
      "dsv4_mhc_post_rdna(Tensor x, Tensor residual, Tensor post, "
      "Tensor comb) -> Tensor");
  rocm_ops.impl("dsv4_mhc_post_rdna", torch::kCUDA, &dsv4_mhc_post_rdna);

  // INT8 per-(token, head) KV-cache writer for RDNA2 (gfx1030).
  // Quantizes fp16 K/V to int8 with per-(token, head) scales and writes
  // them into the interleaved cache layout the RDNA2 FA decode kernel
  // reads (D bytes data + 4 bytes scale per slot, per kv-int8.md wiki
  // contract). Not wired up yet: RDNA_ATTN still rejects quantized KV
  // caches, and fa_rdna2_decode_paged_int8 is not registered.
  rocm_ops.def(
      "reshape_and_cache_int8_rdna2(Tensor key, Tensor value, "
      "Tensor(a!) kv_cache, Tensor slot_mapping) -> ()");
  rocm_ops.impl("reshape_and_cache_int8_rdna2", torch::kCUDA,
                &reshape_and_cache_int8_rdna2);

  rocm_ops.def(
      "reshape_and_cache_int4_fp16_rdna2(Tensor key, Tensor value, "
      "Tensor(a!) cache, Tensor slot_mapping, bool use_rht=True) -> ()",
      {at::Tag::needs_exact_strides});
  rocm_ops.impl("reshape_and_cache_int4_fp16_rdna2", torch::kCUDA,
                &reshape_and_cache_int4_fp16_rdna2);

  rocm_ops.def(
      "reshape_and_cache_int8_fp16_rdna2(Tensor key, Tensor value, "
      "Tensor(a!) cache, Tensor slot_mapping) -> ()",
      {at::Tag::needs_exact_strides});
  rocm_ops.impl("reshape_and_cache_int8_fp16_rdna2", torch::kCUDA,
                &reshape_and_cache_int8_fp16_rdna2);

  // fp16 flash KV writer (5D packed K / 4D unpacked V). Stride-aware
  // for hybrid GDN pages. Replaces Triton reshape_and_cache_flash so
  // FA-RDNA2 KV updates can live inside a FULL CUDA graph.
  rocm_ops.def(
      "reshape_and_cache_flash_rdna2(Tensor key, Tensor value, "
      "Tensor(a!) key_cache, Tensor(a!) value_cache, "
      "Tensor slot_mapping) -> ()",
      {at::Tag::needs_exact_strides});
  rocm_ops.impl("reshape_and_cache_flash_rdna2", torch::kCUDA,
                &reshape_and_cache_flash_rdna2);

  // Qwen4Exp HC prefill HIP (opt-in: VLLM_RDNA_HC_PREFILL_HIP=1).
  // Replaces the Triton _grouped_gemma_rmsnorm_kernel / _hc_silu_kernel /
  // _hc_gate_mix_kernel / _hc_combine_kernel / _hc_combine_norm_kernel
  // on gfx1030. Faithful ports: y = x * rsqrt(ss/N + eps) * (1+w), etc.
  rocm_ops.def(
      "hc_grouped_gemma_rmsnorm_rdna2(Tensor x, Tensor weight, Tensor(a!) y, "
      "int num_groups, float eps) -> ()");
  rocm_ops.impl("hc_grouped_gemma_rmsnorm_rdna2", torch::kCUDA,
                &hc_grouped_gemma_rmsnorm_rdna2);

  rocm_ops.def("hc_silu_rdna2(Tensor x, Tensor(a!) y, int hc_count) -> ()");
  rocm_ops.impl("hc_silu_rdna2", torch::kCUDA, &hc_silu_rdna2);

  rocm_ops.def(
      "hc_gate_mix_rdna2(Tensor x, Tensor gate, Tensor(a!) y, "
      "int hc_count) -> ()");
  rocm_ops.impl("hc_gate_mix_rdna2", torch::kCUDA, &hc_gate_mix_rdna2);

  rocm_ops.def(
      "hc_combine_rdna2(Tensor residual, Tensor block_output, "
      "Tensor injection_logits, Tensor(a!) out, int hc_count) -> ()");
  rocm_ops.impl("hc_combine_rdna2", torch::kCUDA, &hc_combine_rdna2);

  rocm_ops.def(
      "hc_combine_norm_rdna2(Tensor residual, Tensor block_output, "
      "Tensor injection_logits, Tensor norm_weight, Tensor(a!) out, "
      "Tensor(a!) y, int hc_count, float eps) -> ()");
  rocm_ops.impl("hc_combine_norm_rdna2", torch::kCUDA, &hc_combine_norm_rdna2);

  rocm_ops.def(
      "hc_combine_norm_quant_rdna2(Tensor residual, Tensor block_output, "
      "Tensor injection_logits, Tensor norm_weight, Tensor? chan_shift, "
      "Tensor(a!) out, Tensor(a!) y, Tensor(b!) y_i8, Tensor(c!) y_scale, "
      "Tensor(d!) y_base, int hc_count, float eps, bool asym) -> ()");
  rocm_ops.impl("hc_combine_norm_quant_rdna2", torch::kCUDA,
                &hc_combine_norm_quant_rdna2);

  // Qwen4Exp QSA decode HIP (opt-in: VLLM_RDNA_QSA_HIP=1).
  rocm_ops.def(
      "qsa_store_cache_rows_rdna2(Tensor rows, Tensor slots, "
      "Tensor(a!) cache, Tensor page_size, Tensor width) -> ()");
  rocm_ops.impl("qsa_store_cache_rows_rdna2", torch::kCUDA,
                &qsa_store_cache_rows_rdna2);

  rocm_ops.def(
      "qsa_compress_groups_rdna2(Tensor raw_keys, Tensor raw_positions, "
      "Tensor compressor_state_cache, Tensor rope_cache, "
      "Tensor compressor_state_table, Tensor token_to_req, "
      "Tensor query_start_loc, Tensor logical_positions, "
      "Tensor compressed_slots, Tensor(a!) pooled, Tensor(a!) first_positions, "
      "Tensor compress_ratio, Tensor compressor_state_size, Tensor head_dim, "
      "bool load_rope_positions) -> ()");
  rocm_ops.impl("qsa_compress_groups_rdna2", torch::kCUDA,
                &qsa_compress_groups_rdna2);

  rocm_ops.def(
      "qsa_mqa_paged_rdna2(Tensor q, Tensor k_cache, Tensor page_table, "
      "Tensor token_to_req, Tensor query_positions, Tensor sequence_lengths, "
      "int compress_ratio, int num_columns, float score_scale) "
      "-> (Tensor, Tensor)");
  rocm_ops.impl("qsa_mqa_paged_rdna2", torch::kCUDA, &qsa_mqa_paged_rdna2);

  rocm_ops.def(
      "qsa_expand_indices_rdna2(Tensor block_indices, Tensor query_positions, "
      "Tensor sequence_lengths, Tensor token_to_req, int compress_ratio, "
      "int token_topk, Tensor? out, bool canonical_order=False) -> Tensor");
  rocm_ops.impl("qsa_expand_indices_rdna2", torch::kCUDA,
                &qsa_expand_indices_rdna2);

  rocm_ops.def(
      "qsa_sparse_paged_attention_rdna2(Tensor q, Tensor k_cache, "
      "Tensor v_cache, Tensor logical_indices, Tensor block_table, "
      "Tensor token_to_req, Tensor? out) -> Tensor");
  rocm_ops.impl("qsa_sparse_paged_attention_rdna2", torch::kCUDA,
                &qsa_sparse_paged_attention_rdna2);
  rocm_ops.def(
      "qsa_dense_causal_paged_attention_rdna2(Tensor q, Tensor k_cache, "
      "Tensor v_cache, Tensor block_table, Tensor query_start_loc, "
      "Tensor logical_positions, int max_query_len, "
      "Tensor? out=None) -> Tensor");
  rocm_ops.impl("qsa_dense_causal_paged_attention_rdna2", torch::kCUDA,
                &qsa_dense_causal_paged_attention_rdna2);

  // Packed INT4 + FP16 block-scale main KV cache. The scale views alias the
  // tail of the same physical records as the payload views.
  rocm_ops.def(
      "qsa_sparse_paged_attention_int4_rdna2(Tensor q, Tensor k_cache, "
      "Tensor v_cache, Tensor k_scale, Tensor v_scale, "
      "Tensor logical_indices, Tensor block_table, "
      "Tensor token_to_req, Tensor? out, bool use_rht=True) -> Tensor");
  rocm_ops.impl("qsa_sparse_paged_attention_int4_rdna2", torch::kCUDA,
                &qsa_sparse_paged_attention_int4_rdna2);

  rocm_ops.def(
      "qsa_sparse_paged_attention_int8_rdna2(Tensor q, Tensor k_cache, "
      "Tensor v_cache, Tensor k_scale, Tensor v_scale, "
      "Tensor logical_indices, Tensor block_table, "
      "Tensor token_to_req, Tensor? out) -> Tensor");
  rocm_ops.impl("qsa_sparse_paged_attention_int8_rdna2", torch::kCUDA,
                &qsa_sparse_paged_attention_int8_rdna2);

  // Host-authoritative QSA KV streaming (csrc/rocm/qsa_kvstream_rdna2.cu).
  rocm_ops.def(
      "alloc_mapped_host_kv_rdna2(int nbytes, int headroom_bytes) -> Tensor");
  rocm_ops.impl("alloc_mapped_host_kv_rdna2", &alloc_mapped_host_kv_rdna2);

  rocm_ops.def(
      "map_fd_host_kv_rdna2(int fd, int nbytes, int headroom_bytes, "
      "bool zero_init) -> Tensor");
  rocm_ops.impl("map_fd_host_kv_rdna2", &map_fd_host_kv_rdna2);

  rocm_ops.def(
      "qsa_kv_store_streamed_int4_rdna2(Tensor key, Tensor value, "
      "Tensor(a!) host_mirror, Tensor(b!) vram_cache, Tensor slot_mapping, "
      "Tensor map_table, int page_size, int mode, bool use_rht=True) -> ()");
  rocm_ops.impl("qsa_kv_store_streamed_int4_rdna2", torch::kCUDA,
                &qsa_kv_store_streamed_int4_rdna2);

  rocm_ops.def(
      "qsa_kv_store_streamed_fp16_rdna2(Tensor key, Tensor value, "
      "Tensor(a!) host_mirror, Tensor(b!) vram_cache, Tensor slot_mapping, "
      "Tensor map_table, int page_size, int mode) -> ()");
  rocm_ops.impl("qsa_kv_store_streamed_fp16_rdna2", torch::kCUDA,
                &qsa_kv_store_streamed_fp16_rdna2);

  rocm_ops.def(
      "qsa_kv_resolve_raw_rdna2(Tensor(a!) sel, Tensor nsel, Tensor(b!) res, "
      "Tensor(c!) slot_block, Tensor(d!) slot_state, Tensor(e!) ctl, "
      "Tensor host_mirror, Tensor(f!) vram_ring, Tensor(g!) miss_block, "
      "Tensor(h!) miss_slot) -> ()");
  rocm_ops.impl("qsa_kv_resolve_raw_rdna2", torch::kCUDA,
                &qsa_kv_resolve_raw_rdna2);

  rocm_ops.def(
      "qsa_kv_resolve_indices_rdna2(Tensor logical_indices, Tensor "
      "block_table, "
      "Tensor token_to_req, Tensor(a!) res, Tensor(b!) slot_block, "
      "Tensor(c!) slot_state, Tensor(d!) ctl, Tensor host_mirror, "
      "Tensor(e!) vram_ring, Tensor(f!) miss_block, Tensor(g!) miss_slot, "
      "Tensor(h!) out_ring_indices, int page_size) -> ()");
  rocm_ops.impl("qsa_kv_resolve_indices_rdna2", torch::kCUDA,
                &qsa_kv_resolve_indices_rdna2);

  rocm_ops.def(
      "qsa_kv_stage_copy_rdna2(Tensor host_mirror, Tensor(a!) vram_stage, "
      "Tensor active_hma_blocks, int num_active, int hma_block_bytes) -> ()");
  rocm_ops.impl("qsa_kv_stage_copy_rdna2", torch::kCUDA,
                &qsa_kv_stage_copy_rdna2);

  // QSA metadata builder (HIP port of common/qsa_cache.py's
  // _build_qsa_metadata_kernel); runs on gfx10x instead of the Triton builder.
  rocm_ops.def(
      "build_qsa_metadata_rdna2(Tensor query_start_loc, Tensor seq_lens, "
      "Tensor common_slot_mapping, Tensor block_table, "
      "Tensor(a!) token_to_req, Tensor(b!) logical_positions, "
      "Tensor(c!) visible_blocks, Tensor(d!) slot_mapping, "
      "Tensor? k_work_metadata, int num_reqs, int num_mapped_tokens, "
      "int num_tokens, int max_num_work, int num_search_steps, "
      "int work_search_steps, int request_scan_size, int storage_block_size, "
      "int compress_ratio, int circular_buffer_size) -> ()");
  rocm_ops.impl("build_qsa_metadata_rdna2", torch::kCUDA,
                &build_qsa_metadata_rdna2);

  // Vision-tower bilinear position-embedding interpolation (HIP port of
  // qwen3_vl.py::_bilinear_pos_embed_kernel); runs on gfx10x instead of the
  // Triton kernel.
  rocm_ops.def(
      "bilinear_pos_embed_rdna2(Tensor embed_weight, Tensor(a!) out, int H, "
      "int W, float h_scale, float w_scale, int num_grid, int m_size) "
      "-> Tensor");
  rocm_ops.impl("bilinear_pos_embed_rdna2", torch::kCUDA,
                &bilinear_pos_embed_rdna2);

  // Qwen3-VL / Qwen4 ViT NeoX RoPE and varlen attention
  // (csrc/rocm/qwen_vit_rdna2.cu).
  rocm_ops.def(
      "qwen_vit_rope_qk_rdna2(Tensor! qkv, Tensor cos, Tensor sin) -> ()");
  rocm_ops.impl("qwen_vit_rope_qk_rdna2", torch::kCUDA,
                &qwen_vit_rope_qk_rdna2);
  rocm_ops.def(
      "qwen_vit_attention_rdna2(Tensor qkv, Tensor cu_seqlens, Tensor! out, "
      "float scale) -> ()");
  rocm_ops.impl("qwen_vit_attention_rdna2", torch::kCUDA,
                &qwen_vit_attention_rdna2);

  // Inkling-2-Mini vision encoder (csrc/rocm/inkling2_vit_rdna2.cu).
  rocm_ops.def(
      "inkling2_vit_gather_patches(Tensor raw, Tensor! out, int mode) -> ()");
  rocm_ops.impl("inkling2_vit_gather_patches", torch::kCUDA,
                &inkling2_vit_gather_patches);
  rocm_ops.def(
      "inkling2_vit_gemm(Tensor a, Tensor w, Tensor! out, Tensor? bias, "
      "int epilogue) -> ()");
  rocm_ops.impl("inkling2_vit_gemm", torch::kCUDA, &inkling2_vit_gemm);
  rocm_ops.def(
      "inkling2_vit_gemm_residual(Tensor a, Tensor w, Tensor bias, "
      "Tensor gamma, Tensor! res) -> ()");
  rocm_ops.impl("inkling2_vit_gemm_residual", torch::kCUDA,
                &inkling2_vit_gemm_residual);
  rocm_ops.def(
      "inkling2_vit_embed(Tensor emb, Tensor pos, Tensor cls, Tensor ln_w, "
      "Tensor ln_b, Tensor meta, Tensor! h, float eps) -> ()");
  rocm_ops.impl("inkling2_vit_embed", torch::kCUDA, &inkling2_vit_embed);
  rocm_ops.def(
      "inkling2_vit_layernorm(Tensor h, Tensor w, Tensor b, Tensor! out, "
      "float eps) -> ()");
  rocm_ops.impl("inkling2_vit_layernorm", torch::kCUDA,
                &inkling2_vit_layernorm);
  rocm_ops.def(
      "inkling2_vit_rope_tables(Tensor meta, Tensor inv_freq, Tensor! cs) "
      "-> ()");
  rocm_ops.impl("inkling2_vit_rope_tables", torch::kCUDA,
                &inkling2_vit_rope_tables);
  rocm_ops.def("inkling2_vit_rope_qk(Tensor! qkv, Tensor cs) -> ()");
  rocm_ops.impl("inkling2_vit_rope_qk", torch::kCUDA, &inkling2_vit_rope_qk);
  rocm_ops.def(
      "inkling2_vit_attention(Tensor qkv, Tensor! out, Tensor meta, "
      "Tensor blk_prefix, int num_qblocks) -> ()");
  rocm_ops.impl("inkling2_vit_attention", torch::kCUDA,
                &inkling2_vit_attention);
  rocm_ops.def("inkling2_vit_pool(Tensor h, Tensor meta, Tensor! out) -> ()");
  rocm_ops.impl("inkling2_vit_pool", torch::kCUDA, &inkling2_vit_pool);

  // Inkling-2-Mini dense linears (csrc/rocm/inkling2_linear_rdna2.cu).
  rocm_ops.def(
      "inkling2_linear_grouped(Tensor[] xs, Tensor w, Tensor(a!)[] outs, "
      "int[] seg_x, int[] seg_n, int[] seg_act, float[] seg_p, "
      "int[] seg_valid, int variant=-1) -> ()");
  rocm_ops.impl("inkling2_linear_grouped", torch::kCUDA,
                &inkling2_linear_grouped);
  rocm_ops.def(
      "inkling2_linear_f32w(Tensor[] xs, Tensor w, Tensor(a!)[] outs, "
      "int[] seg_x, int[] seg_n, int[] seg_act, int variant=-1) -> ()");
  rocm_ops.impl("inkling2_linear_f32w", torch::kCUDA, &inkling2_linear_f32w);
  rocm_ops.def(
      "inkling2_linear_lm_head(Tensor x, Tensor w, Tensor!? logits, "
      "Tensor!? part_val, Tensor!? part_idx, float softcap, int n_valid, "
      "int col_base, int variant=-1) -> ()");
  rocm_ops.impl("inkling2_linear_lm_head", torch::kCUDA,
                &inkling2_linear_lm_head);
  rocm_ops.def(
      "inkling2_linear_argmax_partial(Tensor logits, Tensor! part_val, "
      "Tensor! part_idx, int n, int col_base) -> ()");
  rocm_ops.impl("inkling2_linear_argmax_partial", torch::kCUDA,
                &inkling2_linear_argmax_partial);
  rocm_ops.def(
      "inkling2_linear_argmax_reduce(Tensor part_val, Tensor part_idx, "
      "Tensor! out) -> ()");
  rocm_ops.impl("inkling2_linear_argmax_reduce", torch::kCUDA,
                &inkling2_linear_argmax_reduce);

  // Inkling-2-Mini glue kernels (csrc/rocm/inkling2_glue_rdna2.cu).
  void inkling2_glue_attn_res_dual(
      const at::Tensor&, int64_t, const at::Tensor&,
      const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
      const std::optional<at::Tensor>&, const at::Tensor&,
      const std::optional<at::Tensor>&, const at::Tensor&,
      const std::optional<at::Tensor>&, double, double);
  void inkling2_glue_attn_res_sconv(
      const at::Tensor&, int64_t, const std::optional<at::Tensor>&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, int64_t, int64_t, int64_t, bool,
      const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
      const std::optional<at::Tensor>&, const at::Tensor&,
      const std::optional<at::Tensor>&, const at::Tensor&,
      const std::optional<at::Tensor>&, double, double);
  void inkling2_glue_loopcd_blend(
      const at::Tensor&, const std::optional<at::Tensor>&, const at::Tensor&,
      const at::Tensor&, const std::optional<at::Tensor>&,
      const std::optional<at::Tensor>&, const at::Tensor&,
      const std::optional<at::Tensor>&);
  void inkling2_glue_loopcd_readout(
      const at::Tensor&, int64_t, const at::Tensor&,
      const std::optional<at::Tensor>&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const std::optional<at::Tensor>&, double, double);
  void inkling2_loopcd_prepare_hidden(
      const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t);
  void inkling2_loopcd_logits(const at::Tensor&, const at::Tensor&,
                              const at::Tensor&, const at::Tensor&,
                              const at::Tensor&, const at::Tensor&);
  rocm_ops.def(
      "inkling2_glue_attn_res(Tensor! blocks, int n_blocks, Tensor x0, "
      "Tensor? x1, Tensor!? partial_out, Tensor? append, Tensor query, "
      "Tensor? norm_w, Tensor! out, float eps, float norm_eps) -> ()");
  rocm_ops.impl("inkling2_glue_attn_res", torch::kCUDA,
                &inkling2_glue_attn_res);
  rocm_ops.def(
      "inkling2_glue_attn_res_dual(Tensor! blocks, int n_blocks, Tensor x0, "
      "Tensor? x1, Tensor!? partial_out, Tensor? append, Tensor query, "
      "Tensor? norm_w, Tensor! out, Tensor!? norm_out2, float eps, "
      "float norm_eps) -> ()");
  rocm_ops.impl("inkling2_glue_attn_res_dual", torch::kCUDA,
                &inkling2_glue_attn_res_dual);
  rocm_ops.def(
      "inkling2_glue_attn_res_sconv(Tensor! blocks, int n_blocks, Tensor? x0, "
      "Tensor conv_x, Tensor conv_w, Tensor! conv_cache, Tensor block_table, "
      "Tensor seq_idx, Tensor query_start_loc, Tensor seq_lens, "
      "int stream_offset, int num_kv_heads, int block_size, bool write_state, "
      "Tensor!? sconv_out, Tensor!? partial_out, Tensor? append, Tensor query, "
      "Tensor? norm_w, Tensor! out, Tensor!? norm_out2, float eps, "
      "float norm_eps) -> ()");
  rocm_ops.impl("inkling2_glue_attn_res_sconv", torch::kCUDA,
                &inkling2_glue_attn_res_sconv);
  // Inkling-2-Mini attention-chain node fusions
  // (csrc/rocm/inkling2_fuse_attn_rdna2.cu).
  rocm_ops.def(
      "inkling2_fuse_attn_res_conv(Tensor! blocks, int n_blocks, Tensor? x0, "
      "Tensor conv_x, Tensor conv_w, Tensor! conv_cache, Tensor block_table, "
      "Tensor seq_idx, Tensor query_start_loc, Tensor seq_lens, "
      "int stream_offset, int num_kv_heads, int block_size, Tensor!? x1_out, "
      "Tensor!? partial_out, Tensor? append, Tensor query, Tensor? norm_w, "
      "Tensor! out, float eps, float norm_eps) -> ()");
  rocm_ops.impl("inkling2_fuse_attn_res_conv", torch::kCUDA,
                &inkling2_fuse_attn_res_conv);
  rocm_ops.def(
      "inkling2_fuse_msgs_fill(Tensor blocks, int n_blocks, Tensor x0, "
      "Tensor x1, Tensor queries, Tensor! out, float eps) -> ()");
  rocm_ops.impl("inkling2_fuse_msgs_fill", torch::kCUDA,
                &inkling2_fuse_msgs_fill);
  rocm_ops.def(
      "inkling2_glue_msg_gate_down(Tensor h, Tensor m, Tensor wd, "
      "Tensor! d, float eps) -> ()");
  rocm_ops.impl("inkling2_glue_msg_gate_down", torch::kCUDA,
                &inkling2_glue_msg_gate_down);
  rocm_ops.def(
      "inkling2_glue_msg_gate_mix(Tensor h, Tensor m, Tensor d, Tensor wf, "
      "Tensor wg, Tensor? norm_w, Tensor! out, Tensor!? scratch, "
      "Tensor!? partials, Tensor!? counters, float norm_eps) -> ()");
  rocm_ops.impl("inkling2_glue_msg_gate_mix", torch::kCUDA,
                &inkling2_glue_msg_gate_mix);
  rocm_ops.def(
      "inkling2_glue_msg_gate_down_mix(Tensor h, Tensor m, Tensor wd, "
      "Tensor! d, Tensor wf, Tensor wg, Tensor? norm_w, Tensor! out, "
      "Tensor!? scratch, Tensor!? partials, Tensor!? counters, float eps, "
      "float norm_eps) -> ()");
  rocm_ops.impl("inkling2_glue_msg_gate_down_mix", torch::kCUDA,
                &inkling2_glue_msg_gate_down_mix);
  rocm_ops.def(
      "inkling2_glue_rms_norm(Tensor x, Tensor? x1, Tensor? weight, "
      "Tensor! out, Tensor!? sum_out, float eps, bool round_fp16) -> ()");
  rocm_ops.impl("inkling2_glue_rms_norm", torch::kCUDA,
                &inkling2_glue_rms_norm);
  rocm_ops.def(
      "inkling2_glue_embed_norm(Tensor ids, Tensor table, Tensor weight, "
      "Tensor! out, float eps) -> ()");
  rocm_ops.impl("inkling2_glue_embed_norm", torch::kCUDA,
                &inkling2_glue_embed_norm);
  rocm_ops.def(
      "inkling2_glue_embed_lookup(Tensor ids, Tensor table, Tensor! out, "
      "int vocab_first, int vocab_total) -> ()");
  rocm_ops.impl("inkling2_glue_embed_lookup", torch::kCUDA,
                &inkling2_glue_embed_lookup);
  rocm_ops.def(
      "inkling2_glue_moe_route(Tensor x, Tensor gate_w, Tensor bias, "
      "Tensor! logits, Tensor! topk_weights, Tensor! topk_ids, "
      "Tensor! sorted_ids, Tensor! expert_ids, Tensor! post_pad, "
      "Tensor! counters, Tensor!? zero1, Tensor!? zero2, "
      "int block_size_m, float route_scale) -> ()");
  rocm_ops.impl("inkling2_glue_moe_route", torch::kCUDA,
                &inkling2_glue_moe_route);
  rocm_ops.def(
      "inkling2_glue_swiglu(Tensor gate_up, Tensor! out, float gate_cap, "
      "float up_cap) -> ()");
  rocm_ops.impl("inkling2_glue_swiglu", torch::kCUDA, &inkling2_glue_swiglu);
  rocm_ops.def("inkling2_glue_copy_states(Tensor src, Tensor! dst) -> ()");
  rocm_ops.impl("inkling2_glue_copy_states", torch::kCUDA,
                &inkling2_glue_copy_states);
  rocm_ops.def(
      "inkling2_glue_loopcd_blend(Tensor! x0, Tensor!? x1, Tensor prev_x0, "
      "Tensor prev_x1, Tensor!? blk, Tensor? prev_blk, Tensor omega, "
      "Tensor? omega_blk) -> ()");
  rocm_ops.impl("inkling2_glue_loopcd_blend", torch::kCUDA,
                &inkling2_glue_loopcd_blend);
  rocm_ops.def(
      "inkling2_glue_loopcd_readout(Tensor blocks, int n_blocks, Tensor x0, "
      "Tensor? x1, Tensor query, Tensor norm_w, Tensor! out, "
      "Tensor? gate_flag, float eps, float norm_eps) -> ()");
  rocm_ops.impl("inkling2_glue_loopcd_readout", torch::kCUDA,
                &inkling2_glue_loopcd_readout);
  rocm_ops.def(
      "inkling2_loopcd_prepare_hidden(Tensor! omega_out, Tensor! "
      "omega_blk_out, "
      "Tensor idx_mapping, Tensor query_start_loc, Tensor seq_lens, "
      "Tensor prefill_len, Tensor req_alpha, Tensor req_mode, "
      "Tensor req_blend_blk, int num_tokens_padded) -> ()");
  rocm_ops.impl("inkling2_loopcd_prepare_hidden", torch::kCUDA,
                &inkling2_loopcd_prepare_hidden);
  rocm_ops.def(
      "inkling2_loopcd_logits(Tensor! z_final, Tensor z_first, Tensor omega, "
      "Tensor log_beta, Tensor adaptive, Tensor! stats_scratch) -> ()");
  rocm_ops.impl("inkling2_loopcd_logits", torch::kCUDA,
                &inkling2_loopcd_logits);

  // Qwen4Exp PLE dilated short-conv HIP (opt-in: VLLM_RDNA_PLE_CONV_HIP=1).
  rocm_ops.def(
      "ple_short_conv_decode_rdna2(Tensor x, Tensor(a!) conv_state, "
      "Tensor weight, Tensor? bias, Tensor(a!) out, Tensor state_idx, "
      "Tensor? has_init, int dilation, int state_len, bool silu, "
      "int null_block) -> ()");
  rocm_ops.impl("ple_short_conv_decode_rdna2", torch::kCUDA,
                &ple_short_conv_decode_rdna2);

  rocm_ops.def(
      "ple_short_conv_prefill_rdna2(Tensor x_packed, Tensor init_state, "
      "Tensor weight, Tensor? bias, Tensor(a!) out, Tensor lengths, "
      "Tensor? valid_state, int dilation, int state_len, bool silu) -> ()");
  rocm_ops.impl("ple_short_conv_prefill_rdna2", torch::kCUDA,
                &ple_short_conv_prefill_rdna2);

  rocm_ops.def(
      "ple_ngram_ids_rdna2(Tensor input_ids, Tensor query_start_loc, "
      "Tensor ngram_context, Tensor layer_multipliers, "
      "Tensor ngram_heads_vocab_sizes, Tensor ngram_heads_offsets, "
      "Tensor(a!) output, int eos_token_id, int heads_per_ngram) -> ()");
  rocm_ops.impl("ple_ngram_ids_rdna2", torch::kCUDA, &ple_ngram_ids_rdna2);

  rocm_ops.def(
      "ple_gate_rdna2(Tensor key, Tensor value, Tensor hidden, "
      "Tensor norm_key_w, Tensor norm_query_w, Tensor norm_conv_w, "
      "Tensor(a!) gated, Tensor(b!) normed, float eps) -> ()");
  rocm_ops.impl("ple_gate_rdna2", torch::kCUDA, &ple_gate_rdna2);

  rocm_ops.def(
      "ple_conv_rdna2(Tensor inputs, Tensor(a!) residual, "
      "Tensor(b!) conv_state, Tensor conv_weights, Tensor state_indices, "
      "Tensor? outer_residual, Tensor? query_start_loc, "
      "Tensor? num_accepted_tokens, Tensor? has_initial_states, "
      "Tensor? token_indices, int mode_id, int dilation, int spec_query_len, "
      "int null_state_id) -> ()");
  rocm_ops.impl("ple_conv_rdna2", torch::kCUDA, &ple_conv_rdna2);

  // v1 worker per-step index/arithmetic kernels (HIP ports of
  // _gather_block_tables_kernel, _compute_slot_mappings_kernel,
  // _apply_write_kernel x2, _zero_kv_blocks_kernel).
  rocm_ops.def(
      "gather_block_tables_rdna2(Tensor batch_idx_to_req_idx, "
      "Tensor src_block_table_ptrs, Tensor dst_block_table_ptrs, "
      "Tensor block_table_strides, Tensor num_blocks_ptr, "
      "int num_blocks_stride, int num_reqs, int num_reqs_padded, "
      "Tensor num_computed_tokens, Tensor sliding_window_reach, "
      "Tensor block_sizes, bool mask_sliding_window) -> ()");
  rocm_ops.impl("gather_block_tables_rdna2", torch::kCUDA,
                &gather_block_tables_rdna2);

  rocm_ops.def(
      "compute_slot_mappings_rdna2(int max_num_tokens, Tensor idx_mapping, "
      "Tensor query_start_loc, Tensor pos, Tensor block_table_ptrs, "
      "Tensor block_table_strides, Tensor block_sizes, "
      "Tensor slot_mapping_enabled, "
      "Tensor dcp_sharded, Tensor(a!) slot_mappings, "
      "int slot_mappings_stride, int cp_rank, int cp_size, int cp_interleave, "
      "int pad_id) -> ()");
  rocm_ops.impl("compute_slot_mappings_rdna2", torch::kCUDA,
                &compute_slot_mappings_rdna2);

  rocm_ops.def(
      "apply_write_rdna2(Tensor(a!) out, int out_stride, "
      "Tensor write_indices, Tensor write_starts, Tensor write_contents, "
      "Tensor write_cu_lens) -> ()");
  rocm_ops.impl("apply_write_rdna2", torch::kCUDA, &apply_write_rdna2);

  rocm_ops.def(
      "fused_apply_write_rdna2(Tensor output_ptrs, Tensor output_strides, "
      "Tensor write_indices, Tensor write_starts, Tensor write_contents, "
      "Tensor write_cu_lens, Tensor write_group_ids) -> ()");
  rocm_ops.impl("fused_apply_write_rdna2", torch::kCUDA,
                &fused_apply_write_rdna2);

  rocm_ops.def(
      "zero_kv_blocks_rdna2(Tensor seg_addrs, Tensor seg_block_strides, "
      "Tensor seg_page_sizes, Tensor block_ids, int chunk_size, "
      "int max_chunks) -> ()");
  rocm_ops.impl("zero_kv_blocks_rdna2", torch::kCUDA, &zero_kv_blocks_rdna2);

  // Unquantized (fp16) MoE for gfx10x: the two fused_moe_kernel stages of the
  // unquantized path, without token sorting or an activation/moe_sum kernel.
  rocm_ops.def(
      "moe_gate_up_silu_unquantized_rdna2(Tensor x, Tensor w13, "
      "Tensor topk_ids, Tensor? expert_map, Tensor(a!) act, int topk, int N, "
      "int K) -> ()");
  rocm_ops.impl("moe_gate_up_silu_unquantized_rdna2", torch::kCUDA,
                &moe_gate_up_silu_unquantized_rdna2);

  rocm_ops.def(
      "moe_down_unquantized_rdna2(Tensor act, Tensor w2, Tensor topk_ids, "
      "Tensor? expert_map, Tensor topk_weights, bool mul_topk_weight, "
      "Tensor(b!) out, int topk, int N, int K) -> ()");
  rocm_ops.impl("moe_down_unquantized_rdna2", torch::kCUDA,
                &moe_down_unquantized_rdna2);
  rocm_ops.def(
      "moe_gemm_unquantized_prefill_rdna2(Tensor x, Tensor w, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, Tensor! out, int num_pairs, "
      "int input_div_topk, bool mul_topk_weight, Tensor topk_weights) -> ()");
  rocm_ops.impl("moe_gemm_unquantized_prefill_rdna2", torch::kCUDA,
                &moe_gemm_unquantized_prefill_rdna2);

  // v1 worker input-batch kernels (HIP ports of the input_batch.py Triton
  // kernels).
  rocm_ops.def(
      "prepare_prefill_inputs_rdna2(Tensor(a!) input_ids, "
      "Tensor(b!) next_prefill_tokens, int next_prefill_tokens_stride, "
      "int num_lookahead, Tensor idx_mapping, Tensor query_start_loc, "
      "Tensor all_token_ids, int all_token_ids_stride, Tensor prefill_len, "
      "Tensor num_computed_tokens) -> ()");
  rocm_ops.impl("prepare_prefill_inputs_rdna2", torch::kCUDA,
                &prepare_prefill_inputs_rdna2);

  rocm_ops.def(
      "prepare_pos_seq_lens_rdna2(Tensor(a!) pos, Tensor(b!) seq_lens, "
      "Tensor idx_mapping, Tensor query_start_loc, "
      "Tensor num_computed_tokens, int max_num_reqs) -> ()");
  rocm_ops.impl("prepare_pos_seq_lens_rdna2", torch::kCUDA,
                &prepare_pos_seq_lens_rdna2);

  rocm_ops.def(
      "combine_sampled_and_draft_tokens_rdna2(Tensor(a!) input_ids, "
      "Tensor idx_mapping, Tensor last_sampled_tokens, "
      "Tensor query_start_loc, Tensor seq_lens, Tensor prefill_len, "
      "Tensor draft_tokens, int draft_tokens_stride, Tensor cu_num_logits, "
      "Tensor(b!) logits_indices, int num_new_sampled_tokens) -> ()");
  rocm_ops.impl("combine_sampled_and_draft_tokens_rdna2", torch::kCUDA,
                &combine_sampled_and_draft_tokens_rdna2);

  rocm_ops.def(
      "get_num_sampled_and_rejected_rdna2(Tensor(a!) num_sampled, "
      "Tensor(b!) num_rejected, Tensor seq_lens, Tensor cu_num_logits, "
      "Tensor idx_mapping, Tensor prefill_len) -> ()");
  rocm_ops.impl("get_num_sampled_and_rejected_rdna2", torch::kCUDA,
                &get_num_sampled_and_rejected_rdna2);

  rocm_ops.def(
      "post_update_rdna2(Tensor idx_mapping, Tensor(a!) num_computed_tokens, "
      "Tensor(b!) last_sampled_tokens, Tensor? output_bin_counts, "
      "int output_bin_counts_stride, Tensor sampled_tokens, "
      "int sampled_tokens_stride, Tensor num_sampled, Tensor num_rejected, "
      "Tensor? query_start_loc, Tensor(c!) all_token_ids, "
      "int all_token_ids_stride, Tensor(d!) total_len, Tensor? draft_tokens, "
      "Tensor(e!)? draft_tokens_out, int num_draft_tokens) -> ()");
  rocm_ops.impl("post_update_rdna2", torch::kCUDA, &post_update_rdna2);

  rocm_ops.def(
      "expand_idx_mapping_rdna2(Tensor idx_mapping, "
      "Tensor(a!) expanded_idx_mapping, Tensor(b!) expanded_local_pos, "
      "Tensor cu_num_logits) -> ()");
  rocm_ops.impl("expand_idx_mapping_rdna2", torch::kCUDA,
                &expand_idx_mapping_rdna2);

  // Speculative-decoding kernels (HIP ports of spec_decode/autoregressive/
  // speculator.py, spec_decode/rejection_sampler.py and
  // spec_decode/rejection_sampler_utils.py Triton kernels).
  rocm_ops.def(
      "spec_prepare_prefill_inputs_rdna2(Tensor(a!) last_token_indices, "
      "Tensor(b!) draft_current_step, Tensor(c!) draft_input_ids, "
      "Tensor(d!) draft_positions, Tensor(e!) draft_query_start_loc, "
      "Tensor(f!) draft_seq_lens, Tensor target_input_ids, "
      "Tensor target_positions, Tensor idx_mapping, Tensor last_sampled, "
      "Tensor next_prefill_tokens, Tensor num_sampled, Tensor num_rejected, "
      "Tensor query_start_loc, Tensor seq_lens, int max_num_reqs) -> ()");
  rocm_ops.impl("spec_prepare_prefill_inputs_rdna2", torch::kCUDA,
                &spec_prepare_prefill_inputs_rdna2);

  rocm_ops.def(
      "spec_prepare_decode_inputs_rdna2(Tensor draft_tokens, "
      "Tensor target_seq_lens, Tensor num_rejected, Tensor(a!) input_ids, "
      "Tensor(b!) positions, Tensor(c!) sample_src_positions, "
      "Tensor(d!) query_start_loc, Tensor(e!) seq_lens, int max_model_len, "
      "int max_num_reqs, bool advance_draft_positions) -> ()");
  rocm_ops.impl("spec_prepare_decode_inputs_rdna2", torch::kCUDA,
                &spec_prepare_decode_inputs_rdna2);

  rocm_ops.def(
      "spec_update_draft_inputs_rdna2(Tensor(a!) output_draft_tokens, "
      "Tensor(b!) next_input_hidden_states, Tensor(c!) input_ids, "
      "Tensor(d!) positions, Tensor(e!) sample_src_positions, "
      "Tensor(f!) seq_lens, Tensor draft_tokens, Tensor current_draft_step, "
      "Tensor hidden_states, int hidden_size, Tensor max_model_len, "
      "int num_speculative_steps, bool advance_draft_positions) -> ()");
  rocm_ops.impl("spec_update_draft_inputs_rdna2", torch::kCUDA,
                &spec_update_draft_inputs_rdna2);

  rocm_ops.def(
      "spec_gather_draft_sampled_rdna2(Tensor(a!) draft_sampled, "
      "Tensor(b!) pos, Tensor input_ids, Tensor positions, "
      "Tensor logits_indices, Tensor expanded_idx_mapping, "
      "Tensor expanded_local_pos, Tensor prefill_len) -> ()");
  rocm_ops.impl("spec_gather_draft_sampled_rdna2", torch::kCUDA,
                &spec_gather_draft_sampled_rdna2);

  rocm_ops.def(
      "spec_flatten_sampled_rdna2(Tensor(a!) flat_sampled, Tensor sampled, "
      "Tensor num_sampled, Tensor cu_num_logits) -> ()");
  rocm_ops.impl("spec_flatten_sampled_rdna2", torch::kCUDA,
                &spec_flatten_sampled_rdna2);

  rocm_ops.def(
      "spec_compute_local_logits_stats_rdna2(Tensor(a!) target_local_argmax, "
      "Tensor(b!) target_local_max, Tensor(c!) target_local_sumexp, "
      "Tensor(d!) draft_local_max, Tensor(e!) draft_local_sumexp, "
      "Tensor target_logits, Tensor? draft_logits, "
      "Tensor expanded_idx_mapping, Tensor expanded_local_pos, Tensor temp, "
      "int vocab_size, int num_speculative_steps, "
      "bool has_draft_logits) -> ()");
  rocm_ops.impl("spec_compute_local_logits_stats_rdna2", torch::kCUDA,
                &spec_compute_local_logits_stats_rdna2);

  rocm_ops.def(
      "spec_rejection_rdna2(Tensor(a!) sampled, Tensor(b!) rejected_steps, "
      "Tensor(c!) target_rejected_logsumexp, "
      "Tensor(d!) draft_rejected_logsumexp, Tensor target_logits, "
      "Tensor target_local_argmax, Tensor target_local_max, "
      "Tensor target_local_sumexp, Tensor draft_sampled, "
      "Tensor? draft_logits, Tensor draft_local_max, "
      "Tensor draft_local_sumexp, Tensor cu_num_logits, Tensor idx_mapping, "
      "Tensor temperature, Tensor seed, Tensor pos, "
      "Tensor? synthetic_conditional_rates, Tensor? cumulative_log_p, "
      "Tensor? local_residual_mass, int vocab_num_blocks, "
      "int padded_vocab_num_blocks, bool has_draft_logits, "
      "bool synthetic_mode, bool use_block_verification) -> ()");
  rocm_ops.impl("spec_rejection_rdna2", torch::kCUDA, &spec_rejection_rdna2);

  rocm_ops.def(
      "spec_resample_rdna2(Tensor(a!) resampled_local_argmax, "
      "Tensor(b!) resampled_local_max, Tensor target_logits, "
      "Tensor target_rejected_logsumexp, Tensor? draft_logits, "
      "Tensor draft_rejected_logsumexp, Tensor rejected_step, "
      "Tensor cu_num_logits, Tensor expanded_idx_mapping, "
      "Tensor draft_sampled, Tensor temperature, Tensor seed, Tensor pos, "
      "Tensor? cumulative_log_p, int vocab_size, bool has_draft_logits, "
      "bool use_fp64, bool use_block_verification) -> ()");
  rocm_ops.impl("spec_resample_rdna2", torch::kCUDA, &spec_resample_rdna2);

  rocm_ops.def(
      "spec_insert_resampled_rdna2(Tensor(a!) sampled, "
      "Tensor(b!) num_sampled, Tensor resampled_local_argmax, "
      "Tensor resampled_local_max, int resample_num_blocks, "
      "Tensor cu_num_logits, Tensor expanded_idx_mapping, "
      "Tensor temperature) -> ()");
  rocm_ops.impl("spec_insert_resampled_rdna2", torch::kCUDA,
                &spec_insert_resampled_rdna2);

  // v1 sampler kernels (HIP ports of the vllm/v1/worker/gpu/sample/ Triton
  // kernels: gumbel, penalties, min_p, logit_bias, bad_words, logprob and
  // prompt_logprob).
  rocm_ops.def(
      "temperature_rdna2(Tensor(a!) logits, int logits_stride, "
      "Tensor expanded_idx_mapping, Tensor temperature, int vocab_size) "
      "-> ()");
  rocm_ops.impl("temperature_rdna2", torch::kCUDA, &temperature_rdna2);

  rocm_ops.def(
      "gumbel_sample_rdna2(Tensor(a!) local_argmax, int local_argmax_stride, "
      "Tensor(b!) local_max, int local_max_stride, Tensor? logits_cache, "
      "int logits_cache_stride_0, int logits_cache_stride_1, "
      "Tensor? logits_cache_col, Tensor logits, int logits_stride, "
      "Tensor expanded_idx_mapping, Tensor seeds, Tensor pos, "
      "Tensor temperature, int vocab_size, bool is_drafting, "
      "bool apply_temperature, bool use_fp64, bool per_token_col) -> ()");
  rocm_ops.impl("gumbel_sample_rdna2", torch::kCUDA, &gumbel_sample_rdna2);

  rocm_ops.def(
      "penalties_rdna2(Tensor(a!) logits, int logits_stride, "
      "Tensor expanded_idx_mapping, Tensor token_ids, "
      "Tensor expanded_local_pos, Tensor repetition_penalty, "
      "Tensor frequency_penalty, Tensor presence_penalty, "
      "Tensor prompt_bin_mask, int prompt_bin_mask_stride, "
      "Tensor output_bin_counts, int output_bin_counts_stride, "
      "int vocab_size) -> ()");
  rocm_ops.impl("penalties_rdna2", torch::kCUDA, &penalties_rdna2);

  rocm_ops.def(
      "bincount_rdna2(Tensor expanded_idx_mapping, Tensor all_token_ids, "
      "int all_token_ids_stride, Tensor prompt_len, Tensor prefill_len, "
      "Tensor(a!) prompt_bin_mask, int prompt_bin_mask_stride, "
      "Tensor(b!) output_bin_counts, int output_bin_counts_stride, "
      "int max_prefill_len) -> ()");
  rocm_ops.impl("bincount_rdna2", torch::kCUDA, &bincount_rdna2);

  rocm_ops.def(
      "min_p_rdna2(Tensor(a!) logits, int logits_stride, "
      "Tensor expanded_idx_mapping, Tensor min_p, int vocab_size) -> ()");
  rocm_ops.impl("min_p_rdna2", torch::kCUDA, &min_p_rdna2);

  // Combined top-k/top-p masking (HIP port of the topk_topp_triton kernels).
  rocm_ops.def(
      "topk_topp_rdna2(Tensor(a!) logits, int logits_stride, Tensor? k, "
      "Tensor? p, float mask_value) -> ()");
  rocm_ops.impl("topk_topp_rdna2", torch::kCUDA, &topk_topp_rdna2);

  rocm_ops.def(
      "logit_bias_rdna2(Tensor(a!) logits, int logits_stride, int vocab_size, "
      "Tensor expanded_idx_mapping, Tensor num_allowed, Tensor allowed_ids, "
      "int allowed_ids_stride, Tensor num_bias, Tensor bias_ids, "
      "int bias_ids_stride, Tensor bias, int bias_stride, Tensor pos, "
      "Tensor min_lens, Tensor num_stop, Tensor restore_when_all_masked, "
      "Tensor stop_ids, int stop_ids_stride, int block_size, "
      "bool check_all_masked) -> ()");
  rocm_ops.impl("logit_bias_rdna2", torch::kCUDA, &logit_bias_rdna2);

  rocm_ops.def(
      "bad_words_rdna2(Tensor(a!) logits, int logits_stride, "
      "Tensor expanded_idx_mapping, Tensor bad_word_token_ids, "
      "int bad_word_token_ids_stride, Tensor bad_word_offsets, "
      "int bad_word_offsets_stride, Tensor num_bad_words, "
      "Tensor all_token_ids, int all_token_ids_stride, Tensor prompt_len, "
      "Tensor total_len, Tensor input_ids, Tensor expanded_local_pos, "
      "int max_num_bad_words) -> ()");
  rocm_ops.impl("bad_words_rdna2", torch::kCUDA, &bad_words_rdna2);

  rocm_ops.def(
      "topk_log_softmax_rdna2(Tensor(a!) output, Tensor logits, "
      "int logits_stride, Tensor topk_ids, int topk_ids_stride, int topk, "
      "int vocab_size, int topk_block_size) -> ()");
  rocm_ops.impl("topk_log_softmax_rdna2", torch::kCUDA,
                &topk_log_softmax_rdna2);

  rocm_ops.def(
      "token_ranks_rdna2(Tensor(a!) token_ranks, Tensor logits, "
      "int logits_stride, Tensor sampled_token_ids, int vocab_size) -> ()");
  rocm_ops.impl("token_ranks_rdna2", torch::kCUDA, &token_ranks_rdna2);

  rocm_ops.def(
      "prompt_logprobs_token_ids_rdna2(Tensor(a!) prompt_logprobs_token_ids, "
      "Tensor query_start_loc, Tensor idx_mapping, "
      "Tensor num_computed_tokens, Tensor all_token_ids, "
      "int all_token_ids_stride) -> ()");
  rocm_ops.impl("prompt_logprobs_token_ids_rdna2", torch::kCUDA,
                &prompt_logprobs_token_ids_rdna2);

  rocm_ops.def(
      "build_shard_plan_rdna2(Tensor idx_mapping, Tensor cu_num_logits, "
      "Tensor query_start_loc, Tensor seq_lens, "
      "Tensor(a!) sorted_logits_indices, Tensor(b!) gathered_src_indices, "
      "Tensor(c!) local_idx_mapping, Tensor(d!) local_cu_num_logits, "
      "Tensor(e!) local_logits_indices, "
      "Tensor(f!) local_expanded_idx_mapping, "
      "Tensor(g!) local_expanded_local_pos, Tensor(h!) local_seq_lens, "
      "Tensor? owners, int num_reqs, int local_logits_start, "
      "int max_num_reqs_per_rank, int tp_size, int tp_rank) -> ()");
  rocm_ops.impl("build_shard_plan_rdna2", torch::kCUDA,
                &build_shard_plan_rdna2);

  rocm_ops.def(
      "pack_sampler_output_rdna2(Tensor(a!) packed, Tensor sampled_token_ids, "
      "Tensor num_sampled, Tensor num_rejected, Tensor? num_nans, "
      "Tensor? local_cu_num_logits, int num_local_reqs, "
      "int max_num_logits_per_req, int num_src_cols) -> ()");
  rocm_ops.impl("pack_sampler_output_rdna2", torch::kCUDA,
                &pack_sampler_output_rdna2);

  rocm_ops.def(
      "unpack_gathered_output_rdna2(Tensor gathered, "
      "Tensor gathered_src_indices, Tensor(a!) sampled_token_ids, "
      "Tensor(b!) num_sampled, Tensor(c!) num_rejected, Tensor(d!)? num_nans, "
      "int max_num_logits_per_req) -> ()");
  rocm_ops.impl("unpack_gathered_output_rdna2", torch::kCUDA,
                &unpack_gathered_output_rdna2);

  rocm_ops.def(
      "pack_logprobs_rdna2(Tensor(a!) send_ids_ranks, "
      "Tensor(b!) send_logprobs, Tensor src_ids, Tensor src_logprobs, "
      "Tensor selected_token_ranks, Tensor local_cu_num_logits, "
      "int num_local_reqs, int max_num_logits_per_req, "
      "int num_logprob_cols) -> ()");
  rocm_ops.impl("pack_logprobs_rdna2", torch::kCUDA, &pack_logprobs_rdna2);

  rocm_ops.def(
      "unpack_logprobs_rdna2(Tensor gathered_ids_ranks, "
      "Tensor gathered_logprobs, Tensor gathered_src_indices, "
      "Tensor cu_num_logits, Tensor(a!) logprob_token_ids, "
      "Tensor(b!) logprobs, Tensor(c!) selected_token_ranks, "
      "int max_num_logits_per_req, int num_logprob_cols) -> ()");
  rocm_ops.impl("unpack_logprobs_rdna2", torch::kCUDA, &unpack_logprobs_rdna2);

  // v1 worker Mamba + M-RoPE + structured-output kernels (HIP ports of
  // model_states/mamba_hybrid.py, mamba_utils.py, gpu/mm/rope.py and
  // gpu/structured_outputs.py Triton kernels).
  rocm_ops.def(
      "preprocess_mamba_align_fused_rdna2(Tensor idx_mapping, "
      "Tensor(a!) state_idx, Tensor num_computed_tokens, "
      "Tensor query_start_loc, Tensor(b!) num_accepted_tokens, "
      "Tensor(c!) src_col, Tensor(d!) src_off, int num_reqs, "
      "int mamba_block_size, Tensor(e!)? collapse_acceptance=None) -> ()");
  rocm_ops.impl("preprocess_mamba_align_fused_rdna2", torch::kCUDA,
                &preprocess_mamba_align_fused_rdna2);

  rocm_ops.def(
      "scatter_num_accepted_rdna2(Tensor idx_mapping, Tensor num_sampled, "
      "Tensor(a!) num_accepted, int num_reqs) -> ()");
  rocm_ops.impl("scatter_num_accepted_rdna2", torch::kCUDA,
                &scatter_num_accepted_rdna2);

  rocm_ops.def(
      "fill_num_accepted_rdna2(Tensor idx_mapping, Tensor(a!) num_accepted, "
      "int value, int num_reqs) -> ()");
  rocm_ops.impl("fill_num_accepted_rdna2", torch::kCUDA,
                &fill_num_accepted_rdna2);

  rocm_ops.def(
      "precopy_mamba_align_fused_rdna2(Tensor mamba_state_idx, "
      "Tensor src_col, Tensor token_bias, Tensor block_table_ptrs, "
      "int block_table_stride_req, Tensor state_base_addrs, "
      "Tensor state_block_strides, Tensor state_elem_sizes, "
      "Tensor state_inner_sizes, Tensor state_conv_widths, "
      "Tensor state_group_indices, Tensor state_dim_row_count, "
      "Tensor state_dim_row_stride, Tensor? idx_mapping, int num_reqs, "
      "bool conv_state_dim_first, int temporal_tiles, "
      "Tensor? collapse_acceptance=None) -> ()");
  rocm_ops.impl("precopy_mamba_align_fused_rdna2", torch::kCUDA,
                &precopy_mamba_align_fused_rdna2);

  rocm_ops.def(
      "postprocess_mamba_fused_rdna2(Tensor num_accepted_tokens, "
      "Tensor mamba_state_idx, Tensor? num_scheduled_tokens, "
      "Tensor num_computed_tokens, Tensor? num_draft_tokens, "
      "Tensor block_table_ptrs, int block_table_stride_req, "
      "Tensor state_base_addrs, Tensor state_block_strides, "
      "Tensor state_elem_sizes, Tensor state_inner_sizes, "
      "Tensor state_conv_widths, Tensor state_group_indices, "
      "Tensor state_dim_row_count, Tensor state_dim_row_stride, "
      "Tensor(a!) num_accepted_tokens_out, Tensor? idx_mapping, "
      "int num_reqs, int block_size, bool conv_state_dim_first, "
      "bool precomputed_new_computed, int temporal_tiles) -> ()");
  rocm_ops.impl("postprocess_mamba_fused_rdna2", torch::kCUDA,
                &postprocess_mamba_fused_rdna2);

  rocm_ops.def(
      "batch_memcpy_rdna2(Tensor src_ptrs, Tensor dst_ptrs, Tensor sizes) "
      "-> ()");
  rocm_ops.impl("batch_memcpy_rdna2", torch::kCUDA, &batch_memcpy_rdna2);

  rocm_ops.def(
      "gather_initial_states_rdna2(Tensor state, Tensor indices, "
      "Tensor has_initial_state, Tensor(a!) output) -> ()");
  rocm_ops.impl("gather_initial_states_rdna2", torch::kCUDA,
                &gather_initial_states_rdna2);

  rocm_ops.def(
      "scatter_states_rdna2(Tensor(a!) state, Tensor src, Tensor indices) "
      "-> ()");
  rocm_ops.impl("scatter_states_rdna2", torch::kCUDA, &scatter_states_rdna2);

  rocm_ops.def(
      "mamba_align_block_table_rdna2(Tensor(a!) out, Tensor block_table, "
      "Tensor seq_lens, int block_size) -> ()");
  rocm_ops.impl("mamba_align_block_table_rdna2", torch::kCUDA,
                &mamba_align_block_table_rdna2);

  rocm_ops.def(
      "prepare_rope_positions_rdna2(Tensor(a!) positions, "
      "int positions_stride, Tensor prefill_positions, "
      "int prefill_stride0, int prefill_stride1, Tensor prefill_delta, "
      "Tensor idx_mapping, Tensor query_start_loc, Tensor prefill_lens, "
      "Tensor num_computed_tokens, int num_dims) -> ()");
  rocm_ops.impl("prepare_rope_positions_rdna2", torch::kCUDA,
                &prepare_rope_positions_rdna2);

  rocm_ops.def(
      "apply_grammar_bitmask_rdna2(Tensor(a!) logits, int logits_stride, "
      "Tensor logits_indices, Tensor cu_num_logits, Tensor bitmask, "
      "int bitmask_stride, int vocab_size, int mask_stride) -> ()");
  rocm_ops.impl("apply_grammar_bitmask_rdna2", torch::kCUDA,
                &apply_grammar_bitmask_rdna2);

  // rdna_hint_flex (HadamardINT2-FP16 spec v3.2) weight kernels for gfx1030,
  // F16 mode. rdna_hint_flex_linear_rdna2 picks GEMV (M <= decode_max_m) or
  // dequant + GEMM at execution time. Fake kernels live in _custom_ops.py.
  rocm_ops.def(
      "rdna_hint_flex_act_transform_rdna2(Tensor x, Tensor col_scale, Tensor "
      "had, "
      "Tensor! out, bool pair_interleaved=False, bool silu_mul=False) -> ()");
  rocm_ops.impl("rdna_hint_flex_act_transform_rdna2", torch::kCUDA,
                &rdna_hint_flex_act_transform_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_gemv_rdna2(Tensor x, Tensor codes, Tensor code_off, "
      "Tensor blk_params, Tensor param_off, Tensor row_consts, "
      "Tensor row_nbits, Tensor row_block, Tensor! out) -> ()");
  rocm_ops.impl("rdna_hint_flex_gemv_rdna2", torch::kCUDA,
                &rdna_hint_flex_gemv_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_gemv2_rdna2(Tensor x, Tensor codes, Tensor code_off, "
      "Tensor blk_params, Tensor param_off, Tensor row_consts, "
      "Tensor row_nbits, Tensor row_block, Tensor! out, int mt, int rpw, "
      "int wpb, bool x_pi) -> ()");
  rocm_ops.impl("rdna_hint_flex_gemv2_rdna2", torch::kCUDA,
                &rdna_hint_flex_gemv2_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_dequant_rdna2(Tensor codes, Tensor code_off, Tensor "
      "blk_params, "
      "Tensor param_off, Tensor row_consts, Tensor row_nbits, "
      "Tensor row_block, Tensor! out) -> ()");
  rocm_ops.impl("rdna_hint_flex_dequant_rdna2", torch::kCUDA,
                &rdna_hint_flex_dequant_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_linear_rdna2(Tensor x, Tensor col_scale, Tensor had, "
      "Tensor codes, Tensor code_off, Tensor blk_params, Tensor param_off, "
      "Tensor row_consts, Tensor row_nbits, Tensor row_block, "
      "bool transform, int decode_max_m, int mode, bool silu_mul=False, "
      "int prefill_gemm=0) -> Tensor");
  rocm_ops.impl("rdna_hint_flex_linear_rdna2", torch::kCUDA,
                &rdna_hint_flex_linear_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_dense_gemm_rdna2(Tensor x, Tensor w, Tensor! out, "
      "int design=-1) -> ()");
  rocm_ops.impl("rdna_hint_flex_dense_gemm_rdna2", torch::kCUDA,
                &rdna_hint_flex_dense_gemm_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_dense_gemm_pick_rdna2(int m, int n, int k) -> int");
  rocm_ops.impl("rdna_hint_flex_dense_gemm_pick_rdna2",
                &rdna_hint_flex_dense_gemm_pick_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_act_quant_rdna2(Tensor x, Tensor col_scale, Tensor had, "
      "bool transform, Tensor! xq, Tensor! sx, Tensor! sumq) -> ()");
  rocm_ops.impl("rdna_hint_flex_act_quant_rdna2", torch::kCUDA,
                &rdna_hint_flex_act_quant_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_gemv_i8_rdna2(Tensor xq, Tensor sx, Tensor sumq, Tensor "
      "codes, "
      "Tensor code_off, Tensor blk_params, Tensor param_off, "
      "Tensor row_consts, Tensor row_nbits, Tensor row_block, "
      "Tensor! out) -> ()");
  rocm_ops.def(
      "rdna_hint_flex_moe_rdna2(Tensor x, Tensor topk_ids, "
      "Tensor topk_weights, Tensor w13_codes, Tensor w13_code_off, "
      "Tensor w13_blk_params, Tensor w13_param_off, Tensor w13_row_consts, "
      "Tensor w13_row_nbits, Tensor w13_row_block, Tensor w13_col_scale, "
      "Tensor w13_had, bool w13_transform, Tensor w2_codes, "
      "Tensor w2_code_off, Tensor w2_blk_params, Tensor w2_param_off, "
      "Tensor w2_row_consts, Tensor w2_row_nbits, Tensor w2_row_block, "
      "Tensor w2_col_scale, Tensor w2_had, bool w2_transform, "
      "int num_experts, int intermediate, int mode, int decode_max_m) "
      "-> Tensor");
  rocm_ops.impl("rdna_hint_flex_moe_rdna2", torch::kCUDA,
                &rdna_hint_flex_moe_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_gemm_rdna2(Tensor x, Tensor codes, Tensor code_off, "
      "Tensor blk_params, Tensor param_off, Tensor row_consts, "
      "Tensor row_nbits, Tensor row_block, Tensor! out) -> ()");
  rocm_ops.impl("rdna_hint_flex_gemm_rdna2", torch::kCUDA,
                &rdna_hint_flex_gemm_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_act_quant64_rdna2(Tensor x, Tensor col_scale, "
      "Tensor had, bool transform, Tensor! xq, Tensor! sx, Tensor! sq16) -> "
      "()");
  rocm_ops.impl("rdna_hint_flex_act_quant64_rdna2", torch::kCUDA,
                &rdna_hint_flex_act_quant64_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_i8gemm_rdna2(Tensor xq, Tensor sx, Tensor sq16, "
      "Tensor codes, Tensor code_off, Tensor blk_params, Tensor param_off, "
      "Tensor row_consts, Tensor row_nbits, Tensor row_block, Tensor! out, "
      "int tile) -> ()");
  rocm_ops.impl("rdna_hint_flex_i8gemm_rdna2", torch::kCUDA,
                &rdna_hint_flex_i8gemm_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_moe_transform_rdna2(Tensor x, int src_div, Tensor "
      "expert, "
      "Tensor col_scale, Tensor had, bool transform, Tensor! out) -> ()");
  rocm_ops.impl("rdna_hint_flex_moe_transform_rdna2", torch::kCUDA,
                &rdna_hint_flex_moe_transform_rdna2);
  rocm_ops.def(
      "rdna_hint_flex_moe_gemm_rdna2(Tensor x, Tensor sorted_ids, "
      "Tensor expert_ids, Tensor ntpp, Tensor codes, Tensor code_off, "
      "Tensor blk_params, Tensor param_off, Tensor row_consts, "
      "Tensor row_nbits, Tensor row_block, int n_out, Tensor! out) -> ()");
  rocm_ops.impl("rdna_hint_flex_moe_gemm_rdna2", torch::kCUDA,
                &rdna_hint_flex_moe_gemm_rdna2);
  rocm_ops.impl("rdna_hint_flex_gemv_i8_rdna2", torch::kCUDA,
                &rdna_hint_flex_gemv_i8_rdna2);

  rocm_ops.def(
      "hi2_moe_transform_rdna2(Tensor x, int src_div, "
      "Tensor expert_ids_flat, Tensor inv_col_scale, int col_off, "
      "int act_offset, Tensor! out) -> ()");
  rocm_ops.impl("hi2_moe_transform_rdna2", torch::kCUDA,
                &hi2_moe_transform_rdna2);
  rocm_ops.def(
      "hi2_moe_swiglu_transform_rdna2(Tensor gate_up, "
      "Tensor expert_ids_flat, Tensor inv_col_scale, int col_off, "
      "int act_offset, float gate_softcap, float up_softcap, Tensor! out, "
      "int act_mode=0) -> ()");
  rocm_ops.impl("hi2_moe_swiglu_transform_rdna2", torch::kCUDA,
                &hi2_moe_swiglu_transform_rdna2);
  rocm_ops.def(
      "hi2_moe_gemm_rdna2(Tensor x_rot, Tensor sorted_ids, "
      "Tensor expert_ids, Tensor ntpp, Tensor kcodes, Tensor bucket_off, "
      "Tensor row_scale, Tensor part_off, Tensor row_id, Tensor width_off, "
      "Tensor cb2, Tensor cb3_pack, Tensor cb4, int max_tiles128, "
      "int max_tiles64, int block_size_m, int num_parts, int rows_per_part, "
      "int k, Tensor! out) -> ()");
  rocm_ops.impl("hi2_moe_gemm_rdna2", torch::kCUDA, &hi2_moe_gemm_rdna2);
  rocm_ops.def(
      "hi2_moe_prefill_rdna2(Tensor x_rot, Tensor sorted_ids, "
      "Tensor cta_info, Tensor kcodes, Tensor bucket_off, Tensor row_scale, "
      "Tensor part_off, Tensor row_id, Tensor width_off, Tensor cb2, "
      "Tensor cb3_pack, Tensor cb4, int max_tiles256, "
      "int num_parts, int rows_per_part, int k, Tensor! out) -> ()");
  rocm_ops.impl("hi2_moe_prefill_rdna2", torch::kCUDA, &hi2_moe_prefill_rdna2);
  rocm_ops.def(
      "hi2_moe_reduce_rdna2(Tensor rows, Tensor topk_w, Tensor! out) -> ()");
  rocm_ops.impl("hi2_moe_reduce_rdna2", torch::kCUDA, &hi2_moe_reduce_rdna2);
  rocm_ops.def(
      "hi2_moe_transform_i8_rdna2(Tensor x, int src_div, "
      "Tensor expert_ids_flat, Tensor inv_col_scale, int col_off, "
      "int act_offset, Tensor! out_i8, Tensor! out_sc) -> ()");
  rocm_ops.impl("hi2_moe_transform_i8_rdna2", torch::kCUDA,
                &hi2_moe_transform_i8_rdna2);
  rocm_ops.def(
      "hi2_moe_swiglu_transform_i8_rdna2(Tensor gate_up, "
      "Tensor expert_ids_flat, Tensor inv_col_scale, int col_off, "
      "int act_offset, float gate_softcap, float up_softcap, Tensor! out_i8, "
      "Tensor! out_sc, int act_mode=0) -> ()");
  rocm_ops.impl("hi2_moe_swiglu_transform_i8_rdna2", torch::kCUDA,
                &hi2_moe_swiglu_transform_i8_rdna2);
  rocm_ops.def(
      "hi2_moe_gemm_a8_rdna2(Tensor x_i8, Tensor x_sc, int x_src_div, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor ntpp, Tensor kcodes_i8, "
      "Tensor bucket_off, Tensor row_scale_i8, Tensor part_off, "
      "Tensor row_id, Tensor width_off, Tensor cb2_i8, Tensor cb3_i8, "
      "Tensor cb4_i8, int max_tiles128, int max_tiles64, int block_size_m, "
      "int num_parts, int rows_per_part, int k, Tensor! out) -> ()");
  rocm_ops.impl("hi2_moe_gemm_a8_rdna2", torch::kCUDA, &hi2_moe_gemm_a8_rdna2);
  rocm_ops.def(
      "hi2_moe_prefill_a8_rdna2(Tensor x_i8, Tensor x_sc, int x_src_div, "
      "Tensor sorted_ids, Tensor cta_info, Tensor kcodes_i8, "
      "Tensor bucket_off, Tensor row_scale_i8, Tensor part_off, "
      "Tensor row_id, Tensor width_off, Tensor cb2_i8, Tensor cb3_i8, "
      "Tensor cb4_i8, int max_tiles512, int num_parts, int rows_per_part, "
      "int k, Tensor! out) -> ()");
  rocm_ops.impl("hi2_moe_prefill_a8_rdna2", torch::kCUDA,
                &hi2_moe_prefill_a8_rdna2);
  rocm_ops.def(
      "hi2_moe_forward_a8_rdna2(Tensor x, Tensor flat_expert_ids, "
      "Tensor topk_w, Tensor sorted_ids, Tensor expert_ids, Tensor ntpp, "
      "Tensor cta_info, Tensor w13_kcodes_i8, Tensor w13_bucket_off, "
      "Tensor w13_row_scale_i8, Tensor w13_part_off, Tensor w13_row_id, "
      "Tensor w13_width_off, Tensor w13_cb2_i8, Tensor w13_cb3_i8, "
      "Tensor w13_cb4_i8, Tensor w13_inv_col_scale, Tensor w2_kcodes_i8, "
      "Tensor w2_bucket_off, Tensor w2_row_scale_i8, Tensor w2_part_off, "
      "Tensor w2_row_id, Tensor w2_width_off, Tensor w2_cb2_i8, "
      "Tensor w2_cb3_i8, Tensor w2_cb4_i8, Tensor w2_inv_col_scale, "
      "int w13_col_off, int w13_act_offset, int w2_col_off, "
      "int w2_act_offset, int w13_mt512, int w13_mt128, int w13_mt64, "
      "int w2_mt512, int w2_mt128, int w2_mt64, int block_size_m, "
      "int inter_dim, int hidden_dim, int k13, int k2, float gate_cap, "
      "float up_cap, int act_mode, Tensor! act_i8, Tensor! act_sc, "
      "Tensor! inter_f16, Tensor! out) -> ()");
  rocm_ops.impl("hi2_moe_forward_a8_rdna2", torch::kCUDA,
                &hi2_moe_forward_a8_rdna2);
  rocm_ops.def(
      "hi2v5_transform_i8_rdna2(Tensor x, Tensor inv_col_scale, int col_seed, "
      "int col_off, int rot_in, Tensor! out_i8, Tensor! out_sc) -> ()");
  rocm_ops.impl("hi2v5_transform_i8_rdna2", torch::kCUDA,
                &hi2v5_transform_i8_rdna2);
  rocm_ops.def(
      "hi2v5_transform_i8_batched_rdna2(Tensor x, Tensor inv_col_scales, "
      "int col_seed, int col_off, int rot_in, Tensor! out_i8, "
      "Tensor! out_sc) -> ()");
  rocm_ops.impl("hi2v5_transform_i8_batched_rdna2", torch::kCUDA,
                &hi2v5_transform_i8_batched_rdna2);
  rocm_ops.def(
      "hi2v5_dense_gemm_a8_rdna2(Tensor x_i8, Tensor x_sc, Tensor codes, "
      "Tensor block_off, Tensor block_nbits, Tensor row_scale, Tensor cb2_i8, "
      "Tensor cb3_i8, Tensor cb4_i8, Tensor! out, int out_col_off=0) -> ()");
  rocm_ops.impl("hi2v5_dense_gemm_a8_rdna2", torch::kCUDA,
                &hi2v5_dense_gemm_a8_rdna2);
  rocm_ops.def(
      "hi2v5_int8row_lookup_rdna2(Tensor weight_i8, Tensor scale_f16, "
      "Tensor ids, Tensor! out, int start=0, int end=-1) -> ()");
  rocm_ops.impl("hi2v5_int8row_lookup_rdna2", torch::kCUDA,
                &hi2v5_int8row_lookup_rdna2);
  rocm_ops.def(
      "hi2v5_gate_sigmoid_mul_rdna2(Tensor x, Tensor gate_weight, "
      "Tensor! out) -> ()");
  rocm_ops.impl("hi2v5_gate_sigmoid_mul_rdna2", torch::kCUDA,
                &hi2v5_gate_sigmoid_mul_rdna2);

  // HI2 v6.0 (u24_trellis) RDNA2 kernels (csrc/rocm/hi2_v6_rdna2.cu).
  rocm_ops.def(
      "hi2v6_dense_gemm_a8_rdna2(Tensor x_i8, Tensor x_sc, Tensor codes, "
      "Tensor tile_off, Tensor tile_code_id, Tensor row_scale, "
      "Tensor cb3_a, Tensor cb3_b, int uniform_cid, Tensor! out, "
      "int out_col_off=0, bool apply_row_scale=True) -> ()");
  rocm_ops.impl("hi2v6_dense_gemm_a8_rdna2", torch::kCUDA,
                &hi2v6_dense_gemm_a8_rdna2);
  rocm_ops.def(
      "hi2v6_moe_gemm_a8_rdna2(Tensor x_i8, Tensor x_sc, int x_src_div, "
      "Tensor flat_expert_ids, Tensor sorted_ids, Tensor expert_ids, "
      "Tensor ntpp, Tensor codes, Tensor tile_off, Tensor tile_code_id, "
      "Tensor row_scale, Tensor part_off, Tensor cb3_a, Tensor cb3_b, "
      "int uniform_cid, int block_size_m, int num_experts, int num_parts, "
      "int rows_per_part, int k, Tensor! out) -> ()");
  rocm_ops.impl("hi2v6_moe_gemm_a8_rdna2", torch::kCUDA,
                &hi2v6_moe_gemm_a8_rdna2);
  rocm_ops.def(
      "hi2v6_moe_prefill_a8_rdna2(Tensor x_i8, Tensor x_sc, int x_src_div, "
      "Tensor sorted_ids, Tensor cta_info, Tensor codes, Tensor tile_off, "
      "Tensor tile_code_id, Tensor row_scale, Tensor part_off, "
      "Tensor cb3_a, Tensor cb3_b, int uniform_cid, int num_experts, "
      "int num_parts, int rows_per_part, int k, Tensor! out) -> ()");
  rocm_ops.impl("hi2v6_moe_prefill_a8_rdna2", torch::kCUDA,
                &hi2v6_moe_prefill_a8_rdna2);
  rocm_ops.def(
      "hi2v6_moe_forward_a8_rdna2(Tensor x, Tensor flat_expert_ids, "
      "Tensor topk_w, Tensor sorted_ids, Tensor expert_ids, Tensor ntpp, "
      "Tensor cta_info, Tensor w13_codes, Tensor w13_tile_off, "
      "Tensor w13_tile_code_id, Tensor w13_row_scale, Tensor w13_part_off, "
      "Tensor w13_cb3_a, Tensor w13_cb3_b, int w13_uniform_cid, "
      "Tensor w2_codes, Tensor w2_tile_off, Tensor w2_tile_code_id, "
      "Tensor w2_row_scale, Tensor w2_part_off, Tensor w2_cb3_a, "
      "Tensor w2_cb3_b, int w2_uniform_cid, int w13_col_off, "
      "int w13_act_offset, int w2_col_off, int w2_act_offset, "
      "int block_size_m, int num_experts, int inter_dim, int hidden_dim, "
      "int k13, int k2, float gate_cap, float up_cap, int act_mode, "
      "Tensor! act_i8, Tensor! act_sc, Tensor! inter_f16, Tensor! out) -> ()");
  rocm_ops.impl("hi2v6_moe_forward_a8_rdna2", torch::kCUDA,
                &hi2v6_moe_forward_a8_rdna2);

  // FITQ RDNA2 kernels (csrc/rocm/fitq_rdna2.cu).
  rocm_ops.def(
      "fitq_decode_tiles_rdna2(Tensor streams, int code_id, "
      "Tensor! out_u8) -> ()");
  rocm_ops.impl("fitq_decode_tiles_rdna2", torch::kCUDA,
                &fitq_decode_tiles_rdna2);

  rocm_ops.def(
      "fitq_unrotate_plain8_rdna2(Tensor u8, Tensor s_row, Tensor sign_in, "
      "int rot_in, Tensor out_signs, int rot_out, Tensor! out_f16) -> ()");
  rocm_ops.impl("fitq_unrotate_plain8_rdna2", torch::kCUDA,
                &fitq_unrotate_plain8_rdna2);

  rocm_ops.def(
      "fitq_moe_transform_i8_rdna2(Tensor x, Tensor sign_in, int rot_in, "
      "Tensor! out_i8, Tensor! out_sc, Tensor! out_sum) -> ()");
  rocm_ops.impl("fitq_moe_transform_i8_rdna2", torch::kCUDA,
                &fitq_moe_transform_i8_rdna2);

  rocm_ops.def(
      "fitq_moe_swiglu_transform_i8_rdna2(Tensor gu_f16, Tensor local_eids, "
      "Tensor w13_out_signs, int w13_rot_out, Tensor w2_sign_in, int "
      "w2_rot_in, "
      "Tensor! out_i8, Tensor! out_sc, Tensor! out_sum) -> ()");
  rocm_ops.impl("fitq_moe_swiglu_transform_i8_rdna2", torch::kCUDA,
                &fitq_moe_swiglu_transform_i8_rdna2);

  rocm_ops.def(
      "fitq_moe_gemm_a8_rdna2(Tensor x_i8, Tensor x_sc, Tensor x_sum, "
      "int x_src_div, Tensor sorted_ids, Tensor expert_ids, Tensor ntpp, "
      "Tensor streams, Tensor expert_off, Tensor expert_code, "
      "Tensor eff_scale, Tensor! out, int block_size_m, int n, int k) -> ()");
  rocm_ops.impl("fitq_moe_gemm_a8_rdna2", torch::kCUDA,
                &fitq_moe_gemm_a8_rdna2);

  rocm_ops.def(
      "fitq_moe_prefill_a8_rdna2(Tensor x_i8, Tensor x_sc, Tensor x_sum, "
      "int x_src_div, Tensor sorted_ids, Tensor cta_info, Tensor streams, "
      "Tensor expert_off, Tensor expert_code, Tensor eff_scale, Tensor! out, "
      "int n, int k) -> ()");
  rocm_ops.impl("fitq_moe_prefill_a8_rdna2", torch::kCUDA,
                &fitq_moe_prefill_a8_rdna2);

  rocm_ops.def(
      "fitq_moe_unrot_reduce_rdna2(Tensor rows, Tensor local_eids, "
      "Tensor topk_w, Tensor w2_out_signs, int w2_rot_out, Tensor! out) -> ()");
  rocm_ops.impl("fitq_moe_unrot_reduce_rdna2", torch::kCUDA,
                &fitq_moe_unrot_reduce_rdna2);

  rocm_ops.def(
      "fitq_map_eids_rdna2(Tensor topk_ids, Tensor expert_map, "
      "Tensor! out_local_eids) -> ()");
  rocm_ops.impl("fitq_map_eids_rdna2", torch::kCUDA, &fitq_map_eids_rdna2);

  rocm_ops.def(
      "fitq_moe_decode_splitk_a8_rdna2(Tensor x_i8, Tensor x_sc, Tensor x_sum, "
      "int x_src_div, Tensor local_eids, Tensor streams, Tensor expert_off, "
      "Tensor expert_code, Tensor eff_scale, Tensor! out, int n, int k) -> ()");
  rocm_ops.impl("fitq_moe_decode_splitk_a8_rdna2", torch::kCUDA,
                &fitq_moe_decode_splitk_a8_rdna2);

  // HYV4-Flash RDNA2 kernels (csrc/rocm/rdna/hy4/).
  rocm_ops.def("sigmoid_gate_mul_rdna2(Tensor x, Tensor gate) -> Tensor");
  rocm_ops.impl("sigmoid_gate_mul_rdna2", torch::kCUDA,
                &sigmoid_gate_mul_rdna2);

  rocm_ops.def("hy4_linear_f32_rdna2(Tensor x, Tensor weight) -> Tensor");
  rocm_ops.impl("hy4_linear_f32_rdna2", torch::kCUDA, &hy4_linear_f32_rdna2);

  rocm_ops.def(
      "hy4_mla_bmm_f16_rdna2(Tensor a, Tensor b, Tensor(a!) out) -> ()");
  rocm_ops.impl("hy4_mla_bmm_f16_rdna2", torch::kCUDA, &hy4_mla_bmm_f16_rdna2);

  rocm_ops.def(
      "gather_lookback_rdna2(Tensor! lookback, Tensor idx_mapping, "
      "Tensor query_start_loc, Tensor positions, Tensor all_token_ids, "
      "int num_reqs) -> ()");
  rocm_ops.impl("gather_lookback_rdna2", torch::kCUDA, &gather_lookback_rdna2);

  rocm_ops.def(
      "hy4_ihc_post_rdna2(Tensor x, Tensor residual, Tensor post) -> Tensor");
  rocm_ops.impl("hy4_ihc_post_rdna2", torch::kCUDA, &hy4_ihc_post_rdna2);

  rocm_ops.def(
      "hy4_ihc_boundary_rdna2(Tensor residual, Tensor prev_x, "
      "Tensor prev_post, Tensor fn, Tensor hc_scale, Tensor hc_base, "
      "Tensor rms_w, float rms_eps, float hc_eps, "
      "float hc_magnitude) -> Tensor[]");
  rocm_ops.impl("hy4_ihc_boundary_rdna2", torch::kCUDA,
                &hy4_ihc_boundary_rdna2);

  rocm_ops.def(
      "hy4_ihc_head_rdna2(Tensor x, Tensor fn, Tensor hc_scale, "
      "Tensor hc_base, float rms_eps, float hc_eps) -> Tensor");
  rocm_ops.impl("hy4_ihc_head_rdna2", torch::kCUDA, &hy4_ihc_head_rdna2);

  rocm_ops.def(
      "engram_hash_ids_rdna2(Tensor input_ids, Tensor token_map, "
      "Tensor query_start_loc, Tensor seq_lens, Tensor lookback_token_ids, "
      "Tensor multipliers, Tensor primes, Tensor offsets, Tensor visual_ids, "
      "int num_actual_tokens, int pad_id, int layout_pad_token_id, "
      "int dead_id) -> Tensor");
  rocm_ops.impl("engram_hash_ids_rdna2", torch::kCUDA, &engram_hash_ids_rdna2);

  rocm_ops.def(
      "engram_uva_lookup_dequant_norm_rdna2(Tensor weight_uva, "
      "Tensor? scale_uva, Tensor hashes, int head_start, int head_end, "
      "int vocab_start, Tensor gamma, float eps) -> Tensor");
  rocm_ops.impl("engram_uva_lookup_dequant_norm_rdna2", torch::kCUDA,
                &engram_uva_lookup_dequant_norm_rdna2);

  rocm_ops.def(
      "engram_gated_update_rdna2(Tensor hidden, Tensor proj, Tensor hashes, "
      "Tensor key_norm, Tensor query_norm, Tensor pre_gamma, Tensor hc_scales, "
      "float eps) -> Tensor");
  rocm_ops.impl("engram_gated_update_rdna2", torch::kCUDA,
                &engram_gated_update_rdna2);

  rocm_ops.def(
      "indexpool_prepare_groups_rdna2(Tensor keys, Tensor positions, "
      "Tensor tail, Tensor tail_table, Tensor query_start_loc, "
      "Tensor seq_lens, int num_actual_tokens, int ratio) "
      "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, "
      "Tensor)");
  rocm_ops.impl("indexpool_prepare_groups_rdna2", torch::kCUDA,
                &indexpool_prepare_groups_rdna2);

  rocm_ops.def(
      "indexpool_write_tails_rdna2(Tensor keys, Tensor positions, "
      "Tensor! tail, Tensor tail_table, Tensor query_start_loc, "
      "Tensor seq_lens) -> ()");
  rocm_ops.impl("indexpool_write_tails_rdna2", torch::kCUDA,
                &indexpool_write_tails_rdna2);

  rocm_ops.def(
      "indexpool_quantize_query_rdna2(Tensor query, Tensor head_weights, "
      "Tensor positions, Tensor inv_freq, int padded_heads, bool three, "
      "bool interleaved, int s0, int s1, int s2) -> (Tensor, Tensor)");
  rocm_ops.impl("indexpool_quantize_query_rdna2", torch::kCUDA,
                &indexpool_quantize_query_rdna2);

  rocm_ops.def(
      "indexpool_pool_quantize_write_rdna2(Tensor values, Tensor gates, "
      "Tensor ape, Tensor norm_w, float eps, Tensor group_positions, "
      "Tensor inv_freq, Tensor! cache, Tensor table, Tensor owners, "
      "Tensor groups, Tensor active, bool mx_scales, bool three, "
      "bool interleaved, int s0, int s1, int s2) -> ()");
  rocm_ops.impl("indexpool_pool_quantize_write_rdna2", torch::kCUDA,
                &indexpool_pool_quantize_write_rdna2);

  rocm_ops.def(
      "indexpool_expand_groups_rdna2(Tensor! logits, Tensor upper, "
      "int budget, Tensor logical, Tensor active, int ratio, "
      "Tensor! out) -> ()");
  rocm_ops.impl("indexpool_expand_groups_rdna2", torch::kCUDA,
                &indexpool_expand_groups_rdna2);

  rocm_ops.def(
      "sparse_mla_fp16_rdna2(Tensor q_nope, Tensor q_pe, Tensor kv_cache, "
      "Tensor block_table, Tensor query_start_loc, Tensor seq_lens, "
      "Tensor? topk_indices, Tensor attn_sink, float sm_scale, "
      "int sliding_window, int num_actual_tokens) -> Tensor");
  rocm_ops.impl("sparse_mla_fp16_rdna2", torch::kCUDA, &sparse_mla_fp16_rdna2);

  rocm_ops.def(
      "dfly_prepare_inputs_rdna2(Tensor! input_ids, Tensor! positions, "
      "Tensor! is_padding, Tensor! query_start_loc, Tensor! seq_lens, "
      "Tensor! active, Tensor! source_rows, Tensor! anchors, "
      "Tensor! target_hidden_out, Tensor? mrope_positions, "
      "Tensor! draft_idx_mapping, Tensor! out_temperature, Tensor! out_seeds, "
      "Tensor target_query_start_loc, Tensor target_positions, "
      "Tensor idx_mapping, Tensor num_sampled, Tensor num_rejected, "
      "Tensor last_sampled, Tensor target_hidden, Tensor? mrope_delta, "
      "Tensor temperature, Tensor seeds, Tensor max_model_len, "
      "int mask_token_id, int query_width, int num_reqs, int padded_batch) "
      "-> ()");
  rocm_ops.impl("dfly_prepare_inputs_rdna2", torch::kCUDA,
                &dfly_prepare_inputs_rdna2);

  rocm_ops.def(
      "dfly_write_query_slots_rdna2(Tensor! slot_mapping, Tensor positions, "
      "Tensor active, Tensor block_table, int block_size, "
      "Tensor max_model_len, int query_width, int padded_batch, "
      "int pad_slot_id) -> ()");
  rocm_ops.impl("dfly_write_query_slots_rdna2", torch::kCUDA,
                &dfly_write_query_slots_rdna2);

  rocm_ops.def(
      "dfly_build_reuse_indices_rdna2(Tensor! out, Tensor snapshots, "
      "Tensor layer_snapshot_slots, Tensor active, Tensor source_rows, "
      "Tensor anchors, int target_topk, int local_window, int query_width, "
      "int padded_batch) -> ()");
  rocm_ops.impl("dfly_build_reuse_indices_rdna2", torch::kCUDA,
                &dfly_build_reuse_indices_rdna2);
#endif

  // EXL3 (QTIP-style bitshift trellis) kernels are RDNA-generic
  // (gfx1030 + gfx1100): registered unconditionally (outside the arch
  // guards). Procedural codebook decode (cb: 0=3inst, 1=mcg), no scale
  // tensor. bits = bpw in {2, 3, 4}.
  rocm_ops.def(
      "moe_exl3_gemm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor topk_weights, Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk, int bits, int cb) -> ()");
  rocm_ops.impl("moe_exl3_gemm_rdna2", torch::kCUDA, &moe_exl3_gemm_rdna2);

  rocm_ops.def(
      "exl3_gemm_rdna2(Tensor a, Tensor! c, Tensor b_q_weight, "
      "int bits, int cb) -> ()");
  rocm_ops.impl("exl3_gemm_rdna2", torch::kCUDA, &exl3_gemm_rdna2);

  // Decode linear: K-Hadamard + trellis GEMM + N-Hadamard, one dispatch.
  rocm_ops.def(
      "exl3_project_rdna2(Tensor x, Tensor(a!) xh, Tensor(a!) mid, "
      "Tensor(a!) out, Tensor trellis, Tensor suh, Tensor svh, "
      "int bits, int cb) -> ()");
  rocm_ops.impl("exl3_project_rdna2", torch::kCUDA, &exl3_project_rdna2);

  // EXL3 Hadamard-128 (suh/svh): y = H_128(x) * (scale/sqrt(128)), outside
  // the K-dot. Port of exllamav3_ext.had_r_128.
  rocm_ops.def(
      "exl3_hadamard_128(Tensor input, Tensor! output, "
      "Tensor? pre_scale, Tensor? post_scale, float scale) -> ()");
  rocm_ops.impl("exl3_hadamard_128", torch::kCUDA, &exl3_hadamard_128);

  rocm_ops.def("exl3_dequant_bits6_mul1(Tensor trellis, Tensor(a!) out) -> ()");
  rocm_ops.impl("exl3_dequant_bits6_mul1", torch::kCUDA,
                &exl3_dequant_bits6_mul1);

  rocm_ops.def(
      "exl3_decode_trellis_rdna2(Tensor trellis, Tensor! out, int bits, "
      "int cb) -> ()");
  rocm_ops.impl("exl3_decode_trellis_rdna2", torch::kCUDA,
                &exl3_decode_trellis_rdna2);

#ifdef VLLM_ROCM_GFX1100
  // MXFP4 weights x int8 activations GEMV for RDNA3/RDNA3.5 (gfx11) decode,
  // 1 <= M <= 8. Weights [N, K/2] uint8 E2M1, scales [N, K/32] uint8 E8M0.
  rocm_ops.def(
      "mxfp4_w4a8_gemv_rdna3(Tensor a, Tensor b_q, Tensor b_scale) -> Tensor");
  rocm_ops.impl("mxfp4_w4a8_gemv_rdna3", torch::kCUDA, &mxfp4_w4a8_gemv_rdna3);

  // W4A16 GPTQ kernels for AMD RDNA3 (gfx1100).
  rocm_ops.def(
      "gptq_gemm_rdna3(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3", torch::kCUDA, &gptq_gemm_rdna3);

  rocm_ops.def(
      "gptq_gemm_rdna3_wmma(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3_wmma", torch::kCUDA, &gptq_gemm_rdna3_wmma);

  rocm_ops.def(
      "moe_gptq_gemm_rdna3(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor b_qzeros, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_gptq_gemm_rdna3", torch::kCUDA, &moe_gptq_gemm_rdna3);
#endif

  // Custom attention op
  // Compute the attention between an input query and the cached
  // keys/values using PagedAttention.
  rocm_ops.def(
      "paged_attention(Tensor! out, Tensor exp_sums,"
      "                Tensor max_logits, Tensor tmp_out,"
      "                Tensor query, Tensor key_cache,"
      "                Tensor value_cache, int num_kv_heads,"
      "                float scale, Tensor block_tables,"
      "                Tensor seq_lens,"
      "                Tensor? query_start_loc,"
      "                int block_size,"
      "                int max_seq_len,"
      "                Tensor? alibi_slopes,"
      "                str kv_cache_dtype,"
      "                Tensor k_scale, Tensor v_scale,"
      "                Tensor? fp8_out_scale,"
      "                str mfma_type,"
      "                bool use_interleaved_v_cache=False) -> ()");
  rocm_ops.impl("paged_attention", torch::kCUDA, &paged_attention);

  // HIP RMSNorm / FusedAddRmsNorm — AOT-compiled, cudagraph-safe replacement
  // for the upstream Triton layer_norm_fwd_kernel (which JIT-compiles per
  // shape and breaks cudagraph capture on gfx1030). See csrc/rocm/layernorm.cu.
  rocm_ops.def(
      "rms_norm(Tensor! out, Tensor input, Tensor weight, float epsilon) "
      "-> ()");
  rocm_ops.impl("rms_norm", torch::kCUDA, &rms_norm);

  rocm_ops.def(
      "gemma_rms_norm(Tensor! out, Tensor input, Tensor weight, float epsilon) "
      "-> ()");
  rocm_ops.impl("gemma_rms_norm", torch::kCUDA, &gemma_rms_norm);

  rocm_ops.def(
      "fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor weight, "
      "float epsilon) -> ()");
  rocm_ops.impl("fused_add_rms_norm", torch::kCUDA, &fused_add_rms_norm);

  // Gated RMSNorm (norm-before-gate) for Qwen3.x GDN layers:
  // y = x * rstd * weight * act(z); activation: 0 = silu, 1 = sigmoid.
  rocm_ops.def(
      "gated_rms_norm(Tensor! out, Tensor input, Tensor z, Tensor weight, "
      "float epsilon, int activation) -> ()");
  rocm_ops.impl("gated_rms_norm", torch::kCUDA, &gated_rms_norm);
#ifdef VLLM_ROCM_GFX115X
  rocm_ops.def(
      "rdna35_gdn_chunked(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor? initial_state, Tensor cu_seqlens, Tensor! out, "
      "Tensor! final_state, float scale) -> ()");
  rocm_ops.impl("rdna35_gdn_chunked", torch::kCUDA, &rdna35_gdn_chunked);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
