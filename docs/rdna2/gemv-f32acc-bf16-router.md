# Fixed-order fp32 GEMV for bf16 decode and MoE router logits on gfx10x

Kernel: `gemv_f32acc_rdna2` in `csrc/rocm/skinny_gemms_rdna2.cu`.
Switches (both default off): `VLLM_RDNA2_GEMV_BF16`, `VLLM_RDNA2_ROUTER_GEMV`.
Tests: `tests/kernels/quantization/test_gemv_f32acc_rdna2.py` (kernel),
`tests/model_executor/layers/test_rocm_unquantized_gemm.py` and
`tests/kernels/test_gate_linear_rocm_dispatch.py` (dispatch, CPU).

## Summary

- **What it covers:** the two decode GEMMs on gfx10x that `gemv_f16_rdna2`
  does not take. (1) bf16 x bf16 dense projections at 1..8 rows: gfx1030 has
  no bf16 dot instruction, so rocBLAS runs them as Tensile MT32x128 tiles at
  about 10 GB/s on a V620. (2) MoE router GEMMs whose logits must be fp32
  (`GateLinear(out_dtype=torch.float32)`, DeepSeek V4/V4.1): with fp16 weights
  the logits are rounded to fp16 by `gemv_f16_rdna2` and cast afterwards; with
  bf16 weights tier 6 (`torch.mm(..., out_dtype=fp32)`) runs rocBLAS
  MT128x32 GSU3 at about 250 us per call.
- **Numerics:** fp32 FMA in an order fixed by K alone. The output is
  bit-identical run to run and **batch invariant**: row m of an M-row call
  equals that row computed alone, so a request's logits do not depend on what
  else is in the decode batch. Not bit-equal to rocBLAS (different, fixed
  summation order), so turning a switch on is a numerics change: it needs the
  quality gate of `.github/CONTRIBUTING.md`, not the token-exact gate.
- **Reach:** gfx10x only (`on_gfx10x()`), behind the switches. fp16 dense
  GEMMs keep `gemv_f16_rdna2`; other arches and the flag-off paths are
  unchanged.

## Order of operations

Per output column n and row m (wave32, one wave per 1, 2 or 4 columns):

1. Lane l owns the 8-element K chunks starting at `l*8 + j*256`, j ascending.
2. Inside a chunk, elements ascending, each one `fmaf(x, w, acc)` into an
   fp32 accumulator (bf16 and fp16 inputs are widened exactly).
3. Wave reduction: `__shfl_xor` butterfly at offsets 16, 8, 4, 2, 1.
4. Bias, if any, as one fp32 add.
5. One round-to-nearest-even cast to the output dtype (or none for fp32).

The columns-per-wave count (1, 2 or 4, picked from N and the CU count) only
decides which wave owns a column; no step above depends on it. Nothing depends
on M, the grid or scheduling.

## Measurements (DeepSeek V4.1 Flash, 4x V620, TP4/EP4, bf16)

These come from the out-of-tree version of the same kernel (identical
arithmetic, applied through hooks), not from a receipt of this branch.

| Shape (M x N x K) | rocBLAS | this kernel |
|---|---|---|
| 1 x 1152 x 5120 bf16 | 1.149 ms (10 GB/s) | 0.038 ms (314 GB/s) |
| router 4 x 384 x 5120, fp32 out | ~250 us (tier 6) | GEMV path |

Server, c=1 decode, greedy, deterministic 10/10 against its own reference:
routing the router through the kernel moved c=1 from 16.3 to 18.6 tok/s and
c=2 from 22.6 to 25.3 tok/s, with prefill unchanged (443 / 407 tok/s at 2K /
8.3K prompt tokens). Each switch on its own still needs a receipt on this tree.

## Not covered

- fp32 activations (DeepSeek V4 mHC pre-projection) and grouped einsums
  (`wo_a`): model-local call sites, not `rocm_unquantized_gemm`.
- More than 8 rows: rocBLAS with TunableOp rows, as before.
