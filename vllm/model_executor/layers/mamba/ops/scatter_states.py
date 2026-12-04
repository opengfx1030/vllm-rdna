# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup import WarmupIntRange
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.platforms import current_platform
from vllm.platforms.rdna import on_rdna2_hip
from vllm.triton_utils import tl, triton


@triton.jit
def _scatter_states_kernel(
    state_ptr,
    src_ptr,
    indices_ptr,
    stride_state_batch,
    stride_src_batch,
    stride_indices,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    state_idx = tl.load(indices_ptr + batch_idx * stride_indices).to(tl.int64)
    values = tl.load(src_ptr + batch_idx * stride_src_batch + offsets, mask=mask)
    tl.store(state_ptr + state_idx * stride_state_batch + offsets, values, mask=mask)


def _scatter_states_warmup_inputs(
    *,
    state_shape: tuple[int, ...],
    state_dtype: torch.dtype,
    indices_dtype: torch.dtype,
    max_num_tokens: int,
    src_dtype: torch.dtype | None = None,
) -> dict[str, object]:
    num_tokens: Any = WarmupIntRange(1, max_num_tokens + 1)
    return dict(
        state=TritonWarmupTensor(
            state_dtype,
            shape=(1,) + state_shape,
        ),
        src=TritonWarmupTensor(
            src_dtype or state_dtype,
            shape=(num_tokens,) + state_shape,
        ),
        indices=TritonWarmupTensor(
            indices_dtype,
            shape=(num_tokens,),
        ),
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_scatter_states_kernel,
    warmup_inputs=_scatter_states_warmup_inputs,
)
def _scatter_states_triton(
    state: torch.Tensor,
    src: torch.Tensor,
    indices: torch.Tensor,
) -> DispatchSpec:
    assert state.ndim >= 2
    assert state.is_cuda or state.is_xpu
    assert src.ndim == state.ndim
    assert indices.ndim == 1
    assert indices.device == state.device
    assert src.shape[1:] == state.shape[1:]
    assert src.shape[0] == indices.shape[0]
    assert indices.dtype in (torch.int32, torch.int64)

    row_size = state[0].numel()
    assert state[0].is_contiguous()
    assert src[0].is_contiguous()
    block_size = min(triton.next_power_of_2(row_size), 1024)
    grid = (triton.cdiv(row_size, block_size), indices.numel())
    return grid, dict(
        stride_state_batch=state.stride(0),
        stride_src_batch=src.stride(0),
        stride_indices=indices.stride(0),
        row_size=row_size,
        BLOCK_SIZE=block_size,
        num_warps=8,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )


def _use_rdna2_hip_scatter() -> bool:
    return (
        on_rdna2_hip()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "scatter_states_rdna2")
    )


class _ScatterStatesDispatcher:
    """Scatter ``src`` rows into ``state`` at ``indices`` (in place).

    Equivalent to ``state[indices] = src`` but non-atomic and bandwidth-bound,
    since mamba cache slots are unique per sequence. ``gather_initial_states``
    is the read-side counterpart.
    """

    def __call__(
        self,
        state: torch.Tensor,
        src: torch.Tensor,
        indices: torch.Tensor,
    ) -> None:
        if _use_rdna2_hip_scatter() and state.is_cuda:
            assert state.ndim >= 2
            assert src.ndim == state.ndim
            assert indices.ndim == 1
            assert indices.device == state.device
            assert src.shape[1:] == state.shape[1:]
            assert src.shape[0] == indices.shape[0]
            assert indices.dtype in (torch.int32, torch.int64)
            assert state[0].is_contiguous()
            assert src[0].is_contiguous()
            torch.ops._rocm_C.scatter_states_rdna2(state, src, indices)
            return
        _scatter_states_triton(state, src, indices)

    def register_warmup(self, *args: Any, **kwargs: Any) -> Any:
        if _use_rdna2_hip_scatter():
            return None
        return _scatter_states_triton.register_warmup(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(_scatter_states_triton, name)


scatter_states = _ScatterStatesDispatcher()
