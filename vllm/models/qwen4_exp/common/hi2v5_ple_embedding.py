# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HI2 v5.0 signed ``int8row`` PLE storage for pinned-host/UVA embeddings."""

from __future__ import annotations

import ctypes
import logging
from contextlib import ExitStack
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

from vllm import _custom_ops as ops
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .ngram_embedding import Qwen4ExpPLEEmbedding, Qwen4ExpPLEEmbeddingMethod

logger = logging.getLogger(__name__)


def _int8row_lookup_available() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx10x

    return (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "hi2v5_int8row_lookup_rdna2")
    )


class Qwen4ExpPLEHI2V5Int8RowEmbeddingMethod(Qwen4ExpPLEEmbeddingMethod):
    """Store HI2 v5 ``int8row`` PLE rows + fp16 row scales and decode on lookup."""

    lookup_dequantizes = True
    CHUNK_ROWS = 65536

    def __init__(self, payload: dict[str, Any]) -> None:
        required = {"prefix", "rows", "width", "shards"}
        if not isinstance(payload, dict) or not required.issubset(payload):
            raise ValueError("invalid HI2 v5 int8row PLE payload descriptor")
        self.payload = payload
        self.prefix = str(payload["prefix"])
        self.rows = int(payload["rows"])
        self.width = int(payload["width"])
        self.shards: list[dict[str, Any]] = list(payload["shards"])
        if self.rows <= 0 or self.width <= 0 or not self.shards:
            raise ValueError("invalid HI2 v5 int8row PLE payload bounds")

    def create_weights(
        self,
        layer: Any,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype, extra_weight_attrs
        if input_size_per_partition != self.width:
            raise ValueError(
                f"HI2 v5 int8row width {self.width} != PLE embedding width "
                f"{input_size_per_partition}"
            )
        n = sum(output_partition_sizes)
        for name, cols, dtype in (
            ("weight", self.width, torch.int8),
            ("weight_scale", 1, torch.float16),
        ):
            param = nn.Parameter(
                layer.allocate_embedding_weight(n, cols, dtype), requires_grad=False
            )
            set_weight_attrs(param, {"input_dim": 1, "output_dim": 0})
            layer.register_parameter(name, param)

    def process_weights_after_loading(self, layer: Any) -> None:
        if layer.weight.numel() == 0:
            return
        start = int(layer.shard_indices.org_vocab_start_index)
        end = int(layer.shard_indices.org_vocab_end_index)
        if not (0 <= start <= end <= self.rows):
            raise ValueError(
                f"HI2 v5 PLE rank range [{start}, {end}) exceeds table rows {self.rows}"
            )
        count = end - start
        if layer.weight.shape[0] < count or layer.weight.shape[1] != self.width:
            raise ValueError("allocated HI2 v5 PLE weight storage mismatch")
        if layer.weight_scale.shape[0] < count:
            raise ValueError("allocated HI2 v5 PLE scale storage mismatch")

        layer.weight.data.zero_()
        layer.weight_scale.data.zero_()
        if count == 0:
            return
        dst_i8 = layer.weight.data.view(torch.int8)
        dst_sc = layer.weight_scale.data.view(torch.float16).view(-1)

        with ExitStack() as stack:
            handles: dict[str, Any] = {}

            def _open(path: str) -> Any:
                h = handles.get(path)
                if h is None:
                    h = stack.enter_context(
                        safe_open(path, framework="pt", device="cpu")
                    )
                    handles[path] = h
                return h

            for sh in self.shards:
                sh_start = int(sh["start"])
                sh_rows = int(sh["rows"])
                sh_end = sh_start + sh_rows
                ov0 = max(start, sh_start)
                ov1 = min(end, sh_end)
                if ov0 >= ov1:
                    continue
                src_r0 = ov0 - sh_start
                n_ov = ov1 - ov0
                dst_r0 = ov0 - start

                sc_slice = _open(sh["scale_file"]).get_slice(sh["scale_key"])
                dst_sc[dst_r0 : dst_r0 + n_ov].copy_(
                    sc_slice[src_r0 : src_r0 + n_ov].to(torch.float16).reshape(-1)
                )

                i8_slice = _open(sh["i8_file"]).get_slice(sh["i8_key"])
                for c0 in range(0, n_ov, self.CHUNK_ROWS):
                    cnt = min(self.CHUNK_ROWS, n_ov - c0)
                    dst_i8[dst_r0 + c0 : dst_r0 + c0 + cnt].copy_(
                        i8_slice[src_r0 + c0 : src_r0 + c0 + cnt].to(torch.int8)
                    )

    def lookup_dtype(self, layer: Any) -> torch.dtype:
        return layer.params_dtype

    def embedding(self, layer: Any, input_: torch.Tensor) -> torch.Tensor:
        flat_ids = input_.reshape(-1).contiguous()
        if (
            _int8row_lookup_available()
            and layer.params_dtype == torch.float16
            and input_.is_cuda
            and layer.weight.is_cuda
            and flat_ids.dtype in (torch.int32, torch.int64)
        ):
            out = torch.empty(
                (flat_ids.numel(), self.width),
                dtype=torch.float16,
                device=input_.device,
            )
            ops.hi2v5_int8row_lookup_rdna2(
                layer.weight.view(torch.int8),
                layer.weight_scale.view(torch.float16).reshape(-1),
                flat_ids,
                out,
                0,
                -1,
            )
            return out.view(*input_.shape, self.width)

        i8 = layer.weight[input_].to(torch.float32)
        sc = layer.weight_scale[input_].to(torch.float32)
        return (i8 * sc).to(layer.params_dtype)

    def dequantize(
        self, layer: Any, embeddings: torch.Tensor, output_dtype: torch.dtype
    ) -> torch.Tensor:
        del layer
        return embeddings.to(output_dtype)

    def lookup_from_pinned(
        self, layer: Any, ids: torch.Tensor, output: torch.Tensor
    ) -> None:
        if (
            _int8row_lookup_available()
            and output.dtype == torch.float16
            and output.is_cuda
            and output.is_contiguous()
            and ids.is_cuda
            and ids.dtype in (torch.int32, torch.int64)
        ):
            ops.hi2v5_int8row_lookup_rdna2(
                layer._uva_weight.view(torch.int8),
                layer._uva_scale.view(torch.float16).reshape(-1),
                ids.reshape(-1).contiguous(),
                output,
                int(layer.shard_indices.org_vocab_start_index),
                int(layer.shard_indices.org_vocab_end_index),
            )
            return

        _lookup_hi2v5_int8row_from_pinned[(ids.numel(),)](
            layer._uva_weight,
            layer._uva_scale.view(torch.float16),
            ids,
            output,
            self.width,
            int(layer.shard_indices.org_vocab_start_index),
            int(layer.shard_indices.org_vocab_end_index),
            BLOCK_D=triton.next_power_of_2(self.width),
        )


@triton.jit
def _lookup_hi2v5_int8row_from_pinned(
    weight_ptr,
    scale_ptr,
    ids_ptr,
    output_ptr,
    WIDTH: tl.constexpr,
    START: tl.constexpr,
    END: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(ids_ptr + row).to(tl.int64)
    in_range = (token >= START) & (token < END)
    local = tl.where(in_range, token - START, 0)
    d = tl.arange(0, BLOCK_D)
    mask = in_range & (d < WIDTH)
    i8 = tl.load(weight_ptr + local * WIDTH + d, mask=mask, other=0).to(tl.float32)
    sc = tl.load(scale_ptr + local, mask=in_range, other=0.0).to(tl.float32)
    vals = tl.where(mask, i8 * sc, 0.0)
    tl.store(output_ptr + row * WIDTH + d, vals, mask=d < WIDTH)


class Hi2v5NgramTable:
    """Shard-mmapped HI2 v5 ``int8row`` PLE table for pure-disk / sidecar reads."""

    layout = "hi2v5_int8row"
    is_int8row = True
    is_fp8 = False

    def __init__(self, payload: dict[str, Any]) -> None:
        required = {"rows", "width", "shards"}
        if not isinstance(payload, dict) or not required.issubset(payload):
            raise ValueError("invalid HI2 v5 int8row PLE payload descriptor")
        self.total_rows = int(payload["rows"])
        self.width = int(payload["width"])
        shards = list(payload["shards"])
        if self.total_rows <= 0 or self.width <= 0 or not shards:
            raise ValueError("invalid HI2 v5 int8row PLE payload bounds")

        self.n_shards = len(shards)
        self._handles: list[Any] = []
        self._handle_map: dict[str, Any] = {}
        self.shard_files: list[str] = []
        seen_files: set[str] = set()
        self._q: list[torch.Tensor] = []
        self._s: list[torch.Tensor] = []
        self._q_np: list[np.ndarray] = []
        self._s_np: list[np.ndarray] = []
        starts: list[int] = []
        ends: list[int] = []
        row_counts: list[int] = []

        def _open(path: str) -> Any:
            h = self._handle_map.get(path)
            if h is None:
                h = safe_open(path, framework="pt", device="cpu")
                self._handle_map[path] = h
                self._handles.append(h)
            if path not in seen_files:
                seen_files.add(path)
                self.shard_files.append(path)
            return h

        for sh in shards:
            sh_start = int(sh["start"])
            sh_rows = int(sh["rows"])
            i8_t = _open(sh["i8_file"]).get_tensor(sh["i8_key"])
            if i8_t.dtype != torch.int8:
                i8_t = i8_t.to(torch.int8)
            sc_t = _open(sh["scale_file"]).get_tensor(sh["scale_key"]).reshape(-1)
            if sc_t.dtype != torch.float16:
                sc_t = sc_t.to(torch.float16)
            self._q.append(i8_t)
            self._s.append(sc_t)
            self._q_np.append(i8_t.numpy())
            self._s_np.append(sc_t.numpy())
            starts.append(sh_start)
            ends.append(sh_start + sh_rows)
            row_counts.append(sh_rows)

        self._starts = np.asarray(starts, dtype=np.int64)
        self._ends = np.asarray(ends, dtype=np.int64)
        self._starts_t = torch.tensor(starts, dtype=torch.int64)
        self._ends_t = torch.tensor(ends, dtype=torch.int64)
        rps0 = row_counts[0]
        if self.n_shards == 1 or (
            all(r == rps0 for r in row_counts[:-1])
            and all(s == k * rps0 for k, s in enumerate(starts))
        ):
            self._uniform_rps: int | None = rps0
        else:
            self._uniform_rps = None

    def populate_page_tables(self) -> bool:
        """``madvise(MADV_POPULATE_READ)`` every mapped ``int8row`` shard."""
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
        except OSError:
            return False
        MADV_POPULATE_READ = 22
        for arr in self._q_np + self._s_np:
            base = arr.ctypes.data
            off = base & 4095
            rc = libc.madvise(
                ctypes.c_void_p(base - off),
                ctypes.c_size_t(arr.nbytes + off),
                MADV_POPULATE_READ,
            )
            if rc != 0:
                logger.warning(
                    "HI2 v5 PLE populate: madvise failed (errno %d)",
                    ctypes.get_errno(),
                )
                return False
        return True

    def gather_rows_small(self, ids: Any, out: np.ndarray) -> None:
        """Gather and dequantize ``ids`` from mmapped shards to f32 ``out``."""
        ids_arr = np.asarray(ids, dtype=np.int64).reshape(-1)
        n = int(ids_arr.shape[0])
        if n == 0:
            return
        raw = np.empty((n, self.width), dtype=np.int8)
        scl = np.empty((n,), dtype=np.float16)
        q_np, s_np = self._q_np, self._s_np
        valid = (ids_arr >= 0) & (ids_arr < self.total_rows)
        all_valid = bool(valid.all())
        if not all_valid:
            raw.fill(0)
            scl.fill(0)

        rps = self._uniform_rps
        if rps is not None:
            for k in range(n):
                if all_valid or valid[k]:
                    i = int(ids_arr[k])
                    sh = i // rps
                    row = i - sh * rps
                    raw[k] = q_np[sh][row]
                    scl[k] = s_np[sh][row]
        else:
            starts = self._starts
            sh_idx = np.searchsorted(self._ends, ids_arr, side="right")
            for k in range(n):
                if all_valid or valid[k]:
                    sh = int(sh_idx[k])
                    row = int(ids_arr[k] - starts[sh])
                    raw[k] = q_np[sh][row]
                    scl[k] = s_np[sh][row]

        np.multiply(
            raw.astype(np.float32),
            scl.astype(np.float32)[:, None],
            out=out[:n],
        )

    def gather_into(self, ids: torch.Tensor, out: torch.Tensor) -> None:
        """Gather ``ids`` from disk shards into ``out`` ([N, width])."""
        flat_ids = ids.reshape(-1).long()
        n = int(flat_ids.numel())
        if n == 0:
            return
        if not out.is_cuda and n <= 1024:
            f32 = np.empty((n, self.width), dtype=np.float32)
            self.gather_rows_small(flat_ids.cpu().numpy(), f32)
            out.reshape(n, self.width).copy_(torch.from_numpy(f32))
            return

        ids_cpu = flat_ids.cpu()
        valid = (ids_cpu >= 0) & (ids_cpu < self.total_rows)
        out_cpu = torch.zeros((n, self.width), dtype=out.dtype)
        if bool(valid.any()):
            v_pos = valid.nonzero(as_tuple=False).reshape(-1)
            v_ids = ids_cpu[v_pos]
            if self._uniform_rps is not None:
                rps = self._uniform_rps
                shard = v_ids // rps
                local = v_ids - shard * rps
            else:
                shard = torch.bucketize(v_ids, self._ends_t, right=True)
                local = v_ids - self._starts_t[shard]
            order = torch.argsort(shard)
            s_sorted = shard[order]
            l_sorted = local[order]
            pos_sorted = v_pos[order]
            uniq, counts = torch.unique_consecutive(s_sorted, return_counts=True)
            cur = 0
            for s, c in zip(uniq.tolist(), counts.tolist()):
                sel = l_sorted[cur : cur + c]
                i8 = self._q[s].index_select(0, sel).to(torch.float32)
                sc = self._s[s].index_select(0, sel).to(torch.float32).unsqueeze(-1)
                out_cpu[pos_sorted[cur : cur + c]] = (i8 * sc).to(out.dtype)
                cur += c
        out.reshape(n, self.width).copy_(out_cpu)


class Qwen4ExpPLEHI2V5DiskOffloadEmbedding(Qwen4ExpPLEEmbedding):
    """Zero-table disk-mmapped HI2 v5 ``int8row`` PLE embedding staged to GPU."""

    supports_prefetch = False
    _is_hi2v5_disk_offload = True

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        params_dtype: torch.dtype,
        padding_size: int,
        prefix: str,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
        num_ngram_heads: int = 1,
        max_total_tokens: int = 0,
        data_parallel_rank: int = 0,
        reduce_results: bool = True,
    ) -> None:
        del reduce_results
        if not isinstance(embedding_method, Qwen4ExpPLEHI2V5Int8RowEmbeddingMethod):
            raise TypeError(
                "Qwen4ExpPLEHI2V5DiskOffloadEmbedding requires "
                "Qwen4ExpPLEHI2V5Int8RowEmbeddingMethod"
            )
        super().__init__(
            num_embeddings,
            embedding_dim,
            params_dtype=params_dtype,
            padding_size=padding_size,
            prefix=prefix,
            embedding_method=embedding_method,
            num_ngram_heads=num_ngram_heads,
            max_total_tokens=max_total_tokens,
            data_parallel_rank=data_parallel_rank,
            reduce_results=False,
        )
        self._table = Hi2v5NgramTable(embedding_method.payload)
        self._num_ngram_heads = int(num_ngram_heads)
        self._output_dim = self._num_ngram_heads * self.embedding_dim
        max_rows = max(1, int(max_total_tokens))
        shape = (max_rows, self._num_ngram_heads)
        dev = self.weight.device
        pin = dev.type == "cuda"
        self._host_ids = torch.empty(
            shape, dtype=torch.int64, device="cpu", pin_memory=pin
        )
        self._host_rows = torch.empty(
            (*shape, self.embedding_dim),
            dtype=params_dtype,
            device="cpu",
            pin_memory=pin,
        )
        self._gpu_rows = torch.zeros(
            (*shape, self.embedding_dim),
            dtype=params_dtype,
            device=dev,
        )

    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        del num_embeddings
        return torch.empty(0, embedding_dim, dtype=dtype)

    def stage_ids(self, ngram_ids: torch.Tensor, num_tokens: int) -> None:
        """Copy ``ngram_ids[:num_tokens]`` to host, gather from disk, H2D to GPU."""
        if num_tokens <= 0:
            return
        if ngram_ids.is_cuda and not self._gpu_rows.is_cuda:
            self._gpu_rows = self._gpu_rows.to(ngram_ids.device)
        n_tok = int(num_tokens)
        n_rows = n_tok * self._num_ngram_heads
        if ngram_ids.is_cuda:
            self._host_ids[:n_tok].copy_(ngram_ids[:n_tok])
        else:
            self._host_ids[:n_tok].copy_(ngram_ids[:n_tok])
        ids_np = self._host_ids[:n_tok].reshape(-1).numpy()
        host_slice = self._host_rows[:n_tok].reshape(n_rows, self.embedding_dim)
        if n_rows <= 64:
            f32 = np.empty((n_rows, self.embedding_dim), dtype=np.float32)
            self._table.gather_rows_small(ids_np, f32)
            host_slice.copy_(torch.from_numpy(f32))
        else:
            uniq_np, inv_np = np.unique(ids_np, return_inverse=True)
            f32 = np.empty((uniq_np.shape[0], self.embedding_dim), dtype=np.float32)
            self._table.gather_rows_small(uniq_np, f32)
            gathered = f32[inv_np]
            host_slice.copy_(torch.from_numpy(gathered))
        self._gpu_rows[:n_tok].copy_(self._host_rows[:n_tok], non_blocking=True)

    def staged_rows(self, num_tokens: int) -> torch.Tensor:
        """Return fixed-address GPU buffer slice ``[:num_tokens]`` for CUDA graphs."""
        return self._gpu_rows[:num_tokens].reshape(num_tokens, self._output_dim)

    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        del ngram_ids
        return None

    def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
        del total_tokens
        raise RuntimeError(
            "HI2 v5 disk-offload PLE embedding does not support prefetch"
        )

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        return self.staged_rows(ngram_ids.shape[0])
