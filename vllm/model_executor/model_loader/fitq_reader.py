# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal mmap reader for Morrowmake FITQ v1 (``*.fitq``) checkpoints.

Implements container parsing and zero-copy payload slicing per Morrowmake
FITQ Specification v1 (https://github.com/Morrowmake/fitq).
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import mmap
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

FORMAT_MAGIC = b"FITQ\x01\x00\x00\x00"
FILE_EXTENSION = ".fitq"

CODE_NAME_TO_ID: dict[str, int] = {
    "t2": 0,
    "t2p5": 1,
    "t3": 2,
    "t3p5": 3,
    "t4": 4,
    "t5": 5,
    "t6": 6,
}

CODE_WORDS: dict[int, int] = {
    0: 16,
    1: 20,
    2: 24,
    3: 28,
    4: 32,
    5: 40,
    6: 48,
}

CODE_CENTRE_256: dict[int, int] = {
    0: 32347,
    1: 32347,
    2: 32347,
    3: 5376,
    4: 7296,
    5: 29312,
    6: 28800,
}

_EXACT_DTYPE_MAP: dict[str, tuple[str, torch.dtype | None]] = {
    "BOOL": ("?", torch.bool),
    "U8": ("u1", torch.uint8),
    "I8": ("i1", torch.int8),
    "U16": ("<u2", None),
    "I16": ("<i2", torch.int16),
    "U32": ("<u4", None),
    "I32": ("<i4", torch.int32),
    "U64": ("<u8", None),
    "I64": ("<i8", torch.int64),
    "F16": ("<f2", torch.float16),
    "BF16": ("<u2", torch.bfloat16),
    "F32": ("<f4", torch.float32),
    "F64": ("<f8", torch.float64),
}


def _align64(x: int) -> int:
    return (x + 63) // 64 * 64


def find_fitq_file(model_path: str | os.PathLike[str]) -> Path | None:
    """Return the unique ``*.fitq`` file in ``model_path``, or ``None``."""
    p = Path(model_path)
    if p.is_file():
        return p if p.name.endswith(FILE_EXTENSION) else None
    if not p.is_dir():
        return None
    fitqs = sorted(
        f for f in p.iterdir() if f.is_file() and f.name.endswith(FILE_EXTENSION)
    )
    if len(fitqs) > 1:
        raise ValueError(
            f"FITQ folder {p} must contain a single *.fitq file, found {len(fitqs)}"
        )
    return fitqs[0] if fitqs else None


def resolve_fitq_file(
    model_path: str | os.PathLike[str],
    *,
    download_dir: str | None = None,
    revision: str | None = None,
    local_files_only: bool = True,
) -> Path | None:
    """Resolve a ``*.fitq`` file from a local path or Hugging Face repo ID."""
    resolved = find_fitq_file(model_path)
    if resolved is not None:
        return resolved
    if Path(model_path).exists():
        return None
    from vllm.transformers_utils.repo_utils import hf_api

    try:
        snap_dir = hf_api().snapshot_download(
            repo_id=str(model_path),
            allow_patterns=["*.fitq"],
            cache_dir=download_dir,
            revision=revision,
            local_files_only=local_files_only,
        )
    except Exception:
        if local_files_only:
            return None
        raise
    return find_fitq_file(snap_dir)


class FitqReader:
    """Zero-copy mmap reader for a single ``*.fitq`` checkpoint file."""

    def __init__(self, path: str | os.PathLike[str], *, verify_header: bool = True):
        resolved = find_fitq_file(path)
        if resolved is None:
            raise FileNotFoundError(f"No {FILE_EXTENSION} file found at {path!r}")
        self.path = resolved
        self.folder = resolved.parent
        self.size = resolved.stat().st_size
        self._mm: mmap.mmap | None = None
        try:
            with resolved.open("rb") as fp:
                hdr16 = fp.read(16)
                if len(hdr16) != 16 or hdr16[:8] != FORMAT_MAGIC:
                    raise ValueError(f"Invalid FITQ magic in {resolved}")
                hlen = struct.unpack("<Q", hdr16[8:16])[0]
                if 16 + hlen > self.size:
                    raise ValueError(f"Truncated FITQ header in {resolved}")
                hbytes = fp.read(hlen)
                if len(hbytes) != hlen:
                    raise ValueError(f"Short read on FITQ header in {resolved}")
                self.header: dict[str, Any] = json.loads(hbytes.decode("utf-8"))
                self.payload0: int = _align64(16 + hlen)
                if self.header.get("format") != "FITQ":
                    raise ValueError(f"Unexpected FITQ format tag in {resolved}")
                if verify_header:
                    self._validate_bounds()
                self._mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self.close()
            raise

    @property
    def tensors(self) -> dict[str, dict[str, Any]]:
        return self.header["tensors"]

    @property
    def meta(self) -> dict[str, Any]:
        return self.header.get("meta", {})

    def _validate_bounds(self) -> None:
        plen = self.size - self.payload0
        for name, rec in self.tensors.items():
            for p_name, (off, nbytes) in rec.get("parts", {}).items():
                if off < 0 or nbytes < 0 or off + nbytes > plen:
                    raise ValueError(
                        f"FITQ part out of bounds: {name}.{p_name} "
                        f"off={off} bytes={nbytes} plen={plen}"
                    )

    def abs_offset(self, name: str, part_name: str) -> int:
        """Return absolute byte offset inside the ``.fitq`` file."""
        off, _ = self.tensors[name]["parts"][part_name]
        return self.payload0 + int(off)

    def part_bytes(self, name: str, part_name: str) -> memoryview:
        assert self._mm is not None
        off, nbytes = self.tensors[name]["parts"][part_name]
        a = self.payload0 + int(off)
        return memoryview(self._mm)[a : a + int(nbytes)]

    def part_array(
        self, name: str, part_name: str, dtype: np.dtype | str = np.uint8
    ) -> np.ndarray:
        """Return a zero-copy 1D NumPy view over one tensor part."""
        assert self._mm is not None
        off, nbytes = self.tensors[name]["parts"][part_name]
        a = self.payload0 + int(off)
        dt = np.dtype(dtype)
        return np.frombuffer(
            self._mm, dtype=dt, count=int(nbytes) // dt.itemsize, offset=a
        )

    def sign_bits_i32(self, sign_name: str | None, length: int) -> torch.Tensor:
        """Return packed 32-bit sign words as CPU ``torch.int32`` tensor."""
        nwords = (length + 31) // 32
        if not sign_name:
            return torch.empty(0, dtype=torch.int32)
        arr = self.part_array(sign_name, "bits", "<u4")
        if arr.size != nwords:
            raise ValueError(
                f"Sign vector {sign_name} length mismatch: {arr.size} != {nwords}"
            )
        return torch.from_numpy(arr.view(np.int32).copy())

    def out_signs_i32(self, name: str) -> torch.Tensor:
        """Return packed ``out_signs`` for a packed/plain8 matrix as CPU int32."""
        rec = self.tensors[name]
        if int(rec.get("rot_out", 1)) <= 1:
            return torch.empty(0, dtype=torch.int32)
        arr = self.part_array(name, "out_signs", "<u4")
        return torch.from_numpy(arr.view(np.int32).copy())

    def decode_exact(self, name: str) -> torch.Tensor:
        """Decode an ``exact`` record into a CPU PyTorch tensor."""
        rec = self.tensors[name]
        if rec["kind"] != "exact":
            raise ValueError(f"Expected exact tensor for {name}, got {rec['kind']}")
        dt_name = rec["dtype"]
        shape = tuple(rec["shape"])
        if dt_name not in _EXACT_DTYPE_MAP:
            raise ValueError(f"Unsupported FITQ exact dtype {dt_name!r} on {name}")
        np_dt, torch_dt = _EXACT_DTYPE_MAP[dt_name]
        arr = self.part_array(name, "data", np_dt).reshape(shape).copy()
        if dt_name == "BF16":
            return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
        if dt_name == "U16":
            return torch.from_numpy(arr.astype(np.int32))
        if dt_name == "U32":
            return torch.from_numpy(arr.astype(np.int64))
        if dt_name == "U64":
            return torch.from_numpy(arr.astype(np.int64))
        assert torch_dt is not None
        return torch.from_numpy(arr)

    def decode_int8row_chunk(
        self, name: str, row_start: int, row_end: int, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """Decode rows ``[row_start, row_end)`` of an ``int8row`` tensor."""
        rec = self.tensors[name]
        nrows, ncols = map(int, rec["shape"])
        if not (0 <= row_start <= row_end <= nrows):
            raise ValueError(
                f"Invalid chunk [{row_start}, {row_end}) for {name} rows={nrows}"
            )
        scale_all = self.part_array(name, "scale", "<u2")[row_start:row_end]
        scale = torch.from_numpy(scale_all.copy()).view(torch.float16).float()
        u8_all = self.part_array(name, "u8", np.uint8).reshape(nrows, ncols)
        u8 = torch.from_numpy(u8_all[row_start:row_end].copy()).float()
        vals = (u8 - 128.0) * scale.unsqueeze(1)
        return vals.to(out_dtype)

    def verify_sha256(self) -> str:
        """Compute full-file SHA-256 hex digest (slow on 100GB+ files)."""
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        return h.hexdigest()

    def close(self) -> None:
        mm = self._mm
        if mm is not None:
            self._mm = None
            try:
                mm.close()
            except BufferError:
                gc.collect()
                with contextlib.suppress(BufferError):
                    mm.close()

    def __enter__(self) -> FitqReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
