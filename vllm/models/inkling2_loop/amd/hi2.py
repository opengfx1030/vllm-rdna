# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility re-export of shared HI2 v4.0/v4.1 helpers."""

from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    CODEBOOKS as CODEBOOKS,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    FIELDS as FIELDS,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    K_MULTIPLE as K_MULTIPLE,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    NBITS as NBITS,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    OPTIONAL_FIELDS as OPTIONAL_FIELDS,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    SEED_COL as SEED_COL,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    STACK_FIELDS as STACK_FIELDS,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    STACK_GROUPS as STACK_GROUPS,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    TILE as TILE,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    __all__ as _UTILS_ALL,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    _quant_pertok_sym_i8 as _quant_pertok_sym_i8,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    canonicalize_stack as canonicalize_stack,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    clamped_swiglu as clamped_swiglu,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    codebook_fp16 as codebook_fp16,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    dequantize_stored_rows as dequantize_stored_rows,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    dequantize_stored_rows_i8_blane as dequantize_stored_rows_i8_blane,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    group_rows_by_nbits as group_rows_by_nbits,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    infer_k as infer_k,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    pack_cb3_perm as pack_cb3_perm,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    pack_codebooks_i8 as pack_codebooks_i8,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    parse_tensor_name as parse_tensor_name,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    part_rows as part_rows,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    reference_moe as reference_moe,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    reference_moe_a8 as reference_moe_a8,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    repack_int3_soa as repack_int3_soa,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    repack_kfirst as repack_kfirst,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    repack_kfirst_i8_blane as repack_kfirst_i8_blane,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    rot_activation_1d as rot_activation_1d,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    slice_stack as slice_stack,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    softcapped_swiglu as softcapped_swiglu,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    swiglu_activation as swiglu_activation,
)
from vllm.model_executor.layers.quantization.utils.hi2_v4_utils import (
    validate_stack as validate_stack,
)

__all__ = list(_UTILS_ALL)
