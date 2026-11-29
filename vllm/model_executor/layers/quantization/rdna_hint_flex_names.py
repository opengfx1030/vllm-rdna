# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ``quant_method`` names of hi2 / rdna_hint_flex checkpoints, in one place.

``RDNA_HINT_FLEX_QUANT_METHOD`` is the legacy v3.2 name. Earlier names stay in
``RDNA_HINT_FLEX_QUANT_METHOD_ALIASES`` so checkpoints written with them keep
loading (``hadamard_int2``: the name of the first quantizer releases).
``HI2_QUANT_METHOD`` (``"hi2"``) is the v4.0/v4.1 (``1D FWHT-128``) method, with
``"rdna_hint_flex_v4"`` retained as a read alias.
No imports here: the quantization registry imports this module at startup.
"""

RDNA_HINT_FLEX_QUANT_METHOD = "rdna_hint_flex"
RDNA_HINT_FLEX_QUANT_METHOD_ALIASES: tuple[str, ...] = ("hadamard_int2",)
RDNA_HINT_FLEX_QUANT_METHOD_NAMES: tuple[str, ...] = (
    RDNA_HINT_FLEX_QUANT_METHOD,
    *RDNA_HINT_FLEX_QUANT_METHOD_ALIASES,
)

HI2_QUANT_METHOD = "hi2"
HI2_QUANT_METHOD_ALIASES: tuple[str, ...] = ("rdna_hint_flex_v4",)
HI2_QUANT_METHOD_NAMES: tuple[str, ...] = (
    HI2_QUANT_METHOD,
    *HI2_QUANT_METHOD_ALIASES,
)
