# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for head_exchange._pack and _merge."""

import os

import pytest
import triton.compiler
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components.head_exchange import _merge, _pack


@pytest.mark.parametrize(
    ("world", "local", "dim"),
    [
        (4, 8, 256),   # Mistral-5 Flash RoCE DCP (heads=32, dim=256, W=4)
        (4, 16, 512),  # GLM-5.3 RoCE DCP (heads=64, dim=512, W=4)
    ],
)
def test_head_exchange_sm120_ptx_emits_evict_first_loads_only(world, local, dim):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")

    pack_compiled = triton.compiler.compile(
        ASTSource(
            fn=_pack,
            signature={
                "Partial": "*bf16",
                "Lse": "*fp32",
                "Send": "*bf16",
                "SendLse": "*fp32",
                "Rank": "*i64",
                "send_stride": "i32",
                "send_lse_stride": "i32",
            },
            constexprs={"WORLD": world, "LOCAL": local, "DIM": dim},
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    pack_ptx = pack_compiled.asm["ptx"]
    assert any("ld.global" in line and "evict_first" in line for line in pack_ptx.splitlines())
    assert not any("st.global" in line and "evict_first" in line for line in pack_ptx.splitlines())

    merge_compiled = triton.compiler.compile(
        ASTSource(
            fn=_merge,
            signature={
                "Received": "*bf16",
                "ReceivedLse": "*fp32",
                "Partial": "*bf16",
                "Lse": "*fp32",
                "Output": "*bf16",
                "Rank": "*i64",
                "received_stride": "i32",
                "received_lse_stride": "i32",
                "pack_stride": "i32",
                "pack_lse_stride": "i32",
            },
            constexprs={"WORLD": world, "LOCAL": local, "DIM": dim},
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    merge_ptx = merge_compiled.asm["ptx"]
    evict_loads = [line for line in merge_ptx.splitlines() if "ld.global" in line and "evict_first" in line]
    evict_stores = [line for line in merge_ptx.splitlines() if "st.global" in line and "evict_first" in line]
    assert len(evict_loads) >= 2, f"expected >=2 evict_first ld.global in _merge PTX, got {len(evict_loads)}"
    assert len(evict_stores) == 0, f"expected Output store in _merge to retain default L2 policy, got {len(evict_stores)}"
