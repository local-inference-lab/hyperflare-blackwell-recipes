# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for head_exchange._pack and _merge."""

import os
import re

import pytest
import triton.compiler
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components.head_exchange import _merge, _pack


@pytest.mark.parametrize("local,dim", [(8, 72), (8, 136), (8, 256), (16, 512), (16, 576)])
@pytest.mark.parametrize("kernel", [_pack, _merge], ids=["pack", "merge"])
def test_head_exchange_sm120_ptx_emits_evict_first_loads_only(capsys, kernel, local, dim):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")

    world = 4
    inputs = {"Partial": "*bf16", "Lse": "*fp32"}
    strides = {"partial_row_stride": "i64", "partial_head_stride": "i64", "lse_row_stride": "i64"}
    if kernel is _pack:
        signature = {**inputs, "Send": "*bf16", "Rank": "*i64", **strides, "send_stride": "i64"}
    else:
        signature = {
            "Received": "*bf16", **inputs, "Output": "*bf16", "Rank": "*i64",
            "received_stride": "i64", "pack_stride": "i64", **strides,
            "output_row_stride": "i64", "output_head_stride": "i64",
        }
    source = ASTSource(fn=kernel, signature=signature, constexprs={
        "WORLD": world, "LOCAL": local, "DIM": dim, "BLOCK_DIM": triton.next_power_of_2(dim),
    })
    # Triton populates n_spills only when a driver loads the binary. Read the assembler's counters offline.
    with triton.knobs.compilation.scope(), triton.knobs.nvidia.scope():
        triton.knobs.compilation.always_compile = True
        triton.knobs.nvidia.dump_ptxas_log = True
        compiled = triton.compiler.compile(source, target=GPUTarget("cuda", 120, 32), options={"num_warps": 4})
    log = capsys.readouterr().out
    assert re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log) == [("0", "0")], log

    ptx = compiled.asm["ptx"].splitlines()
    assert sum("ld.global" in line and "evict_first" in line for line in ptx) >= (1 if kernel is _pack else 2)
    assert not any("st.global" in line and "evict_first" in line for line in ptx)

    # FP32 LSE and rank loads use the default cache policy; non-power-of-two columns stay masked.
    ir = compiled.asm["ttir"].splitlines()
    offsets = [line for line in ir if "tt.addptr " in line]
    assert offsets and all("i64" in line for line in offsets)
    loads = [line for line in ir if "tt.load " in line]
    stores = [line for line in ir if "tt.store " in line]
    assert sum("!tt.ptr<i64>" in line for line in loads) == 1
    non_pow2 = dim != triton.next_power_of_2(dim)
    for line in loads:
        assert ("evict_first" in line) == ("bf16" in line), line
        if non_pow2 and "bf16" in line:
            assert line.split(" : ")[0].count(",") >= 2, line
    if kernel is _merge:
        masked_f32_loads = [line for line in loads if "!tt.ptr<f32>" in line and line.split(" : ")[0].count(",") >= 2]
        assert len(masked_f32_loads) == world
    assert len(stores) == (2 if kernel is _pack else 1)
    for line in stores:
        if non_pow2 and "bf16" in line:
            assert line.split(" : ")[0].count(",") >= 2, line
        assert "evict_first" not in line
