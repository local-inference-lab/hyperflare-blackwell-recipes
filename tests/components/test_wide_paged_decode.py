# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU admission and validation tests for PreparedWidePagedDecode."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import wide_paged_decode as module
from hyperflare_recipes.components.wide_paged_decode import PreparedWidePagedDecode


def _valid_operands(page_size: int = 128):
    q = torch.zeros((1, 16, 512), dtype=torch.bfloat16)
    k_cache = torch.zeros((2, page_size, 2, 512), dtype=torch.float8_e4m3fn)
    v_lo = torch.zeros((2, page_size, 2, 256), dtype=torch.float8_e4m3fn)
    v_hi = torch.zeros((2, page_size, 2, 256), dtype=torch.float8_e4m3fn)
    page_table = torch.zeros((1, 2), dtype=torch.int32)
    cache_seqlens = torch.tensor([16], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    output = torch.empty_like(q)
    return q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, output


def test_wide_paged_decode_rejects_empty_tactics(monkeypatch):
    args = _valid_operands()
    monkeypatch.setattr(module, "_tactics", lambda _query: ())
    with pytest.raises(ValueError, match="no valid wide paged decode tactics"):
        PreparedWidePagedDecode(*args, width=1, session=None, workspace=None, name="empty_tactics")


def test_wide_paged_decode_validates_softmax_scale():
    args = _valid_operands()
    for bad_scale in (0.0, -1.0, float("inf"), float("nan"), True, "1.0"):
        with pytest.raises(ValueError, match="softmax_scale"):
            PreparedWidePagedDecode(
                *args, width=1, softmax_scale=bad_scale, session=None, workspace=None, name="bad_scale"
            )


def test_wide_paged_decode_validates_descales():
    args = _valid_operands()
    for bad_descale in (
        torch.ones((2,), dtype=torch.float32),
        torch.ones((), dtype=torch.float16),
        torch.ones((1,), dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError, match="k_descale"):
            PreparedWidePagedDecode(
                *args, width=1, k_descale=bad_descale, session=None, workspace=None, name="bad_k_descale"
            )
        with pytest.raises(ValueError, match="v_descale"):
            PreparedWidePagedDecode(
                *args, width=1, v_descale=bad_descale, session=None, workspace=None, name="bad_v_descale"
            )


def test_wide_paged_decode_validates_metadata_dtypes_and_zero_tokens():
    q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, output = _valid_operands()
    empty_q = torch.zeros((0, 16, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="positive contiguous BF16 query"):
        PreparedWidePagedDecode(
            empty_q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, torch.empty_like(empty_q),
            width=1, session=None, workspace=None, name="empty_q",
        )
    with pytest.raises(ValueError, match="int32"):
        PreparedWidePagedDecode(
            q, k_cache, v_lo, v_hi, page_table.to(torch.int64), cache_seqlens, cu_seqlens_q, output,
            width=1, session=None, workspace=None, name="bad_pt",
        )
    with pytest.raises(ValueError, match="int32"):
        PreparedWidePagedDecode(
            q, k_cache, v_lo, v_hi, page_table, cache_seqlens.to(torch.int64), cu_seqlens_q, output,
            width=1, session=None, workspace=None, name="bad_lens",
        )
    with pytest.raises(ValueError, match="int32"):
        PreparedWidePagedDecode(
            q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q.to(torch.int64), output,
            width=1, session=None, workspace=None, name="bad_cu",
        )
    empty_k = torch.zeros((2, 128, 0, 512), dtype=torch.float8_e4m3fn)
    empty_v = torch.zeros((2, 128, 0, 256), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="positive KV heads"):
        PreparedWidePagedDecode(
            q, empty_k, empty_v, empty_v, page_table, cache_seqlens, cu_seqlens_q, output,
            width=1, session=None, workspace=None, name="zero_kv_heads",
        )


def test_wide_paged_decode_rejects_zero_batch_metadata():
    q, k_cache, v_lo, v_hi, _pt, _lens, _cu, output = _valid_operands()
    zero_pt = torch.zeros((0, 2), dtype=torch.int32)
    zero_lens = torch.zeros((0,), dtype=torch.int32)
    zero_cu = torch.zeros((1,), dtype=torch.int32)
    with pytest.raises(ValueError, match="positive matching batch"):
        PreparedWidePagedDecode(
            q, k_cache, v_lo, v_hi, zero_pt, zero_lens, zero_cu, output,
            width=1, session=None, workspace=None, name="zero_batch",
        )


def test_wide_paged_decode_rejects_device_mismatch_on_init():
    q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, output = _valid_operands()
    for name, idx in (
        ("k_cache", 1),
        ("v_lo", 2),
        ("v_hi", 3),
        ("page_table", 4),
        ("cache_seqlens", 5),
        ("cu_seqlens_q", 6),
        ("output", 7),
    ):
        args = [q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, output]
        args[idx] = args[idx].to("meta")
        with pytest.raises(ValueError, match="same device|query device"):
            PreparedWidePagedDecode(
                *args, width=1, session=None, workspace=None, name=f"bad_device_{name}",
            )


def test_wide_paged_decode_functional_validates_runtime_operands(monkeypatch):
    q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, output = _valid_operands()
    plan = SimpleNamespace(
        handle=7,
        scratch_specs=lambda: (SimpleNamespace(shape=(4104,), dtype=torch.uint8),),
        request=lambda **kwargs: kwargs,
    )
    monkeypatch.setattr(module, "native_plan", lambda **_kwargs: plan)
    monkeypatch.setattr(module, "declare", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(module, "register_finalizer", lambda *_args, **_kwargs: None)
    op = PreparedWidePagedDecode(
        q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, output,
        width=1, session=None, workspace=None, name="functional_validate",
    )
    op.functional(session=None)
    with pytest.raises(RuntimeError, match="requires finalized preparation"):
        op(q, page_table=page_table, cache_seqlens=cache_seqlens, cu_seqlens_q=cu_seqlens_q)
    op._finalize_functional()

    with pytest.raises(ValueError, match="requires query and paged metadata"):
        op(None, page_table=page_table, cache_seqlens=cache_seqlens, cu_seqlens_q=cu_seqlens_q)
    with pytest.raises(ValueError, match="requires query and paged metadata"):
        op(q, page_table=None, cache_seqlens=cache_seqlens, cu_seqlens_q=cu_seqlens_q)

    for bad_q in (
        torch.zeros((2, 16, 512), dtype=torch.bfloat16),
        torch.zeros((1, 16, 512), dtype=torch.float16),
        torch.zeros((1, 16, 512), dtype=torch.bfloat16, device="meta"),
        torch.zeros((1, 512, 16), dtype=torch.bfloat16).transpose(1, 2),
    ):
        with pytest.raises(ValueError, match="query differs"):
            op(bad_q, page_table=page_table, cache_seqlens=cache_seqlens, cu_seqlens_q=cu_seqlens_q)

    for bad_pt, bad_lens, bad_cu in (
        (torch.zeros((1, 3), dtype=torch.int32), cache_seqlens, cu_seqlens_q),
        (page_table, torch.zeros((2,), dtype=torch.int32), cu_seqlens_q),
        (page_table, cache_seqlens, torch.zeros((3,), dtype=torch.int32)),
        (page_table.to(torch.int64), cache_seqlens, cu_seqlens_q),
        (page_table, cache_seqlens.to(torch.int64), cu_seqlens_q),
        (page_table, cache_seqlens, cu_seqlens_q.to(torch.int64)),
        (page_table.to("meta"), cache_seqlens, cu_seqlens_q),
        (page_table, cache_seqlens.to("meta"), cu_seqlens_q),
        (page_table, cache_seqlens, cu_seqlens_q.to("meta")),
        (torch.zeros((1, 4), dtype=torch.int32)[:, ::2], cache_seqlens, cu_seqlens_q),
        (page_table, torch.zeros((2,), dtype=torch.int32)[::2], cu_seqlens_q),
        (page_table, cache_seqlens, torch.zeros((4,), dtype=torch.int32)[::2]),
    ):
        with pytest.raises(ValueError, match="metadata differs"):
            op(q, page_table=bad_pt, cache_seqlens=bad_lens, cu_seqlens_q=bad_cu)

    seen = []

    def fake_execute(*args):
        seen.append(args)
        args[9].copy_(args[0])

    monkeypatch.setattr(module, "_execute", fake_execute)
    result = op(q, page_table=page_table, cache_seqlens=cache_seqlens, cu_seqlens_q=cu_seqlens_q)
    assert len(seen) == 1
    assert torch.equal(result, q)


def test_wide_paged_decode_rejects_tokens_mismatch_and_non_none_functional_metadata(monkeypatch):
    q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, output = _valid_operands()
    bad_q = torch.zeros((2, 16, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="q\\.shape\\[0\\] == batch \\* width"):
        PreparedWidePagedDecode(
            bad_q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, torch.empty_like(bad_q),
            width=1, session=None, workspace=None, name="tokens_mismatch",
        )
    monkeypatch.setattr(module, "native_plan", lambda **_kwargs: SimpleNamespace(handle=7, scratch_specs=lambda: (), request=lambda **kw: kw))
    monkeypatch.setattr(module, "declare", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(module, "register_finalizer", lambda *_args, **_kwargs: None)
    op = PreparedWidePagedDecode(
        q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, output,
        width=1, session=None, workspace=None, name="func_metadata",
    )
    with pytest.raises(ValueError, match="runtime paged metadata"):
        op.functional(session=None, page_table=page_table)


def test_wide_paged_decode_evict_first_contract():
    import ast
    from pathlib import Path

    source = Path(module.__file__).read_text()
    tree = ast.parse(source)
    split_fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_wide_paged_decode_split_kernel"
    )
    kv_loads = {}
    for node in ast.walk(split_fn):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"k_lo", "k_hi", "v_lo", "v_hi"}
        ):
            load_calls = [
                c
                for c in ast.walk(node.value)
                if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Attribute)
                and c.func.attr == "load"
            ]
            assert len(load_calls) == 1
            ev_kws = [kw for kw in load_calls[0].keywords if kw.arg == "eviction_policy"]
            assert len(ev_kws) == 1, f"missing eviction_policy on {node.targets[0].id}"
            kv_loads[node.targets[0].id] = ast.unparse(ev_kws[0].value)
    assert set(kv_loads) == {"k_lo", "k_hi", "v_lo", "v_hi"}
    for name, expr in kv_loads.items():
        assert "evict_first" in expr and "Q_TILES == 1" in expr, (name, expr)
    assert module.CONTRACT.semantic_version >= 4


def test_wide_paged_decode_merge_evict_first_sm120_ptx():
    import os
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    compiled = triton_compile(
        ASTSource(
            fn=module._wide_paged_decode_merge_kernel,
            signature={
                "partial_out_ptr": "*fp32",
                "partial_lse_ptr": "*fp32",
                "cu_seqlens_q_ptr": "*i32",
                "v_descale_ptr": "*fp32",
                "output_ptr": "*bf16",
                "stride_po_t": "i32",
                "stride_po_s": "i32",
                "stride_po_h": "i32",
                "stride_lse_t": "i32",
                "stride_lse_s": "i32",
                "stride_o_t": "i32",
                "stride_o_h": "i32",
            },
            constexprs={
                "BATCH": 8,
                "BATCH_PAD": 8,
                "WIDTH": 8,
                "NUM_SPLITS": 8,
                "SPLIT_PAD": 8,
                "HALF_DIM": 256,
            },
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    ld_evict = [
        line
        for line in ptx.splitlines()
        if "ld.global" in line and ("evict_first" in line or "L2::cache_hint" in line or ".cs" in line)
    ]
    st_evict = [
        line
        for line in ptx.splitlines()
        if "st.global" in line and ("evict_first" in line or "L2::cache_hint" in line or ".cs" in line)
    ]
    assert len(ld_evict) > 0, "expected streaming evict_first PTX loads for partial_out"
    assert len(st_evict) == 0, f"live output stores must remain write-back: {st_evict[:4]}"


def test_wide_paged_decode_default_tactics_prefer_spill_free_configs():
    from hyperflare_recipes.components.selected_attention import tensor_facts

    assert module.CONTRACT.semantic_version >= 5

    def _query(kv_dtype: torch.dtype, width: int, page_size: int = 128):
        batch = 2
        tokens = batch * width
        q = torch.zeros((tokens, 16, 512), dtype=torch.bfloat16)
        k_cache = torch.zeros((4, page_size, 2, 512), dtype=kv_dtype)
        v_lo = torch.zeros((4, page_size, 2, 256), dtype=kv_dtype)
        v_hi = torch.zeros((4, page_size, 2, 256), dtype=kv_dtype)
        page_table = torch.zeros((batch, 4), dtype=torch.int32)
        cache_seqlens = torch.full((batch,), page_size, dtype=torch.int32)
        cu_seqlens_q = torch.arange(0, batch + 1, dtype=torch.int32) * width
        return module.Query(
            operands=tuple(
                tensor_facts(t)
                for t in (q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q)
            ),
            width=width,
            softmax_scale=512.0 ** -0.5,
        )

    for kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
        for width in (1, 6):
            tactics = module._tactics(_query(kv_dtype, width))
            assert tactics, (kv_dtype, width)
            # First (default) tactic uses spill-free (BLOCK_Q=16, BLOCK_N=32, num_warps=4).
            assert tactics[0][1:] == (16, 32, 4), (kv_dtype, width, tactics[0])
            block_tuples = {t[1:] for t in tactics}
            # Heavily spilling (32, 32, 4) is excluded from the candidate space.
            assert (32, 32, 4) not in block_tuples
            if kv_dtype == torch.float8_e4m3fn:
                assert (16, 64, 8) in block_tuples
            else:
                assert (16, 32, 8) in block_tuples

        # page_size=16 remains valid via (16, 16, 4).
        p16_tactics = module._tactics(_query(kv_dtype, 1, page_size=16))
        assert p16_tactics and p16_tactics[0][1:] == (16, 16, 4)


def test_wide_paged_decode_split_default_sm120_ptx_no_spills():
    import os
    import pathlib
    import re
    import shutil
    import subprocess
    import tempfile
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    ptxas = shutil.which("ptxas-blackwell")
    if ptxas is None:
        candidate = (
            pathlib.Path(triton.__file__).resolve().parent
            / "backends"
            / "nvidia"
            / "bin"
            / "ptxas-blackwell"
        )
        if candidate.is_file():
            ptxas = str(candidate)
    assert ptxas is not None, "ptxas-blackwell binary not found"
    base_sig = {
        "q_ptr": "*bf16",
        "k_cache_ptr": "*fp8e4nv",
        "v_lo_cache_ptr": "*fp8e4nv",
        "v_hi_cache_ptr": "*fp8e4nv",
        "page_table_ptr": "*i32",
        "cache_seqlens_ptr": "*i32",
        "cu_seqlens_q_ptr": "*i32",
        "k_descale_ptr": "*fp32",
        "partial_out_ptr": "*fp32",
        "partial_lse_ptr": "*fp32",
        "stride_q_t": "i64",
        "stride_q_h": "i64",
        "stride_k_page": "i64",
        "stride_k_tok": "i64",
        "stride_k_h": "i64",
        "stride_vlo_page": "i64",
        "stride_vlo_tok": "i64",
        "stride_vlo_h": "i64",
        "stride_vhi_page": "i64",
        "stride_vhi_tok": "i64",
        "stride_vhi_h": "i64",
        "stride_pt_b": "i64",
        "stride_po_t": "i64",
        "stride_po_s": "i64",
        "stride_po_h": "i64",
        "stride_lse_t": "i64",
        "stride_lse_s": "i64",
        "softmax_scale": "fp32",
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(10)}
    for kv_ptr, width, q_tiles in (("*fp8e4nv", 1, 1), ("*fp8e4nv", 6, 3), ("*bf16", 6, 3)):
        sig = {**base_sig, "k_cache_ptr": kv_ptr, "v_lo_cache_ptr": kv_ptr, "v_hi_cache_ptr": kv_ptr}
        compiled = triton_compile(
            ASTSource(
                fn=module._wide_paged_decode_split_kernel,
                signature=sig,
                constexprs={
                    "TOKENS": 4 * width,
                    "WIDTH": width,
                    "NUM_KV_HEADS": 2,
                    "GQA_GROUP": 8,
                    "Q_TILES": q_tiles,
                    "PAGE_SIZE": 128,
                    "MAX_PAGES": 64,
                    "NUM_CACHE_PAGES": 256,
                    "NUM_SPLITS": 16,
                    "MIN_TILES_PER_SPLIT": 4,
                    "BLOCK_Q": 16,
                    "BLOCK_N": 32,
                    "HALF_DIM": 256,
                },
                attrs=attrs,
            ),
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": 4, "num_stages": 2},
        )
        ptx = compiled.asm["ptx"]
        assert "ld.local" not in ptx and "st.local" not in ptx
        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as tf:
            tf.write(ptx)
            tf.flush()
            res = subprocess.run(
                [ptxas, "-v", "-arch=sm_120a", tf.name, "-o", "/dev/null"],
                capture_output=True,
                text=True,
                check=False,
            )
        assert res.returncode == 0, res.stderr
        match = re.search(
            r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
            res.stderr,
        )
        assert match is not None, res.stderr
        stack_bytes, spill_stores, spill_loads = (int(g) for g in match.groups())
        if kv_ptr == "*fp8e4nv":
            assert (stack_bytes, spill_stores, spill_loads) == (0, 0, 0), res.stderr
        else:
            # BF16 (16, 32, 4) drops stack spills ~10x vs previous (32, 32, 8) (384 B).
            assert stack_bytes <= 64 and spill_stores <= 64 and spill_loads <= 64, res.stderr
