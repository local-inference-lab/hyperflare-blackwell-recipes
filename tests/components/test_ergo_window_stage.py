# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo continuation storage and KV staging contracts on CPU and offline SM120 PTX."""

import math
import os
from types import SimpleNamespace

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.interpreter import InterpretedFunction

from hyperflare_recipes.components import ergo_window_stage as stage


FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16


def _fake(shape, dtype, device="cuda:0", stride=None):
    if stride is not None:
        return torch.empty_strided(shape, stride, dtype=dtype, device=device)
    return torch.empty(shape, dtype=dtype, device=device)


def _commit_inputs(layers=2, tokens=3, dim=8, device="cuda:0"):
    shape = (layers, tokens, 2, dim)
    strides = (tokens * 2 * dim, 2 * dim, dim, 1)
    return dict(
        k_all=_fake(shape, BF16, device, strides), v_all=_fake(shape, BF16, device, strides),
        backing=_fake((2, 272), torch.uint8, device),
        slots=_fake((tokens,), torch.int64, device, (2,)),
        first_offset=16, row_bytes=272, layer_stride=128, value_offset=64, window=4,
    )


@pytest.mark.parametrize("field,shape,dtype,device,stride", [
    ("k_all", (2, 3, 16), BF16, "cuda:0", None),
    ("v_all", (2, 2, 2, 8), BF16, "cuda:0", None),
    ("v_all", (2, 3, 2, 8), torch.float16, "cuda:0", None),
    ("v_all", (2, 3, 2, 8), BF16, "cuda:1", None),
    ("k_all", (2, 3, 2, 8), BF16, "cuda:0", (96, 32, 16, 2)),
    ("v_all", (2, 3, 2, 8), BF16, "cuda:0", (96, 32, 12, 1)),
    ("slots", (3, 1), torch.int32, "cuda:0", None),
    ("slots", (2,), torch.int64, "cuda:0", None),
    ("slots", (3,), torch.float32, "cuda:0", None),
    ("slots", (3,), torch.int64, "cpu", None),
    ("backing", (2, 272), torch.int8, "cuda:0", None),
    ("backing", (2, 1, 272), torch.uint8, "cuda:0", None),
    ("backing", (2, 271), torch.uint8, "cuda:0", None),
    ("backing", (2, 272), torch.uint8, "cuda:0", (271, 1)),
    ("backing", (544,), torch.uint8, "cuda:0", (2,)),
    ("backing", (544,), torch.uint8, "cuda:1", None),
])
def test_commit_rejects_invalid_buffers(field, shape, dtype, device, stride):
    with FakeTensorMode():
        inputs = _commit_inputs()
        inputs[field] = _fake(shape, dtype, device, stride)
        with pytest.raises(ValueError):
            stage.commit_local_kv_batched(**inputs)


@pytest.mark.parametrize("field,value", [
    ("first_offset", -1), ("value_offset", -1), ("layer_stride", -1), ("row_bytes", 0), ("window", 0),
    ("first_offset", True), ("value_offset", False), ("layer_stride", False), ("row_bytes", 272.0), ("window", True),
    ("first_offset", 17), ("layer_stride", 129), ("value_offset", 65), ("row_bytes", 271), ("window", 5),
])
def test_empty_commit_still_validates_byte_geometry(field, value):
    with FakeTensorMode():
        inputs = _commit_inputs(tokens=0)
        inputs[field] = value
        with pytest.raises(ValueError):
            stage.commit_local_kv_batched(**inputs)


@pytest.mark.parametrize("layers,tokens", [(0, 3), (2, 0)])
def test_empty_commit_validates_storage_and_device_before_return(layers, tokens):
    with FakeTensorMode():
        inputs = _commit_inputs(layers, tokens)
        if layers == 0:
            inputs["first_offset"] = inputs["row_bytes"]
        stage.commit_local_kv_batched(**inputs)
        inputs["backing"] = _fake((544,), torch.float16)
        with pytest.raises(ValueError, match="uint8"):
            stage.commit_local_kv_batched(**inputs)
        with pytest.raises(ValueError, match="CUDA"):
            stage.commit_local_kv_batched(**_commit_inputs(layers, tokens, device="cpu"))


@pytest.mark.parametrize("layers,tokens,dim,reason", [
    (65536, 0, 8, "grid"), (0, 65536, 8, "grid"), (32769, 65535, 8, "grid"),
    (0, 3, 524289, "block"), (0, 3, 0, "positive"),
])
def test_commit_launch_limits(layers, tokens, dim, reason):
    with FakeTensorMode():
        inputs = _commit_inputs(layers, tokens, dim)
        inputs["layer_stride"] = 0
        with pytest.raises(ValueError, match=reason):
            stage.commit_local_kv_batched(**inputs)


def _stage_inputs(paged, *, rows=2, pages=2, dim=8, device="cuda:0"):
    history = (3, 4, 2, dim)
    dtype = BF16 if paged else FP8
    metadata = SimpleNamespace(
        starts=_fake((rows,), torch.int64, device), lengths=_fake((rows,), torch.int32, device),
        query_start_loc=_fake((rows + 1,), torch.int32, device),
        state_rows=_fake((rows,), torch.int64, device), page_table=_fake((rows, 2), torch.int32, device),
    )
    return dict(
        history_k=_fake(history, dtype, device), history_v=_fake(history, dtype, device),
        cur_k=_fake((5, 2, dim), BF16, device), cur_v=_fake((5, 2, dim), BF16, device),
        metadata=metadata, **({"pages": pages} if paged else {"out_shape": (rows * pages, 4, 2, dim)}),
    )


@pytest.mark.parametrize("paged", [False, True])
def test_capacity_precedes_device_and_metadata_validation(paged):
    with FakeTensorMode():
        inputs = _stage_inputs(paged, device="cpu")
        inputs["metadata"] = SimpleNamespace(starts=inputs["metadata"].starts)
        if paged:
            inputs["pages"] = 0
            with pytest.raises(ValueError, match=r"^stage_paged_tail_kv capacity \(0\) must be at least page_tokens \(4\)$"):
                stage.stage_paged_tail_kv(**inputs)
        else:
            inputs["out_shape"] = (2, 3, 2, 8)
            with pytest.raises(ValueError, match=r"^stage_local_kv_verify capacity \(3\) must be at least window \(4\)$"):
                stage.stage_local_kv_verify(**inputs)


@pytest.mark.parametrize("shape", [(2, 8, 16), (2, 8, 1, 8), (2, 8, 2, 7), (3, 3, 2, 8)])
def test_verify_requires_whole_request_rows_and_matching_heads(shape):
    with FakeTensorMode():
        inputs = _stage_inputs(False)
        inputs["out_shape"] = shape
        with pytest.raises(ValueError, match="output"):
            stage.stage_local_kv_verify(**inputs)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("field,shape,dtype,device,stride", [
    ("history_k", (3, 4, 16), None, "cuda:0", None),
    ("history_v", (2, 4, 2, 8), None, "cuda:0", None),
    ("history_v", (3, 4, 2, 8), torch.float32, "cuda:0", None),
    ("history_k", (3, 4, 2, 8), None, "cuda:1", None),
    ("history_v", (3, 4, 2, 8), None, "cuda:0", (128, 32, 9, 1)),
    ("cur_k", (5, 16), BF16, "cuda:0", None),
    ("cur_v", (4, 2, 8), BF16, "cuda:0", None),
    ("cur_v", (5, 2, 8), torch.float16, "cuda:0", None),
    ("cur_k", (5, 2, 8), BF16, "cuda:0", (32, 16, 2)),
    ("cur_v", (5, 2, 8), BF16, "cpu", None),
    ("starts", (2, 1), torch.int64, "cuda:0", None),
    ("lengths", (1,), torch.int32, "cuda:0", None),
    ("lengths", (2,), torch.int32, "cuda:1", None),
    ("query_start_loc", (1,), torch.int64, "cuda:0", None),
    ("query_start_loc", (2,), torch.float32, "cuda:0", None),
])
def test_stage_rejects_invalid_buffers(paged, field, shape, dtype, device, stride):
    with FakeTensorMode():
        inputs = _stage_inputs(paged)
        tensor = _fake(shape, dtype or inputs["history_k"].dtype, device, stride)
        if field in inputs:
            inputs[field] = tensor
        else:
            setattr(inputs["metadata"], field, tensor)
        fn = stage.stage_paged_tail_kv if paged else stage.stage_local_kv_verify
        with pytest.raises(ValueError):
            fn(**inputs)


@pytest.mark.parametrize("paged", [False, True])
def test_stage_rejects_incompatible_history(paged):
    with FakeTensorMode():
        inputs = _stage_inputs(paged)
        fn = stage.stage_paged_tail_kv if paged else stage.stage_local_kv_verify
        for shape, dtype in [((3, 4, 2, 8), FP8 if paged else BF16), ((3, 4, 1, 16), BF16 if paged else FP8)]:
            inputs["history_k"] = _fake(shape, dtype)
            inputs["history_v"] = _fake(shape, dtype)
            with pytest.raises(ValueError, match="history"):
                fn(**inputs)


@pytest.mark.parametrize("paged,field,shape,device", [
    (False, "state_rows", (2, 1), "cuda:0"), (False, "state_rows", (2,), "cpu"),
    (False, "lengths", (3,), "cuda:0"), (True, "page_table", (2,), "cuda:0"),
    (True, "page_table", (1, 2), "cuda:0"), (True, "page_table", (2, 2), "cuda:1"),
])
def test_stage_rejects_invalid_row_mapping(paged, field, shape, device):
    with FakeTensorMode():
        inputs = _stage_inputs(paged)
        setattr(inputs["metadata"], field, _fake(shape, torch.int32, device))
        fn = stage.stage_paged_tail_kv if paged else stage.stage_local_kv_verify
        with pytest.raises(ValueError):
            fn(**inputs)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("rows,pages,dim,reason", [
    (0, 2, 8, "requests"), (65536, 2, 8, "grid"), (2, 65536, 8, "grid"),
    (32769, 65535, 8, "grid"), (2, 2, 131073, "block"),
])
def test_stage_launch_limits(paged, rows, pages, dim, reason):
    with FakeTensorMode():
        fn = stage.stage_paged_tail_kv if paged else stage.stage_local_kv_verify
        with pytest.raises(ValueError, match=reason):
            fn(**_stage_inputs(paged, rows=rows, pages=pages, dim=dim))


def test_commit_rejects_overlapping_windows_and_non_floating_candidates():
    with FakeTensorMode():
        k = _fake((2, 3, 2, 8), BF16)
        v = _fake((2, 3, 2, 8), BF16)
        slots = _fake((3,), torch.int64)
        backing = _fake((4, 1024), torch.uint8)
        window_bytes = 4 * 16
        for kw in (
            dict(first_offset=0, row_bytes=1024, layer_stride=256, value_offset=0, window=4),
            dict(first_offset=0, row_bytes=1024, layer_stride=256, value_offset=window_bytes - 1, window=4),
            dict(first_offset=0, row_bytes=1024, layer_stride=0, value_offset=window_bytes, window=4),
            dict(first_offset=0, row_bytes=1024, layer_stride=window_bytes, value_offset=window_bytes, window=4),
        ):
            with pytest.raises(ValueError, match="overlap"):
                stage.commit_local_kv_batched(k, v, backing, slots, **kw)
        ki = _fake((2, 3, 2, 8), torch.int32)
        with pytest.raises(ValueError, match="floating-point"):
            stage.commit_local_kv_batched(
                ki, ki, backing, slots, first_offset=0, row_bytes=1024,
                layer_stride=2 * window_bytes, value_offset=window_bytes, window=4,
            )
        for paged in (False, True):
            inputs = _stage_inputs(paged)
            ci = _fake(inputs["cur_k"].shape, torch.int32)
            inputs["cur_k"], inputs["cur_v"] = ci, ci
            fn = stage.stage_paged_tail_kv if paged else stage.stage_local_kv_verify
            with pytest.raises(ValueError, match="floating-point"):
                fn(**inputs)


@pytest.mark.parametrize("device", ["cuda:0", "cuda:1"])
def test_fake_tensor_mode_traces_all_wrappers(device):
    with FakeTensorMode():
        verify_inputs = _stage_inputs(False, device=device)
        out_k, out_v = stage.stage_local_kv_verify(**verify_inputs)
        assert out_k.shape == verify_inputs["out_shape"] and out_k.dtype == FP8 and str(out_k.device) == device
        assert out_v.shape == verify_inputs["out_shape"] and out_v.dtype == FP8 and str(out_v.device) == device

        paged_inputs = _stage_inputs(True, device=device)
        pk, pv = stage.stage_paged_tail_kv(**paged_inputs)
        expected_shape = (2 * paged_inputs["pages"], 4, 2, 8)
        assert pk.shape == expected_shape and pk.dtype == BF16 and str(pk.device) == device
        assert pv.shape == expected_shape and pv.dtype == BF16 and str(pv.device) == device

        k = _fake((2, 3, 2, 8), BF16, device=device)
        v = _fake((2, 3, 2, 8), BF16, device=device)
        slots = _fake((3,), torch.int64, device=device)
        backing = _fake((4, 1024), torch.uint8, device=device)
        window_bytes = 4 * 16
        stage.commit_local_kv_batched(
            k, v, backing, slots, first_offset=0, row_bytes=1024,
            layer_stride=2 * window_bytes, value_offset=window_bytes, window=4,
        )

        class _ExportAll(torch.nn.Module):
            def forward(self, k_all, v_all, pool, slot_ids, hk, hv, ck, cv, sr, st, ln, qs, pk_h, pv_h, pt):
                stage.commit_local_kv_batched(
                    k_all, v_all, pool, slot_ids, first_offset=0, row_bytes=1024,
                    layer_stride=2 * window_bytes, value_offset=window_bytes, window=4,
                )
                meta = SimpleNamespace(state_rows=sr, starts=st, lengths=ln, query_start_loc=qs, page_table=pt)
                vk, vv = stage.stage_local_kv_verify(hk, hv, ck, cv, meta, verify_inputs["out_shape"])
                tk, tv = stage.stage_paged_tail_kv(pk_h, pv_h, ck, cv, meta, paged_inputs["pages"])
                return vk, vv, tk, tv

        exported = torch.export.export(
            _ExportAll(),
            (
                k, v, backing, slots,
                verify_inputs["history_k"], verify_inputs["history_v"],
                verify_inputs["cur_k"], verify_inputs["cur_v"],
                verify_inputs["metadata"].state_rows, verify_inputs["metadata"].starts,
                verify_inputs["metadata"].lengths, verify_inputs["metadata"].query_start_loc,
                paged_inputs["history_k"], paged_inputs["history_v"],
                paged_inputs["metadata"].page_table,
            ),
        )
        assert exported is not None


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="requires the Triton JIT compiler")
@pytest.mark.parametrize("width", [128, 192])
@pytest.mark.parametrize("kernel", [
    stage._commit_local_kv_batched_kernel, stage._stage_local_kv_verify_kernel, stage._stage_paged_tail_bf16_kernel,
], ids=["commit", "verify", "paged"])
def test_sm120_streaming_memory_instructions(kernel, width):
    commit = kernel is stage._commit_local_kv_batched_kernel
    local = kernel is stage._stage_local_kv_verify_kernel
    constants = dict(KV_WIDTH=width, BLOCK_W=triton.next_power_of_2(width))
    if commit:
        constants.update(WINDOW=512)
        pointers = dict(k_ptr="*bf16", v_ptr="*bf16", backing_ptr="*u8", slots_ptr="*i64")
    else:
        constants.update(CAPACITY=640 if local else 256, BLOCK_T=4)
        dtype = "*fp8e4nv" if local else "*bf16"
        pointers = dict(
            hist_k_ptr=dtype, hist_v_ptr=dtype, cur_k_ptr="*bf16", cur_v_ptr="*bf16",
            starts_ptr="*i64", lengths_ptr="*i32", q_start_ptr="*i32", out_k_ptr=dtype, out_v_ptr=dtype,
        )
        if local:
            constants.update(WINDOW=512)
            pointers["state_rows_ptr"] = "*i64"
        else:
            constants.update(PAGE_TOKENS=128)
            pointers["page_table_ptr"] = "*i32"
    signature = {key: pointers.get(key, "i32") for key in kernel.arg_names if key not in constants}
    compiled = triton.compile(
        ASTSource(fn=kernel, signature=signature, constexprs=constants),
        target=GPUTarget("cuda", 120, 32), options={"num_warps": 4},
    )
    streaming = [line for line in compiled.asm["ptx"].splitlines() if "evict_first" in line]
    assert sum("ld.global" in line for line in streaming) >= 2
    if commit:
        assert sum("st.global" in line for line in streaming) >= 2
    else:
        assert not any("st.global" in line for line in streaming)


def _indices(values, stride, device, dtype=torch.int64):
    storage = torch.full((len(values), stride), -19, dtype=dtype, device=device)
    storage[:, 0] = torch.tensor(values, dtype=dtype, device=device)
    return storage[:, 0]


def _kv(outer, dim, padding, dtype, device):
    shape = (*outer, 3 + padding, dim)
    index = torch.arange(math.prod(shape), device=device).reshape(shape)
    if dtype == FP8:
        # Include negative zero and NaN encodings in the byte-preserving history copy.
        data = ((index + index // 256 + padding) % 256).to(torch.uint8).view(FP8)
    else:
        # Use exact E4M3 values and explicit saturation cases for interpreter parity.
        data = ((index + padding) % 23 - 11).to(BF16)
        data[..., 0, 0] = 512 if padding == 1 else -512
    return data[..., :3, :]


def commit_case(device, *, flat=False, dim=64):
    window, width = 4, 3 * dim
    slots = [0, -1, 7, 5, 3, -4]
    k, v = (_kv((2, len(slots)), dim, padding, BF16, device) for padding in (1, 2))
    value_offset = window * width + 16
    layer_stride = 2 * value_offset + 32
    row_bytes = 2 * layer_stride + 32
    geometry = dict(first_offset=16, row_bytes=row_bytes, layer_stride=layer_stride,
                    value_offset=value_offset, window=window)
    # Guard rows and padding verify that active commits and negative slots never touch adjacent bytes.
    pool = torch.full((4, row_bytes + (0 if flat else 64)), 0xA5, device=device, dtype=torch.uint8)
    if flat:
        backing = pool.flatten()[row_bytes:3 * row_bytes + row_bytes // 2]
    else:
        backing = pool[1:3, :row_bytes]
    expected = pool.clone()
    for token, slot in enumerate(slots):
        if slot >= 0:
            row, pos = divmod(slot, window)
            for layer in range(2):
                offset = 16 + layer * layer_stride + pos * width
                for src, start in ((k, offset), (v, offset + value_offset)):
                    encoded = src[layer, token].flatten().clamp(-448, 448).to(FP8).view(torch.uint8)
                    expected[row + 1, start:start + width] = encoded
    indices = _indices(slots, 2, device, torch.int32 if flat else torch.int64)
    return (k, v, backing, indices), geometry, pool, expected


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("dim", [1, 64])
def test_interpreted_commit_preserves_guard_rows_and_bytes(flat, dim):
    (k, v, backing, slots), geometry, pool, expected = commit_case("cpu", flat=flat, dim=dim)
    width = k.shape[2] * k.shape[3]
    kernel = InterpretedFunction(stage._commit_local_kv_batched_kernel.fn)
    kernel[k.shape[:2]](
        k, v, k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        backing, geometry["row_bytes"] if flat else backing.stride(0), slots, slots.stride(0),
        geometry["first_offset"], geometry["layer_stride"], geometry["value_offset"],
        WINDOW=geometry["window"], KV_WIDTH=width, BLOCK_W=max(16, triton.next_power_of_2(width)),
    )
    assert torch.equal(pool, expected)


def stage_case(paged, device, *, tokens=6, columns=2, dim=64):
    extent, pages = 5, 2
    starts = [7, 2, 6, 10, 0, 4, 3]
    lengths = [2, 1, 2, 2, 3, 0, 3]
    queries = [0, 3, 1, 4, 2, 1, 3]
    states = [1, -1, 0, 0, 1, 0, 1]
    table = [[0, 1], [-1, 1], [1, -1], [1, 0], [0, 1], [1, 0], [0, 1]]
    rows = len(starts)
    page_table = torch.full((rows, 6), -1, dtype=torch.int32, device=device)
    page_table[:, 1:5:2] = torch.tensor(table, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(
        starts=_indices(starts, 2, device), lengths=_indices(lengths, 3, device),
        query_start_loc=_indices(queries + [tokens], 4, device, torch.int32),
        state_rows=_indices(states, 5, device), page_table=page_table[:, 1:1 + 2 * columns:2],
    )
    dtype = BF16 if paged else FP8
    shape = (rows * pages, extent, 3, dim)
    history = tuple(_kv((4, extent), dim, pad, dtype, device)[1:3] for pad in (1, 2))
    candidates = tuple(_kv((tokens,), dim, pad, BF16, device) for pad in (1, 2))
    expected = []
    for hist, cur in zip(history, candidates, strict=True):
        out = torch.zeros((rows, pages * extent, 3, dim), dtype=dtype, device=device)
        for row, start in enumerate(starts):
            if lengths[row] <= 0:
                continue
            if paged:
                column, prefix = divmod(start, extent)
                if prefix > 0 and table[row][column] >= 0:
                    out[row, :prefix] = hist[table[row][column], :prefix]
            else:
                prefix = min(start, extent)
                if states[row] >= 0:
                    for dst, position in enumerate(range(start - prefix, start)):
                        out[row, dst] = hist[states[row], position % extent]
            for offset in range(min(lengths[row], pages * extent - prefix)):
                src = queries[row] + offset
                if 0 <= src < tokens:
                    out[row, prefix + offset] = cur[src] if paged else cur[src].clamp(-448, 448).to(FP8)
        expected.append(out.view(shape))
    return (*history, *candidates, metadata, pages if paged else shape), tuple(expected)


def assert_staged(actual, expected):
    for result, reference in zip(actual, expected, strict=True):
        assert result.shape == reference.shape and result.dtype == reference.dtype
        assert torch.equal(result.view(torch.uint8), reference.view(torch.uint8))


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("dim", [1, 64])
def test_interpreted_stage_sentinels_and_exact_bytes(paged, dim):
    (hk, hv, ck, cv, meta, _), expected = stage_case(paged, "cpu", dim=dim)
    rows, extent = meta.starts.numel(), hk.shape[1]
    width, capacity = ck.shape[1] * ck.shape[2], expected[0].shape[0] * extent // rows
    storage = [torch.full((ref.nbytes + 4 * 256 * ref.element_size(),), 0xA5, dtype=torch.uint8) for ref in expected]
    outputs = [buf[:ref.nbytes].view(ref.dtype).view_as(ref) for buf, ref in zip(storage, expected, strict=True)]
    if paged:
        kernel = InterpretedFunction(stage._stage_paged_tail_bf16_kernel.fn)
        pt = meta.page_table
        mapping = (pt, pt.stride(0), pt.stride(1))
        sizes = {"PAGE_TOKENS": extent}
    else:
        kernel = InterpretedFunction(stage._stage_local_kv_verify_kernel.fn)
        mapping = (meta.state_rows, meta.state_rows.stride(0))
        sizes = {"WINDOW": extent}
    kernel[(rows, triton.cdiv(capacity, 4))](
        hk, hv, hk.stride(0), hk.stride(1), hv.stride(0), hv.stride(1),
        ck, cv, ck.stride(0), cv.stride(0), *mapping,
        meta.starts, meta.starts.stride(0), meta.lengths, meta.lengths.stride(0),
        meta.query_start_loc, meta.query_start_loc.stride(0), *outputs, ck.shape[0],
        **sizes, CAPACITY=capacity, KV_WIDTH=width, BLOCK_T=4, BLOCK_W=max(16, triton.next_power_of_2(width)),
    )
    assert_staged(outputs, expected)
    for buf, ref in zip(storage, expected, strict=True):
        assert (buf[ref.nbytes:] == 0xA5).all()


def test_launch_device_context_guards_dynamo_availability_ordinal_and_wrapped_fake(monkeypatch):
    """Real eager CUDA execution and in-range Dynamo compilation scope launches; fake/unavailable/OOB ordinals use nullcontext."""
    import contextlib
    from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

    entered: list[torch.device] = []

    @contextlib.contextmanager
    def record_device(dev):
        entered.append(dev)
        yield

    def forbid_device(dev):
        raise AssertionError(f"torch.cuda.device({dev}) must not be entered")

    target = torch.device("cuda", 1)
    with FakeTensorMode():
        fake_c1 = torch.empty((4,), dtype=torch.bfloat16, device=target)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", record_device)

    # Non-CUDA tensor skips torch.cuda.device.
    with stage._launch_device_context(torch.empty((4,), dtype=torch.bfloat16, device="cpu")):
        pass
    assert entered == []

    # Concrete CUDA tensor enters torch.cuda.device(target) when available and in range.
    class _ConcreteCudaStub:
        device = target
        is_meta = False

    with stage._launch_device_context(_ConcreteCudaStub()):
        pass
    assert entered == [target]

    # Escaped FakeTensor and FunctionalTensor-wrapped FakeTensor skip torch.cuda.device outside Dynamo.
    monkeypatch.setattr(torch.cuda, "device", forbid_device)
    with stage._launch_device_context(fake_c1):
        pass
    with FunctionalTensorMode():
        wrapped = FunctionalTensor.to_functional(fake_c1)
        with stage._launch_device_context(wrapped):
            pass

    # Under Dynamo: unavailable CUDA and out-of-range ordinals skip torch.cuda.device,
    # while an in-range ordinal enters torch.cuda.device(target).
    monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with stage._launch_device_context(fake_c1):
        pass
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with stage._launch_device_context(fake_c1):
        pass

    entered.clear()
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", record_device)
    with stage._launch_device_context(fake_c1):
        assert entered == [target]
    assert entered == [target]
