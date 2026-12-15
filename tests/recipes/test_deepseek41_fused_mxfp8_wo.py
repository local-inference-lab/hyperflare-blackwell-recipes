# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU eligibility, ownership, validation, and FX graph checks for DeepSeek-V4.1 fused MLA->MXFP8 WO prefill."""

from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.gemm import wo_projection
from b12x.quantization import mxfp8
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.components import attention_output, compressed_mla
from hyperflare_recipes.fixtures import compressed_mla as mla_fixtures
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention


@torch.library.custom_op("flare_test::wo_prequantized_out", mutates_args=("out", "scratch"))
def _fake_wo_prequantized_op(
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    out: torch.Tensor,
    scratch: torch.Tensor,
) -> None:
    out.zero_()
    scratch.zero_()


@_fake_wo_prequantized_op.register_fake
def _fake_wo_prequantized_op_fake(values, scale_rows, scale_mma, out, scratch):
    pass


def _stub_input_storage_shapes(tokens: int, groups: int, group_width: int):
    values_shape = (tokens, group_width) if groups == 1 else (groups, tokens, group_width)
    scale_rows_shape = (groups, tokens, group_width // 32)
    m_pad = ((tokens + 127) // 128) * 128
    k_pad = ((group_width // 32 + 3) // 4) * 4
    scale_mma_shape = (groups, m_pad, k_pad)
    return values_shape, scale_rows_shape, scale_mma_shape


def _stub_input_rows_from_bases(values, scale_rows, scale_mma, *, groups: int):
    return SimpleNamespace(
        values=values if groups == 1 else values.reshape(-1, values.shape[-1]),
        scale_rows=scale_rows,
        scale_mma=scale_mma,
        bases=(values, scale_rows, scale_mma),
    )


def _fake_wo_weights(*, groups: int = 8, group_width: int = 4096) -> wo_projection.Weights:
    """Return a lightweight CPU wo_projection.Weights instance for eligibility checks."""
    empty_vals = torch.empty((1, 32), dtype=torch.float8_e4m3fn)
    empty_scales = torch.empty((1, 1), dtype=torch.uint8)
    rows = mxfp8.MXFP8Rows(empty_vals, empty_scales, empty_scales)
    return wo_projection.Weights(
        wo_a=rows,
        wo_b=rows,
        groups=groups,
        group_width=group_width,
        rank=1024,
        hidden=5120,
    )


def _patch_cuda_arch(monkeypatch, *, capability: tuple[int, int] = (12, 0)):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: capability)


def test_supports_fused_mxfp8_wo_capability_probe(monkeypatch):
    def fake_caps(*, fused_mxfp8_wo=False):
        return fused_mxfp8_wo

    def fake_invocation(*, mxfp8_wo_out=None):
        return mxfp8_wo_out

    full_wo = SimpleNamespace(
        input_rows_from_bases=_stub_input_rows_from_bases,
        input_storage_shapes=_stub_input_storage_shapes,
        run_prequantized_out=lambda *a, **kw: None,
    )
    monkeypatch.setattr(compressed_mla.mla, "Caps", fake_caps)
    monkeypatch.setattr(compressed_mla.mla, "invocation_from_tensors", fake_invocation)
    monkeypatch.setattr(compressed_mla, "wo_projection", full_wo)
    assert compressed_mla.supports_fused_mxfp8_wo()

    for attr in ("input_rows_from_bases", "input_storage_shapes", "run_prequantized_out"):
        partial_wo = SimpleNamespace(**{k: v for k, v in vars(full_wo).items() if k != attr})
        with monkeypatch.context() as mp:
            mp.setattr(compressed_mla, "wo_projection", partial_wo)
            assert not compressed_mla.supports_fused_mxfp8_wo()

    with monkeypatch.context() as mp:
        mp.setattr(compressed_mla.mla, "Caps", lambda: None)
        assert not compressed_mla.supports_fused_mxfp8_wo()

    with monkeypatch.context() as mp:
        mp.setattr(compressed_mla.mla, "invocation_from_tensors", lambda: None)
        assert not compressed_mla.supports_fused_mxfp8_wo()


def test_supports_fused_mxfp8_wo_eligibility_matrix(monkeypatch):
    _patch_cuda_arch(monkeypatch, capability=(12, 0))
    monkeypatch.setattr(ds_attention, "supports_fused_mxfp8_wo", lambda: True)
    cuda0 = torch.device("cuda", 0)
    split_angles = SimpleNamespace(split=True)
    interleaved_angles = SimpleNamespace(split=False)
    w_h64 = _fake_wo_weights(groups=8, group_width=4096)
    w_tp2 = _fake_wo_weights(groups=4, group_width=4096)
    w_tp4 = _fake_wo_weights(groups=2, group_width=4096)
    w_tp3 = _fake_wo_weights(groups=3, group_width=4096)

    # Eligible SM120 / SM121 prefill shapes.
    for heads, weights in ((64, w_h64), (16, w_tp4), (24, w_tp3)):
        assert ds_attention._supports_fused_mxfp8_wo(
            mode="prefill", mla_tokens=64, heads=heads,
            output_weight=weights, angles=split_angles, device=cuda0,
        )
    _patch_cuda_arch(monkeypatch, capability=(12, 1))
    assert ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=33, heads=64,
        output_weight=w_h64, angles=split_angles, device=cuda0,
    )

    # Reset to SM120 for negative cases.
    _patch_cuda_arch(monkeypatch, capability=(12, 0))

    # Wide-head (64H) decode and verify switch to single-pass extend and enable fused MXFP8 WO
    # strictly above 32 tokens (>= 33 at 64H).
    for mode in ("decode", "verify"):
        assert ds_attention._supports_fused_mxfp8_wo(
            mode=mode, mla_tokens=64, heads=64,
            output_weight=w_h64, angles=split_angles, device=cuda0,
        )
        assert ds_attention._supports_fused_mxfp8_wo(
            mode=mode, mla_tokens=33, heads=64,
            output_weight=w_h64, angles=split_angles, device=cuda0,
        )
        for tokens in (1, 16, 24, 32):
            assert not ds_attention._supports_fused_mxfp8_wo(
                mode=mode, mla_tokens=tokens, heads=64,
                output_weight=w_h64, angles=split_angles, device=cuda0,
            )

    # Narrow-head (16H) decode stays unfused; verify enables fusion starting at 128 tokens.
    for tokens in (64, 128, 256):
        assert not ds_attention._supports_fused_mxfp8_wo(
            mode="decode", mla_tokens=tokens, heads=16,
            output_weight=w_tp4, angles=split_angles, device=cuda0,
        )
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="verify", mla_tokens=127, heads=16,
        output_weight=w_tp4, angles=split_angles, device=cuda0,
    )
    assert ds_attention._supports_fused_mxfp8_wo(
        mode="verify", mla_tokens=128, heads=16,
        output_weight=w_tp4, angles=split_angles, device=cuda0,
    )

    # TP2 (32H) decode and verify switch to extend at mla_tokens * heads >= 1536 (48 tokens).
    for mode in ("decode", "verify"):
        for tokens in (24, 32, 47):
            assert not ds_attention._supports_fused_mxfp8_wo(
                mode=mode, mla_tokens=tokens, heads=32,
                output_weight=w_tp2, angles=split_angles, device=cuda0,
            )
        assert ds_attention._supports_fused_mxfp8_wo(
            mode=mode, mla_tokens=48, heads=32,
            output_weight=w_tp2, angles=split_angles, device=cuda0,
        )

    # Draft stays unfused even at wide shapes.
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="draft", mla_tokens=64, heads=64,
        output_weight=w_h64, angles=split_angles, device=cuda0,
    )

    # Small M <= 32 stays on unfused a16_tc_gemv path.
    for tokens in (1, 16, 32):
        assert not ds_attention._supports_fused_mxfp8_wo(
            mode="prefill", mla_tokens=tokens, heads=64,
            output_weight=w_h64, angles=split_angles, device=cuda0,
        )

    # Non-divisible-by-8 heads, mismatched group_width / groups, BF16 dict weights, non-split angles.
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=12,
        output_weight=_fake_wo_weights(groups=2, group_width=3072), angles=split_angles, device=cuda0,
    )
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight=w_tp4, angles=split_angles, device=cuda0,
    )
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight={"wo_a": None, "wo_b": None}, angles=split_angles, device=cuda0,
    )
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight=w_h64, angles=None, device=cuda0,
    )
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight=w_h64, angles=interleaved_angles, device=cuda0,
    )

    # Non-SM120/SM121 devices and CPU remain unfused.
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight=w_h64, angles=split_angles, device=torch.device("cpu"),
    )
    for capability in ((10, 3), (10, 0), (9, 0)):
        _patch_cuda_arch(monkeypatch, capability=capability)
        assert not ds_attention._supports_fused_mxfp8_wo(
            mode="prefill", mla_tokens=64, heads=64,
            output_weight=w_h64, angles=split_angles, device=cuda0,
        )

    # Missing b12x fused capability disables fusion.
    _patch_cuda_arch(monkeypatch, capability=(12, 0))
    monkeypatch.setattr(ds_attention, "supports_fused_mxfp8_wo", lambda: False)
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight=w_h64, angles=split_angles, device=cuda0,
    )


def test_wide_extend_stage_cutoffs():
    # Wide-head (>= 32 local query heads) qualifies decode and verify for fused extend at
    # mla_tokens > 32 and mla_tokens * heads >= 1536 (33+ at 64H, 48+ at 32H).
    for mode in ("decode", "verify"):
        for tokens in (1, 23, 24, 32):
            assert not ds_attention._is_wide_extend_stage(mode=mode, mla_tokens=tokens, heads=64)
        assert ds_attention._is_wide_extend_stage(mode=mode, mla_tokens=33, heads=64)
        assert ds_attention._is_wide_extend_stage(mode=mode, mla_tokens=512, heads=64)
        for tokens in (23, 24, 32, 47):
            assert not ds_attention._is_wide_extend_stage(mode=mode, mla_tokens=tokens, heads=32)
        assert ds_attention._is_wide_extend_stage(mode=mode, mla_tokens=48, heads=32)
        assert ds_attention._is_wide_extend_stage(mode=mode, mla_tokens=512, heads=32)

    # Narrow-head (< 32 local query heads) keeps decode in decode mode and qualifies verify at
    # max(128, ceil(1536 / heads)) tokens (128 for 16H/24H, 192 for 8H).
    for heads in (8, 16, 24):
        for tokens in (1, 24, 64, 128, 512):
            assert not ds_attention._is_wide_extend_stage(mode="decode", mla_tokens=tokens, heads=heads)
    for heads in (16, 24):
        assert not ds_attention._is_wide_extend_stage(mode="verify", mla_tokens=127, heads=heads)
        assert ds_attention._is_wide_extend_stage(mode="verify", mla_tokens=128, heads=heads)
    assert not ds_attention._is_wide_extend_stage(mode="verify", mla_tokens=191, heads=8)
    assert ds_attention._is_wide_extend_stage(mode="verify", mla_tokens=192, heads=8)

    # Draft stays in decode mode across widths and head counts.
    for heads in (16, 64):
        for tokens in (1, 24, 64, 128, 512):
            assert not ds_attention._is_wide_extend_stage(mode="draft", mla_tokens=tokens, heads=heads)


def test_functional_fused_mxfp8_wo_fx_graph_elides_bf16_attended_buffer(monkeypatch):
    """Functional tracing emits fused MLA->MXFP8 WO custom ops without a BF16 [M, H, 512] intermediate."""
    tokens, heads, groups, group_width, hidden = 64, 16, 2, 4096, 5120
    has_native_wo = (
        hasattr(wo_projection, "run_prequantized_out")
        and hasattr(wo_projection, "input_storage_shapes")
    )
    if has_native_wo:
        val_shape, sr_shape, sm_shape = wo_projection.input_storage_shapes(tokens, groups, group_width)
        expected_wo_target = "b12x.wo_projection_prequantized_out.default"
    else:
        val_shape, sr_shape, sm_shape = _stub_input_storage_shapes(tokens, groups, group_width)

        def _fake_run_prequantized_out(source, _weights, *, out, scratch, plan):
            values, scale_rows, scale_mma = source
            _fake_wo_prequantized_op(values, scale_rows, scale_mma, out, scratch)
            return out

        monkeypatch.setattr(wo_projection, "run_prequantized_out", _fake_run_prequantized_out, raising=False)
        expected_wo_target = "flare_test.wo_prequantized_out.default"

    mla_op = object.__new__(compressed_mla.PreparedCompressedMLA)
    mla_op.plan = SimpleNamespace(handle=1)
    mla_op.scale = 512 ** -0.5
    mla_op.window = torch.empty((2, 128 * 528), dtype=torch.uint8)
    mla_op.sink = torch.zeros((heads,), dtype=torch.float32)
    mla_op.indexed = None
    mla_op.inputs = None
    mla_op.fused_mxfp8_wo = True
    mla_op.mxfp8_bases_layout = (
        (val_shape, torch.float8_e4m3fn),
        (sr_shape, torch.uint8),
        (sm_shape, torch.uint8),
    )
    mla_op.scratch_layout = (((4096,), torch.uint8),)

    wo_op = object.__new__(attention_output.PreparedGroupedOutputProjection)
    wo_op.plan = SimpleNamespace(handle=2)
    wo_op.weights = _fake_wo_weights(groups=groups, group_width=group_width)
    wo_op.prequantized = True
    wo_op._fused_inv_rope = False
    wo_op.inv_rope = False
    wo_op.output = None
    wo_op.scratch = None
    wo_op.output_layout = ((tokens, hidden), (hidden, 1), torch.bfloat16)
    wo_op.scratch_layout = (((4096,), torch.uint8),)

    q = torch.empty((tokens, heads, 512), dtype=torch.bfloat16)
    window_indices = torch.zeros((tokens, 128), dtype=torch.int32)
    window_lengths = torch.full((tokens,), 128, dtype=torch.int32)
    positions = torch.arange(tokens, dtype=torch.int32)
    cos_sin_cache = torch.zeros((tokens, 64), dtype=torch.float32)

    def forward(query, w_idx, w_len, pos, cs):
        bases = mla_op(query, w_idx, w_len, positions=pos, cos_sin_cache=cs)
        return wo_op(bases)

    gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(
        q, window_indices, window_lengths, positions, cos_sin_cache
    )
    targets = [str(node.target) for node in gm.graph.nodes if node.op == "call_function"]
    assert "flare.compressed_mla_mxfp8_wo.default" in targets
    assert expected_wo_target in targets
    assert "flare.compressed_mla.default" not in targets
    assert "b12x.wo_projection_inv_rope_out.default" not in targets

    # Verify no BF16 [tokens, heads, 512] intermediate allocation exists in the traced graph.
    for node in gm.graph.nodes:
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            assert not (
                val.dtype == torch.bfloat16
                and tuple(val.shape) == (tokens, heads, 512)
                and node.op != "placeholder"
            ), f"unexpected BF16 attended allocation in fused FX graph: {node}"


@pytest.mark.parametrize("use_arena", [True, False])
def test_prequantized_wo_prepare_owners_respects_scratch_arena(monkeypatch, use_arena):
    """Prequantized WO prepare_call routes declaration x_q through prime_owners instead of pinning it."""
    tokens, groups, group_width, hidden = 64, 2, 4096, 5120
    captured = {}

    class _FakePlan:
        def request(self, *, name, prepare_call, benchmark_call):
            captured["name"] = name
            captured["prepare_call"] = prepare_call
            captured["benchmark_call"] = benchmark_call
            return self

        def scratch_specs(self):
            return (SimpleNamespace(shape=(256,), dtype=torch.uint8, nbytes=256, device=torch.device("cpu")),)

    monkeypatch.setattr(wo_projection, "plan", lambda caps, invocation=None: _FakePlan())
    monkeypatch.setattr(wo_projection, "input_storage_shapes", _stub_input_storage_shapes, raising=False)
    monkeypatch.setattr(wo_projection, "input_rows_from_bases", _stub_input_rows_from_bases, raising=False)
    monkeypatch.setattr(wo_projection, "run_prequantized_out", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(attention_output, "declare", lambda _session, _reqs: None)
    monkeypatch.setattr(attention_output, "register_finalizer", lambda _session, _fn, workspace=None: None)

    weights = _fake_wo_weights(groups=groups, group_width=group_width)
    val_shape, sr_shape, sm_shape = _stub_input_storage_shapes(tokens, groups, group_width)
    bases = (
        torch.empty(val_shape, dtype=torch.float8_e4m3fn),
        torch.empty(sr_shape, dtype=torch.uint8),
        torch.empty(sm_shape, dtype=torch.uint8),
    )
    x_q = _stub_input_rows_from_bases(*bases, groups=groups)
    # Use singleton-group shape check compatible with _stub_input_rows_from_bases (values.shape[0] == tokens).
    x_q.values = torch.empty((tokens, group_width), dtype=torch.float8_e4m3fn)
    output = torch.empty((tokens, hidden), dtype=torch.bfloat16)

    arena = ScratchArena("cpu") if use_arena else None
    if arena is not None:
        arena.reserve(512)

    attention_output.PreparedGroupedOutputProjection(
        x_q, weights, output, session=object(), name="test.wo", workspace=arena, prequantized=True,
    )

    fake_state = SimpleNamespace(
        scratch_specs=lambda: (
            SimpleNamespace(shape=(256,), dtype=torch.uint8, nbytes=256, device=torch.device("cpu")),
        ),
        run_prequantized=lambda **_kw: None,
    )
    prepare_call = captured["prepare_call"](fake_state)
    if use_arena:
        assert x_q not in prepare_call.owners
        assert prepare_call.owners == (weights, arena)
    else:
        assert x_q in prepare_call.owners
        assert weights in prepare_call.owners

    benchmark_call = captured["benchmark_call"](fake_state)
    # Benchmark trials keep their shared fixture holder (and its tensors) alive until trial close.
    assert weights in benchmark_call.owners
    holder = benchmark_call.owners[0]
    assert isinstance(holder, attention_output._BenchmarkFixture)
    assert any(isinstance(o, torch.Tensor) and o.shape == val_shape for o in holder.items)
    assert any(isinstance(o, torch.Tensor) and o.shape == (tokens, hidden) for o in holder.items)


@pytest.mark.parametrize("missing_attr", ["run_prequantized_out", "input_rows_from_bases", "input_storage_shapes"])
def test_prequantized_wo_rejects_missing_b12x_symbols(monkeypatch, missing_attr):
    full_wo = {
        "run_prequantized_out": lambda *a, **kw: None,
        "input_rows_from_bases": _stub_input_rows_from_bases,
        "input_storage_shapes": _stub_input_storage_shapes,
    }
    full_wo.pop(missing_attr)
    monkeypatch.setattr(attention_output, "wo_projection", SimpleNamespace(**full_wo))

    weights = _fake_wo_weights(groups=2, group_width=4096)
    output = torch.empty((64, 5120), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="prequantized grouped output projection"):
        attention_output.PreparedGroupedOutputProjection(
            (), weights, output, session=object(), name="test.wo", workspace=None, prequantized=True,
        )


def test_prepared_compressed_mla_and_fixture_validate_fused_mxfp8_geometry_and_dtypes(monkeypatch):
    monkeypatch.setattr(compressed_mla, "supports_fused_mxfp8_wo", lambda: True)
    monkeypatch.setattr(wo_projection, "input_storage_shapes", _stub_input_storage_shapes, raising=False)
    monkeypatch.setattr(wo_projection, "input_rows_from_bases", _stub_input_rows_from_bases, raising=False)

    tokens, heads, hpg = 64, 16, 8
    groups = heads // hpg
    val_shape, sr_shape, sm_shape = _stub_input_storage_shapes(tokens, groups, hpg * 512)
    valid_bases = (
        torch.empty(val_shape, dtype=torch.float8_e4m3fn),
        torch.empty(sr_shape, dtype=torch.uint8),
        torch.empty(sm_shape, dtype=torch.uint8),
    )
    query = torch.empty((tokens, heads, 512), dtype=torch.bfloat16)
    window = torch.empty((2, 128 * 528), dtype=torch.uint8)
    indices = torch.zeros((tokens, 128), dtype=torch.int32)
    lengths = torch.full((tokens,), 128, dtype=torch.int32)
    sink = torch.zeros((heads,), dtype=torch.float32)
    positions = torch.arange(tokens, dtype=torch.int32)
    cos_sin = torch.zeros((tokens, 64), dtype=torch.float32)

    def make_mla(**overrides):
        kwargs = dict(
            mxfp8_wo_bases=valid_bases,
            positions=positions,
            cos_sin_cache=cos_sin,
            mxfp8_heads_per_group=hpg,
        )
        kwargs.update(overrides)
        return compressed_mla.PreparedCompressedMLA(
            query, window, indices, lengths, sink, None,
            mode="extend", session=object(), name="test.mla", workspace=None,
            **kwargs,
        )

    # Zero, negative, and non-divisible mxfp8_heads_per_group raise ValueError.
    for bad_hpg in (0, -8, 6):
        with pytest.raises(ValueError, match="mxfp8_heads_per_group"):
            make_mla(mxfp8_heads_per_group=bad_hpg)

    # Wrong tuple length or mismatched base shape/dtype raises ValueError.
    with pytest.raises(ValueError, match="3-tuple"):
        make_mla(mxfp8_wo_bases=valid_bases[:2])
    with pytest.raises(ValueError, match="values base"):
        make_mla(mxfp8_wo_bases=(torch.empty((groups, tokens + 1, hpg * 512), dtype=torch.float8_e4m3fn), valid_bases[1], valid_bases[2]))
    with pytest.raises(ValueError, match="scale_rows base"):
        make_mla(mxfp8_wo_bases=(valid_bases[0], torch.empty(sr_shape, dtype=torch.int32), valid_bases[2]))

    # Unsupported positions / cos_sin dtypes and malformed cos_sin geometry raise ValueError.
    with pytest.raises(ValueError, match="positions must be int32 or int64"):
        make_mla(positions=torch.arange(tokens, dtype=torch.int16))
    with pytest.raises(ValueError, match="cos_sin_cache must be float32 or bfloat16"):
        make_mla(cos_sin_cache=torch.zeros((tokens, 64), dtype=torch.float16))
    with pytest.raises(ValueError, match="cos_sin_cache must be 2D"):
        make_mla(cos_sin_cache=torch.zeros((tokens * 64,), dtype=torch.float32))
    with pytest.raises(ValueError, match="cos_sin_cache must be 2D"):
        make_mla(cos_sin_cache=torch.zeros((tokens, 32), dtype=torch.float32))

    # Fixture Inputs validates direct torch.dtype and stride without silent coercion.
    binding = dict(q=query, swa_indices=indices, swa_lengths=lengths,
                   indexed_indices=None, indexed_lengths=None, indexed_page_table=None)
    with pytest.raises(ValueError, match="positions_dtype"):
        mla_fixtures.Inputs(
            query, window, None, binding, "deepseek_v41", 128, 64,
            fused_mxfp8_wo=True, mxfp8_heads_per_group=hpg, positions_dtype=torch.int16,
        )
    with pytest.raises(ValueError, match="cos_sin_dtype"):
        mla_fixtures.Inputs(
            query, window, None, binding, "deepseek_v41", 128, 64,
            fused_mxfp8_wo=True, mxfp8_heads_per_group=hpg, cos_sin_dtype=torch.float16,
        )
    with pytest.raises(ValueError, match="cos_sin_stride"):
        mla_fixtures.Inputs(
            query, window, None, binding, "deepseek_v41", 128, 64,
            fused_mxfp8_wo=True, mxfp8_heads_per_group=hpg, cos_sin_stride=32,
        )
    with pytest.raises(ValueError, match="mxfp8_heads_per_group"):
        mla_fixtures.Inputs(
            query, window, None, binding, "deepseek_v41", 128, 64,
            fused_mxfp8_wo=True, mxfp8_heads_per_group=0,
        )


@pytest.mark.parametrize(
    ("mode", "world", "tokens", "has_fused_b12x", "expected_mla_mode", "expected_fused", "expected_decode_cap"),
    [
        ("decode", 4, 8, True, "decode", False, 8),
        ("decode", 2, 32, True, "decode", False, 32),
        ("decode", 2, 48, True, "extend", True, None),
        ("decode", 1, 24, True, "decode", False, 24),
        ("decode", 1, 32, True, "decode", False, 32),
        ("decode", 1, 33, True, "extend", True, None),
        ("decode", 1, 64, True, "extend", True, None),
        ("decode", 1, 64, False, "decode", False, 64),
        ("verify", 2, 32, True, "decode", False, 32),
        ("verify", 2, 48, True, "extend", True, None),
        ("verify", 1, 64, True, "extend", True, None),
        ("verify", 4, 128, True, "extend", True, None),
        ("verify", 4, 128, False, "decode", False, 128),
        ("draft", 1, 64, True, "decode", False, 64),
    ],
)
def test_prepared_attention_wires_mla_mode_and_fused_wo(
    monkeypatch, mode, world, tokens, has_fused_b12x, expected_mla_mode, expected_fused, expected_decode_cap
):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.deepseek41 import config as ds_config
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool

    _patch_cuda_arch(monkeypatch, capability=(12, 0))
    monkeypatch.setattr(ds_attention, "supports_fused_mxfp8_wo", lambda: has_fused_b12x)
    monkeypatch.setattr(wo_projection, "input_storage_shapes", _stub_input_storage_shapes, raising=False)
    monkeypatch.setattr(ds_attention.sm103_projection, "is_sm103", lambda _d: False)
    monkeypatch.setattr(ds_attention.mla_norm_mxfp8, "is_supported", lambda _d: False)

    recorded = {}

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.plan = SimpleNamespace()

        def functional(self, *args, **kwargs):
            return self

    class _StubMLA(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            recorded["mla_args"] = args
            recorded["mla_kwargs"] = kwargs
            self.fused_mxfp8_wo = kwargs.get("mxfp8_wo_bases") is not None

    class _StubWO(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            recorded["wo_kwargs"] = kwargs
            self.prequantized = bool(kwargs.get("prequantized", False))

    monkeypatch.setattr(ds_attention, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(ds_attention, "PreparedCompressedCacheWriter", _StubOp)
    monkeypatch.setattr(ds_attention, "PreparedRMSNorm", _StubOp)
    monkeypatch.setattr(ds_attention, "PreparedCompressedMLA", _StubMLA)
    monkeypatch.setattr(ds_attention, "PreparedGroupedOutputProjection", _StubWO)

    config = ds_config.ModelConfig(
        {
            **ds_config.TEXT_GEOMETRY,
            **ds_config.QUALIFIED_ENCODER_SCHEDULE,
            "rms_norm_eps": 1e-20,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "rope_theta": 10000.0,
            "compress_rope_theta": 10000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 40.0,
            },
        },
        {},
        draft_override=ds_config.DSparkConfig(1, 8, 0, (0,), 256, 256, 3),
    )
    heads = 64 // world
    groups = heads // 8
    device = torch.device("cuda:0")
    with FakeTensorMode():
        weights = {
            "qkv_a": torch.zeros((1792, 5120), dtype=torch.bfloat16, device=device),
            "q_b": torch.zeros((heads * 512, 1280), dtype=torch.bfloat16, device=device),
            "output": _fake_wo_weights(groups=groups, group_width=4096),
            "q_norm": torch.ones((1280,), dtype=torch.bfloat16, device=device),
            "kv_norm": torch.ones((512,), dtype=torch.bfloat16, device=device),
            "sink": torch.zeros((heads,), dtype=torch.float32, device=device),
        }
        pool = ContinuationPool.allocate(config, tokens + 1, 8, device, dspark=mode == "draft")
        metadata = Metadata.allocate(tokens, tokens, 2, device, max_query_tokens=1)
        scratch = ds_attention.AttentionScratch.allocate(tokens, world, device)
        source = torch.zeros((tokens, 5120), dtype=torch.bfloat16, device=device)
        rotary = ds_attention.Rotary(config, device)
        attn = ds_attention.PreparedAttention(
            0, weights, source, scratch, metadata, pool, rotary,
            mode=mode, world=world, session=object(), name=f"{mode}.attn", workspace=None,
        )

    assert attn.fused_mxfp8_wo is expected_fused
    assert recorded["mla_kwargs"]["mode"] == expected_mla_mode
    assert recorded["mla_kwargs"]["decode_row_capacity"] == expected_decode_cap
    assert (recorded["mla_kwargs"].get("mxfp8_wo_bases") is not None) is expected_fused
    assert (recorded["mla_args"][5] is None) is expected_fused
    assert recorded["wo_kwargs"].get("prequantized", False) is expected_fused
