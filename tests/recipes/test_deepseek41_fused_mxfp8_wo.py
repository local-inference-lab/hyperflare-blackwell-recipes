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

    # Non-prefill modes remain unfused.
    for mode in ("decode", "verify", "draft"):
        assert not ds_attention._supports_fused_mxfp8_wo(
            mode=mode, mla_tokens=64, heads=64,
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


@pytest.mark.parametrize("gathered", [False, True])
def test_functional_fused_mxfp8_wo_fx_graph_elides_bf16_attended_buffer(monkeypatch, gathered):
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

    attention = object.__new__(ds_attention.PreparedAttention)
    attention.attention, attention.output_projection = mla_op, wo_op
    attention.fused_mxfp8_wo = True
    sink, output_weight = mla_op.sink, wo_op.weights
    if gathered:
        mla_op.sink = wo_op.weights = None

    def forward(query, w_idx, w_len, pos, cs, sink_input):
        bases = attention._run_mla_block(
            query, w_idx, w_len, idx_sel=None, idx_len=None, pt_sh=None, req_sh=None,
            window_cache=None, positions=pos, layer_angles=cs, sink=sink_input if gathered else None,
        )
        return attention.run_output_projection(bases, weights=output_weight if gathered else None)

    gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(
        q, window_indices, window_lengths, positions, cos_sin_cache, sink
    )
    if gathered:
        sink_arg = [node for node in gm.graph.nodes if node.op == "placeholder"][-1]
        assert any(str(user.target) == "flare.compressed_mla_mxfp8_wo.default" for user in sink_arg.users)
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


def test_fused_mxfp8_wo_respects_already_mapped_guard():
    """Verify run_half, run_mla_wo_half, and _run suppress page_table iff dedup_map_indexed mapped selected."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention

    class _FakeCudaSelected:
        def __init__(self, inner: torch.Tensor):
            self._inner = inner
            self.is_cuda = True

        def __getitem__(self, sl):
            return self._inner[sl]

    h = 2
    n = 4
    token_pt = torch.arange(n * 4, dtype=torch.int32).view(n, 4)
    selected_t = _FakeCudaSelected(torch.arange(n * 8, dtype=torch.int32).view(n, 8))
    angles_t = torch.zeros((n, 64), dtype=torch.float32)
    win_idx = torch.zeros((n, 4), dtype=torch.int32)
    win_len = torch.ones((n,), dtype=torch.int32)
    win_slots = torch.arange(n, dtype=torch.int32)
    idx_len = torch.full((n,), 8, dtype=torch.int32)
    geom = SimpleNamespace(lengths=idx_len, index_lengths=idx_len, active_width=torch.tensor(8, dtype=torch.int32))
    indices = SimpleNamespace(
        angles={(True, 0): angles_t, (False, 0): angles_t},
        window_indices=win_idx,
        window_lengths=win_len,
        window_slots=win_slots,
        compressed=lambda ratio: geom,
    )
    metadata = SimpleNamespace(token_page_table=token_pt, state_rows=torch.arange(n, dtype=torch.int32))
    window_cache = torch.zeros((n, 16), dtype=torch.uint8)
    query_full = torch.zeros((n, 4, 8), dtype=torch.bfloat16)

    def _make_stub(*, dedup_map_indexed: bool):
        captured: list[dict] = []
        attn = object.__new__(PreparedAttention)
        attn.fused_mxfp8_wo = True
        attn.mla_fuses_mxfp8_wo = False
        attn.dedup_map_indexed = dedup_map_indexed
        attn.ratio = 2
        attn.half_tokens = h
        attn.token_offsets = torch.arange(n, dtype=torch.int32)
        attn.external_tail = False
        attn.dfly_indexed = False
        attn.split_swa_h24 = False
        attn.mode = "decode"
        attn.owns_window_metadata = False
        attn.window = window_cache
        attn.use_compressed_rope = True
        attn.split_k_norm = False
        attn.fused_qkv_norm_rope = False
        attn.norm_quant = None
        attn.concurrent_query = None
        attn.index_side = None
        attn.global_kv = None
        attn.selectors = ()
        attn.projections = {"qkv_a": lambda x: torch.zeros((x.shape[0], 1344), dtype=x.dtype)}
        attn.query_norm = lambda x: x
        attn.window_norm = lambda x: x
        attn.angles = SimpleNamespace(apply=lambda vals, ang: None)
        attn._project_q_b_with_rope = lambda q_low, ang, encoded_bases=None: query_full[: q_low.shape[0]]
        attn.window_writer = lambda vals, slots, history_rows=None, cache=None: None

        def _fake_attend_and_project(query, w_idx, w_len, **kwargs):
            captured.append(dict(kwargs))
            return None, torch.zeros((query.shape[0], 8), dtype=torch.bfloat16)

        attn._attend_and_project = _fake_attend_and_project
        return attn, captured

    for dedup in (True, False):
        # 1. run_half
        attn, cap = _make_stub(dedup_map_indexed=dedup)
        attn.run_half(
            torch.zeros((h, 16), dtype=torch.bfloat16),
            metadata,
            (selected_t, None, None),
            indices=indices,
            window_cache=window_cache,
            half_idx=0,
        )
        assert len(cap) == 1
        if dedup:
            assert cap[0]["page_table"] is None
        else:
            assert torch.equal(cap[0]["page_table"], token_pt[:h])

        # 2. run_mla_wo_half
        attn, cap = _make_stub(dedup_map_indexed=dedup)
        prefix_state = (query_full, window_cache, None, (selected_t, None, None), geom, angles_t)
        attn.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=1)
        assert len(cap) == 1
        if dedup:
            assert cap[0]["page_table"] is None
        else:
            assert torch.equal(cap[0]["page_table"], token_pt[h : 2 * h])

        # 3. _run
        attn, cap = _make_stub(dedup_map_indexed=dedup)
        attn._run(
            torch.zeros((n, 16), dtype=torch.bfloat16),
            metadata,
            (selected_t, None, None),
            indices=indices,
            window_cache=window_cache,
        )
        assert len(cap) == 1
        if dedup:
            assert cap[0]["page_table"] is None
        else:
            assert torch.equal(cap[0]["page_table"], token_pt)


def test_prepared_attention_h64_extend_disables_mg_q_angles_when_fused_mxfp8_wo(monkeypatch):
    """64-head extend clears q_angles_present when fused_mxfp8_wo is active and preserves it otherwise."""
    from hyperflare_recipes.components.paged_batch import Metadata

    class Component(SimpleNamespace):
        def functional(self, **kwargs):
            return self

    mla_decls: list[dict] = []

    def fake_mla(query, window, win_idx, win_len, sink, attended, **kwargs):
        q_angles = bool(kwargs.get("q_angles_present"))
        mla_decls.append({
            "heads": int(query.shape[1]), "mode": kwargs.get("mode"),
            "q_angles_present": kwargs.get("q_angles_present"),
            "mxfp8_wo_bases": kwargs.get("mxfp8_wo_bases"), "attended": attended,
        })
        return Component(plan=object(), uses_q_rope=lambda q=q_angles: q)

    monkeypatch.setattr(ds_attention.sm103_projection, "is_sm103", lambda _dev: False)
    for name in ("QuantizedProjection", "PreparedCompressedCacheWriter", "PreparedGroupedOutputProjection"):
        monkeypatch.setattr(ds_attention, name, lambda *args, **kwargs: Component(plan=object()))
    monkeypatch.setattr(ds_attention, "PreparedCompressedMLA", fake_mla)
    monkeypatch.setattr(ds_attention, "supports_prefill_mg_q_angles", lambda: True)
    monkeypatch.setattr(
        ds_attention.wo_projection, "input_storage_shapes", _stub_input_storage_shapes, raising=False
    )

    tokens = 64
    cfg = SimpleNamespace(
        text={"compress_ratios": [0], "rms_norm_eps": 1e-20, "candidate_source_layer_id": 0},
        source=lambda _layer: None,
    )
    pool = SimpleNamespace(
        config=cfg, window=lambda _layer, draft=False: torch.zeros((2, (128 + tokens) * 528), dtype=torch.uint8),
    )
    rotary = SimpleNamespace(frequencies={False: torch.zeros((128, 64)), True: torch.zeros((128, 64))})
    metadata = Metadata.allocate(tokens, 1, 4, "cpu", max_query_tokens=tokens)
    scratch = ds_attention.AttentionScratch.allocate(tokens, 1, "cpu")
    source = torch.zeros((tokens, 5120), dtype=torch.bfloat16)
    weights = {
        "qkv_a": SimpleNamespace(out_features=1792), "q_b": SimpleNamespace(out_features=64 * 512),
        "q_norm": torch.ones(1280, dtype=torch.bfloat16), "kv_norm": torch.ones(512, dtype=torch.bfloat16),
        "output": _fake_wo_weights(groups=8, group_width=4096), "sink": torch.zeros(64, dtype=torch.float32),
    }

    for fused_wo in (True, False):
        mla_decls.clear()
        monkeypatch.setattr(ds_attention, "_supports_fused_mxfp8_wo", lambda *_a, _v=fused_wo, **_kw: _v)
        attn = ds_attention.PreparedAttention(
            0, weights, source, scratch, metadata, pool, rotary,
            mode="prefill", world=1, session=None, name=f"h64.{fused_wo}",
            workspace=None, mla_compute_mode="auto",
        )
        assert attn._want_mxfp8_wo is False
        assert attn.fused_mxfp8_wo is fused_wo
        assert attn.mla_fused_q_rope is (not fused_wo)
        assert len(mla_decls) == 1
        assert mla_decls[0]["heads"] == 64
        assert mla_decls[0]["mode"] == "extend"
        assert (mla_decls[0]["mxfp8_wo_bases"] is not None) is fused_wo
        assert (mla_decls[0]["attended"] is None) is fused_wo
        assert mla_decls[0]["q_angles_present"] is (not fused_wo)
