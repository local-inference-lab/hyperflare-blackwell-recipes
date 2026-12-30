# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for in-place shared-expert steering before the residual add."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.steering import project_subspace_steering
from hyperflare_recipes.recipes.deepseek41 import decoder
from hyperflare_recipes.recipes.deepseek41.steering import (
    LayerSteering,
    steer_attention,
    steer_shared_expert,
    steer_shared_expert_,
)


def _make_steering(
    hidden: int, *, rank: int = 1, alpha: float = 3.26, device: torch.device | None = None
) -> LayerSteering:
    dev = torch.device("cpu") if device is None else device
    generator = torch.Generator(device="cpu").manual_seed(20261217 + hidden + rank)
    direction = torch.zeros((rank, hidden), dtype=torch.float32)
    for row in range(rank):
        direction[row] = torch.randn((hidden,), generator=generator, dtype=torch.float32)
    direction = torch.nn.functional.normalize(direction, dim=1)
    alpha_tensor = torch.tensor([alpha], dtype=torch.float32)
    gain_delta = torch.linspace(-0.25, 0.25, hidden, dtype=torch.float32)
    return LayerSteering(
        alpha_tensor=alpha_tensor.to(dev),
        direction=direction.to(dev),
        attention_gain_delta=gain_delta.to(dev),
    )


def _assert_same_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))


def _special_bf16_rows(rows: int, hidden: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(4096 + rows + hidden)
    values = torch.randn((rows, hidden), generator=generator, dtype=torch.float32).to(torch.bfloat16)
    special_bits = torch.tensor(
        [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC1, 0x7F81, 0x0001, 0x8001, 0x7F7F, 0xFF7F],
        dtype=torch.uint16,
    )
    flat = values.view(torch.uint16).reshape(-1)
    flat[: special_bits.numel()] = special_bits
    return values


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("use_tensor_strength", [False, True])
@pytest.mark.parametrize("with_gain", [False, True])
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "sliced"])
def test_project_subspace_steering_inplace_bit_exact_edge_cases(
    rank: int, use_tensor_strength: bool, with_gain: bool, layout: str
) -> None:
    rows, hidden = 9, 128
    steering = _make_steering(hidden, rank=rank)
    basis = steering.direction[:, :hidden].contiguous()
    strength = steering.alpha_tensor if use_tensor_strength else 3.26
    gain = steering.attention_gain_delta if with_gain else None
    scales = torch.tensor(
        [0.0, -0.0, 0.5, 1.0, 1.5, 1e-42, 2.0, 0.0, -0.0], dtype=torch.float32
    ).unsqueeze(1)

    if layout == "contiguous":
        original = _special_bf16_rows(rows, hidden)
    elif layout == "transposed":
        original = _special_bf16_rows(hidden, rows).t()
    else:
        backing = _special_bf16_rows(rows, hidden * 2)
        original = backing[:, :hidden]

    expected = project_subspace_steering(original.clone(), basis, strength, scales, gain_delta=gain)
    buffer = original.clone(memory_format=torch.preserve_format)
    if layout == "sliced":
        backing = torch.zeros((rows, hidden * 2), dtype=torch.bfloat16)
        backing[:, :hidden] = original
        buffer = backing[:, :hidden]

    returned = project_subspace_steering(buffer, basis, strength, scales, gain_delta=gain, inplace=True)
    assert returned is buffer
    _assert_same_bits(buffer, expected)
    if layout == "sliced":
        assert not torch.count_nonzero(backing[:, hidden:])


def test_project_subspace_steering_inplace_zero_strength_is_noop() -> None:
    output = _special_bf16_rows(4, 64)
    before = output.clone()
    basis = torch.ones((1, 64), dtype=torch.float32)
    scales = torch.zeros((4, 1), dtype=torch.float32)
    returned = project_subspace_steering(output, basis, 0.0, scales, inplace=True)
    assert returned is output
    _assert_same_bits(output, before)

    # Disjoint stepped view with scalar zero strength must also return identity without error.
    backing = torch.arange(1, 9, dtype=torch.bfloat16).reshape(1, 8)
    backing_before = backing.clone()
    stepped = backing[:, ::2]
    stepped_basis = torch.ones((1, 4), dtype=torch.float32)
    stepped_scale = torch.ones((1, 1), dtype=torch.float32)
    assert project_subspace_steering(stepped, stepped_basis, 0.0, stepped_scale, inplace=True) is stepped
    _assert_same_bits(backing, backing_before)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA",
)
def test_project_subspace_steering_inplace_zero_strength_stepped_cuda() -> None:
    backing = torch.arange(1, 9, dtype=torch.bfloat16, device="cuda").reshape(1, 8)
    before = backing.clone()
    stepped = backing[:, ::2]
    basis = torch.ones((1, 4), dtype=torch.float32, device="cuda")
    scale = torch.ones((1, 1), dtype=torch.float32, device="cuda")
    returned = project_subspace_steering(stepped, basis, 0.0, scale, inplace=True)
    assert returned is stepped
    _assert_same_bits(backing.cpu(), before.cpu())


@pytest.mark.parametrize("shape", [(256, 4096), (256, 5120), (257, 5120)])
def test_shared_expert_combine_inplace_matches_out_of_place_bit_exact(shape: tuple[int, int]) -> None:
    rows, hidden = shape
    steering = _make_steering(hidden)
    routed = _special_bf16_rows(rows, hidden)
    shared = _special_bf16_rows(rows, hidden)
    scales = torch.linspace(0.0, 1.0, rows, dtype=torch.float32).unsqueeze(1)
    scales[0] = 0.0
    scales[1] = -0.0

    routed_before = routed.clone()
    shared_before = shared.clone()
    expected = routed + steer_shared_expert(shared_before, steering, scales)

    buffer = shared.clone()
    returned = steer_shared_expert_(buffer, steering, scales)
    actual = routed + returned

    assert returned is buffer
    _assert_same_bits(actual, expected)
    _assert_same_bits(routed, routed_before)


def test_fused_residual_rank1_correction_is_not_bit_exact() -> None:
    """Quantify why ``self.shared(x, residual=routed)`` plus a rank-1 correction fails exactness."""
    rows, hidden = 256, 4096
    steering = _make_steering(hidden)
    routed = _special_bf16_rows(rows, hidden)
    shared = _special_bf16_rows(rows, hidden)
    scales = torch.linspace(0.0, 1.0, rows, dtype=torch.float32).unsqueeze(1)

    expected = routed + steer_shared_expert(shared, steering, scales)

    fused = routed + shared
    recovered_shared = fused - routed
    coords = recovered_shared.float() @ steering.direction.t()
    correction = (coords @ steering.direction) * (scales * steering.alpha_tensor)
    candidate = fused - correction.to(torch.bfloat16)

    mismatches = (candidate.view(torch.uint16) != expected.view(torch.uint16)).sum().item()
    finite = torch.isfinite(candidate.float()) & torch.isfinite(expected.float())
    max_abs = (candidate.float() - expected.float())[finite].abs().max().item()
    print(
        f"\n[rank-1 correction vs in-place] mismatches={mismatches}/{rows * hidden} "
        f"({mismatches / (rows * hidden):.2%}) max_abs={max_abs:.6g}"
    )
    assert mismatches > 0.05 * rows * hidden
    assert max_abs > 0.0


class _FunctionalSharedMLP(PreparedMLP):
    def __init__(self, fn, *, supports_residual: bool = True) -> None:
        self.output = None
        self.down_projection = SimpleNamespace(output=None)
        self._supports_residual = supports_residual
        self._fn = fn

    @property
    def supports_residual(self) -> bool:
        return self._supports_residual

    def __call__(self, source, *, residual=None, **kwargs):
        out = self._fn(source)
        return out if residual is None else residual + out


class _PersistentSharedMLP(PreparedMLP):
    def __init__(self, buffer: torch.Tensor) -> None:
        self.output = buffer
        self.down_projection = SimpleNamespace(output=buffer)
        self.buffer = buffer

    @property
    def supports_residual(self) -> bool:
        return False

    def __call__(self, source, **kwargs):
        self.buffer.copy_(source)
        return self.buffer


def _make_ffn_layer(shared_module, steering: LayerSteering | None) -> decoder.PreparedLayer:
    layer = decoder.PreparedLayer.__new__(decoder.PreparedLayer)
    layer.steering = steering
    layer.concurrent_shared = None
    layer.prefill_shared_preinit_scatter = False
    layer.ffn_packed_gather = False
    layer.ffn_quantizer_plan = None
    layer.shared = shared_module
    layer.experts = lambda vals, ids, weights, **kw: vals
    return layer


def _make_concrete_functional_mlp(fn) -> PreparedMLP:
    shared = PreparedMLP.__new__(PreparedMLP)
    shared.output = None
    shared.down_projection = SimpleNamespace(output=None)
    shared._functional_layout = ()
    shared.up_projection = lambda x: x
    shared.fused_swiglu_down = lambda x, residual: fn(x) if residual is None else residual + fn(x)
    return shared


def test_run_ffn_gathered_ephemeral_uses_inplace_and_matches_reference(monkeypatch) -> None:
    rows, hidden = 64, 256
    steering = _make_steering(hidden)
    routed = _special_bf16_rows(rows, hidden)
    shared_template = _special_bf16_rows(rows, hidden)
    scales = torch.linspace(0.0, 1.0, rows, dtype=torch.float32).unsqueeze(1)
    scales[0] = -0.0

    allocated: list[torch.Tensor] = []

    def produce_fresh(_vals):
        fresh = shared_template.clone()
        allocated.append(fresh)
        return fresh

    in_place_calls = []
    out_of_place_calls = []
    monkeypatch.setattr(decoder, "steer_shared_expert_", lambda *a, **kw: in_place_calls.append((a, kw)) or steer_shared_expert_(*a, **kw))
    monkeypatch.setattr(decoder, "steer_shared_expert", lambda *a, **kw: out_of_place_calls.append((a, kw)) or steer_shared_expert(*a, **kw))

    shared_module = _make_concrete_functional_mlp(produce_fresh)
    layer = _make_ffn_layer(shared_module, steering)
    route_ids = torch.zeros((rows, 2), dtype=torch.int32)
    route_weights = torch.ones((rows, 2), dtype=torch.float32)
    meta = torch.cat((route_ids, route_weights.view(torch.int32)), dim=1)

    routed_before = routed.clone()
    projected = steer_shared_expert(shared_template, steering, scales)
    expected = routed + projected
    got, got_ids = layer._run_ffn_gathered(routed, meta, token_scale=scales)
    assert len(allocated) == 1
    assert got is allocated[0]
    _assert_same_bits(allocated[0], expected)

    assert len(in_place_calls) == 1
    assert len(out_of_place_calls) == 0
    _assert_same_bits(got, expected)
    _assert_same_bits(routed, routed_before)
    assert torch.equal(got_ids, route_ids)


@pytest.mark.parametrize("owner_kind", ["persistent_mlp", "subclass_mlp", "plain_callable"])
def test_run_ffn_gathered_non_ephemeral_fails_closed_to_out_of_place(monkeypatch, owner_kind: str) -> None:
    rows, hidden = 32, 128
    steering = _make_steering(hidden)
    routed = _special_bf16_rows(rows, hidden)
    shared_value = _special_bf16_rows(rows, hidden)
    scales = torch.linspace(0.0, 1.0, rows, dtype=torch.float32).unsqueeze(1)

    in_place_calls = []
    out_of_place_calls = []
    monkeypatch.setattr(decoder, "steer_shared_expert_", lambda *a, **kw: in_place_calls.append((a, kw)) or steer_shared_expert_(*a, **kw))
    monkeypatch.setattr(decoder, "steer_shared_expert", lambda *a, **kw: out_of_place_calls.append((a, kw)) or steer_shared_expert(*a, **kw))

    persistent_buffer = shared_value.clone()
    if owner_kind == "persistent_mlp":
        shared_module = _PersistentSharedMLP(persistent_buffer)
    elif owner_kind == "subclass_mlp":
        # Subclass with output=None returning a disjoint persistent buffer must fail closed in eager and compiled modes.
        shared_module = _FunctionalSharedMLP(lambda vals: persistent_buffer)
    else:
        shared_module = lambda vals, **kw: persistent_buffer

    layer = _make_ffn_layer(shared_module, steering)
    route_ids = torch.zeros((rows, 2), dtype=torch.int32)
    route_weights = torch.ones((rows, 2), dtype=torch.float32)
    meta = torch.cat((route_ids, route_weights.view(torch.int32)), dim=1)

    got, _ = layer._run_ffn_gathered(routed, meta, token_scale=scales)
    expected = routed + steer_shared_expert(shared_value, steering, scales)

    assert len(in_place_calls) == 0
    assert len(out_of_place_calls) == 1
    _assert_same_bits(got, expected)
    _assert_same_bits(persistent_buffer, shared_value)
    if owner_kind == "subclass_mlp":
        compiled = torch.compile(layer._run_ffn_gathered, backend="aot_eager", fullgraph=True)
        for _ in range(2):
            got_c, _ = compiled(routed, meta, token_scale=scales)
            _assert_same_bits(got_c, expected)
            _assert_same_bits(persistent_buffer, shared_value)


@pytest.mark.parametrize("ownership", ["functional", "persistent", "alias"])
def test_concurrent_shared_output_ownership(ownership):
    owner = decoder.ConcurrentSharedExpert.__new__(decoder.ConcurrentSharedExpert)
    pool = _special_bf16_rows(16, 64)
    routed = pool[:8]
    shared = pool[7:15] if ownership == "alias" else pool[8:]
    owner.outputs = [shared] if ownership == "persistent" else None
    layer = _make_steering(64)
    scales = torch.ones(8, 1)
    original = pool.clone()
    expected = steer_shared_expert(shared, layer, scales)
    actual = decoder._steer_shared_output(owner, shared, routed, layer, scales)
    assert (actual is shared) == (ownership == "functional")
    _assert_same_bits(actual, expected)
    if ownership == "functional":
        original[8:].copy_(expected)
    _assert_same_bits(pool, original)


@pytest.mark.parametrize("alias", [False, True])
def test_compiled_gathered_ffn_preserves_routed_storage(alias: bool) -> None:
    steering = _make_steering(64)
    if alias:
        shared = _FunctionalSharedMLP(lambda x: x.view_as(x))
    else:
        shared = PreparedMLP.__new__(PreparedMLP)
        shared.output = None
        shared.down_projection = SimpleNamespace(output=None)
        shared._functional_layout = ()
        shared.up_projection = lambda x: x
        shared.fused_swiglu_down = lambda x, residual: x.clone()
    layer = _make_ffn_layer(shared, steering)
    routed = _special_bf16_rows(8, 64)
    original = routed.clone()
    meta = torch.zeros((8, 4), dtype=torch.int32)
    compiled = torch.compile(layer._run_ffn_gathered, backend="aot_eager", fullgraph=True)
    for run in (layer._run_ffn_gathered, compiled):
        for scales in (torch.ones(8, 1), torch.zeros(8, 1)):
            actual, _ = run(routed, meta, token_scale=scales)
            _assert_same_bits(routed, original)
            _assert_same_bits(actual, original + steer_shared_expert(original, steering, scales))


def test_run_ffn_gathered_unsteered_keeps_fused_residual_epilogue() -> None:
    rows, hidden = 16, 64
    routed = _special_bf16_rows(rows, hidden)
    shared_value = _special_bf16_rows(rows, hidden)
    seen_residuals = []

    def shared_fn(vals):
        return shared_value.clone()

    class _RecordingFunctionalSharedMLP(_FunctionalSharedMLP):
        def __call__(self, source, *, residual=None, **kwargs):
            seen_residuals.append(residual)
            return super().__call__(source, residual=residual, **kwargs)

    layer = _make_ffn_layer(_RecordingFunctionalSharedMLP(shared_fn, supports_residual=True), None)
    route_ids = torch.zeros((rows, 2), dtype=torch.int32)
    route_weights = torch.ones((rows, 2), dtype=torch.float32)
    meta = torch.cat((route_ids, route_weights.view(torch.int32)), dim=1)

    got, _ = layer._run_ffn_gathered(routed, meta)
    assert len(seen_residuals) == 1 and seen_residuals[0] is routed
    _assert_same_bits(got, routed + shared_value)


class _PassCollective:
    def __init__(self, fn) -> None:
        self.fn = fn

    def start(self, source, *, dependencies=(), anchors=()):
        return SimpleNamespace(source=source, output=self.fn(source), dependencies=dependencies)

    def finish(self, pending, dependency):
        return pending.output


def _make_roce_layer(shared_module, steering: LayerSteering | None, half: int, hidden: int):
    layer = decoder.PreparedLayer.__new__(decoder.PreparedLayer)
    layer.steering = steering
    layer.row_shard_attn = False
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.defer_mlp_b = False
    layer.post = None
    layer.half_tokens = half
    layer.shard_tokens = half
    layer.shard_rows = torch.arange(half, dtype=torch.int64)
    layer.shard_offset = torch.tensor([0], dtype=torch.int32)
    layer.has_valid_tokens = False
    layer.has_image_mask = False
    layer.hot_map = None
    layer.engram = None
    layer.concurrent_shared = None
    layer.split_mhc = False
    layer.tokens = 2 * half
    layer.full_pad_tokens = 2 * half
    layer.dynamic_live_rows = False
    layer.cute_megakernel = None
    layer.engram_low_prio_mode = None
    layer.ffn_quantizer_plan = None
    layer.ffn_packed_gather = False
    layer.attn_gather = lambda x: torch.cat((x, x), dim=0)
    layer.attention = lambda norm_full, metadata, selection, **kw: (norm_full, "rec", selection)
    layer.attention_hc = lambda inc, res, post, comb, *, pre_mix, pre_out: (res, post, comb, inc)
    layer.att_reduce_0 = _PassCollective(lambda x: x)
    layer.cr_att_1 = _PassCollective(lambda x: x)
    layer.cr_mlp_0 = _PassCollective(lambda x: x)
    layer.cr_mlp_1 = _PassCollective(lambda x: x)
    layer.attention_reduce = lambda x, **kw: x[:half]
    layer.ffn_vals_gather = lambda x: torch.cat((x, x), dim=0)
    layer.ffn_meta_gather = lambda x: torch.cat((x, x), dim=0)
    layer.mlp_reduce = lambda x, **kw: x[:half]
    layer.ffn_hc = lambda att, res, post, comb, *, pre_mix, pre_out: (res, post, comb, att)
    layer.router_projection = lambda norm: torch.zeros((norm.shape[0], 8), dtype=torch.float32)
    layer.router = lambda logits, **kw: SimpleNamespace(
        ids=torch.zeros((logits.shape[0], 2), dtype=torch.int32),
        weights=torch.ones((logits.shape[0], 2), dtype=torch.float32),
        selected_logits=None,
    )
    layer.experts = lambda norm, ids, weights, **kw: norm * 0.5
    layer.shared = shared_module
    return layer


@pytest.mark.parametrize("steered", [True, False])
def test_run_row_shard_roce_shared_steering_bit_exact(steered: bool) -> None:
    half, hidden = 16, 128
    steering = _make_steering(hidden) if steered else None
    scales = torch.linspace(0.0, 1.0, 2 * half, dtype=torch.float32).unsqueeze(1)
    scales[0] = -0.0
    scales[half] = 0.0

    shared_module = _FunctionalSharedMLP(lambda norm: norm * 0.25)
    layer = _make_roce_layer(shared_module, steering, half, hidden)
    metadata = SimpleNamespace(
        live_counts=torch.tensor([2 * half], dtype=torch.int32), steering_scale=scales
    )

    attended = _special_bf16_rows(2 * half, hidden)
    residual = _special_bf16_rows(2 * half, hidden)
    post = torch.zeros((2 * half, 4), dtype=torch.float32)
    comb = torch.zeros((2 * half, 4, 4), dtype=torch.float32)
    attn_mix = torch.zeros((2 * half, 4), dtype=torch.float32)

    incoming, _, _, _ = layer._run_row_shard_roce(
        (attended[:half], residual[:half], post[:half], comb[:half]),
        attn_mix[:half],
        metadata,
        "indices",
        ("records", "selection", {}),
    )

    norm_a = steer_attention(attended[:half], steering, scales[:half]) if steered else attended[:half]
    routed_a = norm_a * 0.5
    shared_a = norm_a * 0.25
    expected_a = routed_a + steer_shared_expert(shared_a, steering, scales[:half]) if steered else routed_a + shared_a
    _assert_same_bits(incoming[0], expected_a)


@pytest.mark.parametrize("split_mhc", [False, True])
@pytest.mark.parametrize("steered", [True, False])
def test_prepared_layer_call_shared_steering_bit_exact(split_mhc: bool, steered: bool) -> None:
    rows, hidden = 32, 128
    steering = _make_steering(hidden) if steered else None
    scales = torch.linspace(0.0, 1.0, rows, dtype=torch.float32).unsqueeze(1)
    scales[0] = -0.0

    shared_module = _FunctionalSharedMLP(lambda norm: norm * 0.25)
    layer = _make_roce_layer(shared_module, steering, rows // 2, hidden)
    layer.attention_reduce = lambda x, **kw: x
    layer.mlp_reduce = lambda x, **kw: x
    layer.split_mhc = split_mhc
    layer.defer_mlp_reduce = True
    if split_mhc:
        layer.ffn_hc = SimpleNamespace(
            post_y_norm=lambda att, res, post, comb, *, pre_mix: (res, att, None, None),
            start_sinkhorn=lambda res, norm, *a: SimpleNamespace(pre_out=norm),
            finish_sinkhorn=lambda pending, out: (
                torch.zeros((rows, 4), dtype=torch.float32),
                torch.zeros((rows, 4, 4), dtype=torch.float32),
                torch.zeros((rows, 4), dtype=torch.float32),
            ),
        )
        layer.attention_hc = SimpleNamespace(
            post_y_norm=lambda inc, res, post, comb, *, pre_mix: (res, inc, None, None),
            start_sinkhorn=lambda res, att, *a, **kw: SimpleNamespace(pre_out=att),
            finish_sinkhorn=lambda pending, att: (
                torch.zeros((rows, 4), dtype=torch.float32),
                torch.zeros((rows, 4, 4), dtype=torch.float32),
                torch.zeros((rows, 4), dtype=torch.float32),
            ),
        )

    metadata = SimpleNamespace(live_counts=torch.tensor([rows], dtype=torch.int32))
    attended = _special_bf16_rows(rows, hidden)
    residual = _special_bf16_rows(rows, hidden)
    post = torch.zeros((rows, 4), dtype=torch.float32)
    comb = torch.zeros((rows, 4, 4), dtype=torch.float32)
    attn_mix = torch.zeros((rows, 4), dtype=torch.float32)

    incoming, _, _, _ = layer(
        (attended, residual, post, comb),
        attn_mix,
        metadata,
        "indices",
        ("records", "selection", {}),
        token_scale=scales,
    )

    normalized = steer_attention(attended, steering, scales) if steered else attended
    routed = normalized * 0.5
    shared = normalized * 0.25
    if steered:
        expected = routed + steer_shared_expert(shared, steering, scales)
    else:
        expected = routed + shared
    _assert_same_bits(incoming[0], expected)


@pytest.mark.parametrize("eligible", [True, False])
def test_defer_ffn_sinkhorn_uses_shared_ownership_helper(monkeypatch, eligible: bool) -> None:
    rows, hidden = 16, 64
    steering = _make_steering(hidden)
    scales = torch.linspace(0.0, 1.0, rows, dtype=torch.float32).unsqueeze(1)
    scales[0] = -0.0

    persistent_buf = _special_bf16_rows(rows, hidden)
    persistent_before = persistent_buf.clone()
    if eligible:
        shared_module = _make_concrete_functional_mlp(lambda norm: norm * 0.25)
    else:
        shared_module = _PersistentSharedMLP(persistent_buf)

    in_place_calls, out_of_place_calls = [], []
    monkeypatch.setattr(decoder, "steer_shared_expert_", lambda *a, **kw: in_place_calls.append(a) or steer_shared_expert_(*a, **kw))
    monkeypatch.setattr(decoder, "steer_shared_expert", lambda *a, **kw: out_of_place_calls.append(a) or steer_shared_expert(*a, **kw))

    layer = _make_roce_layer(shared_module, steering, rows // 2, hidden)
    layer.attention_reduce = lambda x, **kw: x
    layer.mlp_reduce = lambda x, **kw: x
    layer.defer_ffn_sinkhorn = True
    metadata = SimpleNamespace(live_counts=torch.tensor([rows], dtype=torch.int32))
    attended = _special_bf16_rows(rows, hidden)
    residual = _special_bf16_rows(rows, hidden)
    post = torch.zeros((rows, 4), dtype=torch.float32)
    comb = torch.zeros((rows, 4, 4), dtype=torch.float32)
    attn_mix = torch.zeros((rows, 4), dtype=torch.float32)

    incoming, _, _, _ = layer(
        (attended, residual, post, comb),
        attn_mix,
        metadata,
        "indices",
        ("records", "selection", {}),
        token_scale=scales,
    )
    routed_out, shared_out, _ = incoming
    normalized = steer_attention(attended, steering, scales)
    expected_routed = normalized * 0.5
    expected_shared_raw = normalized * 0.25 if eligible else normalized
    expected_shared = steer_shared_expert(expected_shared_raw, steering, scales)
    assert len(in_place_calls) == (1 if eligible else 0)
    assert len(out_of_place_calls) == (0 if eligible else 1)
    _assert_same_bits(routed_out, expected_routed)
    _assert_same_bits(shared_out, expected_shared)
    if not eligible:
        _assert_same_bits(persistent_buf, normalized)


@pytest.mark.parametrize("eligible", [True, False])
def test_pipelined_ffn_unpadded_halves_use_shared_ownership_helper(monkeypatch, eligible: bool) -> None:
    half, hidden = 8, 64
    rows = 2 * half
    steering = _make_steering(hidden)
    scales = torch.linspace(0.0, 1.0, rows, dtype=torch.float32).unsqueeze(1)
    scales[0] = -0.0

    routed_a = _special_bf16_rows(half, hidden)
    routed_b = _special_bf16_rows(half, hidden)
    shared_a_src = _special_bf16_rows(half, hidden)
    shared_b_src = _special_bf16_rows(half, hidden)
    routed_a_before, routed_b_before = routed_a.clone(), routed_b.clone()
    shared_a_before, shared_b_before = shared_a_src.clone(), shared_b_src.clone()

    call_idx = {"exp": 0, "sh": 0}

    def _pipe_experts(*_a, **_kw):
        out = routed_a if call_idx["exp"] == 0 else routed_b
        call_idx["exp"] += 1
        return out

    def _pipe_shared_fresh(_norm):
        out = (shared_a_src if call_idx["sh"] == 0 else shared_b_src).clone()
        call_idx["sh"] += 1
        return out

    def _pipe_shared_persistent(_norm):
        out = shared_a_src if call_idx["sh"] == 0 else shared_b_src
        call_idx["sh"] += 1
        return out

    shared_module = (
        _make_concrete_functional_mlp(_pipe_shared_fresh)
        if eligible
        else _FunctionalSharedMLP(_pipe_shared_persistent, supports_residual=False)
    )

    in_place_calls, out_of_place_calls = [], []
    monkeypatch.setattr(decoder, "steer_shared_expert_", lambda *a, **kw: in_place_calls.append(kw) or steer_shared_expert_(*a, **kw))
    monkeypatch.setattr(decoder, "steer_shared_expert", lambda *a, **kw: out_of_place_calls.append(kw) or steer_shared_expert(*a, **kw))

    seen_partials: list[torch.Tensor] = []

    class _PipeCR:
        def start(self, x, *, dependencies=(), copy_input=False, anchors=()):
            seen_partials.append(x)
            return SimpleNamespace(output=x)

        def finish(self, pending, dep):
            return pending.output

    res_in = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16)
    post_t = torch.zeros((rows, 4), dtype=torch.float32)
    comb_t = torch.zeros((rows, 4, 4), dtype=torch.float32)
    norm_in = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    mix_t = torch.zeros((rows, 4), dtype=torch.float32)
    raw_att = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    pipe_layer = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        carry=False,
        pipelined_ffn=True,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        defer_mlp_b=True,
        half_tokens=half,
        half_pad_tokens=half,
        has_image_mask=False,
        has_valid_tokens=False,
        steering=steering,
        post=None,
        attention_hc=lambda x, pre_mix=None, pre_out=None: (res_in, post_t, comb_t, norm_in),
        attention=lambda norm, meta, sel, **kw: (raw_att, (), sel),
        cr_att_0=None,
        att_reduce_0=lambda x, **kw: x,
        cr_att_1=_PipeCR(),
        cr_mlp_0=_PipeCR(),
        cr_mlp_1=_PipeCR(),
        ffn_hc=lambda att, r, p, c, *, pre_mix=None, pre_out=None: (r, p, c, norm_in[:half]),
        router_projection=lambda x: x,
        router=lambda logits, **kw: SimpleNamespace(
            ids=torch.zeros((half, 1), dtype=torch.int32),
            weights=torch.ones((half, 1)),
            selected_logits=None,
        ),
        experts=_pipe_experts,
        shared=shared_module,
    )
    metadata = SimpleNamespace(live_counts=torch.tensor([rows], dtype=torch.int32), steering_scale=scales)
    decoder.PreparedLayer._run(pipe_layer, (res_in,), mix_t, metadata, None, None, token_scale=scales)

    assert len(in_place_calls) == (2 if eligible else 0)
    assert len(out_of_place_calls) == (0 if eligible else 2)
    calls = in_place_calls if eligible else out_of_place_calls
    assert calls[0]["addend"] is routed_a and calls[1]["addend"] is routed_b
    _assert_same_bits(routed_a, routed_a_before)
    _assert_same_bits(routed_b, routed_b_before)
    if not eligible:
        _assert_same_bits(shared_a_src, shared_a_before)
        _assert_same_bits(shared_b_src, shared_b_before)
    expected_a = routed_a_before + steer_shared_expert(shared_a_before, steering, scales[:half])
    expected_b = routed_b_before + steer_shared_expert(shared_b_before, steering, scales[half:])
    _assert_same_bits(seen_partials[1], expected_a)
    _assert_same_bits(seen_partials[2], expected_b)


@pytest.mark.parametrize("active", [0, 255])
def test_measured_shared_combine_cost(active: int) -> None:
    rows, hidden = 256, 4096
    steering = _make_steering(hidden)
    routed = _special_bf16_rows(rows, hidden)
    shared = routed.roll(1, dims=0)
    scales = torch.zeros(rows, 1)
    scales[:active] = 0.75

    def measure(steer):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
            result = routed + steer(shared, steering, scales)
        ops = [event for event in profile.events() if event.name.startswith("aten::")]
        return result, len(ops), sum(max(event.self_cpu_memory_usage, 0) for event in ops)

    expected, before, bytes_before = measure(steer_shared_expert)
    actual, after, bytes_after = measure(steer_shared_expert_)
    _assert_same_bits(actual, expected)
    print(f"shared combine active={active}: aten={before}->{after}, bytes={bytes_before}->{bytes_after}")
    assert bytes_after < bytes_before
    if not active:
        assert after < before
        assert bytes_before - bytes_after == shared.nbytes
