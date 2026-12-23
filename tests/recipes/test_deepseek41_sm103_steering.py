# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral CPU unit tests for DeepSeek V4.1 single-GPU SM103 steering sidecars."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, ModuleType, SimpleNamespace

import pytest
import torch
from hyperflare_recipes.components.expert_placement import ExpertPlacement, PrefillExpertStaging
from hyperflare_recipes.components.megamoe import MegaMoeGeometry
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
)
from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
from hyperflare_recipes.recipes.deepseek41 import contract as ds_contract
from hyperflare_recipes.recipes.deepseek41 import reference_experts as ref_experts_mod
from hyperflare_recipes.recipes.deepseek41.recipe import (
    RECIPE,
    DeepSeek41Checkpoint,
    DeepSeek41Parameters,
    _SM103_PLANNING_MODEL,
)
from hyperflare_recipes.recipes.deepseek41.reference_experts import ReferenceExperts
from hyperflare_recipes.recipes.deepseek41.reference_metadata import (
    ReferenceDecodeMetadata,
    ReferencePrefillMetadata,
    resolve_token_steering_scale,
)
from hyperflare_recipes.recipes.deepseek41.reference_model import (
    ReferenceModel,
    _SteeredAttentionForward,
    declare_reference_weights,
    extract_steered_shared_experts,
)
from hyperflare_recipes.recipes.deepseek41.reference_speculation import (
    ReferenceSpeculation,
)
from hyperflare_recipes.recipes.deepseek41.sm103 import (
    DynamicExpertMoverConfig,
    SM103Config,
    _reference_cache_costs,
)
from hyperflare_recipes.recipes.deepseek41.steering import (
    SteeringSidecar,
    steer_attention,
    steer_shared_expert,
)
from hyperflare_recipes.recipes.deepseek41.tp3_policy import EMBED_TOKENS_BYTES
from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
)
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declared_views
from safetensors.torch import save_file
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode


def _write_sidecar(path: Path, *, hidden_size: int = 128, layers: tuple[int, ...] = (1, 2)) -> Path:
    gen = torch.Generator().manual_seed(2026)
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        direction = torch.randn((hidden_size,), generator=gen, dtype=torch.float32)
        direction = (direction / direction.norm()).to(torch.bfloat16)
        gain = (1.0 + 0.1 * torch.randn((hidden_size,), generator=gen, dtype=torch.float32)).to(torch.bfloat16)
        tensors[f"layers.{layer}.alpha"] = torch.tensor(0.35 + 0.1 * layer, dtype=torch.float32)
        tensors[f"layers.{layer}.direction"] = direction
        tensors[f"layers.{layer}.attn_row_gain"] = gain
    save_file(tensors, str(path))
    return path


def _install_fake_deepinfer_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeInputMetadataV4VL:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    meta_utils = ModuleType("deepinfer.model_executor.model_metadata_utils")
    meta_utils.derive_compress_ratios = lambda cfg: (cfg.dense_ratios, cfg.sparse_ratios)
    input_meta = ModuleType("deepinfer.model_executor.input_metadata")
    input_meta.InputMetadataV4VL = _FakeInputMetadataV4VL
    model_exec = ModuleType("deepinfer.model_executor")
    deepinfer_pkg = ModuleType("deepinfer")

    for name, mod in (
        ("deepinfer", deepinfer_pkg),
        ("deepinfer.model_executor", model_exec),
        ("deepinfer.model_executor.model_metadata_utils", meta_utils),
        ("deepinfer.model_executor.input_metadata", input_meta),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


class _PicklableAttn(nn.Module):
    def __init__(self, hidden_size: int, bias: float):
        super().__init__()
        self.register_buffer("offset", torch.full((hidden_size,), bias, dtype=torch.bfloat16))

    def forward(self, hidden_states, kv_cache, input_metadata, hidden_states_bf16=None, runtime=None):
        del kv_cache, input_metadata, hidden_states_bf16, runtime
        return (hidden_states.float() + self.offset.float()).to(torch.bfloat16)


class _PicklablePreWrappedForward:
    def __init__(self, attn: _PicklableAttn, multiplier: float):
        self.attn = attn
        self.multiplier = multiplier

    def __call__(self, hidden_states, kv_cache, input_metadata, hidden_states_bf16=None, runtime=None):
        del kv_cache, input_metadata, hidden_states_bf16, runtime
        return (hidden_states.float() * self.multiplier + self.attn.offset.float()).to(torch.bfloat16)


class _PicklableLayer(nn.Module):
    def __init__(self, hidden_size: int, bias: float):
        super().__init__()
        self.self_attn = _PicklableAttn(hidden_size, bias)


class _PicklableRefModel(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_PicklableLayer(hidden_size, 0.1 * (i + 1)) for i in range(num_layers)])
        self.draft = None
        self.lm_head = nn.Linear(hidden_size, 16, bias=False)
        self.experts = SimpleNamespace(weights={f"layers.{i}.ffn": () for i in range(num_layers)})
        self.steering = None


class _FakeMegaMoeOp:
    def __init__(self, geometry: MegaMoeGeometry, rows: int, routed_out: torch.Tensor, *, host_tier=None, indirection=False):
        self.workspace = SimpleNamespace(geometry=geometry, buffer=torch.empty(0, dtype=torch.int8))
        self.plan = SimpleNamespace(
            query=SimpleNamespace(rows=rows, host_shared_first=True, indirection=indirection),
            handle=7,
        )
        self.matrices = [torch.empty(0)]
        self.host_tier = host_tier
        self.control = torch.zeros(1, dtype=torch.int32)
        self.live_slot_map = torch.zeros(1, dtype=torch.int32)
        self.layer_epoch = torch.zeros(1, dtype=torch.int32)
        self._routed_out = routed_out
        self._x = torch.empty((rows, geometry.hidden), dtype=torch.float8_e4m3fn)
        self._sf = torch.empty((rows, geometry.hidden // 128), dtype=torch.int32)
        self._ids = torch.zeros((rows, geometry.top_k), dtype=torch.int32)
        self._probs = torch.zeros((rows, geometry.top_k), dtype=torch.float32)
        self._shared_sf = (
            torch.empty((rows, geometry.hidden // 128), dtype=torch.int32) if geometry.shared_experts else None
        )
        self.encoded_calls: list[dict] = []

    def encoded_inputs(self):
        return self._x, self._sf, self._ids, self._probs, self._shared_sf, (64 if self._shared_sf is not None else 1)

    def encoded(self, source, inputs=None, *, staged=None, layer_entered=False):
        self.encoded_calls.append({"shape": tuple(source.shape), "staged": staged, "layer_entered": layer_entered})
        return self._routed_out.clone()


def _make_reference_experts(
    *,
    rows: int = 4,
    hidden: int = 128,
    intermediate: int = 128,
    shared_experts: int = 0,
    routed_out: torch.Tensor | None = None,
    clamp: float | None = 7.0,
    shared_gate_up_proj=None,
    shared_down_proj=None,
    steering=None,
    host_tier=None,
    indirection: bool = False,
) -> tuple[ReferenceExperts, _FakeMegaMoeOp]:
    geom = MegaMoeGeometry(4, max(rows, 16), 2, hidden, intermediate, shared_experts)
    if routed_out is None:
        routed_out = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    op = _FakeMegaMoeOp(geom, rows, routed_out, host_tier=host_tier, indirection=indirection)
    experts = ReferenceExperts(
        {rows: op},
        weight=torch.zeros((4, hidden), dtype=torch.bfloat16),
        bias=torch.zeros((4,), dtype=torch.float32),
        image_bias=None,
        placement=torch.arange(4, dtype=torch.int32).reshape(4, 1),
        scaling=1.0,
        scoring_func="sqrtsoftplus",
        clamp=clamp,
        shared_gate_up_proj=shared_gate_up_proj,
        shared_down_proj=shared_down_proj,
        steering=steering,
    )
    return experts, op


def test_sm103_parameters_and_preparation_config_admit_steering_sidecar(tmp_path: Path) -> None:
    sidecar = _write_sidecar(tmp_path / "sm103.safetensors")
    sm103_gpu = SimpleNamespace(capability=(10, 3), total_bytes=256 << 30, free_bytes=250 << 30, index=0)
    ctx = ParameterContext(gpus=(sm103_gpu,), world_size=1, checkpoint=None, root=None)

    params = DeepSeek41Parameters(steering_sidecar=str(sidecar))
    params.validate(ctx)

    manifest_entries = {
        key: (scope, value) for key, scope, value in params.manifest_parameters(ctx)
    }
    expected_sha = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert manifest_entries["deepseek41.steering_sidecar_sha256"] == (
        ParameterScope.TARGET_WEIGHT,
        expected_sha,
    )

    with pytest.raises(UsageError, match="does not exist"):
        DeepSeek41Parameters(steering_sidecar=str(tmp_path / "missing.safetensors")).validate(ctx)

    target = ExpertPlacement(384, tuple(range(160, 384)), tuple(range(256)))
    draft = ExpertPlacement(128, (), tuple(range(128)))
    placements = tuple((f"layers.{i}.ffn", target) for i in range(40)) + tuple(
        (f"mtp.{i}.ffn", draft) for i in range(3)
    )
    sm103_cfg = SM103Config(placements)
    cfg = ds_bootstrap.PreparationConfig(
        devices=(0,),
        kernel_cache=tmp_path,
        sm103=sm103_cfg,
        parameters=replace(
            DeepSeek41Parameters(),
            row_shard_prefill=False,
            expert_scale_compression=replace(DeepSeek41Parameters().expert_scale_compression, encoding=None),
            steering_sidecar=str(sidecar),
        ),
    )
    assert cfg.steering_sidecar == str(sidecar)


def test_resolve_token_steering_scale_and_reference_metadata_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_deepinfer_metadata(monkeypatch)

    cfg = SimpleNamespace(window_size=(8,), dense_ratios=(1,), sparse_ratios=(2,))
    geometry = SimpleNamespace(window_tokens=11, verification_width=4, page_tokens=16)

    # 1. Decode metadata propagates source.steering_scale verbatim (and None when unsteered).
    decode_builder = ReferenceDecodeMetadata(cfg, geometry)
    decode_meta = Metadata.allocate(4, 2, 4, torch.device("cpu"), max_query_tokens=2, steering=True)
    decode_meta.set(
        torch.tensor([3, 7], dtype=torch.int64),
        torch.tensor([2, 1], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int64),
        torch.zeros((2, 4), dtype=torch.int32),
        torch.tensor([[10, 11], [20, 0]], dtype=torch.int64),
        torch.tensor([2], dtype=torch.int32),
        steering_scales=torch.tensor([0.25, 0.75], dtype=torch.float32),
    )
    dec_out = decode_builder(decode_meta)
    assert dec_out.steering_scale is decode_meta.steering_scale
    assert torch.equal(
        resolve_token_steering_scale(dec_out),
        torch.tensor([[0.25], [0.25], [0.75], [0.0]], dtype=torch.float32),
    )

    unsteered_decode = Metadata.allocate(4, 2, 4, torch.device("cpu"), max_query_tokens=2, steering=False)
    assert decode_builder(unsteered_decode).steering_scale is None
    assert resolve_token_steering_scale(decode_builder(unsteered_decode)) is None

    # 2. Prefill metadata propagates steering_scale and builds compacted YOCO consumer suffix scale.
    prefill_builder = ReferencePrefillMetadata(cfg, geometry, yoco_keep_tokens=16)
    tokens = 32
    per_token_scales = torch.linspace(0.05, 1.0, tokens, dtype=torch.float32).unsqueeze(1)

    for length in (28, 10, 0):
        prefill_source = Metadata.allocate(tokens, 1, 4, torch.device("cpu"), steering=True)
        prefill_source.starts.fill_(0)
        prefill_source.lengths.fill_(length)
        prefill_source.state_rows.fill_(1)
        prefill_source.page_table.fill_(0)
        positions = torch.arange(tokens, dtype=torch.int64)
        prefill_source.positions.copy_(torch.where(positions < length, positions, -1))
        prefill_source.token_ids.copy_(torch.where(positions < length, positions + 1, 0))
        prefill_source.steering_scale.copy_(torch.where((positions < length)[:, None], per_token_scales, 0.0))

        prefill_out = prefill_builder(prefill_source)
        assert prefill_out.steering_scale is prefill_source.steering_scale
        # Encoder layers see total_q == 32 -> resolve selects full steering_scale.
        assert resolve_token_steering_scale(prefill_out) is prefill_source.steering_scale

        # YOCO consumer layers receive shallow copy with total_q == keep (16).
        consumer_meta = copy.copy(prefill_out)
        consumer_meta.total_q = 16
        consumer_scale = resolve_token_steering_scale(consumer_meta)
        assert consumer_scale is not None
        assert consumer_scale.shape == (16, 1)
        assert consumer_scale.dtype == torch.float32
        kept = min(length, 16)
        clip_prefix = max(0, length - kept)
        expected = torch.zeros((16, 1), dtype=torch.float32)
        if kept > 0:
            expected[:kept] = prefill_source.steering_scale[clip_prefix : clip_prefix + kept]
        assert torch.equal(consumer_scale, expected)

    # Unsteered prefill omits consumer steering scale.
    unsteered_prefill = Metadata.allocate(tokens, 1, 4, torch.device("cpu"), steering=False)
    unsteered_prefill.lengths.fill_(20)
    unsteered_prefill.page_table.fill_(0)
    unsteered_out = prefill_builder(unsteered_prefill)
    assert unsteered_out.steering_scale is None
    assert not hasattr(unsteered_out, "_yoco_consumer_steering_scale")


def test_steered_attention_forward_bind_steering_pickle_and_weight_declaration(tmp_path: Path) -> None:
    hidden = 128
    sidecar_path = _write_sidecar(tmp_path / "attn_steer.safetensors", hidden_size=hidden, layers=(1, 2))
    steering = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=hidden, layer_count=3)

    model = _PicklableRefModel(hidden, num_layers=3)
    # Simulate bind_sm103_decode_optimizations wrapping layer 2's attn.forward before bind_steering.
    layer2_attn = model.model.layers[2].self_attn
    layer2_attn.forward = _PicklablePreWrappedForward(layer2_attn, multiplier=1.5)

    # Unsteered weight declaration omits the steering component.
    unsteered_decl = declare_reference_weights(model)
    assert not any("steering" in path for path, *_ in declared_views(unsteered_decl))

    ReferenceModel.bind_steering(model, steering)
    assert model.steering is steering
    assert not isinstance(model.model.layers[0].self_attn.__dict__.get("forward"), _SteeredAttentionForward)
    assert isinstance(model.model.layers[1].self_attn.forward, _SteeredAttentionForward)
    assert isinstance(model.model.layers[2].self_attn.forward, _SteeredAttentionForward)

    # Double-binding and out-of-range layer indices fail closed.
    with pytest.raises(ValueError, match="already bound"):
        ReferenceModel.bind_steering(model, steering)
    bad_steering = SteeringSidecar(layers={5: steering.layers[1]}, sha256=steering.sha256)
    with pytest.raises(ValueError, match="out of range"):
        ReferenceModel.bind_steering(_PicklableRefModel(hidden, num_layers=3), bad_steering)

    # Verify numerical steering, bit-exact scale==0 preservation (including -0.0), and fail-closed scale==None.
    gen = torch.Generator().manual_seed(99)
    x = torch.randn((4, hidden), generator=gen, dtype=torch.bfloat16)
    x[0, 0] = torch.tensor(-0.0, dtype=torch.bfloat16)
    scales = torch.tensor([[0.0], [0.5], [1.0], [0.0]], dtype=torch.float32)
    meta = SimpleNamespace(is_prompt=False, total_q=4, steering_scale=scales)
    zero_meta = SimpleNamespace(is_prompt=False, total_q=4, steering_scale=torch.zeros((4, 1), dtype=torch.float32))
    none_meta = SimpleNamespace(is_prompt=False, total_q=4, steering_scale=None)

    raw_l0 = _PicklableAttn.forward(model.model.layers[0].self_attn, x, None, meta)
    raw_l1 = _PicklableAttn.forward(model.model.layers[1].self_attn, x, None, meta)
    raw_l2 = _PicklablePreWrappedForward(layer2_attn, multiplier=1.5)(x, None, meta)

    assert torch.equal(model.model.layers[0].self_attn(x, None, meta).view(torch.uint16), raw_l0.view(torch.uint16))

    out_l1 = model.model.layers[1].self_attn(x, None, meta)
    exp_l1 = steer_attention(raw_l1, steering.layers[1], scales)
    assert torch.equal(out_l1.view(torch.uint16), exp_l1.view(torch.uint16))
    assert torch.equal(
        model.model.layers[1].self_attn(x, None, zero_meta).view(torch.uint16),
        raw_l1.view(torch.uint16),
    )

    out_l2 = model.model.layers[2].self_attn(x, None, input_metadata=meta)
    exp_l2 = steer_attention(raw_l2, steering.layers[2], scales)
    assert torch.equal(out_l2.view(torch.uint16), exp_l2.view(torch.uint16))
    assert not torch.equal(out_l2[2].view(torch.uint16), raw_l2[2].view(torch.uint16))

    with pytest.raises(ValueError, match="requires per-token scale"):
        model.model.layers[1].self_attn(x, None, none_meta)

    # Pickle round-trip must succeed without recursion for both plain and pre-wrapped layers,
    # and SteeringSidecar must remain immutable (MappingProxyType) after unpickling.
    unpickled = pickle.loads(pickle.dumps(model))
    assert isinstance(unpickled.steering.layers, MappingProxyType)
    assert unpickled.steering.sha256 == steering.sha256
    assert torch.equal(unpickled.model.layers[1].self_attn(x, None, meta).view(torch.uint16), exp_l1.view(torch.uint16))
    assert torch.equal(unpickled.model.layers[2].self_attn(x, None, meta).view(torch.uint16), exp_l2.view(torch.uint16))

    # Declared weights include all steering tensors (alpha_tensor, direction, attention_gain_delta).
    steered_decl = declare_reference_weights(model)
    steering_views = {
        path: tensor for path, _, tensor, _, _ in declared_views(steered_decl) if path.startswith("weights.steering.")
    }
    assert len(steering_views) == 6
    for layer_idx in (1, 2):
        for field in ("alpha_tensor", "direction", "attention_gain_delta"):
            key = f"weights.steering.layers[{layer_idx}].{field}"
            assert steering_views[key] is getattr(steering.layers[layer_idx], field)


def test_reference_experts_unfused_shared_steering_and_mhc_seam_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden = 128
    rows = 4
    sidecar_path = _write_sidecar(tmp_path / "mlp_steer.safetensors", hidden_size=hidden, layers=(1,))
    steering = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=hidden, layer_count=4)
    layer_steering = steering.layers[1]

    gen = torch.Generator().manual_seed(123)
    routed_fixed = torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16)
    x_bf16 = torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16)
    shared_gate_up = nn.Linear(hidden, 2 * hidden, bias=False, dtype=torch.bfloat16)
    shared_down = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        shared_gate_up.weight.normal_(std=0.05, generator=gen)
        shared_down.weight.normal_(std=0.05, generator=gen)

    def fake_shared_swiglu(x: torch.Tensor, clamp: float):
        gate, up = x.float().chunk(2, dim=-1)
        act = (torch.nn.functional.silu(gate.clamp(-clamp, clamp)) * up.clamp(-clamp, clamp)).to(torch.bfloat16)
        return act, torch.ones((x.shape[0], 1), dtype=torch.int32)

    class _TupleInputLinear(nn.Module):
        def __init__(self, inner: nn.Linear):
            super().__init__()
            self.inner = inner

        def forward(self, inp):
            x_in = inp[0] if isinstance(inp, tuple) else inp
            return self.inner(x_in)

    monkeypatch.setattr(ref_experts_mod, "_gate", lambda *args, **kwargs: None)
    monkeypatch.setattr(ref_experts_mod, "_shared_swiglu_cast_fp8", fake_shared_swiglu)

    # Constructor fail-closed invariants.
    with pytest.raises(ValueError, match="both gate_up and down"):
        _make_reference_experts(shared_gate_up_proj=shared_gate_up, shared_down_proj=None)
    with pytest.raises(ValueError, match="finite positive swiglu clamp"):
        _make_reference_experts(
            shared_gate_up_proj=shared_gate_up, shared_down_proj=_TupleInputLinear(shared_down), clamp=0.0
        )
    with pytest.raises(ValueError, match="requires unfused shared-expert projections"):
        _make_reference_experts(steering=layer_steering)
    with pytest.raises(ValueError, match="shared_experts=0"):
        _make_reference_experts(
            shared_experts=1,
            shared_gate_up_proj=shared_gate_up,
            shared_down_proj=_TupleInputLinear(shared_down),
            steering=layer_steering,
        )

    experts, _ = _make_reference_experts(
        rows=rows,
        hidden=hidden,
        shared_experts=0,
        routed_out=routed_fixed,
        clamp=7.0,
        shared_gate_up_proj=shared_gate_up,
        shared_down_proj=_TupleInputLinear(shared_down),
        steering=layer_steering,
    )

    scales = torch.tensor([[0.0], [0.4], [1.0], [0.0]], dtype=torch.float32)
    meta = SimpleNamespace(
        is_prompt=False,
        total_q=rows,
        valid_token_mask=torch.ones((rows,), dtype=torch.bool),
        images_seq_mask=None,
        steering_scale=scales,
    )
    zero_meta = SimpleNamespace(
        is_prompt=False,
        total_q=rows,
        valid_token_mask=torch.ones((rows,), dtype=torch.bool),
        images_seq_mask=None,
        steering_scale=torch.zeros((rows, 1), dtype=torch.float32),
    )

    raw_shared = shared_down(fake_shared_swiglu(shared_gate_up(x_bf16), 7.0)[0])
    expected_steered = routed_fixed + steer_shared_expert(raw_shared, layer_steering, scales)
    expected_zero = routed_fixed + raw_shared

    actual_steered = experts(None, x_bf16, meta)
    assert torch.equal(actual_steered.view(torch.uint16), expected_steered.view(torch.uint16))
    # Verify routed_out itself was never steered (diff vs unsteered equals shared_out delta only).
    actual_zero = experts(None, x_bf16, zero_meta)
    assert torch.equal(actual_zero.view(torch.uint16), expected_zero.view(torch.uint16))
    assert torch.equal(actual_steered[0].view(torch.uint16), expected_zero[0].view(torch.uint16))
    assert not torch.equal(actual_steered[2].view(torch.uint16), expected_zero[2].view(torch.uint16))

    # Missing steering_scale fails closed.
    none_meta = SimpleNamespace(
        is_prompt=False,
        total_q=rows,
        valid_token_mask=torch.ones((rows,), dtype=torch.bool),
        images_seq_mask=None,
        steering_scale=None,
    )
    with pytest.raises(ValueError, match="requires per-token scale"):
        experts(None, x_bf16, none_meta)

    # Verify decouple=True path (SM103 dynamic mover + aux stream + SM103 router) ALSO runs shared expert + steering.
    decoupled_experts, decoupled_op = _make_reference_experts(
        rows=rows,
        hidden=hidden,
        shared_experts=0,
        routed_out=routed_fixed,
        clamp=7.0,
        shared_gate_up_proj=shared_gate_up,
        shared_down_proj=_TupleInputLinear(shared_down),
        steering=layer_steering,
        host_tier=SimpleNamespace(predictor_binding=SimpleNamespace(queue_header=torch.zeros(1, dtype=torch.int32))),
        indirection=True,
    )
    decoupled_experts.bind_sm103_aux_stream(42)
    decoupled_experts._sm103_router_handles = {rows: 1}
    decoupled_experts._sm103_router_part_buf = torch.zeros(1)

    events: list[str] = []
    import hyperflare_recipes.components.megamoe as megamoe_mod

    monkeypatch.setattr(megamoe_mod, "_layer_enter_snapshot_op", lambda *a, **kw: events.append("snapshot"))
    monkeypatch.setattr(megamoe_mod, "_predict_only_op", lambda *a, **kw: events.append("predict"))
    monkeypatch.setattr(decoupled_experts, "_run_gate", lambda *a, **kw: events.append("gate"))

    decoupled_out = decoupled_experts(None, x_bf16, meta)
    assert events == ["snapshot", "gate", "predict"]
    assert decoupled_op.encoded_calls[-1]["layer_entered"] is True
    assert torch.equal(decoupled_out.view(torch.uint16), expected_steered.view(torch.uint16))

    # Verify fused_norm_cast_kwargs dummy_shared_sf behavior with and without mHC seam overlap.
    kw_no_overlap = experts.fused_norm_cast_kwargs(rows)
    assert "extra_sf_out" in kw_no_overlap
    assert kw_no_overlap["extra_sf_out"].shape == (rows, hidden // 128)
    assert kw_no_overlap["extra_sf_out"].dtype == torch.int32
    assert kw_no_overlap["extra_sf_block_m"] == 128

    experts._mhc_seam_overlap_rows = frozenset({rows})
    kw_with_overlap = experts.fused_norm_cast_kwargs(rows)
    assert "extra_sf_out" not in kw_with_overlap
    assert "extra_sf_block_m" not in kw_with_overlap


def test_shared_swiglu_cast_fp8_fake_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    # Provide exact-contract fakes when deepinfer / tile_kernels are absent on CPU test hosts.
    if "tile_kernels.quant.common" not in sys.modules:
        linear_mod = ModuleType("deepinfer.model_executor.layers.linear")
        linear_mod.get_fp8_casting_granularity = lambda: 32
        common_mod = ModuleType("tile_kernels.quant.common")

        def _get_cast_output_config(fmt, group, **kwargs):
            return SimpleNamespace(fmt=fmt, group=group, **kwargs)

        def _alloc_scaling_factors(out_shape, cfg, device):
            rows, cols = out_shape
            aligned_m = ((rows * 4 + 15) // 16) * 16 // 4
            return torch.empty_strided((rows, cols // 128), (1, aligned_m), dtype=torch.int32, device=device)

        common_mod.get_cast_output_config = _get_cast_output_config
        common_mod.alloc_scaling_factors = _alloc_scaling_factors
        common_mod.cast_epilogue = lambda sf, cfg: sf

        for name, mod in (
            ("deepinfer", ModuleType("deepinfer")),
            ("deepinfer.model_executor", ModuleType("deepinfer.model_executor")),
            ("deepinfer.model_executor.layers", ModuleType("deepinfer.model_executor.layers")),
            ("deepinfer.model_executor.layers.linear", linear_mod),
            ("tile_kernels", ModuleType("tile_kernels")),
            ("tile_kernels.quant", ModuleType("tile_kernels.quant")),
            ("tile_kernels.quant.common", common_mod),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

    with FakeTensorMode():
        for rows in (1, 16, 144, 256):
            fake_in = torch.empty((rows, 4608), dtype=torch.bfloat16)
            out_fp8, out_sf = torch.ops.flare.shared_swiglu_cast_fp8(fake_in, 7.0)
            assert out_fp8.shape == (rows, 2304)
            assert out_fp8.dtype == torch.float8_e4m3fn
            assert out_sf.shape == (rows, 2304 // 128)
            assert out_sf.dtype == torch.int32
            assert out_sf.stride(0) == 1


def test_reference_speculation_passes_steering_scales_to_metadata_pack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hyperflare_recipes.recipes.deepseek41.reference_speculation as ref_spec_mod

    sampler_mod = ModuleType("deepinfer.model_executor.layers.sampler_utils")
    sampler_mod.get_logits = lambda hidden, weight, vocab: torch.zeros((hidden.shape[0], vocab), dtype=torch.float32)
    for name, mod in (
        ("deepinfer", ModuleType("deepinfer")),
        ("deepinfer.model_executor", ModuleType("deepinfer.model_executor")),
        ("deepinfer.model_executor.layers", ModuleType("deepinfer.model_executor.layers")),
        ("deepinfer.model_executor.layers.sampler_utils", sampler_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    rows, vocab, hidden = 2, 16, 8
    captured_pack_calls: list[torch.Tensor | None] = []
    orig_pack = Metadata.pack

    def _spy_pack(*args, **kwargs):
        captured_pack_calls.append(kwargs.get("steering_scales"))
        return orig_pack(*args, **kwargs)

    monkeypatch.setattr(ref_spec_mod.Metadata, "pack", classmethod(lambda cls, *a, **kw: _spy_pack(*a, **kw)))
    monkeypatch.setattr(ref_spec_mod, "save_hidden", lambda *a, **kw: None)

    class _FakeHistory:
        def __call__(self, packed):
            return SimpleNamespace(ngrams=None)

        def commit(self, *args, **kwargs):
            return None

    class _FakeTargetModel:
        def __init__(self, observed: list[torch.Tensor | None], target_tokens: int):
            self.cfg = SimpleNamespace(vocab_size=vocab)
            self.lm_head = SimpleNamespace(weight=None)
            self.draft = SimpleNamespace(
                window_size=4,
                forward_drafts=lambda tokens, md, caches, block_size: torch.zeros(
                    (rows * block_size, hidden), dtype=torch.bfloat16
                ),
                post_norm=lambda h: h,
            )
            self._observed = observed
            self._target_tokens = target_tokens

        def __call__(self, caches, md):
            self._observed.append(md.steering_scale)
            return SimpleNamespace(hidden_states=torch.zeros((self._target_tokens, hidden), dtype=torch.bfloat16))

    for width in (1, 2):
        depth = width - 1
        for has_steering in (True, False):
            captured_pack_calls.clear()
            inputs = BatchInputs.allocate(rows, 2, torch.device("cpu"), capacity=4, steering=has_steering)
            if has_steering:
                inputs.steering_scales.copy_(torch.tensor([0.25, 0.75, 0.0, 0.0], dtype=torch.float32))
            inputs.live_rows.fill_(rows)
            inputs.row_slot_ids[:rows].copy_(torch.tensor([0, 1], dtype=torch.int32))
            inputs.query_lengths[:rows].fill_(width)

            first = Metadata.allocate(rows, rows, 2, torch.device("cpu"), steering=has_steering)
            first.set(
                torch.tensor([2, 2], dtype=torch.int64),
                torch.tensor([1, 1], dtype=torch.int32),
                torch.tensor([1, 2], dtype=torch.int64),
                torch.zeros((rows, 2), dtype=torch.int32),
                torch.tensor([[3], [5]], dtype=torch.int64),
                torch.tensor([rows], dtype=torch.int32),
                steering_scales=inputs.steering_scales if has_steering else None,
            )
            observed_scales: list[torch.Tensor | None] = []

            def _markov_run(base_logits, prior, drafts, probabilities, valid, seed, offset, tile_masses=None):
                drafts.fill_(7)
                probabilities.fill_(1.0 / vocab)
                valid.fill_(True)

            spec = object.__new__(ReferenceSpeculation)
            spec.rows = rows
            spec.width = width
            spec.target_tokens = rows * width
            spec.prefix_limits = None
            spec.allocator = None
            spec.transaction = SimpleNamespace(begin=lambda offered: None, commit=lambda *a: None) if depth else None
            spec.target_head_proj = None
            spec.draft_head_proj = None
            spec.markov_proposals = SimpleNamespace(run=_markov_run) if depth else None
            spec.use_vocab_block_sampling = False
            spec.use_tile_masses = False
            spec.vocab_blocks = 1
            spec.proposal_generation = torch.zeros(4, dtype=torch.int64)
            spec.proposal_offset = torch.zeros(4, dtype=torch.int64)
            spec.pool = SimpleNamespace(
                reserved_region=lambda name: torch.zeros((4, hidden)),
                geometry=SimpleNamespace(window_tokens=64),
            )
            spec.caches = None
            spec.batch = SimpleNamespace(
                inputs=inputs,
                requests=SimpleNamespace(
                    capacity=4,
                    vocab_size=vocab,
                    generation=torch.zeros(4, dtype=torch.int64),
                    seed=torch.zeros(4, dtype=torch.int64),
                ),
                _has_steering=has_steering,
                validate=lambda: (None, None),
                begin=lambda v, present=None, _first=first: _first,
            )
            spec.history = _FakeHistory()
            spec.metadata = lambda packed, ngram_token_ids=None: SimpleNamespace(
                steering_scale=packed.steering_scale,
                build_dflash_input=lambda *a, **kw: None,
            )
            spec.model = _FakeTargetModel(observed_scales, rows * width)
            spec.target = SimpleNamespace(
                layout={"probabilities": ((rows, width, vocab), torch.float32), "valid": ((rows, width), torch.bool)},
                run=lambda scratch, logits, candidates=None: None,
            )
            spec.verification = SimpleNamespace(
                scratch_layout=lambda *a, **kw: {},
                run=lambda *a, **kw: torch.ones((rows,), dtype=torch.int32),
            )
            spec.commit = lambda logits, acceptance=None, inputs=None: SimpleNamespace(
                emitted_count=torch.ones((rows,), dtype=torch.int32)
            )

            spec._run()
            expected_pack_count = 2 if depth else 1
            assert len(captured_pack_calls) == expected_pack_count
            if has_steering:
                assert all(call is inputs.steering_scales for call in captured_pack_calls)
                expected_scales = torch.tensor(
                    [[0.25]] * width + [[0.75]] * width,
                    dtype=torch.float32,
                )
                assert torch.equal(observed_scales[0], expected_scales)
            else:
                assert all(call is None for call in captured_pack_calls)
                assert observed_scales[0] is None


def test_extract_steered_shared_experts_and_sm103_contract_binding(tmp_path: Path) -> None:
    sidecar_path = _write_sidecar(tmp_path / "extract.safetensors", hidden_size=128, layers=(1, 3))
    steering = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=128, layer_count=4)

    layers = [SimpleNamespace()]
    for i in range(4):
        w1 = torch.full((256, 128), float(i + 1))
        w2 = torch.full((128, 128), float(i + 10))
        layers.append(
            SimpleNamespace(
                experts=SimpleNamespace(
                    shared_experts=[SimpleNamespace(linear1=SimpleNamespace(weight=w1), linear2=SimpleNamespace(weight=w2))]
                )
            )
        )
    params = SimpleNamespace(model=SimpleNamespace(module=SimpleNamespace(module=layers)))
    assert extract_steered_shared_experts(params, None) is None
    extracted = extract_steered_shared_experts(params, steering)
    assert set(extracted) == {1, 3}
    assert extracted[1][0] is layers[2].experts.shared_experts[0].linear1.weight
    assert extracted[3][1] is layers[4].experts.shared_experts[0].linear2.weight

    # Verify SM103 contract preparation binds core_parameters.steering_scale and steering_scales on text graphs.
    inputs = BatchInputs.allocate(256, 4, torch.device("cpu"), capacity=4, steering=True)
    forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    resume_inputs = (*row_inputs, "steering_scales", "sampling_grammar_mask")
    buffers = dict(
        inputs.buffers(),
        sampling_grammar_mask=torch.zeros((4, 1), dtype=torch.int32),
        state_pool=torch.zeros((8, 64), dtype=torch.uint8),
        request_pending_token=torch.zeros((4,), dtype=torch.int64),
        completion_records=torch.zeros((2, 4, 8), dtype=torch.int32),
        frame_index=torch.zeros((1,), dtype=torch.int32),
        submission_sequence=torch.zeros((1,), dtype=torch.int64),
        memory_capacity=torch.tensor([8, 4], dtype=torch.int32),
        speculative_prefix_limits=torch.zeros((4,), dtype=torch.int32),
        proposal_confidence=torch.zeros((2, 4, 3), dtype=torch.float32),
        admission_row_slot_ids=torch.zeros((4,), dtype=torch.int32),
        admission_row_generations=torch.zeros((4,), dtype=torch.int64),
        admission_parameters=torch.zeros((4, 6), dtype=torch.float32),
        admission_live_rows=torch.zeros((1,), dtype=torch.int32),
        admission_seeds=torch.zeros((4,), dtype=torch.uint64),
        admission_request_state_rows=torch.zeros((4, 8), dtype=torch.int64),
        admission_histogram=torch.zeros((4, 129280), dtype=torch.int32),
        command_kind=torch.zeros((4,), dtype=torch.int32),
        command_source=torch.zeros((4,), dtype=torch.int64),
        command_destination=torch.zeros((4,), dtype=torch.int64),
        command_count=torch.zeros((1,), dtype=torch.int32),
        **{"cache.layer2.latent_page": torch.zeros((4, 16), dtype=torch.uint8)},
    )
    pool = SimpleNamespace(
        pages={"layer2.latent_page": buffers["cache.layer2.latent_page"]},
        geometry=SimpleNamespace(layers={2: SimpleNamespace(ratio=2)}),
        layout=SimpleNamespace(
            row_bytes=64,
            region=lambda name: SimpleNamespace(offset=0, nbytes=8),
            regions=(),
        ),
    )
    packed_inputs = tuple(f for f in forward_inputs if f != "query_lengths") + ("speculative_prefix_limits",)
    signatures = {
        "prefill256": GraphSignature("prefill", 1, 256, forward_inputs, speculation_enabled=True),
        "terminal_prefill256": GraphSignature("terminal_prefill", 1, 256, forward_inputs, speculation_enabled=True),
        "decode4": GraphSignature("decode", 4, 1, forward_inputs, speculation_enabled=False),
        "packed_spec4x4": GraphSignature(
            "speculative", 4, 4, packed_inputs, speculation_enabled=True, packed_token_capacity=8, draft_tokens=3, confidence_width=3
        ),
        "resume4": GraphSignature("resume", 4, 1, resume_inputs, speculation_enabled=True),
        "snapshot4": GraphSignature(
            "snapshot", 4, 1, (*row_inputs, "page_tables", "command_kind", "command_source", "command_destination", "command_count"),
            speculation_enabled=True,
        ),
    }
    model_contract = ds_contract.prepare(
        signatures, buffers, pool, image_slots=0, page_tokens=128, draft_lag=0, rows=1, steering=True,
    )
    assert model_contract["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_name = {graph["graph"]: graph for graph in model_contract["graphs"]}
    for name in ("prefill256", "terminal_prefill256", "decode4", "packed_spec4x4", "resume4"):
        input_buffers = {inp["buffer"] for inp in by_name[name]["inputs"]}
        assert "steering_scales" in input_buffers
    assert "steering_scales" not in {inp["buffer"] for inp in by_name["snapshot4"]["inputs"]}


def _write_gb300_sm103_json(
    path: Path,
    *,
    include_draft: bool = True,
    context: int | None = 1_048_576,
    host_embed_tokens: bool = False,
    with_mover: bool = True,
    with_staging: bool = True,
) -> tuple[Path, SM103Config]:
    """Write a realistic GB300 single-GPU placement JSON matching largekvc 384/296/294 shape."""
    placements: list[tuple[str, ExpertPlacement]] = [
        ("layers.0.ffn", ExpertPlacement(384, (), tuple(range(384)))),
    ]
    for i in range(1, 40):
        hbm_count = 296 if i < 20 else 294
        # Mirror dynamic-mover overlap layout: 216 host rows covering all cold experts plus hot mirror.
        hbm = tuple(range(hbm_count))
        host = tuple(range(384 - 216, 384))
        placements.append((f"layers.{i}.ffn", ExpertPlacement(384, host, hbm)))
    if include_draft:
        for i in range(3):
            placements.append((f"mtp.{i}.ffn", ExpertPlacement(128, (), tuple(range(128)))))
    cfg = SM103Config(
        placements=tuple(placements),
        host_lane_clusters=4,
        prefill_staging=PrefillExpertStaging(min_rows=1024, min_cold_experts=8) if with_staging else None,
        execution="reference",
        context=context,
        dynamic_mover=DynamicExpertMoverConfig(
            worker_sm_count=8,
            spare_slots=1,
            queue_capacity=1024,
            decay_shift=6,
            promote_threshold=256,
            min_age_steps=96,
            interval_steps=12,
            cooldown_steps=16,
            max_enqueues=1,
            max_predict_rows=128,
        )
        if with_mover
        else None,
        host_embed_tokens=host_embed_tokens,
    )
    path.write_text(json.dumps(cfg.to_dict()))
    return path, cfg


def test_sm103_preparation_parameter_plans_gb300_with_steering_sidecar(tmp_path: Path) -> None:
    sm103_path, sm103_cfg = _write_gb300_sm103_json(tmp_path / "sm103-gb300.json")
    sidecar = _write_sidecar(tmp_path / "steer.safetensors", hidden_size=5120, layers=(4, 20))
    gb300 = planning.Gpu(0, "GB300", "GPU-gb300", 256 << 30, 250 << 30, (10, 3))

    params = replace(
        RECIPE.parameters,
        sm103_preparation=str(sm103_path),
        steering_sidecar=str(sidecar),
    )
    plan = planning.plan(
        RECIPE,
        RECIPE.checkpoints[1],
        (gb300,),
        selected=(0,),
        parameters=params,
        reserve_bytes=4 << 30,
    )
    assert not hasattr(plan, "sm103")
    assert plan.fits is True
    assert plan.world_size == 1
    assert plan.weights_bytes < (250 << 30)

    expected_row, expected_page = _reference_cache_costs(
        _SM103_PLANNING_MODEL,
        verification_width=RECIPE.parameters.speculation.draft_tokens + 1,
        dspark=True,
        page_tokens=RECIPE.page_tokens,
    )
    expected_graph = (8 << 30) + sm103_cfg.staging_bytes(_SM103_PLANNING_MODEL)
    assert plan.costs.state_row_bytes == expected_row
    assert plan.costs.page_bytes == expected_page
    assert plan.costs.graph_bytes == expected_graph
    assert plan.graph_bytes == expected_graph

    manifest = {key: (scope, value) for key, scope, value in plan.parameters.manifest_parameters(plan.parameter_context)}
    expected_sm103_sha = hashlib.sha256(
        json.dumps(sm103_cfg.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    expected_steering_sha = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert manifest["deepseek41.sm103_preparation_sha256"] == (
        ParameterScope.TARGET_WEIGHT,
        expected_sm103_sha,
    )
    assert manifest["deepseek41.steering_sidecar_sha256"] == (
        ParameterScope.TARGET_WEIGHT,
        expected_steering_sha,
    )
    assert "expert_scale_compression" not in manifest
    assert plan.to_dict()["expert_scale_compression"] is None

    # host_embed_tokens subtracts EMBED_TOKENS_BYTES and sm103.context overrides declared_context.
    embed_path, _ = _write_gb300_sm103_json(
        tmp_path / "sm103-embed-ctx.json",
        context=262_144,
        host_embed_tokens=True,
    )
    embed_plan = planning.plan(
        RECIPE,
        RECIPE.checkpoints[1],
        (gb300,),
        selected=(0,),
        parameters=replace(RECIPE.parameters, sm103_preparation=str(embed_path)),
        reserve_bytes=4 << 30,
    )
    assert embed_plan.fits is True
    assert embed_plan.weights_bytes == plan.weights_bytes - EMBED_TOKENS_BYTES
    assert embed_plan.declared_context == 262_144

    # End-to-end CLI parse_args + resolve_parameters exercises unmodified ignition.cli.
    from ignition.cli import parse_args, preparation as cli_preparation
    from ignition.registry import ResolvedModel

    resolved_model = ResolvedModel(recipe=RECIPE, checkpoint=RECIPE.checkpoints[1])
    parsed_cli = parse_args(
        [
            "export",
            "deepseek-v4.1-flash-1214",
            "--gpus",
            "0",
            "--sm103-preparation",
            str(sm103_path),
            "--steering-sidecar",
            str(sidecar),
        ],
        recipes=(RECIPE,),
    )
    resolved_cli = cli_preparation.resolve_parameters(resolved_model, parsed_cli)
    assert resolved_cli.sm103_preparation == str(sm103_path)
    assert resolved_cli.steering_sidecar == str(sidecar)
    assert resolved_cli.expert_scale_compression.encoding is None

    parsed_cli_csf = parse_args(
        [
            "export",
            "deepseek-v4.1-flash-1214",
            "--gpus",
            "0",
            "--sm103-preparation",
            str(sm103_path),
            "--expert-scale-compression",
            "csf",
        ],
        recipes=(RECIPE,),
    )
    with pytest.raises(UsageError, match="--expert-scale-compression csf"):
        cli_preparation.resolve_parameters(resolved_model, parsed_cli_csf)

    # CLI resolve clears the implicit CSF default to native while honoring explicit native and rejecting explicit csf.
    cli_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[1],
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        command="export",
    )
    args_implicit = SimpleNamespace(
        sm103_preparation=str(sm103_path),
        _explicit_flags={"sm103_preparation": "--sm103-preparation"},
    )
    resolved_implicit = RECIPE.parameters.resolve(args_implicit, None, RECIPE.checkpoints[1].alias, cli_ctx)
    assert resolved_implicit.sm103_preparation == str(sm103_path)
    assert resolved_implicit.expert_scale_compression.encoding is None
    resolved_implicit.validate(replace(cli_ctx, root=resolved_implicit, gpus=(gb300,), world_size=1))

    args_explicit_native = SimpleNamespace(
        sm103_preparation=str(sm103_path),
        expert_scale_compression="native",
        _explicit_flags={
            "sm103_preparation": "--sm103-preparation",
            "expert_scale_compression": "--expert-scale-compression",
        },
    )
    resolved_native = RECIPE.parameters.resolve(args_explicit_native, None, RECIPE.checkpoints[1].alias, cli_ctx)
    assert resolved_native.expert_scale_compression.encoding is None
    resolved_native.validate(replace(cli_ctx, root=resolved_native, gpus=(gb300,), world_size=1))

    args_explicit_csf = SimpleNamespace(
        sm103_preparation=str(sm103_path),
        expert_scale_compression="csf",
        _explicit_flags={
            "sm103_preparation": "--sm103-preparation",
            "expert_scale_compression": "--expert-scale-compression",
        },
    )
    resolved_csf = RECIPE.parameters.resolve(args_explicit_csf, None, RECIPE.checkpoints[1].alias, cli_ctx)
    assert resolved_csf.expert_scale_compression.encoding == "csf"
    with pytest.raises(UsageError, match="--expert-scale-compression csf"):
        resolved_csf.validate(replace(cli_ctx, root=resolved_csf, gpus=(gb300,), world_size=1))

    # --no-mtp works with target-only SM103 placements and omits draft weight bytes.
    no_draft_path, _ = _write_gb300_sm103_json(tmp_path / "sm103-no-draft.json", include_draft=False)
    no_draft_plan = planning.plan(
        RECIPE,
        RECIPE.checkpoints[1],
        (gb300,),
        selected=(0,),
        parameters=replace(RECIPE.parameters.without_speculation(), sm103_preparation=str(no_draft_path)),
        reserve_bytes=4 << 30,
    )
    assert no_draft_plan.fits is True
    assert no_draft_plan.weights_bytes < plan.weights_bytes
    expected_plain_row, _ = _reference_cache_costs(
        _SM103_PLANNING_MODEL, verification_width=1, dspark=False, page_tokens=RECIPE.page_tokens,
    )
    assert no_draft_plan.costs.state_row_bytes == expected_plain_row


def test_sm103_preparation_validation_fails_closed(tmp_path: Path) -> None:
    sm103_path, _ = _write_gb300_sm103_json(tmp_path / "sm103-valid.json")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-valid-json")
    bad_schema = tmp_path / "bad-schema.json"
    bad_schema.write_text(json.dumps({"version": 2, "placements": {}, "host_lane_clusters": 4}))

    gb300_0 = planning.Gpu(0, "GB300", "GPU-gb300-0", 256 << 30, 250 << 30, (10, 3))
    gb300_1 = planning.Gpu(1, "GB300", "GPU-gb300-1", 256 << 30, 250 << 30, (10, 3))
    rtx_0 = planning.Gpu(0, "RTX PRO 6000", "GPU-rtx-0", 96 << 30, 95 << 30, (12, 0))
    ckpt = RECIPE.checkpoints[1]
    base = replace(RECIPE.parameters, sm103_preparation=str(sm103_path))

    # Missing file and invalid JSON/schema.
    with pytest.raises(UsageError, match="does not exist"):
        planning.plan(RECIPE, ckpt, (gb300_0,), selected=(0,),
                      parameters=replace(RECIPE.parameters, sm103_preparation=str(tmp_path / "missing.json")))
    with pytest.raises(UsageError, match="--sm103-preparation"):
        planning.plan(RECIPE, ckpt, (gb300_0,), selected=(0,),
                      parameters=replace(RECIPE.parameters, sm103_preparation=str(bad_json)))
    with pytest.raises(UsageError, match="--sm103-preparation"):
        planning.plan(RECIPE, ckpt, (gb300_0,), selected=(0,),
                      parameters=replace(RECIPE.parameters, sm103_preparation=str(bad_schema)))

    # Non-SM103 GPU, multi-GPU, multi-host.
    with pytest.raises(UsageError, match="SM103 GPUs"):
        planning.plan(RECIPE, ckpt, (rtx_0,), selected=(0,), parameters=base)
    with pytest.raises(UsageError, match="single-GPU TP1"):
        planning.plan(RECIPE, ckpt, (gb300_0, gb300_1), selected=(0, 1), parameters=base)
    with pytest.raises(UsageError, match="multi-host"):
        planning.plan(RECIPE, ckpt, (gb300_0,), selected=(0,), parameters=replace(base, multi_host=True))

    # Explicit CSF (both non-implicit dataclass and explicit_flags).
    with pytest.raises(UsageError, match="--expert-scale-compression csf"):
        planning.plan(
            RECIPE, ckpt, (gb300_0,), selected=(0,),
            parameters=replace(base, expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf")),
        )
    with pytest.raises(UsageError, match="--expert-scale-compression csf"):
        planning.plan(
            RECIPE, ckpt, (gb300_0,), selected=(0,),
            parameters=base,
            explicit_flags=frozenset({"--expert-scale-compression"}),
        )

    # Incompatible flags fail closed.
    incompatible_cases = [
        ("row-shard-prefill", replace(base, row_shard_prefill=True)),
        ("packed-prefill", replace(base, packed_prefill=True)),
        ("enable-offload", replace(base, tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True))),
        ("offload-extents-dir", replace(base, tiered_moe_offload=replace(base.tiered_moe_offload, extents_dir=str(tmp_path)))),
        ("vocabulary-parallel-sampling", replace(base, vocabulary_parallel_sampling=True)),
        ("prompt-logprobs", replace(base, prompt_logprobs=PromptLogprobsParameters(enabled=True))),
        ("dfly2", replace(base, speculation=replace(base.speculation, method="dfly2", draft_tokens=5))),
        (
            "markov-head-quantization",
            replace(
                base,
                draft_quantization=DraftQuantizationParameters(
                    markov_head_quantization="nvfp4",
                    draft_head_choices=base.draft_quantization.draft_head_choices,
                    draft_body_choices=base.draft_quantization.draft_body_choices,
                    markov_head_choices=base.draft_quantization.markov_head_choices,
                ),
            ),
        ),
        ("prefill_staging.min_rows", replace(base, prefill_chunk=512)),
        ("every enabled", replace(base.without_speculation(), sm103_preparation=str(sm103_path))),
    ]
    for pattern, bad_params in incompatible_cases:
        with pytest.raises(UsageError, match=pattern):
            planning.plan(RECIPE, ckpt, (gb300_0,), selected=(0,), parameters=bad_params)

    # EXL3 and TrellisMX checkpoints fail closed.
    exl3_ckpt = DeepSeek41Checkpoint(
        alias=ckpt.alias, repository=ckpt.repository, revision=ckpt.revision, architecture=ckpt.architecture,
        stored_bytes=ckpt.stored_bytes, device_bytes=ckpt.device_bytes, draft_bytes=ckpt.draft_bytes,
        exl3_codebook="mul1",
    )
    tmx_ckpt = DeepSeek41Checkpoint(
        alias=ckpt.alias, repository=ckpt.repository, revision=ckpt.revision, architecture=ckpt.architecture,
        stored_bytes=ckpt.stored_bytes, device_bytes=ckpt.device_bytes, draft_bytes=ckpt.draft_bytes,
        trellismx_sidecar_bytes=120 << 30,
    )
    with pytest.raises(UsageError, match="EXL3"):
        planning.plan(RECIPE, exl3_ckpt, (gb300_0,), selected=(0,), parameters=base)
    with pytest.raises(UsageError, match="TrellisMX"):
        planning.plan(RECIPE, tmx_ckpt, (gb300_0,), selected=(0,), parameters=base)


def test_recipe_prepare_with_sm103_preparation_and_steering_on_plain_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ignition.preparation import rank_group

    sm103_path, sm103_cfg = _write_gb300_sm103_json(tmp_path / "sm103-prep.json")
    sidecar = _write_sidecar(tmp_path / "steer-prep.safetensors", hidden_size=5120, layers=(4, 12))
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "fp8"}}))

    gb300 = planning.Gpu(0, "GB300", "GPU-gb300", 256 << 30, 250 << 30, (10, 3))
    plan = planning.plan(
        RECIPE,
        RECIPE.checkpoints[1],
        (gb300,),
        selected=(0,),
        parameters=replace(
            RECIPE.parameters,
            sm103_preparation=str(sm103_path),
            steering_sidecar=str(sidecar),
            max_concurrency=8,
            prefill_chunk=4096,
            reserve_bytes=0,
        ),
    )
    assert not hasattr(plan, "sm103")
    # Even when constructed directly without CLI resolve, implicit CSF default is cleared before PreparationConfig.
    assert plan.parameters.expert_scale_compression.encoding == "csf"
    assert plan.parameters.expert_scale_compression.implicit_default is True

    calls: list[tuple] = []
    prepared_sentinel = SimpleNamespace(memory_report={"pages": 64, "free_device_bytes": 1 << 30})
    storage = object()

    def _fake_prepare_rank(path, config, *, rank, group, progress, core_storage):
        calls.append((path, config, rank, group, core_storage))
        return prepared_sentinel

    monkeypatch.setattr(ds_bootstrap, "prepare_rank", _fake_prepare_rank)
    monkeypatch.setattr(rank_group, "prepare_group", lambda *a, **kw: pytest.fail("TP1 started peer orchestration"))

    result = RECIPE.prepare(
        snapshot, plan, compile_forwards=True, kernel_cache=tmp_path, progress=None, core_storage=storage,
    )
    assert result is prepared_sentinel
    assert len(calls) == 1
    path_arg, config, rank, group, owner = calls[0]
    assert path_arg == snapshot and rank == 0 and group is None and owner is storage
    assert config.sm103 == sm103_cfg
    assert config.steering_sidecar == str(sidecar)
    assert config.expert_scale_compression is None
    assert config.devices == (0,)
    assert config.dspark is True

    # Explicit (non-implicit) CSF reaching prepare() still fails closed.
    bad_plan = SimpleNamespace(
        recipe=plan.recipe,
        checkpoint=plan.checkpoint,
        gpus=plan.gpus,
        world_size=1,
        parameters=replace(
            plan.parameters,
            expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
        ),
        parameter_context=plan.parameter_context,
        speculation=plan.speculation,
        tuning_replica=plan.tuning_replica,
        declared_context=plan.declared_context,
        snapshots=plan.snapshots,
        costs=plan.costs,
        headroom_bytes=plan.headroom_bytes,
        reserve_bytes=plan.reserve_bytes,
        minimum_pages=plan.minimum_pages,
        hub_cache=plan.hub_cache,
    )
    with pytest.raises(UsageError, match="--expert-scale-compression csf"):
        RECIPE.prepare(
            snapshot, bad_plan, compile_forwards=True, kernel_cache=tmp_path, progress=None, core_storage=storage,
        )


def test_sm103_preparation_planning_does_not_import_torch(tmp_path: Path) -> None:
    sm103_path, _ = _write_gb300_sm103_json(tmp_path / "sm103-notorch.json", with_mover=True, with_staging=True)
    sidecar = _write_sidecar(tmp_path / "steer-notorch.safetensors", hidden_size=5120, layers=(4,))
    script = """
from dataclasses import replace
import sys
from ignition import planning
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

sm103_path, sidecar_path = sys.argv[1], sys.argv[2]
gb300 = planning.Gpu(0, "GB300", "GPU-gb300", 256 << 30, 250 << 30, (10, 3))
params = replace(
    RECIPE.parameters,
    sm103_preparation=sm103_path,
    steering_sidecar=sidecar_path,
)
plan = planning.plan(RECIPE, RECIPE.checkpoints[1], (gb300,), selected=(0,), parameters=params, reserve_bytes=4 << 30)
assert plan.fits is True
assert plan.world_size == 1
entries = dict((k, (s, v)) for k, s, v in plan.parameters.manifest_parameters(plan.parameter_context))
assert "deepseek41.sm103_preparation_sha256" in entries
assert "deepseek41.steering_sidecar_sha256" in entries
assert "torch" not in sys.modules
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    result = subprocess.run(
        [sys.executable, "-c", script, str(sm103_path), str(sidecar)],
        check=False,
        text=True,
        capture_output=True,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
