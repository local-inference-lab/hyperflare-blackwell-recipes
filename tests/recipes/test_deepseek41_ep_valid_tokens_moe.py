# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for forwarding EP ep_valid_tokens into live-token MXFP8 MoE execution."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def _make_runtime(max_local: int = 8, world: int = 4, hidden: int = 128, topk: int = 2, *,
                  expose_valid: str = "private", wait_valid: torch.Tensor | None | str = "alias"):
    max_ep = max_local * world
    vals = torch.zeros((max_ep, hidden), dtype=torch.float8_e4m3fn)
    scales = torch.full((max_ep, hidden // 32), 127, dtype=torch.uint8)
    ids = torch.full((max_ep, topk), -1, dtype=torch.int32)
    wts = torch.zeros((max_ep, topk), dtype=torch.float32)
    valid = torch.tensor([0], dtype=torch.int32)

    class _Runtime:
        world_size = world
        max_local_tokens = max_local
        device = torch.device("cpu")

        def dispatch_buffers(self, req_max_ep: int):
            return vals[:req_max_ep], scales[:req_max_ep], ids[:req_max_ep], wts[:req_max_ep]

        def dispatch_wait(self, *, live_local_tokens, max_local_tokens, max_ep_tokens):
            if wait_valid == "alias":
                valid.fill_(11)
                nv = valid
            elif wait_valid == "copy":
                nv = torch.tensor([17], dtype=torch.int32)
            else:
                nv = wait_valid
            return SimpleNamespace(
                values=vals[:max_ep_tokens],
                scales=scales[:max_ep_tokens],
                topk_ids=ids[:max_ep_tokens],
                topk_weights=wts[:max_ep_tokens],
                num_valid_tokens=nv,
            )

    rt = _Runtime()
    if expose_valid == "public":
        rt.ep_valid_tokens = valid
    elif expose_valid == "private":
        rt._ep_valid_tokens = valid
    return rt, valid


def test_prepared_ep_all_to_all_exposes_and_updates_ep_valid_tokens():
    from hyperflare_recipes.components.collectives import PreparedEpAllToAll

    rt_alias, valid_buf = _make_runtime(expose_valid="private", wait_valid="alias")
    op_alias = PreparedEpAllToAll(rt_alias, max_local_tokens=8, hidden_size=128, topk=2, dispatch_codec="mxfp8")
    assert op_alias.ep_valid_tokens is valid_buf
    assert op_alias._dummy_valid_tokens is None
    pending = (
        torch.zeros((8, 128), dtype=torch.bfloat16),
        torch.zeros((8, 2), dtype=torch.int32),
        torch.zeros((8, 2), dtype=torch.float32),
        torch.tensor([8], dtype=torch.int32),
        op_alias._token,
    )
    op_alias.finish_dispatch(pending)
    assert int(op_alias.ep_valid_tokens.item()) == 11

    rt_copy, valid_copy = _make_runtime(expose_valid="public", wait_valid="copy")
    op_copy = PreparedEpAllToAll(rt_copy, max_local_tokens=8, hidden_size=128, topk=2, dispatch_codec="mxfp8")
    assert op_copy.ep_valid_tokens is valid_copy
    op_copy.finish_dispatch((*pending[:-1], op_copy._token))
    assert int(op_copy.ep_valid_tokens.item()) == 17

    rt_missing_wait, _ = _make_runtime(expose_valid="private", wait_valid=None)
    op_missing_wait = PreparedEpAllToAll(
        rt_missing_wait, max_local_tokens=8, hidden_size=128, topk=2, dispatch_codec="mxfp8"
    )
    with pytest.raises(RuntimeError, match="num_valid_tokens=None"):
        op_missing_wait.finish_dispatch((*pending[:-1], op_missing_wait._token))

    rt_none, _ = _make_runtime(expose_valid="none", wait_valid=None)
    op_none = PreparedEpAllToAll(rt_none, max_local_tokens=8, hidden_size=128, topk=2, dispatch_codec="mxfp8")
    assert op_none.ep_valid_tokens is None
    assert op_none._dummy_valid_tokens is not None
    op_none.finish_dispatch((*pending[:-1], op_none._token))


def test_prepared_routed_experts_dispatches_live_tokens_with_fallback(monkeypatch):
    from b12x.moe import fused_moe
    from hyperflare_recipes.components import moe as moe_mod

    calls: list[tuple[str, tuple]] = []

    def _fake_mxfp8_out(*args):
        calls.append(("base", args))

    def _fake_mxfp8_live_out(*args):
        calls.append(("live", args))

    experts = object.__new__(moe_mod.PreparedRoutedExperts)
    experts.output = None
    experts.output_layout = ((4, 32), (32, 1), torch.bfloat16)
    experts.workspace_nbytes = 16
    experts.scale_layouts = ()
    experts.scale_inputs = []
    experts.integrated_routing = False
    experts.prequantized_input = True
    experts.grouped_output = False
    experts.plan = SimpleNamespace(handle=7)
    experts.precision = {"a4_prefill": None}

    src = torch.zeros((4, 32), dtype=torch.float8_e4m3fn)
    sc = torch.full((4, 1), 127, dtype=torch.uint8)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    wts = torch.ones((4, 2), dtype=torch.float32)
    live = torch.tensor([2], dtype=torch.int32)

    monkeypatch.setattr(fused_moe, "prepared_moe_mxfp8_out", _fake_mxfp8_out)
    monkeypatch.setattr(fused_moe, "prepared_moe_mxfp8_live_out", _fake_mxfp8_live_out, raising=False)
    assert moe_mod.supports_live_tokens_mxfp8() is True
    experts(src, ids, wts, a_scales=sc, live_tokens=live)
    assert calls[-1][0] == "live" and calls[-1][1][-1] is live

    experts(src, ids, wts, a_scales=sc, live_tokens=None)
    assert calls[-1][0] == "base"

    monkeypatch.setattr(fused_moe, "prepared_moe_mxfp8_live_out", None, raising=False)
    assert moe_mod.supports_live_tokens_mxfp8() is False
    experts(src, ids, wts, a_scales=sc, live_tokens=live)
    assert calls[-1][0] == "base"

    # Non-MXFP8 functional paths and eager/bound mode fail closed when live_tokens is passed.
    bf16_experts = object.__new__(moe_mod.PreparedRoutedExperts)
    bf16_experts.output = None
    bf16_experts.output_layout = ((4, 32), (32, 1), torch.bfloat16)
    bf16_experts.workspace_nbytes = 16
    bf16_experts.scale_layouts = ()
    bf16_experts.scale_inputs = []
    bf16_experts.integrated_routing = False
    bf16_experts.prequantized_input = False
    bf16_experts.grouped_output = False
    bf16_experts.plan = SimpleNamespace(handle=7)
    bf16_experts.precision = {"a4_prefill": None}
    with pytest.raises(ValueError, match="live_tokens requires functional prequantized MXFP8"):
        bf16_experts(torch.zeros((4, 32), dtype=torch.bfloat16), ids, wts, live_tokens=live)

    bf16_experts.integrated_routing = True
    with pytest.raises(ValueError, match="live_tokens requires functional prequantized MXFP8"):
        bf16_experts(torch.zeros((4, 32), dtype=torch.bfloat16), ids, wts, live_tokens=live)

    bound_experts = object.__new__(moe_mod.PreparedRoutedExperts)
    bound_experts.output = torch.zeros((4, 32), dtype=torch.bfloat16)
    bound_experts.binding = object()
    with pytest.raises(ValueError, match="live_tokens requires functional prequantized MXFP8"):
        bound_experts(live_tokens=live)


def test_benchmark_call_forwards_live_tokens_only_when_supported(monkeypatch):
    from b12x.moe import fused_moe
    from hyperflare_recipes.fixtures import fused_moe as moe_fixtures

    seen_bind: list[dict] = []

    class _FakeState:
        scratch = SimpleNamespace(scratch_specs=lambda: ())

        def bind(self, **kwargs):
            seen_bind.append(kwargs)
            return SimpleNamespace(**kwargs)

        def run(self, binding):
            return binding

    def _alloc_router(tokens, top_k, device):
        return SimpleNamespace(
            ids=torch.zeros((tokens, top_k), dtype=torch.int32, device=device),
            weights=torch.zeros((tokens, top_k), dtype=torch.float32, device=device),
            selected_logits=torch.zeros((tokens, top_k), dtype=torch.float32, device=device),
        )

    fake_operands = SimpleNamespace(
        source=torch.zeros((16, 32), dtype=torch.float8_e4m3fn),
        a_scales=torch.full((16, 1), 127, dtype=torch.uint8),
        router=_alloc_router(16, 2, torch.device("cpu")),
        output=torch.zeros((16, 32), dtype=torch.bfloat16),
        route_inputs={},
        live_tokens=torch.tensor([4], dtype=torch.int32),
        producers=(lambda: None,),
    )
    monkeypatch.setattr(moe_fixtures, "benchmark_resource", lambda _s, _k, _fn: fake_operands)
    monkeypatch.setattr(moe_fixtures, "planned_scratch", lambda _specs, _ws: torch.empty(0, dtype=torch.uint8))
    experts = SimpleNamespace(num_experts=8, has_csf_blocks=False)

    monkeypatch.setattr(fused_moe, "prepared_moe_mxfp8_live_out", lambda *a: None, raising=False)
    moe_fixtures.benchmark_call(
        _FakeState(),
        source=fake_operands.source,
        experts=experts,
        top_k=2,
        session=None,
        name="ep",
        workspace=None,
        allocate_router=_alloc_router,
        router_plan=None,
        a_scales=fake_operands.a_scales,
        benchmark_live_tokens=4,
    )
    assert seen_bind[-1]["live_tokens"] is fake_operands.live_tokens

    monkeypatch.setattr(fused_moe, "prepared_moe_mxfp8_live_out", None, raising=False)
    moe_fixtures.benchmark_call(
        _FakeState(),
        source=fake_operands.source,
        experts=experts,
        top_k=2,
        session=None,
        name="ep",
        workspace=None,
        allocate_router=_alloc_router,
        router_plan=None,
        a_scales=fake_operands.a_scales,
        benchmark_live_tokens=4,
    )
    assert "live_tokens" not in seen_bind[-1]


def test_decoder_dp_ep_ffn_forwards_ep_valid_tokens():
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer

    valid_t = torch.tensor([5], dtype=torch.int32)
    seen_live: list[torch.Tensor | None] = []

    class _FakeEp:
        ep_valid_tokens = valid_t

        def start_dispatch(self, norm, ids, wts, *, live_local=None, dependencies=()):
            return (norm, ids, wts, live_local, dependencies)

        def finish_dispatch(self, pending, *, dependencies=()):
            norm, ids, wts, _, _ = pending
            sc = torch.ones((norm.shape[0], 1), dtype=torch.uint8)
            return norm, sc, ids, wts

        def combine(self, ep_out, *, addend=None, live_local=None):
            return ep_out

    for num_strips, strip_tokens, total_tokens in ((1, 4, 4), (2, 4, 6)):
        seen_live.clear()
        layer = object.__new__(PreparedLayer)
        layer.ep_num_strips = num_strips
        layer.ep_strip_tokens = strip_tokens
        layer.ep_a2a = _FakeEp()
        layer.ep_tail_live = torch.tensor([2], dtype=torch.int32)
        layer.shared = lambda x: x
        layer.experts = lambda v, i, w, *, a_scales=None, live_tokens=None: (seen_live.append(live_tokens) or v)
        out = layer._run_dp_ep_ffn(
            torch.zeros((total_tokens, 8), dtype=torch.bfloat16),
            torch.zeros((total_tokens, 2), dtype=torch.int32),
            torch.ones((total_tokens, 2), dtype=torch.float32),
        )
        assert out.shape == (total_tokens, 8)
        assert seen_live == [valid_t] * num_strips
