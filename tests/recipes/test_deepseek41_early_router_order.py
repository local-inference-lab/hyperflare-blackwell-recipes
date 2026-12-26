# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stream order of the early router forecasts around attention and the expert request."""

import contextlib
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch


@dataclass
class Streams:
    """Record launches as nodes and every stream wait as edges to the launches it covers."""

    tails: dict = field(default_factory=lambda: {"main": set()})
    current: str = "main"
    nodes: list = field(default_factory=list)
    profiles: list[bool] = field(default_factory=list)

    def launch(self, name, *tensors):
        self.nodes.append((name, frozenset(self.tails[self.current]), tuple(t.clone() for t in tensors)))
        self.tails[self.current] |= {name}

    def wait(self, waiter, source):
        self.tails.setdefault(waiter, set()).update(self.tails.setdefault(source, set()))

    def after(self, name):
        found, = [done for node, done, _ in self.nodes if node == name]
        return found

    def inputs(self, name):
        found, = [tensors for node, _, tensors in self.nodes if node == name]
        return found

    @contextlib.contextmanager
    def on(self, name):
        previous, self.current = self.current, name
        self.tails.setdefault(name, set())
        try:
            yield
        finally:
            self.current = previous


COEFFICIENTS, PREDICTION = 101, 202
ROWS, WIDTH = 2, 8


@pytest.fixture
def streams(monkeypatch):
    log = Streams()

    class Stream:
        def __init__(self, handle, device=None):
            self.cuda_stream = handle

        def wait_stream(self, other):
            log.wait(self.cuda_stream, other.cuda_stream)

    monkeypatch.setattr(torch.cuda, "ExternalStream", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Stream(log.current))
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: log.on(stream.cuda_stream))
    return log


def _mixer(log, layer, part):
    def post_y_norm(x, residual, post, comb, *, pre_mix, mma_pads=None, input_addend=None):
        log.launch(f"{part}{layer}.norm", x, residual)
        mixed = residual + (x if input_addend is None else x + input_addend)[:, None]
        return mixed, mixed.sum(1), (torch.zeros(1),), None

    def start_sinkhorn(residual, trigger, *, anchors=()):
        log.wait(COEFFICIENTS, log.current)
        generator = torch.Generator().manual_seed(int(residual.abs().sum() * 64) % 2**31)
        with log.on(COEFFICIENTS):
            log.launch(f"{part}{layer}.coefficients", residual)
        return SimpleNamespace(
            pre_out=torch.rand(ROWS, 4, generator=generator), post_out=torch.rand(ROWS, 4, generator=generator),
            comb_out=torch.rand(ROWS, 4, 4, generator=generator),
        )

    def finish_sinkhorn(pending, dependency):
        log.wait(log.current, COEFFICIENTS)
        return pending.post_out, pending.comb_out, pending.pre_out

    return SimpleNamespace(
        post_y_norm=post_y_norm, start_sinkhorn=start_sinkhorn, finish_sinkhorn=finish_sinkhorn,
        stream_handle=COEFFICIENTS,
    )


def _experts(log, layer, layers, monkeypatch):
    from hyperflare_recipes.components.tiered_moe import experts as module, ops

    kernels = SimpleNamespace(
        tiered_moe_router_mix=lambda residual, ffn, attention, pre, live, history, estimate, index: (
            log.launch(f"{'next' if ffn is not None else 'same'}{index}.mix", residual,
                       *(() if ffn is None else (ffn,)), attention, pre),
            estimate.copy_(residual.sum(1)),
        ),
        tiered_moe_direct_prefetch=lambda *args: log.launch(
            # Arguments 22 and 27 are the estimate and the target layer, the fifth from the end is the horizon.
            f"{('same', 'next')[args[-5]]}{args[27] - args[-5]}.issue", args[22]
        ),
    )

    def kernel_mod(cache, latency_profile=False):
        def issue(*args):
            log.profiles.append(latency_profile)
            kernels.tiered_moe_direct_prefetch(*args)

        return SimpleNamespace(tiered_moe_router_mix=kernels.tiered_moe_router_mix, tiered_moe_direct_prefetch=issue)

    monkeypatch.setattr(ops, "_kernel_mod", kernel_mod)
    empty = torch.zeros(1)
    runtime = SimpleNamespace(
        config=SimpleNamespace(hidden_size=WIDTH, router_score_code=2, max_bg_inflight=1, router_threshold=1.1),
        dir_meta=empty.clone(), feat_scratch=empty.clone(), shadow_state=torch.zeros(layers, 20), cache_dir="",
        _state_reads=[empty] * 28, _pred_reads=[empty.clone() for _ in range(4)], stream_handle=PREDICTION,
        router_weights=[empty] * layers, router_biases=[empty] * layers, rate_slabs=None,
        vram_slot_byte_off=None, ram_slot_byte_off=None, expert_rate_all=None, rate_bytes=None, num_rates=1,
    )
    from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime

    runtime.join_pending_predict = TieredMoeRuntime.join_pending_predict.__get__(runtime)

    class Experts:
        mix_router = module.PreparedTieredRoutedExperts.mix_router
        forecast_residents = module.PreparedTieredRoutedExperts.forecast_residents
        predict_router = module.PreparedTieredRoutedExperts.predict_router
        request_before_shared = _supports_defer_join = True
        tokens, stream_handle, top_k = ROWS, PREDICTION, 6
        _atoms_per_expert = _atom_bytes = _sfb_bytes = 0

        def __call__(self, source, ids, weights, *, on_demand, early_forecast=None, **kwargs):
            log.launch(f"request{layer}", source, ids)
            on_demand(ids)
            pending = None
            if early_forecast is not None:
                estimate, norm, live = early_forecast()
                self.predict_router(estimate, live, ids, kind=1, early_norm=norm)
                pending = (estimate, ids, weights, None)
            log.launch(f"experts{layer}", source)
            return source * 0.5, pending

    result = Experts()
    result.layer, result.runtime = layer, runtime
    return result


def _layers(log, monkeypatch, count):
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer

    result = []
    for index in range(count):
        def attend(source, metadata, selection, *, layer=index, **kwargs):
            log.launch(f"attention{layer}", source)
            return source.tanh(), (None, None), selection, {}

        layer = object.__new__(PreparedLayer)
        layer.__dict__.update(
            mode="verify", index=index, attention=SimpleNamespace(_run=attend, mode="verify"),
            attention_hc=_mixer(log, index, "attention"), ffn_hc=_mixer(log, index, "ffn"),
            attention_reduce=lambda x, **kwargs: x.clone(), mlp_reduce=lambda x, **kwargs: x,
            split_mhc=True, overlap_mhc_sublayer=True, boundary=None, engram=None, engram_side=None,
            engram_side_stage1=None, engram_side_stage2=None, has_image_mask=False, post=None,
            router_projection=lambda x: x[:, :6], router=lambda logits, **kwargs: SimpleNamespace(
                ids=torch.arange(6).repeat(ROWS, 1), weights=torch.ones(ROWS, 6), selected_logits=logits),
            concurrent_shared=SimpleNamespace(
                start=lambda x, anchors=(): x * 0.25, finish=lambda pending, routed: pending),
            shared=SimpleNamespace(), experts=_experts(log, index, count, monkeypatch),
            early_router=True, router_norm=torch.ones(WIDTH), prev_ffn_hc=None, attn_fused_mhc=None,
        )
        if index + 1 < count:
            layer.next_router_norm = torch.ones(WIDTH)
        result.append(layer)
    return result


def _run(log, monkeypatch, count=3, *, overlap=True, fused_reduce=False, latency_profile=False):
    metadata = SimpleNamespace(live_counts=torch.tensor([ROWS], dtype=torch.int32), token_ids=torch.zeros(ROWS))
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(ROWS, WIDTH, generator=generator)
    incoming = (x, x[:, None].repeat(1, 4, 1), torch.rand(ROWS, 4), torch.rand(ROWS, 4, 4))
    mix, pending = torch.rand(ROWS, 4), [None]
    for layer in _layers(log, monkeypatch, count):
        layer.overlap_mhc_sublayer = overlap
        layer.experts.runtime.config.latency_profile = latency_profile
        if fused_reduce:
            layer.ffn_fused_mhc = lambda *args, pre_mix, dependencies, hc=layer.ffn_hc: hc.post_y_norm(
                *args, pre_mix=pre_mix,
            )
        incoming, mix, *_ = layer._run(incoming, mix, metadata, None, None, pending_pred=pending)
    return incoming


@pytest.mark.parametrize("overlap,fused_reduce", [(True, False), (False, False), (False, True)])
@pytest.mark.parametrize("latency_profile", [False, True])
def test_forecasts_do_not_delay_the_request(streams, monkeypatch, overlap, fused_reduce, latency_profile):
    _run(streams, monkeypatch, overlap=overlap, fused_reduce=fused_reduce, latency_profile=latency_profile)
    # Three same-layer forecasts and two forecasts for the next layer.
    assert streams.profiles == [latency_profile] * 5
    for layer in range(3):
        same = {f"same{layer}.mix", f"same{layer}.issue"}
        # Attention and the same-layer forecast run side by side. The request needs both.
        assert not same & streams.after(f"attention{layer}")
        assert not {f"attention{layer}"} & streams.after(f"same{layer}.issue")
        assert same | {f"attention{layer}"} <= streams.after(f"request{layer}")
        assert f"attention{layer}.coefficients" in streams.after(f"same{layer}.mix")
        assert f"ffn{layer}.coefficients" not in streams.after(f"request{layer}")
        if layer:
            # The history written by one mix is read by the other, and all issues share the transfer ring.
            assert f"next{layer - 1}.mix" in streams.after(f"same{layer}.mix")
            assert f"next{layer - 1}.issue" in streams.after(f"request{layer}")
        if layer < 2:
            assert {f"ffn{layer}.coefficients", f"same{layer}.mix"} <= streams.after(f"next{layer}.mix")
            assert f"request{layer}" in streams.after(f"next{layer}.issue")
            assert f"request{layer}" not in streams.after(f"next{layer}.mix")
            assert f"next{layer}.mix" not in streams.after(f"experts{layer}")
