# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PreparedFusedNonLaggedMhcAllReduce and GLM-5.3 serial decode wiring."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components.mhc import MHCWeights
from hyperflare_recipes.components.mhc_overlap import (
    NONLAGGED_AR_MHC_TOKEN_BOUNDS,
    PreparedFusedNonLaggedMhcAllReduce,
    _NONLAGGED_MHC_RUNNERS,
    fused_nonlagged_mhc_allreduce_fits,
    link_fused_nonlagged_mhc_layers,
    nonlagged_mhc_allreduce_token_bounds,
)
from tests.components.test_fused_mhc_allreduce_wiring import (
    _MockPCIeAllReduceRuntime,
    _mock_sentinel_params,
)


@pytest.fixture(autouse=True)
def _reset_nonlagged_runner_cache():
    saved = dict(_NONLAGGED_MHC_RUNNERS)
    _NONLAGGED_MHC_RUNNERS.clear()
    try:
        yield
    finally:
        _NONLAGGED_MHC_RUNNERS.clear()
        _NONLAGGED_MHC_RUNNERS.update(saved)


def _make_weights(hidden: int, norm_dtype: torch.dtype = torch.bfloat16) -> MHCWeights:
    return MHCWeights(
        fn=torch.randn(24, 4 * hidden, dtype=torch.float32) * 0.02,
        scale=torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32),
        base=torch.randn(24, dtype=torch.float32) * 0.05,
        norm=(torch.randn(hidden, dtype=norm_dtype) * 0.1 + 1.0).contiguous(),
    )


_NONLAGGED_PUBLIC_ATTRS = (
    "NONLAGGED_AR_MHC_MAX_TOKENS",
    "NONLAGGED_AR_MHC_PARTIAL_COLS",
    "compile_nonlagged_allreduce_mhc",
    "nonlagged_ar_mhc_partials_shape",
    "supports_nonlagged_allreduce_mhc",
)


def _install_mock_nonlagged_mhc_public_api(
    monkeypatch, *, supports_fn, compile_fn=None
):
    from b12x.norm import mhc as _mhc_public

    def _partials_shape(tokens, hidden, sm_count):
        return (int(tokens), 25, int(hidden) // 32)

    monkeypatch.setattr(_mhc_public, "NONLAGGED_AR_MHC_MAX_TOKENS", 128, raising=False)
    monkeypatch.setattr(_mhc_public, "NONLAGGED_AR_MHC_PARTIAL_COLS", 25, raising=False)
    monkeypatch.setattr(
        _mhc_public, "nonlagged_ar_mhc_partials_shape", _partials_shape, raising=False
    )
    monkeypatch.setattr(
        _mhc_public, "supports_nonlagged_allreduce_mhc", supports_fn, raising=False
    )
    monkeypatch.setattr(
        _mhc_public,
        "compile_nonlagged_allreduce_mhc",
        compile_fn or (lambda *args, **kwargs: None),
        raising=False,
    )
    return _mhc_public


def test_fused_nonlagged_mhc_allreduce_missing_module_is_safe(monkeypatch):
    from b12x.norm import mhc as _mhc_public
    from hyperflare_recipes.components.mhc import MHCScratch
    from hyperflare_recipes.recipes.glm53 import decoder as glm_decoder

    rt = _MockPCIeAllReduceRuntime(world_size=2)

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "b12x.norm.mhc", None)
        assert fused_nonlagged_mhc_allreduce_fits(rt, 4, 4096, torch.bfloat16) is False

    _install_mock_nonlagged_mhc_public_api(
        monkeypatch, supports_fn=lambda dev, tok, hid, dt, ws: True
    )
    for attr in (*_NONLAGGED_PUBLIC_ATTRS, "oneshot_channel_sentinel_params"):
        with monkeypatch.context() as mp:
            mp.setattr(_mhc_public, attr, None, raising=False)
            assert (
                fused_nonlagged_mhc_allreduce_fits(rt, 4, 4096, torch.bfloat16) is False
            )

    for attr in _NONLAGGED_PUBLIC_ATTRS:
        monkeypatch.setattr(_mhc_public, attr, None, raising=False)
    assert fused_nonlagged_mhc_allreduce_fits(rt, 4, 4096, torch.bfloat16) is False

    mhc_calls = []

    class _StubPreparedMHC:
        def __init__(self, inputs, weights, scratch, **kwargs):
            mhc_calls.append(kwargs.get("name"))
            self.inputs = inputs
            self.weights = weights
            self.scratch = scratch

    monkeypatch.setattr(glm_decoder, "PreparedMHC", _StubPreparedMHC)
    monkeypatch.setattr(
        glm_decoder, "PreparedMHCPost", lambda *a, **kw: SimpleNamespace(kind="post")
    )
    monkeypatch.setattr(
        glm_decoder, "PreparedGlmKDA", lambda *a, **kw: SimpleNamespace(kind="kda")
    )
    monkeypatch.setattr(
        glm_decoder, "PreparedMLP", lambda *a, **kw: SimpleNamespace(kind="mlp")
    )
    monkeypatch.setattr(
        glm_decoder, "PreparedAllReduce", lambda *a, **kw: SimpleNamespace(kind="ar")
    )

    tokens, hidden = 4, 4096
    module = SimpleNamespace(
        block_type="linear_attention",
        attn_hc=SimpleNamespace(
            input_norm=SimpleNamespace(eps=1e-6),
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
        ),
        ffn_hc=SimpleNamespace(),
        input_layernorm=SimpleNamespace(variance_epsilon=1e-5),
        post_attention_layernorm=SimpleNamespace(variance_epsilon=1e-5),
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(swiglu_limit=None),
    )
    residual_weights = {
        "hc_attn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_attn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_attn_base": torch.zeros((24,), dtype=torch.float32),
        "input_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "hc_ffn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_ffn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_ffn_base": torch.zeros((24,), dtype=torch.float32),
        "post_attention_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
    }
    scratch = glm_decoder.LayerScratch.allocate(
        tokens,
        2,
        torch.device("cpu"),
        sparse=False,
        block_type="linear_attention",
        mode="decode",
    )
    carry = MHCScratch.allocate(tokens, hidden, torch.device("cpu"))
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    output = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    layer = glm_decoder.PreparedGlmLayer(
        module,
        {},
        {},
        residual_weights,
        source,
        output,
        scratch,
        SimpleNamespace(),
        SimpleNamespace(),
        mode="decode",
        runtime=rt,
        coordinator=SimpleNamespace(),
        session=SimpleNamespace(),
        name="layer1",
        workspace=SimpleNamespace(overlap=False),
        carry=carry,
        prev_can_defer=True,
        prev_sparse=True,
    )
    assert layer.attn_fused_mhc is None
    assert layer.mlp_fused_mhc is None
    assert isinstance(layer.attention_hc, _StubPreparedMHC)
    assert isinstance(layer.mlp_hc, _StubPreparedMHC)
    assert layer.attention_reduce is not None
    assert mhc_calls == ["layer1.attn_hc", "layer1.ffn_hc"]


def test_prepared_glm_layer_attn_fused_mhc_rejects_non_tuple_source():
    from hyperflare_recipes.recipes.glm53.decoder import PreparedGlmLayer

    layer = object.__new__(PreparedGlmLayer)
    layer.attn_fused_mhc = object()
    layer.attention_hc = None
    layer.has_carry = True
    layer.defer_mlp_reduce = False
    tokens, hidden = 4, 4096
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    carry = (
        torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((tokens, 4), dtype=torch.float32),
        torch.zeros((tokens, 4, 4), dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="tuple source"):
        layer(source, metadata=None, carry=carry)
    with pytest.raises(ValueError, match="tuple source"):
        layer((source,), metadata=None, carry=carry)


def test_fused_nonlagged_mhc_allreduce_fits_gating(monkeypatch):
    _install_mock_nonlagged_mhc_public_api(
        monkeypatch,
        supports_fn=lambda dev, tok, hid, dt, ws: (
            1 <= tok <= 128
            and hid in (4096, 5120, 7168)
            and dt in (torch.bfloat16, torch.float32)
            and ws in (2, 3, 4, 6, 8)
        ),
    )

    rt2 = _MockPCIeAllReduceRuntime(world_size=2)
    tp2_min, tp2_max = NONLAGGED_AR_MHC_TOKEN_BOUNDS[2]
    assert nonlagged_mhc_allreduce_token_bounds(2) == (tp2_min, tp2_max)
    assert fused_nonlagged_mhc_allreduce_fits(rt2, 0, 4096, torch.bfloat16) is False
    assert (
        fused_nonlagged_mhc_allreduce_fits(rt2, tp2_min, 4096, torch.bfloat16) is True
    )
    assert fused_nonlagged_mhc_allreduce_fits(rt2, 4, 4096, torch.bfloat16) is True
    assert fused_nonlagged_mhc_allreduce_fits(rt2, tp2_max, 4096, torch.float32) is True
    assert (
        fused_nonlagged_mhc_allreduce_fits(rt2, tp2_max + 1, 4096, torch.bfloat16)
        is False
    )
    assert fused_nonlagged_mhc_allreduce_fits(rt2, 128, 4096, torch.float32) is False
    assert fused_nonlagged_mhc_allreduce_fits(rt2, 129, 4096, torch.bfloat16) is False

    rt4 = _MockPCIeAllReduceRuntime(world_size=4)
    tp4_min, tp4_max = NONLAGGED_AR_MHC_TOKEN_BOUNDS[4]
    assert nonlagged_mhc_allreduce_token_bounds(4) == (tp4_min, tp4_max)
    assert (
        fused_nonlagged_mhc_allreduce_fits(rt4, tp4_min, 4096, torch.bfloat16) is True
    )
    assert (
        fused_nonlagged_mhc_allreduce_fits(rt4, tp4_max, 4096, torch.bfloat16) is True
    )
    assert (
        fused_nonlagged_mhc_allreduce_fits(rt4, tp4_max + 1, 4096, torch.bfloat16)
        is False
    )
    assert fused_nonlagged_mhc_allreduce_fits(rt4, 8, 4096, torch.bfloat16) is False
    assert fused_nonlagged_mhc_allreduce_fits(rt4, 32, 4096, torch.bfloat16) is False

    # Unmeasured world sizes fail closed to standalone AllReduce + mHC.
    rt8 = _MockPCIeAllReduceRuntime(world_size=8)
    assert nonlagged_mhc_allreduce_token_bounds(8) is None
    assert fused_nonlagged_mhc_allreduce_fits(rt8, 1, 4096, torch.bfloat16) is False
    assert fused_nonlagged_mhc_allreduce_fits(rt8, 4, 4096, torch.bfloat16) is False

    assert fused_nonlagged_mhc_allreduce_fits(rt2, 4, 24, torch.bfloat16) is False
    # sinkhorn_iters gating agrees with PreparedFusedNonLaggedMhcAllReduce.__init__.
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            rt2, 4, 4096, torch.bfloat16, sinkhorn_iters=20
        )
        is True
    )
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            rt2, 4, 4096, torch.bfloat16, sinkhorn_iters=0
        )
        is False
    )
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            rt2, 4, 4096, torch.bfloat16, sinkhorn_iters=-1
        )
        is False
    )
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            rt2, 4, 4096, torch.bfloat16, sinkhorn_iters=True
        )
        is False
    )
    assert fused_nonlagged_mhc_allreduce_fits(None, 4, 4096, torch.bfloat16) is False
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            _MockPCIeAllReduceRuntime(single_channel=False), 4, 4096, torch.bfloat16
        )
        is False
    )
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            _MockPCIeAllReduceRuntime(plain_payload_ready_region_packs=0),
            4,
            4096,
            torch.bfloat16,
        )
        is False
    )
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            _MockPCIeAllReduceRuntime(max_size=1024), 4, 4096, torch.bfloat16
        )
        is False
    )


def test_prepared_fused_nonlagged_mhc_fx_trace_and_launch(monkeypatch):
    from b12x.norm import mhc as _mhc_public
    from b12x import preparation as compile_plan

    monkeypatch.setattr(
        _mhc_public,
        "oneshot_channel_sentinel_params",
        _mock_sentinel_params,
    )
    monkeypatch.setattr(compile_plan, "load_programs", lambda runner: None)

    compiled_calls = []
    compiled_variants = []
    launched = []

    def fake_compile(*args, **kwargs):
        compiled_calls.append((args, dict(kwargs)))
        key = (
            kwargs["has_addend"],
            kwargs["device_slot_selection"],
            kwargs["slot_bias"],
        )
        compiled_variants.append(key)

        def runner(
            peer_addr,
            sig_addr,
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            scale,
            bias,
            norm_weight,
            partials,
            out,
            post_out,
            comb_out,
            y,
            *,
            shard_packs,
            payload_ready_region_packs=0,
            input_addend=None,
            stream=None,
        ):
            launched.append((key, peer_addr, shard_packs, input_addend is not None))
            out.copy_(residual)
            post_out.fill_(1.0)
            comb_out.fill_(0.25)
            y.copy_(x if input_addend is None else (x + input_addend))

        return runner

    _install_mock_nonlagged_mhc_public_api(
        monkeypatch,
        supports_fn=lambda dev, tok, hid, dt, ws: True,
        compile_fn=fake_compile,
    )

    from hyperflare_recipes.components import mhc_overlap

    finalizers = []
    monkeypatch.setattr(
        mhc_overlap,
        "register_finalizer",
        lambda session, cb, **kw: finalizers.append(cb),
    )
    session = SimpleNamespace(register_finalizer=finalizers.append)
    rt = _MockPCIeAllReduceRuntime(world_size=2, rank=0)
    tokens, hidden = 4, 4096
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    addend = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    res = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16)
    pp = torch.rand(tokens, 4, dtype=torch.float32)
    pc = torch.rand(tokens, 4, 4, dtype=torch.float32)
    weights = _make_weights(hidden)

    op = PreparedFusedNonLaggedMhcAllReduce(
        (x, res, pp, pc),
        weights,
        runtime=rt,
        session=session,
        rms_eps=1e-6,
        hc_eps=2e-6,
        sinkhorn_iters=20,
        norm_eps=1e-5,
        has_addend=True,
        release_dependents=True,
    )
    # Unfinalized launch fails explicitly instead of compiling during execution.
    with pytest.raises(RuntimeError, match="missing precompiled runner"):
        op(x, res, pp, pc, input_addend=addend)

    for fn_cb in finalizers:
        fn_cb()
    assert compiled_variants == [(True, False, 0), (True, True, 0), (True, True, 1)]
    expected_pos = (0, hidden, 2, 0, tokens, 1e-6, 2e-6, 1e-5, 20, torch.bfloat16)
    assert compiled_calls == [
        (
            expected_pos,
            {
                "has_allreduce": True,
                "has_addend": True,
                "device_slot_selection": False,
                "slot_bias": 0,
                "release_dependents": True,
            },
        ),
        (
            expected_pos,
            {
                "has_allreduce": True,
                "has_addend": True,
                "device_slot_selection": True,
                "slot_bias": 0,
                "release_dependents": True,
            },
        ),
        (
            expected_pos,
            {
                "has_allreduce": True,
                "has_addend": True,
                "device_slot_selection": True,
                "slot_bias": 1,
                "release_dependents": True,
            },
        ),
    ]

    # Verify FX tracing emits the custom op and contains zero float8_e8m0fnu tensors.
    gm = make_fx(lambda a, b, r, p, c: op(a, r, p, c, input_addend=b))(
        x, addend, res, pp, pc
    )
    op_targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
    assert any("nonlagged_mhc_allreduce_post_pre" in t for t in op_targets)
    for node in gm.graph.nodes:
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            assert val.dtype != getattr(torch, "float8_e8m0fnu", None)

    # Verify live launch alternates eager Lamport slots and enforces addend and token-count contracts.
    launched.clear()
    rt.channel._state.device_slot_selection = False
    rt.channel._state.eager_slot = 0
    out, post_out, comb_out, y = op(x, res, pp, pc, input_addend=addend)
    out2, _, _, _ = op(x, res, pp, pc, input_addend=addend)
    assert len(launched) == 2
    assert launched[0] == (
        (True, False, 0),
        rt.channel._state.eager_tables[0],
        262144,
        True,
    )
    assert launched[1] == (
        (True, False, 0),
        rt.channel._state.eager_tables[1],
        262144,
        True,
    )
    assert torch.equal(out, res)
    assert torch.equal(out2, res)
    assert torch.equal(y, x + addend)

    # Verify both capture-phase device-slot variants launch without extra compilation.
    launched.clear()
    rt.channel._state.device_slot_selection = True
    rt.channel._state.slot_bias = 0
    op(x, res, pp, pc, input_addend=addend)
    rt.channel._state.slot_bias = 1
    op(x, res, pp, pc, input_addend=addend)
    assert launched == [
        ((True, True, 0), rt.channel._state.eager_tables[0], 262144, True),
        ((True, True, 1), rt.channel._state.eager_tables[0], 262144, True),
    ]
    assert compiled_variants == [(True, False, 0), (True, True, 0), (True, True, 1)]

    with pytest.raises(ValueError, match="requires input_addend"):
        op(x, res, pp, pc)
    with pytest.raises(ValueError, match="requires tokens == 4"):
        op(x[:2], res[:2], pp[:2], pc[:2], input_addend=addend[:2])

    # Verify _launch validates mutated output/workspace buffers fail-closed.
    good_partials = torch.empty((4, op.partial_cols, op.splits), dtype=torch.float32)
    good_out = torch.empty((4, 4, hidden), dtype=torch.bfloat16)
    good_post = torch.empty((4, 4), dtype=torch.float32)
    good_comb = torch.empty((4, 4, 4), dtype=torch.float32)
    good_y = torch.empty((4, hidden), dtype=torch.bfloat16)
    for bad_name, bad_args in (
        (
            "partials",
            (
                torch.empty((4, op.partial_cols, op.splits), dtype=torch.bfloat16),
                good_out,
                good_post,
                good_comb,
                good_y,
            ),
        ),
        (
            "out",
            (
                good_partials,
                torch.empty((2, 4, hidden), dtype=torch.bfloat16),
                good_post,
                good_comb,
                good_y,
            ),
        ),
        (
            "post_out",
            (
                good_partials,
                good_out,
                torch.empty((4, 4), dtype=torch.bfloat16),
                good_comb,
                good_y,
            ),
        ),
        (
            "comb_out",
            (
                good_partials,
                good_out,
                good_post,
                torch.empty((4, 2, 4), dtype=torch.float32),
                good_y,
            ),
        ),
        (
            "y",
            (
                good_partials,
                good_out,
                good_post,
                good_comb,
                torch.empty((4, hidden), dtype=torch.float32),
            ),
        ),
    ):
        with pytest.raises(ValueError, match=bad_name):
            op._launch(
                x,
                addend,
                res,
                pp,
                pc,
                weights.fn,
                weights.scale,
                weights.base,
                weights.norm,
                *bad_args,
            )

    for bad_iters in (0, -1, True):
        with pytest.raises(ValueError, match="sinkhorn_iters"):
            PreparedFusedNonLaggedMhcAllReduce(
                (x, res, pp, pc),
                weights,
                runtime=rt,
                session=session,
                rms_eps=1e-6,
                hc_eps=1e-6,
                sinkhorn_iters=bad_iters,
                norm_eps=1e-6,
                has_addend=True,
            )


def test_link_fused_nonlagged_mhc_layers_boundaries():
    rt0 = _MockPCIeAllReduceRuntime(world_size=2)
    rt1 = _MockPCIeAllReduceRuntime(world_size=2)

    def mk(
        *,
        carry: bool,
        post=None,
        pipelined: bool = False,
        attn_rt=rt0,
        fused_rt=rt0,
    ):
        return SimpleNamespace(
            pipelined=pipelined,
            post=post,
            has_carry=carry,
            fused_mhc_runtime=fused_rt,
            attn_fused_mhc=SimpleNamespace(runtime=attn_rt)
            if attn_rt is not None
            else None,
            defer_mlp_reduce=False,
        )

    layers = [
        mk(carry=False, attn_rt=None, fused_rt=rt0),  # L0 -> L1 linked
        mk(carry=True, attn_rt=rt0, fused_rt=rt0),  # L1 -> L2 blocked by pipelined L2
        mk(
            carry=True, pipelined=True, attn_rt=rt0, fused_rt=rt0
        ),  # L2 -> L3 blocked by pipelined L2
        mk(
            carry=True, attn_rt=rt0, fused_rt=rt0
        ),  # L3 -> L4 blocked by mismatched runtime
        mk(carry=True, attn_rt=rt1, fused_rt=rt1),  # L4 -> L5 linked
        mk(carry=True, post=object(), attn_rt=rt1, fused_rt=rt1),  # L5 has post
    ]
    link_fused_nonlagged_mhc_layers(layers)
    assert [layer.defer_mlp_reduce for layer in layers] == [
        True,
        False,
        False,
        False,
        True,
        False,
    ]

    # Omitted mlp_reduce on an unlinked interior layer or the final layer fails closed.
    bad_interior = [
        SimpleNamespace(
            pipelined=False,
            post=None,
            fused_mhc_runtime=rt1,
            mlp_reduce=None,
            defer_mlp_reduce=False,
        ),
        mk(carry=True, attn_rt=None, fused_rt=rt1),
    ]
    with pytest.raises(
        RuntimeError, match="without a following fused non-lagged mHC layer"
    ):
        link_fused_nonlagged_mhc_layers(bad_interior)

    bad_final = [
        mk(carry=False, attn_rt=None, fused_rt=rt1),
        SimpleNamespace(
            pipelined=False,
            post=None,
            fused_mhc_runtime=rt1,
            attn_fused_mhc=SimpleNamespace(runtime=rt1),
            has_carry=True,
            mlp_reduce=None,
            defer_mlp_reduce=False,
        ),
    ]
    with pytest.raises(
        RuntimeError, match="final serial decode layer omitted mlp_reduce"
    ):
        link_fused_nonlagged_mhc_layers(bad_final)


def test_prepared_glm_layer_multi_layer_nonlagged_wiring_and_fx(monkeypatch):
    from b12x import preparation as compile_plan
    from b12x.norm import mhc as _mhc_public
    from hyperflare_recipes.components import mhc_overlap
    from hyperflare_recipes.components.mhc_overlap import fused_nonlagged_mhc_deferrable
    from hyperflare_recipes.recipes.glm53 import decoder as glm_decoder
    from hyperflare_recipes.recipes.glm53.weights import MoEWeights

    monkeypatch.setattr(
        _mhc_public, "oneshot_channel_sentinel_params", _mock_sentinel_params
    )
    load_count = [0]
    monkeypatch.setattr(
        compile_plan,
        "load_programs",
        lambda runner: load_count.__setitem__(0, load_count[0] + 1),
    )

    launch_log = []

    compile_count = [0]

    def fake_compile(*args, **kwargs):
        compile_count[0] += 1
        has_addend = kwargs["has_addend"]

        def runner(
            peer_addr,
            sig_addr,
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            scale,
            bias,
            norm_weight,
            partials,
            out,
            post_out,
            comb_out,
            y,
            *,
            shard_packs,
            payload_ready_region_packs=0,
            input_addend=None,
            stream=None,
        ):
            launch_log.append((has_addend, input_addend is not None))
            out.copy_(residual)
            post_out.fill_(1.0)
            comb_out.fill_(0.25)
            y.copy_(x if input_addend is None else (x + input_addend))

        return runner

    _install_mock_nonlagged_mhc_public_api(
        monkeypatch,
        supports_fn=lambda dev, tok, hid, dt, ws: True,
        compile_fn=fake_compile,
    )

    finalizers = []
    monkeypatch.setattr(
        mhc_overlap,
        "register_finalizer",
        lambda session, cb, **kw: finalizers.append(cb),
    )

    class _StubPreparedMHC:
        def __init__(self, inputs, weights, scratch, **kwargs):
            self.scratch = scratch
            self.functional_called = False

        def functional(self):
            self.functional_called = True

        def __call__(self, source, *carry):
            tokens, hidden = source.shape[0], source.shape[-1]
            res = (
                source.clone()
                if source.ndim == 3
                else torch.zeros((tokens, 4, hidden), dtype=source.dtype)
            )
            post = torch.ones((tokens, 4), dtype=torch.float32)
            comb = torch.full((tokens, 4, 4), 0.25, dtype=torch.float32)
            norm = source[:, 0, :].clone() if source.ndim == 3 else source.clone()
            return res, post, comb, norm

    class _StubPreparedMHCPost:
        def __init__(self, *args, **kwargs):
            self.functional_called = False

        def functional(self):
            self.functional_called = True

        def __call__(self, x, residual, post, comb):
            return residual + x.unsqueeze(1)

    class _StubPreparedKDA:
        def __init__(self, *args, **kwargs):
            self.functional_called = False

        def functional(self, *, session=None):
            self.functional_called = True

        def __call__(self, x, metadata, *, records=None, token_scale=None):
            return x * 1.5

    class _StubPreparedMLP:
        def __init__(self, *args, **kwargs):
            self.functional_called = False

        def functional(self, *, session=None):
            self.functional_called = True

        def __call__(self, x):
            return x + 1.0

    class _StubPreparedGlmMoe:
        def __init__(self, *args, **kwargs):
            self.functional_called = False
            self.schedule_combine_outputs = []

        def set_schedule_combine_output(self, session, *, combine_output: bool):
            self.schedule_combine_outputs.append(bool(combine_output))

        def functional(self, *, session=None):
            self.functional_called = True

        def __call__(self, x, *, num_valid_tokens=None, combine_output=True):
            routed = x + 2.0
            shared = x * 0.5
            return (routed + shared) if combine_output else (routed, shared)

    class _StubPreparedAllReduce:
        def __init__(self, *args, has_addend=False, **kwargs):
            self.fused_addend = bool(has_addend)
            self.single = False
            self.functional_called = False
            self.calls = []

        def functional(self, *, session=None):
            self.functional_called = True

        def __call__(self, x, *, addend=None):
            self.calls.append(addend is not None)
            return x if addend is None else (x + addend)

    monkeypatch.setattr(glm_decoder, "PreparedMHC", _StubPreparedMHC)
    monkeypatch.setattr(glm_decoder, "PreparedMHCPost", _StubPreparedMHCPost)
    monkeypatch.setattr(glm_decoder, "PreparedGlmKDA", _StubPreparedKDA)
    monkeypatch.setattr(glm_decoder, "PreparedMLP", _StubPreparedMLP)
    monkeypatch.setattr(glm_decoder, "PreparedGlmMoe", _StubPreparedGlmMoe)
    monkeypatch.setattr(glm_decoder, "PreparedAllReduce", _StubPreparedAllReduce)

    tokens, hidden = 4, 4096
    rt = _MockPCIeAllReduceRuntime(world_size=2, rank=0)
    session = SimpleNamespace(register_finalizer=finalizers.append)
    module = SimpleNamespace(
        block_type="linear_attention",
        attn_hc=SimpleNamespace(
            input_norm=SimpleNamespace(eps=1e-6),
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
        ),
        ffn_hc=SimpleNamespace(),
        input_layernorm=SimpleNamespace(variance_epsilon=1e-5),
        post_attention_layernorm=SimpleNamespace(variance_epsilon=1e-5),
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(swiglu_limit=None),
    )
    residual_weights = {
        "hc_attn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_attn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_attn_base": torch.zeros((24,), dtype=torch.float32),
        "input_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "hc_ffn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_ffn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_ffn_base": torch.zeros((24,), dtype=torch.float32),
        "post_attention_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
    }
    moe_weights = object.__new__(MoEWeights)

    scratch_dense = glm_decoder.LayerScratch.allocate(
        tokens,
        2,
        torch.device("cpu"),
        sparse=False,
        block_type="linear_attention",
        mode="decode",
    )
    scratch_moe = glm_decoder.LayerScratch.allocate(
        tokens,
        2,
        torch.device("cpu"),
        sparse=True,
        block_type="linear_attention",
        mode="decode",
    )
    source = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    output = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    workspace = SimpleNamespace(overlap=False)

    layer0 = glm_decoder.PreparedGlmLayer(
        module,
        {},
        {},
        residual_weights,
        source,
        output,
        scratch_dense,
        SimpleNamespace(),
        SimpleNamespace(),
        mode="decode",
        runtime=rt,
        coordinator=SimpleNamespace(),
        session=session,
        name="layer0",
        workspace=workspace,
        defer_post=True,
        next_can_fuse_attn=True,
    )
    layer1 = glm_decoder.PreparedGlmLayer(
        module,
        {},
        moe_weights,
        residual_weights,
        scratch_dense.mlp_output,
        output,
        scratch_moe,
        SimpleNamespace(),
        SimpleNamespace(),
        mode="decode",
        runtime=rt,
        coordinator=SimpleNamespace(),
        session=session,
        name="layer1",
        workspace=workspace,
        defer_post=True,
        carry=scratch_dense.mlp_hc,
        prev_can_defer=fused_nonlagged_mhc_deferrable(layer0, rt),
        prev_sparse=False,
        next_can_fuse_attn=True,
    )
    layer2 = glm_decoder.PreparedGlmLayer(
        module,
        {},
        moe_weights,
        residual_weights,
        scratch_moe.mlp_output,
        output,
        scratch_moe,
        SimpleNamespace(),
        SimpleNamespace(),
        mode="decode",
        runtime=rt,
        coordinator=SimpleNamespace(),
        session=session,
        name="layer2",
        workspace=workspace,
        defer_post=False,
        carry=scratch_moe.mlp_hc,
        prev_can_defer=fused_nonlagged_mhc_deferrable(layer1, rt),
        prev_sparse=True,
        next_can_fuse_attn=False,
    )

    link_fused_nonlagged_mhc_layers((layer0, layer1, layer2))
    assert [layer.defer_mlp_reduce for layer in (layer0, layer1, layer2)] == [
        True,
        True,
        False,
    ]
    assert (
        layer0.mlp_reduce is None
        and layer1.mlp_reduce is None
        and layer2.mlp_reduce is not None
    )
    assert layer0.attn_fused_mhc is None and layer0.mlp_fused_mhc is not None
    assert layer0.mlp_fused_mhc.has_addend is False
    assert (
        layer1.attn_fused_mhc is not None and layer1.attn_fused_mhc.has_addend is False
    )
    assert layer1.mlp_fused_mhc is not None and layer1.mlp_fused_mhc.has_addend is False
    assert (
        layer2.attn_fused_mhc is not None and layer2.attn_fused_mhc.has_addend is True
    )
    assert layer2.mlp_fused_mhc is not None and layer2.mlp_fused_mhc.has_addend is False
    assert layer2.post is not None
    assert layer1.mlp.schedule_combine_outputs == [False]
    assert layer2.mlp.schedule_combine_outputs == [False]
    assert all(layer.attention_reduce is None for layer in (layer0, layer1, layer2))

    for layer in (layer0, layer1, layer2):
        layer.release_outputs(session=session)
        assert layer.scratch is None and layer.output is None
        assert layer.attention.functional_called
        assert layer.mlp.functional_called
    assert layer2.post.functional_called
    for fn_cb in finalizers:
        fn_cb()
    # Five fused ops share 2 unique compile shapes (has_addend=False, True) x 3 Lamport phases = 6 compiles,
    # while load_programs must still run for every finalized phase (5 ops x 3 phases = 15 loads) including cache hits.
    assert compile_count[0] == 6
    assert load_count[0] == 15
    for fused_op in (
        layer0.mlp_fused_mhc,
        layer1.attn_fused_mhc,
        layer1.mlp_fused_mhc,
        layer2.attn_fused_mhc,
        layer2.mlp_fused_mhc,
    ):
        assert len(fused_op._runners) == 3

    def chain(x):
        out0, carry0 = layer0(x, metadata=None)
        out1, carry1 = layer1(out0, metadata=None, carry=carry0)
        out2, carry2 = layer2(out1, metadata=None, carry=carry1)
        assert carry2 is None
        return out2

    x_in = torch.ones((tokens, 4, hidden), dtype=torch.bfloat16)
    gm = make_fx(chain)(x_in)
    fused_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function"
        and "nonlagged_mhc_allreduce_post_pre" in str(n.target)
    ]
    assert len(fused_nodes) == 5

    launch_log.clear()
    layer2.mlp_reduce.calls.clear()
    y_out = chain(x_in)
    assert y_out.shape == (tokens, 4, hidden)
    assert launch_log == [
        (False, False),  # L0 attn -> L0 mlp
        (False, False),  # L0 dense MLP -> L1 attn
        (False, False),  # L1 attn -> L1 mlp
        (True, True),  # L1 MoE (routed, shared) -> L2 attn
        (False, False),  # L2 attn -> L2 mlp
    ]
    assert layer2.mlp_reduce.calls == [True]

    # Deferred fused mHC AllReduce rejects channel_token fail-closed at entry before
    # launching attn_fused_mhc/mlp_fused_mhc (preserving the Lamport channel epoch) or
    # starting async weight gather.
    gather_started = []

    class _MockWeightGather:
        async_roce = True

        def start_input_all(self, *args, **kwargs):
            gather_started.append((args, kwargs))
            return object()

    launch_log.clear()
    slot_before = rt.channel._state.eager_slot
    with pytest.raises(ValueError, match="does not support channel_token"):
        layer0(
            x_in,
            metadata=None,
            weight_gather=_MockWeightGather(),
            next_layer_index=1,
            channel_token=torch.zeros(1, dtype=torch.int32),
        )
    assert launch_log == []
    assert rt.channel._state.eager_slot == slot_before
    assert gather_started == []

    # Also verify on layer1, which holds both attn_fused_mhc and mlp_fused_mhc,
    # that attn_fused_mhc is never invoked before ValueError is raised.
    attn_fused_calls = []
    orig_layer1_attn_fused = layer1.attn_fused_mhc

    def _spy_attn_fused(*args, **kwargs):
        attn_fused_calls.append((args, kwargs))
        return orig_layer1_attn_fused(*args, **kwargs)

    layer1.attn_fused_mhc = _spy_attn_fused
    try:
        carry1_dummy = (
            torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16),
            torch.ones((tokens, 4), dtype=torch.float32),
            torch.full((tokens, 4, 4), 0.25, dtype=torch.float32),
        )
        with pytest.raises(ValueError, match="does not support channel_token"):
            layer1(
                (torch.ones((tokens, hidden), dtype=torch.bfloat16), None),
                metadata=None,
                carry=carry1_dummy,
                weight_gather=_MockWeightGather(),
                next_layer_index=2,
                channel_token=torch.zeros(1, dtype=torch.int32),
            )
    finally:
        layer1.attn_fused_mhc = orig_layer1_attn_fused
    assert attn_fused_calls == []
    assert launch_log == []
    assert rt.channel._state.eager_slot == slot_before
    assert gather_started == []

    # Calling a layer whose mlp_reduce was omitted without active deferral fails closed with RuntimeError.
    layer0.defer_mlp_reduce = False
    try:
        with pytest.raises(
            RuntimeError, match="omitted mlp_reduce declaration without active deferral"
        ):
            layer0(x_in, metadata=None)
    finally:
        layer0.defer_mlp_reduce = True


def test_prepared_fused_nonlagged_mhc_uses_active_sm_count_and_channel_hardening(
    monkeypatch,
):
    from b12x import preparation as b12x_prep
    from b12x.norm import mhc as _mhc_public
    from hyperflare_recipes.components import mhc_overlap

    monkeypatch.setattr(
        _mhc_public, "oneshot_channel_sentinel_params", _mock_sentinel_params
    )
    monkeypatch.setattr(b12x_prep, "load_programs", lambda runner: None)

    def _forbid_device_properties(*_a, **_kw):
        raise AssertionError(
            "physical torch.cuda.get_device_properties must not supply SM count"
        )

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)

    capability = [(12, 0)]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: capability[0])

    active_sms = [48]
    seen_sm_devices = []
    monkeypatch.setattr(
        b12x_prep,
        "get_active_sm_count",
        lambda dev: (seen_sm_devices.append(dev), active_sms[0])[1],
    )

    compiled_available_sms = []

    def fake_partials_shape(tokens, hidden, sm_count):
        splits = 32 if sm_count < 64 else 64
        return (int(tokens), 25, splits)

    def fake_compile(
        ordinal,
        hidden,
        world_size,
        rank,
        max_tokens,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        norm_dtype,
        *,
        has_allreduce=True,
        has_addend=False,
        device_slot_selection=True,
        slot_bias=0,
        release_dependents=False,
        available_sms=None,
    ):
        compiled_available_sms.append(available_sms)
        return lambda *args, **kwargs: None

    _install_mock_nonlagged_mhc_public_api(
        monkeypatch,
        supports_fn=lambda dev, tok, hid, dt, ws: True,
        compile_fn=fake_compile,
    )
    monkeypatch.setattr(
        _mhc_public,
        "nonlagged_ar_mhc_partials_shape",
        fake_partials_shape,
        raising=False,
    )

    finalizers = []
    monkeypatch.setattr(
        mhc_overlap,
        "register_finalizer",
        lambda sess, cb, **kw: sess.register_finalizer(cb),
    )
    session = SimpleNamespace(register_finalizer=finalizers.append)
    tokens, hidden = 4, 4096
    cuda_dev = torch.device("cuda", 0)
    rt = _MockPCIeAllReduceRuntime(world_size=2, rank=0, device=cuda_dev)

    # Capability gating enforces SM120 (12, 0) even when _ignore_token_bounds=True;
    # _ignore_token_bounds only relaxes NONLAGGED_AR_MHC_TOKEN_BOUNDS on SM120.
    capability[0] = (12, 1)
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            rt, tokens, hidden, torch.bfloat16, device=cuda_dev
        )
        is False
    )
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            rt,
            tokens,
            hidden,
            torch.bfloat16,
            device=cuda_dev,
            _ignore_token_bounds=True,
        )
        is False
    )
    capability[0] = (10, 3)
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            rt, tokens, hidden, torch.bfloat16, device=cuda_dev
        )
        is False
    )
    capability[0] = (12, 0)
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            rt, tokens, hidden, torch.bfloat16, device=cuda_dev
        )
        is True
    )
    rt_tp4 = _MockPCIeAllReduceRuntime(world_size=4, rank=0, device=cuda_dev)
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            rt_tp4, 8, hidden, torch.bfloat16, device=cuda_dev
        )
        is False
    )
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            rt_tp4,
            8,
            hidden,
            torch.bfloat16,
            device=cuda_dev,
            _ignore_token_bounds=True,
        )
        is True
    )
    # Non-positive active SM count or split count returns False cleanly from fits().
    active_sms[0] = 0
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            rt, tokens, hidden, torch.bfloat16, device=cuda_dev
        )
        is False
    )
    active_sms[0] = 48
    with monkeypatch.context() as mp:
        mp.setattr(
            _mhc_public,
            "nonlagged_ar_mhc_partials_shape",
            lambda t, h, sm_count: (0, 25, 0),
            raising=False,
        )
        assert (
            fused_nonlagged_mhc_allreduce_fits(
                rt, tokens, hidden, torch.bfloat16, device=cuda_dev
            )
            is False
        )

    x = torch.empty((tokens, hidden), dtype=torch.bfloat16, device="meta")
    res = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device="meta")
    pp = torch.empty((tokens, 4), dtype=torch.float32, device="meta")
    pc = torch.empty((tokens, 4, 4), dtype=torch.float32, device="meta")
    weights = _make_weights(hidden)

    # Stub residual.device to cuda:0 without touching any GPU.
    class _FakeCudaTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype
            self.ndim = len(shape)
            self.device = cuda_dev

    seen_sm_devices.clear()
    op_48 = PreparedFusedNonLaggedMhcAllReduce(
        (
            _FakeCudaTensor(x.shape, x.dtype),
            _FakeCudaTensor(res.shape, res.dtype),
            _FakeCudaTensor(pp.shape, pp.dtype),
            _FakeCudaTensor(pc.shape, pc.dtype),
        ),
        weights,
        runtime=rt,
        session=session,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-5,
    )
    assert seen_sm_devices and all(d == cuda_dev for d in seen_sm_devices)
    assert op_48.partial_cols == 25
    assert op_48.splits == 32
    assert op_48._active_sm_count == 48

    active_sms[0] = 128
    op_128 = PreparedFusedNonLaggedMhcAllReduce(
        (
            _FakeCudaTensor(x.shape, x.dtype),
            _FakeCudaTensor(res.shape, res.dtype),
            _FakeCudaTensor(pp.shape, pp.dtype),
            _FakeCudaTensor(pc.shape, pc.dtype),
        ),
        weights,
        runtime=rt,
        session=session,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-5,
    )
    assert op_128.splits == 64
    assert op_128._active_sm_count == 128

    for cb in finalizers:
        cb()
    # Different active SM budgets on the same ordinal must not alias in _NONLAGGED_MHC_RUNNERS.
    assert compiled_available_sms == [48, 48, 48, 128, 128, 128]
    assert len(_NONLAGGED_MHC_RUNNERS) == 6

    # Channel mismatch and incomplete phases fail closed before advancing eager_slot.
    rt_cpu = _MockPCIeAllReduceRuntime(world_size=2, rank=0)
    finalizers_cpu = []
    session_cpu = SimpleNamespace(register_finalizer=finalizers_cpu.append)
    x_cpu = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    res_cpu = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16)
    pp_cpu = torch.rand(tokens, 4, dtype=torch.float32)
    pc_cpu = torch.rand(tokens, 4, 4, dtype=torch.float32)
    op_cpu = PreparedFusedNonLaggedMhcAllReduce(
        (x_cpu, res_cpu, pp_cpu, pc_cpu),
        weights,
        runtime=rt_cpu,
        session=session_cpu,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-5,
    )
    rt_cpu.channel._state.eager_slot = 0
    with pytest.raises(RuntimeError, match="missing precompiled runner"):
        op_cpu(x_cpu, res_cpu, pp_cpu, pc_cpu)
    assert rt_cpu.channel._state.eager_slot == 0

    for cb in finalizers_cpu:
        cb()
    # Dropping one capture phase fails closed without advancing eager_slot.
    saved_phase = op_cpu._runners.pop((True, 1))
    with pytest.raises(RuntimeError, match="missing precompiled runner"):
        op_cpu(x_cpu, res_cpu, pp_cpu, pc_cpu)
    assert rt_cpu.channel._state.eager_slot == 0
    op_cpu._runners[(True, 1)] = saved_phase

    # Mismatched channel rank fails closed without advancing eager_slot.
    rt_cpu.channel.rank = 1
    with pytest.raises(ValueError, match="channel does not match"):
        op_cpu(x_cpu, res_cpu, pp_cpu, pc_cpu)
    assert rt_cpu.channel._state.eager_slot == 0


def test_prepared_glm_layer_steering_interaction_with_fused_nonlagged_mhc(monkeypatch):
    from b12x import preparation as compile_plan
    from b12x.norm import mhc as _mhc_public
    from hyperflare_recipes.components import mhc_overlap
    from hyperflare_recipes.components.mhc import MHCScratch
    from hyperflare_recipes.components.mhc_overlap import fused_nonlagged_mhc_deferrable
    from hyperflare_recipes.recipes.glm53 import decoder as glm_decoder
    from hyperflare_recipes.recipes.glm53.steering import LayerSteering

    monkeypatch.setattr(
        _mhc_public, "oneshot_channel_sentinel_params", _mock_sentinel_params
    )
    monkeypatch.setattr(compile_plan, "load_programs", lambda runner: None)

    def fake_compile(*args, **kwargs):
        def runner(
            peer_addr,
            sig_addr,
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            scale,
            bias,
            norm_weight,
            partials,
            out,
            post_out,
            comb_out,
            y,
            *,
            shard_packs,
            payload_ready_region_packs=0,
            input_addend=None,
            stream=None,
        ):
            out.copy_(residual)
            post_out.fill_(1.0)
            comb_out.fill_(0.25)
            y.copy_(x if input_addend is None else (x + input_addend))

        return runner

    _install_mock_nonlagged_mhc_public_api(
        monkeypatch,
        supports_fn=lambda dev, tok, hid, dt, ws: True,
        compile_fn=fake_compile,
    )

    finalizers = []
    monkeypatch.setattr(
        mhc_overlap,
        "register_finalizer",
        lambda session, cb, **kw: finalizers.append(cb),
    )

    seen_scales = []

    class _StubMHC:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, source, *carry):
            tokens = source.shape[0]
            res = source.clone() if source.ndim == 3 else carry[0].clone()
            post = torch.ones((tokens, 4), dtype=torch.float32)
            comb = torch.full((tokens, 4, 4), 0.25, dtype=torch.float32)
            norm = source[:, 0, :].clone() if source.ndim == 3 else source.clone()
            return res, post, comb, norm

    class _StubKDA:
        def __init__(self, *args, **kwargs):
            self.steering = kwargs.get("steering")

        def functional(self, *, session=None):
            return self

        def __call__(self, x, metadata, *, records=None, token_scale=None):
            seen_scales.append(token_scale)
            return x.clone()

    class _StubMLP:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session=None):
            return self

        def __call__(self, x):
            return x.clone()

    class _StubAR:
        def __init__(self, *args, **kwargs):
            self.fused_addend = False
            self.single = False

        def functional(self, *, session=None):
            return self

        def __call__(self, x, *, addend=None):
            return x if addend is None else (x + addend)

    monkeypatch.setattr(glm_decoder, "PreparedMHC", _StubMHC)
    monkeypatch.setattr(
        glm_decoder,
        "PreparedMHCPost",
        lambda *a, **kw: SimpleNamespace(functional=lambda: None),
    )
    monkeypatch.setattr(glm_decoder, "PreparedGlmKDA", _StubKDA)
    monkeypatch.setattr(glm_decoder, "PreparedMLP", _StubMLP)
    monkeypatch.setattr(glm_decoder, "PreparedAllReduce", _StubAR)

    tokens, hidden = 4, 4096
    rt = _MockPCIeAllReduceRuntime(world_size=2, rank=0)
    session = SimpleNamespace(register_finalizer=finalizers.append)
    module = SimpleNamespace(
        block_type="linear_attention",
        attn_hc=SimpleNamespace(
            input_norm=SimpleNamespace(eps=1e-6),
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
        ),
        ffn_hc=SimpleNamespace(),
        input_layernorm=SimpleNamespace(variance_epsilon=1e-5),
        post_attention_layernorm=SimpleNamespace(variance_epsilon=1e-5),
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(swiglu_limit=None),
    )
    residual_weights = {
        "hc_attn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_attn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_attn_base": torch.zeros((24,), dtype=torch.float32),
        "input_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "hc_ffn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_ffn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_ffn_base": torch.zeros((24,), dtype=torch.float32),
        "post_attention_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
    }
    scratch = glm_decoder.LayerScratch.allocate(
        tokens,
        2,
        torch.device("cpu"),
        sparse=False,
        block_type="linear_attention",
        mode="decode",
    )
    carry = MHCScratch.allocate(tokens, hidden, torch.device("cpu"))
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    output = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    basis = torch.zeros((1, hidden), dtype=torch.float32)
    basis[0, 0] = 1.0
    post_steering = LayerSteering(strength=1.0, basis=basis, read_site="post_o_proj")
    pre_steering = LayerSteering(
        strength=1.0, basis=basis, read_basis=basis, read_site="pre_o_proj"
    )

    # post_o_proj steering keeps attention_reduce + steer_attention + mlp_hc + mlp_reduce standalone,
    # while still allowing attn_fused_mhc for the previous layer's deferred MLP reduction.
    post_layer = glm_decoder.PreparedGlmLayer(
        module,
        {},
        {},
        residual_weights,
        source,
        output,
        scratch,
        SimpleNamespace(),
        SimpleNamespace(),
        mode="decode",
        runtime=rt,
        coordinator=SimpleNamespace(),
        session=session,
        name="post_steered",
        workspace=SimpleNamespace(overlap=False),
        carry=carry,
        defer_post=True,
        steering=post_steering,
        prev_can_defer=True,
        next_can_fuse_attn=True,
    )
    assert post_layer.attn_fused_mhc is not None
    assert post_layer.mlp_fused_mhc is None
    assert post_layer.attention_reduce is not None
    assert post_layer.mlp_hc is not None
    assert post_layer.mlp_reduce is not None
    assert fused_nonlagged_mhc_deferrable(post_layer, rt) is False

    # pre_o_proj steering subtracts inside attention before reduction, so mlp_fused_mhc activates.
    pre_layer = glm_decoder.PreparedGlmLayer(
        module,
        {},
        {},
        residual_weights,
        source,
        output,
        scratch,
        SimpleNamespace(),
        SimpleNamespace(),
        mode="decode",
        runtime=rt,
        coordinator=SimpleNamespace(),
        session=session,
        name="pre_steered",
        workspace=SimpleNamespace(overlap=False),
        carry=carry,
        defer_post=True,
        steering=pre_steering,
        prev_can_defer=True,
        next_can_fuse_attn=True,
    )
    assert pre_layer.attn_fused_mhc is not None
    assert pre_layer.mlp_fused_mhc is not None
    assert pre_layer.attention_reduce is None
    assert pre_layer.mlp_reduce is None
    assert fused_nonlagged_mhc_deferrable(pre_layer, rt) is True

    for cb in finalizers:
        cb()

    token_scale = torch.full((tokens, 1), 0.5, dtype=torch.float32)
    carry_in = (
        torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16),
        torch.ones((tokens, 4), dtype=torch.float32),
        torch.full((tokens, 4, 4), 0.25, dtype=torch.float32),
    )
    pre_layer.defer_mlp_reduce = True
    out_pre, _ = pre_layer(
        (torch.ones((tokens, hidden), dtype=torch.bfloat16), None),
        metadata=None,
        carry=carry_in,
        token_scale=token_scale,
    )
    assert isinstance(out_pre, tuple) and len(out_pre) == 2
    assert seen_scales[-1] is token_scale

    # Mutating a fused layer to post_o_proj steering after construction fails closed at call time.
    pre_layer.steering = post_steering
    with pytest.raises(RuntimeError, match="does not support post_o_proj steering"):
        pre_layer(
            (torch.ones((tokens, hidden), dtype=torch.bfloat16), None),
            metadata=None,
            carry=carry_in,
            token_scale=token_scale,
        )


def _tp2_real_nonlagged_worker(
    rank: int, world: int, rendezvous: str, tokens: int, has_addend: bool
):
    from datetime import timedelta

    import torch.distributed as dist

    from hyperflare_recipes.components.collectives import (
        PreparedAllReduce,
        create_all_reduce_runtime,
    )
    from hyperflare_recipes.components.mhc import MHCScratch, PreparedMHC
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=3),
    )
    group = dist.group.WORLD
    coordinator = CollectivePreparation(group)
    hidden = 4096
    runtime = create_all_reduce_runtime(
        group, device, max_tokens=tokens, hidden_size=hidden
    )
    graph = torch.cuda.CUDAGraph()
    try:
        assert fused_nonlagged_mhc_allreduce_fits(
            runtime, tokens, hidden, torch.bfloat16, device=device
        )

        gen_shared = torch.Generator(device="cpu").manual_seed(1770)
        weights = MHCWeights(
            fn=(
                torch.randn((24, 4 * hidden), generator=gen_shared, dtype=torch.float32)
                * 0.02
            ).to(device),
            scale=torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device),
            base=(
                torch.randn((24,), generator=gen_shared, dtype=torch.float32) * 0.05
            ).to(device),
            norm=(
                torch.randn((hidden,), generator=gen_shared, dtype=torch.bfloat16) * 0.1
                + 1.0
            )
            .to(device)
            .contiguous(),
        )
        residual = (
            torch.randn((tokens, 4, hidden), generator=gen_shared, dtype=torch.bfloat16)
            * 0.25
        ).to(device)
        prev_post = torch.softmax(
            torch.randn((tokens, 4), generator=gen_shared, dtype=torch.float32), dim=-1
        ).to(device)
        prev_comb = torch.softmax(
            torch.randn((tokens, 4, 4), generator=gen_shared, dtype=torch.float32),
            dim=-1,
        ).to(device)
        gen_rank = torch.Generator(device="cpu").manual_seed(1771 + rank)
        addend = (
            (
                torch.randn((tokens, hidden), generator=gen_rank, dtype=torch.bfloat16)
                * 0.15
            ).to(device)
            if has_addend
            else None
        )
        x_part = (
            torch.randn((tokens, hidden), generator=gen_rank, dtype=torch.bfloat16)
            * 0.2
        ).to(device)

        mhc_scratch = MHCScratch.allocate(tokens, hidden, device)
        ar_out = torch.empty_like(x_part)
        arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device,
            checkpoint="nonlagged-mhc-tp2-parity",
            workload_schema="nonlagged-mhc-tp2-v1",
            numerical_policy="default",
            coordinator=coordinator,
        ) as session:
            session.register_scratch(arena)
            fused = PreparedFusedNonLaggedMhcAllReduce(
                (x_part, residual, prev_post, prev_comb),
                weights,
                runtime=runtime,
                session=session,
                rms_eps=1e-6,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_eps=1e-5,
                has_addend=has_addend,
                release_dependents=True,
            )
            fused.functional(session=session)
            unfused_ar = PreparedAllReduce(
                x_part,
                ar_out,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name="ref.ar",
                has_addend=has_addend,
            )
            unfused_mhc = PreparedMHC(
                (ar_out, residual, prev_post, prev_comb),
                weights,
                mhc_scratch,
                session=session,
                name="ref.mhc",
                workspace=arena,
                rms_eps=1e-6,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_eps=1e-5,
            )
            unfused_ar.functional(session=session)
            unfused_mhc.functional()
            session.tune()
            arena.release_preparation()

            out_res = torch.empty_like(residual)
            out_post = torch.empty_like(prev_post)
            out_comb = torch.empty_like(prev_comb)
            out_y = torch.empty_like(x_part)

            def run_fused():
                r, p, c, y = fused(
                    x_part, residual, prev_post, prev_comb, input_addend=addend
                )
                out_res.copy_(r)
                out_post.copy_(p)
                out_comb.copy_(c)
                out_y.copy_(y)

            def run_fused_two_steps():
                r1, p1, c1, y1 = fused(
                    x_part, residual, prev_post, prev_comb, input_addend=addend
                )
                r2, p2, c2, y2 = fused(y1, r1, p1, c1, input_addend=addend)
                out_res.copy_(r2)
                out_post.copy_(p2)
                out_comb.copy_(c2)
                out_y.copy_(y2)

            def run_unfused():
                reduced = (
                    unfused_ar(x_part, addend=addend)
                    if has_addend
                    else unfused_ar(x_part)
                )
                return unfused_mhc(reduced, residual, prev_post, prev_comb)

            def run_unfused_two_steps():
                red1 = (
                    unfused_ar(x_part, addend=addend)
                    if has_addend
                    else unfused_ar(x_part)
                )
                r1, p1, c1, y1 = unfused_mhc(red1, residual, prev_post, prev_comb)
                red2 = unfused_ar(y1, addend=addend) if has_addend else unfused_ar(y1)
                return unfused_mhc(red2, r1, p1, c1)

            ref_res, ref_post, ref_comb, ref_y = run_unfused()
            ref2_res, ref2_post, ref2_comb, ref2_y = run_unfused_two_steps()
            torch.cuda.synchronize(device)

            # Eager parity across 4 steps (exercising both Lamport slots twice).
            for _ in range(4):
                run_fused()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_res, ref_res, rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(out_post, ref_post, rtol=1e-3, atol=1e-3)
                torch.testing.assert_close(out_comb, ref_comb, rtol=1e-3, atol=1e-3)
                torch.testing.assert_close(out_y, ref_y, rtol=3e-2, atol=3e-2)

            # Capture 2 chained fused calls so both (device_slot_selection=True, slot_bias=0)
            # and (device_slot_selection=True, slot_bias=1) precompiled runners execute on TP2/TP4.
            compiled = compile_forward(run_fused_two_steps)
            compiled()
            torch.cuda.synchronize(device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with (
                runtime.capture(stream=stream),
                session.capture(),
                torch.cuda.graph(graph, stream=stream),
            ):
                compiled()
            torch.cuda.synchronize(device)
            session.freeze()

            # Captured CUDA graph parity and cross-rank bitwise agreement across 4 replays.
            for _ in range(4):
                out_res.zero_()
                out_post.zero_()
                out_comb.zero_()
                out_y.zero_()
                dist.barrier(group=group)
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_res, ref2_res, rtol=3e-2, atol=3e-2)
                torch.testing.assert_close(out_post, ref2_post, rtol=2e-3, atol=2e-3)
                torch.testing.assert_close(out_comb, ref2_comb, rtol=2e-3, atol=2e-3)
                torch.testing.assert_close(out_y, ref2_y, rtol=4e-2, atol=4e-2)
                gathered_res = [None] * world
                gathered_y = [None] * world
                dist.all_gather_object(gathered_res, out_res.cpu(), group=group)
                dist.all_gather_object(gathered_y, out_y.cpu(), group=group)
                for other_res, other_y in zip(gathered_res, gathered_y, strict=True):
                    torch.testing.assert_close(other_res, out_res.cpu(), rtol=0, atol=0)
                    torch.testing.assert_close(other_y, out_y.cpu(), rtol=0, atol=0)
            graph.reset()
    finally:
        graph.reset()
        runtime.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("tokens", [1, 4, 16, 64])
@pytest.mark.parametrize("has_addend", [False, True])
def test_fused_nonlagged_mhc_allreduce_tp2_cuda_parity_and_graph(
    tokens, has_addend, tmp_path
):
    import os
    import torch.multiprocessing as mp

    if os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_TP_CUDA_TESTS=1 and >=2 SM120 CUDA devices")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires >=2 CUDA devices")
    try:
        from b12x.norm import mhc as _mhc_public
    except Exception:
        pytest.skip("b12x.norm.mhc unavailable")
    supports_fn = getattr(_mhc_public, "supports_nonlagged_allreduce_mhc", None)
    if supports_fn is None or not supports_fn(
        torch.device("cuda", 0), tokens, 4096, torch.bfloat16, 2
    ):
        pytest.skip(
            "non-lagged fused mHC AllReduce kernel unavailable in current b12x build"
        )
    mp.spawn(
        _tp2_real_nonlagged_worker,
        args=(
            2,
            (tmp_path / f"rdv_{tokens}_{int(has_addend)}").as_uri(),
            tokens,
            has_addend,
        ),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("tokens", [1, 4])
@pytest.mark.parametrize("has_addend", [False, True])
def test_fused_nonlagged_mhc_allreduce_tp4_cuda_parity_and_graph(
    tokens, has_addend, tmp_path
):
    import os
    import torch.multiprocessing as mp

    if os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_TP_CUDA_TESTS=1 and >=4 SM120 CUDA devices")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        pytest.skip("requires >=4 CUDA devices")
    try:
        from b12x.norm import mhc as _mhc_public
    except Exception:
        pytest.skip("b12x.norm.mhc unavailable")
    supports_fn = getattr(_mhc_public, "supports_nonlagged_allreduce_mhc", None)
    if supports_fn is None or not supports_fn(
        torch.device("cuda", 0), tokens, 4096, torch.bfloat16, 4
    ):
        pytest.skip(
            "non-lagged fused mHC AllReduce kernel unavailable in current b12x build"
        )
    mp.spawn(
        _tp2_real_nonlagged_worker,
        args=(
            4,
            (tmp_path / f"rdv_tp4_{tokens}_{int(has_addend)}").as_uri(),
            tokens,
            has_addend,
        ),
        nprocs=4,
        join=True,
    )


def _make_synthetic_moe_cls():
    from hyperflare_recipes.recipes.glm53.moe import PreparedGlmMoe

    class _SyntheticMoE(PreparedGlmMoe):
        def __init__(self, routed_scale: torch.Tensor, shared_scale: torch.Tensor):
            self._routed_scale = routed_scale
            self._shared_scale = shared_scale
            self._trial_combine_output = True
            self._schedule_handle = None
            self._schedule_base_sig = None

        def functional(self, **kwargs):
            return self

        def __call__(self, source, *, num_valid_tokens=None, combine_output=True):
            routed = (source * self._routed_scale).contiguous()
            shared = (source * self._shared_scale).contiguous()
            if not combine_output:
                return routed, shared
            return torch.add(routed, shared)

    return _SyntheticMoE


def test_synthetic_moe_inherits_real_set_schedule_combine_output(monkeypatch):
    from b12x import preparation as compile_plan
    from b12x.norm import mhc as _mhc_public
    from hyperflare_recipes.components import mhc_overlap
    from hyperflare_recipes.recipes.glm53 import decoder as glm_decoder
    from hyperflare_recipes.recipes.glm53.weights import MoEWeights

    _SyntheticMoE = _make_synthetic_moe_cls()
    tokens, hidden = 4, 4096
    synth_direct = _SyntheticMoE(
        torch.ones((1, hidden), dtype=torch.bfloat16),
        torch.ones((1, hidden), dtype=torch.bfloat16),
    )
    assert synth_direct._trial_combine_output is True
    synth_direct.set_schedule_combine_output(SimpleNamespace(), combine_output=False)
    assert synth_direct._trial_combine_output is False

    # Exercise PreparedGlmLayer._init_serial with real PreparedGlmMoe.set_schedule_combine_output.
    monkeypatch.setattr(
        _mhc_public, "oneshot_channel_sentinel_params", _mock_sentinel_params
    )
    monkeypatch.setattr(compile_plan, "load_programs", lambda runner: None)
    _install_mock_nonlagged_mhc_public_api(
        monkeypatch, supports_fn=lambda dev, tok, hid, dt, ws: True
    )
    monkeypatch.setattr(mhc_overlap, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(glm_decoder, "PreparedMHC", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        glm_decoder, "PreparedMHCPost", lambda *a, **kw: SimpleNamespace()
    )
    monkeypatch.setattr(
        glm_decoder, "PreparedGlmKDA", lambda *a, **kw: SimpleNamespace()
    )
    monkeypatch.setattr(
        glm_decoder,
        "PreparedAllReduce",
        lambda *a, has_addend=False, **kw: SimpleNamespace(
            fused_addend=bool(has_addend)
        ),
    )

    class _Factory(_SyntheticMoE):
        def __init__(self, *args, **kwargs):
            super().__init__(
                torch.ones((1, hidden), dtype=torch.bfloat16),
                torch.ones((1, hidden), dtype=torch.bfloat16),
            )

    monkeypatch.setattr(glm_decoder, "PreparedGlmMoe", _Factory)

    rt = _MockPCIeAllReduceRuntime(world_size=2, rank=0)
    module = SimpleNamespace(
        block_type="linear_attention",
        attn_hc=SimpleNamespace(
            input_norm=SimpleNamespace(eps=1e-6),
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
        ),
        ffn_hc=SimpleNamespace(),
        input_layernorm=SimpleNamespace(variance_epsilon=1e-5),
        post_attention_layernorm=SimpleNamespace(variance_epsilon=1e-5),
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(swiglu_limit=None),
    )
    residual_weights = {
        "hc_attn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_attn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_attn_base": torch.zeros((24,), dtype=torch.float32),
        "input_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "hc_ffn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_ffn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_ffn_base": torch.zeros((24,), dtype=torch.float32),
        "post_attention_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
    }
    scratch = glm_decoder.LayerScratch.allocate(
        tokens,
        2,
        torch.device("cpu"),
        sparse=True,
        block_type="linear_attention",
        mode="decode",
    )
    layer = glm_decoder.PreparedGlmLayer(
        module,
        {},
        object.__new__(MoEWeights),
        residual_weights,
        torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16),
        scratch,
        SimpleNamespace(),
        SimpleNamespace(),
        mode="decode",
        runtime=rt,
        coordinator=SimpleNamespace(),
        session=SimpleNamespace(),
        name="synth_moe_layer",
        workspace=SimpleNamespace(overlap=False),
        defer_post=True,
        next_can_fuse_attn=True,
    )
    assert layer.mlp_reduce is None
    assert layer.mlp._trial_combine_output is False


def _multilayer_dense_to_moe_worker(
    rank: int, world: int, rendezvous: str, tokens: int
):
    from datetime import timedelta

    import torch.distributed as dist

    from hyperflare_recipes.components.collectives import create_all_reduce_runtime
    from hyperflare_recipes.recipes.glm53 import decoder as glm_decoder
    from hyperflare_recipes.recipes.glm53.decoder import PreparedGlmLayer
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=3),
    )
    group = dist.group.WORLD
    coordinator = CollectivePreparation(group)
    hidden = 4096
    runtime = create_all_reduce_runtime(
        group, device, max_tokens=tokens, hidden_size=hidden
    )
    graph = torch.cuda.CUDAGraph()
    try:
        assert fused_nonlagged_mhc_allreduce_fits(
            runtime, tokens, hidden, torch.bfloat16, device=device
        )

        class _SyntheticAttention:
            def __init__(self, scale_vec: torch.Tensor):
                self._scale = scale_vec

            def functional(self, **kwargs):
                return self

            def __call__(self, x, metadata, *, records=None, token_scale=None):
                return (x * self._scale).contiguous()

        class _SyntheticDenseMLP:
            def __init__(self, scale_vec: torch.Tensor):
                self._scale = scale_vec

            def functional(self, **kwargs):
                return self

            def __call__(self, x):
                return (x * self._scale).contiguous()

        _SyntheticMoE = _make_synthetic_moe_cls()

        def _make_module():
            return SimpleNamespace(
                block_type="linear_attention",
                attn_hc=SimpleNamespace(
                    input_norm=SimpleNamespace(eps=1e-6),
                    hc_eps=1e-6,
                    hc_sinkhorn_iters=20,
                ),
                ffn_hc=SimpleNamespace(),
                input_layernorm=SimpleNamespace(variance_epsilon=1e-5),
                post_attention_layernorm=SimpleNamespace(variance_epsilon=1e-5),
                self_attn=SimpleNamespace(),
                mlp=SimpleNamespace(swiglu_limit=None),
            )

        def _make_residual_weights(seed: int) -> dict[str, torch.Tensor]:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            return {
                "hc_attn_fn": (
                    torch.randn((24, 4 * hidden), generator=gen, dtype=torch.float32)
                    * 0.02
                ).to(device),
                "hc_attn_scale": torch.tensor(
                    [0.1, 0.1, 0.1], dtype=torch.float32, device=device
                ),
                "hc_attn_base": (
                    torch.randn((24,), generator=gen, dtype=torch.float32) * 0.05
                ).to(device),
                "input_layernorm.weight": (
                    torch.randn((hidden,), generator=gen, dtype=torch.bfloat16) * 0.1
                    + 1.0
                )
                .to(device)
                .contiguous(),
                "hc_ffn_fn": (
                    torch.randn((24, 4 * hidden), generator=gen, dtype=torch.float32)
                    * 0.02
                ).to(device),
                "hc_ffn_scale": torch.tensor(
                    [0.1, 0.1, 0.1], dtype=torch.float32, device=device
                ),
                "hc_ffn_base": (
                    torch.randn((24,), generator=gen, dtype=torch.float32) * 0.05
                ).to(device),
                "post_attention_layernorm.weight": (
                    torch.randn((hidden,), generator=gen, dtype=torch.bfloat16) * 0.1
                    + 1.0
                )
                .to(device)
                .contiguous(),
            }

        gen_in = torch.Generator(device="cpu").manual_seed(4200)
        x_in = (
            torch.randn((tokens, 4, hidden), generator=gen_in, dtype=torch.bfloat16)
            * 0.25
        ).to(device)
        residual_sets = [_make_residual_weights(4300 + idx) for idx in range(3)]
        gen_rank = torch.Generator(device="cpu").manual_seed(4400 + rank)
        attn_scales = [
            (
                torch.randn((1, hidden), generator=gen_rank, dtype=torch.bfloat16)
                * 0.15
                + 0.2
            ).to(device)
            for _ in range(3)
        ]
        mlp_scales = [
            (
                torch.randn((1, hidden), generator=gen_rank, dtype=torch.bfloat16)
                * 0.15
                + 0.2
            ).to(device)
            for _ in range(3)
        ]
        shared_scales = [
            (
                torch.randn((1, hidden), generator=gen_rank, dtype=torch.bfloat16) * 0.1
                + 0.1
            ).to(device)
            for _ in range(3)
        ]

        def _build_stack(session, arena, *, allow_fused: bool):
            orig_kda = glm_decoder.PreparedGlmKDA
            orig_mlp = glm_decoder.PreparedMLP
            orig_moe = glm_decoder.PreparedGlmMoe
            orig_fits = glm_decoder.fused_nonlagged_mhc_allreduce_fits
            layer_idx = {"attn": 0, "mlp": 0}

            def _fake_kda(*args, **kwargs):
                idx = layer_idx["attn"]
                layer_idx["attn"] += 1
                return _SyntheticAttention(attn_scales[idx])

            def _fake_mlp(*args, **kwargs):
                idx = layer_idx["mlp"]
                layer_idx["mlp"] += 1
                return _SyntheticDenseMLP(mlp_scales[idx])

            class _FakeMoEFactory(_SyntheticMoE):
                def __init__(self, *args, **kwargs):
                    idx = layer_idx["mlp"]
                    layer_idx["mlp"] += 1
                    super().__init__(mlp_scales[idx], shared_scales[idx])

            glm_decoder.PreparedGlmKDA = _fake_kda
            glm_decoder.PreparedMLP = _fake_mlp
            glm_decoder.PreparedGlmMoe = _FakeMoEFactory
            if not allow_fused:
                glm_decoder.fused_nonlagged_mhc_allreduce_fits = lambda *a, **kw: False
            try:
                layers = []
                prev_carry = None
                for idx, is_sparse in enumerate((False, True, True)):
                    scratch = glm_decoder.LayerScratch.allocate(
                        tokens,
                        world,
                        device,
                        sparse=is_sparse,
                        block_type="linear_attention",
                        mode="decode",
                    )
                    source = x_in if idx == 0 else scratch.mlp_output
                    output = torch.empty_like(x_in)
                    prev_layer = layers[-1] if idx > 0 else None
                    prev_can_defer = allow_fused and idx > 0 and prev_layer is not None
                    next_can_fuse_attn = allow_fused and idx < 2
                    mlp_weights = (
                        glm_decoder.MoEWeights(
                            router=None, correction=None, shared=None, experts=None
                        )
                        if is_sparse
                        else {}
                    )
                    layer = PreparedGlmLayer(
                        _make_module(),
                        {},
                        mlp_weights,
                        residual_sets[idx],
                        source,
                        output,
                        scratch,
                        SimpleNamespace(),
                        SimpleNamespace(),
                        mode="decode",
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=f"{'fused' if allow_fused else 'ref'}.layer{idx}",
                        workspace=arena,
                        carry=prev_carry,
                        defer_post=idx < 2,
                        prev_can_defer=prev_can_defer,
                        prev_sparse=idx == 2,
                        next_can_fuse_attn=next_can_fuse_attn,
                    )
                    prev_carry = scratch.mlp_hc
                    layers.append(layer)
                if allow_fused:
                    link_fused_nonlagged_mhc_layers(layers)
                    assert (
                        layers[0].mlp_reduce is None
                        and layers[0].defer_mlp_reduce is True
                    )
                    assert (
                        layers[1].mlp_reduce is None
                        and layers[1].defer_mlp_reduce is True
                    )
                    assert (
                        layers[1].attn_fused_mhc is not None
                        and layers[1].attn_fused_mhc.has_addend is False
                    )
                    assert (
                        layers[2].attn_fused_mhc is not None
                        and layers[2].attn_fused_mhc.has_addend is True
                    )
                    assert (
                        layers[2].mlp_reduce is not None
                        and layers[2].defer_mlp_reduce is False
                    )
                    assert layers[1].mlp._trial_combine_output is False
                    assert layers[2].mlp._trial_combine_output is False
                    assert layers[2].post is not None
                for layer in layers:
                    layer.release_outputs(session=session)
                return layers
            finally:
                glm_decoder.PreparedGlmKDA = orig_kda
                glm_decoder.PreparedMLP = orig_mlp
                glm_decoder.PreparedGlmMoe = orig_moe
                glm_decoder.fused_nonlagged_mhc_allreduce_fits = orig_fits

        arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device,
            checkpoint="glm53-multilayer-nonlagged-parity",
            workload_schema="glm53-multilayer-nonlagged-v1",
            numerical_policy="default",
            coordinator=coordinator,
        ) as session:
            session.register_scratch(arena)
            fused_layers = _build_stack(session, arena, allow_fused=True)
            ref_layers = _build_stack(session, arena, allow_fused=False)
            session.tune()
            arena.release_preparation()

            out_fused = torch.empty_like(x_in)

            def run_stack(layers):
                cur, carry = x_in, None
                for layer in layers:
                    cur, carry = layer(cur, metadata=None, carry=carry)
                assert carry is None
                return cur

            def run_fused_into_out():
                out_fused.copy_(run_stack(fused_layers))

            ref_out = run_stack(ref_layers).clone()
            torch.cuda.synchronize(device)

            # Eager parity across 4 steps (6 AllReduce boundaries per step: 5 fused ops
            # plus layer 2's standalone mlp_reduce => 24 Lamport flips).
            for _ in range(4):
                run_fused_into_out()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_fused, ref_out, rtol=3e-2, atol=3e-2)

            compiled = compile_forward(run_fused_into_out)
            compiled()
            torch.cuda.synchronize(device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with (
                runtime.capture(stream=stream),
                session.capture(),
                torch.cuda.graph(graph, stream=stream),
            ):
                compiled()
            torch.cuda.synchronize(device)
            session.freeze()

            for _ in range(4):
                out_fused.zero_()
                dist.barrier(group=group)
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_fused, ref_out, rtol=3e-2, atol=3e-2)
                gathered = [None] * world
                dist.all_gather_object(gathered, out_fused.cpu(), group=group)
                for other in gathered:
                    torch.testing.assert_close(other, out_fused.cpu(), rtol=0, atol=0)
            graph.reset()
    finally:
        graph.reset()
        runtime.close()
        dist.destroy_process_group()


def test_glm53_multilayer_dense_to_moe_deferred_tp2_cuda_graph(tmp_path):
    import os
    import torch.multiprocessing as mp

    if os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_TP_CUDA_TESTS=1 and >=2 SM120 CUDA devices")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires >=2 CUDA devices")
    try:
        from b12x.norm import mhc as _mhc_public
    except Exception:
        pytest.skip("b12x.norm.mhc unavailable")
    supports_fn = getattr(_mhc_public, "supports_nonlagged_allreduce_mhc", None)
    if supports_fn is None or not supports_fn(
        torch.device("cuda", 0), 4, 4096, torch.bfloat16, 2
    ):
        pytest.skip(
            "non-lagged fused mHC AllReduce kernel unavailable in current b12x build"
        )
    mp.spawn(
        _multilayer_dense_to_moe_worker,
        args=(2, (tmp_path / "rdv_multilayer_tp2").as_uri(), 4),
        nprocs=2,
        join=True,
    )
