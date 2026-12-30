# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and wiring tests for SM121 Layer 0/1 HC-PLE-MLP fusion and launchers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.qwen38.hyperconnection import supports_sm121_hc_mxfp8_layer01
from hyperflare_recipes.components.hyperconnection_combine import (
    launch_combine_only_mlp,
    launch_embed_broadcast_down_weff,
    launch_ple_combine_down_no_norm,
)
from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate


def test_embed_broadcast_down_weff_launcher_validates_inputs():
    hidden = 2048
    tokens = 512
    spec = ((tokens // 32, 1, 1), {"EPS": 1e-6, "H": hidden, "S": 4, "DOWN_ROWS": 260, "BM": 32, "BK": 64, "CHECK_M": False}, tokens)
    emb = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    weff = torch.zeros((260, hidden), dtype=torch.bfloat16)

    # 1D / 3D embedding must raise ValueError cleanly (never unpack error before ndim check)
    with pytest.raises(ValueError, match="embedding"):
        launch_embed_broadcast_down_weff(emb.view(-1), weff, spec=spec)
    with pytest.raises(ValueError, match="embedding"):
        launch_embed_broadcast_down_weff(emb.unsqueeze(0), weff, spec=spec)

    # Mismatched tokens != expected_tokens must be rejected
    with pytest.raises(ValueError, match="embedding"):
        launch_embed_broadcast_down_weff(torch.zeros((tokens - 16, hidden), dtype=torch.bfloat16), weff, spec=spec)
    with pytest.raises(ValueError, match="embedding"):
        launch_embed_broadcast_down_weff(torch.zeros((tokens, hidden // 2), dtype=torch.bfloat16), weff, spec=spec)
    with pytest.raises(ValueError, match="embedding"):
        launch_embed_broadcast_down_weff(emb.float(), weff, spec=spec)
    with pytest.raises(ValueError, match="embedding"):
        launch_embed_broadcast_down_weff(emb.t().contiguous().t(), weff, spec=spec)

    # Bad w_eff shape / dtype / contiguity
    with pytest.raises(ValueError, match="w_eff"):
        launch_embed_broadcast_down_weff(emb, torch.zeros((256, hidden), dtype=torch.bfloat16), spec=spec)
    with pytest.raises(ValueError, match="w_eff"):
        launch_embed_broadcast_down_weff(emb, weff.float(), spec=spec)
    with pytest.raises(ValueError, match="w_eff"):
        launch_embed_broadcast_down_weff(emb, weff.t().contiguous().t(), spec=spec)


def test_combine_only_mlp_launcher_validates_inputs():
    hidden = 2048
    tokens = 512
    spec = ((tokens * 4, 1, 1), {"H": hidden, "S": 4, "enable_fp_fusion": False}, tokens)
    state = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    routed = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    shared = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    sg = torch.zeros((tokens, 1), dtype=torch.bfloat16)
    inj = torch.zeros((tokens, 4), dtype=torch.bfloat16)

    # Mismatched tokens != expected_tokens
    with pytest.raises(ValueError, match="state"):
        launch_combine_only_mlp(
            torch.zeros((tokens - 8, 4 * hidden), dtype=torch.bfloat16),
            routed[: tokens - 8],
            shared[: tokens - 8],
            sg[: tokens - 8],
            inj[: tokens - 8],
            spec=spec,
        )
    with pytest.raises(ValueError, match="state"):
        launch_combine_only_mlp(state.float(), routed, shared, sg, inj, spec=spec)
    with pytest.raises(ValueError, match="routed"):
        launch_combine_only_mlp(state, routed.float(), shared, sg, inj, spec=spec)
    with pytest.raises(ValueError, match="shared_gate"):
        launch_combine_only_mlp(state, routed, shared, sg.float(), inj, spec=spec)
    with pytest.raises(ValueError, match="injection_logits"):
        launch_combine_only_mlp(state, routed, shared, sg, torch.empty_strided((tokens, 4), (8, 2), dtype=torch.bfloat16), spec=spec)


def test_ple_combine_down_no_norm_launcher_validates_inputs():
    hidden = 2048
    tokens = 512
    cn_opts = {"EPS": 1e-6, "H": hidden, "S": 4, "DOWN_ROWS": 272, "OUT_ROWS": 260, "BM": 32, "BK": 64, "CHECK_M": False}
    red_opts = {"OUT_ROWS": 260, "R": 256, "S": 4, "HAS_NEXT_INJ": True, "BM": 32}
    spec = ((tokens // 32 * 4, 1, 1), cn_opts, (tokens // 32, 1, 1), red_opts, tokens)

    res = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    cnv = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    val = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    sg = torch.zeros((tokens, 4), dtype=torch.bfloat16)
    gain = torch.ones((4 * hidden,), dtype=torch.float32)
    dw = torch.zeros((272, 4 * hidden), dtype=torch.bfloat16)

    # Mismatched tokens != expected_tokens
    with pytest.raises(ValueError, match="ple_combine_down_no_norm"):
        launch_ple_combine_down_no_norm(res[: tokens - 32], cnv[: tokens - 32], val[: tokens - 32], sg[: tokens - 32], gain, dw, spec=spec)
    # Invalid norm_gain
    with pytest.raises(ValueError, match="norm_gain"):
        launch_ple_combine_down_no_norm(res, cnv, val, sg, gain.to(torch.bfloat16), dw, spec=spec)
    with pytest.raises(ValueError, match="norm_gain"):
        launch_ple_combine_down_no_norm(res, cnv, val, sg, torch.ones((4 * hidden - 4,), dtype=torch.float32), dw, spec=spec)
    # Invalid down_weight
    with pytest.raises(ValueError, match="down_weight"):
        launch_ple_combine_down_no_norm(res, cnv, val, sg, gain, torch.zeros((260, 4 * hidden), dtype=torch.bfloat16), spec=spec)
    with pytest.raises(ValueError, match="down_weight"):
        launch_ple_combine_down_no_norm(res, cnv, val, sg, gain, dw.float(), spec=spec)
    with pytest.raises(ValueError, match="down_weight"):
        launch_ple_combine_down_no_norm(res, cnv, val, sg, gain, dw.t().contiguous().t(), spec=spec)


def test_call_from_embed_mxfp8_requires_broadcast_warmup():
    gate = object.__new__(PreparedHyperconnectionGate)
    gate._mxfp8_mode = "mxfp8_only"
    gate._broadcast_embed_warmed = False
    gate.rows = 128
    gate.rank = 256
    gate.hidden = 2048
    gate.streams = 4

    with pytest.raises(RuntimeError, match="warmed for broadcast-embedding"):
        gate.call_from_embed_mxfp8(
            torch.zeros((128, 256), dtype=torch.bfloat16),
            torch.zeros((128, 2048), dtype=torch.bfloat16),
            torch.ones((128,), dtype=torch.float32),
            torch.ones((8192,), dtype=torch.float32),
        )


@pytest.mark.parametrize("hidden,lowrank", [(2048, 256), (2560, 320)])
def test_embed_down_weff_caches_once_on_immutable_module(monkeypatch, hidden, lowrank):
    import hyperflare_recipes.recipes.qwen38.hyperconnection as hc_mod

    monkeypatch.setattr(hc_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(hc_mod, "persistent_zeros", lambda shape, dtype, device: torch.zeros(shape, dtype=dtype, device=device))

    down_rows = lowrank + 4
    mod = torch.nn.Module()
    mod.hidden_size = hidden
    mod.hc_norm = SimpleNamespace(weight=torch.full((4 * hidden,), 0.25, dtype=torch.float32))
    mod.input_mix_weight_down = torch.nn.Module()
    mod.input_mix_weight_down.weight = torch.nn.Parameter(
        torch.randn((lowrank, 4 * hidden), dtype=torch.bfloat16), requires_grad=False
    )
    mod.block_inject_weight = torch.nn.Module()
    mod.block_inject_weight.weight = torch.nn.Parameter(
        torch.randn((4, 4 * hidden), dtype=torch.bfloat16), requires_grad=False
    )

    w1 = hc_mod.embed_down_weff(mod)
    w2 = hc_mod.embed_down_weff(mod)
    assert w1 is w2
    assert tuple(w1.shape) == (down_rows, hidden)
    assert w1.dtype == torch.bfloat16

    expected = (
        hc_mod.packed_down_projection(mod)[:down_rows].float().view(down_rows, 4, hidden)
        * hc_mod.normalization_gain(mod).view(1, 4, hidden)
    ).sum(dim=1).to(torch.bfloat16).contiguous()
    assert torch.equal(w1, expected)


@pytest.mark.parametrize("hidden,lowrank", [(2048, 256), (2560, 320)])
def test_component_layer01_prepare_and_runtime_wiring(monkeypatch, hidden, lowrank):
    import hyperflare_recipes.components.hyperconnection_combine as combine_mod
    import hyperflare_recipes.components.hyperconnection_gate as gate_mod
    import hyperflare_recipes.recipes.qwen38.hyperconnection as hc_mod
    import hyperflare_recipes.recipes.qwen38.ple as ple_mod

    monkeypatch.setattr(gate_mod, "_is_sm121", lambda _dev: True)
    monkeypatch.setattr(hc_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(hc_mod, "persistent_zeros", lambda shape, dtype, device: torch.zeros(shape, dtype=dtype, device=device))

    tokens = 512 if (hidden, lowrank) == (2048, 256) else 2048
    assert supports_sm121_hc_mxfp8_layer01(512, 2048, 256, torch.device("cpu"))
    assert supports_sm121_hc_mxfp8_layer01(2048, 2560, 320, torch.device("cpu"))
    assert supports_sm121_hc_mxfp8_layer01(4096, 2560, 320, torch.device("cpu"))
    assert not supports_sm121_hc_mxfp8_layer01(512, 2560, 320, torch.device("cpu"))
    assert not supports_sm121_hc_mxfp8_layer01(1024, 2560, 320, torch.device("cpu"))
    assert not supports_sm121_hc_mxfp8_layer01(tokens, 2560, 256, torch.device("cpu"))
    assert not supports_sm121_hc_mxfp8_layer01(tokens, 2048, 320, torch.device("cpu"))
    assert not supports_sm121_hc_mxfp8_layer01(256, hidden, lowrank, torch.device("cpu"))

    mod = torch.nn.Module()
    mod.hidden_size = hidden
    mod.hc_norm = SimpleNamespace(weight=torch.zeros((4 * hidden,), dtype=torch.float32))
    mod.input_mix_weight_down = torch.nn.Module()
    mod.input_mix_weight_down.weight = torch.nn.Parameter(torch.zeros((lowrank, 4 * hidden), dtype=torch.bfloat16), requires_grad=False)
    mod.block_inject_weight = torch.nn.Module()
    mod.block_inject_weight.weight = torch.nn.Parameter(torch.zeros((4, 4 * hidden), dtype=torch.bfloat16), requires_grad=False)

    fake_gate = object.__new__(PreparedHyperconnectionGate)
    fake_gate._mxfp8_mode = "mxfp8_only"
    fake_gate._broadcast_embed_warmed = False
    warmed_broadcast = []
    fake_gate.warmup_broadcast_embed_mxfp8 = lambda: (warmed_broadcast.append(True), setattr(fake_gate, "_broadcast_embed_warmed", True))
    fake_gate.call_from_embed_mxfp8 = lambda bn, emb, ir, gain: ("mixed0", ("enc0",))
    fake_gate.call_from_combined_mxfp8 = lambda bn, out, ir, gain: ("mixed1", ("enc1",))

    hc_obj = object.__new__(hc_mod.PreparedHyperconnection)
    hc_obj._module = mod
    hc_obj.tokens = tokens
    hc_obj.hidden_size = hidden
    hc_obj.lowrank = lowrank
    hc_obj.eps = 1e-6
    hc_obj.norm_gain = hc_mod.normalization_gain(mod)
    hc_obj.injection = torch.zeros((tokens, 4), dtype=torch.bfloat16)
    hc_obj.down = SimpleNamespace(weight=hc_mod.packed_down_projection(mod))
    hc_obj.gate = fake_gate

    monkeypatch.setattr(hc_mod, "warmup_embed_broadcast_down_weff", lambda *_a, **_kw: ("embed_spec",))
    monkeypatch.setattr(hc_mod, "launch_embed_broadcast_down_weff", lambda emb, weff, *, spec: ("res0", "ir0", "bn0", "inj0"))
    monkeypatch.setattr(hc_mod, "warmup_combine_only_mlp", lambda *_a, **_kw: ("combine_spec",))
    monkeypatch.setattr(hc_mod, "launch_combine_only_mlp", lambda *a, spec: ("combined_mlp", spec))

    assert hc_obj.prepare_embed_init() is True
    assert hc_obj.has_embed_init is True
    assert warmed_broadcast == [True]
    assert hc_obj.mix_embed_init_runtime(torch.zeros((tokens, hidden), dtype=torch.bfloat16)) == ("res0", "mixed0", ("enc0",), "inj0")

    assert hc_obj.prepare_combine_only_mlp() is True
    assert hc_obj.has_combine_only_mlp is True
    assert hc_obj.combine_only_mlp_runtime("r", "rt", "sp", "sg", "ij") == ("combined_mlp", ("combine_spec",))

    ple_obj = object.__new__(ple_mod.PreparedPLE)
    ple_obj._fused_triton = True
    ple_obj.scratch = object()
    ple_obj.device = torch.device("cpu")
    ple_obj.tokens = tokens
    ple_obj.hidden_size = hidden
    ple_obj.residual_width = 4 * hidden
    ple_obj.embedding_lookup = lambda res, meta: "emb"
    ple_obj.key_projection = lambda emb: "k"
    ple_obj.value_projection = lambda emb: "v"
    ple_obj._ple_grid = (1, 1, 1)
    ple_obj._w_key = ple_obj._w_query = ple_obj._w_conv = None
    ple_obj._gate_options = {}
    ple_obj._run_convolve = lambda norm, meta, parts: "conv"

    ple_warmup_kwargs: list[dict] = []
    monkeypatch.setattr(
        combine_mod,
        "warmup_ple_combine_down_no_norm",
        lambda *_a, **kw: (ple_warmup_kwargs.append(kw), ("ple_spec",))[1],
    )
    monkeypatch.setattr(combine_mod, "launch_ple_combine_down_no_norm", lambda *a, spec: ("out1", "ir1", "bn1", "inj1"))
    monkeypatch.setattr(torch.library, "wrap_triton", lambda _fn: { (1, 1, 1): lambda *_a, **_kw: None })

    assert ple_obj.prepare_residual_down_mix(hc_obj) is True
    assert ple_warmup_kwargs == [{"eps": 1e-6, "device": torch.device("cpu"), "lowrank": lowrank}]
    assert ple_obj.has_residual_down_mix is True
    meta = ple_mod.PLEMetadata(
        token_ids=torch.zeros((tokens,), dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        committed_history=torch.zeros((1,), dtype=torch.int32),
        convolution_slots=torch.zeros((1,), dtype=torch.int32),
        fresh=torch.zeros((1,), dtype=torch.int32),
        accepted_tokens=torch.zeros((1,), dtype=torch.int32),
        num_seqs=torch.tensor([1], dtype=torch.int32),
        num_tokens=torch.tensor([tokens], dtype=torch.int32),
    )
    res_in = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    assert ple_obj.add_to_residual_and_mix(res_in, meta, None, hc_obj) == ("out1", "mixed1", ("enc1",), "inj1")


def test_supports_fused_ple_triton_accepts_sm120_and_sm121(monkeypatch):
    import hyperflare_recipes.recipes.qwen38.ple as ple_mod

    cuda_dev = SimpleNamespace(type="cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 1))
    assert ple_mod._supports_fused_ple_triton("prefill", cuda_dev, 2, allow_fused_triton=True, hidden_size=2048)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
    assert ple_mod._supports_fused_ple_triton("prefill", cuda_dev, 2, allow_fused_triton=True, hidden_size=2048)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (9, 0))
    assert not ple_mod._supports_fused_ple_triton("prefill", cuda_dev, 2, allow_fused_triton=True, hidden_size=2048)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 1))
    assert not ple_mod._supports_fused_ple_triton("prefill", cuda_dev, 0, allow_fused_triton=True, hidden_size=2048)


def test_prepared_decoder_layer01_wiring_with_real_ple_metadata_and_fail_closed(monkeypatch):
    """Verify PreparedDecoder.__init__ wires Layer 0/1 fusion on H=2048, R=256 with real PLEMetadata and fails closed."""
    import b12x.gemm.blockscaled as blockscaled_mod
    import b12x.quantization.mxfp8 as b12x_mxfp8
    import hyperflare_recipes.components.dflash2 as dflash2_mod
    import hyperflare_recipes.components.embedding as emb_mod
    import hyperflare_recipes.components.gated_delta as gdn_mod
    import hyperflare_recipes.components.hyperconnection_gate as gate_mod
    import hyperflare_recipes.components.tiered_moe_offload as tiered_mod
    import hyperflare_recipes.recipes.qwen38.attention as attn_mod
    import hyperflare_recipes.recipes.qwen38.decoder as dec_mod
    import hyperflare_recipes.recipes.qwen38.hyperconnection as hc_mod
    import hyperflare_recipes.recipes.qwen38.moe as moe_mod
    import hyperflare_recipes.recipes.qwen38.ple as ple_mod
    import ignition.components.sampling as sampling_mod
    import ignition.preparation.examples as examples_mod

    class _FakeMXFP8Weight:
        pass

    monkeypatch.setattr(blockscaled_mod, "MXFP8LinearWeight", _FakeMXFP8Weight)
    monkeypatch.setattr(gate_mod, "_is_sm121", lambda _dev: True)
    monkeypatch.setattr(ple_mod, "_supports_fused_ple_triton", lambda mode, dev, seqs, **kw: mode == "prefill" and seqs == 2)
    monkeypatch.setattr(
        b12x_mxfp8,
        "dense_rows_storage_shapes",
        lambda rows, cols: ((rows, cols), (rows, cols // 32), (rows, cols // 32)),
    )
    monkeypatch.setattr(b12x_mxfp8, "dense_rows_from_bases", lambda v, sr, sm: ("mxfp8_example", v.shape))
    monkeypatch.setattr(tiered_mod.TieredMoeRuntime, "from_weights", staticmethod(lambda _w: None))

    events: dict[str, list] = {"hc": [], "embed_init": [], "combine_only": [], "ple_down": [], "ple_norm": []}
    flags = {"embed_ok": True, "ple_down_ok": True}

    class _FakeGateObj:
        def __init__(self, mode):
            self.mode = mode
            self.outputs_mxfp8 = mode is not None

        def enable_bf16_output(self):
            if self.mode == "mxfp8_only":
                self.mode = "bf16_and_mxfp8"

    class _FakeHC:
        def __init__(self, module, scratch, *, name, mxfp8_output_mode=None, **_kw):
            self.name = name
            self.norm_gain = torch.ones(8192)
            self.eps = 1e-6
            self.gate = _FakeGateObj(mxfp8_output_mode)
            events["hc"].append((name, mxfp8_output_mode))

        def prepare_combine_norm(self, following, **_kw):
            self.following = following

        def prepare_embed_init(self):
            events["embed_init"].append(self.name)
            return flags["embed_ok"]

        def prepare_combine_only_mlp(self):
            events["combine_only"].append(self.name)
            return True

    class _FakeAttn:
        def __init__(self, *_a, **_kw):
            self.all_inputs_encoded = True
            self.accepts_input_encoded = True

    class _FakeMoe:
        def __init__(self, *_a, **_kw):
            self.experts = SimpleNamespace(reduces_into_shared=False)

    class _FakePLE:
        def __init__(self, *_a, **_kw):
            pass

        def prepare_residual_down_mix(self, layer1_hc):
            events["ple_down"].append(layer1_hc.name)
            return flags["ple_down_ok"]

        def prepare_residual_norm(self, *_a, **_kw):
            events["ple_norm"].append(True)

    monkeypatch.setattr(emb_mod, "PreparedEmbedding", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(gdn_mod, "PreparedGDN", _FakeAttn)
    monkeypatch.setattr(attn_mod, "PreparedAttention", _FakeAttn)
    monkeypatch.setattr(hc_mod, "PreparedHyperconnection", _FakeHC)
    monkeypatch.setattr(moe_mod, "PreparedQwenMoe", _FakeMoe)
    monkeypatch.setattr(ple_mod, "PreparedPLE", _FakePLE)
    monkeypatch.setattr(sampling_mod, "PreparedCompletion", lambda *_a, **_kw: SimpleNamespace(prepare=lambda: None))
    monkeypatch.setattr(dflash2_mod, "PreparedContextCapture", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(
        examples_mod,
        "declaration_tensor",
        lambda _ex, _k, shape, dtype, dev: torch.zeros(shape, dtype=dtype, device=dev),
    )

    tokens, hidden, lowrank = 8192, 2048, 256
    geometry = SimpleNamespace(
        num_hidden_layers=4,
        hidden_size=hidden,
        residual_width=4 * hidden,
        hc_lowrank=lowrank,
        hc_count=4,
        linear_num_value_heads=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=128,
        vocab_size=256,
        dflash_capture_mixed_input=False,
    )
    fake_layers, fake_layer_weights = [], []
    for idx in range(4):
        hc_stub = SimpleNamespace(input_mix_weight_down=SimpleNamespace(weight=torch.zeros((lowrank, 4 * hidden))))
        ple_stub = SimpleNamespace(
            key_proj=SimpleNamespace(weight=torch.zeros((1, 1))),
            value_proj=SimpleNamespace(weight=torch.zeros((1, 1))),
        )
        fake_layers.append(
            SimpleNamespace(
                attn_hyper_connection=hc_stub,
                mlp_hyper_connection=hc_stub,
                self_attn=SimpleNamespace(),
                linear_attn=SimpleNamespace(),
                ple=ple_stub,
            )
        )
        attn_w = (
            {"qkv_proj": _FakeMXFP8Weight(), "indexer.index_qk_proj": _FakeMXFP8Weight()}
            if idx % 4 == 3
            else {"qkv_proj": _FakeMXFP8Weight(), "out_proj": object()}
        )
        moe_w = SimpleNamespace(shared=SimpleNamespace(gate_up=_FakeMXFP8Weight()))
        fake_layer_weights.append(SimpleNamespace(attention=attn_w, moe=moe_w))

    weights = SimpleNamespace(
        geometry=geometry,
        shard=None,
        layers=fake_layer_weights,
        tree=SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(
                    layers=fake_layers,
                    embed_tokens=SimpleNamespace(weight=torch.zeros((16, hidden))),
                    hyper_connection_mixer=SimpleNamespace(),
                )
            ),
            lm_head=SimpleNamespace(weight=torch.zeros((16, hidden))),
        ),
    )
    scratch = SimpleNamespace(
        hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        sample_hidden=torch.zeros((1, hidden), dtype=torch.bfloat16),
        residual=torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16),
        embedding=SimpleNamespace(),
        ple=SimpleNamespace(),
        qsa=SimpleNamespace(),
        gdn=SimpleNamespace(),
        moe=SimpleNamespace(),
        hyperconnection=SimpleNamespace(block_input=torch.zeros((tokens, hidden), dtype=torch.bfloat16)),
    )
    # Real PLEMetadata (has query_start_loc, NO .sequences attribute)
    ple_meta = ple_mod.PLEMetadata(
        token_ids=torch.zeros((tokens,), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4096, tokens], dtype=torch.int32),
        committed_history=torch.zeros((2,), dtype=torch.int32),
        convolution_slots=torch.zeros((2,), dtype=torch.int32),
        fresh=torch.zeros((2,), dtype=torch.int32),
        accepted_tokens=torch.zeros((2,), dtype=torch.int32),
        num_seqs=torch.tensor([2], dtype=torch.int32),
        num_tokens=torch.tensor([tokens], dtype=torch.int32),
    )
    assert not hasattr(ple_meta, "sequences")
    state = SimpleNamespace(
        mode="prefill",
        tokens=tokens,
        rows=2,
        ple=ple_meta,
        gdn=SimpleNamespace(num_tokens=torch.tensor([tokens], dtype=torch.int32)),
        qsa=SimpleNamespace(),
        pool=SimpleNamespace(
            gdn=[None] * 4,
            ple_convolution=None,
            layout=SimpleNamespace(speculative_tokens=0),
        ),
        requests=None,
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros((2,), dtype=torch.int32),
            row_generations=torch.zeros((2,), dtype=torch.int32),
            live_rows=torch.ones((2,), dtype=torch.int32),
            sample_enabled=torch.zeros((2,), dtype=torch.int32),
        ),
        prepare_rope_delta=lambda: None,
        prepare_residual=lambda *_a, **_kw: None,
    )

    def _build():
        return dec_mod.PreparedDecoder(
            weights,
            scratch,
            state,
            [None] * 4,
            None,
            None,
            SimpleNamespace(overlap=False),
            None,
            None,
            None,
            session=None,
            name="dec",
            sample=False,
        )

    _build()
    hc_modes = dict(events["hc"])
    assert hc_modes["dec.layer0.attn_hc"] == "mxfp8_only"
    assert hc_modes["dec.layer1.attn_hc"] == "mxfp8_only"
    assert hc_modes["dec.layer2.attn_hc"] == "mxfp8_only"
    assert hc_modes["dec.layer3.attn_hc"] == "mxfp8_only"
    assert events["embed_init"] == ["dec.layer0.attn_hc"]
    assert events["ple_down"] == ["dec.layer1.attn_hc"]
    assert events["ple_norm"] == []
    assert events["combine_only"] == ["dec.layer0.mlp_hc"]

    # Fail closed if Layer 0 prepare_embed_init rejects when gate.outputs_mxfp8 is True
    flags["embed_ok"] = False
    with pytest.raises(RuntimeError, match="layer0: gate.outputs_mxfp8 requires prepare_embed_init"):
        _build()
    flags["embed_ok"] = True

    # Fail closed if Layer 1 ple.prepare_residual_down_mix rejects when gate.outputs_mxfp8 is True
    flags["ple_down_ok"] = False
    with pytest.raises(RuntimeError, match="layer1: gate.outputs_mxfp8 requires ple.prepare_residual_down_mix"):
        _build()


def test_ple_combine_down_stage_selection_respects_smem_limits(monkeypatch):
    import hyperflare_recipes.components.hyperconnection_combine as combine_mod

    # R=320 selects BM=16 so num_stages=3 fits inside 99 KiB (SM120/SM121) without register spills;
    # both R=256 and R=320 try (3, 2) with automatic shared-memory fallback.
    assert combine_mod._ple_combine_down_block_m(320) == 16
    assert combine_mod._ple_combine_down_block_m(256) == 32
    assert combine_mod._ple_combine_down_stage_candidates(320, 101376) == (3, 2)
    assert combine_mod._ple_combine_down_stage_candidates(256, 101376) == (3, 2)
    # 228 KiB (SM103): both R=256 and R=320 keep num_stages=3 first.
    assert combine_mod._ple_combine_down_stage_candidates(320, 232448) == (3, 2)
    assert combine_mod._ple_combine_down_stage_candidates(256, None) == (3, 2)

    tokens, hidden = 64, 2560
    gain = torch.ones((4 * hidden,), dtype=torch.float32)
    dw_320 = torch.zeros((336, 4 * hidden), dtype=torch.bfloat16)
    dw_256 = torch.zeros((272, 4 * hidden), dtype=torch.bfloat16)
    dev = torch.device("cpu")

    def _run_warmup(*, lowrank: int, dw: torch.Tensor, hw_smem: int, shared_by_stage: dict[int, int], init_fail_stages=()):
        attempts: list[int] = []

        def fake_warmup(kernel_fn, _args, _grid, *, num_warps, num_stages, **opts):
            if kernel_fn is combine_mod._ple_combine_down_factored_split4_kernel:
                attempts.append(int(num_stages))
                shared = shared_by_stage[int(num_stages)]

                def _init_handles():
                    if int(num_stages) in init_fail_stages:
                        raise combine_mod._TritonOutOfResources(shared, hw_smem, "shared memory")

                return SimpleNamespace(
                    metadata=SimpleNamespace(shared=shared, num_warps=num_warps, num_stages=num_stages),
                    _init_handles=_init_handles,
                )
            return SimpleNamespace(metadata=SimpleNamespace(shared=0))

        monkeypatch.setattr(combine_mod, "_device_max_shared_memory_optin", lambda _d: hw_smem)
        monkeypatch.setattr(combine_mod, "warmup_triton", fake_warmup)
        spec = combine_mod.warmup_ple_combine_down_no_norm(
            tokens, hidden, gain, dw, eps=1e-6, device=dev, lowrank=lowrank
        )
        return spec, attempts

    # Case 1: SM120/SM121 (101,376 B) + R=320 uses BM=16 and fits num_stages=3 (96,768 B <= 101,376 B).
    spec, attempts = _run_warmup(lowrank=320, dw=dw_320, hw_smem=101376, shared_by_stage={3: 96768, 2: 49408})
    assert attempts == [3]
    assert spec[1]["BM"] == 16
    assert spec[5] == 3

    # Case 1b: SM120/SM121 + R=320 falls back 3 -> 2 if a compiler build exceeds hw_smem at stages=3.
    spec, attempts = _run_warmup(lowrank=320, dw=dw_320, hw_smem=101376, shared_by_stage={3: 105472, 2: 49408})
    assert attempts == [3, 2]
    assert spec[1]["BM"] == 16
    assert spec[5] == 2

    # Case 2: SM120/SM121 (101,376 B) + R=256 keeps num_stages=3 when it fits (90,624 B).
    spec, attempts = _run_warmup(lowrank=256, dw=dw_256, hw_smem=101376, shared_by_stage={3: 90624, 2: 45312})
    assert attempts == [3]
    assert spec[5] == 3

    # Case 3: SM120/SM121 + R=256 falls back 3 -> 2 when metadata.shared exceeds hw_smem.
    spec, attempts = _run_warmup(lowrank=256, dw=dw_256, hw_smem=101376, shared_by_stage={3: 111104, 2: 45312})
    assert attempts == [3, 2]
    assert spec[5] == 2

    # Case 4: Fallback 3 -> 2 when _init_handles() raises OutOfResources.
    spec, attempts = _run_warmup(
        lowrank=256, dw=dw_256, hw_smem=101376, shared_by_stage={3: 90624, 2: 45312}, init_fail_stages=(3,)
    )
    assert attempts == [3, 2]
    assert spec[5] == 2

    # Case 5: SM103 (232,448 B) + R=320 (BM=16) keeps num_stages=3 (96,768 B <= 232,448 B).
    spec, attempts = _run_warmup(lowrank=320, dw=dw_320, hw_smem=232448, shared_by_stage={3: 96768, 2: 49408})
    assert attempts == [3]
    assert spec[5] == 3

    # Case 6: Fail closed with OutOfResources if every candidate stage exceeds hw_smem.
    with pytest.raises(combine_mod._TritonOutOfResources):
        _run_warmup(lowrank=320, dw=dw_320, hw_smem=49152, shared_by_stage={3: 111104, 2: 57600})


def test_ple_combine_down_launcher_dispatches_stage_wrapper_and_validates_spec(monkeypatch):
    import hyperflare_recipes.components.hyperconnection_combine as combine_mod

    hidden, tokens = 2560, 64
    res = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    cnv = torch.zeros_like(res)
    val = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    sg = torch.zeros((tokens, 4), dtype=torch.bfloat16)
    gain = torch.ones((4 * hidden,), dtype=torch.float32)
    dw = torch.zeros((336, 4 * hidden), dtype=torch.bfloat16)

    dispatched: list[object] = []

    def fake_wrap(kernel):
        dispatched.append(kernel)
        return { (8, 1, 1): lambda *_a, **_kw: None, (2, 1, 1): lambda *_a, **_kw: None }

    monkeypatch.setattr(torch.library, "wrap_triton", fake_wrap)

    cn_opts = {"EPS": 1e-6, "H": hidden, "S": 4, "DOWN_ROWS": 336, "OUT_ROWS": 324, "R": 320, "BM": 32, "BK": 64, "CHECK_M": False}
    red_opts = {"OUT_ROWS": 324, "R": 320, "S": 4, "HAS_NEXT_INJ": True, "BM": 32}

    # 6-tuple with stages=2 dispatches _ple_combine_down_factored_split4_s2
    dispatched.clear()
    launch_ple_combine_down_no_norm(res, cnv, val, sg, gain, dw, spec=((8, 1, 1), cn_opts, (2, 1, 1), red_opts, tokens, 2))
    assert dispatched[0] is combine_mod._ple_combine_down_factored_split4_s2

    # 6-tuple with stages=3 dispatches _ple_combine_down_factored_split4
    dispatched.clear()
    launch_ple_combine_down_no_norm(res, cnv, val, sg, gain, dw, spec=((8, 1, 1), cn_opts, (2, 1, 1), red_opts, tokens, 3))
    assert dispatched[0] is combine_mod._ple_combine_down_factored_split4

    # Legacy 5-tuple with R=320, BM=32 defaults safely to stages=2 wrapper
    dispatched.clear()
    launch_ple_combine_down_no_norm(res, cnv, val, sg, gain, dw, spec=((8, 1, 1), cn_opts, (2, 1, 1), red_opts, tokens))
    assert dispatched[0] is combine_mod._ple_combine_down_factored_split4_s2

    # Legacy 5-tuple with R=320, BM=16 defaults to stages=3 wrapper
    cn_opts_bm16 = {**cn_opts, "BM": 16}
    dispatched.clear()
    launch_ple_combine_down_no_norm(res, cnv, val, sg, gain, dw, spec=((8, 1, 1), cn_opts_bm16, (2, 1, 1), red_opts, tokens))
    assert dispatched[0] is combine_mod._ple_combine_down_factored_split4

    # Invalid stages or spec length fail closed
    with pytest.raises(ValueError, match="num_stages"):
        launch_ple_combine_down_no_norm(res, cnv, val, sg, gain, dw, spec=((8, 1, 1), cn_opts, (2, 1, 1), red_opts, tokens, 4))
    with pytest.raises(ValueError, match="5- or 6-element spec"):
        launch_ple_combine_down_no_norm(res, cnv, val, sg, gain, dw, spec=((8, 1, 1), cn_opts, (2, 1, 1), red_opts))  # type: ignore[arg-type]


def test_ple_combine_down_r320_bm16_sm120_ptx_zero_spills():
    import os
    import pathlib
    import re
    import shutil
    import subprocess
    import tempfile
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    import hyperflare_recipes.components.hyperconnection_combine as combine_mod

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    bm = combine_mod._ple_combine_down_block_m(320)
    assert bm == 16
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
    sig = {
        "RESIDUAL": "*bf16",
        "CONVOLVED": "*bf16",
        "VALUE": "*bf16",
        "SIG_GATE": "*bf16",
        "GAIN": "*fp32",
        "DOWN_W": "*bf16",
        "OUT": "*bf16",
        "INV_RMS": "*fp32",
        "PARTIAL": "*fp32",
        "ROWS": "i32",
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(9)}
    for num_stages in (3, 2):
        compiled = triton_compile(
            ASTSource(
                fn=combine_mod._ple_combine_down_factored_split4_kernel,
                signature=sig,
                constexprs={
                    "EPS": 1e-6,
                    "H": 2560,
                    "S": 4,
                    "DOWN_ROWS": 336,
                    "OUT_ROWS": 324,
                    "BM": bm,
                    "BK": 64,
                    "CHECK_M": False,
                    "R": 320,
                },
                attrs=attrs,
            ),
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": 4, "num_stages": num_stages},
        )
        assert int(compiled.metadata.shared) <= 101376, compiled.metadata.shared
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
        assert tuple(int(g) for g in match.groups()) == (0, 0, 0), res.stderr
