# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and recipe-wiring tests for SM120/SM121 decode PDL hyperconnection."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import hyperconnection_decode_pdl as pdl
from ignition.preparation.scratch import ScratchArena


class _FakeCudaTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        contiguous: bool = True,
        device: torch.device | None = None,
    ):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = torch.device("cuda:0") if device is None else device
        self._contiguous = contiguous

    def is_contiguous(self) -> bool:
        return self._contiguous


@pytest.mark.parametrize(
    "cap,expected_max",
    [
        ((12, 1), 64),
        ((12, 0), 32),
        ((10, 3), 32),
    ],
)
def test_decode_combine_mix_pdl_max_tokens_by_architecture(monkeypatch, cap, expected_max):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: cap)
    assert pdl.decode_combine_mix_pdl_max_tokens(torch.device("cuda:0")) == expected_max
    assert pdl.decode_combine_mix_pdl_max_tokens(torch.device("cpu")) == 32


@pytest.mark.parametrize("hidden_size,lowrank", [(2560, 320), (2048, 256)])
def test_supports_decode_combine_mix_pdl_bounds(monkeypatch, hidden_size, lowrank):
    w_down = _FakeCudaTensor((lowrank + 4, 4 * hidden_size))
    w_up = _FakeCudaTensor((4 * hidden_size, lowrank))
    cuda_dev = torch.device("cuda:0")
    monkeypatch.setattr(pdl, "get_active_sm_count", lambda _dev: 48)

    # SM121: supports 1..64, rejects 0 and 65.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    for tokens in (1, 32, 33, 40, 48, 64):
        assert pdl.supports_decode_combine_mix_pdl(
            tokens, tokens, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
        ) is True
    for bad_tokens in (0, 65):
        assert pdl.supports_decode_combine_mix_pdl(
            bad_tokens, bad_tokens, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
        ) is False
    assert pdl.supports_decode_combine_mix_pdl(
        40, 32, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
    ) is False

    # SM120: remains capped at 1..32, rejects 33..64.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    assert pdl.supports_decode_combine_mix_pdl(
        32, 32, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
    ) is True
    for sm121_only_tokens in (33, 40, 64):
        assert pdl.supports_decode_combine_mix_pdl(
            sm121_only_tokens, sm121_only_tokens, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
        ) is False

    # SM103 and CPU remain rejected.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    assert pdl.supports_decode_combine_mix_pdl(
        16, 16, hidden_size, lowrank, w_down, w_up, cuda_dev, has_next_injection=True
    ) is False
    assert pdl.supports_decode_combine_mix_pdl(
        16, 16, hidden_size, lowrank, w_down, w_up, torch.device("cpu"), has_next_injection=True
    ) is False


@pytest.mark.parametrize(
    "cap,bad_tokens",
    [
        ((12, 0), 33),
        ((12, 0), 40),
        ((12, 1), 0),
        ((12, 1), 65),
    ],
)
def test_warmup_decode_combine_mix_pdl_rejects_above_arch_cap(monkeypatch, cap, bad_tokens):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: cap)
    with pytest.raises(ValueError, match="decode PDL combine_mix supports"):
        pdl.warmup_decode_combine_mix_pdl(
            tokens=bad_tokens,
            hidden_size=2560,
            lowrank=320,
            has_next_injection=True,
            fuse_mlp=False,
            eps=1e-6,
            device=torch.device("cuda:0"),
        )


@pytest.mark.parametrize(
    "cap,tokens,expected_allow",
    [
        ((12, 1), 40, True),
        ((12, 1), 64, True),
        ((12, 1), 65, False),
        ((12, 0), 32, True),
        ((12, 0), 40, False),
    ],
)
def test_qwen38_decoder_and_mtp_wire_decode_combine_mix_arch_cap(monkeypatch, cap, tokens, expected_allow):
    """PreparedDecoder and PreparedMTP gate allow_combine_mix using the architecture cap."""
    from hyperflare_recipes.components import (
        embedding as embedding_mod,
        gated_delta as gdn_mod,
        linear as linear_mod,
    )
    from hyperflare_recipes.recipes.qwen38 import (
        attention as attention_mod,
        decoder as decoder_mod,
        hyperconnection as hc_mod,
        moe as moe_mod,
        mtp as mtp_mod,
        ple as ple_mod,
    )
    from ignition.components import sampling as sampling_mod

    fake_cuda = SimpleNamespace(type="cuda", index=0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: cap)
    for fn_name in ("zeros", "ones", "empty", "full", "arange", "tensor"):
        orig_fn = getattr(torch, fn_name)
        monkeypatch.setattr(
            torch,
            fn_name,
            lambda *a, _orig=orig_fn, device=None, **kw: _orig(
                *a, device="cpu" if device is fake_cuda else device, **kw
            ),
        )

    decoder_calls: list[dict] = []
    mtp_calls: list[dict] = []

    class _CudaDeviceTensor:
        def __init__(self, backing: torch.Tensor):
            self._backing = backing
            self.device = fake_cuda
            self.shape = backing.shape
            self.dtype = backing.dtype
            self.nbytes = backing.nbytes

        def is_contiguous(self) -> bool:
            return self._backing.is_contiguous()

        def data_ptr(self) -> int:
            return self._backing.data_ptr()

        def __getitem__(self, item):
            return self._backing[item]

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.scratch = SimpleNamespace(output=torch.zeros((tokens, 2560)))
            self.output = torch.zeros((tokens, 2560))
            self.all_inputs_encoded = False
            self.accepts_input_encoded = False
            self.experts = SimpleNamespace(reduces_into_shared=False)
            self.gate = SimpleNamespace(outputs_mxfp8=False)
            self.norm_gain = torch.ones((10240,), dtype=torch.float32)
            self.eps = 1e-6

        def prepare_embed_init(self):
            return False

        def prepare_residual_down_mix(self, *args, **kwargs):
            return False

        def prepare_residual_norm(self, *args, **kwargs):
            return None

    class _RecordingDecoderHC(_StubOp):
        def prepare_combine_norm(self, *args, **kwargs):
            decoder_calls.append(kwargs)

    class _RecordingMtpHC(_StubOp):
        def prepare_combine_norm(self, *args, **kwargs):
            mtp_calls.append(kwargs)

    monkeypatch.setattr(embedding_mod, "PreparedEmbedding", _StubOp)
    monkeypatch.setattr(attention_mod, "PreparedAttention", _StubOp)
    monkeypatch.setattr(gdn_mod, "PreparedGDN", _StubOp)
    monkeypatch.setattr(moe_mod, "PreparedQwenMoe", _StubOp)
    monkeypatch.setattr(ple_mod, "PreparedPLE", _StubOp)
    monkeypatch.setattr(linear_mod, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(linear_mod, "QuantizedProjection", _StubOp)
    monkeypatch.setattr(sampling_mod, "PreparedCompletion", lambda *a, **kw: SimpleNamespace(prepare=lambda: None))
    monkeypatch.setattr(
        sampling_mod,
        "PreparedSampling",
        lambda *a, **kw: SimpleNamespace(broadcast_tensors=(), prepare=lambda: None, attach_broadcast=lambda b: b),
    )

    # 1. PreparedDecoder in decode mode.
    monkeypatch.setattr(hc_mod, "PreparedHyperconnection", _RecordingDecoderHC)

    @dataclass(frozen=True)
    class _DummyHCScratch:
        block_input: torch.Tensor

    class _DecoderScratch:
        def __init__(self, n: int):
            self.embedding = torch.zeros((n, 2560))
            self.residual = _CudaDeviceTensor(torch.zeros((n, 10240)))
            self.hidden = _CudaDeviceTensor(torch.zeros((n, 2560)))
            self.sample_hidden = torch.zeros((1, 2560))
            self.logits = torch.zeros((1, 16))
            self.local_logits = torch.zeros((1, 8))
            self.hyperconnection = _DummyHCScratch(block_input=torch.zeros((n, 2560)))
            self.gdn = object()
            self.qsa = object()
            self.ple = object()
            self.moe = object()

        def rows(self, n: int, seqs: int):
            return _DecoderScratch(n)

    def _make_layer():
        ple = SimpleNamespace(key_proj=SimpleNamespace(weight=None), value_proj=SimpleNamespace(weight=None))
        return SimpleNamespace(
            attn_hyper_connection=SimpleNamespace(
                input_mix_weight_down=SimpleNamespace(weight=torch.empty((320, 10240)))
            ),
            mlp_hyper_connection=object(),
            self_attn=object(),
            linear_attn=object(),
            ple=ple,
        )

    language = SimpleNamespace(
        embed_tokens=SimpleNamespace(weight=None),
        layers=[_make_layer(), _make_layer()],
        hyper_connection_mixer=object(),
    )
    weights = SimpleNamespace(
        tree=SimpleNamespace(model=SimpleNamespace(language_model=language), lm_head=SimpleNamespace(weight=None)),
        layers=[SimpleNamespace(attention={}, moe=SimpleNamespace()) for _ in range(2)],
        shard=SimpleNamespace(rank=0, world_size=1),
    )
    state = SimpleNamespace(
        tokens=tokens,
        rows=1,
        mode="decode",
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros((4,), dtype=torch.int32),
            row_generations=torch.zeros((4,), dtype=torch.int64),
            live_rows=torch.zeros((1,), dtype=torch.int32),
            sample_enabled=torch.zeros((4,), dtype=torch.int32),
        ),
        requests=object(),
        ple=SimpleNamespace(token_ids=None),
        gdn=SimpleNamespace(num_tokens=None),
        qsa=SimpleNamespace(main_block_table=torch.full((1, 2), -1, dtype=torch.int32)),
        gdn_partitions=None,
        pool=SimpleNamespace(
            layout=SimpleNamespace(speculative_tokens=0),
            gdn={0: None, 1: None},
            ple_convolution=None,
        ),
        prepare_hidden=lambda *a, **kw: None,
        prepare_rope_delta=lambda *a, **kw: None,
        prepare_residual=lambda *a, **kw: None,
    )
    decoder_mod.PreparedDecoder(
        weights, _DecoderScratch(tokens), state, {}, None, None, ScratchArena("cpu"),
        None, None, None, session=None, name=f"decode{tokens}",
    )
    assert decoder_calls, "PreparedDecoder did not call prepare_combine_norm"
    assert all(call["allow_combine_mix"] is expected_allow for call in decoder_calls)
    mlp_calls = [call for call in decoder_calls if call["name"].endswith(".mlp_combine_norm")]
    assert mlp_calls and all(call["fuse_mlp"] is expected_allow for call in mlp_calls)

    # 2. PreparedMTP.
    monkeypatch.setattr(mtp_mod, "PreparedHyperconnection", _RecordingMtpHC)
    monkeypatch.setattr(mtp_mod, "PreparedEmbedding", _StubOp)
    monkeypatch.setattr(mtp_mod, "PreparedMTPFeedback", _StubOp)
    monkeypatch.setattr(mtp_mod, "PreparedAttention", _StubOp)
    monkeypatch.setattr(mtp_mod, "PreparedQwenMoe", _StubOp)
    monkeypatch.setattr(mtp_mod, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(mtp_mod, "QuantizedProjection", _StubOp)

    mtp_scratch = SimpleNamespace(
        embedding_ids=torch.zeros((tokens,), dtype=torch.int64),
        embedding=torch.zeros((tokens, 2560), dtype=torch.bfloat16),
        residual=_CudaDeviceTensor(torch.zeros((tokens, 10240), dtype=torch.bfloat16)),
        hidden=torch.zeros((tokens, 2560), dtype=torch.bfloat16),
        selected_hidden=torch.zeros((1, 2560), dtype=torch.bfloat16),
        logits=torch.zeros((1, 16), dtype=torch.float32),
        local_logits=torch.zeros((1, 16), dtype=torch.float32),
        hyperconnection=_DummyHCScratch(block_input=torch.zeros((tokens, 2560), dtype=torch.bfloat16)),
        qsa=SimpleNamespace(output=torch.zeros((tokens, 2560), dtype=torch.bfloat16)),
        moe=object(),
    )
    mtp_layer = SimpleNamespace(
        attn_hyper_connection=object(),
        mlp_hyper_connection=object(),
        self_attn=object(),
    )
    mtp_weights = SimpleNamespace(
        module=SimpleNamespace(layers=[mtp_layer], hyper_connection_mixer=object()),
        embedding=torch.empty((16, 2560), dtype=torch.bfloat16),
        attention={},
        moe=SimpleNamespace(),
        draft_head=None,
        lm_head=torch.empty((16, 2560), dtype=torch.bfloat16),
    )
    token_ids = _CudaDeviceTensor(torch.zeros((tokens,), dtype=torch.int64))
    target_hidden = _CudaDeviceTensor(torch.zeros((tokens, 10240), dtype=torch.bfloat16))
    metadata = SimpleNamespace(request_ids=_CudaDeviceTensor(torch.zeros((tokens,), dtype=torch.int32)))
    output_indices = _CudaDeviceTensor(torch.zeros((1,), dtype=torch.int64))
    mtp_mod.PreparedMTP(
        mtp_weights, mtp_scratch, token_ids, target_hidden, object(), metadata, object(),
        ScratchArena("cpu"), output_indices=output_indices, session=None, name=f"mtp{tokens}",
    )
    assert len(mtp_calls) == 1
    assert mtp_calls[0]["allow_combine_mix"] is expected_allow


def test_get_compiled_rejects_m_over_32_on_non_sm121(monkeypatch):
    """Defense-in-depth: direct _get_compiled rejects M>32 on non-SM121 devices."""
    import contextlib
    from hyperflare_recipes.components import hyperconnection_decode_pdl as hc_pdl

    monkeypatch.setattr(hc_pdl, "decode_combine_mix_pdl_max_tokens", lambda _d: 32)
    monkeypatch.setattr(torch.cuda, "device", lambda _idx: contextlib.nullcontext())
    # Pre-populate the combine_norm cache entry so _get_compiled reaches the Down branch.
    key_cn = ("cn", 0, 2560, False, False)
    monkeypatch.setitem(hc_pdl._CACHE, key_cn, object())
    monkeypatch.delitem(
        hc_pdl._CACHE, ("dn", 0, 10240, 320, True, False, 40, False), raising=False
    )
    with pytest.raises(ValueError, match="at most 32 tokens"):
        hc_pdl._get_compiled(
            device=torch.device("cuda", 0),
            tokens=40,
            hidden_size=2560,
            lowrank=320,
            has_next_injection=True,
            fuse_mlp=False,
            eps=1e-6,
            use_m1=False,
            use_pdl=False,
        )


def test_down_dsmem16_pdl_kernel_ast_orders_pdl_wait_before_gmem_and_launch():
    """DownDsmem16Pdl.kernel waits on prior PDL before global loads and _pdl_launch."""
    import ast
    import inspect
    from hyperflare_recipes.components import hyperconnection_decode_pdl as hc_pdl

    src = inspect.getsource(hc_pdl.DownDsmem16Pdl.kernel)
    tree = ast.parse(inspect.cleandoc(src))
    wait_lines = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_pdl_wait"
    ]
    launch_lines = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_pdl_launch"
    ]
    gmem_lines = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id.startswith(("ld_global", "st_global"))
    ]
    assert wait_lines, "DownDsmem16Pdl.kernel must emit _pdl_wait()"
    assert launch_lines, "DownDsmem16Pdl.kernel must emit _pdl_launch()"
    assert gmem_lines, "DownDsmem16Pdl.kernel must emit global loads"
    assert min(wait_lines) < min(launch_lines)
    assert min(wait_lines) < min(gmem_lines)


def test_decode_pdl_contract_defaults_and_search_space_invariants():
    """Every reachable geometry/device has a valid default_config inside default and audit spaces."""
    from b12x.preparation import DetectedDevice, DeviceIdentity, FrozenMapping

    contract = pdl.DECODE_COMBINE_MIX_PDL_CONTRACT
    assert contract.candidate_contract_version == 2
    sm121_48 = DeviceIdentity("nvidia", (12, 1), 48, "gb10")
    devices = (
        None,
        DetectedDevice(ordinal=None, identity=None),
        DetectedDevice(ordinal=0, identity=sm121_48),
        DeviceIdentity("nvidia", (12, 0), 170, "rtx5090"),
        sm121_48,
        DeviceIdentity("nvidia", (12, 1), 44, "rtx_spark"),
        DeviceIdentity("nvidia", (12, 1), 40, "n1x"),
        DeviceIdentity("nvidia", (12, 1), 2, "green_2sm"),
        DeviceIdentity("nvidia", (12, 1), 1, "green_1sm"),
    )
    shapes = (
        (1, 2048, 256),
        (1, 2560, 320),
        (2, 2560, 320),
        (8, 2048, 256),
        (16, 2560, 320),
        (24, 2560, 320),
        (32, 2048, 256),
        (33, 2560, 320),
        (40, 2560, 320),
        (64, 2048, 256),
        (40, 3072, 384),
        (16, 4096, 512),
    )
    for tokens, hidden_size, lowrank in shapes:
        for dev in devices:
            q_def = pdl.DecodeCombineMixPdlQuery(
                tokens=tokens,
                hidden_size=hidden_size,
                lowrank=lowrank,
                has_next_injection=True,
                fuse_mlp=(tokens == 40),
                use_pdl=True,
                autotune_effort="default",
            )
            q_aud = pdl.DecodeCombineMixPdlQuery(
                tokens=tokens,
                hidden_size=hidden_size,
                lowrank=lowrank,
                has_next_injection=True,
                fuse_mlp=(tokens == 40),
                use_pdl=True,
                autotune_effort="audit",
            )
            default_cfg = contract.default_config(q_def, dev)
            contract.validate_query(q_def, dev)
            contract.validate_config(q_def, default_cfg, dev)
            encoded = contract.encode_config(default_cfg)
            assert contract.decode_config(FrozenMapping(encoded)) == default_cfg
            assert set(contract.encode_query(q_def)) == contract.query_fields

            def_choices = [cfg for _, cfg in contract.choices(q_def, dev)]
            aud_choices = [cfg for _, cfg in contract.choices(q_aud, dev)]
            assert default_cfg in def_choices
            assert set(def_choices) <= set(aud_choices)
            ident = dev.identity if isinstance(dev, DetectedDevice) else dev
            if ident is not None:
                assert all(cfg.down_split_k <= ident.sm_count for cfg in aud_choices)

            # Verify exact origin/main default schedule when sm_count >= 4 (or device=None).
            assert default_cfg.cn_warps == 8
            assert default_cfg.gate_warps == 4
            if tokens == 1:
                assert default_cfg.down_variant == "m1"
                assert default_cfg.down_split_k == 1
                assert default_cfg.down_warps == (5 if hidden_size == 2560 else 4)
            else:
                expected_variant = "dsmem16" if tokens > 32 else "dsmem8"
                assert default_cfg.down_variant == expected_variant
                assert default_cfg.down_warps == 8
                if ident is None or ident.sm_count >= 4:
                    assert default_cfg.down_split_k == 4
                elif ident.sm_count >= 2:
                    assert default_cfg.down_split_k == 2
                else:
                    assert default_cfg.down_split_k == 1


def test_decode_pdl_contract_reachability_and_rejection():
    """Contract prunes SM121 measured geometries cleanly while keeping SM120, audit, and overrides intact."""
    from b12x.preparation import DetectedDevice, DeviceIdentity

    contract = pdl.DECODE_COMBINE_MIX_PDL_CONTRACT
    sm120 = DeviceIdentity("nvidia", (12, 0), 170, "rtx5090")
    sm121_48 = DeviceIdentity("nvidia", (12, 1), 48, "gb10")
    sm121_40 = DeviceIdentity("nvidia", (12, 1), 40, "n1x")
    sm121_2 = DeviceIdentity("nvidia", (12, 1), 2, "green_2sm")
    sm103 = DeviceIdentity("nvidia", (10, 3), 132, "b200")

    # SM120 can plan M=33..64 via the contract; SM103 (bare or wrapped in DetectedDevice) is rejected.
    q_m40 = pdl.DecodeCombineMixPdlQuery(tokens=40, hidden_size=2560, lowrank=320, autotune_effort="default")
    contract.validate_query(q_m40, sm120)
    with pytest.raises(ValueError, match="SM120\\+"):
        contract.validate_query(q_m40, sm103)
    with pytest.raises(ValueError, match="SM120\\+"):
        contract.validate_query(q_m40, DetectedDevice(ordinal=0, identity=sm103))

    # At M=16 on SM120 and device=None, default search keeps all 12 candidates unchanged.
    q_m16 = pdl.DecodeCombineMixPdlQuery(tokens=16, hidden_size=2560, lowrank=320, autotune_effort="default")
    for unpruned_dev in (sm120, None, DetectedDevice(ordinal=None, identity=None)):
        sm120_choices = [cfg for _, cfg in contract.choices(q_m16, unpruned_dev)]
        assert len(sm120_choices) == 12
        assert any(c.down_variant == "dsmem8" and c.down_split_k == 4 and c.down_warps == 8 for c in sm120_choices)
        assert any(c.down_variant == "dsmem16" and c.down_split_k == 4 and c.down_warps == 8 for c in sm120_choices)
        assert any(c.down_variant == "dsmem16" and c.down_split_k == 1 and c.down_warps == 8 for c in sm120_choices)
        assert all(c.down_warps == 8 for c in sm120_choices)
        assert any(c.cn_warps == 10 for c in sm120_choices)
        assert any(c.gate_warps == 8 for c in sm120_choices)

    # On SM121 measured geometries ((2048, 256) and (2560, 320)), default search pins
    # gate_warps=4 and down_split_k=default_sk while keeping cn_warps>=8 and dsmem8/dsmem16.
    for sm121_dev in (sm121_40, sm121_48, DetectedDevice(ordinal=0, identity=sm121_48)):
        def_choices = [cfg for _, cfg in contract.choices(q_m16, sm121_dev)]
        assert len(def_choices) == 4
        assert any(c.down_variant == "dsmem8" and c.down_split_k == 4 and c.down_warps == 8 for c in def_choices)
        assert any(c.down_variant == "dsmem16" and c.down_split_k == 4 and c.down_warps == 8 for c in def_choices)
        assert any(c.cn_warps == 10 for c in def_choices)
        assert all(c.down_warps == 8 and c.down_split_k == 4 and c.gate_warps == 4 for c in def_choices)

    # Exact SM121 default candidate counts across measured geometries; audit retains pruned configs.
    assert len(list(contract.choices(pdl.DecodeCombineMixPdlQuery(tokens=1, hidden_size=2560, lowrank=320), sm121_48))) == 4
    assert len(list(contract.choices(pdl.DecodeCombineMixPdlQuery(tokens=40, hidden_size=2560, lowrank=320), sm121_48))) == 2
    assert len(list(contract.choices(pdl.DecodeCombineMixPdlQuery(tokens=1, hidden_size=2048, lowrank=256), sm121_48))) == 2
    assert len(list(contract.choices(pdl.DecodeCombineMixPdlQuery(tokens=16, hidden_size=2048, lowrank=256), sm121_48))) == 2
    assert len(list(contract.choices(pdl.DecodeCombineMixPdlQuery(tokens=40, hidden_size=2048, lowrank=256), sm121_48))) == 1

    q_m16_audit = replace(q_m16, autotune_effort="audit")
    aud_choices = [cfg for _, cfg in contract.choices(q_m16_audit, sm121_48)]
    assert len(aud_choices) == 108
    assert any(c.down_variant == "dsmem16" and c.down_split_k == 1 and c.down_warps == 8 for c in aud_choices)
    assert any(c.gate_warps == 8 for c in aud_choices)

    # Unmeasured SM121 geometries keep the full unpruned default search space unchanged.
    q_m16_3072 = pdl.DecodeCombineMixPdlQuery(tokens=16, hidden_size=3072, lowrank=384, autotune_effort="default")
    sm121_3072_choices = [cfg for _, cfg in contract.choices(q_m16_3072, sm121_48)]
    assert any(c.gate_warps == 8 for c in sm121_3072_choices)
    assert any(c.down_variant == "dsmem16" and c.down_split_k == 1 for c in sm121_3072_choices)

    # Audit-only pins (cn_warps=4, gate_warps=2, gate_warps=8, dsmem16 sk=1) pass validate_config on default queries.
    for audit_pin in (
        pdl.DecodeCombineMixPdlConfig(
            cn_warps=4, down_variant="dsmem16", down_split_k=2, down_warps=4, gate_warps=2
        ),
        pdl.DecodeCombineMixPdlConfig(
            cn_warps=8, down_variant="dsmem16", down_split_k=1, down_warps=8, gate_warps=8
        ),
    ):
        contract.validate_config(q_m16, audit_pin, sm121_40)
        contract.validate_config(q_m16, audit_pin, DetectedDevice(ordinal=0, identity=sm121_48))

    # Illegal configs fail closed.
    bad_cluster = pdl.DecodeCombineMixPdlConfig(
        cn_warps=8, down_variant="dsmem16", down_split_k=4, down_warps=8, gate_warps=4
    )
    with pytest.raises(ValueError):
        contract.validate_config(q_m16, bad_cluster, sm121_2)

    q_m24 = pdl.DecodeCombineMixPdlQuery(tokens=24, hidden_size=2560, lowrank=320, autotune_effort="audit")
    bad_dsmem8_w4 = pdl.DecodeCombineMixPdlConfig(
        cn_warps=8, down_variant="dsmem8", down_split_k=4, down_warps=4, gate_warps=4
    )
    with pytest.raises(ValueError):
        contract.validate_config(q_m24, bad_dsmem8_w4, sm121_40)

    bad_dsmem8_m40 = pdl.DecodeCombineMixPdlConfig(
        cn_warps=8, down_variant="dsmem8", down_split_k=4, down_warps=8, gate_warps=4
    )
    with pytest.raises(ValueError):
        contract.validate_config(q_m40, bad_dsmem8_m40, sm121_40)

    # Invalid queries fail closed.
    for bad_q in (
        pdl.DecodeCombineMixPdlQuery(tokens=0, hidden_size=2560, lowrank=320),
        pdl.DecodeCombineMixPdlQuery(tokens=65, hidden_size=2560, lowrank=320),
        pdl.DecodeCombineMixPdlQuery(tokens=16, hidden_size=512, lowrank=320),
        pdl.DecodeCombineMixPdlQuery(tokens=16, hidden_size=2500, lowrank=320),
        pdl.DecodeCombineMixPdlQuery(tokens=16, hidden_size=2560, lowrank=64),
        pdl.DecodeCombineMixPdlQuery(tokens=16, hidden_size=2560, lowrank=300),
    ):
        with pytest.raises(ValueError):
            contract.validate_query(bad_q, sm121_40)


def test_decode_pdl_kernel_classes_and_smem_annotations_on_cpu():
    """Kernel classes construct cleanly for every legal warp/split_k setting and omit part SMEM at split_k=1."""
    cn8 = pdl.CombineNormMlpPdl(hidden_size=2560, warps=8)
    cn10 = pdl.CombineNormMlpPdl(hidden_size=2560, warps=10)
    cn12 = pdl.CombineNormMlpPdl(hidden_size=3072, warps=12)
    assert cn8.iters == 2 and cn8.threads == 256
    assert cn10.iters == 1 and cn10.threads == 320
    assert cn12.iters == 1 and cn12.threads == 384

    m1_5 = pdl.DownM1Pdl(k=10240, lowrank=320, warps=5)
    m1_4 = pdl.DownM1Pdl(k=10240, lowrank=320, warps=4)
    m1_8 = pdl.DownM1Pdl(k=8192, lowrank=256, warps=8)
    assert m1_5.steps == 4 and m1_4.steps == 5 and m1_8.steps == 2

    for cls in (pdl.DownDsmemPdl, pdl.DownDsmem16Pdl):
        k_sk1 = cls(k=10240, lowrank=320, max_rows=16, split_k=1, warps=8)
        k_sk2 = cls(k=10240, lowrank=320, max_rows=16, split_k=2, warps=4)
        k_sk4 = cls(k=10240, lowrank=320, max_rows=16, split_k=4, warps=8)
        assert "part" not in k_sk1._smem_cls()._annotations
        assert "part" in k_sk2._smem_cls()._annotations
        assert "part" in k_sk4._smem_cls()._annotations

    assert pdl.GateNoSyncPdl(hidden_size=2560, lowrank=320, max_rows=40, warps=2).grid_x == 320
    assert pdl.GateNoSyncPdl(hidden_size=2560, lowrank=320, max_rows=40, warps=4).grid_x == 160
    assert pdl.GateNoSyncPdl(hidden_size=2560, lowrank=320, max_rows=40, warps=8).grid_x == 80


def test_decode_pdl_cache_keys_and_compile_job_deduplication():
    """Every compile-bound knob produces a distinct cache key and CompileJobs deduplicate cleanly."""
    from b12x.preparation import DeviceIdentity, plan_compile_jobs

    assert pdl._cn_cache_key(0, 2560, False, True, 8) != pdl._cn_cache_key(0, 2560, False, True, 10)
    assert pdl._cn_cache_key(0, 2560, False, True, 8) != pdl._cn_cache_key(0, 2560, False, False, 8)
    assert pdl._dn_cache_key(0, 10240, 320, True, "dsmem8", 16, 4, 8, True) != pdl._dn_cache_key(
        0, 10240, 320, True, "dsmem16", 16, 4, 8, True
    )
    assert pdl._dn_cache_key(0, 10240, 320, True, "dsmem16", 16, 4, 8, True) != pdl._dn_cache_key(
        0, 10240, 320, True, "dsmem16", 16, 2, 8, True
    )
    assert pdl._dn_cache_key(0, 10240, 320, True, "dsmem16", 16, 2, 8, True) != pdl._dn_cache_key(
        0, 10240, 320, True, "dsmem16", 16, 2, 4, True
    )
    assert pdl._gt_cache_key(0, 2560, 320, 16, 4, True) != pdl._gt_cache_key(0, 2560, 320, 16, 8, True)

    sm121_48 = DeviceIdentity("nvidia", (12, 1), 48, "gb10")
    sm120_170 = DeviceIdentity("nvidia", (12, 0), 170, "rtx5090")
    q_m16 = pdl.DecodeCombineMixPdlQuery(tokens=16, hidden_size=2560, lowrank=320, autotune_effort="default")
    plan = pdl.plan_decode_combine_mix_pdl(q_m16, device=torch.device("cuda:0"))
    choices = [cfg for _, cfg in pdl.DECODE_COMBINE_MIX_PDL_CONTRACT.choices(q_m16, sm121_48)]
    unique_jobs = set()
    for cfg in choices:
        jobs = plan_compile_jobs(plan, cfg, SimpleNamespace(ordinal=0))
        assert len(jobs) == 3
        for job in jobs:
            mod_name, fn_name = job.factory.split(":")
            assert mod_name == "hyperflare_recipes.components.hyperconnection_decode_pdl"
            assert callable(getattr(pdl, fn_name))
            unique_jobs.add(job)
    # SM121 measured (2560, 320): 4 default candidates share 2 cn + 2 down + 1 gate = 5 unique CompileJobs.
    assert len(choices) == 4
    assert len(unique_jobs) == 5

    # SM120 keeps all 12 default candidates sharing 2 cn + 3 down + 2 gate = 7 unique CompileJobs.
    sm120_choices = [cfg for _, cfg in pdl.DECODE_COMBINE_MIX_PDL_CONTRACT.choices(q_m16, sm120_170)]
    sm120_jobs = {
        job
        for cfg in sm120_choices
        for job in plan_compile_jobs(plan, cfg, SimpleNamespace(ordinal=0))
    }
    assert len(sm120_choices) == 12
    assert len(sm120_jobs) == 7


def test_decode_pdl_active_sm_scaling_and_cpu_guards(monkeypatch):
    """Warmup scales split_k to active SMs, tunable predicate widens safely, and CPU identity never initializes CUDA."""
    cuda_dev = torch.device("cuda:0")
    w_down_2560 = _FakeCudaTensor((324, 10240))
    w_up_2560 = _FakeCudaTensor((10240, 320))
    w_down_3072 = _FakeCudaTensor((388, 12288))
    w_up_3072 = _FakeCudaTensor((12288, 384))

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    monkeypatch.setattr(pdl, "get_active_sm_count", lambda _dev: 2)
    assert pdl.supports_decode_combine_mix_pdl(
        16, 16, 2560, 320, w_down_2560, w_up_2560, cuda_dev, has_next_injection=True
    ) is True
    assert pdl.supports_tunable_decode_combine_mix_pdl(
        40, 40, 3072, 384, w_down_3072, w_up_3072, cuda_dev, has_next_injection=True
    ) is True

    monkeypatch.setattr(pdl, "get_active_sm_count", lambda _dev: 0)
    assert pdl.supports_decode_combine_mix_pdl(
        16, 16, 2560, 320, w_down_2560, w_up_2560, cuda_dev, has_next_injection=True
    ) is False

    # Warmup scales default split_k to 2 on a 2-SM partition and 1 on a 1-SM partition.
    compiled_calls: list[dict] = []
    monkeypatch.setattr(pdl, "sm120_consumer_pdl_enabled", lambda _dev, default=True: True)
    monkeypatch.setattr(pdl, "_get_compiled", lambda **kw: compiled_calls.append(kw) or (None, None, None))
    for sms, expected_sk in ((48, 4), (40, 4), (2, 2), (1, 1)):
        monkeypatch.setattr(pdl, "get_active_sm_count", lambda _dev, _s=sms: _s)
        spec = pdl.warmup_decode_combine_mix_pdl(
            tokens=16, hidden_size=2560, lowrank=320, has_next_injection=True,
            fuse_mlp=False, eps=1e-6, device=cuda_dev,
        )
        assert spec.down_split_k == expected_sk
        assert compiled_calls[-1]["down_split_k"] == expected_sk

    # Explicit config with split_k=4 on a 2-SM partition fails closed.
    monkeypatch.setattr(pdl, "get_active_sm_count", lambda _dev: 2)
    with pytest.raises(ValueError):
        pdl.warmup_decode_combine_mix_pdl(
            tokens=16, hidden_size=2560, lowrank=320, has_next_injection=True,
            fuse_mlp=False, eps=1e-6, device=cuda_dev,
            config=pdl.DecodeCombineMixPdlConfig(
                cn_warps=8, down_variant="dsmem16", down_split_k=4, down_warps=8, gate_warps=4
            ),
        )

    # _device_identity_for_decode_pdl handles CPU and CPU-only torch AssertionError cleanly.
    assert pdl._device_identity_for_decode_pdl(torch.device("cpu")) is None
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _dev: (_ for _ in ()).throw(AssertionError("Torch not compiled with CUDA enabled")),
    )
    assert pdl._device_identity_for_decode_pdl(cuda_dev) is None


def test_decode_pdl_spec_legacy_compat_and_owner_free_prepare_call():
    """Legacy 8-field DecodeCombineMixPdlSpec resolves defaults and prepare_call keeps owners=()."""
    legacy_m1 = pdl.DecodeCombineMixPdlSpec(
        tokens=1, hidden_size=2560, lowrank=320,
        has_next_injection=True, fuse_mlp=False, eps=1e-6, use_m1=True, use_pdl=True,
    )
    assert legacy_m1.resolved_config() == pdl.DecodeCombineMixPdlConfig(
        cn_warps=8, down_variant="m1", down_split_k=1, down_warps=5, gate_warps=4
    )
    legacy_m40 = pdl.DecodeCombineMixPdlSpec(
        tokens=40, hidden_size=2560, lowrank=320,
        has_next_injection=True, fuse_mlp=True, eps=1e-6, use_m1=False, use_pdl=True,
    )
    assert legacy_m40.resolved_config() == pdl.DecodeCombineMixPdlConfig(
        cn_warps=8, down_variant="dsmem16", down_split_k=4, down_warps=8, gate_warps=4
    )

    state = pdl.DecodeCombineMixPdlState(
        query=pdl.DecodeCombineMixPdlQuery(tokens=4, hidden_size=2560, lowrank=320),
        config=pdl.DecodeCombineMixPdlConfig(
            cn_warps=8, down_variant="dsmem8", down_split_k=4, down_warps=8, gate_warps=4
        ),
        spec=pdl.DecodeCombineMixPdlSpec(
            tokens=4, hidden_size=2560, lowrank=320,
            has_next_injection=True, fuse_mlp=False, eps=1e-6, use_m1=False, use_pdl=True,
        ),
        k_cn=None,
        k_dn=None,
        k_gt=None,
    )
    z = torch.zeros((4, 10240), dtype=torch.bfloat16)
    call = pdl.prepare_decode_combine_mix_pdl_call(
        state,
        residual=z,
        block_out=torch.zeros((4, 2560), dtype=torch.bfloat16),
        injection=torch.zeros((4, 4), dtype=torch.bfloat16),
        norm_gain=torch.ones((10240,), dtype=torch.float32),
        w_down=torch.zeros((324, 10240), dtype=torch.bfloat16),
        w_up=torch.zeros((10240, 320), dtype=torch.bfloat16),
    )
    assert call.owners == ()


def test_decode_pdl_contract_rejects_non_canonical_effort_and_bool_config_fields():
    """validate_query rejects enum/uppercase efforts; config validation rejects bool-as-int fields."""
    from b12x.preparation import AutotuneEffort, DeviceIdentity, FrozenMapping

    contract = pdl.DECODE_COMBINE_MIX_PDL_CONTRACT
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "gb10")
    for bad_effort in ("DEFAULT", "off ", "fast", AutotuneEffort.DEFAULT):
        q = pdl.DecodeCombineMixPdlQuery(
            tokens=16, hidden_size=2560, lowrank=320, autotune_effort=bad_effort  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError, match="autotune_effort"):
            contract.validate_query(q, sm121)

    q_ok = pdl.DecodeCombineMixPdlQuery(tokens=16, hidden_size=2560, lowrank=320, autotune_effort="default")
    bad_bool_cfg = pdl.DecodeCombineMixPdlConfig(
        cn_warps=True, down_variant="dsmem16", down_split_k=4, down_warps=8, gate_warps=4  # type: ignore[arg-type]
    )
    with pytest.raises(TypeError, match="cn_warps"):
        contract.validate_config(q_ok, bad_bool_cfg, sm121)
    with pytest.raises(TypeError, match="down_split_k"):
        pdl.DecodeCombineMixPdlConfig.from_config(
            FrozenMapping(
                {
                    "cn_warps": 8,
                    "down_variant": "dsmem16",
                    "down_split_k": True,
                    "down_warps": 8,
                    "gate_warps": 4,
                }
            )
        )


def test_make_decode_combine_mix_pdl_query_effort_defaults_and_validation(monkeypatch):
    """make_decode_combine_mix_pdl_query defaults to 'default', ignores env overrides, and rejects invalid efforts."""
    from b12x.preparation import AutotuneEffort

    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    q_default = pdl.make_decode_combine_mix_pdl_query(tokens=16, hidden_size=2560, lowrank=320)
    assert q_default.autotune_effort == "default"
    assert not hasattr(pdl, "_active_autotune_effort")

    for effort, expected in (
        ("off", "off"),
        ("default", "default"),
        ("audit", "audit"),
        (AutotuneEffort.OFF, "off"),
        (AutotuneEffort.DEFAULT, "default"),
        (AutotuneEffort.AUDIT, "audit"),
    ):
        q = pdl.make_decode_combine_mix_pdl_query(
            tokens=16, hidden_size=2560, lowrank=320, autotune_effort=effort
        )
        assert q.autotune_effort == expected

    for bad_effort in ("DEFAULT", "fast", "", None):
        with pytest.raises(ValueError):
            pdl.make_decode_combine_mix_pdl_query(
                tokens=16, hidden_size=2560, lowrank=320, autotune_effort=bad_effort  # type: ignore[arg-type]
            )


def test_decode_pdl_steering_query_and_compile_jobs():
    from b12x.preparation import CompileJob, plan_compile_jobs

    contract = pdl.DECODE_COMBINE_MIX_PDL_CONTRACT
    assert contract.query_schema_version == 2
    geometry = {"tokens": 8, "hidden_size": 2048, "lowrank": 256}
    plain = pdl.DecodeCombineMixPdlQuery(**geometry)
    assert plain.steer_rank == 0 and plain.steer_oblique is False
    assert pdl.make_decode_combine_mix_pdl_query(**geometry, steer_oblique=True) == plain
    for rank in (-1, 4, True, False, 1.0):
        with pytest.raises(ValueError, match="steer_rank"):
            contract.validate_query(replace(plain, steer_rank=rank), None)
        with pytest.raises(ValueError, match="steer_rank"):
            pdl.make_decode_combine_mix_pdl_query(**geometry, steer_rank=rank)
    with pytest.raises(TypeError, match="steer_oblique"):
        contract.validate_query(replace(plain, steer_rank=1, steer_oblique=1), None)
    with pytest.raises(ValueError, match="steer_oblique"):
        contract.validate_query(replace(plain, steer_oblique=True), None)
    with pytest.raises(ValueError, match="fuse_mlp"):
        contract.validate_query(replace(plain, fuse_mlp=True, steer_rank=2), None)

    jobs = set()
    for rank, oblique in ((0, False), (1, False), (2, False), (2, True), (3, True)):
        query = pdl.make_decode_combine_mix_pdl_query(**geometry, steer_rank=rank, steer_oblique=int(oblique))
        encoded = contract.encode_query(query)
        assert encoded["steer_rank"] == rank and encoded["steer_oblique"] is oblique
        contract.validate_query(query, None)
        config = contract.default_config(query, None)
        contract.validate_config(query, config, None)
        plan = pdl.plan_decode_combine_mix_pdl(query, device="cuda:0")
        batch = plan_compile_jobs(plan, config, SimpleNamespace(ordinal=0))
        assert batch[0].args == (2048, False, True, config.cn_warps, CompileJob.DEVICE_ORDINAL, rank, oblique)
        jobs.update(batch)
    # Only the combine kernel specializes on the steering mode.
    assert len(jobs) == 5 + 2


@pytest.mark.parametrize("steer_rank", [0, 2])
def test_decode_pdl_plan_launch_passes_operand_device_to_require_prepared(monkeypatch, steer_rank):
    """Both plan operators require the prepared device to match the residual."""
    from b12x.preparation import plan_from_handle

    query = pdl.DecodeCombineMixPdlQuery(tokens=4, hidden_size=2560, lowrank=320, steer_rank=steer_rank)
    plan = pdl.plan_decode_combine_mix_pdl(query, device=torch.device("cuda:0"))
    spec = pdl.DecodeCombineMixPdlSpec(
        tokens=4, hidden_size=2560, lowrank=320,
        has_next_injection=True, fuse_mlp=False, eps=1e-6, use_m1=False, use_pdl=True, steer_rank=steer_rank,
    )
    fake_state = pdl.DecodeCombineMixPdlState(
        query=query,
        config=spec.resolved_config(),
        spec=spec,
        k_cn=None,
        k_dn=None,
        k_gt=None,
    )
    fake_prepared = SimpleNamespace(
        state=fake_state,
        closed=False,
        device=SimpleNamespace(ordinal=0),
    )
    object.__setattr__(plan, "_prepared", fake_prepared)

    seen_devices: list[torch.device] = []
    orig_require = pdl.require_prepared

    def _spy_require(target_plan, component_id, device=None):
        seen_devices.append(device)
        return orig_require(target_plan, component_id, device)

    monkeypatch.setattr(pdl, "require_prepared", _spy_require)
    z_res = torch.zeros((4, 10240), dtype=torch.bfloat16)
    z_blk = torch.zeros((4, 2560), dtype=torch.bfloat16)
    z_inj = torch.zeros((4, 4), dtype=torch.bfloat16)
    z_gain = torch.ones((10240,), dtype=torch.float32)
    z_wd = torch.zeros((324, 10240), dtype=torch.bfloat16)
    z_wu = torch.zeros((10240, 320), dtype=torch.bfloat16)
    assert plan_from_handle(int(plan.handle)) is plan
    with pytest.raises(ValueError, match="plan and tensor device differ"):
        pdl.launch_decode_combine_mix_pdl_plan(
            z_res, z_blk, z_inj, z_gain, z_wd, z_wu, plan=plan,
            steer_basis=torch.zeros(steer_rank, 2560) if steer_rank else None,
            steer_strength=torch.ones(steer_rank) if steer_rank else None,
            steer_token_scale=torch.ones(4) if steer_rank else None,
        )
    assert seen_devices == [torch.device("cpu")]


def test_decode_pdl_enforces_use_m1_and_down_variant_consistency(monkeypatch):
    """resolved_config() and _get_compiled() reject inconsistent use_m1 / down_variant / tokens combinations."""
    bad_specs = (
        pdl.DecodeCombineMixPdlSpec(
            tokens=1, hidden_size=2560, lowrank=320, has_next_injection=True,
            fuse_mlp=False, eps=1e-6, use_m1=True, use_pdl=True, down_variant="dsmem16",
        ),
        pdl.DecodeCombineMixPdlSpec(
            tokens=4, hidden_size=2560, lowrank=320, has_next_injection=True,
            fuse_mlp=False, eps=1e-6, use_m1=False, use_pdl=True, down_variant="m1",
        ),
        pdl.DecodeCombineMixPdlSpec(
            tokens=4, hidden_size=2560, lowrank=320, has_next_injection=True,
            fuse_mlp=False, eps=1e-6, use_m1=True, use_pdl=True, down_variant="m1",
        ),
    )
    for bad in bad_specs:
        with pytest.raises(ValueError):
            bad.resolved_config()
        with pytest.raises(ValueError):
            pdl._get_compiled(
                device=torch.device("cuda:0"),
                tokens=bad.tokens,
                hidden_size=bad.hidden_size,
                lowrank=bad.lowrank,
                has_next_injection=bad.has_next_injection,
                fuse_mlp=bad.fuse_mlp,
                eps=bad.eps,
                use_m1=bad.use_m1,
                use_pdl=bad.use_pdl,
                down_variant=bad.down_variant,
            )


@pytest.mark.parametrize("fuse_mlp", [False, True])
def test_decode_pdl_fake_tensor_and_make_fx_tracing_avoids_data_ptr(fuse_mlp):
    """FakeTensorMode and make_fx trace both launchers with intermediate CUDA FakeTensors without calling data_ptr()."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    tokens, hidden_size, lowrank = 16, 2560, 320
    k = 4 * hidden_size
    spec = pdl.DecodeCombineMixPdlSpec(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=fuse_mlp, eps=1e-6, use_m1=False, use_pdl=True,
    )
    query = pdl.DecodeCombineMixPdlQuery(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=fuse_mlp, use_pdl=True,
    )
    plan = pdl.plan_decode_combine_mix_pdl(query, device=torch.device("cuda:0"))
    fake_dev = torch.device("cuda:0")

    with FakeTensorMode():
        res = torch.empty((tokens, k), dtype=torch.bfloat16, device=fake_dev)
        blk = torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=fake_dev)
        inj = torch.empty((tokens, 4), dtype=torch.bfloat16, device=fake_dev)
        gain = torch.empty((k,), dtype=torch.float32, device=fake_dev)
        wd = torch.empty((336, k), dtype=torch.bfloat16, device=fake_dev)
        wu = torch.empty((k, lowrank), dtype=torch.bfloat16, device=fake_dev)
        sp = torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=fake_dev) if fuse_mlp else None
        sg = torch.empty((tokens, 1), dtype=torch.bfloat16, device=fake_dev) if fuse_mlp else None

        # Standalone FakeTensorMode (no proxy) with intermediate tensors.
        c1, b1, ni1 = pdl.launch_decode_combine_mix_pdl(
            res + 0.0, blk + 0.0, inj, gain, wd, wu, spec=spec,
            shared_projected=(sp + 0.0 if sp is not None else None),
            shared_gate=sg,
        )
        c2, b2, ni2 = pdl.launch_decode_combine_mix_pdl_plan(
            res + 0.0, blk + 0.0, inj, gain, wd, wu, plan=plan,
            shared_projected=(sp + 0.0 if sp is not None else None),
            shared_gate=sg,
        )
        assert c1.shape == c2.shape == (tokens, k)
        assert b1.shape == b2.shape == (tokens, hidden_size)
        assert ni1 is not None and ni2 is not None and ni1.shape == ni2.shape == (tokens, 4)

        # make_fx ProxyTorchDispatchMode tracing with intermediate tensors.
        gm_spec = make_fx(
            lambda r, b, s: pdl.launch_decode_combine_mix_pdl(
                r + 0.0, b + 0.0, inj, gain, wd, wu, spec=spec,
                shared_projected=(s + 0.0 if fuse_mlp else None),
                shared_gate=sg,
            )
        )(res, blk, blk if sp is None else sp)
        gm_plan = make_fx(
            lambda r, b, s: pdl.launch_decode_combine_mix_pdl_plan(
                r + 0.0, b + 0.0, inj, gain, wd, wu, plan=plan,
                shared_projected=(s + 0.0 if fuse_mlp else None),
                shared_gate=sg,
            )
        )(res, blk, blk if sp is None else sp)
        assert any(
            n.target is torch.ops.flare.mhc_decode_combine_mix_pdl.default
            for n in gm_spec.graph.nodes
        )
        assert any(
            n.target is torch.ops.flare.mhc_decode_combine_mix_pdl_plan.default
            for n in gm_plan.graph.nodes
        )


@pytest.mark.parametrize("steered", [False, True])
def test_decode_pdl_plan_traces_with_unbacked_symint_handle_and_rebinds(steered):
    """torch.compile preserves plan.handle as a SymInt placeholder and rebinds to a fresh Plan without recompiling."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    graphs = []
    handles = []

    def backend(module, examples):
        del examples
        graphs.append(module)

        def run(*arguments):
            handles.extend(value for value in arguments if type(value) is int)
            return module.forward(*arguments)

        return run

    tokens, hidden_size, lowrank = 16, 2560, 320
    k = 4 * hidden_size
    query = pdl.DecodeCombineMixPdlQuery(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=not steered, use_pdl=True,
        steer_rank=2 if steered else 0, steer_oblique=steered,
    )
    holder = SimpleNamespace(plan=pdl.plan_decode_combine_mix_pdl(query, device=torch.device("cuda:0")))
    expected_handles = [holder.plan.handle]

    with FakeTensorMode(), torch.compiler.config.patch(unbacked_sources=r".*\._?handle$"):
        fake_dev = torch.device("cuda:0")
        res = torch.empty((tokens, k), dtype=torch.bfloat16, device=fake_dev)
        blk = torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=fake_dev)
        if steered:
            options = {
                "steer_basis": torch.empty((2, hidden_size), dtype=torch.float32, device=fake_dev),
                "steer_read_basis": torch.empty((2, hidden_size), dtype=torch.float32, device=fake_dev),
                "steer_strength": torch.empty(2, dtype=torch.float32, device=fake_dev),
                "steer_token_scale": torch.empty((tokens, 1), dtype=torch.float32, device=fake_dev),
            }
            op = torch.ops.flare.mhc_decode_combine_mix_steer_pdl_plan.default
        else:
            options = {
                "shared_projected": torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=fake_dev),
                "shared_gate": torch.empty((tokens, 1), dtype=torch.bfloat16, device=fake_dev),
            }
            op = torch.ops.flare.mhc_decode_combine_mix_pdl_plan.default
        inj = torch.empty((tokens, 4), dtype=torch.bfloat16, device=fake_dev)
        gain = torch.empty((k,), dtype=torch.float32, device=fake_dev)
        wd = torch.empty((336, k), dtype=torch.bfloat16, device=fake_dev)
        wu = torch.empty((k, lowrank), dtype=torch.bfloat16, device=fake_dev)

        compiled = torch.compile(
            lambda r, b: pdl.launch_decode_combine_mix_pdl_plan(
                r, b, inj, gain, wd, wu, plan=holder.plan, **options
            ),
            backend=backend,
            fullgraph=True,
            dynamic=False,
        )
        c1, b1, ni1 = compiled(res, blk)
        config = pdl.DECODE_COMBINE_MIX_PDL_CONTRACT.default_config(query, None)
        holder.plan = replace(holder.plan, override=replace(config, cn_warps=4, gate_warps=8))
        expected_handles.append(holder.plan.handle)
        c2, b2, ni2 = compiled(res, blk)

    assert c1.shape == c2.shape == (tokens, k)
    assert b1.shape == b2.shape == (tokens, hidden_size)
    assert ni1 is not None and ni2 is not None and ni1.shape == ni2.shape == (tokens, 4)
    assert len(graphs) == 1
    assert handles == expected_handles
    calls = [node for node in graphs[0].graph.nodes if node.target is op]
    assert len(calls) == 1
    handle_node = calls[0].args[-1]
    assert handle_node.op == "placeholder"
    assert isinstance(handle_node.meta["example_value"], torch.SymInt)


def test_decode_pdl_benchmark_inputs_produce_zeroes_all_outputs():
    """DecodeCombineMixPdlBenchmarkInputs._produce zeroes combined, block_input, and next_injection."""
    query = pdl.DecodeCombineMixPdlQuery(
        tokens=4, hidden_size=2560, lowrank=320, has_next_injection=True, fuse_mlp=False
    )
    inputs = pdl.DecodeCombineMixPdlBenchmarkInputs(query, torch.device("cpu"))
    inputs.combined.fill_(1.0)
    inputs.block_input.fill_(2.0)
    inputs.next_injection.fill_(3.0)
    inputs._produce()
    assert torch.count_nonzero(inputs.combined).item() == 0
    assert torch.count_nonzero(inputs.block_input).item() == 0
    assert torch.count_nonzero(inputs.next_injection).item() == 0


def test_device_identity_and_warmup_fail_closed_on_zero_sm_and_non_sm120(monkeypatch):
    """0-SM and non-SM120 devices fail closed; CUDA probe errors return None rather than sm_count=1."""
    cuda_dev = torch.device("cuda:0")
    monkeypatch.setattr(pdl, "sm120_consumer_pdl_enabled", lambda _dev, default=True: True)

    # Probe error in get_active_sm_count returns None (preserving default 48-SM / split_k=4 fallback).
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    for exc_cls in (RuntimeError, AssertionError, ValueError):
        monkeypatch.setattr(
            pdl, "get_active_sm_count", lambda _dev, _e=exc_cls: (_ for _ in ()).throw(_e("probe failed"))
        )
        assert pdl._device_identity_for_decode_pdl(cuda_dev) is None

    # 0 active SMs fails closed with ValueError in both _device_identity_for_decode_pdl and warmup.
    monkeypatch.setattr(pdl, "get_active_sm_count", lambda _dev: 0)
    with pytest.raises(ValueError, match="sm_count must be positive"):
        pdl._device_identity_for_decode_pdl(cuda_dev)
    with pytest.raises(ValueError, match="sm_count must be positive"):
        pdl.warmup_decode_combine_mix_pdl(
            tokens=16, hidden_size=2560, lowrank=320, has_next_injection=True,
            fuse_mlp=False, eps=1e-6, device=cuda_dev,
        )

    # Non-SM120+ (SM103) fails closed in warmup even when config is None.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    monkeypatch.setattr(pdl, "get_active_sm_count", lambda _dev: 132)
    with pytest.raises(ValueError, match=r"SM120\+"):
        pdl.warmup_decode_combine_mix_pdl(
            tokens=16, hidden_size=2560, lowrank=320, has_next_injection=True,
            fuse_mlp=False, eps=1e-6, device=cuda_dev,
        )



def test_combine_norm_steer_pdl_smem_and_cache_keys_on_cpu():
    for warps in (4, 8, 10):
        for rank in (1, 2, 3):
            kernel = pdl.CombineNormMlpPdl(2560, 4, fuse_mlp=False, steer_rank=rank, steer_oblique=True, warps=warps)
            assert kernel._warp_slots == max(8, warps)
            assert kernel._red_slots == rank * max(8, warps)
            smem_cls = kernel._smem_cls()
            assert smem_cls is not None
    keys = {
        pdl._cn_cache_key(0, 2048, False, True, w, steer_rank=r, steer_oblique=ob)
        for r in (1, 2, 3)
        for ob in (False, True)
        for w in (8, 10)
    }
    assert len(keys) == 12
    assert pdl._cn_cache_key(0, 2048, False, True, 8) == ("cn", 0, 2048, False, True, 8)


def test_decode_combine_mix_pdl_steering_validation(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    dev = torch.device("cuda:0")
    for bad_rank in (-1, 4, True, False):
        with pytest.raises(ValueError, match="steer_rank"):
            pdl.warmup_decode_combine_mix_pdl(
                tokens=8, hidden_size=2048, lowrank=256, has_next_injection=True,
                fuse_mlp=False, eps=1e-6, device=dev, steer_rank=bad_rank,
            )
    with pytest.raises(ValueError, match="fuse_mlp"):
        pdl.warmup_decode_combine_mix_pdl(
            tokens=8, hidden_size=2048, lowrank=256, has_next_injection=True,
            fuse_mlp=True, eps=1e-6, device=dev, steer_rank=2,
        )

    tokens, hidden_size, lowrank = 4, 2048, 256
    res = torch.zeros((tokens, 4 * hidden_size), dtype=torch.bfloat16)
    blk = torch.zeros((tokens, hidden_size), dtype=torch.bfloat16)
    inj = torch.zeros((tokens, 4), dtype=torch.bfloat16)
    gain = torch.ones((4 * hidden_size,), dtype=torch.float32)
    w_down = torch.zeros((lowrank + 4, 4 * hidden_size), dtype=torch.bfloat16)
    w_up = torch.zeros((4 * hidden_size, lowrank), dtype=torch.bfloat16)
    basis = torch.zeros((2, hidden_size), dtype=torch.float32)
    other_basis = torch.zeros((2, hidden_size), dtype=torch.float32)
    strength = torch.ones((2,), dtype=torch.float32)
    tscale = torch.zeros((tokens, 1), dtype=torch.float32)

    # Unsteered spec rejects stray steering tensors.
    unsteered_spec = pdl.DecodeCombineMixPdlSpec(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=1e-6, use_m1=False, use_pdl=False,
    )
    with pytest.raises(ValueError, match="does not accept steering tensors"):
        pdl.launch_decode_combine_mix_pdl(
            res, blk, inj, gain, w_down, w_up, spec=unsteered_spec,
            steer_basis=basis, steer_strength=strength, steer_token_scale=tscale,
        )

    # Direct spec with invalid steer_rank or fuse_mlp=True fails closed.
    bad_rank_spec = pdl.DecodeCombineMixPdlSpec(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=1e-6, use_m1=False, use_pdl=False,
        steer_rank=4,
    )
    with pytest.raises(ValueError, match="steer_rank"):
        pdl.launch_decode_combine_mix_pdl(res, blk, inj, gain, w_down, w_up, spec=bad_rank_spec)

    bad_fuse_spec = pdl.DecodeCombineMixPdlSpec(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=True, eps=1e-6, use_m1=False, use_pdl=False,
        steer_rank=2,
    )
    with pytest.raises(ValueError, match="fuse_mlp"):
        pdl.launch_decode_combine_mix_pdl(
            res, blk, inj, gain, w_down, w_up, spec=bad_fuse_spec,
            shared_projected=blk, shared_gate=torch.zeros((tokens, 1), dtype=torch.bfloat16),
            steer_basis=basis, steer_strength=strength, steer_token_scale=tscale,
        )

    # Orthogonal spec rejects a distinct steer_read_basis; oblique requires steer_read_basis.
    ortho_spec = pdl.DecodeCombineMixPdlSpec(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=1e-6, use_m1=False, use_pdl=False,
        steer_rank=2, steer_oblique=False,
    )
    with pytest.raises(ValueError, match="distinct steer_read_basis"):
        pdl.launch_decode_combine_mix_pdl(
            res, blk, inj, gain, w_down, w_up, spec=ortho_spec,
            steer_basis=basis, steer_read_basis=other_basis, steer_strength=strength, steer_token_scale=tscale,
        )

    steered_spec = pdl.DecodeCombineMixPdlSpec(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=1e-6, use_m1=False, use_pdl=False,
        steer_rank=2, steer_oblique=True,
    )
    with pytest.raises(ValueError, match="requires steer_basis"):
        pdl.launch_decode_combine_mix_pdl(res, blk, inj, gain, w_down, w_up, spec=steered_spec)
    with pytest.raises(ValueError, match="requires steer_read_basis"):
        pdl.launch_decode_combine_mix_pdl(
            res, blk, inj, gain, w_down, w_up, spec=steered_spec,
            steer_basis=basis, steer_strength=strength, steer_token_scale=tscale,
        )
    # Wrong-rank or non-contiguous steer_token_scale fails closed.
    with pytest.raises(ValueError, match="steer_token_scale"):
        pdl.launch_decode_combine_mix_pdl(
            res, blk, inj, gain, w_down, w_up, spec=steered_spec,
            steer_basis=basis, steer_read_basis=other_basis, steer_strength=strength,
            steer_token_scale=torch.zeros((2, 2), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="steer_token_scale"):
        pdl.launch_decode_combine_mix_pdl(
            res, blk, inj, gain, w_down, w_up, spec=steered_spec,
            steer_basis=basis, steer_read_basis=other_basis, steer_strength=strength,
            steer_token_scale=torch.zeros((tokens * 2,), dtype=torch.float32)[::2],
        )


def test_decode_pdl_plan_rejects_incompatible_steering_tensors():
    from torch._subclasses.fake_tensor import FakeTensorMode

    query = pdl.DecodeCombineMixPdlQuery(tokens=4, hidden_size=2048, lowrank=256, steer_rank=2, steer_oblique=True)
    plan = pdl.plan_decode_combine_mix_pdl(query, device="cuda:0")
    with FakeTensorMode():
        inputs = pdl.DecodeCombineMixPdlBenchmarkInputs(query, torch.device("cpu"))
        args = (inputs.residual, inputs.block_out, inputs.injection, inputs.norm_gain, inputs.w_down, inputs.w_up)
        steering = {
            "steer_basis": inputs.steer_basis, "steer_read_basis": inputs.steer_read_basis,
            "steer_strength": inputs.steer_strength, "steer_token_scale": inputs.steer_token_scale,
        }
        for name, value in (
            ("steer_basis", None), ("steer_read_basis", None), ("steer_strength", None), ("steer_token_scale", None),
            ("steer_basis", torch.empty((1, 2048))), ("steer_read_basis", torch.empty((2, 2048), dtype=torch.bfloat16)),
            ("steer_strength", torch.empty(3)), ("steer_token_scale", torch.empty(8)[::2]),
            ("steer_token_scale", torch.empty(4, device="cuda:0")),
        ):
            with pytest.raises(ValueError, match=name):
                pdl.launch_decode_combine_mix_pdl_plan(*args, plan=plan, **{**steering, name: value})
        ortho = pdl.plan_decode_combine_mix_pdl(replace(query, steer_oblique=False), device="cuda:0")
        with pytest.raises(ValueError, match="distinct steer_read_basis"):
            pdl.launch_decode_combine_mix_pdl_plan(*args, plan=ortho, **steering)
        plain = pdl.plan_decode_combine_mix_pdl(replace(query, steer_rank=0, steer_oblique=False), device="cuda:0")
        for name, value in steering.items():
            with pytest.raises(ValueError, match="does not accept steering tensors"):
                pdl.launch_decode_combine_mix_pdl_plan(*args, plan=plain, **{name: value})


def test_decode_steer_pdl_fake_tensor_and_make_fx_tracing_avoids_data_ptr():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    tokens, hidden_size, lowrank = 4, 2048, 256
    spec = pdl.DecodeCombineMixPdlSpec(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=1e-6, use_m1=False, use_pdl=True,
        steer_rank=2, steer_oblique=True,
    )

    query = pdl.DecodeCombineMixPdlQuery(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank, steer_rank=2, steer_oblique=True,
    )
    plan = pdl.plan_decode_combine_mix_pdl(query, device="cuda:0")

    def fn(res, blk, inj, gain, w_down, w_up, sb, srb, svec, ts):
        args = (res, blk, inj, gain, w_down, w_up)
        steering = {"steer_basis": sb, "steer_read_basis": srb, "steer_strength": svec, "steer_token_scale": ts}
        return (
            pdl.launch_decode_combine_mix_pdl(*args, spec=spec, **steering),
            pdl.launch_decode_combine_mix_pdl_plan(*args, plan=plan, **steering),
        )

    with FakeTensorMode():
        res = torch.empty((tokens, 4 * hidden_size), dtype=torch.bfloat16)
        blk = torch.empty((tokens, hidden_size), dtype=torch.bfloat16)
        inj = torch.empty((tokens, 4), dtype=torch.bfloat16)
        gain = torch.empty((4 * hidden_size,), dtype=torch.float32)
        w_down = torch.empty((lowrank + 4, 4 * hidden_size), dtype=torch.bfloat16)
        w_up = torch.empty((4 * hidden_size, lowrank), dtype=torch.bfloat16)
        sb = torch.empty((2, hidden_size), dtype=torch.float32)
        srb = torch.empty((2, hidden_size), dtype=torch.float32)
        svec = torch.empty((2,), dtype=torch.float32)
        ts = torch.empty((tokens, 1), dtype=torch.float32)
        gm = make_fx(fn)(res, blk, inj, gain, w_down, w_up, sb, srb, svec, ts)
    targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
    assert torch.ops.flare.mhc_decode_combine_mix_steer_pdl.default in targets
    assert torch.ops.flare.mhc_decode_combine_mix_steer_pdl_plan.default in targets


@pytest.mark.parametrize("rank,oblique", [(1, False), (2, True), (3, False)])
def test_decode_pdl_benchmark_steering_inputs(rank, oblique):
    query = pdl.DecodeCombineMixPdlQuery(
        tokens=4, hidden_size=1024, lowrank=128, steer_rank=rank, steer_oblique=oblique,
    )
    inputs = pdl.DecodeCombineMixPdlBenchmarkInputs(query, torch.device("cpu"))
    basis, read = inputs.steer_basis, inputs.steer_read_basis
    torch.testing.assert_close(basis @ basis.T, torch.eye(rank))
    torch.testing.assert_close(read.norm(dim=1), torch.ones(rank))
    if oblique:
        assert not torch.equal(basis, read)
    else:
        assert read is basis
    assert inputs.steer_strength.shape == (rank,) and (inputs.steer_strength > 0).all()
    assert inputs.steer_token_scale.shape == (query.tokens,)
    assert set(inputs.steer_token_scale.tolist()) == {0.0, 0.5, 1.0}


def test_decode_pdl_session_effort():
    from b12x.preparation import AutotuneEffort

    from hyperflare_recipes.recipes.qwen38 import hyperconnection as hc

    effort = hc.PreparedHyperconnection._session_autotune_effort
    assert effort(None) == "off"
    assert effort(SimpleNamespace(autotune=False)) == "off"
    assert effort(SimpleNamespace(autotune=True)) == "default"
    assert effort(SimpleNamespace(autotune_effort=AutotuneEffort.AUDIT)) == "audit"
    assert effort(SimpleNamespace(autotune_effort="off", autotune=True)) == "off"


@pytest.mark.parametrize("effort", [None, "off", "default"])
def test_decode_pdl_recipe_session_and_runtime(monkeypatch, effort):
    """Exercise declaration, candidate binding, publication and tracing without CUDA execution."""
    import gc
    import weakref
    from contextlib import nullcontext

    from b12x._lib.compile_pool import CompilationPlan
    from b12x.preparation import DetectedDevice, Plan, PreparationJob
    from b12x.preparation._measurement import RaceMeasurements
    from ignition.preparation.tuning import RecordedPreparationSession
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.recipes.qwen38 import hyperconnection as hc

    # The CPU session has no device ordinal. Keep CUDA placement in the declaration only.
    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (24 << 30, 32 << 30))
    monkeypatch.setattr(pdl, "get_active_sm_count", lambda dev: 48)
    monkeypatch.setattr(pdl, "sm120_consumer_pdl_enabled", lambda dev, default: True)
    warmups, launches, fixtures = [], [], []
    monkeypatch.setattr(pdl, "_get_compiled", lambda **kwargs: warmups.append(kwargs))
    monkeypatch.setattr(pdl, "current_cuda_stream", lambda *_args: None)
    monkeypatch.setattr(pdl, "run_compiled", lambda program, args: launches.append(program))
    for factory in ("compile_decode_combine_norm_pdl", "compile_decode_down_pdl", "compile_decode_gate_pdl"):
        monkeypatch.setattr(pdl, factory, lambda *args: args)
    monkeypatch.setattr("b12x.preparation.session.describe_compilation", lambda job: CompilationPlan(job, ()))
    monkeypatch.setattr(PreparationJob, "_choice_key", lambda *args: None)

    bound_weights = []

    def record_weights(*kernels, norm_gain, w_down, w_up, **kwargs):
        bound_weights.append((norm_gain, w_down, w_up))

    def measure(self, trials, **kwargs):
        # Use deterministic timings for the real candidate calls primed by b12x.
        yield "gpu"
        state = trials[0].state
        if not bound_weights and state.query == requests["attention"].plan.query:
            # Equal queries can race once. Bind both requests while the fixture is live.
            a, b = (requests[name].benchmark_call(state) for name in ("attention", "attention_b"))
            assert a.owners[0] is b.owners[0]
            with monkeypatch.context() as probe:
                probe.setattr(pdl, "_launch_compiled_trio", record_weights)
                b.invoke()
                a.invoke()
        return RaceMeasurements(tuple(1.0 + t.index for t in trials), 0)

    def benchmark_inputs(query, dev, **weights):
        assert dev == device
        randn = torch.randn

        def draw(shape, **kwargs):
            assert shape not in ((lowrank + 4, 4 * hidden), (lowrank + 16, 4 * hidden), (4 * hidden, lowrank))
            return randn(shape, **kwargs)

        with monkeypatch.context() as probe:
            probe.setattr(torch, "randn", draw)
            inputs = pdl.DecodeCombineMixPdlBenchmarkInputs(query, torch.device("cpu"), **weights)
        assert any(
            inputs.w_down is layer.down.weight and inputs.w_up is layer.gate.weight and inputs.norm_gain is layer.norm_gain
            for layer in (following, following_b)
        )
        scratch = {residual.data_ptr(), block.data_ptr(), inj.data_ptr()}
        for tensor in (inputs.residual, inputs.block_out, inputs.injection, inputs.combined,
                       inputs.normalized, inputs.bottleneck, inputs.next_injection, inputs.block_input):
            assert tensor.data_ptr() not in scratch
        fixtures.append(weakref.ref(inputs))
        return inputs

    monkeypatch.setattr(PreparationJob, "_measure", measure)
    monkeypatch.setattr(hc, "DecodeCombineMixPdlBenchmarkInputs", benchmark_inputs)
    tokens, hidden, lowrank = 4, 2048, 256
    residual = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    block = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    inj = torch.zeros((tokens, 4), dtype=torch.bfloat16)

    def make_layer():
        gate = object.__new__(hc.PreparedHyperconnectionGate)
        gate.weight = torch.empty((4 * hidden, lowrank), dtype=torch.bfloat16)
        return SimpleNamespace(
            tokens=tokens, lowrank=lowrank, eps=1e-5, injection=inj, gate=gate, norm_gain=torch.ones(4 * hidden),
            down=SimpleNamespace(weight=torch.empty((lowrank + 4, 4 * hidden), dtype=torch.bfloat16)),
        )

    following = make_layer()
    following_b = make_layer() if effort == "default" else None

    def trace_runtime(mixer, mlp, rank):
        steering = None
        if rank:
            steering = (torch.empty(rank, hidden), torch.empty(rank, hidden), torch.ones(rank), torch.ones(tokens))

        def forward():
            if mlp:
                return mixer.combine_mix_mlp_runtime(residual, block, block, inj[:, :1], inj)
            return mixer.combine_mix_runtime(residual, block, inj, steering_tensors=steering)

        return make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)()

    cases = (("attention", False, 0), ("mlp", True, 0), ("steered", False, 2))
    if following_b is not None:
        cases += (("attention_b", False, 0),)
    context = nullcontext() if effort is None else RecordedPreparationSession(
        device=DetectedDevice(None, None), checkpoint="decode-pdl", workload_schema="qwen-hc",
        numerical_policy="bf16", autotune_effort=effort,
    )
    with context as session:
        mixers = {}
        for name, mlp, rank in cases:
            first = object.__new__(hc.PreparedHyperconnection)
            first.tokens, first.hidden_size, first.injection, first.plans = tokens, hidden, inj, {}
            first.scratch = SimpleNamespace(normalized=_FakeCudaTensor(residual.shape, device=device),
                                            block_input=block, injection_logits=inj)
            first.prepare_combine_norm(
                following_b if name == "attention_b" else following, priming_state=residual, session=session,
                name=name, allow_combine_mix=True, fuse_mlp=mlp, steer_rank=rank, steer_oblique=bool(rank),
            )
            assert "combine_norm" not in first.plans
            assert first.has_combine_mix_mlp is mlp and first.has_combine_mix is not mlp
            assert first.has_fused_steering is bool(rank)
            mixers[name] = first
        assert not fixtures and not launches
        if session is not None:
            assert not warmups
            requests = dict(session._recorded_requests)
            with monkeypatch.context() as cuda:
                cuda.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
                session.tune()
            gc.collect()
            if effort == "default":
                assert len(fixtures) == len({request.plan.query for request in requests.values()})
                for (gain, down, up), layer in zip(bound_weights, (following_b, following), strict=True):
                    assert gain is layer.norm_gain and down is layer.down.weight and up is layer.gate.weight
            else:
                assert not fixtures
            assert all(ref() is None for ref in fixtures)
            assert bool(launches) is (effort == "default")
        else:
            assert [(w["fuse_mlp"], w["steer_rank"]) for w in warmups] == [(mlp, rank) for _, mlp, rank in cases]

        for name, mlp, rank in cases:
            first = mixers[name]
            target = first._pdl_decode_combine_mix_mlp if mlp else first._pdl_decode_combine_mix
            if session is None:
                assert isinstance(target, pdl.DecodeCombineMixPdlSpec)
                spec = target
                op = (torch.ops.flare.mhc_decode_combine_mix_steer_pdl if rank
                      else torch.ops.flare.mhc_decode_combine_mix_pdl)
            else:
                assert isinstance(target, Plan) and requests[name].plan is target
                assert target.query.autotune_effort == effort
                assert target.prepared.owners == ()
                state = target.prepared.state
                spec = state.spec
                assert state.k_cn[-2:] == (rank, bool(rank))
                prime = requests[name].prepare_call(state)
                assert prime.owners == ()
                launches.clear()
                prime.invoke()
                assert launches == [state.k_cn, state.k_dn, state.k_gt]
                op = (torch.ops.flare.mhc_decode_combine_mix_steer_pdl_plan if rank
                      else torch.ops.flare.mhc_decode_combine_mix_pdl_plan)
            assert (spec.fuse_mlp, spec.steer_rank, spec.steer_oblique, spec.eps) == (mlp, rank, bool(rank), following.eps)
            graph = trace_runtime(first, mlp, rank)
            calls = [node for node in graph.graph.nodes if node.target is op.default]
            assert len(calls) == 1
            if session is not None:
                assert calls[0].args[-1] == target.handle


def test_prepared_hyperconnection_combine_mix_runtime_rejects_steering_without_pdl():
    from hyperflare_recipes.recipes.qwen38.hyperconnection import PreparedHyperconnection

    hc = object.__new__(PreparedHyperconnection)
    hc._pdl_decode_combine_mix = None
    hc._fused_steering_rank = 0
    assert hc.has_fused_steering is False
    with pytest.raises(ValueError, match="requires prepared PDL decode combine_mix"):
        hc.combine_mix_runtime(None, None, None, steering_tensors=(None, None, None, None))


def test_qwen38_decoder_dispatches_fused_steering_and_skips_steer_attention(monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder
    from hyperflare_recipes.recipes.qwen38.steering import LayerSteering, SteeringSidecar
    from tests.recipes.test_steering_sidecar import _make_qwen38_decoder_stub, _make_qwen38_runtime

    dec = _make_qwen38_decoder_stub(steered_layers=(0,), has_combine_mix=True, last_layer_single_row_tail=False)
    hidden_size = dec.geometry.hidden_size
    layer_st = dec.weights.steering.layers[0]
    sb = layer_st.basis.float().contiguous()
    svec = torch.full((sb.shape[0],), float(layer_st.strength), dtype=torch.float32)
    dec._fused_steering_tensors = {0: (sb, None, svec)}

    attn_hc0 = dec.layers[0][0]
    attn_hc0.has_fused_steering = True
    seen_fused = []
    orig_combine = attn_hc0.combine_mix_runtime

    def spy_combine(residual, block, injection, *, steering_tensors=None):
        seen_fused.append(steering_tensors)
        return orig_combine(residual, block, injection)

    attn_hc0.combine_mix_runtime = spy_combine
    called_standalone = []
    monkeypatch.setattr(qwen_decoder, "steer_attention", lambda *a, **kw: called_standalone.append(a))

    rt = _make_qwen38_runtime(live_tokens=5, steering_scales=[0.2, 0.4, 0.6, 0.8])
    dec(rt)
    assert called_standalone == []
    assert len(seen_fused) == 1 and seen_fused[0] is not None
    assert seen_fused[0][0] is sb and seen_fused[0][1] is None and seen_fused[0][2] is svec
    assert seen_fused[0][3].shape == (dec.tokens, 1)

    # _cached_fused_steering_tensors caches per (sidecar, layer) and records NumericStorage
    # on every newly allocated persistent_copy buffer (both vector-strength and scalar-strength).
    from ignition.preparation import persistent as persistent_mod
    from ignition.preparation.tensor_metadata import NumericStorage

    monkeypatch.setattr(persistent_mod, "persistent_copy", lambda t: t.clone())
    sidecar = SteeringSidecar(
        layers={
            0: LayerSteering(
                strength=torch.tensor([1.0, 0.5], dtype=torch.bfloat16),
                basis=torch.ones((2, hidden_size), dtype=torch.bfloat16),
                read_basis=torch.ones((2, hidden_size), dtype=torch.bfloat16),
            ),
            1: LayerSteering(
                strength=0.75,
                basis=torch.ones((2, hidden_size), dtype=torch.float32),
            ),
        },
        sha256=b"0" * 32,
    )
    with NumericStorage() as numeric:
        first = qwen_decoder._cached_fused_steering_tensors(sidecar, 0, 2)
        second = qwen_decoder._cached_fused_steering_tensors(sidecar, 0, 2)
        assert first is second
        assert first[2].dtype == torch.float32 and first[2].tolist() == [1.0, 0.5]
        for buf in first:
            assert buf is not None and buf.untyped_storage()._cdata in numeric.entries
        scalar_entry = qwen_decoder._cached_fused_steering_tensors(sidecar, 1, 2)
        assert scalar_entry[2].dtype == torch.float32 and scalar_entry[2].tolist() == [0.75, 0.75]
        assert scalar_entry[2].untyped_storage()._cdata in numeric.entries


def test_qwen38_decoder_skips_fused_steering_for_zero_scalar_strength():
    from hyperflare_recipes.recipes.qwen38.decoder import _fused_steering_spec
    from hyperflare_recipes.recipes.qwen38.steering import LayerSteering

    hidden_size = 2048
    zero_scalar = LayerSteering(strength=0.0, basis=torch.zeros((2, hidden_size), dtype=torch.float32))
    nonzero_scalar = LayerSteering(
        strength=0.5,
        basis=torch.ones((2, hidden_size), dtype=torch.float32),
        read_basis=torch.ones((2, hidden_size), dtype=torch.float32),
    )
    zero_tensor = LayerSteering(
        strength=torch.zeros((2,), dtype=torch.float32),
        basis=torch.ones((2, hidden_size), dtype=torch.float32),
    )
    assert _fused_steering_spec(None, hidden_size) == (0, False)
    assert _fused_steering_spec(zero_scalar, hidden_size) == (0, False)
    assert _fused_steering_spec(nonzero_scalar, hidden_size) == (2, True)
    assert _fused_steering_spec(zero_tensor, hidden_size) == (2, False)


@pytest.fixture
def cpu_decode_plans(monkeypatch):
    """Exercise handle resolution and launch validation with CPU operands and recorded kernel submissions."""
    launches = []
    for factory in ("compile_decode_combine_norm_pdl", "compile_decode_down_pdl", "compile_decode_gate_pdl"):
        monkeypatch.setattr(pdl, factory, lambda *args: args)
    monkeypatch.setattr(pdl, "current_cuda_stream", lambda *_args: None)
    monkeypatch.setattr(pdl, "run_compiled", lambda program, args: launches.append(program))
    require = pdl.require_prepared
    monkeypatch.setattr(pdl, "require_prepared", lambda plan, component, device: require(plan, component))

    def prepare(query, *, config=None, eps=1e-6):
        plan = pdl.plan_decode_combine_mix_pdl(query, device="cuda:0", override=config, eps=eps)
        config = config or plan.contract.default_config(query, None)
        plan.contract.validate_config(query, config, None)
        state = plan._materialize(SimpleNamespace(config=config), SimpleNamespace(ordinal=0))
        object.__setattr__(plan, "_prepared", SimpleNamespace(state=state, closed=False))
        return plan

    return prepare, launches


@pytest.mark.parametrize("has_injection,mlp,rank,oblique", [
    (True, False, 1, False), (False, False, 2, True),
    (True, False, 0, False), (False, True, 0, False),
])
def test_decode_pdl_plan_rebind_checks_traced_contract(cpu_decode_plans, has_injection, mlp, rank, oblique):
    prepare, launches = cpu_decode_plans
    query = pdl.DecodeCombineMixPdlQuery(
        tokens=4, hidden_size=2048, lowrank=256, has_next_injection=has_injection,
        fuse_mlp=mlp, steer_rank=rank, steer_oblique=oblique,
    )
    plan = prepare(query)
    inputs = pdl.DecodeCombineMixPdlBenchmarkInputs(query, torch.device("cpu"))
    recorded = []

    def backend(graph, examples):
        def run(*args):
            recorded.append((graph, args))
            return graph.forward(*args)
        return run

    def forward():
        return pdl.launch_decode_combine_mix_pdl_plan(
            inputs.residual, inputs.block_out, inputs.injection, inputs.norm_gain, inputs.w_down, inputs.w_up,
            plan=plan, shared_projected=inputs.shared_projected if mlp else None,
            shared_gate=inputs.shared_gate if mlp else None, steer_basis=inputs.steer_basis,
            steer_read_basis=inputs.steer_read_basis, steer_strength=inputs.steer_strength,
            steer_token_scale=inputs.steer_token_scale,
        )

    with torch.compiler.config.patch(unbacked_sources=r".*\._?handle$"):
        result = torch.compile(forward, backend=backend, fullgraph=True, dynamic=False)()
    assert (result[2] is not None) is has_injection
    (graph, args), = recorded
    # Replace only the symbolic handle. Running the Python wrapper again could retrace a different contract.
    index, = (i for i, arg in enumerate(args) if type(arg) is int and arg == plan.handle)

    def rebind(target):
        return graph(*args[:index], target.handle, *args[index + 1:])

    config = replace(plan.prepared.state.config, cn_warps=4, down_split_k=2, down_warps=4, gate_warps=8)
    compatible = prepare(query, config=config, eps=1e-5)
    launches.clear()
    rebind(compatible)
    state = compatible.prepared.state
    assert launches == [state.k_cn, state.k_dn, state.k_gt]
    launches.clear()

    mismatches = [
        ({"has_next_injection": not has_injection}, "next_injection"),
        ({"tokens": 8}, "bottleneck"),
        ({"hidden_size": 2560}, "block_input"),
        ({"lowrank": 128}, "bottleneck"),
    ]
    if rank:
        mismatches.extend([
            ({"steer_rank": 3}, "steer_basis"),
            ({"steer_oblique": not oblique}, "steer_oblique"),
        ])
        if not oblique:
            mismatches.append(({"steer_rank": 0}, "does not accept steering"))
    else:
        mismatches.append(({"fuse_mlp": not mlp}, "fuse_mlp"))
        if not mlp:
            mismatches.append(({"steer_rank": 2}, "requires steering"))
    for changes, error in mismatches:
        target = prepare(replace(query, **changes))
        with pytest.raises(ValueError, match=error):
            rebind(target)
        assert not launches


@pytest.mark.parametrize("rank", [0, 2])
@pytest.mark.parametrize("has_injection", [False, True])
def test_decode_pdl_plan_rejects_invalid_projections(cpu_decode_plans, rank, has_injection):
    from torch.fx.experimental.proxy_tensor import make_fx

    prepare, launches = cpu_decode_plans
    query = pdl.DecodeCombineMixPdlQuery(
        tokens=4, hidden_size=1024, lowrank=128, has_next_injection=has_injection, steer_rank=rank,
    )
    plan = prepare(query)
    inputs = pdl.DecodeCombineMixPdlBenchmarkInputs(query, torch.device("cpu"))

    def launch(w_down, w_up):
        return pdl.launch_decode_combine_mix_pdl_plan(
            inputs.residual, inputs.block_out, inputs.injection, inputs.norm_gain, w_down, w_up, plan=plan,
            steer_basis=inputs.steer_basis, steer_strength=inputs.steer_strength, steer_token_scale=inputs.steer_token_scale,
        )

    width = 4 * query.hidden_size
    rows = query.lowrank + (4 if has_injection else 0)
    down, up = inputs.w_down[:rows], inputs.w_up
    # Meta operands select the fake operator, so check mixed devices at the public boundary.
    with pytest.raises(ValueError, match="w_down"):
        launch(torch.empty_like(down, device="meta"), up)
    with pytest.raises(ValueError, match="w_up"):
        launch(down, torch.empty_like(up, device="meta"))
    assert not launches

    traced = make_fx(launch, tracing_mode="fake", _allow_non_fake_inputs=True)(down, up)
    for run in (launch, traced):
        run(down, up)
        assert len(launches) == 3
        launches.clear()
        for name, weight in (("w_down", down), ("w_up", up)):
            m, n = weight.shape
            for invalid in (
                weight.new_empty((n, m)).T,
                weight.new_empty((m, n + 8))[:, :n],
                weight.new_empty((m, n), dtype=torch.float16),
                weight[:-1], weight.new_empty((m + 1, n)), weight.new_empty((m, n - 1)),
            ):
                args = (invalid, up) if name == "w_down" else (down, invalid)
                with pytest.raises(ValueError, match=name):
                    run(*args)
                assert not launches
        wrong_rows = query.lowrank if has_injection else query.lowrank + 4
        with pytest.raises(ValueError, match="w_down"):
            run(down.new_empty((wrong_rows, width)), up)
        assert not launches


def test_decode_pdl_equal_queries_preserve_distinct_eps_per_plan(monkeypatch):
    """Two plans sharing an identical DecodeCombineMixPdlQuery materialize independent spec.eps values."""
    monkeypatch.setattr(pdl, "compile_decode_combine_norm_pdl", lambda *a, **kw: SimpleNamespace(kind="cn"))
    monkeypatch.setattr(pdl, "compile_decode_down_pdl", lambda *a, **kw: SimpleNamespace(kind="dn"))
    monkeypatch.setattr(pdl, "compile_decode_gate_pdl", lambda *a, **kw: SimpleNamespace(kind="gt"))
    monkeypatch.setattr(pdl, "load_programs", lambda _progs: None)
    monkeypatch.setattr(pdl, "attach_programs", lambda state, *_progs: state)

    query = pdl.DecodeCombineMixPdlQuery(
        tokens=8, hidden_size=2560, lowrank=320, has_next_injection=True,
        fuse_mlp=False, use_pdl=True, steer_rank=2, steer_oblique=True,
    )
    cfg = pdl.DecodeCombineMixPdlConfig(
        cn_warps=8, down_variant="dsmem8", down_split_k=4, down_warps=8, gate_warps=4,
    )
    plan_a = pdl.plan_decode_combine_mix_pdl(query, device=torch.device("cuda:0"), eps=1e-6)
    plan_b = pdl.plan_decode_combine_mix_pdl(query, device=torch.device("cuda:0"), eps=1e-5)
    selection = SimpleNamespace(config=cfg)
    detected = SimpleNamespace(ordinal=0)
    state_a = plan_a._materialize(selection, detected)
    state_b = plan_b._materialize(selection, detected)
    assert state_a.spec.eps == pytest.approx(1e-6)
    assert state_b.spec.eps == pytest.approx(1e-5)


def test_decode_pdl_compile_specs_exclude_device_ordinal(monkeypatch):
    """KernelCompileSpec keys stay invariant across CUDA ordinals while per-ordinal cache keys remain distinct."""
    from contextlib import nullcontext

    seen_devices: list[int] = []
    seen_streams: list[int] = []
    seen_specs: list[object] = []

    monkeypatch.setattr(
        torch.cuda, "device", lambda idx: (seen_devices.append(int(idx)), nullcontext())[1]
    )
    monkeypatch.setattr(pdl, "current_cuda_stream", lambda idx=0: int(idx))

    def _capture_compile(*args, compile_spec, **_kwargs):
        seen_streams.append(int(args[-1]))
        seen_specs.append(compile_spec)
        return compile_spec

    monkeypatch.setattr(pdl, "b12x_compile", _capture_compile)

    compile_cases = (
        (
            "combine_norm",
            lambda ordinal: pdl.compile_decode_combine_norm_pdl(2560, False, True, 8, ordinal),
            lambda ordinal: pdl._cn_cache_key(ordinal, 2560, False, True, 8),
        ),
        (
            "combine_norm_steered",
            lambda ordinal: pdl.compile_decode_combine_norm_pdl(
                2048, False, True, 8, ordinal, steer_rank=2, steer_oblique=True
            ),
            lambda ordinal: pdl._cn_cache_key(ordinal, 2048, False, True, 8, steer_rank=2, steer_oblique=True),
        ),
        (
            "down_m1",
            lambda ordinal: pdl.compile_decode_down_pdl(10240, 320, True, "m1", 1, 1, 5, True, ordinal),
            lambda ordinal: pdl._dn_cache_key(ordinal, 10240, 320, True, "m1", 1, 1, 5, True),
        ),
        (
            "down_dsmem16",
            lambda ordinal: pdl.compile_decode_down_pdl(10240, 320, True, "dsmem16", 16, 4, 8, True, ordinal),
            lambda ordinal: pdl._dn_cache_key(ordinal, 10240, 320, True, "dsmem16", 16, 4, 8, True),
        ),
        (
            "down_dsmem8",
            lambda ordinal: pdl.compile_decode_down_pdl(10240, 320, True, "dsmem8", 16, 4, 8, True, ordinal),
            lambda ordinal: pdl._dn_cache_key(ordinal, 10240, 320, True, "dsmem8", 16, 4, 8, True),
        ),
        (
            "gate",
            lambda ordinal: pdl.compile_decode_gate_pdl(2560, 320, 16, 4, True, ordinal),
            lambda ordinal: pdl._gt_cache_key(ordinal, 2560, 320, 16, 4, True),
        ),
    )

    compile_fns = (
        pdl.compile_decode_combine_norm_pdl,
        pdl.compile_decode_down_pdl,
        pdl.compile_decode_gate_pdl,
    )
    for fn in compile_fns:
        fn.cache_clear()
    try:
        canonical_specs: dict[str, object] = {}
        for label, compile_fn, cache_key_fn in compile_cases:
            spec_dev0 = compile_fn(0)
            spec_dev1 = compile_fn(1)
            assert spec_dev0 == spec_dev1, f"{label} KernelCompileSpec diverged across ordinals"
            assert cache_key_fn(0) != cache_key_fn(1), f"{label} process cache key must remain per-ordinal"
            canonical_specs[label] = spec_dev0

        assert len({spec.json_key for spec in canonical_specs.values()}) == len(compile_cases)
        assert seen_devices == [0, 1] * len(compile_cases)
        assert seen_streams == [0, 1] * len(compile_cases)

        # Same-device specialization changes still produce distinct compile specs.
        assert pdl.compile_decode_combine_norm_pdl(2048, False, True, 8, 0, steer_rank=1, steer_oblique=True) != (
            canonical_specs["combine_norm_steered"]
        )
        assert pdl.compile_decode_down_pdl(10240, 320, True, "dsmem16", 16, 2, 8, True, 0) != (
            canonical_specs["down_dsmem16"]
        )
        assert pdl.compile_decode_gate_pdl(2560, 320, 16, 8, True, 0) != canonical_specs["gate"]
        assert len(seen_specs) == 2 * len(compile_cases) + 3
    finally:
        for fn in compile_fns:
            fn.cache_clear()
