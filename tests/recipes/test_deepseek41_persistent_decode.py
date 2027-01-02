# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU verification suite for DeepSeek-V4.1 SM120 persistent decode wiring.

Covers (strictly on CPU with ``CUDA_VISIBLE_DEVICES=""``):
1. Clean-architecture invariants (Apache-2.0 header, zero ``import os`` / env vars).
2. ``DecodeFusionPolicy`` defaults, SM121 exclusion, validation, and weight-layout fingerprint invariance.
3. Fail-closed ``inspect_persistent_decode_layer`` guards starting from passing baselines
   (W4A8 dense, W4A8 inline CSF, partial-width shared expert, and TrellisMX P8) mutating
   one invariant at a time, including scale tile extents, CUDA device mismatches, active-SM
   propagation, and below-floor device rejection.
4. Bucket-aligned ``compile_max_tokens`` & ``mlp_transport`` consistency across eligibility,
   plan queries, and IPC geometry for non-bucket-boundary token counts.
5. ``staged.py`` carry layouts, ``schema_key`` non-collision across stem/tail/boundary stage
   keys with matching layer-0 signatures, ``_layer_out_mode`` & ``link_persistent_decode_layers``
   fail-closed epilogue validation, template collapse across distinct handles, in-flight
   ``write_stream_mean`` aux capture, and ``EPILOGUE_FUSED_NEXT_PRE_ATTN`` tail handoff.
6. TP=4 TrellisMX ``inter=2304`` (``inter_local=576``) options gating in ``trellismx.py`` and
   ``tiered_moe/packer.py``, plus ``persist_p8_runtime_fields`` None-scale guard.
7. Ignition AOT ``FakeTensorMode`` + ``aot_forward`` tracing of both custom ops,
   ``forward_metadata.dumps/loads`` / ``pickle`` round-trip, active-SM capture floor recording,
   and stream/capture-safe ``_ensure_l2_persistence``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass as _dataclass, replace
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x._lib.utils.device import scale_min_compute_sms, track_capture_min_compute_sms
from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
from b12x.quantization import mxfp8
from ignition.preparation.aot import aot_forward, bind_device
from ignition.preparation.forward_metadata import dumps as fm_dumps, loads as fm_loads

from hyperflare_recipes.components import persistent_decode as pd_mod
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.persistent_decode import (
    EPILOGUE_COLLAPSE_FINAL_NORM,
    EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    EPILOGUE_POST_ONLY,
    PERSISTENT_DECODE_TUNING,
    PersistentDecodePlanQuery,
    PreparedPersistentDecodeLayer,
    inspect_persistent_decode_layer,
    link_persistent_decode_layers,
)
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.deepseek41.staged import (
    StagedNonDmaGenerationForward,
    _CarryLayout,
    _GeometryLayout,
    _MetadataLayout,
    _ProposalCarryLayout,
    _assemble_decoder_tail_outputs,
    _build_verify_or_packed_stages,
    _infer_standard_carry_layout,
    _layer_out_mode,
    _layer_produces_stream_mean_aux,
    _layer_structural_signature,
    _prev_layer_captures_aux,
    _store_outgoing_to_carry,
    _unpack_incoming_from_carry,
)
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    DecodeFusionPolicy,
    DeepSeek41TP3Policy,
)
from hyperflare_recipes.recipes.deepseek41.trellismx import ds41_inline_csf_options


def _sample_text_config() -> dict:
    return {
        "hidden_size": 5120,
        "num_experts_per_tok": 6,
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "rms_norm_eps": 1e-20,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "swiglu_limit": 10.0,
        "o_groups": 8,
    }


class _FakeCudaTensor(torch.Tensor):
    """Real CPU-backed torch.Tensor subclass reporting a synthetic CUDA device for CPU tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, cuda_index: int = 0):
        t = torch.Tensor._make_subclass(cls, data, require_grad=False)
        t._fake_device = torch.device("cuda", int(cuda_index))
        return t

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return self._fake_device

    def permute(self, *dims):
        return _FakeCudaTensor(torch.Tensor.permute(self.as_subclass(torch.Tensor), *dims), self._fake_device.index)

    def contiguous(self, *args, **kwargs):
        return _FakeCudaTensor(
            torch.Tensor.contiguous(self.as_subclass(torch.Tensor), *args, **kwargs), self._fake_device.index
        )

    def view(self, *args, **kwargs):
        return _FakeCudaTensor(
            torch.Tensor.view(self.as_subclass(torch.Tensor), *args, **kwargs), self._fake_device.index
        )


def _fake_cuda(shape: tuple[int, ...], dtype: torch.dtype, *, cuda_index: int = 0) -> _FakeCudaTensor:
    return _FakeCudaTensor(torch.zeros(shape, dtype=dtype), cuda_index=cuda_index)


def _fake_wo_a_values(local_groups: int, rank_dim: int, group_width: int, *, cuda_index: int = 0) -> _FakeCudaTensor:
    phys = torch.zeros((local_groups, rank_dim, group_width), dtype=torch.float8_e4m3fn)
    view = phys.permute(1, 2, 0)
    return _FakeCudaTensor(view, cuda_index=cuda_index)


def _fake_scale_mma(
    rows: int, cols: int, groups: int = 1, *, cuda_index: int = 0, m_tiles: int | None = None, k_tiles: int | None = None
) -> _FakeCudaTensor:
    mt = (rows + 127) // 128 if m_tiles is None else int(m_tiles)
    kt = (cols + 127) // 128 if k_tiles is None else int(k_tiles)
    phys = torch.zeros((groups, mt, kt, 32, 4, 4), dtype=torch.uint8)
    view = phys.permute(3, 4, 1, 5, 2, 0)
    assert tuple(view.shape) == (32, 4, mt, 4, kt, groups)
    return _FakeCudaTensor(view, cuda_index=cuda_index)


def _make_passing_w4a8_weights(
    *,
    hidden: int = 5120,
    inter_local: int = 576,
    shared_inter: int = 576,
    num_experts: int = 32,
    local_groups: int = 8,
    rank_dim: int = 1024,
    group_width: int = 4096,
    cuda_index: int = 0,
    use_csf: bool = False,
):
    wo_a = SimpleNamespace(
        values=_fake_wo_a_values(local_groups, rank_dim, group_width, cuda_index=cuda_index),
        scale_mma=_fake_scale_mma(rank_dim, group_width, local_groups, cuda_index=cuda_index),
    )
    wo_b = SimpleNamespace(
        values=_fake_cuda((hidden, local_groups * rank_dim), torch.float8_e4m3fn, cuda_index=cuda_index),
        scale_mma=_fake_scale_mma(hidden, local_groups * rank_dim, 1, cuda_index=cuda_index),
    )
    out_w = SimpleNamespace(
        wo_a=wo_a,
        wo_b=wo_b,
        groups=local_groups,
        rank=rank_dim,
        group_width=group_width,
    )

    sh_gu_weight = SimpleNamespace(
        values=_fake_cuda((2 * shared_inter, hidden), torch.float8_e4m3fn, cuda_index=cuda_index),
        scale_mma=_fake_scale_mma(2 * shared_inter, hidden, 1, cuda_index=cuda_index),
    )
    sh_dn_weight = SimpleNamespace(
        values=_fake_cuda((hidden, shared_inter), torch.float8_e4m3fn, cuda_index=cuda_index),
        scale_mma=_fake_scale_mma(hidden, shared_inter, 1, cuda_index=cuda_index),
    )
    gu = MXFP8LinearWeight(sh_gu_weight, hidden, hidden, 2 * shared_inter)
    dn = MXFP8LinearWeight(sh_dn_weight, shared_inter, shared_inter, hidden)
    shared = MLPWeights(gate_up=gu, down=dn)

    rep_val = SimpleNamespace(
        source_format="fp4_e8m0_k32",
        w13_layout="w31",
        intermediate_size=inter_local,
        num_experts=num_experts,
        hidden_size=hidden,
        n64_repack=(inter_local % 128 == 64),
        weight_pack="canonical_presplit",
        w13_rp=_fake_cuda((num_experts, 2 * inter_local, hidden // 2), torch.uint8, cuda_index=cuda_index),
        w2_rp=_fake_cuda((num_experts, hidden, inter_local // 2), torch.uint8, cuda_index=cuda_index),
        w13_sfb=_fake_cuda((num_experts, 2 * inter_local, hidden // 32), torch.uint8, cuda_index=cuda_index),
        w2_sfb=_fake_cuda((num_experts, hidden, inter_local // 32), torch.uint8, cuda_index=cuda_index),
    )
    csf_decoder = None
    if use_csf:
        first_payload = SimpleNamespace(
            storage=_fake_cuda((256,), torch.uint8, cuda_index=cuda_index),
            quantization="mxfp4",
            native_codes=True,
            group_record_bytes=3,
            sections=2,
            rows=inter_local,
            columns=hidden // 32,
            num_experts=num_experts * 2,
            destination=3,
        )
        second_payload = SimpleNamespace(
            storage=_fake_cuda((256,), torch.uint8, cuda_index=cuda_index),
            quantization="mxfp4",
            native_codes=True,
            group_record_bytes=3,
            sections=1,
            rows=hidden,
            columns=inter_local // 32,
            num_experts=num_experts,
            destination=3,
        )
        csf_decoder = SimpleNamespace(
            first=SimpleNamespace(scales=first_payload),
            second=SimpleNamespace(scales=second_payload),
        )
    experts_impl = SimpleNamespace(
        representation=SimpleNamespace(quant_mode="w4a8_mx", value=rep_val),
        activation="silu",
        w1_alphas=_fake_cuda((num_experts,), torch.float32, cuda_index=cuda_index),
        w2_alphas=_fake_cuda((num_experts,), torch.float32, cuda_index=cuda_index),
        nvfp4_csf=csf_decoder,
        _is_offloaded_layer_scales=False,
    )
    experts_container = SimpleNamespace(
        hot_map=None,
        experts=experts_impl,
        shared=shared,
        router=_fake_cuda((num_experts, hidden), torch.bfloat16, cuda_index=cuda_index),
        correction=_fake_cuda((num_experts,), torch.float32, cuda_index=cuda_index),
        vision_correction=_fake_cuda((num_experts,), torch.float32, cuda_index=cuda_index),
    )
    residual = {
        "attn_norm.weight": _fake_cuda((hidden,), torch.bfloat16, cuda_index=cuda_index),
        "ffn_norm.weight": _fake_cuda((hidden,), torch.bfloat16, cuda_index=cuda_index),
        "hc_attn_fn": _fake_cuda((24, 4 * hidden), torch.float32, cuda_index=cuda_index),
        "hc_attn_scale": _fake_cuda((3,), torch.float32, cuda_index=cuda_index),
        "hc_attn_base": _fake_cuda((24,), torch.float32, cuda_index=cuda_index),
        "hc_ffn_fn": _fake_cuda((24, 4 * hidden), torch.float32, cuda_index=cuda_index),
        "hc_ffn_scale": _fake_cuda((3,), torch.float32, cuda_index=cuda_index),
        "hc_ffn_base": _fake_cuda((24,), torch.float32, cuda_index=cuda_index),
    }
    return SimpleNamespace(
        attention={"output": out_w},
        experts=experts_container,
        residual=residual,
    )


def _stub_persistent_decode(
    *,
    handle: int,
    backend: str = "w4a8",
    epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
    emit_next_mxfp8: bool = True,
    write_stream_mean: bool = False,
    has_attn_fn: bool = True,
    run_ffn_fn: bool = True,
    csf_inline: bool = False,
    weight_pack: str = "canonical_presplit",
    wire_mode: str = "bf16",
    has_valid_tokens: bool = True,
    has_image_bias: bool = False,
    has_token_scale: bool = False,
    shared_inter: int = 512,
    local_groups: int = 2,
    p8_input_mode: str = "1plane",
    rp2_stride: int = 0,
    fp16_route_output: bool = False,
    persistent_incoming: bool = True,
):
    pd_obj = SimpleNamespace(
        handle=handle,
        backend=backend,
        epilogue_mode=epilogue_mode,
        write_stream_mean=write_stream_mean,
        emit_next_mxfp8=emit_next_mxfp8,
        has_attn_fn=has_attn_fn,
        run_ffn_fn=run_ffn_fn,
        csf_inline=csf_inline,
        weight_pack=weight_pack,
        wire_mode=wire_mode,
        has_valid_tokens=has_valid_tokens,
        has_image_bias=has_image_bias,
        has_token_scale=has_token_scale,
        shared_inter=shared_inter,
        local_groups=local_groups,
        p8_input_mode=p8_input_mode,
        rp2_stride=rp2_stride,
        fp16_route_output=fp16_route_output,
    )
    return SimpleNamespace(
        tokens=16,
        persistent_decode=pd_obj,
        persistent_incoming=persistent_incoming,
        attention=SimpleNamespace(
            mode="decode",
            ratio=2,
            window_page_size=128,
            global_kv=None,
            selectors=(),
            external_tail=True,
            output_projection=None,
        ),
        attention_hc=None,
        ffn_hc=None,
        experts=None,
        shared=None,
        post=None,
    )


# ---------------------------------------------------------------------------
# 1. Clean-architecture invariants
# ---------------------------------------------------------------------------


def test_persistent_decode_module_has_clean_spdx_and_zero_os_env_sprawl():
    src_path = Path(pd_mod.__file__)
    text = src_path.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: Apache-2.0" in text[:400]
    assert "os.environ" not in text
    assert "FLARE_" not in text
    assert "prewarm_persistent_decode_cubins" not in text
    assert "supports_persistent_decode_layer" not in text
    assert "get_device_properties" not in text
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "os", "persistent_decode.py must not import os"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "os", "persistent_decode.py must not import from os"


# ---------------------------------------------------------------------------
# 2. DecodeFusionPolicy defaults, SM121 exclusion, validation & fingerprint invariance
# ---------------------------------------------------------------------------


def test_decode_fusion_policy_persistent_decode_defaults_and_validation():
    # TP=3 resident SM120 -> enabled by default.
    pol_tp3 = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_tp3.decode.persistent_decode is True
    assert pol_tp3.decode.persistent_decode_max_tokens == 128
    assert pol_tp3.decode.persistent_decode_wire_mode == "bf16"

    # TP=4 resident SM120 -> enabled by default.
    pol_tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_tp4.decode.persistent_decode is True
    assert pol_tp4.decode.persistent_decode_max_tokens == 128
    assert pol_tp4.decode.persistent_decode_wire_mode == "bf16"

    # TrellisMX resident (TP=1/2/3/4) on SM120 -> enabled; on SM121 -> disabled until tested!
    for ws in (1, 2, 3, 4):
        pol_tmx = DeepSeek41TP3Policy.resolve(
            world_size=ws,
            prefill_chunk_size=16384,
            trellismx=True,
            tiered_offload=False,
        )
        assert pol_tmx.decode.persistent_decode is True

        pol_tmx_sm121 = DeepSeek41TP3Policy.resolve(
            world_size=ws,
            prefill_chunk_size=16384,
            trellismx=True,
            tiered_offload=False,
            is_sm121=True,
        )
        assert pol_tmx_sm121.decode.persistent_decode is False

    # TrellisMX offload, SM103, RoCE, tiered offload, and conservative baseline -> disabled.
    pol_tmx_offload = DeepSeek41TP3Policy.resolve(
        world_size=1,
        prefill_chunk_size=16384,
        trellismx=True,
        tiered_offload=True,
    )
    assert pol_tmx_offload.decode.persistent_decode is False

    pol_sm103 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        is_sm103=True,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_sm103.decode.persistent_decode is False

    pol_roce = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        is_roce=True,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_roce.decode.persistent_decode is False

    pol_tiered = DeepSeek41TP3Policy.resolve(
        world_size=4, prefill_chunk_size=16384, tiered_offload=True
    )
    assert pol_tiered.decode.persistent_decode is False

    pol_tp8 = DeepSeek41TP3Policy.resolve(world_size=8, prefill_chunk_size=16384)
    assert pol_tp8.decode.persistent_decode is False

    # Weight layout fingerprints are strictly invariant to persistent_decode (zero VRAM/loader delta).
    pol_tp4_off = replace(pol_tp4, decode=replace(pol_tp4.decode, persistent_decode=False))
    assert pol_tp4.target_weight_layout_fingerprint() == pol_tp4_off.target_weight_layout_fingerprint()
    assert pol_tp4.draft_weight_layout_fingerprint() == pol_tp4_off.draft_weight_layout_fingerprint()

    # Bounds and wire_mode validation on DecodeFusionPolicy.
    with pytest.raises(ValueError, match="persistent_decode_max_tokens"):
        DecodeFusionPolicy(persistent_decode=True, persistent_decode_max_tokens=-1)
    with pytest.raises(ValueError, match="persistent_decode_max_tokens"):
        DecodeFusionPolicy(persistent_decode=True, persistent_decode_max_tokens=129)
    with pytest.raises(ValueError, match="persistent_decode_wire_mode"):
        DecodeFusionPolicy(persistent_decode=True, persistent_decode_wire_mode="int4")
    with pytest.raises(ValueError, match="persistent_decode_wire_mode"):
        DecodeFusionPolicy(persistent_decode=True, persistent_decode_wire_mode="hybrid_mxfp8_ag")


# ---------------------------------------------------------------------------
# 3. Fail-closed eligibility checks (from a passing baseline, 1 mutation each)
# ---------------------------------------------------------------------------


def test_inspect_persistent_decode_layer_fail_closed_guards(monkeypatch):
    cfg = _sample_text_config()
    shard = TensorParallelShard(0, 1)
    cuda0 = torch.device("cuda:0")
    supported_calls: list[dict] = []

    def _allow_supported(dev, **kw):
        supported_calls.append({"dev": dev, **kw})
        return True

    monkeypatch.setattr(pd_mod, "_b12x_decode_is_supported", _allow_supported)
    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev: 48)
    real_inspect_tmx = pd_mod._inspect_trellismx_p8
    monkeypatch.setattr(pd_mod, "_inspect_trellismx_p8", lambda *_a, **_kw: None)

    common = dict(text_config=cfg, shard=shard, tokens=12, mode="decode", runtime=None, device=cuda0)

    # 3a. Passing baseline: W4A8 dense with partial-width shared_inter=576 (rounded-up tiles 9x40 & 40x5)!
    base_w = _make_passing_w4a8_weights(inter_local=576, shared_inter=576, use_csf=False)
    res = inspect_persistent_decode_layer(base_w, **common)
    assert res is not None
    spec, tensors, att = res
    assert spec.backend == "w4a8"
    assert spec.csf_inline is False
    assert spec.max_tokens == 12
    assert spec.compile_max_tokens == 16
    assert spec.shared_inter == 576
    assert att is None
    assert tensors["sh_down_s"].shape == (32, 4, 40, 4, 5, 1)
    assert supported_calls[-1]["max_tokens"] == 16
    assert supported_calls[-1]["backend"] == "w4a8"

    # 3b. Passing baseline: W4A8 inline CSF.
    csf_w = _make_passing_w4a8_weights(inter_local=576, shared_inter=576, use_csf=True)
    res_csf = inspect_persistent_decode_layer(csf_w, **common)
    assert res_csf is not None and res_csf[0].csf_inline is True

    # 3c. Early / policy / topology rejections on the passing baseline.
    assert inspect_persistent_decode_layer(base_w, **{**common, "device": torch.device("cpu")}) is None
    assert inspect_persistent_decode_layer(base_w, **{**common, "mode": "prefill"}) is None
    assert inspect_persistent_decode_layer(base_w, **{**common, "steering": object()}) is None
    assert inspect_persistent_decode_layer(base_w, **{**common, "boundary": object()}) is None
    assert inspect_persistent_decode_layer(base_w, **{**common, "tokens": 0}) is None
    assert inspect_persistent_decode_layer(base_w, **{**common, "tokens": 97, "max_tokens_cap": 96}) is None
    assert inspect_persistent_decode_layer(base_w, **{**common, "tokens": 129, "max_tokens_cap": 256}) is None
    assert inspect_persistent_decode_layer(base_w, **{**common, "wire_mode": "hybrid_mxfp8_ag"}) is None
    assert inspect_persistent_decode_layer(base_w, **{**common, "shard": TensorParallelShard(0, 8)}) is None
    assert (
        inspect_persistent_decode_layer(base_w, **{**common, "text_config": {**cfg, "scoring_func": "unknown"}})
        is None
    )
    # Multi-rank without runtime -> channel rejection.
    assert inspect_persistent_decode_layer(base_w, **{**common, "shard": TensorParallelShard(0, 4)}) is None

    # 3d. Hot-map & offloaded-scales rejections (mutated on passing baseline!).
    w_hot = _make_passing_w4a8_weights()
    w_hot.experts.hot_map = _fake_cuda((4,), torch.int32)
    assert inspect_persistent_decode_layer(w_hot, **common) is None

    w_off = _make_passing_w4a8_weights()
    w_off.experts.experts._is_offloaded_layer_scales = True
    assert inspect_persistent_decode_layer(w_off, **common) is None

    # 3e. WO-A & WO-B scale_mma full M-/K-tile extents & CUDA device guards!
    # 1-tile WO-B scale tensor for 5,120-row projection (requires 40 M-tiles) MUST fail closed!
    w_bad_wob_m = _make_passing_w4a8_weights()
    w_bad_wob_m.attention["output"].wo_b.scale_mma = _fake_scale_mma(5120, 8 * 1024, 1, m_tiles=1)
    assert inspect_persistent_decode_layer(w_bad_wob_m, **common) is None

    w_bad_wob_k = _make_passing_w4a8_weights()
    w_bad_wob_k.attention["output"].wo_b.scale_mma = _fake_scale_mma(5120, 8 * 1024, 1, k_tiles=1)
    assert inspect_persistent_decode_layer(w_bad_wob_k, **common) is None

    w_bad_woa_m = _make_passing_w4a8_weights()
    w_bad_woa_m.attention["output"].wo_a.scale_mma = _fake_scale_mma(1024, 4096, 8, m_tiles=1)
    assert inspect_persistent_decode_layer(w_bad_woa_m, **common) is None

    w_bad_woa_dev = _make_passing_w4a8_weights()
    w_bad_woa_dev.attention["output"].wo_a.scale_mma = _fake_scale_mma(1024, 4096, 8, cuda_index=1)
    assert inspect_persistent_decode_layer(w_bad_woa_dev, **common) is None

    # 3f. Shared expert scale_mma tile extents & CUDA device mismatch!
    w_bad_sh_gu_m = _make_passing_w4a8_weights(shared_inter=576)
    w_bad_sh_gu_m.experts.shared.gate_up.weight.scale_mma = _fake_scale_mma(2 * 576, 5120, 1, m_tiles=8)
    assert inspect_persistent_decode_layer(w_bad_sh_gu_m, **common) is None

    w_bad_sh_dn_k = _make_passing_w4a8_weights(shared_inter=576)
    w_bad_sh_dn_k.experts.shared.down.weight.scale_mma = _fake_scale_mma(5120, 576, 1, k_tiles=4)
    assert inspect_persistent_decode_layer(w_bad_sh_dn_k, **common) is None

    w_bad_sh_dev = _make_passing_w4a8_weights(shared_inter=576)
    w_bad_sh_dev.experts.shared.down.weight.scale_mma = _fake_scale_mma(5120, 576, 1, cuda_index=1)
    assert inspect_persistent_decode_layer(w_bad_sh_dev, **common) is None

    # 3g. Norm / fn dtypes & residual guards.
    w_bad_fn = _make_passing_w4a8_weights()
    w_bad_fn.residual["hc_ffn_fn"] = _fake_cuda((24, 4 * 5120), torch.bfloat16)
    assert inspect_persistent_decode_layer(w_bad_fn, **common) is None

    w_bad_norm = _make_passing_w4a8_weights()
    w_bad_norm.residual["ffn_norm.weight"] = _fake_cuda((5120,), torch.float16)
    assert inspect_persistent_decode_layer(w_bad_norm, **common) is None

    # 3h. W4A8 n64_repack & CSF inline payload guards.
    w_bad_n64 = _make_passing_w4a8_weights(inter_local=576)
    w_bad_n64.experts.experts.representation.value.n64_repack = False
    assert inspect_persistent_decode_layer(w_bad_n64, **common) is None

    w_bad_csf_rec = _make_passing_w4a8_weights(inter_local=576, use_csf=True)
    w_bad_csf_rec.experts.experts.nvfp4_csf.first.scales.group_record_bytes = 2
    assert inspect_persistent_decode_layer(w_bad_csf_rec, **common) is None

    # inter_local=576 => second.columns = 18 (not % 4 == 0), so destination=2 MUST fail closed!
    w_bad_csf_dest = _make_passing_w4a8_weights(inter_local=576, use_csf=True)
    w_bad_csf_dest.experts.experts.nvfp4_csf.second.scales.destination = 2
    assert inspect_persistent_decode_layer(w_bad_csf_dest, **common) is None

    w_bad_csf_dev = _make_passing_w4a8_weights(inter_local=576, use_csf=True)
    w_bad_csf_dev.experts.experts.nvfp4_csf.second.scales.storage = _fake_cuda((256,), torch.uint8, cuda_index=1)
    assert inspect_persistent_decode_layer(w_bad_csf_dev, **common) is None

    # 3i. Active-SM below-floor & _b12x_decode_is_supported rejection -> clean fail-closed fallback!
    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev: 0)
    assert inspect_persistent_decode_layer(base_w, **common) is None

    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev: 16)
    monkeypatch.setattr(pd_mod, "_b12x_decode_is_supported", lambda *_a, **_kw: False)
    assert inspect_persistent_decode_layer(base_w, **common) is None

    # 3j. TrellisMX P8 passing baseline + attachment rejection + _b12x_decode_is_supported rejection.
    fake_tmx_att = SimpleNamespace(
        contract=SimpleNamespace(intermediate_size=1152, num_experts=32),
        backend=SimpleNamespace(identity="p8"),
        options=SimpleNamespace(identity="opt"),
    )
    monkeypatch.setattr(pd_mod, "_b12x_decode_is_supported", _allow_supported)
    monkeypatch.setattr(
        pd_mod, "_inspect_trellismx_p8", lambda *_a, **_kw: ("rp2", 64, True, object(), fake_tmx_att)
    )
    res_tmx = inspect_persistent_decode_layer(base_w, **common)
    assert res_tmx is not None and res_tmx[0].backend == "trellismx_p8" and res_tmx[2] is fake_tmx_att
    assert supported_calls[-1]["backend"] == "trellismx_p8"
    assert supported_calls[-1]["max_tokens"] == 16

    # Expert count mismatch on TrellisMX attachment -> fails closed.
    bad_tmx_att = SimpleNamespace(contract=SimpleNamespace(intermediate_size=1152, num_experts=16))
    monkeypatch.setattr(
        pd_mod, "_inspect_trellismx_p8", lambda *_a, **_kw: ("rp2", 64, True, object(), bad_tmx_att)
    )
    assert inspect_persistent_decode_layer(base_w, **common) is None

    # Non-128-multiple TrellisMX intermediate (e.g. TP=4 inter=2304 => 576) -> fails closed in _inspect_trellismx_p8.
    from b12x.moe.fused_moe import trellismx_p8 as _tmx_p8_mod

    fake_576_att = SimpleNamespace(
        runtime=SimpleNamespace(full_coupled=True, deterministic_output=True),
        contract=SimpleNamespace(
            top_k=6, hidden_size=5120, intermediate_size=576, device=torch.device("cuda:0")
        ),
    )
    monkeypatch.setattr(
        _tmx_p8_mod, "trellismx_p8_attachment", lambda _e: SimpleNamespace(require_live=lambda: fake_576_att)
    )
    assert real_inspect_tmx(object(), tokens=4, hidden_size=5120, top_k=6, device=torch.device("cuda:0")) is None

    # Below-floor rejection on TrellisMX P8 -> fails closed.
    monkeypatch.setattr(
        pd_mod, "_inspect_trellismx_p8", lambda *_a, **_kw: ("rp2", 64, True, object(), fake_tmx_att)
    )
    monkeypatch.setattr(pd_mod, "_b12x_decode_is_supported", lambda *_a, **_kw: False)
    assert inspect_persistent_decode_layer(base_w, **common) is None


# ---------------------------------------------------------------------------
# 4. compile_max_tokens bucketing & mlp_transport consistency
# ---------------------------------------------------------------------------


def test_compile_max_tokens_bucketing_and_mlp_transport_plan_query_consistency(monkeypatch):
    cfg = _sample_text_config()
    cuda0 = torch.device("cuda:0")
    shard4 = TensorParallelShard(0, 4)
    w_tp4 = _make_passing_w4a8_weights(local_groups=2, inter_local=576, shared_inter=576)

    def _make_fake_runtime(eager_buffer_bytes: int):
        state = SimpleNamespace(
            eager_tables=(0x10000, 0x20000),
            eager_buffer_bytes=eager_buffer_bytes,
            plain_payload_ready_region_packs=1024,
        )
        channel = SimpleNamespace(
            world_size=4,
            rank=0,
            _ext=SimpleNamespace(_state=lambda _ptr: state),
            _ptr=1,
        )
        return SimpleNamespace(_channel=channel)

    monkeypatch.setattr(pd_mod, "_resolve_oneshot_channel", lambda rt: None if rt is None else rt._channel)
    monkeypatch.setattr(pd_mod.collectives, "_roce", lambda _rt: False)
    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev: 64)
    monkeypatch.setattr(pd_mod, "_inspect_trellismx_p8", lambda *_a, **_kw: None)

    seen_supported_m: list[int] = []

    def _record_supported(_dev, **kw):
        seen_supported_m.append(int(kw["max_tokens"]))
        return True

    monkeypatch.setattr(pd_mod, "_b12x_decode_is_supported", _record_supported)

    # Non-bucket-boundary tokens (5 -> 8, 12 -> 16, 97 -> 128) MUST evaluate channel,
    # _b12x_decode_is_supported, transport, and mlp_transport consistently at compile_max_tokens.
    # For M=97 (bucket 128) in 2-shot RSAG: 3 banks * 2 * 128 * 640 packs * 16 B = 7,864,320 B.
    # A channel sized ONLY for raw M=97 (3 * 2 * 97 * 640 * 16 = 5,959,680 B) MUST fail closed!
    rt_only_97 = _make_fake_runtime(6_200_000)
    assert (
        inspect_persistent_decode_layer(
            w_tp4, text_config=cfg, shard=shard4, tokens=97, mode="decode", runtime=rt_only_97, device=cuda0, max_tokens_cap=128
        )
        is None
    )

    rt_full = _make_fake_runtime(16 << 20)
    for raw_t, exp_bucket, exp_attn_tr, exp_mlp_tr in (
        (5, 8, "rsag", "oneshot"),
        (12, 16, "rsag", "rsag"),
        (97, 128, "rsag", "rsag"),
    ):
        res = inspect_persistent_decode_layer(
            w_tp4,
            text_config=cfg,
            shard=shard4,
            tokens=raw_t,
            mode="decode",
            runtime=rt_full,
            device=cuda0,
            max_tokens_cap=128,
        )
        assert res is not None, f"expected tokens={raw_t} (bucket={exp_bucket}) to pass"
        spec, tensors, _ = res
        assert spec.max_tokens == raw_t
        assert spec.compile_max_tokens == exp_bucket
        assert spec.transport == exp_attn_tr
        assert spec.mlp_transport == exp_mlp_tr
        assert seen_supported_m[-1] == exp_bucket

        # _resolve_ipc_params uses compile_max_tokens consistently with _check_channel_eligibility!
        layer = PreparedPersistentDecodeLayer.__new__(PreparedPersistentDecodeLayer)
        layer.world_size = 4
        layer.max_tokens = raw_t
        layer.compile_max_tokens = exp_bucket
        layer.hidden_size = 5120
        layer.transport = exp_attn_tr
        layer.mlp_transport = exp_mlp_tr
        layer.num_banks = spec.num_banks
        layer.runtime = rt_full
        monkeypatch.setattr(
            pd_mod,
            "decode_channel_sentinel_params",
            lambda _ch: (0x10000, 0x20000, spec.shard_packs, 1024, False, 0),
        )
        ipc, _phase = layer._resolve_ipc_params()
        _, exp_stride, exp_ag = pd_mod.tile_ar_bank_geometry(
            exp_bucket, 5120, spec.shard_packs, two_shot=(exp_attn_tr == "rsag" or exp_mlp_tr == "rsag")
        )
        assert ipc["bank_stride_packs"] == exp_stride
        assert ipc["ag_off_packs"] == exp_ag

    # PersistentDecodePlanQuery includes mlp_transport and distinguishes otherwise identical queries.
    assert "mlp_transport" in PERSISTENT_DECODE_TUNING.query_fields
    q_base = PersistentDecodePlanQuery(
        backend="w4a8",
        hidden_size=5120,
        inter_local=576,
        experts=32,
        top_k=6,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=576,
        world_size=4,
        max_tokens=8,
        weight_pack="canonical_presplit",
        csf_inline=False,
        wire_mode="bf16",
        mlp_transport="oneshot",
        epilogue_mode=EPILOGUE_POST_ONLY,
        has_attn_fn=True,
        run_ffn_fn=True,
        write_stream_mean=False,
        has_token_scale=False,
        fuse_inv_rope=True,
        fn_is_bf16=False,
        norm_is_bf16=True,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=True,
        bias_is_bf16=False,
        rms_eps=1e-20,
        hc_eps=1e-6,
        norm_eps=1e-20,
        sinkhorn_iters=20,
        swiglu_limit=10.0,
        emit_next_mxfp8=False,
        num_banks=3,
    )
    q_rsag = replace(q_base, mlp_transport="rsag")
    assert q_base != q_rsag
    assert PERSISTENT_DECODE_TUNING.encode_query(q_base) != PERSISTENT_DECODE_TUNING.encode_query(q_rsag)
    with pytest.raises(ValueError, match="mlp_transport"):
        PERSISTENT_DECODE_TUNING.validate_query(replace(q_base, mlp_transport="bogus"), None)
    with pytest.raises(ValueError, match="mlp_transport"):
        PERSISTENT_DECODE_TUNING.validate_query(replace(q_base, world_size=1, mlp_transport="oneshot"), None)


# ---------------------------------------------------------------------------
# 5. Staged carry layouts, schema_key stage-key non-collision, epilogues & tail
# ---------------------------------------------------------------------------


def test_staged_carry_layout_persistent_bf16_mxfp8_and_schema_key_non_collision():
    dev = torch.device("cpu")
    tokens, hidden = 16, 5120
    qkv_shapes = mxfp8.dense_rows_storage_shapes(tokens, hidden)

    lay_deferred5 = _CarryLayout(
        tokens=tokens,
        hidden=hidden,
        has_mhc4=False,
        has_deferred5=True,
        qkv_dense_layout=None,
        device=dev,
        has_persistent_norm=False,
    )
    lay_pers_bf16 = _CarryLayout(
        tokens=tokens,
        hidden=hidden,
        has_mhc4=False,
        has_deferred5=False,
        qkv_dense_layout=None,
        device=dev,
        has_persistent_norm=True,
    )
    lay_pers_mxfp8 = _CarryLayout(
        tokens=tokens,
        hidden=hidden,
        has_mhc4=False,
        has_deferred5=False,
        qkv_dense_layout=qkv_shapes,
        device=dev,
        has_persistent_norm=True,
    )

    # Both deferred5 and persistent_mxfp8 have 6 tensors, so schema_key MUST distinguish them!
    assert lay_deferred5.tensor_count == 6
    assert lay_pers_mxfp8.tensor_count == 6
    assert lay_deferred5.schema_key != lay_pers_mxfp8.schema_key
    assert lay_pers_bf16.tensor_count == 3

    # Allocate & verify non-128-multiple mma scale padding is zero-initialized.
    bundle_mxfp8 = lay_pers_mxfp8.allocate(dev)
    assert len(bundle_mxfp8) == len(lay_pers_mxfp8.specs()) == 6
    assert torch.equal(bundle_mxfp8[-1], torch.zeros_like(bundle_mxfp8[-1]))

    # Round-trip store + unpack for persistent_bf16.
    bundle_bf16 = lay_pers_bf16.allocate(dev)
    res_in = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16)
    ynorm_in = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    mix_in = torch.randn((tokens, 4), dtype=torch.float32)
    _store_outgoing_to_carry((res_in, ynorm_in), mix_in, bundle_bf16, lay_pers_bf16, "persistent_bf16")
    unpacked_in, unpacked_mix = _unpack_incoming_from_carry(bundle_bf16, lay_pers_bf16, "persistent_bf16")
    assert len(unpacked_in) == 2
    assert torch.equal(unpacked_in[0], res_in)
    assert torch.equal(unpacked_in[1], ynorm_in)
    assert torch.equal(unpacked_mix, mix_in)

    # Round-trip store + unpack for persistent_mxfp8.
    vals_s, rows_s, mma_s = qkv_shapes
    yfp8_in = torch.zeros(vals_s, dtype=torch.float8_e4m3fn)
    ysrows_in = torch.randint(0, 255, rows_s, dtype=torch.uint8)
    ysmma_in = torch.randint(0, 255, mma_s, dtype=torch.uint8)
    _store_outgoing_to_carry(
        (res_in, ynorm_in, yfp8_in, ysrows_in, ysmma_in),
        mix_in,
        bundle_mxfp8,
        lay_pers_mxfp8,
        "persistent_mxfp8",
    )
    up5, up5_mix = _unpack_incoming_from_carry(bundle_mxfp8, lay_pers_mxfp8, "persistent_mxfp8")
    assert len(up5) == 5
    assert torch.equal(up5[0], res_in)
    assert torch.equal(up5[1], ynorm_in)
    assert torch.equal(up5[2].view(torch.uint8), yfp8_in.view(torch.uint8))
    assert torch.equal(up5[3], ysrows_in)
    assert torch.equal(up5[4], ysmma_in)
    assert torch.equal(up5_mix, mix_in)


def test_staged_stem_tail_and_boundary_keys_distinct_for_deferred5_vs_persistent_mxfp8():
    """Verify stem, tail, and boundary stage keys differ between 6-tensor deferred5 and persistent_mxfp8
    even when layer 0 has an identical structural signature and out_mode='single'."""
    dev = torch.device("cpu")
    tokens = 16
    batch_rows = 4
    hidden = 5120

    def _plain_single_layer(has_boundary: bool = False):
        return SimpleNamespace(
            tokens=tokens,
            persistent_decode=None,
            persistent_incoming=False,
            defer_mlp_reduce=False,
            ffn_fused_mhc=None,
            defer_ffn_sinkhorn=False,
            pipelined_ffn=False,
            has_image_mask=False,
            engram=None,
            engram_side=None,
            engram_side_stage1=None,
            engram_side_stage2=None,
            boundary=object() if has_boundary else None,
            attention=SimpleNamespace(
                mode="decode",
                ratio=0,
                window_page_size=128,
                global_kv=None,
                selectors=(),
                external_tail=False,
                output_projection=None,
            ),
            attention_hc=None,
            ffn_hc=None,
            experts=None,
            shared=None,
            post=object(),
        )

    def _deferred5_layer():
        lay = _plain_single_layer()
        lay.defer_mlp_reduce = True
        lay.ffn_fused_mhc = object()
        lay.defer_ffn_sinkhorn = False
        lay.post = None
        return lay

    def _persistent_mxfp8_layer(handle: int, epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN, emit_fp8: bool = True):
        lay = _stub_persistent_decode(
            handle=handle,
            epilogue_mode=epilogue_mode,
            emit_next_mxfp8=emit_fp8,
            persistent_incoming=True,
        )
        lay.has_image_mask = False
        lay.pipelined_ffn = False
        lay.engram = None
        lay.engram_side = None
        lay.engram_side_stage1 = None
        lay.engram_side_stage2 = None
        lay.boundary = None
        lay.attention.ratio = 0
        return lay

    def _make_metadata(tok: int, rows: int):
        return SimpleNamespace(
            token_ids=torch.zeros((tok,), dtype=torch.int64, device=dev),
            positions=torch.zeros((tok,), dtype=torch.int64, device=dev),
            starts=torch.zeros((rows,), dtype=torch.int64, device=dev),
            counts=torch.ones((rows,), dtype=torch.int32, device=dev),
            lengths=torch.ones((rows,), dtype=torch.int32, device=dev),
            states=torch.zeros((rows,), dtype=torch.int64, device=dev),
            page_table=torch.zeros((rows, 2), dtype=torch.int32, device=dev),
            live_counts=torch.ones((1,), dtype=torch.int32, device=dev),
            sample_indices=torch.arange(rows, dtype=torch.int64, device=dev),
            requests=torch.zeros((tok,), dtype=torch.int64, device=dev),
            token_page_table=torch.zeros((tok, 2), dtype=torch.int32, device=dev),
            steering_scale=None,
            rotary_positions=None,
            max_query_tokens=tok // rows,
            requests_obj=None,
        )

    def _make_gen(layers, *, packed: bool):
        md = _make_metadata(tokens, batch_rows)
        win_meta = SimpleNamespace(
            mode="decode",
            tokens=tokens,
            window_page_size=128,
            width=128,
            ratio_ids=(),
            angles={},
            has_rotary=False,
        )
        packing = None
        suf_win = None
        if packed:
            packing = SimpleNamespace(
                window=tokens,
                suffix_tokens=tokens,
                suffix_rows=batch_rows,
                suffix_samples=batch_rows,
                max_query_tokens=tokens // batch_rows,
                pages_width=2,
            )
            suf_win = SimpleNamespace(
                mode="decode",
                tokens=tokens,
                window_page_size=128,
                width=128,
                ratio_ids=(),
                angles={},
                has_rotary=False,
            )
        decoder = SimpleNamespace(
            mode="decode",
            layers=tuple(layers),
            weights=SimpleNamespace(
                config=SimpleNamespace(
                    decoder_start=2,
                    text={"hidden_size": hidden, "rms_norm_eps": 1e-20},
                ),
                norm=torch.ones((hidden,), dtype=torch.bfloat16, device=dev),
            ),
            window_metadata=win_meta,
            suffix_window_metadata=suf_win,
            packing=packing,
            table_requests=SimpleNamespace(layer_ids=(), operations=(), lookahead_inputs=None),
            aux_layers=(),
            engram_overlaps={},
            engram_projects={},
            ffn_engram_overlaps={},
            mma_pad_layouts=(),
            _mma_pads=(),
            staging_shape=None,
            encoder_only=False,
            scoring=None,
            window_commit=None,
            _offload_runtime=None,
            dfly2_indices=False,
            row_shard_roce=False,
            vision=None,
            concatenated_feedback=False,
            fused_feedback=False,
            compact_head=False,
            compact_logits=False,
            pool=SimpleNamespace(last_hidden=None),
            head=lambda h, **kw: h,
        )
        batch = SimpleNamespace(metadata=md, requests=SimpleNamespace(grammar_delivery=None))
        return SimpleNamespace(
            decoder=decoder,
            batch=batch,
            sample=False,
            completion=None,
            context=None,
            compilation_variant="shared",
            compilation_namespace_exclude=(),
        )

    # 1. Unpacked generation (decode): L0 is identical single-mode layer, L1 is deferred5 vs persistent_mxfp8, L2 is single tail.
    gen_def = _make_gen([_plain_single_layer(), _deferred5_layer(), _plain_single_layer()], packed=False)
    gen_pd = _make_gen(
        [_plain_single_layer(), _persistent_mxfp8_layer(handle=10), _plain_single_layer()],
        packed=False,
    )
    assert _layer_structural_signature(gen_def.decoder.layers[0], in_mode="single", out_mode="single") == (
        _layer_structural_signature(gen_pd.decoder.layers[0], in_mode="single", out_mode="single")
    )
    stages_def = StagedNonDmaGenerationForward(gen_def, name="dec_def")._build_stages()
    stages_pd = StagedNonDmaGenerationForward(gen_pd, name="dec_pd")._build_stages()
    assert stages_def is not None and stages_pd is not None
    # Both have 6-tensor carry layouts, yet stem and tail stage keys MUST NOT collide!
    assert stages_def[0].key != stages_pd[0].key
    assert stages_def[-1].key != stages_pd[-1].key

    # 2. Packed encoder + boundary + suffix: L0 identical single, L1 deferred5 vs persistent_mxfp8,
    #    boundary at L2, suffix interior L3 deferred5 vs persistent_mxfp8, L4 tail.
    gen_p_def = _make_gen(
        [
            _plain_single_layer(),
            _deferred5_layer(),
            _plain_single_layer(has_boundary=True),
            _deferred5_layer(),
            _plain_single_layer(),
        ],
        packed=True,
    )
    gen_p_pd = _make_gen(
        [
            _plain_single_layer(),
            _persistent_mxfp8_layer(handle=20),
            _plain_single_layer(has_boundary=True),
            _persistent_mxfp8_layer(handle=21),
            _plain_single_layer(),
        ],
        packed=True,
    )
    p_stages_def = StagedNonDmaGenerationForward(gen_p_def, name="p_def")._build_stages()
    p_stages_pd = StagedNonDmaGenerationForward(gen_p_pd, name="p_pd")._build_stages()
    assert p_stages_def is not None and p_stages_pd is not None
    # Encoder stem, boundary stage, and suffix tail keys MUST all be distinct!
    assert p_stages_def[0].key != p_stages_pd[0].key
    bndry_def = [s for s in p_stages_def if "nondma_boundary" in s.key]
    bndry_pd = [s for s in p_stages_pd if "nondma_boundary" in s.key]
    assert len(bndry_def) == 1 and len(bndry_pd) == 1
    assert bndry_def[0].key != bndry_pd[0].key
    assert p_stages_def[-1].key != p_stages_pd[-1].key

    # 3. Speculative & packed-speculative target forwards (spec_stem/tail and packed_stem/tail):
    #    matching L0, deferred5 vs persistent_mxfp8 body.
    def _make_target(layers):
        gen = _make_gen(layers, packed=False)
        return SimpleNamespace(
            batch=batch_rows,
            width=4,
            decoder=gen.decoder,
            target_metadata=gen.batch.metadata,
            vocabulary_parallel=False,
            use_compact_target_logits=False,
            deferred_vocab_norm=False,
            context=None,
            overlap_context=False,
            overlap_context_main=False,
            compilation_variant="shared",
            compilation_namespace_exclude=(),
        )

    prop_layout = _ProposalCarryLayout(
        batch=batch_rows,
        drafts=3,
        width=4,
        prob_shape=(batch_rows, 3, 16),
        has_rotary_offsets=False,
        has_tile_masses=False,
        tile_masses_shape=(),
        has_norm_stats=False,
        norm_stats_shape=(),
        device=dev,
    )
    meta_layout = _MetadataLayout.from_metadata(_make_metadata(tokens, batch_rows))
    geom_layout = _GeometryLayout(
        tokens=tokens,
        width=128,
        window_page_size=128,
        ratio_ids=(),
        packed_angle_keys=(),
        alias_r1_to_r0=False,
        angles_realized=False,
        has_image_mask=False,
        device=dev,
    )
    tgt_def = _make_target([_plain_single_layer(), _deferred5_layer(), _plain_single_layer()])
    tgt_pd = _make_target([_plain_single_layer(), _persistent_mxfp8_layer(handle=30), _plain_single_layer()])

    spec_def = _build_verify_or_packed_stages(
        packed=None,
        target=tgt_def,
        prop_layout=prop_layout,
        meta_layout=meta_layout,
        geom_layout=geom_layout,
        base_exclude=(),
        variant="shared",
    )
    spec_pd = _build_verify_or_packed_stages(
        packed=None,
        target=tgt_pd,
        prop_layout=prop_layout,
        meta_layout=meta_layout,
        geom_layout=geom_layout,
        base_exclude=(),
        variant="shared",
    )
    assert spec_def is not None and spec_pd is not None
    assert spec_def[0].key != spec_pd[0].key
    assert spec_def[-1].key != spec_pd[-1].key

    fake_packed = SimpleNamespace(
        source=SimpleNamespace(width=2),
        prefix_limits=None,
        confidence_output=None,
        confidence_head=None,
        world=1,
        on_tokens_ready=None,
        fused_gather=False,
        gather=None,
        validation=None,
        early_engram_publish=False,
        broadcast=None,
        fuse_decode_prologue=False,
        _can_defer_early_prefetch=False,
    )
    pk_def = _build_verify_or_packed_stages(
        packed=fake_packed,
        target=tgt_def,
        prop_layout=prop_layout,
        meta_layout=meta_layout,
        geom_layout=geom_layout,
        base_exclude=(),
        variant="shared",
    )
    pk_pd = _build_verify_or_packed_stages(
        packed=fake_packed,
        target=tgt_pd,
        prop_layout=prop_layout,
        meta_layout=meta_layout,
        geom_layout=geom_layout,
        base_exclude=(),
        variant="shared",
    )
    assert pk_def is not None and pk_pd is not None
    assert pk_def[1].key != pk_pd[1].key  # packed_stem
    assert pk_def[-1].key != pk_pd[-1].key  # packed_tail


def test_staged_layer_out_mode_inference_signature_collapse_aux_and_fail_closed_epilogues():
    l_post = _stub_persistent_decode(handle=1, epilogue_mode=EPILOGUE_POST_ONLY, emit_next_mxfp8=False)
    l_bf16 = _stub_persistent_decode(handle=2, epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN, emit_next_mxfp8=False)
    l_fp8_a = _stub_persistent_decode(handle=3, epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN, emit_next_mxfp8=True)
    l_fp8_b = _stub_persistent_decode(handle=4, epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN, emit_next_mxfp8=True)
    l_fp8_aux = _stub_persistent_decode(
        handle=5,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        emit_next_mxfp8=True,
        write_stream_mean=True,
    )
    l_bad_final = _stub_persistent_decode(handle=6, epilogue_mode=EPILOGUE_COLLAPSE_FINAL_NORM, emit_next_mxfp8=False)
    l_bad_draft = _stub_persistent_decode(
        handle=7, epilogue_mode=EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED, emit_next_mxfp8=False
    )

    assert _layer_out_mode(l_post) == "single"
    assert _layer_out_mode(l_bf16) == "persistent_bf16"
    assert _layer_out_mode(l_fp8_a) == "persistent_mxfp8"

    # Unsupported epilogue modes MUST fail closed rather than emitting unhandled carry mode names.
    with pytest.raises(ValueError, match="unsupported persistent decode epilogue_mode"):
        _layer_out_mode(l_bad_final)
    with pytest.raises(ValueError, match="unsupported persistent decode epilogue_mode"):
        _layer_out_mode(l_bad_draft)
    with pytest.raises(ValueError, match="final_epilogue_mode"):
        link_persistent_decode_layers(
            [l_fp8_a],
            [SimpleNamespace(residual={})],
            session=None,
            workspace=None,
            name="bad_link",
            final_epilogue_mode=EPILOGUE_COLLAPSE_FINAL_NORM,
        )
    with pytest.raises(ValueError, match="final_epilogue_mode"):
        link_persistent_decode_layers(
            [l_fp8_a],
            [SimpleNamespace(residual={})],
            session=None,
            workspace=None,
            name="bad_link_draft",
            final_epilogue_mode=EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
        )

    inferred = _infer_standard_carry_layout([l_post, l_fp8_a, l_bf16], tokens=16, device=torch.device("cpu"))
    assert inferred.has_persistent_norm is True
    assert inferred.qkv_dense_layout == mxfp8.dense_rows_storage_shapes(16, 5120)

    # Homogeneous persistent layers with different handles MUST produce IDENTICAL signatures.
    sig_a = _layer_structural_signature(l_fp8_a, in_mode="persistent_mxfp8", out_mode="persistent_mxfp8")
    sig_b = _layer_structural_signature(l_fp8_b, in_mode="persistent_mxfp8", out_mode="persistent_mxfp8")
    assert sig_a == sig_b

    # Distinguishing attributes MUST change the signature.
    sig_aux = _layer_structural_signature(
        l_fp8_aux,
        in_mode="persistent_mxfp8",
        out_mode="persistent_mxfp8",
        is_stream_mean_aux_out=True,
    )
    assert sig_aux != sig_a
    l_tmx = _stub_persistent_decode(handle=8, backend="trellismx_p8")
    assert _layer_structural_signature(l_tmx, in_mode="persistent_mxfp8", out_mode="persistent_mxfp8") != sig_a
    l_csf = _stub_persistent_decode(handle=9, csf_inline=True)
    assert _layer_structural_signature(l_csf, in_mode="persistent_mxfp8", out_mode="persistent_mxfp8") != sig_a

    # Aux ownership: layer 1 produces stream_mean for layer 2 -> layer 2 skips duplicate aux capture.
    fake_decoder = SimpleNamespace(layers=[l_post, l_fp8_aux, l_fp8_a, l_bf16], aux_layers=(2,))
    assert _layer_produces_stream_mean_aux(fake_decoder, 1) is True
    assert _layer_produces_stream_mean_aux(fake_decoder, 0) is False
    assert _prev_layer_captures_aux(fake_decoder, 2) is True
    assert _prev_layer_captures_aux(fake_decoder, 1) is False


def test_assemble_decoder_tail_outputs_uses_precomputed_final_norm_hidden(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import staged as staged_mod

    def _forbid_collapse(*args, **kwargs):
        raise AssertionError("_collapse_and_normalize must be skipped when EPILOGUE_FUSED_NEXT_PRE_ATTN is active")

    monkeypatch.setattr(staged_mod, "_collapse_and_normalize", _forbid_collapse)

    tokens, hidden = 4, 32
    residual = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    precomputed = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    pre_mix = torch.full((tokens, 4), 0.25, dtype=torch.float32)
    samples = torch.tensor([1, 3], dtype=torch.int64)
    metadata = SimpleNamespace(sample_indices=samples, lengths=torch.tensor([1, 1], dtype=torch.int32))
    indices = SimpleNamespace(angles={})
    last_layer = _stub_persistent_decode(handle=99, epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN, emit_next_mxfp8=False)

    head_called_with = []

    def _head(h, row_indices=None):
        head_called_with.append((h.clone(), row_indices))
        return h * 2.0

    decoder = SimpleNamespace(
        layers=[last_layer],
        aux_layers=(),
        concatenated_feedback=False,
        fused_feedback=False,
        compact_head=False,
        compact_logits=False,
        mode="decode",
        packing=None,
        weights=SimpleNamespace(
            norm=torch.ones(hidden, dtype=torch.bfloat16),
            config=SimpleNamespace(text={"rms_norm_eps": 1e-20}),
        ),
        head=_head,
        table_requests=None,
    )

    out_hidden, out_logits, out_aux, _ = _assemble_decoder_tail_outputs(
        decoder,
        metadata,
        metadata,
        indices,
        (residual, precomputed),
        pre_mix,
        None,
        None,
        None,
        (),
        None,
        commit_table_requests=False,
    )
    assert out_aux is None
    assert torch.equal(out_hidden, precomputed[samples])
    assert torch.equal(out_logits, precomputed[samples] * 2.0)
    assert len(head_called_with) == 1


# ---------------------------------------------------------------------------
# 6. TP=4 TrellisMX inter_local=576 options gating (trellismx.py & packer.py)
# ---------------------------------------------------------------------------


def test_trellismx_inter576_disables_inline_csf_and_small_m_scheduler_in_loader_and_packer(tmp_path, monkeypatch):
    from hyperflare_recipes.components.tiered_moe import packer as packer_mod
    from hyperflare_recipes.components.tiered_moe.packer import (
        OffloadedTrellisLayer,
        TieredExpertExtentPacker,
        TieredMoeConfig,
        persist_p8_runtime_fields,
    )

    # 1. ds41_inline_csf_options gating.
    opts_576 = ds41_inline_csf_options(local_intermediate=576)
    assert opts_576.csf_inline_scales is False
    assert opts_576.small_m_scheduler is False

    opts_768 = ds41_inline_csf_options(local_intermediate=768)
    assert opts_768.csf_inline_scales is True
    assert opts_768.small_m_scheduler is True

    opts_default = ds41_inline_csf_options()
    assert opts_default.csf_inline_scales is True
    assert opts_default.small_m_scheduler is True

    # 2. persist_p8_runtime_fields handles None w13_sfb / w2_sfb cleanly (packer.py:1307).
    recorded = []
    monkeypatch.setattr(packer_mod, "record_numeric_tensor", lambda t: recorded.append(t))
    monkeypatch.setattr(packer_mod, "persistent_copy", lambda t: t)
    rt_none = SimpleNamespace(
        w13_csf_payload=None,
        w2_csf_payload=None,
        w13_sfb=None,
        w2_sfb=None,
        w13_scale_mx=None,
        w2_scale_mx=None,
        scale_component_packed=None,
        ones=torch.ones((4,), dtype=torch.float32),
        expert_rate=None,
        w13_expert_base=None,
        w2_expert_base=None,
        w13_expert_base_upload=None,
        sentinel=None,
        zero_lut=None,
        zero_rotation=None,
    )
    persist_p8_runtime_fields(rt_none, include_streams=False)
    assert len(recorded) == 1 and recorded[0] is rt_none.ones

    # 3. TieredExpertExtentPacker.ingest_trellismx_layer disables csf_inline_scales & small_m_scheduler
    #    for non-128-aligned local intermediate (576 = 2304 / 4), while preserving them for 768 (= 2304 / 3).
    seen_p8_options: list[tuple[int, bool, bool]] = []

    @_dataclass(frozen=True)
    class _StubCsfPayload:
        storage: torch.Tensor

    class _StubP8NativeTPMoE:
        def __init__(self, source, *, layer, tp_rank, world_size, device, topk, hidden, intermediate, swiglu_limit, options, external_stream_pool=None):
            seen_p8_options.append(
                (int(intermediate), bool(options.csf_inline_scales), bool(options.small_m_scheduler))
            )
            e = int(source.metadata["num_experts"])
            self.experts = e
            self.hidden = hidden
            self.intermediate = intermediate
            self.w13_csf_payload = _StubCsfPayload(storage=torch.zeros((e * 16,), dtype=torch.uint8)) if options.csf_inline_scales else None
            self.w2_csf_payload = _StubCsfPayload(storage=torch.zeros((e * 16,), dtype=torch.uint8)) if options.csf_inline_scales else None
            self.w13_sfb = None if self.w13_csf_payload is None else self.w13_csf_payload.storage.view(torch.int32)
            self.w2_sfb = None if self.w2_csf_payload is None else self.w2_csf_payload.storage.view(torch.int32)
            self.w13_scale_mx = self.w13_sfb
            self.w2_scale_mx = self.w2_sfb
            self.scale_component_packed = torch.zeros((e * 16,), dtype=torch.uint8)
            self.ones = torch.ones((8,), dtype=torch.float32)
            self.expert_rate = source.tensors["expert_rate_u8"].to(torch.int32).contiguous()
            self.w13_expert_base = torch.zeros((e,), dtype=torch.int64)
            self.w2_expert_base = torch.zeros((e,), dtype=torch.int64)
            self.w13_expert_base_upload = torch.zeros((e,), dtype=torch.int64)
            self.sentinel = torch.zeros((4,), dtype=torch.int32)
            self.zero_lut = torch.zeros((4,), dtype=torch.int32)
            self.zero_rotation = torch.zeros((4,), dtype=torch.float16)

    class _StubP8TensorSource:
        def __init__(self, tensors, metadata):
            self.tensors = tensors
            self.metadata = metadata

    monkeypatch.setitem(
        sys.modules,
        "b12x.moe.fused_moe.trellismx_p8_runtime",
        SimpleNamespace(P8NativeTPMoE=_StubP8NativeTPMoE, P8TensorSource=_StubP8TensorSource),
    )

    hidden, experts = 512, 4
    for world_size, local_inter in ((4, 576), (3, 768)):
        h_tiles, i_tiles = hidden // 16, local_inter // 16
        cfg = TieredMoeConfig(
            num_layers=1,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=local_inter,
            top_k=2,
            extents_dir=tmp_path / f"ext_tp{world_size}",
            predictor_mode="none",
            rank=0,
            world_size=world_size,
        )
        packer = TieredExpertExtentPacker(cfg)

        def _loader(_layer_idx: int, load_streams: bool = True, _i_tiles=i_tiles, _li=local_inter):
            tensors = {
                "expert_rate_u8": torch.zeros((experts,), dtype=torch.uint8),
                "expert_slot_u16": torch.arange(experts, dtype=torch.int64).to(torch.uint16),
                "gate_up_suh_fp16": torch.ones((hidden,), dtype=torch.float16),
                "down_svh_fp16": torch.ones((hidden,), dtype=torch.float16),
                "intermediate_scales_fp16": torch.ones((experts, 3 * _li), dtype=torch.float16),
            }
            if load_streams:
                tensors["w13_trellis_k2"] = torch.zeros((2, experts, h_tiles, _i_tiles, 32), dtype=torch.int16)
                tensors["w2_trellis_k2"] = torch.zeros((experts, _i_tiles, h_tiles, 32), dtype=torch.int16)
            meta = {
                "num_experts": str(experts),
                "rate_set": "k2",
                "experts_k2": str(experts),
            }
            return tensors, meta

        lay = packer.ingest_trellismx_layer(
            0,
            _loader,
            global_intermediate_size=2304,
            swiglu_limit=10.0,
            device=torch.device("cpu"),
            manifest_sha256="a" * 64,
            options=opts_768,
        )
        assert isinstance(lay, OffloadedTrellisLayer)

    assert seen_p8_options == [(576, False, False), (768, True, True)]


# ---------------------------------------------------------------------------
# 7. Ignition AOT FakeTensor tracing, pickling, active-SM floor & L2 guard
# ---------------------------------------------------------------------------


class _DummyPersistentOwner:
    def __init__(self, handle: int, delta: float):
        self.handle = handle
        self.delta = delta
        self.calls: list[torch.Size] = []

    def run_eager(self, **kwargs):
        self.calls.append(kwargs["resid_in"].shape)
        kwargs["resid_out"].copy_(kwargs["resid_in"] + self.delta)
        kwargs["next_pre_mix"].fill_(0.25)
        kwargs["next_y_norm"].fill_(self.delta * 2.0)


class _AotW4A8OpWrapper:
    def __init__(self, handle: int, scratch: torch.Tensor):
        self.handle = handle
        self.scratch = scratch

    def __call__(self, attn_t: torch.Tensor, res_t: torch.Tensor):
        r_out = torch.empty_like(res_t)
        mix_out = torch.empty((res_t.shape[0], 4), dtype=torch.float32)
        y_out = torch.empty((res_t.shape[0], res_t.shape[2]), dtype=torch.bfloat16)
        work_scratch = torch.empty((1024,), dtype=torch.uint8, device=self.scratch.device)
        torch.ops.flare.persistent_w4a8_decode_layer(
            attn_t,
            res_t,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            self.scratch,
            work_scratch,
            r_out,
            mix_out,
            y_out,
            None,
            None,
            None,
            None,
            None,
            [],
            self.handle,
        )
        return r_out, mix_out, y_out


class _AotTrellisOpWrapper:
    def __init__(self, handle: int, scratch: torch.Tensor, p8_scratch: torch.Tensor):
        self.handle = handle
        self.scratch = scratch
        self.p8_scratch = p8_scratch

    def __call__(self, attn_t: torch.Tensor, res_t: torch.Tensor):
        r_out = torch.empty_like(res_t)
        mix_out = torch.empty((res_t.shape[0], 4), dtype=torch.float32)
        y_out = torch.empty((res_t.shape[0], res_t.shape[2]), dtype=torch.bfloat16)
        torch.ops.flare.persistent_trellismx_decode_layer(
            attn_t,
            res_t,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            self.scratch,
            self.p8_scratch,
            r_out,
            mix_out,
            y_out,
            None,
            None,
            None,
            None,
            None,
            [],
            self.handle,
        )
        return r_out, mix_out, y_out


def test_persistent_decode_custom_ops_trace_under_fake_tensor_and_aot_forward():
    from ignition.preparation.aot import BoundForward

    m, h = 4, 128
    vals_s, rows_s, mma_s = mxfp8.dense_rows_storage_shapes(m, h)

    # Trace both custom ops under FakeTensorMode (validating register_fake + mutating schemas).
    with FakeTensorMode():
        attn_out = torch.empty((m, 2, 512), dtype=torch.bfloat16)
        resid_in = torch.empty((m, 4, h), dtype=torch.bfloat16)
        positions = torch.empty((m,), dtype=torch.int64)
        cos_sin = torch.empty((m, 64), dtype=torch.float32)
        scratch = torch.empty((4096,), dtype=torch.uint8)
        work_scratch = torch.empty((4096,), dtype=torch.uint8)
        p8_scratch = torch.empty((2048,), dtype=torch.uint8)
        resid_out = torch.empty((m, 4, h), dtype=torch.bfloat16)
        next_pre_mix = torch.empty((m, 4), dtype=torch.float32)
        next_y_norm = torch.empty((m, h), dtype=torch.bfloat16)
        next_y_fp8 = torch.empty(vals_s, dtype=torch.float8_e4m3fn)
        next_y_sf_rows = torch.empty(rows_s, dtype=torch.uint8)
        next_y_sf_mma = torch.empty(mma_s, dtype=torch.uint8)
        stream_mean = torch.empty((m, h), dtype=torch.bfloat16)
        head_hidden = torch.empty((m, h), dtype=torch.bfloat16)
        dep = torch.empty((1,), dtype=torch.int32)

        ret_w4 = torch.ops.flare.persistent_w4a8_decode_layer(
            attn_out,
            resid_in,
            positions,
            cos_sin,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            scratch,
            work_scratch,
            resid_out,
            next_pre_mix,
            next_y_norm,
            next_y_fp8,
            next_y_sf_rows,
            next_y_sf_mma,
            stream_mean,
            head_hidden,
            [dep],
            12345,
        )
        assert ret_w4 is None

        ret_tmx = torch.ops.flare.persistent_trellismx_decode_layer(
            attn_out,
            resid_in,
            positions,
            cos_sin,
            None,
            None,
            None,
            None,
            None,
            scratch,
            p8_scratch,
            resid_out,
            next_pre_mix,
            next_y_norm,
            next_y_fp8,
            next_y_sf_rows,
            next_y_sf_mma,
            stream_mean,
            head_hidden,
            [dep],
            12346,
        )
        assert ret_tmx is None

    # Verify real Ignition aot_forward + BoundForward template reuse across DIFFERENT handles!
    owner_a = _DummyPersistentOwner(987654, delta=1.0)
    owner_b = _DummyPersistentOwner(987655, delta=3.0)
    owner_tmx = _DummyPersistentOwner(987656, delta=5.0)
    pd_mod._PERSISTENT_DECODE_OWNERS[owner_a.handle] = owner_a
    pd_mod._PERSISTENT_DECODE_OWNERS[owner_b.handle] = owner_b
    pd_mod._PERSISTENT_DECODE_OWNERS[owner_tmx.handle] = owner_tmx
    try:
        scratch_real = torch.zeros((1024,), dtype=torch.uint8)
        p8_scratch_real = torch.zeros((512,), dtype=torch.uint8)
        wrap_a = _AotW4A8OpWrapper(owner_a.handle, scratch_real)
        wrap_b = _AotW4A8OpWrapper(owner_b.handle, scratch_real)
        wrap_tmx = _AotTrellisOpWrapper(owner_tmx.handle, scratch_real, p8_scratch_real)

        ex_attn = torch.zeros((m, 2, 512), dtype=torch.bfloat16)
        ex_res = torch.ones((m, 4, h), dtype=torch.bfloat16)

        art_w4 = aot_forward(wrap_a, example_args=(ex_attn, ex_res))
        bound_w4 = BoundForward(art_w4, wrap_a, cache_hit=False, takes_args=True)
        bound_w4.prepare_capture()

        out_ra, out_ma, out_ya = bound_w4.run_for(wrap_a, (ex_attn, ex_res))
        out_rb, out_mb, out_yb = bound_w4.run_for(wrap_b, (ex_attn, ex_res))
        assert owner_a.calls == [torch.Size([m, 4, h])]
        assert owner_b.calls == [torch.Size([m, 4, h])]
        assert torch.equal(out_ra, torch.full_like(ex_res, 2.0))
        assert torch.equal(out_ma, torch.full((m, 4), 0.25, dtype=torch.float32))
        assert torch.equal(out_ya, torch.full((m, h), 2.0, dtype=torch.bfloat16))
        assert torch.equal(out_rb, torch.full_like(ex_res, 4.0))
        assert torch.equal(out_mb, torch.full((m, 4), 0.25, dtype=torch.float32))
        assert torch.equal(out_yb, torch.full((m, h), 6.0, dtype=torch.bfloat16))

        art_tmx = aot_forward(wrap_tmx, example_args=(ex_attn, ex_res))
        bound_tmx = BoundForward(art_tmx, wrap_tmx, cache_hit=False, takes_args=True)
        bound_tmx.prepare_capture()
        out_rt, _, out_yt = bound_tmx.run_for(wrap_tmx, (ex_attn, ex_res))
        assert owner_tmx.calls == [torch.Size([m, 4, h])]
        assert torch.equal(out_rt, torch.full_like(ex_res, 6.0))
        assert torch.equal(out_yt, torch.full((m, h), 10.0, dtype=torch.bfloat16))
    finally:
        pd_mod._PERSISTENT_DECODE_OWNERS.pop(owner_a.handle, None)
        pd_mod._PERSISTENT_DECODE_OWNERS.pop(owner_b.handle, None)
        pd_mod._PERSISTENT_DECODE_OWNERS.pop(owner_tmx.handle, None)


def test_prepared_persistent_decode_layer_pickle_and_forward_metadata_roundtrip():
    obj = PreparedPersistentDecodeLayer.__new__(PreparedPersistentDecodeLayer)
    obj.handle = next(pd_mod._PERSISTENT_DECODE_HANDLES)
    obj.backend = "w4a8"
    obj.device = torch.device("cpu")
    obj.hidden_size = 5120
    obj.epilogue_mode = EPILOGUE_FUSED_NEXT_PRE_ATTN
    obj.emit_next_mxfp8 = True
    obj.write_stream_mean = False
    obj.runtime = object()  # non-picklable live runtime handle
    obj._runners = {(False, 0): lambda *a, **kw: None}
    obj._p8_attachment = object()
    obj._l2_configured_key = (123, 456, 789)
    obj.scratch = torch.zeros((64,), dtype=torch.uint8)
    pd_mod._PERSISTENT_DECODE_OWNERS[obj.handle] = obj

    # Standard pickle round-trip strips live process-local state, preserves handle/metadata,
    # and MUST NOT clobber the live owner registered in _PERSISTENT_DECODE_OWNERS!
    restored = pickle.loads(pickle.dumps(obj))
    assert restored.handle == obj.handle
    assert restored.backend == "w4a8"
    assert restored.runtime is None
    assert restored._runners == {}
    assert restored._p8_attachment is None
    assert restored._l2_configured_key is None
    assert pd_mod._PERSISTENT_DECODE_OWNERS.get(obj.handle) is obj

    # Ignition forward_metadata round-trip (used by staged_compile workers).
    raw = fm_dumps(obj)
    with bind_device(torch.device("cpu")):
        fm_restored = fm_loads(raw)
    assert isinstance(fm_restored, PreparedPersistentDecodeLayer)
    assert fm_restored.handle == obj.handle
    assert fm_restored.emit_next_mxfp8 is True
    assert fm_restored.runtime is None
    assert fm_restored._runners == {}
    assert fm_restored._l2_configured_key is None


def test_record_active_sm_requirement_and_l2_persistence_guards(monkeypatch):
    from b12x._lib.utils import device as dev_mod

    obj = PreparedPersistentDecodeLayer.__new__(PreparedPersistentDecodeLayer)
    obj.backend = "w4a8"
    obj.device = torch.device("cuda", 0)
    obj._l2_configured_key = None

    fake_stream = SimpleNamespace(cuda_stream=0x1111)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: fake_stream)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev, stream=None: 40)
    monkeypatch.setattr(dev_mod, "get_active_sm_count", lambda _dev=None, stream=None, available_sms=None: 40)

    # Captures active partition SM count (40), NOT physical GPU SM count.
    with track_capture_min_compute_sms() as sm_tr:
        obj._record_active_sm_requirement()
    assert sm_tr["min_compute_sms"] == 40

    # Concurrent multi-channel scaling exceeding active SMs fails closed.
    with pytest.raises(ValueError, match="co-resident SMs"):
        with scale_min_compute_sms(2):
            obj._record_active_sm_requirement()

    # _ensure_l2_persistence skips during CUDA graph capture and re-configures when (stream, ptr, size) changes.
    l2_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(
        pd_mod,
        "configure_l2_persistence",
        lambda buf, stream=None: (l2_calls.append((int(stream.cuda_stream), int(buf.data_ptr()))), True)[1],
    )
    buf_a = _fake_cuda((1024,), torch.uint8)
    buf_b = _fake_cuda((1024,), torch.uint8)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    obj._ensure_l2_persistence(buf_a)
    assert l2_calls == []

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    obj._ensure_l2_persistence(buf_a)
    obj._ensure_l2_persistence(buf_a)  # same (stream, ptr, nbytes) -> deduplicated
    obj._ensure_l2_persistence(buf_b)  # new buffer ptr -> reconfigured
    fake_stream.cuda_stream = 0x2222
    obj._ensure_l2_persistence(buf_b)  # new stream -> reconfigured
    assert l2_calls == [
        (0x1111, int(buf_a.data_ptr())),
        (0x1111, int(buf_b.data_ptr())),
        (0x2222, int(buf_b.data_ptr())),
    ]


# ---------------------------------------------------------------------------
# 8. BVT HYB-E4M3 single-launch megakernel routing (TP=2 I=1152 & TP=4 I=576)
#    + graceful automatic 3-stage trellismx_p8 (bvt32_h128 + v9_direct_fp16) fallback
# ---------------------------------------------------------------------------


def _make_fake_bvt_attachment(
    *,
    hidden: int = 5120,
    inter_local: int = 576,
    num_experts: int = 32,
    top_k: int = 6,
    cuda_index: int = 0,
    tile_layout: str = "hyb_n32k64",
    sign_xor_mode: str = "hash_msb_d2",
    w1_sign_xor_mode: str | None = None,
    w2_sign_xor_mode: str | None = None,
    alphabet: str = "e4m3",
    lut_entries: int = 4096,
    per_rate_lut: bool = False,
    apply_h128_in: bool = True,
    apply_h128_mid: bool = True,
    w2_output_h512_fused: bool = False,
    gated: bool = True,
    activation: str = "silu",
    rate_k_step: tuple[int, ...] = (3, 4, 5, 6, 7, 8),
    rate_s_bits: tuple[int, ...] = (11, 11, 11, 10, 9, 8),
    w1_rate_values: list[int] | None = None,
    w2_rate_values: list[int] | None = None,
    separate_w2_lut: bool = False,
):
    dev = torch.device("cuda", cuda_index)
    packed_sb = pd_mod._pack_bvt_rate_s_bits(rate_s_bits, rate_k_step)
    w1_rates_data = (
        torch.tensor(w1_rate_values, dtype=torch.uint8)
        if w1_rate_values is not None
        else torch.zeros((num_experts,), dtype=torch.uint8)
    )
    w2_rates_data = (
        torch.tensor(w2_rate_values, dtype=torch.uint8)
        if w2_rate_values is not None
        else torch.zeros((num_experts,), dtype=torch.uint8)
    )
    rt = SimpleNamespace(
        is_bvt_pair8k=True,
        is_bvt32=True,
        is_v9_e2m1=True,
        full_coupled=True,
        deterministic_output=True,
        tile_layout=tile_layout,
        sign_xor_mode=sign_xor_mode,
        w1_sign_xor_mode=(w1_sign_xor_mode or sign_xor_mode),
        w2_sign_xor_mode=(w2_sign_xor_mode or sign_xor_mode),
        alphabet=alphabet,
        lut_entries=lut_entries,
        per_rate_lut=per_rate_lut,
        apply_h128_in=apply_h128_in,
        apply_h128_mid=apply_h128_mid,
        w2_output_h512_fused=w2_output_h512_fused,
        gated=gated,
        activation=activation,
        rate_k_step=rate_k_step,
        rate_s_bits=rate_s_bits,
        rate_s_bits_packed=packed_sb,
        regime1_max_m=1024,
        w1_codes=_fake_cuda((1024,), torch.uint8, cuda_index=cuda_index),
        w1_expert_offsets=_fake_cuda((num_experts + 1,), torch.int64, cuda_index=cuda_index),
        w1_expert_rates=_FakeCudaTensor(w1_rates_data, cuda_index=cuda_index),
        w1_row_scales=_fake_cuda((num_experts, 2 * inter_local), torch.float16, cuda_index=cuda_index),
        w2_codes=_fake_cuda((1024,), torch.uint8, cuda_index=cuda_index),
        w2_expert_offsets=_fake_cuda((num_experts + 1,), torch.int64, cuda_index=cuda_index),
        w2_expert_rates=_FakeCudaTensor(w2_rates_data, cuda_index=cuda_index),
        w2_row_scales=_fake_cuda((num_experts, hidden), torch.float16, cuda_index=cuda_index),
        pair8k_lut_u8=_fake_cuda((lut_entries * 2,), torch.uint8, cuda_index=cuda_index),
        w2_lut_u16=(
            _fake_cuda((4096,), torch.uint16, cuda_index=cuda_index)
            if separate_w2_lut
            else None
        ),
    )
    prog_spec = SimpleNamespace(
        is_bvt_pair8k=True,
        is_bvt32=True,
        is_v9_e2m1=True,
        tile_layout=tile_layout,
        sign_xor_mode=sign_xor_mode,
        w1_sign_xor_mode=(w1_sign_xor_mode or sign_xor_mode),
        w2_sign_xor_mode=(w2_sign_xor_mode or sign_xor_mode),
        alphabet=alphabet,
        lut_entries=lut_entries,
        per_rate_lut=per_rate_lut,
        apply_h128_in=apply_h128_in,
        apply_h128_mid=apply_h128_mid,
        gated=gated,
        activation=activation,
        rate_s_bits_packed=packed_sb,
    )
    contract = SimpleNamespace(
        top_k=top_k,
        hidden_size=hidden,
        intermediate_size=inter_local,
        num_experts=num_experts,
        device=dev,
    )
    return SimpleNamespace(
        runtime=rt,
        contract=contract,
        backend=SimpleNamespace(identity="bvt_pair8k", package="b12x"),
        options=SimpleNamespace(identity="hyb_n32k64"),
        token="tok_bvt",
        resident_nbytes=4096,
        program_spec=lambda: prog_spec,
    )


def test_bvt_tp2_and_tp4_routing_megakernel_and_trellismx_p8_fallback(monkeypatch):
    from b12x.moe.fused_moe import trellismx_p8 as _tmx_p8_mod

    cfg = _sample_text_config()
    cuda0 = torch.device("cuda:0")
    shard1 = TensorParallelShard(0, 1)
    supported_backends: list[str] = []

    def _record_supported(_dev, **kw):
        supported_backends.append(str(kw["backend"]))
        return True

    monkeypatch.setattr(pd_mod, "_b12x_decode_is_supported", _record_supported)
    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev: 64)

    for inter_local, shared_inter in ((1152, 1152), (576, 576)):
        base_w = _make_passing_w4a8_weights(inter_local=inter_local, shared_inter=shared_inter)
        att = _make_fake_bvt_attachment(inter_local=inter_local)
        monkeypatch.setattr(
            _tmx_p8_mod, "trellismx_p8_attachment", lambda _e, _a=att: SimpleNamespace(require_live=lambda: _a)
        )

        # Case 1: compile_bvt_decode_layer NOT exported -> graceful automatic fallback to 3-stage
        # trellismx_p8 with p8_input_mode="bvt32_h128" + v9_direct_fp16=True (for BOTH I=1152 and I=576!).
        monkeypatch.setattr(pd_mod, "_b12x_bvt_decode_exports", lambda: None)
        res_fb = inspect_persistent_decode_layer(
            base_w, text_config=cfg, shard=shard1, tokens=8, mode="decode", runtime=None, device=cuda0
        )
        assert res_fb is not None, f"expected BVT 3-stage fallback to pass for I_local={inter_local}"
        spec_fb, _t_fb, att_fb = res_fb
        assert spec_fb.backend == "trellismx_p8"
        assert spec_fb.inter_local == inter_local
        assert spec_fb.p8_input_mode == "bvt32_h128"
        assert spec_fb.fp16_route_output is True
        assert att_fb is att
        assert supported_backends[-1] == "trellismx_p8"

        # Verify _trellismx_post_kwargs wires v9_direct_fp16=True for bvt32_h128.
        pd_fb = PreparedPersistentDecodeLayer.__new__(PreparedPersistentDecodeLayer)
        pd_fb.hidden_size = spec_fb.hidden_size
        pd_fb.experts = spec_fb.experts
        pd_fb.top_k = spec_fb.top_k
        pd_fb.local_groups = spec_fb.local_groups
        pd_fb.rank_dim = spec_fb.rank_dim
        pd_fb.shared_inter = spec_fb.shared_inter
        pd_fb.world_size = 1
        pd_fb.rank = 0
        pd_fb.compile_max_tokens = spec_fb.compile_max_tokens
        pd_fb.fp16_route_output = True
        pd_fb.p8_input_mode = "bvt32_h128"
        pd_fb.wire_mode = "bf16"
        pd_fb.epilogue_mode = EPILOGUE_POST_ONLY
        pd_fb.run_ffn_fn = True
        pd_fb.write_stream_mean = False
        pd_fb.fn_is_bf16 = False
        pd_fb.norm_is_bf16 = True
        pd_fb.rms_eps = 1e-20
        pd_fb.hc_eps = 1e-6
        pd_fb.norm_eps = 1e-20
        pd_fb.sinkhorn_iters = 20
        pd_fb.emit_next_mxfp8 = False
        pd_fb.num_banks = 1
        post_kw = pd_fb._trellismx_post_kwargs(
            pd_mod.PersistentDecodePlanConfig(transport="bypass", use_pdl=True),
            device_slot_selection=False,
            slot_bias=0,
        )
        assert post_kw["v9_direct_fp16"] is True

        # Case 2: compile_bvt_decode_layer + init_bvt_decode_scratch exported -> selects backend="bvt"!
        fake_layout = SimpleNamespace(sync_bytes=256, work_bytes=4096, total_bytes=4352)
        monkeypatch.setattr(
            pd_mod,
            "_b12x_bvt_decode_exports",
            lambda _lay=fake_layout: (
                None,
                lambda *a, **kw: None,
                lambda _buf, _l: None,
                lambda **kw: _lay,
            ),
        )
        res_mega = inspect_persistent_decode_layer(
            base_w, text_config=cfg, shard=shard1, tokens=8, mode="decode", runtime=None, device=cuda0
        )
        assert res_mega is not None, f"expected backend='bvt' to pass for I_local={inter_local}"
        spec_m, tensors_m, att_m = res_mega
        assert spec_m.backend == "bvt"
        assert spec_m.inter_local == inter_local
        assert spec_m.weight_pack == "bvt_hyb_n32k64"
        assert spec_m.bvt_tile_layout == "hyb_n32k64"
        assert spec_m.bvt_sign_xor_mode == "hash_msb_d2"
        assert spec_m.bvt_lut_entries == 4096
        assert spec_m.bvt_rate_k_step == (3, 4, 5, 6, 7, 8)
        assert spec_m.bvt_rate_s_bits == (11, 11, 11, 10, 9, 8)
        assert att_m is att
        assert supported_backends[-1] == "bvt"
        for bank_key in (
            "w1_codes",
            "w1_offsets",
            "w1_rates",
            "w1_scales",
            "w2_codes",
            "w2_offsets",
            "w2_rates",
            "w2_scales",
            "lut_u16",
        ):
            assert isinstance(tensors_m[bank_key], torch.Tensor), f"missing BVT tensor {bank_key}"
        assert tensors_m["lut_u16"].dtype == torch.uint16

        # Case 3: Non-hyb_n32k64 (n16k128) or per_rate_lut=True automatically falls back to 3-stage trellismx_p8!
        for bad_kw in (
            {"tile_layout": "n16k128", "sign_xor_mode": "pair_msb"},
            {"per_rate_lut": True},
        ):
            att_non_hyb = _make_fake_bvt_attachment(inter_local=inter_local, **bad_kw)
            monkeypatch.setattr(
                _tmx_p8_mod,
                "trellismx_p8_attachment",
                lambda _e, _a=att_non_hyb: SimpleNamespace(require_live=lambda: _a),
            )
            res_non_hyb = inspect_persistent_decode_layer(
                base_w, text_config=cfg, shard=shard1, tokens=8, mode="decode", runtime=None, device=cuda0
            )
            assert res_non_hyb is not None
            assert res_non_hyb[0].backend == "trellismx_p8"
            assert res_non_hyb[0].p8_input_mode == "bvt32_h128"

    # Case 4: Non-e4m3 alphabet, w2_output_h512_fused=True, or apply_h128_in=False fail closed in BOTH paths.
    base_576 = _make_passing_w4a8_weights(inter_local=576, shared_inter=576)
    base_576.experts.experts.representation = SimpleNamespace(quant_mode="trellismx", value=SimpleNamespace())
    for reject_kw in (
        {"alphabet": "fp16"},
        {"w2_output_h512_fused": True},
        {"apply_h128_in": False},
    ):
        att_bad = _make_fake_bvt_attachment(inter_local=576, **reject_kw)
        monkeypatch.setattr(
            _tmx_p8_mod,
            "trellismx_p8_attachment",
            lambda _e, _a=att_bad: SimpleNamespace(require_live=lambda: _a),
        )
        assert (
            inspect_persistent_decode_layer(
                base_576, text_config=cfg, shard=shard1, tokens=8, mode="decode", runtime=None, device=cuda0
            )
            is None
        )


class _AotBvtOpWrapper:
    def __init__(self, handle: int, scratch: torch.Tensor):
        self.handle = handle
        self.scratch = scratch

    def __call__(self, attn_t: torch.Tensor, res_t: torch.Tensor):
        r_out = torch.empty_like(res_t)
        mix_out = torch.empty((res_t.shape[0], 4), dtype=torch.float32)
        y_out = torch.empty((res_t.shape[0], res_t.shape[2]), dtype=torch.bfloat16)
        work_scratch = torch.empty((1024,), dtype=torch.uint8, device=self.scratch.device)
        torch.ops.flare.persistent_w4a8_decode_layer(
            attn_t, res_t,
            None, None, None, None, None, None, None, None, None, None,
            self.scratch, work_scratch, r_out, mix_out, y_out,
            None, None, None, None, None, [], self.handle,
        )
        return r_out, mix_out, y_out


def test_bvt_plan_query_validation_run_eager_contract_and_aot_tracing(monkeypatch):
    from ignition.preparation.aot import BoundForward

    # 1. PersistentDecodePlanQuery schema validation for backend="bvt".
    q_bvt = PersistentDecodePlanQuery(
        backend="bvt",
        hidden_size=5120,
        inter_local=576,
        experts=384,
        top_k=6,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=576,
        world_size=4,
        max_tokens=16,
        weight_pack="bvt_hyb_n32k64",
        csf_inline=False,
        wire_mode="bf16",
        mlp_transport="rsag",
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        has_attn_fn=True,
        run_ffn_fn=True,
        write_stream_mean=False,
        has_token_scale=False,
        fuse_inv_rope=True,
        fn_is_bf16=False,
        norm_is_bf16=True,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=True,
        bias_is_bf16=False,
        rms_eps=1e-20,
        hc_eps=1e-6,
        norm_eps=1e-20,
        sinkhorn_iters=20,
        swiglu_limit=10.0,
        emit_next_mxfp8=True,
        num_banks=3,
        bvt_tile_layout="hyb_n32k64",
        bvt_sign_xor_mode="hash_msb_d2",
        bvt_apply_h128_mid=True,
        bvt_lut_entries=4096,
        bvt_rate_k_step=(3, 4, 5, 6, 7, 8),
        bvt_rate_s_bits=(11, 11, 11, 10, 9, 8),
    )
    PERSISTENT_DECODE_TUNING.validate_query(q_bvt, None)
    assert PERSISTENT_DECODE_TUNING.default_config(q_bvt, None).transport == "rsag"
    assert PERSISTENT_DECODE_TUNING.parameters(q_bvt, None) is not None
    with pytest.raises(ValueError, match="bvt_tile_layout"):
        PERSISTENT_DECODE_TUNING.validate_query(replace(q_bvt, bvt_tile_layout="n16k128"), None)
    with pytest.raises(ValueError, match="bvt_lut_entries"):
        PERSISTENT_DECODE_TUNING.validate_query(replace(q_bvt, bvt_lut_entries=2048), None)
    with pytest.raises(ValueError, match="inter_local"):
        PERSISTENT_DECODE_TUNING.validate_query(replace(q_bvt, inter_local=544), None)

    # 2. PreparedPersistentDecodeLayer run_eager passes all 9 BVT weight banks to runner.
    captured_runner_kw: dict[str, object] = {}
    layer = PreparedPersistentDecodeLayer.__new__(PreparedPersistentDecodeLayer)
    layer.backend = "bvt"
    layer.device = torch.device("cpu")
    layer.world_size = 1
    layer.has_image_bias = False
    layer.has_valid_tokens = False
    layer.fuse_inv_rope = False
    layer.has_attn_fn = True
    layer.run_ffn_fn = True
    layer.has_token_scale = False
    layer.routed_scaling_factor = 2.5
    layer.active_wo_groups = 2
    layer._l2_configured_key = None
    layer._runners = {(False, 0): lambda **kw: captured_runner_kw.update(kw)}
    for attr in (
        "wo_a_w", "wo_a_s", "wo_b_w", "wo_b_s",
        "attn_fn", "attn_scale", "attn_bias", "ffn_norm_w",
        "ffn_fn", "ffn_scale", "ffn_bias", "next_norm_w",
        "router_w", "correction_bias", "image_bias",
        "sh_gu_w", "sh_gu_s", "sh_down_w", "sh_down_s",
    ):
        setattr(layer, attr, torch.zeros((4,), dtype=torch.float32))
    expected_banks = {
        "w1_codes": torch.zeros((16,), dtype=torch.uint8),
        "w1_offsets": torch.zeros((4,), dtype=torch.int64),
        "w1_rates": torch.zeros((4,), dtype=torch.uint8),
        "w1_scales": torch.zeros((8,), dtype=torch.float16),
        "w2_codes": torch.zeros((16,), dtype=torch.uint8),
        "w2_offsets": torch.zeros((4,), dtype=torch.int64),
        "w2_rates": torch.zeros((4,), dtype=torch.uint8),
        "w2_scales": torch.zeros((8,), dtype=torch.float16),
        "lut_u16": torch.zeros((4096,), dtype=torch.uint16),
    }
    for k, v in expected_banks.items():
        setattr(layer, k, v)
    layer.run_eager(
        attn_out=torch.zeros((2, 2, 512), dtype=torch.bfloat16),
        resid_in=torch.zeros((2, 4, 128), dtype=torch.bfloat16),
        positions=None,
        cos_sin=None,
        image_mask=None,
        num_valid_tokens=None,
        token_scale=None,
        attn_post_in=None,
        attn_comb_in=None,
        attn_pre_in=None,
        ffn_post_in=None,
        ffn_comb_in=None,
        scratch=torch.zeros((256,), dtype=torch.uint8),
        work_scratch=torch.zeros((1024,), dtype=torch.uint8),
        p8_scratch=None,
        resid_out=torch.zeros((2, 4, 128), dtype=torch.bfloat16),
        next_pre_mix=torch.zeros((2, 4), dtype=torch.float32),
        next_y_norm=None,
        next_y_fp8=None,
        next_y_sf_rows=None,
        next_y_sf_mma=None,
        stream_mean=None,
        head_hidden=None,
    )
    for k, v in expected_banks.items():
        assert captured_runner_kw[k] is v

    # 3. FakeTensorMode + aot_forward tracing for deduplicated single-launch op (shared by w4a8 & bvt).
    m, h = 4, 128
    with FakeTensorMode():
        ret_bvt = torch.ops.flare.persistent_w4a8_decode_layer(
            torch.empty((m, 2, 512), dtype=torch.bfloat16),
            torch.empty((m, 4, h), dtype=torch.bfloat16),
            None, None, None, None, None, None, None, None, None, None,
            torch.empty((256,), dtype=torch.uint8),
            torch.empty((1024,), dtype=torch.uint8),
            torch.empty((m, 4, h), dtype=torch.bfloat16),
            torch.empty((m, 4), dtype=torch.float32),
            torch.empty((m, h), dtype=torch.bfloat16),
            None, None, None, None, None,
            [torch.empty((1,), dtype=torch.int32)],
            22345,
        )
        assert ret_bvt is None

    owner_a = _DummyPersistentOwner(997654, delta=2.0)
    owner_b = _DummyPersistentOwner(997655, delta=4.0)
    pd_mod._PERSISTENT_DECODE_OWNERS[owner_a.handle] = owner_a
    pd_mod._PERSISTENT_DECODE_OWNERS[owner_b.handle] = owner_b
    try:
        scratch_real = torch.zeros((256,), dtype=torch.uint8)
        wrap_a = _AotBvtOpWrapper(owner_a.handle, scratch_real)
        wrap_b = _AotBvtOpWrapper(owner_b.handle, scratch_real)
        ex_attn = torch.zeros((m, 2, 512), dtype=torch.bfloat16)
        ex_res = torch.ones((m, 4, h), dtype=torch.bfloat16)
        art = aot_forward(wrap_a, example_args=(ex_attn, ex_res))
        bound = BoundForward(art, wrap_a, cache_hit=False, takes_args=True)
        bound.prepare_capture()
        out_ra, _, out_ya = bound.run_for(wrap_a, (ex_attn, ex_res))
        out_rb, _, out_yb = bound.run_for(wrap_b, (ex_attn, ex_res))
        assert torch.equal(out_ra, torch.full_like(ex_res, 3.0))
        assert torch.equal(out_ya, torch.full((m, h), 4.0, dtype=torch.bfloat16))
        assert torch.equal(out_rb, torch.full_like(ex_res, 5.0))
        assert torch.equal(out_yb, torch.full((m, h), 8.0, dtype=torch.bfloat16))
    finally:
        pd_mod._PERSISTENT_DECODE_OWNERS.pop(owner_a.handle, None)
        pd_mod._PERSISTENT_DECODE_OWNERS.pop(owner_b.handle, None)


def test_bvt_compute_scratch_layout_exercises_kernel_cls_branch(monkeypatch):
    recorded_kwargs: dict[str, object] = {}
    sentinel_layout = SimpleNamespace(sync_bytes=512, work_bytes=8192, total_bytes=8704)

    class _FakeBvtKernel:
        def __init__(self, **kw):
            recorded_kwargs.update(kw)

        def scratch_layout(self):
            return sentinel_layout

    monkeypatch.setattr(
        pd_mod,
        "_b12x_bvt_decode_exports",
        lambda: (_FakeBvtKernel, lambda *a, **kw: None, lambda *a, **kw: None, None),
    )
    spec = SimpleNamespace(
        backend="bvt",
        hidden_size=5120,
        inter_local=1152,
        experts=384,
        top_k=6,
        local_groups=4,
        rank_dim=1024,
        group_width=4096,
        shared_inter=576,
        world_size=2,
        max_tokens=16,
        compile_max_tokens=16,
        bvt_tile_layout="hyb_n32k64",
        bvt_sign_xor_mode="hash_msb_d2",
        bvt_w1_sign_xor_mode="hash_msb_d2",
        bvt_w2_sign_xor_mode="hash_msb_d2",
        bvt_allow_dual2_w1=False,
        bvt_allow_dual2_w2=False,
        bvt_allow_dual2_hi_w1=False,
        bvt_allow_dual2_hi_w2=False,
        bvt_has_w2_lut=False,
        bvt_lut_entries=4096,
        bvt_apply_h128_in=True,
        bvt_apply_h128_mid=True,
        bvt_rate_k_step=(3, 4, 5, 6, 7, 8),
        bvt_rate_s_bits=(11, 11, 11, 10, 9, 8),
        bvt_rate_s_bits_packed=0x89ABBB,
        transport="oneshot",
        mlp_transport="oneshot",
        wire_mode="bf16",
        fuse_inv_rope=True,
        fn_is_bf16=False,
        norm_is_bf16=True,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=True,
        bias_is_bf16=False,
        rms_eps=1e-20,
        hc_eps=1e-6,
        norm_eps=1e-20,
        sinkhorn_iters=20,
        swiglu_limit=10.0,
        num_banks=3,
    )
    layout = pd_mod._compute_scratch_layout(spec, has_attn_fn=True, run_ffn_fn=True)
    assert layout is sentinel_layout
    assert recorded_kwargs["tile_layout"] == "hyb_n32k64"
    assert recorded_kwargs["sign_xor_mode"] == "hash_msb_d2"
    assert recorded_kwargs["lut_entries"] == 4096
    assert recorded_kwargs["rate_s_bits_packed"] == 0x89ABBB
    assert recorded_kwargs["inter_local"] == 1152
    assert recorded_kwargs["max_tokens"] == 16
    assert recorded_kwargs["has_attn_fn"] is True
    assert recorded_kwargs["run_ffn_fn"] is True


def test_bvt_never_uses_w4a8_scratch_layout(monkeypatch):
    decode = SimpleNamespace(
        compile_bvt_decode_layer=lambda *a, **kw: None,
        init_bvt_decode_scratch=lambda *a, **kw: None,
    )
    monkeypatch.setattr(pd_mod, "_b12x_decode", decode)
    # No BVT layout export: single-launch is unavailable, so inspection picks the 3-stage path.
    assert pd_mod._b12x_bvt_decode_exports() is None

    def w4a8(**_kw):
        raise AssertionError("W4A8 layout used for bvt")

    monkeypatch.setattr(pd_mod, "W4A8DecodeLayerKernel", w4a8)
    spec = SimpleNamespace(backend="bvt", max_tokens=8, compile_max_tokens=8)
    with pytest.raises(RuntimeError, match="compute_bvt_decode_scratch_layout"):
        pd_mod._compute_scratch_layout(spec, has_attn_fn=True, run_ffn_fn=True)

    decode.compute_bvt_decode_scratch_layout = lambda **_kw: "bvt layout"
    exports = pd_mod._b12x_bvt_decode_exports()
    assert exports is not None and exports[3] is decode.compute_bvt_decode_scratch_layout


def test_bvt_dual_plane_mixed_modes_w2_lut_routing_and_safe_fallback(monkeypatch):
    """Verify dual-plane / mixed-mode / w2_lut layers safely fall back when megakernel lacks support."""
    from b12x.moe.fused_moe import trellismx_p8 as _tmx_p8_mod

    cfg = _sample_text_config()
    cuda0 = torch.device("cuda:0")
    shard1 = TensorParallelShard(0, 1)
    monkeypatch.setattr(pd_mod, "_b12x_decode_is_supported", lambda _dev, **kw: True)
    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev: 64)

    base_w = _make_passing_w4a8_weights(inter_local=1152, shared_inter=1152, num_experts=8)
    fake_layout = SimpleNamespace(sync_bytes=256, work_bytes=4096, total_bytes=4352)

    def _stock_single_plane_compile(
        ordinal=0, *, sign_xor_mode="hash_msb_d2", tile_layout="hyb_n32k64", **kw
    ):
        return None

    def _dual2_capable_compile(
        ordinal=0,
        *,
        sign_xor_mode="hash_msb_d2",
        w1_sign_xor_mode="hash_msb_d2",
        w2_sign_xor_mode="pair_msb_swap",
        allow_dual2_w1=False,
        allow_dual2_w2=False,
        allow_dual2_hi_w1=False,
        allow_dual2_hi_w2=False,
        tile_layout="hyb_n32k64",
        **kw,
    ):
        return None

    # Mixed profile: W1 single-plane (hash_msb_d2), W2 dual-plane Vernier {8, 9, 10, 12} (pair_msb_swap + w2_lut).
    att_mixed = _make_fake_bvt_attachment(
        inter_local=1152,
        num_experts=8,
        sign_xor_mode="hash_msb_d2",
        w1_sign_xor_mode="hash_msb_d2",
        w2_sign_xor_mode="pair_msb_swap",
        w1_rate_values=[0, 1, 3, 5, 6, 7, 5, 6],
        w2_rate_values=[7, 12, 8, 9, 10, 12, 8, 9],
        separate_w2_lut=True,
    )
    monkeypatch.setattr(
        _tmx_p8_mod, "trellismx_p8_attachment", lambda _e: SimpleNamespace(require_live=lambda: att_mixed)
    )

    # Case 1: Stock single-plane compile_bvt_decode_layer -> MUST NOT route to backend="bvt";
    #         must safely fall back to 3-stage trellismx_p8 (bvt32_h128).
    monkeypatch.setattr(
        pd_mod,
        "_b12x_bvt_decode_exports",
        lambda: (None, _stock_single_plane_compile, lambda _buf, _l: None, lambda **kw: fake_layout),
    )
    res_fb = inspect_persistent_decode_layer(
        base_w, text_config=cfg, shard=shard1, tokens=8, mode="decode", runtime=None, device=cuda0
    )
    assert res_fb is not None
    assert res_fb[0].backend == "trellismx_p8"
    assert res_fb[0].p8_input_mode == "bvt32_h128"

    # Case 2: Dual-plane-capable compile_bvt_decode_layer -> routes to backend="bvt" with all fields wired.
    monkeypatch.setattr(
        pd_mod,
        "_b12x_bvt_decode_exports",
        lambda: (None, _dual2_capable_compile, lambda _buf, _l: None, lambda **kw: fake_layout),
    )
    res_dual = inspect_persistent_decode_layer(
        base_w, text_config=cfg, shard=shard1, tokens=8, mode="decode", runtime=None, device=cuda0
    )
    assert res_dual is not None
    spec_d, tensors_d, _att_d = res_dual
    assert spec_d.backend == "bvt"
    assert spec_d.bvt_w1_sign_xor_mode == "hash_msb_d2"
    assert spec_d.bvt_w2_sign_xor_mode == "pair_msb_swap"
    assert spec_d.bvt_allow_dual2_w1 is False
    assert spec_d.bvt_allow_dual2_w2 is True
    assert spec_d.bvt_allow_dual2_hi_w1 is False
    assert spec_d.bvt_allow_dual2_hi_w2 is True
    assert spec_d.bvt_has_w2_lut is True
    assert tensors_d["w2_lut_u16"] is not None
    assert tensors_d["w2_lut_u16"].dtype == torch.uint16

    # Verify _bvt_kwargs forwards the per-matrix dual2 compile args and run_eager forwards w2_lut_u16.
    layer = PreparedPersistentDecodeLayer(
        spec_d,
        tensors_d,
        runtime=None,
        p8_attachment=_att_d,
    )
    bvt_kw = layer._bvt_kwargs(
        pd_mod.PersistentDecodePlanConfig(transport="bypass", use_pdl=True),
        device_slot_selection=False,
        slot_bias=0,
    )
    assert bvt_kw["w1_sign_xor_mode"] == "hash_msb_d2"
    assert bvt_kw["w2_sign_xor_mode"] == "pair_msb_swap"
    assert bvt_kw["allow_dual2_w1"] is False
    assert bvt_kw["allow_dual2_w2"] is True
    assert bvt_kw["allow_dual2_hi_w1"] is False
    assert bvt_kw["allow_dual2_hi_w2"] is True

    captured_runner_kw: dict[str, object] = {}
    layer._runners = {(False, 0): lambda **kw: captured_runner_kw.update(kw)}
    layer.device = torch.device("cpu")
    layer.run_eager(
        attn_out=torch.zeros((2, 8, 512), dtype=torch.bfloat16),
        resid_in=torch.zeros((2, 4, 5120), dtype=torch.bfloat16),
        positions=None,
        cos_sin=None,
        image_mask=None,
        num_valid_tokens=None,
        token_scale=None,
        attn_post_in=None,
        attn_comb_in=None,
        attn_pre_in=None,
        ffn_post_in=None,
        ffn_comb_in=None,
        scratch=torch.zeros((256,), dtype=torch.uint8),
        work_scratch=torch.zeros((1024,), dtype=torch.uint8),
        p8_scratch=None,
        resid_out=torch.zeros((2, 4, 5120), dtype=torch.bfloat16),
        next_pre_mix=torch.zeros((2, 4), dtype=torch.float32),
        next_y_norm=None,
        next_y_fp8=None,
        next_y_sf_rows=None,
        next_y_sf_mma=None,
        stream_mean=None,
        head_hidden=None,
    )
    assert captured_runner_kw["w2_lut_u16"] is tensors_d["w2_lut_u16"]

    # Case 3: PersistentDecodePlanQuery rejects mismatched dual2 + hash_msb_d2 fail-closed.
    q_mixed = PersistentDecodePlanQuery(
        backend="bvt",
        hidden_size=5120,
        inter_local=1152,
        experts=8,
        top_k=6,
        local_groups=8,
        rank_dim=1024,
        group_width=4096,
        shared_inter=1152,
        world_size=1,
        max_tokens=8,
        weight_pack="bvt_hyb_n32k64",
        csf_inline=False,
        wire_mode="bf16",
        mlp_transport="bypass",
        epilogue_mode=EPILOGUE_POST_ONLY,
        has_attn_fn=True,
        run_ffn_fn=True,
        write_stream_mean=False,
        has_token_scale=False,
        fuse_inv_rope=False,
        fn_is_bf16=False,
        norm_is_bf16=True,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=False,
        bias_is_bf16=False,
        rms_eps=1e-20,
        hc_eps=1e-6,
        norm_eps=1e-20,
        sinkhorn_iters=20,
        swiglu_limit=10.0,
        emit_next_mxfp8=False,
        num_banks=1,
        bvt_tile_layout="hyb_n32k64",
        bvt_sign_xor_mode="hash_msb_d2",
        bvt_w1_sign_xor_mode="hash_msb_d2",
        bvt_w2_sign_xor_mode="pair_msb_swap",
        bvt_allow_dual2_w1=False,
        bvt_allow_dual2_w2=True,
        bvt_allow_dual2_hi_w1=False,
        bvt_allow_dual2_hi_w2=True,
        bvt_has_w2_lut=True,
        bvt_apply_h128_mid=True,
        bvt_lut_entries=4096,
        bvt_rate_k_step=(3, 4, 5, 6, 7, 8),
        bvt_rate_s_bits=(11, 11, 11, 10, 9, 8),
    )
    PERSISTENT_DECODE_TUNING.validate_query(q_mixed, None)
    with pytest.raises(ValueError, match="bvt_w2_sign_xor_mode='pair_msb_swap'"):
        PERSISTENT_DECODE_TUNING.validate_query(replace(q_mixed, bvt_w2_sign_xor_mode="hash_msb_d2"), None)
    with pytest.raises(ValueError, match="bvt_w1_sign_xor_mode='pair_msb_swap'"):
        PERSISTENT_DECODE_TUNING.validate_query(replace(q_mixed, bvt_allow_dual2_w1=True), None)

    # Case 4: Dual2 rate paired with hash_msb_d2 or reserved rate {2, 4, 11} falls back out of bvt.
    for bad_att in (
        _make_fake_bvt_attachment(
            inter_local=1152,
            num_experts=8,
            sign_xor_mode="hash_msb_d2",
            w2_rate_values=[7, 8, 7, 7, 7, 7, 7, 7],
        ),
        _make_fake_bvt_attachment(
            inter_local=1152,
            num_experts=8,
            sign_xor_mode="pair_msb_swap",
            w2_rate_values=[7, 11, 7, 7, 7, 7, 7, 7],
        ),
    ):
        monkeypatch.setattr(
            _tmx_p8_mod, "trellismx_p8_attachment", lambda _e, _a=bad_att: SimpleNamespace(require_live=lambda: _a)
        )
        res_bad = inspect_persistent_decode_layer(
            base_w, text_config=cfg, shard=shard1, tokens=8, mode="decode", runtime=None, device=cuda0
        )
        assert res_bad is not None
        assert res_bad[0].backend == "trellismx_p8"

    # Case 5: Legacy single-flag allow_dual2 / allow_dual2_delta3 without split flags fails closed to trellismx_p8.
    from hyperflare_recipes.components import persistent_decode as _pd_mod

    def _legacy_single_flag_compile(*, allow_dual2=False, allow_dual2_delta3=False):
        return None

    legacy_caps = _pd_mod._bvt_compile_capabilities(_legacy_single_flag_compile)
    assert legacy_caps["has_allow_dual2_split"] is False
    assert legacy_caps["has_allow_dual2_hi_split"] is False
    assert (
        _pd_mod._bvt_extra_compile_kwargs(
            _legacy_single_flag_compile,
            w1_sign_xor_mode="pair_msb_swap",
            w2_sign_xor_mode="pair_msb_swap",
            allow_dual2_w1=True,
            allow_dual2_w2=True,
            allow_dual2_hi_w1=True,
            allow_dual2_hi_w2=True,
            caps=legacy_caps,
        )
        == {}
    )

    # Case 6: BvtNativeTPMoE exposing separate W2 LUT solely via w2_lut_u8 (uint8, 8192 B)
    #         must be detected and forwarded as uint16 w2_lut_u16 to single-launch decode.
    att_w2_u8 = _make_fake_bvt_attachment(
        inter_local=1152,
        num_experts=8,
        sign_xor_mode="hash_msb_d2",
        w1_sign_xor_mode="hash_msb_d2",
        w2_sign_xor_mode="pair_msb_swap",
        w1_rate_values=[0, 1, 3, 5, 6, 7, 5, 6],
        w2_rate_values=[7, 12, 8, 9, 10, 12, 8, 9],
        separate_w2_lut=False,
    )
    att_w2_u8.runtime.w2_lut_u8 = _fake_cuda((4096 * 2,), torch.uint8)
    monkeypatch.setattr(
        _tmx_p8_mod, "trellismx_p8_attachment", lambda _e: SimpleNamespace(require_live=lambda: att_w2_u8)
    )
    monkeypatch.setattr(
        pd_mod,
        "_b12x_bvt_decode_exports",
        lambda: (None, _dual2_capable_compile, lambda _buf, _l: None, lambda **kw: fake_layout),
    )
    res_u8 = inspect_persistent_decode_layer(
        base_w, text_config=cfg, shard=shard1, tokens=8, mode="decode", runtime=None, device=cuda0
    )
    assert res_u8 is not None
    spec_u8, tensors_u8, _att_u8 = res_u8
    assert spec_u8.backend == "bvt"
    assert spec_u8.bvt_has_w2_lut is True
    assert tensors_u8["w2_lut_u16"] is not None
    assert tensors_u8["w2_lut_u16"].dtype == torch.uint16
    assert tensors_u8["w2_lut_u16"].numel() == 4096

    # Case 7: If runtime/spec advertises has_w2_lut or _has_distinct_w2_lut=True while all
    #         W2 LUT attributes are None, fail closed to 3-stage trellismx_p8 (never decode W2 with W1 LUT).
    for flag_attr in ("has_w2_lut", "_has_distinct_w2_lut"):
        att_missing_w2 = _make_fake_bvt_attachment(
            inter_local=1152,
            num_experts=8,
            sign_xor_mode="hash_msb_d2",
            w1_sign_xor_mode="hash_msb_d2",
            w2_sign_xor_mode="pair_msb_swap",
            w1_rate_values=[0, 1, 3, 5, 6, 7, 5, 6],
            w2_rate_values=[7, 12, 8, 9, 10, 12, 8, 9],
            separate_w2_lut=False,
        )
        setattr(att_missing_w2.runtime, flag_attr, True)
        monkeypatch.setattr(
            _tmx_p8_mod,
            "trellismx_p8_attachment",
            lambda _e, _a=att_missing_w2: SimpleNamespace(require_live=lambda: _a),
        )
        res_missing = inspect_persistent_decode_layer(
            base_w, text_config=cfg, shard=shard1, tokens=8, mode="decode", runtime=None, device=cuda0
        )
        assert res_missing is not None
        assert res_missing[0].backend == "trellismx_p8"
