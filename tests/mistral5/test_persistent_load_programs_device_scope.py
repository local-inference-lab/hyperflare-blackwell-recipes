# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU two-polarity load_programs device-scoping tests for Mistral 5 persistent operators."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from b12x.decode import Mistral5CompactMoEWeights
from b12x.preparation import DetectedDevice, DeviceIdentity

from hyperflare_recipes.recipes.mistral5 import persistent_finish as m5_finish
from hyperflare_recipes.recipes.mistral5 import persistent_gdp as m5_gdp
from hyperflare_recipes.recipes.mistral5 import persistent_routed as m5_routed


class _MultiOrdinalCudaEnv:
    """Simulated multi-GPU CUDA environment tracking active device across load_programs."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        ambient: int = 0,
        device_count: int = 2,
        fail_out_of_range: bool = False,
    ):
        self.active = ambient
        self.device_count = device_count
        self.enters: list[int] = []

        @contextmanager
        def _fake_device(dev):
            idx = self._resolve(dev)
            if fail_out_of_range and not (0 <= idx < self.device_count):
                raise RuntimeError(f"CUDA error: invalid device ordinal {idx}")
            prev = self.active
            self.active = idx
            self.enters.append(idx)
            try:
                yield
            finally:
                self.active = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: self.device_count)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)

    def _resolve(self, dev) -> int:
        if dev is None:
            return self.active
        if isinstance(dev, int) and not isinstance(dev, bool):
            return dev
        parsed = torch.device(dev)
        if parsed.type != "cuda":
            raise AssertionError(f"unexpected non-CUDA device: {parsed!r}")
        return self.active if parsed.index is None else int(parsed.index)


def _detected(ordinal: int) -> DetectedDevice:
    return DetectedDevice(
        ordinal=ordinal,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 0),
            sm_count=170,
            product_name="RTX PRO 6000",
        ),
    )


def _compact_weights() -> Mistral5CompactMoEWeights:
    return Mistral5CompactMoEWeights(
        w1_rp=torch.zeros((16, 2, 4, 4, 32, 4), dtype=torch.int32),
        w1_csf_storage=torch.zeros((16,), dtype=torch.uint8),
        w1_csf_codes_off=0,
        w1_csf_pb_off=0,
        w1_csf_off_off=0,
        w1_csf_rec_off=0,
        expert_n128_off=torch.zeros((17,), dtype=torch.int32),
        expert_k_live=torch.zeros((16,), dtype=torch.int32),
        expert_k_off=torch.zeros((17,), dtype=torch.int32),
        w2_t=torch.zeros((2048, 48), dtype=torch.int32),
        w2_s_row=torch.zeros((16, 256), dtype=torch.uint8),
        alpha1=torch.ones((16,), dtype=torch.float32),
        alpha2=torch.ones((16,), dtype=torch.float32),
        experts=16,
        latent_dim=256,
        inter_local=128,
        w2_format="e4m1",
        weight_pack="mxfp4",
        dead_frac=0.2,
        total_n128=16,
        total_k_live=2048,
        w1_csf_pages=0,
        w1_csf_prefixes=0,
        w1_csf_code_bytes=0,
    )


def _build_all_four_plans(monkeypatch: pytest.MonkeyPatch):
    for mod in (m5_finish, m5_gdp, m5_routed):
        monkeypatch.setattr(mod, "declare", lambda *_a, **_kw: None)
        monkeypatch.setattr(mod, "register_finalizer", lambda *_a, **_kw: None)
        monkeypatch.setattr(
            mod,
            "allocate_m5_persistent_sync",
            lambda _kind, nbytes, _dev, local_pool=None: torch.zeros((max(256, int(nbytes)),), dtype=torch.uint8),
        )

    dev_cpu = torch.device("cpu")
    finish_spec = m5_finish.Mistral5FinishSpec(
        device=dev_cpu,
        hidden_size=512,
        latent_dim=256,
        shared_inter=128,
        world_size=2,
        rank=1,
        tokens=4,
        compile_max_tokens=4,
        latent_transport="oneshot",
        mlp_transport="oneshot",
        any_rsag=False,
        num_banks=3,
        fuse_shared=False,
        absorb_mwr=False,
        epilogue_mode=m5_finish.M5_EPILOGUE_WIDE_RES_3STREAM,
        store_streams=True,
        has_read2=True,
        emit_next_mxfp8=False,
        active_mode=m5_finish.M5_ACTIVE_ALL,
        clamp_scale=16.0,
        max_forget=0.1,
        norm_eps=1e-5,
    )
    finish_op = m5_finish.PreparedMistral5Finish(
        finish_spec,
        {
            "routed_norm_w": torch.ones((256,), dtype=torch.bfloat16),
            "up_w": torch.zeros((512, 128), dtype=torch.bfloat16),
            "sh_w1": None,
            "sh_w2": None,
        },
        session=SimpleNamespace(),
        workspace=None,
        name="finish.test",
    )

    gdp_spec = m5_gdp.Mistral5GdpWoArSpec(
        device=dev_cpu,
        hidden_size=512,
        output_dim=256,
        world_size=2,
        rank=1,
        tokens=4,
        compile_max_tokens=4,
        transport="oneshot",
        any_rsag=False,
        num_banks=3,
        input_is_mxfp8=False,
        epilogue_mode=m5_gdp.M5_GDP_EPILOGUE_WIDE_RES_3STREAM,
        store_streams=True,
        has_read2=True,
        emit_next_mxfp8=False,
        max_forget=0.1,
        norm_eps=1e-5,
    )
    gdp_op = m5_gdp.PreparedMistral5GdpWoAr(
        gdp_spec,
        wo_w=torch.zeros((512, 256), dtype=torch.uint8),
        wo_s=torch.zeros((512, 8), dtype=torch.uint8),
        write_logit=torch.zeros((3,), dtype=torch.float32),
        retention_logit=torch.zeros((3,), dtype=torch.float32),
        read_logit1=torch.zeros((3,), dtype=torch.float32),
        norm_w1=torch.ones((512,), dtype=torch.bfloat16),
        session=SimpleNamespace(),
        workspace=None,
        name="gdp.test",
    )

    routed_spec = m5_routed.Mistral5RoutedLocalSpec(
        device=dev_cpu,
        hidden_size=512,
        latent_dim=256,
        inter_local=128,
        experts=16,
        top_k=2,
        tokens=4,
        compile_max_tokens=4,
        weight_pack="mxfp4",
        csf_inline=False,
        has_bias=False,
        bias_is_bf16=False,
        bias_in_logit_space=True,
        ascending_tie_break=True,
        active_mode=m5_routed.M5_ACTIVE_ALL,
        routed_scale=1.0,
        clamp_scale=16.0,
    )
    routed_op = m5_routed.PreparedMistral5RoutedLocal(
        routed_spec,
        {
            "gate_w": torch.zeros((16, 512), dtype=torch.bfloat16),
            "router_biases": None,
            "down_w": torch.zeros((256, 512), dtype=torch.bfloat16),
            "w1_rp": torch.zeros((16, 128, 128), dtype=torch.uint8),
            "w1_sfb": torch.zeros((16, 128, 8), dtype=torch.uint8),
            "alpha1": torch.ones((16,), dtype=torch.float32),
            "w2_rp": torch.zeros((16, 256, 64), dtype=torch.uint8),
            "w2_sfb": torch.zeros((16, 256, 4), dtype=torch.uint8),
            "alpha2": torch.ones((16,), dtype=torch.float32),
        },
        session=SimpleNamespace(),
        workspace=None,
        name="routed.test",
    )

    prefill_op = m5_routed.PreparedMistral5CompactPrefillExperts(
        torch.zeros((8, 256), dtype=torch.bfloat16),
        _compact_weights(),
        torch.zeros((8, 2), dtype=torch.int32),
        torch.ones((8, 2), dtype=torch.float32),
        torch.zeros((8, 256), dtype=torch.bfloat16),
        session=SimpleNamespace(),
        name="compact_prefill.test",
        workspace=None,
    )
    return finish_op, gdp_op, routed_op, prefill_op


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_mistral5_persistent_materialize_scopes_load_programs_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=ambient)
    finish_op, gdp_op, routed_op, prefill_op = _build_all_four_plans(monkeypatch)

    compiled_ordinals: list[tuple[str, int]] = []
    loaded_devices: list[tuple[str, int]] = []

    monkeypatch.setattr(
        m5_finish,
        "compile_mistral5_finish_combine_decode",
        lambda ordinal, **_kw: compiled_ordinals.append(("finish", ordinal)) or ("runner", "finish"),
    )
    monkeypatch.setattr(
        m5_gdp,
        "compile_mistral5_gdp_wo_ar_decode",
        lambda ordinal, **_kw: compiled_ordinals.append(("gdp", ordinal)) or ("runner", "gdp"),
    )
    monkeypatch.setattr(
        m5_routed,
        "compile_mistral5_routed_local_decode",
        lambda ordinal, **_kw: compiled_ordinals.append(("routed", ordinal)) or ("runner", "routed"),
    )
    monkeypatch.setattr(
        m5_routed,
        "compile_mistral5_sparse_prefill_experts",
        lambda ordinal, **_kw: compiled_ordinals.append(("prefill", ordinal)) or ("runner", "prefill"),
    )
    for mod in (m5_finish, m5_gdp, m5_routed):
        monkeypatch.setattr(
            mod,
            "load_programs",
            lambda runner: loaded_devices.append((runner[1], env.active)),
        )

    dev = _detected(target)
    for op in (finish_op, gdp_op, routed_op, prefill_op):
        op.plan._materialize(None, dev)
        assert env.active == ambient

    assert compiled_ordinals == [
        ("finish", target),
        ("gdp", target),
        ("routed", target),
        ("prefill", target),
    ]
    assert loaded_devices == [
        ("finish", target),
        ("gdp", target),
        ("routed", target),
        ("prefill", target),
    ]


def test_mistral5_persistent_materialize_safe_on_simulated_single_gpu_host(monkeypatch):
    """Out-of-range DetectedDevice(ordinal=1) falls back to nullcontext on a 1-GPU CUDA host."""
    env = _MultiOrdinalCudaEnv(monkeypatch, ambient=0, device_count=1, fail_out_of_range=True)
    finish_op, gdp_op, routed_op, prefill_op = _build_all_four_plans(monkeypatch)
    loaded: list[str] = []

    monkeypatch.setattr(m5_finish, "compile_mistral5_finish_combine_decode", lambda _o, **_kw: "finish")
    monkeypatch.setattr(m5_gdp, "compile_mistral5_gdp_wo_ar_decode", lambda _o, **_kw: "gdp")
    monkeypatch.setattr(m5_routed, "compile_mistral5_routed_local_decode", lambda _o, **_kw: "routed")
    monkeypatch.setattr(m5_routed, "compile_mistral5_sparse_prefill_experts", lambda _o, **_kw: "prefill")
    for mod in (m5_finish, m5_gdp, m5_routed):
        monkeypatch.setattr(mod, "load_programs", lambda runner: loaded.append(runner))

    dev1 = _detected(1)
    for op in (finish_op, gdp_op, routed_op, prefill_op):
        op.plan._materialize(None, dev1)

    assert loaded == ["finish", "gdp", "routed", "prefill"]
    assert env.enters == []
    assert env.active == 0
