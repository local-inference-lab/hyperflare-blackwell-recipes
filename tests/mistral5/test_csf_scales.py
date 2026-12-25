# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU tests for Mistral 5 lossless MXFP4 CSF scale compression."""

from __future__ import annotations

import os
from dataclasses import replace
from types import MethodType, SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import (
    ExpertScaleCompressionParameters,
    TieredMoeOffloadParameters,
)
from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap
from hyperflare_recipes.recipes.mistral5 import weights as m5_weights
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.recipe import (
    Mistral5Parameters,
    RECIPE,
)
from ignition.errors import UsageError
from ignition.parameters import ParameterContext


def _synthetic_flash_cfg(
    *,
    num_experts: int = 512,
    expert_latent_dim: int = 1536,
    expert_hidden_dim: int = 7168,
) -> SimpleNamespace:
    cfg = SimpleNamespace(
        moe=SimpleNamespace(
            num_experts=num_experts,
            expert_latent_dim=expert_latent_dim,
            expert_hidden_dim=expert_hidden_dim,
        ),
        pruned_expert_hidden_dims={},
        squared_relu_tanh_clamp_scale=16.0,
    )
    cfg.expert_hidden_dim_for_block = MethodType(Mistral5Config.expert_hidden_dim_for_block, cfg)
    cfg.partition_routed_experts = MethodType(Mistral5Config.partition_routed_experts, cfg)
    return cfg


def test_expert_scale_compression_cli_and_offload_rejection() -> None:
    ckpt = {c.alias: c for c in RECIPE.checkpoints}["nemochonk-flash"]
    gpu = SimpleNamespace(name="NVIDIA GB10", total_bytes=123 << 30, capability=(12, 1), integrated=True)
    ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=4, gpus=(gpu,) * 4)

    p_csf = replace(
        RECIPE.parameters,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    p_csf.validate(ctx)
    native_bytes = RECIPE.base_weights_bytes(ckpt, 4, p_csf.speculation)
    assert p_csf.adjust_weights_bytes(native_bytes, ctx) < native_bytes

    p_bad = Mistral5Parameters(
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=True),
    )
    with pytest.raises(UsageError, match="offload"):
        p_bad.validate(ctx)

    cfg = m5_bootstrap.PreparationConfig(parameters=p_csf, devices=(0, 1))
    assert cfg.expert_scale_compression == "csf"
    tuning_id, fwd_ns, _ = m5_bootstrap._preparation_identities({}, ["h0"], cfg, 2)
    assert fwd_ns["expert_scale_compression"] == "csf"
    assert tuning_id != m5_bootstrap._preparation_identities(
        {}, ["h0"], m5_bootstrap.PreparationConfig(parameters=RECIPE.parameters, devices=(0, 1)), 2
    )[0]


def test_csf_scale_scratch_shared_slicing_and_transient_raw_scales(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _synthetic_flash_cfg()
    persistent_shapes: list[tuple[int, ...]] = []
    captured_calls: list[dict[str, object]] = []

    def _fake_persistent_empty(shape, *, dtype, device):
        persistent_shapes.append(tuple(shape))
        return torch.empty(shape, dtype=dtype, device=device)

    def _fake_prepare_experts(*, plan, weights, allocate=None, scale_scratch=None):
        captured_calls.append(
            {
                "scale_compression": plan.scale_compression,
                "s1_shape": tuple(weights.w13_block_scales.shape),
                "s2_shape": tuple(weights.w2_block_scales.shape),
                "scratch_shapes": None
                if scale_scratch is None
                else (
                    tuple(scale_scratch[0].shape),
                    tuple(scale_scratch[1].shape),
                ),
                "scratch_ptrs": None
                if scale_scratch is None
                else (
                    scale_scratch[0].untyped_storage().data_ptr(),
                    scale_scratch[1].untyped_storage().data_ptr(),
                ),
            }
        )
        return SimpleNamespace(plan=plan, scale_scratch=scale_scratch)

    monkeypatch.setattr(m5_weights, "persistent_empty", _fake_persistent_empty)
    monkeypatch.setattr(m5_weights, "prepare_experts_weights", _fake_prepare_experts)
    monkeypatch.setattr(m5_weights, "record_numeric_tensor", lambda _t: None)

    class _FakeSession:
        def flush(self) -> None:
            pass

    loader = object.__new__(m5_weights.Mistral5WeightLoader)
    loader.config = cfg
    loader.shard = TensorParallelShard(0, 2)
    loader.device = torch.device("cpu")
    loader._session = _FakeSession()
    loader._open = True
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    loader._require_open = lambda: None
    loader.expert_scale_compression = "csf"
    loader._expert_scale_scratch = None

    latent = 1536
    inter = 7168
    for prefix in ("layers.5", "layers.7", "mtp_layers.0"):
        loader._sources = {
            f"{prefix}.experts.0.w1.weight": torch.zeros((inter, latent // 2), dtype=torch.uint8),
            f"{prefix}.experts.0.w1.weight_scale": torch.full((inter, latent // 32), 120, dtype=torch.uint8),
            f"{prefix}.experts.0.w2.weight": torch.zeros((latent, inter // 2), dtype=torch.uint8),
            f"{prefix}.experts.0.w2.weight_scale": torch.full((latent, inter // 32), 120, dtype=torch.uint8),
        }
        loader.load_routed_experts(prefix, expert_ids=[0], prepare_b12x=True, temporary=False)

    assert len(captured_calls) == 3
    assert all(c["scale_compression"] == "csf" for c in captured_calls)
    # All 3 layers share the exact same underlying w1/w2 scratch storages.
    assert len({c["scratch_ptrs"] for c in captured_calls}) == 1
    assert captured_calls[0]["scratch_shapes"] == ((1, 3584, 48), (1, 1536, 112))
    # Raw s1/s2 AND mutable expert_scale_scratch MUST NOT use persistent_empty
    # (allocating scratch inside PersistentTensorArena aliases neighboring slabs
    # in export_zero_ranges and skips disposable-replay poisoning).
    for shape in persistent_shapes:
        if len(shape) == 3 and shape[0] == 1 and shape[2] == 48:
            pytest.fail(f"raw s1 leaked into persistent_empty: {shape}")
        if len(shape) == 3 and shape[0] == 1 and shape[1] == 1536 and shape[2] == 112:
            pytest.fail(f"raw s2 leaked into persistent_empty: {shape}")
    assert (512, 3584, 48) not in persistent_shapes
    assert (512, 1536, 112) not in persistent_shapes
    assert loader._expert_scale_scratch is not None
    assert tuple(loader._expert_scale_scratch[0].shape) == (512, 3584, 48)
    assert tuple(loader._expert_scale_scratch[1].shape) == (512, 1536, 112)


def test_csf_scale_scratch_uses_retained_context_and_temporary_uncached(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import contextmanager

    entered = {"count": 0}

    @contextmanager
    def _fake_retained():
        entered["count"] += 1
        yield

    monkeypatch.setattr(m5_weights, "retained_storage_context", _fake_retained)

    loader = object.__new__(m5_weights.Mistral5WeightLoader)
    loader.config = _synthetic_flash_cfg()
    loader.shard = TensorParallelShard(0, 2)
    loader.device = torch.device("cpu")
    loader.expert_scale_compression = "csf"
    loader._expert_scale_scratch = None

    # temporary=True must NOT allocate inside retained_storage_context or cache.
    tmp_w1, tmp_w2 = loader._get_expert_scale_scratch(2, 1536, 3584, temporary=True)
    assert tuple(tmp_w1.shape) == (2, 3584, 48)
    assert tuple(tmp_w2.shape) == (2, 1536, 112)
    assert entered["count"] == 0
    assert loader._expert_scale_scratch is None

    # temporary=False must allocate shared scratch inside retained_storage_context.
    s_w1, s_w2 = loader._get_expert_scale_scratch(2, 1536, 3584, temporary=False)
    assert entered["count"] == 1
    assert loader._expert_scale_scratch is not None
    assert s_w1.untyped_storage().data_ptr() == loader._expert_scale_scratch[0].untyped_storage().data_ptr()
    assert s_w2.untyped_storage().data_ptr() == loader._expert_scale_scratch[1].untyped_storage().data_ptr()


def test_csf_rejects_sm103_and_invalid_loader_combos(monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = {c.alias: c for c in RECIPE.checkpoints}["nemochonk-flash"]
    sm103 = SimpleNamespace(name="NVIDIA GB300", total_bytes=270 << 30, capability=(10, 3), integrated=False)
    ctx_sm103 = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=4, gpus=(sm103,) * 4)
    p_csf = replace(
        RECIPE.parameters,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    with pytest.raises(UsageError, match="SM120/121"):
        p_csf.validate(ctx_sm103)

    # load_routed_experts fails closed when prepare_b12x=False or on SM103.
    loader = object.__new__(m5_weights.Mistral5WeightLoader)
    loader.config = _synthetic_flash_cfg()
    loader.shard = TensorParallelShard(0, 2)
    loader.device = torch.device("cpu")
    loader._require_open = lambda: None
    loader.expert_scale_compression = "csf"
    with pytest.raises(ValueError, match="prepare_b12x"):
        loader.load_routed_experts("layers.5", expert_ids=[0], prepare_b12x=False)

    monkeypatch.setattr("hyperflare_recipes.components.sm103.is_sm103", lambda _d: True)
    with pytest.raises(ValueError, match="SM103"):
        loader.load_routed_experts("layers.5", expert_ids=[0], prepare_b12x=True)

    # Mistral5Weights.load fails closed on prepare_b12x_moe=False and tiered_packer.
    with pytest.raises(ValueError, match="prepare_b12x_moe"):
        m5_weights.Mistral5Weights.load(
            None,
            torch.device("cpu"),
            shard=TensorParallelShard(0, 2),
            prepare_b12x_moe=False,
            expert_scale_compression="csf",
        )
    with pytest.raises(ValueError, match="tiered_packer"):
        m5_weights.Mistral5Weights.load(
            None,
            torch.device("cpu"),
            shard=TensorParallelShard(0, 2),
            tiered_packer=object(),
            expert_scale_compression="csf",
        )


def test_mistral5_weight_loader_init_csf_and_direct_tiered_packer_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise Mistral5WeightLoader.__init__ directly with expert_scale_compression='csf'."""
    manifest = SimpleNamespace(
        config=SimpleNamespace(
            validate_shard=lambda _shard: None,
            moe=SimpleNamespace(shared_intermediate_dim=0),
            mtp=None,
        )
    )
    loader = m5_weights.Mistral5WeightLoader(
        manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 2),
        expert_scale_compression="csf",
    )
    assert loader.expert_scale_compression == "csf"
    with pytest.raises(ValueError, match="expert_scale_compression"):
        m5_weights.Mistral5WeightLoader(
            manifest,
            torch.device("cpu"),
            shard=TensorParallelShard(0, 2),
            expert_scale_compression="invalid",
        )
    monkeypatch.setattr(loader, "load_dense_ffn", lambda *_a, **_kw: None)
    with pytest.raises(ValueError, match="tiered_packer"):
        loader.load_latent_moe(
            "layers.5",
            expert_ids=[0],
            prepare_b12x=True,
            tiered_packer=object(),
            moe_layer_idx=0,
            with_wide_residual=False,
            with_shortcut=False,
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((12, 0), (12, 1)),
    reason="SM120/SM121 CUDA test for Mistral 5 CSF CoreStorage.transient() and scratch poisoning",
)
def test_mistral5_csf_core_storage_transient_and_poisoned_scratch_cuda() -> None:
    """Verify strict CoreStorage.transient() exit, native-vs-CSF parity, and scratch poisoning."""
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall
    from hyperflare_recipes.components.weights import transient_storage_context
    from ignition.preparation.core_storage import CoreStorage

    device = torch.device("cuda", 0)
    e, latent, inter, top_k, num_tokens = 16, 1536, 512, 4, 16
    torch.manual_seed(638)

    class _FakeSession:
        def flush(self) -> None:
            pass

    shard = TensorParallelShard(0, 2)
    sources = {}
    for exp in range(e):
        ep = f"layers.5.experts.{exp}"
        sources[f"{ep}.w1.weight"] = torch.randint(0, 256, (inter, latent // 2), dtype=torch.uint8)
        sources[f"{ep}.w1.weight_scale"] = torch.randint(115, 123, (inter, latent // 32), dtype=torch.uint8)
        sources[f"{ep}.w2.weight"] = torch.randint(0, 256, (latent, inter // 2), dtype=torch.uint8)
        sources[f"{ep}.w2.weight_scale"] = torch.randint(115, 123, (latent, inter // 32), dtype=torch.uint8)

    cfg = _synthetic_flash_cfg(num_experts=e, expert_latent_dim=latent, expert_hidden_dim=inter)

    def _load(encoding: str | None, core_storage: CoreStorage):
        loader = object.__new__(m5_weights.Mistral5WeightLoader)
        loader.config = cfg
        loader.shard = shard
        loader.device = device
        loader._session = _FakeSession()
        loader._open = True
        loader._copy = lambda dst, src, numeric=True: dst.copy_(src.to(dst.device))
        loader._require_open = lambda: None
        loader.expert_scale_compression = encoding
        loader._expert_scale_scratch = None
        loader._sources = sources
        with transient_storage_context(core_storage):
            experts = loader.load_routed_experts("layers.5", prepare_b12x=True, temporary=False)
        return experts, loader._expert_scale_scratch

    with CoreStorage(device=0) as core_storage:
        native_experts, _ = _load(None, core_storage)
        csf_experts, scratch = _load("csf", core_storage)
        assert scratch is not None
        # Poison shared disposable scratch with 0xFF before replay to prove CSF
        # expansion overwrites every consumed byte.
        scratch[0].fill_(0xFF)
        scratch[1].fill_(0xFF)

        x = torch.randn(num_tokens, latent, dtype=torch.bfloat16, device=device)
        logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
        vals, ids = torch.topk(logits, top_k, dim=-1)
        weights = torch.softmax(vals, dim=-1).float()
        ids = ids.to(torch.int32)

        def _exec(experts):
            out = torch.empty(num_tokens, latent, dtype=torch.bfloat16, device=device)
            plan = moe.plan_execution(
                experts=experts,
                capacity=moe.ExecutionCapacity(max_tokens=num_tokens, top_k=top_k),
                routing=moe.RoutingSpec(deterministic_output=True),
            )

            def primer(state):
                sc = tuple(
                    torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                    for spec in state.scratch.scratch_specs()
                )
                bd = state.bind(
                    a=x,
                    experts=experts,
                    topk_ids=ids,
                    topk_weights=weights,
                    output=out,
                    scratch=sc,
                    input_scales_static=True,
                )
                return PreparedCall(run=lambda: state.run(bd), owners=(sc, bd))

            with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
                session.prepare((plan.request(name=f"csf638-{id(experts)}", prepare_call=primer),))
                run_sc = tuple(
                    torch.empty(spec.shape, dtype=spec.dtype, device=device)
                    for spec in plan.scratch_specs()
                )
                session.freeze()
                bd = moe.bind(
                    plan,
                    a=x,
                    topk_ids=ids,
                    topk_weights=weights,
                    output=out,
                    scratch=run_sc,
                    input_scales_static=True,
                )
                moe.run(binding=bd)
                torch.cuda.synchronize()
            return out.clone()

        ref = _exec(native_experts)
        cand = _exec(csf_experts)
        assert torch.isfinite(ref).all() and torch.isfinite(cand).all()
        diff = (cand.float() - ref.float()).abs()
        assert diff.max().item() == 0.0 or (
            diff.norm().item() / ref.float().norm().clamp_min(1e-12).item() <= 1e-2
        )
