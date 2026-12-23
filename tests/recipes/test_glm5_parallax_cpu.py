# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU contract tests for GLM-5 / GLM-5.3 1-GPU GB300 SM103 Parallax."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from functools import partial
import gc
import inspect
import json
import struct
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components import dflash2, moe_sm103, sm103_nvfp4_csf_moe as csf_moe, three_tier_moe
from hyperflare_recipes.components.dflash2 import DraftAttention
from hyperflare_recipes.components.fp8_indexer import (
    PreparedFP8Indexer,
    PreparedGlmDsaFP8Indexer,
    PreparedSparseIndexer,
    build_glm_dsa_indexer_schedule,
    norm_rope_and_write_fp8_index_keys,
    rope_index_queries,
)
from hyperflare_recipes.components.glm_nsa_mla_sm103 import (
    apply_interleaved_rope_reference,
    compute_glm_dsa_inv_freq,
)
from hyperflare_recipes.components.handle_registry import WeakHandleRegistry
from hyperflare_recipes.components.kuiper_megamoe import glm53_megamoe as mega_mod
from hyperflare_recipes.components.sm103_dflash2 import (
    Sm103DraftAttention,
    sm103_dflash2_gqa,
)
from hyperflare_recipes.components.sm103_expert_mover import (
    LAYER_DESC_BYTES,
    PREDICTOR_STATE_BYTES,
    QUEUE_HEADER_BYTES,
    SCALAR_SWAP_DESC_BYTES,
    MoverHbmPlaneAdapter,
    PredictorConfig,
    adapt_mover_hbm_weights,
    pack_layer_mover_desc,
    pack_predictor_layer_state,
    pack_scalar_swap_desc,
    register_mover_binding,
    release_mover_binding,
    resolve_mover_binding,
)
from hyperflare_recipes.components.three_tier_moe import (
    DEFAULT_TP1_PARALLAX_COUNTS,
    PARALLAX_BODY_ARENA_BYTES,
    LayerTierPlacement,
    ParallaxPrefillStager,
    build_sparse_host_row_mapping,
    create_kuiper_mega_runtime,
    kuiper_mega_enabled,
    kuiper_mega_zero_ranges,
    parallax_prefill_stager_bytes,
    parallax_prefill_stager_rows,
    resolve_tier_placement,
)
from hyperflare_recipes.recipes import recipes
from hyperflare_recipes.recipes.glm5.attention import token_slots_from_pages
from hyperflare_recipes.recipes.glm5.config import Glm5Config
from hyperflare_recipes.recipes.glm5.frontend import ASSETS as GLM5_ASSETS, chat_template_asset
from hyperflare_recipes.recipes.glm5.recipe import (
    RECIPE as GLM5_RECIPE,
    Glm5Parameters,
    _exact_page_bytes,
    _exact_state_row_bytes,
)
from ignition.errors import UsageError
from ignition.parameters import ParameterContext


def test_glm5_recipe_registered_tp1_parallax():
    all_recipes = recipes()
    names = [r.name for r in all_recipes]
    assert "glm5" in names
    # glm5 is appended after existing recipes so CLI supported-model prefixes stay stable.
    assert names.index("glm53") < names.index("glm5")
    assert set(GLM5_RECIPE.ranks) == {1}
    assert set(GLM5_RECIPE.plain_ranks) == {1}
    assert GLM5_RECIPE.served_model_name == "GLM-5.3"
    ckpt = GLM5_RECIPE.checkpoints[0]
    assert ckpt.alias == "glm-5.3-nvfp4"
    assert ckpt.revision == "db7d7d4f8803dc8599d4e97574bb43f8a7f8a333"
    assert ckpt.stored_bytes == 464_823_042_096

    assert kuiper_mega_enabled(1, enabled=True) is True
    assert kuiper_mega_enabled(1, enabled=False) is False
    assert kuiper_mega_enabled(2, enabled=True) is False


def test_glm5_dsa_indexer_schedule_kv_accounting():
    sched = build_glm_dsa_indexer_schedule({}, include_mtp=True, index_share_for_mtp_iteration=True)
    assert sched.num_target_layers == 78
    assert sched.num_mla_caches == 79
    assert len(sched.full_target_layers) == 21
    assert sched.full_target_layers == (0, *range(1, 78, 4))
    assert sched.num_index_caches == 21
    assert sched.kv_bytes_per_token == 79 * 656 + 21 * 132
    assert _exact_page_bytes(mtp=True, index_share_mtp=True) == 64 * sched.kv_bytes_per_token

    sched_no_share = build_glm_dsa_indexer_schedule({}, include_mtp=True, index_share_for_mtp_iteration=False)
    assert sched_no_share.num_index_caches == 22
    assert _exact_page_bytes(mtp=True, index_share_mtp=False) == 64 * sched_no_share.kv_bytes_per_token

    assert _exact_page_bytes(mtp=False, index_share_mtp=True) == 64 * (78 * 656 + 21 * 132)
    assert _exact_state_row_bytes(mtp=True, index_share_mtp=True, dflash2=False) > 0
    assert _exact_state_row_bytes(mtp=True, index_share_mtp=True, dflash2=True) > _exact_state_row_bytes(
        mtp=False, index_share_mtp=True, dflash2=False
    )


def test_glm5_parameters_default_tp1_parallax_and_validation():
    params = GLM5_RECIPE.parameters
    assert isinstance(params, Glm5Parameters)
    assert not hasattr(params, "asymmetric_primary")
    assert params.mega_moe is True
    assert params.mega_lane_clusters == 4
    assert params.mega_steal is False

    # Omitting --tier-placement-json enables TP1 Parallax dynamic mover by default.
    placement = params._resolved_placement()
    assert (placement.max_tier1_experts, placement.max_tier2_experts, placement.max_tier3_experts) == (
        DEFAULT_TP1_PARALLAX_COUNTS
    )
    assert placement.dynamic_mover.enabled is True
    assert placement.dynamic_mover.movable_slots == 32
    assert placement.dynamic_mover.spare_slots == 1
    assert placement.dynamic_mover.resolved_max_score_multiplier(is_tp1_parallax=True) == 0

    ctx = ParameterContext(world_size=1)
    params.validate(ctx)

    with pytest.raises(UsageError, match="world_size=1"):
        params.validate(ParameterContext(world_size=2))

    bad_tier2 = Glm5Parameters(tier_placement_json=json.dumps({"default": {"counts": [128, 32, 96]}}))
    with pytest.raises(UsageError, match="Tier-2"):
        bad_tier2.validate(ctx)

    bad_lanes = Glm5Parameters(mega_lane_clusters=0)
    with pytest.raises(UsageError, match="--mega-lane-clusters"):
        bad_lanes.validate(ctx)

    # Pin absolute _estimate_hbm_bytes totals alongside adjust_weights_bytes so constant drift cannot self-cancel.
    base_bytes = GLM5_RECIPE.checkpoints[0].device_bytes
    assert base_bytes == 256_151_771_392
    assert (
        params._estimate_hbm_bytes(
            placement, online_mxfp8=False, is_dflash2=False, is_legacy_mtp=True, mega_moe=True
        )
        == 256_151_771_392
    )
    assert (
        params._estimate_hbm_bytes(
            placement, online_mxfp8=False, is_dflash2=False, is_legacy_mtp=True, mega_moe=False
        )
        == 256_371_972_352
    )
    assert params.adjust_weights_bytes(base_bytes, ctx) == base_bytes
    no_mega = Glm5Parameters(speculation=params.speculation, mega_moe=False)
    assert no_mega.adjust_weights_bytes(base_bytes, ctx) == base_bytes + ((256 - 46) << 20)

    # Status labels distinguish 134/122 legacy MTP from 130/126 DFlash2 default placement.
    from dataclasses import replace as _replace
    from ignition import planning
    from ignition.errors import CapacityError

    status_ctx = ParameterContext(recipe=GLM5_RECIPE, checkpoint=GLM5_RECIPE.checkpoints[0], root=params, defaults=params)
    assert "TP1 Parallax (134 HBM / 122 Grace)" in params.status_parts(status_ctx)
    dflash_status_params = _replace(
        params,
        speculation=_replace(params.speculation, method="dflash2", packed_verification=True, graph_budget=64),
    )
    assert "TP1 Parallax (130 HBM / 126 Grace)" in dflash_status_params.status_parts(
        _replace(status_ctx, root=dflash_status_params)
    )
    assert (
        dflash_status_params._estimate_hbm_bytes(
            dflash_status_params._resolved_placement(),
            online_mxfp8=False,
            is_dflash2=True,
            is_legacy_mtp=False,
            mega_moe=True,
        )
        == 251_625_577_344
    )

    # On a 256 GiB GB300 (249.9 GiB free), --no-mega-moe at default 134/122 caps legacy MTP at C=15.
    gb300 = planning.Gpu(0, "NVIDIA GB300", "GPU-0000", 256703 << 20, int(249.9 * (1 << 30)), (10, 3))
    no_mega_c16 = _replace(params, mega_moe=False, max_concurrency=16)
    with pytest.raises(CapacityError):
        planning.plan(GLM5_RECIPE, GLM5_RECIPE.checkpoints[0], (gb300,), selected=(0,), parameters=no_mega_c16, reserve_bytes=0)
    no_mega_c15 = _replace(params, mega_moe=False, max_concurrency=15)
    plan_c15 = planning.plan(GLM5_RECIPE, GLM5_RECIPE.checkpoints[0], (gb300,), selected=(0,), parameters=no_mega_c15, reserve_bytes=0)
    assert plan_c15.concurrency == 15


def test_sm103_mover_layer_desc_and_scalar_swap_abi():
    assert LAYER_DESC_BYTES == 192
    assert QUEUE_HEADER_BYTES == 270784
    assert PREDICTOR_STATE_BYTES == 128
    assert SCALAR_SWAP_DESC_BYTES == 48

    sdesc = pack_scalar_swap_desc(
        host_scalars_ptr=0x1000,
        hbm_output1_scale_ptr=0x2000,
        hbm_output1_gate_scale_ptr=0x3000,
        hbm_output2_scale_ptr=0x4000,
        hbm_gate_alpha_ptr=0x5000,
    )
    assert len(sdesc) == SCALAR_SWAP_DESC_BYTES

    ldesc = pack_layer_mover_desc(
        host_plane_ptrs=(0x10, 0x20, 0x30, 0x40),
        hbm_plane_ptrs=(0x50, 0x60, 0x70, 0x80),
        plane_row_bytes=(16, 16, 16, 16),
        live_slot_map_ptr=0x90,
        slot_owner_ptr=0xA0,
        layer_epoch_ptr=0xB0,
        num_experts=256,
        num_hbm_slots=135,
        num_host_experts=154,
        scalar_swap_desc_ptr=0xDEAD0000,
    )
    assert len(ldesc) == LAYER_DESC_BYTES
    assert struct.unpack_from("<Q", ldesc, 184)[0] == 0xDEAD0000

    pstate = pack_predictor_layer_state(
        scores_ptr=0x100,
        last_seen_ptr=0x200,
        born_ptr=0x300,
        cooldown_ptr=0x400,
        init_clock=64,
        layer_idx=0,
        config=PredictorConfig(max_score_multiplier=0),
        num_host_experts=154,
    )
    assert len(pstate) == PREDICTOR_STATE_BYTES
    assert struct.unpack_from("<I", pstate, 76)[0] == 0

    # Explicit HBM weight adapter rejects unknown types deterministically and adapts TRT-LLM bundles.
    t = torch.empty((1,), dtype=torch.uint8)
    s = torch.empty((1,), dtype=torch.float32)
    trtllm_bundle = SimpleNamespace(
        w13=t,
        w13_scale=t,
        w2=t,
        w2_scale=t,
        output1_scale=s,
        output1_gate_scale=s,
        output2_scale=s,
        gate_alpha=s,
    )
    adapted = adapt_mover_hbm_weights(trtllm_bundle)
    assert isinstance(adapted, MoverHbmPlaneAdapter)
    assert len(adapted.planes) == 4
    assert adapted.scalar_tensors is not None and len(adapted.scalar_tensors) == 4
    with pytest.raises(TypeError, match="unsupported HBM weights type"):
        adapt_mover_hbm_weights(object())


def test_weak_handle_registry_and_mover_refcount():
    class _Dummy:
        pass

    reg: WeakHandleRegistry[_Dummy] = WeakHandleRegistry("dummy")
    obj = _Dummy()
    h1 = reg.register(obj, deduplicate=True)
    h2 = reg.register(obj, deduplicate=True)
    assert h1 == h2
    assert reg.resolve(h1) is obj
    reg.release(h1)
    assert reg.resolve(h1) is obj
    reg.release(h2)
    assert reg.get(h1) is None
    with pytest.raises(RuntimeError, match="unknown dummy handle"):
        reg.resolve(h1)

    # GC also clears unleased weak entries and their deduplicated _leases automatically (no leak).
    ephemeral = _Dummy()
    h3 = reg.register(ephemeral, deduplicate=True)
    assert reg.get(h3) is ephemeral
    assert h3 in reg._leases
    del ephemeral
    gc.collect()
    assert reg.get(h3) is None
    assert h3 not in reg._leases

    # Releasing a non-deduplicated or already-released handle is a safe no-op and never evicts unleased entries.
    plain_obj = _Dummy()
    h_plain = reg.register(plain_obj)
    reg.release(h_plain)
    assert reg.resolve(h_plain) is plain_obj
    reg.release(h1)

    # Public rebind() updates explicit handles without mutating private _entries directly.
    target_a, target_b = _Dummy(), _Dummy()
    assert reg.rebind(99, target_a) == 99
    assert reg.resolve(99) is target_a
    assert reg.rebind(99, target_b) == 99
    assert reg.resolve(99) is target_b

    # Shared cached mover bindings stay registered until every runtime owner releases its lease.
    binding = _Dummy()
    bh1 = register_mover_binding(binding)
    bh2 = register_mover_binding(binding)
    assert bh1 == bh2
    assert resolve_mover_binding(bh1) is binding
    release_mover_binding(bh1)
    assert resolve_mover_binding(bh1) is binding
    release_mover_binding(bh2)
    with pytest.raises(RuntimeError, match="unknown SM103 mover binding handle"):
        resolve_mover_binding(bh1)


def test_fp8_indexer_default_selector_and_dflash2_public_interface():
    # Shared PreparedFP8Indexer must default to PreparedSparseIndexer (never silently divert SM103 callers).
    init_sig = inspect.signature(PreparedFP8Indexer.__init__)
    assert init_sig.parameters["selector_cls"].default is PreparedSparseIndexer

    # DraftAttention and Sm103DraftAttention expose explicit public capability attributes and signatures
    # without private capability-sniffing attributes or retained ScratchArena views.
    for cls in (DraftAttention, Sm103DraftAttention):
        assert cls.accepts_shared_inverse is True
        assert cls.accepts_rotary_cos_sin is True
        assert "inverse" in inspect.signature(cls.__init__).parameters
        assert "rotary_cos_sin" in inspect.signature(cls.__call__).parameters
        assert "rotary_cos_sin" in inspect.signature(cls.project).parameters
        assert not hasattr(cls, "_accepts_shared_inverse")
        assert not hasattr(cls, "_accepts_rotary_cos_sin")
    assert not hasattr(Sm103DraftAttention, "_bind_gqa_scratch")


def test_dflash2_prepared_draft_preserves_non_gqa_kimi31_attention_factory(monkeypatch):
    """Regression test for Blocker #1: non-GQA attention_factory (kimi31 shape) needs no .attention/.inverse."""
    from hyperflare_recipes.components.parallel import TensorParallelShard

    batch, block, hidden, vocab = 1, 4, 32, 64
    tokens = batch * block
    # Kimi31 DFlash2Config intentionally has NO `.attention` attribute.
    draft_cfg = SimpleNamespace(
        block_size=block,
        text=dict(
            hidden_size=hidden,
            intermediate_size=64,
            vocab_size=vocab,
            rms_norm_eps=1e-6,
            dflash_config=dict(conv_kernel_size=2, conv_group_size=16, selector_top_k=8),
        ),
    )
    shard = TensorParallelShard(0, 1)
    scratch = SimpleNamespace(
        tokens=tokens,
        block_size=block,
        vocabulary_size=vocab,
        local_vocabulary_size=vocab,
        hidden_size=hidden,
        logit_shape=(tokens, vocab),
    )
    templates = SimpleNamespace(
        local_embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        normalized=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        convolution={"before": torch.zeros((tokens, hidden), dtype=torch.bfloat16)},
        mlp=SimpleNamespace(
            gate_up=torch.zeros((tokens, 128), dtype=torch.bfloat16),
            intermediate=torch.zeros((tokens, 64), dtype=torch.bfloat16),
            output=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        ),
        output=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        local_logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16),
        gathered_logits=torch.zeros((tokens, vocab), dtype=torch.bfloat16),
    )
    layer0 = SimpleNamespace(
        input_norm=torch.ones(hidden, dtype=torch.bfloat16),
        post_attention_norm=torch.ones(hidden, dtype=torch.bfloat16),
        attention_conv=object(),
        mlp_conv=object(),
        mlp=object(),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=draft_cfg),
        shard=shard,
        draft=SimpleNamespace(layers=(layer0,), norm=torch.ones(hidden, dtype=torch.bfloat16), selector=None),
    )
    metadata = SimpleNamespace(
        starts=torch.zeros(batch, dtype=torch.int64),
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        live_counts=torch.tensor([tokens, batch], dtype=torch.int32),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
    )

    attn_calls = []

    class _KimiLikeMlaAttention:
        """Accepts neither `inverse=` in __init__ nor `rotary_cos_sin=` in __call__, with no `.inverse` attr."""

        def __init__(self, index, layer_w, source, config, shard_in, scratch_in, meta, pool, *,
                     runtime, coordinator, session, name, workspace, latent_runtime):
            self.latent_runtime = latent_runtime

        def __call__(self, source, metadata):
            attn_calls.append(tuple(source.shape))
            return source

    class _FakeIdentityOp:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def prepare(self, x):
            return x, None

        def finish(self, x, _coeff):
            return x

        def can_fuse_residual_norm(self, *args, **kwargs):
            return False

        def __call__(self, x, *args, **kwargs):
            return x

    class _FakeEmbed(_FakeIdentityOp):
        def __call__(self, token_ids, num_rows=None):
            return torch.ones((token_ids.shape[0], hidden), dtype=torch.bfloat16)

    class _FakeHead(_FakeIdentityOp):
        def __call__(self, x):
            return torch.zeros((x.shape[0], vocab), dtype=torch.bfloat16)

    class _FakeSelector(_FakeIdentityOp):
        def prepare_features(self, hidden_in):
            return hidden_in

    monkeypatch.setattr(dflash2, "PreparedShardedEmbedding", _FakeEmbed)
    monkeypatch.setattr(dflash2, "PreparedGroupedConvolution", _FakeIdentityOp)
    monkeypatch.setattr(dflash2, "PreparedMLP", _FakeIdentityOp)
    monkeypatch.setattr(dflash2, "PreparedAllReduce", _FakeIdentityOp)
    monkeypatch.setattr(dflash2, "PreparedVocabularyProjection", _FakeHead)
    monkeypatch.setattr(dflash2, "PreparedCandidateSelector", _FakeSelector)

    draft = dflash2.PreparedDraft(
        weights,
        scratch,
        metadata,
        pool=None,
        runtime=None,
        vocabulary_runtime=None,
        embedding_runtime=None,
        coordinator=None,
        session=None,
        name="kimi31_compat",
        workspace=None,
        embedding=torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        head=torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        output_multiplier=1.0,
        final_logit_softcapping=None,
        attention_factory=partial(_KimiLikeMlaAttention, latent_runtime="ok"),
        templates=templates,
    )
    logits, selector_features, aux = draft(metadata)
    assert attn_calls == [(tokens, hidden)]
    assert logits.shape == (tokens, vocab)
    assert selector_features.shape == (batch, block, hidden)
    assert aux["head_hidden"].shape == (batch, block, hidden)


def test_fp8_indexer_rope_non_aliasing_and_write_keys_only():
    """Verify Blocker #4 non-aliasing guards + CPU RoPE math and Should-Fix #3 write_keys_only."""
    torch.manual_seed(11)
    rows = 4
    inv_freq = compute_glm_dsa_inv_freq(device="cpu")
    positions = torch.tensor([0, 7, -1, 128], dtype=torch.int32)
    q = torch.randn((rows, 32, 128), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="in-place aliasing"):
        rope_index_queries(q, positions, inv_freq, out=q)

    q_out = torch.empty_like(q)
    rot_q = rope_index_queries(q, positions, inv_freq, out=q_out)
    assert rot_q is q_out
    ref_q_head = apply_interleaved_rope_reference(q[:, :, :64], positions, inv_freq)
    torch.testing.assert_close(rot_q[:, :, :64], ref_q_head, rtol=0, atol=0)
    torch.testing.assert_close(rot_q[:, :, 64:], q[:, :, 64:], rtol=0, atol=0)
    assert (rot_q[2, :, :64] == 0).all()

    raw_k = torch.randn((rows, 128), dtype=torch.bfloat16)
    w = torch.ones((128,), dtype=torch.bfloat16)
    b = torch.zeros((128,), dtype=torch.bfloat16)
    slots = torch.tensor([0, 5, -1, 65], dtype=torch.int64)
    cache = torch.zeros((2, 64 * 132), dtype=torch.uint8)

    with pytest.raises(ValueError, match="in-place aliasing"):
        norm_rope_and_write_fp8_index_keys(raw_k, w, b, 1e-6, positions, inv_freq, slots, cache, out=raw_k)

    k_out = torch.empty_like(raw_k)
    res_k = norm_rope_and_write_fp8_index_keys(raw_k, w, b, 1e-6, positions, inv_freq, slots, cache, out=k_out)
    assert res_k is k_out
    normed = torch.nn.functional.layer_norm(raw_k.float(), (128,), w.float(), b.float(), eps=1e-6).to(torch.bfloat16)
    ref_k = torch.cat((apply_interleaved_rope_reference(normed[:, :64], positions, inv_freq), normed[:, 64:]), dim=-1)
    torch.testing.assert_close(res_k, ref_k, rtol=0, atol=0)

    # PreparedGlmDsaFP8Indexer.write_keys_only skips query projections and top-k selectors completely.
    idx = PreparedGlmDsaFP8Indexer.__new__(PreparedGlmDsaFP8Indexer)
    wk_calls = []

    def _fail(*_a, **_kw):
        raise AssertionError("write_keys_only must not invoke query projections or selectors")

    idx.wk = lambda src: (wk_calls.append(src.shape), raw_k)[1]
    idx.wq_b = _fail
    idx.weights_proj = _fail
    idx.selectors = (_fail,)
    idx.k_norm_weight = w
    idx.k_norm_bias = b
    idx.eps = 1e-6
    idx.inv_freq = inv_freq
    idx.attention_scaling = 1.0
    idx.cache = torch.zeros_like(cache)
    idx.write_keys_only(torch.zeros((rows, 16), dtype=torch.bfloat16), positions, slots)
    assert wk_calls == [(rows, 16)]
    torch.testing.assert_close(idx.cache, cache, rtol=0, atol=0)


def test_glm5_bootstrap_scopes_strict_transient_around_load_and_tune(tmp_path: Path, monkeypatch):
    """glm5 bootstrap enters strict CoreStorage.transient() only around weight load and session.tune()."""
    from hyperflare_recipes.recipes.glm5 import bootstrap as glm5_bootstrap
    from hyperflare_recipes.recipes.glm5.config import Glm5Config

    class _StopAfterTune(RuntimeError):
        pass

    events: list[tuple[str, object]] = []

    class _RecordingStorage:
        def __init__(self):
            self.calls: list[bool] = []
            self.depth = 0
            self.host_allocate = lambda *a, **kw: SimpleNamespace(device_view=torch.zeros((1,), dtype=torch.uint8))

        @contextmanager
        def transient(self, *, allow_pinned: bool = False):
            self.calls.append(allow_pinned)
            self.depth += 1
            events.append(("enter_transient", allow_pinned))
            try:
                yield
            finally:
                self.depth -= 1
                events.append(("exit_transient", allow_pinned))

    cfg = Glm5Config.from_dict(
        {
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "num_hidden_layers": 4,
            "first_k_dense_replace": 3,
            "num_nextn_predict_layers": 0,
        }
    )
    placement_json = json.dumps({
        "default": {"counts": [256, 0, 0]},
        "dynamic_mover": {"enabled": False},
    })
    prep_cfg = glm5_bootstrap.PreparationConfig(
        parameters=Glm5Parameters(
            max_concurrency=1,
            prefill_chunk=64,
            speculation=None,
            tier_placement_json=placement_json,
        ),
        devices=(0,),
        context=256,
        pages=4,
        chat_template={"text": "", "sha256": "0" * 64},
    )
    with pytest.raises(ValueError, match="256-aligned"):
        glm5_bootstrap.PreparationConfig(
            parameters=Glm5Parameters(
                max_concurrency=1,
                prefill_chunk=64,
                speculation=None,
                tier_placement_json=placement_json,
            ),
            devices=(0,),
            context=128,
            pages=4,
            chat_template={"text": "", "sha256": "0" * 64},
        )

    storage = _RecordingStorage()

    class _FakeSession:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def register_scratch(self, _arena):
            pass

        def register_benchmark_resource(self, *a, **kw):
            pass

        def tune(self, **kw):
            events.append(("tune", storage.depth))
            raise _StopAfterTune()

    class _FakeArena:
        nbytes = 0

        def __init__(self, *a, **kw):
            pass

        def release_preparation(self):
            pass

    class _FakeDecoder:
        def __init__(self, *a, **kw):
            pass

        def export_zero_ranges(self):
            return ()

    class _FakePool:
        backing = torch.zeros((1,), dtype=torch.uint8)
        memory_capacity = torch.zeros((2,), dtype=torch.int64)
        page_bytes = 64

        @classmethod
        def allocate(cls, *a, **kw):
            events.append(("allocate_state", storage.depth))
            return cls()

        def clear_for_preparation(self):
            pass

        def trailing_pages(self):
            return ()

    class _FakeState:
        @classmethod
        def allocate(cls, *a, **kw):
            return SimpleNamespace(
                __dataclass_fields__={},
                buffers=lambda: {},
                requests=None,
                grammar_mask=torch.zeros((1,), dtype=torch.int32),
                page_tables=torch.zeros((1, 2), dtype=torch.int32),
                nbytes=0,
            )

    orig_zeros = torch.zeros

    def _fake_load(*a, **kw):
        events.append(("load_weights", storage.depth))
        return SimpleNamespace(
            layers=(), mtp=None, draft=None, head=orig_zeros((1, 1)), allocated_bytes=0
        )

    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "mem_get_info", lambda _d: (1 << 34, 1 << 35))
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        glm5_bootstrap.torch,
        "zeros",
        lambda *a, **kw: orig_zeros(*a, dtype=kw.get("dtype", torch.float32)),
    )
    monkeypatch.setattr(
        glm5_bootstrap,
        "inspect_indexed_checkpoint",
        lambda _p: SimpleNamespace(metadata_path=tmp_path, shards=()),
    )
    monkeypatch.setattr(Glm5Config, "load", classmethod(lambda cls, _p: cfg))
    monkeypatch.setattr(glm5_bootstrap, "load_rank0_weights", _fake_load)
    monkeypatch.setattr(glm5_bootstrap, "ContinuationPool", _FakePool)
    monkeypatch.setattr(glm5_bootstrap, "DeviceRequestState", _FakeState)
    monkeypatch.setattr(glm5_bootstrap, "BatchInputs", _FakeState)
    monkeypatch.setattr(glm5_bootstrap, "AdmissionBuffers", _FakeState)
    monkeypatch.setattr(glm5_bootstrap, "StateCommands", _FakeState)
    monkeypatch.setattr(glm5_bootstrap, "CompletionOutputs", _FakeState)
    monkeypatch.setattr(glm5_bootstrap, "Metadata", _FakeState)
    monkeypatch.setattr(glm5_bootstrap, "PreparedBatch", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap, "build_rotary_inv_freq", lambda _c, _d: torch.ones((32,), dtype=torch.float32))
    monkeypatch.setattr(glm5_bootstrap, "RecordedPreparationSession", _FakeSession)
    monkeypatch.setattr(glm5_bootstrap, "ScratchArena", _FakeArena)
    monkeypatch.setattr(glm5_bootstrap, "Glm5Scratch", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(rows=lambda *x: None)))
    monkeypatch.setattr(glm5_bootstrap, "PreparedGlm5Decoder", _FakeDecoder)
    monkeypatch.setattr(glm5_bootstrap, "PreparedGeneration", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap, "PreparedScoredPrefill", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap, "PreparedResume", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap, "PreparedMaintenance", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap, "PromptScoring", SimpleNamespace(allocate=lambda *a, **kw: None))
    monkeypatch.setattr(glm5_bootstrap, "release_unused", lambda: None)

    with pytest.raises(_StopAfterTune):
        glm5_bootstrap.prepare_rank(tmp_path, prep_cfg, rank=0, group=None, progress=None, core_storage=storage)
    assert storage.depth == 0
    assert storage.calls == [False, False]
    assert events == [
        ("enter_transient", False),
        ("load_weights", 1),
        ("exit_transient", False),
        ("allocate_state", 0),
        ("enter_transient", False),
        ("tune", 1),
        ("exit_transient", False),
    ]


def test_parallax_prefill_stager_register_layer_bounds():
    stager = ParallaxPrefillStager.__new__(ParallaxPrefillStager)
    stager.max_staged_rows = 126
    stager.max_host_experts = 154
    stager.max_r0_experts = 256
    stager.layers = {}

    good_t3 = SimpleNamespace(grace_preformatted_trtllm=True, trtllm=object())
    good_dyn = SimpleNamespace(max_cold=122, num_host_experts=154, num_r0_experts=256)
    stager.register_layer(3, good_t3, good_dyn)
    assert stager.layers[3] == (good_t3, good_dyn)

    with pytest.raises(ValueError, match="preformatted TrtllmNvfp4Experts"):
        stager.register_layer(4, SimpleNamespace(grace_preformatted_trtllm=False, trtllm=None), good_dyn)
    with pytest.raises(ValueError, match="max_staged_rows"):
        stager.register_layer(5, good_t3, SimpleNamespace(max_cold=127, num_host_experts=154, num_r0_experts=256))
    with pytest.raises(ValueError, match="max_host_experts"):
        stager.register_layer(6, good_t3, SimpleNamespace(max_cold=122, num_host_experts=155, num_r0_experts=256))
    with pytest.raises(ValueError, match="max_r0_experts"):
        stager.register_layer(7, good_t3, SimpleNamespace(max_cold=122, num_host_experts=154, num_r0_experts=257))


def test_token_slots_from_pages_rejects_negative_and_oob_positions():
    # 2 page columns * 64 tokens/page = valid logical positions [0, 128).
    page_table = torch.tensor(
        [
            [5, 9],
            [5, 9],
            [5, 9],
            [5, 9],
            [5, 9],
            [5, 9],
        ],
        dtype=torch.int32,
    )
    positions = torch.tensor([-1, 0, 63, 64, 127, 128], dtype=torch.int32)
    slots = token_slots_from_pages(positions, page_table)
    assert slots.tolist() == [-1, 5 * 64 + 0, 5 * 64 + 63, 9 * 64 + 0, 9 * 64 + 63, -1]

    # Unmapped page entry (-1) also produces -1.
    unmapped = torch.tensor([[5, -1]], dtype=torch.int32)
    assert token_slots_from_pages(torch.tensor([70], dtype=torch.int32), unmapped).tolist() == [-1]


def test_build_sparse_host_row_mapping_invariants():
    layer_place = LayerTierPlacement(
        layer_idx=3,
        num_experts=256,
        tier1_hbm=tuple(range(134)),
        tier2_rtx=(),
        tier3_grace=tuple(range(134, 256)),
    )
    mapping = build_sparse_host_row_mapping(layer_place, movable_slots=32, spare_slots=1)
    assert mapping.pinned_count == 102
    assert mapping.movable_count == 32
    assert mapping.num_host_experts == 154
    assert mapping.num_r0_experts == 256
    assert mapping.num_hbm_slots == 135
    assert mapping.max_cold == 122
    assert sorted(mapping.global_to_r0) == list(range(256))
    # Movable experts [0..32) occupy HBM slots [102..134) and host rows [0..32).
    assert mapping.live_slot_map[:32] == tuple(range(102, 134))
    # Cold experts [32..154) start off-HBM (-1) and occupy host rows [32..154).
    assert all(slot == -1 for slot in mapping.live_slot_map[32:154])
    # Pinned experts [154..256) occupy HBM slots [0..102) and have no host row (-1).
    assert mapping.live_slot_map[154:] == tuple(range(102))
    assert all(row == -1 for row in mapping.r0_to_host_row[154:])
    # Spare slot 134 starts unowned.
    assert mapping.slot_owner[134] == -1


def test_parallax_placement_and_prefill_stager_budget(tmp_path: Path):
    placement_file = tmp_path / "parallax_134_0_122.json"
    placement_file.write_text(json.dumps({
        "default": {"counts": [134, 0, 122]},
        "dynamic_mover": {"enabled": True, "movable_slots": 32, "spare_slots": 1, "max_score_multiplier": 0},
    }))
    placement = resolve_tier_placement(placement_file, moe_layer_indices=tuple(range(3, 78)), num_experts=256)
    assert placement.max_tier2_experts == 0
    assert placement.max_tier3_experts == 122
    assert placement.max_host_experts == 154
    rows = parallax_prefill_stager_rows(122, 154, spare_slots=1)
    assert rows == 126
    assert parallax_prefill_stager_bytes(rows) < (3 << 30)
    assert PARALLAX_BODY_ARENA_BYTES > 0


def test_parallax_v2_138_0_118_codec_layout(tmp_path: Path):
    from hyperflare_recipes.recipes.glm5.contract import checkpoint_encoding
    from ignition.preparation import contract as c

    placement_file = tmp_path / "parallax_138_0_118.json"
    placement_file.write_text(json.dumps({
        "default": {"counts": [138, 0, 118]},
        "dynamic_mover": {"enabled": True, "movable_slots": 32, "spare_slots": 1, "max_score_multiplier": 0},
    }))
    placement = resolve_tier_placement(placement_file, moe_layer_indices=tuple(range(3, 78)), num_experts=256)
    assert placement.max_tier1_experts == 138
    assert placement.max_tier2_experts == 0
    assert placement.max_tier3_experts == 118
    assert placement.max_r0_experts == 256
    assert placement.max_tier1_experts + placement.dynamic_mover.spare_slots == 139
    assert placement.max_host_experts == 150
    assert parallax_prefill_stager_rows(118, 150, spare_slots=1) == 122

    assert checkpoint_encoding("cache.layer0.index_page", "torch.uint8", (64 * 132,)) == c.CodecEncoding.INDEX_132
    assert checkpoint_encoding("layer0.index_page", "torch.uint8", (64 * 132,)) == c.CodecEncoding.INDEX_132
    assert checkpoint_encoding("draft.index_page", "torch.uint8", (2 * 64 * 132,)) == c.CodecEncoding.INDEX_132
    assert checkpoint_encoding("cache.draft.index_page", "torch.uint8", (2 * 64 * 132,)) == c.CodecEncoding.INDEX_132
    assert checkpoint_encoding("draft.index_page", "torch.uint8", (100,)) == c.CodecEncoding.BYTES
    assert checkpoint_encoding("draft.index_page", "torch.uint8", (0,)) == c.CodecEncoding.BYTES
    assert checkpoint_encoding("draft0.key", "torch.float8_e4m3fn", (2048, 8, 128)) == c.CodecEncoding.FP8_PAGE_512
    assert checkpoint_encoding("draft5.value", "torch.float8_e4m3fn", (2048, 8, 128)) == c.CodecEncoding.FP8_PAGE_512
    assert checkpoint_encoding("last_hidden", "torch.bfloat16", (6144,)) == c.CodecEncoding.BFLOAT16
    assert checkpoint_encoding("layer0.latent_page", "torch.uint8", (64 * 656,)) == c.CodecEncoding.BYTES
    assert checkpoint_encoding("consumed_tokens", "torch.int64", (1,)) == c.CodecEncoding.BYTES


def test_glm5_frontend_template_patch_fail_closed(tmp_path: Path):
    patch_path = GLM5_ASSETS / "chat_template.patch.json"
    assert patch_path.is_file()
    patch = json.loads(patch_path.read_text())
    assert patch["source"]["repository"] == "AxionML/GLM-5.3-NVFP4"
    assert patch["source"]["revision"] == "db7d7d4f8803dc8599d4e97574bb43f8a7f8a333"
    assert len(patch["insertions"]) == 6

    # Unrecognized template bytes must fail loudly instead of regex-patching.
    (tmp_path / "chat_template.jinja").write_text("{% for m in messages %}{{ m.content }}{% endfor %}")
    with pytest.raises(ValueError):
        chat_template_asset(tmp_path)


def test_sm103_dflash2_gqa_reference_and_bounds():
    torch.manual_seed(0)
    window, num_heads, kv_heads, head_dim = 16, 8, 2, 16
    lengths = torch.tensor([3, 0], dtype=torch.int32)
    q_start = torch.tensor([0, 3], dtype=torch.int32)
    starts = torch.tensor([20, 4], dtype=torch.int32)  # wraps circular window=16 on row 0
    state_rows = torch.tensor([0, 1], dtype=torch.int32)
    query = torch.randn((4, num_heads, head_dim), dtype=torch.bfloat16)
    key = torch.randn((4, kv_heads, head_dim), dtype=torch.bfloat16)
    value = torch.randn((4, kv_heads, head_dim), dtype=torch.bfloat16)
    hist_k = torch.randn((2, window, kv_heads, head_dim), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    hist_v = torch.randn((2, window, kv_heads, head_dim), dtype=torch.bfloat16).to(torch.float8_e4m3fn)

    out = sm103_dflash2_gqa(
        query, key, value, hist_k, hist_v, starts, state_rows, lengths, q_start, block_size=8
    )
    assert out.shape == query.shape
    assert torch.isfinite(out).all()
    assert (out[3] == 0).all()

    prealloc = torch.full_like(query, 9.0)
    out_pre = sm103_dflash2_gqa(
        query, key, value, hist_k, hist_v, starts, state_rows, lengths, q_start, block_size=8, out=prealloc
    )
    assert out_pre is prealloc
    torch.testing.assert_close(out_pre, out, rtol=0, atol=0)

    with pytest.raises(ValueError, match="block_size in \\[1, 16\\]"):
        sm103_dflash2_gqa(
            query, key, value, hist_k, hist_v, starts, state_rows, lengths, q_start, block_size=17
        )
    with pytest.raises(ValueError, match="lengths\\[0\\]=3 <= block_size=2"):
        sm103_dflash2_gqa(
            query, key, value, hist_k, hist_v, starts, state_rows, lengths, q_start, block_size=2
        )
    with pytest.raises(ValueError, match="power-of-two"):
        sm103_dflash2_gqa(
            torch.randn((4, 6, head_dim), dtype=torch.bfloat16),
            key,
            value,
            hist_k,
            hist_v,
            starts,
            state_rows,
            lengths,
            q_start,
            block_size=8,
        )


def test_kuiper_megamoe_padding_and_toolchain_contracts(tmp_path: Path, monkeypatch):
    sig = inspect.signature(mega_mod.PreparedKuiperMegaMoE.forward)
    assert "padding" in sig.parameters
    assert "mailbox_slab" not in sig.parameters
    assert "tier2_map" not in sig.parameters
    route_sig = inspect.signature(mega_mod.Glm53MegaRuntime.launch_route)
    assert not ({"tier2_map", "idsb", "gamb"} & set(route_sig.parameters))
    assert not hasattr(mega_mod, "TIER_RTX")
    assert not hasattr(mega_mod, "KuiperMegaMailboxLayout")
    assert not hasattr(mega_mod, "PEER_LAYERS")
    assert not hasattr(mega_mod, "ROUTE_F_WRITE_X")
    assert not hasattr(mega_mod, "ROUTE_F_PEER")
    assert not hasattr(mega_mod, "ROUTE_F_PEER_EARLY")
    assert not hasattr(mega_mod, "ROUTE_F_COUNT")
    mega_out_fields = [name for name, _ in mega_mod.MegaOut._fields_]
    assert "acc" not in mega_out_fields
    route_fields = [name for name, _ in mega_mod.RouteArgs._fields_]
    assert not ({"mailbox_base", "frame_index", "frame_bytes", "tier2_map", "idsb", "gamb"} & set(route_fields))
    assert ctypes.sizeof(mega_mod.MegaOut) == 80
    assert ctypes.sizeof(mega_mod.RouteArgs) == 216

    # FakeTensorMode validates padding shape and dtype without requiring CUDA.
    with FakeTensorMode():
        x = torch.empty((4, mega_mod.GLM53_HIDDEN), dtype=torch.bfloat16)
        router_w = torch.empty((mega_mod.GLM53_EXPERTS, mega_mod.GLM53_HIDDEN), dtype=torch.bfloat16)
        a1 = torch.empty((1,), dtype=torch.float32)
        g2r0 = torch.empty((mega_mod.GLM53_EXPERTS,), dtype=torch.int32)
        live = torch.empty((mega_mod.GLM53_EXPERTS,), dtype=torch.int32)
        pad_ok = torch.empty((4,), dtype=torch.uint8)
        out = torch.ops.flare.glm53_nvfp4_megamoe(
            1, x, router_w, None, a1, None, None, g2r0, live, None, None, None, None, pad_ok, True
        )
        assert out.shape == x.shape and out.dtype == torch.bfloat16

        pad_bad_len = torch.empty((3,), dtype=torch.uint8)
        with pytest.raises(ValueError, match="padding must be 1D"):
            torch.ops.flare.glm53_nvfp4_megamoe(
                1, x, router_w, None, a1, None, None, g2r0, live, None, None, None, None, pad_bad_len, True
            )

        pad_bad_dtype = torch.empty((4,), dtype=torch.int32)
        with pytest.raises(ValueError, match="padding must be uint8 or bool"):
            torch.ops.flare.glm53_nvfp4_megamoe(
                1, x, router_w, None, a1, None, None, g2r0, live, None, None, None, None, pad_bad_dtype, True
            )

    # resolve_nvcc honors CUDA_HOME without hardcoding /usr/local/cuda/bin/nvcc.
    fake_nvcc = tmp_path / "bin" / "nvcc"
    fake_nvcc.parent.mkdir(parents=True)
    fake_nvcc.write_text("#!/bin/sh\n")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    assert mega_mod.resolve_nvcc() == str(fake_nvcc)

    # Glm53MegaRuntime and create_kuiper_mega_runtime require an explicit build_dir (no ~/.cache fallback).
    with pytest.raises(ValueError, match="explicit build_dir"):
        mega_mod.Glm53MegaRuntime(torch.device("cpu"), build_dir=None)
    with pytest.raises(ValueError, match="explicit build_dir"):
        create_kuiper_mega_runtime(torch.device("cpu"), build_dir=None)

    # discover_deepgemm_includes must never probe HOME fallback paths or custom env vars; it discovers installed packages.
    fake_home = tmp_path / "fake_home"
    explicit_dg = fake_home / "src" / "DeepGEMM" / "deep_gemm" / "include"
    explicit_cl = fake_home / "src" / "DeepGEMM" / "third-party" / "cutlass" / "include"
    (explicit_dg / "deep_gemm" / "common").mkdir(parents=True)
    (explicit_dg / "deep_gemm" / "common" / "tma_copy.cuh").write_text("")
    (explicit_cl / "cute").mkdir(parents=True)
    (explicit_cl / "cute" / "tensor.hpp").write_text("")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("DEEP_GEMM_INCLUDE", str(explicit_dg))
    monkeypatch.setenv("CUTLASS_INCLUDE", str(explicit_cl))
    discovered = mega_mod.discover_deepgemm_includes()
    fake_home_resolved = str(fake_home.resolve())
    assert all(not p.startswith(fake_home_resolved) for p in discovered)

    pkg_dg = tmp_path / "site_pkg" / "deep_gemm"
    (pkg_dg / "include").mkdir(parents=True)
    (pkg_dg / "__init__.py").write_text("")
    monkeypatch.setitem(sys.modules, "deep_gemm", SimpleNamespace(__file__=str(pkg_dg / "__init__.py")))
    discovered_pkg = mega_mod.discover_deepgemm_includes()
    assert str((pkg_dg / "include").resolve()) in discovered_pkg


def test_moe_sm103_persistent_false_skips_persistent_allocators(monkeypatch):
    """Carry-over CPU contract test for moe_sm103.py persistent=False transient allocation."""
    persistent_calls = {"empty": 0, "zeros": 0}

    def fake_persistent_empty(shape, *, dtype, device):
        persistent_calls["empty"] += 1
        return torch.empty(shape, dtype=dtype, device=device)

    def fake_persistent_zeros(shape, *, dtype, device):
        persistent_calls["zeros"] += 1
        return torch.zeros(shape, dtype=dtype, device=device)

    monkeypatch.setattr(moe_sm103, "persistent_empty", fake_persistent_empty)
    monkeypatch.setattr(moe_sm103, "persistent_zeros", fake_persistent_zeros)

    fake_fi_fp4 = SimpleNamespace(block_scale_interleave=lambda part: part.clone())
    fake_fi_core = SimpleNamespace(
        _maybe_get_cached_w3_w1_permute_indices=lambda _c, t, _tile, **_kw: torch.arange(t.shape[0] - 1, -1, -1),
        get_w2_permute_indices_with_cache=lambda _c, t, _tile, **_kw: torch.arange(t.shape[0] - 1, -1, -1),
    )
    fake_fi_cute_utils = SimpleNamespace(
        convert_sf_to_mma_layout=lambda flat, **_kw: flat.clone(),
    )
    monkeypatch.setitem(sys.modules, "flashinfer.fp4_quantization", fake_fi_fp4)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe.core", fake_fi_core)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.utils", fake_fi_cute_utils)

    torch.manual_seed(7)
    experts, hidden, inter = 2, 128, 128
    w13_base = torch.randint(0, 255, (experts, 2 * inter, hidden // 2), dtype=torch.uint8)
    s13_base = torch.randint(1, 120, (experts, 2 * inter, hidden // 16), dtype=torch.uint8)
    w2_base = torch.randint(0, 255, (experts, hidden, inter // 2), dtype=torch.uint8)
    s2_base = torch.randint(1, 120, (experts, hidden, inter // 16), dtype=torch.uint8)
    vecs = (
        torch.tensor([1.5, 2.0], dtype=torch.float32),
        torch.tensor([0.5, 0.75], dtype=torch.float32),
        torch.tensor([0.25, 0.25], dtype=torch.float32),
        torch.tensor([1.25, 1.75], dtype=torch.float32),
    )

    trt_transient = moe_sm103.prepare_trtllm_nvfp4_experts(
        w13_base.clone(), s13_base.clone(), w2_base.clone(), s2_base.clone(),
        vecs, swiglu_limit=7.0, persistent=False,
    )
    assert persistent_calls == {"empty": 0, "zeros": 0}

    trt_persistent = moe_sm103.prepare_trtllm_nvfp4_experts(
        w13_base.clone(), s13_base.clone(), w2_base.clone(), s2_base.clone(),
        vecs, swiglu_limit=7.0, persistent=True,
    )
    assert persistent_calls["empty"] > 0 and persistent_calls["zeros"] == 1
    for field in (
        "w13", "w13_scale", "w2", "w2_scale", "input_global_scale",
        "output1_scale", "output1_gate_scale", "output2_scale",
        "gate_alpha", "gate_beta", "clamp_limit",
    ):
        a = getattr(trt_transient, field)
        b = getattr(trt_persistent, field)
        torch.testing.assert_close(a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a,
                                   b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b, rtol=0, atol=0)

    persistent_calls["empty"] = 0
    persistent_calls["zeros"] = 0
    cute_transient = moe_sm103.prepare_cute_w4a16_experts(
        w13_base.clone(), s13_base.clone(), w2_base.clone(), s2_base.clone(),
        vecs[0], vecs[1], persistent=False,
    )
    assert persistent_calls == {"empty": 0, "zeros": 0}

    cute_persistent = moe_sm103.prepare_cute_w4a16_experts(
        w13_base.clone(), s13_base.clone(), w2_base.clone(), s2_base.clone(),
        vecs[0], vecs[1], persistent=True,
    )
    assert persistent_calls["empty"] > 0
    for field in ("w13", "w13_scale", "w13_alpha", "w2", "w2_scale", "w2_alpha"):
        torch.testing.assert_close(getattr(cute_transient, field), getattr(cute_persistent, field), rtol=0, atol=0)


def test_glm5_config_validates_rope_and_fixed_megamoe_geometry(tmp_path: Path):
    base_cfg = {
        "model_type": "glm_moe_dsa",
        "architectures": ["GlmMoeDsaForCausalLM"],
        "vocab_size": 154880,
        "hidden_size": 6144,
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 78,
        "num_attention_heads": 64,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
    }
    valid = Glm5Config.from_dict(base_cfg)
    assert (valid.hidden_size, valid.moe_intermediate_size, valid.n_routed_experts, valid.num_experts_per_tok) == (
        6144, 2048, 256, 8
    )

    for bad_key, bad_val in (
        ("hidden_size", 4096),
        ("moe_intermediate_size", 1536),
        ("n_routed_experts", 128),
        ("num_experts_per_tok", 4),
    ):
        bad_cfg = dict(base_cfg, **{bad_key: bad_val})
        with pytest.raises(ValueError, match="GlmMoeDsa SM103 Parallax geometry"):
            Glm5Config.from_dict(bad_cfg)

    yarn_cfg = dict(base_cfg, rope_parameters={"rope_type": "yarn", "factor": 4.0, "mscale_all_dim": 1.0})
    (tmp_path / "config.json").write_text(json.dumps(yarn_cfg))
    with pytest.raises(ValueError, match="unsupported GlmMoeDsa rope_type"):
        Glm5Config.load(tmp_path)


def test_pyproject_packages_kuiper_megamoe_and_glm5_assets():
    repo_root = Path(__file__).resolve().parents[2]
    data = tomllib.loads((repo_root / "pyproject.toml").read_text())
    pkg_data = data["tool"]["setuptools"]["package-data"]
    assert set(pkg_data["hyperflare_recipes.components.kuiper_megamoe"]) >= {"*.cu", "*.cuh", "LICENSE.DeepGEMM"}
    assert "assets/*" in pkg_data["hyperflare_recipes.recipes.glm5"]
    assert "hyperflare_recipes/components/kuiper_megamoe/LICENSE.DeepGEMM" in data["project"]["license-files"]
    assert (repo_root / "docs" / "models" / "glm5.md").is_file()


def test_speculative_round_megamoe_mover_layer_idx_and_single_mask(monkeypatch):
    """Regression test for Round 4 Blocker #1 (predict_ring layer_idx shift) & Should-Fix #2 (single mask)."""
    from hyperflare_recipes.components.three_tier_moe import (
        GraceTier3Experts,
        KuiperDynamicTier,
        PreparedThreeTierMoE,
    )
    from hyperflare_recipes.recipes.glm5 import decoder as glm5_decoder
    from hyperflare_recipes.recipes.glm5 import mtp as glm5_mtp
    from hyperflare_recipes.recipes.glm5.weights import ThreeTierMoEWeights

    class _NoopFunctional:
        def __init__(self, *a, **kw):
            pass

        def functional(self, **kw):
            return self

        def prepare(self):
            pass

    class _FakeMegaLayer:
        def __init__(self, **kw):
            self.layer_idx = kw["layer_idx"]
            self.moe_step_idx = kw["moe_step_idx"]

    class _FakeMegaMoE:
        def __init__(self, layer, **kw):
            self.bound = layer
            self.calls: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] = []

        def forward(self, x, router_w, correction_bias, a1_gscale, **kw):
            del router_w, correction_bias, a1_gscale
            self.calls.append((
                x.clone(),
                None if kw.get("shared_out") is None else kw["shared_out"].clone(),
                kw.get("padding"),
                kw.get("error_flag"),
            ))
            return kw["shared_out"] if kw.get("shared_out") is not None else torch.zeros_like(x)

    fake_mega_mod = SimpleNamespace(
        MegaWeightsView=lambda *a, **kw: SimpleNamespace(),
        PreparedKuiperMegaLayer=_FakeMegaLayer,
        PreparedKuiperMegaMoE=_FakeMegaMoE,
    )
    monkeypatch.setattr(three_tier_moe, "_import_kuiper_megamoe", lambda: fake_mega_mod)
    monkeypatch.setattr(glm5_decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(glm5_decoder, "PreparedGlm5Attention", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_decoder, "PreparedEmbedding", _NoopFunctional)
    monkeypatch.setattr(glm5_decoder, "PreparedVocabularyProjection", _NoopFunctional)
    monkeypatch.setattr(glm5_decoder, "PreparedMLP", _NoopFunctional)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mlp.PreparedMLP",
        lambda *a, **kw: SimpleNamespace(
            functional=lambda **fkw: (lambda x: x * 2.0),
        ),
    )
    monkeypatch.setattr(glm5_mtp, "PreparedBatch", lambda *a, **kw: SimpleNamespace(validation_input=None, validation_sum=None))
    monkeypatch.setattr(glm5_mtp, "PreparedAllReduce", _NoopFunctional)
    monkeypatch.setattr(glm5_mtp, "PreparedGlm5MTP", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_mtp, "bind_scratch", lambda *a, **kw: {})
    monkeypatch.setattr(glm5_mtp, "PreparedSpeculativeDistributions", SimpleNamespace(scratch_layout=lambda *a, **kw: {}))
    monkeypatch.setattr(glm5_mtp, "PreparedStochasticVerification", SimpleNamespace(scratch_layout=lambda *a, **kw: {}))
    monkeypatch.setattr(glm5_mtp, "PreparedDraftDistribution", SimpleNamespace(scratch_layout=lambda *a, **kw: {}))

    cfg = Glm5Config.from_dict(
        {
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "num_hidden_layers": 6,
            "first_k_dense_replace": 3,
            "num_nextn_predict_layers": 1,
        }
    )

    def _make_trt_stub() -> moe_sm103.TrtllmNvfp4Experts:
        t = torch.zeros((1,), dtype=torch.float32)
        return moe_sm103.TrtllmNvfp4Experts(
            w13=torch.zeros((1, 2, 2), dtype=torch.uint8),
            w13_scale=torch.zeros((1, 2, 2), dtype=torch.uint8),
            w2=torch.zeros((1, 2, 2), dtype=torch.uint8),
            w2_scale=torch.zeros((1, 2, 2), dtype=torch.uint8),
            input_global_scale=t,
            output1_scale=t,
            output1_gate_scale=t,
            output2_scale=t,
            gate_alpha=t,
            gate_beta=None,
            clamp_limit=t,
        )

    res_dict = {"input_layernorm.weight": None, "post_attention_layernorm.weight": None}
    layers = []
    for i in range(6):
        if i < 3:
            layers.append(SimpleNamespace(attention=None, mlp=SimpleNamespace(gate_up=None, down=None), residual=res_dict))
        else:
            mover_idx = i - 3
            trt = _make_trt_stub()
            dyn = KuiperDynamicTier(
                global_to_r0_map=torch.arange(256, dtype=torch.int32),
                live_slot_map=torch.arange(256, dtype=torch.int32),
                slot_owner=torch.arange(135, dtype=torch.int32),
                layer_epoch=torch.zeros((2,), dtype=torch.int32),
                host_scalars=torch.zeros((256, 3), dtype=torch.float32),
                host_planes=(torch.zeros((1,), dtype=torch.uint8),) * 4,
                plane_row_bytes=(1, 1, 1, 1),
                num_r0_experts=256,
                num_hbm_slots=135,
                num_host_experts=256,
                max_cold=122,
                mover_layer_idx=mover_idx,
                queue_header=torch.zeros((QUEUE_HEADER_BYTES,), dtype=torch.uint8),
            )
            moe_w = ThreeTierMoEWeights(
                router=torch.zeros((256, 6144), dtype=torch.bfloat16),
                correction_bias=torch.zeros((256,), dtype=torch.float32),
                shared=SimpleNamespace(),
                tier1_hbm=trt,
                tier3_grace=GraceTier3Experts(
                    cute=None,
                    trtllm=trt,
                    grace_preformatted_trtllm=True,
                ),
                tier_maps=(torch.zeros((256,), dtype=torch.int32), torch.zeros((256,), dtype=torch.int32)),
                shared_intermediate_size=2048,
                placement=SimpleNamespace(),
                dynamic_tier=dyn,
            )
            layers.append(SimpleNamespace(attention=None, mlp=moe_w, residual=res_dict))

    monkeypatch.setattr(glm5_decoder, "MLPWeights", SimpleNamespace)
    monkeypatch.setattr(
        glm5_mtp,
        "Metadata",
        SimpleNamespace(
            allocate=lambda tokens, batch, blocks, device, samples=1: SimpleNamespace(
                token_ids=torch.zeros((tokens,), dtype=torch.int64, device=device),
                sample_indices=torch.zeros((samples,), dtype=torch.int64, device=device),
                live_counts=torch.ones((1,), dtype=torch.int32, device=device),
                token_page_table=torch.zeros((tokens, blocks), dtype=torch.int32, device=device),
            )
        ),
    )

    weights = SimpleNamespace(
        config=cfg,
        shard=SimpleNamespace(rank=0, world_size=1),
        layers=tuple(layers),
        embedding=torch.zeros((16, 6144), dtype=torch.bfloat16),
        norm=torch.ones((6144,), dtype=torch.bfloat16),
        head=torch.zeros((16, 6144), dtype=torch.bfloat16),
        draft=None,
    )
    pool = SimpleNamespace(
        backing=torch.zeros((1,), dtype=torch.uint8),
        mtp=True,
        index_share_for_mtp_iteration=True,
    )
    owner = SimpleNamespace(
        weights=weights,
        pool=pool,
        requests=SimpleNamespace(vocab_size=16, capacity=2),
        inputs=SimpleNamespace(page_tables=torch.zeros((2, 4), dtype=torch.int32)),
        inv_freq=torch.ones((32,), dtype=torch.float32),
        parallax_stager=None,
        mega_runtime=SimpleNamespace(error_flag=torch.zeros((1,), dtype=torch.int32)),
        mega_lane_clusters=4,
        mega_steal=False,
        body_arena=None,
        trtllm_runner_cache={},
        session=SimpleNamespace(),
        workspace=None,
        examples=None,
    )

    for width in (3, 4):
        sround = glm5_mtp.PreparedSpeculativeRound(owner, batch=1, width=width, name=f"spec_{width}")
        for moe_i, layer in enumerate(sround.decoder.layers[3:]):
            assert layer.mlp.mega_layer is not None
            assert layer.mlp.mega_layer.moe_step_idx == moe_i
            assert layer.mlp.mega_layer.moe_step_idx == layer.mlp.dynamic_tier.mover_layer_idx

        # Mode 1 single-masking: x_in is passed unmasked, shared_out is masked once on ~valid_mask.
        moe0 = sround.decoder.layers[3].mlp
        x = torch.tensor([[1.0, -2.0], [3.0, -4.0], [5.0, 6.0]], dtype=torch.bfloat16)
        valid_mask = torch.tensor([True, False, True], dtype=torch.bool)
        out = moe0(x, valid_mask=valid_mask)
        x_seen, sh_seen, pad_seen, err_seen = moe0.mega_moe.calls[-1]
        torch.testing.assert_close(x_seen, x, rtol=0, atol=0)
        assert pad_seen is not None and pad_seen.dtype == torch.uint8
        assert pad_seen.tolist() == [0, 1, 0]
        assert err_seen is owner.mega_runtime.error_flag
        assert sh_seen is not None
        assert (sh_seen[1] == 0).all()
        torch.testing.assert_close(sh_seen[0], x[0] * 2.0, rtol=0, atol=0)
        torch.testing.assert_close(sh_seen[2], x[2] * 2.0, rtol=0, atol=0)
        assert (out[1] == 0).all()

    # Negative mover_layer_idx must fail loudly in Mode 1 MegaMoE.
    bad_dyn = KuiperDynamicTier(
        global_to_r0_map=torch.arange(256, dtype=torch.int32),
        live_slot_map=torch.arange(256, dtype=torch.int32),
        slot_owner=torch.arange(135, dtype=torch.int32),
        layer_epoch=torch.zeros((2,), dtype=torch.int32),
        host_scalars=torch.zeros((256, 3), dtype=torch.float32),
        host_planes=(torch.zeros((1,), dtype=torch.uint8),) * 4,
        plane_row_bytes=(1, 1, 1, 1),
        num_r0_experts=256,
        num_hbm_slots=135,
        num_host_experts=256,
        max_cold=122,
        mover_layer_idx=-1,
        queue_header=torch.zeros((QUEUE_HEADER_BYTES,), dtype=torch.uint8),
    )
    bad_moe_w = ThreeTierMoEWeights(
        router=layers[3].mlp.router,
        correction_bias=layers[3].mlp.correction_bias,
        shared=layers[3].mlp.shared,
        tier1_hbm=layers[3].mlp.tier1_hbm,
        tier3_grace=layers[3].mlp.tier3_grace,
        tier_maps=layers[3].mlp.tier_maps,
        shared_intermediate_size=2048,
        placement=SimpleNamespace(),
        dynamic_tier=bad_dyn,
    )
    with pytest.raises(ValueError, match="mover_layer_idx >= 0"):
        PreparedThreeTierMoE(
            layer_idx=3,
            moe_step_idx=0,
            source=torch.zeros((4, 6144), dtype=torch.bfloat16),
            weights=bad_moe_w,
            mega_runtime=SimpleNamespace(),
            session=SimpleNamespace(),
            name="bad_mega",
            workspace=None,
        )


def test_glm5_debug_serve_virtual_storage_materialize_cache(tmp_path: Path, monkeypatch):
    """Regression test for Round 4 Blocker #2 (core_storage is None VirtualStorage grow) & Subtract #4."""
    from hyperflare_recipes.recipes.glm5 import attention as glm5_attention
    from hyperflare_recipes.recipes.glm5 import bootstrap as glm5_bootstrap
    from hyperflare_recipes.recipes.glm5 import decoder as glm5_decoder
    from hyperflare_recipes.recipes.glm5 import mtp as glm5_mtp
    from hyperflare_recipes.recipes.glm5.pool import ContinuationPool
    import ignition.preparation.host_memory as host_memory_mod
    import ignition.preparation.virtual_storage as virtual_storage_mod

    # Dead rebind_pages() methods are removed now that VirtualStorage keeps virtual addresses fixed.
    for cls in (
        glm5_attention.PreparedGlm5Attention,
        glm5_decoder.PreparedGlm5Layer,
        glm5_decoder.PreparedGlm5Decoder,
        glm5_mtp.PreparedGlm5MTP,
        glm5_mtp.PreparedSpeculativePrefill,
        glm5_mtp.PreparedSpeculativeRound,
    ):
        assert not hasattr(cls, "rebind_pages"), f"{cls.__name__} should not expose dead rebind_pages()"

    class _FakeVirtualStorage:
        granularity = 4096

        def __init__(self, device):
            self.device = device
            self.dynamic_regions: list[SimpleNamespace] = []
            self.backed: dict[str, int] = {}
            self.grow_calls: list[tuple[str, int]] = []
            self.nbytes = 0
            self.closed = False

        def device_allocate(self, name, shape, dtype, *, group, maximum, units):
            t = torch.zeros(shape, dtype=dtype, device="cpu")
            unit_bytes = int(t[0].numel() * t.element_size())
            self.dynamic_regions.append(SimpleNamespace(name=name, group=group, maximum=maximum, unit_bytes=unit_bytes))
            self.backed[group] = int(units)
            self.nbytes += int(units) * unit_bytes
            return t

        def grow(self, group, units):
            self.grow_calls.append((group, int(units)))
            for reg in self.dynamic_regions:
                if reg.group == group and int(units) > reg.maximum:
                    raise MemoryError("exceeded virtual reservation")
            self.backed[group] = int(units)

        def close(self):
            self.closed = True

    created_virtual: list[_FakeVirtualStorage] = []

    def _make_vs(device):
        vs = _FakeVirtualStorage(device)
        created_virtual.append(vs)
        return vs

    cfg = Glm5Config.from_dict(
        {
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "num_hidden_layers": 4,
            "first_k_dense_replace": 3,
            "num_nextn_predict_layers": 0,
        }
    )
    placement_json = json.dumps({
        "default": {"counts": [256, 0, 0]},
        "dynamic_mover": {"enabled": False},
    })
    prep_cfg = glm5_bootstrap.PreparationConfig(
        parameters=Glm5Parameters(
            max_concurrency=1,
            prefill_chunk=64,
            speculation=None,
            tier_placement_json=placement_json,
        ),
        devices=(0,),
        context=256,
        pages=None,
        chat_template={"text": "", "sha256": "0" * 64},
    )

    class _FakeSession:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def register_scratch(self, _arena):
            pass

        def register_benchmark_resource(self, *a, **kw):
            pass

        def tune(self, **kw):
            return {}

        def freeze(self):
            pass

        def close(self):
            pass

    class _FakeArena:
        nbytes = 0

        def __init__(self, *a, **kw):
            pass

        def release_preparation(self):
            pass

    def _cpu_alloc(cls):
        orig = cls.allocate

        def _alloc(*a, **kw):
            args = [torch.device("cpu") if isinstance(x, torch.device) else x for x in a]
            if "device" in kw:
                kw = dict(kw, device=torch.device("cpu"))
            return orig(*args, **kw)

        return SimpleNamespace(allocate=_alloc)

    (tmp_path / "tokenizer.json").write_text("{}")

    orig_zeros = torch.zeros
    orig_pool_alloc = ContinuationPool.allocate
    captured_pool: list[ContinuationPool] = []

    def _cpu_pool_alloc(cls, *a, **kw):
        args = list(a)
        args[3] = torch.device("cpu")
        p = orig_pool_alloc(*args, **kw)
        captured_pool.append(p)
        return p

    def _fake_capture(forwards, signatures, **kw):
        materialize = kw.get("materialize")
        if materialize is not None:
            materialize()
        return {k: SimpleNamespace(reset=lambda: None) for k in forwards}, {}

    monkeypatch.setattr(virtual_storage_mod, "VirtualStorage", _make_vs)
    monkeypatch.setattr(host_memory_mod, "device_memory_info", lambda _d: (8 << 30, 32 << 30))
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "mem_get_info", lambda _d: (8 << 30, 32 << 30))
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "memory_allocated", lambda _d=None: 0)
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "memory_reserved", lambda _d=None: 0)
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "Stream", lambda **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "graph_pool_handle", lambda: 0)
    monkeypatch.setattr(
        glm5_bootstrap.torch,
        "zeros",
        lambda *a, **kw: orig_zeros(*a, dtype=kw.get("dtype", torch.float32)),
    )
    monkeypatch.setattr(
        glm5_bootstrap,
        "inspect_indexed_checkpoint",
        lambda _p: SimpleNamespace(metadata_path=tmp_path, shards=()),
    )
    monkeypatch.setattr(Glm5Config, "load", classmethod(lambda cls, _p: cfg))
    monkeypatch.setattr(
        glm5_bootstrap,
        "load_rank0_weights",
        lambda *a, **kw: SimpleNamespace(
            layers=(), mtp=None, draft=None, head=orig_zeros((1, 1)), allocated_bytes=0
        ),
    )
    monkeypatch.setattr(ContinuationPool, "allocate", classmethod(_cpu_pool_alloc))
    monkeypatch.setattr(glm5_bootstrap, "DeviceRequestState", _cpu_alloc(glm5_bootstrap.DeviceRequestState))
    monkeypatch.setattr(glm5_bootstrap, "BatchInputs", _cpu_alloc(glm5_bootstrap.BatchInputs))
    monkeypatch.setattr(glm5_bootstrap, "AdmissionBuffers", _cpu_alloc(glm5_bootstrap.AdmissionBuffers))
    monkeypatch.setattr(glm5_bootstrap, "StateCommands", _cpu_alloc(glm5_bootstrap.StateCommands))
    monkeypatch.setattr(glm5_bootstrap, "CompletionOutputs", _cpu_alloc(glm5_bootstrap.CompletionOutputs))
    monkeypatch.setattr(glm5_bootstrap, "Metadata", _cpu_alloc(glm5_bootstrap.Metadata))
    monkeypatch.setattr(glm5_bootstrap, "PreparedBatch", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap, "build_rotary_inv_freq", lambda _c, _d: torch.ones((32,), dtype=torch.float32))
    monkeypatch.setattr(glm5_bootstrap, "RecordedPreparationSession", _FakeSession)
    monkeypatch.setattr(glm5_bootstrap, "ScratchArena", _FakeArena)
    monkeypatch.setattr(glm5_bootstrap, "Glm5Scratch", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(rows=lambda *x: None)))
    monkeypatch.setattr(glm5_bootstrap, "PreparedGlm5Decoder", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap, "PreparedGeneration", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap, "PreparedScoredPrefill", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap, "PreparedResume", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap, "PreparedMaintenance", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(glm5_bootstrap, "PromptScoring", SimpleNamespace(allocate=lambda *a, **kw: None))
    monkeypatch.setattr(glm5_bootstrap, "capture_forwards", _fake_capture)
    monkeypatch.setattr(glm5_bootstrap, "prepare_frontend", lambda *a, **kw: {})
    monkeypatch.setattr(glm5_bootstrap, "prepare_contract", lambda *a, **kw: {})
    monkeypatch.setattr(glm5_bootstrap, "declare_weights", lambda *a, **kw: {})
    monkeypatch.setattr(glm5_bootstrap, "release_unused", lambda: None)

    prepared = glm5_bootstrap.prepare_rank(tmp_path, prep_cfg, rank=0, group=None, progress=None, core_storage=None)
    assert len(created_virtual) == 1
    vs = created_virtual[0]
    pool = captured_pool[0]
    grown_pages = int(pool.memory_capacity[1].item())
    assert grown_pages > prep_cfg.preparation_pages
    assert vs.grow_calls == [("KV_PAGES", grown_pages)]
    assert vs.backed["KV_PAGES"] == grown_pages
    for name, tensor in pool.pages.items():
        assert tensor.shape[0] >= grown_pages, f"{name} virtual extent {tensor.shape[0]} < {grown_pages}"
    assert vs in prepared.resources
    assert not vs.closed
    prepared.close()
    assert vs.closed


def test_trtllm_tier_runner_dedup_and_no_metadata_mutation():
    """Regression test for Round 4 Should-Fix #1 & Subtract #1: shared runner and immutable metadata_buffers[3]."""
    assert three_tier_moe.PreparedTrtllmTierRunner is csf_moe.PreparedTrtllmTierRunner

    runner = csf_moe.PreparedTrtllmTierRunner.__new__(csf_moe.PreparedTrtllmTierRunner)
    runner._use_da = True
    runner.num_global_experts = 9
    runner.num_local_experts = 8
    runner.sentinel_id = 8
    runner.top_k = 2
    runner.intermediate_size = 128
    runner.routing_mode = 0
    runner.routing_method = 0
    runner.activation = 0
    runner.tactic = [16, 0]
    runner._extra_moe_args = ()

    m_orig = [torch.zeros((4,), dtype=torch.int32) for _ in range(5)]
    orig_slot3 = m_orig[3]
    runner.metadata_buffers = list(m_orig)
    runner.body_buffers = [torch.zeros((8,), dtype=torch.uint8)]
    runner._owns_body_buffers = False

    seen_meta: list[tuple[list, bool]] = []

    def _fake_populate(_ids, _ng, _tk, _off, _nl, _tiles, metadata, _rm, _w):
        seen_meta.append((metadata, metadata is runner.metadata_buffers))

    def _fake_moe(*args):
        metadata = args[38]
        seen_meta.append((metadata, metadata is runner.metadata_buffers))

    runner.populate = _fake_populate
    runner.moe = _fake_moe

    ephemeral_w = torch.ones((4, 2), dtype=torch.float32)
    dummy = torch.zeros((4, 2), dtype=torch.uint8)
    out = torch.zeros((4, 16), dtype=torch.bfloat16)
    ranges_before = runner.export_zero_ranges()
    runner.run(dummy, dummy, dummy, ephemeral_w, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, out)
    ranges_after = runner.export_zero_ranges()

    assert runner.metadata_buffers[3] is orig_slot3
    assert ranges_before == ranges_after
    assert len(seen_meta) == 2
    for meta_arg, is_same_list in seen_meta:
        assert not is_same_list
        assert meta_arg[3] is ephemeral_w

    # Verify handle registration & caching helper reuse one runner per (role, tokens, local_experts).
    cache: dict[tuple, csf_moe.PreparedTrtllmTierRunner] = {("hbm", 4, 8): runner}
    got = three_tier_moe.get_or_create_trtllm_runner(
        cache,
        role="hbm",
        num_tokens=4,
        num_local_experts=8,
        hidden_size=6144,
        intermediate_size=2048,
        top_k=8,
        device=torch.device("cpu"),
    )
    assert got is runner
    h1 = three_tier_moe.register_trtllm_runner(runner)
    h2 = three_tier_moe.register_trtllm_runner(runner)
    assert h1 == h2 and three_tier_moe._TRTLLM_RUNNERS[h1] is runner


def test_glm5_parameters_rejects_zero_hbm_and_no_b12x_env():
    """Regression test for Round 4 Should-Fix #3 (counts: [0, 0, 256]) and Nit #4 (b12x_environment)."""
    from hyperflare_recipes.recipes.glm5.recipe import RECIPE
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    bad = Glm5Parameters(tier_placement_json=json.dumps({"default": {"counts": [0, 0, 256]}}))
    with pytest.raises(UsageError, match="at least 1 Tier-1 HBM expert"):
        bad.validate(ParameterContext(world_size=1))

    assert dict(RECIPE.b12x_environment) == {}


def test_glm5_weight_declaration_hygiene_and_grace_cute_persistent_false(monkeypatch):
    """Regression tests for Round 5 SF1 (Grace CuTe persistent=False) and SF4 (weight declaration hygiene)."""
    import sys

    from hyperflare_recipes.components import moe_sm103
    from hyperflare_recipes.components.three_tier_moe import (
        GraceTier3Experts,
        KuiperDynamicTier,
        build_grace_cute_w4a16_experts,
    )
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.glm5.weights import (
        Glm5LayerWeights,
        Glm5MTPWeights,
        Rank0ModelWeights,
        ThreeTierMoEWeights,
    )
    from ignition.preparation.rebuild_manifest import declare_weights, weight_payload_declaration

    # 1) SF4: KuiperDynamicTier excludes mutable mover residency state & routing map; GraceTier3Experts has zero duplicate views.
    def _make_trt(n: int) -> moe_sm103.TrtllmNvfp4Experts:
        return moe_sm103.TrtllmNvfp4Experts(
            w13=torch.zeros((n, 4, 4), dtype=torch.uint8),
            w13_scale=torch.zeros((n, 4, 4), dtype=torch.uint8),
            w2=torch.zeros((n, 4, 4), dtype=torch.uint8),
            w2_scale=torch.zeros((n, 4, 4), dtype=torch.uint8),
            input_global_scale=torch.ones((1,), dtype=torch.float32),
            output1_scale=torch.ones((n,), dtype=torch.float32),
            output1_gate_scale=torch.ones((n,), dtype=torch.float32),
            output2_scale=torch.ones((n,), dtype=torch.float32),
            gate_alpha=torch.ones((n,), dtype=torch.float32),
            gate_beta=None,
            clamp_limit=None,
        )

    trt_hbm = _make_trt(4)
    trt_grace = _make_trt(4)
    dyn = KuiperDynamicTier(
        global_to_r0_map=torch.arange(8, dtype=torch.int32),
        live_slot_map=torch.arange(8, dtype=torch.int32),
        slot_owner=torch.arange(4, dtype=torch.int32),
        layer_epoch=torch.zeros((1,), dtype=torch.int32),
        host_scalars=torch.ones((4, 4), dtype=torch.float32),
        host_planes=(trt_grace.w13, trt_grace.w13_scale, trt_grace.w2, trt_grace.w2_scale),
        plane_row_bytes=(16, 16, 16, 16),
        num_r0_experts=8,
        num_hbm_slots=4,
        num_host_experts=4,
        max_cold=4,
    )
    moe_target = ThreeTierMoEWeights(
        router=torch.zeros((8, 16), dtype=torch.bfloat16),
        correction_bias=torch.zeros((8,), dtype=torch.float32),
        shared=MLPWeights(
            gate_up=torch.zeros((32, 16), dtype=torch.bfloat16),
            down=torch.zeros((16, 16), dtype=torch.bfloat16),
        ),
        shared_intermediate_size=16,
        tier1_hbm=trt_hbm,
        tier3_grace=GraceTier3Experts(cute=None, trtllm=trt_grace, grace_preformatted_trtllm=True),
        tier_maps=(
            torch.zeros((8,), dtype=torch.int32),
            torch.zeros((8,), dtype=torch.int32),
        ),
        placement=SimpleNamespace(),
        dynamic_tier=dyn,
    )
    cute_mtp = moe_sm103.CuteW4A16Experts(
        w13=torch.zeros((2, 4, 4), dtype=torch.uint8),
        w13_scale=torch.zeros((2, 4, 4), dtype=torch.uint8),
        w13_alpha=torch.ones((2,), dtype=torch.float32),
        w2=torch.zeros((2, 4, 4), dtype=torch.uint8),
        w2_scale=torch.zeros((2, 4, 4), dtype=torch.uint8),
        w2_alpha=torch.ones((2,), dtype=torch.float32),
        scale_storage=(torch.zeros((2, 4, 4), dtype=torch.uint8), torch.zeros((2, 4, 4), dtype=torch.uint8)),
        swiglu_limit=None,
    )
    mtp_moe = ThreeTierMoEWeights(
        router=torch.zeros((8, 16), dtype=torch.bfloat16),
        correction_bias=torch.zeros((8,), dtype=torch.float32),
        shared=MLPWeights(
            gate_up=torch.zeros((32, 16), dtype=torch.bfloat16),
            down=torch.zeros((16, 16), dtype=torch.bfloat16),
        ),
        shared_intermediate_size=16,
        tier1_hbm=_make_trt(2),
        tier3_grace=GraceTier3Experts(
            cute=cute_mtp,
            trtllm_input_global_scale=torch.ones((1,), dtype=torch.float32),
            trtllm_output1_scale=torch.ones((2,), dtype=torch.float32),
            trtllm_output1_gate_scale=torch.ones((2,), dtype=torch.float32),
            trtllm_output2_scale=torch.ones((2,), dtype=torch.float32),
            trtllm_gate_alpha=torch.ones((2,), dtype=torch.float32),
            trtllm=None,
            grace_preformatted_trtllm=False,
        ),
        tier_maps=(
            torch.zeros((8,), dtype=torch.int32),
            torch.zeros((8,), dtype=torch.int32),
        ),
        placement=SimpleNamespace(),
        dynamic_tier=None,
    )
    dense_layer = Glm5LayerWeights(
        attention={"q_a_proj": torch.zeros((8, 16), dtype=torch.bfloat16)},
        mlp=MLPWeights(
            gate_up=torch.zeros((32, 16), dtype=torch.bfloat16),
            down=torch.zeros((16, 16), dtype=torch.bfloat16),
        ),
        residual={"input_layernorm.weight": torch.ones((16,), dtype=torch.bfloat16)},
    )
    moe_layer = Glm5LayerWeights(
        attention={"q_a_proj": torch.zeros((8, 16), dtype=torch.bfloat16)},
        mlp=moe_target,
        residual={"input_layernorm.weight": torch.ones((16,), dtype=torch.bfloat16)},
    )
    mtp_weights = Glm5MTPWeights(
        attention={"q_a_proj": torch.zeros((8, 16), dtype=torch.bfloat16)},
        mlp=mtp_moe,
        tensors={"eh_proj": torch.zeros((16, 32), dtype=torch.bfloat16)},
        has_indexer_weights=False,
    )
    model_weights = Rank0ModelWeights(
        config=SimpleNamespace(),
        shard=SimpleNamespace(rank=0, world_size=1),
        embedding=torch.zeros((16, 16), dtype=torch.bfloat16),
        norm=torch.ones((16,), dtype=torch.bfloat16),
        head=torch.zeros((16, 16), dtype=torch.bfloat16),
        layers=(dense_layer, moe_layer),
        mtp=mtp_weights,
        placement=SimpleNamespace(),
        allocated_bytes=0,
        draft=None,
    )
    declaration = declare_weights(
        model_weights,
        components={"embedding": "embedding", "norm": "norm", "head": "head", "mtp": "mtp", "draft": "draft"},
    )
    payload = weight_payload_declaration(declaration)
    views = payload["views"]
    addrs_and_shapes = [(v["address"], tuple(v["shape"])) for v in views]
    assert len(addrs_and_shapes) == len(set(addrs_and_shapes)), "duplicate weight views emitted without alias"

    declared_ptrs = {v["address"] for v in views}
    for mutable_t in (dyn.global_to_r0_map, dyn.live_slot_map, dyn.slot_owner, dyn.layer_epoch):
        assert mutable_t.data_ptr() not in declared_ptrs
    assert dyn.host_scalars.data_ptr() in declared_ptrs
    for trt_scale in (
        trt_grace.input_global_scale,
        trt_grace.output1_scale,
        trt_grace.output1_gate_scale,
        trt_grace.output2_scale,
        trt_grace.gate_alpha,
    ):
        matches = [v["name"] for v in views if v["address"] == trt_scale.data_ptr()]
        assert len(matches) == 1 and ".tier3_grace.trtllm." in matches[0], matches

    # 2) SF1: build_grace_cute_w4a16_experts passes persistent=False and only persists tiny alpha vectors.
    seen_persistent: list[bool] = []
    persisted_shapes: list[tuple[int, ...]] = []

    def _fake_prepare_cute(w13, s13, w2, s2, w13_g, w2_g, *, swiglu_limit=None, persistent=True):
        del swiglu_limit
        seen_persistent.append(bool(persistent))
        return moe_sm103.CuteW4A16Experts(
            w13=w13,
            w13_scale=s13,
            w13_alpha=w13_g.clone(),
            w2=w2,
            w2_scale=s2,
            w2_alpha=w2_g.clone(),
            scale_storage=(s13.clone(), s2.clone()),
            swiglu_limit=None,
        )

    def _spy_persistent_copy(t: torch.Tensor) -> torch.Tensor:
        persisted_shapes.append(tuple(t.shape))
        return t.clone()

    import types

    fake_cute_utils = types.ModuleType("flashinfer.cute_dsl.utils")
    fake_cute_utils.convert_sf_to_mma_layout = lambda t, **_kw: t
    fake_cute_dsl = types.ModuleType("flashinfer.cute_dsl")
    fake_cute_dsl.__path__ = []
    fake_cute_dsl.utils = fake_cute_utils
    if "flashinfer" not in sys.modules:
        fake_fi = types.ModuleType("flashinfer")
        fake_fi.__path__ = []
        fake_fi.cute_dsl = fake_cute_dsl
        monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    else:
        monkeypatch.setattr(sys.modules["flashinfer"], "cute_dsl", fake_cute_dsl, raising=False)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl", fake_cute_dsl)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.utils", fake_cute_utils)
    monkeypatch.setattr(moe_sm103, "prepare_cute_w4a16_experts", _fake_prepare_cute)
    monkeypatch.setattr(three_tier_moe, "persistent_copy", _spy_persistent_copy)
    monkeypatch.setattr(three_tier_moe.torch.cuda, "synchronize", lambda _d=None: None)

    e, h, inter = 2, 64, 128
    host_allocs: list[tuple[str, tuple[int, ...]]] = []

    def _fake_host_alloc(name, shape, dtype):
        host_allocs.append((name, shape))
        return SimpleNamespace(device_view=torch.zeros(shape, dtype=dtype))

    grace = build_grace_cute_w4a16_experts(
        torch.zeros((e, 2 * inter, h // 2), dtype=torch.uint8),
        torch.zeros((e, 2 * inter, h // 16), dtype=torch.uint8),
        torch.zeros((e, h, inter // 2), dtype=torch.uint8),
        torch.zeros((e, h, inter // 16), dtype=torch.uint8),
        (torch.ones((e,)), torch.ones((e,)), torch.ones((e,)), torch.ones((e,))),
        host_allocator=_fake_host_alloc,
        layer_name="layer78",
        device=torch.device("cpu"),
    )
    assert seen_persistent == [False]
    assert len(host_allocs) == 1 and host_allocs[0][0] == "layer78.grace_experts"
    # Only small [e] / [1] scalar vectors are persisted in HBM (2 alphas + 5 trtllm scalar vectors), never 3D scale planes.
    assert all(len(shape) == 1 for shape in persisted_shapes)
    assert grace.cute is not None and grace.trtllm is None


def test_round5_prefill_custom_ops_mutates_args_and_cleanups():
    """Regression tests for Round 5 SF2/SF3/SF5/S1/S3/N1 contracts."""
    from hyperflare_recipes.components import glm_nsa_mla_sm103, sparse_mla_sm103
    from hyperflare_recipes.recipes.glm5 import mtp as glm5_mtp

    # SF3: parallax_prefill_* custom ops declare all mutated stager/mover tensors in schema & pass FakeTensorMode.
    for op_name, expected_mutated in (
        ("parallax_prefill_pre_attn", {"w13", "w13_scale", "w2", "w2_scale", "queue_header", "order_token"}),
        (
            "parallax_prefill_delta_remap",
            {
                "w13",
                "w13_scale",
                "w2",
                "w2_scale",
                "output1_scale",
                "output1_gate_scale",
                "output2_scale",
                "gate_alpha",
                "layer_epoch",
                "queue_header",
                "order_token",
                "t1_ids",
                "t1_w",
                "t3_ids",
                "t3_w",
            },
        ),
        (
            "parallax_prefill_exit_and_wait",
            {"w13", "w13_scale", "w2", "w2_scale", "layer_epoch", "queue_header", "order_token"},
        ),
    ):
        schema = getattr(torch.ops.flare, op_name).default._schema
        mutated = {arg.name for arg in schema.arguments if arg.alias_info is not None and arg.alias_info.is_write}
        assert mutated == expected_mutated, f"{op_name}: {mutated} != {expected_mutated}"

    with FakeTensorMode():
        arena = torch.empty((1024,), dtype=torch.uint8)
        w13 = arena[0:256].view((4, 8, 8))
        s13 = arena[256:320].view(torch.float8_e4m3fn).view((4, 8, 2))
        w2 = arena[512:640].view((4, 8, 4))
        s2 = arena[768:800].view(torch.float8_e4m3fn).view((4, 8, 1))
        sc1 = torch.empty((4,), dtype=torch.float32)
        sc2 = torch.empty((4,), dtype=torch.float32)
        sc3 = torch.empty((4,), dtype=torch.float32)
        sc4 = torch.empty((4,), dtype=torch.float32)
        ep = torch.empty((1,), dtype=torch.int32)
        qhdr = torch.empty((64,), dtype=torch.uint8)
        tok = torch.empty((1,), dtype=torch.int32)
        ids = torch.empty((4, 8), dtype=torch.int32)
        rw = torch.empty((4, 8), dtype=torch.float32)
        t1_ids = torch.empty((4, 8), dtype=torch.int32)
        t1_w = torch.empty((4, 8), dtype=torch.float32)
        t3_ids = torch.empty((4, 8), dtype=torch.int32)
        t3_w = torch.empty((4, 8), dtype=torch.float32)
        dep = torch.empty((4, 16), dtype=torch.bfloat16)
        torch.ops.flare.parallax_prefill_pre_attn(ids, w13, s13, w2, s2, qhdr, tok, 1, 3, 256)
        torch.ops.flare.parallax_prefill_pre_attn(ids, w13, s13, w2, s2, None, tok, 1, 3, 256)
        torch.ops.flare.parallax_prefill_delta_remap(
            ids, rw, w13, s13, w2, s2, sc1, sc2, sc3, sc4, ep, qhdr, tok, t1_ids, t1_w, t3_ids, t3_w, 1, 3, 256, True
        )
        torch.ops.flare.parallax_prefill_exit_and_wait(dep, w13, s13, w2, s2, ep, qhdr, tok, 1, 3, True)
        torch.ops.flare.parallax_prefill_exit_and_wait(dep, w13, s13, w2, s2, ep, None, tok, 1, 3, False)

    # SF5: no _FunctionalCakeRunner in glm_nsa_mla_sm103.
    assert not hasattr(glm_nsa_mla_sm103, "_FunctionalCakeRunner")

    # SF2 Option B: Sm103GlmNsaSparseMLA exposes page_table and validates page_table contract.
    assert "page_table" in inspect.signature(glm_nsa_mla_sm103.Sm103GlmNsaSparseMLA.__init__).parameters
    assert "page_table" in inspect.signature(glm_nsa_mla_sm103.Sm103GlmNsaSparseMLA.__call__).parameters
    glm_nsa_mla_sm103._check_page_table(torch.zeros((4, 2), dtype=torch.int32), 4)
    with pytest.raises(ValueError, match="page_table"):
        glm_nsa_mla_sm103._check_page_table(torch.zeros((4, 0), dtype=torch.int32), 4)
    with pytest.raises(ValueError, match="page_table"):
        glm_nsa_mla_sm103._check_page_table(torch.zeros((3, 2), dtype=torch.int32), 4)

    # S1: unused __getattr__ re-export shim removed from shared sparse_mla_sm103.
    assert not hasattr(sparse_mla_sm103, "__getattr__")
    assert not hasattr(sparse_mla_sm103, "Sm103GlmNsaSparseMLA")

    # S3 + N1: redundant wrapper removed, helper renamed without unused draft_page_table param.
    assert not hasattr(three_tier_moe, "prepare_transient_trtllm_nvfp4_experts")
    assert not hasattr(glm5_mtp, "map_logical_topk_to_draft_slots")
    sig_topk = inspect.signature(glm5_mtp.prepare_draft_logical_topk)
    assert "draft_page_table" not in sig_topk.parameters
    saved_log = torch.tensor([[0, 1, 2, -1]], dtype=torch.int32)
    saved_len = torch.tensor([3], dtype=torch.int32)
    pos = torch.tensor([3], dtype=torch.int32)
    out_log, out_len = glm5_mtp.prepare_draft_logical_topk(saved_log, saved_len, pos, step_idx=0, topk=4)
    assert out_log.tolist() == [[0, 1, 2, 3]] and out_len.tolist() == [4]


def test_glm5_core_storage_dynamic_va_budget_within_512gib(tmp_path: Path, monkeypatch):
    """Regression test: CoreStorage persistent + STATE_ROWS + KV_PAGES VA stays within 512 GiB."""
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
    from hyperflare_recipes.recipes.glm5 import bootstrap as glm5_bootstrap
    from hyperflare_recipes.recipes.glm5.dflash import GLM5_DFLASH2_EXPECTED
    from hyperflare_recipes.recipes.glm5.pool import continuation_layout, page_bytes, page_specs

    cfg = Glm5Config.from_dict(
        {
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "num_hidden_layers": 78,
            "first_k_dense_replace": 3,
            "num_nextn_predict_layers": 1,
        }
    )
    draft_dict = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": False,
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "num_target_layers": 78,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
        "layer_types": ["sliding_attention"] * 6,
        **GLM5_DFLASH2_EXPECTED,
        "dflash_config": {
            **GLM5_DFLASH2_EXPECTED["dflash_config"],
            "target_layer_ids": [1, 16, 31, 46, 61, 76],
        },
    }
    draft_cfg = DFlash2Config.from_dict(
        draft_dict,
        target_hidden=cfg.hidden_size,
        target_vocabulary=cfg.vocab_size,
        target_layers=78,
        expected=GLM5_DFLASH2_EXPECTED,
    )

    gb300_mem = 256703 << 20  # 250.69 GiB HBM3e
    va_upper_half = 1 << 39  # CoreStorage upper-half VA window: 512 GiB

    for mtp, share, dcfg in (
        (True, True, None),
        (True, False, None),
        (False, True, None),
        (True, True, draft_cfg),
    ):
        specs = tuple(page_specs(cfg, mtp=mtp, index_share_for_mtp_iteration=share, draft_config=dcfg))
        pbytes = page_bytes(cfg, mtp=mtp, index_share_for_mtp_iteration=share, draft_config=dcfg)
        layout = continuation_layout(cfg, mtp=mtp, index_share_for_mtp_iteration=share, draft_config=dcfg)
        state_rows = layout.snapshot_capacity(4 << 30) + 4

        for total_mem in (gb300_mem, 256 << 30, 512 << 30):
            max_pages, max_rows = glm5_bootstrap._dynamic_va_limits(
                total_mem,
                pages=24,
                pbytes=pbytes,
                state_rows=state_rows,
                row_bytes=layout.row_bytes,
            )
            assert max_pages == (min(total_mem, 160 << 30) // pbytes)
            assert max_rows == (min(total_mem, 64 << 30) // layout.row_bytes)
            for granularity in (2 << 20, 32 << 20):
                def _align(n: int, g: int = granularity) -> int:
                    return -(-n // g) * g

                persistent_va = _align(min(total_mem, 1 << 38))
                rows_va = _align(max_rows * layout.row_bytes)
                kv_va = sum(_align(max_pages * shape[0]) for _, shape in specs)
                assert persistent_va + rows_va + kv_va <= va_upper_half

        # Explicitly requested pages exceeding the 160 GiB VA cap are still honored.
        huge_pages = (160 << 30) // pbytes + 17
        capped_pages, _ = glm5_bootstrap._dynamic_va_limits(
            gb300_mem,
            pages=huge_pages,
            pbytes=pbytes,
            state_rows=state_rows,
            row_bytes=layout.row_bytes,
        )
        assert capped_pages == huge_pages

    # Also verify prepare_rank passes the 160 GiB page cap and 64 GiB row cap into ContinuationPool.allocate.
    class _StopAfterPool(RuntimeError):
        pass

    class _DummyStorage:
        host_allocate = staticmethod(lambda *a, **kw: SimpleNamespace(device_view=torch.zeros((1,), dtype=torch.uint8)))

        @contextmanager
        def transient(self, *, allow_pinned: bool = False):
            del allow_pinned
            yield

    captured: dict[str, int] = {}

    class _SpyPool:
        @classmethod
        def allocate(cls, *a, maximum_pages=None, maximum_rows=None, **kw):
            del a, kw
            captured["maximum_pages"] = int(maximum_pages)
            captured["maximum_rows"] = int(maximum_rows)
            raise _StopAfterPool()

    placement_json = json.dumps({"default": {"counts": [256, 0, 0]}, "dynamic_mover": {"enabled": False}})
    prep_cfg = glm5_bootstrap.PreparationConfig(
        parameters=Glm5Parameters(
            max_concurrency=1,
            prefill_chunk=64,
            speculation=None,
            tier_placement_json=placement_json,
        ),
        devices=(0,),
        context=256,
        pages=4,
        chat_template={"text": "", "sha256": "0" * 64},
    )
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "mem_get_info", lambda _d: (gb300_mem // 2, gb300_mem))
    monkeypatch.setattr(
        glm5_bootstrap,
        "inspect_indexed_checkpoint",
        lambda _p: SimpleNamespace(metadata_path=tmp_path, shards=()),
    )
    monkeypatch.setattr(Glm5Config, "load", classmethod(lambda cls, _p: cfg))
    monkeypatch.setattr(
        glm5_bootstrap,
        "load_rank0_weights",
        lambda *a, **kw: SimpleNamespace(layers=(), mtp=None, draft=None, head=torch.zeros((1, 1)), allocated_bytes=0),
    )
    monkeypatch.setattr(glm5_bootstrap, "ContinuationPool", _SpyPool)
    monkeypatch.setattr(glm5_bootstrap, "release_unused", lambda: None)

    with pytest.raises(_StopAfterPool):
        glm5_bootstrap.prepare_rank(tmp_path, prep_cfg, rank=0, group=None, progress=None, core_storage=_DummyStorage())

    expected_pbytes = page_bytes(cfg, mtp=False, index_share_for_mtp_iteration=True, draft_config=None)
    expected_layout = continuation_layout(cfg, mtp=False, index_share_for_mtp_iteration=True, draft_config=None)
    assert captured["maximum_pages"] == (160 << 30) // expected_pbytes
    assert captured["maximum_rows"] == (64 << 30) // expected_layout.row_bytes


def test_glm5_dflash2_default_placement_fits_single_gb300(tmp_path: Path, monkeypatch):
    """Regression test: default DFlash2 tier placement (130 HBM / 126 Grace) fits single 256 GiB GB300 at C=16."""
    from dataclasses import replace

    from ignition import planning
    from hyperflare_recipes.components.three_tier_moe import DEFAULT_TP1_PARALLAX_DFLASH2_COUNTS
    from hyperflare_recipes.recipes.glm5 import bootstrap as glm5_bootstrap

    draft_dir = tmp_path / "dflash2-draft"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text("{}")

    base_spec = GLM5_RECIPE.parameters.speculation
    assert base_spec is not None
    dflash_params = replace(
        GLM5_RECIPE.parameters,
        speculation=replace(
            base_spec,
            method="dflash2",
            packed_verification=True,
            graph_budget=64,
            token_capacity=16,
        ),
        draft_checkpoint=str(draft_dir),
    )
    dflash_params.validate(ParameterContext(world_size=1))

    # Default DFlash2 placement shifts 4 experts/layer to Grace C2C across the 75 target MoE layers.
    placement = dflash_params._resolved_placement()
    assert (placement.max_tier1_experts, placement.max_tier2_experts, placement.max_tier3_experts) == (
        DEFAULT_TP1_PARALLAX_DFLASH2_COUNTS
    )
    assert len(placement.layers) == 75
    assert 78 not in placement.layers

    # Explicit --tier-placement-json still overrides the DFlash2 default counts.
    override_params = replace(
        dflash_params,
        tier_placement_json=json.dumps({"default": {"counts": [128, 0, 128]}}),
    )
    override_placement = override_params._resolved_placement()
    assert (
        override_placement.max_tier1_experts,
        override_placement.max_tier2_experts,
        override_placement.max_tier3_experts,
    ) == (128, 0, 128)

    # Single GB300 with 249.9 GiB free HBM plans cleanly at default max_concurrency=16.
    gb300 = planning.Gpu(0, "NVIDIA GB300", "GPU-0000", 256703 << 20, int(249.9 * (1 << 30)), (10, 3))
    plan = planning.plan(
        GLM5_RECIPE,
        GLM5_RECIPE.checkpoints[0],
        (gb300,),
        selected=(0,),
        parameters=dflash_params,
        reserve_bytes=0,
    )
    assert plan.world_size == 1
    assert plan.concurrency == 16
    assert plan.minimum_pages == 16 * (8192 // 64)

    # bootstrap.prepare_rank passes the exact same DEFAULT_TP1_PARALLAX_DFLASH2_COUNTS for DFlash2.
    class _StopAfterPlacement(RuntimeError):
        pass

    seen_defaults: list[tuple[int, int, int]] = []

    def _spy_resolve(*args, default_counts=None, **kwargs):
        del args, kwargs
        seen_defaults.append(default_counts)
        raise _StopAfterPlacement()

    cfg = Glm5Config.from_dict(
        {
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "num_hidden_layers": 78,
            "first_k_dense_replace": 3,
            "num_nextn_predict_layers": 1,
        }
    )
    prep_cfg = glm5_bootstrap.PreparationConfig(
        parameters=dflash_params,
        devices=(0,),
        context=4096,
        draft_snapshot=draft_dir,
        chat_template={"text": "", "sha256": "0" * 64},
    )
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(
        glm5_bootstrap,
        "inspect_indexed_checkpoint",
        lambda _p: SimpleNamespace(metadata_path=tmp_path, shards=()),
    )
    monkeypatch.setattr(Glm5Config, "load", classmethod(lambda cls, _p: cfg))
    monkeypatch.setattr(glm5_bootstrap, "load_glm5_dflash2_config", lambda *a, **kw: SimpleNamespace(text={}))
    monkeypatch.setattr(glm5_bootstrap, "resolve_tier_placement", _spy_resolve)

    with pytest.raises(_StopAfterPlacement):
        glm5_bootstrap.prepare_rank(tmp_path, prep_cfg, rank=0, group=None, progress=None, core_storage=None)
    assert seen_defaults == [DEFAULT_TP1_PARALLAX_DFLASH2_COUNTS]


def test_glm5_cli_speculative_graph_budget_dflash2_and_rejections(tmp_path: Path):
    """Real CLI parse_args + resolve_parameters accepts --speculative-graph-budget for dflash2 and rejects mtp/--no-mtp."""
    from ignition.cli import parse_args, preparation
    from hyperflare_recipes.recipes import recipes as all_recipes, resolve as resolve_model

    draft_dir = tmp_path / "dflash2-draft"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text("{}")

    model = resolve_model("glm-5.3-nvfp4")
    all_r = all_recipes()

    def _run_cli(*argv: str):
        args = parse_args(["export", *argv], recipes=all_r)
        return preparation.resolve_parameters(model, args)

    # DFlash2 accepts explicit --speculative-graph-budget (both model-first and flags-before-model).
    p_explicit = _run_cli(
        "glm-5.3-nvfp4",
        "--speculative-method", "dflash2",
        "--draft-checkpoint", str(draft_dir),
        "--speculative-graph-budget", "32",
    )
    assert p_explicit.speculation is not None
    assert p_explicit.speculation.method == "dflash2"
    assert p_explicit.speculation.packed_verification is True
    assert p_explicit.speculation.graph_budget == 32
    assert p_explicit.speculation.token_capacity == 16

    p_before_model = _run_cli(
        "--speculative-graph-budget", "24",
        "--speculative-method", "dflash2",
        "--draft-checkpoint", str(draft_dir),
        "glm-5.3-nvfp4",
    )
    assert p_before_model.speculation is not None
    assert p_before_model.speculation.packed_verification is True
    assert p_before_model.speculation.graph_budget == 24
    assert p_before_model.speculation.token_capacity == 16

    # DFlash2 without --speculative-graph-budget defaults to graph_budget=64 and token_capacity=16.
    p_default_dflash = _run_cli(
        "glm-5.3-nvfp4",
        "--speculative-method", "dflash2",
        "--draft-checkpoint", str(draft_dir),
    )
    assert p_default_dflash.speculation is not None
    assert p_default_dflash.speculation.packed_verification is True
    assert p_default_dflash.speculation.graph_budget == 64
    assert p_default_dflash.speculation.token_capacity == 16

    # Explicit --speculative-token-capacity overrides the TP1 Parallax M<=16 default.
    p_custom_cap = _run_cli(
        "glm-5.3-nvfp4",
        "--speculative-method", "dflash2",
        "--draft-checkpoint", str(draft_dir),
        "--speculative-token-capacity", "32",
        "--speculative-graph-budget", "24",
    )
    assert p_custom_cap.speculation is not None
    assert p_custom_cap.speculation.token_capacity == 32
    assert p_custom_cap.speculation.graph_budget == 24

    # Default legacy MTP stays unpacked with graph_budget=None.
    p_default_mtp = _run_cli("glm-5.3-nvfp4")
    assert p_default_mtp.speculation is not None
    assert p_default_mtp.speculation.method == "mtp"
    assert p_default_mtp.speculation.packed_verification is False
    assert p_default_mtp.speculation.graph_budget is None
    assert p_default_mtp.speculation.token_capacity == 64

    # Non-positive graph budget is rejected.
    with pytest.raises(UsageError, match="positive integer"):
        _run_cli(
            "glm-5.3-nvfp4",
            "--speculative-method", "dflash2",
            "--draft-checkpoint", str(draft_dir),
            "--speculative-graph-budget", "0",
        )

    # Legacy MTP, --no-mtp, and --mtp-draft-tokens 0 reject --speculative-graph-budget with UsageError.
    for extra_flags, match in (
        (("--speculative-graph-budget", "32"), "packed"),
        (("--speculative-method", "mtp", "--speculative-graph-budget", "32"), "packed"),
        (("--no-mtp", "--speculative-graph-budget", "32"), "cannot accompany"),
        (("--mtp-draft-tokens", "0", "--speculative-graph-budget", "32"), "packed"),
        (("--speculative-method", "dflash2", "--mtp-draft-tokens", "0", "--speculative-graph-budget", "32"), "packed"),
    ):
        with pytest.raises(UsageError, match=match):
            _run_cli("glm-5.3-nvfp4", *extra_flags)


def test_glm5_speculative_round_draft_logits_dtype_matches_head(monkeypatch):
    """PreparedSpeculativeRound.prepare() matches draft_logits_ex dtype to lm_head / draft_steps[0].logit_dtype."""
    from hyperflare_recipes.recipes.glm5 import mtp as glm5_mtp

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.probabilities = torch.zeros((2, 3, 16), dtype=torch.float32)
            self.valid = torch.zeros((2, 3), dtype=torch.bool)
            self.output = torch.zeros((2,), dtype=torch.int64)

        def prepare(self):
            return None

        def functional(self, session=None):
            del session
            return self

    seen_draft_dtypes: list[torch.dtype] = []

    class _SpyDraftDistribution(_StubOp):
        def __init__(self, logits, *args, **kwargs):
            seen_draft_dtypes.append(logits.dtype)
            super().__init__(logits, *args, **kwargs)

    monkeypatch.setattr(glm5_mtp, "PreparedSpeculativeDistributions", _StubOp)
    monkeypatch.setattr(glm5_mtp, "PreparedDraftDistribution", _SpyDraftDistribution)
    monkeypatch.setattr(glm5_mtp, "PreparedStochasticVerification", _StubOp)
    monkeypatch.setattr(glm5_mtp, "PreparedSpeculativeCommit", _StubOp)

    for head, expected_dtype in (
        (torch.zeros((16, 8), dtype=torch.bfloat16), torch.float32),
        (SimpleNamespace(quantized="mxfp8"), torch.bfloat16),
    ):
        seen_draft_dtypes.clear()
        sround = object.__new__(glm5_mtp.PreparedSpeculativeRound)
        sround.operations = None
        sround.batch = 2
        sround.width = 3
        sround.owner = SimpleNamespace(
            weights=SimpleNamespace(head=head),
            pool=SimpleNamespace(backing=torch.zeros((1,), dtype=torch.uint8)),
            requests=SimpleNamespace(vocab_size=16, capacity=4),
            inputs=SimpleNamespace(
                row_slot_ids=torch.zeros((4,), dtype=torch.int32),
                row_generations=torch.zeros((4,), dtype=torch.int64),
                live_rows=torch.tensor([1], dtype=torch.int32),
                query_lengths=torch.ones((4,), dtype=torch.int32),
            ),
            rng=SimpleNamespace(),
            completion=SimpleNamespace(),
            frame=SimpleNamespace(),
            sequence=SimpleNamespace(),
            session=SimpleNamespace(),
        )
        sround.decoder = SimpleNamespace(
            scratch=SimpleNamespace(logits=torch.zeros((2 * 3, 16), dtype=expected_dtype)),
            release_outputs=lambda: None,
        )
        sround.draft_steps = (
            SimpleNamespace(logit_dtype=expected_dtype),
            SimpleNamespace(logit_dtype=expected_dtype),
        )
        sround.sampling_scratch = {
            "target": {"t": torch.zeros((2, 3, 16), dtype=torch.float32)},
            "proposal": {"p": torch.zeros((2, 1, 16), dtype=torch.float32)},
            "verify": {"v": torch.zeros((2,), dtype=torch.int32)},
        }
        sround.candidates = torch.zeros((2, 3), dtype=torch.int64)
        sround.drafts = torch.zeros((2, 2), dtype=torch.int64)
        sround.probabilities = torch.zeros((2, 2, 16), dtype=torch.float32)
        sround.valid = torch.zeros((2, 2), dtype=torch.bool)
        sround.seed = torch.zeros((2,), dtype=torch.int64)
        sround.offset = torch.zeros((2,), dtype=torch.int64)
        sround.sampled = torch.zeros((2,), dtype=torch.int64)
        sround.validator = SimpleNamespace(functional=lambda: None)
        sround.target_meta_ex = None

        sround.prepare()
        assert seen_draft_dtypes == [expected_dtype, expected_dtype]

    # width=1 (empty draft_steps) also resolves cleanly without IndexError.
    seen_draft_dtypes.clear()
    sround_w1 = object.__new__(glm5_mtp.PreparedSpeculativeRound)
    sround_w1.operations = None
    sround_w1.batch = 2
    sround_w1.width = 1
    sround_w1.owner = SimpleNamespace(
        weights=SimpleNamespace(head=SimpleNamespace(quantized="mxfp8")),
        pool=SimpleNamespace(backing=torch.zeros((1,), dtype=torch.uint8)),
        requests=SimpleNamespace(vocab_size=16, capacity=4),
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros((4,), dtype=torch.int32),
            row_generations=torch.zeros((4,), dtype=torch.int64),
            live_rows=torch.tensor([1], dtype=torch.int32),
            query_lengths=torch.ones((4,), dtype=torch.int32),
        ),
        rng=SimpleNamespace(),
        completion=SimpleNamespace(),
        frame=SimpleNamespace(),
        sequence=SimpleNamespace(),
        session=SimpleNamespace(),
    )
    sround_w1.decoder = SimpleNamespace(
        scratch=SimpleNamespace(logits=torch.zeros((2, 16), dtype=torch.bfloat16)),
        release_outputs=lambda: None,
    )
    sround_w1.draft_steps = ()
    sround_w1.sampling_scratch = {
        "target": {"t": torch.zeros((2, 1, 16), dtype=torch.float32)},
        "verify": {"v": torch.zeros((2,), dtype=torch.int32)},
    }
    sround_w1.candidates = torch.zeros((2, 1), dtype=torch.int64)
    sround_w1.drafts = torch.zeros((2, 0), dtype=torch.int64)
    sround_w1.probabilities = torch.zeros((2, 0, 16), dtype=torch.float32)
    sround_w1.valid = torch.zeros((2, 0), dtype=torch.bool)
    sround_w1.seed = torch.zeros((2,), dtype=torch.int64)
    sround_w1.offset = torch.zeros((2,), dtype=torch.int64)
    sround_w1.sampled = torch.zeros((2,), dtype=torch.int64)
    sround_w1.validator = SimpleNamespace(functional=lambda: None)
    sround_w1.target_meta_ex = None
    sround_w1.prepare()
    assert seen_draft_dtypes == []


def test_glm5_speculative_round_bad_draft_masks_inactive_rows():
    """PreparedSpeculativeRound bad_draft only flags submitted, resident RUNNING rows."""
    from ignition.components.sampling import ERROR, RUNNING
    from hyperflare_recipes.recipes.glm5 import mtp as glm5_mtp

    class _StopAfterValidation(RuntimeError):
        pass

    def _run_validation(
        *,
        row_slot_ids: list[int],
        row_generations: list[int],
        live_rows: int,
        query_lengths: list[int],
        consumed_tokens: list[int],
        req_generations: list[int],
        req_status: list[int],
        draft_tables: list[list[int]],
        page_capacity: int = 8,
    ) -> list[float]:
        capacity = len(consumed_tokens)
        blocks = len(draft_tables[0])
        captured: list[torch.Tensor] = []

        def _capture_validation(v: torch.Tensor) -> torch.Tensor:
            captured.append(v.clone())
            return v

        def _stop_begin(_totals, *, present):
            del present
            raise _StopAfterValidation()

        sround = object.__new__(glm5_mtp.PreparedSpeculativeRound)
        sround.batch = len(row_slot_ids)
        sround.width = 3
        sround.blocks = blocks
        sround.operations = (None, (), None, None)
        sround.validation = _capture_validation
        sround.validator = SimpleNamespace(
            validate=lambda: (
                torch.zeros((1, max(8, 2 * capacity)), dtype=torch.bfloat16),
                torch.ones((capacity,), dtype=torch.bool),
            ),
            begin=_stop_begin,
        )
        sround.owner = SimpleNamespace(
            weights=SimpleNamespace(config=SimpleNamespace(hidden_size=16)),
            pool=SimpleNamespace(
                backing=torch.zeros((1,), dtype=torch.uint8),
                memory_capacity=torch.tensor([16, page_capacity], dtype=torch.int64),
            ),
            requests=SimpleNamespace(
                capacity=capacity,
                consumed_tokens=torch.tensor(consumed_tokens, dtype=torch.int64),
                generation=torch.tensor(req_generations, dtype=torch.int64),
                status=torch.tensor(req_status, dtype=torch.int32),
            ),
            inputs=SimpleNamespace(
                row_slot_ids=torch.tensor(row_slot_ids, dtype=torch.int32),
                row_generations=torch.tensor(row_generations, dtype=torch.int64),
                live_rows=torch.tensor([live_rows], dtype=torch.int32),
                query_lengths=torch.tensor(query_lengths, dtype=torch.int32),
            ),
            draft_tables=torch.tensor(draft_tables, dtype=torch.int32),
        )
        with pytest.raises(_StopAfterValidation):
            sround()
        assert len(captured) == 1
        return [float(x) for x in captured[0][0, :capacity].tolist()]

    # 1. Trailing inactive row (>= live_rows) carrying a stale live slot ID and huge query length
    #    must NOT taint the active slot.
    flags = _run_validation(
        row_slot_ids=[0, 0, 1, 2],
        row_generations=[7, 7, 1, 1],
        live_rows=1,
        query_lengths=[3, 128, 3, 3],
        consumed_tokens=[1, 1, 1, 1],
        req_generations=[7, 1, 1, 1],
        req_status=[RUNNING, RUNNING, RUNNING, RUNNING],
        draft_tables=[
            [2, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
        ],
    )
    assert flags == [0.0, 0.0, 0.0, 0.0]

    # 2. Submitted row with stale generation, non-RUNNING status, or out-of-range slot (-1 / >= cap)
    #    must NOT flag any slot.
    flags = _run_validation(
        row_slot_ids=[0, 0, 1, -1],
        row_generations=[7, 99, 5, 7],
        live_rows=4,
        query_lengths=[3, 128, 3, 128],
        consumed_tokens=[1, 1, 1, 1],
        req_generations=[7, 5, 1, 1],
        req_status=[RUNNING, ERROR, RUNNING, RUNNING],
        draft_tables=[
            [2, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
        ],
    )
    assert flags == [0.0, 0.0, 0.0, 0.0]

    # 3. Genuine bad draft page (< 0 or >= page_capacity) on a submitted, resident RUNNING row
    #    flags only the offending slot while leaving healthy slots untouched.
    flags = _run_validation(
        row_slot_ids=[0, 1, 2, 3],
        row_generations=[7, 5, 3, 1],
        live_rows=3,
        query_lengths=[3, 3, 3, 3],
        consumed_tokens=[1, 1, 1, 1],
        req_generations=[7, 5, 3, 1],
        req_status=[RUNNING, RUNNING, RUNNING, RUNNING],
        draft_tables=[
            [2, -1, -1, -1],  # healthy
            [-1, -1, -1, -1],  # invalid negative page on active resident RUNNING row
            [8, -1, -1, -1],  # invalid out-of-capacity page (== page_capacity=8)
            [-1, -1, -1, -1],  # inactive trailing row (>= live_rows)
        ],
        page_capacity=8,
    )
    assert flags == [0.0, 1.0, 1.0, 0.0]


def test_kuiper_megamoe_coresidency_lane_and_abi_contracts():
    """Verify SM co-residency, lane_clusters pre-route validation, fail-closed timeout default, and 184B/216B/80B ABIs."""
    # SM co-residency guard: requires even_sms >= route_nr + max_tokens (48 + 64 = 112 by default).
    assert mega_mod.GLM53_ROUTE_NR == 48
    assert mega_mod.validate_route_coresidency_sms(152, max_tokens=64) == 152
    assert mega_mod.validate_route_coresidency_sms(113, max_tokens=64) == 112
    assert mega_mod.validate_route_coresidency_sms(56, max_tokens=8) == 56
    with pytest.raises(ValueError, match="co-residency"):
        mega_mod.validate_route_coresidency_sms(111, max_tokens=64)
    with pytest.raises(ValueError, match="co-residency"):
        mega_mod.validate_route_coresidency_sms(48, max_tokens=64)
    with pytest.raises(ValueError, match=">= 4 even"):
        mega_mod.validate_route_coresidency_sms(2, max_tokens=8)

    # Fail-closed default on production Mode-1 timeouts.
    assert mega_mod.DEFAULT_MEGA_TRAP_ON_TIMEOUT is True
    assert mega_mod.PreparedKuiperMegaLayer(runtime=None, weights=None).trap_on_timeout is True

    # Lane-cluster validation: requires 1 <= lane_clusters < sms // 2.
    assert mega_mod.validate_mega_lane_clusters(4, 152) == 4
    assert mega_mod.validate_mega_lane_clusters(31, 64) == 31
    assert mega_mod.validate_mega_lane_clusters(1, 4) == 1
    for bad_lane, sms in ((0, 64), (-1, 64), (32, 64), (56, 112), (1, 2)):
        with pytest.raises(ValueError):
            mega_mod.validate_mega_lane_clusters(bad_lane, sms)

    # PreparedKuiperMegaLayer.__post_init__ rejects invalid lane_clusters when runtime is bound.
    with pytest.raises(ValueError, match="lane_clusters"):
        mega_mod.PreparedKuiperMegaLayer(
            runtime=SimpleNamespace(sms=64),  # type: ignore[arg-type]
            weights=object(),  # type: ignore[arg-type]
            lane_clusters=32,
        )

    # _glm53_nvfp4_megamoe must reject invalid lane_clusters BEFORE launch_route mutates layer_epoch.
    route_calls = 0
    mega_calls = 0
    layer_epoch = torch.zeros((1,), dtype=torch.int32)

    class _SpyRuntime:
        H = mega_mod.GLM53_HIDDEN
        sms = 64

        def launch_route(self, **_kw):
            nonlocal route_calls
            route_calls += 1
            layer_epoch.add_(1)

        def launch_mega(self, *_a, **_kw):
            nonlocal mega_calls
            mega_calls += 1

    bound_layer = mega_mod.PreparedKuiperMegaLayer(
        runtime=_SpyRuntime(),  # type: ignore[arg-type]
        weights=object(),  # type: ignore[arg-type]
        lane_clusters=4,
    )
    bound_layer.lane_clusters = 32  # invalid for sms=64 (max 31)
    x = torch.zeros((2, mega_mod.GLM53_HIDDEN), dtype=torch.bfloat16)
    router_w = torch.zeros((mega_mod.GLM53_EXPERTS, mega_mod.GLM53_HIDDEN), dtype=torch.bfloat16)
    a1 = torch.ones((1,), dtype=torch.float32)
    g2r0 = torch.arange(mega_mod.GLM53_EXPERTS, dtype=torch.int32)
    live = torch.full((mega_mod.GLM53_EXPERTS,), -1, dtype=torch.int32)
    with pytest.raises(ValueError, match="lane_clusters"):
        torch.ops.flare.glm53_nvfp4_megamoe(
            bound_layer.handle,
            x,
            router_w,
            None,
            a1,
            None,
            None,
            g2r0,
            live,
            None,
            None,
            layer_epoch,
            None,
            None,
            True,
        )
    assert route_calls == 0
    assert mega_calls == 0
    assert int(layer_epoch.item()) == 0

    # Dead RTX done-word proxy and RTX route plumbing removed from ABI and Python API.
    mega_fields = [name for name, _ in mega_mod.MegaArgs._fields_]
    assert not ({"extra", "extra_done", "frame_index", "frame_bytes", "stamps", "rtx_timeout_ns"} & set(mega_fields))
    assert "wait_timeout_ns" in mega_fields
    assert ctypes.sizeof(mega_mod.MegaArgs) == 184
    assert ctypes.sizeof(mega_mod.MegaOut) == 80
    assert ctypes.sizeof(mega_mod.RouteArgs) == 216
    assert not hasattr(mega_mod, "ERR_RTX_DONE_TIMEOUT")
    assert not hasattr(mega_mod, "TIER_RTX")
    assert not hasattr(mega_mod, "ROUTE_F_COUNT")
    launch_mega_params = inspect.signature(mega_mod.Glm53MegaRuntime.launch_mega).parameters
    assert "extra_override" not in launch_mega_params
    assert "extra_done_override" not in launch_mega_params
    assert "layer" not in launch_mega_params
    assert "wait_timeout_ns" in launch_mega_params
    assert "wait_timeout_ns" in mega_mod.PreparedKuiperMegaLayer.__dataclass_fields__


def test_glm5_debug_serve_tier3_fail_fast_and_explicit_pages_va_validation(tmp_path: Path, monkeypatch):
    """Verify SF2 (debug-serve Tier-3/mover & CUDA host_allocator fail-fast) and SF4 (160 GiB --pages cap)."""
    from hyperflare_recipes.recipes.glm5 import bootstrap as glm5_bootstrap

    # SF4 helper: exact 160 GiB CoreStorage KV-page VA ceilings.
    gb300_mem = 256 << 30
    glm5_bootstrap._validate_explicit_kv_pages(49_765, total_mem=gb300_mem, pbytes=3_452_160)
    with pytest.raises(UsageError, match="160 GiB"):
        glm5_bootstrap._validate_explicit_kv_pages(49_766, total_mem=gb300_mem, pbytes=3_452_160)
    glm5_bootstrap._validate_explicit_kv_pages(49_167, total_mem=gb300_mem, pbytes=3_494_144)
    with pytest.raises(UsageError, match="160 GiB"):
        glm5_bootstrap._validate_explicit_kv_pages(49_168, total_mem=gb300_mem, pbytes=3_494_144)

    # SF2: prepare_rank rejects core_storage=None when Tier-3 Grace experts are present, even with dynamic_mover=False.
    cfg = Glm5Config.from_dict(
        {
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "num_hidden_layers": 4,
            "first_k_dense_replace": 3,
            "num_nextn_predict_layers": 0,
        }
    )
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(
        glm5_bootstrap,
        "inspect_indexed_checkpoint",
        lambda _p: SimpleNamespace(metadata_path=tmp_path, shards=()),
    )
    monkeypatch.setattr(Glm5Config, "load", classmethod(lambda cls, _p: cfg))

    for placement_dict in (
        {"default": {"counts": [134, 0, 122]}, "dynamic_mover": {"enabled": False}},
        {"default": {"counts": [134, 0, 122]}, "dynamic_mover": {"enabled": True}},
    ):
        prep_cfg = glm5_bootstrap.PreparationConfig(
            parameters=Glm5Parameters(
                max_concurrency=1,
                prefill_chunk=64,
                speculation=None,
                tier_placement_json=json.dumps(placement_dict),
            ),
            devices=(0,),
            context=256,
            pages=4,
            chat_template={"text": "", "sha256": "0" * 64},
        )
        with pytest.raises(UsageError, match="CoreStorage"):
            glm5_bootstrap.prepare_rank(tmp_path, prep_cfg, rank=0, group=None, progress=None, core_storage=None)

    # SF2: Grace builders refuse host_allocator=None on CUDA devices (no silent HBM OOM fallback).
    fake_cold = SimpleNamespace(
        w13=torch.zeros((2, 8, 8), dtype=torch.uint8),
        w13_scale=torch.zeros((2, 8, 2), dtype=torch.uint8),
        w2=torch.zeros((2, 8, 4), dtype=torch.uint8),
        w2_scale=torch.zeros((2, 8, 1), dtype=torch.uint8),
        input_global_scale=torch.ones((1,), dtype=torch.float32),
        output1_scale=torch.ones((2,), dtype=torch.float32),
        output1_gate_scale=torch.ones((2,), dtype=torch.float32),
        output2_scale=torch.ones((2,), dtype=torch.float32),
        gate_alpha=torch.ones((2,), dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="host_allocator"):
        three_tier_moe.build_grace_trtllm_nvfp4_experts_from_parts(
            cold_trtllm=fake_cold,
            host_allocator=None,
            layer_name="layer3",
            device=torch.device("cuda", 0),
        )

    import types

    fake_cute_utils = types.ModuleType("flashinfer.cute_dsl.utils")
    fake_cute_utils.convert_sf_to_mma_layout = lambda t, **_kw: t
    fake_cute_dsl = types.ModuleType("flashinfer.cute_dsl")
    fake_cute_dsl.__path__ = []
    fake_cute_dsl.utils = fake_cute_utils
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl", fake_cute_dsl)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.utils", fake_cute_utils)
    monkeypatch.setattr(
        moe_sm103,
        "prepare_cute_w4a16_experts",
        lambda w13, s13, w2, s2, w13_g, w2_g, **_kw: moe_sm103.CuteW4A16Experts(
            w13=w13,
            w13_scale=s13,
            w13_alpha=w13_g,
            w2=w2,
            w2_scale=s2,
            w2_alpha=w2_g,
            scale_storage=(s13, s2),
            swiglu_limit=None,
        ),
    )
    with pytest.raises(ValueError, match="host_allocator"):
        three_tier_moe.build_grace_cute_w4a16_experts(
            torch.zeros((2, 256, 32), dtype=torch.uint8),
            torch.zeros((2, 256, 4), dtype=torch.uint8),
            torch.zeros((2, 64, 64), dtype=torch.uint8),
            torch.zeros((2, 64, 8), dtype=torch.uint8),
            (torch.ones((2,)), torch.ones((2,)), torch.ones((2,)), torch.ones((2,))),
            host_allocator=None,
            layer_name="layer78",
            device=torch.device("cuda", 0),
        )

    # SF4: prepare_rank rejects explicit --pages exceeding 160 GiB CoreStorage VA ceiling before ContinuationPool.allocate.
    class _DummyStorage:
        host_allocate = staticmethod(lambda *a, **kw: SimpleNamespace(device_view=torch.zeros((1,), dtype=torch.uint8)))

        @contextmanager
        def transient(self, *, allow_pinned: bool = False):
            del allow_pinned
            yield

    cfg_full = Glm5Config.from_dict(
        {
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "num_hidden_layers": 78,
            "first_k_dense_replace": 3,
            "num_nextn_predict_layers": 1,
        }
    )
    monkeypatch.setattr(Glm5Config, "load", classmethod(lambda cls, _p: cfg_full))
    monkeypatch.setattr(glm5_bootstrap.torch.cuda, "mem_get_info", lambda _d: (gb300_mem // 2, gb300_mem))
    monkeypatch.setattr(
        glm5_bootstrap,
        "load_rank0_weights",
        lambda *a, **kw: SimpleNamespace(layers=(), mtp=None, draft=None, head=torch.zeros((1, 1)), allocated_bytes=0),
    )
    monkeypatch.setattr(glm5_bootstrap, "release_unused", lambda: None)
    oversized_cfg = glm5_bootstrap.PreparationConfig(
        parameters=Glm5Parameters(
            max_concurrency=1,
            prefill_chunk=64,
            speculation=None,
            tier_placement_json=json.dumps({"default": {"counts": [256, 0, 0]}, "dynamic_mover": {"enabled": False}}),
        ),
        devices=(0,),
        context=256,
        pages=50_000,
        chat_template={"text": "", "sha256": "0" * 64},
    )
    with pytest.raises(UsageError, match="KV-page VA ceiling"):
        glm5_bootstrap.prepare_rank(tmp_path, oversized_cfg, rank=0, group=None, progress=None, core_storage=_DummyStorage())


def test_parallax_stager_stage_in_flight_latch_order_and_no_unused_snap_buffers(monkeypatch):
    """Verify stage_in_flight latched before _parallax_mark_pred_cold_kernel, balanced +1/-1, and no unused snap buffers."""
    stager = ParallaxPrefillStager(
        max_staged_rows=4,
        hidden_size=64,
        intermediate_size=64,
        max_r0_experts=8,
        max_host_experts=6,
        device=torch.device("cpu"),
    )
    assert not hasattr(stager, "_snap_cold_ids")
    assert not hasattr(stager, "_snap_cold_map")
    assert not hasattr(stager, "_snap_cold_count")

    # Unused standalone flare::kuiper_prefill_snapshot / flare::kuiper_prefill_exit custom ops are removed.
    from hyperflare_recipes.components import sm103_expert_mover as mover_mod

    assert not hasattr(mover_mod, "kuiper_prefill_snapshot")
    assert not hasattr(mover_mod, "kuiper_prefill_exit")
    assert not hasattr(torch.ops.flare, "kuiper_prefill_snapshot")
    assert not hasattr(torch.ops.flare, "kuiper_prefill_exit")

    # Spy CUDA call sequence across pre-attn prefetch -> delta remap -> exit+wait for both use_pre_attn modes.
    events: list[tuple[str, object]] = []

    class _SpyBinding:
        def launch_stage_in_flight_latch(self, qhdr):
            events.append(("latch", int(qhdr.numel())))

        def launch_selective_stage_request(self, qhdr, layer_idx, *args, **kwargs):
            del qhdr, args, kwargs
            events.append(("stage_req", int(layer_idx)))

        def launch_kuiper_prefill_snapshot(self, live, ep, qhdr, snap):
            del live, ep, snap
            events.append(("snapshot", int(qhdr.numel())))

        def launch_kuiper_prefill_exit(self, ep, qhdr):
            del ep
            events.append(("exit", int(qhdr.numel())))

        def launch_wait_stage_complete(self, qhdr, req_seq):
            del qhdr
            events.append(("wait_stage", id(req_seq)))

    class _SpyKernel:
        def __init__(self, name: str):
            self.name = name

        def __getitem__(self, _grid):
            def _launch(*_a, **_kw):
                events.append((self.name, None))
            return _launch

    class _FakeCudaTensor:
        device = SimpleNamespace(type="cuda")

        def __init__(self, n: int):
            self._n = n

        def numel(self) -> int:
            return self._n

    spy_binding = _SpyBinding()
    binding_handle = register_mover_binding(spy_binding)
    try:
        qhdr = torch.zeros((QUEUE_HEADER_BYTES,), dtype=torch.uint8)
        dyn = three_tier_moe.KuiperDynamicTier(
            global_to_r0_map=torch.arange(8, dtype=torch.int32),
            live_slot_map=torch.tensor([0, 1, -1, -1, -1, -1, 2, 3], dtype=torch.int32),
            slot_owner=torch.tensor([0, 1, 6, 7], dtype=torch.int32),
            layer_epoch=torch.zeros((1,), dtype=torch.int32),
            host_scalars=torch.ones((6, 4), dtype=torch.float32),
            host_planes=(torch.zeros((6, 16), dtype=torch.uint8),) * 4,
            plane_row_bytes=(16, 16, 16, 16),
            num_r0_experts=8,
            num_hbm_slots=4,
            num_host_experts=6,
            max_cold=4,
            mover_layer_idx=0,
            mover_binding_handle=binding_handle,
            queue_header=qhdr,
        )
        stager.register_layer(3, SimpleNamespace(grace_preformatted_trtllm=True, trtllm=object()), dyn)
        stager.device = SimpleNamespace(type="cuda")

        monkeypatch.setattr(three_tier_moe, "_parallax_mark_pred_cold_kernel", _SpyKernel("mark_pred"))
        monkeypatch.setattr(three_tier_moe, "_parallax_compact_pred_list_kernel", _SpyKernel("compact_pred"))
        monkeypatch.setattr(three_tier_moe, "_parallax_mark_and_split_hbm_kernel", _SpyKernel("mark_split"))
        monkeypatch.setattr(three_tier_moe, "_parallax_compact_delta_and_scalars_kernel", _SpyKernel("compact_delta"))
        monkeypatch.setattr(three_tier_moe, "_parallax_remap_cold_routes_kernel", _SpyKernel("remap_cold"))
        monkeypatch.setattr(
            three_tier_moe.torch,
            "empty",
            lambda shape, **kw: torch.zeros(shape, dtype=kw.get("dtype", torch.uint8)),
        )

        # Case 1: use_pre_attn=True -> latch before mark_pred; snapshot gets empty qhdr (0); exit gets full qhdr.
        stager.do_pre_attn_prefetch(3, _FakeCudaTensor(64), 8)
        stager.do_delta_and_remap(
            3, _FakeCudaTensor(64), None, None, None, None, None, 8, use_pre_attn=True
        )
        stager.do_exit_hbm_and_wait_stage(3, use_pre_attn=True)
        names = [e[0] for e in events]
        assert names.index("latch") < names.index("mark_pred")
        snap_ev = next(e for e in events if e[0] == "snapshot")
        assert snap_ev == ("snapshot", 0)
        assert ("latch", QUEUE_HEADER_BYTES) in events
        assert ("exit", QUEUE_HEADER_BYTES) in events

        # Case 2: use_pre_attn=False -> no pre-attn latch; snapshot gets full qhdr; exit gets full qhdr.
        events.clear()
        stager.do_delta_and_remap(
            3, _FakeCudaTensor(64), None, None, None, None, None, 8, use_pre_attn=False
        )
        stager.do_exit_hbm_and_wait_stage(3, use_pre_attn=False)
        assert all(e[0] != "latch" for e in events)
        snap_ev2 = next(e for e in events if e[0] == "snapshot")
        assert snap_ev2 == ("snapshot", QUEUE_HEADER_BYTES)
        assert ("exit", QUEUE_HEADER_BYTES) in events
    finally:
        release_mover_binding(binding_handle)


def test_fp8_indexer_out_validation_overlap_shape_dtype_device_stride():
    """Verify Nit 1: rope_index_queries and norm_rope_and_write_fp8_index_keys validate out strictly."""
    inv_freq = compute_glm_dsa_inv_freq(device="cpu")
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    q_buf = torch.randn((8, 32, 128), dtype=torch.bfloat16)
    q = q_buf[:4]

    # Overlapping storage view with distinct data_ptr() must be rejected.
    with pytest.raises(ValueError, match="in-place aliasing"):
        rope_index_queries(q, positions, inv_freq, out=q_buf[2:6])
    # Disjoint slice of the same underlying storage is accepted.
    q_disjoint = q_buf[4:8]
    assert rope_index_queries(q, positions, inv_freq, out=q_disjoint) is q_disjoint
    # Wrong shape, dtype, device, and inner stride != 1 must be rejected.
    with pytest.raises(ValueError, match="shape"):
        rope_index_queries(q, positions, inv_freq, out=torch.empty((3, 32, 128), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="dtype"):
        rope_index_queries(q, positions, inv_freq, out=torch.empty((4, 32, 128), dtype=torch.float32))
    with pytest.raises(ValueError, match="device"):
        rope_index_queries(q, positions, inv_freq, out=torch.empty((4, 32, 128), dtype=torch.bfloat16, device="meta"))
    with pytest.raises(ValueError, match="stride\\(-1\\) == 1"):
        rope_index_queries(q, positions, inv_freq, out=torch.empty((4, 32, 128, 2), dtype=torch.bfloat16).select(-1, 0))
    # Transposed non-unit-stride input queries must also fail closed before kernel launch.
    q_transposed = torch.randn((4, 128, 32), dtype=torch.bfloat16).transpose(1, 2)
    assert q_transposed.shape == (4, 32, 128) and q_transposed.stride(-1) != 1
    with pytest.raises(ValueError, match="stride\\(-1\\) == 1"):
        rope_index_queries(q_transposed, positions, inv_freq)

    k_buf = torch.randn((8, 128), dtype=torch.bfloat16)
    raw_k = k_buf[:4]
    w = torch.ones((128,), dtype=torch.bfloat16)
    b = torch.zeros((128,), dtype=torch.bfloat16)
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    cache = torch.zeros((1, 64 * 132), dtype=torch.uint8)

    with pytest.raises(ValueError, match="in-place aliasing"):
        norm_rope_and_write_fp8_index_keys(raw_k, w, b, 1e-6, positions, inv_freq, slots, cache, out=k_buf[2:6])
    k_disjoint = k_buf[4:8]
    assert norm_rope_and_write_fp8_index_keys(raw_k, w, b, 1e-6, positions, inv_freq, slots, cache, out=k_disjoint) is k_disjoint
    with pytest.raises(ValueError, match="shape"):
        norm_rope_and_write_fp8_index_keys(
            raw_k, w, b, 1e-6, positions, inv_freq, slots, cache, out=torch.empty((3, 128), dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="dtype"):
        norm_rope_and_write_fp8_index_keys(
            raw_k, w, b, 1e-6, positions, inv_freq, slots, cache, out=torch.empty((4, 128), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="device"):
        norm_rope_and_write_fp8_index_keys(
            raw_k, w, b, 1e-6, positions, inv_freq, slots, cache,
            out=torch.empty((4, 128), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(ValueError, match="stride\\(-1\\) == 1"):
        norm_rope_and_write_fp8_index_keys(
            raw_k, w, b, 1e-6, positions, inv_freq, slots, cache,
            out=torch.empty((4, 128, 2), dtype=torch.bfloat16).select(-1, 0),
        )
    # Transposed non-unit-stride raw_keys must also fail closed before kernel launch.
    k_transposed = torch.randn((128, 4), dtype=torch.bfloat16).transpose(0, 1)
    assert k_transposed.shape == (4, 128) and k_transposed.stride(-1) != 1
    with pytest.raises(ValueError, match="stride\\(-1\\) == 1"):
        norm_rope_and_write_fp8_index_keys(k_transposed, w, b, 1e-6, positions, inv_freq, slots, cache)


def test_kuiper_megamoe_error_flag_zero_ranges_route_flags_and_cubin_tmp(tmp_path: Path, monkeypatch):
    """Verify persistent error_flag wiring/zero_ranges, fail-closed route flags, and PID-scoped cubin temp files."""
    import os
    from contextlib import nullcontext

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, base: torch.Tensor):
            return torch.Tensor._make_subclass(cls, base, require_grad=False)

        @property
        def device(self):  # type: ignore[override]
            return SimpleNamespace(type="cuda", index=0)

    class _FakeCUresult:
        CUDA_SUCCESS = 0

    class _FakeAttr:
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 1

    class _FakeDT:
        CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B = 1
        CU_TENSOR_MAP_DATA_TYPE_UINT32 = 2

    class _FakeCu:
        CUresult = _FakeCUresult
        CUfunction_attribute = _FakeAttr
        CUtensorMapDataType = _FakeDT

        @staticmethod
        def CUstream(s):
            return s

        @staticmethod
        def cuModuleLoadData(_data):
            return (0, "mod")

        @staticmethod
        def cuModuleGetFunctionCount(_mod):
            return (0, 2)

        @staticmethod
        def cuModuleEnumerateFunctions(_n, _mod):
            return (0, [b"glm53_mega_info", b"sm100_glm53_nvfp4_mega_impl"])

        @staticmethod
        def cuFuncGetName(fn):
            return (0, fn)

        @staticmethod
        def cuModuleGetFunction(_mod, name):
            return (0, name)

        @staticmethod
        def cuFuncSetAttribute(*_a):
            return 0

        @staticmethod
        def cuLaunchKernel(fn, *_a):
            params_addr = _a[-2]
            arg0_ptr = ctypes.c_void_p.from_address(params_addr).value
            buf_ptr = ctypes.c_void_p.from_address(arg0_ptr).value
            out = (ctypes.c_int32 * 8).from_address(buf_ptr)
            if fn == b"glm53_mega_info":
                vals = [4096, 384, 512, ctypes.sizeof(mega_mod.MegaArgs), 128, 0, 0, 0]
            else:
                vals = [
                    ctypes.sizeof(mega_mod.RouteArgs),
                    ctypes.sizeof(mega_mod.MegaOut),
                    1024,
                    48,
                    256,
                    65536,
                    2048,
                    4,
                ]
            for i, v in enumerate(vals):
                out[i] = v
            return 0

    dummy_cubin = tmp_path / "dummy.cubin"
    dummy_cubin.write_bytes(b"ELF")
    monkeypatch.setattr(mega_mod, "_load_cu_driver", lambda: _FakeCu)
    monkeypatch.setattr(mega_mod, "_detect_sm10x_arch", lambda _d: "sm_103a")
    monkeypatch.setattr(mega_mod, "_build_cubin", lambda **_kw: dummy_cubin)
    monkeypatch.setattr(mega_mod, "_encode_tensor_map", lambda *_a, **_kw: SimpleNamespace(getPtr=lambda: 0))
    monkeypatch.setattr(mega_mod.torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(mega_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        mega_mod.torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(multi_processor_count=152, major=10, minor=3),
    )
    monkeypatch.setattr(
        mega_mod.torch.cuda,
        "current_stream",
        lambda _d=None: SimpleNamespace(cuda_stream=0, synchronize=lambda: None),
    )

    rt = mega_mod.Glm53MegaRuntime(
        torch.device("cpu"),
        hidden=256,
        inter=128,
        max_tiles=4,
        max_tokens=16,
        compute_sms=112,
        build_dir=tmp_path / "build",
    )
    assert rt.error_flag.shape == (1,)
    assert rt.error_flag.dtype == torch.int32
    assert int(rt.error_flag.numel() * rt.error_flag.element_size()) == 4
    assert int(rt.error_flag.item()) == 0

    # Expose CUDA-tagged views for all runtime scratch tensors and verify export_zero_ranges includes error_flag
    # and excludes -1-initialized src2dst.
    for attr in (*mega_mod.Glm53MegaRuntime._ZERO_RANGE_ATTRS, "src2dst"):
        setattr(rt, attr, _FakeCudaTensor(getattr(rt, attr)))
    rt_ranges = rt.export_zero_ranges()
    helper_ranges = kuiper_mega_zero_ranges(rt)
    assert rt_ranges == helper_ranges
    err_entry = (int(rt.error_flag.data_ptr()), 4)
    assert err_entry in rt_ranges
    assert int(rt.src2dst.data_ptr()) not in {ptr for ptr, _ in rt_ranges}

    # PreparedKuiperMegaMoE.forward defaults error_flag to runtime.error_flag and honors explicit override.
    seen_route_err: list[torch.Tensor | None] = []
    seen_mega_err: list[torch.Tensor | None] = []

    class _SpyRt:
        H = mega_mod.GLM53_HIDDEN
        sms = 112
        error_flag = torch.zeros((1,), dtype=torch.int32)

        def launch_route(self, **kw):
            seen_route_err.append(kw.get("error_flag"))

        def launch_mega(self, *_a, **kw):
            seen_mega_err.append(kw.get("error_flag"))

    spy_rt = _SpyRt()
    layer = mega_mod.PreparedKuiperMegaLayer(runtime=spy_rt, weights=object(), lane_clusters=4)  # type: ignore[arg-type]
    mega_moe = mega_mod.PreparedKuiperMegaMoE(layer, use_dynamic_mover=True)
    x = torch.zeros((2, mega_mod.GLM53_HIDDEN), dtype=torch.bfloat16)
    rw = torch.zeros((mega_mod.GLM53_EXPERTS, mega_mod.GLM53_HIDDEN), dtype=torch.bfloat16)
    a1 = torch.ones((1,), dtype=torch.float32)
    g2r0 = torch.arange(mega_mod.GLM53_EXPERTS, dtype=torch.int32)
    live = torch.full((mega_mod.GLM53_EXPERTS,), -1, dtype=torch.int32)

    mega_moe.forward(x, rw, None, a1, global_to_r0_map=g2r0, live_slot_map=live)
    assert seen_route_err[-1] is spy_rt.error_flag
    assert seen_mega_err[-1] is spy_rt.error_flag

    override_err = torch.zeros((1,), dtype=torch.int32)
    mega_moe.forward(x, rw, None, a1, global_to_r0_map=g2r0, live_slot_map=live, error_flag=override_err)
    assert seen_route_err[-1] is override_err
    assert seen_mega_err[-1] is override_err

    # launch_route rejects ROUTE_F_DYNAMIC_MOVER without ROUTE_F_MEGA fail-closed before touching CUDA.
    with pytest.raises(ValueError, match="ROUTE_F_DYNAMIC_MOVER requires ROUTE_F_MEGA"):
        rt.launch_route(
            x=torch.zeros((2, rt.H), dtype=torch.bfloat16),
            router_w=torch.zeros((mega_mod.GLM53_EXPERTS, rt.H), dtype=torch.bfloat16),
            correction_bias=None,
            a1_gscale=a1,
            layer=0,
            route_scale=2.5,
            flags=mega_mod.ROUTE_F_DYNAMIC_MOVER,
        )

    # Restore real _build_cubin and verify PID-scoped temp output filename before os.replace + cleanup on failure.
    monkeypatch.undo()
    observed_out: list[Path] = []

    def _fake_nvcc_ok(cmd, **_kw):
        out_path = Path(cmd[cmd.index("--output-file") + 1])
        observed_out.append(out_path)
        out_path.write_bytes(b"CUBIN_OK")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(mega_mod.subprocess, "run", _fake_nvcc_ok)
    src_cu = tmp_path / "dummy.cu"
    src_cu.write_text("// dummy\n")
    built = mega_mod._build_cubin(
        tag="test_pid",
        src_path=src_cu,
        hash_inputs=[b"v1"],
        nvcc_flags=("-O3",),
        arch="sm_103a",
        includes=[],
        build_dir=tmp_path / "cubin_cache",
        nvcc="/usr/bin/nvcc",
    )
    assert built.is_file() and built.read_bytes() == b"CUBIN_OK"
    assert len(observed_out) == 1
    assert observed_out[0].name == f"test_pid.cubin.{os.getpid()}.tmp"
    assert not observed_out[0].exists()

    failed_out: list[Path] = []

    def _fake_nvcc_fail(cmd, **_kw):
        out_path = Path(cmd[cmd.index("--output-file") + 1])
        failed_out.append(out_path)
        out_path.write_bytes(b"PARTIAL")
        return SimpleNamespace(returncode=1, stdout="", stderr="boom")

    monkeypatch.setattr(mega_mod.subprocess, "run", _fake_nvcc_fail)
    with pytest.raises(RuntimeError, match="nvcc failed"):
        mega_mod._build_cubin(
            tag="test_pid_fail",
            src_path=src_cu,
            hash_inputs=[b"v2"],
            nvcc_flags=("-O3",),
            arch="sm_103a",
            includes=[],
            build_dir=tmp_path / "cubin_cache",
            nvcc="/usr/bin/nvcc",
        )
    assert len(failed_out) == 1
    assert not failed_out[0].exists()


def test_glm5_weight_loader_skips_t2_map_persistence(monkeypatch):
    """Verify Subtract #3: load_rank0_mlp persists only (t1_map, t3_map) and never allocates persistent t2_map."""
    from hyperflare_recipes.components.three_tier_moe import DynamicMoverConfig, ModelTierPlacement
    from hyperflare_recipes.recipes.glm5 import weights as glm5_weights

    persisted: list[torch.Tensor] = []

    def _spy_persistent_copy(t: torch.Tensor) -> torch.Tensor:
        out = t.clone()
        persisted.append(out)
        return out

    monkeypatch.setattr(glm5_weights, "persistent_copy", _spy_persistent_copy)

    layer_place = LayerTierPlacement(
        layer_idx=3,
        num_experts=4,
        tier1_hbm=(0, 2),
        tier2_rtx=(),
        tier3_grace=(1, 3),
    )
    placement = ModelTierPlacement(
        layers={3: layer_place},
        num_experts=4,
        dynamic_mover=DynamicMoverConfig(enabled=False),
    )
    loader = object.__new__(glm5_weights.Glm5WeightLoader)
    loader.device = torch.device("cpu")
    loader.placement = placement
    loader.grace_preformatted_trtllm = False
    loader.model_config = SimpleNamespace(
        mlp_layer_types=("dense", "dense", "dense", "sparse"),
        moe_intermediate_size=16,
        n_shared_experts=1,
    )
    loader._load_target_linear_group = lambda *_a, **_kw: torch.zeros((32, 16), dtype=torch.bfloat16)
    loader._load_target_linear = lambda *_a, **_kw: torch.zeros((16, 16), dtype=torch.bfloat16)
    loader.load_tensor = lambda name, dtype=None: (
        torch.zeros((4, 16), dtype=torch.bfloat16)
        if name.endswith("gate.weight")
        else torch.zeros((4,), dtype=torch.float32)
    )
    loader._read_raw_nvfp4_subset = lambda *_a, **_kw: None

    moe_w = loader.load_rank0_mlp(3, is_mtp=False)
    assert isinstance(moe_w, glm5_weights.ThreeTierMoEWeights)
    assert len(persisted) == 2
    assert len(moe_w.tier_maps) == 2
    t1_map, t3_map = moe_w.tier_maps
    assert t1_map is persisted[0]
    assert t3_map is persisted[1]
    assert t1_map.tolist() == [0, -1, 1, -1]
    assert t3_map.tolist() == [-1, 0, -1, 1]
    # Dead helper removed from glm5 weights loader, and pre-attn prefetch sample cap tightened to 512.
    assert not hasattr(glm5_weights, "quantize_mtp_layer_experts_2d_cpu")
    assert three_tier_moe.PARALLAX_PREFILL_PRE_ATTN_SAMPLE_TOKENS == 512


def test_kuiper_megamoe_min_compute_sms_and_sm_independent_cubin(tmp_path: Path, monkeypatch):
    """Verify launch_route/launch_mega record fixed-grid min_compute_sms floors, policy, and SM-independent cubin."""
    import builtins
    from contextlib import contextmanager, nullcontext
    import threading

    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

    class _FakeAttrVal:
        def __init__(self):
            self.programmaticStreamSerializationAllowed = 0
            self.clusterDim = SimpleNamespace(x=1, y=1, z=1)

    class _FakeLaunchAttr:
        def __init__(self):
            self.id = 0
            self.value = _FakeAttrVal()

    class _FakeLaunchConfig:
        gridDimX = gridDimY = gridDimZ = 1
        blockDimX = blockDimY = blockDimZ = 1
        sharedMemBytes = 0
        hStream = 0
        attrs = None
        numAttrs = 0

    FN_MEGA_INFO = 0x1001
    FN_MEGA_IMPL = 0x1002
    FN_ROUTE_IMPL = 0x2001
    FN_ROUTE_INFO = 0x2002
    FN_NAMES = {
        FN_MEGA_INFO: b"glm53_mega_info",
        FN_MEGA_IMPL: b"sm100_glm53_nvfp4_mega_impl",
        FN_ROUTE_IMPL: b"glm53_route_mega_kernel",
        FN_ROUTE_INFO: b"glm53_route_info_kernel",
    }
    launches: list[tuple[int, int]] = []

    class _FakeCu:
        CUresult = SimpleNamespace(CUDA_SUCCESS=0)
        CUfunction_attribute = SimpleNamespace(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES=1)
        CUtensorMapDataType = SimpleNamespace(CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B=1, CU_TENSOR_MAP_DATA_TYPE_UINT32=2)
        CUlaunchAttributeID = SimpleNamespace(
            CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION=1,
            CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION=2,
        )
        CUlaunchAttribute = _FakeLaunchAttr
        CUlaunchConfig = _FakeLaunchConfig

        @staticmethod
        def CUstream(s):
            return int(s)

        @staticmethod
        def cuModuleLoadData(_data):
            return (0, "mod")

        @staticmethod
        def cuModuleGetFunctionCount(_mod):
            return (0, 2)

        @staticmethod
        def cuModuleEnumerateFunctions(_n, _mod):
            return (0, [FN_MEGA_INFO, FN_MEGA_IMPL])

        @staticmethod
        def cuFuncGetName(fn):
            return (0, FN_NAMES[fn])

        @staticmethod
        def cuModuleGetFunction(_mod, name):
            if name == b"glm53_route_mega_kernel":
                return (0, FN_ROUTE_IMPL)
            if name == b"glm53_route_info_kernel":
                return (0, FN_ROUTE_INFO)
            raise KeyError(name)

        @staticmethod
        def cuFuncSetAttribute(*_a):
            return 0

        @staticmethod
        def cuLaunchKernel(fn, *_a):
            params_addr = _a[-2]
            arg0_ptr = ctypes.c_void_p.from_address(params_addr).value
            buf_ptr = ctypes.c_void_p.from_address(arg0_ptr).value
            out = (ctypes.c_int32 * 8).from_address(buf_ptr)
            if fn == FN_MEGA_INFO:
                vals = [4096, 384, 512, ctypes.sizeof(mega_mod.MegaArgs), 128, 0, 0, 0]
            else:
                vals = [
                    ctypes.sizeof(mega_mod.RouteArgs),
                    ctypes.sizeof(mega_mod.MegaOut),
                    1024,
                    48,
                    256,
                    65536,
                    2048,
                    4,
                ]
            for i, v in enumerate(vals):
                out[i] = v
            return 0

        @staticmethod
        def cuLaunchKernelEx(cfg, fn, *_a):
            launches.append((int(fn), int(cfg.gridDimX)))
            return 0

    dummy_cubin = tmp_path / "dummy.cubin"
    dummy_cubin.write_bytes(b"ELF")
    mega_build_hashes: list[list[bytes]] = []

    def _spy_build_cubin(**kw):
        if kw["tag"] == "glm53_mega":
            mega_build_hashes.append(list(kw["hash_inputs"]))
        return dummy_cubin

    monkeypatch.setattr(mega_mod, "_load_cu_driver", lambda: _FakeCu)
    monkeypatch.setattr(mega_mod, "_detect_sm10x_arch", lambda _d: "sm_103a")
    monkeypatch.setattr(mega_mod, "_build_cubin", _spy_build_cubin)
    monkeypatch.setattr(mega_mod, "_encode_tensor_map", lambda *_a, **_kw: SimpleNamespace(getPtr=lambda: 0))
    monkeypatch.setattr(mega_mod.torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(mega_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        mega_mod.torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(multi_processor_count=152, major=10, minor=3),
    )
    monkeypatch.setattr(
        mega_mod.torch.cuda,
        "current_stream",
        lambda _d=None: SimpleNamespace(cuda_stream=0, synchronize=lambda: None),
    )

    rt_152 = mega_mod.Glm53MegaRuntime(
        torch.device("cpu"),
        hidden=256,
        inter=128,
        max_tiles=4,
        max_tokens=64,
        compute_sms=152,
        build_dir=tmp_path / "build_152",
    )
    rt_128 = mega_mod.Glm53MegaRuntime(
        torch.device("cpu"),
        hidden=256,
        inter=128,
        max_tiles=4,
        max_tokens=64,
        compute_sms=128,
        build_dir=tmp_path / "build_128",
    )
    rt_112 = mega_mod.Glm53MegaRuntime(
        torch.device("cpu"),
        hidden=256,
        inter=128,
        max_tiles=4,
        max_tokens=64,
        compute_sms=112,
        build_dir=tmp_path / "build_112",
    )
    # 1. Cubin wrapper & hash inputs are SM-count independent across full and reduced SM partitions.
    assert (rt_152.sms, rt_128.sms, rt_112.sms) == (152, 128, 112)
    assert len(mega_build_hashes) == 3
    assert mega_build_hashes[0] == mega_build_hashes[1] == mega_build_hashes[2]

    # 2. launch_route records exact fixed-grid SM floor 48 + T (up to 112 for T=64).
    router_w = torch.zeros((mega_mod.GLM53_EXPERTS, 256), dtype=torch.bfloat16)
    a1 = torch.ones((1,), dtype=torch.float32)
    for tokens in (1, 16, 64):
        x = torch.zeros((tokens, 256), dtype=torch.bfloat16)
        with track_capture_min_compute_sms() as sm_tr:
            rt_152.launch_route(
                x=x,
                router_w=router_w,
                correction_bias=None,
                a1_gscale=a1,
                layer=0,
                route_scale=2.5,
                flags=mega_mod.ROUTE_F_MEGA,
            )
        assert sm_tr["min_compute_sms"] == 48 + tokens
        assert launches[-1] == (FN_ROUTE_IMPL, 48 + tokens)

    # 3. launch_mega launches fixed gridDimX == rt.sms and records matching full-grid min_compute_sms == rt.sms
    #    across full (152) and reduced-SM (128, 112) runtimes so exported cores cannot deadlock on smaller partitions.
    fake_scale = torch.ones((4,), dtype=torch.float32)
    fake_map = SimpleNamespace(getPtr=lambda: 0)
    fake_weights = SimpleNamespace(
        output1_scale=fake_scale,
        output1_gate_scale=fake_scale,
        output2_scale=fake_scale,
        output1_scale_host=fake_scale,
        output1_gate_scale_host=fake_scale,
        output2_scale_host=fake_scale,
        map_w13=fake_map,
        map_s13=fake_map,
        map_w2=fake_map,
        map_s2=fake_map,
        map_w13_host=fake_map,
        map_s13_host=fake_map,
        map_w2_host=fake_map,
        map_s2_host=fake_map,
    )
    y = torch.zeros((16, 256), dtype=torch.bfloat16)
    for rt in (rt_152, rt_128, rt_112):
        for lane in (1, 4, 6):
            with track_capture_min_compute_sms() as sm_tr:
                rt.launch_mega(fake_weights, y, tokens=16, lane=lane)  # type: ignore[arg-type]
            assert sm_tr["min_compute_sms"] == rt.sms
            assert launches[-1] == (FN_MEGA_IMPL, rt.sms)

    # 4. Combined route(T=64) + mega(lane=4) capture records max(112, rt.sms) == rt.sms and explicit "fixed" policy.
    track_policies = getattr(_static_triton, "track_capture_cooperative_policies", None)
    if track_policies is None:
        policy_local = threading.local()

        def _fallback_record_policy(function: int, policy: str) -> None:
            stack = getattr(policy_local, "stack", None)
            if stack:
                stack[-1][int(function)] = policy

        @contextmanager
        def _fallback_track_policies():
            entry: dict[int, str] = {}
            policy_local.stack = [entry]
            try:
                yield entry
            finally:
                policy_local.stack.pop()

        monkeypatch.setattr(_static_triton, "_CAPTURE_COOPERATIVE_POLICIES_LOCAL", policy_local, raising=False)
        monkeypatch.setattr(
            _static_triton,
            "_has_active_cooperative_policy_tracker",
            lambda: bool(getattr(policy_local, "stack", None)),
            raising=False,
        )
        monkeypatch.setattr(_static_triton, "record_cooperative_grid_policy", _fallback_record_policy, raising=False)
        track_policies = _fallback_track_policies

    assert mega_mod.COOPERATIVE_GRID_POLICY == "fixed"
    for rt in (rt_152, rt_128, rt_112):
        with track_capture_min_compute_sms() as sm_tr, track_policies() as pol_tr:
            rt.launch_route(
                x=torch.zeros((64, 256), dtype=torch.bfloat16),
                router_w=router_w,
                correction_bias=None,
                a1_gscale=a1,
                layer=0,
                route_scale=2.5,
                flags=mega_mod.ROUTE_F_MEGA,
            )
            rt.launch_mega(fake_weights, torch.zeros((64, 256), dtype=torch.bfloat16), tokens=64, lane=4)  # type: ignore[arg-type]
        assert sm_tr["min_compute_sms"] == rt.sms
        assert pol_tr == {FN_ROUTE_IMPL: "fixed", FN_MEGA_IMPL: "fixed"}

    # 5. Verify exact owner names and fail-closed rejection when active SM partition is below floor
    #    (including 112 <= available_sms < 152 for a 152-SM MegaMoE core).
    seen_owners: list[tuple[int, str]] = []
    orig_require = mega_mod.require_min_compute_sms

    def _spy_require(required_sms: int, **kw):
        seen_owners.append((int(required_sms), str(kw.get("owner", ""))))
        return orig_require(required_sms, **kw)

    monkeypatch.setattr(mega_mod, "require_min_compute_sms", _spy_require)
    rt_152.launch_route(
        x=torch.zeros((16, 256), dtype=torch.bfloat16),
        router_w=router_w,
        correction_bias=None,
        a1_gscale=a1,
        layer=0,
        route_scale=2.5,
        flags=mega_mod.ROUTE_F_MEGA,
    )
    rt_152.launch_mega(fake_weights, y, tokens=16, lane=4)  # type: ignore[arg-type]
    rt_128.launch_mega(fake_weights, y, tokens=16, lane=4)  # type: ignore[arg-type]
    assert seen_owners == [
        (64, "Glm53RouteMega"),
        (152, "Glm53Nvfp4MegaMoE"),
        (128, "Glm53Nvfp4MegaMoE"),
    ]

    with pytest.raises(ValueError, match="Glm53RouteMega requires 112 co-resident SMs"):
        orig_require(112, available_sms=100, owner="Glm53RouteMega")
    with pytest.raises(ValueError, match="Glm53Nvfp4MegaMoE requires 152 co-resident SMs"):
        orig_require(152, available_sms=128, owner="Glm53Nvfp4MegaMoE")

    # 6. require_min_compute_sms fails closed when b12x._lib.utils.device is unavailable during launch/capture.
    orig_import = builtins.__import__

    def _block_b12x_import(name, *args, **kwargs):
        if name == "b12x" or name.startswith("b12x."):
            raise ImportError("simulated missing b12x")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(mega_mod, "_b12x_device", None)
    monkeypatch.setattr(builtins, "__import__", _block_b12x_import)
    with pytest.raises(RuntimeError, match="requires b12x._lib.utils.device.require_min_compute_sms"):
        orig_require(152, owner="Glm53Nvfp4MegaMoE")


def test_glm5_attention_cache_only_full_indexer_skips_query_and_selector_stack(monkeypatch):
    """Verify cache_only=True with is_full_indexer=True omits q_a_proj, wq_b, weights_proj, and selectors."""
    from hyperflare_recipes.components import linear as linear_mod
    from hyperflare_recipes.recipes.glm5 import attention as glm5_attention

    prepared_names: list[str] = []

    def _fake_prepare_projection(src, weight, out, *, session, name, workspace, activation_mode="auto"):
        del src, out, session, workspace, activation_mode
        prepared_names.append(name)

        class _Bound:
            def functional(self, *, session):
                del session
                return lambda x: torch.nn.functional.linear(x, weight)

        return _Bound()

    monkeypatch.setattr(glm5_attention, "prepare_projection", _fake_prepare_projection)
    monkeypatch.setattr(linear_mod, "prepare_projection", _fake_prepare_projection)

    finalizers: list[object] = []
    monkeypatch.setattr(glm5_attention, "register_finalizer", lambda _s, fn: finalizers.append(fn))
    from hyperflare_recipes.components import fp8_indexer as fp8_idx_mod

    monkeypatch.setattr(fp8_idx_mod, "register_finalizer", lambda _s, fn: finalizers.append(fn))

    rows, hidden = 4, 6144
    cfg = Glm5Config.from_dict(
        {
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
        }
    )
    latent_cache = torch.zeros((2, 64, 656), dtype=torch.uint8)
    index_cache = torch.zeros((2, 64 * 132), dtype=torch.uint8)
    pool = SimpleNamespace(
        latent_cache=lambda _layer: latent_cache,
        index_cache=lambda _layer: index_cache,
    )
    # Intentionally omit q_a_proj, q_b_proj, o_proj, indexer.wq_b, and indexer.weights_proj to prove they are untouched.
    weights = {
        "kv_a_layernorm.weight": torch.ones((512,), dtype=torch.bfloat16),
        "kv_a_proj_with_mqa": torch.randn((576, hidden), dtype=torch.bfloat16) * 0.05,
        "indexer.wk": torch.randn((128, hidden), dtype=torch.bfloat16) * 0.05,
        "indexer.k_norm.weight": torch.ones((128,), dtype=torch.bfloat16),
        "indexer.k_norm.bias": torch.zeros((128,), dtype=torch.bfloat16),
    }
    source = torch.randn((rows, hidden), dtype=torch.bfloat16)
    page_table = torch.zeros((rows, 2), dtype=torch.int32)
    inv_freq = compute_glm_dsa_inv_freq(device="cpu")

    attn = glm5_attention.PreparedGlm5Attention(
        layer_idx=78,
        weights=weights,
        source=source,
        pool=pool,  # type: ignore[arg-type]
        page_table=page_table,
        inv_freq=inv_freq,
        config=cfg,
        mode="decode",
        is_full_indexer=True,
        cache_only=True,
        session=SimpleNamespace(),
        name="mtp.attn",
        workspace=None,
    )

    assert prepared_names == ["mtp.attn.kv_a_proj", "mtp.attn.indexer.wk"]
    assert attn.q_a_buf is None
    assert attn.q_a_proj is None
    assert attn.indexer is not None
    assert attn.indexer.keys_only is True
    assert attn.indexer.wk is not None
    assert attn.indexer.wq_b is None
    assert attn.indexer.weights_proj is None
    assert attn.indexer.selectors == []

    # Full selection / full attention must fail closed on cache_only / keys_only instances.
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    visible = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="keys_only=True"):
        attn.indexer(source, torch.zeros((rows, 32), dtype=torch.bfloat16), positions, slots, page_table, visible)
    with pytest.raises(RuntimeError, match="cache_only=True"):
        attn(source, positions, slots, page_table, visible)

    # write_cache_only writes both latent KV cache and FP8 index keys cleanly.
    attn.write_cache_only(source, positions, slots, page_table, visible)
    assert int(latent_cache[0, :4].abs().sum().item()) > 0
    assert int(index_cache[0, : 4 * 128].abs().sum().item()) > 0

    # PreparedGlmDsaFP8Indexer(keys_only=False) still validates required query/page/length inputs.
    with pytest.raises(ValueError, match="requires query_latent, pages, and lengths"):
        PreparedGlmDsaFP8Indexer(
            weights,
            source,
            None,
            index_cache,
            None,
            None,
            inv_freq,
            mode="decode",
            keys_only=False,
            session=SimpleNamespace(),
            name="bad.idx",
            workspace=None,
        )
