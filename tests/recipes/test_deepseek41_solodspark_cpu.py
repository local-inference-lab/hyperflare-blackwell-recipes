# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for DeepSeek V4.1 SoloDSpark wiring, state lifecycle, and validation."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from hyperflare_recipes.components import prediction_carry, vp_tree_verifier
from hyperflare_recipes.components.global_kv_index import (
    GlobalKVIndexState,
)
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.recipes.deepseek41 import (
    bootstrap as bootstrap_mod,
    solodspark as solodspark_mod,
    solodspark_weights,
)
from hyperflare_recipes.recipes.deepseek41.pool import (
    ContinuationPool,
    continuation_layout,
)
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.weights import (
    DSparkWeights,
    DeepSeekWeightLoader,
)
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters


def _write_solodspark_checkpoint(
    root: Path,
    *,
    carry_enabled: bool = False,
    output_dtype: str = "fp8",
    merged_modules: tuple[str, ...] = ("mtp.0.main_proj",),
    with_litetree: bool = True,
    with_files_sha256: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    mtp_tensors: dict[str, torch.Tensor] = {
        "mtp.2.norm.weight": torch.ones((4,), dtype=torch.bfloat16),
    }
    if output_dtype == "fp8":
        mtp_tensors["mtp.0.main_proj.weight"] = torch.zeros(
            (4, 32), dtype=torch.float8_e4m3fn
        )
        mtp_tensors["mtp.0.main_proj.scale"] = torch.ones(
            (4, 1), dtype=torch.float8_e8m0fnu
        )
    else:
        mtp_tensors["mtp.0.main_proj.weight"] = torch.zeros(
            (4, 32), dtype=torch.bfloat16
        )
    mtp_path = root / "mtp_merged.safetensors"
    save_file(mtp_tensors, str(mtp_path))

    merge_manifest: dict[str, object] = {
        "output_dtype": output_dtype,
        "merged_modules": list(merged_modules),
        "carry_enabled": bool(carry_enabled),
    }
    if with_files_sha256:
        merge_manifest["files_sha256"] = {
            "mtp_merged.safetensors": hashlib.sha256(mtp_path.read_bytes()).hexdigest(),
        }
    (root / "merge_manifest.json").write_text(
        json.dumps(merge_manifest), encoding="utf-8"
    )

    if with_litetree:
        lt_dir = root / "litetree"
        lt_dir.mkdir(exist_ok=True)
        (lt_dir / "config.json").write_text(
            json.dumps(
                {
                    "depth": 12 if carry_enabled else 6,
                    "carry_enabled": bool(carry_enabled),
                }
            ),
            encoding="utf-8",
        )
        head_path = lt_dir / "head.safetensors"
        save_file({"dummy": torch.zeros((4,), dtype=torch.bfloat16)}, str(head_path))
        if with_files_sha256:
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "carry_enabled": bool(carry_enabled),
                        "files_sha256": {
                            "litetree/config.json": hashlib.sha256(
                                (lt_dir / "config.json").read_bytes()
                            ).hexdigest(),
                            "litetree/head.safetensors": hashlib.sha256(
                                head_path.read_bytes()
                            ).hexdigest(),
                        },
                    }
                ),
                encoding="utf-8",
            )
    return root


def test_continuation_pool_global_kv_indices_and_maintenance_lifecycle():
    """ContinuationPool reserves global_kv_indices so init clears to -1 while snapshot/restore copy it."""
    cfg = SimpleNamespace(
        layers=2,
        sources=(),
        text={"sliding_window": 16, "hidden_size": 64},
        draft=SimpleNamespace(layers=3),
    )
    layout_without = continuation_layout(
        cfg,
        dspark=True,
        global_kv_index=False,
    )
    assert all(r.name != "global_kv_indices" for r in layout_without.regions)

    layout_with = continuation_layout(
        cfg,
        dspark=True,
        global_kv_index=True,
    )
    gkv_regions = [r for r in layout_with.regions if r.name == "global_kv_indices"]
    assert len(gkv_regions) == 1
    assert gkv_regions[0].shape == (512,)
    assert gkv_regions[0].dtype == torch.int32
    assert not gkv_regions[0].name.startswith("draft")

    pool = ContinuationPool.allocate(
        cfg,
        8,
        4,
        "cpu",
        dspark=True,
        global_kv_index=True,
    )
    gkv_buf = pool.global_kv_indices()
    assert gkv_buf.shape == (8, 512)
    assert gkv_buf.dtype == torch.int32
    assert (
        gkv_buf.untyped_storage().data_ptr()
        == pool.backing.untyped_storage().data_ptr()
    )

    idx_state = GlobalKVIndexState.from_buffer(
        gkv_buf,
        widen_width=1,
        world_size=1,
        memory_capacity=pool.memory_capacity,
        allow_zero=False,
    )
    idx_state.reset()
    assert bool((gkv_buf == -1).all())

    # Populate rows 1, 2, 3 and scratch row 0.
    gkv_buf[0].fill_(777)
    gkv_buf[1].copy_(torch.arange(512, dtype=torch.int32) + 10)
    gkv_buf[2].copy_(torch.arange(512, dtype=torch.int32) + 1000)
    gkv_buf[3].copy_(torch.arange(512, dtype=torch.int32) + 2000)

    def _run_maintenance(
        *,
        snapshot: bool,
        src: list[int],
        dst: list[int],
        ops: list[int],
        errs: list[int],
    ) -> None:
        cmds = SimpleNamespace(
            source_slots=torch.tensor(src, dtype=torch.int32),
            destination_slots=torch.tensor(dst, dtype=torch.int32),
            operation=torch.tensor(ops, dtype=torch.int32),
            num_ops=torch.tensor([len(dst)], dtype=torch.int32),
            errors=torch.tensor(errs, dtype=torch.int32),
        )

        def _fake_apply(_totals, *, admission_errors):
            del admission_errors
            for i in range(len(dst)):
                if errs[i] != 0 or dst[i] < 1:
                    continue
                if ops[i] == 1:
                    pool.backing[dst[i]].zero_()
                elif ops[i] == 0:
                    pool.backing[dst[i]].copy_(pool.backing[src[i]])

        maint = object.__new__(PreparedMaintenance)
        maint.pool = pool
        maint.commands = cmds
        maint.global_kv_index_state = idx_state
        maint.validation = lambda v: v
        maint.state = SimpleNamespace(
            snapshot=snapshot,
            validate=lambda: (
                torch.zeros((1, 8)),
                torch.zeros((8,), dtype=torch.int32),
            ),
            apply=_fake_apply,
        )
        maint()

    # 1. Init clears valid destination row 2 to -1, skips errored row 3, and leaves row 0 and row 1 intact.
    _run_maintenance(
        snapshot=False, src=[0, 0, 0], dst=[2, 3, 0], ops=[1, 1, 1], errs=[0, 1, 0]
    )
    assert bool((gkv_buf[2] == -1).all())
    assert torch.equal(gkv_buf[3], torch.arange(512, dtype=torch.int32) + 2000)
    assert bool((gkv_buf[0] == 777).all())
    assert torch.equal(gkv_buf[1], torch.arange(512, dtype=torch.int32) + 10)

    # 2. Snapshot copies row 1 -> row 4 via pool.backing and preserves Layer-36 indices.
    _run_maintenance(snapshot=True, src=[1], dst=[4], ops=[0], errs=[0])
    assert torch.equal(gkv_buf[4], torch.arange(512, dtype=torch.int32) + 10)

    # 3. Restore copies row 4 -> row 5 via pool.backing and init_only=True does not clobber row 5 to -1.
    _run_maintenance(snapshot=False, src=[4], dst=[5], ops=[0], errs=[0])
    assert torch.equal(gkv_buf[5], torch.arange(512, dtype=torch.int32) + 10)


def test_global_kv_index_tp_unbroadcast_commit_invalidates_to_minus_one():
    """When world_size > 1 and broadcast_indices_fn is None, commit() invalidates active rows to -1."""
    buf = torch.full((6, 512), 42, dtype=torch.int32)
    idx_state = GlobalKVIndexState.from_buffer(
        buf,
        widen_width=1,
        world_size=4,
        memory_capacity=torch.tensor([5], dtype=torch.int64),
        allow_zero=False,
    )
    selected = (
        torch.arange(512, dtype=torch.int32).unsqueeze(0).expand(2, 512).contiguous()
    )
    counts = torch.tensor([1, 0], dtype=torch.int32)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        state_rows=torch.tensor([1, 2], dtype=torch.int64),
        starts=torch.tensor([10, 10], dtype=torch.int64),
    )

    # Without broadcast on TP=4, active row 1 must be invalidated to -1 while inactive row 2 is untouched.
    idx_state.commit(selected, counts, meta, broadcast_indices_fn=None)
    assert bool((buf[1] == -1).all())
    assert bool((buf[2] == 42).all())

    # With a broadcast callback on TP=4, active row 1 persists the broadcast indices.
    bcast_val = torch.full((2, 512), 99, dtype=torch.int32)
    idx_state.commit(selected, counts, meta, broadcast_indices_fn=lambda _t: bcast_val)
    assert bool((buf[1] == 99).all())


def test_solodspark_async_early_engram_join_and_first_layer_only_check():
    """Async early tree Engram retains pending handle, joins before decoder, and checks only the first Engram layer."""
    events: list[str] = []
    pending_token = SimpleNamespace(
        raw_history=torch.full((1, 3), 11, dtype=torch.int64), has_stream=True
    )
    joined_history = torch.full((1, 3), 22, dtype=torch.int64)

    class _FakeTableRequests:
        tree_verify = True

        def start_publish_tree_engram(self, **kwargs):
            events.append("start")
            assert kwargs["auxiliary_stream_handle"] == 777
            return pending_token

        def join_publish_tree_engram(self, pending, dependency):
            events.append("join")
            assert pending is pending_token
            assert isinstance(dependency, torch.Tensor)
            return joined_history

    class _FakeDecoder:
        table_requests = _FakeTableRequests()

        def publish_tree_engram(self, **_kwargs):
            raise AssertionError(
                "synchronous publish_tree_engram should not run when async_early_engram=True"
            )

        def __call__(
            self,
            verify_meta,
            *,
            tree_parents=None,
            scratch_page_id=-1,
            precomputed_raw_history=None,
        ):
            events.append("decoder")
            assert precomputed_raw_history is joined_history
            assert tree_parents is not None
            total = int(verify_meta.token_ids.numel())
            return (
                torch.zeros((total, 8), dtype=torch.bfloat16),
                torch.zeros((total, 16), dtype=torch.float32),
                None,
                (),
            )

        def commit(self, *_args, **_kwargs):
            events.append("commit")

    class _FakeDraft:
        def __call__(self, _meta, *, inputs_embeds=None):
            del inputs_embeds
            logits = torch.zeros((1, 4, 16), dtype=torch.float32)
            logits[:, :, 2] = 5.0
            return (
                logits,
                None,
                {"head_hidden": torch.zeros((1, 4, 8), dtype=torch.bfloat16)},
            )

    class _FakeLiteTree:
        class _Cfg:
            depth = 4
            top_k = 4

        config = _Cfg()

        def score(self, _roots, _hidden, top_lp, _top_ids, **_kwargs):
            b, d, k = top_lp.shape
            return torch.full((b, d, k + 1, k), 0.5, dtype=torch.float32), torch.zeros(
                (b, d), dtype=torch.float32
            )

    rnd = solodspark_mod.SoloDSparkTreeRound(
        decoder=_FakeDecoder(),
        draft=_FakeDraft(),
        context=None,
        litetree=_FakeLiteTree(),
        carry=None,
        carry_enabled=False,
        embed_weight=torch.zeros((16, 8), dtype=torch.bfloat16),
        batch=1,
        max_tree_budget=4,
        min_tree_budget=4,
        use_cost_optimal_sizing=False,
        auxiliary_stream=SimpleNamespace(cuda_stream=777),
        async_early_engram=True,
    )
    assert rnd._async_early_engram is True

    draft_meta = SimpleNamespace(
        token_ids=torch.tensor([1, 2, 2, 2], dtype=torch.int64),
        positions=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        requests=torch.zeros((4,), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        lengths=torch.tensor([4], dtype=torch.int32),
        starts=torch.tensor([0], dtype=torch.int64),
        state_rows=torch.tensor([1], dtype=torch.int64),
        page_table=torch.zeros((1, 4), dtype=torch.int32),
        token_page_table=torch.zeros((4, 4), dtype=torch.int32),
        live_counts=torch.tensor([4, 1], dtype=torch.int32),
        sample_indices=torch.arange(4, dtype=torch.int64),
        max_query_tokens=4,
    )
    rnd.run_step(
        slots=torch.tensor([0], dtype=torch.int32),
        generations=torch.tensor([1], dtype=torch.int64),
        pending_tokens=torch.tensor([1], dtype=torch.int64),
        starts=torch.tensor([0], dtype=torch.int64),
        state_rows=torch.tensor([1], dtype=torch.int64),
        page_table=torch.zeros((1, 4), dtype=torch.int32),
        active=torch.tensor([True]),
        seeds=torch.tensor([123], dtype=torch.int64),
        draft_metadata=draft_meta,
        fixed_budget=4,
    )
    assert events == ["start", "join", "decoder", "commit"]

    # Without join_publish_tree_engram, SoloDSparkTreeRound disables async_early_engram.
    no_join_decoder = SimpleNamespace(
        table_requests=SimpleNamespace(
            tree_verify=True, start_publish_tree_engram=lambda **_: None
        ),
        publish_tree_engram=lambda **_: None,
    )
    rnd_no_join = solodspark_mod.SoloDSparkTreeRound(
        decoder=no_join_decoder,
        draft=_FakeDraft(),
        context=None,
        litetree=_FakeLiteTree(),
        carry=None,
        carry_enabled=False,
        embed_weight=torch.zeros((16, 8), dtype=torch.bfloat16),
        batch=1,
        max_tree_budget=4,
        min_tree_budget=4,
        use_cost_optimal_sizing=False,
        auxiliary_stream=SimpleNamespace(cuda_stream=777),
        async_early_engram=True,
    )
    assert rnd_no_join._async_early_engram is False

    # First-Engram-layer-only check exercises production _should_enable_async_early_engram directly:
    # Layer 1 side_task active must block async_early_engram even if Layer 14 has none.
    tr_full = _FakeTableRequests()
    aux = SimpleNamespace(cuda_stream=777)
    dec_l1_side = SimpleNamespace(
        table_requests=tr_full,
        layers=[
            SimpleNamespace(engram=None),
            SimpleNamespace(engram=SimpleNamespace(side_task=object())),
            SimpleNamespace(engram=SimpleNamespace(side_task=None)),
        ],
    )
    assert solodspark_mod._should_enable_async_early_engram(dec_l1_side, aux) is False

    dec_l1_sync = SimpleNamespace(
        table_requests=tr_full,
        layers=[
            SimpleNamespace(engram=None),
            SimpleNamespace(engram=SimpleNamespace(side_task=None)),
            SimpleNamespace(engram=SimpleNamespace(side_task=object())),
        ],
    )
    assert solodspark_mod._should_enable_async_early_engram(dec_l1_sync, aux) is True
    assert solodspark_mod._should_enable_async_early_engram(dec_l1_sync, None) is False
    assert (
        solodspark_mod._should_enable_async_early_engram(
            SimpleNamespace(
                table_requests=tr_full, layers=[SimpleNamespace(engram=None)]
            ),
            aux,
        )
        is False
    )
    assert (
        solodspark_mod._should_enable_async_early_engram(
            SimpleNamespace(
                table_requests=SimpleNamespace(
                    start_publish_tree_engram=lambda *a: None
                ),
                layers=dec_l1_sync.layers,
            ),
            aux,
        )
        is False
    )


def test_inspect_solodspark_checkpoint_skips_hash_and_caches_with_stat_invalidation(
    tmp_path, monkeypatch
):
    """inspect_solodspark_checkpoint skips hashing when verify_sha256=False, hashes once per file, and invalidates on change."""
    ck_dir = _write_solodspark_checkpoint(
        tmp_path / "ck", carry_enabled=False, output_dtype="fp8"
    )
    solodspark_weights._INSPECT_CACHE.clear()

    hash_calls: list[Path] = []
    orig_sha = solodspark_weights.file_sha256

    def _counting_sha(path: Path) -> str:
        hash_calls.append(path.resolve())
        return orig_sha(path)

    monkeypatch.setattr(solodspark_weights, "file_sha256", _counting_sha)

    # 1. verify_sha256=False skips file hashing completely.
    info_unverified = solodspark_weights.inspect_solodspark_checkpoint(
        ck_dir, verify_sha256=False
    )
    assert hash_calls == []
    assert info_unverified["checkpoint_sha256"] is None
    assert info_unverified["has_mtp_merged"] is True
    assert info_unverified["has_litetree"] is True

    # 2. verify_sha256=True hashes each file at most once (composite reuses verified per-file hashes).
    info_verified = solodspark_weights.inspect_solodspark_checkpoint(
        ck_dir, verify_sha256=True
    )
    assert (
        isinstance(info_verified["checkpoint_sha256"], str)
        and len(info_verified["checkpoint_sha256"]) == 64
    )
    assert len(hash_calls) == len(set(hash_calls))
    first_count = len(hash_calls)
    assert first_count >= 3

    # 3. Repeated call hits stat-keyed cache with zero additional hashing; caller mutation cannot poison cache.
    info_verified["has_mtp_merged"] = False
    info_cached = solodspark_weights.inspect_solodspark_checkpoint(
        ck_dir, verify_sha256=True
    )
    assert len(hash_calls) == first_count
    assert info_cached["has_mtp_merged"] is True
    assert info_cached["checkpoint_sha256"] == info_verified["checkpoint_sha256"]

    # 4. Modifying a checkpoint file invalidates the stat cache and recomputes the composite digest.
    mtp_path = ck_dir / "mtp_merged.safetensors"
    save_file(
        {
            "mtp.2.norm.weight": torch.full((4,), 2.0, dtype=torch.bfloat16),
            "mtp.0.main_proj.weight": torch.zeros((4, 32), dtype=torch.float8_e4m3fn),
            "mtp.0.main_proj.scale": torch.full(
                (4, 1), 1.0, dtype=torch.float8_e8m0fnu
            ),
            "mtp.0.extra_marker": torch.ones((2,), dtype=torch.bfloat16),
        },
        str(mtp_path),
    )
    mm = json.loads((ck_dir / "merge_manifest.json").read_text(encoding="utf-8"))
    mm["files_sha256"]["mtp_merged.safetensors"] = hashlib.sha256(
        mtp_path.read_bytes()
    ).hexdigest()
    (ck_dir / "merge_manifest.json").write_text(json.dumps(mm), encoding="utf-8")

    info_updated = solodspark_weights.inspect_solodspark_checkpoint(
        ck_dir, verify_sha256=True
    )
    assert len(hash_calls) > first_count
    assert info_updated["checkpoint_sha256"] != info_verified["checkpoint_sha256"]


def test_deepseek_weight_loader_rejects_bf16_mtp_merged_and_preserves_native_dspark_dtypes(
    tmp_path,
):
    """DeepSeekWeightLoader rejects BF16->MXFP8 requantization; DSparkWeights.load preserves checkpoint dtypes."""
    from hyperflare_recipes.components.block_fp8_weights import BlockFP8WeightLoader

    # 1. BF16 merge_manifest output_dtype is rejected fail-closed.
    bf16_dir = _write_solodspark_checkpoint(
        tmp_path / "bf16_ck", output_dtype="bf16", with_litetree=False
    )
    loader = object.__new__(DeepSeekWeightLoader)
    loader.dspark = True
    loader.solodspark_checkpoint = bf16_dir
    loader._solodspark_merge_manifest = {}
    loader._sources = {
        "mtp.0.main_proj.weight": SimpleNamespace(dtype=torch.float8_e4m3fn),
        "mtp.0.main_proj.scale": SimpleNamespace(dtype=torch.float8_e8m0fnu),
    }
    loader._session = SimpleNamespace(weights=lambda _paths: {})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BlockFP8WeightLoader, "__enter__", lambda self: self)
        with pytest.raises(ValueError, match="requantization is unsupported"):
            loader.__enter__()

    # 2. Even with output_dtype='fp8', a BF16 tensor overriding an FP8 base weight is rejected.
    bad_fp8_dir = _write_solodspark_checkpoint(
        tmp_path / "bad_fp8_ck", output_dtype="fp8", with_litetree=False
    )
    save_file(
        {
            "mtp.0.main_proj.weight": torch.zeros((4, 32), dtype=torch.bfloat16),
            "mtp.2.norm.weight": torch.ones((4,), dtype=torch.bfloat16),
        },
        str(bad_fp8_dir / "mtp_merged.safetensors"),
    )
    mm = json.loads((bad_fp8_dir / "merge_manifest.json").read_text(encoding="utf-8"))
    mm["files_sha256"]["mtp_merged.safetensors"] = hashlib.sha256(
        (bad_fp8_dir / "mtp_merged.safetensors").read_bytes()
    ).hexdigest()
    (bad_fp8_dir / "merge_manifest.json").write_text(json.dumps(mm), encoding="utf-8")

    loader2 = object.__new__(DeepSeekWeightLoader)
    loader2.dspark = True
    loader2.solodspark_checkpoint = bad_fp8_dir
    loader2._solodspark_merge_manifest = {}
    loader2._sources = {
        "mtp.0.main_proj.weight": SimpleNamespace(dtype=torch.float8_e4m3fn),
        "mtp.0.main_proj.scale": SimpleNamespace(dtype=torch.float8_e8m0fnu),
        "mtp.2.norm.weight": SimpleNamespace(dtype=torch.bfloat16),
    }
    loader2._session = SimpleNamespace(
        weights=lambda _paths: {
            "mtp.0.main_proj.weight": SimpleNamespace(dtype=torch.bfloat16),
            "mtp.2.norm.weight": SimpleNamespace(dtype=torch.bfloat16),
        }
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BlockFP8WeightLoader, "__enter__", lambda self: self)
        with pytest.raises(ValueError, match="expected native torch.float8_e4m3fn"):
            loader2.__enter__()

    # 3. DSparkWeights.load preserves checkpoint dtypes (no forced dtype=torch.bfloat16 kwargs).
    tensor_calls: list[tuple[str, dict[str, object]]] = []

    class _FakeLoader:
        config = SimpleNamespace(
            draft=SimpleNamespace(layers=3),
            text={"hidden_size": 5120, "head_dim": 64},
        )
        block_size = 32
        shard = SimpleNamespace(
            world_size=1,
            rank=0,
            partition=lambda n, block_size=1: (0, n),
            padded_partition=lambda n, alignment=1: (0, n),
        )
        _sources: dict[str, object] = {}
        _solodspark_merge_manifest = {"global_kv_tap": {"enabled": False}}

        def load_tensor(self, name: str, **kw):
            tensor_calls.append((name, kw))
            return torch.zeros((4,), dtype=torch.float16)

        def load_padded_tensor(self, name: str, **kw):
            tensor_calls.append((name, kw))
            return torch.zeros((4, 4), dtype=torch.float16)

        def load_layer(self, _idx: int, *, draft: bool = False):
            assert draft is True
            return SimpleNamespace()

        def load_linear(self, _name: str, **_kw):
            return SimpleNamespace()

        def load_linear_group(self, _names):
            return SimpleNamespace()

    loaded = DSparkWeights.load(
        _FakeLoader(), confidence=True, vocabulary_parallel_sampling=True
    )
    assert loaded.markov_embedding.dtype == torch.float16
    assert loaded.markov_head.dtype == torch.float16
    assert loaded.confidence_head.dtype == torch.float16
    for _name, kw in tensor_calls:
        assert "dtype" not in kw


def test_solodspark_validation_dcp_carry_vp_and_bf16_draft_head_metadata(
    tmp_path, monkeypatch
):
    """Validation rejects DCP + SoloDSpark and carry_enabled + VP on TP>1; explicit bf16 metadata is preserved."""
    ck_carry_off = _write_solodspark_checkpoint(
        tmp_path / "carry_off", carry_enabled=False
    )
    ck_carry_on = _write_solodspark_checkpoint(
        tmp_path / "carry_on", carry_enabled=True
    )

    spec_sd = SpeculationParameters(
        method="solodspark",
        draft_tokens=7,
        packed_verification=True,
        draft_prefix_selection="gpu",
    )
    spec_ds = SpeculationParameters(
        method="dspark",
        draft_tokens=7,
        packed_verification=True,
        draft_prefix_selection="gpu",
    )
    ctx_tp4 = ParameterContext(world_size=4)
    ctx_tp1 = ParameterContext(world_size=1)

    # 1. --dcp rejected on solodspark and dspark --solodspark-checkpoint in both validate() and PreparationConfig.
    with pytest.raises(UsageError, match="--dcp is not supported"):
        replace(
            DeepSeek41Parameters(),
            speculation=spec_sd,
            solodspark_checkpoint=str(ck_carry_off),
            dcp=True,
        ).validate(ctx_tp4)

    with pytest.raises(UsageError, match="--dcp is not supported"):
        replace(
            DeepSeek41Parameters(),
            speculation=spec_ds,
            solodspark_checkpoint=str(ck_carry_off),
            dcp_degree=2,
        ).validate(ctx_tp4)

    with pytest.raises(ValueError, match="--dcp is not supported"):
        bootstrap_mod.PreparationConfig(
            devices=(0, 1, 2, 3),
            is_sm121=False,
            parameters=replace(
                DeepSeek41Parameters(),
                speculation=spec_sd,
                solodspark_checkpoint=str(ck_carry_off),
                dcp=True,
            ),
        )

    with pytest.raises(ValueError, match="--dcp is not supported"):
        bootstrap_mod.PreparationConfig(
            devices=(0, 1, 2, 3),
            is_sm121=False,
            parameters=replace(
                DeepSeek41Parameters(),
                speculation=spec_ds,
                solodspark_checkpoint=str(ck_carry_off),
                dcp_degree=2,
            ),
        )

    # 1b. SM103 rejected on solodspark and dspark --solodspark-checkpoint in both validate() and PreparationConfig.
    sm103_gpu = SimpleNamespace(
        index=0, capability=(10, 3), free_bytes=1 << 40, total_bytes=1 << 40
    )
    sm120_gpu = SimpleNamespace(
        index=1, capability=(12, 0), free_bytes=1 << 40, total_bytes=1 << 40
    )
    ctx_sm103 = ParameterContext(world_size=1, gpus=(sm103_gpu,))
    ctx_mixed = ParameterContext(world_size=2, gpus=(sm103_gpu, sm120_gpu))
    for ctx_bad in (ctx_sm103, ctx_mixed):
        with pytest.raises(UsageError, match="SM103 preparation does not support"):
            replace(
                DeepSeek41Parameters(),
                speculation=spec_sd,
                solodspark_checkpoint=str(ck_carry_off),
            ).validate(ctx_bad)
        with pytest.raises(UsageError, match="SM103 preparation does not support"):
            replace(
                DeepSeek41Parameters(),
                speculation=spec_ds,
                solodspark_checkpoint=str(ck_carry_off),
            ).validate(ctx_bad)

    from hyperflare_recipes.recipes.deepseek41.sm103 import (
        ExpertPlacement,
        SM103Config,
    )

    sm103_cfg = SM103Config(
        placements=(("layer0", ExpertPlacement(experts=1, host=(), hbm=(0,))),)
    )
    for bad_spec in (
        replace(spec_sd, graph_budget=80),
        replace(spec_ds, graph_budget=80),
    ):
        with pytest.raises(ValueError, match="SM103 preparation does not support"):
            bootstrap_mod.PreparationConfig(
                devices=(0,),
                sm103=sm103_cfg,
                kernel_cache=tmp_path / "kcache",
                parameters=replace(
                    DeepSeek41Parameters(),
                    speculation=bad_spec,
                    solodspark_checkpoint=str(ck_carry_off),
                    expert_scale_compression=replace(
                        DeepSeek41Parameters().expert_scale_compression, encoding=None
                    ),
                    prompt_logprobs=False,
                    row_shard_prefill=False,
                    packed_prefill=False,
                    vocabulary_parallel_sampling=False,
                ),
            )

    # 2. carry_enabled=True + vocabulary_parallel_sampling rejected on TP>1.
    with pytest.raises(UsageError, match="carry_enabled=True do not support"):
        replace(
            DeepSeek41Parameters(),
            speculation=spec_sd,
            solodspark_checkpoint=str(ck_carry_on),
            vocabulary_parallel_sampling=True,
        ).validate(ctx_tp4)

    # carry_enabled=False + vocabulary_parallel_sampling on TP4 passes validation.
    replace(
        DeepSeek41Parameters(),
        speculation=spec_sd,
        solodspark_checkpoint=str(ck_carry_off),
        vocabulary_parallel_sampling=True,
    ).validate(ctx_tp4)

    # carry_enabled=True + vocabulary_parallel_sampling=False on TP4 passes validation.
    replace(
        DeepSeek41Parameters(),
        speculation=spec_sd,
        solodspark_checkpoint=str(ck_carry_on),
        vocabulary_parallel_sampling=False,
    ).validate(ctx_tp4)

    # carry_enabled=True on TP=1 (no VP) passes validation.
    replace(
        DeepSeek41Parameters(),
        speculation=spec_sd,
        solodspark_checkpoint=str(ck_carry_on),
        vocabulary_parallel_sampling=False,
    ).validate(ctx_tp1)

    # 3. adjust_resolved preserves explicit --draft-head-quantization bf16 vs omitted default None.
    base_sd = replace(
        RECIPE.parameters,
        speculation=spec_sd,
        solodspark_checkpoint=str(ck_carry_off),
        draft_quantization=replace(
            RECIPE.parameters.draft_quantization, draft_head_quantization="nvfp4"
        ),
    )
    resolved_default = base_sd.adjust_resolved(
        base_sd, ParameterContext(world_size=4, explicit_flags=frozenset())
    )
    assert resolved_default.draft_quantization.draft_head_quantization is None

    explicit_bf16 = replace(
        base_sd,
        draft_quantization=replace(
            base_sd.draft_quantization, draft_head_quantization="bf16"
        ),
    )
    resolved_explicit = explicit_bf16.adjust_resolved(
        explicit_bf16,
        ParameterContext(
            world_size=4, explicit_flags=frozenset({"--draft-head-quantization"})
        ),
    )
    assert resolved_explicit.draft_quantization.draft_head_quantization == "bf16"
    resolved_cfg_flag = explicit_bf16.adjust_resolved(
        explicit_bf16,
        ParameterContext(
            world_size=4, explicit_flags=frozenset({"draft_head_quantization"})
        ),
    )
    assert resolved_cfg_flag.draft_quantization.draft_head_quantization == "bf16"
    assert (
        bootstrap_mod.PreparationConfig(
            parameters=resolved_explicit
        ).draft_head_quantization
        is None
    )

    # 4. DeepSeek V4.1 SoloDSpark defines its SM120 TP4 default round-latency profile in deepseek41.solodspark.
    assert solodspark_mod.DEFAULT_SM120_TP4_COST_MS == (5.66, 6.55, 7.56, 10.95)
    assert (
        solodspark_mod.SOLODSPARK_SM120_TP4_COST_MS
        == solodspark_mod.DEFAULT_SM120_TP4_COST_MS
    )

    # 5. vp_tree_verifier delegates top-K carry extraction to prediction_carry.extract_topk_carry_from_logits.
    carry_calls: list[tuple] = []
    orig_extract = prediction_carry.extract_topk_carry_from_logits

    def _spy_extract(*args, **kwargs):
        carry_calls.append((args, kwargs))
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(
        prediction_carry, "extract_topk_carry_from_logits", _spy_extract
    )
    tiny_tree = SimpleNamespace(
        tokens=torch.tensor([[1, 2]], dtype=torch.int64),
        parents=torch.tensor([[-1, 0]], dtype=torch.int32),
        depths=torch.tensor([[0, 1]], dtype=torch.int32),
        valid_nodes=torch.tensor([2], dtype=torch.int32),
        budget=2,
    )
    vp_tree_verifier.sample_and_match_tree_verify(
        tiny_tree,
        target_logits=torch.zeros((1, 2, 16), dtype=torch.float32),
        seeds=torch.tensor([7], dtype=torch.int64),
        root_positions=torch.tensor([0], dtype=torch.int64),
        active=torch.tensor([True]),
        temperature=1.0,
        compute_carry_top8=True,
        carry_topk=4,
    )
    assert len(carry_calls) == 1


def test_attention_commit_window_path_bounds_and_validation(monkeypatch):
    """PreparedAttention.commit validates accepted_path and window_cache capacity and passes bounds to _commit_window_path."""
    from hyperflare_recipes.recipes.deepseek41 import attention as attn_mod

    captured: list[tuple[object, tuple, tuple]] = []

    def _fake_wrap(kernel):
        class _Launcher:
            def __getitem__(self, grid):
                def _invoke(*args, **kwargs):
                    del kwargs
                    captured.append((kernel, grid, args))

                return _invoke

        return _Launcher()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap)

    attn = object.__new__(attn_mod.PreparedAttention)
    attn.window = torch.zeros((4, 128 * 528), dtype=torch.uint8)
    attn.mode = "verify"
    attn.global_kv = None

    meta = SimpleNamespace(
        state_rows=torch.tensor([1, 2], dtype=torch.int64),
        starts=torch.tensor([10, 20], dtype=torch.int64),
    )
    counts = torch.tensor([3, 4], dtype=torch.int32)
    staged_ok = torch.zeros((2, (128 + 8) * 528), dtype=torch.uint8)

    # Empty path width, mismatched batch, and window_cache lacking staged slots fail closed.
    with pytest.raises(ValueError, match="path_width > 0"):
        attn.commit(
            counts,
            (staged_ok, None),
            meta,
            accepted_path=torch.empty((2, 0), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="accepted_path must have shape"):
        attn.commit(
            counts,
            (staged_ok, None),
            meta,
            accepted_path=torch.zeros((1, 4), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="128-token history prefix"):
        attn.commit(
            counts,
            (torch.zeros((2, 128 * 528), dtype=torch.uint8), None),
            meta,
            accepted_path=torch.zeros((2, 4), dtype=torch.int32),
        )

    # Valid path passes exact PATH_WIDTH and TOKEN_CAPACITY to _commit_window_path.
    path = torch.tensor(
        [[0, 2, -1, 3, -1, -1], [0, 1, 4, 7, -1, -1]], dtype=torch.int32
    )
    attn.commit(counts, (staged_ok, None), meta, accepted_path=path)
    assert len(captured) == 1
    kernel, grid, args = captured[0]
    assert kernel is attn_mod._commit_window_path
    assert grid == (6, 2)
    assert args[9] == 6  # PATH_WIDTH
    assert args[10] == 8  # TOKEN_CAPACITY
    assert args[11] == 4  # NUM_ROWS (attn.window.shape[0])
    assert args[12] == 1024  # BLOCK


def test_solodspark_hybrid_tree_chain_transition_rejects_stale_carry_cpu():
    """SoloDSparkTreeRound invalidates carry across hybrid tree -> chain/decode -> tree transitions with fixed (slot, generation)."""
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.prediction_carry import PredictionCarryState

    vocab, hidden, max_w, noise_id = 32, 8, 4, 31
    embed_w = (
        torch.arange(vocab * hidden, dtype=torch.float32).view(vocab, hidden).bfloat16()
    )
    carry = PredictionCarryState.allocate(
        slots=4, max_block=max_w, device="cpu", topk=4, mask_id=noise_id
    )
    seen_embeddings: list[torch.Tensor] = []

    class _FakeDraft:
        def __call__(self, meta, *, precomputed_embedding=None, **_kw):
            assert precomputed_embedding is not None
            seen_embeddings.append(precomputed_embedding.clone())
            b = int(meta.starts.numel())
            logits = torch.full((b, max_w, vocab), -10.0, dtype=torch.float32)
            # Draft proposes token 12 at depth 0 and token 15 at depth 1.
            logits[:, 0, 12] = 10.0
            logits[:, 1, 15] = 10.0
            return logits, None, {"head_hidden": torch.zeros((b, max_w, hidden))}

    class _FakeLiteTree:
        config = SimpleNamespace(top_k=2, depth=3)

        def score(self, roots, hidden_in, top_lp, cand_ids, **_kw):
            b, d, k = cand_ids.shape
            scores = torch.full((b, d, k + 1, k), 0.1, dtype=torch.float32)
            scores[:, :, 0, 0] = 0.9
            scores[:, :, 1, 0] = 0.8
            return scores, None

    class _FakeDecoder:
        def __call__(self, meta, **_kw):
            total = int(meta.token_ids.numel())
            logits = torch.full((total, vocab), -10.0, dtype=torch.float32)
            # Root (node 0) picks token 12 (accepts node 1), node 1 picks bonus token 15 (matches node 2 input!),
            # node 2 predicts token 21 -> carried into next round's position 1!
            logits[0, 12] = 10.0
            logits[1, 15] = 10.0
            logits[2, 21] = 10.0
            logits[3, 22] = 10.0
            return (
                torch.zeros((total, hidden), dtype=torch.bfloat16),
                logits,
                None,
                None,
            )

        def commit(self, *_a, **_kw):
            pass

    rnd = solodspark_mod.SoloDSparkTreeRound(
        decoder=_FakeDecoder(),
        draft=_FakeDraft(),
        context=None,
        litetree=_FakeLiteTree(),
        carry=carry,
        carry_enabled=True,
        carry_topk=4,
        embed_weight=embed_w,
        batch=1,
        max_tree_budget=max_w,
        min_tree_budget=max_w,
        noise_token_id=noise_id,
        use_cost_optimal_sizing=False,
    )

    def _run_round(start_pos: int, pending_tok: int):
        starts = torch.tensor([start_pos], dtype=torch.int64)
        pt = torch.zeros((1, 4), dtype=torch.int32)
        dmeta = Metadata(
            token_ids=torch.tensor(
                [pending_tok, noise_id, noise_id, noise_id], dtype=torch.int64
            ),
            positions=torch.arange(start_pos, start_pos + max_w, dtype=torch.int64),
            requests=torch.zeros((max_w,), dtype=torch.int32),
            query_start_loc=torch.tensor([0, max_w], dtype=torch.int32),
            starts=starts,
            lengths=torch.tensor([max_w], dtype=torch.int32),
            state_rows=torch.tensor([1], dtype=torch.int64),
            page_table=pt,
            token_page_table=pt.expand(max_w, -1),
            live_counts=torch.tensor([max_w, 1], dtype=torch.int32),
            sample_indices=torch.arange(max_w, dtype=torch.int64),
            max_query_tokens=max_w,
        )
        return rnd.run_step(
            slots=torch.tensor([1], dtype=torch.int32),
            generations=torch.tensor([7], dtype=torch.int64),
            pending_tokens=torch.tensor([pending_tok], dtype=torch.int64),
            starts=starts,
            state_rows=torch.tensor([1], dtype=torch.int64),
            page_table=pt,
            active=torch.tensor([True]),
            seeds=torch.tensor([0], dtype=torch.int64),
            draft_metadata=dmeta,
            temperatures=torch.tensor([0.0], dtype=torch.float32),
            fixed_budget=max_w,
        )

    # Round 1: cold start at pos=10 -> populates slot 1 carry (expected_start = 10 + accepted, pending = bonus).
    tree1, ver1 = _run_round(start_pos=10, pending_tok=5)
    acc1 = int(ver1.path_len[0].item())
    bonus1 = int(ver1.bonus_tokens[0].item())
    assert carry.valid[1].item() is True
    assert carry.expected_start[1].item() == 10 + acc1
    assert carry.ids[1, 0, 0].item() == bonus1
    # Inject a known non-mask distribution at carry position 1 so reuse vs fallback is unambiguous.
    carry.ids[1, 1, 0] = 21
    carry.probs[1, 1, :] = 0.0
    carry.probs[1, 1, 0] = 1.0

    # Round 2: consecutive tree round at exact expected_start and bonus1 -> MUST blend carry token 21 at pos 1!
    _run_round(start_pos=10 + acc1, pending_tok=bonus1)
    torch.testing.assert_close(seen_embeddings[-1][1], embed_w[21])

    # Round 3: intervening narrow chain / decode step advances starts by +3 with fixed (slot=1, gen=7)!
    exp_start = int(carry.expected_start[1].item())
    exp_bonus = int(carry.ids[1, 0, 0].item())
    carry.ids[1, 1, 0] = 23
    carry.probs[1, 1, :] = 0.0
    carry.probs[1, 1, 0] = 1.0
    _run_round(start_pos=exp_start + 3, pending_tok=exp_bonus)
    torch.testing.assert_close(seen_embeddings[-1][1], embed_w[noise_id])

    # Round 4: snapshot/restore rollback to exact expected_start with a different pending token -> MUST reject carry!
    exp_start2 = int(carry.expected_start[1].item())
    exp_bonus2 = int(carry.ids[1, 0, 0].item())
    carry.ids[1, 1, 0] = 24
    carry.probs[1, 1, :] = 0.0
    carry.probs[1, 1, 0] = 1.0
    alt_tok = (exp_bonus2 + 1) % (noise_id - 1)
    _run_round(start_pos=exp_start2, pending_tok=alt_tok)
    torch.testing.assert_close(seen_embeddings[-1][1], embed_w[noise_id])


def test_side_stream_joins_include_persistent_flag_tensors_and_broadcast_batch_packed(
    monkeypatch,
):
    """Side-stream joins in solodspark.py and attention.py pass persistent flags in mutates_args, and broadcast batch includes packed shapes."""
    from hyperflare_recipes.recipes.deepseek41 import attention as attn_mod
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        _global_kv_index_broadcast_batch,
    )

    # 1. _join_solodspark_draft_kv_commit declares "flags" in mutates_args and reads _context_flag_tensors at run time.
    join_schema = torch.ops.flare.solodspark_join_draft_kv_commit.default._schema
    mutated_names = {
        arg.name
        for arg in join_schema.arguments
        if arg.alias_info is not None and arg.alias_info.is_write
    }
    assert "flags" in mutated_names

    # Verify _context_flag_tensors populated AFTER SoloDSparkTreeRound.__init__ is passed into _join_solodspark_draft_kv_commit.
    join_calls: list[tuple] = []
    monkeypatch.setattr(
        solodspark_mod,
        "_start_solodspark_draft_kv_commit",
        lambda *args: None,
    )
    monkeypatch.setattr(
        solodspark_mod,
        "_join_solodspark_draft_kv_commit",
        lambda *args: join_calls.append(args),
    )
    monkeypatch.setattr(solodspark_mod, "order_barrier", lambda *a, **kw: None)
    monkeypatch.setattr(
        solodspark_mod,
        "_build_tree_context_slots",
        lambda meta, counts, path: torch.zeros((4,), dtype=torch.int64),
    )

    fake_ctx = SimpleNamespace(
        fused_commit=True,
        draft_windows=[torch.zeros((2, 4), dtype=torch.bfloat16)],
        stream_handle=1234,
        _context_flag_tensors=[],  # empty at __init__ time, populated later by finalizer!
        start_prepare=lambda aux, meta, anchors=(): (
            aux,
            meta.positions,
            [torch.zeros((2,), dtype=torch.float32)],
            torch.zeros((8,), dtype=torch.uint8),
            torch.zeros((1, 4, 8), dtype=torch.bfloat16),
        ),
    )

    # Exercise the exact join expression via a mocked accepted_counts tensor with is_cuda=True via FakeTensorMode.
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        dev = torch.device("cuda:0")
        c_flag_a = torch.empty((4,), dtype=torch.int32, device=dev)
        c_flag_b = torch.empty((4,), dtype=torch.int32, device=dev)
        fake_ctx.draft_windows = [torch.empty((2, 4), dtype=torch.bfloat16, device=dev)]
        fake_ctx._context_flag_tensors = []

        class _StubDec:
            def __call__(self, meta, **_kw):
                t = int(meta.token_ids.numel())
                return (
                    torch.empty((t, 8), dtype=torch.bfloat16, device=dev),
                    torch.empty((t, 16), dtype=torch.float32, device=dev),
                    torch.empty((t, 8), dtype=torch.bfloat16, device=dev),
                    None,
                )

            def commit(self, *_a, **_kw):
                pass

        class _StubDraft:
            def __call__(self, meta, **_kw):
                return (
                    torch.empty((1, 4, 16), dtype=torch.float32, device=dev),
                    None,
                    {
                        "head_hidden": torch.empty(
                            (1, 4, 8), dtype=torch.float32, device=dev
                        )
                    },
                )

        class _StubLT:
            config = SimpleNamespace(top_k=2, depth=3)

            def score(self, roots, hidden_in, top_lp, cand_ids, **_kw):
                return torch.empty((1, 3, 3, 2), dtype=torch.float32, device=dev), None

            def score_with_hedge(self, roots, hidden_in, top_lp, cand_ids, **_kw):
                s = torch.empty((1, 3, 3, 2), dtype=torch.float32, device=dev)
                return s, None, s

        def stub_commit(*a, **kw):
            return SimpleNamespace(
                emitted_count=torch.empty((1,), dtype=torch.int32, device=dev)
            )

        monkeypatch.setattr(
            solodspark_mod,
            "build_best_first_trees_batched",
            lambda *a, **kw: solodspark_mod.DraftTreeBatch(
                tokens=torch.empty((1, 4), dtype=torch.int64, device=dev),
                parents=torch.empty((1, 4), dtype=torch.int32, device=dev),
                depths=torch.empty((1, 4), dtype=torch.int32, device=dev),
                positions=torch.empty((1, 4), dtype=torch.int64, device=dev),
                lengths=torch.empty((1,), dtype=torch.int32, device=dev),
            ),
        )
        monkeypatch.setattr(
            solodspark_mod,
            "sample_and_match_tree_verify",
            lambda *a, **kw: solodspark_mod.TreeVerificationResult(
                path_len=torch.empty((1,), dtype=torch.int32, device=dev),
                path_nodes=torch.empty((1, 4), dtype=torch.int32, device=dev),
                emitted_tokens=torch.empty((1, 4), dtype=torch.int64, device=dev),
                path_input_tokens=torch.empty((1, 4), dtype=torch.int64, device=dev),
                terminal_node=torch.empty((1,), dtype=torch.int32, device=dev),
                bonus_tokens=torch.empty((1,), dtype=torch.int64, device=dev),
                acceptance=torch.empty((1,), dtype=torch.int32, device=dev),
                carry_src_rows=torch.empty((1, 4), dtype=torch.int32, device=dev),
                carry_top8_ids=None,
                carry_top8_probs=None,
                path_sample_indices=torch.empty((4,), dtype=torch.int64, device=dev),
            ),
        )
        fake_ctx.start_prepare = lambda aux, meta, anchors=(): (
            aux,
            meta.positions,
            [torch.empty((2,), dtype=torch.float32, device=dev)],
            torch.empty((8,), dtype=torch.uint8, device=dev),
            torch.empty((1, 4, 8), dtype=torch.bfloat16, device=dev),
        )

        rnd = solodspark_mod.SoloDSparkTreeRound(
            decoder=_StubDec(),
            draft=_StubDraft(),
            context=fake_ctx,
            litetree=_StubLT(),
            carry=None,
            carry_enabled=False,
            embed_weight=torch.empty((16, 8), dtype=torch.bfloat16, device=dev),
            batch=1,
            max_tree_budget=4,
            min_tree_budget=4,
            commit_op=stub_commit,
            use_cost_optimal_sizing=False,
            overlap_context=True,
        )
        # Session finalizer populates _context_flag_tensors AFTER __init__!
        fake_ctx._context_flag_tensors = [c_flag_a, c_flag_b]
        pt = torch.empty((1, 2), dtype=torch.int32, device=dev)
        from hyperflare_recipes.components.paged_batch import Metadata

        dm = Metadata(
            token_ids=torch.empty((4,), dtype=torch.int64, device=dev),
            positions=torch.empty((4,), dtype=torch.int64, device=dev),
            requests=torch.empty((4,), dtype=torch.int32, device=dev),
            query_start_loc=torch.empty((2,), dtype=torch.int32, device=dev),
            starts=torch.empty((1,), dtype=torch.int64, device=dev),
            lengths=torch.empty((1,), dtype=torch.int32, device=dev),
            state_rows=torch.empty((1,), dtype=torch.int64, device=dev),
            page_table=pt,
            token_page_table=pt.expand(4, -1),
            live_counts=torch.empty((2,), dtype=torch.int32, device=dev),
            sample_indices=torch.empty((4,), dtype=torch.int64, device=dev),
            max_query_tokens=4,
        )
        rnd.run_step(
            slots=torch.empty((1,), dtype=torch.int32, device=dev),
            generations=torch.empty((1,), dtype=torch.int64, device=dev),
            pending_tokens=torch.empty((1,), dtype=torch.int64, device=dev),
            starts=torch.empty((1,), dtype=torch.int64, device=dev),
            state_rows=torch.empty((1,), dtype=torch.int64, device=dev),
            page_table=pt,
            active=torch.empty((1,), dtype=torch.bool, device=dev),
            seeds=torch.empty((1,), dtype=torch.int64, device=dev),
            draft_metadata=dm,
            fixed_budget=4,
        )
        assert len(join_calls) == 1
        passed_flags = join_calls[0][8]
        assert passed_flags == [c_flag_a, c_flag_b]

    # 2. PreparedGlobalKV.start_stage_tree / finish_stage_tree includes persistent flags in live_bufs across r2_dual, r2, and r1.
    tree_join_calls: list[list[torch.Tensor]] = []
    monkeypatch.setattr(attn_mod, "_start_tree_stage_r2_dual", lambda *a: None)
    monkeypatch.setattr(attn_mod, "_start_tree_stage_r2", lambda *a: None)
    monkeypatch.setattr(attn_mod, "_start_tree_stage_r1", lambda *a: None)
    monkeypatch.setattr(
        attn_mod,
        "_join_tree_stage",
        lambda src, dep, live_bufs, read_bufs, ic, lc, st: tree_join_calls.append(
            list(live_bufs)
        ),
    )
    monkeypatch.setattr(attn_mod, "order_barrier", lambda *a, **kw: None)

    dual_f = torch.zeros((4,), dtype=torch.int32)
    gate_f = torch.zeros((4,), dtype=torch.int32)
    val_f = torch.zeros((4,), dtype=torch.int32)
    ik_f = torch.zeros((4,), dtype=torch.int32)

    def _make_gkv(ratio: int, use_dual: bool):
        gkv = object.__new__(attn_mod.PreparedGlobalKV)
        gkv.ratio = ratio
        gkv.eps = 1e-6
        gkv.index_norm_weight = torch.zeros((128,), dtype=torch.bfloat16)
        gkv.index_key = SimpleNamespace(
            allocate=lambda dev: torch.zeros(
                (4, 128), dtype=torch.bfloat16, device=dev
            ),
            weight=torch.zeros((128, 512), dtype=torch.bfloat16),
            plan=SimpleNamespace(handle=1),
            persistent_flags=ik_f,
        )
        gkv.writer = SimpleNamespace(
            cache=torch.zeros((2, 128), dtype=torch.uint8),
            plan=SimpleNamespace(handle=2),
        )
        comp = SimpleNamespace(
            project_values=SimpleNamespace(
                allocate=lambda dev: torch.zeros(
                    (4, 512), dtype=torch.float32, device=dev
                ),
                weight=torch.zeros((512, 8), dtype=torch.bfloat16),
                plan=SimpleNamespace(handle=3),
                persistent_flags=val_f,
            ),
            project_gates=SimpleNamespace(
                allocate=lambda dev: torch.zeros(
                    (4, 512), dtype=torch.float32, device=dev
                ),
                weight=torch.zeros((512, 8), dtype=torch.bfloat16),
                plan=SimpleNamespace(handle=4),
                persistent_flags=gate_f,
            ),
            weight=torch.zeros((512,), dtype=torch.bfloat16),
            plan=SimpleNamespace(handle=5),
            tree_stage_plan=SimpleNamespace(handle=6),
            tree_pair_qsl=torch.zeros((5,), dtype=torch.int32),
            tree_pair_state_ids=torch.zeros((4,), dtype=torch.int64),
            tree_pair_live=torch.zeros((2,), dtype=torch.int32),
            state_ids=torch.zeros((1,), dtype=torch.int64),
            tree_stage_skip_commit=True,
            _resolve_pending_views=lambda: (
                torch.zeros((2, 512), dtype=torch.float32),
                torch.zeros((2, 512), dtype=torch.float32),
                None,
            ),
            _dual_proj=(
                torch.zeros((512, 8), dtype=torch.bfloat16),
                torch.zeros((512, 8), dtype=torch.bfloat16),
                dual_f,
                512,
                512,
                8,
                1,
                16,
            )
            if use_dual
            else None,
        )
        gkv.compressor = comp
        return gkv

    src_t = torch.zeros((4, 8), dtype=torch.bfloat16)
    dep_t = torch.zeros((1,), dtype=torch.float32)
    meta_t = SimpleNamespace(
        requests=torch.zeros((4,), dtype=torch.int32),
        state_rows=torch.zeros((1,), dtype=torch.int64),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        starts=torch.tensor([0], dtype=torch.int64),
        live_counts=torch.tensor([4, 1], dtype=torch.int32),
    )
    plan_t = SimpleNamespace(
        comp_angles=torch.zeros((4, 64), dtype=torch.float32),
        physical_slots=torch.zeros((4,), dtype=torch.int64),
        pair_even_tok=torch.zeros((4,), dtype=torch.int32),
        pair_use_pending=torch.zeros((4,), dtype=torch.int32),
        comp_pos=torch.zeros((4,), dtype=torch.int64),
        uses_scratch_page=True,
    )
    idx_t = SimpleNamespace(
        cache=torch.zeros((2, 128), dtype=torch.uint8),
        plan=SimpleNamespace(handle=9),
    )

    for ratio, use_dual, expected_flags in (
        (2, True, (dual_f, ik_f)),
        (2, False, (gate_f, val_f, ik_f)),
        (1, False, (val_f, ik_f)),
    ):
        tree_join_calls.clear()
        gkv = _make_gkv(ratio, use_dual)
        pend = gkv.start_stage_tree(src_t, idx_t, meta_t, plan_t, stream_handle=555)
        gkv.finish_stage_tree(pend, dep_t)
        assert len(tree_join_calls) == 1
        for ef in expected_flags:
            assert any(ef is b for b in tree_join_calls[0])

    # 3. _global_kv_index_broadcast_batch includes non-power-of-two batch sizes from packed_speculative_shapes.
    cfg_packed = SimpleNamespace(
        dspark=True,
        solodspark_checkpoint="/tmp/fake",
        solodspark_global_kv_tap_max_batch=15,
        batch_capacities=(1, 2, 4, 8, 16),
        packed_speculative_shapes=((6, 12), (12, 24), (16, 32)),
    )
    assert _global_kv_index_broadcast_batch(cfg_packed) == 12
    assert (
        _global_kv_index_broadcast_batch(
            SimpleNamespace(
                dspark=True,
                solodspark_checkpoint="/tmp/fake",
                solodspark_global_kv_tap_max_batch=15,
                batch_capacities=(1, 2, 4, 8, 16),
                packed_speculative_shapes=((6, 12),),
            )
        )
        == 8
    )
    assert (
        _global_kv_index_broadcast_batch(
            SimpleNamespace(
                dspark=True,
                solodspark_checkpoint="/tmp/fake",
                solodspark_global_kv_tap_max_batch=15,
                batch_capacities=(1,),
                packed_speculative_shapes=((1, 4),),
            )
        )
        == 1
    )


def test_prepared_solodspark_helios_round_requires_result_runtime_on_tp_and_staged_gkv_layer_guard():
    """PreparedSoloDSparkHeliosRound rejects world_size > 1 without result_runtime and staged compile guards global_kv_index_layer."""
    from hyperflare_recipes.recipes.deepseek41 import staged as staged_mod

    # 1. PreparedSoloDSparkHeliosRound.prepare fails closed without partial mutation when world_size > 1 and result_runtime is None.
    fake_owner = SimpleNamespace(
        pool=SimpleNamespace(backing=torch.zeros((1,), dtype=torch.uint8)),
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=4, rank=0),
            solodspark=SimpleNamespace(
                litetree=SimpleNamespace(
                    config=SimpleNamespace(top_k=4, depth=3),
                    markov_fusion=None,
                ),
            ),
        ),
        result_runtime=None,
    )
    rnd = solodspark_mod.PreparedSoloDSparkHeliosRound(
        fake_owner,
        1,
        4,
        "solodspark.test",
    )
    with pytest.raises(ValueError, match="requires result_runtime when world_size > 1"):
        rnd.prepare()
    assert rnd.round is None
    assert rnd._draft_meta_qsl is None

    # 2. _validate_staged_gkv_index_layer accepts the final index-source layer (36) and rejects earlier layers.
    layers_36 = [
        SimpleNamespace(
            attention=SimpleNamespace(selectors=([object()] if i in (20, 36) else []))
        )
        for i in range(40)
    ]
    dec_ok = SimpleNamespace(
        global_kv_index_layer=36,
        global_kv_index_state=object(),
        layers=layers_36,
    )
    assert staged_mod._validate_staged_gkv_index_layer(dec_ok) == 36

    dec_early_layers = SimpleNamespace(
        global_kv_index_layer=20,
        global_kv_index_state=object(),
        layers=layers_36,
    )
    with pytest.raises(ValueError, match="at or after the final index-source layer"):
        staged_mod._validate_staged_gkv_index_layer(dec_early_layers)

    dec_early_cfg = SimpleNamespace(
        global_kv_index_layer=20,
        global_kv_index_state=object(),
        layers=[],
        weights=SimpleNamespace(
            config=SimpleNamespace(text={"index_source_layer_ids": [20, 36]})
        ),
    )
    with pytest.raises(ValueError, match="at or after the final index-source layer"):
        staged_mod._validate_staged_gkv_index_layer(dec_early_cfg)


def test_solodspark_run_step_fork_join_pins_head_hidden_in_fx_graph(monkeypatch):
    """SoloDSparkTreeRound.run_step pins non-input head_hidden and roots64 through flare::litetree_join_stream across draft.run_head."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components.litetree import (
        DraftTreeBatch,
        PreparedLiteTreeScorer,
    )
    from hyperflare_recipes.components.litetree_weights import (
        LiteTreeConfig,
        LiteTreeWeights,
        litetree_expected_head_shapes,
    )
    from hyperflare_recipes.components.paged_batch import Metadata

    batch, block_size, max_w, draft_depth, vocab, h_dim, top_k, rank = (
        2,
        5,
        4,
        3,
        32,
        16,
        4,
        8,
    )
    cfg = LiteTreeConfig(
        top_k=top_k,
        embed_dim=h_dim,
        hidden_dim=h_dim,
        depth=draft_depth,
        rank=rank,
        mlp_dim=16,
        hidden_features=4,
    )
    shapes = litetree_expected_head_shapes(cfg)

    with FakeTensorMode():
        dev = torch.device("cuda:0")
        lt_weights = LiteTreeWeights(
            config=cfg,
            head={
                k: torch.empty(sh, dtype=torch.float32, device=dev)
                for k, sh in shapes.items()
            },
        )
        embed_w = torch.empty((vocab, h_dim), dtype=torch.bfloat16, device=dev)
        scorer = PreparedLiteTreeScorer(lt_weights, embed_w, bf16_projections=True)
        head_proj = torch.empty((vocab, h_dim), dtype=torch.bfloat16, device=dev)

        class _FakeSplitDraft:
            def run_backbone(self, meta, **_kw):
                rows = int(meta.token_ids.numel())
                normed = (
                    torch.empty((rows, h_dim), dtype=torch.bfloat16, device=dev) + 0.5
                )
                return normed, normed

            def run_head(self, normed_flat):
                return torch.nn.functional.linear(normed_flat, head_proj)

            def __call__(self, *_a, **_kw):
                raise AssertionError(
                    "split-head path should call run_backbone/run_head"
                )

        class _FakePipelined:
            def __call__(
                self,
                draft_logits_d,
                pending_tokens,
                head_hidden,
                *,
                root_state=None,
                hidden_state=None,
                **_kw,
            ):
                del draft_logits_d, pending_tokens, head_hidden
                assert root_state is not None and hidden_state is not None
                top_lp = torch.empty(
                    (batch, draft_depth, top_k), dtype=torch.float32, device=dev
                )
                top_ids = torch.empty(
                    (batch, draft_depth, top_k), dtype=torch.int64, device=dev
                )
                scores = (
                    torch.empty(
                        (batch, draft_depth, top_k + 1, top_k),
                        dtype=torch.float32,
                        device=dev,
                    )
                    + hidden_state.g_mix.sum() * 0.0
                    + root_state.u_root.sum() * 0.0
                )
                none_lp = torch.empty(
                    (batch, draft_depth, top_k + 1), dtype=torch.float32, device=dev
                )
                return top_lp, top_ids, scores, none_lp, None

        class _FakeDecoder:
            def __call__(self, meta, **_kw):
                total = int(meta.token_ids.numel())
                return (
                    torch.empty((total, h_dim), dtype=torch.bfloat16, device=dev),
                    torch.empty((total, vocab), dtype=torch.float32, device=dev),
                    None,
                    None,
                )

            def commit(self, *_a, **_kw):
                pass

        def _fake_build_tree(*_a, **_kw):
            return DraftTreeBatch(
                tokens=torch.empty((batch, max_w), dtype=torch.int64, device=dev),
                parents=torch.empty((batch, max_w), dtype=torch.int32, device=dev),
                depths=torch.empty((batch, max_w), dtype=torch.int32, device=dev),
                positions=torch.empty((batch, max_w), dtype=torch.int64, device=dev),
                lengths=torch.empty((batch,), dtype=torch.int32, device=dev),
            )

        def _fake_pack_verify(
            tree,
            *,
            starts,
            state_rows,
            page_table,
            active,
            qsl,
            live_counts,
            sample_indices,
            requests=None,
        ):
            del starts, active
            total = batch * max_w
            req_t = (
                requests
                if requests is not None
                else torch.empty((total,), dtype=torch.int32, device=dev)
            )
            vmeta = Metadata(
                token_ids=tree.tokens.reshape(total),
                positions=tree.positions.reshape(total),
                requests=req_t,
                query_start_loc=qsl,
                starts=torch.empty((batch,), dtype=torch.int64, device=dev),
                lengths=tree.lengths,
                state_rows=state_rows,
                page_table=page_table,
                token_page_table=page_table.unsqueeze(1)
                .expand(batch, max_w, -1)
                .reshape(total, -1),
                live_counts=live_counts,
                sample_indices=sample_indices,
                max_query_tokens=max_w,
            )
            return vmeta, tree.parents.reshape(total)

        def _fake_verify(*_a, **_kw):
            return SimpleNamespace(
                path_nodes=torch.empty((batch, max_w), dtype=torch.int32, device=dev),
                path_len=torch.empty((batch,), dtype=torch.int32, device=dev),
                path_input_tokens=torch.empty(
                    (batch, max_w), dtype=torch.int64, device=dev
                ),
                acceptance=SimpleNamespace(
                    accepted_counts=torch.empty(
                        (batch,), dtype=torch.int32, device=dev
                    ),
                    bonus_tokens=torch.empty((batch,), dtype=torch.int64, device=dev),
                ),
                bonus_tokens=torch.empty((batch,), dtype=torch.int64, device=dev),
                carry_ids=None,
                carry_probs=None,
                path_sample_indices=None,
                path_raw_lse=None,
            )

        monkeypatch.setattr(
            solodspark_mod, "build_best_first_trees_batched", _fake_build_tree
        )
        monkeypatch.setattr(
            solodspark_mod, "pack_tree_verify_metadata", _fake_pack_verify
        )
        monkeypatch.setattr(
            solodspark_mod, "sample_and_match_tree_verify", _fake_verify
        )

        rnd = solodspark_mod.SoloDSparkTreeRound(
            decoder=_FakeDecoder(),
            draft=_FakeSplitDraft(),
            context=None,
            litetree=scorer,
            carry=None,
            carry_enabled=False,
            embed_weight=embed_w,
            batch=batch,
            max_tree_budget=max_w,
            min_tree_budget=max_w,
            hedge_weight=0.0,
            noise_token_id=vocab - 1,
            use_cost_optimal_sizing=False,
        )
        rnd.pipelined_scorer = _FakePipelined()
        rnd._has_aux_stream = True
        rnd._aux_stream_handle = 99
        rnd._draft_split_head = True
        rnd._verify_qsl = torch.empty((batch + 1,), dtype=torch.int32, device=dev)
        rnd._verify_live_counts = torch.empty((2,), dtype=torch.int32, device=dev)
        rnd._verify_sample_indices = torch.empty(
            (batch * max_w,), dtype=torch.int64, device=dev
        )
        rnd._verify_requests = torch.empty(
            (batch * max_w,), dtype=torch.int32, device=dev
        )

        slots = torch.empty((batch,), dtype=torch.int32, device=dev)
        gens = torch.empty((batch,), dtype=torch.int64, device=dev)
        pending_tok = torch.empty((batch,), dtype=torch.int64, device=dev)
        starts = torch.empty((batch,), dtype=torch.int64, device=dev)
        srows = torch.empty((batch,), dtype=torch.int64, device=dev)
        pt = torch.empty((batch, 4), dtype=torch.int32, device=dev)
        active = torch.empty((batch,), dtype=torch.bool, device=dev)
        seeds = torch.empty((batch,), dtype=torch.int64, device=dev)
        temps = torch.empty((batch,), dtype=torch.float32, device=dev)
        draft_tok = torch.empty((batch * block_size,), dtype=torch.int64, device=dev)
        draft_pos = torch.empty((batch * block_size,), dtype=torch.int64, device=dev)
        draft_req = torch.empty((batch * block_size,), dtype=torch.int32, device=dev)
        draft_qsl = torch.empty((batch + 1,), dtype=torch.int32, device=dev)
        draft_len = torch.empty((batch,), dtype=torch.int32, device=dev)
        draft_live = torch.empty((2,), dtype=torch.int32, device=dev)
        draft_samp = torch.empty((batch * block_size,), dtype=torch.int64, device=dev)

        def _trace_step(
            sl, gn, pt_tok, st, sr, page_t, act, sd, tp, dt, dp, dr, dq, dl, dlv, ds
        ):
            dmeta = Metadata(
                token_ids=dt,
                positions=dp,
                requests=dr,
                query_start_loc=dq,
                starts=st,
                lengths=dl,
                state_rows=sr,
                page_table=page_t,
                token_page_table=page_t.unsqueeze(1)
                .expand(batch, block_size, -1)
                .reshape(batch * block_size, -1),
                live_counts=dlv,
                sample_indices=ds,
                max_query_tokens=block_size,
            )
            tree, ver = rnd.run_step(
                slots=sl,
                generations=gn,
                pending_tokens=pt_tok,
                starts=st,
                state_rows=sr,
                page_table=page_t,
                active=act,
                seeds=sd,
                draft_metadata=dmeta,
                temperatures=tp,
                fixed_budget=max_w,
            )
            return tree.tokens, ver.path_len

        gm = make_fx(_trace_step)(
            slots,
            gens,
            pending_tok,
            starts,
            srows,
            pt,
            active,
            seeds,
            temps,
            draft_tok,
            draft_pos,
            draft_req,
            draft_qsl,
            draft_len,
            draft_live,
            draft_samp,
        )
        nodes = list(gm.graph.nodes)
        fork_root = [
            n
            for n in nodes
            if n.op == "call_function" and "litetree_fork_root" in str(n.target)
        ]
        fork_hid = [
            n
            for n in nodes
            if n.op == "call_function" and "litetree_fork_hidden" in str(n.target)
        ]
        joins = [
            n
            for n in nodes
            if n.op == "call_function" and "litetree_join_stream" in str(n.target)
        ]
        assert len(fork_root) == 1 and len(fork_hid) == 1 and len(joins) == 1
        roots64_node = fork_root[0].args[0]
        head_hidden_node = fork_hid[0].args[0]
        assert head_hidden_node.op != "placeholder"
        join_outputs = list(joins[0].args[0])
        join_deps = list(joins[0].args[1])
        assert head_hidden_node in join_deps
        assert roots64_node in join_deps
        assert head_hidden_node not in join_outputs
        assert roots64_node not in join_outputs
        # Confirm join occurs strictly after both forks and intervening draft.run_head (mm/linear).
        idx_fork_h = nodes.index(fork_hid[0])
        idx_join = nodes.index(joins[0])
        assert idx_fork_h < idx_join
        intervening_linear = [
            n
            for n in nodes[idx_fork_h + 1 : idx_join]
            if n.op == "call_function"
            and ("mm" in str(n.target) or "linear" in str(n.target))
        ]
        assert intervening_linear


def test_wrap_triton_optional_placeholders_disjoint_fake_cuda(monkeypatch):
    """wrap_triton launches in global_kv_tap, tree_kv_commit, and attention.commit_tree_path never alias mutated operands."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.multiprocessing.reductions import StorageWeakRef

    from hyperflare_recipes.components import global_kv_tap as gkv_tap_mod
    from hyperflare_recipes.components import tree_kv_commit as tkv_mod
    from hyperflare_recipes.recipes.deepseek41 import attention as attn_mod

    captured: list[tuple[object, tuple, dict]] = []
    orig_wrap = torch.library.wrap_triton

    def _recording_wrap(kernel):
        wrapped = orig_wrap(kernel)

        class _Proxy:
            def __getitem__(self, grid):
                inner = wrapped[grid]

                def _call(*args, **kwargs):
                    captured.append((kernel, args, kwargs))
                    return inner(*args, **kwargs)

                return _call

        return _Proxy()

    monkeypatch.setattr(torch.library, "wrap_triton", _recording_wrap)

    def _assert_mutated_disjoint(
        args: tuple, mutated_indices: tuple[int, ...], label: str
    ) -> None:
        mutated_storages: list[tuple[int, StorageWeakRef]] = []
        for i in mutated_indices:
            t = args[i]
            assert isinstance(t, torch.Tensor), (
                f"{label}: mutated arg {i} is not a Tensor"
            )
            s = StorageWeakRef(t.untyped_storage())
            for prev_i, prev_s in mutated_storages:
                assert s != prev_s, (
                    f"{label}: mutated args {prev_i} and {i} alias storage"
                )
            mutated_storages.append((i, s))
        mut_set = {s for _, s in mutated_storages}
        for idx, arg in enumerate(args):
            if idx in mutated_indices or not isinstance(arg, torch.Tensor):
                continue
            assert StorageWeakRef(arg.untyped_storage()) not in mut_set, (
                f"{label}: read-only arg {idx} aliases mutated output storage"
            )

    with FakeTensorMode():
        dev = torch.device("cuda:0")

        # 1. _draft_collapse_and_rmsnorm(positions=None).
        captured.clear()
        res4 = torch.empty((4, 4, 256), dtype=torch.bfloat16, device=dev)
        mix = torch.empty((4, 4), dtype=torch.float32, device=dev)
        norm_w = torch.empty((256,), dtype=torch.bfloat16, device=dev)
        make_fx(
            lambda r, m, w: gkv_tap_mod._draft_collapse_and_rmsnorm(
                r, m, w, 1e-6, positions=None
            )
        )(res4, mix, norm_w)
        collapse_calls = [
            c
            for c in captured
            if c[0] is gkv_tap_mod._draft_collapse_and_rmsnorm_kernel
        ]
        assert len(collapse_calls) == 1
        _assert_mutated_disjoint(
            collapse_calls[0][1], (4, 5), "_draft_collapse_and_rmsnorm(positions=None)"
        )

        # 2. PreparedGlobalKVTap._forward_b12x_mla_fused(emit_ss=False) for both 4-lane and plain (no residual) paths.
        dim, num_heads, head_dim, q_rank, o_rank = 256, 16, 512, 64, 64
        batch, m_len, k_sel = 2, 4, 64
        total_rows = batch * m_len
        tap = object.__new__(gkv_tap_mod.PreparedGlobalKVTap)
        tap.weights = SimpleNamespace(
            q_down=torch.empty((q_rank, dim), dtype=torch.bfloat16, device=dev),
            q_norm=torch.empty((q_rank,), dtype=torch.bfloat16, device=dev),
            q_up=torch.empty(
                (num_heads * head_dim, q_rank), dtype=torch.bfloat16, device=dev
            ),
            o_down=torch.empty(
                (o_rank, num_heads * head_dim), dtype=torch.bfloat16, device=dev
            ),
            o_up=torch.empty((dim, o_rank), dtype=torch.bfloat16, device=dev),
        )
        tap.latent_page = torch.empty((2, 64 * 288), dtype=torch.uint8, device=dev)
        tap.frequencies = torch.empty((32,), dtype=torch.float32, device=dev)
        tap.eps = 1e-6
        tap.page_size = 64
        tap.dim = dim
        tap.head_dim = head_dim
        tap.num_heads = num_heads
        tap.q_rank = q_rank
        tap.o_rank = o_rank
        tap._q_down_split_k = 1
        tap._has_aux_stream = False
        tap._aux_stream_handle = 0
        tap._use_fused_small_m = True
        tap._mla_rows = total_rows
        tap._mla_k_sel = k_sel
        tap._swa_lengths = torch.empty((total_rows,), dtype=torch.int32, device=dev)
        tap._mla = lambda q, *_a, **_kw: torch.empty_like(q)

        x_norm = torch.empty((total_rows, dim), dtype=torch.bfloat16, device=dev)
        res_4 = torch.empty((total_rows, 4, dim), dtype=torch.bfloat16, device=dev)
        positions = torch.empty((total_rows,), dtype=torch.int64, device=dev)
        starts = torch.empty((batch,), dtype=torch.int64, device=dev)
        page_table = torch.empty((batch, 2), dtype=torch.int32, device=dev)
        index_table = torch.empty((4, k_sel), dtype=torch.int32, device=dev)
        state_rows = torch.empty((batch,), dtype=torch.int64, device=dev)

        for label, use_4lane in (
            ("mla_fused_4lane_emit_ss_false", True),
            ("mla_fused_plain_no_res_emit_ss_false", False),
        ):
            captured.clear()
            make_fx(
                lambda xn, r4, pos, st, pt, idx, sr: tap._forward_b12x_mla_fused(
                    xn,
                    positions=pos,
                    starts=st,
                    page_table=pt,
                    index_src=idx,
                    state_rows=sr,
                    use_state_table=True,
                    batch=batch,
                    k_sel=k_sel,
                    residual_4lane=r4 if use_4lane else None,
                    residual_add=None,
                    draft_norm_weight=None,
                )
            )(x_norm, res_4, positions, starts, page_table, index_table, state_rows)
            ep_calls = [
                c
                for c in captured
                if c[0] is gkv_tap_mod._global_kv_tap_o_up_epilogue_kernel
            ]
            assert len(ep_calls) == 1
            _assert_mutated_disjoint(ep_calls[0][1], (3, 4), label)

        # 3. commit_tree_global_kv_layer(ratio=1, indexer_cache=None).
        captured.clear()
        lat_r1 = torch.empty((4, 128 * 288), dtype=torch.uint8, device=dev)
        slots_r1 = torch.empty((total_rows,), dtype=torch.int64, device=dev)
        counts_t = torch.empty((batch,), dtype=torch.int32, device=dev)
        path_t = torch.empty((batch, m_len), dtype=torch.int32, device=dev)
        qsl_t = torch.empty((batch + 1,), dtype=torch.int32, device=dev)
        meta_tkv = SimpleNamespace(
            query_start_loc=qsl_t,
            starts=starts,
            state_rows=state_rows,
            page_table=page_table,
        )
        make_fx(
            lambda lat, sl, cnt, pth: tkv_mod.commit_tree_global_kv_layer(
                lat, sl, cnt, meta_tkv, pth, ratio=1, indexer_cache=None
            )
        )(lat_r1, slots_r1, counts_t, path_t)
        layer_calls = [
            c for c in captured if c[0] is tkv_mod._commit_tree_global_kv_kernel
        ]
        assert len(layer_calls) == 1
        _assert_mutated_disjoint(
            layer_calls[0][1],
            (0, 1, 11, 12, 13),
            "commit_tree_global_kv_layer(ratio=1, indexer_cache=None)",
        )

        # 4. commit_tree_global_kv_batched6 with indexer=None on both r2 and r1 layers.
        captured.clear()
        r2_entries = []
        for _ in range(3):
            lat_r2 = torch.empty((4, 64 * 288), dtype=torch.uint8, device=dev)
            dpv = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
            dpg = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
            dpp = torch.empty((4,), dtype=torch.int64, device=dev)
            gkv_obj = SimpleNamespace(
                ratio=2,
                writer=SimpleNamespace(cache=lat_r2),
                compressor=SimpleNamespace(
                    _resolve_pending_views=lambda dv=dpv, dg=dpg, dp=dpp: (dv, dg, dp)
                ),
            )
            rec_obj = tkv_mod._TreeStageRecord(
                values=torch.empty((total_rows, 512), dtype=torch.bfloat16, device=dev),
                gates=torch.empty((total_rows, 512), dtype=torch.bfloat16, device=dev),
                stage_physical_slots=torch.empty(
                    (total_rows,), dtype=torch.int64, device=dev
                ),
            )
            r2_entries.append((gkv_obj, rec_obj, None))
        r1_entries = []
        for _ in range(3):
            lat_1 = torch.empty((4, 128 * 288), dtype=torch.uint8, device=dev)
            gkv_obj = SimpleNamespace(ratio=1, writer=SimpleNamespace(cache=lat_1))
            rec_obj = tkv_mod._TreeStageRecord(
                values=torch.empty((total_rows, 512), dtype=torch.bfloat16, device=dev),
                gates=None,
                stage_physical_slots=torch.empty(
                    (total_rows,), dtype=torch.int64, device=dev
                ),
            )
            r1_entries.append((gkv_obj, rec_obj, None))
        ok_b6 = [False]

        def _trace_b6(cnt, pth):
            ok_b6[0] = tkv_mod.commit_tree_global_kv_batched6(
                r2_entries, r1_entries, cnt, meta_tkv, pth
            )
            return cnt

        make_fx(_trace_b6)(counts_t, path_t)
        assert ok_b6[0] is True
        b6_calls = [
            c
            for c in captured
            if c[0] is tkv_mod._commit_tree_global_kv_batched6_kernel
        ]
        assert len(b6_calls) == 1
        # Mutated indices: per r2 layer (0,1,5,6,7), (8,9,13,14,15), (16,17,21,22,23); per r1 layer (24,25), (27,28), (30,31).
        b6_mut = (
            0,
            1,
            5,
            6,
            7,
            8,
            9,
            13,
            14,
            15,
            16,
            17,
            21,
            22,
            23,
            24,
            25,
            27,
            28,
            30,
            31,
        )
        _assert_mutated_disjoint(
            b6_calls[0][1], b6_mut, "commit_tree_global_kv_batched6(indexer=None)"
        )

        # 5. PreparedGlobalKV.commit_tree_path(ratio=1, indexer=None).
        captured.clear()
        gkv = object.__new__(attn_mod.PreparedGlobalKV)
        gkv.ratio = 1
        gkv.writer = SimpleNamespace(cache=lat_r1)
        gkv.compressor = SimpleNamespace()
        rec_r1 = attn_mod._TreeStageRecord(
            values=torch.empty((total_rows, 512), dtype=torch.bfloat16, device=dev),
            gates=None,
            stage_physical_slots=slots_r1,
        )
        make_fx(
            lambda cnt, pth: gkv.commit_tree_path(cnt, rec_r1, None, meta_tkv, pth)
        )(counts_t, path_t)
        attn_calls = [
            c for c in captured if c[0] is tkv_mod._commit_tree_global_kv_kernel
        ]
        assert len(attn_calls) == 1
        _assert_mutated_disjoint(
            attn_calls[0][1],
            (0, 1, 11, 12, 13),
            "PreparedGlobalKV.commit_tree_path(ratio=1, indexer=None)",
        )


def test_prepare_global_kv_index_broadcast_guard_and_sm121_multiquery_parity(
    monkeypatch,
):
    """_prepare_global_kv_index_broadcast fails closed for active tap and SM121 matches 8-row multiquery."""
    gk_state = SimpleNamespace(indices=torch.empty((8, 512), dtype=torch.int32))
    tap_w = SimpleNamespace(max_batch=15)
    draft_w_with_tap = SimpleNamespace(global_kv_tap=tap_w)
    draft_w_no_tap = SimpleNamespace(global_kv_tap=None)
    draft_op_active = SimpleNamespace(global_kv_tap=object())
    draft_op_inactive = SimpleNamespace(global_kv_tap=None)

    monkeypatch.setattr(
        solodspark_mod.PreparedGlobalKVIndexBroadcast,
        "fits",
        staticmethod(lambda *_a, **_kw: False),
    )

    # 1. Undersized result_runtime fails closed when batch <= max_batch or draft_op.global_kv_tap is active.
    with pytest.raises(ValueError, match="requires a result_runtime capable"):
        solodspark_mod._prepare_global_kv_index_broadcast(
            gk_state,
            batch=8,
            world_size=4,
            device=torch.device("cpu"),
            result_runtime=object(),
            session=object(),
            coordinator=object(),
            name="test.gkv_bcast",
            draft_op=draft_op_inactive,
            draft_weights=draft_w_with_tap,
        )
    with pytest.raises(ValueError, match="requires a result_runtime capable"):
        solodspark_mod._prepare_global_kv_index_broadcast(
            gk_state,
            batch=32,
            world_size=4,
            device=torch.device("cpu"),
            result_runtime=object(),
            session=object(),
            coordinator=object(),
            name="test.gkv_bcast",
            draft_op=draft_op_active,
            draft_weights=draft_w_with_tap,
        )

    # 2. When batch > max_batch and draft_op.global_kv_tap is inactive, skipping broadcast returns None.
    assert (
        solodspark_mod._prepare_global_kv_index_broadcast(
            gk_state,
            batch=32,
            world_size=4,
            device=torch.device("cpu"),
            result_runtime=object(),
            session=object(),
            coordinator=object(),
            name="test.gkv_bcast",
            draft_op=draft_op_inactive,
            draft_weights=draft_w_with_tap,
        )
        is None
    )
    assert (
        solodspark_mod._prepare_global_kv_index_broadcast(
            None,
            batch=8,
            world_size=4,
            device=torch.device("cpu"),
            result_runtime=object(),
            session=object(),
            coordinator=object(),
            name="test.gkv_bcast",
            draft_op=draft_op_active,
            draft_weights=draft_w_no_tap,
        )
        is None
    )
    assert (
        solodspark_mod._prepare_global_kv_index_broadcast(
            gk_state,
            batch=1,
            world_size=1,
            device=torch.device("cpu"),
            result_runtime=object(),
            session=object(),
            coordinator=object(),
            name="test.gkv_bcast",
            draft_op=draft_op_active,
            draft_weights=draft_w_with_tap,
        )
        is None
    )

    # 3. Verify b12x SM121 multiquery eligibility requires matching multi-row request_ids geometry.
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation as dsa_prep,
        _mxfp4_tuning as dsa_tuning,
    )

    def _make_query(max_q_rows: int, has_req_ids: bool, pt_width: int = 259):
        operands = {"page_table": {"shape": (1, pt_width), "strides": (pt_width, 1)}}
        if has_req_ids:
            operands["request_ids"] = {"shape": (max_q_rows,), "strides": (1,)}
        return SimpleNamespace(
            candidate_topk_blocks=2048,
            max_q_rows=max_q_rows,
            max_page_table_width=pt_width,
            page_size=128,
            operands=operands,
            has_request_ids=has_req_ids,
            has_query_start_loc=False,
        )

    q_multi = _make_query(8, True)
    q_single = _make_query(1, False)
    with monkeypatch.context() as mp:
        mp.setattr(dsa_tuning, "is_sm120_device", lambda _dev: True)
        assert dsa_prep._multiquery_hierarchical_eligible(q_multi, None) is True
        assert dsa_prep._multiquery_hierarchical_eligible(q_single, None) is True
    with monkeypatch.context() as mp:
        mp.setattr(dsa_tuning, "is_sm120_device", lambda _dev: False)
        assert dsa_prep._multiquery_hierarchical_eligible(q_multi, None) is True
        assert dsa_prep._multiquery_hierarchical_eligible(q_single, None) is False


def test_solodspark_rejects_litetree_less_checkpoint_while_dspark_accepts(tmp_path):
    """--speculative-method solodspark fails closed without litetree/, while dspark accepts chain-only checkpoints."""
    ck_no_lt = _write_solodspark_checkpoint(
        tmp_path / "stage1_only",
        carry_enabled=False,
        output_dtype="fp8",
        with_litetree=False,
    )
    nested_root = tmp_path / "nested_ck"
    _write_solodspark_checkpoint(
        nested_root / "stage1_v2_mtp_merged",
        carry_enabled=False,
        output_dtype="fp8",
        with_litetree=False,
    )
    ctx_tp4 = ParameterContext(world_size=4)
    spec_sd = SpeculationParameters(method="solodspark", draft_tokens=3)
    spec_ds = SpeculationParameters(method="dspark", draft_tokens=3)

    for bad_path in (ck_no_lt, nested_root):
        params_sd = replace(
            DeepSeek41Parameters(),
            speculation=spec_sd,
            solodspark_checkpoint=str(bad_path),
            vocabulary_parallel_sampling=True,
        )
        with pytest.raises(UsageError, match="litetree"):
            params_sd.validate(ctx_tp4)
        with pytest.raises(UsageError, match="litetree"):
            params_sd.manifest_parameters(ctx_tp4)

        params_ds = replace(
            DeepSeek41Parameters(),
            speculation=spec_ds,
            solodspark_checkpoint=str(bad_path),
            vocabulary_parallel_sampling=True,
        )
        params_ds.validate(ctx_tp4)
        manifest_entries = dict(
            (k, v) for k, _scope, v in params_ds.manifest_parameters(ctx_tp4)
        )
        assert len(str(manifest_entries["deepseek41.solodspark_checkpoint_sha256"])) == 64

    # Bootstrap defense-in-depth fails closed if a SoloDSpark config reaches round construction with litetree=None.
    cfg_sd = SimpleNamespace(
        policy=None,
        speculative_method="solodspark",
        is_solodspark=True,
        draft_tokens=3,
    )
    fake_spec = SimpleNamespace(
        weights=SimpleNamespace(solodspark=SimpleNamespace(litetree=None))
    )
    with pytest.raises(ValueError, match="litetree"):
        bootstrap_mod._prepare_speculation_catalog(
            cfg_sd,
            fake_spec,
            add=lambda *_a, **_kw: None,
            buffers={},
            forward_inputs=(),
            host_allocate=lambda *_a, **_kw: None,
            device=torch.device("cpu"),
        )


def test_solodspark_tree_round_preallocates_nonfused_confidence_scratch():
    """SoloDSparkTreeRound pre-allocates write-only confidence scratch on the non-fused publish path."""
    fake_decoder = SimpleNamespace(
        commit=lambda *_a, **_kw: None,
        table_requests=None,
    )
    fake_lt = SimpleNamespace(config=SimpleNamespace(top_k=4, depth=3))
    conf_buf = torch.zeros((2, 8, 3), dtype=torch.float32)
    conf_frame = torch.zeros((1,), dtype=torch.int32)
    embed = torch.zeros((16, 8), dtype=torch.bfloat16)

    round_nonfused = solodspark_mod.SoloDSparkTreeRound(
        decoder=fake_decoder,
        draft=object(),
        context=None,
        litetree=fake_lt,
        carry=None,
        embed_weight=embed,
        batch=2,
        max_tree_budget=4,
        carry_enabled=False,
        confidence_output=conf_buf,
        confidence_frame=conf_frame,
        tree_broadcast=None,
    )
    assert round_nonfused._conf_scratch_out is not None
    assert round_nonfused._conf_scratch_out.shape == (2, 3)
    assert round_nonfused._conf_scratch_out.dtype == torch.float32
    assert round_nonfused._conf_scratch_valid is not None
    assert round_nonfused._conf_scratch_valid.shape == (2,)
    assert round_nonfused._conf_scratch_valid.dtype == torch.bool

    fake_fused_bcast = SimpleNamespace(
        _noop=False,
        broadcast_and_prepare_verify=lambda *_a, **_kw: None,
    )
    round_fused = solodspark_mod.SoloDSparkTreeRound(
        decoder=fake_decoder,
        draft=object(),
        context=None,
        litetree=fake_lt,
        carry=None,
        embed_weight=embed,
        batch=2,
        max_tree_budget=4,
        carry_enabled=False,
        confidence_output=conf_buf,
        confidence_frame=conf_frame,
        tree_broadcast=fake_fused_bcast,
    )
    assert round_fused._conf_scratch_out is None
    assert round_fused._conf_scratch_valid is None
