# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 CUDA tests for the DeepSeek-V4.1 TP3/TP2/TP1-pool recipe VRAM diet.

Covers:
1. TP3 ``precompact_wob_mode`` default ``"off"`` (zero Rank-2 static buffer) and mode validation.
2. Thinned TP3, TrellisMX TP2, and TrellisMX TP1-pool prefill & skip-suffix catalogs.
3. TP3 ``engram_prefill_chunk_rows=6144`` and ``wob_double_buf=True`` preserved (verified via A/B export).
4. Proven host-staging policies on TrellisMX TP2 / TP1-pool / TP3 (including ``admission_histogram_host`` at TP=1).
5. TP=2 resident CuTe-megakernel ``wo_a`` ``tiled=False`` / optional ``include_tiled=False`` forwarding and fallback
   (with ``tiered_offload=True`` keeping ``tiled=True``).
6. SM120 CUDA execution tests (``FLARE_RUN_CUDA_TESTS=1``) for ``HostRowGather`` at TP=1/TP=2,
   ``stage_copies(..., kernel_copy=True)``, and untiled TP=2 ``wo_projection`` packing & GEMM parity.
"""

from __future__ import annotations

from dataclasses import replace
import inspect
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.block_fp8_weights import BlockFP8WeightLoader
from hyperflare_recipes.components.host_embedding import HostRowGather
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prefill_capacity import (
    aligned_prefill_capacities,
    row_shard_prefill_alignment,
)
from hyperflare_recipes.components.prompt_logprobs import terminal_prefill_capacities
from hyperflare_recipes.components.vision_staging import stage_copies
from hyperflare_recipes.components.weight_gather import _precompact_wob_config
from hyperflare_recipes.recipes.deepseek41 import bootstrap, weights as weights_mod
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import encoder_capacities
from hyperflare_recipes.recipes.deepseek41.engram import _select_engram_dual_proj_rows
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    EMBED_TOKENS_BYTES,
    MARKOV_EMBED_BYTES,
    VISION_ARENA_BYTES,
    VISION_TOWER_BYTES,
    DeepSeek41TP3Policy,
    PrefillSchedulePolicy,
    default_tp3_prefill_ladder,
    default_tp3_skip_suffix,
    default_trellismx_prefill_ladder,
    default_trellismx_skip_suffix,
)


_RUN_CUDA = bool(
    os.environ.get("FLARE_RUN_CUDA_TESTS", "") in ("1", "true", "TRUE")
    and torch.cuda.is_available()
)


# ---------------------------------------------------------------------------
# 1. TP3 precompact_wob_mode stays default "off" (zero Rank-2 static buffer)
# ---------------------------------------------------------------------------


def test_tp3_precompact_wob_mode_default_off_and_validation():
    pol_rsa = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    assert pol_rsa.prefill.precompact_wob_mode == "off"
    static_layers, hiprio_fallback = _precompact_wob_config(
        pol_rsa.prefill.precompact_wob_mode, 20
    )
    assert static_layers == frozenset()
    assert hiprio_fallback is False

    pol_no_rsa = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=False,
    )
    assert pol_no_rsa.prefill.precompact_wob_mode == "off"

    with pytest.raises(ValueError, match="precompact_wob_mode"):
        PrefillSchedulePolicy(precompact_wob_mode="invalid")


# ---------------------------------------------------------------------------
# 2. Fix #4: Thinned TP3, TrellisMX TP2, and TrellisMX TP1-pool prefill graphs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [7680, 9216, 12288, 15360, 18432])
def test_tp3_thinned_prefill_ladders_valid_and_drop_512_anomaly(chunk: int):
    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=chunk,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    ladder = default_tp3_prefill_ladder(chunk)
    assert ladder is not None
    assert pol.prefill.prefill_graphs == ladder
    # Every capacity >= 512 is strictly 768-aligned DMA (512 non-DMA anomaly eliminated).
    assert 512 not in ladder
    assert 2304 not in ladder
    assert 6144 not in ladder
    assert all(cap % 768 == 0 for cap in ladder if cap >= 512)
    assert ladder[-1] == chunk
    if chunk == 18432:
        assert ladder == (64, 128, 256, 768, 1536, 3072, 4608, 8448, 12288, 18432)
        assert 9216 not in ladder and 15360 not in ladder
        assert pol.prefill.prefill_skip_suffix == (18432,)

    params = replace(
        RECIPE.parameters,
        prefill_chunk=chunk,
        row_shard_prefill=True,
        row_shard_attention=True,
        row_shard_prefill_world_sizes=(2, 3, 4),
    )
    cfg = bootstrap.PreparationConfig(
        devices=(0, 1, 2),
        parameters=params,
        policy=pol,
    )
    caps = cfg.prefill_capacities
    assert caps == ladder
    skip = default_tp3_skip_suffix(chunk, ladder)
    assert pol.prefill.prefill_skip_suffix == skip
    enc = encoder_capacities(skip, caps, chunk=chunk)
    assert set(enc) == set(skip)


@pytest.mark.parametrize(
    ("world", "offload", "chunk", "expected_graphs", "expected_skip"),
    [
        (2, False, 8192, (256, 512, 1024, 2048, 4096, 8192), (4096, 8192)),
        (1, True, 8192, (256, 512, 1024, 2048, 4096, 8192), (4096, 8192)),
        (1, True, 4096, None, (3072, 4096)),
        (2, True, 4096, None, (3072, 4096)),
        (3, False, 12288, None, (12288,)),
        (3, False, 8192, None, (8192,)),
        (1, True, 2048, None, None),
    ],
)
def test_trellismx_thinned_prefill_and_skip_suffix_catalogs(
    world: int,
    offload: bool,
    chunk: int,
    expected_graphs: tuple[int, ...] | None,
    expected_skip: tuple[int, ...] | None,
):
    pol = DeepSeek41TP3Policy.resolve(
        world_size=world,
        prefill_chunk_size=chunk,
        row_shard_prefill=(not offload and world >= 2),
        row_shard_attention=(not offload and world >= 2),
        trellismx=True,
        tiered_offload=offload,
    )
    assert pol.prefill.prefill_graphs == expected_graphs
    assert pol.prefill.prefill_skip_suffix == expected_skip
    assert default_trellismx_prefill_ladder(chunk, world_size=world) == expected_graphs
    assert default_trellismx_skip_suffix(chunk, world_size=world) == expected_skip

    params = replace(
        RECIPE.parameters,
        prefill_chunk=chunk,
        row_shard_prefill=(not offload and world >= 2),
        row_shard_attention=(not offload and world >= 2),
        row_shard_prefill_world_sizes=(2, 3, 4),
        tiered_moe_offload=replace(
            RECIPE.parameters.tiered_moe_offload, enabled=offload
        ),
    )
    cfg = bootstrap.PreparationConfig(
        devices=tuple(range(world)),
        parameters=params,
        policy=pol,
        trellismx_sidecar_sha256=None if offload else "a" * 64,
    )
    caps = cfg.prefill_capacities
    if expected_graphs is not None:
        assert caps == expected_graphs
    if expected_skip is not None:
        enc = encoder_capacities(expected_skip, caps, chunk=chunk)
        assert set(enc) == set(expected_skip)
        if world in (1, 2) and chunk == 8192:
            # Verify exactly 5 graphs dropped vs default (6144 prefill + terminal 512/1024/2048/6144).
            aln = row_shard_prefill_alignment(
                row_shard_prefill=params.row_shard_prefill,
                world_size=world,
                stream_overlap=True,
                supported_world_sizes=(2, 3, 4),
            )
            default_caps = aligned_prefill_capacities(chunk, alignment=aln)
            default_terms = terminal_prefill_capacities(
                default_caps, has_terminal_op=True
            )
            assert (len(default_caps) + len(default_terms)) - (
                len(caps) + len(enc)
            ) == 5


# ---------------------------------------------------------------------------
# 3. TP3 engram_prefill_chunk_rows=6144 & wob_double_buf=True preserved
# ---------------------------------------------------------------------------


def test_tp3_engram_chunk_and_wob_double_buf_preserved():
    pol = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    assert pol.prefill.engram_prefill_chunk_rows == 6144
    assert (
        _select_engram_dual_proj_rows(3072, pol.prefill.engram_prefill_chunk_rows)
        == 6144
    )
    assert pol.prefill.wob_double_buf is True


# ---------------------------------------------------------------------------
# 4. Fix #6: Proven host-staging on TrellisMX TP2 / TP1-pool / TP3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("world", "offload", "vp", "rs"),
    [
        (2, False, True, True),  # gb202-tp2 resident 2.35 bpw
        (1, True, False, False),  # gb202-tp1-pool offload (no VP)
        (1, True, True, False),  # gb202-tp1-pool offload (with VP)
        (2, True, True, False),  # TP2 offload
        (3, False, True, True),  # TP3 resident 3.00 bpw
        (1, False, True, False),  # TP1 unified resident entry
    ],
)
def test_trellismx_host_staging_policies_and_tp1_admission_histogram(
    world: int,
    offload: bool,
    vp: bool,
    rs: bool,
):
    pol = DeepSeek41TP3Policy.resolve(
        world_size=world,
        prefill_chunk_size=8192 if world <= 2 else 12288,
        row_shard_prefill=rs,
        row_shard_attention=rs,
        vocabulary_parallel_sampling=vp,
        trellismx=True,
        tiered_offload=offload,
    )
    m = pol.memory
    assert m.embed_host is True
    assert m.embed_rows is True
    assert m.host_embed_max_ctas == 128
    assert m.shard_host_embed is (not offload and world > 1 and rs)
    assert m.vision_host is True
    assert m.vision_stage is True
    assert m.vision_stage_copy == "kernel"
    assert m.vision_arena_host is True
    assert m.shared_vision_slab is True
    assert m.markov_embed_host is True
    assert m.markov_stage_rows is vp
    assert m.engram_staging_host is True
    assert m.admission_histogram_host is True
    assert m.host_offload_bytes == (
        EMBED_TOKENS_BYTES
        + MARKOV_EMBED_BYTES
        + VISION_TOWER_BYTES
        + VISION_ARENA_BYTES
    )
    # Resident overlaps host embed on side stream; offload keeps main-stream order for prepare_step_context.
    assert pol.decode.overlap_host_embed is (not offload)
    assert pol.tiered_offload is offload


def test_bootstrap_admission_host_allocator_applies_at_world_size_1():
    sentinel_alloc = object()
    pol_tp1_host = DeepSeek41TP3Policy.resolve(
        world_size=1,
        prefill_chunk_size=8192,
        trellismx=True,
        tiered_offload=True,
    )
    assert pol_tp1_host.world_size == 1
    assert pol_tp1_host.memory.admission_histogram_host is True
    assert (
        bootstrap._admission_host_allocator(pol_tp1_host, sentinel_alloc)
        is sentinel_alloc
    )

    pol_tp1_device = replace(
        pol_tp1_host,
        memory=replace(pol_tp1_host.memory, admission_histogram_host=False),
    )
    assert bootstrap._admission_host_allocator(pol_tp1_device, sentinel_alloc) is None
    assert bootstrap._admission_host_allocator(None, sentinel_alloc) is None


def test_sm103_and_roce_trellismx_remain_isolated_from_host_staging():
    for kw in (
        {"is_sm103": True, "trellismx": True},
        {"is_roce": True, "trellismx": True},
    ):
        pol = DeepSeek41TP3Policy.resolve(world_size=2, prefill_chunk_size=8192, **kw)
        assert pol.memory.embed_host is False
        assert pol.memory.vision_host is False
        assert pol.memory.admission_histogram_host is False


# ---------------------------------------------------------------------------
# 5. Fix #7: TP=2 CuTe-megakernel untiled wo_a & optional include_tiled=False
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "world",
        "use_mega",
        "mega_draft",
        "tiered_offload",
        "has_packer",
        "draft",
        "expected_tiled",
    ),
    [
        (2, True, True, False, False, False, False),
        (2, True, True, False, False, True, False),
        (2, True, False, False, False, False, False),
        (2, True, False, False, False, True, None),
        (2, True, True, True, False, False, None),
        (2, True, True, True, False, True, None),
        (2, True, True, False, True, False, None),
        (2, False, False, False, False, False, None),
        (3, True, True, False, False, False, None),
        (1, True, True, False, False, False, None),
    ],
)
def test_deepseek_weight_loader_passes_tiled_false_only_on_tp2_cute_megakernel(
    world: int,
    use_mega: bool,
    mega_draft: bool,
    tiered_offload: bool,
    has_packer: bool,
    draft: bool,
    expected_tiled: bool | None,
):
    recorded_wo_kw: list[dict] = []

    class _StubLoader(weights_mod.DeepSeekWeightLoader):
        def load_attention_output(self, prefix, groups, **kwargs):
            recorded_wo_kw.append(dict(kwargs))
            raise RuntimeError("_stop_after_wo")

    loader = object.__new__(_StubLoader)
    loader.config = SimpleNamespace(
        text={
            "n_routed_experts": 4,
            "moe_intermediate_size": 256,
            "hidden_size": 5120,
            "o_groups": 8,
            "engram_layer_ids": (),
            "kv_source_layer_ids": (),
            "index_source_layer_ids": (),
        },
        draft=None,
        vision=None,
    )
    loader.shard = TensorParallelShard(0, world)
    loader.device = torch.device("cpu")
    loader.tiered_packer = object() if has_packer else None
    loader.policy = SimpleNamespace(
        tiered_offload=tiered_offload,
        decode=SimpleNamespace(
            use_cute_megakernel=use_mega,
            cute_megakernel_draft=mega_draft,
        ),
    )
    loader.load_linear_group = lambda *a, **kw: SimpleNamespace()
    loader.load_padded_tensor = lambda *a, **kw: torch.zeros((4,))
    loader.load_tensor = lambda *a, **kw: torch.zeros((4,))

    with pytest.raises(RuntimeError, match="_stop_after_wo"):
        loader.load_layer(0, draft=draft)

    assert len(recorded_wo_kw) == 1
    assert recorded_wo_kw[0].get("tiled") is expected_tiled


def test_deepseek_weight_loader_resolved_tp2_offload_keeps_tiled_true():
    recorded_wo_kw: list[dict] = []

    class _StubLoader(weights_mod.DeepSeekWeightLoader):
        def load_attention_output(self, prefix, groups, **kwargs):
            recorded_wo_kw.append(dict(kwargs))
            raise RuntimeError("_stop_after_wo")

    for offload, expected_tiled in ((True, None), (False, False)):
        recorded_wo_kw.clear()
        loader = object.__new__(_StubLoader)
        loader.config = SimpleNamespace(
            text={
                "n_routed_experts": 4,
                "moe_intermediate_size": 256,
                "hidden_size": 5120,
                "o_groups": 8,
                "engram_layer_ids": (),
                "kv_source_layer_ids": (),
                "index_source_layer_ids": (),
            },
            draft=None,
            vision=None,
        )
        loader.shard = TensorParallelShard(0, 2)
        loader.device = torch.device("cpu")
        loader.tiered_packer = None
        loader.policy = DeepSeek41TP3Policy.resolve(
            world_size=2,
            prefill_chunk_size=8192,
            trellismx=True,
            tiered_offload=offload,
        )
        loader.load_linear_group = lambda *a, **kw: SimpleNamespace()
        loader.load_padded_tensor = lambda *a, **kw: torch.zeros((4,))
        loader.load_tensor = lambda *a, **kw: torch.zeros((4,))

        with pytest.raises(RuntimeError, match="_stop_after_wo"):
            loader.load_layer(0, draft=False)

        assert len(recorded_wo_kw) == 1
        assert recorded_wo_kw[0].get("tiled") is expected_tiled


@pytest.mark.parametrize("supports_include_tiled", [True, False])
def test_block_fp8_load_attention_output_include_tiled_forwarding_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    supports_include_tiled: bool,
):
    from b12x.gemm import wo_projection

    captured_kwargs: dict[str, object] = {}

    def _pack_with_include_tiled(
        a,
        sa,
        b,
        sb,
        *,
        groups,
        group_width,
        rank,
        hidden,
        block_size,
        allocate=None,
        include_tiled=True,
    ):
        captured_kwargs["include_tiled"] = include_tiled
        captured_kwargs["allocate"] = allocate
        vt = (
            torch.empty((groups, 1, 1, 1, 1), dtype=torch.float8_e4m3fn)
            if include_tiled
            else None
        )
        wo_a = SimpleNamespace(values=a, scale_rows=sa, scale_mma=sa, values_tiled=vt)
        wo_b = SimpleNamespace(values=b, scale_rows=sb, scale_mma=sb, values_tiled=vt)
        return SimpleNamespace(wo_a=wo_a, wo_b=wo_b)

    def _pack_without_include_tiled(
        a, sa, b, sb, *, groups, group_width, rank, hidden, block_size, allocate=None
    ):
        captured_kwargs["allocate"] = allocate
        vt = torch.empty((groups, 1, 1, 1, 1), dtype=torch.float8_e4m3fn)
        wo_a = SimpleNamespace(values=a, scale_rows=sa, scale_mma=sa, values_tiled=vt)
        wo_b = SimpleNamespace(values=b, scale_rows=sb, scale_mma=sb, values_tiled=vt)
        return SimpleNamespace(wo_a=wo_a, wo_b=wo_b)

    from dataclasses import dataclass

    @dataclass
    class _FakeRows:
        values: torch.Tensor
        scale_rows: torch.Tensor | None
        scale_mma: torch.Tensor
        values_tiled: torch.Tensor | None

    @dataclass
    class _FakePacked:
        wo_a: _FakeRows
        wo_b: _FakeRows

    def _wrap(fn):
        def _inner(*args, **kwargs):
            res = fn(*args, **kwargs)
            return _FakePacked(
                wo_a=_FakeRows(
                    res.wo_a.values,
                    res.wo_a.scale_rows,
                    res.wo_a.scale_mma,
                    res.wo_a.values_tiled,
                ),
                wo_b=_FakeRows(
                    res.wo_b.values,
                    res.wo_b.scale_rows,
                    res.wo_b.scale_mma,
                    res.wo_b.values_tiled,
                ),
            )

        _inner.__signature__ = inspect.signature(fn)
        return _inner

    monkeypatch.setattr(
        wo_projection,
        "pack_weights",
        _wrap(
            _pack_with_include_tiled
            if supports_include_tiled
            else _pack_without_include_tiled
        ),
    )

    class _DummyBlockLoader(BlockFP8WeightLoader):
        def _dense_blocks(
            self, prefix, *, rows=None, columns=None, pad=False, temporary=False
        ):
            return (
                torch.zeros((4, 4), dtype=torch.float8_e4m3fn),
                torch.zeros((4, 4), dtype=torch.uint8),
                1,
                32,
            )

    loader = object.__new__(_DummyBlockLoader)
    loader.config = SimpleNamespace(
        text={
            "o_lora_rank": 1024,
            "num_attention_heads": 64,
            "head_dim": 512,
            "o_groups": 8,
            "hidden_size": 5120,
        }
    )
    loader._session = SimpleNamespace(flush=lambda: None)

    packed = loader.load_attention_output(
        "layers.0.attn", (0, 4096), pad=True, tiled=False, retain_scale_rows=False
    )
    assert packed.wo_a.values_tiled is None
    assert packed.wo_b.values_tiled is None
    assert packed.wo_a.scale_rows is None
    assert packed.wo_b.scale_rows is None
    if supports_include_tiled:
        assert captured_kwargs["include_tiled"] is False
    else:
        assert "include_tiled" not in captured_kwargs


# ---------------------------------------------------------------------------
# 6. Layer 2 SM120 CUDA verification (FLARE_RUN_CUDA_TESTS=1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _RUN_CUDA, reason="requires CUDA + FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize("world_size", [1, 2])
def test_sm120_host_row_gather_and_vision_staging_tp1_tp2(world_size: int):
    """Verify HostRowGather and kernel-copy VisionStaging execute bit-exact at TP=1 and TP=2 on SM120."""
    device = torch.device("cuda")
    torch.manual_seed(2026 + world_size)

    # HostRowGather at hidden=5120 (DS41 geometry) for both single-rank TP=1 and TP=2.
    vocab, hidden = 128, 5120
    table = torch.randn((vocab, hidden), dtype=torch.bfloat16, device=device)
    noise_token = 5
    rows = 32
    gather = HostRowGather(table, rows=rows, noise_token=noise_token, max_ctas=128)
    ids = torch.randint(0, vocab, (rows,), dtype=torch.int64, device=device)
    ids[0] = noise_token
    live = torch.tensor([19], dtype=torch.int32, device=device)

    out_call = gather(ids, live)
    out_into = torch.full((rows, hidden), -3.0, dtype=torch.bfloat16, device=device)
    gather.run_into(ids, live, out_into)
    expected = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
    expected[:19] = table[ids[:19]]
    assert torch.equal(out_call, expected)
    assert torch.equal(out_into, expected)

    # Sharded gather works cleanly at both world_size=1 and world_size=2.
    half = rows // 2
    shard_tokens = half // world_size
    off_a = torch.tensor([0], dtype=torch.int32, device=device)
    off_b = torch.tensor([half], dtype=torch.int32, device=device)
    res_a, res_b = gather.gather_sharded(
        ids, live, off_a, off_b, shard_tokens, streams=4
    )
    assert res_a.shape == (shard_tokens, 4, hidden)
    assert res_b.shape == (shard_tokens, 4, hidden)
    for r in range(shard_tokens):
        exp_a = (
            table[ids[r]]
            if r < 19
            else torch.zeros((hidden,), dtype=torch.bfloat16, device=device)
        )
        exp_b = (
            table[ids[half + r]]
            if (half + r) < 19
            else torch.zeros((hidden,), dtype=torch.bfloat16, device=device)
        )
        assert torch.equal(res_a[r, 0], exp_a)
        assert torch.equal(res_a[r, 3], exp_a)
        assert torch.equal(res_b[r, 0], exp_b)

    # Kernel-copy VisionStaging roundtrip (matching vision_stage_copy="kernel").
    token = torch.zeros((1,), dtype=torch.bfloat16, device=device)
    src_weights = {
        "qkv.weight": torch.randn((256, 256), dtype=torch.bfloat16, device=device),
        "norm.weight": torch.randn((256,), dtype=torch.float32, device=device),
    }
    staged = stage_copies(token, src_weights, kernel_copy=True)
    for key, src in src_weights.items():
        assert staged[key].data_ptr() != src.data_ptr()
        assert torch.equal(staged[key], src)


@pytest.mark.skipif(not _RUN_CUDA, reason="requires CUDA + FLARE_RUN_CUDA_TESTS=1")
def test_sm120_tp2_wo_projection_untiled_saves_16mib_per_layer_and_matches_tiled():
    """Real TP=2 DS41 WO geometry (groups=4, group_width=4096, rank=1024, hidden=5120) on SM120."""
    from b12x.gemm import wo_projection

    device = torch.device("cuda")
    torch.manual_seed(1214)

    groups, group_width, rank, hidden = 4, 4096, 1024, 5120
    wo_a_fp8 = torch.randn(
        (groups * rank, group_width), device=device, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    wo_a_sc = torch.full(
        (groups * rank, group_width // 32), 127, dtype=torch.uint8, device=device
    )
    wo_b_fp8 = torch.randn(
        (hidden, groups * rank), device=device, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    wo_b_sc = torch.full(
        (hidden, (groups * rank) // 32), 127, dtype=torch.uint8, device=device
    )

    class _RealShapeLoader(BlockFP8WeightLoader):
        def _dense_blocks(
            self, prefix, *, rows=None, columns=None, pad=False, temporary=False
        ):
            if prefix.endswith(".wo_a"):
                return wo_a_fp8, wo_a_sc, 1, 32
            return wo_b_fp8, wo_b_sc, 1, 32

    loader = object.__new__(_RealShapeLoader)
    loader.config = SimpleNamespace(
        text={
            "o_lora_rank": rank,
            "num_attention_heads": 64,
            "head_dim": 512,
            "o_groups": 8,
            "hidden_size": hidden,
        }
    )
    loader._session = SimpleNamespace(flush=lambda: None)

    packed_tiled = loader.load_attention_output(
        "layers.0.attn", (0, groups * rank), pad=True, tiled=True
    )
    packed_untiled = loader.load_attention_output(
        "layers.0.attn", (0, groups * rank), pad=True, tiled=False
    )

    assert packed_tiled.wo_a.values_tiled is not None
    assert (
        packed_tiled.wo_a.values_tiled.numel()
        * packed_tiled.wo_a.values_tiled.element_size()
        == (16 << 20)
    )
    assert packed_untiled.wo_a.values_tiled is None
    assert packed_untiled.wo_b.values_tiled is None
    assert torch.equal(packed_tiled.wo_a.values, packed_untiled.wo_a.values)
    assert torch.equal(packed_tiled.wo_b.values, packed_untiled.wo_b.values)

    # Execute real b12x wo_projection plan + run_out with untiled weights and verify exact parity with tiled.
    tokens = 16
    x = (
        torch.randn((tokens, groups, group_width), dtype=torch.bfloat16, device=device)
        * 0.05
    )
    plan = wo_projection.plan(
        wo_projection.Caps(
            device=device,
            max_tokens=tokens,
            groups=groups,
            group_width=group_width,
            rank=rank,
            hidden=hidden,
        ),
        invocation={},
    )
    specs = tuple(plan.scratch_specs())
    scratch_bufs = [
        torch.empty(tuple(spec.shape), dtype=spec.dtype, device=device)
        for spec in specs
    ]
    scratch = scratch_bufs[0] if len(scratch_bufs) == 1 else scratch_bufs
    out_tiled = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    out_untiled = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    wo_projection.run_out(x, packed_tiled, out=out_tiled, scratch=scratch, plan=plan)
    wo_projection.run_out(
        x, packed_untiled, out=out_untiled, scratch=scratch, plan=plan
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_tiled, out_untiled)
