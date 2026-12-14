# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed multi-request prefill parameter, catalog, sizing, and decoder boundary contracts."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.dspark import PreparedFeedbackCapture
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.window_indices import PreparedWindowIndices
from hyperflare_recipes.recipes.deepseek41 import bootstrap
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, _prefill_dma_tokens
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.sm103 import ExpertPlacement, SM103Config


def test_deepseek41_packed_prefill_parameter_and_catalog_filtering():
    default_cfg = PreparationConfig()
    assert default_cfg.packed_prefill is False
    assert default_cfg.packed_prefill_shapes == ()
    assert default_cfg.packed_prefill_max_tokens == 0
    assert default_cfg.packed_prefill_max_batch == 1

    # Verify CLI parameter defaults and status labels reflect opt-in behavior.
    spec = DeepSeek41Parameters.__dataclass_fields__["packed_prefill"].metadata["ignition_param_spec"]
    assert spec.default_label == "off"
    assert spec.status_label(False) is None
    assert spec.status_label(True) == "packed prefill"

    with pytest.raises(TypeError):
        DeepSeek41Parameters(packed_prefill=1)

    c16 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=16, prefill_chunk=4096, packed_prefill=True)
    )
    assert c16.packed_prefill_shapes == (
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
    )
    assert all(width <= 128 for _, width, _ in c16.packed_prefill_shapes)
    assert c16.packed_prefill_max_tokens == 2048
    assert c16.packed_prefill_max_batch == 16

    c8_1024 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=8, prefill_chunk=1024, packed_prefill=True)
    )
    assert c8_1024.packed_prefill_shapes == (
        (4, 128, 512),
        (8, 128, 1024),
    )

    c2 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=2, prefill_chunk=512, packed_prefill=True)
    )
    assert c2.packed_prefill_shapes == ((2, 128, 256),)

    c1 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=1, prefill_chunk=512, packed_prefill=True)
    )
    assert c1.packed_prefill_shapes == ()

    # Opt-in --wide-packed-prefill adds w > 128 shapes while capping packed capacity at <= 2048.
    with pytest.raises(ValueError, match="--wide-packed-prefill requires --packed-prefill"):
        DeepSeek41Parameters(wide_packed_prefill=True)
    with pytest.raises(TypeError, match="wide_packed_prefill must be a boolean"):
        DeepSeek41Parameters(packed_prefill=True, wide_packed_prefill=1)

    c16_wide = PreparationConfig(
        parameters=replace(
            default_cfg.parameters,
            max_concurrency=16,
            prefill_chunk=4096,
            packed_prefill=True,
            wide_packed_prefill=True,
        )
    )
    assert c16_wide.packed_prefill_shapes == (
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
        (2, 1024, 2048),
        (4, 512, 2048),
        (8, 256, 2048),
    )
    assert all(packed <= 2048 for _, _, packed in c16_wide.packed_prefill_shapes)
    assert c16_wide.packed_prefill_max_tokens == 2048
    assert c16_wide.packed_prefill_max_batch == 16

    c4_wide_2048 = PreparationConfig(
        parameters=replace(
            default_cfg.parameters,
            max_concurrency=4,
            prefill_chunk=2048,
            packed_prefill=True,
            wide_packed_prefill=True,
        )
    )
    assert c4_wide_2048.packed_prefill_shapes == (
        (4, 128, 512),
        (2, 1024, 2048),
        (4, 512, 2048),
    )

    c2_wide_2048 = PreparationConfig(
        parameters=replace(
            default_cfg.parameters,
            max_concurrency=2,
            prefill_chunk=2048,
            packed_prefill=True,
            wide_packed_prefill=True,
        )
    )
    assert c2_wide_2048.packed_prefill_shapes == (
        (2, 128, 256),
        (2, 1024, 2048),
    )


def test_deepseek41_packed_prefill_sizing_disabled_and_enabled(monkeypatch):
    def fake_create_all_gather(group, device, *, max_rows, columns, ipc=None):
        return SimpleNamespace(kind="pcie_gather", max_rows=max_rows, columns=columns, ipc=ipc)

    monkeypatch.setattr(bootstrap, "create_all_gather_runtime", fake_create_all_gather)
    storage = SimpleNamespace(peer_storage="ipc_handle")
    local_coord = SimpleNamespace(spans_hosts=False)
    base_params = bootstrap._default_parameters()

    # Disabled (default): TP4 context gather uses decode bound (128) and row-sharded 4K DMA uses 2048.
    cfg_off = PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=replace(base_params, max_concurrency=32, prefill_chunk=4096, row_shard_prefill=True),
    )
    assert cfg_off.packed_prefill is False
    ctx_off = bootstrap._context_gather_runtime(
        cfg_off, None, "cpu", coordinator=local_coord, core_storage=storage, collective="shared"
    )
    assert ctx_off.max_rows == max(128, cfg_off.decode_tokens)
    assert _prefill_dma_tokens(cfg_off) == 2048

    # Enabled: TP4 context gather covers packed_prefill_max_tokens (2048) and DMA covers 1.2x (2496).
    cfg_on = PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=replace(
            base_params, max_concurrency=32, prefill_chunk=4096, row_shard_prefill=True, packed_prefill=True
        ),
    )
    ctx_on = bootstrap._context_gather_runtime(
        cfg_on, None, "cpu", coordinator=local_coord, core_storage=storage, collective="shared"
    )
    assert ctx_on.max_rows == 2048
    assert _prefill_dma_tokens(cfg_on) == 2496


def test_deepseek41_packed_prefill_rejects_sm103_and_absent_terminal_op(monkeypatch, tmp_path):
    from ignition.preparation import runtime_core_pb2 as _pb2

    base = bootstrap._default_parameters()
    sm103_cfg = SM103Config(placements=(("layer0", ExpertPlacement(experts=1, host=(), hbm=(0,))),))

    # SM103 reference preparation accepts default packed_prefill=False and rejects explicit packed_prefill=True.
    ref_off = PreparationConfig(
        devices=(0,),
        kernel_cache=str(tmp_path),
        parameters=replace(base, packed_prefill=False),
        sm103=sm103_cfg,
    )
    assert ref_off.packed_prefill_shapes == ()

    with pytest.raises(ValueError, match="reference SM103.*--packed-prefill"):
        PreparationConfig(
            devices=(0,),
            kernel_cache=str(tmp_path),
            parameters=replace(base, packed_prefill=True),
            sm103=sm103_cfg,
        )

    # Absent TERMINAL_PREFILL protobuf operation rejects explicit packed_prefill=True early.
    monkeypatch.delattr(_pb2, "TERMINAL_PREFILL", raising=False)
    off_without_op = PreparationConfig(parameters=replace(base, packed_prefill=False))
    assert off_without_op.packed_prefill_shapes == ()

    with pytest.raises(ValueError, match="TERMINAL_PREFILL"):
        PreparationConfig(parameters=replace(base, packed_prefill=True))


@pytest.mark.parametrize("batch,width,packed,expected_suffix", [(2, 129, 512, 256), (4, 512, 2048, 512), (8, 256, 2048, 1024)])
def test_deepseek41_packed_prefill_decoder_builds_per_request_suffix_for_lanes_above_128(
    monkeypatch, batch, width, packed, expected_suffix
):
    from hyperflare_recipes.recipes.deepseek41 import decoder

    allocated_scratch = []

    class _StopAfterPacking(Exception):
        pass

    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        decoder.Scratch,
        "allocate",
        staticmethod(lambda tokens, *args, **kwargs: allocated_scratch.append(tokens) or SimpleNamespace(attention=SimpleNamespace(output=torch.zeros((tokens, 1))))),
    )
    monkeypatch.setattr(
        decoder,
        "PreparedEmbedding",
        lambda *args, **kwargs: (_ for _ in ()).throw(_StopAfterPacking()),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20,
            sources=(SimpleNamespace(layer=2), SimpleNamespace(layer=20)),
            draft=None,
        ),
        draft=None,
        layers=tuple(SimpleNamespace(engram=None) for _ in range(40)),
        shard=SimpleNamespace(world_size=4),
        embedding=None,
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros(1),
        hidden=torch.zeros((batch, 5120)),
        local_logits=torch.zeros((batch, 1)),
        logits=torch.zeros((batch, 1)),
    )
    meta = Metadata.allocate(packed, batch, 2, "cpu", max_query_tokens=width)
    with pytest.raises(_StopAfterPacking):
        decoder.PreparedDecoder(
            weights, None, scratch, meta, None,
            mode="prefill", runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="packed-wide", workspace=None,
        )
    assert allocated_scratch == [expected_suffix]


def test_packed_prefill_swa_window_matches_solo_at_128_and_diverges_above_128():
    """At length <= 128, packed SWA window indices match solo suffix replay; > 128 resets replay_start."""
    device = torch.device("cpu")
    # Packed (B=2, W=128, P=256) with cold start=0 (length 128) and warm start=17 (length 128).
    packed_meta = Metadata.allocate(256, 2, 4, device, max_query_tokens=128)
    packed_meta.starts.copy_(torch.tensor([0, 17], dtype=torch.int64))
    packed_meta.lengths.copy_(torch.tensor([128, 128], dtype=torch.int32))
    packed_meta.query_start_loc.copy_(torch.tensor([0, 128, 256], dtype=torch.int32))
    packed_meta.state_rows.copy_(torch.tensor([1, 2], dtype=torch.int64))
    packed_meta.live_counts.copy_(torch.tensor([256, 2], dtype=torch.int32))
    packed_meta.requests[:128] = 0
    packed_meta.requests[128:] = 1
    packed_meta.positions[:128] = torch.arange(0, 128, dtype=torch.int64)
    packed_meta.positions[128:] = torch.arange(17, 145, dtype=torch.int64)

    packed_win_op = PreparedWindowIndices(packed_meta, mode="prefill", tokens=256, page_size=256, width=128).functional()
    packed_win = packed_win_op(packed_meta)

    solo_meta = Metadata.allocate(256, 1, 4, device, max_query_tokens=256)
    suffix_op = PreparedDecoderSuffix(solo_meta, window=128).functional()
    solo_win_op = PreparedWindowIndices(
        Metadata.allocate(128, 1, 4, device, max_query_tokens=128),
        mode="prefill", tokens=128, page_size=256, width=128,
    ).functional()

    for lane, start in enumerate((0, 17)):
        solo_meta.starts.fill_(start)
        solo_meta.lengths.fill_(128)
        solo_meta.query_start_loc.copy_(torch.tensor([0, 128], dtype=torch.int32))
        solo_meta.state_rows.fill_(lane + 1)
        solo_meta.live_counts.copy_(torch.tensor([128, 1], dtype=torch.int32))
        solo_meta.positions.fill_(-1)
        solo_meta.positions[:128] = torch.arange(start, start + 128, dtype=torch.int64)
        suffix = suffix_op.begin(solo_meta)
        assert suffix.replay_start.item() == 0
        solo_win = solo_win_op(suffix.metadata, replay_start=suffix.replay_start)
        sl = slice(lane * 128, (lane + 1) * 128)
        assert torch.equal(packed_win.window_lengths[sl], solo_win.window_lengths)
        # Packed lane `lane` uses page base `lane * 256`; relative cache slots and indices match exactly.
        expected_slots = solo_win.window_slots + lane * 256
        expected_indices = torch.where(solo_win.window_indices >= 0, solo_win.window_indices + lane * 256, -1)
        assert torch.equal(packed_win.window_slots[sl], expected_slots)
        assert torch.equal(packed_win.window_indices[sl], expected_indices)

    # For lengths 129 and 256, solo suffix replay sets replay_start > 0 (clamping window visibility).
    for length in (129, 256):
        solo_meta.starts.fill_(0)
        solo_meta.lengths.fill_(length)
        solo_meta.query_start_loc.copy_(torch.tensor([0, length], dtype=torch.int32))
        solo_meta.live_counts.copy_(torch.tensor([length, 1], dtype=torch.int32))
        solo_meta.positions.fill_(-1)
        solo_meta.positions[:length] = torch.arange(0, length, dtype=torch.int64)
        suffix = suffix_op.begin(solo_meta)
        assert suffix.replay_start.item() == length - 128
        solo_win = solo_win_op(suffix.metadata, replay_start=suffix.replay_start)
        # First retained suffix position attends only to itself (length 1), not to earlier prompt positions.
        assert solo_win.window_lengths[0].item() == 1


def test_feedback_capture_retains_all_rows_for_packed_prefill():
    device = torch.device("cpu")
    single = PreparedFeedbackCapture(Metadata.allocate(512, 1, 2, device), 5120, compact_prefill=True)
    assert single.compact is True
    assert single.shape == (128, 5120)

    packed = PreparedFeedbackCapture(
        Metadata.allocate(512, 4, 2, device, max_query_tokens=128), 5120, compact_prefill=True
    )
    assert packed.compact is False
    assert packed.shape == (512, 5120)


def test_wide_packed_prefill_included_in_to_dict():
    default_params = DeepSeek41Parameters()
    assert default_params.to_dict()["wide_packed_prefill"] is False
    enabled_params = replace(default_params, packed_prefill=True, wide_packed_prefill=True)
    assert enabled_params.to_dict()["wide_packed_prefill"] is True


def test_wide_packed_prefill_offload_rejection_and_unified_export_stripping(tmp_path):
    from hyperflare_recipes.parameters import TieredMoeOffloadParameters
    from hyperflare_recipes.recipes.deepseek41 import recipe as ds_recipe
    from ignition.parameters import ParameterContext
    from ignition.planning import Gpu, UsageError

    gpus = tuple(
        Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 90 << 30, (12, 0))
        for i in range(4)
    )
    base = ds_recipe.RECIPE.parameters
    standalone_offload = replace(
        base,
        packed_prefill=True,
        wide_packed_prefill=True,
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=True, offload_only=True),
    )
    ctx_standalone = ParameterContext(
        recipe=ds_recipe.RECIPE,
        checkpoint=ds_recipe.RECIPE.checkpoints[0],
        gpus=gpus,
        world_size=4,
        command="export",
        root=standalone_offload,
    )
    with pytest.raises(UsageError, match="--enable-offload cannot accompany --wide-packed-prefill"):
        standalone_offload.validate(ctx_standalone)

    with pytest.raises(ValueError, match="tiered_moe_offload cannot accompany wide_packed_prefill"):
        PreparationConfig(devices=(0, 1, 2, 3), parameters=standalone_offload)

    unified_offload = replace(
        base,
        packed_prefill=True,
        wide_packed_prefill=True,
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=True, offload_only=False),
    )
    ctx_unified = ParameterContext(
        recipe=ds_recipe.RECIPE,
        checkpoint=ds_recipe.RECIPE.checkpoints[0],
        gpus=gpus,
        world_size=4,
        command="export",
        root=unified_offload,
    )
    unified_offload.validate(ctx_unified)
    entries = unified_offload.unified_export_entries(
        ctx_unified, kernel_cache=tmp_path / "kcache", staging_dir=tmp_path / "staging"
    )
    assert entries is not None and len(entries) >= 2
    offloaded_entries = [e for e in entries if e.parameters.tiered_moe_offload.enabled]
    resident_entries = [e for e in entries if not e.parameters.tiered_moe_offload.enabled]
    assert offloaded_entries and resident_entries
    for entry in offloaded_entries:
        assert entry.parameters.wide_packed_prefill is False
        assert "--wide-packed-prefill" in entry.strip_flags
    for entry in resident_entries:
        assert entry.parameters.wide_packed_prefill is True


def test_decoder_boundary_row_shard_dma_gathers_128_row_suffix():
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoderBoundary

    suffix_cap = 128
    world_size = 2
    half_tokens = 512
    shard_tokens = half_tokens // world_size  # 256
    boundary = PreparedDecoderBoundary.__new__(PreparedDecoderBoundary)
    boundary.row_shard_dma = True
    boundary.shard_csa1 = False
    boundary.world_size = world_size
    boundary.half_tokens = half_tokens
    boundary.shard_tokens = shard_tokens
    boundary.shard_offset_a_i64 = torch.tensor(0, dtype=torch.int64)
    boundary.shard_offset_b_i64 = torch.tensor(half_tokens, dtype=torch.int64)

    def fake_mhc(res_in, *, pre_mix, pre_out):
        s = res_in.shape[0]
        pre_out.fill_(1.5)
        r = torch.arange(s * 4 * 5120, dtype=torch.bfloat16).view(s, 4, 5120) % 17
        p = torch.full((s, 4), 0.25, dtype=torch.float32)
        c = torch.full((s, 4, 4), 0.125, dtype=torch.float32)
        n = torch.full((s, 5120), 2.0, dtype=torch.bfloat16)
        return r, p, c, n

    boundary.mhc = fake_mhc
    boundary.norm_gather_0 = lambda x: torch.cat((x, x), dim=0)
    boundary.norm_gather_1 = lambda x, dependencies=(): torch.cat((x, x), dim=0)

    class FakeGlobalKV:
        ratio = 1

        def __call__(self, *args, **kwargs):
            return None

    boundary.global_kv = FakeGlobalKV()
    # Suffix gather returns [world_size * suffix_cap, 25648] by repeating rank-0 local slice.
    boundary.suffix_gather = lambda x, dependencies=(): torch.cat((x, x), dim=0)

    indices_vec = torch.arange(suffix_cap, dtype=torch.int64) % (2 * half_tokens)
    live_vec = torch.ones(suffix_cap, dtype=torch.bool)
    live_vec[-1] = False

    class FakePacking:
        capacity = suffix_cap

        def begin(self, metadata):
            return SimpleNamespace(indices=indices_vec, live=live_vec, metadata=metadata)

    boundary.packing = FakePacking()
    incoming = (
        torch.zeros((shard_tokens, 4, 5120), dtype=torch.bfloat16),
        torch.zeros((shard_tokens, 4, 5120), dtype=torch.bfloat16),
    )
    pre_mix = (
        torch.zeros((shard_tokens, 4), dtype=torch.float32),
        torch.zeros((shard_tokens, 4), dtype=torch.float32),
    )
    indices = SimpleNamespace(compressed=lambda ratio: None, angles=None)
    suffix_out, carry_out, attn_mix_suffix = boundary(incoming, pre_mix, SimpleNamespace(), indices)
    residual_suffix, post_suffix, comb_suffix, norm_out = carry_out
    assert residual_suffix.shape == (suffix_cap, 4, 5120)
    assert norm_out.shape == (suffix_cap, 5120)
    assert post_suffix.shape == (suffix_cap, 4)
    assert comb_suffix.shape == (suffix_cap, 4, 4)
    assert attn_mix_suffix.shape == (suffix_cap, 4)
    assert suffix_out.indices.shape == (suffix_cap,)
    # Inactive trailing row must be cleanly zeroed.
    assert torch.all(norm_out[-1] == 0)
    assert torch.all(attn_mix_suffix[-1] == 0)


@pytest.mark.parametrize(
    "batch,width,packed,expected_compact,expected_tokens",
    [
        (1, 512, 512, True, 128),
        (16, 128, 2048, False, 2048),
        (2, 1024, 2048, True, 256),
        (4, 512, 2048, True, 512),
        (8, 256, 2048, True, 1024),
        (2, 256, 256, True, 256),
    ],
)
def test_dspark_prepared_context_multi_request_compact_shapes_and_writer_bounds(
    monkeypatch, batch, width, packed, expected_compact, expected_tokens
):
    """Wide packed prefill (B>1, W>128) must enable compact suffix mode so kv covers every slot."""
    from hyperflare_recipes.components import dspark

    class _FakeProj:
        def __init__(self, source, weight, out, **kwargs):
            self.weight = weight
            self.out_shape = tuple(out.shape)
            self.plan = SimpleNamespace(handle=1)

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            return x @ self.weight.T

    class _FakeNorm:
        def __init__(self, source, weight, out, **kwargs):
            self.weight = weight
            self.plan = SimpleNamespace(handle=2)

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            return x

    class _FakeRotary:
        def __init__(self, config, device):
            self.frequencies = {False: torch.zeros(32, dtype=torch.float32, device=device)}

        def apply(self, x, positions, *, compressed=False):
            assert x.shape[0] == positions.shape[0]

    writer_calls = []

    class _StrictBoundsWriter:
        def __init__(self, values, cache, slots, **kwargs):
            self.max_rows = values.shape[0]
            self.cache = cache
            assert slots.shape == (self.max_rows,)

        def functional(self, **kwargs):
            return self

        def __call__(self, kv, slots=None, **kwargs):
            assert slots is not None and slots.ndim == 1
            # Mirrors b12x _validate_compressed_cache_writer (kv_cache.py):
            # kv must cover every slot_mapping row and fit the planned writer capacity.
            if int(kv.shape[0]) < int(slots.shape[0]):
                raise ValueError("kv must cover every slot_mapping row")
            assert int(kv.shape[0]) == int(slots.shape[0]) == self.max_rows
            writer_calls.append((int(kv.shape[0]), int(slots.shape[0]), slots.clone()))

    monkeypatch.setattr(dspark, "QuantizedProjection", _FakeProj)
    monkeypatch.setattr(dspark, "PreparedRMSNorm", _FakeNorm)
    monkeypatch.setattr(dspark, "Rotary", _FakeRotary)
    monkeypatch.setattr(dspark, "PreparedCompressedCacheWriter", _StrictBoundsWriter)

    hidden = 64
    num_draft_layers = 2
    weights = SimpleNamespace(
        config=SimpleNamespace(text={"hidden_size": hidden, "rms_norm_eps": 1e-6}),
        shard=SimpleNamespace(world_size=1),
        draft=SimpleNamespace(
            main_projection=torch.eye(hidden, dtype=torch.bfloat16),
            main_norm=torch.ones(hidden, dtype=torch.bfloat16),
            context_kv=torch.zeros((512 * num_draft_layers, hidden), dtype=torch.bfloat16),
            layers=tuple(
                SimpleNamespace(attention={"kv_norm": torch.ones(512, dtype=torch.bfloat16)})
                for _ in range(num_draft_layers)
            ),
        ),
    )
    pool = SimpleNamespace(window=lambda idx, *, draft=False: torch.zeros((batch + 2, 128 * 528), dtype=torch.uint8))
    meta = Metadata.allocate(packed, batch, 4, "cpu", max_query_tokens=width)
    per_req = min(width, packed // batch)
    meta.starts.copy_(torch.arange(batch, dtype=torch.int64) * 10)
    meta.lengths.fill_(per_req)
    meta.query_start_loc.copy_(torch.arange(batch + 1, dtype=torch.int32) * per_req)
    meta.state_rows.copy_(torch.arange(1, batch + 1, dtype=torch.int64))
    meta.live_counts.copy_(torch.tensor([batch * per_req, batch], dtype=torch.int32))
    meta.positions.fill_(-1)
    for r in range(batch):
        sl = slice(r * per_req, (r + 1) * per_req)
        meta.requests[sl] = r
        meta.positions[sl] = meta.starts[r] + torch.arange(per_req, dtype=torch.int64)

    aux = torch.zeros((expected_tokens, hidden), dtype=torch.bfloat16)
    ctx = dspark.PreparedContext(
        weights, aux, meta, pool, session=None, name="ctx", workspace=None, compact_prefill=True
    )
    assert ctx.compact is expected_compact
    if expected_compact:
        assert ctx._overlap_supported is False
        assert ctx._main_overlap_supported is False
        # Mismatched auxiliary row count must fail loudly at preparation time.
        bad_aux = torch.zeros((expected_tokens + 1, hidden), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match=f"retained {expected_tokens}-row suffix"):
            dspark.PreparedContext(
                weights, bad_aux, meta, pool, session=None, name="ctx_bad", workspace=None, compact_prefill=True
            )

    ctx(aux, meta.lengths, meta)
    assert len(writer_calls) == num_draft_layers
    for kv_rows, slot_rows, slots in writer_calls:
        assert kv_rows == expected_tokens
        assert slot_rows == expected_tokens
        live_slots = slots[slots >= 0]
        assert live_slots.numel() == batch * min(per_req, 128)


def test_dspark_prepared_context_multi_request_compact_matches_noncompact_per_request_parity(monkeypatch):
    """Multi-request compact suffix context must write bit-exact rows & slots as full non-compact per-request runs."""
    from hyperflare_recipes.components import dspark

    class _CpuProj:
        def __init__(self, source, weight, out, **kwargs):
            self.weight = weight
            self.plan = SimpleNamespace(handle=1)

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            return (x.float() @ self.weight.float().T).to(torch.bfloat16)

    class _CpuNorm:
        def __init__(self, source, weight, out, **kwargs):
            self.weight = weight
            self.plan = SimpleNamespace(handle=2)

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return (x.float() * rms * self.weight.float()).to(torch.bfloat16)

    class _CpuRotary:
        def __init__(self, config, device):
            self.freqs = torch.linspace(0.01, 0.32, 32, dtype=torch.float32, device=device)

        def apply(self, x, positions, *, compressed=False):
            assert x.shape[0] == positions.shape[0]
            pos = positions.clamp_min(0).float()[:, None]
            angles = pos * self.freqs[None, :]
            cos, sin = torch.cos(angles), torch.sin(angles)
            tail = x[:, 448:].float()
            a, b = tail[:, 0::2], tail[:, 1::2]
            x[:, 448::2] = (a * cos - b * sin).to(torch.bfloat16)
            x[:, 449::2] = (a * sin + b * cos).to(torch.bfloat16)

    class _CpuCacheWriter:
        def __init__(self, values, cache, slots, **kwargs):
            self.max_rows = values.shape[0]
            self.cache = cache

        def functional(self, **kwargs):
            return self

        def __call__(self, kv, slots=None, **kwargs):
            if int(kv.shape[0]) < int(slots.shape[0]):
                raise ValueError("kv must cover every slot_mapping row")
            assert int(kv.shape[0]) == int(slots.shape[0]) == self.max_rows
            for row_idx in range(int(slots.shape[0])):
                slot = int(slots[row_idx].item())
                if slot >= 0:
                    self.cache[slot // 128, slot % 128].copy_(kv[row_idx])

    monkeypatch.setattr(dspark, "QuantizedProjection", _CpuProj)
    monkeypatch.setattr(dspark, "PreparedRMSNorm", _CpuNorm)
    monkeypatch.setattr(dspark, "Rotary", _CpuRotary)
    monkeypatch.setattr(dspark, "PreparedCompressedCacheWriter", _CpuCacheWriter)

    torch.manual_seed(20261213)
    hidden = 32
    num_layers = 2
    batch, width, packed = 4, 512, 2048
    # Mix >128, empty (0), ==128, and <128 requests with non-zero starts and unused tail padding.
    req_lengths = [260, 0, 128, 45]
    req_starts = [37, 0, 19, 250]
    req_state_rows = [2, 4, 1, 5]

    weights = SimpleNamespace(
        config=SimpleNamespace(text={"hidden_size": hidden, "rms_norm_eps": 1e-6}),
        shard=SimpleNamespace(world_size=1),
        draft=SimpleNamespace(
            main_projection=torch.randn((hidden, hidden), dtype=torch.bfloat16) * 0.1,
            main_norm=torch.ones(hidden, dtype=torch.bfloat16),
            context_kv=torch.randn((512 * num_layers, hidden), dtype=torch.bfloat16) * 0.1,
            layers=tuple(
                SimpleNamespace(attention={"kv_norm": torch.ones(512, dtype=torch.bfloat16)})
                for _ in range(num_layers)
            ),
        ),
    )

    meta = Metadata.allocate(packed, batch, 4, "cpu", max_query_tokens=width)
    meta.starts.copy_(torch.tensor(req_starts, dtype=torch.int64))
    meta.lengths.copy_(torch.tensor(req_lengths, dtype=torch.int32))
    qsl = [0]
    for ln in req_lengths:
        qsl.append(qsl[-1] + ln)
    meta.query_start_loc.copy_(torch.tensor(qsl, dtype=torch.int32))
    meta.state_rows.copy_(torch.tensor(req_state_rows, dtype=torch.int64))
    meta.live_counts.copy_(torch.tensor([sum(req_lengths), sum(ln > 0 for ln in req_lengths)], dtype=torch.int32))
    meta.positions.fill_(-1)
    for r, (st, ln) in enumerate(zip(req_starts, req_lengths, strict=True)):
        if ln > 0:
            sl = slice(qsl[r], qsl[r + 1])
            meta.requests[sl] = r
            meta.positions[sl] = torch.arange(st, st + ln, dtype=torch.int64)
            meta.sample_indices[r] = qsl[r + 1] - 1
        else:
            meta.sample_indices[r] = 0

    full_aux = torch.randn((packed, hidden), dtype=torch.bfloat16)
    suffix = PreparedDecoderSuffix(meta, window=128).begin(meta)
    packed_aux = suffix.gather(full_aux)
    assert packed_aux.shape == (512, hidden)

    compact_caches = [torch.zeros((7, 128, 512), dtype=torch.bfloat16) for _ in range(num_layers)]
    ref_caches = [torch.zeros((7, 128, 512), dtype=torch.bfloat16) for _ in range(num_layers)]

    compact_pool = SimpleNamespace(window=lambda idx, *, draft=False: compact_caches[idx])
    ref_pool = SimpleNamespace(window=lambda idx, *, draft=False: ref_caches[idx])

    ctx_compact = dspark.PreparedContext(
        weights, packed_aux, meta, compact_pool, session=None, name="compact", workspace=None, compact_prefill=True
    )
    assert ctx_compact.compact is True
    ctx_compact(packed_aux, meta.lengths, meta)

    ctx_ref = dspark.PreparedContext(
        weights, full_aux, meta, ref_pool, session=None, name="ref", workspace=None, compact_prefill=False
    )
    assert ctx_ref.compact is False
    ctx_ref(full_aux, meta.lengths, meta)

    for layer_idx in range(num_layers):
        assert torch.equal(compact_caches[layer_idx], ref_caches[layer_idx])
        # Untouched state rows (including empty request's row 4 and unused rows 0, 3, 6) stay zero.
        for unused_row in (0, 3, 4, 6):
            assert torch.all(compact_caches[layer_idx][unused_row] == 0)

    # Also verify empty all-zero batch runs without OOB or cache writes.
    zero_caches = [torch.zeros((7, 128, 512), dtype=torch.bfloat16) for _ in range(num_layers)]
    meta_zero = Metadata.allocate(packed, batch, 4, "cpu", max_query_tokens=width)
    meta_zero.state_rows.copy_(torch.tensor(req_state_rows, dtype=torch.int64))
    meta_zero.positions.fill_(-1)
    ctx_zero = dspark.PreparedContext(
        weights, packed_aux, meta_zero, SimpleNamespace(window=lambda idx, *, draft=False: zero_caches[idx]),
        session=None, name="zero", workspace=None, compact_prefill=True,
    )
    ctx_zero(packed_aux, meta_zero.lengths, meta_zero)
    for layer_idx in range(num_layers):
        assert torch.all(zero_caches[layer_idx] == 0)


def test_dfly2_prepared_context_multi_request_compact_picks_each_request_last_suffix_row(monkeypatch):
    """PreparedDFly2Context must index packed multi-request suffix endpoints rather than unpacked query_start_loc."""
    from hyperflare_recipes.recipes.deepseek41 import dfly2

    saved = []

    def fake_save_hidden(src, dst, state_rows, active):
        saved.append((src.clone(), dst, state_rows.clone(), active.clone()))

    monkeypatch.setattr(dfly2, "save_hidden", fake_save_hidden)

    batch, width, packed = 4, 512, 2048
    meta = Metadata.allocate(packed, batch, 4, "cpu", max_query_tokens=width)
    counts = torch.tensor([256, 0, 50, 200], dtype=torch.int32)
    meta.lengths.copy_(counts)
    meta.query_start_loc.copy_(torch.tensor([0, 256, 256, 306, 506], dtype=torch.int32))
    meta.state_rows.copy_(torch.tensor([1, 2, 3, 4], dtype=torch.int64))

    weights = SimpleNamespace(config=SimpleNamespace(draft=SimpleNamespace(target_index_layers=(28, 32, 36))))
    pool = SimpleNamespace(draft_index=lambda ordinal: f"draft_index_{ordinal}")
    aux = torch.arange(512 * 3 * 4, dtype=torch.int32).view(512, 3, 4)

    ctx = dfly2.PreparedDFly2Context(
        weights, aux, meta, pool, session=None, name="dfly2_ctx", workspace=None, compact_prefill=True
    )
    assert ctx.compact is True
    ctx(aux, counts, meta)
    assert len(saved) == 3
    # Kept lengths = [128, 0, 50, 128] -> out_ends = [128, 128, 178, 306] -> last live rows = [127, _, 177, 305].
    for ordinal, (src, dst, state_rows, active) in enumerate(saved):
        assert dst == f"draft_index_{ordinal}"
        assert torch.equal(active, torch.tensor([True, False, True, True]))
        assert torch.equal(src[0], aux[127, ordinal])
        assert torch.equal(src[2], aux[177, ordinal])
        assert torch.equal(src[3], aux[305, ordinal])
