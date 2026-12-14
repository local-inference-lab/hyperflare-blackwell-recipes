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


@pytest.mark.parametrize("width", [129, 256])
def test_deepseek41_packed_prefill_decoder_rejects_lanes_above_128(monkeypatch, width):
    from hyperflare_recipes.recipes.deepseek41 import decoder

    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder.Scratch, "allocate", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        decoder,
        "PreparedEmbedding",
        lambda *args, **kwargs: pytest.fail("unsupported packed lane width reached component construction"),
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
        hidden=torch.zeros((1, 5120)),
        local_logits=torch.zeros((1, 1)),
        logits=torch.zeros((1, 1)),
    )
    meta = Metadata.allocate(512, 2, 2, "cpu", max_query_tokens=width)
    with pytest.raises(ValueError, match="max_query_tokens <= 128"):
        decoder.PreparedDecoder(
            weights, None, scratch, meta, None,
            mode="prefill", runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="packed-wide", workspace=None,
        )

def test_split_proposal_storage_aliases_narrow_probabilities_onto_wide():
    from hyperflare_recipes.components.packed_speculation import SplitProposalStorage

    wide = bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        128,
        8,
        129280,
        device="cpu",
        existing_storages=(),
    )
    narrow = bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        32,
        8,
        32320,
        device="cpu",
        existing_storages=(wide,),
    )
    assert narrow.probabilities.shape == (32, 7, 32320)
    assert narrow.probabilities.dtype == torch.float32
    assert narrow.probabilities.is_contiguous()
    assert narrow.probabilities.data_ptr() == wide.probabilities.data_ptr()
    # Metadata buffers remain independent between wide and narrow catalogs.
    assert narrow.drafts.data_ptr() != wide.drafts.data_ptr()
    assert narrow.candidates.data_ptr() != wide.candidates.data_ptr()

    # Block-scaled BF16 wide storage aliases both narrow FP32 VP probabilities (raw byte view)
    # and narrow BF16 full-vocab probabilities + FP32 block scales.
    wide_bf16 = bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        64,
        8,
        129280,
        device="cpu",
        probability_dtype=torch.bfloat16,
        scale_blocks=1010,
        existing_storages=(),
    )
    narrow_vp = bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        32,
        8,
        32320,
        device="cpu",
        mass_blocks=127,
        existing_storages=(wide_bf16,),
    )
    assert narrow_vp.probabilities.shape == (32, 7, 32320)
    assert narrow_vp.probabilities.dtype == torch.float32
    assert narrow_vp.probabilities.is_contiguous()
    assert narrow_vp.probabilities.data_ptr() == wide_bf16.probabilities.data_ptr()
    assert narrow_vp.probability_block_scales is None

    narrow_bf16 = bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        16,
        8,
        129280,
        device="cpu",
        probability_dtype=torch.bfloat16,
        scale_blocks=1010,
        existing_storages=(wide_bf16,),
    )
    assert narrow_bf16.probabilities.dtype == torch.bfloat16
    assert narrow_bf16.probabilities.data_ptr() == wide_bf16.probabilities.data_ptr()
    assert narrow_bf16.probability_block_scales is not None
    assert narrow_bf16.probability_block_scales.data_ptr() == wide_bf16.probability_block_scales.data_ptr()
    assert narrow_bf16.drafts.data_ptr() != wide_bf16.drafts.data_ptr()

    # _SharedSplitBuffers.split_proposal_storage_bytes must NOT double-count aliased narrow tensors.
    vp_shared = bootstrap._SharedSplitBuffers(storages=[wide_bf16, narrow_vp])
    expected_vp = wide_bf16.nbytes + narrow_vp.nbytes - narrow_vp.probabilities.nbytes
    assert vp_shared.split_proposal_storage_bytes == expected_vp
    assert vp_shared.split_proposal_storage_bytes < wide_bf16.nbytes + narrow_vp.nbytes

    bf16_shared = bootstrap._SharedSplitBuffers(storages=[wide_bf16, narrow_bf16])
    expected_bf16 = (
        wide_bf16.nbytes
        + narrow_bf16.nbytes
        - narrow_bf16.probabilities.nbytes
        - narrow_bf16.probability_block_scales.nbytes
    )
    assert bf16_shared.split_proposal_storage_bytes == expected_bf16
    assert bf16_shared.split_proposal_storage_bytes < wide_bf16.nbytes + narrow_bf16.nbytes

    # Cross-catalog aliasing links both storages' proposal_batch stamps bidirectionally.
    assert any(t is narrow.proposal_batch for t in wide.aliased_proposal_batches)
    assert any(t is wide.proposal_batch for t in narrow.aliased_proposal_batches)
    assert any(t is narrow_vp.proposal_batch for t in wide_bf16.aliased_proposal_batches)
    assert any(t is wide_bf16.proposal_batch for t in narrow_vp.aliased_proposal_batches)
    assert any(t is narrow_bf16.proposal_batch for t in wide_bf16.aliased_proposal_batches)
    assert any(t is wide_bf16.proposal_batch for t in narrow_bf16.aliased_proposal_batches)

    # Single-source block-scaled eligibility helper agrees across config/recipe/bootstrap.
    from hyperflare_recipes.recipes.deepseek41.config import block_scaled_proposal_probabilities_enabled

    assert block_scaled_proposal_probabilities_enabled(
        is_dfly2=False, vocabulary_parallel_sampling=False, markov_head_quantization="fp8"
    ) is True
    assert block_scaled_proposal_probabilities_enabled(
        is_dfly2=False, vocabulary_parallel_sampling=True, markov_head_quantization="fp8"
    ) is False
    assert block_scaled_proposal_probabilities_enabled(
        is_dfly2=True, vocabulary_parallel_sampling=False, markov_head_quantization="fp8"
    ) is False
    assert block_scaled_proposal_probabilities_enabled(
        is_dfly2=False, vocabulary_parallel_sampling=False, markov_head_quantization="nvfp4"
    ) is False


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
