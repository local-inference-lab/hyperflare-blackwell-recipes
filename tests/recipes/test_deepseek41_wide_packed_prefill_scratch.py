# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for wide packed-prefill suffix scratch and boundary/auxiliary sharing."""

from dataclasses import dataclass, fields, is_dataclass
import gc
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import bootstrap, decoder
from hyperflare_recipes.recipes.deepseek41.config import DFly2Config, ModelConfig
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoderBoundary, Scratch
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool


def _flatten_scratch_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif is_dataclass(value):
        for field in fields(value):
            yield from _flatten_scratch_tensors(getattr(value, field.name))


def _unique_storage_bytes(tensors) -> int:
    seen: dict[int, int] = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        seen.setdefault(storage._cdata, storage.nbytes())
    return sum(seen.values())


def _overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.nbytes == 0 or right.nbytes == 0:
        return False
    return max(left.data_ptr(), right.data_ptr()) < min(
        left.data_ptr() + left.nbytes, right.data_ptr() + right.nbytes
    )


def _make_stub_decoder_env(monkeypatch, *, draft_config=None, has_draft=False, world_size=4):
    head_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    class FakeLayer:
        def __init__(self, index, layer_weights, tables, layer_scratch, layer_metadata, *args, **kwargs):
            self.index = index
            self.has_image_mask = False
            self.pipelined_ffn = False
            self.pipelined_attn = None
            self.boundary = kwargs["boundary"]
            self.engram = None
            self.attention = SimpleNamespace(selectors=[object()], plans=lambda: ())

    class FakeBoundary:
        def __init__(self, index, layer, source, target, packing, pool, rotary, **kwargs):
            self.index = index
            self.source = source
            self.target = target
            self.packing = packing

    class FakeVocabProjection:
        def __init__(self, hidden, head, local_logits, output, **kwargs):
            self.hidden = hidden
            self.local_logits = local_logits
            self.output = output
            head_calls.append((hidden, local_logits, output))

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        decoder, "PreparedEmbedding", lambda *args, **kwargs: SimpleNamespace(functional=lambda **kw: None)
    )
    monkeypatch.setattr(decoder, "Rotary", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", FakeBoundary)
    monkeypatch.setattr(decoder, "PreparedVocabularyProjection", FakeVocabProjection)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)

    model_cfg = ModelConfig(
        {
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "sliding_window": 128,
            "rms_norm_eps": 1e-6,
            "candidate_source_layer_id": 20,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "decoder_start_layer_id": 20,
        },
        {},
        draft_override=draft_config,
    )

    @dataclass(frozen=True)
    class FakeLayerWeights:
        engram: object
        attention: dict

    pool = ContinuationPool.allocate(model_cfg, 16, 2, "cpu")
    layers = tuple(FakeLayerWeights(engram=None, attention={}) for _ in range(40))
    weights = SimpleNamespace(
        config=model_cfg,
        draft=object() if has_draft else None,
        layers=layers,
        shard=TensorParallelShard(0, world_size),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
        head_calls=head_calls,
    )
    return weights, pool


def test_scratch_allocate_no_engram_reuses_residual_and_slices_cleanly():
    with_engram = Scratch.allocate(16, 4, 4, "cpu", include_engram=True)
    assert with_engram.engram is not None
    assert not _overlap(with_engram.residual, with_engram.engram_residual)

    no_engram = Scratch.allocate(16, 0, 1, "cpu", local_logits_rows=0, full_logits_rows=0, include_engram=False)
    assert no_engram.engram is None
    assert no_engram.engram_residual is no_engram.residual
    assert no_engram.hidden.shape == (0, 5120)
    assert no_engram.local_logits.numel() == 0
    assert no_engram.logits.numel() == 0
    assert no_engram.logits is no_engram.local_logits

    sliced = no_engram.rows(8, 0)
    assert sliced.engram is None
    assert sliced.engram_residual.shape == (8, 4, 5120)
    assert sliced.engram_residual.data_ptr() == sliced.residual.data_ptr()
    assert sliced.hidden.shape == (0, 5120)


@pytest.mark.parametrize("order", ["descending", "ascending_unseeded", "ascending_preseeded"])
@pytest.mark.parametrize("expected_world,max_shared_mb", [(1, 460.0), (4, 350.0)])
def test_wide_packed_prefill_output_scratch_omits_engram_logits_and_shares_storage(
    monkeypatch, expected_world, max_shared_mb, order
):
    """Validate suffix output_scratch sharing across descending, unseeded ascending, and pre-seeded ascending orders.

    `bootstrap.prepare` constructs solo `terminal_prefill` (cap 128) followed by `packed_prefill_shapes()`
    in ascending suffix-capacity order (256 -> 512 -> 1024). Without pre-seeding, ascending declaration
    allocates separate slabs per capacity; with `_preseed_decoder_suffix_examples`, ascending production
    order realizes the exact same single-slab footprint as descending declaration.
    """
    weights, pool = _make_stub_decoder_env(monkeypatch, world_size=expected_world)
    examples: dict = {}

    # Allocate encoder scratch through the SAME `examples` dict to prove output_scratch
    # uses a dedicated sub-dict and never aliases encoder scratch at PreparedDecoderBoundary.
    prefill_storage = Scratch.allocate(
        2048, 16, expected_world, "cpu", candidate_tokens=128, examples=examples
    )

    if order == "descending":
        shapes = (
            ("w_b8_w256_p2048", 8, 256, 2048, 1024),
            ("w_b4_w512_p2048", 4, 512, 2048, 512),
            ("w_b2_w1024_p2048", 2, 1024, 2048, 256),
            ("solo_2048", 1, 2048, 2048, 128),
            ("solo_256_diff_samples", 1, 256, 256, 128),
        )
    else:
        # Production order: solo terminal_prefill (128) then WIDE_PACKED_PREFILL_CANDIDATES (256, 512, 1024).
        shapes = (
            ("solo_256_diff_samples", 1, 256, 256, 128),
            ("solo_2048", 1, 2048, 2048, 128),
            ("w_b2_w1024_p2048", 2, 1024, 2048, 256),
            ("w_b4_w512_p2048", 4, 512, 2048, 512),
            ("w_b8_w256_p2048", 8, 256, 2048, 1024),
        )
        if order == "ascending_preseeded":
            max_suffix_cap, max_aux_rows = bootstrap._preseed_decoder_suffix_examples(
                examples,
                prefill_capacities=(128, 256, 2048),
                packed_prefill_shapes=((2, 1024, 2048), (4, 512, 2048), (8, 256, 2048)),
                decoder_start=weights.config.decoder_start,
                output_world=expected_world,
                device="cpu",
            )
            assert (max_suffix_cap, max_aux_rows) == (1024, 0)

    decoders = {}
    for name, batch, req_tokens, packed_tokens, expected_cap in shapes:
        meta = Metadata.allocate(packed_tokens, batch, 10, "cpu", max_query_tokens=req_tokens)
        samples = 16 if name == "solo_256_diff_samples" else batch
        dec = decoder.PreparedDecoder(
            weights,
            None,
            prefill_storage.rows(packed_tokens, samples),
            meta,
            pool,
            mode="prefill",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=None,
            name=name,
            workspace=None,
            examples=examples,
            encoder_only=False,
        )
        assert dec.packing is not None
        assert dec.packing.capacity == expected_cap
        assert dec.output_scratch.attention.query.shape == (expected_cap, 64 // expected_world, 512)
        decoders[name] = dec

    largest = decoders["w_b8_w256_p2048"].output_scratch
    assert decoders["solo_256_diff_samples"].output_scratch is decoders["solo_2048"].output_scratch

    full_tensors = tuple(_flatten_scratch_tensors(prefill_storage))
    largest_tensors = tuple(_flatten_scratch_tensors(largest))
    for name, _, _, _, expected_cap in shapes:
        dec = decoders[name]
        out = dec.output_scratch
        assert out.engram is None
        assert out.engram_residual is out.residual
        assert out.embedding.shape == (expected_cap, 5120)
        assert out.hidden.shape == (0, 5120)
        assert out.local_logits.numel() == 0
        assert out.logits.numel() == 0

        out_tensors = tuple(_flatten_scratch_tensors(out))
        assert len(out_tensors) == len(largest_tensors)
        for cur, top in zip(out_tensors, largest_tensors, strict=True):
            assert cur.is_contiguous()
            if cur.nbytes > 0 and order != "ascending_unseeded":
                assert cur.data_ptr() == top.data_ptr()
                assert cur.untyped_storage()._cdata == top.untyped_storage()._cdata
        assert all(not _overlap(cur, enc) for cur in out_tensors for enc in full_tensors)
        # Real _prepare_head ran: head_hidden and local_logits must read encoder scratch, never output_scratch.
        assert dec.head_hidden.nbytes > 0
        assert dec.local_logits.nbytes > 0
        assert all(not _overlap(dec.head_hidden, cur) for cur in out_tensors)
        assert all(not _overlap(dec.local_logits, cur) for cur in out_tensors)

    all_output_tensors = [
        t for name, _, _, _, _ in shapes for t in _flatten_scratch_tensors(decoders[name].output_scratch)
    ]
    shared_bytes = _unique_storage_bytes(all_output_tensors)
    single_1024_bytes = _unique_storage_bytes(largest_tensors)
    if order == "ascending_unseeded":
        # Ascending without pre-seeding allocates 128 + 256 + 512 + 1024 = 1.875x single slab.
        assert shared_bytes > single_1024_bytes
        assert shared_bytes < 1.90 * single_1024_bytes
    else:
        assert shared_bytes == single_1024_bytes
        assert shared_bytes < max_shared_mb * 1e6

    # Unshared path (`examples=None`) still strips dead Engram and logits without aliasing shared examples.
    meta_solo = Metadata.allocate(2048, 2, 10, "cpu", max_query_tokens=1024)
    solo = decoder.PreparedDecoder(
        weights,
        None,
        prefill_storage.rows(2048, 2),
        meta_solo,
        pool,
        mode="prefill",
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="solo_unshared",
        workspace=None,
        examples=None,
        encoder_only=False,
    )
    assert solo.output_scratch.engram is None
    assert solo.output_scratch.engram_residual is solo.output_scratch.residual
    assert solo.output_scratch.hidden.shape == (0, 5120)
    assert solo.output_scratch.local_logits.numel() == 0
    assert solo.output_scratch.logits.numel() == 0
    assert solo.output_scratch.embedding.untyped_storage()._cdata != largest.embedding.untyped_storage()._cdata

    del decoders, solo, prefill_storage, examples
    gc.collect()


def test_distinct_output_worlds_do_not_collide_in_shared_examples(monkeypatch):
    w1_weights, pool = _make_stub_decoder_env(monkeypatch, world_size=1)
    w4_weights = SimpleNamespace(**{**w1_weights.__dict__, "shard": TensorParallelShard(0, 4)})
    examples: dict = {}
    meta = Metadata.allocate(2048, 2, 10, "cpu", max_query_tokens=1024)

    wide_storage = Scratch.allocate(2048, 2, 1, "cpu", candidate_tokens=128)
    narrow_storage = Scratch.allocate(2048, 2, 4, "cpu", candidate_tokens=128)

    wide_dec = decoder.PreparedDecoder(
        w1_weights, None, wide_storage, meta, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="world1_256", workspace=None, examples=examples,
    )
    narrow_dec = decoder.PreparedDecoder(
        w4_weights, None, narrow_storage, meta, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="world4_256", workspace=None, examples=examples,
    )
    assert wide_dec.output_scratch is not narrow_dec.output_scratch
    assert wide_dec.output_scratch.attention.query.shape == (256, 64, 512)
    assert narrow_dec.output_scratch.attention.query.shape == (256, 16, 512)
    assert (
        wide_dec.output_scratch.embedding.untyped_storage()._cdata
        != narrow_dec.output_scratch.embedding.untyped_storage()._cdata
    )


def test_decoder_boundary_row_shard_dma_shares_suffix_gather_buffers_across_capacities(monkeypatch):
    gathered_buffers: list[tuple[int, torch.Tensor, torch.Tensor]] = []

    class FakeComponent:
        plan = None

        def functional(self, *args, **kwargs):
            return self

    class FakeChunkedGather:
        def __init__(self, source, output, **kwargs):
            gathered_buffers.append((source.shape[0], source, output))

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(decoder, "PreparedMHC", lambda *args, **kwargs: FakeComponent())
    monkeypatch.setattr(
        decoder,
        "PreparedGlobalKV",
        lambda *args, **kwargs: SimpleNamespace(
            ratio=1,
            compressor=SimpleNamespace(project_values=SimpleNamespace(plan=None)),
            plans=lambda: (),
        ),
    )
    monkeypatch.setattr(decoder, "PreparedGatherShards", lambda *args, **kwargs: FakeComponent())
    monkeypatch.setattr(decoder, "PreparedChunkedGatherShards", FakeChunkedGather)

    model_cfg = ModelConfig(
        {
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "sliding_window": 128,
            "rms_norm_eps": 1e-6,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "candidate_source_layer_id": 20,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "decoder_start_layer_id": 20,
        },
        {},
    )
    pool = ContinuationPool.allocate(model_cfg, 8, 2, "cpu")
    source = Scratch.allocate(1024, 1, 4, "cpu", candidate_tokens=128)
    layer_weights = SimpleNamespace(
        attention={"compressor": {}},
        residual={
            "hc_attn_fn": torch.ones((5120, 4), dtype=torch.bfloat16),
            "hc_attn_scale": torch.ones(4, dtype=torch.float32),
            "hc_attn_base": torch.ones((4, 4), dtype=torch.float32),
            "attn_norm.weight": torch.ones(5120, dtype=torch.bfloat16),
        },
    )
    source_indices = SimpleNamespace(metadata=Metadata.allocate(1024, 1, 2, "cpu", max_query_tokens=1024))
    shard = TensorParallelShard(0, 4)

    examples: dict = {}
    for cap in (1024, 512, 256, 128):
        PreparedDecoderBoundary(
            20,
            layer_weights,
            source,
            None,
            SimpleNamespace(capacity=cap),
            pool,
            rotary=None,
            carry=False,
            session=None,
            name=f"b_{cap}",
            workspace=None,
            window_metadata=None,
            source_indices=source_indices,
            row_shard_dma=True,
            shard=shard,
            examples=examples,
        )

    assert [cap for cap, _, _ in gathered_buffers] == [1024, 512, 256, 128]
    top_in, top_out = gathered_buffers[0][1], gathered_buffers[0][2]
    assert top_in.shape == (1024, 25648)
    assert top_out.shape == (4096, 25648)
    assert not _overlap(top_in, top_out)
    for cap, buf_in, buf_out in gathered_buffers:
        assert buf_in.shape == (cap, 25648) and buf_in.is_contiguous()
        assert buf_out.shape == (4 * cap, 25648) and buf_out.is_contiguous()
        assert buf_in.data_ptr() == top_in.data_ptr()
        assert buf_in.untyped_storage()._cdata == top_in.untyped_storage()._cdata
        assert buf_out.data_ptr() == top_out.data_ptr()
        assert buf_out.untyped_storage()._cdata == top_out.untyped_storage()._cdata

    # `examples=None` keeps fresh unshared buffers.
    gathered_buffers.clear()
    for cap in (256, 128):
        PreparedDecoderBoundary(
            20,
            layer_weights,
            source,
            None,
            SimpleNamespace(capacity=cap),
            pool,
            rotary=None,
            carry=False,
            session=None,
            name=f"solo_{cap}",
            workspace=None,
            window_metadata=None,
            source_indices=source_indices,
            row_shard_dma=True,
            shard=shard,
            examples=None,
        )
    assert gathered_buffers[0][1].untyped_storage()._cdata != gathered_buffers[1][1].untyped_storage()._cdata
    assert gathered_buffers[0][2].untyped_storage()._cdata != gathered_buffers[1][2].untyped_storage()._cdata

    gathered_buffers.clear()
    del examples, source
    gc.collect()


def test_decoder_auxiliary_shares_declaration_tensor_for_dspark_and_dfly2(monkeypatch):
    dspark_draft_cfg = SimpleNamespace(target_layers=(24, 28, 32, 36))
    weights, pool = _make_stub_decoder_env(monkeypatch, draft_config=dspark_draft_cfg, has_draft=True)
    examples: dict = {}
    storage = Scratch.allocate(2048, 8, 4, "cpu", candidate_tokens=128)

    dspark_aux = []
    for batch, req_tokens in ((8, 256), (4, 512), (2, 1024), (1, 2048)):
        meta = Metadata.allocate(2048, batch, 10, "cpu", max_query_tokens=req_tokens)
        dec = decoder.PreparedDecoder(
            weights, None, storage.rows(2048, batch), meta, pool, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
            name=f"dspark_{batch}", workspace=None, examples=examples,
        )
        dspark_aux.append((dec.packing.capacity, dec.auxiliary, dec.output_scratch))

    top_aux = dspark_aux[0][1]
    assert top_aux.shape == (1024, 4 * 5120) and top_aux.dtype == torch.bfloat16
    for cap, aux, out_scratch in dspark_aux:
        assert aux.shape == (cap, 4 * 5120) and aux.is_contiguous()
        assert aux.data_ptr() == top_aux.data_ptr()
        assert aux.untyped_storage()._cdata == top_aux.untyped_storage()._cdata
        assert all(not _overlap(aux, t) for t in _flatten_scratch_tensors(out_scratch))
        assert all(not _overlap(aux, t) for t in _flatten_scratch_tensors(storage))

    # Encoder-only keeps auxiliary=None.
    enc_meta = Metadata.allocate(256, 1, 4, "cpu", max_query_tokens=256)
    enc_dec = decoder.PreparedDecoder(
        weights, None, storage.rows(256, 1), enc_meta, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="enc_only", workspace=None, examples=examples, encoder_only=True,
    )
    assert enc_dec.auxiliary is None

    # Empty auxiliary (draft=None) does not replace or retain non-empty shared auxiliary storage.
    weights_no_draft = SimpleNamespace(**{**weights.__dict__, "draft": None})
    no_draft_dec = decoder.PreparedDecoder(
        weights_no_draft, None, storage.rows(256, 1), enc_meta, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="no_draft", workspace=None, examples=examples,
    )
    assert no_draft_dec.auxiliary.shape == (128, 0)
    assert no_draft_dec.auxiliary.untyped_storage().nbytes() == 0

    # Unshared path (`examples=None`) allocates an independent auxiliary tensor.
    solo_meta = Metadata.allocate(2048, 2, 10, "cpu", max_query_tokens=1024)
    solo_dec = decoder.PreparedDecoder(
        weights, None, storage.rows(2048, 2), solo_meta, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="dspark_solo", workspace=None, examples=None,
    )
    assert solo_dec.auxiliary.shape == (256, 4 * 5120)
    assert solo_dec.auxiliary.untyped_storage()._cdata != top_aux.untyped_storage()._cdata

    # DFly2 int32 auxiliary shares independently by dtype under the same examples dict.
    dfly2_cfg = DFly2Config(
        layers=4,
        block_size=16,
        noise_token=0,
        target_kv_layers=(20,),
        target_index_layers=(24, 28, 32, 36),
        index_topk=256,
        experts=64,
        top_k=4,
        correction_intermediate=1024,
        mtp_fusion="residual",
        max_block_slots=8,
    )
    weights_dfly2, pool_dfly2 = _make_stub_decoder_env(monkeypatch, draft_config=dfly2_cfg, has_draft=True)
    dfly2_examples: dict = {}
    dfly2_aux = []
    for batch, req_tokens in ((4, 512), (2, 1024), (1, 2048)):
        meta = Metadata.allocate(2048, batch, 10, "cpu", max_query_tokens=req_tokens)
        dec = decoder.PreparedDecoder(
            weights_dfly2, None, storage.rows(2048, batch), meta, pool_dfly2, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
            name=f"dfly2_{batch}", workspace=None, examples=dfly2_examples,
        )
        dfly2_aux.append((dec.packing.capacity, dec.auxiliary))

    top_dfly2 = dfly2_aux[0][1]
    assert top_dfly2.shape == (512, 4, 256) and top_dfly2.dtype == torch.int32
    for cap, aux in dfly2_aux:
        assert aux.shape == (cap, 4, 256) and aux.is_contiguous()
        assert aux.data_ptr() == top_dfly2.data_ptr()
        assert aux.untyped_storage()._cdata == top_dfly2.untyped_storage()._cdata

    del dspark_aux, dfly2_aux, storage, examples, dfly2_examples
    gc.collect()


def test_decoder_auxiliary_isolates_output_worlds_and_zeroes_on_reuse(monkeypatch):
    """Auxiliary declarations stay in separate `(output_world, device)` sub-dicts and zero on reuse."""
    dspark_draft_cfg = SimpleNamespace(target_layers=(24, 28, 32, 36))
    w1_weights, pool = _make_stub_decoder_env(monkeypatch, draft_config=dspark_draft_cfg, has_draft=True, world_size=1)
    w4_weights = SimpleNamespace(**{**w1_weights.__dict__, "shard": TensorParallelShard(0, 4)})
    examples: dict = {}
    wide_storage = Scratch.allocate(2048, 8, 1, "cpu", candidate_tokens=128)
    narrow_storage = Scratch.allocate(2048, 8, 4, "cpu", candidate_tokens=128)

    meta_512 = Metadata.allocate(2048, 4, 10, "cpu", max_query_tokens=512)
    wide_512 = decoder.PreparedDecoder(
        w1_weights, None, wide_storage.rows(2048, 4), meta_512, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="world1_512", workspace=None, examples=examples,
    )
    narrow_512 = decoder.PreparedDecoder(
        w4_weights, None, narrow_storage.rows(2048, 4), meta_512, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="world4_512", workspace=None, examples=examples,
    )
    assert wide_512.auxiliary.shape == (512, 4 * 5120)
    assert narrow_512.auxiliary.shape == (512, 4 * 5120)
    assert (
        wide_512.auxiliary.untyped_storage()._cdata
        != narrow_512.auxiliary.untyped_storage()._cdata
    )

    # Pollute the backing view and verify subsequent smaller-capacity reuse zeroes the returned view.
    wide_512.auxiliary.fill_(3.0)
    meta_256 = Metadata.allocate(2048, 2, 10, "cpu", max_query_tokens=1024)
    wide_256 = decoder.PreparedDecoder(
        w1_weights, None, wide_storage.rows(2048, 2), meta_256, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="world1_256", workspace=None, examples=examples,
    )
    assert wide_256.auxiliary.shape == (256, 4 * 5120)
    assert wide_256.auxiliary.untyped_storage()._cdata == wide_512.auxiliary.untyped_storage()._cdata
    assert torch.count_nonzero(wide_256.auxiliary).item() == 0

    del wide_512, narrow_512, wide_256, wide_storage, narrow_storage, examples
    gc.collect()


@pytest.mark.parametrize(
    "output_world,vocabulary_parallel,compact_logits",
    [(1, False, False), (1, False, True), (4, False, False), (4, True, False)],
)
def test_prepare_head_reads_encoder_scratch_never_output_scratch(
    monkeypatch, output_world, vocabulary_parallel, compact_logits
):
    """Pin that real `PreparedDecoder._prepare_head` reads `self.scratch`, never `output_scratch`."""
    weights, pool = _make_stub_decoder_env(monkeypatch, world_size=output_world)
    examples: dict = {}
    prefill_storage = Scratch.allocate(
        2048, 8, output_world, "cpu", candidate_tokens=128, examples=examples
    )
    meta = Metadata.allocate(2048, 8, 10, "cpu", max_query_tokens=256)
    dec = decoder.PreparedDecoder(
        weights,
        None,
        prefill_storage.rows(2048, 8),
        meta,
        pool,
        mode="prefill",
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="head_check",
        workspace=None,
        examples=examples,
        encoder_only=False,
        vocabulary_parallel=vocabulary_parallel,
        compact_logits=compact_logits,
    )
    assert dec.packing is not None and dec.packing.capacity == 1024
    assert dec.output_scratch.hidden.shape == (0, 5120)
    assert dec.output_scratch.local_logits.numel() == 0
    assert dec.output_scratch.logits.numel() == 0

    assert len(weights.head_calls) == 1
    proj_hidden, proj_local, proj_output = weights.head_calls[0]
    assert dec.head_hidden.shape == (8, 5120)
    assert proj_hidden.data_ptr() == prefill_storage.hidden.data_ptr()
    assert proj_local.data_ptr() == prefill_storage.local_logits.data_ptr()
    assert proj_output.nbytes > 0
    assert dec.local_logits.nbytes > 0

    out_tensors = tuple(_flatten_scratch_tensors(dec.output_scratch))
    for head_tensor in (dec.head_hidden, dec.local_logits, proj_hidden, proj_local, proj_output):
        assert all(not _overlap(head_tensor, out_t) for out_t in out_tensors)

    del dec, prefill_storage, examples
    gc.collect()


def test_bootstrap_preseed_enables_single_slab_sharing_in_ascending_order(monkeypatch):
    """Verify `bootstrap._preseed_decoder_suffix_examples` collapses ascending suffix/aux declarations and stays lazy for DMA boundary gather."""
    dspark_draft_cfg = SimpleNamespace(target_layers=(24, 28, 32))
    weights, pool = _make_stub_decoder_env(monkeypatch, draft_config=dspark_draft_cfg, has_draft=True)

    # 1. Default packed prefill (`wide_packed_prefill=False`): suffix cap stays 128; aux covers 2048; boundary gather stays unallocated.
    opt_a_examples: dict = {}
    opt_a_caps = bootstrap._preseed_decoder_suffix_examples(
        opt_a_examples,
        prefill_capacities=(128, 256, 512, 1024, 2048, 4096),
        packed_prefill_shapes=((4, 128, 512), (8, 128, 1024), (16, 128, 1024), (16, 128, 2048)),
        decoder_start=20,
        output_world=1,
        device="cpu",
        draft_config=dspark_draft_cfg,
        packed_speculative_shapes=((64, 384), (256, 1536)),
    )
    assert opt_a_caps == (128, 2048)
    assert ("row_shard.boundary_suffix_in", torch.bfloat16, torch.device("cpu")) not in opt_a_examples
    assert ("row_shard.boundary_suffix_out", torch.bfloat16, torch.device("cpu")) not in opt_a_examples
    assert ("decoder.output_scratch", 128, 1, torch.device("cpu")) in opt_a_examples

    # 2. Wide packed prefill (`wide_packed_prefill=True`, production ascending order): pre-seeding collapses
    #    output_scratch + auxiliary to one slab each and never over-allocates dead row-shard boundary buffers.
    examples: dict = {}
    preseed_caps = bootstrap._preseed_decoder_suffix_examples(
        examples,
        prefill_capacities=(128, 256, 512, 1024, 2048, 4096),
        packed_prefill_shapes=((2, 1024, 2048), (4, 512, 2048), (8, 256, 2048)),
        decoder_start=20,
        output_world=4,
        device="cpu",
        draft_config=dspark_draft_cfg,
    )
    assert preseed_caps == (1024, 1024)
    assert ("row_shard.boundary_suffix_in", torch.bfloat16, torch.device("cpu")) not in examples
    assert ("row_shard.boundary_suffix_out", torch.bfloat16, torch.device("cpu")) not in examples

    storage = Scratch.allocate(2048, 8, 4, "cpu", candidate_tokens=128)
    ascending_shapes = ((1, 2048, 2048, 128), (2, 1024, 2048, 256), (4, 512, 2048, 512), (8, 256, 2048, 1024))
    decs = []
    for batch, req_tokens, packed_tokens, expected_cap in ascending_shapes:
        meta = Metadata.allocate(packed_tokens, batch, 10, "cpu", max_query_tokens=req_tokens)
        dec = decoder.PreparedDecoder(
            weights, None, storage.rows(packed_tokens, batch), meta, pool, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
            name=f"asc_{expected_cap}", workspace=None, examples=examples,
        )
        assert dec.packing.capacity == expected_cap
        decs.append(dec)

    top_out = decs[-1].output_scratch
    top_aux = decs[-1].auxiliary
    assert top_aux.shape == (1024, 3 * 5120)
    for dec in decs:
        assert dec.output_scratch.embedding.untyped_storage()._cdata == top_out.embedding.untyped_storage()._cdata
        assert dec.auxiliary.untyped_storage()._cdata == top_aux.untyped_storage()._cdata

    # Lazy boundary suffix gather at constant 128 rows shares one slab across single-request boundaries.
    b_in_a, b_out_a = decoder._boundary_suffix_gather_tensors(examples, 128, 4, "cpu")
    b_in_b, b_out_b = decoder._boundary_suffix_gather_tensors(examples, 128, 4, "cpu")
    assert b_in_a.shape == (128, 25648)
    assert b_out_a.shape == (128 * 4, 25648)
    assert b_in_a.untyped_storage()._cdata == b_in_b.untyped_storage()._cdata
    assert b_out_a.untyped_storage()._cdata == b_out_b.untyped_storage()._cdata

    del decs, storage, examples, opt_a_examples
    gc.collect()


def test_multi_request_wide_packed_prefill_disables_row_shard_dma_and_roce(monkeypatch):
    """Multi-request suffix packing (batch > 1) must never activate single-request row_shard_dma/roce."""
    dspark_draft_cfg = SimpleNamespace(target_layers=(24, 28, 32))
    weights, pool = _make_stub_decoder_env(monkeypatch, draft_config=dspark_draft_cfg, has_draft=False)
    monkeypatch.setattr(decoder, "_is_dma_runtime", lambda r: r is not None)
    monkeypatch.setattr(decoder, "_is_roce_overlap_runtime", lambda r: False)
    monkeypatch.setattr(decoder.collectives, "_roce", lambda _r: False)
    monkeypatch.setattr(decoder, "row_shard_surfaces", lambda r: True)
    monkeypatch.setattr(decoder.PreparedReduceScatter, "fits", staticmethod(lambda *a, **kw: True))
    monkeypatch.setattr(decoder.PreparedGatherShards, "fits", staticmethod(lambda *a, **kw: True))
    monkeypatch.setattr(decoder.PreparedChunkedGatherShards, "fits", staticmethod(lambda *a, **kw: True))

    class _FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

    orig_layer_cls = decoder.PreparedLayer

    class _PipelinedFakeLayer(orig_layer_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cr_mlp_1 = SimpleNamespace(reduce=SimpleNamespace(plan=None))
            self.attention_hc = SimpleNamespace(plan=None)

    monkeypatch.setattr(decoder, "PreparedLayer", _PipelinedFakeLayer)

    storage = Scratch.allocate(2048, 8, 4, "cpu", candidate_tokens=128)
    runtime = SimpleNamespace(world_size=4, rank=0)

    # Multi-request wide packed shapes enable self.packing but keep row_shard_dma and row_shard_roce False.
    for batch, req_tokens in ((2, 1024), (4, 512), (8, 256)):
        meta = Metadata.allocate(2048, batch, 10, "cpu", max_query_tokens=req_tokens)
        dec = decoder.PreparedDecoder(
            weights, None, storage.rows(2048, batch), meta, pool, mode="prefill",
            runtime=runtime, vocabulary_runtime=None, coordinator=None, session=None,
            name=f"wide_b{batch}", workspace=_FakeArena(), examples={}, row_shard_prefill=True,
        )
        assert dec.packing is not None
        assert dec.row_shard_dma is False
        assert dec.row_shard_roce is False

    # Single-request solo 2048 still activates row_shard_dma.
    meta_solo = Metadata.allocate(2048, 1, 10, "cpu", max_query_tokens=2048)
    dec_solo = decoder.PreparedDecoder(
        weights, None, storage.rows(2048, 1), meta_solo, pool, mode="prefill",
        runtime=runtime, vocabulary_runtime=None, coordinator=None, session=None,
        name="solo_2048", workspace=_FakeArena(), examples={}, row_shard_prefill=True,
    )
    assert dec_solo.packing is not None
    assert dec_solo.row_shard_dma is True
    assert dec_solo.row_shard_roce is False


def test_decoder_suffix_capacity_and_auxiliary_spec_single_source_of_truth():
    from hyperflare_recipes.recipes.deepseek41.config import DFly2Config
    from hyperflare_recipes.recipes.deepseek41.decoder_prefill import decoder_suffix_capacity

    assert decoder_suffix_capacity(1, 128, 128) == 0
    assert decoder_suffix_capacity(1, 256, 256) == 128
    assert decoder_suffix_capacity(4, 128, 512) == 0
    assert decoder_suffix_capacity(2, 1024, 2048) == 256
    assert decoder_suffix_capacity(4, 512, 2048) == 512
    assert decoder_suffix_capacity(8, 256, 2048) == 1024

    assert decoder.decoder_auxiliary_spec(512, None) == ((512, 0), torch.bfloat16)
    assert decoder.decoder_auxiliary_spec(512, SimpleNamespace(target_layers=(24, 28, 32))) == (
        (512, 3 * 5120),
        torch.bfloat16,
    )
    dfly = DFly2Config(
        layers=4,
        block_size=6,
        noise_token=0,
        target_kv_layers=(2, 8, 14, 20),
        target_index_layers=(22, 26, 30, 34),
        index_topk=2048,
        experts=128,
        top_k=3,
        correction_intermediate=1024,
        mtp_fusion="concat",
        max_block_slots=6,
    )
    assert decoder.decoder_auxiliary_spec(512, dfly) == ((512, 4, 2048), torch.int32)


def test_packed_suffix_runtime_routes_sub_dma_256_to_collective_and_keeps_512_1024_on_dma(monkeypatch):
    from b12x.comm import pcie
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap

    class _FakeDma:
        pass

    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDma)
    dma = _FakeDma()
    roce_like = object()

    # Under PCIe DmaAllReduce on TP4/TP2/TP8:
    # (2, 1024, 2048) has a 256-row suffix (< 512 DMA cutoff) -> route to collective.
    # (4, 512, 2048) (512 rows) and (8, 256, 2048) (1024 rows) qualify for DMA -> stay on DMA.
    # (4, 128, 512) has no suffix packing (suffix_cap == 0) -> False.
    for world in (2, 4, 8):
        assert ds_bootstrap._packed_suffix_uses_collective(
            use_packed_prefill_collective=True,
            decoder_start=20,
            batch_rows=2,
            req_tokens=1024,
            packed_tokens=2048,
            prefill_collective=dma,
            world_size=world,
            stream_overlap=True,
        ) is True
        assert ds_bootstrap._packed_suffix_uses_collective(
            use_packed_prefill_collective=True,
            decoder_start=20,
            batch_rows=4,
            req_tokens=512,
            packed_tokens=2048,
            prefill_collective=dma,
            world_size=world,
            stream_overlap=True,
        ) is False
        assert ds_bootstrap._packed_suffix_uses_collective(
            use_packed_prefill_collective=True,
            decoder_start=20,
            batch_rows=8,
            req_tokens=256,
            packed_tokens=2048,
            prefill_collective=dma,
            world_size=world,
            stream_overlap=True,
        ) is False
        assert ds_bootstrap._packed_suffix_uses_collective(
            use_packed_prefill_collective=True,
            decoder_start=20,
            batch_rows=4,
            req_tokens=128,
            packed_tokens=512,
            prefill_collective=dma,
            world_size=world,
            stream_overlap=True,
        ) is False

    # Non-DMA prefill collective (e.g. RoCE) routes all packed suffixes to collective when active,
    # and disabled prefill_collective or decoder_start=None returns False.
    assert ds_bootstrap._packed_suffix_uses_collective(
        use_packed_prefill_collective=True,
        decoder_start=20,
        batch_rows=4,
        req_tokens=512,
        packed_tokens=2048,
        prefill_collective=roce_like,
        world_size=4,
        stream_overlap=True,
    ) is True
    assert ds_bootstrap._packed_suffix_uses_collective(
        use_packed_prefill_collective=False,
        decoder_start=20,
        batch_rows=2,
        req_tokens=1024,
        packed_tokens=2048,
        prefill_collective=dma,
        world_size=4,
        stream_overlap=True,
    ) is False
    assert ds_bootstrap._packed_suffix_uses_collective(
        use_packed_prefill_collective=True,
        decoder_start=None,
        batch_rows=2,
        req_tokens=1024,
        packed_tokens=2048,
        prefill_collective=dma,
        world_size=4,
        stream_overlap=True,
    ) is False
