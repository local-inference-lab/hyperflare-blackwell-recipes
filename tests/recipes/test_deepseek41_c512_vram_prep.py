# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import pytest
import torch

from ignition.components.capacity import MAX_CONCURRENCY

from hyperflare_recipes.recipes.deepseek41.bootstrap import _default_parameters
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, RECIPE


def test_deepseek41_recipe_concurrency_limit_and_zero_verification_rows():
    assert RECIPE.verification_rows == 0
    assert RECIPE.parameters.max_concurrency_limit == MAX_CONCURRENCY
    assert _default_parameters().max_concurrency_limit == MAX_CONCURRENCY
    if MAX_CONCURRENCY >= 128:
        params = DeepSeek41Parameters(
            dp_ep=True,
            max_concurrency_per_rank=128,
            max_concurrency_limit=MAX_CONCURRENCY,
        )
        assert params.max_concurrency == 128
        assert params.max_concurrency_per_rank is None


def test_zero_verification_rows_excludes_phantom_draft_state_rows_from_planning():
    from dataclasses import replace

    spec = RECIPE.parameters.speculation
    assert RECIPE.live_rows(32, spec) == 1 + 32
    assert replace(RECIPE, verification_rows=None).live_rows(32, spec) == 1 + 32 * (1 + spec.draft_tokens)
    if MAX_CONCURRENCY >= 128:
        assert RECIPE.live_rows(128, spec) == 1 + 128
        assert replace(RECIPE, verification_rows=None).live_rows(128, spec) == 1 + 128 * (1 + spec.draft_tokens)


def test_ring_commit_compact_offset_and_tiled_draft_slot_sharing_in_interpreter():
    script = """
import torch
import triton
import triton.language as tl
from hyperflare_recipes.components.ring_commit import _commit
from hyperflare_recipes.components.draft_sampling import _count_slot_sharing

# 1. Verify compact (STAGED_OFFSET=0) and full (STAGED_OFFSET=WINDOW) ring commits write identical bytes.
window, cap, rec, regions, batch = 8, 4, 16, 2, 3
full_staged = torch.randint(1, 250, (regions, batch, (window + cap) * rec), dtype=torch.uint8)
compact_staged = full_staged[:, :, window * rec:].contiguous()
offsets = torch.tensor([0, window * rec], dtype=torch.int64)
rows = torch.tensor([1, 0, 2], dtype=torch.int64)
starts = torch.tensor([6, 0, 3], dtype=torch.int64)
lengths = torch.tensor([4, 3, 2], dtype=torch.int32)
backing_full = torch.zeros((4, regions * window * rec), dtype=torch.uint8)
backing_compact = torch.zeros_like(backing_full)

grid = (min(cap, window), batch, regions)
_commit[grid](
    full_staged, backing_full, offsets, rows, starts, lengths,
    backing_full.stride(0), full_staged.stride(1), full_staged.stride(0),
    rows.stride(0), starts.stride(0), lengths.stride(0),
    WINDOW=window, RECORD=rec, BLOCK=16, STAGED_OFFSET=window,
)
_commit[grid](
    compact_staged, backing_compact, offsets, rows, starts, lengths,
    backing_compact.stride(0), compact_staged.stride(1), compact_staged.stride(0),
    rows.stride(0), starts.stride(0), lengths.stride(0),
    WINDOW=window, RECORD=rec, BLOCK=16, STAGED_OFFSET=0,
)
assert torch.equal(backing_full, backing_compact)
assert torch.all(backing_compact[0] == 0)
assert torch.equal(backing_compact[1, 6 * rec:8 * rec], compact_staged[0, 0, 0:2 * rec])
assert torch.equal(backing_compact[1, 0:2 * rec], compact_staged[0, 0, 2 * rec:4 * rec])

# 2. Verify 64-row tiled _count_slot_sharing across BATCH=128 matches reference semantics.
@triton.jit
def _probe(Slots, Generations, Generation, LiveRows, Out, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
    row = tl.program_id(0)
    live_rows = tl.load(LiveRows)
    slot = tl.load(Slots + row).to(tl.int64)
    tl.store(Out + row, _count_slot_sharing(Slots, Generations, Generation, live_rows, slot, CAPACITY, BATCH))

batch_size, capacity = 130, 256
slots = torch.arange(batch_size, dtype=torch.int32)
slots[70] = 5   # duplicate spanning tile boundary (tile 0 and tile 1)
slots[129] = 5  # past live_rows (ignored)
slots[64] = -1  # out-of-range slot (ignored)
generation = torch.ones(capacity, dtype=torch.int64) * 7
req_gen = torch.ones(batch_size, dtype=torch.int64) * 7
req_gen[10] = 6  # generation mismatch (ignored)
slots[10] = 2
live_rows = torch.tensor(129, dtype=torch.int32)
out = torch.empty(batch_size, dtype=torch.int32)
_probe[(batch_size,)](slots, req_gen, generation, live_rows, out, CAPACITY=capacity, BATCH=batch_size)
assert int(out[5]) == 2
assert int(out[70]) == 2
assert int(out[2]) == 1
assert int(out[12]) == 1
assert int(out[64]) == 0

# 3. Verify causal_prefix capacity lift (>64) and tiled markov/speculation duplicate checks.
from hyperflare_recipes.components import causal_prefix as cp_mod
from hyperflare_recipes.components.markov_sampling import _row_live
from hyperflare_recipes.components.speculation import _target_scores_finish

assert cp_mod.MAX_CAUSAL_PREFIX_CAPACITY == 512
b_cp, d_cp, cap_cp = 128, 3, 256
conf_cp = torch.full((b_cp, d_cp), 0.9, dtype=torch.float32)
slots_cp = torch.arange(b_cp, dtype=torch.int64)
sub_cp = torch.ones((b_cp,), dtype=torch.bool)
src_ok = torch.ones((b_cp,), dtype=torch.bool)
limits_cp = torch.full((b_cp,), d_cp + 1, dtype=torch.int32)
out_len = torch.zeros((b_cp,), dtype=torch.int32)
out_val = torch.zeros((b_cp,), dtype=torch.bool)
cp_mod._allocate[(1,)](
    conf_cp, slots_cp, sub_cp, src_ok, limits_cp, out_len, out_val,
    conf_cp.stride(0), conf_cp.stride(1),
    B=b_cp, D=d_cp, P=b_cp * 2, CAPACITY=cap_cp, BLOCK=b_cp,
)
assert bool(out_val.all()) and int(out_len.sum()) == b_cp * 2
slots_cp[120] = 3  # duplicate across >64 batch
cp_mod._allocate[(1,)](
    conf_cp, slots_cp, sub_cp, src_ok, limits_cp, out_len, out_val,
    conf_cp.stride(0), conf_cp.stride(1),
    B=b_cp, D=d_cp, P=b_cp * 2, CAPACITY=cap_cp, BLOCK=b_cp,
)
assert not bool(out_val.any()) and int(out_len.sum()) == 0

@triton.jit
def _probe_markov_live(Slots, Generations, LiveRows, Generation, Status, Out,
                       CAPACITY: tl.constexpr, BATCH: tl.constexpr, RUNNING: tl.constexpr):
    row = tl.program_id(0)
    tl.store(Out + row, _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING).to(tl.int32))

status = torch.full((capacity,), 1, dtype=torch.int32)
out_m = torch.empty(batch_size, dtype=torch.int32)
_probe_markov_live[(batch_size,)](slots, req_gen, live_rows, generation, status, out_m, CAPACITY=capacity, BATCH=batch_size, RUNNING=1)
assert int(out_m[5]) == 0 and int(out_m[70]) == 0 and int(out_m[12]) == 1 and int(out_m[129]) == 0

block_max = torch.zeros((batch_size, 1), dtype=torch.float32)
cands = torch.zeros((batch_size, 1), dtype=torch.int64)
top_k = torch.full((capacity,), 16, dtype=torch.int32)
params = torch.zeros((capacity, 6), dtype=torch.float32)
params[:, 1] = 1.0
gram_en = torch.zeros((capacity,), dtype=torch.int32)
max_out = torch.empty((batch_size,), dtype=torch.float32)
valid_out = torch.empty((batch_size,), dtype=torch.bool)
pk_out = torch.empty((batch_size,), dtype=torch.int32)
pp_out = torch.empty((batch_size,), dtype=torch.float32)
_target_scores_finish[(batch_size,)](
    block_max, cands, slots, req_gen, live_rows,
    generation, status, top_k, params, gram_en, slots, slots,
    max_out, valid_out, pk_out, pp_out, cands.stride(0),
    CAPACITY=capacity, BATCH=batch_size, WIDTH=1, V=64, PREFIX_OFFSET=0,
    MAX_PREFIX=0, HAS_3D_GRAMMAR=False, GRAMMAR_ROWS=0,
    HAS_PACKED_GRAMMAR=False, HAS_TOKEN_LIMITS=False,
    BLOCKS=1, BLOCK_COUNT=16, RUNNING_STATE=1,
)
assert not bool(valid_out[5]) and not bool(valid_out[70]) and bool(valid_out[12]) and not bool(valid_out[129])
"""
    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "."}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_prepare_rank_sizes_dspark_execution_rows_to_slots(monkeypatch, tmp_path):
    import contextlib
    from types import SimpleNamespace

    import hyperflare_recipes.components.model as model_mod
    import hyperflare_recipes.components.tiered_moe_offload as tiered_mod
    import hyperflare_recipes.recipes.deepseek41.bootstrap as bootstrap_mod
    import hyperflare_recipes.recipes.deepseek41.trellismx as trellismx_mod

    class _StopAfterPool(Exception):
        pass

    recorded = {}
    fake_snapshots = 1411
    fake_row_bytes = 3_043_840

    class _FakeCoreStorage:
        host_allocate = staticmethod(lambda *a, **kw: None)

        @staticmethod
        def transient(allow_pinned=True):
            return contextlib.nullcontext()

    fake_tiered = SimpleNamespace(
        packer=None,
        shares_resident_slabs=False,
        bind_weights=lambda *a, **kw: None,
    )
    fake_torch = SimpleNamespace(
        device=lambda *a, **kw: torch.device("cpu"),
        cuda=SimpleNamespace(set_device=lambda *a, **kw: None),
        zeros=lambda *a, **kw: torch.zeros(*a, **{**kw, "device": "cpu"}),
        int64=torch.int64,
        int32=torch.int32,
    )
    monkeypatch.setattr(bootstrap_mod, "torch", fake_torch)
    monkeypatch.setattr(
        bootstrap_mod,
        "inspect_indexed_checkpoint",
        lambda path: SimpleNamespace(metadata_path=tmp_path, snapshot=tmp_path),
    )
    monkeypatch.setattr(model_mod, "validate_max_position_embeddings", lambda *a, **kw: None)
    monkeypatch.setattr(trellismx_mod, "resolve_trellismx_source", lambda *a, **kw: None)
    monkeypatch.setattr(trellismx_mod, "trellismx_predictor_model_tag", lambda *a, **kw: None)
    monkeypatch.setattr(tiered_mod.TieredMoeAttachment, "configure", staticmethod(lambda *a, **kw: fake_tiered))
    monkeypatch.setattr(
        bootstrap_mod.ModelWeights,
        "load",
        staticmethod(lambda *a, **kw: SimpleNamespace(config=SimpleNamespace(), allocated_bytes=0)),
    )
    monkeypatch.setattr(bootstrap_mod, "release_unused", lambda: None)
    monkeypatch.setattr(bootstrap_mod.Tables, "prepare", staticmethod(lambda *a, **kw: None))
    monkeypatch.setattr(
        bootstrap_mod,
        "continuation_layout",
        lambda *a, **kw: SimpleNamespace(snapshot_capacity=lambda _budget: fake_snapshots, row_bytes=fake_row_bytes),
    )
    monkeypatch.setattr(bootstrap_mod, "page_bytes", lambda _cfg: 1 << 20)
    monkeypatch.setattr(bootstrap_mod, "virtual_device_memory", lambda *a, **kw: 96 << 30)

    def _capture_pool(cfg, rows, pages, device, **kwargs):
        recorded["rows"] = rows
        recorded["backed_slots"] = kwargs["backed_slots"]
        raise _StopAfterPool()

    monkeypatch.setattr(bootstrap_mod.ContinuationPool, "allocate", staticmethod(_capture_pool))

    config = SimpleNamespace(
        sm103=None,
        devices=(0, 1, 2, 3),
        lcm_shards=None,
        dp_ep=True,
        context=131072,
        tiered_moe_offload=SimpleNamespace(enabled=False),
        prefill_capacities=(4096,),
        row_shard_prefill=False,
        trellismx_source=None,
        kernel_cache=tmp_path,
        dspark=True,
        is_dfly2=False,
        draft_tokens=7,
        speculative_widths=(1, 8),
        expert_scale_compression="none",
        draft_head_quantization=None,
        markov_head_quantization=None,
        vocabulary_parallel_sampling=False,
        row_shard_attention=False,
        steering_sidecar=None,
        ep_expert_layout="interleaved",
        dp_ep_narrow_enabled=True,
        narrow_vocabulary_parallel_sampling=True,
        prefill_chunk_size=4096,
        decode_tokens=1024,
        snapshot_budget_bytes=4 << 30,
        request_capacity=128,
        kv_pages=None,
        tuning_replica=False,
        autotune_effort="default",
    )
    with pytest.raises(_StopAfterPool):
        bootstrap_mod.prepare_rank(tmp_path, config, rank=0, group=None, core_storage=_FakeCoreStorage())

    assert recorded["rows"] == fake_snapshots + 128 + 1
    assert recorded["backed_slots"] == 1 + 128 + 128


@pytest.mark.parametrize("compact_target", [False, True])
def test_parallel_draft_round_prepare_enables_consume_inputs_for_verification(monkeypatch, compact_target):
    from types import SimpleNamespace

    import hyperflare_recipes.components.parallel_draft as parallel_draft_mod
    import hyperflare_recipes.components.speculation as spec_mod

    batch, width, vocab = 4, 4, 32
    tokens = 6 if compact_target else batch * width
    captured = {}

    class _FakeDist:
        def __init__(self, *args, **kwargs):
            shape = (tokens, vocab) if compact_target else (batch, width, vocab)
            self.probabilities = torch.empty(shape, dtype=torch.float32)
            self.valid = torch.ones((batch, width), dtype=torch.bool)

        def prepare(self):
            pass

    class _FakeVerify:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
            self.output = SimpleNamespace()

        def prepare(self):
            pass

    class _FakeCommit:
        def __init__(self, *args, **kwargs):
            self.logprobs = None

        def prepare(self):
            pass

    class _FakeVpLogprobs:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(parallel_draft_mod, "PreparedSpeculativeDistributions", _FakeDist)
    monkeypatch.setattr(parallel_draft_mod, "PreparedStochasticVerification", _FakeVerify)
    monkeypatch.setattr(parallel_draft_mod, "prepare_sampling_broadcasts", lambda *a, **kw: None)
    monkeypatch.setattr(spec_mod, "PreparedSpeculativeCommit", _FakeCommit)
    monkeypatch.setattr(parallel_draft_mod, "PreparedSpeculativeCommit", _FakeCommit)
    if compact_target:
        import hyperflare_recipes.components.vocabulary_logprobs as vp_logprobs_mod

        monkeypatch.setattr(vp_logprobs_mod, "PreparedVocabularyParallelLogprobs", _FakeVpLogprobs)

    round_obj = parallel_draft_mod.PreparedParallelDraftRound.__new__(parallel_draft_mod.PreparedParallelDraftRound)
    round_obj.batch = batch
    round_obj.width = width
    round_obj.target_token_capacity = tokens
    round_obj.vocabulary_parallel = False
    round_obj.sparse_verification = False
    round_obj.proposal_only = False
    round_obj.generate_proposals = False
    round_obj.use_compact_target_logits = compact_target
    round_obj.packed_grammar_mask = False
    round_obj.selector = None
    round_obj.shortlisted_selector = None
    round_obj.markov = None
    round_obj.draft = None
    round_obj.context = None
    round_obj.full_proposal = None
    round_obj.operations = None
    round_obj.name = "test.round"
    round_obj.reported_verification_width = width
    round_obj.verification_dummy = None
    round_obj.probabilities = torch.empty((batch, width - 1, vocab), dtype=torch.float32)
    round_obj.drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    round_obj.valid = torch.ones((batch, width - 1), dtype=torch.bool)
    round_obj.candidates = torch.zeros((batch, width), dtype=torch.int64)
    round_obj.logits = torch.empty((batch, vocab), dtype=torch.float32)
    round_obj.seed = torch.zeros((batch,), dtype=torch.int64)
    round_obj.offset = torch.zeros((batch,), dtype=torch.int64)
    round_obj.base_offset = torch.zeros((batch,), dtype=torch.int64)
    round_obj.sampled = torch.zeros((batch,), dtype=torch.int64)
    round_obj.metadata = SimpleNamespace(
        requests=torch.zeros((tokens,), dtype=torch.int64),
        query_start_loc=torch.zeros((batch + 1,), dtype=torch.int32),
        sample_indices=torch.zeros((batch * width,), dtype=torch.int64),
        lengths=torch.zeros((batch,), dtype=torch.int32),
    )
    round_obj.decoder = SimpleNamespace(
        compact_logits=compact_target,
        local_logits=torch.empty((tokens, vocab), dtype=torch.float32) if compact_target else None,
        scratch=SimpleNamespace(logits=torch.empty((batch * width, vocab), dtype=torch.float32)),
        prepare=lambda: None,
        release_outputs=lambda: None,
    )
    round_obj.owner = SimpleNamespace(
        requests=SimpleNamespace(histogram=torch.zeros((1,), dtype=torch.int32), vocab_size=vocab),
        inputs=SimpleNamespace(
            row_slot_ids=torch.arange(batch, dtype=torch.int32),
            row_generations=torch.ones((batch,), dtype=torch.int64),
            live_rows=torch.tensor([batch], dtype=torch.int32),
            query_lengths=torch.full((batch,), width, dtype=torch.int32),
        ),
        weights=SimpleNamespace(draft=None, shard=SimpleNamespace(rank=0, world_size=1)),
        rng=SimpleNamespace(),
        completion=SimpleNamespace(),
        frame=torch.zeros((1,), dtype=torch.int32),
        sequence=torch.zeros((1,), dtype=torch.int64),
        session=None,
        collectives={"coordinator": None},
        markov_runtime=None,
        block_proposal_broadcast=False,
    )
    round_obj._release_examples = lambda: None

    round_obj.prepare()
    assert captured["consume_inputs"] is True

    layout = spec_mod.PreparedStochasticVerification.scratch_layout(
        batch, width, vocab, consume_inputs=True
    )
    assert "safe_draft_probs" not in layout
    assert "safe_target_probs" not in layout
