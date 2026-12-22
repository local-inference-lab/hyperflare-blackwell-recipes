# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and CUDA execution tests for Mistral 5 terminal_prefill splitting."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import prefill_variants
from hyperflare_recipes.recipes.mistral5 import bootstrap as bmod
from hyperflare_recipes.recipes.mistral5 import contract
from hyperflare_recipes.recipes.mistral5 import decoder as dmod
from hyperflare_recipes.recipes.mistral5.bootstrap import (
    BatchInputs,
    PreparationConfig,
    _Mistral5Batch,
    _PreparedMTPPrefill,
    _PreparedTextGeneration,
    _terminal_prefill_capacities,
)
from hyperflare_recipes.recipes.mistral5.decoder import (
    Mistral5Metadata,
    PreparedMistral5Decoder,
    _expand_embedding_kernel,
    _gather_rows_bf16_kernel,
    _num_warps_for_block,
)
from hyperflare_recipes.recipes.mistral5.frontend import VOCABULARY
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS
from ignition.components.capacity import serving_modes
from ignition.components.completion import (
    CompletionOutputs,
    EMITTED_COUNT_FIELD,
    TOKEN_FIELD,
    VECTOR_TOKENS_FIELD,
)
from ignition.components.sampling import (
    ERROR,
    RUNNING,
    DeviceRequestState,
    RequestAdmission,
)
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda", 0)


def test_terminal_prefill_capacities_and_variants_cpu() -> None:
    """Only prefill capacities above 256 split into non-terminal and terminal_prefill graphs."""
    caps = (256, 512, 1024, 2048, 3072, 4096)
    split = _terminal_prefill_capacities(caps, has_terminal_op=True)
    assert split == (512, 1024, 2048, 3072, 4096)
    assert _terminal_prefill_capacities(caps, has_terminal_op=False) == ()
    assert _terminal_prefill_capacities((256,), has_terminal_op=True) == ()

    terminal_set = frozenset(split)
    assert prefill_variants("prefill", 256, terminal_set) == (("prefill", True),)
    for cap in (512, 1024, 2048, 3072, 4096):
        assert prefill_variants("prefill", cap, terminal_set) == (
            ("prefill", False),
            ("terminal_prefill", True),
        )


def test_decoder_forward_embeddings_compute_logits_preserves_selected_hidden_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compute_logits=False still gathers selected_hidden before eliding lm_head."""
    tokens, dim, vocab = 8, 16, 32
    final_hidden = torch.arange(tokens * dim, dtype=torch.bfloat16).reshape(tokens, dim)
    selected_hidden = torch.full((1, dim), -99.0, dtype=torch.bfloat16)
    logit_row_indices = torch.tensor([5], dtype=torch.int64)

    launched: list[str] = []

    def _fake_launch(kernel, compiled, args, grid, **options):
        del compiled, grid, options
        launched.append(kernel.__name__)
        if kernel is _gather_rows_bf16_kernel:
            src, idx, dst = args
            dst.copy_(src.index_select(0, idx.long()))

    monkeypatch.setattr(dmod, "launch_triton", _fake_launch)

    lm_head_calls: list[torch.Tensor] = []

    def _fake_lm_head(inp: torch.Tensor) -> torch.Tensor:
        lm_head_calls.append(inp.clone())
        return torch.ones((inp.shape[0], vocab), dtype=torch.float32)

    dec = object.__new__(PreparedMistral5Decoder)
    dec.metadata = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int32),
        logit_row_indices=logit_row_indices,
        steering_scale=None,
    )
    dec.gdp_records = None
    dec.scratch = SimpleNamespace(
        streams=torch.zeros((tokens, 3, dim), dtype=torch.bfloat16),
        mixer_in=final_hidden,
        mixer_mx=None,
        shortcut_in=torch.zeros((tokens, dim), dtype=torch.bfloat16),
        final_hidden=final_hidden,
        selected_hidden=selected_hidden,
    )
    dec._expand_compiled = object()
    dec._expand_grid = (tokens, 1, 1)
    dec._expand_options = {}
    dec._gather_compiled = object()
    dec._gather_grid = (1, 1, 1)
    dec._gather_options = {}
    dec._first_emit_mixer_mxfp8 = False
    dec._first_has_shortcut = False
    dec.entry_read = lambda streams, **kw: (streams, (final_hidden, None), None)
    dec.blocks = ()
    dec.lm_head = _fake_lm_head
    dec.embedding = lambda: torch.zeros((tokens, dim), dtype=torch.bfloat16)

    # Non-terminal path: selected_hidden is gathered, lm_head is skipped.
    embed_out = torch.zeros((tokens, dim), dtype=torch.bfloat16)
    logits, hidden = dec.forward_embeddings(embed_out, compute_logits=False)
    assert logits is None
    assert hidden is final_hidden
    assert lm_head_calls == []
    assert torch.equal(selected_hidden[0], final_hidden[5])
    assert "_gather_rows_bf16_kernel" in launched

    # __call__ forwards compute_logits=False as well.
    selected_hidden.fill_(-1.0)
    logits_call, hidden_call = dec(compute_logits=False)
    assert logits_call is None
    assert hidden_call is final_hidden
    assert lm_head_calls == []
    assert torch.equal(selected_hidden[0], final_hidden[5])

    # Terminal path: selected_hidden is gathered and passed to lm_head.
    selected_hidden.fill_(-2.0)
    logits_t, hidden_t = dec.forward_embeddings(embed_out, compute_logits=True)
    assert logits_t is not None and logits_t.shape == (1, vocab)
    assert hidden_t is final_hidden
    assert len(lm_head_calls) == 1
    assert torch.equal(lm_head_calls[0][0], final_hidden[5])

    # Default compute_logits=None preserves self.lm_head is not None behavior.
    logits_d, _ = dec.forward_embeddings(embed_out)
    assert logits_d is not None and len(lm_head_calls) == 2

    # When prepared without lm_head: compute_logits=None/False still gathers; True raises.
    dec.lm_head = None
    selected_hidden.fill_(-3.0)
    logits_none, _ = dec.forward_embeddings(embed_out)
    assert logits_none is None
    assert torch.equal(selected_hidden[0], final_hidden[5])
    with pytest.raises(ValueError, match="lm_head"):
        dec.forward_embeddings(embed_out, compute_logits=True)

    # When logit_row_indices is None: compute_logits=False skips both gather and lm_head.
    dec.lm_head = _fake_lm_head
    dec.metadata.logit_row_indices = None
    launched.clear()
    lm_head_calls.clear()
    logits_no_idx, _ = dec.forward_embeddings(embed_out, compute_logits=False)
    assert logits_no_idx is None
    assert lm_head_calls == []
    assert "_gather_rows_bf16_kernel" not in launched
    logits_full, _ = dec.forward_embeddings(embed_out, compute_logits=True)
    assert logits_full is not None and logits_full.shape == (tokens, vocab)
    assert len(lm_head_calls) == 1


def test_prepared_text_generation_non_terminal_vs_terminal_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_PreparedTextGeneration(sample=False) uses PreparedCompletion, preserves save_hidden, and skips sampling/grammar."""
    events: list[tuple] = []

    class _FakeAllReduce:
        def __init__(self, src, dst, *, runtime, coordinator, session, name):
            del src, dst, runtime, coordinator, session
            events.append(("all_reduce_init", name))

        def functional(self, *, session):
            del session
            return self

        def __call__(self, tensor):
            return tensor

    class _FakeSampling:
        def __init__(self, logits, requests, slots, gens, live, completion, frame, seq, *, sample_enabled, grammar_delivery):
            del logits, requests, slots, gens, live, completion, frame, seq, sample_enabled
            events.append(("sampling_init", grammar_delivery))

        def prepare(self):
            events.append(("sampling_prepare",))

        def functional(self, *, session):
            del session
            events.append(("sampling_functional",))
            return self

        def run(self, logits):
            events.append(("sampling_run", tuple(logits.shape)))

    class _FakeCompletion:
        def __init__(self, requests, slots, gens, live, completion, frame, seq):
            del requests, slots, gens, live, completion, frame, seq
            events.append(("completion_init",))

        def prepare(self):
            events.append(("completion_prepare",))

        def __call__(self):
            events.append(("completion_call",))

    def _fake_broadcast(sampling, *, runtime, session, coordinator, name):
        del sampling, runtime, session, coordinator
        events.append(("broadcast_prepare", name))

    def _fake_save_hidden(src, dst, indices, active):
        events.append(("save_hidden", tuple(src.shape), indices.tolist(), active.tolist()))
        if int(active[0].item()):
            dst[int(indices[0].item())].copy_(src[0])

    def _fake_publish_grammar(*args, **kwargs):
        del args, kwargs
        events.append(("publish_grammar",))

    monkeypatch.setattr(bmod, "PreparedAllReduce", _FakeAllReduce)
    monkeypatch.setattr(bmod, "PreparedSampling", _FakeSampling)
    monkeypatch.setattr(bmod, "PreparedCompletion", _FakeCompletion)
    monkeypatch.setattr(bmod, "prepare_sampling_broadcast", _fake_broadcast)
    monkeypatch.setattr(bmod, "save_hidden", _fake_save_hidden)
    monkeypatch.setattr(bmod, "publish_single_token_grammar_proposals", _fake_publish_grammar)
    monkeypatch.setattr(bmod, "resolve_grammar_delivery", lambda reqs, gd: gd)

    dim, vocab, tokens, cap = 16, 32, 4, 4
    selected_hidden = torch.arange(dim, dtype=torch.bfloat16).reshape(1, dim) + 1.0
    final_hidden = torch.zeros((tokens, dim), dtype=torch.bfloat16)
    final_hidden[-1].copy_(selected_hidden[0])
    logits_buf = torch.zeros((1, vocab), dtype=torch.float32)

    class _FakeDecoder:
        def __init__(self):
            self.config = SimpleNamespace(dim=dim)
            self.scratch = SimpleNamespace(selected_hidden=selected_hidden, logits=logits_buf)
            self.compute_logits_args: list[bool | None] = []

        def embedding(self):
            return torch.zeros((tokens, dim), dtype=torch.bfloat16)

        def forward_embeddings(self, embed_out, *, compute_logits=None):
            del embed_out
            self.compute_logits_args.append(compute_logits)
            return (logits_buf if compute_logits else None), final_hidden

    class _FakeBatch:
        def __init__(self):
            self.rows = 1
            self.tokens = tokens
            self.capacity = cap
            self.requests = SimpleNamespace(generation=torch.zeros(cap, dtype=torch.int64))
            self.inputs = SimpleNamespace(
                row_slot_ids=torch.tensor([0, -1, -1, -1], dtype=torch.int32),
                row_generations=torch.tensor([1, 0, 0, 0], dtype=torch.int64),
                live_rows=torch.tensor([1], dtype=torch.int32),
                sample_enabled=torch.tensor([1, 0, 0, 0], dtype=torch.int32),
            )
            self.metadata = SimpleNamespace(
                gdp=SimpleNamespace(final_state_indices=torch.tensor([2], dtype=torch.int64))
            )

        def validate(self, *, draft_tables=None):
            del draft_tables
            return torch.zeros((1, 8), dtype=torch.bfloat16), torch.tensor([True])

        def begin(self, totals, present):
            del totals, present
            return (
                torch.tensor([True]),
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([0], dtype=torch.int64),
            )

        def finish(self):
            events.append(("batch_finish",))

    pool = SimpleNamespace(last_hidden=torch.zeros((4, dim), dtype=torch.bfloat16))
    decoder = _FakeDecoder()
    batch = _FakeBatch()
    fake_gd = object()

    # Non-terminal (sample=False): PreparedCompletion, no sampling/broadcast/grammar, save_hidden runs.
    gen_nt = _PreparedTextGeneration(
        decoder,
        batch,
        pool,
        completion=object(),
        frame=torch.zeros(1, dtype=torch.int32),
        sequence=torch.zeros(1, dtype=torch.int64),
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="prefill512.gen",
        grammar_delivery=fake_gd,
        sample=False,
    )
    assert gen_nt.sample is False
    assert gen_nt.sampling is None
    assert gen_nt.completion_recorder is not None
    assert gen_nt.grammar_delivery is None
    assert ("completion_init",) in events
    assert ("completion_prepare",) in events
    assert not any(ev[0] in ("sampling_init", "broadcast_prepare") for ev in events)

    events.clear()
    hid_nt, active_nt, starts_nt, slots_nt = gen_nt.forward()
    assert hid_nt is final_hidden
    assert active_nt.tolist() == [True]
    assert starts_nt.tolist() == [0]
    assert slots_nt.tolist() == [0]
    assert decoder.compute_logits_args == [False]
    assert torch.equal(pool.last_hidden[2], selected_hidden[0])
    assert events == [
        ("save_hidden", (1, dim), [2], [1]),
        ("batch_finish",),
        ("completion_call",),
    ]

    # Terminal (sample=True): PreparedSampling + broadcast + grammar + sampling.run, no completion_call.
    events.clear()
    decoder.compute_logits_args.clear()
    gen_t = _PreparedTextGeneration(
        decoder,
        batch,
        pool,
        completion=object(),
        frame=torch.zeros(1, dtype=torch.int32),
        sequence=torch.zeros(1, dtype=torch.int64),
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="terminal_prefill512.gen",
        grammar_delivery=fake_gd,
        sample=True,
    )
    assert gen_t.sample is True
    assert gen_t.sampling is not None
    assert gen_t.completion_recorder is None
    assert ("sampling_init", fake_gd) in events
    assert ("broadcast_prepare", "terminal_prefill512.gen.sampling") in events
    assert not any(ev[0] == "completion_init" for ev in events)

    events.clear()
    gen_t.forward()
    assert decoder.compute_logits_args == [True]
    assert events == [
        ("save_hidden", (1, dim), [2], [1]),
        ("batch_finish",),
        ("publish_grammar",),
        ("sampling_run", (1, vocab)),
    ]


def test_mtp_prefill_non_terminal_to_terminal_lag1_hidden_handoff_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-terminal chunk saves pool.last_hidden so next chunk's _PreparedMTPPrefill absorbs exact lag-1 pair."""
    dim, tokens = 8, 4
    pool_last_hidden = torch.zeros((4, dim), dtype=torch.bfloat16)

    def _cpu_gather_rows(src, row_indices, dst):
        dst.copy_(src.index_select(0, row_indices.long()))

    monkeypatch.setattr(bmod, "gather_rows", _cpu_gather_rows)

    chunk0_tokens = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
    chunk1_tokens = torch.tensor([14, 15, 16, 17], dtype=torch.int64)
    chunk0_hidden = (torch.arange(tokens * dim, dtype=torch.bfloat16).reshape(tokens, dim) + 1.0)
    chunk1_hidden = (torch.arange(tokens * dim, dtype=torch.bfloat16).reshape(tokens, dim) + 100.0)

    state_row = 2
    batch = SimpleNamespace(
        tokens=tokens,
        capacity=4,
        requests=SimpleNamespace(generation=torch.zeros(4, dtype=torch.int64)),
        inputs=SimpleNamespace(
            row_slot_ids=torch.tensor([1, -1, -1, -1], dtype=torch.int32),
            request_state_rows=torch.tensor([[0], [state_row], [0], [0]], dtype=torch.int64),
        ),
        metadata=SimpleNamespace(gdp=SimpleNamespace(num_tokens=torch.tensor([tokens], dtype=torch.int32))),
        token_ids_i64=chunk0_tokens.clone(),
    )
    absorbed: list[tuple[torch.Tensor, torch.Tensor, int, int]] = []

    class _FakeMTP:
        is_local = False

        def absorb_batch(self, shifted_tokens, shifted_hidden, *, start_positions, counts, page_tables):
            del page_tables
            absorbed.append(
                (
                    shifted_tokens[0].clone(),
                    shifted_hidden[0].clone(),
                    int(start_positions[0].item()),
                    int(counts[0].item()),
                )
            )

    pool = SimpleNamespace(last_hidden=pool_last_hidden)
    draft_tables = torch.zeros((4, 2), dtype=torch.int32)
    mtp = _FakeMTP()

    def _make_gen(chunk_hidden: torch.Tensor, *, start_pos: int, active_flag: bool):
        def _forward(*, draft_tables=None):
            del draft_tables
            if active_flag:
                pool.last_hidden[state_row].copy_(chunk_hidden[-1])
            return (
                chunk_hidden,
                torch.tensor([active_flag]),
                torch.tensor([start_pos], dtype=torch.int64),
                torch.tensor([1], dtype=torch.int64),
            )

        return SimpleNamespace(
            batch=batch,
            pool=pool,
            decoder=SimpleNamespace(config=SimpleNamespace(dim=dim)),
            forward=_forward,
        )

    # Chunk 0 (non-terminal): before=0 skips token 0, absorbs (11,12,13) with chunk0_hidden[0..2],
    # and saves chunk0_hidden[3] into pool.last_hidden[state_row].
    mtp_chunk0 = _PreparedMTPPrefill(_make_gen(chunk0_hidden, start_pos=0, active_flag=True), mtp, draft_tables)
    mtp_chunk0()
    assert len(absorbed) == 1
    tok0, hid0, start0, count0 = absorbed[0]
    assert (start0, count0) == (0, 3)
    assert tok0[:3].tolist() == [11, 12, 13]
    assert torch.equal(hid0[:3], chunk0_hidden[:3])
    assert torch.equal(pool.last_hidden[state_row], chunk0_hidden[3])

    # Chunk 1 (terminal): before=4 reads chunk0_hidden[3] from pool.last_hidden and pairs it with token 14.
    batch.token_ids_i64.copy_(chunk1_tokens)
    mtp_chunk1 = _PreparedMTPPrefill(_make_gen(chunk1_hidden, start_pos=4, active_flag=True), mtp, draft_tables)
    mtp_chunk1()
    assert len(absorbed) == 2
    tok1, hid1, start1, count1 = absorbed[1]
    assert (start1, count1) == (3, 4)
    assert tok1.tolist() == [14, 15, 16, 17]
    assert torch.equal(hid1[0], chunk0_hidden[3])
    assert torch.equal(hid1[1:], chunk1_hidden[:3])

    # Inactive chunk must absorb 0 tokens and leave pool.last_hidden untouched.
    saved_before = pool.last_hidden[state_row].clone()
    mtp_inactive = _PreparedMTPPrefill(_make_gen(chunk0_hidden, start_pos=8, active_flag=False), mtp, draft_tables)
    mtp_inactive()
    assert absorbed[-1][3] == 0
    assert torch.equal(pool.last_hidden[state_row], saved_before)


@pytest.mark.parametrize("include_vision", [True, False])
@pytest.mark.parametrize("include_mtp", [True, False])
@pytest.mark.parametrize("steering", [False, True])
def test_terminal_prefill_contract_bindings_cpu(
    include_vision: bool,
    include_mtp: bool,
    steering: bool,
) -> None:
    """ModelContract binds both PREFILL and TERMINAL_PREFILL ops for capacities above 256 while keeping prefill256 unsliced."""
    cfg = PreparationConfig()
    terminal_caps = frozenset(_terminal_prefill_capacities(cfg.prefill_capacities, has_terminal_op=True))
    assert 256 not in terminal_caps
    assert terminal_caps == frozenset(cap for cap in cfg.prefill_capacities if cap > 256)
    assert {512, 1024, 2048, 3072, 4096} <= terminal_caps

    slots = cfg.request_capacity
    blocks = 4
    pages = 8
    steer_field = ("steering_scales",) if steering else ()
    base_prefill = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        *steer_field,
    )
    buffers: dict[str, torch.Tensor] = {
        "request_state_rows": torch.zeros((slots, 8), dtype=torch.int64),
        "row_slot_ids": torch.full((slots,), -1, dtype=torch.int32),
        "row_generations": torch.zeros(slots, dtype=torch.int64),
        "live_rows": torch.zeros(1, dtype=torch.int32),
        "query_lengths": torch.zeros(slots, dtype=torch.int32),
        "token_ids": torch.zeros(cfg.prefill_chunk_size, dtype=torch.int64),
        "page_tables": torch.full((slots, blocks), -1, dtype=torch.int32),
        "sample_enabled": torch.zeros(slots, dtype=torch.int32),
        "sampling_grammar_mask": torch.full((slots, (VOCABULARY + 31) // 32), -1, dtype=torch.int32),
        "state_pool": torch.zeros((slots + 2, 1024), dtype=torch.uint8),
        "request_pending_token": torch.full((slots,), -1, dtype=torch.int64),
    }
    if steering:
        buffers["steering_scales"] = torch.zeros(slots, dtype=torch.float32)
    if include_mtp:
        buffers["draft_page_tables"] = torch.full((slots, blocks), -1, dtype=torch.int32)
    if include_vision:
        buffers["vision_token_indices"] = torch.full((cfg.prefill_chunk_size,), -1, dtype=torch.int32)
        buffers["vision_feature_slot"] = torch.full((1,), -1, dtype=torch.int32)

    signatures: dict[str, GraphSignature] = {}
    for enabled in serving_modes(include_mtp, False):
        suffix = "-no-mtp" if include_mtp and not enabled else ""
        for cap in cfg.prefill_capacities:
            fields = list(base_prefill)
            if enabled:
                fields.append("draft_page_tables")
            if include_vision:
                fields.extend(("vision_token_indices", "vision_feature_slot"))
            for graph_kind, _ in prefill_variants("prefill", cap, terminal_caps):
                signatures[f"{graph_kind}{cap}{suffix}"] = GraphSignature(
                    graph_kind, 1, cap, tuple(fields), speculation_enabled=enabled
                )

    assert "prefill256" in signatures and "terminal_prefill256" not in signatures
    for cap in terminal_caps:
        assert signatures[f"prefill{cap}"].kind == "prefill"
        assert signatures[f"terminal_prefill{cap}"].kind == "terminal_prefill"
        if include_mtp:
            assert signatures[f"prefill{cap}-no-mtp"].kind == "prefill"
            assert signatures[f"terminal_prefill{cap}-no-mtp"].kind == "terminal_prefill"

    fake_layout = SimpleNamespace(
        row_bytes=1024,
        region=lambda name: SimpleNamespace(offset=0, nbytes=8, dtype=torch.int64, shape=(1,)),
        regions=(),
    )
    fake_pool = SimpleNamespace(
        layout=fake_layout,
        backing=buffers["state_pool"],
        pages={"block0.key": torch.zeros((pages, 64), dtype=torch.uint8)},
        config=None,
    )
    model_contract = contract.prepare(
        signatures,
        buffers,
        fake_pool,
        include_vision=include_vision,
        draft_lag=1 if include_mtp else None,
        page_tokens=PAGE_TOKENS,
        steering=steering,
    )
    ops_by_name = {entry["graph"]: entry["kind"] for entry in model_contract["graphs"]}
    assert ops_by_name["prefill256"] == p.PREFILL
    assert ops_by_name["prefill4096"] == p.PREFILL
    assert ops_by_name["terminal_prefill4096"] == p.TERMINAL_PREFILL
    for entry in model_contract["graphs"]:
        if entry["graph"].startswith("terminal_prefill"):
            bound_buffers = {inp["buffer"] for inp in entry["inputs"]}
            assert {"token_ids", "query_lengths", "page_tables", "sample_enabled"} <= bound_buffers
            assert ("steering_scales" in bound_buffers) == steering
            assert ("vision_token_indices" in bound_buffers) == include_vision


def test_terminal_prefill_non_terminal_vs_terminal_and_cudagraph_cuda() -> None:
    """Real CUDA _PreparedTextGeneration non-terminal vs terminal parity, NaN-poisoned logits isolation, and 0-alloc CUDAGraph."""
    from b12x.preparation import PreparationSession
    import triton
    from ignition.preparation.triton import prepare_triton

    device = _require_cuda()
    vocab, dim, tokens, cap, blocks = 4096, 256, 64, 4, 4
    state_rows = 4
    slot, state_row, epoch = 1, 2, 7

    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=cap)
    inputs = BatchInputs.allocate(tokens, blocks, device, capacity=cap)
    completion = CompletionOutputs.allocate((2, cap, VECTOR_TOKENS_FIELD + 1), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.tensor([11], dtype=torch.int64, device=device)
    pages_cap = torch.tensor([16], dtype=torch.int64, device=device)

    meta = Mistral5Metadata.allocate(
        tokens,
        1,
        blocks,
        device,
        shared_page_table=True,
        logit_rows=1,
    )
    pool = SimpleNamespace(last_hidden=torch.zeros((state_rows, dim), dtype=torch.bfloat16, device=device))

    streams = torch.zeros((tokens, 3, dim), dtype=torch.bfloat16, device=device)
    final_hidden = torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device)
    selected_hidden = torch.zeros((1, dim), dtype=torch.bfloat16, device=device)
    logits_buf = torch.full((1, vocab), float("nan"), dtype=torch.float32, device=device)
    lm_head_weight = torch.zeros((vocab, dim), dtype=torch.bfloat16, device=device)
    target_token = 1234
    lm_head_weight[target_token] = 4.0

    expand_block = triton.next_power_of_2(dim)
    expand_grid = (tokens, 1, 1)
    expand_options = dict(
        HIDDEN_SIZE=dim,
        NUM_STREAMS=3,
        BLOCK_SIZE=expand_block,
        num_warps=_num_warps_for_block(expand_block, tokens),
    )
    expand_compiled = prepare_triton(
        _expand_embedding_kernel,
        (final_hidden, streams, int(final_hidden.stride(0)), int(streams.stride(0)), int(streams.stride(1))),
        expand_grid,
        **expand_options,
    ).compiled

    gather_block = triton.next_power_of_2(dim)
    gather_grid = (1, 1, 1)
    gather_options = dict(
        src_row_stride=int(final_hidden.stride(0)),
        dst_row_stride=int(selected_hidden.stride(0)),
        SRC_ROWS=tokens,
        HIDDEN=dim,
        BLOCK=gather_block,
        num_warps=_num_warps_for_block(gather_block),
    )
    gather_compiled = prepare_triton(
        _gather_rows_bf16_kernel,
        (final_hidden, meta.logit_row_indices, selected_hidden),
        gather_grid,
        **gather_options,
    ).compiled

    lm_head_calls = 0

    def _run_lm_head(inp: torch.Tensor) -> torch.Tensor:
        nonlocal lm_head_calls
        lm_head_calls += 1
        torch.matmul(inp.float(), lm_head_weight.float().T, out=logits_buf)
        return logits_buf

    # Run the unmodified PreparedMistral5Decoder.forward_embeddings on CUDA with real expand + gather kernels.
    decoder = object.__new__(PreparedMistral5Decoder)
    decoder.config = SimpleNamespace(dim=dim)
    decoder.metadata = meta
    decoder.gdp_records = None
    decoder.scratch = SimpleNamespace(
        streams=streams,
        mixer_in=final_hidden,
        mixer_mx=None,
        shortcut_in=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
        final_hidden=final_hidden,
        selected_hidden=selected_hidden,
        logits=logits_buf,
    )
    decoder._expand_compiled = expand_compiled
    decoder._expand_grid = expand_grid
    decoder._expand_options = expand_options
    decoder._gather_compiled = gather_compiled
    decoder._gather_grid = gather_grid
    decoder._gather_options = gather_options
    decoder._first_emit_mixer_mxfp8 = False
    decoder._first_has_shortcut = False
    decoder.entry_read = lambda s, **kw: (s, (final_hidden, None), None)
    decoder.blocks = ()
    decoder.lm_head = _run_lm_head
    decoder.embedding = lambda: final_hidden

    batch = _Mistral5Batch(
        inputs,
        requests,
        meta,
        mode="prefill",
        shard=TensorParallelShard(0, 1),
        pages=pages_cap,
    )

    with PreparationSession(device=device, autotune=False) as session:
        gen_non_terminal = _PreparedTextGeneration(
            decoder,
            batch,
            pool,
            completion,
            frame,
            sequence,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="prefill64.gen",
            sample=False,
        )
        gen_terminal = _PreparedTextGeneration(
            decoder,
            batch,
            pool,
            completion,
            frame,
            sequence,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="terminal_prefill64.gen",
            sample=True,
        )
        session.freeze()

        prompt_chunk0 = list(range(10, 42))
        prompt_chunk1 = list(range(42, 58))
        requests.admit(
            slot,
            RequestAdmission(generation=epoch, seed=42, max_new_tokens=8, temperature=1.0, top_k=1, top_p=1.0),
            prompt_chunk0 + prompt_chunk1,
            consumed_tokens=0,
        )
        inputs.request_state_rows[slot, 0] = state_row
        inputs.row_slot_ids[0] = slot
        inputs.row_generations[0] = epoch
        inputs.live_rows[0] = 1
        inputs.page_tables[slot, 0] = 0
        inputs.page_tables[slot, 1] = 1

        # 1) Non-terminal chunk 0 (32 tokens) captured & replayed in a CUDAGraph with NaN-poisoned logits.
        chunk0_expected_last = torch.full((dim,), 1.5, dtype=torch.bfloat16, device=device)
        final_hidden.zero_()
        final_hidden[31].copy_(chunk0_expected_last)
        inputs.query_lengths[0] = 32
        inputs.token_ids[:32].copy_(torch.tensor(prompt_chunk0, dtype=torch.int64, device=device))
        inputs.sample_enabled[0] = 0
        logits_buf.fill_(float("nan"))

        # Warmup once on an inactive submission, then capture and replay the real chunk 0.
        inputs.live_rows[0] = 0
        gen_non_terminal()
        torch.cuda.synchronize()
        assert lm_head_calls == 0

        graph_nt = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph_nt):
            gen_non_terminal()
        assert lm_head_calls == 0

        inputs.live_rows[0] = 1
        frame[0] = 0
        sequence[0] = 101
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph_nt.replay()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]

        assert alloc_after == alloc_before
        assert lm_head_calls == 0
        assert torch.isnan(logits_buf).all()
        assert torch.equal(pool.last_hidden[state_row], chunk0_expected_last)
        assert int(requests.consumed_tokens[slot].item()) == 32
        assert int(requests.status[slot].item()) == RUNNING
        assert int(completion.records[0, slot, EMITTED_COUNT_FIELD].item()) == 0
        assert int(completion.records[0, slot, TOKEN_FIELD].item()) == -1

        # 2) Terminal chunk 1 (16 tokens) runs lm_head + sampling and emits target_token.
        chunk1_expected_last = torch.full((dim,), 0.75, dtype=torch.bfloat16, device=device)
        final_hidden.zero_()
        final_hidden[15].copy_(chunk1_expected_last)
        inputs.query_lengths[0] = 16
        inputs.token_ids[:16].copy_(torch.tensor(prompt_chunk1, dtype=torch.int64, device=device))
        inputs.sample_enabled[0] = 1
        frame[0] = 1
        sequence[0] = 102

        gen_terminal()
        torch.cuda.synchronize()

        assert lm_head_calls == 1
        assert torch.equal(pool.last_hidden[state_row], chunk1_expected_last)
        assert int(requests.consumed_tokens[slot].item()) == 48
        assert int(completion.records[1, slot, EMITTED_COUNT_FIELD].item()) == 1
        assert int(completion.records[1, slot, TOKEN_FIELD].item()) == target_token
        assert int(completion.records[1, slot, VECTOR_TOKENS_FIELD].item()) == target_token

        # 3) Non-terminal validation error (invalid token ID) marks ERROR without clobbering pool.last_hidden.
        requests.pending_token[slot] = -1
        inputs.query_lengths[0] = 4
        inputs.token_ids[0] = vocab + 5
        inputs.sample_enabled[0] = 0
        frame[0] = 0
        sequence[0] = 103
        graph_nt.replay()
        torch.cuda.synchronize()

        assert lm_head_calls == 1
        assert int(requests.status[slot].item()) == ERROR
        assert int(requests.consumed_tokens[slot].item()) == 48
        assert torch.equal(pool.last_hidden[state_row], chunk1_expected_last)
        assert int(completion.records[0, slot, EMITTED_COUNT_FIELD].item()) == 0
