# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity tests for fused QSA Q/K RMSNorm + 3-axis MRoPE and non-terminal prefill decoders."""

from __future__ import annotations

from functools import partial
import os
import socket
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _requires_cuda():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")


def _requires_tp2():
    _requires_cuda()
    if os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_TP_CUDA_TESTS=1")
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least two CUDA devices")


@pytest.mark.parametrize("q_heads,kv_heads", [(24, 2), (12, 1), (6, 1)])
@pytest.mark.parametrize("tokens", [1, 7, 128, 512, 2048])
@pytest.mark.parametrize("zero_centered", [True, False])
@pytest.mark.parametrize("scaling,capacity", [
    ({}, 8192),
    # YaRN tables carry the attention factor and cover positions beyond the trained 262,144.
    ({"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 262144}, 1048576),
])
def test_qk_head_norm_mrope_matches_canonical(q_heads, kv_heads, tokens, zero_centered, scaling, capacity):
    """Fused Q/K RMSNorm + 3-axis interleaved MRoPE matches canonical PyTorch within BF16 rounding."""
    _requires_cuda()
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextRMSNorm,
        apply_rotary_pos_emb,
    )
    from hyperflare_recipes.components.head_norm_rope import qk_head_norm_mrope
    from hyperflare_recipes.recipes.qwen38.attention import RotaryTables

    device = torch.device("cuda:0")
    cfg = SimpleNamespace(
        head_dim=256,
        rope_parameters={
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "rope_theta": 10000000,
            **scaling,
        },
    )
    rotary = RotaryTables.allocate(cfg, capacity, device)
    gen = torch.Generator(device="cpu").manual_seed(1000 + tokens * 17 + q_heads + int(zero_centered))
    if zero_centered:
        q_norm = Qwen4ExpTextRMSNorm(256, eps=1e-6).to(device=device, dtype=torch.bfloat16).eval()
        k_norm = Qwen4ExpTextRMSNorm(256, eps=1e-6).to(device=device, dtype=torch.bfloat16).eval()
        q_norm.weight.data.copy_((torch.randn((256,), generator=gen) * 0.25).bfloat16().to(device))
        k_norm.weight.data.copy_((torch.randn((256,), generator=gen) * 0.25).bfloat16().to(device))
    else:
        q_norm = torch.nn.RMSNorm(256, eps=1e-6, device=device, dtype=torch.bfloat16).eval()
        k_norm = torch.nn.RMSNorm(256, eps=1e-6, device=device, dtype=torch.bfloat16).eval()
        q_norm.weight.data.copy_((1.0 + torch.randn((256,), generator=gen) * 0.25).bfloat16().to(device))
        k_norm.weight.data.copy_((1.0 + torch.randn((256,), generator=gen) * 0.25).bfloat16().to(device))

    q_width = q_heads * 512
    kv_width = kv_heads * 256
    qkv = (torch.randn((tokens, q_width + 2 * kv_width), generator=gen) * 1.5).bfloat16().to(device)
    positions = torch.randint(0, capacity, (tokens, 3), generator=gen, dtype=torch.int64).to(device)
    if tokens >= 4:
        positions[-2:] = -1

    cos, sin = rotary.gather(positions)
    projected_q = qkv[:, :q_width].view(tokens, q_heads, 512)
    q_ref, k_ref = apply_rotary_pos_emb(
        q_norm(projected_q[..., :256]),
        k_norm(qkv[:, q_width:q_width + kv_width].view(tokens, kv_heads, 256)),
        cos,
        sin,
        unsqueeze_dim=1,
    )
    q_ref, k_ref = q_ref.contiguous(), k_ref.contiguous()

    q_fused, k_fused = qk_head_norm_mrope(
        qkv,
        q_norm.weight,
        k_norm.weight,
        positions,
        rotary.cos,
        rotary.sin,
        q_heads=q_heads,
        kv_heads=kv_heads,
        eps=1e-6,
        zero_centered=zero_centered,
    )
    for actual, expected in ((q_fused, q_ref), (k_fused, k_ref)):
        rel_l2 = ((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)).item()
        frac_diff = (actual != expected).float().mean().item()
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        assert rel_l2 < 1e-4, f"rel_l2={rel_l2:.6g}"
        assert frac_diff < 5e-4, f"frac_diff={frac_diff:.6%}"
    # Negative inactive positions must clamp identically to position zero.
    if tokens >= 4:
        zero_pos = positions.clone()
        zero_pos[-2:] = 0
        q_zero, k_zero = qk_head_norm_mrope(
            qkv, q_norm.weight, k_norm.weight, zero_pos, rotary.cos, rotary.sin,
            q_heads=q_heads, kv_heads=kv_heads, eps=1e-6, zero_centered=zero_centered,
        )
        assert torch.equal(q_fused[-2:], q_zero[-2:])
        assert torch.equal(k_fused[-2:], k_zero[-2:])


def test_qk_head_norm_mrope_compiled_cuda_graph_matches_canonical():
    """Fused Q/K RMSNorm + 3-axis MRoPE survives torch.compile and CUDA graph capture."""
    _requires_cuda()
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextRMSNorm,
        apply_rotary_pos_emb,
    )
    from ignition.preparation.compilation import compile_forward
    from hyperflare_recipes.components.head_norm_rope import qk_head_norm_mrope
    from hyperflare_recipes.recipes.qwen38.attention import RotaryTables

    device = torch.device("cuda:0")
    tokens, q_heads, kv_heads = 512, 12, 1
    cfg = SimpleNamespace(
        head_dim=256,
        rope_parameters={
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "rope_theta": 10000000,
        },
    )
    rotary = RotaryTables.allocate(cfg, 4096, device)
    q_norm = Qwen4ExpTextRMSNorm(256, eps=1e-6).to(device=device, dtype=torch.bfloat16).eval()
    k_norm = Qwen4ExpTextRMSNorm(256, eps=1e-6).to(device=device, dtype=torch.bfloat16).eval()
    q_norm.weight.data.normal_(std=0.2)
    k_norm.weight.data.normal_(std=0.2)
    qkv = torch.randn((tokens, q_heads * 512 + kv_heads * 512), dtype=torch.bfloat16, device=device)
    positions = torch.randint(0, 4096, (tokens, 3), dtype=torch.int64, device=device)
    positions[-5:] = -1

    def run():
        return qk_head_norm_mrope(
            qkv, q_norm.weight, k_norm.weight, positions, rotary.cos, rotary.sin,
            q_heads=q_heads, kv_heads=kv_heads, eps=1e-6,
        )

    compiled = compile_forward(run)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        compiled()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        gq, gk = compiled()
    stream.synchronize()

    # Mutate inputs in place and replay the captured graph.
    qkv.normal_(std=1.2)
    positions.random_(0, 4096)
    positions[-3:] = -1
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    graph.reset()

    q_eager, k_eager = run()
    assert torch.equal(gq, q_eager)
    assert torch.equal(gk, k_eager)
    cos, sin = rotary.gather(positions)
    pq = qkv[:, :q_heads * 512].view(tokens, q_heads, 512)
    q_ref, k_ref = apply_rotary_pos_emb(
        q_norm(pq[..., :256]),
        k_norm(qkv[:, q_heads * 512:q_heads * 512 + kv_heads * 256].view(tokens, kv_heads, 256)),
        cos, sin, unsqueeze_dim=1,
    )
    torch.testing.assert_close(gq, q_ref.contiguous(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gk, k_ref.contiguous(), rtol=2e-2, atol=2e-2)


def _run_decoder_forward(forward):
    forward()


def _run_decoder_forward_with_residual(decoder, out_residual):
    runtime = decoder.state.begin_runtime()
    _, _, aux, _ = decoder(runtime)
    out_residual.copy_(aux.residual)


class _HiddenCaptureRecorder:
    """Picklable callable capturing full-chunk hidden states inside compiled forwards."""

    def __init__(self, target: torch.Tensor):
        self.target = target

    def __call__(self, values: torch.Tensor):
        self.target.copy_(values)


class _HiddenCaptureScoring:
    """Minimal scoring hook capturing full-chunk hidden states before sampling."""

    def __init__(self, target: torch.Tensor):
        self.target = target

    def prepare(self, hidden, lm_head_weight, *, vocabulary, session, coordinator, name, workspace=None, valid_vocabulary=None):
        del hidden, lm_head_weight, vocabulary, session, coordinator, name, workspace, valid_vocabulary
        return _HiddenCaptureRecorder(self.target)


def _run_decoder_forward_with_capture(decoder, out_draft):
    from tests.recipes.test_qwen38_pipelined_prefill_cuda import _CaptureMetadata

    runtime = decoder.state.begin_runtime()
    s = decoder.state
    runtime.capture_metadata = _CaptureMetadata(
        positions=runtime.qsa.query_positions,
        starts=runtime.values["positions"],
        lengths=s.inputs.query_lengths[:1],
        requests=runtime.qsa.request_ids,
        state_rows=runtime.gdn.convolution_slots,
        query_start_loc=runtime.gdn.query_start_loc,
    )
    _, _, aux, _ = decoder(runtime)
    out_draft.copy_(aux.draft_features)


def _tp2_terminal_prefill_worker(
    rank: int,
    world: int,
    port: int,
    tokens: int,
    cache_dir: str,
    error_queue,
    num_layers: int = 5,
    maintain_draft_state: bool = True,
    force_disable_row_shard: bool = False,
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.expanduser("~/.triton/cache"))
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(cache_dir, f"inductor_{rank}")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    group = dist.group.WORLD

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.attention import QSAState, RotaryTables
    from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch, PreparedDecoder, PreparedDecoderForward
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
    from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState
    from hyperflare_recipes.recipes.qwen38.state import HybridStatePool
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.readiness import ReadinessTimings
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.tensor_metadata import NumericStorage, tensor_ranges
    from hyperflare_recipes.components import collectives as collectives_mod
    from hyperflare_recipes.components.collectives import create_all_gather_runtime, create_all_reduce_runtime, create_dma_all_reduce_runtime, create_result_broadcast_runtime
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from tests.recipes.test_qwen38_pipelined_prefill_cuda import (
        _make_mini_model_weights,
        _make_synthetic_ple_table,
    )

    collective = dma_rt = vocab_rt = result_rt = qsa_gather_rt = table = None
    sessions = []
    orig_row_shard_surfaces = collectives_mod.row_shard_surfaces
    try:
        if force_disable_row_shard:
            collectives_mod.row_shard_surfaces = lambda _runtime: False
        coordinator = CollectivePreparation(group)
        shard = TensorParallelShard(rank, world)
        weights = _make_mini_model_weights(device, shard, num_layers=num_layers)
        context = 16384
        num_pages = 256
        slots = 4

        result_layouts = (
            dict(
                sampled=((slots,), torch.int64),
                valid=((slots,), torch.bool),
                maximum=((slots,), torch.float32),
                mass=((slots, 1), torch.float32),
            ),
        )
        collective = create_all_reduce_runtime(
            group, device, max_tokens=tokens, hidden_size=2560
        )
        dma_rt = (
            create_dma_all_reduce_runtime(group, device, max_tokens=tokens, hidden_size=2560)
            if tokens >= 1024
            else None
        )
        vocab_rt = create_all_gather_runtime(group, device, max_rows=1, columns=248320)
        result_rt = create_result_broadcast_runtime(group, device, layouts=result_layouts)
        qsa_gather_rt = create_all_gather_runtime(
            group, device, max_rows=tokens // world, columns=1024 * world
        )

        table = _make_synthetic_ple_table(device, tokens=tokens)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        table.sequence = sequence
        table.timings = ReadinessTimings.allocate(frame, 1)
        rotary = RotaryTables.allocate(weights.tree.config.text_config, context, device)

        def build_env():
            pool = HybridStatePool.allocate(slots + 1, device, speculative_tokens=7, world_size=world)
            requests = DeviceRequestState.allocate(device, capacity=slots)
            inputs = DecoderInputs.allocate(device, context=context, tokens=tokens, capacity=slots)
            cache = {3: QSAState.allocate(pages=1, slots=slots + 1, device=device, draft_tokens=7, kv_heads=1)}
            completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
            return pool, requests, inputs, cache, completion

        ref_pool, ref_req, ref_in, ref_cache, ref_comp = build_env()
        split_pool, split_req, split_in, split_cache, split_comp = build_env()
        expect_cache_only = (not maintain_draft_state) and ((num_layers - 1) % 4 == 3)
        tap_layers = tuple(range(num_layers - 1)) if expect_cache_only else tuple(range(num_layers))
        draft_cfg = SimpleNamespace(target_layers=tap_layers, attention=SimpleNamespace(window=256))
        ref_draft_out = torch.empty((256, len(tap_layers) * 2560), dtype=torch.bfloat16, device=device)
        split_draft_out = torch.empty((256, len(tap_layers) * 2560), dtype=torch.bfloat16, device=device)

        session = RecordedPreparationSession(
            device=device,
            checkpoint=f"test_qwen38_terminal_{tokens}_{num_layers}_{int(maintain_draft_state)}",
            workload_schema=f"test_qwen38_terminal_{tokens}_{num_layers}_{int(maintain_draft_state)}",
            numerical_policy="default",
            coordinator=coordinator,
            autotune_effort="off",
        )
        session.__enter__()
        sessions.append(session)
        arena = ScratchArena(device, overlap=True)
        session.register_scratch(arena)

        dec_collectives = dict(
            runtime=dma_rt if dma_rt is not None else collective,
            barrier_runtime=collective if dma_rt is not None else None,
            vocabulary_runtime=vocab_rt,
            result_runtime=result_rt,
            qsa_gather_runtime=qsa_gather_rt,
            qsa_shard_mode="row",
            coordinator=coordinator,
        )

        # Reject invalid sample=False configurations.
        bad_decode_state = PreparedDecoderState(ref_in, ref_req, ref_pool, tokens=1, rows=1, mode="decode", maintain_draft_state=False)
        bad_scratch = DecoderScratch.allocate(1, device, sample_rows=1, world_size=world)
        with pytest.raises(ValueError, match="non-sampling"):
            PreparedDecoder(
                weights, bad_scratch, bad_decode_state, ref_cache, rotary, table, arena,
                ref_comp, frame, sequence, session=session, name="bad_decode",
                max_cache_pages=num_pages, sample=False, **dec_collectives,
            )

        ref_scratch = DecoderScratch.allocate(tokens, device, sample_rows=1, world_size=world)
        ref_state = PreparedDecoderState(ref_in, ref_req, ref_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=maintain_draft_state)
        ref_dec = PreparedDecoder(
            weights, ref_scratch, ref_state, ref_cache, rotary, table, arena,
            ref_comp, frame, sequence, session=session, name=f"ref_term_{tokens}",
            max_cache_pages=num_pages, sample=True, **dec_collectives,
        )
        ref_dec.capture_context(
            SimpleNamespace(
                positions=ref_state.qsa.query_positions, starts=ref_state.token_state.positions,
                lengths=ref_state.inputs.query_lengths[:1], requests=ref_state.qsa.request_ids,
                state_rows=ref_state.gdn.convolution_slots, query_start_loc=ref_state.gdn.query_start_loc,
            ),
            draft_cfg,
            compact_prefill=True,
        )
        ref_dec.functional(session=session)
        ref_dec.release_outputs()

        split_scratch = DecoderScratch.allocate(tokens, device, sample_rows=1, world_size=world)
        nonterm_state = PreparedDecoderState(split_in, split_req, split_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=maintain_draft_state)
        nonterm_dec = PreparedDecoder(
            weights, split_scratch, nonterm_state, split_cache, rotary, table, arena,
            split_comp, frame, sequence, session=session, name=f"nonterm_{tokens}",
            max_cache_pages=num_pages, sample=False, **dec_collectives,
        )
        assert nonterm_dec.final_mixer is None
        assert nonterm_dec.lm_head is None
        assert nonterm_dec.sampler is None
        assert nonterm_dec.completion_recorder is not None
        assert nonterm_dec.pipelined_prefill is (tokens >= 4096)
        assert nonterm_dec.last_layer_cache_only is expect_cache_only
        assert getattr(nonterm_dec.layers[-1][1], "cache_only", False) is expect_cache_only
        assert (nonterm_dec.layers[-1][2] is None) is expect_cache_only
        assert (nonterm_dec.layers[-1][3] is None) is expect_cache_only
        capture_meta = SimpleNamespace(
            positions=nonterm_state.qsa.query_positions, starts=nonterm_state.token_state.positions,
            lengths=nonterm_state.inputs.query_lengths[:1], requests=nonterm_state.qsa.request_ids,
            state_rows=nonterm_state.gdn.convolution_slots, query_start_loc=nonterm_state.gdn.query_start_loc,
        )
        if expect_cache_only:
            assert nonterm_dec.layers[-1][1]._kv_only_proj is True
            assert nonterm_dec.layers[-1][1]._index_k_only_proj is True
            assert nonterm_dec.layers[-1][1]._kv_only_mrope is True
            bad_cfg = SimpleNamespace(target_layers=(0, num_layers - 1), attention=SimpleNamespace(window=256))
            with pytest.raises(ValueError, match="cache-only final layer"):
                nonterm_dec.capture_context(capture_meta, bad_cfg, compact_prefill=True)
        nonterm_dec.capture_context(capture_meta, draft_cfg, compact_prefill=True)
        expect_row_shard = (
            not force_disable_row_shard
            and tokens >= 4096
            and torch.cuda.get_device_capability(device) == (12, 0)
        )
        assert nonterm_dec.row_shard_dma is expect_row_shard
        assert nonterm_dec._single_row_residual is (expect_row_shard and maintain_draft_state)
        assert nonterm_dec.final_row_reduce is None
        nonterm_dec.functional(session=session)
        assert (nonterm_dec.final_row_reduce is not None) is (expect_row_shard and maintain_draft_state)
        nonterm_dec.release_outputs()

        term_state = PreparedDecoderState(split_in, split_req, split_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=maintain_draft_state)
        with NumericStorage() as numeric:
            term_dec = PreparedDecoder(
                weights, split_scratch, term_state, split_cache, rotary, table, arena,
                split_comp, frame, sequence, session=session, name=f"term_{tokens}",
                max_cache_pages=num_pages, sample=True, **dec_collectives,
            )
            recorded_ranges = numeric.ranges()
        if expect_row_shard:
            for shard_tensor in (
                term_dec.shard_rows_a, term_dec.shard_rows_b,
                term_dec.shard_offset_a, term_dec.shard_offset_b,
            ):
                for start, end in tensor_ranges(shard_tensor):
                    assert any(lo <= start and end <= hi for lo, hi in recorded_ranges), (
                        "row-sharded persistent index tensor missing from NumericStorage"
                    )
        assert term_dec.final_mixer is not None
        assert term_dec.lm_head is not None
        assert term_dec.sampler is not None
        assert term_dec.completion_recorder is None
        assert term_dec.pipelined_prefill is (tokens >= 4096)
        assert term_dec.row_shard_dma is expect_row_shard
        assert term_dec.last_layer_cache_only is False
        assert getattr(term_dec.layers[-1][1], "cache_only", False) is False
        assert getattr(term_dec.layers[-1][1], "_kv_only_proj", False) is False
        assert getattr(term_dec.layers[-1][1], "_index_k_only_proj", False) is False
        assert getattr(term_dec.layers[-1][1], "_kv_only_mrope", False) is False
        expect_single_row_tail = expect_cache_only
        expect_single_row_final = expect_single_row_tail or tokens >= 2048
        assert term_dec.last_layer_single_row_tail is expect_single_row_tail
        assert term_dec._single_row_final_mixer is expect_single_row_final
        assert term_dec.final_mixer.tokens == (1 if expect_single_row_final else tokens)
        if expect_single_row_tail:
            assert term_dec.layers[-1][2].tokens == 1
        assert ("combine_norm" not in term_dec.layers[-1][2].plans) is expect_single_row_final
        assert term_dec._single_row_residual is (expect_row_shard and maintain_draft_state)
        assert term_dec.final_row_reduce is None
        term_dec.functional(session=session)
        assert (term_dec.final_row_reduce is not None) is (expect_row_shard and not expect_single_row_tail)
        term_dec.release_outputs()
        term_fwd = PreparedDecoderForward(term_dec)

        # Classic MTP PreparedPrefillAbsorption attaches residual_output after __init__ and
        # before functional(); verify row_shard_dma declares full residual gathers without an
        # orphaned final_row_reduce plan, and replay it through compiled CUDA graphs.
        absorb_dec = absorb_res_out = None
        absorb_pool = absorb_req = absorb_in = absorb_cache = absorb_comp = None
        if term_dec.row_shard_dma and maintain_draft_state:
            absorb_pool, absorb_req, absorb_in, absorb_cache, absorb_comp = build_env()
            absorb_state = PreparedDecoderState(
                absorb_in, absorb_req, absorb_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=True,
            )
            absorb_dec = PreparedDecoder(
                weights, split_scratch, absorb_state, absorb_cache, rotary, table, arena,
                absorb_comp, frame, sequence, session=session, name=f"absorb_{tokens}",
                max_cache_pages=num_pages, sample=True, **dec_collectives,
            )
            absorb_res_out = torch.zeros_like(split_scratch.residual)
            absorb_dec.residual_output = absorb_res_out
            absorb_dec.functional(session=session)
            assert absorb_dec.final_row_reduce is None
            assert absorb_dec.final_res_gather_a is not None
            assert absorb_dec.final_res_gather_b is not None
            assert absorb_dec._single_row_residual is False
            recorded = getattr(session, "_recorded_requests", {})
            assert all(
                getattr(req, "name", "") != f"absorb_{tokens}.final_row_reduce"
                for req in recorded.values()
            )
            absorb_dec.release_outputs()

        session.tune(show_progress=False)
        arena.release_preparation()

        final_ref_cache = {3: ref_cache[3].resize_pages_for_preparation(num_pages)}
        final_split_cache = {3: split_cache[3].resize_pages_for_preparation(num_pages)}
        ref_dec.layers[3][1].rebind_pages_for_preparation(final_ref_cache[3])
        nonterm_dec.layers[3][1].rebind_pages_for_preparation(final_split_cache[3])
        term_dec.layers[3][1].rebind_pages_for_preparation(final_split_cache[3])
        final_absorb_cache = None
        if absorb_dec is not None:
            final_absorb_cache = {3: absorb_cache[3].resize_pages_for_preparation(num_pages)}
            absorb_dec.layers[3][1].rebind_pages_for_preparation(final_absorb_cache[3])

        fwd_cache = ForwardCache(
            namespace=f"test_qwen38_terminal_{tokens}_{int(force_disable_row_shard)}",
            device=device,
            root=os.path.join(cache_dir, "aot"),
            compile_workers=1,
        )
        targets = {
            "ref": partial(_run_decoder_forward_with_capture, ref_dec, ref_draft_out),
            "nonterm": partial(_run_decoder_forward_with_capture, nonterm_dec, split_draft_out),
            "term": partial(_run_decoder_forward, term_fwd),
        }
        keys = {"ref": ("ref", tokens), "nonterm": ("nonterm", tokens), "term": ("term", tokens)}
        if absorb_dec is not None:
            targets["absorb"] = partial(_run_decoder_forward_with_residual, absorb_dec, absorb_res_out)
            keys["absorb"] = ("absorb", tokens)
        compiled = fwd_cache.prepare_many(targets, keys, coordinator=coordinator)

        stream = torch.cuda.Stream(device=device)
        graphs = {}
        for key in targets:
            dist.barrier(group)
            with torch.cuda.stream(stream):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    compiled[key]()
                stream.synchronize()
            graphs[key] = g

        def init_env(req, inp, pool, qsa_st, comp):
            pool.backing.zero_()
            qsa_st.main_k_cache.zero_()
            qsa_st.main_v_cache.zero_()
            qsa_st.compressed_k_cache.zero_()
            qsa_st.raw_k_ring.zero_()
            qsa_st.raw_logical_positions.fill_(-1)
            qsa_st.raw_rope_positions.fill_(-1)
            qsa_st.raw_interval_start_positions.fill_(-1)
            comp.records.zero_()
            req.generation.zero_()
            req.status.zero_()
            req.error_code.zero_()
            req.consumed_tokens.zero_()
            req.generated_tokens.zero_()
            req.pending_token.fill_(-1)
            req.ple_history.fill_(248044)
            req.rng_counter.zero_()
            req.seed.fill_(12345)
            req.parameters.zero_()
            req.parameters[0].copy_(torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
            req.top_k.fill_(1)
            req.max_new_tokens.fill_(16)
            req.eos_count.zero_()
            req.histogram.zero_()
            req.grammar_enabled.zero_()
            req.status[0] = 1
            req.generation[0] = 7

        def stage_chunk(inp, *, consumed, live_len, sample_enabled, token_values, rope_offset):
            inp.request_state_rows.zero_()
            inp.request_state_rows[0, 0] = 1
            inp.row_slot_ids.fill_(-1)
            inp.row_slot_ids[0] = 0
            inp.row_generations.zero_()
            inp.row_generations[0] = 7
            inp.live_rows[0] = 1 if live_len > 0 else 0
            inp.query_lengths.zero_()
            inp.query_lengths[0] = live_len
            inp.sample_enabled.zero_()
            inp.sample_enabled[0] = int(sample_enabled)
            inp.token_ids.fill_(248044)
            inp.prefill_positions.zero_()
            inp.page_tables.fill_(-1)
            if live_len > 0:
                inp.token_ids[:live_len].copy_(token_values[:live_len])
                base_pos = torch.arange(consumed, consumed + live_len, dtype=torch.int64, device=device)
                # Use distinct 3-axis MRoPE positions with offset > 0 to exercise rope_delta update.
                inp.prefill_positions[:live_len, 0].copy_(base_pos + rope_offset)
                inp.prefill_positions[:live_len, 1].copy_(base_pos + rope_offset + 5)
                inp.prefill_positions[:live_len, 2].copy_(base_pos + rope_offset + 9)
                pages = (consumed + live_len + 63) // 64
                inp.page_tables[0, :pages] = torch.arange(pages, dtype=torch.int32, device=device)

        try:
            gen = torch.Generator(device="cpu").manual_seed(9001 + tokens)
            tok0 = torch.randint(10, 50000, (tokens,), generator=gen, dtype=torch.int64).to(device)
            tok1 = torch.randint(10, 50000, (tokens,), generator=gen, dtype=torch.int64).to(device)

            # Measure reference repeatability across the exact same 2-chunk sequence.
            init_env(ref_req, ref_in, ref_pool, final_ref_cache[3], ref_comp)
            sequence.fill_(11)
            stage_chunk(ref_in, consumed=0, live_len=tokens, sample_enabled=False, token_values=tok0, rope_offset=13)
            dist.barrier(group)
            with torch.cuda.stream(stream):
                graphs["ref"].replay()
            stream.synchronize()
            ref_chunk0_residual_repeat = ref_pool.region("target_residual")[1].clone()
            ref_chunk0_draft_repeat = ref_draft_out.clone()
            ref_chunk0_mk_repeat = final_ref_cache[3].main_k_cache.clone()
            ref_chunk0_mv_repeat = final_ref_cache[3].main_v_cache.clone()
            ref_chunk0_ck_repeat = final_ref_cache[3].compressed_k_cache.clone()
            chunk1_len = tokens // 2 + 17
            sequence.fill_(12)
            stage_chunk(ref_in, consumed=tokens, live_len=chunk1_len, sample_enabled=True, token_values=tok1, rope_offset=20)
            dist.barrier(group)
            with torch.cuda.stream(stream):
                graphs["ref"].replay()
            stream.synchronize()
            ref_hidden_repeat_sample = ref_pool.last_hidden[1].clone()

            # Reset and run ref vs split (nonterm chunk 0 + term chunk 1) side by side.
            init_env(ref_req, ref_in, ref_pool, final_ref_cache[3], ref_comp)
            init_env(split_req, split_in, split_pool, final_split_cache[3], split_comp)
            # Poison last_hidden on split_pool to verify non-terminal chunk leaves it untouched.
            split_pool.last_hidden[1].fill_(3.25)
            poisoned_hidden = split_pool.last_hidden[1].clone()

            # Chunk 0: non-terminal (sample_enabled=0) with MRoPE offset = 13.
            sequence.fill_(11)
            stage_chunk(ref_in, consumed=0, live_len=tokens, sample_enabled=False, token_values=tok0, rope_offset=13)
            stage_chunk(split_in, consumed=0, live_len=tokens, sample_enabled=False, token_values=tok0, rope_offset=13)
            dist.barrier(group)
            with torch.cuda.stream(stream):
                graphs["ref"].replay()
                graphs["nonterm"].replay()
            stream.synchronize()

            assert torch.equal(split_comp.records, ref_comp.records), "chunk 0 completion records diverged"
            assert torch.equal(split_pool.rope_delta, ref_pool.rope_delta), "chunk 0 rope_delta diverged"
            assert int(split_pool.rope_delta[1, 0].item()) == 22, (
                f"expected rope_delta=22 (offset 13 + axis2 +9), got {split_pool.rope_delta[1, 0].item()}"
            )
            assert torch.equal(split_req.consumed_tokens, ref_req.consumed_tokens)
            assert torch.equal(split_req.ple_history, ref_req.ple_history)
            assert torch.equal(split_req.pending_token, ref_req.pending_token)
            assert int(split_req.pending_token[0].item()) == -1
            assert torch.equal(split_req.rng_counter, ref_req.rng_counter)
            assert torch.equal(split_pool.last_hidden[1], poisoned_hidden), "non-terminal prefill mutated last_hidden"
            # Verify MTP target_residual/target_residual_position (when maintained) and DFlash2 context capture on sample=False.
            if maintain_draft_state:
                assert torch.equal(
                    split_pool.region("target_residual_position")[1],
                    ref_pool.region("target_residual_position")[1],
                ), "chunk 0 target_residual_position diverged"
                res0_repeat = (
                    (ref_chunk0_residual_repeat.float() - ref_pool.region("target_residual")[1].float()).norm()
                    / ref_pool.region("target_residual")[1].float().norm().clamp_min(1e-6)
                ).item()
                res0_rel = (
                    (split_pool.region("target_residual")[1].float() - ref_pool.region("target_residual")[1].float()).norm()
                    / ref_pool.region("target_residual")[1].float().norm().clamp_min(1e-6)
                ).item()
                assert res0_rel <= max(2e-3, 2.5 * res0_repeat) and res0_rel < 0.15, (
                    f"chunk 0 target_residual diverged: rel_l2={res0_rel:.6f} (repeat={res0_repeat:.6f})"
                )
            draft0_repeat = (
                (ref_chunk0_draft_repeat.float() - ref_draft_out.float()).norm()
                / ref_draft_out.float().norm().clamp_min(1e-6)
            ).item()
            draft0_rel = (
                (split_draft_out.float() - ref_draft_out.float()).norm()
                / ref_draft_out.float().norm().clamp_min(1e-6)
            ).item()
            assert draft0_rel <= max(2e-3, 2.5 * draft0_repeat) and draft0_rel < 0.15, (
                f"chunk 0 DFlash2 draft_features diverged: rel_l2={draft0_rel:.6f} (repeat={draft0_repeat:.6f})"
            )
            assert torch.equal(final_split_cache[3].raw_logical_positions, final_ref_cache[3].raw_logical_positions)
            assert torch.equal(final_split_cache[3].raw_rope_positions, final_ref_cache[3].raw_rope_positions)
            assert torch.equal(
                final_split_cache[3].raw_interval_start_positions,
                final_ref_cache[3].raw_interval_start_positions,
            )
            if expect_cache_only:
                for label, actual, ref, repeat_ref in (
                    ("main_k_cache", final_split_cache[3].main_k_cache, final_ref_cache[3].main_k_cache, ref_chunk0_mk_repeat),
                    ("main_v_cache", final_split_cache[3].main_v_cache, final_ref_cache[3].main_v_cache, ref_chunk0_mv_repeat),
                    ("compressed_k_cache", final_split_cache[3].compressed_k_cache, final_ref_cache[3].compressed_k_cache, ref_chunk0_ck_repeat),
                ):
                    rep = (
                        (repeat_ref.float() - ref.float()).norm()
                        / ref.float().norm().clamp_min(1e-6)
                    ).item()
                    rel = (
                        (actual.float() - ref.float()).norm()
                        / ref.float().norm().clamp_min(1e-6)
                    ).item()
                    assert rel <= max(2e-3, 2.5 * rep) and rel < 0.15, (
                        f"cache-only final layer {label} diverged: rel_l2={rel:.6f} (repeat={rep:.6f})"
                    )

            # Inactive replay on non-terminal graph must preserve all persistent state bit-for-bit.
            snap_backing = split_pool.backing.clone()
            snap_mk = final_split_cache[3].main_k_cache.clone()
            snap_mv = final_split_cache[3].main_v_cache.clone()
            snap_ck = final_split_cache[3].compressed_k_cache.clone()
            snap_rk = final_split_cache[3].raw_k_ring.clone()
            stage_chunk(split_in, consumed=tokens, live_len=0, sample_enabled=False, token_values=tok1, rope_offset=0)
            dist.barrier(group)
            with torch.cuda.stream(stream):
                graphs["nonterm"].replay()
            stream.synchronize()
            assert torch.equal(split_pool.backing, snap_backing), "inactive non-terminal replay mutated pool"
            assert torch.equal(final_split_cache[3].main_k_cache, snap_mk)
            assert torch.equal(final_split_cache[3].main_v_cache, snap_mv)
            assert torch.equal(final_split_cache[3].compressed_k_cache, snap_ck)
            assert torch.equal(final_split_cache[3].raw_k_ring, snap_rk)

            # Chunk 1: terminal chunk (sample_enabled=1) — samples token and saves last_hidden.
            sequence.fill_(12)
            stage_chunk(ref_in, consumed=tokens, live_len=chunk1_len, sample_enabled=True, token_values=tok1, rope_offset=20)
            stage_chunk(split_in, consumed=tokens, live_len=chunk1_len, sample_enabled=True, token_values=tok1, rope_offset=20)
            dist.barrier(group)
            with torch.cuda.stream(stream):
                graphs["ref"].replay()
                graphs["term"].replay()
            stream.synchronize()

            assert torch.equal(split_pool.rope_delta, ref_pool.rope_delta), "chunk 1 rope_delta diverged"
            assert int(split_pool.rope_delta[1, 0].item()) == 29
            assert torch.equal(split_req.consumed_tokens, ref_req.consumed_tokens)
            assert torch.equal(split_req.ple_history, ref_req.ple_history)
            assert int(split_req.pending_token[0].item()) >= 0, "terminal prefill did not sample a token"
            assert int(split_req.generated_tokens[0].item()) == 1
            assert torch.isfinite(split_pool.last_hidden[1]).all()
            hidden_repeat = (
                (ref_hidden_repeat_sample.float() - ref_pool.last_hidden[1].float()).norm()
                / ref_pool.last_hidden[1].float().norm().clamp_min(1e-6)
            ).item()
            hidden_rel = (
                (split_pool.last_hidden[1].float() - ref_pool.last_hidden[1].float()).norm()
                / ref_pool.last_hidden[1].float().norm().clamp_min(1e-6)
            ).item()
            assert hidden_rel <= max(2e-3, 2.5 * hidden_repeat) and hidden_rel < 0.15, (
                f"chunk 1 last_hidden diverged: rel_l2={hidden_rel:.6f} (repeat={hidden_repeat:.6f})"
            )
            # Verify identical sampled token across TP ranks.
            local_tok = split_req.pending_token[0:1].cpu()
            gathered_tok = [torch.empty_like(local_tok) for _ in range(world)]
            dist.all_gather(gathered_tok, local_tok, group=group)
            assert torch.equal(gathered_tok[0], gathered_tok[1]), "TP ranks sampled different tokens"

            if absorb_dec is not None:
                init_env(absorb_req, absorb_in, absorb_pool, final_absorb_cache[3], absorb_comp)
                sequence.fill_(11)
                stage_chunk(absorb_in, consumed=0, live_len=tokens, sample_enabled=False, token_values=tok0, rope_offset=13)
                dist.barrier(group)
                with torch.cuda.stream(stream):
                    graphs["absorb"].replay()
                stream.synchronize()
                absorb_res_rel = (
                    (absorb_res_out[tokens - 1].float() - ref_chunk0_residual_repeat.float()).norm()
                    / ref_chunk0_residual_repeat.float().norm().clamp_min(1e-6)
                ).item()
                assert absorb_res_rel <= max(2e-3, 2.5 * res0_repeat) and absorb_res_rel < 0.15, (
                    f"row-sharded full residual gather diverged: rel_l2={absorb_res_rel:.6f}"
                )
                local_res_cpu = absorb_res_out.cpu()
                gathered_res = [torch.empty_like(local_res_cpu) for _ in range(world)]
                dist.all_gather(gathered_res, local_res_cpu, group=group)
                assert torch.equal(gathered_res[0], gathered_res[1]), "row-sharded full residual gather diverged across ranks"
        finally:
            stream.synchronize()
            for g in graphs.values():
                g.reset()
    except BaseException as exc:  # noqa: BLE001
        error_queue.put((rank, repr(exc)))
        raise
    finally:
        collectives_mod.row_shard_surfaces = orig_row_shard_surfaces
        for active in reversed(sessions):
            active.__exit__(None, None, None)
        if table is not None:
            table.close()
        for rt in (qsa_gather_rt, result_rt, vocab_rt, dma_rt, collective):
            if rt is not None:
                rt.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("tokens", [512, 4096])
def test_qwen38_nonterminal_and_terminal_prefill_tp2(tokens):
    """Non-terminal prefill (sample=False) + terminal prefill (sample=True) match full prefill on TP2."""
    _requires_tp2()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmpdir:
        ctx = mp.get_context("spawn")
        errors = ctx.Queue()
        mp.spawn(
            _tp2_terminal_prefill_worker,
            args=(2, port, tokens, tmpdir, errors, 5, True),
            nprocs=2,
            join=True,
        )
        assert errors.empty(), errors.get()


@pytest.mark.parametrize("tokens", [512, 4096])
def test_qwen38_nonterminal_cache_only_last_layer_tp2(tokens):
    """Non-terminal prefill without MTP residual retention uses cache-only QSA on the final layer on TP2."""
    _requires_tp2()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmpdir:
        ctx = mp.get_context("spawn")
        errors = ctx.Queue()
        mp.spawn(
            _tp2_terminal_prefill_worker,
            args=(2, port, tokens, tmpdir, errors, 4, False),
            nprocs=2,
            join=True,
        )
        assert errors.empty(), errors.get()


def test_qwen38_pipelined_non_row_shard_pruned_last_layer_tp2():
    """Non-row-sharded _run_pipelined executes cache-only and single-row tail last-layer paths on TP2."""
    _requires_tp2()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmpdir:
        ctx = mp.get_context("spawn")
        errors = ctx.Queue()
        mp.spawn(
            _tp2_terminal_prefill_worker,
            args=(2, port, 4096, tmpdir, errors, 4, False, True),
            nprocs=2,
            join=True,
        )
        assert errors.empty(), errors.get()


def _tp2_row_shard_scored_prefill_worker(rank: int, world: int, port: int, cache_dir: str, error_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.expanduser("~/.triton/cache"))
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(cache_dir, f"inductor_{rank}")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    group = dist.group.WORLD

    from hyperflare_recipes.components import collectives as collectives_mod
    from hyperflare_recipes.components.collectives import (
        create_all_gather_runtime,
        create_all_reduce_runtime,
        create_dma_all_reduce_runtime,
        create_result_broadcast_runtime,
    )
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.attention import QSAState, RotaryTables
    from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch, PreparedDecoder, PreparedDecoderForward
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
    from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState
    from hyperflare_recipes.recipes.qwen38.state import HybridStatePool
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.readiness import ReadinessTimings
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from tests.recipes.test_qwen38_pipelined_prefill_cuda import _make_mini_model_weights, _make_synthetic_ple_table

    collective = dma_rt = vocab_rt = result_rt = qsa_gather_rt = table = None
    sessions = []
    orig_row_shard_surfaces = collectives_mod.row_shard_surfaces
    try:
        tokens, num_layers, context, num_pages, slots = 4096, 4, 16384, 256, 4
        coordinator = CollectivePreparation(group)
        shard = TensorParallelShard(rank, world)
        weights = _make_mini_model_weights(device, shard, num_layers=num_layers)
        result_layouts = (
            dict(
                sampled=((slots,), torch.int64),
                valid=((slots,), torch.bool),
                maximum=((slots,), torch.float32),
                mass=((slots, 1), torch.float32),
            ),
        )
        collective = create_all_reduce_runtime(group, device, max_tokens=tokens, hidden_size=2560)
        dma_rt = create_dma_all_reduce_runtime(group, device, max_tokens=tokens, hidden_size=2560)
        vocab_rt = create_all_gather_runtime(group, device, max_rows=1, columns=248320)
        result_rt = create_result_broadcast_runtime(group, device, layouts=result_layouts)
        qsa_gather_rt = create_all_gather_runtime(group, device, max_rows=tokens // world, columns=1024 * world)
        table = _make_synthetic_ple_table(device, tokens=tokens)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        table.sequence = sequence
        table.timings = ReadinessTimings.allocate(frame, 1)
        rotary = RotaryTables.allocate(weights.tree.config.text_config, context, device)

        def build_env():
            pool = HybridStatePool.allocate(slots + 1, device, speculative_tokens=7, world_size=world)
            requests = DeviceRequestState.allocate(device, capacity=slots)
            inputs = DecoderInputs.allocate(device, context=context, tokens=tokens, capacity=slots)
            cache = {3: QSAState.allocate(pages=1, slots=slots + 1, device=device, draft_tokens=7, kv_heads=1)}
            completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
            return pool, requests, inputs, cache, completion

        ref_pool, ref_req, ref_in, ref_cache, ref_comp = build_env()
        opt_pool, opt_req, opt_in, opt_cache, opt_comp = build_env()
        ref_hidden_out = torch.empty((tokens, 2560), dtype=torch.bfloat16, device=device)
        opt_hidden_out = torch.empty((tokens, 2560), dtype=torch.bfloat16, device=device)

        session = RecordedPreparationSession(
            device=device,
            checkpoint="test_qwen38_row_shard_scored_tp2",
            workload_schema="test_qwen38_row_shard_scored_tp2",
            numerical_policy="default",
            coordinator=coordinator,
            autotune_effort="off",
        )
        session.__enter__()
        sessions.append(session)
        arena = ScratchArena(device, overlap=True)
        session.register_scratch(arena)
        dec_collectives = dict(
            runtime=dma_rt, barrier_runtime=collective, vocabulary_runtime=vocab_rt,
            result_runtime=result_rt, qsa_gather_runtime=qsa_gather_rt, qsa_shard_mode="row",
            coordinator=coordinator,
        )

        # Reference: non-row-sharded pipelined scored prefill.
        collectives_mod.row_shard_surfaces = lambda _runtime: False
        ref_scratch = DecoderScratch.allocate(tokens, device, sample_rows=1, world_size=world)
        ref_state = PreparedDecoderState(ref_in, ref_req, ref_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=False)
        ref_dec = PreparedDecoder(
            weights, ref_scratch, ref_state, ref_cache, rotary, table, arena,
            ref_comp, frame, sequence, session=session, name="scored_ref",
            max_cache_pages=num_pages, sample=True, scoring=_HiddenCaptureScoring(ref_hidden_out), **dec_collectives,
        )
        assert ref_dec.pipelined_prefill is True
        assert ref_dec.row_shard_dma is False
        assert ref_dec._single_row_final_mixer is False
        ref_dec.functional(session=session)
        ref_dec.release_outputs()

        # Target: row-sharded DMA scored prefill exercising final_hidden_gather_a/b.
        collectives_mod.row_shard_surfaces = orig_row_shard_surfaces
        opt_scratch = DecoderScratch.allocate(tokens, device, sample_rows=1, world_size=world)
        opt_state = PreparedDecoderState(opt_in, opt_req, opt_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=False)
        opt_dec = PreparedDecoder(
            weights, opt_scratch, opt_state, opt_cache, rotary, table, arena,
            opt_comp, frame, sequence, session=session, name="scored_opt",
            max_cache_pages=num_pages, sample=True, scoring=_HiddenCaptureScoring(opt_hidden_out), **dec_collectives,
        )
        assert opt_dec.row_shard_dma is (torch.cuda.get_device_capability(device) == (12, 0))
        assert opt_dec._single_row_final_mixer is False
        if opt_dec.row_shard_dma:
            assert opt_dec.final_hidden_gather_a is not None
            assert opt_dec.final_hidden_gather_b is not None
        opt_dec.functional(session=session)
        opt_dec.release_outputs()

        session.tune(show_progress=False)
        arena.release_preparation()
        final_ref_cache = {3: ref_cache[3].resize_pages_for_preparation(num_pages)}
        final_opt_cache = {3: opt_cache[3].resize_pages_for_preparation(num_pages)}
        ref_dec.layers[3][1].rebind_pages_for_preparation(final_ref_cache[3])
        opt_dec.layers[3][1].rebind_pages_for_preparation(final_opt_cache[3])

        fwd_cache = ForwardCache(
            namespace="test_qwen38_row_shard_scored_tp2",
            device=device,
            root=os.path.join(cache_dir, "aot"),
            compile_workers=1,
        )
        compiled = fwd_cache.prepare_many(
            {
                "ref": partial(_run_decoder_forward, PreparedDecoderForward(ref_dec)),
                "opt": partial(_run_decoder_forward, PreparedDecoderForward(opt_dec)),
            },
            {"ref": ("scored_ref", tokens), "opt": ("scored_opt", tokens)},
            coordinator=coordinator,
        )
        stream = torch.cuda.Stream(device=device)
        graphs = {}
        try:
            for key in ("ref", "opt"):
                dist.barrier(group)
                with torch.cuda.stream(stream):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        compiled[key]()
                    stream.synchronize()
                graphs[key] = g

            live_len = 2777
            gen = torch.Generator(device="cpu").manual_seed(6101)
            toks = torch.randint(10, 50000, (tokens,), generator=gen, dtype=torch.int64).to(device)
            def reset_scored(req, inp, pool, qsa_st, comp):
                pool.backing.zero_()
                qsa_st.main_k_cache.zero_()
                qsa_st.main_v_cache.zero_()
                qsa_st.compressed_k_cache.zero_()
                qsa_st.raw_k_ring.zero_()
                qsa_st.raw_logical_positions.fill_(-1)
                qsa_st.raw_rope_positions.fill_(-1)
                qsa_st.raw_interval_start_positions.fill_(-1)
                comp.records.zero_()
                req.generation.zero_()
                req.status.zero_()
                req.status[0] = 1
                req.generation[0] = 3
                req.consumed_tokens.zero_()
                req.generated_tokens.zero_()
                req.pending_token.fill_(-1)
                req.ple_history.fill_(248044)
                req.rng_counter.zero_()
                req.seed.fill_(42)
                req.parameters.zero_()
                req.parameters[0].copy_(torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
                req.top_k.fill_(1)
                req.max_new_tokens.fill_(16)
                inp.request_state_rows.zero_()
                inp.request_state_rows[0, 0] = 1
                inp.row_slot_ids.fill_(-1)
                inp.row_slot_ids[0] = 0
                inp.row_generations.zero_()
                inp.row_generations[0] = 3
                inp.live_rows[0] = 1
                inp.query_lengths.zero_()
                inp.query_lengths[0] = live_len
                inp.sample_enabled.zero_()
                inp.sample_enabled[0] = 1
                inp.token_ids.fill_(248044)
                inp.token_ids[:live_len].copy_(toks[:live_len])
                inp.prefill_positions.zero_()
                base_pos = torch.arange(0, live_len, dtype=torch.int64, device=device)
                inp.prefill_positions[:live_len, 0].copy_(base_pos)
                inp.prefill_positions[:live_len, 1].copy_(base_pos)
                inp.prefill_positions[:live_len, 2].copy_(base_pos)
                inp.page_tables.fill_(-1)
                pages = (live_len + 63) // 64
                inp.page_tables[0, :pages] = torch.arange(pages, dtype=torch.int32, device=device)

            sequence.fill_(1)
            reset_scored(ref_req, ref_in, ref_pool, final_ref_cache[3], ref_comp)
            stream.wait_stream(torch.cuda.current_stream(device))
            dist.barrier(group)
            with torch.cuda.stream(stream):
                graphs["ref"].replay()
            stream.synchronize()
            ref_repeat_hidden = ref_hidden_out[:live_len].clone()

            reset_scored(ref_req, ref_in, ref_pool, final_ref_cache[3], ref_comp)
            reset_scored(opt_req, opt_in, opt_pool, final_opt_cache[3], opt_comp)
            stream.wait_stream(torch.cuda.current_stream(device))
            dist.barrier(group)
            with torch.cuda.stream(stream):
                graphs["ref"].replay()
                graphs["opt"].replay()
            stream.synchronize()

            ref_repeat = (
                (ref_repeat_hidden.float() - ref_hidden_out[:live_len].float()).norm()
                / ref_hidden_out[:live_len].float().norm().clamp_min(1e-6)
            ).item()
            rel = (
                (opt_hidden_out[:live_len].float() - ref_hidden_out[:live_len].float()).norm()
                / ref_hidden_out[:live_len].float().norm().clamp_min(1e-6)
            ).item()
            assert rel <= max(2e-3, 2.5 * ref_repeat) and rel < 0.15, (
                f"row-sharded scored prefill hidden diverged: rel_l2={rel:.6f} (repeat={ref_repeat:.6f})"
            )
            assert torch.all(opt_hidden_out[live_len:] == 0)
            local_hid_cpu = opt_hidden_out[:live_len].cpu()
            gathered = [torch.empty_like(local_hid_cpu) for _ in range(world)]
            dist.all_gather(gathered, local_hid_cpu, group=group)
            assert torch.equal(gathered[0], gathered[1]), "row-sharded final_hidden_gather diverged across ranks"
        finally:
            stream.synchronize()
            for g in graphs.values():
                g.reset()
    except BaseException as exc:  # noqa: BLE001
        error_queue.put((rank, repr(exc)))
        raise
    finally:
        collectives_mod.row_shard_surfaces = orig_row_shard_surfaces
        for active in reversed(sessions):
            active.__exit__(None, None, None)
        if table is not None:
            table.close()
        for rt in (qsa_gather_rt, result_rt, vocab_rt, dma_rt, collective):
            if rt is not None:
                rt.close()
        dist.destroy_process_group()


def test_qwen38_row_shard_scored_prefill_tp2():
    """Scored prefill on SM120 row-sharded DMA executes final_hidden_gather_a/b with full-chunk parity."""
    _requires_tp2()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmpdir:
        ctx = mp.get_context("spawn")
        errors = ctx.Queue()
        mp.spawn(
            _tp2_row_shard_scored_prefill_worker,
            args=(2, port, tmpdir, errors),
            nprocs=2,
            join=True,
        )
        assert errors.empty(), errors.get()


def test_qwen38_decoder_tiled_combine_mix_end_to_end_tp1(monkeypatch):
    """PreparedDecoder with tokens > 4096 exercises tiled combine_mix, PLE handoff, and prefetched final_mixer."""
    _requires_cuda()
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120 tiled combine_down")
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38 import hyperconnection as hc_mod
    from hyperflare_recipes.recipes.qwen38.attention import QSAState, RotaryTables
    from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch, PreparedDecoder, PreparedDecoderForward
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
    from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState
    from hyperflare_recipes.recipes.qwen38.state import HybridStatePool
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.readiness import ReadinessTimings
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from tests.recipes.test_qwen38_pipelined_prefill_cuda import _make_mini_model_weights, _make_synthetic_ple_table

    tokens, num_layers, context, num_pages, slots = 4160, 4, 8192, 128, 4
    shard = TensorParallelShard(0, 1)
    weights = _make_mini_model_weights(device, shard, num_layers=num_layers)
    table = _make_synthetic_ple_table(device, tokens=tokens)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    table.sequence = sequence
    table.timings = ReadinessTimings.allocate(frame, 1)
    rotary = RotaryTables.allocate(weights.tree.config.text_config, context, device)

    def build_env():
        pool = HybridStatePool.allocate(slots + 1, device, speculative_tokens=7, world_size=1)
        req = DeviceRequestState.allocate(device, capacity=slots)
        inp = DecoderInputs.allocate(device, context=context, tokens=tokens, capacity=slots)
        cache = {3: QSAState.allocate(pages=1, slots=slots + 1, device=device, draft_tokens=7, kv_heads=2)}
        comp = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
        return pool, req, inp, cache, comp

    ref_pool, ref_req, ref_in, ref_cache, ref_comp = build_env()
    opt_pool, opt_req, opt_in, opt_cache, opt_comp = build_env()
    ref_hidden_out = torch.empty((tokens, 2560), dtype=torch.bfloat16, device=device)
    opt_hidden_out = torch.empty((tokens, 2560), dtype=torch.bfloat16, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        session = RecordedPreparationSession(
            device=device,
            checkpoint="test_qwen38_tiled_combine_e2e_tp1",
            workload_schema="test_qwen38_tiled_combine_e2e_tp1",
            numerical_policy="default",
            autotune_effort="off",
        )
        graphs = {}
        stream = torch.cuda.Stream(device=device)
        try:
            with session:
                arena = ScratchArena(device, overlap=True)
                session.register_scratch(arena)

                opt_scratch = DecoderScratch.allocate(tokens, device, sample_rows=1, world_size=1)
                opt_state = PreparedDecoderState(opt_in, opt_req, opt_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=False)
                opt_dec = PreparedDecoder(
                    weights, opt_scratch, opt_state, opt_cache, rotary, table, arena,
                    opt_comp, frame, sequence, session=session, name="tiled_opt",
                    max_cache_pages=num_pages, sample=True, scoring=_HiddenCaptureScoring(opt_hidden_out),
                )
                assert opt_dec.layers[0][0].has_combine_mix is True
                assert opt_dec.layers[1][2].has_combine_mix_mlp is True
                assert opt_dec.layers[-1][2].has_combine_mix_mlp is True
                opt_dec.functional(session=session)
                opt_dec.release_outputs()

                monkeypatch.setattr(hc_mod, "supports_tiled_combine_down", lambda *args, **kwargs: False)
                ref_scratch = DecoderScratch.allocate(tokens, device, sample_rows=1, world_size=1)
                ref_state = PreparedDecoderState(ref_in, ref_req, ref_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=False)
                ref_dec = PreparedDecoder(
                    weights, ref_scratch, ref_state, ref_cache, rotary, table, arena,
                    ref_comp, frame, sequence, session=session, name="tiled_ref",
                    max_cache_pages=num_pages, sample=True, scoring=_HiddenCaptureScoring(ref_hidden_out),
                )
                assert ref_dec.layers[0][0].has_combine_mix is False
                assert ref_dec.layers[1][2].has_combine_mix_mlp is False
                ref_dec.functional(session=session)
                ref_dec.release_outputs()

                session.tune(show_progress=False)
                arena.release_preparation()
                final_ref_cache = {3: ref_cache[3].resize_pages_for_preparation(num_pages)}
                final_opt_cache = {3: opt_cache[3].resize_pages_for_preparation(num_pages)}
                ref_dec.layers[3][1].rebind_pages_for_preparation(final_ref_cache[3])
                opt_dec.layers[3][1].rebind_pages_for_preparation(final_opt_cache[3])

                fwd_cache = ForwardCache(
                    namespace="test_qwen38_tiled_combine_e2e_tp1",
                    device=device,
                    root=os.path.join(tmpdir, "aot"),
                    compile_workers=1,
                )
                compiled = fwd_cache.prepare_many(
                    {
                        "ref": partial(_run_decoder_forward, PreparedDecoderForward(ref_dec)),
                        "opt": partial(_run_decoder_forward, PreparedDecoderForward(opt_dec)),
                    },
                    {"ref": ("tiled_ref", tokens), "opt": ("tiled_opt", tokens)},
                )
                for key in ("ref", "opt"):
                    with torch.cuda.stream(stream):
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=stream):
                            compiled[key]()
                        stream.synchronize()
                    graphs[key] = g

                live_len = 4111
                gen = torch.Generator(device="cpu").manual_seed(8199)
                toks = torch.randint(10, 50000, (tokens,), generator=gen, dtype=torch.int64).to(device)
                def reset_tiled(req, inp, pool, qsa_st, comp):
                    pool.backing.zero_()
                    qsa_st.main_k_cache.zero_()
                    qsa_st.main_v_cache.zero_()
                    qsa_st.compressed_k_cache.zero_()
                    qsa_st.raw_k_ring.zero_()
                    qsa_st.raw_logical_positions.fill_(-1)
                    qsa_st.raw_rope_positions.fill_(-1)
                    qsa_st.raw_interval_start_positions.fill_(-1)
                    comp.records.zero_()
                    req.generation.zero_()
                    req.status.zero_()
                    req.status[0] = 1
                    req.generation[0] = 2
                    req.consumed_tokens.zero_()
                    req.generated_tokens.zero_()
                    req.pending_token.fill_(-1)
                    req.ple_history.fill_(248044)
                    req.rng_counter.zero_()
                    req.seed.fill_(19)
                    req.parameters.zero_()
                    req.parameters[0].copy_(torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
                    req.top_k.fill_(1)
                    req.max_new_tokens.fill_(16)
                    inp.request_state_rows.zero_()
                    inp.request_state_rows[0, 0] = 1
                    inp.row_slot_ids.fill_(-1)
                    inp.row_slot_ids[0] = 0
                    inp.row_generations.zero_()
                    inp.row_generations[0] = 2
                    inp.live_rows[0] = 1
                    inp.query_lengths.zero_()
                    inp.query_lengths[0] = live_len
                    inp.sample_enabled.zero_()
                    inp.sample_enabled[0] = 1
                    inp.token_ids.fill_(248044)
                    inp.token_ids[:live_len].copy_(toks[:live_len])
                    inp.prefill_positions.zero_()
                    base_pos = torch.arange(0, live_len, dtype=torch.int64, device=device)
                    inp.prefill_positions[:live_len, 0].copy_(base_pos)
                    inp.prefill_positions[:live_len, 1].copy_(base_pos)
                    inp.prefill_positions[:live_len, 2].copy_(base_pos)
                    inp.page_tables.fill_(-1)
                    pages = (live_len + 63) // 64
                    inp.page_tables[0, :pages] = torch.arange(pages, dtype=torch.int32, device=device)

                sequence.fill_(1)
                reset_tiled(ref_req, ref_in, ref_pool, final_ref_cache[3], ref_comp)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    graphs["ref"].replay()
                stream.synchronize()
                ref_repeat_hidden = ref_hidden_out[:live_len].clone()

                reset_tiled(ref_req, ref_in, ref_pool, final_ref_cache[3], ref_comp)
                reset_tiled(opt_req, opt_in, opt_pool, final_opt_cache[3], opt_comp)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    graphs["ref"].replay()
                    graphs["opt"].replay()
                stream.synchronize()

                ref_repeat = (
                    (ref_repeat_hidden.float() - ref_hidden_out[:live_len].float()).norm()
                    / ref_hidden_out[:live_len].float().norm().clamp_min(1e-6)
                ).item()
                rel = (
                    (opt_hidden_out[:live_len].float() - ref_hidden_out[:live_len].float()).norm()
                    / ref_hidden_out[:live_len].float().norm().clamp_min(1e-6)
                ).item()
                assert rel <= max(2e-3, 2.5 * ref_repeat) and rel < 0.15, (
                    f"tiled combine_mix end-to-end decoder diverged: rel_l2={rel:.6f} (repeat={ref_repeat:.6f})"
                )
                assert torch.all(opt_hidden_out[live_len:] == 0)
        finally:
            stream.synchronize()
            for g in graphs.values():
                g.reset()
            table.close()


def test_qwen38_nonterminal_cache_only_last_layer_tp1():
    """Non-terminal prefill without MTP residual retention uses cache-only QSA and compact slice-before-mean on TP1."""
    _requires_cuda()
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.attention import QSAState, RotaryTables
    from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch, PreparedDecoder, PreparedDecoderForward
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
    from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState
    from hyperflare_recipes.recipes.qwen38.state import HybridStatePool
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.readiness import ReadinessTimings
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from tests.recipes.test_qwen38_pipelined_prefill_cuda import (
        _make_mini_model_weights,
        _make_synthetic_ple_table,
    )

    device = torch.device("cuda:0")
    tokens = 512
    num_layers = 4
    context = 16384
    num_pages = 256
    slots = 4
    shard = TensorParallelShard(0, 1)
    weights = _make_mini_model_weights(device, shard, num_layers=num_layers)
    table = _make_synthetic_ple_table(device, tokens=tokens)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    table.sequence = sequence
    table.timings = ReadinessTimings.allocate(frame, 1)
    rotary = RotaryTables.allocate(weights.tree.config.text_config, context, device)

    def build_env():
        pool = HybridStatePool.allocate(slots + 1, device, speculative_tokens=7, world_size=1)
        requests = DeviceRequestState.allocate(device, capacity=slots)
        inputs = DecoderInputs.allocate(device, context=context, tokens=tokens, capacity=slots)
        cache = {3: QSAState.allocate(pages=1, slots=slots + 1, device=device, draft_tokens=7, kv_heads=2)}
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
        return pool, requests, inputs, cache, completion

    ref_pool, ref_req, ref_in, ref_cache, ref_comp = build_env()
    split_pool, split_req, split_in, split_cache, split_comp = build_env()
    tap_layers = (0, 1, 2)
    draft_cfg = SimpleNamespace(target_layers=tap_layers, attention=SimpleNamespace(window=256))
    ref_draft_out = torch.empty((256, len(tap_layers) * 2560), dtype=torch.bfloat16, device=device)
    split_draft_out = torch.empty((256, len(tap_layers) * 2560), dtype=torch.bfloat16, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        session = RecordedPreparationSession(
            device=device,
            checkpoint=f"test_qwen38_cache_only_tp1_{tokens}",
            workload_schema=f"test_qwen38_cache_only_tp1_{tokens}",
            numerical_policy="default",
            autotune_effort="off",
        )
        graphs = {}
        stream = torch.cuda.Stream(device=device)
        try:
            with session:
                arena = ScratchArena(device, overlap=True)
                session.register_scratch(arena)

                ref_scratch = DecoderScratch.allocate(tokens, device, sample_rows=1, world_size=1)
                # Keep maintain_draft_state=True on ref_state so ref_dec executes the full 512-row
                # final layer and full 512-row final_mixer as the reference for both nonterm_dec
                # (last_layer_cache_only) and term_dec (last_layer_single_row_tail).
                ref_state = PreparedDecoderState(ref_in, ref_req, ref_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=True)
                ref_dec = PreparedDecoder(
                    weights, ref_scratch, ref_state, ref_cache, rotary, table, arena,
                    ref_comp, frame, sequence, session=session, name="ref_tp1",
                    max_cache_pages=num_pages, sample=True,
                )
                assert ref_dec.last_layer_single_row_tail is False
                assert ref_dec._single_row_final_mixer is False
                assert ref_dec.final_mixer.tokens == tokens
                ref_dec.capture_context(
                    SimpleNamespace(
                        positions=ref_state.qsa.query_positions, starts=ref_state.token_state.positions,
                        lengths=ref_state.inputs.query_lengths[:1], requests=ref_state.qsa.request_ids,
                        state_rows=ref_state.gdn.convolution_slots, query_start_loc=ref_state.gdn.query_start_loc,
                    ),
                    draft_cfg,
                    compact_prefill=True,
                )
                ref_dec.functional(session=session)
                ref_dec.release_outputs()

                split_scratch = DecoderScratch.allocate(tokens, device, sample_rows=1, world_size=1)
                nonterm_state = PreparedDecoderState(split_in, split_req, split_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=False)
                nonterm_dec = PreparedDecoder(
                    weights, split_scratch, nonterm_state, split_cache, rotary, table, arena,
                    split_comp, frame, sequence, session=session, name="nonterm_tp1",
                    max_cache_pages=num_pages, sample=False,
                )
                assert nonterm_dec.last_layer_cache_only is True
                assert getattr(nonterm_dec.layers[-1][1], "cache_only", False) is True
                assert nonterm_dec.layers[-1][1]._kv_only_proj is True
                assert nonterm_dec.layers[-1][1]._index_k_only_proj is True
                assert nonterm_dec.layers[-1][1]._kv_only_mrope is True
                assert nonterm_dec.layers[-1][2] is None
                assert nonterm_dec.layers[-1][3] is None
                capture_meta = SimpleNamespace(
                    positions=nonterm_state.qsa.query_positions, starts=nonterm_state.token_state.positions,
                    lengths=nonterm_state.inputs.query_lengths[:1], requests=nonterm_state.qsa.request_ids,
                    state_rows=nonterm_state.gdn.convolution_slots, query_start_loc=nonterm_state.gdn.query_start_loc,
                )
                bad_cfg = SimpleNamespace(target_layers=(0, num_layers - 1), attention=SimpleNamespace(window=256))
                with pytest.raises(ValueError, match="cache-only final layer"):
                    nonterm_dec.capture_context(capture_meta, bad_cfg, compact_prefill=True)
                nonterm_dec.capture_context(capture_meta, draft_cfg, compact_prefill=True)
                nonterm_dec.functional(session=session)
                with pytest.raises(RuntimeError, match="before functional conversion"):
                    nonterm_dec.capture_context(capture_meta, draft_cfg, compact_prefill=True)
                nonterm_dec.release_outputs()

                term_state = PreparedDecoderState(split_in, split_req, split_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=False)
                term_dec = PreparedDecoder(
                    weights, split_scratch, term_state, split_cache, rotary, table, arena,
                    split_comp, frame, sequence, session=session, name="term_tp1",
                    max_cache_pages=num_pages, sample=True,
                )
                assert term_dec.last_layer_cache_only is False
                assert getattr(term_dec.layers[-1][1], "cache_only", False) is False
                assert getattr(term_dec.layers[-1][1], "_kv_only_proj", False) is False
                assert getattr(term_dec.layers[-1][1], "_index_k_only_proj", False) is False
                assert getattr(term_dec.layers[-1][1], "_kv_only_mrope", False) is False
                assert term_dec.last_layer_single_row_tail is True
                assert term_dec._single_row_final_mixer is True
                assert term_dec.final_mixer.tokens == 1
                assert term_dec.layers[-1][2].tokens == 1
                assert "combine_norm" not in term_dec.layers[-1][2].plans
                with pytest.raises(ValueError, match="single-row final layer"):
                    term_dec.capture_context(capture_meta, bad_cfg, compact_prefill=True)
                term_dec.functional(session=session)
                term_dec.release_outputs()
                term_fwd = PreparedDecoderForward(term_dec)

                # Decode-1 graphs (tokens=1, tail_scratch=None) must construct cleanly with single-row tail disabled.
                decode1_scratch = DecoderScratch.allocate(1, device, sample_rows=1, world_size=1)
                decode1_state = PreparedDecoderState(split_in, split_req, split_pool, tokens=1, rows=1, mode="decode", maintain_draft_state=False)
                decode1_dec = PreparedDecoder(
                    weights, decode1_scratch, decode1_state, split_cache, rotary, table, arena,
                    split_comp, frame, sequence, session=session, name="decode1_sanity_tp1",
                    max_cache_pages=num_pages, sample=True,
                )
                assert decode1_dec.last_layer_single_row_tail is False
                assert decode1_dec._single_row_final_mixer is False
                assert decode1_dec.final_mixer.tokens == 1
                assert (
                    "combine_norm" in decode1_dec.layers[-1][2].plans
                    or decode1_dec.layers[-1][2].has_combine_mix_mlp
                    or decode1_dec.layers[-1][2].has_combine_mix
                )
                decode1_dec.functional(session=session)
                decode1_dec.release_outputs()

                session.tune(show_progress=False)
                arena.release_preparation()

                final_ref_cache = {3: ref_cache[3].resize_pages_for_preparation(num_pages)}
                final_split_cache = {3: split_cache[3].resize_pages_for_preparation(num_pages)}
                ref_dec.layers[3][1].rebind_pages_for_preparation(final_ref_cache[3])
                nonterm_dec.layers[3][1].rebind_pages_for_preparation(final_split_cache[3])
                term_dec.layers[3][1].rebind_pages_for_preparation(final_split_cache[3])

                fwd_cache = ForwardCache(
                    namespace=f"test_qwen38_cache_only_tp1_{tokens}",
                    device=device,
                    root=os.path.join(tmpdir, "aot"),
                    compile_workers=1,
                )
                compiled = fwd_cache.prepare_many(
                    {
                        "ref": partial(_run_decoder_forward_with_capture, ref_dec, ref_draft_out),
                        "nonterm": partial(_run_decoder_forward_with_capture, nonterm_dec, split_draft_out),
                        "term": partial(_run_decoder_forward, term_fwd),
                    },
                    {"ref": ("ref", tokens), "nonterm": ("nonterm", tokens), "term": ("term", tokens)},
                )
                for key in ("ref", "nonterm", "term"):
                    with torch.cuda.stream(stream):
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=stream):
                            compiled[key]()
                        stream.synchronize()
                    graphs[key] = g

                def init_env(req, pool, qsa_st, comp):
                    pool.backing.zero_()
                    qsa_st.main_k_cache.zero_()
                    qsa_st.main_v_cache.zero_()
                    qsa_st.compressed_k_cache.zero_()
                    qsa_st.raw_k_ring.zero_()
                    qsa_st.raw_logical_positions.fill_(-1)
                    qsa_st.raw_rope_positions.fill_(-1)
                    qsa_st.raw_interval_start_positions.fill_(-1)
                    comp.records.zero_()
                    req.generation.zero_()
                    req.status.zero_()
                    req.error_code.zero_()
                    req.consumed_tokens.zero_()
                    req.generated_tokens.zero_()
                    req.pending_token.fill_(-1)
                    req.ple_history.fill_(248044)
                    req.rng_counter.zero_()
                    req.seed.fill_(12345)
                    req.parameters.zero_()
                    req.parameters[0].copy_(torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
                    req.top_k.fill_(1)
                    req.max_new_tokens.fill_(16)
                    req.eos_count.zero_()
                    req.histogram.zero_()
                    req.grammar_enabled.zero_()
                    req.status[0] = 1
                    req.generation[0] = 7

                def stage_chunk(inp, *, consumed, live_len, sample_enabled, token_values, rope_offset):
                    inp.request_state_rows.zero_()
                    inp.request_state_rows[0, 0] = 1
                    inp.row_slot_ids.fill_(-1)
                    inp.row_slot_ids[0] = 0
                    inp.row_generations.zero_()
                    inp.row_generations[0] = 7
                    inp.live_rows[0] = 1 if live_len > 0 else 0
                    inp.query_lengths.zero_()
                    inp.query_lengths[0] = live_len
                    inp.sample_enabled.zero_()
                    inp.sample_enabled[0] = int(sample_enabled)
                    inp.token_ids.fill_(248044)
                    inp.prefill_positions.zero_()
                    inp.page_tables.fill_(-1)
                    if live_len > 0:
                        inp.token_ids[:live_len].copy_(token_values[:live_len])
                        base_pos = torch.arange(consumed, consumed + live_len, dtype=torch.int64, device=device)
                        inp.prefill_positions[:live_len, 0].copy_(base_pos + rope_offset)
                        inp.prefill_positions[:live_len, 1].copy_(base_pos + rope_offset + 5)
                        inp.prefill_positions[:live_len, 2].copy_(base_pos + rope_offset + 9)
                        pages = (consumed + live_len + 63) // 64
                        inp.page_tables[0, :pages] = torch.arange(pages, dtype=torch.int32, device=device)

                gen = torch.Generator(device="cpu").manual_seed(9101)
                tok0 = torch.randint(10, 50000, (tokens,), generator=gen, dtype=torch.int64).to(device)
                tok1 = torch.randint(10, 50000, (tokens,), generator=gen, dtype=torch.int64).to(device)
                chunk1_len = tokens // 2 + 17

                init_env(ref_req, ref_pool, final_ref_cache[3], ref_comp)
                sequence.fill_(11)
                stage_chunk(ref_in, consumed=0, live_len=tokens, sample_enabled=False, token_values=tok0, rope_offset=13)
                with torch.cuda.stream(stream):
                    graphs["ref"].replay()
                stream.synchronize()
                ref_chunk0_draft_repeat = ref_draft_out.clone()
                ref_chunk0_mk_repeat = final_ref_cache[3].main_k_cache.clone()
                ref_chunk0_mv_repeat = final_ref_cache[3].main_v_cache.clone()
                ref_chunk0_ck_repeat = final_ref_cache[3].compressed_k_cache.clone()
                sequence.fill_(12)
                stage_chunk(ref_in, consumed=tokens, live_len=chunk1_len, sample_enabled=True, token_values=tok1, rope_offset=20)
                with torch.cuda.stream(stream):
                    graphs["ref"].replay()
                stream.synchronize()
                ref_hidden_repeat = ref_pool.last_hidden[1].clone()

                init_env(ref_req, ref_pool, final_ref_cache[3], ref_comp)
                init_env(split_req, split_pool, final_split_cache[3], split_comp)
                split_pool.last_hidden[1].fill_(3.25)
                poisoned_hidden = split_pool.last_hidden[1].clone()

                sequence.fill_(11)
                stage_chunk(ref_in, consumed=0, live_len=tokens, sample_enabled=False, token_values=tok0, rope_offset=13)
                stage_chunk(split_in, consumed=0, live_len=tokens, sample_enabled=False, token_values=tok0, rope_offset=13)
                with torch.cuda.stream(stream):
                    graphs["ref"].replay()
                    graphs["nonterm"].replay()
                stream.synchronize()

                assert torch.equal(split_comp.records, ref_comp.records)
                assert torch.equal(split_pool.rope_delta, ref_pool.rope_delta)
                assert torch.equal(split_pool.last_hidden[1], poisoned_hidden)
                draft_rep = (
                    (ref_chunk0_draft_repeat.float() - ref_draft_out.float()).norm()
                    / ref_draft_out.float().norm().clamp_min(1e-6)
                ).item()
                draft_rel = (
                    (split_draft_out.float() - ref_draft_out.float()).norm()
                    / ref_draft_out.float().norm().clamp_min(1e-6)
                ).item()
                assert draft_rel <= max(2e-3, 2.5 * draft_rep) and draft_rel < 0.15
                for actual, ref, repeat_ref in (
                    (final_split_cache[3].main_k_cache, final_ref_cache[3].main_k_cache, ref_chunk0_mk_repeat),
                    (final_split_cache[3].main_v_cache, final_ref_cache[3].main_v_cache, ref_chunk0_mv_repeat),
                    (final_split_cache[3].compressed_k_cache, final_ref_cache[3].compressed_k_cache, ref_chunk0_ck_repeat),
                ):
                    rep = ((repeat_ref.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()
                    rel = ((actual.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()
                    assert rel <= max(2e-3, 2.5 * rep) and rel < 0.15

                snap_backing = split_pool.backing.clone()
                snap_mk = final_split_cache[3].main_k_cache.clone()
                snap_mv = final_split_cache[3].main_v_cache.clone()
                snap_ck = final_split_cache[3].compressed_k_cache.clone()
                stage_chunk(split_in, consumed=tokens, live_len=0, sample_enabled=False, token_values=tok1, rope_offset=0)
                with torch.cuda.stream(stream):
                    graphs["nonterm"].replay()
                stream.synchronize()
                assert torch.equal(split_pool.backing, snap_backing)
                assert torch.equal(final_split_cache[3].main_k_cache, snap_mk)
                assert torch.equal(final_split_cache[3].main_v_cache, snap_mv)
                assert torch.equal(final_split_cache[3].compressed_k_cache, snap_ck)

                sequence.fill_(12)
                stage_chunk(ref_in, consumed=tokens, live_len=chunk1_len, sample_enabled=True, token_values=tok1, rope_offset=20)
                stage_chunk(split_in, consumed=tokens, live_len=chunk1_len, sample_enabled=True, token_values=tok1, rope_offset=20)
                with torch.cuda.stream(stream):
                    graphs["ref"].replay()
                    graphs["term"].replay()
                stream.synchronize()

                assert torch.equal(split_pool.rope_delta, ref_pool.rope_delta)
                assert torch.equal(split_req.consumed_tokens, ref_req.consumed_tokens)
                assert torch.equal(split_req.pending_token, ref_req.pending_token)
                hidden_rep = (
                    (ref_hidden_repeat.float() - ref_pool.last_hidden[1].float()).norm()
                    / ref_pool.last_hidden[1].float().norm().clamp_min(1e-6)
                ).item()
                hidden_rel = (
                    (split_pool.last_hidden[1].float() - ref_pool.last_hidden[1].float()).norm()
                    / ref_pool.last_hidden[1].float().norm().clamp_min(1e-6)
                ).item()
                assert hidden_rel <= max(2e-3, 2.5 * hidden_rep) and hidden_rel < 0.15

                # Inactive replay on single-row terminal prefill must preserve all persistent state bit-for-bit.
                snap_term_backing = split_pool.backing.clone()
                snap_term_hidden = split_pool.last_hidden.clone()
                snap_term_delta = split_pool.rope_delta.clone()
                stage_chunk(split_in, consumed=tokens + chunk1_len, live_len=0, sample_enabled=True, token_values=tok1, rope_offset=0)
                with torch.cuda.stream(stream):
                    graphs["term"].replay()
                stream.synchronize()
                assert torch.equal(split_pool.backing, snap_term_backing)
                assert torch.equal(split_pool.last_hidden, snap_term_hidden)
                assert torch.equal(split_pool.rope_delta, snap_term_delta)
        finally:
            stream.synchronize()
            for g in graphs.values():
                g.reset()
            table.close()


def test_qwen38_single_row_final_mixer_and_checkpoint_parity_tp1():
    """Single-row final_mixer and single_row hidden/residual checkpoints match full-chunk execution."""
    _requires_cuda()
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
    from hyperflare_recipes.recipes.qwen38.hyperconnection import PreparedHyperconnection
    from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState
    from hyperflare_recipes.recipes.qwen38.state import HybridStatePool
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from tests.recipes.test_qwen38_pipelined_prefill_cuda import _make_mini_model_weights

    device = torch.device("cuda:0")
    tokens, context, slots = 512, 4096, 4
    live_len = 273

    # Multi-row decode state rejects single_row=True checkpoints.
    bad_pool = HybridStatePool.allocate(slots + 1, device, speculative_tokens=7, world_size=1)
    bad_req = DeviceRequestState.allocate(device, capacity=slots)
    bad_in = DecoderInputs.allocate(device, context=context, tokens=tokens, capacity=slots)
    decode_state = PreparedDecoderState(bad_in, bad_req, bad_pool, tokens=2, rows=2, mode="decode", maintain_draft_state=True)
    with pytest.raises(ValueError, match="single-row"):
        decode_state.prepare_hidden(torch.empty((1, 2560), dtype=torch.bfloat16, device=device),
                                    torch.empty((2, 2560), dtype=torch.bfloat16, device=device), single_row=True)
    with pytest.raises(ValueError, match="single-row"):
        decode_state.prepare_residual(torch.empty((1, 10240), dtype=torch.bfloat16, device=device), single_row=True)

    # Compare 1-row final_mixer + single_row checkpoints against full 512-row mixer + checkpoints.
    shard = TensorParallelShard(0, 1)
    weights = _make_mini_model_weights(device, shard, num_layers=2)
    mixer_mod = weights.tree.model.language_model.hyper_connection_mixer
    full_scratch = DecoderScratch.allocate(tokens, device, sample_rows=1, world_size=1)
    single_scratch = full_scratch.rows(1, 1)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test_qwen38_single_row_final_mixer",
        workload_schema="test_qwen38_single_row_final_mixer",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)
        full_mixer = PreparedHyperconnection(
            mixer_mod,
            full_scratch.hyperconnection.__class__(
                **{k: getattr(full_scratch.hyperconnection, k) for k in full_scratch.hyperconnection.__dataclass_fields__}
            ),
            priming_state=full_scratch.residual,
            session=session,
            name="full_final_mixer",
        )
        single_mixer = PreparedHyperconnection(
            mixer_mod,
            single_scratch.hyperconnection.__class__(
                **{k: getattr(single_scratch.hyperconnection, k) for k in single_scratch.hyperconnection.__dataclass_fields__}
            ),
            priming_state=single_scratch.residual,
            session=session,
            name="single_final_mixer",
        )
        full_mixer.functional(session=session)
        single_mixer.functional(session=session)
        session.tune(show_progress=False)
        arena.release_preparation()

        gen = torch.Generator(device="cpu").manual_seed(4242)
        residual = (torch.randn((tokens, 10240), generator=gen) * 0.5).bfloat16().to(device)
        full_hidden, _ = full_mixer.mix_runtime(residual, None)
        last_idx = torch.tensor([live_len - 1], dtype=torch.int64, device=device)
        single_hidden, _ = single_mixer.mix_runtime(torch.index_select(residual, 0, last_idx), None)
        torch.testing.assert_close(single_hidden[0], full_hidden[live_len - 1], rtol=2e-2, atol=2e-2)

    def make_state():
        pool = HybridStatePool.allocate(slots + 1, device, speculative_tokens=7, world_size=1)
        req = DeviceRequestState.allocate(device, capacity=slots)
        inp = DecoderInputs.allocate(device, context=context, tokens=tokens, capacity=slots)
        req.status[0] = 1
        req.generation[0] = 5
        inp.request_state_rows[0, 0] = 1
        inp.row_slot_ids.fill_(-1)
        inp.row_slot_ids[0] = 0
        inp.row_generations[0] = 5
        inp.live_rows[0] = 1
        inp.query_lengths[0] = live_len
        base_pos = torch.arange(0, live_len, dtype=torch.int64, device=device)
        inp.prefill_positions[:live_len, 0].copy_(base_pos + 7)
        inp.prefill_positions[:live_len, 1].copy_(base_pos + 11)
        inp.prefill_positions[:live_len, 2].copy_(base_pos + 15)
        inp.page_tables.fill_(-1)
        pages = (live_len + 63) // 64
        inp.page_tables[0, :pages] = torch.arange(pages, dtype=torch.int32, device=device)
        return pool, req, inp

    ref_pool, ref_req, ref_in = make_state()
    sr_pool, sr_req, sr_in = make_state()
    ref_state = PreparedDecoderState(ref_in, ref_req, ref_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=True)
    sr_state = PreparedDecoderState(sr_in, sr_req, sr_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=True)
    ref_state.prepare_hidden(full_scratch.hidden, full_scratch.sample_hidden, single_row=False)
    ref_state.prepare_residual(full_scratch.residual, single_row=False)
    sr_state.prepare_hidden(full_scratch.hidden[:1], full_scratch.sample_hidden, single_row=True)
    sr_state.prepare_residual(full_scratch.residual[:1], single_row=True)
    ref_state.functional()
    sr_state.functional()

    ref_rt = ref_state.begin_runtime()
    sr_rt = sr_state.begin_runtime()
    ref_sample = ref_state.finish_runtime(ref_rt, full_hidden, residual)
    sr_sample = sr_state.finish_runtime(sr_rt, full_hidden[live_len - 1:live_len].contiguous(),
                                        residual[live_len - 1:live_len].contiguous())
    assert torch.equal(sr_sample, ref_sample)
    assert torch.equal(sr_pool.last_hidden, ref_pool.last_hidden)
    assert torch.equal(sr_pool.rope_delta, ref_pool.rope_delta)
    assert torch.equal(sr_pool.region("target_residual"), ref_pool.region("target_residual"))
    assert torch.equal(sr_pool.region("target_residual_position"), ref_pool.region("target_residual_position"))

    # Inactive replay (live_len=0) must leave saved checkpoints untouched and zero sample output.
    snap_hidden = sr_pool.last_hidden.clone()
    snap_delta = sr_pool.rope_delta.clone()
    snap_res = sr_pool.region("target_residual").clone()
    snap_rope = sr_pool.region("target_residual_position").clone()
    sr_in.live_rows[0] = 0
    sr_in.query_lengths[0] = 0
    sr_rt_empty = sr_state.begin_runtime()
    sr_empty_sample = sr_state.finish_runtime(sr_rt_empty, full_hidden[:1].contiguous(), residual[:1].contiguous())
    assert not sr_empty_sample.any()
    assert torch.equal(sr_pool.last_hidden, snap_hidden)
    assert torch.equal(sr_pool.rope_delta, snap_delta)
    assert torch.equal(sr_pool.region("target_residual"), snap_res)
    assert torch.equal(sr_pool.region("target_residual_position"), snap_rope)


@pytest.mark.parametrize("drafter", ["mtp", "tether"])
def test_qwen4_35b_single_row_hidden_and_residual_checkpoints_match_full_prefill(drafter):
    """Single-row hidden/residual checkpoints match full-chunk prefill at Qwen4-35B geometry (2048/8192)."""
    _requires_cuda()
    from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
    from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState
    from hyperflare_recipes.recipes.qwen38.state import HybridStatePool

    from .test_qwen4_tether import config as tether_config

    draft = tether_config() if drafter == "tether" else None
    device = torch.device("cuda:0")
    g = QWEN4_35B_GEOMETRY
    tokens, live_len, context, slots = 128, 73, 256, 4
    full_scratch = DecoderScratch.allocate(tokens, device, sample_rows=1, world_size=1, geometry=g)

    def make_state():
        pool = HybridStatePool.allocate(slots + 1, device, speculative_tokens=7, world_size=1,
                                        geometry=g, draft_config=draft)
        req = DeviceRequestState.allocate(device, capacity=slots)
        inp = DecoderInputs.allocate(device, context=context, tokens=tokens, capacity=slots)
        req.status[0] = 1
        req.generation[0] = 3
        inp.request_state_rows[0, 0] = 1
        inp.row_slot_ids.fill_(-1)
        inp.row_slot_ids[0] = 0
        inp.row_generations[0] = 3
        inp.live_rows[0] = 1
        inp.query_lengths[0] = live_len
        base_pos = torch.arange(0, live_len, dtype=torch.int64, device=device)
        inp.prefill_positions[:live_len, 0].copy_(base_pos + 5)
        inp.prefill_positions[:live_len, 1].copy_(base_pos + 9)
        inp.prefill_positions[:live_len, 2].copy_(base_pos + 13)
        inp.page_tables.fill_(-1)
        pages = (live_len + 63) // 64
        inp.page_tables[0, :pages] = torch.arange(pages, dtype=torch.int32, device=device)
        return pool, req, inp

    ref_pool, ref_req, ref_in = make_state()
    sr_pool, sr_req, sr_in = make_state()
    ref_state = PreparedDecoderState(ref_in, ref_req, ref_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=True)
    sr_state = PreparedDecoderState(sr_in, sr_req, sr_pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=True)
    ref_state.prepare_hidden(full_scratch.hidden, full_scratch.sample_hidden, single_row=False)
    ref_state.prepare_residual(full_scratch.residual, single_row=False)
    sr_state.prepare_hidden(full_scratch.hidden[:1], full_scratch.sample_hidden, single_row=True)
    sr_state.prepare_residual(full_scratch.residual[:1], single_row=True)
    ref_state.functional()
    sr_state.functional()

    gen = torch.Generator(device="cpu").manual_seed(4350)
    full_hidden = (torch.randn((tokens, g.hidden_size), generator=gen) * 0.5).bfloat16().to(device)
    residual = (torch.randn((tokens, g.residual_width), generator=gen) * 0.5).bfloat16().to(device)
    ref_rt = ref_state.begin_runtime()
    sr_rt = sr_state.begin_runtime()
    ref_sample = ref_state.finish_runtime(ref_rt, full_hidden, residual)
    sr_sample = sr_state.finish_runtime(
        sr_rt,
        full_hidden[live_len - 1:live_len].contiguous(),
        residual[live_len - 1:live_len].contiguous(),
    )
    assert ref_sample.shape == (1, g.hidden_size)
    assert torch.equal(sr_sample, ref_sample)
    assert torch.equal(sr_pool.last_hidden, ref_pool.last_hidden)
    assert torch.equal(sr_pool.rope_delta, ref_pool.rope_delta)
    assert torch.equal(sr_pool.region("target_residual"), ref_pool.region("target_residual"))
    assert torch.equal(sr_pool.region("target_residual")[1], residual[live_len - 1])
    if drafter == "mtp":
        assert torch.equal(sr_pool.region("target_residual_position"), ref_pool.region("target_residual_position"))
    else:
        assert sr_pool.rope_delta[1].item() == 13


@pytest.mark.parametrize("q_heads,kv_heads", [(24, 2), (12, 1), (6, 1)])
@pytest.mark.parametrize("tokens", [1, 7, 512, 2048])
@pytest.mark.parametrize("zero_centered", [True, False])
@pytest.mark.parametrize("scaling,capacity", [
    ({}, 8192),
    ({"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 262144}, 1048576),
])
def test_k_head_norm_mrope_bit_exact_vs_qk(q_heads, kv_heads, tokens, zero_centered, scaling, capacity):
    """K-only RMSNorm + 3-axis MRoPE is bit-exact against qk_head_norm_mrope for contiguous and strided KV."""
    _requires_cuda()
    from hyperflare_recipes.components.head_norm_rope import k_head_norm_mrope, qk_head_norm_mrope
    from hyperflare_recipes.recipes.qwen38.attention import RotaryTables

    device = torch.device("cuda:0")
    cfg = SimpleNamespace(
        head_dim=256,
        rope_parameters={
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "rope_theta": 10000000,
            **scaling,
        },
    )
    rotary = RotaryTables.allocate(cfg, capacity, device)
    gen = torch.Generator(device="cpu").manual_seed(2000 + tokens * 13 + q_heads + int(zero_centered))
    q_w = (torch.randn((256,), generator=gen) * 0.25).bfloat16().to(device)
    k_w = (torch.randn((256,), generator=gen) * 0.25).bfloat16().to(device)
    q_width = q_heads * 512
    kv_width = kv_heads * 256
    qkv = (torch.randn((tokens, q_width + 2 * kv_width), generator=gen) * 1.5).bfloat16().to(device)
    positions = torch.randint(0, capacity, (tokens, 3), generator=gen, dtype=torch.int64).to(device)
    if tokens >= 4:
        positions[-2:] = -1

    _, k_ref = qk_head_norm_mrope(
        qkv, q_w, k_w, positions, rotary.cos, rotary.sin,
        q_heads=q_heads, kv_heads=kv_heads, eps=1e-6, zero_centered=zero_centered,
    )
    k_contig = k_head_norm_mrope(
        qkv[:, q_width:].contiguous(), k_w, positions, rotary.cos, rotary.sin,
        kv_heads=kv_heads, eps=1e-6, zero_centered=zero_centered,
    )
    k_strided = k_head_norm_mrope(
        qkv[:, q_width:], k_w, positions, rotary.cos, rotary.sin,
        kv_heads=kv_heads, eps=1e-6, zero_centered=zero_centered,
    )
    assert torch.equal(k_contig, k_ref)
    assert torch.equal(k_strided, k_ref)


def test_k_head_norm_mrope_compiled_cuda_graph():
    """K-only RMSNorm + 3-axis MRoPE survives torch.compile and CUDA graph capture/replay."""
    _requires_cuda()
    from ignition.preparation.compilation import compile_forward
    from hyperflare_recipes.components.head_norm_rope import k_head_norm_mrope
    from hyperflare_recipes.recipes.qwen38.attention import RotaryTables

    device = torch.device("cuda:0")
    tokens, kv_heads = 512, 1
    cfg = SimpleNamespace(
        head_dim=256,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "rope_theta": 10000000},
    )
    rotary = RotaryTables.allocate(cfg, 4096, device)
    k_w = (torch.randn((256,), dtype=torch.bfloat16, device=device) * 0.2).contiguous()
    kv = torch.randn((tokens, kv_heads * 512), dtype=torch.bfloat16, device=device)
    positions = torch.randint(0, 4096, (tokens, 3), dtype=torch.int64, device=device)
    positions[-5:] = -1

    def run():
        return k_head_norm_mrope(kv, k_w, positions, rotary.cos, rotary.sin, kv_heads=kv_heads, eps=1e-6)

    compiled = compile_forward(run)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        compiled()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        gk = compiled()
    stream.synchronize()

    kv.normal_(std=1.2)
    positions.random_(0, 4096)
    positions[-3:] = -1
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    graph.reset()
    assert torch.equal(gk, run())


def test_slice_linear_weight_rows_zero_copy_and_fallbacks():
    """_slice_linear_weight_rows produces zero-copy aligned views and returns None on unsupported inputs."""
    _requires_cuda()
    from b12x.gemm import blockscaled
    from b12x.quantization import mxfp8
    from hyperflare_recipes.recipes.qwen38.attention import _slice_linear_weight_rows

    device = torch.device("cuda:0")
    torch.manual_seed(77)

    # BF16 tensor and Parameter zero-copy slicing.
    bf16_w = torch.nn.Parameter(torch.randn((640, 2560), dtype=torch.bfloat16, device=device), requires_grad=False)
    bf16_sub = _slice_linear_weight_rows(bf16_w, 512, 640)
    assert bf16_sub is not None and bf16_sub.shape == (128, 2560) and bf16_sub.is_contiguous()
    assert bf16_sub.untyped_storage().data_ptr() == bf16_w.untyped_storage().data_ptr()
    assert torch.equal(bf16_sub, bf16_w[512:640])
    assert _slice_linear_weight_rows(bf16_w.t(), 0, 128) is None
    assert _slice_linear_weight_rows(bf16_w, 0, 768) is None

    # MXFP8LinearWeight zero-copy slicing with and without scale_rows.
    w_fp8 = (torch.randn((6656, 2560), dtype=torch.bfloat16, device=device) * 0.05).to(torch.float8_e4m3fn)
    w_scale = torch.randint(120, 130, (6656, 2560 // 32), dtype=torch.uint8, device=device)
    packed = blockscaled.pack_mxfp8_linear_weight(w_fp8, w_scale)

    before = torch.cuda.memory_allocated(device)
    sub = _slice_linear_weight_rows(packed, 6144, 6656)
    after = torch.cuda.memory_allocated(device)
    assert after == before
    assert sub is not None and sub.out_features == 512 and sub.in_features == 2560
    assert sub.weight.values.untyped_storage().data_ptr() == packed.weight.values.untyped_storage().data_ptr()
    assert sub.weight.scale_mma.untyped_storage().data_ptr() == packed.weight.scale_mma.untyped_storage().data_ptr()
    if packed.weight.scale_rows is not None:
        assert sub.weight.scale_rows.untyped_storage().data_ptr() == packed.weight.scale_rows.untyped_storage().data_ptr()
    _ = mxfp8.dense_scale_storage(sub.weight.scale_mma)

    packed_no_rows = blockscaled.MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(values=packed.weight.values, scale_rows=None, scale_mma=packed.weight.scale_mma, values_tiled=None),
        in_features=packed.in_features, padded_in_features=packed.padded_in_features, out_features=packed.out_features,
    )
    sub_no_rows = _slice_linear_weight_rows(packed_no_rows, 6144, 6656)
    assert sub_no_rows is not None and sub_no_rows.weight.scale_rows is None
    assert sub_no_rows.weight.scale_mma.untyped_storage().data_ptr() == packed.weight.scale_mma.untyped_storage().data_ptr()

    # Unsupported layouts return None cleanly.
    packed_tiled = blockscaled.MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(values=packed.weight.values, scale_rows=None, scale_mma=packed.weight.scale_mma, values_tiled=packed.weight.values),
        in_features=packed.in_features, padded_in_features=packed.padded_in_features, out_features=packed.out_features,
    )
    assert _slice_linear_weight_rows(packed_tiled, 6144, 6656) is None
    assert _slice_linear_weight_rows(packed, 6140, 6656) is None
    assert _slice_linear_weight_rows(packed, 6144, 6650) is None
    assert _slice_linear_weight_rows(packed, 6144, 6784) is None
    assert _slice_linear_weight_rows(object(), 0, 128) is None


def _run_attn_copy(attn, source, metadata, out):
    out.copy_(attn(source, metadata))


def _run_attn_cache_only(attn, source, metadata):
    attn(source, metadata)


@pytest.mark.parametrize("weight_kind,tokens", [("mxfp8", 512), ("bf16", 512), ("bf16", 8)])
def test_cache_only_prefill_attention_kv_slice_and_aot_replay(weight_kind, tokens):
    """PreparedAttention(cache_only=True) slices KV/index-K on prefill (>=512), preserves <=128 verify, and survives AOT replay."""
    _requires_cuda()
    from b12x.gemm import blockscaled
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.qwen38.attention import (
        PreparedAttention, QSAMetadata, QSAScratch, QSAState, RotaryTables,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(3141 + tokens + (1 if weight_kind == "mxfp8" else 0))
    world_size = 2
    q_heads, kv_heads = 24 // world_size, max(1, 2 // world_size)
    q_width, kv_width = q_heads * 512, kv_heads * 256
    context, pages, slots = 1024, 16, 2

    cfg = SimpleNamespace(
        head_dim=256,
        rms_norm_eps=1e-6,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "rope_theta": 10000000},
    )
    module = torch.nn.Module()
    module.config = cfg
    module.q_norm = Qwen4ExpTextRMSNorm(256, eps=1e-6).to(device=device, dtype=torch.bfloat16).eval()
    module.k_norm = Qwen4ExpTextRMSNorm(256, eps=1e-6).to(device=device, dtype=torch.bfloat16).eval()
    module.q_norm.weight.data.normal_(std=0.2)
    module.k_norm.weight.data.normal_(std=0.2)
    module.indexer = torch.nn.Module()
    module.indexer.q_layernorm = Qwen4ExpTextRMSNorm(128, eps=1e-6).to(device=device, dtype=torch.bfloat16).eval()
    module.indexer.k_layernorm = Qwen4ExpTextRMSNorm(128, eps=1e-6).to(device=device, dtype=torch.bfloat16).eval()
    module.indexer.q_layernorm.weight.data.normal_(std=0.2)
    module.indexer.k_layernorm.weight.data.normal_(std=0.2)

    def make_linear(out_f, in_f):
        if weight_kind == "bf16":
            return (torch.randn((out_f, in_f), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
        w_fp8 = (torch.randn((out_f, in_f), dtype=torch.bfloat16, device=device) * 0.05).to(torch.float8_e4m3fn)
        w_scale = torch.randint(120, 130, (out_f, in_f // 32), dtype=torch.uint8, device=device)
        return blockscaled.pack_mxfp8_linear_weight(w_fp8, w_scale)

    weights = {
        "qkv_proj": make_linear(q_width + 2 * kv_width, 2560),
        "indexer.index_qk_proj": make_linear(640, 2560),
        "o_proj": make_linear(2560, q_heads * 256),
    }

    rotary = RotaryTables.allocate(cfg, context, device)
    source = torch.randn((tokens, 2560), dtype=torch.bfloat16, device=device)
    scratch = QSAScratch.allocate(tokens, device, world_size=world_size)
    metadata = QSAMetadata.allocate(tokens=tokens, batch=1, context=context, device=device)
    ref_state = QSAState.allocate(pages=pages, slots=slots, device=device, draft_tokens=7, kv_heads=kv_heads)
    opt_state = QSAState.allocate(pages=pages, slots=slots, device=device, draft_tokens=7, kv_heads=kv_heads)

    expect_sliced = tokens >= 512
    stream = torch.cuda.Stream(device=device)
    graphs = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            with RecordedPreparationSession(
                device=device,
                checkpoint=f"test_cache_only_{weight_kind}_{tokens}",
                workload_schema=f"test_cache_only_{weight_kind}_{tokens}",
                numerical_policy="default",
                autotune_effort="off",
            ) as session:
                arena = ScratchArena(device, overlap=False)
                session.register_scratch(arena)
                ref_attn = PreparedAttention(
                    module, weights, source, scratch, ref_state, metadata, rotary,
                    session=session, name="ref_attn", draft_tokens=7,
                    workspace=arena, projection_workspace=arena, max_cache_pages=pages, cache_only=False,
                )
                opt_attn = PreparedAttention(
                    module, weights, source, scratch, opt_state, metadata, rotary,
                    session=session, name="opt_attn", draft_tokens=7,
                    workspace=arena, projection_workspace=arena, max_cache_pages=pages, cache_only=True,
                )
                assert ref_attn._kv_only_proj is False and ref_attn._index_k_only_proj is False and ref_attn._kv_only_mrope is False
                assert opt_attn._kv_only_proj is expect_sliced
                assert opt_attn._index_k_only_proj is expect_sliced
                assert opt_attn._kv_only_mrope is expect_sliced
                ref_attn.functional(session=session)
                opt_attn.functional(session=session)
                session.tune(show_progress=False)
                arena.release_preparation()

                ref_out = torch.empty((tokens, 2560), dtype=torch.bfloat16, device=device)

                fwd_cache = ForwardCache(
                    namespace=f"test_cache_only_aot_{weight_kind}_{tokens}",
                    device=device,
                    root=os.path.join(tmpdir, "aot"),
                    compile_workers=1,
                )
                compiled = fwd_cache.prepare_many(
                    {
                        "ref": partial(_run_attn_copy, ref_attn, source, metadata, ref_out),
                        "opt": partial(_run_attn_cache_only, opt_attn, source, metadata),
                    },
                    {"ref": ("ref", weight_kind, tokens), "opt": ("opt", weight_kind, tokens)},
                )
                for key in ("ref", "opt"):
                    with torch.cuda.stream(stream):
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=stream):
                            compiled[key]()
                        stream.synchronize()
                    graphs[key] = g

                # Populate active prefix + trailing inactive rows.
                live = tokens - 3 if tokens >= 8 else tokens
                positions = torch.arange(live, dtype=torch.int64, device=device)
                metadata.main_block_table[0, : (live + 63) // 64].copy_(torch.arange((live + 63) // 64, dtype=torch.int32, device=device))
                metadata.compressed_block_table.copy_(metadata.main_block_table)
                metadata.raw_state_slot_ids[0] = 0
                metadata.request_ids[:live].fill_(0)
                metadata.query_positions[:live].copy_(positions)
                metadata.rope_positions[:live, 0].copy_(positions)
                metadata.rope_positions[:live, 1].copy_(positions + 3)
                metadata.rope_positions[:live, 2].copy_(positions + 7)
                metadata.slot_mapping[:live].copy_(positions)
                metadata.sequence_lengths[0] = live
                metadata.query_start_loc[0] = 0
                metadata.query_start_loc[1] = live
                metadata.num_accepted_tokens[0] = 1
                metadata.is_prefilling[0] = True

                torch.cuda.synchronize(device)
                allocs_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                with torch.cuda.stream(stream):
                    graphs["ref"].replay()
                    graphs["opt"].replay()
                stream.synchronize()
                assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocs_before

                for field in ("raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions"):
                    assert torch.equal(getattr(opt_state, field), getattr(ref_state, field)), field
                for field in ("main_k_cache", "main_v_cache", "compressed_k_cache", "raw_k_ring"):
                    actual = getattr(opt_state, field)
                    expected = getattr(ref_state, field)
                    if weight_kind == "mxfp8" or not expect_sliced:
                        assert torch.equal(actual, expected), (weight_kind, tokens, field)
                    else:
                        rel = ((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)).item()
                        assert rel < 2e-3, (field, rel)
                        if actual.dtype == torch.float8_e4m3fn:
                            # BF16 cuBLAS rounding on a boundary can shift at most 1 E4M3 ULP (<= 12.5% rel).
                            frac_diff = (actual != expected).float().mean().item()
                            assert frac_diff < 1e-3, (field, frac_diff)
                            torch.testing.assert_close(actual.float(), expected.float(), rtol=0.15, atol=0.0625)
                        else:
                            torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)
                assert torch.count_nonzero(opt_state.compressed_k_cache) > 0

                # Inactive replay (0 live rows) must leave all cache and ring buffers bit-for-bit untouched.
                snap = {field: getattr(opt_state, field).clone() for field in opt_state.__dataclass_fields__}
                metadata.request_ids.fill_(-1)
                metadata.query_positions.fill_(-1)
                metadata.rope_positions.fill_(-1)
                metadata.slot_mapping.fill_(-1)
                metadata.query_start_loc.zero_()
                with torch.cuda.stream(stream):
                    graphs["opt"].replay()
                stream.synchronize()
                for field, before_val in snap.items():
                    assert torch.equal(getattr(opt_state, field), before_val), f"inactive mutation in {field}"
        finally:
            stream.synchronize()
            for g in graphs.values():
                g.reset()
