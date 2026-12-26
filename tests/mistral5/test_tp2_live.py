# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live multi-GPU TP2, multimodal vision-to-decoder, and depth-3 MTP verification for Mistral 5.

Exercises the cached NemoChonk Nano checkpoint end to end across three verification tracks:

1. Live two-rank tensor-parallel execution (``world_size=2`` over PCIe peer memory) of the
   40-block ``PreparedMistral5Decoder`` with Shortcut MoE side-stream overlap, FP32 vocabulary
   all-gather, ``PreparedMistral5MTP`` depth-3 rollout, and zero-allocation CUDA graph capture
   and replay, verified against single-GPU TP1 execution on identical prompts.
2. Full-stack multimodal handoff from ``PreparedPixtralVisionEncoder`` into the 40-block
   ``PreparedMistral5Decoder.forward_embeddings`` using Mistral v15 ``[INST]...[/INST]`` framing
   with ``[IMG]`` (10), ``[IMG_BREAK]`` (12), and ``[IMG_END]`` (13) tokens on synthetic
   high-contrast geometric images (``224x224`` and ``448x672``), verified against
   ``ReferencePixtralVisionModel`` feature injection and ``VisionState.inject``.
3. End-to-end depth-3 MTP speculative decoding combining the 40-block decoder in ``mode="verify"``
   (width 4), ``PreparedMistral5MTP``, and ``Mistral5SpeculativeState`` (32-layer GDP recurrent
   commit plus 32-layer causal short-conv rollback) over multi-round real coding and prose
   prompts, verified for exact greedy equivalence against plain token-by-token decoding plus
   CUDA-graph latency benchmarking.
"""

from __future__ import annotations

from datetime import timedelta
import gc
import os
from pathlib import Path
import re
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

DEFAULT_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
    / "snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
)

PIXTRAL_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)

PROMPT_GENERAL = "The capital of France is"
PROMPT_PYTHON = (
    "def fibonacci(n: int) -> int:\n"
    '    """Return the n-th Fibonacci number iteratively."""\n'
    "    if n <= 1:\n"
    "        return n\n"
    "    a, b = 0, 1\n"
    "    for _ in range(2, n + 1):\n"
)
PROMPT_QUICKSORT = (
    "def quicksort(arr: list[int]) -> list[int]:\n"
    '    """Return a sorted copy of arr using quicksort."""\n'
    "    if len(arr) <= 1:\n"
    "        return arr\n"
    "    pivot = arr[len(arr) // 2]\n"
)
PROMPT_PROSE = (
    "In computer science, dynamic programming is an algorithmic paradigm that solves "
    "complex optimization problems by breaking them down into overlapping subproblems. "
    "The two key properties required for dynamic programming are"
)

MIB = 1024**2
GIB = 1024**3


def _snapshot_path() -> Path:
    path = Path(os.environ.get("FLARE_MISTRAL5_SNAPSHOT", str(DEFAULT_SNAPSHOT)))
    if not (path / "params.json").is_file():
        pytest.skip(f"Cached NemoChonk Nano snapshot not present at {path}")
    return path


def _ensure_tests_on_pythonpath() -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    tests_dir = str(Path(__file__).resolve().parents[1])
    for path_entry in (tests_dir, repo_root):
        if path_entry not in sys.path:
            sys.path.insert(0, path_entry)
    current = os.environ.get("PYTHONPATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    for path_entry in (tests_dir, repo_root):
        if path_entry not in parts:
            parts.insert(0, path_entry)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _benchmark_graph(
    graph: torch.cuda.CUDAGraph,
    device: torch.device,
    *,
    stream: torch.cuda.Stream | None = None,
    warmup: int = 10,
    iters: int = 30,
) -> tuple[float, float]:
    """Return ``(median_ms, mean_ms)`` for CUDA graph replay on ``device``."""
    ctx = torch.cuda.stream(stream) if stream is not None else torch.cuda.stream(torch.cuda.current_stream(device))
    with ctx:
        for _ in range(warmup):
            graph.replay()
    if stream is not None:
        stream.synchronize()
    else:
        torch.cuda.synchronize(device)

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    with ctx:
        for i in range(iters):
            starts[i].record()
            graph.replay()
            ends[i].record()
    if stream is not None:
        stream.synchronize()
    else:
        torch.cuda.synchronize(device)
    elapsed = sorted(s.elapsed_time(e) for s, e in zip(starts, ends, strict=True))
    return elapsed[iters // 2], sum(elapsed) / iters


# ---------------------------------------------------------------------------
# Track 1: Live 2-GPU TP2 full 40-block backbone + MTP vs single-GPU TP1
# ---------------------------------------------------------------------------


class _TP2MTPCollectives:
    """Fixed-shape PCIe AllReduce and AllGather callbacks for TP2 ``PreparedMistral5MTP``."""

    def __init__(
        self,
        *,
        ar_runtime,
        ag_runtime,
        session,
        coordinator,
        device: torch.device,
        max_batch_size: int,
        max_prefill_tokens: int,
        dim: int,
        latent_dim: int,
        local_vocab: int,
        vocab_size: int,
        name: str = "m5.mtp.tp2",
    ) -> None:
        from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedAllReduce

        self._ar_ops: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, PreparedAllReduce]] = {}
        shapes = sorted(
            {
                (max_batch_size, dim),
                (max_batch_size, latent_dim),
                (max_prefill_tokens, dim),
                (max_prefill_tokens, latent_dim),
            }
        )
        for rows, cols in shapes:
            send_buf = torch.zeros((rows, cols), dtype=torch.bfloat16, device=device)
            recv_buf = torch.zeros((rows, cols), dtype=torch.bfloat16, device=device)
            op = PreparedAllReduce(
                send_buf,
                recv_buf,
                runtime=ar_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.ar_{rows}x{cols}",
            )
            self._ar_ops[(rows, cols)] = (send_buf, recv_buf, op)

        self._ag_send = torch.zeros((max_batch_size, local_vocab), dtype=torch.float32, device=device)
        self._ag_recv = torch.zeros((max_batch_size, vocab_size), dtype=torch.float32, device=device)
        self._ag_op = PreparedAllGather(
            self._ag_send,
            self._ag_recv,
            runtime=ag_runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.vocab_ag",
        )

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        key = (int(tensor.shape[0]), int(tensor.shape[1]))
        send_buf, recv_buf, op = self._ar_ops[key]
        send_buf.copy_(tensor)
        op(send_buf, recv_buf)
        return recv_buf

    def vocab_all_gather(self, local_logits: torch.Tensor, full_out: torch.Tensor) -> torch.Tensor:
        self._ag_send.copy_(local_logits)
        self._ag_op(self._ag_send, full_out)
        return full_out


def _tp1_reference_worker(rank: int, snap_str: str, prompts_encoded: list[list[int]], decode_steps: int, out_path: str):
    """Run full 40-block TP1 backbone + MTP on logical cuda:0 (physical GPU 2) in an isolated process."""
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5.decoder import (
        DecoderWorkspaces,
        Mistral5Metadata,
        PreparedMistral5Decoder,
    )
    from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5Weights, inspect_mistral5_checkpoint
    from ignition.preparation.scratch import ScratchArena

    assert rank == 0
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    torch.cuda.reset_peak_memory_stats(device)

    snap = Path(snap_str)
    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config

    weights = Mistral5Weights.load(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        include_mtp=True,
        prepare_b12x_moe=True,
    )
    torch.cuda.synchronize(device)
    vram_weights = torch.cuda.memory_allocated(device)

    prefill_cap = 64
    max_pages = 8
    pool = Mistral5StatePool.for_model(cfg, slots=4, pages=max_pages, device=device, include_mtp=True)
    mtp_view = pool.mtp()
    mtp_pool = MTPPool.from_views(mtp_view.key_cache, mtp_view.value_cache, mtp_view.index_k_cache)
    vram_pool = torch.cuda.memory_allocated(device)

    meta_pre = Mistral5Metadata.allocate(prefill_cap, 1, max_pages, device, shared_page_table=True, logit_rows=1)
    meta_dec = Mistral5Metadata.allocate(1, 1, max_pages, device, shared_page_table=False)
    ws_pre = DecoderWorkspaces.create(device, stream_overlap=True)
    ws_dec = DecoderWorkspaces.create(device, stream_overlap=True)
    ws_mtp = ScratchArena(device)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        dec_pre = PreparedMistral5Decoder(
            weights,
            pool,
            meta_pre,
            mode="prefill",
            session=session,
            workspace=ws_pre.main,
            moe_workspace=ws_pre.moe,
            stream_overlap=True,
            compute_logits=True,
            name="tp1.prefill",
        )
        dec_dec = PreparedMistral5Decoder(
            weights,
            pool,
            meta_dec,
            mode="decode",
            session=session,
            workspace=ws_dec.main,
            moe_workspace=ws_dec.moe,
            stream_overlap=True,
            compute_logits=True,
            name="tp1.decode",
        )
        assert weights.mtp is not None
        mtp = PreparedMistral5MTP(
            cfg,
            weights.mtp,
            weights.embedding,
            weights.lm_head,
            mtp_pool,
            max_batch_size=1,
            max_prefill_tokens=prefill_cap,
            max_pages_per_seq=max_pages,
            shard=TensorParallelShard(0, 1),
            session=session,
            workspace=ws_mtp,
            name="tp1.mtp",
        )
        session.freeze()
        ws_pre.finalize()
        ws_pre.freeze()
        ws_dec.finalize()
        ws_dec.freeze()
        ws_mtp.finalize()
        ws_mtp.freeze()

        torch.cuda.synchronize(device)
        vram_prepared = torch.cuda.memory_allocated(device)

        prompt_results = []
        mtp_result = None
        page_table = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0)

        for p_idx, prompt_ids in enumerate(prompts_encoded):
            plen = len(prompt_ids)
            pool.clear_for_preparation()
            mtp_pool.zero_()
            meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=1)
            logits_pre, hidden_pre = dec_pre()
            assert logits_pre is not None
            prefill_logits = logits_pre[0].detach().float().cpu()
            first_tok = int(logits_pre[0].argmax().item())
            prompt_hiddens = hidden_pre[:plen].clone()

            if p_idx == 1:
                prompt_t = torch.tensor(prompt_ids, dtype=torch.int64, device=device)
                mtp.absorb(prompt_t[1:plen], prompt_hiddens[: plen - 1], page_table=page_table[0], start_position=0)
                r_out = mtp.rollout(
                    torch.tensor([first_tok], dtype=torch.int64, device=device),
                    prompt_hiddens[plen - 1 : plen],
                    positions=torch.tensor([plen - 1], dtype=torch.int64, device=device),
                    page_table=page_table,
                    depth=3,
                )
                mtp_result = {
                    "draft_tokens": r_out.draft_tokens[0].detach().cpu(),
                    "hidden_states": r_out.hidden_states[0].detach().float().cpu(),
                }

            generated = [first_tok]
            step_logits = []
            pos = plen
            for _ in range(decode_steps):
                meta_dec.populate_single_sequence([generated[-1]], start_pos=pos, state_slot=1, fresh=False)
                logits_step, _ = dec_dec()
                assert logits_step is not None
                step_logits.append(logits_step[0].detach().float().cpu())
                generated.append(int(logits_step[0].argmax().item()))
                pos += 1

            prompt_results.append(
                {
                    "prefill_logits": prefill_logits,
                    "step_logits": torch.stack(step_logits, dim=0),
                    "generated": generated,
                }
            )

        # Capture decode CUDA graph on TP1 and measure steady-state decode latency.
        p0_ids = prompts_encoded[0]
        pool.clear_for_preparation()
        meta_pre.populate_single_sequence(p0_ids, start_pos=0, state_slot=1)
        dec_pre()
        meta_dec.populate_single_sequence([prompt_results[0]["generated"][0]], start_pos=len(p0_ids), state_slot=1, fresh=False)
        dec_dec()
        torch.cuda.synchronize(device)

        dec_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(dec_graph):
            dec_dec()
        torch.cuda.synchronize(device)

        alloc0 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        dec_graph.replay()
        torch.cuda.synchronize(device)
        alloc1 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc1 == alloc0, f"TP1 decode graph replay allocated {alloc1 - alloc0} objects"

        dec_median_ms, dec_mean_ms = _benchmark_graph(dec_graph, device)
        dec_graph.reset()

        # Benchmark TP1 MTP depth-3 rollout graph.
        p1_ids = prompts_encoded[1]
        p1_len = len(p1_ids)
        pool.clear_for_preparation()
        mtp_pool.zero_()
        meta_pre.populate_single_sequence(p1_ids, start_pos=0, state_slot=1)
        logits_p1, hid_p1 = dec_pre()
        assert logits_p1 is not None
        p1_t = torch.tensor(p1_ids, dtype=torch.int64, device=device)
        mtp.absorb(p1_t[1:p1_len], hid_p1[: p1_len - 1].clone(), page_table=page_table[0], start_position=0)
        g_tok = torch.tensor([int(logits_p1[0].argmax().item())], dtype=torch.int64, device=device)
        g_hid = hid_p1[p1_len - 1 : p1_len].clone()
        g_pos = torch.tensor([p1_len - 1], dtype=torch.int64, device=device)
        g_draft = torch.zeros((1, 3), dtype=torch.int64, device=device)
        g_out_hid = torch.zeros((1, 3, cfg.dim), dtype=torch.bfloat16, device=device)
        mtp.rollout(g_tok, g_hid, positions=g_pos, page_table=page_table, depth=3, out_draft_tokens=g_draft, out_hidden=g_out_hid)
        torch.cuda.synchronize(device)
        mtp_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(mtp_graph):
            mtp.rollout(g_tok, g_hid, positions=g_pos, page_table=page_table, depth=3, out_draft_tokens=g_draft, out_hidden=g_out_hid)
        torch.cuda.synchronize(device)
        mtp_median_ms, mtp_mean_ms = _benchmark_graph(mtp_graph, device)
        mtp_graph.reset()

        vram_peak = torch.cuda.max_memory_allocated(device)
        vram_reserved = torch.cuda.memory_reserved(device)

        torch.save(
            {
                "prompts": prompt_results,
                "mtp": mtp_result,
                "decode_median_ms": dec_median_ms,
                "decode_mean_ms": dec_mean_ms,
                "mtp_rollout_median_ms": mtp_median_ms,
                "mtp_rollout_mean_ms": mtp_mean_ms,
                "vram": {
                    "weights_bytes": vram_weights,
                    "pool_bytes": vram_pool - vram_weights,
                    "prep_ws_bytes": vram_prepared - vram_pool,
                    "peak_bytes": vram_peak,
                    "reserved_bytes": vram_reserved,
                },
            },
            out_path,
        )
        dec_pre.close()
        dec_dec.close()


def _tp2_live_worker(
    rank: int,
    snap_str: str,
    rendezvous: str,
    prompts_encoded: list[list[int]],
    decode_steps: int,
    out_prefix: str,
):
    """Run full 40-block live TP2 backbone + MTP with real PCIe collectives and CUDA graphs."""
    from hyperflare_recipes.components.collectives import create_all_gather_runtime, create_all_reduce_runtime
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5.decoder import (
        DecoderWorkspaces,
        Mistral5Metadata,
        PreparedMistral5Decoder,
    )
    from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5Weights, inspect_mistral5_checkpoint
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.cuda.reset_peak_memory_stats(device)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=10),
    )
    try:
        snap = Path(snap_str)
        manifest = inspect_mistral5_checkpoint(snap)
        cfg = manifest.config
        shard = TensorParallelShard(rank, 2)

        weights = Mistral5Weights.load(
            manifest,
            device,
            shard=shard,
            include_mtp=True,
            prepare_b12x_moe=True,
        )
        torch.cuda.synchronize(device)
        vram_weights = torch.cuda.memory_allocated(device)

        prefill_cap = 64
        max_pages = 8
        max_slots = 4
        pool = Mistral5StatePool.for_model(
            cfg,
            slots=max_slots,
            pages=max_pages,
            device=device,
            shard=shard,
            speculative_tokens=3,
            include_mtp=True,
        )
        mtp_view = pool.mtp()
        mtp_pool = MTPPool.from_views(mtp_view.key_cache, mtp_view.value_cache, mtp_view.index_k_cache)
        vram_pool = torch.cuda.memory_allocated(device)

        with CoreStorage(rank=rank, world=2, device=rank) as storage:
            coord = CollectivePreparation(dist.group.WORLD)
            ar_rt = create_all_reduce_runtime(
                dist.group.WORLD,
                device,
                max_tokens=prefill_cap,
                hidden_size=cfg.dim,
                ipc=storage.peer_storage,
            )
            # PreparedAllGather transports FP32 logits via two BF16 lanes per float32.
            # max_rows=4 covers 1-row prefill/decode/MTP and 4-row depth-3 target verification.
            ag_rt = create_all_gather_runtime(
                dist.group.WORLD,
                device,
                max_rows=4,
                columns=2 * cfg.vocab_size,
                ipc=storage.peer_storage,
            )
            dec_pre = dec_dec = dec_ver = emb_rt = None
            try:
                from hyperflare_recipes.recipes.mistral5.gdp import GDPMultiLayerRecords
                from tests.mistral5._helpers import Mistral5SpeculativeState

                meta_pre = Mistral5Metadata.allocate(
                    prefill_cap, 1, max_pages, device, shared_page_table=True, logit_rows=1
                )
                meta_dec = Mistral5Metadata.allocate(1, 1, max_pages, device, shared_page_table=False)
                meta_ver = Mistral5Metadata.allocate(4, 1, max_pages, device, shared_page_table=False)
                ws_pre = DecoderWorkspaces.create(device, stream_overlap=True, runtime=ar_rt)
                ws_dec = DecoderWorkspaces.create(device, stream_overlap=True, runtime=ar_rt)
                ws_ver = DecoderWorkspaces.create(device, stream_overlap=True, runtime=ar_rt)
                ws_mtp = ScratchArena(device)
                ws_spec = ScratchArena(device)

                local_vocab = cfg.vocab_size // 2

                with RecordedPreparationSession(
                    device=device,
                    checkpoint="mistral5-tp2-live",
                    workload_schema="tp2-40block-mtp",
                    numerical_policy="default",
                    coordinator=coord,
                    autotune_effort="off",
                ) as session:
                    spec_state = Mistral5SpeculativeState(
                        cfg,
                        max_seqs=1,
                        max_state_slots=max_slots,
                        device=device,
                        max_width=4,
                        shard=shard,
                        null_state_index=0,
                        state_indices_dtype=torch.int64,
                        allocate_conv_verify_inputs=False,
                        session=session,
                        workspace=ws_spec,
                        name="tp2.spec",
                    )
                    decoder_gdp_records = GDPMultiLayerRecords(
                        delta_cache=spec_state.gdp_records.delta_cache,
                        k_cache=spec_state.gdp_records.k_cache,
                        decay_cache=spec_state.gdp_records.decay_cache,
                    )
                    dec_pre = None
                    dec_dec = None
                    dec_ver = None
                    emb_rt = create_all_gather_runtime(
                        dist.group.WORLD,
                        device,
                        max_rows=prefill_cap,
                        columns=cfg.dim,
                        ipc=storage.peer_storage,
                    )
                    dec_pre = PreparedMistral5Decoder(
                        weights,
                        pool,
                        meta_pre,
                        mode="prefill",
                        session=session,
                        workspace=ws_pre.main,
                        moe_workspace=ws_pre.moe,
                        stream_overlap=True,
                        compute_logits=True,
                        runtime=ar_rt,
                        vocabulary_runtime=ag_rt,
                        embedding_runtime=emb_rt,
                        coordinator=coord,
                        name="tp2.prefill",
                    )
                    dec_dec = PreparedMistral5Decoder(
                        weights,
                        pool,
                        meta_dec,
                        mode="decode",
                        session=session,
                        workspace=ws_dec.main,
                        moe_workspace=ws_dec.moe,
                        stream_overlap=True,
                        compute_logits=True,
                        runtime=ar_rt,
                        vocabulary_runtime=ag_rt,
                        embedding_runtime=emb_rt,
                        coordinator=coord,
                        name="tp2.decode",
                    )
                    dec_ver = PreparedMistral5Decoder(
                        weights,
                        pool,
                        meta_ver,
                        mode="verify",
                        session=session,
                        workspace=ws_ver.main,
                        moe_workspace=ws_ver.moe,
                        stream_overlap=True,
                        max_width=4,
                        gdp_records=decoder_gdp_records,
                        compute_logits=True,
                        runtime=ar_rt,
                        vocabulary_runtime=ag_rt,
                        embedding_runtime=emb_rt,
                        coordinator=coord,
                        name="tp2.verify",
                    )

                    mtp_comm = _TP2MTPCollectives(
                        ar_runtime=ar_rt,
                        ag_runtime=ag_rt,
                        session=session,
                        coordinator=coord,
                        device=device,
                        max_batch_size=1,
                        max_prefill_tokens=prefill_cap,
                        dim=cfg.dim,
                        latent_dim=cfg.moe.expert_latent_dim,
                        local_vocab=local_vocab,
                        vocab_size=cfg.vocab_size,
                        name="tp2.mtp",
                    )
                    assert weights.mtp is not None
                    mtp = PreparedMistral5MTP(
                        cfg,
                        weights.mtp,
                        weights.embedding,
                        weights.lm_head,
                        mtp_pool,
                        max_batch_size=1,
                        max_prefill_tokens=prefill_cap,
                        max_pages_per_seq=max_pages,
                        shard=shard,
                        session=session,
                        workspace=ws_mtp,
                        all_reduce=mtp_comm.all_reduce,
                        vocab_all_gather=mtp_comm.vocab_all_gather,
                        embedding_runtime=emb_rt,
                        coordinator=coord,
                        name="tp2.mtp",
                    )

                    session.tune(show_progress=False)
                    ws_pre.finalize()
                    ws_pre.freeze()
                    ws_dec.finalize()
                    ws_dec.freeze()
                    ws_ver.finalize()
                    ws_ver.freeze()
                    ws_mtp.finalize()
                    ws_mtp.freeze()
                    ws_spec.finalize()
                    ws_spec.freeze()

                    gdp_views = pool.gdp_states()
                    spec_state.bind_recurrent_states([view.recurrent_state for view in gdp_views])
                    spec_state.bind_conv_states([view.conv_state for view in gdp_views])
                    qsl_ver_t = torch.tensor([0, 4], dtype=torch.int32, device=device)
                    spec_state.source_state_indices.fill_(3)
                    spec_state.final_state_indices.fill_(3)
                    spec_state.accepted_lens.fill_(3)
                    spec_state.num_seqs.fill_(1)

                    torch.cuda.synchronize(device)
                    vram_prepared = torch.cuda.memory_allocated(device)

                    assert dec_pre.scratch.logits is not None
                    assert dec_dec.scratch.logits is not None
                    assert dec_ver.scratch.logits is not None
                    pre_full_logits = dec_pre.scratch.logits
                    dec_full_logits = dec_dec.scratch.logits

                    def run_prefill_step() -> tuple[torch.Tensor, torch.Tensor]:
                        logits, hid = dec_pre()
                        assert logits is not None
                        return logits, hid

                    def run_decode_step() -> tuple[torch.Tensor, torch.Tensor]:
                        logits, hid = dec_dec()
                        assert logits is not None
                        return logits, hid

                    def run_verify_commit_step() -> tuple[torch.Tensor, torch.Tensor]:
                        spec_state.prepare_verify_round()
                        logits, hid = dec_ver()
                        assert logits is not None
                        spec_state.commit_round(
                            use_conv_tail=True,
                            target_hidden=hid,
                            query_start_loc=qsl_ver_t,
                        )
                        return logits, hid

                    # Warm up and capture prefill, decode, and MTP rollout CUDA graphs on a non-default stream.
                    stream = torch.cuda.Stream(device=device)
                    stream.wait_stream(torch.cuda.current_stream(device))
                    page_table = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0)

                    # Warmup prefill + decode on capture stream.
                    pool.clear_for_preparation()
                    meta_pre.populate_single_sequence(prompts_encoded[0], start_pos=0, state_slot=1)
                    dist.barrier()
                    with torch.cuda.stream(stream):
                        logits_warm, _ = run_prefill_step()
                    stream.synchronize()

                    meta_dec.populate_single_sequence(
                        [int(logits_warm[0].argmax().item())],
                        start_pos=len(prompts_encoded[0]),
                        state_slot=1,
                        fresh=False,
                    )
                    dist.barrier()
                    with torch.cuda.stream(stream):
                        run_decode_step()
                    stream.synchronize()

                    # Capture prefill graph.
                    pool.clear_for_preparation()
                    meta_pre.populate_single_sequence(prompts_encoded[0], start_pos=0, state_slot=1)
                    pre_graph = torch.cuda.CUDAGraph()
                    dist.barrier()
                    with ar_rt.capture(stream=stream), session.capture(), torch.cuda.graph(pre_graph, stream=stream):
                        run_prefill_step()
                    stream.synchronize()

                    # Capture decode graph.
                    meta_dec.populate_single_sequence(
                        [int(pre_full_logits[0].argmax().item())],
                        start_pos=len(prompts_encoded[0]),
                        state_slot=1,
                        fresh=False,
                    )
                    dec_graph = torch.cuda.CUDAGraph()
                    dist.barrier()
                    with ar_rt.capture(stream=stream), session.capture(), torch.cuda.graph(dec_graph, stream=stream):
                        run_decode_step()
                    stream.synchronize()

                    # Warmup + capture TP2 verify4 + 32-layer GDP/conv commit graph on slot 3.
                    meta_ver.populate_single_sequence(
                        prompts_encoded[0][:4],
                        start_pos=len(prompts_encoded[0]),
                        state_slot=3,
                        fresh=False,
                        accepted_tokens=1,
                    )
                    dist.barrier()
                    with torch.cuda.stream(stream):
                        run_verify_commit_step()
                    stream.synchronize()

                    ver_graph = torch.cuda.CUDAGraph()
                    dist.barrier()
                    with ar_rt.capture(stream=stream), session.capture(), torch.cuda.graph(ver_graph, stream=stream):
                        run_verify_commit_step()
                    stream.synchronize()

                    # Warmup + capture TP2 MTP depth-3 rollout graph.
                    g_mtp_tok = torch.zeros((1,), dtype=torch.int64, device=device)
                    g_mtp_hid = torch.zeros((1, cfg.dim), dtype=torch.bfloat16, device=device)
                    g_mtp_pos = torch.zeros((1,), dtype=torch.int64, device=device)
                    g_mtp_draft = torch.zeros((1, 3), dtype=torch.int64, device=device)
                    g_mtp_out_hid = torch.zeros((1, 3, cfg.dim), dtype=torch.bfloat16, device=device)
                    mtp_pool.zero_()
                    dist.barrier()
                    with torch.cuda.stream(stream):
                        mtp.rollout(
                            g_mtp_tok,
                            g_mtp_hid,
                            positions=g_mtp_pos,
                            page_table=page_table,
                            depth=3,
                            out_draft_tokens=g_mtp_draft,
                            out_hidden=g_mtp_out_hid,
                        )
                    stream.synchronize()

                    mtp_graph = torch.cuda.CUDAGraph()
                    dist.barrier()
                    with ar_rt.capture(stream=stream), session.capture(), torch.cuda.graph(mtp_graph, stream=stream):
                        mtp.rollout(
                            g_mtp_tok,
                            g_mtp_hid,
                            positions=g_mtp_pos,
                            page_table=page_table,
                            depth=3,
                            out_draft_tokens=g_mtp_draft,
                            out_hidden=g_mtp_out_hid,
                        )
                    stream.synchronize()
                    session.freeze()

                    # Execute both prompts via captured CUDA graph replay and check zero allocations.
                    prompt_results = []
                    mtp_eager_result = None
                    mtp_graph_result = None
                    alloc_deltas: dict[str, int] = {}

                    for p_idx, prompt_ids in enumerate(prompts_encoded):
                        plen = len(prompt_ids)
                        eager_pre_cos = None
                        if p_idx == 0:
                            # Verify eager prefill matches captured prefill before populating slot 1 for decode.
                            pool.clear_for_preparation()
                            meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=2)
                            dist.barrier()
                            with torch.cuda.stream(stream):
                                eager_logits_p0, _ = run_prefill_step()
                            stream.synchronize()
                            eager_logits_p0 = eager_logits_p0[0].detach().clone()

                        pool.clear_for_preparation()
                        mtp_pool.zero_()
                        meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=1)
                        pre_full_logits.fill_(float("nan"))

                        torch.cuda.synchronize(device)
                        alloc0 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                        dist.barrier()
                        with torch.cuda.stream(stream):
                            pre_graph.replay()
                        stream.synchronize()
                        alloc1 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                        alloc_deltas[f"prefill_p{p_idx}"] = alloc1 - alloc0

                        prefill_logits = pre_full_logits[0].detach().float().cpu()
                        first_tok = int(pre_full_logits[0].argmax().item())
                        prompt_hiddens = dec_pre.scratch.final_hidden[:plen].clone()
                        if p_idx == 0:
                            eager_pre_cos = _cosine(eager_logits_p0, pre_full_logits[0])

                        if p_idx == 1:
                            prompt_t = torch.tensor(prompt_ids, dtype=torch.int64, device=device)
                            dist.barrier()
                            with torch.cuda.stream(stream):
                                mtp.absorb(
                                    prompt_t[1:plen],
                                    prompt_hiddens[: plen - 1],
                                    page_table=page_table[0],
                                    start_position=0,
                                )
                            stream.synchronize()

                            g_mtp_tok.fill_(first_tok)
                            g_mtp_hid.copy_(prompt_hiddens[plen - 1 : plen])
                            g_mtp_pos.fill_(plen - 1)
                            g_mtp_draft.zero_()
                            g_mtp_out_hid.zero_()

                            # Eager rollout.
                            dist.barrier()
                            with torch.cuda.stream(stream):
                                eager_r = mtp.rollout(
                                    g_mtp_tok,
                                    g_mtp_hid,
                                    positions=g_mtp_pos,
                                    page_table=page_table,
                                    depth=3,
                                )
                            stream.synchronize()
                            mtp_eager_result = {
                                "draft_tokens": eager_r.draft_tokens[0].detach().cpu(),
                                "hidden_states": eager_r.hidden_states[0].detach().float().cpu(),
                            }

                            # Re-absorb cleanly, then replay captured MTP rollout graph with zero allocations.
                            mtp_pool.zero_()
                            dist.barrier()
                            with torch.cuda.stream(stream):
                                mtp.absorb(
                                    prompt_t[1:plen],
                                    prompt_hiddens[: plen - 1],
                                    page_table=page_table[0],
                                    start_position=0,
                                )
                            stream.synchronize()

                            torch.cuda.synchronize(device)
                            m_alloc0 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                            dist.barrier()
                            with torch.cuda.stream(stream):
                                mtp_graph.replay()
                            stream.synchronize()
                            m_alloc1 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                            alloc_deltas["mtp_rollout"] = m_alloc1 - m_alloc0
                            mtp_graph_result = {
                                "draft_tokens": g_mtp_draft[0].detach().cpu(),
                                "hidden_states": g_mtp_out_hid[0].detach().float().cpu(),
                            }

                        # 10 greedy decode steps via captured decode CUDA graph.
                        generated = [first_tok]
                        step_logits = []
                        pos = plen
                        dec_alloc_delta = 0
                        for _ in range(decode_steps):
                            meta_dec.populate_single_sequence(
                                [generated[-1]], start_pos=pos, state_slot=1, fresh=False
                            )
                            dec_full_logits.fill_(float("nan"))
                            torch.cuda.synchronize(device)
                            da0 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                            dist.barrier()
                            with torch.cuda.stream(stream):
                                dec_graph.replay()
                            stream.synchronize()
                            da1 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                            dec_alloc_delta += da1 - da0
                            step_logits.append(dec_full_logits[0].detach().float().cpu())
                            generated.append(int(dec_full_logits[0].argmax().item()))
                            pos += 1
                        alloc_deltas[f"decode_p{p_idx}"] = dec_alloc_delta

                        prompt_results.append(
                            {
                                "prefill_logits": prefill_logits,
                                "step_logits": torch.stack(step_logits, dim=0),
                                "generated": generated,
                                "eager_vs_graph_prefill_cos": eager_pre_cos,
                            }
                        )

                    # Verify zero dynamic allocations on TP2 verify4 + commit replay, then benchmark all graphs.
                    torch.cuda.synchronize(device)
                    va0 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    dist.barrier()
                    with torch.cuda.stream(stream):
                        ver_graph.replay()
                    stream.synchronize()
                    va1 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    alloc_deltas["verify4_commit"] = va1 - va0

                    dist.barrier()
                    dec_median_ms, dec_mean_ms = _benchmark_graph(dec_graph, device, stream=stream)
                    dist.barrier()
                    ver_median_ms, ver_mean_ms = _benchmark_graph(ver_graph, device, stream=stream)
                    dist.barrier()
                    mtp_median_ms, mtp_mean_ms = _benchmark_graph(mtp_graph, device, stream=stream)

                    pre_graph.reset()
                    dec_graph.reset()
                    ver_graph.reset()
                    mtp_graph.reset()

                    vram_peak = torch.cuda.max_memory_allocated(device)
                    vram_reserved = torch.cuda.memory_reserved(device)

                    torch.save(
                        {
                            "rank": rank,
                            "prompts": prompt_results,
                            "mtp_eager": mtp_eager_result,
                            "mtp_graph": mtp_graph_result,
                            "alloc_deltas": alloc_deltas,
                            "decode_median_ms": dec_median_ms,
                            "decode_mean_ms": dec_mean_ms,
                            "verify4_commit_median_ms": ver_median_ms,
                            "verify4_commit_mean_ms": ver_mean_ms,
                            "mtp_rollout_median_ms": mtp_median_ms,
                            "mtp_rollout_mean_ms": mtp_mean_ms,
                            "vram": {
                                "weights_bytes": vram_weights,
                                "pool_bytes": vram_pool - vram_weights,
                                "prep_ws_bytes": vram_prepared - vram_pool,
                                "peak_bytes": vram_peak,
                                "reserved_bytes": vram_reserved,
                            },
                        },
                        f"{out_prefix}.rank{rank}.pt",
                    )
            finally:
                for dec in (dec_pre, dec_dec, dec_ver):
                    if dec is not None:
                        dec.close()
                if emb_rt is not None:
                    emb_rt.close()
                ag_rt.close()
                ar_rt.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and two assigned GPUs",
)
def test_tp2_live_40block_backbone_mtp_graph_and_tp1_parity(tmp_path) -> None:
    """Verify full 40-block live TP2 + MTP CUDA graphs against single-GPU TP1 on real weights."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least two CUDA devices in CUDA_VISIBLE_DEVICES")

    from tests.mistral5._helpers import TekkenOracle

    snap = _snapshot_path()
    _ensure_tests_on_pythonpath()
    tokenizer = TekkenOracle(snap / "tekken.json")

    bos = tokenizer.special_to_id["<s>"]
    prompts_raw = [PROMPT_GENERAL, PROMPT_PYTHON]
    prompts_encoded = [[bos, *tokenizer.encode(p)] for p in prompts_raw]
    assert all(4 <= len(ids) <= 64 for ids in prompts_encoded)
    decode_steps = 10

    tp1_path = str(tmp_path / "tp1_ref.pt")
    mp.spawn(
        _tp1_reference_worker,
        args=(str(snap), prompts_encoded, decode_steps, tp1_path),
        nprocs=1,
        join=True,
    )

    rendezvous = (tmp_path / "tp2_rendezvous").as_uri()
    tp2_prefix = str(tmp_path / "tp2_live")
    mp.spawn(
        _tp2_live_worker,
        args=(str(snap), rendezvous, prompts_encoded, decode_steps, tp2_prefix),
        nprocs=2,
        join=True,
    )

    tp1 = torch.load(tp1_path, weights_only=False)
    r0 = torch.load(f"{tp2_prefix}.rank0.pt", weights_only=False)
    r1 = torch.load(f"{tp2_prefix}.rank1.pt", weights_only=False)

    # Zero dynamic allocations on both ranks across all captured graphs.
    for rank_data in (r0, r1):
        for label, delta in rank_data["alloc_deltas"].items():
            assert delta == 0, f"Rank {rank_data['rank']} graph {label} allocated {delta} objects"

    # Exact rank-0 / rank-1 agreement on all prompts and MTP rollout.
    for p_idx, prompt_text in enumerate(prompts_raw):
        p_tp1 = tp1["prompts"][p_idx]
        p_r0 = r0["prompts"][p_idx]
        p_r1 = r1["prompts"][p_idx]

        assert p_r0["generated"] == p_r1["generated"], (
            f"Prompt {p_idx}: rank 0 tokens {p_r0['generated']} != rank 1 tokens {p_r1['generated']}"
        )
        torch.testing.assert_close(p_r0["prefill_logits"], p_r1["prefill_logits"], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(p_r0["step_logits"], p_r1["step_logits"], rtol=1e-4, atol=1e-4)
        assert torch.isfinite(p_r0["prefill_logits"]).all()
        assert torch.isfinite(p_r0["step_logits"]).all()

        cos_pre = _cosine(p_r0["prefill_logits"], p_tp1["prefill_logits"])
        step_cosines = [
            _cosine(p_r0["step_logits"][s], p_tp1["step_logits"][s]) for s in range(decode_steps)
        ]
        tp1_text = tokenizer.decode(p_tp1["generated"])
        tp2_text = tokenizer.decode(p_r0["generated"])
        match_count = sum(a == b for a, b in zip(p_r0["generated"], p_tp1["generated"], strict=True))

        mean_step_cos = sum(step_cosines) / len(step_cosines)
        print(
            f"\n[TP2 vs TP1 Prompt {p_idx}] prefill_cos={cos_pre:.6f}, "
            f"mean_step_cos={mean_step_cos:.6f}, min_step_cos={min(step_cosines):.6f}, "
            f"token_match={match_count}/{len(p_tp1['generated'])}\n"
            f"  prompt: {prompt_text!r}\n"
            f"  TP1:    {tp1_text!r} ({p_tp1['generated']})\n"
            f"  TP2:    {tp2_text!r} ({p_r0['generated']})"
        )

        assert cos_pre > 0.995, f"Prompt {p_idx} TP2 vs TP1 prefill cosine too low: {cos_pre}"
        assert p_r0["generated"][0] == p_tp1["generated"][0], (
            f"Prompt {p_idx} first greedy token mismatch: TP2={p_r0['generated'][0]} vs TP1={p_tp1['generated'][0]}"
        )
        # Verify identical greedy trajectory (and check logit margins if a near-tie occurred on step > 0).
        if p_r0["generated"] != p_tp1["generated"]:
            first_div = next(
                i for i, (a, b) in enumerate(zip(p_r0["generated"], p_tp1["generated"], strict=True)) if a != b
            )
            tp1_step_l = p_tp1["step_logits"][first_div - 1]
            margin = float((tp1_step_l[p_tp1["generated"][first_div]] - tp1_step_l[p_r0["generated"][first_div]]).item())
            assert margin < 0.25, (
                f"Prompt {p_idx} non-tie greedy divergence at output {first_div}: "
                f"TP2={p_r0['generated']} vs TP1={p_tp1['generated']} (TP1 margin={margin:.4f})"
            )
        else:
            assert mean_step_cos > 0.99, f"Prompt {p_idx} mean step cosine too low: {mean_step_cos}"
            assert min(step_cosines) > 0.98, f"Prompt {p_idx} min step cosine too low: {min(step_cosines)}"

        if p_idx == 0:
            assert "Paris" in tp2_text, f"Expected Paris completion on TP2, got {tp2_text!r}"
            assert p_r0["eager_vs_graph_prefill_cos"] > 0.998

    # TP2 vs TP1 MTP depth-3 rollout parity & rank agreement.
    assert torch.equal(r0["mtp_eager"]["draft_tokens"], r1["mtp_eager"]["draft_tokens"])
    assert torch.equal(r0["mtp_graph"]["draft_tokens"], r1["mtp_graph"]["draft_tokens"])
    assert torch.equal(r0["mtp_graph"]["draft_tokens"], r0["mtp_eager"]["draft_tokens"])
    mtp_cos_vs_tp1 = _cosine(r0["mtp_graph"]["hidden_states"], tp1["mtp"]["hidden_states"])
    mtp_step0_cos = _cosine(r0["mtp_graph"]["hidden_states"][0], tp1["mtp"]["hidden_states"][0])
    print(
        f"\n[TP2 vs TP1 MTP Depth-3 Rollout] step0_cos={mtp_step0_cos:.6f}, "
        f"depth3_cos={mtp_cos_vs_tp1:.6f}, "
        f"tp2_drafts={r0['mtp_graph']['draft_tokens'].tolist()}, "
        f"tp1_drafts={tp1['mtp']['draft_tokens'].tolist()}"
    )
    assert mtp_step0_cos > 0.99, f"TP2 vs TP1 MTP step-0 hidden cosine={mtp_step0_cos}"
    assert mtp_cos_vs_tp1 > 0.99, f"TP2 vs TP1 MTP depth-3 hidden cosine={mtp_cos_vs_tp1}"
    assert torch.equal(r0["mtp_graph"]["draft_tokens"], tp1["mtp"]["draft_tokens"]), (
        f"TP2 MTP drafts {r0['mtp_graph']['draft_tokens'].tolist()} != "
        f"TP1 MTP drafts {tp1['mtp']['draft_tokens'].tolist()}"
    )

    # Report per-rank VRAM and CUDA-graph decode & speculative-step latencies.
    for label, d in (("TP1 GPU2", tp1), ("TP2 rank0 GPU2", r0), ("TP2 rank1 GPU3", r1)):
        v = d["vram"]
        dec_ms = d["decode_median_ms"]
        mtp_ms = d["mtp_rollout_median_ms"]
        ver_str = ""
        if "verify4_commit_median_ms" in d:
            ver_ms = d["verify4_commit_median_ms"]
            spec_ms = ver_ms + mtp_ms
            ver_str = f", verify4+commit={ver_ms:.3f} ms, spec_round={spec_ms:.3f} ms"
        print(
            f"[{label}] weights={v['weights_bytes'] / GIB:.2f} GiB, "
            f"pool={v['pool_bytes'] / MIB:.1f} MiB, "
            f"prep+ws={v['prep_ws_bytes'] / MIB:.1f} MiB, "
            f"peak={v['peak_bytes'] / GIB:.2f} GiB, "
            f"reserved={v['reserved_bytes'] / GIB:.2f} GiB | "
            f"decode={dec_ms:.3f} ms/tok ({1000.0 / dec_ms:.1f} tok/s), "
            f"mtp_d3={mtp_ms:.3f} ms{ver_str}"
        )


# ---------------------------------------------------------------------------
# Track 2: Full-stack multimodal vision-to-decoder handoff and parity (GPU 2)
# ---------------------------------------------------------------------------


def _make_clip_normalized_pattern(height: int, width: int, kind: str, device: torch.device) -> torch.Tensor:
    """Create a deterministic high-contrast RGB geometric image normalized with Pixtral CLIP stats."""
    rgb = torch.zeros((3, height, width), dtype=torch.float32, device=device)
    if kind == "red_blue_split":
        # Left half pure red, right half pure blue.
        rgb[0, :, : width // 2] = 1.0
        rgb[2, :, width // 2 :] = 1.0
    elif kind == "green_yellow_split":
        # Top half pure green, bottom half pure yellow (R+G).
        rgb[1, : height // 2, :] = 1.0
        rgb[0, height // 2 :, :] = 1.0
        rgb[1, height // 2 :, :] = 1.0
    else:
        raise ValueError(f"Unknown synthetic image pattern: {kind!r}")
    mean = torch.tensor(PIXTRAL_IMAGE_MEAN, dtype=torch.float32, device=device).view(3, 1, 1)
    std = torch.tensor(PIXTRAL_IMAGE_STD, dtype=torch.float32, device=device).view(3, 1, 1)
    return (rgb - mean) / std


def _build_mistral_v15_image_prompt(
    tokenizer,
    *,
    merged_h: int,
    merged_w: int,
    question: str,
) -> tuple[list[int], list[int]]:
    """Build Mistral v15 ``[INST]...[/INST]`` token IDs with row-broken Pixtral image placeholders.

    Returns ``(token_ids, img_positions)`` where ``img_positions`` lists the exact indices of
    ``[IMG]`` (ID 10) tokens in ``token_ids``.
    """
    from hyperflare_recipes.recipes.mistral5.vision import (
        VISION_IMAGE_BREAK_TOKEN_ID,
        VISION_IMAGE_END_TOKEN_ID,
        VISION_IMAGE_TOKEN_ID,
    )

    ids: list[int] = [
        tokenizer.special_to_id["<s>"],
        tokenizer.special_to_id["[MODEL_SETTINGS]"],
        *tokenizer.encode('{"reasoning_effort":"low"}', allow_special=False),
        tokenizer.special_to_id["[/MODEL_SETTINGS]"],
        tokenizer.special_to_id["[INST]"],
    ]
    img_positions: list[int] = []
    for row in range(merged_h):
        for _ in range(merged_w):
            img_positions.append(len(ids))
            ids.append(VISION_IMAGE_TOKEN_ID)
        ids.append(VISION_IMAGE_BREAK_TOKEN_ID if row + 1 < merged_h else VISION_IMAGE_END_TOKEN_ID)
    ids.extend(tokenizer.encode(question, allow_special=False))
    ids.append(tokenizer.special_to_id["[/INST]"])
    return ids, img_positions


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
@torch.no_grad()
def test_multimodal_vision_to_decoder_full_40block_parity() -> None:
    """Verify Pixtral vision features injected into the 40-block Mistral 5 decoder on 224x224 and 448x672 images."""
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.components.paged_batch import BatchInputs
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5.decoder import (
        DecoderWorkspaces,
        Mistral5Metadata,
        PreparedMistral5Decoder,
    )
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
    from tests.mistral5._helpers import TekkenOracle
    from hyperflare_recipes.recipes.mistral5.vision import (
        PreparedPixtralVisionEncoder,
        ReferencePixtralVisionModel,
        VISION_IMAGE_TOKEN_ID,
        VISION_OUT_HIDDEN_SIZE,
        VisionMetadata,
        VisionScratch,
        build_pixtral_rotary_cache,
        load_vision_weights,
        pack_pixtral_image_patches,
    )
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5Weights, inspect_mistral5_checkpoint
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.vision_state import PrefillVisionInputs, VisionState
    from ignition.preparation.scratch import ScratchArena

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    snap = _snapshot_path()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    _cleanup_cuda()

    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config
    tokenizer = TekkenOracle(snap / "tekken.json")

    # Step 1: Run both images through PreparedPixtralVisionEncoder and ReferencePixtralVisionModel.
    cases = [
        ("224x224_red_blue", 224, 224, 256, "red_blue_split", "Describe the colors and layout of this image briefly."),
        (
            "448x672_green_yellow",
            448,
            672,
            4096,
            "green_yellow_split",
            "Describe the colors and layout of this image briefly.",
        ),
    ]

    encoded_features: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]] = {}
    vision_weights = vision_ref = rotary_cache = None
    try:
        vision_weights = load_vision_weights(snap, device)
        vision_ref = ReferencePixtralVisionModel.from_checkpoint(snap, device)
        rotary_cache = build_pixtral_rotary_cache(vision_weights.spec, device)

        for label, h, w, cap, pattern, question in cases:
            img = _make_clip_normalized_pattern(h, w, pattern, device)
            ref_feats = vision_ref.forward([img], use_eager_attention=False).detach().clone()
            ref_eager = vision_ref.forward([img], use_eager_attention=True).detach().clone()
            ref_spread_cos = _cosine(ref_feats, ref_eager)

            pixels, positions = pack_pixtral_image_patches(img)
            n_patches = int(pixels.shape[0])
            n_merged = n_patches // 4
            assert ref_feats.shape == (n_merged, cfg.dim)

            v_scratch = VisionScratch.allocate(cap, device)
            v_meta = VisionMetadata.allocate(cap, 1, device)
            v_arena = ScratchArena(device)
            with PreparationSession(device=device, autotune=False, compile_workers=0) as v_session:
                encoder = PreparedPixtralVisionEncoder(
                    vision_weights,
                    v_scratch,
                    v_meta,
                    session=v_session,
                    name=f"m5.mm.vision.{cap}",
                    attention_workspace=v_arena,
                    rotary_cache=rotary_cache,
                )
                v_arena.finalize()
                v_session.freeze()

                pix_buf = torch.zeros((cap, 588), dtype=torch.float32, device=device)
                pix_buf[:n_patches].copy_(pixels)
                run_meta = VisionMetadata.allocate(cap, 1, device)
                run_meta.position_ids[:n_patches].copy_(positions)
                run_meta.cu_seqlens[1] = n_patches
                run_meta.num_patches.fill_(n_patches)
                prep_feats = encoder(pix_buf, run_meta)[:n_merged].detach().clone()

            feat_cos = _cosine(prep_feats, ref_feats)
            feat_mean_abs = float((prep_feats.float() - ref_feats.float()).abs().mean().item())
            ref_rel_spread = float(
                (ref_feats.float() - ref_eager.float()).norm().item() / max(ref_eager.float().norm().item(), 1e-12)
            )
            prep_rel_eager = float(
                (prep_feats.float() - ref_eager.float()).norm().item() / max(ref_eager.float().norm().item(), 1e-12)
            )
            assert torch.isfinite(prep_feats).all()
            assert prep_rel_eager < ref_rel_spread + 0.08, (
                f"{label}: prepared vs reference eager rel_l2={prep_rel_eager:.4f} exceeds "
                f"reference SDPA vs eager spread={ref_rel_spread:.4f} + 0.08"
            )
            assert feat_mean_abs < 0.02, f"{label}: vision feature mean_abs={feat_mean_abs:.6f}"
            print(
                f"\n[Vision {label} ({h}x{w})] prep_vs_ref_sdpa_cos={feat_cos:.6f} "
                f"(mean_abs={feat_mean_abs:.5f}), ref_sdpa_vs_eager_cos={ref_spread_cos:.6f}, "
                f"prep_rel_eager={prep_rel_eager:.4f}, ref_spread={ref_rel_spread:.4f}"
            )

            merged_h, merged_w = h // 28, w // 28
            assert merged_h * merged_w == n_merged
            prompt_ids, img_positions = _build_mistral_v15_image_prompt(
                tokenizer, merged_h=merged_h, merged_w=merged_w, question=question
            )
            assert len(img_positions) == n_merged
            encoded_features[label] = (
                prep_feats.cpu(),
                ref_feats.cpu(),
                ref_eager.cpu(),
                prompt_ids,
                img_positions,
            )
            del encoder, v_scratch, v_meta, v_arena
    finally:
        vision_weights = None
        vision_ref = None
        rotary_cache = None
        _cleanup_cuda()

    from hyperflare_recipes.components import side_streams

    # Step 2: Load full 40-block Mistral 5 decoder and run continuous embedding injection + greedy decode.
    results: list[dict[str, object]] = []
    weights = pool = dec_pre = dec_dec = None
    tasks_before = set(side_streams._TASKS)
    try:
        weights = Mistral5Weights.load(
            manifest,
            device,
            shard=TensorParallelShard(0, 1),
            include_mtp=False,
            prepare_b12x_moe=True,
        )
        prefill_cap = 512
        max_pages = 16
        pool = Mistral5StatePool.for_model(cfg, slots=5, pages=max_pages, device=device, include_mtp=False)
        meta_pre = Mistral5Metadata.allocate(prefill_cap, 1, max_pages, device, shared_page_table=True, logit_rows=1)
        meta_dec = Mistral5Metadata.allocate(1, 1, max_pages, device, shared_page_table=False)
        ws_pre = DecoderWorkspaces.create(device, stream_overlap=True)
        ws_dec = DecoderWorkspaces.create(device, stream_overlap=True)

        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            dec_pre = PreparedMistral5Decoder(
                weights,
                pool,
                meta_pre,
                mode="prefill",
                session=session,
                workspace=ws_pre.main,
                moe_workspace=ws_pre.moe,
                stream_overlap=True,
                compute_logits=True,
                name="m5.mm.prefill",
            )
            dec_dec = PreparedMistral5Decoder(
                weights,
                pool,
                meta_dec,
                mode="decode",
                session=session,
                workspace=ws_dec.main,
                moe_workspace=ws_dec.moe,
                stream_overlap=True,
                compute_logits=True,
                name="m5.mm.decode",
            )
            session.freeze()
            ws_pre.finalize()
            ws_pre.freeze()
            ws_dec.finalize()
            ws_dec.freeze()

            for label, h, w, _cap, _pattern, _question in cases:
                prep_feats_cpu, ref_feats_cpu, ref_eager_cpu, prompt_ids, img_positions = encoded_features[label]
                prep_feats = prep_feats_cpu.to(device=device, dtype=torch.bfloat16)
                ref_feats = ref_feats_cpu.to(device=device, dtype=torch.bfloat16)
                ref_eager_feats = ref_eager_cpu.to(device=device, dtype=torch.bfloat16)
                plen = len(prompt_ids)
                assert plen <= prefill_cap

                tok_t = torch.tensor(prompt_ids, dtype=torch.int64, device=device)
                base_emb = torch.zeros((prefill_cap, cfg.dim), dtype=torch.bfloat16, device=device)
                base_emb[:plen].copy_(weights.embedding[tok_t])

                # Inject prepared Pixtral features at every [IMG] position.
                img_idx_t = torch.tensor(img_positions, dtype=torch.int64, device=device)
                emb_prep = base_emb.clone()
                emb_prep[img_idx_t] = prep_feats

                # Verify VisionState.inject produces bit-for-bit identical continuous embeddings.
                n_merged = int(prep_feats.shape[0])
                requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=2)
                batch = BatchInputs.allocate(prefill_cap, 1, device, capacity=2)
                prefill_v = PrefillVisionInputs.allocate(prefill_cap, device)
                v_state = VisionState(
                    batch,
                    prefill_v,
                    requests,
                    image_token=VISION_IMAGE_TOKEN_ID,
                    features=max(512, n_merged),
                    hidden=VISION_OUT_HIDDEN_SIZE,
                    image_slots=1,
                )
                requests.generation[1] = 1
                requests.status[1] = 1
                v_state.generation[1] = 1
                v_state.count[1] = n_merged
                v_state.feature_slot.zero_()
                v_state.arena[0, :n_merged].copy_(prep_feats)
                batch.row_slot_ids[0] = 1
                batch.row_generations[0] = 1
                batch.token_ids.zero_()
                batch.token_ids[:plen].copy_(tok_t)
                prefill_v.vision_token_indices.fill_(-1)
                for feat_i, tok_pos in enumerate(img_positions):
                    prefill_v.vision_token_indices[tok_pos] = feat_i
                assert bool(
                    v_state.validate_prefill(
                        batch.token_ids, torch.tensor([plen], dtype=torch.int32, device=device)
                    ).item()
                )
                emb_vstate = base_emb.clone()
                v_state.inject(batch, emb_vstate)
                torch.testing.assert_close(emb_vstate[:plen], emb_prep[:plen], rtol=0, atol=0)

                emb_ref_sdpa = base_emb.clone()
                emb_ref_sdpa[img_idx_t] = ref_feats
                emb_ref_eager = base_emb.clone()
                emb_ref_eager[img_idx_t] = ref_eager_feats

                # Prefill via PreparedMistral5Decoder.forward_embeddings (prepared features).
                pool.clear_for_preparation()
                meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=1)
                logits_prep, _ = dec_pre.forward_embeddings(emb_prep)
                assert logits_prep is not None and torch.isfinite(logits_prep).all()
                prefill_logits_prep = logits_prep[0].detach().clone()

                # Greedy decode 48 tokens from the prepared multimodal prefill state.
                generated = [int(prefill_logits_prep.argmax().item())]
                pos = plen
                eos_id = tokenizer.special_to_id["</s>"]
                for _ in range(47):
                    if generated[-1] == eos_id:
                        break
                    meta_dec.populate_single_sequence([generated[-1]], start_pos=pos, state_slot=1, fresh=False)
                    logits_step, _ = dec_dec()
                    assert logits_step is not None and torch.isfinite(logits_step).all()
                    generated.append(int(logits_step[0].argmax().item()))
                    pos += 1

                # Verify VisionState.inject continuous embeddings match manual injection through the 40-block decoder.
                pool.clear_for_preparation()
                meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=2)
                logits_vstate, _ = dec_pre.forward_embeddings(emb_vstate)
                assert logits_vstate is not None and torch.isfinite(logits_vstate).all()
                prefill_logits_vstate = logits_vstate[0].detach().clone()
                cos_vstate = _cosine(prefill_logits_prep, prefill_logits_vstate)

                # Prefill via reference SDPA and eager vision features to measure reference parity and spread.
                pool.clear_for_preparation()
                meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=3)
                logits_ref_sdpa, _ = dec_pre.forward_embeddings(emb_ref_sdpa)
                assert logits_ref_sdpa is not None and torch.isfinite(logits_ref_sdpa).all()
                prefill_logits_ref = logits_ref_sdpa[0].detach().clone()

                pool.clear_for_preparation()
                meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=4)
                logits_ref_eager, _ = dec_pre.forward_embeddings(emb_ref_eager)
                assert logits_ref_eager is not None and torch.isfinite(logits_ref_eager).all()
                cos_ref_sdpa_vs_eager = _cosine(prefill_logits_ref, logits_ref_eager[0])

                # Compare against uninjected [IMG] embeddings to confirm vision features drive logits.
                pool.clear_for_preparation()
                meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=4)
                logits_noimg, _ = dec_pre.forward_embeddings(base_emb)
                assert logits_noimg is not None

                cos_prep_vs_ref = _cosine(prefill_logits_prep, prefill_logits_ref)
                cos_prep_vs_noimg = _cosine(prefill_logits_prep, logits_noimg[0])
                top1_prep = int(prefill_logits_prep.argmax().item())
                top1_ref = int(prefill_logits_ref.argmax().item())
                top1_vstate = int(prefill_logits_vstate.argmax().item())
                decoded_text = tokenizer.decode(generated)
                print(
                    f"\n[Multimodal {label} ({h}x{w}, {n_merged} merged tokens, prompt={plen} tok)] "
                    f"vstate_cos={cos_vstate:.6f}, prep_vs_ref_sdpa_logit_cos={cos_prep_vs_ref:.6f}, "
                    f"ref_sdpa_vs_eager_logit_cos={cos_ref_sdpa_vs_eager:.6f}, "
                    f"prep_vs_noimg_cos={cos_prep_vs_noimg:.6f}, top1_match={top1_prep == top1_ref}\n"
                    f"  output: {decoded_text!r}"
                )
                results.append(
                    {
                        "label": label,
                        "cos_vstate": cos_vstate,
                        "cos_prep_vs_ref": cos_prep_vs_ref,
                        "cos_ref_sdpa_vs_eager": cos_ref_sdpa_vs_eager,
                        "cos_prep_vs_noimg": cos_prep_vs_noimg,
                        "top1_match_ref": top1_prep == top1_ref,
                        "top1_match_vstate": top1_prep == top1_vstate,
                        "unique_tokens": len(set(generated)),
                        "num_tokens": len(generated),
                        "decoded_text": decoded_text,
                    }
                )
                del v_state, requests, batch, prefill_v
    finally:
        for dec in (dec_pre, dec_dec):
            if dec is not None:
                dec.close()
        assert set(side_streams._TASKS) == tasks_before
        dec = None
        dec_pre = None
        dec_dec = None
        session = None
        ws_pre = ws_dec = None
        weights = None
        pool = None
        _cleanup_cuda()
        assert torch.cuda.memory_allocated(device) < 1 << 30, "decoder.close() failed to release pinned GPU weights"

    expected_keywords = {
        "224x224_red_blue": ("red", "blue"),
        "448x672_green_yellow": ("green", "yellow"),
    }
    for r in results:
        label = str(r["label"])
        # emb_vstate[:plen] == emb_prep[:plen] is asserted bit-for-bit above; cos_vstate measures
        # 40-block decoder run-to-run self-consistency under non-deterministic BF16 atomic scatter
        # across 28 512-expert MoE layers.
        assert r["cos_vstate"] > 0.90, f"{label}: VisionState.inject repeat self-consistency cos={r['cos_vstate']}"
        assert r["top1_match_vstate"], f"{label}: VisionState.inject first token disagreed with direct injection"
        ref_floor = min(0.95, float(r["cos_ref_sdpa_vs_eager"]) - 0.06, float(r["cos_vstate"]) - 0.06)
        assert r["cos_prep_vs_ref"] >= max(0.85, ref_floor), (
            f"{label}: prepared vs reference SDPA logit cosine={r['cos_prep_vs_ref']:.6f} "
            f"(ref SDPA vs eager={r['cos_ref_sdpa_vs_eager']:.6f}, repeat={r['cos_vstate']:.6f})"
        )
        assert r["top1_match_ref"], f"{label}: first token mismatch between prepared and reference vision injection"
        assert r["cos_prep_vs_noimg"] < 0.98, (
            f"{label}: vision injection had negligible effect on decoder logits (cos={r['cos_prep_vs_noimg']})"
        )
        assert r["unique_tokens"] >= min(4, int(r["num_tokens"])), (
            f"{label}: collapsed multimodal generation {r['decoded_text']!r}"
        )
        decoded_text = str(r["decoded_text"])
        for kw in expected_keywords[label]:
            assert _mentions_keyword(decoded_text, kw), (
                f"{label}: expected multimodal response to mention whole word {kw!r}, got {decoded_text!r}"
            )


def _mentions_keyword(text: str, keyword: str) -> bool:
    """Match a color keyword on ASCII letter boundaries rather than as a substring (e.g. 'red' in 'colored')."""
    return re.search(rf"(?<![a-zA-Z]){re.escape(keyword)}(?![a-zA-Z])", text, flags=re.IGNORECASE) is not None


def test_mentions_keyword_requires_whole_word_boundaries() -> None:
    assert _mentions_keyword("Left half is red, right half is blue.", "red")
    assert _mentions_keyword("A bright-RED and blue-tinted split.", "red")
    assert _mentions_keyword("Top: green; bottom: yellow.", "yellow")
    assert not _mentions_keyword("A blue colored square.", "red")
    assert not _mentions_keyword("A centered blue square.", "red")
    assert not _mentions_keyword("A checkered blue pattern.", "red")
    assert not _mentions_keyword("A blueish square.", "blue")
    assert not _mentions_keyword("A reddish square.", "red")


# ---------------------------------------------------------------------------
# Track 3: End-to-end depth-3 MTP speculative acceptance, rollback & latency
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
@torch.no_grad()
def test_end_to_end_depth3_mtp_speculative_acceptance_rollback_and_latency() -> None:
    """Verify lossless depth-3 MTP speculative decoding, acceptance rate, and CUDA-graph latency."""
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5.decoder import (
        DecoderWorkspaces,
        Mistral5Metadata,
        PreparedMistral5Decoder,
    )
    from hyperflare_recipes.recipes.mistral5.gdp import GDPMultiLayerRecords
    from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
    from tests.mistral5._helpers import Mistral5SpeculativeState, TekkenOracle
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5Weights, inspect_mistral5_checkpoint
    from ignition.preparation.scratch import ScratchArena

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    snap = _snapshot_path()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    _cleanup_cuda()

    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config
    tokenizer = TekkenOracle(snap / "tekken.json")
    bos = tokenizer.special_to_id["<s>"]

    weights = pool = dec_pre = dec_dec = dec_ver = mtp = spec_state = None
    tasks_before = set(side_streams._TASKS)
    try:
        weights = Mistral5Weights.load(
            manifest,
            device,
            shard=TensorParallelShard(0, 1),
            include_mtp=True,
            prepare_b12x_moe=True,
        )
        assert weights.mtp is not None

        prefill_cap = 128
        max_pages = 16
        max_slots = 6
        pool = Mistral5StatePool.for_model(
            cfg,
            slots=max_slots,
            pages=max_pages,
            device=device,
            speculative_tokens=3,
            include_mtp=True,
        )
        mtp_view = pool.mtp()
        mtp_pool = MTPPool.from_views(mtp_view.key_cache, mtp_view.value_cache, mtp_view.index_k_cache)

        meta_pre = Mistral5Metadata.allocate(prefill_cap, 1, max_pages, device, shared_page_table=True, logit_rows=1)
        meta_dec = Mistral5Metadata.allocate(1, 1, max_pages, device, shared_page_table=False)
        meta_ver = Mistral5Metadata.allocate(4, 1, max_pages, device, shared_page_table=False)

        ws_pre = DecoderWorkspaces.create(device, stream_overlap=True)
        ws_dec = DecoderWorkspaces.create(device, stream_overlap=True)
        ws_ver = DecoderWorkspaces.create(device, stream_overlap=True)
        ws_mtp = ScratchArena(device)
        ws_spec = ScratchArena(device)

        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            spec_state = Mistral5SpeculativeState(
                cfg,
                max_seqs=1,
                max_state_slots=max_slots,
                device=device,
                max_width=4,
                null_state_index=0,
                state_indices_dtype=torch.int64,
                allocate_conv_verify_inputs=False,
                session=session,
                workspace=ws_spec,
                name="m5.spec.state",
            )
            # Share the exact stacked recovery record tensors between PreparedMistral5Decoder(mode="verify")
            # and Mistral5SpeculativeState so verify writes directly into spec_state.gdp_records.
            decoder_gdp_records = GDPMultiLayerRecords(
                delta_cache=spec_state.gdp_records.delta_cache,
                k_cache=spec_state.gdp_records.k_cache,
                decay_cache=spec_state.gdp_records.decay_cache,
            )

            dec_pre = PreparedMistral5Decoder(
                weights,
                pool,
                meta_pre,
                mode="prefill",
                session=session,
                workspace=ws_pre.main,
                moe_workspace=ws_pre.moe,
                stream_overlap=True,
                compute_logits=True,
                name="m5.spec.prefill",
            )
            dec_dec = PreparedMistral5Decoder(
                weights,
                pool,
                meta_dec,
                mode="decode",
                session=session,
                workspace=ws_dec.main,
                moe_workspace=ws_dec.moe,
                stream_overlap=True,
                compute_logits=True,
                name="m5.spec.decode",
            )
            dec_ver = PreparedMistral5Decoder(
                weights,
                pool,
                meta_ver,
                mode="verify",
                session=session,
                workspace=ws_ver.main,
                moe_workspace=ws_ver.moe,
                stream_overlap=True,
                max_width=4,
                gdp_records=decoder_gdp_records,
                compute_logits=True,
                name="m5.spec.verify",
            )
            mtp = PreparedMistral5MTP(
                cfg,
                weights.mtp,
                weights.embedding,
                weights.lm_head,
                mtp_pool,
                max_batch_size=1,
                max_prefill_tokens=prefill_cap,
                max_pages_per_seq=max_pages,
                shard=TensorParallelShard(0, 1),
                session=session,
                workspace=ws_mtp,
                name="m5.spec.mtp",
            )

            session.freeze()
            ws_pre.finalize()
            ws_pre.freeze()
            ws_dec.finalize()
            ws_dec.freeze()
            ws_ver.finalize()
            ws_ver.freeze()
            ws_mtp.finalize()
            ws_mtp.freeze()
            ws_spec.finalize()
            ws_spec.freeze()

            # Bind all 32 GDP recurrent and short-conv state views from the unified state pool.
            gdp_views = pool.gdp_states()
            spec_state.bind_recurrent_states([view.recurrent_state for view in gdp_views])
            spec_state.bind_conv_states([view.conv_state for view in gdp_views])

            spec_page_table = torch.arange(0, 8, dtype=torch.int32, device=device).unsqueeze(0)
            plain_pages = list(range(8, 16))
            slot_spec = 1
            slot_plain = 2

            prompts = [
                ("python_quicksort", PROMPT_QUICKSORT, 12),
                ("prose_dp", PROMPT_PROSE, 12),
            ]
            all_accepted_counts: list[int] = []

            for label, prompt_text, num_rounds in prompts:
                prompt_ids = [bos, *tokenizer.encode(prompt_text)]
                plen = len(prompt_ids)
                assert plen <= prefill_cap

                pool.clear_for_preparation()
                mtp_pool.zero_()

                # --- Path A: Speculative depth-3 MTP decoding on slot_spec (pages 0..7) ---
                meta_pre.populate_single_sequence(
                    prompt_ids, start_pos=0, state_slot=slot_spec, page_ids=list(range(8))
                )
                logits_pre, hid_pre = dec_pre()
                assert logits_pre is not None
                first_tok = int(logits_pre[0].argmax().item())
                prompt_hids = hid_pre[:plen].clone()

                # Clone the post-prefill continuation row and target KV/index pages into slot_plain
                # (pages 8..15) so speculative verify+commit and plain decode start from identical state.
                pool.backing[slot_plain].copy_(pool.backing[slot_spec])
                for _plane_name, plane in pool.target_partial_pages():
                    plane[8:16].copy_(plane[0:8])

                # Absorb prompt MTP pairs (t_1..t_{L-1}, h_0..h_{L-2}) at MTP positions 0..L-2.
                prompt_t = torch.tensor(prompt_ids, dtype=torch.int64, device=device)
                mtp.absorb(prompt_t[1:plen], prompt_hids[: plen - 1], page_table=spec_page_table[0], start_position=0)

                spec_emitted = [first_tok]
                round_accepted: list[int] = []
                cur_tok = first_tok
                cur_hid = prompt_hids[plen - 1 : plen].clone()
                pos = plen

                slot_t = torch.tensor([slot_spec], dtype=torch.int64, device=device)
                nseqs_t = torch.tensor([1], dtype=torch.int32, device=device)
                qsl_ver_t = torch.tensor([0, 4], dtype=torch.int32, device=device)
                absorb_toks = torch.zeros((1, 3), dtype=torch.int64, device=device)
                absorb_hids = torch.zeros((1, 3, cfg.dim), dtype=torch.bfloat16, device=device)
                start_pos_t = torch.zeros((1,), dtype=torch.int64, device=device)
                counts_t = torch.zeros((1,), dtype=torch.int32, device=device)

                for _round in range(num_rounds):
                    # 1. Draft 3 tokens with MTP rollout starting from (cur_tok, cur_hid) at MTP pos = pos - 1.
                    roll = mtp.rollout(
                        torch.tensor([cur_tok], dtype=torch.int64, device=device),
                        cur_hid,
                        positions=torch.tensor([pos - 1], dtype=torch.int64, device=device),
                        page_table=spec_page_table,
                        depth=3,
                    )
                    drafts = [int(x) for x in roll.draft_tokens[0].tolist()]

                    # 2. Snapshot 32-layer short-conv history prior to target verification.
                    spec_state.prepare_verify_round(source_state_indices=slot_t, num_seqs=nseqs_t)

                    # 3. Verify [cur_tok, d0, d1, d2] across the full 40-block backbone.
                    verify_ids = [cur_tok, *drafts]
                    meta_ver.populate_single_sequence(
                        verify_ids,
                        start_pos=pos,
                        state_slot=slot_spec,
                        page_ids=list(range(8)),
                        fresh=False,
                        accepted_tokens=1,
                    )
                    logits_ver, hidden_ver = dec_ver()
                    assert logits_ver is not None and torch.isfinite(logits_ver).all()

                    # 4. Exact greedy acceptance check.
                    accepted = 1
                    bonus_tok = int(logits_ver[0].argmax().item())
                    for j in range(3):
                        pred_j = int(logits_ver[j].argmax().item())
                        if pred_j == drafts[j]:
                            accepted = j + 2
                            bonus_tok = int(logits_ver[j + 1].argmax().item())
                        else:
                            bonus_tok = pred_j
                            break

                    round_accepted.append(accepted)
                    all_accepted_counts.append(accepted)
                    round_new_tokens = [*drafts[: accepted - 1], bonus_tok]
                    spec_emitted.extend(round_new_tokens)

                    # 5. Single-call 32-layer GDP recurrent commit + 32-layer short-conv rollback + last_hidden.
                    acc_t = torch.tensor([accepted], dtype=torch.int32, device=device)
                    spec_state.commit_round(
                        source_state_indices=slot_t,
                        final_state_indices=slot_t,
                        accepted_lens=acc_t,
                        num_seqs=nseqs_t,
                        use_conv_tail=True,
                        target_hidden=hidden_ver,
                        query_start_loc=qsl_ver_t,
                    )

                    # 6. Align MTP KV/DSA cache by absorbing accepted (draft, true_target_hidden) pairs.
                    num_absorb = accepted - 1
                    if num_absorb > 0:
                        absorb_toks.zero_()
                        absorb_hids.zero_()
                        absorb_toks[0, :num_absorb].copy_(
                            torch.tensor(drafts[:num_absorb], dtype=torch.int64, device=device)
                        )
                        absorb_hids[0, :num_absorb].copy_(hidden_ver[:num_absorb])
                        start_pos_t.fill_(pos)
                        counts_t.fill_(num_absorb)
                        mtp.absorb_batch(
                            absorb_toks,
                            absorb_hids,
                            start_positions=start_pos_t,
                            counts=counts_t,
                            page_tables=spec_page_table,
                        )

                    pos += accepted
                    cur_tok = bonus_tok
                    cur_hid = spec_state.last_hidden[slot_spec : slot_spec + 1].clone()

                # --- Path B: Plain non-speculative greedy decoding on slot_plain (pages 8..15) ---
                plain_emitted = [first_tok]
                plain_pos = plen
                plain_step_margins: list[tuple[int, float]] = []
                for step_i in range(len(spec_emitted) - 1):
                    meta_dec.populate_single_sequence(
                        [plain_emitted[-1]],
                        start_pos=plain_pos,
                        state_slot=slot_plain,
                        page_ids=plain_pages,
                        fresh=False,
                    )
                    logits_p, _ = dec_dec()
                    assert logits_p is not None
                    next_plain = int(logits_p[0].argmax().item())
                    plain_emitted.append(next_plain)
                    if next_plain != spec_emitted[step_i + 1]:
                        gap = float((logits_p[0, next_plain] - logits_p[0, spec_emitted[step_i + 1]]).item())
                        plain_step_margins.append((step_i + 1, gap))
                    plain_pos += 1

                # Check 32-layer GDP recurrent and conv state parity after identical token prefixes.
                # Blocks 0..2 precede the first MoE layer (block 3) and must agree to near-machine precision;
                # deeper blocks reflect normal BF16 atomicAdd and verify-batch-4 vs decode-batch-1 GEMM rounding.
                rec_cosines = [
                    _cosine(view.recurrent_state[slot_spec], view.recurrent_state[slot_plain])
                    for view in gdp_views
                ]
                conv_cosines = [
                    _cosine(view.conv_state[slot_spec, :, :3], view.conv_state[slot_plain, :, :3])
                    for view in gdp_views
                ]
                pre_moe_rec_cos = min(rec_cosines[:3])
                pre_moe_conv_cos = min(conv_cosines[:3])
                min_rec_cos = min(rec_cosines)
                min_conv_cos = min(conv_cosines)

                mean_acc = sum(round_accepted) / len(round_accepted)
                exact_matches = sum(a == b for a, b in zip(spec_emitted, plain_emitted, strict=True))
                print(
                    f"\n[Speculative Depth-3 MTP: {label}] rounds={num_rounds}, "
                    f"emitted={len(spec_emitted)} tok, mean_accepted={mean_acc:.2f}/4.00 "
                    f"(per_round={round_accepted}), exact_token_match={exact_matches}/{len(spec_emitted)}, "
                    f"pre_moe_gdp_rec_cos={pre_moe_rec_cos:.7f}, pre_moe_conv_cos={pre_moe_conv_cos:.7f}, "
                    f"min_32L_gdp_rec_cos={min_rec_cos:.6f}, min_32L_conv_cos={min_conv_cos:.6f}\n"
                    f"  spec_text:  {tokenizer.decode(spec_emitted)!r}\n"
                    f"  plain_text: {tokenizer.decode(plain_emitted)!r}"
                )

                assert spec_emitted == plain_emitted, (
                    f"{label}: speculative tokens diverged from plain greedy decode "
                    f"(mismatches with plain logit gaps: {plain_step_margins})"
                )
                assert pre_moe_rec_cos > 0.99999, (
                    f"{label}: pre-MoE GDP recurrent state diverged (min_cos={pre_moe_rec_cos})"
                )
                assert pre_moe_conv_cos > 0.99999, (
                    f"{label}: pre-MoE GDP conv state diverged (min_cos={pre_moe_conv_cos})"
                )
                assert min_rec_cos > 0.985, f"{label}: 32-layer GDP recurrent state diverged (min_cos={min_rec_cos})"
                assert min_conv_cos > 0.995, f"{label}: 32-layer GDP conv state diverged (min_cos={min_conv_cos})"
                assert mean_acc > 1.5, f"{label}: unexpectedly low MTP acceptance rate {mean_acc:.2f}/4.00"

            overall_mean_acc = sum(all_accepted_counts) / len(all_accepted_counts)

            # --- Benchmark CUDA-graph TP1 decode vs full depth-3 speculative round ---
            # Warmup and capture baseline 1-token decode graph.
            meta_dec.populate_single_sequence(
                [plain_emitted[-1]], start_pos=plain_pos, state_slot=slot_plain, page_ids=plain_pages, fresh=False
            )
            dec_dec()
            torch.cuda.synchronize(device)
            base_dec_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(base_dec_graph):
                dec_dec()
            torch.cuda.synchronize(device)

            # Warmup and capture 4-token verify + 32-layer commit + MTP depth-3 rollout graph.
            meta_ver.populate_single_sequence(
                [cur_tok, cur_tok, cur_tok, cur_tok],
                start_pos=pos,
                state_slot=slot_spec,
                page_ids=list(range(8)),
                fresh=False,
                accepted_tokens=1,
            )
            g_tok = torch.tensor([cur_tok], dtype=torch.int64, device=device)
            g_hid = cur_hid.clone()
            g_pos = torch.tensor([pos - 1], dtype=torch.int64, device=device)
            g_draft = torch.zeros((1, 3), dtype=torch.int64, device=device)
            g_out_hid = torch.zeros((1, 3, cfg.dim), dtype=torch.bfloat16, device=device)
            spec_state.source_state_indices.fill_(slot_spec)
            spec_state.final_state_indices.fill_(slot_spec)
            spec_state.accepted_lens.fill_(3)
            spec_state.num_seqs.fill_(1)

            # Warmup all three speculative stages.
            mtp.rollout(
                g_tok,
                g_hid,
                positions=g_pos,
                page_table=spec_page_table,
                depth=3,
                out_draft_tokens=g_draft,
                out_hidden=g_out_hid,
            )
            spec_state.prepare_verify_round()
            _, warm_ver_hid = dec_ver()
            spec_state.commit_round(use_conv_tail=True, target_hidden=warm_ver_hid, query_start_loc=qsl_ver_t)
            torch.cuda.synchronize(device)

            ver_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(ver_graph):
                spec_state.prepare_verify_round()
                _, v_hid = dec_ver()
                spec_state.commit_round(use_conv_tail=True, target_hidden=v_hid, query_start_loc=qsl_ver_t)
            torch.cuda.synchronize(device)

            roll_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(roll_graph):
                mtp.rollout(
                    g_tok,
                    g_hid,
                    positions=g_pos,
                    page_table=spec_page_table,
                    depth=3,
                    out_draft_tokens=g_draft,
                    out_hidden=g_out_hid,
                )
            torch.cuda.synchronize(device)

            # Verify zero dynamic allocations across all captured graphs.
            for g_name, graph in (
                ("baseline_decode", base_dec_graph),
                ("verify_commit", ver_graph),
                ("mtp_rollout", roll_graph),
            ):
                a0 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize(device)
                a1 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                assert a1 == a0, f"TP1 {g_name} graph replay allocated {a1 - a0} objects"

            base_med_ms, _ = _benchmark_graph(base_dec_graph, device)
            ver_med_ms, _ = _benchmark_graph(ver_graph, device)
            roll_med_ms, _ = _benchmark_graph(roll_graph, device)
            spec_step_ms = ver_med_ms + roll_med_ms
            eff_ms_per_tok = spec_step_ms / overall_mean_acc

            print(
                f"\n[TP1 GPU2 CUDA-Graph Latency Benchmark]\n"
                f"  baseline decode (1 tok):      {base_med_ms:.3f} ms/tok ({1000.0 / base_med_ms:.1f} tok/s)\n"
                f"  target verify4 + 32L commit:  {ver_med_ms:.3f} ms/round\n"
                f"  MTP depth-3 rollout:          {roll_med_ms:.3f} ms/round\n"
                f"  combined speculative round:   {spec_step_ms:.3f} ms/round\n"
                f"  measured mean acceptance:     {overall_mean_acc:.2f} / 4.00 tok/round\n"
                f"  effective speculative decode: {eff_ms_per_tok:.3f} ms/tok ({1000.0 / eff_ms_per_tok:.1f} tok/s, "
                f"{base_med_ms / eff_ms_per_tok:.2f}x speedup)"
            )

            base_dec_graph.reset()
            ver_graph.reset()
            roll_graph.reset()
    finally:
        for dec in (dec_pre, dec_dec, dec_ver):
            if dec is not None:
                dec.close()
        assert set(side_streams._TASKS) == tasks_before
        dec = None
        dec_pre = None
        dec_dec = None
        dec_ver = None
        session = None
        ws_pre = ws_dec = ws_ver = None
        mtp = None
        spec_state = None
        weights = None
        pool = None
        _cleanup_cuda()
        assert torch.cuda.memory_allocated(device) < 1 << 30, "decoder.close() failed to release pinned GPU weights"
