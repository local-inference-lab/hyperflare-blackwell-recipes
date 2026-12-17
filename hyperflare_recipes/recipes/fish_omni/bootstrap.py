# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare single-rank or TP2 FishOmni (realtime1-mini-thinker) graphs with native audio input."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path

import torch

from hyperflare_recipes.components.collectives import (
    PreparedAllReduce,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.capacity import batch_capacities, prefill_capacities, request_capacity
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillAudioInputs
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.scratch import GraphBufferPool, ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .audio import AudioGraphInputs, FishCausalAudioEncoder, PreparedFishAudioGeneration
from .audio_state import FishAudioState
from .config import AUDIO_FRAME_CAPACITIES, FishOmniConfig, PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch
from .frontend import prepare_frontend, runtime_assets
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import FishOmniParameters, RECIPE
from .weights import load_fish_omni_weights


def _default_parameters() -> FishOmniParameters:
    return replace(RECIPE.parameters)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: FishOmniParameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0, 1)
    hosts: tuple[str, ...] | None = None

    @property
    def audio_encoder_bf16(self) -> bool:
        return bool(self.parameters.audio_encoder_bf16)


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config: PreparationConfig, *, rank: int, group, progress=None, core_storage):
    snapshot = Path(snapshot).resolve()
    world = len(config.devices)
    shard = None if world == 1 else TensorParallelShard(rank, world)
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        model_cfg = FishOmniConfig.from_snapshot(snapshot)
        headers = [s.header_sha256 for s in manifest.shards]

    with phase(progress, "Load weights"):
        weights = load_fish_omni_weights(
            snapshot, model_cfg, device, shard=shard, audio_encoder_bf16=config.audio_encoder_bf16
        )
    del manifest
    release_unused()

    layout = continuation_layout(model_cfg, shard)
    snapshots = max(1, layout.snapshot_capacity(config.snapshot_budget_bytes))
    slots = request_capacity(config.max_active)
    blocks = config.context // PAGE_TOKENS
    tokens = max(config.prefill_chunk_size, slots)
    state_rows = slots + snapshots
    pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
    total_memory = (
        torch.cuda.mem_get_info(device)[1]
        if group is None
        else minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)
    )

    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(
            model_cfg, state_rows + 1, pages, device, shard=shard,
            storage=core_storage,
            maximum_pages=total_memory // page_bytes(model_cfg, shard),
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + 2 * slots),
        )
        vocabulary = model_cfg.vocab_size
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
        grammar_delivery = None

        audio_slots = max(2, slots)
        audio_prefill = PrefillAudioInputs.allocate(config.prefill_chunk_size, device)
        audio_state = FishAudioState.allocate(
            requests, audio_prefill, feature_slots=audio_slots, hidden_size=model_cfg.hidden,
            audio_pad_token_id=model_cfg.audio_pad_token_id, device=device,
        )
        audio_inputs = AudioGraphInputs.allocate(max(AUDIO_FRAME_CAPACITIES), device)

        coordinator = None if group is None else CollectivePreparation(group)
        if config.hosts is not None:
            gather_bytes = slots * (model_cfg.vocab_size // world) * 2
            collective = prefill_collective = vocabulary_collective = create_roce_runtime(
                group, device, max_tokens=max(slots, 390), pipe_tokens=tokens,
                hidden_size=model_cfg.hidden, gather_bytes=gather_bytes,
                ring=config.roce_ring, ring_open=config.roce_chain, core_storage=core_storage,
            )
        elif group is not None:
            collective = create_all_reduce_runtime(
                group, device, max_tokens=max(slots, 390), hidden_size=model_cfg.hidden,
                ipc=core_storage.peer_storage,
            )
            prefill_collective = create_dma_all_reduce_runtime(
                group, device, max_tokens=tokens, hidden_size=model_cfg.hidden,
                ipc=core_storage.peer_storage,
            )
            vocabulary_collective = create_all_gather_runtime(
                group, device, max_rows=slots, columns=model_cfg.vocab_size,
                ipc=core_storage.peer_storage,
            )
        else:
            collective = prefill_collective = vocabulary_collective = None

        identity = hashlib.sha256(json.dumps(dict(
            config=model_cfg.text, headers=headers, kv_dtype="float8_e4m3fn",
            world_size=world, audio_bf16=config.audio_encoder_bf16, contract="fish-omni.audio.v1",
        ), sort_keys=True).encode()).hexdigest()

        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=identity,
            workload_schema="fish_omni", numerical_policy="default",
            coordinator=coordinator, headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)
        graph_buffers, private_buffers = (GraphBufferPool(device, chunk_bytes=2 << 20) for _ in range(2))
        with core_storage.scratch_pool() as scratch_pool:
            prefill_storage = Scratch.allocate(model_cfg, shard, config.prefill_chunk_size, 1, device, buffers=graph_buffers.cursor())
            decode_storage = Scratch.allocate(model_cfg, shard, slots, slots, device, buffers=graph_buffers.cursor())

        buffers = dict(
            inputs.buffers(), **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            **audio_inputs.buffers(),
            **audio_prefill.buffers(),
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame, submission_sequence=sequence,
            **completion.buffers(),
        )

    forwards, signatures, metadata = {}, {}, {}
    prefills, batches = prefill_capacities(config.prefill_chunk_size), batch_capacities(config.max_active)
    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, toks, fields, *, enabled=None):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, toks, tuple(fields), speculation_enabled=enabled)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for kind, mode, sizes in (("prefill", "prefill", prefills), ("decode", "decode", tuple(reversed(batches)))):
            for capacity in sizes:
                rows = 1 if mode == "prefill" else capacity
                name = f"{kind}{capacity}"
                private = private_buffers.cursor()
                m = metadata[name] = Metadata.allocate(capacity, rows, blocks, device, buffers=private)
                m.live_counts.zero_()
                m.lengths.zero_()
                m.state_rows.fill_(-1)
                scratch = (prefill_storage if mode == "prefill" else decode_storage).rows(capacity, rows)
                decoder = PreparedDecoder(
                    weights, scratch, m, pool, mode=mode,
                    session=session, name=name, workspace=arena, shard=shard,
                    runtime=prefill_collective if mode == "prefill" else collective,
                    vocabulary_runtime=vocabulary_collective, coordinator=coordinator,
                    audio_state=audio_state if mode == "prefill" else None, buffers=private,
                )
                batch = PreparedBatch(inputs, requests, m, mode=mode, shard=shard, pool=pool, page_tokens=PAGE_TOKENS, buffers=private)
                forward = PreparedGeneration(
                    decoder, batch, completion, frame, sequence,
                    runtime=collective, coordinator=coordinator, session=session,
                    name=f"{name}.generation", workspace=arena,
                )
                step_inputs = (*forward_inputs, *audio_prefill.buffers()) if mode == "prefill" else forward_inputs
                add(name, forward, kind, rows, capacity if mode == "prefill" else 1, step_inputs, enabled=False)

        # Native audio encoder graphs (Rank 0 encodes + RoCE broadcasts; Rank 1 receives with 0 weights)
        audio_fields = (*audio_inputs.buffers(), "audio_feature_slot")
        for cap in reversed(AUDIO_FRAME_CAPACITIES):
            tok_cap = (cap // 100) * 13
            enc = None if weights.audio_encoder is None else FishCausalAudioEncoder(model_cfg.audio, weights.audio_encoder, cap)
            audio_buf = torch.zeros((tok_cap, model_cfg.hidden), dtype=torch.bfloat16, device=device)
            audio_reducer = None if collective is None else PreparedAllReduce(
                audio_buf, audio_buf, runtime=collective, coordinator=coordinator,
                session=session, name=f"audio{cap}.broadcast",
            )
            add(
                f"audio{cap}",
                PreparedFishAudioGeneration(
                    enc, audio_inputs, audio_state, completion, frame, sequence,
                    frame_capacity=cap, hidden_size=model_cfg.hidden, reducer=audio_reducer, reduce_buf=audio_buf,
                ),
                "audio", 1, cap, audio_fields, enabled=None,
            )

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for capacity in reversed(batches):
            rname = f"resume{capacity}"
            rforward = PreparedResume(
                weights, requests, pool, inputs, completion, frame, sequence,
                rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator, session=session, name=rname, activation_mode="auto", workspace=arena,
            )
            add(rname, rforward, "resume", capacity, 1, row_inputs, enabled=False)
            for mode in ("init", "restore", "snapshot"):
                name = f"{mode}{capacity}"
                forward = PreparedMaintenance(
                    mode, requests, pool, commands, inputs, completion, frame, sequence,
                    runtime=collective, coordinator=coordinator, session=session,
                    name=name, capacity=capacity, admission_buffers=admission,
                    draft_state=False, page_tokens=PAGE_TOKENS,
                )
                fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=False)

    with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    if config.compile_decoder:
        scratch_pool.release_backing()

    def materialize():
        scratch_pool.materialize()
        pool.clear_for_preparation()

    try:
        graphs, compiled = capture_forwards(
            forwards, signatures, session=session, device=device, stream=stream,
            pool=graph_pool, collective=collective, coordinator=coordinator,
            compile_decoder=(False if os.environ.get("FLARE_COHOST_SINGLE_WORKER_TUNE") == "1" else config.compile_decoder), progress=progress,
            cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=materialize, warmup_storage=core_storage,
            compile_kinds=("prefill", "decode"),
        )
    finally:
        scratch_pool.materialize()
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    assets = runtime_assets(snapshot)
    frontend = prepare_frontend(snapshot, eos_token_ids=model_cfg.eos_token_id)
    server_config = dict(
        identity=identity, model_id=snapshot.name, max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size, pages=pages, state_rows=state_rows,
        snapshots=snapshots, page_tokens=PAGE_TOKENS, frontend=frontend,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(), assets=assets,
        model_contract=prepare_contract(signatures, buffers, pool, audio_slots=audio_slots, vocabulary=vocabulary),
    )
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=rank, world_size=world, device=config.devices[rank],
        continuation_bytes=pool.backing.nbytes, state_rows=state_rows,
        pages=pages, page_bytes=page_bytes(model_cfg, shard), page_tokens=PAGE_TOKENS,
        kv_bytes=pages * page_bytes(model_cfg, shard), kv_dtype="float8_e4m3fn",
        completion_output_bytes=completion.nbytes, operator_scratch_bytes=arena.nbytes,
        graphs=len(graphs), graph_buffer_bytes=graph_buffers.nbytes,
        private_buffer_bytes=private_buffers.nbytes, prefill_capacities=prefills,
        free_device_bytes=free, total_device_bytes=total, headroom_bytes=config.headroom_bytes,
        tuning=tuning, compiled_decoder=config.compile_decoder,
    )
    channels = tuple(dict.fromkeys(c for c in (collective, prefill_collective, vocabulary_collective) if c is not None))
    disposable = [prefill_storage, decode_storage, arena.tensor, metadata, graph_buffers.chunks, private_buffers.chunks]
    return PreparedModel(
        rebuild_weights={},
        device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session,
        server_config=server_config, memory_report=memory,
        export_zero_ranges=(*storage_ranges(disposable), *completion.zero_ranges()),
        resources=(weights, pool, requests, inputs, admission, commands, audio_state, audio_inputs,
                   arena, forwards, prefill_storage, decode_storage, metadata, compiled, stream,
                   graph_pool, session, coordinator, *channels, scratch_pool, graph_buffers, private_buffers),
        close_resources=channels,
    )


def prepare_model(snapshot, config: PreparationConfig, *, progress=None, core_storage):
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
