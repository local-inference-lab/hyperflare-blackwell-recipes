# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare single- or multi-rank Pure-TP Ergo graphs with FP8 or NVFP4 global KV caches."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path

import torch

from hyperflare_recipes.components.collectives import (
    create_all_gather_runtime,
    create_all_reduce_runtime,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.paged_state import NVFP4_HEAD_DIM, validate_kv_cache_dtype
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import STEERING_BUFFER
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_modes,
    prefill_variants,
    terminal_prefill_capacities,
)
from hyperflare_recipes.components.weights import transient_storage_context
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.components.capacity import (
    batch_capacities,
    parallel_speculative_shapes,
    prefill_capacities,
    request_capacity,
    serving_modes,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.compile_pool import worker_device_bytes_override
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import (
    integrated_headroom_bytes_override,
    release_page_cache,
    release_unused,
    tuning_growth_bytes_override,
)
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch
from .exl3 import ergoq2_shard_names
from .frontend import prepare_frontend, runtime_assets
from .pool import ContinuationPool, PAGE_TOKENS, continuation_layout, page_bytes
from .recipe import ErgoParameters, RECIPE
from .weights import ModelWeights


_TIGHT_INTEGRATED_COMPILE_WORKER_DEVICE_BYTES = 256 << 20
_TIGHT_INTEGRATED_HEADROOM_BYTES = 1 << 30


def _is_tight_integrated_preparation(device, *, allocated_bytes: int, total_memory: int) -> bool:
    """True on unified-memory GPUs whose resident weights consume >=75% of device memory."""
    return bool(
        torch.cuda.get_device_properties(device).is_integrated
        and total_memory > 0
        and allocated_bytes * 4 >= total_memory * 3
    )


def _roce_gather_bytes(
    config,
    *,
    world_size: int,
    drafting: bool,
    vocabulary_rows: int,
    local_vocab: int,
    tokens: int,
    slots: int,
    draft_block: int,
) -> int:
    """Size RoCE gather buffers for target logits, prefill embeddings, and draft logits."""
    local_draft_vocab = (
        config.draft.draft_vocab_size // world_size
        if drafting and config.draft.has_pruned_vocab
        else local_vocab
    )
    # FP32 logits occupy 4 bytes per element (2x BF16 lanes); FP32 embeddings occupy 2x BF16 columns.
    return max(
        vocabulary_rows * local_vocab * 4,
        min(tokens, 128) * (config.hidden // world_size) * 4,
        slots * draft_block * local_draft_vocab * 2 if drafting else 0,
    )


def _default_parameters() -> ErgoParameters:
    return replace(RECIPE.parameters, speculation=None)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: ErgoParameters = field(default_factory=_default_parameters)
    device: int = 0
    devices: tuple[int, ...] | None = None
    hosts: tuple[str, ...] | None = None
    minimum_pages: int = 8
    draft_checkpoint: str | None = None
    draft_is_embedded: bool = False
    draft_allow_hub_fallback: bool | None = None

    @property
    def kv_cache_dtype(self) -> str:
        return self.parameters.kv_cache_dtype.dtype

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def steering_sidecar(self) -> str | None:
        return self.parameters.steering_sidecar

    @property
    def drafting(self) -> bool:
        return self.parameters.speculation is not None and self.draft_checkpoint is not None

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        if not self.drafting:
            return ()
        return parallel_speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
            self.speculative_graph_budget or 64,
            fixed_width=self.speculative_fixed_width,
        )

    @property
    def draft_tokens(self) -> int:
        return max(self.speculative_widths) - 1 if self.drafting else 0

    @property
    def decode_tokens(self) -> int:
        return max((p for _, _, p in self.speculative_round_shapes), default=request_capacity(self.max_active))

    @property
    def decode_samples(self) -> int:
        return max((b * w for b, w, _ in self.speculative_round_shapes), default=request_capacity(self.max_active))

    def __post_init__(self):
        if not isinstance(self.parameters, ErgoParameters):
            raise TypeError("Ergo PreparationConfig requires ErgoParameters")
        validate_kv_cache_dtype(self.kv_cache_dtype)
        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error is not None:
            raise ValueError(error)
        if self.devices is not None:
            placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
            if (
                not isinstance(self.devices, tuple)
                or len(self.devices) not in (1, 2, 4, 8, 16)
                or len(set(placements)) != len(self.devices)
                or (
                    self.hosts is not None
                    and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                )
                or any(type(d) is not int or d < 0 for d in self.devices)
            ):
                raise ValueError("Ergo requires 1, 2, 4, 8, or 16 distinct CUDA devices")
        elif self.hosts is not None:
            raise ValueError("ranks on separate hosts require their devices")
        request_capacity(self.max_active)
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("Ergo context must be 128-aligned in [128, 1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("Ergo prefill chunk must be 64-aligned and fit the context")
        if type(self.minimum_pages) is not int or self.minimum_pages <= 0:
            raise ValueError("minimum page capacity must be a positive integer")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        if self.draft_checkpoint is not None and self.parameters.speculation is None:
            raise ValueError("draft_checkpoint requires enabled speculation")
        if self.draft_allow_hub_fallback is not None and type(self.draft_allow_hub_fallback) is not bool:
            raise TypeError("draft_allow_hub_fallback must be None or bool")
        if self.mtp_only and (
            not self.drafting
            or max(self.speculative_widths, default=1) <= 1
            or self.speculative_fixed_width == 1
        ):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.drafting and (not self.speculative_widths or not set(self.speculative_widths) <= set(range(1, 10))):
            raise ValueError("Ergo verification widths must be in [1, 9]")
        _ = self.speculative_round_shapes


def _checkpoint_identity(weights: ModelWeights, headers, kv_dtype: str) -> str:
    payload = dict(
        config=weights.config.text,
        headers=headers,
        kv_dtype=kv_dtype,
        world_size=weights.shard.world_size,
        contract="ergo.text.v1",
    )
    if weights.draft is not None:
        payload["draft"] = weights.config.draft.text
    if weights.steering is not None:
        payload["steering_sidecar_sha256"] = weights.steering.sha256.hex()
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


_ROW_INPUTS = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")


def _forward_inputs(inputs: BatchInputs, *, resume=False):
    if not resume:
        return (*inputs.buffers(), "sampling_grammar_mask")
    scales = (STEERING_BUFFER,) if inputs.steering_scales is not None else ()
    return (*_ROW_INPUTS, *scales, "sampling_grammar_mask")


def _tune_shared_expert_schedules(
    session, tuning, *, compile_decoder, coordinator, config, core_storage, progress
):
    from hyperflare_recipes.components.expert_overlap import (
        has_shared_expert_schedule_targets,
        tune_shared_expert_schedules,
    )

    if not compile_decoder or not has_shared_expert_schedule_targets(session):
        return
    with phase(progress, "Tune shared-expert overlap"), transient_storage_context(core_storage):
        tuning["shared_expert_schedules"] = tune_shared_expert_schedules(
            session, coordinator=coordinator, cache_root=config.kernel_cache,
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@with_autotune_effort
@torch.no_grad()
def prepare_rank(snapshot, config: PreparationConfig, *, rank=0, group=None, progress=None, core_storage=None):
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, 1 if config.devices is None else len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("Ergo tensor-parallel preparation requires an established control group")
    device_id = config.device if config.devices is None else config.devices[rank]
    device = torch.device("cuda", device_id)
    torch.cuda.set_device(device)
    if config.kv_cache_dtype == "nvfp4" and torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        raise ValueError("Ergo --kv-cache-dtype nvfp4 requires SM120 or SM121 GPUs")

    with phase(progress, "Inspect checkpoint"):
        shard_names = ergoq2_shard_names(snapshot)
        manifest = (
            inspect_indexed_checkpoint(snapshot)
            if shard_names is None
            else inspect_indexed_checkpoint(snapshot, shard_names=shard_names)
        )
        headers = [s.header_sha256 for s in manifest.shards]
    draft_snapshot = None
    if config.drafting:
        from hyperflare_recipes.components.draft_snapshot import resolve_draft_snapshot
        from .dspark_config import DRAFT_DIRECTORY, DSPARK_ALLOW_PATTERNS, DSPARK_REPOSITORY, DSPARK_REVISION

        allow_hub_fallback = (
            config.draft_checkpoint is None
            if config.draft_allow_hub_fallback is None
            else config.draft_allow_hub_fallback
        )
        draft_snapshot = resolve_draft_snapshot(
            config.draft_checkpoint,
            repository=DSPARK_REPOSITORY,
            revision=DSPARK_REVISION,
            rank=rank,
            hosts=config.hosts,
            allow_patterns=DSPARK_ALLOW_PATTERNS,
            allow_sharded=True,
            local_subdir=snapshot / DRAFT_DIRECTORY,
            expect_local_subdir=config.draft_is_embedded,
            allow_hub_fallback=allow_hub_fallback,
        ).resolve()
    weights = ModelWeights.load(
        manifest,
        device,
        shard=shard,
        progress=progress,
        core_storage=core_storage,
        draft_snapshot=draft_snapshot,
        steering_sidecar=config.steering_sidecar,
    )
    if torch.cuda.get_device_properties(device).is_integrated:
        release_page_cache(manifest.shard_paths)
    del manifest
    release_unused()
    torch.cuda.empty_cache()

    effective_context = min(config.context, weights.config.text["max_position_embeddings"])
    effective_context = (effective_context // PAGE_TOKENS) * PAGE_TOKENS
    if config.prefill_chunk_size > effective_context:
        raise ValueError("Ergo prefill chunk size exceeds the checkpoint's max_position_embeddings")

    if config.kv_cache_dtype == "nvfp4" and weights.config.head_dim != NVFP4_HEAD_DIM:
        raise ValueError(f"Ergo --kv-cache-dtype nvfp4 requires head_dim={NVFP4_HEAD_DIM}, got {weights.config.head_dim}")

    layout = continuation_layout(weights.config, shard, kv_cache_dtype=config.kv_cache_dtype)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if core_storage is None:
        snapshots = min(snapshots, 256)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold at least one complete Ergo continuation")

    slots = request_capacity(config.max_active)
    blocks = effective_context // PAGE_TOKENS
    tokens = max(config.prefill_chunk_size, config.decode_tokens)
    state_rows = slots + snapshots
    prep_pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
    pages = max(prep_pages, config.minimum_pages)
    initial_pages = prep_pages if core_storage is not None else pages
    bytes_per_page = page_bytes(weights.config, shard, kv_cache_dtype=config.kv_cache_dtype)
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)

    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.allocate(
            weights.config,
            shard,
            state_rows + 1,
            initial_pages,
            device,
            storage=core_storage,
            maximum_pages=max(pages, total_memory // bytes_per_page),
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else None,
            kv_cache_dtype=config.kv_cache_dtype,
        )
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        steering_enabled = weights.steering is not None
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots, steering=steering_enabled)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion_width = max((w for _, w, _ in config.speculative_round_shapes), default=1)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + completion_width), device=device)
        grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)

        coordinator = CollectivePreparation(group) if group is not None else None
        ipc = None if core_storage is None else core_storage.peer_storage
        collective = prefill_collective = vocabulary_collective = embedding_collective = None
        context_collective = draft_vocabulary_collective = None
        routed_width = weights.config.top_k * weights.config.hidden
        local_vocab = weights.config.vocabulary_partition(shard)[2]
        decode_reduce_tokens = max(slots, config.decode_tokens)
        vocabulary_rows = max(slots, config.decode_samples)
        draft_block = weights.config.draft.block_size if config.drafting else 0

        if coordinator is not None and coordinator.spans_hosts:
            gather_bytes = _roce_gather_bytes(
                weights.config,
                world_size=shard.world_size,
                drafting=config.drafting,
                vocabulary_rows=vocabulary_rows,
                local_vocab=local_vocab,
                tokens=tokens,
                slots=slots,
                draft_block=draft_block,
            )
            collective = prefill_collective = vocabulary_collective = embedding_collective = create_roce_runtime(
                group,
                device,
                max_tokens=decode_reduce_tokens,
                pipe_tokens=min(tokens, 512),
                hidden_size=routed_width,
                gather_bytes=gather_bytes,
                ring=config.roce_ring,
                ring_open=config.roce_chain,
                core_storage=core_storage,
            )
            if config.drafting:
                context_collective = draft_vocabulary_collective = collective
        elif group is not None:
            # Share one PCIe AllReduce channel across decode, speculative, and chunked prefill
            # reductions (sized for [max(decode, min(prefill, 128)), top_k * hidden] routes) so
            # prefill avoids allocating a separate DmaAllReduce buffer and avoids exploding CUDA
            # graph node counts across chunked multi-stream DMA reductions.
            collective = prefill_collective = create_all_reduce_runtime(
                group,
                device,
                max_tokens=max(decode_reduce_tokens, min(tokens, 128)),
                hidden_size=routed_width,
                ipc=ipc,
            )
            # PreparedAllGather transports FP32 target logits as two BF16 lanes per float.
            vocabulary_collective = create_all_gather_runtime(
                group, device, max_rows=vocabulary_rows, columns=2 * local_vocab * shard.world_size, ipc=ipc
            )
            # PreparedChunkedAllGather transports FP32 embeddings as two BF16 lanes per float.
            embedding_collective = create_all_gather_runtime(
                group, device, max_rows=min(tokens, 128), columns=2 * weights.config.hidden, ipc=ipc
            )
            if config.drafting:
                context_collective = create_all_gather_runtime(
                    group, device, max_rows=min(tokens, 128), columns=weights.config.hidden, ipc=ipc
                )
                draft_vocab_cols = (
                    weights.config.draft.draft_vocab_size
                    if weights.config.draft.has_pruned_vocab
                    else local_vocab * shard.world_size
                )
                draft_vocabulary_collective = create_all_gather_runtime(
                    group,
                    device,
                    max_rows=slots * draft_block,
                    columns=draft_vocab_cols,
                    ipc=ipc,
                )

        kv_dtype_label = "nvfp4_4o6k" if config.kv_cache_dtype == "nvfp4" else "float8_e4m3fn"
        identity = _checkpoint_identity(weights, headers, kv_dtype_label)
        tight_integrated = _is_tight_integrated_preparation(
            device,
            allocated_bytes=weights.allocated_bytes,
            total_memory=total_memory,
        )
        session_headroom_bytes = (
            min(config.headroom_bytes, _TIGHT_INTEGRATED_HEADROOM_BYTES)
            if tight_integrated
            else config.headroom_bytes
        )
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="ergo",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=session_headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        register_benchmark_state(
            session,
            pool.reserved_backing,
            storage=pool.reserved_backing,
            restore=pool.clear_for_preparation,
        )
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)

        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )

    scoring = PromptScoring.allocate(
        config,
        device,
        buffers,
        frame=frame,
        group=group,
        ipc=ipc,
        runtime=collective,
        coordinator=coordinator,
    )
    forwards, signatures = {}, {}
    prefills = prefill_capacities(config.prefill_chunk_size)
    batches = batch_capacities(config.max_active)
    examples = {}
    speculation = None
    if config.drafting:
        from .dspark import SpeculativePreparation

        decode_storage = Scratch.allocate(
            weights.config, shard, config.decode_tokens, config.decode_samples, device, examples=examples
        )
        spec_collectives = dict(
            runtime=collective,
            route_runtime=collective,
            embedding_runtime=embedding_collective,
            vocabulary_runtime=vocabulary_collective,
            coordinator=coordinator,
            examples=examples,
            overlap=config.stream_overlap,
            tune_overlap=config.compile_decoder,
        )
        speculation = SpeculativePreparation(
            weights,
            pool,
            requests,
            inputs,
            decode_storage,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            workspace=arena,
            collectives=spec_collectives,
            draft_tokens=config.draft_tokens,
            context_runtime=context_collective,
            draft_vocabulary_runtime=draft_vocabulary_collective,
            page_tokens=PAGE_TOKENS,
            examples=examples,
        )

    modes = serving_modes(config.drafting, config.mtp_only)
    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, cap_tokens, fields, *, enabled=None, packed=0):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                rows,
                cap_tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed,
            )

        forward_inputs = _forward_inputs(inputs)
        terminal_capacities = set(
            terminal_prefill_capacities(prefills, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"))
        )
        for enabled in modes:
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if config.drafting and not enabled else ""
            for kind, mode, sizes in prefill_modes(prefills, () if enabled else reversed(batches), scoring):
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    for graph_kind, sample in prefill_variants(kind, capacity, terminal_capacities):
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        m = Metadata.allocate(capacity, rows, blocks, device, steering=steering_enabled)
                        scratch = Scratch.allocate(weights.config, shard, capacity, rows, device, examples=examples)
                        decoder = PreparedDecoder(
                            mode_weights,
                            scratch,
                            m,
                            pool,
                            mode=mode,
                            runtime=prefill_collective if mode == "prefill" else collective,
                            route_runtime=prefill_collective if mode == "prefill" else collective,
                            embedding_runtime=embedding_collective,
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator,
                            session=session,
                            name=name,
                            workspace=arena,
                            examples=examples,
                            overlap=config.stream_overlap,
                            tune_overlap=config.compile_decoder,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            sample=sample,
                        )
                        batch = PreparedBatch(inputs, requests, m, mode=mode, shard=shard, pool=pool)
                        forward = PreparedGeneration(
                            decoder,
                            batch,
                            completion,
                            frame,
                            sequence,
                            runtime=collective,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".generation",
                            workspace=arena,
                            context_factory=speculation.forwards.context if enabled else None,
                            sample=sample,
                            absorb_context=enabled,
                        )
                        add(
                            name,
                            forward,
                            graph_kind,
                            rows,
                            capacity if mode == "prefill" else 1,
                            forward_inputs,
                            enabled=enabled,
                        )

        if speculation is not None:
            from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

            for batch_cap, width, packed in sorted(
                config.speculative_round_shapes, key=lambda x: (x[2], x[0]), reverse=True
            ):
                name = f"speculative{batch_cap}x{width}-tokens{packed}"
                forward = PreparedParallelDraftRound(
                    speculation, batch_cap, width, name, target_token_capacity=packed
                )
                forward.prepare()
                add(name, forward, "speculative", batch_cap, width, forward_inputs, enabled=True, packed=packed)

        resume_inputs = _forward_inputs(inputs, resume=True)
        for enabled in modes:
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if config.drafting and not enabled else ""
            for capacity in reversed(batches):
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(
                    mode_weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=capacity,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    logits_dtype=torch.float32,
                    workspace=arena,
                )
                add(name, forward, "resume", capacity, 1, resume_inputs, enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(
                        mode,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=collective,
                        coordinator=coordinator,
                        session=session,
                        name=name,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=enabled,
                    )
                    fields = _ROW_INPUTS if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(
                        name,
                        forward,
                        mode,
                        capacity,
                        1,
                        (*fields, "page_tables", *commands.buffers()),
                        enabled=enabled,
                    )

    if speculation is not None:
        speculation.release_examples()
    release_unused()
    torch.cuda.empty_cache()
    tuning_headroom_scope = (
        integrated_headroom_bytes_override(_TIGHT_INTEGRATED_HEADROOM_BYTES)
        if tight_integrated
        else contextlib.nullcontext()
    )
    tuning_scope = tuning_growth_bytes_override(0) if tight_integrated else contextlib.nullcontext()
    transient_tune = transient_storage_context(core_storage)
    with phase(progress, "Prepare and tune kernels") as stage, transient_tune, tuning_headroom_scope, tuning_scope:
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
    torch.cuda.synchronize(device)
    _tune_shared_expert_schedules(
        session, tuning, compile_decoder=config.compile_decoder, coordinator=coordinator,
        config=config, core_storage=core_storage, progress=progress,
    )
    arena.release_preparation()
    examples.clear()
    release_unused()
    torch.cuda.empty_cache()

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

    def materialize():
        pool.clear_for_preparation()

    from hyperflare_recipes.components.pdl_compile import pdl_compile_options

    compile_headroom_scope = (
        integrated_headroom_bytes_override(_TIGHT_INTEGRATED_HEADROOM_BYTES)
        if tight_integrated
        else contextlib.nullcontext()
    )
    compile_scope = (
        worker_device_bytes_override(_TIGHT_INTEGRATED_COMPILE_WORKER_DEVICE_BYTES)
        if tight_integrated
        else contextlib.nullcontext()
    )
    with compile_headroom_scope, compile_scope:
        graphs, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=collective,
            coordinator=coordinator,
            compile_decoder=config.compile_decoder,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=materialize,
            warmup_storage=core_storage,
            compile_options=pdl_compile_options(device),
            compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative"),
        )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    assets = runtime_assets(snapshot)
    frontend = prepare_frontend(snapshot, eos_token_ids=weights.config.text["eos_token_id"])
    server_config = dict(
        identity=identity,
        model_id=snapshot.name,
        max_sequence_tokens=effective_context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=frontend,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=prepare_contract(
            signatures, buffers, pool, vocabulary=vocabulary, drafting=config.drafting, steering_enabled=steering_enabled
        ),
    )
    if config.drafting:
        server_config.update(
            speculative_widths=tuple(sorted({w for _, w, _ in config.speculative_round_shapes})),
            speculative_token_capacity=config.speculative_token_capacity,
            speculative_fixed_width=config.speculative_fixed_width,
        )
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=rank,
        world_size=shard.world_size,
        device=device_id,
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0,
        offloaded_bytes=0,
        continuation_bytes=pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages,
        page_bytes=bytes_per_page,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * bytes_per_page,
        kv_dtype=kv_dtype_label,
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.nbytes,
        graphs=len(graphs),
        prefill_capacities=prefills,
        free_device_bytes=free,
        total_device_bytes=total,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
    )
    if scoring is not None:
        memory.update(scoring.memory_report())

    channels = tuple(
        dict.fromkeys(
            c
            for c in (
                collective,
                prefill_collective,
                vocabulary_collective,
                embedding_collective,
                context_collective,
                draft_vocabulary_collective,
            )
            if c is not None
        )
    )
    disposable = [arena.tensor]
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)

    weight_components = ("embedding", "norm", "head")
    if weights.draft is not None:
        weight_components = (*weight_components, "draft")
    if steering_enabled:
        weight_components = (*weight_components, "steering")

    return PreparedModel(
        rebuild_weights=declare_weights(weights, components=weight_components),
        device=device_id,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        session=session,
        server_config=server_config,
        memory_report=memory,
        export_zero_ranges=(
            *(() if scoring is None else scoring.zero_ranges()),
            *storage_ranges(disposable),
            *completion.zero_ranges(),
        ),
        resources=(
            scoring,
            weights,
            pool,
            requests,
            inputs,
            admission,
            commands,
            arena,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
            coordinator,
            speculation,
            *channels,
        ),
        close_resources=tuple(c for c in (*channels, scoring) if c is not None),
    )


def prepare(snapshot, config: PreparationConfig, *, progress=None, core_storage=None):
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
