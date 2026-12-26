# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare MiMo text, DFlash proposals and image encoder graphs for same-host or multi-host TP."""

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_graph_count, prefill_modes,
)

from ignition.components.capacity import (
    serving_modes,
    speculative_token_capacity,
    batch_capacities,
    prefill_capacities,
    request_capacity,
)
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.capture import capture_forwards
from .contract import prepare as prepare_contract
from ignition.preparation.contract import history_region
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
    one_shot_all_reduce_tokens,
)
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from hyperflare_recipes.components.image_specs import MIMO_V2_IMAGE_SPEC
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.scratch import GraphBufferPool, ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.preparation.tuning_replicas import TuningReplica
from ignition.progress import phase

from .recipe import MiMoV2Parameters, RECIPE
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from .decoder import PreparedDecoder, Scratch
from .dflash import SpeculativePreparation
from .model import DecoderEnvironment
from .pool import PAGE_TOKENS, ContinuationPool, continuation_layout, page_bytes
from .frontend import chat_template_asset
from .vision import FEATURES, PATCH_CAPACITIES, VISION_WIDTH, PreparedVision, VisionInputs, VisionScratch
from .vision_state import PreparedVisionGeneration
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from .weights import ModelWeights
from ignition.preparation.bootstrap import BasePreparationConfig


def _default_parameters() -> MiMoV2Parameters:
    return RECIPE.parameters


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: MiMoV2Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = tuple(range(8))
    # Each rank's host when ranks run on separate hosts; devices are then host-local ordinals.
    hosts: tuple[str, ...] | None = None
    context: int = 1048576

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def dflash(self) -> bool:
        return self.parameters.speculation is not None

    def __post_init__(self):
        if not isinstance(self.parameters, MiMoV2Parameters):
            raise TypeError("MiMo V2 PreparationConfig requires MiMoV2Parameters")
        if self.mtp_only and (not self.dflash
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.speculative_widths and max(self.speculative_widths) > 8:
            raise ValueError("MiMo V2 draft model supports at most seven draft tokens")
        from ignition.components.capacity import image_capacity

        image_capacity(self.max_active, self.image_concurrency)
        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if (
            not isinstance(self.devices, tuple)
            or len(self.devices) not in (2, 4, 8)
            or len(set(placements)) != len(self.devices)
            or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
            or any(type(d) is not int or d < 0 for d in self.devices)
        ):
            raise ValueError("MiMo preparation requires two, four or eight distinct GPUs")
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("MiMo context must be 128-aligned in [128,1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64,context]")
        request_capacity(self.max_active)
        _ = self.speculative_round_shapes
        if not self.speculative_widths or max(self.speculative_widths) > 8:
            raise ValueError("MiMo DFlash verification supports at most seven drafts")
        if (
            self.speculative_fixed_width is not None
            and self.speculative_fixed_width not in self.speculative_widths
        ):
            raise ValueError("fixed verification width must belong to the prepared widths")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")

    @property
    def request_capacity(self):
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self):
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self):
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def speculative_round_shapes(self):
        from ignition.components.capacity import parallel_speculative_shapes

        return parallel_speculative_shapes(self.max_active, self.speculative_widths,
            self.speculative_token_capacity, self.speculative_graph_budget or 64,
            fixed_width=self.speculative_fixed_width) if self.dflash else ()

    @property
    def decode_tokens(self):
        return max((packed for _, _, packed in self.speculative_round_shapes), default=self.request_capacity)

    @property
    def decode_samples(self):
        return max((batch * width for batch, width, _ in self.speculative_round_shapes), default=self.request_capacity)

    @property
    def draft_tokens(self):
        return max(self.speculative_widths) - 1 if self.dflash else 0

    @property
    def completion_token_capacity(self):
        return max((width for _, width, _ in self.speculative_round_shapes), default=1)


def _collective_runtimes(config, group, device, *, coordinator, core_storage, hidden, draft_block_size):
    """Allocate MiMo V2 reduction and gather channels from actual caller bounds.

    Prefill chunks at or above ``DMA_PREFILL_TOKENS`` reduce over the separate
    DMA channel, so the one-shot all-reduce channel only covers decode, draft,
    and small-prefill callers. DFlash context gathers still span full prefill
    chunks and keep their full-prefill row bound.
    """
    slots = config.request_capacity
    draft_rows = slots * draft_block_size if config.dflash else 0
    all_reduce_tokens = one_shot_all_reduce_tokens(
        decode_tokens=config.decode_tokens,
        prefill_capacities=config.prefill_capacities,
        draft_tokens=draft_rows,
        prompt_logprobs=config.prompt_logprobs,
        extra_tokens=slots,
    )
    context_tokens = max(config.prefill_chunk_size, config.decode_tokens, draft_rows)
    gather_rows = max(config.decode_samples, draft_rows)
    # The image encoder reduces (patches, 1280) block outputs and (patches / 4, hidden) merged
    # features; size its reductions in hidden-width rows covering the larger of the two.
    vision_tokens = -(-max(PATCH_CAPACITIES[-1] * VISION_WIDTH, PATCH_CAPACITIES[-1] // 4 * hidden) // hidden)
    if coordinator.spans_hosts:
        # Ranks on separate Sparks reduce, gather and broadcast through one RoCEnante runtime in
        # rank-serial order: decode rows reduce one-shot, prefill chunks and image features through
        # the pipelined two-shot path. Gathers carry vocabulary partitions, DFlash context
        # projections, and packed speculative acceptance results over the same channel.
        world = len(config.devices)
        gather_bytes = max(gather_rows * (152576 // world) * 2,
                           context_tokens * (hidden // world) * 2)
        if config.dflash:
            from hyperflare_recipes.components.collectives import packed_broadcast_layout
            from hyperflare_recipes.components.speculation import SpeculativeAcceptance

            acceptance = SpeculativeAcceptance.broadcast_layout(max(config.batch_capacities), max(config.speculative_widths))
            gather_bytes = max(gather_bytes, (packed_broadcast_layout(acceptance.values())[1] + 15) // 16 * 16)
        collective = create_roce_runtime(group, device, max_tokens=all_reduce_tokens,
            pipe_tokens=max(context_tokens, vision_tokens),
            hidden_size=hidden, gather_bytes=gather_bytes, ring=config.roce_ring, ring_open=config.roce_chain,
            core_storage=core_storage)
        return collective, collective, collective, collective if config.dflash else None, collective
    ipc = core_storage.peer_storage
    collective = create_all_reduce_runtime(group, device, max_tokens=all_reduce_tokens, hidden_size=hidden, ipc=ipc)
    prefill_collective = (
        create_dma_all_reduce_runtime(
            group, device, max_tokens=config.prefill_chunk_size, hidden_size=hidden, ipc=ipc
        )
        if config.prefill_chunk_size >= DMA_PREFILL_TOKENS else collective
    )
    vocabulary_collective = create_all_gather_runtime(
        group, device, max_rows=gather_rows, columns=152576, ipc=ipc
    )
    context_collective = (create_all_gather_runtime(group, device,
        max_rows=context_tokens, columns=hidden, ipc=ipc) if config.dflash else None)
    vision_collective = create_dma_all_reduce_runtime(group, device,
        max_tokens=vision_tokens, hidden_size=hidden, ipc=ipc)
    return collective, prefill_collective, vocabulary_collective, context_collective, vision_collective


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    if core_storage is None:
        raise ValueError("MiMo preparation requires core storage")
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(manifest.metadata_path, config.context, recipe="MiMo")
    with core_storage.transient():
        weights = ModelWeights.load(manifest, device, shard=shard, progress=progress, dflash=config.dflash)
        if torch.cuda.get_device_properties(device).is_integrated:
            from ignition.preparation.host_memory import release_page_cache

            # Unified memory counts cached checkpoint pages against the GPU; drop them after
            # loading so tuning's free-memory accounting sees the checkpoint's supply again.
            paths = manifest.shard_paths
            if config.dflash:
                paths += inspect_indexed_checkpoint(manifest.snapshot / "dflash").shard_paths
            release_page_cache(paths)
    release_unused()
    sequence = persistent_zeros((1,), torch.int64, device)
    with phase(progress, "Allocate model state and collectives"):
        layout = continuation_layout(weights.config, shard, dflash=config.dflash)
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete MiMo continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        state_rows = snapshots + slots
        initial_pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        bytes_per_page = page_bytes(weights.config, shard)
        total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)
        pool = ContinuationPool.allocate(
            weights.config,
            shard,
            state_rows + 1,
            initial_pages,
            device,
            storage=core_storage,
            maximum_pages=total_memory // bytes_per_page,
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + 2 * slots),
            dflash=config.dflash,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=152576, capacity=slots)
        # Graph inputs survive the preparation transient pool into capture and
        # serving, so their storage is persistent-backed.
        inputs = BatchInputs.allocate(config.prefill_chunk_size, blocks, device, capacity=slots, persistent=True)
        if config.dflash:
            # The speculative round's capture example packs every request at its
            # verification width: the round's post-verification view groups the
            # hidden rows by request and width, so the example limits must cover
            # the full width for every row. Serving overwrites these buffers
            # per request.
            inputs.query_lengths.fill_(max(config.speculative_widths, default=1))
        admission = AdmissionBuffers.allocate(device, vocab_size=152576, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = persistent_zeros((1,), torch.int32, device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)
        coordinator = CollectivePreparation(group)
        hidden = weights.config.text["hidden_size"]
        draft_block_size = weights.config.draft.block_size if config.dflash else 0
        collective, prefill_collective, vocabulary_collective, context_collective, vision_collective = (
            _collective_runtimes(
                config,
                group,
                device,
                coordinator=coordinator,
                core_storage=core_storage,
                hidden=hidden,
                draft_block_size=draft_block_size,
            )
        )
        identity = hashlib.sha256(
            json.dumps(
                {
                    "config": json.loads((snapshot / "config.json").read_text()),
                    "draft": json.loads((snapshot / "dflash/config.json").read_text()),
                    "headers": [s.header_sha256 for s in manifest.shards],
                    "world_size": shard.world_size,
                    "contract": "mimo_v2.graph-inputs.v1",
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="mimo_v2-vision",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        # The recipe declares no stream overlap: every branch runs on the main stream.
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)
        graph_buffers = GraphBufferPool(device, chunk_bytes=2 << 20)
        prefill_storage = Scratch.allocate(weights.config, shard, config.prefill_chunk_size, 1, device,
                                           buffers=graph_buffers.cursor())
        decoder_storage = Scratch.allocate(
            weights.config, shard, config.decode_tokens, config.decode_samples, device, buffers=graph_buffers.cursor()
        )
        vision_inputs = VisionInputs.allocate(device)
        vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
        vision_state = VisionState(inputs, vision_prefill, requests, image_slots=config.image_concurrency, image_token=weights.config.text["image_token_id"],
                                   features=FEATURES, hidden=hidden)
        vision_storage = {}
        environment = DecoderEnvironment.load(snapshot, vision_state)
        buffers = dict(
            inputs.buffers(),
            **vision_inputs.buffers(),
            **vision_prefill.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, sampling_grammar_enabled=requests.grammar_enabled,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        forwards, signatures, metadata, scratch = {}, {}, {}, {}
        speculation = None
        if config.dflash:
            speculation = SpeculativePreparation(
                weights,
                environment,
                pool,
                requests,
                inputs,
                decoder_storage,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                workspace=arena,
                runtime=collective,
                vocabulary_runtime=vocabulary_collective,
                context_runtime=context_collective,
                coordinator=coordinator,
            )

    scoring = PromptScoring.allocate(config, device, buffers, frame=frame, group=group,
        ipc=core_storage.peer_storage, runtime=collective, coordinator=coordinator)
    del manifest
    modes = serving_modes(config.dflash, config.mtp_only)
    count = (
        len(modes) * (prefill_graph_count(config.prefill_capacities, scoring) + 4 * len(config.batch_capacities))
        + len(config.speculative_round_shapes)
        + (len(config.batch_capacities) if False in modes else 0)
        + len(PATCH_CAPACITIES)
    )
    with phase(progress, "Construct graph catalog", total=count) as stage:

        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                packed_token_capacity=packed_tokens)
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask", "sampling_grammar_enabled")
        for enabled in modes:
            suffix = "-no-mtp" if config.dflash and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, scoring):
                for capacity in capacities:
                    rows = 1 if mode == "prefill" else capacity
                    name = f"{kind}{capacity}" + (suffix if mode == "prefill" else "")
                    metadata[name] = Metadata.allocate(capacity, rows, blocks, device)
                    storage = prefill_storage if mode == "prefill" else decoder_storage
                    scratch[name] = storage.rows(capacity, rows)
                    decoder = PreparedDecoder(
                        mode_weights,
                        environment,
                        scratch[name],
                        metadata[name],
                        pool,
                        mode=mode, scoring=scoring if kind == "scored_prefill" else None,
                        runtime=prefill_collective if mode == "prefill" and capacity >= DMA_PREFILL_TOKENS else collective,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator,
                        session=session,
                        name=name,
                        workspace=arena,
                    )
                    batch = PreparedBatch(
                        inputs,
                        requests,
                        metadata[name],
                        mode=mode,
                        shard=shard,
                        pool=pool,
                        validate_prefill=vision_state.validate_prefill if mode == "prefill" else None,
                    )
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
                        context_factory=None if speculation is None else speculation.forwards.context,
                    )
                    add(
                        name,
                        forward,
                        kind,
                        rows,
                        capacity if mode == "prefill" else 1,
                        (
                            (*forward_inputs, *vision_prefill.buffers())
                            if mode == "prefill"
                            else forward_inputs
                        ),
                        enabled=enabled,
                    )
        if speculation is not None:
            from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

            for batch, width, packed in sorted(config.speculative_round_shapes, key=lambda shape: (shape[2], shape[0]), reverse=True):
                name = f"speculative{batch}x{width}-tokens{packed}"
                forward = PreparedParallelDraftRound(speculation, batch, width, name, target_token_capacity=packed)
                forward.prepare()
                add(name, forward, "speculative", batch, width, forward_inputs, enabled=True, packed_tokens=packed)
        for capacity in reversed(PATCH_CAPACITIES):
            name = f"vision{capacity}"
            cursor = graph_buffers.cursor()
            vision_storage[capacity] = VisionScratch.allocate(capacity, shard, device, hidden=hidden, buffers=cursor)
            encoder = PreparedVision(
                weights.vision,
                vision_storage[capacity],
                vision_inputs,
                runtime=vision_collective,
                coordinator=coordinator,
                session=session,
                workspace=arena,
                name=name,
                buffers=cursor,
            )
            forward = PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence, buffers=cursor)
            add(name, forward, "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.dflash and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in config.batch_capacities:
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
                )
                add(
                    name,
                    forward,
                    "resume",
                    capacity,
                    1,
                    (*row_inputs, "sampling_grammar_mask", "sampling_grammar_enabled"),
                    enabled=enabled,
                )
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
                    fields = (
                        row_inputs
                        if mode == "snapshot"
                        else ("request_state_rows", *admission.__dataclass_fields__)
                    )
                    add(
                        name,
                        forward,
                        mode,
                        capacity,
                        1,
                        (*fields, "page_tables", *commands.buffers()),
                        enabled=enabled,
                    )
    # Construction-only references would keep their tensors active in the
    # transient pool through tuning; clearing them lets the pool's exit after
    # tuning reclaim the inactive segments. The capture reads forwards and
    # signatures only.
    scratch.clear()
    metadata.clear()
    if progress is not None:
        progress(
            f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB allocated, "
            f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free"
        )
    with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
    # Tuning finalized the arena's bindings; run the registered preparation
    # releases (the staged-attention replay metadata) before capture. The arena
    # stays retained as a resource: vision's varlen attention reads its serving
    # scratch through capture, and the report cites its serving size.
    arena.release_preparation()
    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    pages = initial_pages

    def materialize_cache():
        pool.clear_for_preparation()

    from hyperflare_recipes.components.pdl_compile import pdl_compile_options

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
        materialize=materialize_cache,
        warmup_storage=core_storage,
        compile_options=pdl_compile_options(device),
        compile_kinds=("prefill", "scored_prefill", "decode", "resume", "speculative", "vision"),
    )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)
    free, total = torch.cuda.mem_get_info(device)
    assets = {"tokenizer": verified_file_asset(snapshot / "tokenizer.json")}
    assets["chat_template"] = chat_template_asset(snapshot)
    cache_regions = [history_region(buffers, "cache." + name, tensor, contract_proto.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()]
    buffers["request_pending_token"] = requests.pending_token
    server_config = {
        "identity": identity,
        "model_id": snapshot.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(snapshot,
            eos_token_ids=json.loads((snapshot / "generation_config.json").read_text())["eos_token_id"],
            image_spec=MIMO_V2_IMAGE_SPEC),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool, image_slots=config.image_concurrency, page_tokens=PAGE_TOKENS, draft_lag=0 if config.dflash else None, regions=cache_regions),
    }
    memory = {
        "rank": rank,
        "world_size": shard.world_size,
        "device": config.devices[rank],
        "weights_bytes": weights.allocated_bytes,
        "mapped_host_bytes": 0,
        "offloaded_bytes": 0,
        "continuation_bytes": pool.backing.nbytes,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * layout.row_bytes,
        "state_rows": state_rows,
        "pages": pages,
        "page_bytes": bytes_per_page,
        "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page,
        "completion_output_bytes": completion.nbytes, "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs),
        "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning,
        "compiled_decoder": config.compile_decoder,
    }
    if scoring is not None:
        memory.update(scoring.memory_report())
    if config.dflash:
        server_config.update(
            speculative_widths=tuple(sorted({width for _, width, _ in config.speculative_round_shapes})),
            speculative_token_capacity=speculative_token_capacity(config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width,
        )
        memory.update(speculative_round_shapes=config.speculative_round_shapes,
                      speculative_graph_budget=config.speculative_graph_budget)
    disposable = [
        prefill_storage,
        decoder_storage,
        arena.tensor,
        metadata,
        vision_storage,
        vision_state.arena,
        graph_buffers.chunks,
    ]
    if speculation is not None:
        disposable.append(speculation.draft_scratch)
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)
        if hasattr(forward, "decoder"):
            disposable.append(forward.decoder.scratch_tensors())
        if getattr(forward, "context", None) is not None:
            disposable.append(forward.context.scratch_tensors())
    return PreparedModel(rebuild_weights=declare_weights(weights, components=('embedding', 'norm', 'head', 'draft', 'vision')),
        device=config.devices[rank],
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        session=session,
        server_config=server_config,
        memory_report=memory,
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *storage_ranges(disposable), *completion.zero_ranges()),
        resources=(scoring,
            weights,
            vision_state,
            vision_inputs,
            vision_prefill,
            vision_storage,
            graph_buffers,
            pool,
            requests,
            inputs,
            admission,
            commands,
            arena,
            forwards,
            prefill_storage,
            decoder_storage,
            scratch,
            metadata,
            compiled,
            stream,
            graph_pool,
            session,
            collective,
            prefill_collective,
            vocabulary_collective,
            context_collective,
            vision_collective,
            coordinator,
            speculation,
        ),
        # Across hosts every collective is the one RoCE runtime; close each owner once.
        close_resources=tuple(
            c for c in dict.fromkeys(
                (scoring, context_collective, vision_collective, prefill_collective, vocabulary_collective, collective))
            if c is not None
        ),
    )
