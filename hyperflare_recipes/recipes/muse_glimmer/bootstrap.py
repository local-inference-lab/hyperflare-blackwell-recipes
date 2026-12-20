# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare TP1/TP2/TP4 Muse-Glimmer EXL3 and BF16 text and DFlash-2 graphs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
import gc
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.capacity import (
    batch_capacities,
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
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import GraphBufferPool, ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_recipes.components.collectives import (
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
)
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_modes,
)
from hyperflare_recipes.components.trellis_linear import (
    _device_sm_count,
    release_shared_hadamard_scratch,
    reserve_shared_c_tmp,
    trellis_c_tmp_elements,
)

from .config import PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, PreparedResume, Scratch
from .frontend import prepare_frontend, runtime_assets
from .pool import ContinuationPool, continuation_layout, page_bytes, resolve_kv_dtype
from .recipe import MuseGlimmerParameters, RECIPE
from .weights import ModelWeights


def _default_parameters() -> MuseGlimmerParameters:
    return replace(RECIPE.parameters, speculation=None)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: MuseGlimmerParameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    stream_overlap: bool = False
    draft_snapshot: Path | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def kv_cache_dtype(self) -> str:
        return self.parameters.kv_cache_dtype.dtype

    @property
    def dflash(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def online_mxfp8(self) -> bool:
        return self.parameters.online_mxfp8.enabled

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, MuseGlimmerParameters):
            raise TypeError("Muse-Glimmer PreparationConfig requires MuseGlimmerParameters")
        resolve_kv_dtype(self.kv_cache_dtype)
        if self.mtp_only and (
            not self.dflash
            or max(self.speculative_widths, default=1) <= 1
            or self.speculative_fixed_width == 1
        ):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.speculative_widths and max(self.speculative_widths) > 16:
            raise ValueError("Muse-Glimmer DFlash-2 draft supports at most fifteen draft tokens")
        if (
            len(self.devices) not in (1, 2, 4)
            or len(set(self.devices)) != len(self.devices)
            or any(d < 0 for d in self.devices)
        ):
            raise ValueError("Muse-Glimmer preparation requires 1, 2, or 4 distinct GPUs")
        request_capacity(self.max_active)
        if not PAGE_TOKENS <= self.context <= 1_048_576 or self.context % PAGE_TOKENS:
            raise ValueError("Muse-Glimmer context must be 128-aligned in [128, 1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("Muse-Glimmer prefill chunk must be 64-aligned and fit the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        if self.dflash and self.draft_snapshot is None:
            raise ValueError("Muse-Glimmer DFlash-2 requires a resolved draft checkpoint")
        _ = self.speculative_round_shapes

    @property
    def speculative_round_shapes(self):
        from ignition.components.capacity import parallel_speculative_shapes

        return (
            parallel_speculative_shapes(
                self.max_active,
                self.speculative_widths,
                self.speculative_token_capacity,
                self.speculative_graph_budget or 64,
                fixed_width=self.speculative_fixed_width,
            )
            if self.dflash
            else ()
        )

    @property
    def decode_tokens(self) -> int:
        return max(
            (packed for _, _, packed in self.speculative_round_shapes),
            default=request_capacity(self.max_active),
        )

    @property
    def decode_samples(self) -> int:
        return max(
            (batch * width for batch, width, _ in self.speculative_round_shapes),
            default=request_capacity(self.max_active),
        )

    @property
    def completion_token_capacity(self) -> int:
        return max((width for _, width, _ in self.speculative_round_shapes), default=1)


def prepare(snapshot, config: PreparationConfig, *, progress=None, core_storage=None) -> PreparedModel:
    """Single-GPU (TP1) Muse-Glimmer preparation entry point."""
    if len(config.devices) != 1:
        raise ValueError("single-GPU prepare requires len(config.devices) == 1; use prepare_rank for TP")
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config: PreparationConfig, *, rank: int, group, progress=None, core_storage):
    snapshot = Path(snapshot).resolve()
    world_size = len(config.devices)
    shard = TensorParallelShard(rank, world_size)
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    kv_dtype = resolve_kv_dtype(config.kv_cache_dtype)
    kv_dtype_name = str(kv_dtype).removeprefix("torch.")
    draft_snapshot = Path(config.draft_snapshot).resolve() if config.dflash else None
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        from hyperflare_recipes.components.model import validate_max_position_embeddings

        validate_max_position_embeddings(manifest.metadata_path, config.context, recipe="Muse-Glimmer")
        headers = [s.header_sha256 for s in manifest.shards]
        draft_headers = (
            [s.header_sha256 for s in inspect_indexed_checkpoint(draft_snapshot).shards]
            if config.dflash
            else []
        )
    weights = ModelWeights.load(
        manifest,
        device,
        shard=shard,
        progress=progress,
        core_storage=core_storage,
        draft_snapshot=draft_snapshot,
        online_mxfp8=config.online_mxfp8,
    )
    del manifest
    release_unused()
    if weights.config.is_exl3 and device.type == "cuda" and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1)):
        from hyperflare_recipes.components.muse_glimmer_kernels import prepare_muse_glimmer_kernels

        prepare_muse_glimmer_kernels(device, kernel_cache=config.kernel_cache)
    layout = continuation_layout(weights.config, shard, kv_dtype=kv_dtype, dflash=config.dflash)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold one complete Muse-Glimmer continuation")
    slots = request_capacity(config.max_active)
    blocks = config.context // PAGE_TOKENS
    draft_rows = slots * weights.config.draft.block_size if config.dflash else 0
    tokens = max(config.prefill_chunk_size, config.decode_tokens, draft_rows)
    state_rows = slots + snapshots
    pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
    total_memory = (
        torch.cuda.mem_get_info(device)[1]
        if group is None
        else minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)
    )
    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.allocate(
            weights.config,
            shard,
            state_rows + 1,
            pages,
            device,
            storage=core_storage,
            maximum_pages=total_memory // page_bytes(weights.config, shard, kv_dtype=kv_dtype),
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + slots) if core_storage is not None else None,
            kv_dtype=kv_dtype,
            dflash=config.dflash,
        )
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device
        )
        grammar_delivery = attach_recipe_grammar_delivery(
            requests, config, completion, frame=frame, shard=shard
        )
        coordinator = CollectivePreparation(group) if group is not None else None
        if world_size == 1:
            collective = prefill_collective = vocabulary_collective = embedding_collective = None
        else:
            ipc = None if core_storage is None else core_storage.peer_storage
            collective = create_all_reduce_runtime(
                group,
                device,
                max_tokens=max(config.decode_tokens, draft_rows),
                hidden_size=weights.config.hidden,
                ipc=ipc,
            )
            prefill_collective = create_dma_all_reduce_runtime(
                group,
                device,
                max_tokens=tokens,
                hidden_size=weights.config.hidden,
                ipc=ipc,
            )
            vocabulary_collective = create_all_gather_runtime(
                group,
                device,
                max_rows=max(config.decode_samples, draft_rows),
                columns=weights.config.vocabulary_partition(shard)[2] * world_size,
                ipc=ipc,
            )
            embedding_collective = create_all_gather_runtime(
                group,
                device,
                max_rows=min(tokens, 128),
                columns=weights.config.hidden,
                ipc=ipc,
            )
        identity = hashlib.sha256(
            json.dumps(
                dict(
                    config=weights.config.text,
                    quantization=weights.config.quantization,
                    headers=headers,
                    draft=None if weights.config.draft is None else weights.config.draft.text,
                    draft_headers=draft_headers,
                    online_mxfp8=config.online_mxfp8,
                    kv_dtype=kv_dtype_name,
                    world_size=world_size,
                    contract="muse-glimmer.text.v1",
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="muse_glimmer",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        shared_c_tmp = None
        if weights.config.is_exl3:
            sms = _device_sm_count(device)
            local_inter = weights.config.intermediate // shard.world_size
            _, _, vocab_width = weights.config.vocabulary_partition(shard)
            max_c_tmp_elems = max(
                trellis_c_tmp_elements(tokens, max(weights.config.hidden, local_inter), sms=sms),
                trellis_c_tmp_elements(
                    max(1, config.decode_samples, draft_rows, slots, tokens if config.prompt_logprobs else 1),
                    vocab_width,
                    sms=sms,
                ),
            )
            with (
                core_storage.retained_storage()
                if core_storage is not None
                else _NullScratchPool()
            ):
                shared_c_tmp = reserve_shared_c_tmp(session, device, max_c_tmp_elems)
        graph_buffers, private_buffers = (GraphBufferPool(device, chunk_bytes=2 << 20) for _ in range(2))
        scratch_pool_ctx = (
            core_storage.scratch_pool()
            if core_storage is not None
            else _NullScratchPool()
        )
        with scratch_pool_ctx as scratch_pool:
            prefill_storage = Scratch.allocate(
                weights.config,
                shard,
                config.prefill_chunk_size,
                1,
                device,
                kv_dtype=kv_dtype,
                buffers=graph_buffers.cursor(),
                allocate_trellis_staging=False,
            )
            decode_storage = Scratch.allocate(
                weights.config,
                shard,
                config.decode_tokens,
                config.decode_samples,
                device,
                kv_dtype=kv_dtype,
                buffers=graph_buffers.cursor(),
                allocate_trellis_staging=False,
            )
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
        speculation = None
        if config.dflash:
            from .dflash import SpeculativePreparation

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
                runtime=collective,
                vocabulary_runtime=vocabulary_collective,
                context_runtime=embedding_collective,
                embedding_runtime=embedding_collective,
                coordinator=coordinator,
                verification_width=max(config.speculative_widths),
                block_size=weights.config.draft.block_size,
            )
    scoring = PromptScoring.allocate(
        config,
        device,
        buffers,
        frame=frame,
        group=group,
        ipc=None if core_storage is None else core_storage.peer_storage,
        runtime=collective,
        coordinator=coordinator,
    )
    forwards, signatures, metadata = {}, {}, {}
    prefills = prefill_capacities(config.prefill_chunk_size)
    batches = batch_capacities(config.max_active)
    with phase(progress, "Construct graph catalog"):

        def add(name, forward, kind, rows, toks, fields, *, enabled=None, packed_tokens=0):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                rows,
                toks,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed_tokens,
            )

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        modes = serving_modes(config.dflash, config.mtp_only)
        for enabled in modes:
            suffix = "-no-mtp" if config.dflash and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, sizes in prefill_modes(prefills, () if enabled else reversed(batches), scoring):
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    name = f"{kind}{capacity}" + (suffix if mode == "prefill" else "")
                    private = private_buffers.cursor()
                    m = metadata[name] = Metadata.allocate(capacity, rows, blocks, device, buffers=private)
                    scratch = (prefill_storage if mode == "prefill" else decode_storage).rows(capacity, rows)
                    decoder = PreparedDecoder(
                        mode_weights,
                        scratch,
                        m,
                        pool,
                        mode=mode,
                        runtime=prefill_collective if mode == "prefill" else collective,
                        embedding_runtime=embedding_collective,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator,
                        session=session,
                        name=name,
                        workspace=arena,
                        buffers=private,
                        scoring=scoring if kind == "scored_prefill" else None,
                    )
                    batch = PreparedBatch(inputs, requests, m, mode=mode, shard=shard, pool=pool, buffers=private)
                    context_factory = None
                    if enabled and speculation is not None:
                        from hyperflare_recipes.components.dflash2 import PreparedContext

                        context_factory = partial(
                            PreparedContext,
                            runtime=embedding_collective,
                            coordinator=coordinator,
                            compact_prefill=(mode == "prefill"),
                            examples=speculation.examples,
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
                        context_factory=context_factory,
                        absorb_context=bool(enabled),
                    )
                    add(
                        name,
                        forward,
                        kind,
                        rows,
                        capacity if mode == "prefill" else 1,
                        forward_inputs,
                        enabled=enabled,
                    )
        if speculation is not None:
            for batch, width, packed in sorted(
                config.speculative_round_shapes,
                key=lambda shape: (shape[2], shape[0]),
                reverse=True,
            ):
                name = f"speculative{batch}x{width}-tokens{packed}"
                forward = speculation.round(
                    batch,
                    width,
                    name,
                    target_token_capacity=packed,
                )
                add(
                    name,
                    forward,
                    "speculative",
                    batch,
                    width,
                    forward_inputs,
                    enabled=True,
                    packed_tokens=packed,
                )
            speculation.release_examples()
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.dflash and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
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
                )
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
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
    with phase(progress, "Prepare and tune kernels") as stage:
        transient_ctx = core_storage.transient() if core_storage is not None else _NullScratchPool()
        with transient_ctx:
            tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
    graph_buffer_bytes = graph_buffers.nbytes
    if weights.config.is_exl3:
        release_shared_hadamard_scratch(session, device)
    prefill_storage = decode_storage = scratch = m = decoder = batch = None
    graph_buffers = None
    _release_preparation_session_owners(session)
    arena.release_preparation()
    if core_storage is not None:
        if (
            getattr(core_storage, "_retained_storage_depth", 0) == 0
            and getattr(core_storage, "_retained_pool", None) is not None
        ):
            core_storage._retained_pool = None
        gc.collect()
        torch.cuda.synchronize(device)
        scratch_pool.retire(discard_unbacked=True)
    release_unused()
    gc.collect()
    _clear_ws = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if callable(_clear_ws):
        _clear_ws()
    torch.cuda.empty_cache()
    if core_storage is not None and hasattr(core_storage, "seal_low_window"):
        core_storage.seal_low_window()
    stream = torch.cuda.Stream(device=device)
    graph_pool = None if core_storage is None else core_storage.graph_pool.id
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
        materialize=pool.clear_for_preparation,
        warmup_storage=core_storage,
        compile_kinds=("prefill", "scored_prefill", "decode", "resume", "speculative"),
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
        max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=frontend,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=vocabulary,
            draft_lag=0 if config.dflash else None,
            kv_dtype=kv_dtype,
        ),
    )
    free, total = torch.cuda.mem_get_info(device)
    p_bytes = page_bytes(weights.config, shard, kv_dtype=kv_dtype)
    memory = dict(
        rank=rank,
        world_size=world_size,
        device=config.devices[rank],
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0,
        offloaded_bytes=0,
        continuation_bytes=pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages,
        page_bytes=p_bytes,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * p_bytes,
        kv_dtype=kv_dtype_name,
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.nbytes,
        graphs=len(graphs),
        graph_buffer_bytes=graph_buffer_bytes,
        private_buffer_bytes=private_buffers.nbytes,
        prefill_capacities=prefills,
        free_device_bytes=free,
        total_device_bytes=total,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
    )
    if scoring is not None:
        memory.update(scoring.memory_report())
    if config.dflash:
        from ignition.components.capacity import speculative_token_capacity

        server_config.update(
            speculative_widths=tuple(sorted({width for _, width, _ in config.speculative_round_shapes})),
            speculative_token_capacity=speculative_token_capacity(
                config.max_active,
                max(config.speculative_widths),
                config.speculative_token_capacity,
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )
        memory.update(
            speculative_round_shapes=config.speculative_round_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
        )
    channels = (collective, prefill_collective, vocabulary_collective, embedding_collective)
    disposable = [
        arena.tensor,
        metadata,
        private_buffers.chunks,
    ]
    if shared_c_tmp is not None:
        disposable.append(shared_c_tmp)
    if speculation is not None:
        memory.update(
            speculative_buffer_bytes=0,
            context_buffer_bytes=0,
        )
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if hasattr(forward, "scratch_tensors"):
            disposable.append(forward.scratch_tensors())
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)
        if hasattr(forward, "decoder"):
            disposable.append(forward.decoder.scratch_tensors())
    return PreparedModel(
        rebuild_weights=declare_weights(weights, components=("embedding", "norm", "head", "draft")),
        device=config.devices[rank],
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
            shared_c_tmp,
            metadata,
            compiled,
            stream,
            graph_pool,
            session,
            coordinator,
            *channels,
            private_buffers,
            speculation,
        ),
        close_resources=tuple(c for c in (*channels, scoring) if c is not None),
    )


def _release_preparation_session_owners(session) -> None:
    """Release tuning, example, and compiled-program owners before retiring scratch pools."""
    clear_tuning_owners = getattr(session, "clear_tuning_owners", None)
    if callable(clear_tuning_owners):
        clear_tuning_owners()
    else:
        clear_private_tuning_owners = getattr(session, "_clear_tuning_owners", None)
        if callable(clear_private_tuning_owners):
            clear_private_tuning_owners()
    if hasattr(session, "release_example_owners"):
        session.release_example_owners()
    if hasattr(session, "reclaim_programs"):
        session.reclaim_programs()


class _NullScratchPool:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def release_backing(self):
        pass

    def materialize(self):
        pass

    def retire(self, *, discard_unbacked=False):
        pass
