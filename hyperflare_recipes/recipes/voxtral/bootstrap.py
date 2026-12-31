# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single- and multi-rank preparation, tuning, CUDA graph capture, and export for Voxtral."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch

from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
    one_shot_all_reduce_tokens,
)
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.pdl_compile import pdl_compile_options
from hyperflare_recipes.components.prompt_logprobs import terminal_prefill_capacities
from hyperflare_recipes.components.weights import transient_storage_context
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.components.capacity import batch_capacities, prefill_capacities, request_capacity
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .audio import PreparedVoxtralAudioEncoder
from .audio_state import (
    AudioInputs,
    AudioState,
    PrefillAudioInputs,
    PreparedAudioEncode,
    VoxtralPrefillValidator,
)
from .config import (
    DEFAULT_CONTEXT,
    PAGE_TOKENS,
    audio_max_tokens,
    validate_max_audio_chunks,
)
from .contract import prepare as prepare_contract
from .decoder import DecoderScratch, PreparedDecoder
from .frontend import prepare as prepare_frontend_settings, runtime_assets
from .pool import ContinuationPool, continuation_layout, page_bytes, resolve_kv_dtype
from .recipe import RECIPE, VoxtralParameters
from .tokenizer import convert_with_config
from .weights import ModelWeights


def _default_parameters() -> VoxtralParameters:
    return RECIPE.parameters


def _dedupe_close_resources(*resources):
    seen = set()
    ordered = []
    for res in resources:
        if res is None or id(res) in seen:
            continue
        seen.add(id(res))
        ordered.append(res)
    return tuple(ordered)


@contextmanager
def _close_on_failure(resources_fn):
    try:
        yield
    except BaseException:
        for res in _dedupe_close_resources(*resources_fn()):
            close = getattr(res, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            else:
                exit_fn = getattr(res, "__exit__", None)
                if callable(exit_fn):
                    try:
                        exit_fn(None, None, None)
                    except Exception:
                        pass
        raise


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: VoxtralParameters = field(default_factory=_default_parameters)
    device: int = 0
    devices: tuple[int, ...] | None = None
    hosts: tuple[str, ...] | None = None
    context: int = DEFAULT_CONTEXT
    minimum_pages: int = 8

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def online_mxfp8(self) -> bool:
        return self.parameters.online_mxfp8.enabled

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        return ()

    @property
    def kv_cache_dtype(self) -> str:
        return self.parameters.kv_cache_dtype.dtype

    @property
    def kv_dtype(self) -> torch.dtype:
        return resolve_kv_dtype(self.kv_cache_dtype)

    @property
    def max_audio_chunks(self) -> int:
        return self.parameters.max_audio_chunks

    @property
    def decode_tokens(self) -> int:
        return request_capacity(self.max_active)

    @property
    def token_capacity(self) -> int:
        return max(self.prefill_chunk_size, self.decode_tokens)

    @property
    def all_reduce_tokens(self) -> int:
        return one_shot_all_reduce_tokens(
            decode_tokens=self.decode_tokens,
            prefill_capacities=prefill_capacities(self.prefill_chunk_size),
            dma_threshold=DMA_PREFILL_TOKENS,
            prompt_logprobs=False,
        )

    def __post_init__(self):
        if not isinstance(self.parameters, VoxtralParameters):
            raise TypeError("Voxtral PreparationConfig requires VoxtralParameters")
        if self.parameters.speculation is not None:
            raise ValueError("Voxtral preparation does not support speculative decoding")
        if type(self.online_mxfp8) is not bool:
            raise TypeError("online MXFP8 selection must be a boolean")
        resolve_kv_dtype(self.kv_cache_dtype)
        validate_max_audio_chunks(self.max_audio_chunks)
        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error is not None:
            raise ValueError(error)
        if self.devices is not None:
            placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
            if (
                not isinstance(self.devices, tuple)
                or len(self.devices) not in (1, 2, 4)
                or len(set(placements)) != len(self.devices)
                or (
                    self.hosts is not None
                    and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                )
                or any(type(d) is not int or d < 0 for d in self.devices)
            ):
                raise ValueError("Voxtral requires one, two, or four distinct CUDA devices")
        elif self.hosts is not None:
            raise ValueError("ranks on separate hosts require their devices")
        request_capacity(self.max_active)
        if not PAGE_TOKENS <= self.context <= DEFAULT_CONTEXT or self.context % PAGE_TOKENS:
            raise ValueError(f"Voxtral context must be 128-aligned in [128, {DEFAULT_CONTEXT}]")
        if not PAGE_TOKENS <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % PAGE_TOKENS:
            raise ValueError("Voxtral prefill chunk must be 128-aligned and fit the context")
        if self.prefill_chunk_size < audio_max_tokens(self.max_audio_chunks):
            raise ValueError(
                f"Voxtral audio needs a prefill chunk of at least {audio_max_tokens(self.max_audio_chunks)} tokens "
                f"for max_audio_chunks={self.max_audio_chunks}"
            )
        if audio_max_tokens(self.max_audio_chunks) + 64 > self.context:
            raise ValueError(
                f"Voxtral max_audio_chunks={self.max_audio_chunks} ({audio_max_tokens(self.max_audio_chunks)} tokens) "
                f"exceeds context {self.context}"
            )
        if type(self.minimum_pages) is not int or self.minimum_pages <= 0:
            raise ValueError("minimum page capacity must be a positive integer")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")


def _uses_prefill_dma(kind: str, tokens: int) -> bool:
    return kind == "prefill" and tokens >= DMA_PREFILL_TOKENS


def _collective_runtimes(
    config: PreparationConfig,
    group,
    device: torch.device,
    *,
    coordinator,
    core_storage,
    hidden: int,
    local_vocab: int,
    world_size: int,
    sample_rows: int,
):
    if group is None:
        return None, None, None
    if coordinator is not None and coordinator.spans_hosts:
        gather_bytes = sample_rows * local_vocab * 2
        runtime = create_roce_runtime(
            group,
            device,
            max_tokens=config.decode_tokens,
            pipe_tokens=config.token_capacity,
            hidden_size=hidden,
            gather_bytes=gather_bytes,
            ring=config.roce_ring,
            ring_open=config.roce_chain,
            core_storage=core_storage,
        )
        return runtime, runtime, runtime
    ipc = None if core_storage is None else core_storage.peer_storage
    collective = create_all_reduce_runtime(
        group,
        device,
        max_tokens=config.all_reduce_tokens,
        hidden_size=hidden,
        ipc=ipc,
    )
    dma_tokens = config.prefill_chunk_size if _uses_prefill_dma("prefill", config.prefill_chunk_size) else 0
    prefill_collective = (
        create_dma_all_reduce_runtime(
            group,
            device,
            max_tokens=dma_tokens,
            hidden_size=hidden,
            ipc=ipc,
        )
        if dma_tokens > 0
        else collective
    )
    vocabulary_collective = create_all_gather_runtime(
        group,
        device,
        max_rows=sample_rows,
        columns=local_vocab * world_size,
        ipc=ipc,
    )
    return collective, prefill_collective, vocabulary_collective


@with_autotune_effort
@torch.no_grad()
def prepare_rank(
    snapshot: Path | str,
    config: PreparationConfig = PreparationConfig(),
    *,
    rank: int = 0,
    group=None,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, 1 if config.devices is None else len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("Voxtral tensor-parallel preparation requires an established control group")
    device_id = config.device if config.devices is None else config.devices[rank]
    device = torch.device("cuda", device_id)
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)

    with transient_storage_context(core_storage):
        weights = ModelWeights.load(
            manifest,
            device,
            shard=shard,
            online_mxfp8=config.online_mxfp8,
            progress=progress,
        )
    if torch.cuda.get_device_properties(device).is_integrated:
        from ignition.preparation.host_memory import release_page_cache

        release_page_cache(manifest.shard_paths)
    release_unused()

    effective_context = min(config.context, weights.config.max_position_embeddings)
    effective_context = (effective_context // PAGE_TOKENS) * PAGE_TOKENS
    if config.prefill_chunk_size > effective_context:
        raise ValueError("Voxtral prefill chunk size exceeds the checkpoint's max_position_embeddings")
    if config.prefill_chunk_size < audio_max_tokens(config.max_audio_chunks):
        raise ValueError(
            f"Voxtral audio needs a prefill chunk of at least {audio_max_tokens(config.max_audio_chunks)} tokens "
            f"for max_audio_chunks={config.max_audio_chunks}"
        )
    if audio_max_tokens(config.max_audio_chunks) + 64 > effective_context:
        raise ValueError(
            f"Voxtral max_audio_chunks={config.max_audio_chunks} exceeds effective context {effective_context}"
        )
    converted_tokenizer = convert_with_config(snapshot, model_max_length=effective_context)

    kv_dtype = config.kv_dtype
    layout = continuation_layout(weights.config, shard, kv_dtype=kv_dtype)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if core_storage is None:
        snapshots = min(snapshots, 256)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete Voxtral continuation")

    slots = request_capacity(config.max_active)
    blocks = effective_context // PAGE_TOKENS
    tokens = config.token_capacity
    state_rows = slots + snapshots
    prep_pages = config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
    pages = max(prep_pages, config.minimum_pages)
    initial_pages = prep_pages if core_storage is not None else pages
    pbytes = page_bytes(weights.config, shard, kv_dtype=kv_dtype)
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)

    session = None
    collective = prefill_collective = vocabulary_collective = grammar_delivery = None

    with _close_on_failure(lambda: (session, grammar_delivery, prefill_collective, vocabulary_collective, collective)):
        with phase(progress, "Allocate model state"):
            pool = ContinuationPool.for_model(
                weights.config,
                state_rows + 1,
                initial_pages,
                device,
                shard=shard,
                kv_dtype=kv_dtype,
                storage=core_storage,
                maximum_pages=max(pages, total_memory // max(pbytes, 1)),
                maximum_rows=max(state_rows + 1, total_memory // max(layout.row_bytes, 1)),
                backed_slots=min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else None,
            )
            vocabulary = weights.config.vocabulary
            requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
            inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
            admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
            commands = StateCommands.allocate(device, capacity=slots)
            frame = torch.zeros(1, dtype=torch.int32, device=device)
            sequence = torch.zeros(1, dtype=torch.int64, device=device)
            completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
            grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)

            coordinator = CollectivePreparation(group) if group is not None else None
            local_vocab = weights.config.vocabulary_partition(shard)[2]
            collective, prefill_collective, vocabulary_collective = _collective_runtimes(
                config,
                group,
                device,
                coordinator=coordinator,
                core_storage=core_storage,
                hidden=weights.config.hidden,
                local_vocab=local_vocab,
                world_size=shard.world_size,
                sample_rows=slots,
            )

            identity_payload = {
                "architecture": weights.config.architecture,
                "config": weights.config.text,
                "audio": weights.config.audio,
                "headers": [s.header_sha256 for s in manifest.shards],
                "world_size": shard.world_size,
                "max_audio_chunks": config.max_audio_chunks,
                "kv_cache_dtype": config.kv_cache_dtype,
                "context": effective_context,
                "contract": "voxtral.audio.v1",
            }
            if config.online_mxfp8:
                identity_payload["online_mxfp8"] = True
            identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()

            session = RecordedPreparationSession(
                compile_workers=config.compile_workers,
                autotune_effort=config.autotune_effort,
                tuning_replica=config.tuning_replica,
                native_dense_activations=config.native_dense_activations,
                lock_gpu_clocks=config.lock_gpu_clocks,
                device=device,
                checkpoint=identity,
                workload_schema="voxtral",
                numerical_policy="default",
                coordinator=coordinator,
                headroom_bytes=config.headroom_bytes,
                benchmark_storage=core_storage,
            )
            session.__enter__()
            register_benchmark_state(
                session,
                pool.reserved_backing,
                storage=pool.reserved_backing,
                restore=pool.clear_for_preparation,
            )
            arena = ScratchArena(device)
            session.register_scratch(arena)

            audio_inputs = AudioInputs.allocate(device, max_chunks=config.max_audio_chunks)
            audio_prefill = PrefillAudioInputs.allocate(slots, device)
            audio_state = AudioState(
                inputs,
                audio_prefill,
                requests,
                audio_token_id=weights.config.audio_token_id,
                hidden=weights.config.hidden,
                feature_slots=slots,
                max_chunks=config.max_audio_chunks,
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
                **audio_inputs.buffers(),
                **audio_prefill.buffers(),
            )

            prefill_storage = DecoderScratch.allocate(
                weights.config, config.prefill_chunk_size, 1, device, shard=shard
            )
            decode_storage = DecoderScratch.allocate(weights.config, slots, slots, device, shard=shard)

        forwards, signatures = {}, {}
        prefills = prefill_capacities(config.prefill_chunk_size)
        batches = batch_capacities(config.max_active)
        terminal_caps = set(
            terminal_prefill_capacities(prefills, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"))
        )
        total_graphs = len(prefills) + len(terminal_caps) + 5 * len(batches) + 1
        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        prefill_validator = VoxtralPrefillValidator(audio_state)

        with phase(progress, "Construct graph catalog", total=total_graphs) as stage:

            def add(name, forward, kind, rows, tokens_count, fields, *, enabled=None):
                forwards[name] = forward
                signatures[name] = GraphSignature(
                    kind,
                    rows,
                    tokens_count,
                    tuple(fields),
                    speculation_enabled=enabled,
                )
                stage.update(advance=1)

            audio_encoder = PreparedVoxtralAudioEncoder(
                weights.audio,
                weights.config,
                max_chunks=config.max_audio_chunks,
                device=device,
            )
            audio_forward = PreparedAudioEncode(
                audio_encoder, audio_inputs, audio_state, completion, frame, sequence
            )
            add(
                "audio_encode",
                audio_forward,
                "audio_encode",
                1,
                1,
                tuple(audio_inputs.buffers()),
                enabled=None,
            )

            for capacity in reversed(prefills):
                variants = (
                    (("prefill", False), ("terminal_prefill", True))
                    if capacity in terminal_caps
                    else (("prefill", True),)
                )
                for graph_kind, sample in variants:
                    name = f"{graph_kind}{capacity}"
                    m = Metadata.allocate(capacity, 1, blocks, device)
                    scratch = prefill_storage.rows(capacity, 1)
                    runtime = prefill_collective if _uses_prefill_dma("prefill", capacity) else collective
                    decoder = PreparedDecoder(
                        weights,
                        scratch,
                        m,
                        pool,
                        mode="prefill",
                        runtime=runtime,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator,
                        session=session,
                        workspace=arena,
                        name=name,
                        audio_state=audio_state,
                        activation_mode="auto",
                        sample=sample,
                    )
                    batch = PreparedBatch(
                        inputs,
                        requests,
                        m,
                        mode="prefill",
                        shard=weights.shard,
                        pool=pool,
                        validate_prefill=prefill_validator,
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
                        name=f"{name}.generation",
                        workspace=arena,
                        sample=sample,
                        absorb_context=False,
                    )
                    add(
                        name,
                        forward,
                        graph_kind,
                        1,
                        capacity,
                        (*forward_inputs, "audio_feature_slots"),
                        enabled=False,
                    )

            for capacity in reversed(batches):
                name = f"decode{capacity}"
                m = Metadata.allocate(capacity, capacity, blocks, device)
                scratch = decode_storage.rows(capacity, capacity)
                decoder = PreparedDecoder(
                    weights,
                    scratch,
                    m,
                    pool,
                    mode="decode",
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    workspace=arena,
                    name=name,
                    audio_state=None,
                    activation_mode="auto",
                    sample=True,
                )
                batch = PreparedBatch(inputs, requests, m, mode="decode", shard=weights.shard, pool=pool)
                forward = PreparedGeneration(
                    decoder,
                    batch,
                    completion,
                    frame,
                    sequence,
                    runtime=collective,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.generation",
                    workspace=arena,
                    sample=True,
                    absorb_context=False,
                )
                add(name, forward, "decode", capacity, 1, forward_inputs, enabled=False)

            for capacity in reversed(batches):
                res_name = f"resume{capacity}"
                add(
                    res_name,
                    PreparedResume(
                        weights,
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
                        name=res_name,
                        activation_mode="auto",
                        workspace=arena,
                    ),
                    "resume",
                    capacity,
                    1,
                    (*row_inputs, "sampling_grammar_mask"),
                    enabled=False,
                )
                for mode in ("init", "restore", "snapshot"):
                    mname = f"{mode}{capacity}"
                    fwd = PreparedMaintenance(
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
                        name=mname,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=False,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(mname, fwd, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=False)

        del m, scratch
        prefill_storage = decode_storage = None
        with phase(progress, "Prepare and tune kernels") as stage, transient_storage_context(core_storage):
            tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
        arena.release_preparation()

        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

        def materialize():
            if core_storage is not None and pages > initial_pages:
                core_storage.grow("KV_PAGES", pages)
                pool.memory_capacity[1] = pages
            pool.clear_for_preparation()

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
            compile_options=pdl_compile_options(device),
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=materialize,
            warmup_storage=core_storage,
            compile_kinds=("prefill", "terminal_prefill", "decode", "resume", "init", "restore", "snapshot"),
        )
        session.freeze()
        pool.clear_for_preparation()
        torch.cuda.synchronize(device)
        release_unused()
        if group is not None:
            torch.distributed.barrier(group=group)

        tokenizer, _ = converted_tokenizer
        assets = runtime_assets(snapshot, tokenizer=tokenizer)
        frontend = prepare_frontend_settings(snapshot, converted=converted_tokenizer)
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
                signatures,
                buffers,
                pool,
                vocabulary=vocabulary,
                audio_slots=slots,
                max_audio_chunks=config.max_audio_chunks,
            ),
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
            page_bytes=pbytes,
            page_tokens=PAGE_TOKENS,
            kv_bytes=pages * pbytes,
            kv_dtype="bfloat16" if kv_dtype == torch.bfloat16 else "float8_e4m3fn",
            online_mxfp8=config.online_mxfp8,
            completion_output_bytes=completion.nbytes,
            operator_scratch_bytes=arena.nbytes,
            audio_feature_bytes=audio_state.arena.nbytes,
            max_audio_chunks=config.max_audio_chunks,
            graphs=len(graphs),
            prefill_capacities=prefills,
            free_device_bytes=free,
            total_device_bytes=total,
            headroom_bytes=config.headroom_bytes,
            tuning=tuning,
            compiled_decoder=config.compile_decoder,
        )

        close_resources = _dedupe_close_resources(prefill_collective, vocabulary_collective, collective)
        return PreparedModel(
            rebuild_weights=declare_weights(
                weights,
                components=("embedding", "norm", "head", "audio"),
                aliases=(("weights.head", "weights.embedding"),) if weights.head is weights.embedding else (),
            ),
            device=device_id,
            graphs=graphs,
            buffers=buffers,
            signatures={name: signatures[name] for name in graphs},
            max_active=config.max_active,
            grammar_delivery=grammar_delivery,
            session=session,
            server_config=server_config,
            memory_report=memory,
            close_resources=close_resources,
            export_zero_ranges=(
                *storage_ranges([arena.tensor, *audio_state.zero_tensors()]),
                *completion.zero_ranges(),
            ),
            resources=(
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
                collective,
                prefill_collective,
                vocabulary_collective,
                audio_inputs,
                audio_prefill,
                audio_state,
                audio_encoder,
                audio_forward,
                completion,
            ),
        )


def prepare(
    snapshot: Path | str,
    config: PreparationConfig = PreparationConfig(),
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
