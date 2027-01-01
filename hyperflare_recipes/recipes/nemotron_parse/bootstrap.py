# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU preparation, tuning, CUDA graph capture, and export for Nemotron-3.5-Parse."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.mixed_batch import non_mixed_forward_inputs
from hyperflare_recipes.components.sampling_grammar import SAMPLING_GRAMMAR_INPUTS
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, prepare_batch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.pdl_compile import pdl_compile_options
from hyperflare_recipes.components.prompt_logprobs import terminal_prefill_capacities
from hyperflare_recipes.components.speculation import SpeculativeRngState
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.components.capacity import (
    batch_capacities,
    image_capacity,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import (
    FEATURES_PER_REQUEST,
    IMAGE_TOKEN_ID,
    MAX_CONTEXT,
    NemotronParseConfig,
    PAGE_TOKENS,
    PATCH_CAPACITIES,
)
from .contract import prepare as prepare_contract
from .cute_decode_megakernel import (
    MEGAKERNEL_SERVE_MAX_TOKENS,
    get_compiled_megakernel,
    megakernel_scratch_layout,
)
from .cute_kernels import precompile_all as precompile_cute_kernels
from .decoder import DecoderScratch, PreparedDecoder
from .frontend import prepare as prepare_frontend_settings, runtime_assets
from .mtp import PreparedNemotronSpeculativeRound
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import NemotronParseParameters, RECIPE
from .vision import PreparedVision, PreparedVisionGeneration, VisionInputs, VisionScratch
from .weights import ModelWeights


def _default_parameters() -> NemotronParseParameters:
    return RECIPE.parameters


def resolve_precision(params: NemotronParseParameters) -> tuple[bool, bool, bool, bool, str]:
    """Map --online-mxfp8 + --online-mxfp8-scope to (llm_mxfp8, vit_mxfp8, head_mxfp8, fp8_vit_attn, kv_dtype)."""
    if not params.online_mxfp8.enabled:
        return False, False, False, False, "bfloat16"
    scope = params.online_mxfp8.scope or "all-head-fp8kv-fp8attn"
    if scope in ("bf16kv", "llm-bf16kv-bf16vit", "llm-only"):
        return True, False, False, False, "bfloat16"
    if scope == "llm-fp8kv-bf16vit":
        return True, False, False, False, "float8_e4m3fn"
    if scope == "all-head-bf16kv-bf16vit":
        return True, False, True, False, "bfloat16"
    if scope == "all-head-fp8kv-bf16vit":
        return True, False, True, False, "float8_e4m3fn"
    if scope == "all-head-bf16kv-fp8attn":
        return True, False, True, True, "bfloat16"
    if scope == "all-head-fp8kv-fp8attn":
        return True, False, True, True, "float8_e4m3fn"
    if scope == "all-head-bf16kv-fp8vit":
        return True, True, True, True, "bfloat16"
    if scope == "all-head-fp8kv-fp8vit":
        return True, True, True, True, "float8_e4m3fn"
    raise ValueError(f"unsupported nemotron_parse online_mxfp8 scope: {scope!r}")


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: NemotronParseParameters = field(default_factory=_default_parameters)
    device: int = 0
    context: int = MAX_CONTEXT

    @property
    def vision(self) -> bool:
        return (
            self.parameters.vision is not None
            and not self.parameters.vision.language_model_only
            and self.image_concurrency > 0
        )

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        return (
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if self.mtp
            else ()
        )

    @property
    def completion_token_capacity(self) -> int:
        return max((width for _, width in self.speculative_shapes), default=1)

    def __post_init__(self):
        if not isinstance(self.parameters, NemotronParseParameters):
            raise TypeError("NemotronParse PreparationConfig requires NemotronParseParameters")
        if type(self.device) is not int or self.device < 0:
            raise ValueError("NemotronParse preparation requires a non-negative GPU ordinal")
        request_capacity(self.max_active)
        if self.vision:
            image_capacity(self.max_active, self.image_concurrency)
        if not PAGE_TOKENS <= self.context <= MAX_CONTEXT or self.context % PAGE_TOKENS:
            raise ValueError(f"NemotronParse context must be 128-aligned in [128, {MAX_CONTEXT}]")
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("NemotronParse prefill chunk must be 128-aligned and fit context")
        if self.mtp:
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if max(self.speculative_widths) > 2:
                raise ValueError("Nemotron-3.5-Parse MTP supports at most 1 draft token (width <= 2)")
        if self.mtp_only and (not self.mtp or max(self.speculative_widths, default=1) <= 1):
            raise ValueError("--mtp-only requires enabled 1-step MTP speculation")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")


@torch.no_grad()
@with_autotune_effort
def prepare(
    snapshot: Path,
    config: PreparationConfig = PreparationConfig(),
    *,
    progress=None,
    core_storage,
) -> PreparedModel:
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    llm_mxfp8, vit_mxfp8, head_mxfp8, fp8_vit_attn, kv_dtype = resolve_precision(config.parameters)
    model_config = NemotronParseConfig.load(
        snapshot,
        vision=config.vision,
        mtp=config.mtp,
        online_mxfp8=llm_mxfp8,
        mxfp8_vision=vit_mxfp8,
        mxfp8_head=head_mxfp8,
        fp8_vision_attn=fp8_vit_attn,
        kv_dtype=kv_dtype,
    )
    effective_mtp = model_config.has_mtp
    if config.mtp_only and not effective_mtp:
        raise ValueError("mtp_only requires a Nemotron-3.5-Parse checkpoint with num_extra_heads >= 1")
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)

    kv_fp8_flag = kv_dtype == "float8_e4m3fn"
    precompile_cute_kernels(device, fp8_vision_attn=bool(fp8_vit_attn and config.vision))

    with core_storage.transient():
        weights = ModelWeights.load(
            manifest, model_config, device, vision=config.vision, mtp=effective_mtp, progress=progress
        )
    release_unused()

    slots = config.request_capacity
    blocks = config.context // PAGE_TOKENS
    patches = PATCH_CAPACITIES if config.vision else ()
    shapes = config.speculative_shapes if effective_mtp else ()
    decode_tokens = max((b * w for b, w in shapes), default=slots)

    layout = continuation_layout(model_config)
    pbytes = page_bytes(model_config)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete NemotronParse continuation")
    state_rows = slots + snapshots
    pages = config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
    total_mem = torch.cuda.mem_get_info(device)[1]

    with phase(progress, "Allocate state and KV pool"):
        pool = ContinuationPool.for_model(
            model_config,
            state_rows + 1,
            pages,
            device,
            storage=core_storage,
            maximum_pages=max(pages, total_mem // max(pbytes, 1)),
            maximum_rows=max(state_rows + 1, total_mem // max(layout.row_bytes, 1)),
            backed_slots=min(state_rows + 1, 1 + 2 * slots),
        )
        vocabulary = model_config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(max(config.prefill_chunk_size, decode_tokens), blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device
        )
        grammar_delivery = attach_recipe_grammar_delivery(
            requests, config, completion, frame=frame, shard=weights.shard
        )

        identity = hashlib.sha256(
            json.dumps(
                {
                    "text": model_config.text,
                    "vision": model_config.vision if config.vision else None,
                    "headers": [s.header_sha256 for s in manifest.shards],
                    "mtp": effective_mtp,
                    "online_mxfp8": llm_mxfp8,
                    "mxfp8_vision": vit_mxfp8,
                    "mxfp8_head": head_mxfp8,
                    "fp8_vision_attn": fp8_vit_attn,
                    "kv_dtype": kv_dtype,
                    "patches": list(patches),
                    "context": config.context,
                    "contract": "nemotron-parse.sm120-megakernel-mtp",
                },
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
            workload_schema="nemotron-parse",
            numerical_policy="default",
            coordinator=None,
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

        prefill_storage = DecoderScratch.allocate(config.prefill_chunk_size, 1, device)
        decode_storage = DecoderScratch.allocate(decode_tokens, decode_tokens, device)
        vision_storage = (
            VisionScratch.allocate(patches[-1], device, mxfp8_vision=vit_mxfp8) if patches else None
        )
        vision_inputs = VisionInputs.allocate(device, patches[-1]) if patches else None
        vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device) if patches else None
        vision_state = (
            VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=IMAGE_TOKEN_ID,
                features=FEATURES_PER_REQUEST,
                hidden=model_config.hidden,
                image_slots=config.image_concurrency,
            )
            if patches
            else None
        )

        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            sampling_grammar_enabled=requests.grammar_enabled,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        if patches:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

        collectives = {
            "runtime": None,
            "embedding_runtime": None,
            "vocabulary_runtime": None,
            "coordinator": None,
        }
        speculation = None
        if effective_mtp:
            speculation = SimpleNamespace(
                weights=weights,
                pool=pool,
                inputs=inputs,
                requests=requests,
                scratch=decode_storage,
                draft_scratch=None,
                session=session,
                workspace=arena,
                collectives=collectives,
                overlap=False,
                completion=completion,
                frame=frame,
                sequence=sequence,
                rng=SpeculativeRngState.allocate(device, capacity=slots),
                offset=torch.zeros(slots, dtype=torch.int64, device=device),
                generation=torch.zeros(slots, dtype=torch.int64, device=device),
            )

    forwards, signatures = {}, {}
    prefills = prefill_capacities(config.prefill_chunk_size)
    batches = batch_capacities(config.max_active)
    modes = serving_modes(effective_mtp, config.mtp_only)

    # Dedicated per-(batch, width) scratch tensors for T = B * W <= MEGAKERNEL_SERVE_MAX_TOKENS
    megakernel_scratches: dict[tuple[int, int], torch.Tensor] = {}
    if weights.stacked_llm is not None:
        mg_shapes: set[tuple[int, int]] = set()
        if False in modes:
            for b in batches:
                if 1 <= b <= MEGAKERNEL_SERVE_MAX_TOKENS:
                    mg_shapes.add((b, 1))
        for b, w in shapes:
            if 1 <= b * w <= MEGAKERNEL_SERVE_MAX_TOKENS and w in (1, 2):
                mg_shapes.add((b, w))
        for b, w in sorted(mg_shapes):
            n_bytes = megakernel_scratch_layout(b, w)["total_bytes"]
            # Persistent zero-initialized storage: the cooperative megakernel reads
            # its barrier slot/counters and split-K FP32 accumulators before writing.
            megakernel_scratches[(b, w)] = persistent_zeros((n_bytes,), torch.uint8, device)
            get_compiled_megakernel(device, b, w, llm_mxfp8, kv_fp8_flag, blocks)

    terminal_caps = set(
        terminal_prefill_capacities(prefills, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"))
    )

    forward_inputs = non_mixed_forward_inputs(inputs)
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    vision_owners = []

    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, tokens, fields, speculation_enabled=None):
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind, rows, tokens, tuple(fields), speculation_enabled=speculation_enabled
            )

        for enabled in modes:
            suffix = "-no-mtp" if effective_mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)

            # Prefill + terminal prefill graphs
            for capacity in reversed(prefills):
                variants = (
                    (("prefill", False), ("terminal_prefill", True))
                    if capacity in terminal_caps
                    else (("prefill", True),)
                )
                for graph_kind, sample in variants:
                    name = f"{graph_kind}{capacity}{suffix}"
                    m = Metadata.allocate(capacity, 1, blocks, device)
                    scratch = prefill_storage.rows(capacity, 1)
                    decoder = PreparedDecoder(
                        mode_weights,
                        scratch,
                        m,
                        pool,
                        mode="prefill",
                        width=1,
                        session=session,
                        workspace=arena,
                        name=name,
                        vision_state=vision_state,
                        sample=sample,
                    )
                    batch = prepare_batch(
                        inputs,
                        requests,
                        m,
                        mode="prefill",
                        shard=weights.shard,
                        pool=pool,
                        validate_prefill=None if vision_state is None else vision_state.validate_prefill,
                    )
                    forward = PreparedGeneration(
                        decoder,
                        batch,
                        completion,
                        frame,
                        sequence,
                        runtime=None,
                        coordinator=None,
                        session=session,
                        name=f"{name}.generation",
                        workspace=arena,
                        sample=sample,
                        absorb_context=False,
                    )
                    fields = (*forward_inputs, *(vision_prefill.buffers() if vision_prefill is not None else ()))
                    add(name, forward, graph_kind, 1, capacity, fields, enabled)

            # Standard non-speculative decode graphs (only for enabled=False mode)
            if not enabled:
                for capacity in reversed(batches):
                    name = f"decode{capacity}"
                    m = Metadata.allocate(capacity, capacity, blocks, device)
                    scratch = decode_storage.rows(capacity, capacity)
                    decoder = PreparedDecoder(
                        mode_weights,
                        scratch,
                        m,
                        pool,
                        mode="decode",
                        width=1,
                        session=session,
                        workspace=arena,
                        name=name,
                        vision_state=None,
                        sample=True,
                        megakernel_scratch=megakernel_scratches.get((capacity, 1)),
                    )
                    batch = prepare_batch(inputs, requests, m, mode="decode", shard=weights.shard, pool=pool)
                    forward = PreparedGeneration(
                        decoder,
                        batch,
                        completion,
                        frame,
                        sequence,
                        runtime=None,
                        coordinator=None,
                        session=session,
                        name=f"{name}.generation",
                        workspace=arena,
                        sample=True,
                        absorb_context=False,
                    )
                    add(name, forward, "decode", capacity, 1, forward_inputs, False)

            # Resume + lifecycle maintenance graphs for this mode
            for capacity in reversed(batches):
                res_name = f"resume{capacity}{suffix}"
                add(
                    res_name,
                    PreparedResume(
                        mode_weights,
                        requests,
                        pool,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        rows=capacity,
                        runtime=None,
                        vocabulary_runtime=None,
                        coordinator=None,
                        session=session,
                        name=res_name,
                        activation_mode="auto",
                        workspace=arena,
                    ),
                    "resume",
                    capacity,
                    1,
                    (*row_inputs, *SAMPLING_GRAMMAR_INPUTS),
                    enabled,
                )
                for mode in ("init", "restore", "snapshot"):
                    mname = f"{mode}{capacity}{suffix}"
                    fwd = PreparedMaintenance(
                        mode,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=None,
                        coordinator=None,
                        session=session,
                        name=mname,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=False,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(mname, fwd, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled)

        # Native 1-step MTP speculative graphs: speculative{B}x2 and speculative{B}x1
        if speculation is not None:
            for batch, width in shapes:
                name = f"speculative{batch}x{width}"
                fwd = PreparedNemotronSpeculativeRound(
                    speculation,
                    batch,
                    width,
                    name,
                    megakernel_scratch=megakernel_scratches.get((batch, width)),
                )
                fwd.prepare()
                add(name, fwd, "speculative", batch, width, forward_inputs, True)

        # Vision graphs
        for capacity in reversed(patches):
            name = f"vision{capacity}"
            encoder = PreparedVision(
                weights.vision,
                vision_storage.rows(capacity),
                vision_inputs,
                session=session,
                workspace=arena,
                name=name,
                use_fp8_attn=fp8_vit_attn,
            )
            add(
                name,
                PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                "vision",
                1,
                capacity,
                (*vision_inputs.buffers(), "vision_feature_slot"),
                None,
            )
            vision_owners.append(encoder)

    prefill_storage = decode_storage = vision_storage = None
    with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
        tuning = session.tune(show_progress=progress is not None, console=stage.console)
    arena.release_preparation()

    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id

    def materialize():
        if vision_inputs is not None:
            vision_inputs.vision_slot.fill_(-1)
        for scr in megakernel_scratches.values():
            scr.zero_()
        pool.clear_for_preparation()

    vision_names = tuple(f"vision{c}" for c in reversed(patches) if f"vision{c}" in forwards)
    catalog = {name: forwards[name] for name in (*vision_names, *(n for n in forwards if n not in vision_names))}

    graphs, compiled = capture_forwards(
        catalog,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=None,
        coordinator=None,
        compile_decoder=config.compile_decoder,
        compile_options=pdl_compile_options(device),
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize,
        warmup_storage=core_storage,
        compile_kinds=(
            "prefill",
            "terminal_prefill",
            "decode",
            "speculative",
            "resume",
            "vision",
            "init",
            "restore",
            "snapshot",
        ),
    )
    session.freeze()
    for scr in megakernel_scratches.values():
        scr.zero_()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    assets = runtime_assets(snapshot)
    frontend = prepare_frontend_settings(snapshot, vision=config.vision)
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
            image_slots=config.image_concurrency if config.vision else 0,
            patch_capacities=patches,
            mtp=effective_mtp,
        ),
    )
    if effective_mtp:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_fixed_width=config.speculative_fixed_width,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity
            ),
        )

    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=0,
        world_size=1,
        device=config.device,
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
        kv_dtype=kv_dtype,
        operator_scratch_bytes=arena.nbytes,
        graph_buffer_bytes=0,
        private_buffer_bytes=0,
        graphs=len(graphs),
        prefill_capacities=prefills,
        speculative_shapes=shapes,
        speculative_token_capacity=server_config.get("speculative_token_capacity", 0),
        free_device_bytes=free,
        total_device_bytes=total,
        allocated_tensor_bytes=torch.cuda.memory_allocated(device),
        reserved_tensor_bytes=torch.cuda.memory_reserved(device),
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
        **({} if vision_state is None else {"vision_feature_bytes": vision_state.arena.nbytes}),
    )

    # megakernel_scratches holds persistent read-before-write barrier and split-K
    # accumulator state and is intentionally excluded from disposable export_zero_ranges.
    disposable = [arena.tensor]
    if vision_state is not None:
        disposable.append(vision_state.arena)
    for forward in forwards.values():
        if hasattr(forward, "encoder"):
            disposable.extend((forward.errors, forward.encoder.scratch_tensors()))

    return PreparedModel(
        rebuild_weights=declare_weights(
            weights,
            components=("embedding", "ln_emb_w", "ln_emb_b", "norm", "norm_bias", "head", "draft", "vision"),
            aliases=(("weights.head", "weights.embedding"),) if weights.head is weights.embedding else (),
        ),
        device=config.device,
        graphs=graphs,
        buffers=buffers,
        signatures={name: signatures[name] for name in graphs},
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        session=session,
        server_config=server_config,
        memory_report=memory,
        forwards={name: compiled.get(name, forwards[name]) for name in graphs},
        export_zero_ranges=(*storage_ranges(disposable), *completion.zero_ranges()),
        resources=(
            weights,
            pool,
            requests,
            inputs,
            admission,
            commands,
            completion,
            forwards,
            arena,
            session,
            compiled,
            stream,
            graph_pool,
            vision_inputs,
            vision_prefill,
            vision_state,
            speculation,
            tuple(megakernel_scratches.values()),
            tuple(vision_owners),
        ),
    )
