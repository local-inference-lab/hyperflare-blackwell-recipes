# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a single-GPU MiniCPM-o 5.5 language-backbone graph catalog inside CoreStorage."""

from __future__ import annotations

from dataclasses import dataclass, field, fields as dataclass_fields
import hashlib
import json
from pathlib import Path

import torch

from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.image_specs import minicpmo_image_spec
from hyperflare_recipes.components.mixed_batch import non_mixed_forward_inputs
from hyperflare_recipes.components.model import validate_max_position_embeddings
from hyperflare_recipes.components.packed_prefill import (
    packed_prefill_graph_name,
    packed_prefill_max_batch,
    packed_prefill_max_tokens,
    packed_prefill_shapes as _packed_prefill_shapes,
    require_packed_prefill_support,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, RotaryBatchInputs, prepare_batch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.pdl_compile import pdl_compile_options
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_modes,
    terminal_prefill_capacities as _terminal_prefill_capacities,
)
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.components.capacity import batch_capacities, prefill_capacities, request_capacity
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.declaration import SamplingDefaults
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.selection import BenchmarkSelection
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .audio import PreparedAudioEncoder
from .audio_state import AudioInputs, AudioState, PrefillAudioInputs, PreparedAudioEncode
from .config import (
    AUDIO_MAX_TOKENS,
    ModelConfig,
    PAGE_TOKENS,
    VISION_MAX_PATCHES,
    VISION_PATCHES_PER_FEATURE,
    validate_kv_cache_dtype,
)
from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch
from .frontend import resolve_eos_token_ids, runtime_assets
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import MiniCPMOParameters, RECIPE
from .vision import PreparedVision, VisionMetadata, VisionScratch
from .vision_state import FEATURES, PATCH_CAPACITIES, PreparedVisionGeneration, VisionInputs
from .weights import ModelWeights


@dataclass(frozen=True)
class _MultimodalPrefillValidator:
    """Picklable prefill validator composing ``VisionState`` and ``AudioState`` checks across compile workers."""

    vision: VisionState
    audio: AudioState

    def __call__(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.vision.validate_prefill(tokens, lengths) & self.audio.validate_prefill(tokens, lengths)


def _default_parameters() -> MiniCPMOParameters:
    return RECIPE.parameters


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: MiniCPMOParameters = field(default_factory=_default_parameters)
    device: int = 0
    benchmark_selection: BenchmarkSelection | None = None
    sampling_defaults: SamplingDefaults | dict | None = None

    @property
    def kv_cache_dtype(self) -> str:
        return self.parameters.kv_cache_dtype.dtype

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def online_mxfp8(self) -> bool:
        return self.parameters.online_mxfp8.enabled

    @property
    def expert_quantization(self) -> str | None:
        return self.parameters.expert_quantization

    @property
    def packed_prefill(self) -> bool:
        return self.parameters.packed_prefill.enabled

    @property
    def audio_enabled(self) -> bool:
        return self.parameters.audio.enabled

    @property
    def vision_enabled(self) -> bool:
        if self.benchmark_selection is not None:
            return False
        vision_param = getattr(self.parameters, "vision", None)
        if vision_param is None:
            return False
        return not bool(vision_param.language_model_only)

    @property
    def image_concurrency(self) -> int:
        if not self.vision_enabled:
            return 0
        return int(self.parameters.vision.effective_image_concurrency(self.max_active))

    @property
    def packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        if self.benchmark_selection is not None:
            return ()
        return _packed_prefill_shapes(
            enabled=self.packed_prefill,
            max_active=self.max_active,
            request_capacity=request_capacity(self.max_active),
            prefill_chunk_size=self.prefill_chunk_size,
        )

    @property
    def packed_prefill_max_tokens(self) -> int:
        return packed_prefill_max_tokens(self.packed_prefill_shapes)

    @property
    def packed_prefill_max_batch(self) -> int:
        return packed_prefill_max_batch(self.packed_prefill_shapes)

    @property
    def decode_tokens(self) -> int:
        return request_capacity(self.max_active)

    @property
    def decode_samples(self) -> int:
        return request_capacity(self.max_active)

    @property
    def completion_token_capacity(self) -> int:
        return 1

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        return ()

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        return ()

    def __post_init__(self):
        if not isinstance(self.parameters, MiniCPMOParameters):
            raise TypeError("MiniCPM-o PreparationConfig requires MiniCPMOParameters")
        if self.sampling_defaults is not None and not isinstance(self.sampling_defaults, (SamplingDefaults, dict)):
            raise TypeError("MiniCPM-o PreparationConfig requires SamplingDefaults or dict")
        if self.mtp_only:
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        validate_kv_cache_dtype(self.kv_cache_dtype)
        request_capacity(self.max_active)
        selection = self.benchmark_selection
        if selection is not None:
            if not selection.prefill_chunk or self.prompt_logprobs:
                raise ValueError("MiniCPM-o benchmark preparation requires unscored --prefill workloads")
            if selection.max_batch > self.max_active:
                raise ValueError("benchmark shapes exceed the configured request capacity")
            if selection.required_context > self.context:
                raise ValueError("benchmark workload and output allowance must fit the context")
            if selection.prefill_chunk != self.prefill_chunk_size:
                raise ValueError("benchmark chunk must match the prepared prefill chunk")
        if not PAGE_TOKENS <= self.context <= 262144 or self.context % PAGE_TOKENS != 0:
            raise ValueError("MiniCPM-o context must be 128-aligned in [128, 262144]")
        if not PAGE_TOKENS <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % PAGE_TOKENS != 0:
            raise ValueError("MiniCPM-o prefill chunk must be 128-aligned and fit the context")
        require_packed_prefill_support(self.packed_prefill)
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        if type(self.online_mxfp8) is not bool:
            raise TypeError("online MXFP8 selection must be a boolean")
        if self.expert_quantization not in (None, "nvfp4"):
            raise ValueError(f"unsupported MiniCPM-o expert_quantization: {self.expert_quantization!r}")


def session_identity(
    *,
    config: dict,
    headers: list[str],
    online_mxfp8: bool,
    expert_quantization: str | None = None,
    kv_cache_dtype: str = "fp8",
    audio: bool = False,
    vision: dict | None = None,
) -> str:
    """Return a deterministic SHA-256 tuning identity for one MiniCPM-o preparation."""
    return hashlib.sha256(
        json.dumps(
            {
                "config": config,
                "headers": headers,
                **({} if kv_cache_dtype == "fp8" else {"kv_cache_dtype": kv_cache_dtype}),
                **({} if expert_quantization is None else {"expert_quantization": expert_quantization}),
                **({"audio": True} if audio else {}),
                **({} if vision is None else {"vision": vision}),
                "online_mxfp8": online_mxfp8,
                "contract": "minicpmo.graph-inputs.v1",
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()


def _declared_weight_roots(weights: ModelWeights):
    """Group canonical layer modules, prepared projections, MoE containers, audio, and vision weights."""
    roots: dict[str, object] = {
        "embedding": weights.tree.embed_tokens,
        "norm": weights.tree.norm,
        "head": weights.head,
    }
    if getattr(weights, "audio", None) is not None:
        roots["audio"] = weights.audio
    if getattr(weights, "vision", None) is not None:
        roots["vision"] = weights.vision
    components = {name: name for name in roots}
    prepared = dict(weights.projections)
    for index, layer in enumerate(weights.tree.layers):
        prefix = f"layers.{index}."
        owned = {name: value for name, value in prepared.items() if name.startswith(prefix)}
        for name in owned:
            del prepared[name]
        group = f"layer-{index:03d}"
        roots[group] = (layer, owned, weights.moe_layers[index])
        components[group] = group
    if prepared:
        raise ValueError(f"unassigned MiniCPM-o prepared projections: {sorted(prepared)}")
    return roots, components


def _declared_weight_aliases(weights: ModelWeights):
    """Declare a tied vocabulary head alias when ``head`` shares ``embed_tokens.weight`` storage."""
    embed = getattr(weights.tree, "embed_tokens", None)
    embed_weight = None if embed is None else getattr(embed, "weight", None)
    if isinstance(weights.head, torch.Tensor) and embed_weight is not None and weights.head is embed_weight:
        return (("head", "embedding.weight"),)
    return ()


def _resolve_sampling_defaults(config: PreparationConfig) -> dict:
    if config.sampling_defaults is not None:
        if isinstance(config.sampling_defaults, SamplingDefaults):
            return config.sampling_defaults.as_dict()
        return dict(config.sampling_defaults)
    return RECIPE.sampling_defaults.as_dict()


@torch.no_grad()
@with_autotune_effort
def prepare(snapshot, config: PreparationConfig, *, progress=None, core_storage):
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        validate_max_position_embeddings(snapshot, config.context, recipe="MiniCPM-o 5.5")
        model_config = ModelConfig.load(snapshot, kv_cache_dtype=config.kv_cache_dtype)

    with core_storage.transient():
        weights = ModelWeights.load(
            manifest,
            device,
            progress=progress,
            online_mxfp8=config.online_mxfp8,
            expert_quantization=config.expert_quantization,
            include_audio=config.audio_enabled,
            include_vision=config.vision_enabled,
            config=model_config,
        )
    if config.audio_enabled and weights.audio is None:
        raise ValueError(
            "MiniCPM-o audio preparation requires the 24-layer 1024-dim Whisper-medium audio tower; "
            "pass --no-audio for text-only checkpoints"
        )
    if weights.audio is not None and config.prefill_chunk_size < AUDIO_MAX_TOKENS:
        raise ValueError(
            f"MiniCPM-o audio requires a prefill chunk of at least {AUDIO_MAX_TOKENS} tokens "
            f"(got {config.prefill_chunk_size})"
        )
    if config.vision_enabled and weights.vision is None:
        raise ValueError(
            "MiniCPM-o vision preparation requires the 27-layer MiniCPMV4.7 vision tower; "
            "pass --language-model-only for text/audio-only checkpoints"
        )
    min_vision_chunk = VISION_MAX_PATCHES // VISION_PATCHES_PER_FEATURE
    if weights.vision is not None and config.prefill_chunk_size < min_vision_chunk:
        raise ValueError(
            f"MiniCPM-o vision requires a prefill chunk of at least {min_vision_chunk} tokens "
            f"(got {config.prefill_chunk_size})"
        )
    release_unused()

    use_vision = weights.vision is not None and config.image_concurrency > 0
    patches = PATCH_CAPACITIES if use_vision else ()
    bytes_per_page = page_bytes(weights.config)
    layout = continuation_layout(weights.config, rotary_offset=use_vision)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold at least one MiniCPM-o continuation row")

    slots = request_capacity(config.max_active)
    blocks = config.context // PAGE_TOKENS
    decode_tokens = config.decode_tokens
    state_rows = slots + snapshots
    pages = config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
    total_memory = torch.cuda.mem_get_info(device)[1]

    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(
            weights.config,
            state_rows + 1,
            pages,
            device,
            rotary_offset=use_vision,
            storage=core_storage,
            maximum_pages=total_memory // bytes_per_page,
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + 2 * slots),
        )
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = (RotaryBatchInputs if use_vision else BatchInputs).allocate(
            max(config.prefill_chunk_size, decode_tokens, config.packed_prefill_max_tokens, slots),
            blocks,
            device,
            capacity=slots,
            mixed=False,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
            device=device,
        )
        grammar_delivery = attach_recipe_grammar_delivery(
            requests,
            config,
            completion,
            frame=frame,
            shard=weights.shard,
        )
        coordinator = None
        identity = session_identity(
            config=weights.config.text,
            headers=[s.header_sha256 for s in manifest.shards],
            online_mxfp8=config.online_mxfp8,
            expert_quantization=config.expert_quantization,
            kv_cache_dtype=config.kv_cache_dtype,
            audio=weights.audio is not None,
            vision=(
                None
                if not use_vision
                else {"image_slots": config.image_concurrency, "patch_capacities": list(patches)}
            ),
        )
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="minicpmo",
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
        prefill_tokens_cap = max(config.prefill_chunk_size, config.packed_prefill_max_tokens)
        prefill_storage = Scratch.allocate(
            prefill_tokens_cap,
            max(1, config.packed_prefill_max_batch),
            weights.config,
            device,
        )
        decode_storage = Scratch.allocate(decode_tokens, config.decode_samples, weights.config, device)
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
        audio_state = audio_inputs = audio_prefill = None
        audio_owners = []
        if weights.audio is not None:
            audio_inputs = AudioInputs.allocate(device)
            audio_prefill = PrefillAudioInputs.allocate(slots, device)
            audio_state = AudioState(
                inputs,
                audio_prefill,
                requests,
                audio_token_id=weights.config.audio_token_id,
                hidden=weights.config.hidden,
                feature_slots=slots,
            )
            buffers.update(audio_inputs.buffers(), **audio_prefill.buffers())

        vision_state = vision_inputs = vision_prefill = None
        vision_owners = []
        if use_vision:
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(prefill_tokens_cap, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=weights.config.vision_token_id,
                features=FEATURES,
                hidden=weights.config.hidden,
                image_slots=config.image_concurrency,
            )
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

    scoring = PromptScoring.allocate(config, device, buffers, frame=frame)
    forwards, signatures = {}, {}
    prefill_sizes = prefill_capacities(config.prefill_chunk_size)
    batch_sizes = batch_capacities(config.max_active)
    if config.benchmark_selection is not None:
        prefill_sizes = config.benchmark_selection.prefill_capacities(config.prefill_chunk_size)
        batch_sizes = config.benchmark_selection.batches
    terminal_capacities = _terminal_prefill_capacities(
        prefill_sizes,
        has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
    )
    prefill_only = config.benchmark_selection is not None and bool(config.benchmark_selection.prefill_chunk)

    with phase(progress, "Construct graph catalog"):
        def add(
            name: str,
            forward,
            kind: str,
            rows: int,
            tokens: int,
            fields,
            *,
            enabled: bool | None = False,
            packed: int = 0,
        ):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed,
            )

        if weights.audio is not None:
            from transformers.models.whisper.configuration_whisper import WhisperConfig
            from transformers.models.whisper.modeling_whisper import WhisperEncoder

            whisper_cfg = WhisperConfig.from_dict(weights.config.audio_config)
            whisper_cfg._attn_implementation = "sdpa"
            with torch.device("meta"):
                audio_module = WhisperEncoder(whisper_cfg)
            audio_module.eval().requires_grad_(False)
            audio_encoder = PreparedAudioEncoder(audio_module, weights.audio, device=device)
            audio_forward = PreparedAudioEncode(
                audio_encoder,
                audio_inputs,
                audio_state,
                completion,
                frame,
                sequence,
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
            audio_owners.extend((audio_encoder, audio_forward))

        if use_vision:
            from transformers.models.minicpmv4_7.configuration_minicpmv4_7 import MiniCPMV4_7VisionConfig
            from transformers.models.minicpmv4_7.modeling_minicpmv4_7 import MiniCPMV4_7VisionModel

            vision_fields = (*vision_inputs.buffers(), "vision_feature_slot")
            v_cfg = MiniCPMV4_7VisionConfig.from_dict(weights.config.vision_config)
            v_cfg.insert_layer_id = int(weights.config.insert_layer_id)
            for capacity in reversed(patches):
                v_scratch = VisionScratch.allocate(
                    capacity,
                    device,
                    out_hidden_size=weights.config.hidden,
                )
                v_meta = VisionMetadata.allocate(capacity, device)
                with torch.device("meta"):
                    v_module = MiniCPMV4_7VisionModel(v_cfg)
                v_module.eval().requires_grad_(False)
                v_encoder = PreparedVision(
                    v_module,
                    v_scratch,
                    v_meta,
                    weights.vision,
                    session=session,
                    name=f"vision{capacity}",
                    attention_workspace=arena,
                )
                v_forward = PreparedVisionGeneration(
                    v_encoder,
                    vision_inputs,
                    vision_state,
                    completion,
                    frame,
                    sequence,
                )
                add(
                    f"vision{capacity}",
                    v_forward,
                    "vision",
                    1,
                    capacity,
                    vision_fields,
                    enabled=None,
                )
                vision_owners.extend((v_meta, v_scratch, v_encoder, v_forward))

        decode_inputs = non_mixed_forward_inputs(inputs, exclude=("prefill_positions",))
        base_prefill_inputs = non_mixed_forward_inputs(inputs) if use_vision else decode_inputs
        prefill_inputs = (
            *base_prefill_inputs,
            *(vision_prefill.buffers() if vision_state is not None else ()),
            *(("audio_feature_slots",) if audio_state is not None else ()),
        )

        if vision_state is None:
            prefill_validator = None if audio_state is None else audio_state.validate_prefill
        elif audio_state is None:
            prefill_validator = vision_state.validate_prefill
        else:
            prefill_validator = _MultimodalPrefillValidator(vision_state, audio_state)
        for kind, mode, sizes in prefill_modes(
            prefill_sizes,
            () if prefill_only else reversed(batch_sizes),
            scoring,
        ):
            for capacity in sizes:
                variants = (
                    (("prefill", False), ("terminal_prefill", True))
                    if kind == "prefill" and capacity in terminal_capacities
                    else ((kind, True),)
                )
                for graph_kind, sample in variants:
                    rows = 1 if mode == "prefill" else capacity
                    name = f"{graph_kind}{capacity}"
                    m = Metadata.allocate(capacity, rows, blocks, device)
                    scratch = (prefill_storage if mode == "prefill" else decode_storage).rows(capacity, rows)
                    decoder = PreparedDecoder(
                        weights,
                        scratch,
                        m,
                        pool,
                        mode=mode,
                        scoring=scoring if graph_kind == "scored_prefill" else None,
                        vocabulary_runtime=None,
                        coordinator=coordinator,
                        session=session,
                        name=name,
                        workspace=arena,
                        sample=sample,
                        native_dense_activations=config.native_dense_activations,
                        audio=audio_state if mode == "prefill" else None,
                        vision=vision_state if mode == "prefill" else None,
                    )
                    batch = prepare_batch(
                        inputs,
                        requests,
                        m,
                        mode=mode,
                        shard=weights.shard,
                        pool=pool,
                        validate_prefill=prefill_validator if mode == "prefill" else None,
                    )
                    forward = PreparedGeneration(
                        decoder,
                        batch,
                        completion,
                        frame,
                        sequence,
                        runtime=None,
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.generation",
                        workspace=arena,
                        context_factory=None,
                        sample=sample,
                        absorb_context=False,
                    )
                    fields = prefill_inputs if mode == "prefill" else decode_inputs
                    add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields)

        for batch_rows, req_tokens, packed_tokens in config.packed_prefill_shapes:
            name = packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens)
            m = Metadata.allocate(
                packed_tokens,
                batch_rows,
                blocks,
                device,
                samples=batch_rows,
                max_query_tokens=req_tokens,
            )
            scratch = prefill_storage.rows(packed_tokens, batch_rows)
            decoder = PreparedDecoder(
                weights,
                scratch,
                m,
                pool,
                mode="prefill",
                scoring=None,
                vocabulary_runtime=None,
                coordinator=coordinator,
                session=session,
                name=name,
                workspace=arena,
                sample=True,
                native_dense_activations=config.native_dense_activations,
            )
            batch = prepare_batch(
                inputs,
                requests,
                m,
                mode="prefill",
                shard=weights.shard,
                pool=pool,
                validate_prefill=None,
            )
            forward = PreparedGeneration(
                decoder,
                batch,
                completion,
                frame,
                sequence,
                runtime=None,
                coordinator=coordinator,
                session=session,
                name=f"{name}.generation",
                workspace=arena,
                context_factory=None,
                sample=True,
                absorb_context=False,
            )
            add(name, forward, "terminal_prefill", batch_rows, req_tokens, base_prefill_inputs, packed=packed_tokens)

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for capacity in reversed(batch_sizes):
            if not prefill_only:
                name = f"resume{capacity}"
                forward = PreparedResume(
                    weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=capacity,
                    runtime=None,
                    vocabulary_runtime=None,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    activation_mode="quantized" if config.native_dense_activations else "auto",
                    workspace=arena,
                )
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"))
            for mode in (("init",) if prefill_only else ("init", "restore", "snapshot")):
                name = f"{mode}{capacity}"
                forward = PreparedMaintenance(
                    mode,
                    requests,
                    pool,
                    commands,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    runtime=None,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    capacity=capacity,
                    admission_buffers=admission,
                    draft_state=False,
                )
                fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()))

    del prefill_storage, decode_storage, m, scratch
    with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
        tuning = session.tune(show_progress=progress is not None, console=stage.console)
    arena.release_preparation()

    stream = torch.cuda.Stream(device=device)
    graph_pool = core_storage.graph_pool.id
    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=None,
        coordinator=coordinator,
        compile_decoder=config.compile_decoder,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=pool.clear_for_preparation,
        warmup_storage=core_storage,
        compile_options=pdl_compile_options(device),
        compile_kinds=(
            "prefill",
            "terminal_prefill",
            "scored_prefill",
            "decode",
            "resume",
            "init",
            "restore",
            "snapshot",
        ),
    )
    observers = None
    if config.benchmark_selection is not None:
        from ignition.bench.observations import capture_observers

        selected = {
            name: forward
            for name, forward in forwards.items()
            if signatures[name].kind in ("prefill", "terminal_prefill")
        }
        observers = capture_observers(
            selected,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            compile_decoder=config.compile_decoder,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=pool.clear_for_preparation,
            warmup_storage=core_storage,
        )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    assets = runtime_assets(snapshot)
    eos_ids = resolve_eos_token_ids(snapshot, weights.config)
    frontend = prepare_frontend(
        snapshot,
        eos_token_ids=eos_ids,
        image_spec=minicpmo_image_spec(snapshot) if use_vision else None,
    )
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
        sampling_defaults=_resolve_sampling_defaults(config),
        assets=assets,
        model_contract=prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=vocabulary,
            audio=audio_state is not None,
            audio_slots=slots if audio_state is not None else 0,
            vision=use_vision,
            image_slots=config.image_concurrency if use_vision else 0,
            vision_token_id=weights.config.vision_token_id,
        ),
    )
    if config.benchmark_selection is not None:
        pages = max(pages, config.benchmark_selection.physical_pages(PAGE_TOKENS))
        core_storage.grow("KV_PAGES", pages)
        pool.memory_capacity[1] = pages
        pool.clear_for_preparation()
        server_config["pages"] = pages
        torch.cuda.synchronize(device)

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
        page_bytes=bytes_per_page,
        page_tokens=PAGE_TOKENS,
        kv_dtype="bfloat16" if config.kv_cache_dtype == "bf16" else "float8_e4m3fn",
        kv_bytes=pages * bytes_per_page,
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.nbytes,
        graphs=len(graphs),
        prefill_capacities=prefill_sizes,
        free_device_bytes=free,
        total_device_bytes=total,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
        speculative_shapes=(),
        speculative_round_shapes=(),
        speculative_graph_budget=None,
        graph_buffer_bytes=0,
        private_buffer_bytes=0,
        **({} if vision_state is None else {"vision_feature_bytes": vision_state.arena.nbytes}),
    )
    if scoring is not None:
        memory.update(scoring.memory_report())

    state = None
    if config.benchmark_selection is not None:
        state = {name: tensor for name, tensor in buffers.items() if name != "state_pool"}
        state["state_pool"] = pool.backing[: int(pool.memory_capacity[0].item())]
        state.update((f"cache.{name}", tensor[:pages]) for name, tensor in pool.pages.items())
        state.update(
            (f"request.{item.name}", value)
            for item in dataclass_fields(requests)
            if isinstance(value := getattr(requests, item.name), torch.Tensor)
        )

    roots, components = _declared_weight_roots(weights)
    return PreparedModel(
        rebuild_weights=declare_weights(
            roots,
            components=components,
            layers=(),
            aliases=_declared_weight_aliases(weights),
        ),
        device=config.device,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        session=session,
        server_config=server_config,
        memory_report=memory,
        benchmark_state=state,
        benchmark_pool=pool if state is not None else None,
        benchmark_requests=requests if state is not None else None,
        benchmark_observers=None if observers is None else observers.observers,
        benchmark_rounds=None if state is None else {},
        close_resources=(() if scoring is None else (scoring,)),
        graph_resources=(() if observers is None else (observers,)),
        export_zero_ranges=(
            *(() if scoring is None else scoring.zero_ranges()),
            *storage_ranges(
                [
                    arena.tensor,
                    [f.scratch_tensors() for f in forwards.values() if hasattr(f, "scratch_tensors")],
                    *(() if audio_state is None else audio_state.zero_tensors()),
                    *(() if vision_state is None else (vision_state.arena,)),
                ]
            ),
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
            observers,
            audio_state,
            audio_inputs,
            audio_prefill,
            audio_owners,
            vision_state,
            vision_inputs,
            vision_prefill,
            vision_owners,
        ),
    )
