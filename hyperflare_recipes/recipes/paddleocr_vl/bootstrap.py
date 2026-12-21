# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU preparation, tuning, CUDA graph capture, and export for PaddleOCR-VL with optional DFlash2."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
import hashlib
import json
from pathlib import Path

import torch

from hyperflare_recipes.components.dflash2 import PreparedContext
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.mixed_batch import non_mixed_forward_inputs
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
from hyperflare_recipes.components.prompt_logprobs import terminal_prefill_capacities
from hyperflare_recipes.components.vocabulary_topk import bounded_vocabulary_top_k
from ignition.components.capacity import (
    batch_capacities,
    image_capacity,
    parallel_speculative_shapes,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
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
    MAX_VISION_BATCH,
    PADDLE_PACKED_PREFILL_CANDIDATES,
    PAGE_TOKENS,
    PATCH_CAPACITIES,
    VISION_RAW_RGB_BYTES,
    PaddleOCRVLConfig,
)
from .contract import prepare as prepare_contract
from .cute_decode_megakernel import (
    DEFAULT_DOWN_SPLIT_K,
    MEGAKERNEL_BARRIER_BYTES,
    MEGAKERNEL_SERVE_MAX_BATCH,
    get_compiled_megakernel,
    megakernel_scratch_layout,
    optimal_num_ctas,
)
from .cute_kernels import (
    precompile_all as precompile_cute_kernels,
    validate_fp8_vision_attn_support,
)
from .decoder import DecoderScratch, PreparedDecoder, build_inv_freq
from .dflash import SpeculativePreparation
from .draft_config import DRAFT_SELECTOR_TOP_K
from .frontend import frontend_contract, prepare as prepare_frontend_settings, runtime_assets
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import PaddleOCRVLParameters, RECIPE, resolve_local_draft_snapshot
from .vision import (
    PaddlePrefillVisionInputs,
    PaddleVisionState,
    PreparedVision,
    PreparedVisionGeneration,
    VisionInputs,
    VisionScratch,
)
from .weights import ModelWeights


def _default_parameters() -> PaddleOCRVLParameters:
    return RECIPE.parameters


def resolve_precision(params: PaddleOCRVLParameters) -> tuple[bool, bool, bool, bool, str]:
    """Map --online-mxfp8 + --online-mxfp8-scope to (llm_mxfp8, vit_mxfp8, head_mxfp8, fp8_vit_attn, kv_dtype)."""
    if not params.online_mxfp8.enabled:
        return False, False, False, False, "bfloat16"
    scope = params.online_mxfp8.scope or "bf16kv-bf16vit"
    if scope in ("bf16kv-bf16vit", "llm-only"):
        return True, False, False, False, "bfloat16"
    if scope == "vit-only":
        return False, True, False, False, "bfloat16"
    if scope == "bf16kv":
        return True, True, False, False, "bfloat16"
    if scope == "bf16kv-fp8vit":
        return True, True, False, True, "bfloat16"
    if scope == "all":
        return True, True, False, False, "float8_e4m3fn"
    if scope == "all-head":
        return True, True, True, False, "float8_e4m3fn"
    if scope == "all-head-fp8vit":
        return True, True, True, True, "float8_e4m3fn"
    if scope == "all-head-bf16kv":
        return True, True, True, False, "bfloat16"
    if scope == "all-head-bf16kv-fp8vit":
        return True, True, True, True, "bfloat16"
    raise ValueError(f"unsupported paddleocr_vl online_mxfp8 scope: {scope!r}")


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: PaddleOCRVLParameters = field(default_factory=_default_parameters)
    device: int = 0
    context: int = 8192
    draft_snapshot: Path | None = None

    @property
    def vision(self) -> bool:
        return (
            self.parameters.vision is not None
            and not self.parameters.vision.language_model_only
            and self.image_concurrency > 0
        )

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None and not self.parameters.ocr_options.no_draft

    @property
    def draft_online_mxfp8(self) -> bool:
        mode = self.parameters.draft_quantization.draft_body_quantization
        return (mode or "mxfp8") == "mxfp8"

    @property
    def draft_head_quantization(self) -> str:
        return self.parameters.draft_quantization.draft_head_quantization or "nvfp4"

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def packed_prefill(self) -> bool:
        return self.parameters.packed_prefill.enabled

    @property
    def packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        return _packed_prefill_shapes(
            enabled=self.packed_prefill,
            max_active=self.max_active,
            request_capacity=self.request_capacity,
            prefill_chunk_size=self.prefill_chunk_size,
            candidates=PADDLE_PACKED_PREFILL_CANDIDATES,
        )

    @property
    def packed_prefill_max_tokens(self) -> int:
        return packed_prefill_max_tokens(self.packed_prefill_shapes)

    @property
    def packed_prefill_max_batch(self) -> int:
        return packed_prefill_max_batch(self.packed_prefill_shapes)

    @property
    def speculative_round_shapes(self):
        return (
            parallel_speculative_shapes(
                self.max_active,
                self.speculative_widths,
                self.speculative_token_capacity,
                self.speculative_graph_budget or 64,
                fixed_width=self.speculative_fixed_width,
            )
            if self.mtp
            else ()
        )

    @property
    def speculative_shapes(self):
        return tuple(sorted({(b, w) for b, w, _ in self.speculative_round_shapes}))

    @property
    def verification_width(self) -> int:
        return max(self.speculative_widths) if self.mtp else 1

    @property
    def decode_tokens(self) -> int:
        return max((p for _, _, p in self.speculative_round_shapes), default=request_capacity(self.max_active))

    @property
    def decode_samples(self) -> int:
        return max((b * w for b, w, _ in self.speculative_round_shapes), default=request_capacity(self.max_active))

    @property
    def completion_token_capacity(self) -> int:
        return max((w for _, w, _ in self.speculative_round_shapes), default=1)

    def __post_init__(self):
        if not isinstance(self.parameters, PaddleOCRVLParameters):
            raise TypeError("PaddleOCR-VL PreparationConfig requires PaddleOCRVLParameters")
        if type(self.device) is not int or self.device < 0:
            raise ValueError("PaddleOCR-VL preparation requires a non-negative GPU ordinal")
        request_capacity(self.max_active)
        if self.vision:
            image_capacity(self.max_active, self.image_concurrency)
        if not PAGE_TOKENS <= self.context <= 131072 or self.context % PAGE_TOKENS:
            raise ValueError("PaddleOCR-VL context must be 128-aligned in [128, 131072]")
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("PaddleOCR-VL prefill chunk must be 128-aligned and fit context")
        require_packed_prefill_support(self.packed_prefill)
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        if self.mtp_only and (
            not self.mtp or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1
        ):
            raise ValueError("--mtp-only requires enabled DFlash2 speculation with positive draft depth")
        if self.speculative_widths and max(self.speculative_widths) > 16:
            raise ValueError("PaddleOCR-VL DFlash2 supports at most fifteen draft tokens")
        if self.mtp and self.draft_snapshot is None:
            raise ValueError(
                "PaddleOCR-VL DFlash2 preparation requires --draft-checkpoint <dir> "
                "(or <model>/dflash2), or pass --no-draft / --no-mtp for target-only export"
            )
        if self.mtp:
            parallel_speculative_shapes(
                self.max_active,
                self.speculative_widths,
                self.speculative_token_capacity,
                self.speculative_graph_budget or 64,
                fixed_width=self.speculative_fixed_width,
            )
            if (
                self.speculative_fixed_width is not None
                and self.speculative_fixed_width not in self.speculative_widths
            ):
                raise ValueError("fixed verification width must belong to the prepared catalog")


@torch.no_grad()
@with_autotune_effort
def prepare(
    snapshot: Path,
    config: PreparationConfig,
    *,
    progress=None,
    core_storage,
) -> PreparedModel:
    snapshot = Path(snapshot).resolve()
    draft_snapshot = resolve_local_draft_snapshot(snapshot, config.draft_snapshot) if config.mtp else None
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    llm_mxfp8, vit_mxfp8, head_mxfp8, fp8_vit_attn, kv_dtype = resolve_precision(config.parameters)
    if config.vision and fp8_vit_attn:
        validate_fp8_vision_attn_support(device)
    model_config = PaddleOCRVLConfig.load(
        snapshot,
        online_mxfp8=llm_mxfp8,
        mxfp8_vision=vit_mxfp8,
        mxfp8_head=head_mxfp8,
        fp8_vision_attn=fp8_vit_attn,
        kv_dtype=kv_dtype,
        draft_snapshot=draft_snapshot,
    )
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        if config.mtp:
            from hyperflare_recipes.components.model import validate_max_position_embeddings

            validate_max_position_embeddings(draft_snapshot, config.context, recipe="PaddleOCR-VL DFlash2")
        draft_headers = (
            [s.header_sha256 for s in inspect_indexed_checkpoint(draft_snapshot).shards] if config.mtp else []
        )

    kv_fp8_flag = kv_dtype == "float8_e4m3fn"
    precompile_cute_kernels(
        device,
        include_vision=config.vision,
        include_mxfp8_llm=llm_mxfp8,
        include_mxfp8_vision=vit_mxfp8,
        include_fp8_vision_attn=fp8_vit_attn,
        kv_fp8=kv_fp8_flag,
        eps=model_config.rms_norm_eps,
        vision_eps=model_config.vision_layer_norm_eps,
    )

    with core_storage.transient():
        weights = ModelWeights.load(
            manifest,
            model_config,
            device,
            vision=config.vision,
            draft_snapshot=draft_snapshot,
            draft_online_mxfp8=config.draft_online_mxfp8,
            draft_head_quantization=config.draft_head_quantization,
            progress=progress,
        )
        inv_freq = build_inv_freq(model_config.rope_theta, device)
    release_unused()

    slots = config.request_capacity
    blocks = config.context // PAGE_TOKENS
    patches = PATCH_CAPACITIES if config.vision else ()
    shapes = config.speculative_shapes
    decode_tokens = config.decode_tokens
    vocab_top_k = bounded_vocabulary_top_k(RECIPE.sampling_defaults, capacity=DRAFT_SELECTOR_TOP_K) if config.mtp else None

    layout = continuation_layout(model_config, mtp=config.mtp, rotary_offset=bool(patches))
    pbytes = page_bytes(model_config)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete PaddleOCR-VL continuation")
    state_rows = slots + snapshots
    pages = config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
    total_mem = torch.cuda.mem_get_info(device)[1]

    with phase(progress, "Allocate state and KV pool"):
        pool = ContinuationPool.for_model(
            model_config,
            state_rows + 1,
            pages,
            device,
            mtp=config.mtp,
            rotary_offset=bool(patches),
            storage=core_storage,
            maximum_pages=max(pages, total_mem // max(pbytes, 1)),
            maximum_rows=max(state_rows + 1, total_mem // max(layout.row_bytes, 1)),
            backed_slots=min(state_rows + 1, 1 + 2 * slots),
        )
        vocabulary = model_config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = (RotaryBatchInputs if patches else BatchInputs).allocate(
            max(config.prefill_chunk_size, decode_tokens, slots), blocks, device, capacity=slots
        )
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
                    "draft": None if model_config.draft is None else model_config.draft.text,
                    "draft_headers": draft_headers,
                    "draft_block_size": config.verification_width if config.mtp else None,
                    "draft_online_mxfp8": config.draft_online_mxfp8 if config.mtp else None,
                    "draft_head_quantization": config.draft_head_quantization if config.mtp else None,
                    "online_mxfp8": llm_mxfp8,
                    "mxfp8_vision": vit_mxfp8,
                    "mxfp8_head": head_mxfp8,
                    "fp8_vision_attn": fp8_vit_attn,
                    "kv_dtype": kv_dtype,
                    "patches": list(patches),
                    "vision_batch": MAX_VISION_BATCH if patches else 0,
                    "vision_raw_rgb_bytes": VISION_RAW_RGB_BYTES if patches else 0,
                    "packed_prefill": [list(s) for s in config.packed_prefill_shapes],
                    "context": config.context,
                    "contract": "paddleocr-vl.sm120-gpu-bicubic-batched-vision-packed-prefill-dflash2",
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
            workload_schema="paddleocr-vl",
            numerical_policy="default",
            coordinator=None,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        arena = ScratchArena(device)
        session.register_scratch(arena)

        max_prefill_tokens = max(config.prefill_chunk_size, config.packed_prefill_max_tokens)
        max_prefill_batch = max(1, config.packed_prefill_max_batch)
        prefill_storage = DecoderScratch.allocate(max_prefill_tokens, max_prefill_batch, device)
        decode_storage = DecoderScratch.allocate(decode_tokens, config.decode_samples, device)
        vision_storage = (
            VisionScratch.allocate(patches[-1], weights.vision.inter_dim, device) if patches else None
        )
        vision_inputs = (
            VisionInputs.allocate(device, MAX_VISION_BATCH, VISION_RAW_RGB_BYTES) if patches else None
        )
        vision_prefill = (
            PaddlePrefillVisionInputs.allocate(max_prefill_tokens, slots, device) if patches else None
        )
        vision_state = (
            PaddleVisionState(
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
        image_mean = (0.5, 0.5, 0.5)
        image_std = (0.5, 0.5, 0.5)
        if patches and (snapshot / "preprocessor_config.json").is_file():
            pp_cfg = json.loads((snapshot / "preprocessor_config.json").read_text(encoding="utf-8"))
            if "image_mean" in pp_cfg:
                image_mean = tuple(float(x) for x in pp_cfg["image_mean"])
            if "image_std" in pp_cfg:
                image_std = tuple(float(x) for x in pp_cfg["image_std"])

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
        if patches:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

    forwards, signatures = {}, {}
    prefills = prefill_capacities(config.prefill_chunk_size)
    batches = batch_capacities(config.max_active)
    modes = serving_modes(config.mtp, config.mtp_only)

    shared_megakernel_scratch = None
    megakernel_barrier = None
    megakernel_scratches: dict[int, torch.Tensor] = {}
    if not llm_mxfp8 and weights.stacked_llm is not None and (False in modes):
        max_mg_bytes = max(
            megakernel_scratch_layout(p, optimal_num_ctas(device, p))["total_bytes"]
            for p in range(1, MEGAKERNEL_SERVE_MAX_BATCH + 1)
        )
        shared_megakernel_scratch = torch.zeros(max_mg_bytes, dtype=torch.uint8, device=device)
        # Persistent 256-byte cooperative ring-barrier state kept outside export_zero_ranges.
        megakernel_barrier = persistent_zeros((MEGAKERNEL_BARRIER_BYTES,), dtype=torch.uint8, device=device)
        for b in range(1, MEGAKERNEL_SERVE_MAX_BATCH + 1):
            megakernel_scratches[b] = shared_megakernel_scratch
        for b in batches:
            if 1 <= b <= MEGAKERNEL_SERVE_MAX_BATCH:
                get_compiled_megakernel(
                    device, b, b, kv_fp8_flag, blocks,
                    down_split_k=DEFAULT_DOWN_SPLIT_K,
                )

    speculation = None
    if config.mtp and config.speculative_round_shapes:
        speculation = SpeculativePreparation(
            weights,
            pool,
            requests,
            inputs,
            decode_storage,
            inv_freq=inv_freq,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            workspace=arena,
            verification_width=config.verification_width,
            vocabulary_top_k=vocab_top_k,
        )

    terminal_caps = set(
        terminal_prefill_capacities(prefills, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"))
    )

    forward_inputs = non_mixed_forward_inputs(inputs)
    decode_inputs = non_mixed_forward_inputs(inputs, exclude=("prefill_positions",))
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    vision_owners = []

    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, tokens, fields, speculation_enabled=None, packed=0):
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=speculation_enabled,
                packed_token_capacity=packed,
            )

        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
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
                        inv_freq=inv_freq,
                        mode="prefill",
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
                    context_factory = (
                        partial(PreparedContext, runtime=None, coordinator=None, compact_prefill=True)
                        if enabled
                        else None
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
                        context_factory=context_factory,
                        sample=sample,
                        absorb_context=enabled,
                    )
                    fields = (*forward_inputs, *(vision_prefill.single_buffers() if vision_prefill is not None else ()))
                    add(name, forward, graph_kind, 1, capacity, fields, enabled)

            # Packed multi-request terminal prefill graphs (image-conditioned and text-only).
            for batch_rows, req_tokens, packed_tokens in reversed(config.packed_prefill_shapes):
                name = packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens, suffix=suffix)
                m = Metadata.allocate(packed_tokens, batch_rows, blocks, device, max_query_tokens=req_tokens)
                scratch = prefill_storage.rows(packed_tokens, batch_rows)
                decoder = PreparedDecoder(
                    mode_weights,
                    scratch,
                    m,
                    pool,
                    inv_freq=inv_freq,
                    mode="prefill",
                    session=session,
                    workspace=arena,
                    name=name,
                    vision_state=vision_state,
                    sample=True,
                )
                batch = prepare_batch(
                    inputs,
                    requests,
                    m,
                    mode="prefill",
                    shard=weights.shard,
                    pool=pool,
                    validate_prefill=None if vision_state is None else vision_state.validate_prefill_packed,
                )
                context_factory = (
                    partial(PreparedContext, runtime=None, coordinator=None, compact_prefill=False)
                    if enabled
                    else None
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
                    context_factory=context_factory,
                    sample=True,
                    absorb_context=enabled,
                )
                fields = (*forward_inputs, *(vision_prefill.packed_buffers() if vision_prefill is not None else ()))
                add(name, forward, "terminal_prefill", batch_rows, req_tokens, fields, enabled, packed=packed_tokens)

            # Plain decode graphs (when speculation is disabled: BF16 B in {1, 2, 4} -> 18L Megakernel; larger batches or MXFP8 -> b12x TC).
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
                        inv_freq=inv_freq,
                        mode="decode",
                        session=session,
                        workspace=arena,
                        name=name,
                        vision_state=None,
                        sample=True,
                        megakernel_scratch=megakernel_scratches.get(capacity),
                        megakernel_barrier=megakernel_barrier,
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
                    add(name, forward, "decode", capacity, 1, decode_inputs, False)

        # Batched GPU-preprocessed Vision graphs (1..=MAX_VISION_BATCH images per CUDA graph).
        for capacity in reversed(patches):
            name = f"vision{capacity}"
            encoder = PreparedVision(
                weights.vision,
                vision_storage.rows(capacity),
                vision_inputs,
                session=session,
                workspace=arena,
                name=name,
                image_mean=image_mean,
                image_std=image_std,
                fp8_vision_attn=model_config.fp8_vision_attn,
            )
            add(
                name,
                PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                "vision",
                MAX_VISION_BATCH,
                capacity,
                (*vision_inputs.buffers(),),
                None,
            )
            vision_owners.append(encoder)

        # Speculative DFlash2 parallel block verification + draft proposal graphs
        if speculation is not None:
            for batch_rows, width, packed in sorted(
                config.speculative_round_shapes, key=lambda shape: (shape[2], shape[0]), reverse=True
            ):
                name = f"speculative{batch_rows}x{width}p{packed}"
                forward = speculation.round(batch_rows, width, name, target_token_capacity=packed)
                add(name, forward, "speculative", batch_rows, width, decode_inputs, True, packed=packed)

        # Resume + lifecycle maintenance graphs
        for enabled in modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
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
                    (*row_inputs, "sampling_grammar_mask"),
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
                        draft_state=enabled,
                    )
                    fields = (
                        row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    )
                    add(mname, fwd, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled)

    if speculation is not None:
        speculation.release_examples()
    prefill_storage = decode_storage = vision_storage = None
    with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
        tuning = session.tune(show_progress=progress is not None, console=stage.console)
    arena.release_preparation()

    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id

    def materialize():
        if vision_inputs is not None:
            vision_inputs.vision_num_images.zero_()
            vision_inputs.vision_num_patches.zero_()
            vision_inputs.vision_num_features.zero_()
            vision_inputs.vision_cu_seqlens.zero_()
        for scr in megakernel_scratches.values():
            scr.zero_()
        if megakernel_barrier is not None:
            megakernel_barrier.zero_()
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
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize,
        warmup_storage=core_storage,
        compile_kinds=(
            "prefill",
            "terminal_prefill",
            "decode",
            "resume",
            "speculative",
            "vision",
            "init",
            "restore",
            "snapshot",
        ),
    )
    session.freeze()
    if megakernel_barrier is not None:
        megakernel_barrier.zero_()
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
            frontend=frontend_contract(vision=config.vision),
            image_slots=config.image_concurrency if config.vision else 0,
            patch_capacities=patches,
        ),
    )
    if config.mtp and config.speculative_round_shapes:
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
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.nbytes,
        graph_buffer_bytes=0,
        private_buffer_bytes=0,
        graphs=len(graphs),
        prefill_capacities=prefills,
        free_device_bytes=free,
        total_device_bytes=total,
        allocated_tensor_bytes=torch.cuda.memory_allocated(device),
        reserved_tensor_bytes=torch.cuda.memory_reserved(device),
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
        speculative_shapes=shapes,
        speculative_round_shapes=config.speculative_round_shapes,
        speculative_graph_budget=config.speculative_graph_budget,
        **({} if vision_state is None else {"vision_feature_bytes": vision_state.arena.nbytes}),
    )

    disposable = [arena.tensor]
    disposable.extend(megakernel_scratches.values())
    if vision_state is not None:
        disposable.append(vision_state.arena)
    for forward in forwards.values():
        if hasattr(forward, "encoder"):
            disposable.append(forward.encoder.scratch_tensors())
        if hasattr(forward, "scratch_tensors"):
            disposable.append(forward.scratch_tensors())

    declared_components = tuple(
        c for c in ("embedding", "norm", "head", "vision", "draft", "draft_head") if getattr(weights, c, None) is not None
    )

    return PreparedModel(
        rebuild_weights=declare_weights(
            weights,
            components=declared_components,
            aliases=(),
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
            inv_freq,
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
            speculation,
            vision_inputs,
            vision_prefill,
            vision_state,
            tuple(megakernel_scratches.values()),
            megakernel_barrier,
            tuple(vision_owners),
        ),
    )
