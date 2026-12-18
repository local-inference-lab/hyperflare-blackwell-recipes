# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a single-GPU SM103 NemoChonk (Mistral 5) graph catalog for Helios serving."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
    prefill_variants,
    terminal_prefill_capacities,
)
from hyperflare_recipes.components.sparse_mqa_sm103 import mqa_splits_for
from hyperflare_recipes.components.weights import transient_storage_context
from hyperflare_recipes.components.wide_residual import swizzled_mxfp8_scale_shape
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.components.capacity import (
    batch_capacities,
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
from ignition.preparation.checkpoint import (
    CheckpointError,
    IndexedCheckpoint,
    _inspect_indexed_checkpoint,
    _parse_json,
)
from ignition.preparation.contract import history_region
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import (
    PAGE_TOKENS,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_PATCH_CAPACITIES,
    VISION_PATCH_FEATURES,
    VISION_PATCHES_PER_FEATURE,
    VOCAB_SIZE,
    ModelConfig,
)
from .contract import prepare as prepare_contract
from .decoder import DecoderScratch, PreparedNemoChonkDecoder
from .frontend import prepare_frontend, runtime_assets
from .mtp import MtpScratch
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import NemoChonkParameters, RECIPE
from .speculative import (
    PreparedNemoChonkGeneration,
    PreparedNemoChonkPrefillAbsorb,
    PreparedNemoChonkRound,
    SpeculativePreparation,
    allocate_step_metadata,
)
from .tokenizer import convert as convert_tekken_to_hf_tokenizer
from .vision import PreparedNemoChonkVisionGeneration, VisionInputs
from .weights import EmbeddingStorage, ModelWeights, ScaleCompression, load_weights

_MAX_CONTEXT = 1048576
_MAX_DRAFT_TOKENS = 7
_FLASH_AUTO_RAM_MIN_DIM = 5632
_FLASH_AUTO_RAM_MIN_BLOCKS = 50


def _default_parameters() -> NemoChonkParameters:
    return RECIPE.parameters


def resolve_embedding_storage(
    embedding_storage: str, model_config: ModelConfig
) -> EmbeddingStorage:
    """Resolve ``embedding_storage`` (``auto`` selects ``ram`` for Flash and ``device`` for Nano)."""
    if embedding_storage == "auto":
        if (
            model_config.dim >= _FLASH_AUTO_RAM_MIN_DIM
            or len(model_config.layers) >= _FLASH_AUTO_RAM_MIN_BLOCKS
        ):
            return "ram"
        return "device"
    if embedding_storage in ("device", "ram"):
        return embedding_storage
    raise ValueError(
        f"NemoChonk embedding_storage must be 'auto', 'device', or 'ram', got {embedding_storage!r}"
    )


def inspect_consolidated_checkpoint(snapshot: str | Path) -> IndexedCheckpoint:
    """Validate Mistral's ``consolidated.safetensors.index.json`` and shard headers without CUDA."""
    root = Path(snapshot).expanduser().absolute()
    index_path = root / "consolidated.safetensors.index.json"
    if not index_path.is_file():
        raise CheckpointError(f"missing NemoChonk consolidated index: {index_path}")
    index = _parse_json(index_path.read_bytes(), "consolidated.safetensors.index.json")
    return _inspect_indexed_checkpoint(root, index)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Single-GPU SM103 preparation settings for NemoChonk Nano and Flash."""

    parameters: NemoChonkParameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    context: int = _MAX_CONTEXT
    pages: int | None = None
    minimum_pages: int | None = None
    use_inline_csf: bool = True
    use_fused_finalize: bool = True

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def expert_scale_compression(self) -> str | None:
        return self.parameters.expert_scale_compression.encoding

    @property
    def embedding_storage(self) -> str:
        return self.parameters.embedding_storage

    @property
    def vision_storage(self) -> str:
        return self.parameters.vision_storage

    @property
    def dense_quantization(self) -> str:
        return self.parameters.dense_quantization

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.mtp:
            return ()
        return speculative_shapes(
            self.max_active, self.speculative_widths, self.speculative_token_capacity
        )

    @property
    def completion_token_capacity(self) -> int:
        if not self.mtp:
            return 1
        return max((width for _, width in self.speculative_shapes), default=1)

    @property
    def token_capacity(self) -> int:
        return max(
            self.prefill_chunk_size,
            self.request_capacity,
            max((b * w for b, w in self.speculative_shapes), default=0) if self.mtp else 0,
        )

    @property
    def page_capacity(self) -> int:
        if self.pages is not None:
            return self.pages
        return (
            self.minimum_pages
            or (self.context // PAGE_TOKENS + int(self.mtp)) * self.max_active
        )

    @property
    def preparation_pages(self) -> int:
        return min(
            self.page_capacity,
            self.prefill_chunk_size // PAGE_TOKENS + 2 * self.request_capacity,
        )

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, NemoChonkParameters):
            raise TypeError("NemoChonk PreparationConfig requires NemoChonkParameters")
        if (
            not isinstance(self.devices, tuple)
            or len(self.devices) != 1
            or type(self.devices[0]) is not int
            or self.devices[0] < 0
        ):
            raise ValueError("NemoChonk SM103 preparation requires a single non-negative CUDA device")
        for name in (
            "context",
            "prefill_chunk_size",
            "max_active",
            "snapshot_budget_bytes",
            "headroom_bytes",
        ):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        if not PAGE_TOKENS <= self.context <= _MAX_CONTEXT or self.context % PAGE_TOKENS:
            raise ValueError(
                f"NemoChonk context must be {PAGE_TOKENS}-aligned in [{PAGE_TOKENS}, {_MAX_CONTEXT}]"
            )
        if (
            not PAGE_TOKENS <= self.prefill_chunk_size <= self.context
            or self.prefill_chunk_size % PAGE_TOKENS
        ):
            raise ValueError(
                f"NemoChonk prefill chunk must be {PAGE_TOKENS}-aligned in [{PAGE_TOKENS}, context]"
            )
        request_capacity(self.max_active)
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("NemoChonk expert_scale_compression must be None or 'csf'")
        if self.embedding_storage not in ("auto", "device", "ram"):
            raise ValueError("NemoChonk embedding_storage must be 'auto', 'device', or 'ram'")
        if self.vision_storage not in ("auto", "device", "ram"):
            raise ValueError("NemoChonk vision_storage must be 'auto', 'device', or 'ram'")
        if self.dense_quantization not in ("checkpoint", "mxfp8", "mxfp8-gdp"):
            raise ValueError(
                "NemoChonk dense_quantization must be 'checkpoint', 'mxfp8', or 'mxfp8-gdp'"
            )
        for flag in ("stream_overlap", "compile_decoder", "use_inline_csf", "use_fused_finalize"):
            if type(getattr(self, flag)) is not bool:
                raise TypeError(f"{flag} must be a boolean")
        if self.mtp_only and (
            not self.mtp
            or max(self.speculative_widths, default=1) <= 1
            or self.speculative_fixed_width == 1
        ):
            raise ValueError(
                "--mtp-only requires enabled learned speculation with positive draft depth"
            )
        if self.mtp:
            if not self.speculative_widths or max(self.speculative_widths) > _MAX_DRAFT_TOKENS + 1:
                raise ValueError(
                    f"NemoChonk MTP supports at most {_MAX_DRAFT_TOKENS} draft tokens"
                )
            _ = self.speculative_shapes
            if self.speculative_fixed_width is not None and (
                type(self.speculative_fixed_width) is not int
                or self.speculative_fixed_width not in self.speculative_widths
            ):
                raise ValueError("fixed speculative width must belong to the configured widths")
        if self.pages is not None and (
            type(self.pages) is not int or not 0 < self.pages <= 2147483647
        ):
            raise ValueError("page capacity must be a positive signed 32-bit integer")
        if self.minimum_pages is not None and (
            type(self.minimum_pages) is not int
            or self.minimum_pages <= 0
            or (self.pages is not None and self.minimum_pages > self.pages)
        ):
            raise ValueError(
                "minimum page capacity must be positive and at most the fixed page capacity"
            )
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")


def _tensor_bytes(*owners) -> int:
    """Count distinct CUDA storage bytes referenced by ``owners`` and their nested fields."""
    storages: dict[int, int] = {}
    visited: set[int] = set()
    pending = list(owners)
    while pending:
        item = pending.pop()
        if id(item) in visited:
            continue
        visited.add(id(item))
        if isinstance(item, torch.Tensor):
            if item.device.type == "cuda":
                storage = item.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif hasattr(item, "__dataclass_fields__"):
            pending.extend(vars(item).values())
    return sum(storages.values())


def _slice_prefill_scratch(
    full: DecoderScratch, config: ModelConfig, rows: int
) -> DecoderScratch:
    """View leading ``rows`` of a shared prefill ``DecoderScratch`` without duplicating bulk arenas."""
    if rows == full.streams_a.shape[0]:
        return full
    device = full.streams_a.device

    def opt_slice(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t[:rows]

    def opt_sf(t: torch.Tensor | None, width: int) -> torch.Tensor | None:
        if t is None:
            return None
        return torch.empty(swizzled_mxfp8_scale_shape(rows, width), dtype=torch.uint8, device=device)

    splits = mqa_splits_for(rows)
    mqa_partial = (
        torch.empty((splits * rows, config.n_heads, 256), dtype=torch.float32, device=device)
        if splits > 1
        else None
    )
    mqa_partial_lse = (
        torch.empty((splits * rows, config.n_heads), dtype=torch.float32, device=device)
        if splits > 1
        else None
    )
    return DecoderScratch(
        streams_a=full.streams_a[:rows],
        streams_b=full.streams_b[:rows],
        mix_in=full.mix_in[:rows],
        mix_in_q=opt_slice(full.mix_in_q),
        mix_in_sf=opt_sf(full.mix_in_sf, config.dim),
        shortcut_in=full.shortcut_in[:rows],
        ffn_in=full.ffn_in[:rows],
        ffn_in_q=opt_slice(full.ffn_in_q),
        ffn_in_sf=opt_sf(full.ffn_in_sf, config.dim),
        mix_out=full.mix_out[:rows],
        shared_mid=full.shared_mid[:rows],
        shared_mid_q=opt_slice(full.shared_mid_q),
        shared_mid_sf=opt_sf(full.shared_mid_sf, config.expert_hidden_dim),
        shared_out=full.shared_out[:rows],
        dense_mid=full.dense_mid[:rows],
        dense_mid_q=opt_slice(full.dense_mid_q),
        dense_mid_sf=opt_sf(full.dense_mid_sf, config.hidden_dim),
        gdp_in_proj=full.gdp_in_proj[:rows],
        gdp_in_db=opt_slice(full.gdp_in_db),
        gdp_q=full.gdp_q[:rows],
        gdp_k=full.gdp_k[:rows],
        gdp_v=full.gdp_v[:rows],
        gdp_beta_u=full.gdp_beta_u[:rows],
        gdp_raw_out=full.gdp_raw_out[:rows],
        gdp_norm_out=full.gdp_norm_out[:rows],
        gdp_norm_out_q=opt_slice(full.gdp_norm_out_q),
        gdp_norm_out_sf=opt_sf(full.gdp_norm_out_sf, config.gdp_n_v_heads * config.gdp_v_head_dim),
        mqa_qkv=full.mqa_qkv[:rows],
        mqa_attn_out=full.mqa_attn_out[:rows],
        mqa_partial=mqa_partial,
        mqa_partial_lse=mqa_partial_lse,
        idx_q_in=full.idx_q_in[:rows],
        idx_q_proj=full.idx_q_proj[:rows],
        idx_wk_w=full.idx_wk_w[:rows],
        idx_k_norm=full.idx_k_norm[:rows],
        idx_selected=full.idx_selected[:rows],
        moe_packed=full.moe_packed[:rows],
        moe_q=full.moe_q[:rows],
        moe_sf=full.moe_sf[:rows],
        moe_topk_ids=full.moe_topk_ids[:rows],
        moe_topk_w=full.moe_topk_w[:rows],
        moe_active_ids=full.moe_active_ids,
        moe_active_count=full.moe_active_count,
        moe_normed=full.moe_normed[:rows],
        routed_out=full.routed_out[:rows],
        final_hidden=full.final_hidden[:rows],
        gemm_workspace=full.gemm_workspace,
        side_gemm_workspace=full.side_gemm_workspace,
        idx_logits=full.idx_logits,
        idx_topk_workspace=full.idx_topk_workspace,
        moe_scratch=full.moe_scratch,
        gdp_prefill_workspace_box=full.gdp_prefill_workspace_box,
        gdp_log_decay=None if full.gdp_log_decay is None else full.gdp_log_decay[:rows],
    )


def _slice_mtp_scratch(full: MtpScratch, rows: int) -> MtpScratch:
    if rows == full.x.shape[0]:
        return full
    return MtpScratch(
        concat_eh=full.concat_eh[:rows],
        x=full.x[:rows],
        h_out=full.h_out[:rows],
    )


def declare_nemochonk_weights(weights: ModelWeights):
    """Build the semantic ``WeightDeclaration`` covering NemoChonk trunk, optional MTP, and vision weights."""
    components = {
        "tok_embeddings": "embedding",
        "readout_logit": "norm",
        "final_norm": "norm",
        "output_weight": "head",
    }
    if weights.mtp is not None:
        components["mtp"] = "mtp"
    if weights.draft_head_mxfp8 is not None:
        components["draft_head_mxfp8"] = "mtp"
    if weights.vision is not None:
        components["vision"] = "vision"
    return declare_weights(weights, components=components, layers=("blocks",))


def build_cache_regions(buffers: dict[str, torch.Tensor], pool: ContinuationPool) -> list[dict]:
    """Register every NemoChonk paged KV and indexer plane in ``buffers`` and return contract regions."""
    return [
        history_region(
            buffers,
            f"cache.{name}",
            tensor,
            (
                contract_proto.PAGED_LATENT
                if name.endswith((".kv", ".index"))
                else contract_proto.PAGED_KEY_VALUE
            ),
            tokens_per_record=1,
        )
        for name, tensor in pool.pages.items()
    ]


def build_graph_signatures(
    config: PreparationConfig,
    *,
    has_terminal_op: bool | None = None,
    vision: bool = False,
) -> dict[str, GraphSignature]:
    """Construct the deterministic ``GraphSignature`` catalog for ``config`` without CUDA."""
    if has_terminal_op is None:
        has_terminal_op = hasattr(contract_proto, "TERMINAL_PREFILL")
    base_batch_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
    )
    forward_inputs = (*base_batch_fields, "sampling_grammar_mask") + (
        ("draft_page_tables",) if config.mtp else ()
    )
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    admission_fields = tuple(AdmissionBuffers.__dataclass_fields__)
    command_fields = tuple(
        f"state_{name}" for name in StateCommands.__dataclass_fields__ if name != "errors"
    )
    graph_modes = serving_modes(config.mtp, config.mtp_only)
    terminal_caps = set(
        terminal_prefill_capacities(config.prefill_capacities, has_terminal_op=has_terminal_op)
    )
    signatures: dict[str, GraphSignature] = {}
    if vision:
        vision_fields = (*VisionInputs.__dataclass_fields__, "vision_feature_slot")
        for cap in reversed(VISION_PATCH_CAPACITIES):
            signatures[f"vision{cap}"] = GraphSignature(
                "vision",
                1,
                cap,
                vision_fields,
                speculation_enabled=None,
            )
    for enabled in graph_modes:
        suffix = "-no-mtp" if config.mtp and not enabled else ""
        mode_inputs = tuple(
            f for f in forward_inputs if enabled or f != "draft_page_tables"
        )
        for kind, mode, capacities in prefill_modes(
            config.prefill_capacities,
            () if enabled else config.batch_capacities,
            config.prompt_logprobs,
        ):
            for capacity in capacities:
                rows = 1 if mode == "prefill" else capacity
                for graph_kind, _ in prefill_variants(kind, capacity, terminal_caps):
                    name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                    fields = mode_inputs
                    if mode == "decode":
                        fields = tuple(
                            f for f in fields if f not in ("token_ids", "query_lengths")
                        )
                    elif vision:
                        fields = (*fields, "vision_token_indices", "vision_feature_slot")
                    if graph_kind == "scored_prefill":
                        fields = (*fields, "prompt_target_tokens")
                    signatures[name] = GraphSignature(
                        graph_kind,
                        rows,
                        capacity if mode == "prefill" else 1,
                        fields,
                        speculation_enabled=enabled,
                    )
    if config.mtp:
        for batch, width in sorted(
            config.speculative_shapes, key=lambda shape: shape[0] * shape[1], reverse=True
        ):
            name = f"speculative{batch}x{width}"
            signatures[name] = GraphSignature(
                "speculative",
                batch,
                width,
                forward_inputs,
                speculation_enabled=True,
            )
    for enabled in graph_modes:
        suffix = "-no-mtp" if config.mtp and not enabled else ""
        for capacity in config.batch_capacities:
            signatures[f"resume{capacity}" + suffix] = GraphSignature(
                "resume",
                capacity,
                1,
                (*row_inputs, "sampling_grammar_mask"),
                speculation_enabled=enabled,
            )
            for mode in ("init", "restore", "snapshot"):
                fields = (
                    row_inputs
                    if mode == "snapshot"
                    else ("request_state_rows", *admission_fields)
                )
                signatures[f"{mode}{capacity}" + suffix] = GraphSignature(
                    mode,
                    capacity,
                    1,
                    (
                        *fields,
                        "page_tables",
                        *(("draft_page_tables",) if enabled else ()),
                        *command_fields,
                    ),
                    speculation_enabled=enabled,
                )
    return signatures


def _seed_decoder_side_streams(
    decoders: list[PreparedNemoChonkDecoder],
    device: torch.device,
    core_storage,
    *,
    has_mxfp8: bool = False,
) -> None:
    """Seed cuBLAS side-stream workspaces and FlashInfer module-level GEMM caches outside transient storage."""
    from flashinfer.gemm import gemm_base, mm_bf16

    # Warm b12x varlen attention's cached 4-byte sink placeholder outside CoreStorage.transient().
    try:
        from b12x.attention._shared.contiguous.api import _attention_sink_placeholder

        _attention_sink_placeholder(device.index or 0)
    except ImportError:
        pass

    # Warm FlashInfer's BF16 GEMM backends (default workspace + cached alpha scalars) outside
    # CoreStorage.transient() so autotuning races never pin allocations inside transient storage.
    a_bf16 = torch.zeros((16, 128), dtype=torch.bfloat16, device=device)
    b_bf16 = torch.zeros((128, 128), dtype=torch.bfloat16, device=device)
    for out_dtype in (torch.bfloat16, torch.float32):
        out_t = torch.empty((16, 128), dtype=out_dtype, device=device)
        for backend in ("cublaslt", "cudnn", "cutlass", "cute-dsl"):
            if backend == "cute-dsl" and out_dtype == torch.float32:
                continue
            kwargs = {"pdl": True} if backend == "cute-dsl" else {}
            try:
                mm_bf16(a_bf16, b_bf16.T, out=out_t, out_dtype=out_dtype, backend=backend, **kwargs)
            except Exception:
                pass
        del out_t
    torch.cuda.synchronize(device)
    del a_bf16, b_bf16

    if has_mxfp8:
        # Warm FlashInfer's CuTe-DSL and cuDNN MXFP8 runners outside CoreStorage.transient() so
        # module-level cached scalars and cuDNN handles live in persistent storage rather than transient.
        from .linear_dispatch import _cd_mxfp8_runner, _cudnn_mxfp8_runner, _ll_mxfp8_runner

        dev_idx = device.index or 0
        ws = torch.empty(gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=device)
        a_fp8 = torch.zeros((1, 128), dtype=torch.float8_e4m3fn, device=device)
        b_fp8 = torch.zeros((128, 128), dtype=torch.float8_e4m3fn, device=device)
        sf = torch.full((512,), 127, dtype=torch.uint8, device=device)
        out = torch.empty((1, 128), dtype=torch.bfloat16, device=device)
        _ll_mxfp8_runner(dev_idx)(inputs=[a_fp8, b_fp8.T, sf, sf, torch.bfloat16, out, ws], tactic=-1)
        a512 = torch.zeros((128, 128), dtype=torch.float8_e4m3fn, device=device)
        out512 = torch.empty((128, 128), dtype=torch.bfloat16, device=device)
        _cd_mxfp8_runner(dev_idx)(inputs=[a512, b_fp8.T, sf, sf, torch.bfloat16, out512, ws], tactic=-1)
        major, _ = torch.cuda.get_device_capability(dev_idx)
        if major >= 10:
            _cudnn_mxfp8_runner()(inputs=[a512, b_fp8.T, sf, sf, torch.bfloat16, out512, ws], tactic=-1)
        torch.cuda.synchronize(device)
        del ws, a_fp8, b_fp8, sf, out, a512, out512

    seen: set[int] = set()
    side_streams: list[torch.cuda.Stream] = []
    for decoder in decoders:
        aux = getattr(decoder, "side_stream", None)
        if aux is None or aux.cuda_stream in seen:
            continue
        seen.add(aux.cuda_stream)
        side_streams.append(aux)
    # When exporting with CoreStorage, let capture_forwards() seed the shared side stream via
    # session._extra_auxiliary_streams inside warmup_pool / cublas_workspace_pool so graph_pool
    # stays clean and _clear_warmup_cublas_workspaces() can reclaim warmup blocks.
    if core_storage is None:
        for aux in side_streams:
            with torch.cuda.device(device), torch.cuda.stream(aux):
                operand = torch.empty((512, 512), dtype=torch.bfloat16, device=device)
                out = torch.empty_like(operand)
                torch.mm(operand, operand, out=out)
            aux.synchronize()


def _attach_grammar_delivery(requests, config, completion, *, frame, shard):
    """Attach asynchronous grammar delivery when supported by the installed ignition package."""
    try:
        from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
    except ModuleNotFoundError:
        return None
    return attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)


def _preparation_identity(
    snapshot: Path,
    manifest: IndexedCheckpoint,
    *,
    scale_compression: ScaleCompression,
    embedding_storage: EmbeddingStorage,
    dense_quantization: str = "checkpoint",
    mtp: bool,
    vision: bool = False,
    vision_storage: EmbeddingStorage = "device",
) -> str:
    payload = {
        "params": json.loads((snapshot / "params.json").read_text(encoding="utf-8")),
        "headers": [s.header_sha256 for s in manifest.shards],
        "world_size": 1,
        "scale_compression": scale_compression,
        "embedding_storage": embedding_storage,
        "dense_quantization": dense_quantization,
        "mtp": mtp,
        "vision": vision,
        "vision_storage": vision_storage if vision else None,
        "contract": "nemochonk.graph-inputs.v2" if vision else "nemochonk.graph-inputs.v1",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@torch.no_grad()
@with_autotune_effort
def prepare_rank(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    rank: int = 0,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Load NemoChonk weights, build and capture the single-GPU SM103 graph catalog."""
    if rank != 0:
        raise ValueError("NemoChonk SM103 preparation supports only single-GPU rank 0")
    snapshot = Path(snapshot).resolve()
    device_ordinal = config.devices[0]
    device = torch.device("cuda", device_ordinal)
    torch.cuda.set_device(device)
    shard = TensorParallelShard(0, 1)

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    def memory_log(stage: str) -> None:
        free = torch.cuda.mem_get_info(device)[0]
        statm_path = Path("/proc/self/statm")
        if statm_path.is_file() and hasattr(os, "sysconf"):
            rss = int(statm_path.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        else:
            rss = 0
        report(
            f"{stage}: free={free >> 20} MiB, "
            f"allocated={torch.cuda.memory_allocated(device) >> 20} MiB, "
            f"reserved={torch.cuda.memory_reserved(device) >> 20} MiB, "
            f"rss={rss >> 20} MiB"
        )

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_consolidated_checkpoint(snapshot)
        model_config = ModelConfig.load(snapshot)
        if config.context > model_config.max_position_embeddings:
            raise ValueError(
                f"NemoChonk context {config.context} exceeds checkpoint limit "
                f"{model_config.max_position_embeddings}"
            )
        if config.mtp and model_config.mtp_n_layers <= 0:
            raise ValueError("NemoChonk speculation requires checkpoint MTP layers")

    scale_compression: ScaleCompression = (
        "csf" if config.expert_scale_compression == "csf" else "none"
    )
    embedding_storage = resolve_embedding_storage(config.embedding_storage, model_config)
    vision_enabled = (not config.language_model_only) and (model_config.vision is not None)
    vision_storage = (
        resolve_embedding_storage(config.vision_storage, model_config)
        if vision_enabled
        else "device"
    )
    allocate_csf_scratch = scale_compression == "csf" and not config.use_inline_csf

    with phase(progress, "Load weights"), transient_storage_context(core_storage):
        weights = load_weights(
            snapshot,
            device,
            scale_compression=scale_compression,
            embedding_storage=embedding_storage,
            vision=vision_enabled,
            vision_storage=vision_storage,
            dense_quantization=config.dense_quantization,
            mtp=config.mtp,
            allocate_csf_scratch=allocate_csf_scratch,
            core_storage=core_storage,
        )
    model_config = weights.config
    torch.cuda.empty_cache()
    if torch.cuda.get_device_properties(device).is_integrated:
        from ignition.preparation.host_memory import release_page_cache

        release_page_cache(manifest.shard_paths)
    release_unused()
    memory_log("after weights")

    with phase(progress, "Allocate model state"):
        layout = continuation_layout(model_config, mtp=config.mtp)
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold at least one NemoChonk continuation row")
        slots = config.request_capacity
        blocks = config.context // PAGE_TOKENS
        # Read-only GDP verify + post-verify in-place PreparedGdpStateAdvance eliminates
        # speculative rollback rows (verification_rows=0): 1 execution row per slot.
        execution_rows = slots
        state_rows = snapshots + execution_rows
        bytes_per_page = page_bytes(model_config, mtp=config.mtp)
        weights_bytes = _tensor_bytes(weights)
        total_memory = torch.cuda.mem_get_info(device)[1]
        available_memory = max(total_memory - weights_bytes, 0)
        pages = config.preparation_pages if core_storage is not None else config.page_capacity

        pool_kwargs = {}
        if core_storage is not None:
            # Keep combined dynamic KV + continuation virtual extents inside CoreStorage's
            # 512 GiB dynamic window while still allowing Helios to fill all non-weight HBM.
            max_pages = max(pages, available_memory // bytes_per_page)
            max_rows = max(state_rows + 1, available_memory // layout.row_bytes)
            pool_kwargs.update(
                storage=core_storage,
                maximum_pages=max_pages,
                maximum_rows=max_rows,
                backed_slots=min(state_rows + 1, 1 + execution_rows),
            )
        pool = ContinuationPool.for_model(
            model_config,
            state_rows + 1,
            pages,
            device,
            mtp=config.mtp,
            **pool_kwargs,
        )

        requests = DeviceRequestState.allocate(device, vocab_size=VOCAB_SIZE, capacity=slots)
        inputs = BatchInputs.allocate(
            config.token_capacity, blocks, device, capacity=slots
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=VOCAB_SIZE, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device
        )
        grammar_delivery = _attach_grammar_delivery(
            requests, config, completion, frame=frame, shard=shard
        )

        identity = _preparation_identity(
            snapshot,
            manifest,
            scale_compression=scale_compression,
            embedding_storage=embedding_storage,
            dense_quantization=config.dense_quantization,
            mtp=config.mtp,
            vision=vision_enabled,
            vision_storage=vision_storage,
        )
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=False,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="nemochonk-sm103-v1",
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
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)

        buffers: dict[str, torch.Tensor] = dict(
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

        vision_inputs: VisionInputs | None = None
        vision_prefill: PrefillVisionInputs | None = None
        vision_state: VisionState | None = None
        vision_scratch_full = None
        vision_staging = None
        vision_rope_tables = None
        vision_owners: list[object] = []
        if weights.vision is not None:
            from hyperflare_recipes.components.pixtral_vision_sm103 import (
                PixtralVisionScratch,
                _PixtralStagingBuffers,
                build_pixtral_rope2d_tables,
            )

            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=weights.vision.config.image_token_id,
                features=VISION_FEATURES_PER_REQUEST,
                hidden=model_config.dim,
                image_slots=config.image_concurrency,
            )
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())
            vision_rope_tables = build_pixtral_rope2d_tables(weights.vision.config, device)

        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes as gvr2_workspace_bytes
        from ignition.preparation.persistent import persistent_zeros

        from .scratch import NemoChonkScratchArena

        shared_topk_ws = persistent_zeros(
            (gvr2_workspace_bytes(),), dtype=torch.uint8, device=device
        )
        max_spec_width = max(config.speculative_widths, default=1) if config.mtp else 1
        max_spec_rows = max(
            config.request_capacity,
            max((b * w for b, w in config.speculative_shapes), default=1) if config.mtp else 1,
        )
        logits_dtype = torch.float32 if model_config.unemb_logits_in_fp32 else torch.bfloat16
        sampling_ws_bytes = (
            SpeculativePreparation.sampling_workspace_bytes(
                config.speculative_shapes, model_config.vocab_size, logits_dtype
            )
            if config.mtp
            else 0
        )
        scratch_arena = NemoChonkScratchArena.allocate(
            model_config,
            device=device,
            context=config.context,
            prefill_chunk_size=config.prefill_chunk_size,
            max_active=config.request_capacity,
            max_spec_width=max_spec_width,
            max_spec_rows=max_spec_rows,
            mtp=config.mtp,
            use_inline_csf=scale_compression == "csf" and config.use_inline_csf,
            use_fused_finalize=config.use_fused_finalize,
            vision_config=weights.vision.config if weights.vision is not None else None,
            vision_staged=bool(weights.vision is not None and weights.vision.staged),
            sampling_workspace_bytes=sampling_ws_bytes,
        )
        scratch_arena.prefill_scratch.idx_topk_workspace = shared_topk_ws
        prefill_scratch_full = scratch_arena.prefill_scratch
        prefill_mtp_scratch_full = scratch_arena.prefill_mtp_scratch
        vision_scratch_full = scratch_arena.vision_scratch
        vision_staging = scratch_arena.vision_staging
        decode_scratches: dict[int, DecoderScratch] = {}
        all_scratches: list[object] = [scratch_arena.backing]
        if vision_state is not None:
            all_scratches.extend((vision_state.arena, vision_state.generation, vision_state.count))

        shared_side_stream = torch.cuda.Stream(device=device) if config.stream_overlap else None
        if shared_side_stream is not None:
            session._extra_auxiliary_streams = (shared_side_stream,)

        speculation: SpeculativePreparation | None = None
        if config.mtp:
            speculation = SpeculativePreparation(
                weights,
                pool,
                requests,
                inputs,
                session=session,
                completion=completion,
                frame=frame,
                sequence=sequence,
                max_seq_len=config.context,
                stream_overlap=config.stream_overlap,
                side_stream=shared_side_stream,
                use_inline_csf=config.use_inline_csf,
                use_fused_finalize=config.use_fused_finalize,
                gemm_workspace=scratch_arena.decode_gemm_workspace,
                side_gemm_workspace=scratch_arena.decode_side_gemm_workspace,
                idx_logits=scratch_arena.decode_idx_logits,
                idx_topk_workspace=shared_topk_ws,
                moe_scratch=scratch_arena.decode_moe_scratch,
                scratch_arena=scratch_arena,
            )
            buffers["draft_page_tables"] = speculation.draft_tables

    scoring = PromptScoring.allocate(
        config, device, buffers, frame=frame, group=None, ipc=None, runtime=None, coordinator=None
    )

    graph_modes = serving_modes(config.mtp, config.mtp_only)
    has_terminal_op = hasattr(contract_proto, "TERMINAL_PREFILL")
    terminal_caps = set(
        terminal_prefill_capacities(config.prefill_capacities, has_terminal_op=has_terminal_op)
    )
    expected_signatures = build_graph_signatures(
        config, has_terminal_op=has_terminal_op, vision=weights.vision is not None
    )
    graph_count = (
        (len(VISION_PATCH_CAPACITIES) if weights.vision is not None else 0)
        + len(graph_modes)
        * (
            prefill_graph_count(config.prefill_capacities, scoring, terminal=terminal_caps)
            + 4 * len(config.batch_capacities)
        )
        + (len(config.batch_capacities) if False in graph_modes else 0)
        + (len(config.speculative_shapes) if config.mtp else 0)
    )
    memory_log(f"after model state (continuation {pool.backing.nbytes >> 20} MiB, {state_rows} rows)")

    forwards: dict[str, object] = {}
    signatures: dict[str, GraphSignature] = {}
    decoders: list[PreparedNemoChonkDecoder] = []
    resume_weights = SimpleNamespace(head=weights.output_weight, shard=shard)
    logits_dtype = torch.float32 if model_config.unemb_logits_in_fp32 else torch.bfloat16

    with phase(progress, "Construct graph catalog", total=graph_count) as stage:
        def add(name: str, function: object, kind: str) -> None:
            if kind == "scored_prefill":
                function = PreparedScoredPrefill(function, requests, inputs)
            forwards[name] = function
            signatures[name] = expected_signatures[name]
            stage.update(advance=1)

        from hyperflare_recipes.components.paged_resume import PreparedResume

        if weights.vision is not None:
            assert (
                vision_inputs is not None
                and vision_state is not None
                and vision_scratch_full is not None
                and vision_rope_tables is not None
            )
            from hyperflare_recipes.components.pixtral_vision_sm103 import (
                PixtralVisionMetadata,
                PreparedPixtralVisionEncoder,
            )

            for cap in reversed(VISION_PATCH_CAPACITIES):
                vis_name = f"vision{cap}"
                vis_meta = PixtralVisionMetadata.allocate(cap, device)
                encoder = PreparedPixtralVisionEncoder(
                    weights.vision,
                    vision_scratch_full.rows(cap),
                    vis_meta,
                    session=session,
                    workspace=arena,
                    name=vis_name,
                    staging=vision_staging,
                    rope_tables=vision_rope_tables,
                    gemm_workspace=scratch_arena.prefill_scratch.gemm_workspace,
                )
                vis_forward = PreparedNemoChonkVisionGeneration(
                    encoder, vision_inputs, vision_state, completion, frame, sequence
                )
                add(vis_name, vis_forward, "vision")
                vision_owners.extend((encoder, vis_forward, vis_meta))

        for enabled in graph_modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            for kind, mode, capacities in prefill_modes(
                config.prefill_capacities,
                () if enabled else config.batch_capacities,
                scoring,
            ):
                for capacity in capacities:
                    rows = 1 if mode == "prefill" else capacity
                    is_prefill = mode == "prefill"
                    for graph_kind, sample in prefill_variants(kind, capacity, terminal_caps):
                        name = f"{graph_kind}{capacity}" + (suffix if is_prefill else "")
                        step_meta = allocate_step_metadata(
                            capacity,
                            rows,
                            blocks,
                            device,
                            is_prefill=is_prefill,
                            steps_per_req=1,
                        )
                        if is_prefill:
                            dec_scratch = scratch_arena.prefill_scratch_for(
                                capacity, shared_topk_ws
                            )
                        else:
                            dec_scratch = decode_scratches.get(capacity)
                            if dec_scratch is None:
                                dec_scratch = scratch_arena.decode_scratch_for(
                                    capacity, 1, topk_workspace=shared_topk_ws
                                )
                                decode_scratches[capacity] = dec_scratch

                        emb_buf = (
                            scratch_arena.prefill_embeddings[:capacity]
                            if is_prefill
                            else scratch_arena.spec_target_emb[:capacity]
                        )
                        decoder = PreparedNemoChonkDecoder(
                            weights,
                            pool,
                            dec_scratch,
                            step_meta,
                            is_prefill=is_prefill,
                            batch_size=rows,
                            steps_per_req=1,
                            max_seq_len=config.context,
                            # Prefill runs sequentially so MoE scratch aliases mixer/indexer arenas;
                            # decode/speculative keep side-stream overlap over disjoint regions.
                            stream_overlap=False if is_prefill else config.stream_overlap,
                            side_stream=None if is_prefill else shared_side_stream,
                            use_inline_csf=config.use_inline_csf,
                            use_fused_finalize=config.use_fused_finalize,
                            entry_embeddings=emb_buf,
                        )
                        decoders.append(decoder)

                        batch_meta = Metadata.allocate(capacity, rows, blocks, device)
                        batch = PreparedBatch(
                            inputs,
                            requests,
                            batch_meta,
                            mode=mode,
                            shard=shard,
                            pool=pool,
                            page_tokens=PAGE_TOKENS,
                            validate_prefill=(
                                vision_state.validate_prefill
                                if is_prefill and vision_state is not None
                                else None
                            ),
                        )

                        absorb = None
                        if enabled and is_prefill and graph_kind != "scored_prefill":
                            assert speculation is not None and prefill_mtp_scratch_full is not None
                            mtp_scratch = _slice_mtp_scratch(prefill_mtp_scratch_full, capacity)
                            absorb = PreparedNemoChonkPrefillAbsorb(
                                weights,
                                pool,
                                dec_scratch,
                                mtp_scratch,
                                speculation.draft_tables,
                                capacity=capacity,
                                max_seq_len=config.context,
                                use_inline_csf=config.use_inline_csf,
                                use_fused_finalize=config.use_fused_finalize,
                            )

                        forward = PreparedNemoChonkGeneration(
                            weights,
                            pool,
                            decoder,
                            step_meta,
                            batch,
                            completion,
                            frame,
                            sequence,
                            session=session,
                            name=name,
                            sample=sample,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            absorb=absorb,
                            vision_state=vision_state if is_prefill else None,
                            embeddings_buf=emb_buf,
                            sample_hidden_buf=scratch_arena.prefill_sample_hidden[:rows],
                            sample_logits_buf=scratch_arena.prefill_sample_logits[:rows],
                        )
                        add(name, forward, graph_kind)

        if speculation is not None:
            for batch, width in sorted(
                config.speculative_shapes,
                key=lambda shape: shape[0] * shape[1],
                reverse=True,
            ):
                name = f"speculative{batch}x{width}"
                operation = PreparedNemoChonkRound(speculation, batch, width, name)
                add(name, operation, "speculative")
            decoders.extend(speculation._decoders)
            all_scratches.extend(speculation.all_scratches)

        for enabled in graph_modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            for capacity in config.batch_capacities:
                resume_name = f"resume{capacity}" + suffix
                resume = PreparedResume(
                    resume_weights,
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
                    name=resume_name,
                    logits_dtype=logits_dtype,
                    workspace=arena,
                )
                add(resume_name, resume, "resume")

                for mode in ("init", "restore", "snapshot"):
                    maint_name = f"{mode}{capacity}" + suffix
                    operation = PreparedMaintenance(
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
                        name=maint_name,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=enabled,
                        page_tokens=PAGE_TOKENS,
                        trailing_pages=pool.draft_pages() if enabled else (),
                        trailing_tables=speculation.draft_tables if enabled else None,
                    )
                    add(maint_name, operation, mode)

    torch.cuda.empty_cache()
    # Build SM103 PDL speculative commit seams before graph capture so
    # PreparedSpeculativeCommit uses the single-launch PDL CUDA commit kernel.
    from hyperflare_recipes.components.sm103_inkling2_seams_kernel import (
        initialize as initialize_sm103_seams,
    )

    initialize_sm103_seams(kernel_cache=config.kernel_cache, device=device)
    # Seed FlashInfer module-level workspaces/scalars and decoder side-stream cuBLAS handles
    # outside CoreStorage.transient() before autotuning races and graph capture warmups.
    _seed_decoder_side_streams(
        decoders,
        device,
        core_storage,
        has_mxfp8=model_config.has_mxfp8_dense or weights.draft_head_mxfp8 is not None,
    )
    with phase(progress, "Prepare and tune kernels") as stage, transient_storage_context(core_storage):
        tuning = session.tune(show_progress=progress is not None, console=stage.console)
        arena.release_preparation()
    torch.cuda.empty_cache()

    stream = torch.cuda.Stream(device=device)
    graph_pool = (
        torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    )

    def materialize() -> None:
        if core_storage is not None:
            core_storage.grow("KV_PAGES", pages)
        pool.memory_capacity[1] = pages
        pool.clear_for_preparation()

    # NemoChonk decoder and MTP layers execute pre-compiled CuTe-DSL, cuDNN Frost,
    # FlashInfer, and Triton kernels directly over caller-owned buffers; capture graphs
    # directly without Dynamo tracing.
    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=None,
        coordinator=None,
        compile_decoder=False,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize,
        warmup_storage=core_storage,
        retain_forwards=True,
    )
    if core_storage is not None and config.stream_overlap and config.retain_graphs:
        for graph in graphs.values():
            if hasattr(graph, "raw_cuda_graph") and graph.raw_cuda_graph():
                graph._flare_instantiation_flags = 9

    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()

    cache_regions = build_cache_regions(buffers, pool)
    tokenizer = convert_tekken_to_hf_tokenizer(snapshot)
    vision_capacity = (
        {
            "feature_slots": int(vision_state.arena.shape[0]),
            "features_per_request": VISION_FEATURES_PER_REQUEST,
            "max_images": VISION_MAX_IMAGES,
            "patches_per_feature": VISION_PATCHES_PER_FEATURE,
            "patch_capacities": list(VISION_PATCH_CAPACITIES),
            "patch_features": VISION_PATCH_FEATURES,
        }
        if weights.vision is not None and vision_state is not None
        else None
    )
    vision_input_names = (
        (*VisionInputs.__dataclass_fields__, "vision_feature_slot")
        if weights.vision is not None
        else ()
    )
    server_config: dict[str, object] = {
        "identity": identity,
        "model_id": snapshot.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(
            snapshot, vision=weights.vision is not None, model_config=model_config
        ),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": runtime_assets(tokenizer),
        "model_contract": prepare_contract(
            signatures,
            buffers,
            pool,
            page_tokens=PAGE_TOKENS,
            draft_lag=1 if config.mtp else None,
            rows=1,
            regions=cache_regions,
            vision=vision_capacity,
            vision_input_names=vision_input_names,
            image_token_id=(
                weights.vision.config.image_token_id if weights.vision is not None else 10
            ),
        ),
    }
    if config.mtp:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active,
                max(config.speculative_widths),
                config.speculative_token_capacity,
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )

    free, total = torch.cuda.mem_get_info(device)
    weights_bytes = _tensor_bytes(weights)
    mapped_host_bytes = (
        weights.tok_embeddings.nbytes if embedding_storage == "ram" else 0
    ) + (
        _tensor_bytes(weights.vision)
        if weights.vision is not None and vision_storage == "ram"
        else 0
    )
    kv_bytes = pages * bytes_per_page
    decoder_scratch_bytes = _tensor_bytes(*all_scratches)
    memory: dict[str, object] = {
        "rank": 0,
        "world_size": 1,
        "device": device_ordinal,
        "weights_bytes": weights_bytes,
        "mapped_host_bytes": mapped_host_bytes,
        "embedding_storage": embedding_storage,
        "dense_quantization": config.dense_quantization,
        "scale_compression": scale_compression,
        "csf_raw_scale_bytes": weights.csf_raw_scale_bytes,
        "csf_compressed_scale_bytes": weights.csf_compressed_scale_bytes,
        "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows,
        "state_row_bytes": layout.row_bytes,
        "pages": pages,
        "page_bytes": bytes_per_page,
        "page_tokens": PAGE_TOKENS,
        "kv_bytes": kv_bytes,
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "decoder_scratch_bytes": decoder_scratch_bytes,
        "graphs": len(graphs),
        "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning,
        "compiled_decoder": False,
    }
    if config.mtp:
        memory["speculative_shapes"] = config.speculative_shapes
    if scoring is not None:
        memory.update(scoring.memory_report())

    zero_targets: list[object] = [arena.tensor]
    for item in all_scratches:
        if hasattr(item, "zeroable_tensors"):
            zero_targets.extend(item.zeroable_tensors())
        else:
            zero_targets.append(item)
    for tensor in (
        weights.shared_w1_scale_phys,
        weights.shared_w2_scale_phys,
    ):
        if tensor is not None:
            zero_targets.append(tensor)
    export_zero_ranges = (
        *(() if scoring is None else scoring.zero_ranges()),
        *storage_ranges(zero_targets),
        *completion.zero_ranges(),
    )
    resources = (
        scoring,
        weights,
        pool,
        requests,
        inputs,
        admission,
        commands,
        arena,
        forwards,
        decoders,
        all_scratches,
        compiled,
        stream,
        graph_pool,
        session,
        speculation,
        vision_inputs,
        vision_prefill,
        vision_state,
        vision_scratch_full,
        vision_staging,
        vision_rope_tables,
        vision_owners,
        scratch_arena,
    )
    model_kwargs: dict[str, object] = {}
    if grammar_delivery is not None:
        model_kwargs["grammar_delivery"] = grammar_delivery
    return PreparedModel(
        rebuild_weights=declare_nemochonk_weights(weights),
        device=device_ordinal,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        resources=resources,
        session=session,
        forwards={name: compiled.get(name, forward) for name, forward in forwards.items()},
        export_zero_ranges=export_zero_ranges,
        close_resources=(scoring,) if scoring is not None else (),
        server_config=server_config,
        memory_report=memory,
        **model_kwargs,
    )
