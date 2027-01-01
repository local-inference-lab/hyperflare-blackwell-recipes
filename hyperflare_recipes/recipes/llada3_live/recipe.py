# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch-free Flare recipe declaration for inclusionAI/LLaDA3.0-Live Thinker."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import MappingProxyType

from ignition.components.capacity import request_capacity
from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters

from .config import (
    AUDIO_TOKENS_PER_CHUNK,
    DEFAULT_CONTEXT,
    DEFAULT_MAX_AUDIO_CHUNKS,
    LATENT_PAGE_BYTES,
    MAX_MAX_AUDIO_CHUNKS,
    MAX_MAX_COMPUTE_SMS,
    MIN_MAX_AUDIO_CHUNKS,
    MIN_MAX_COMPUTE_SMS,
    PAGE_TOKENS,
    LLaDA3LiveConfig,
    audio_max_samples,
    audio_max_tokens,
    resolve_thinker_dir,
    validate_max_compute_sms,
)

# Exact geometry verified against inclusionAI/LLaDA3.0-Live thinker/config.json
# and thinker/model.safetensors (revision b7a2ee167b7ef057a8708a5daf357c5baaa76d3f).
_HIDDEN_SIZE = 1_536
_HEADS = 16
_HEAD_DIM = 128
_KDA_LAYERS = 18
_MLA_LAYERS = 6
_CONV_HISTORY = 3
_GRAPH_BYTES = 2 << 30

# Exact file size of thinker/model.safetensors (17,084,573,056 B), BF16 retained
# weights after omitting preview-only *_conv1d_right (17,081,801,600 B) plus FP32
# MoE router promotion (9,043,968 B -> 17,090,845,568 B total BF16 resident bytes),
# and online b12x MXFP8 resident bytes (9,073,126,272 B).
_STORED_BYTES = 17_084_573_056
_DEVICE_BYTES_BF16 = 17_081_801_600
_ROUTER_PROMOTION_BYTES = 23 * 128 * _HIDDEN_SIZE * 2  # 9,043,968 B
_DEVICE_BYTES_MXFP8 = 9_073_126_272

_VALID_QUANTIZATIONS = ("bf16", "mxfp8")
_SUPPORTED_CAPABILITIES = ((12, 0), (12, 1))


@dataclass(frozen=True)
class LLaDA3LiveCheckpoint(Checkpoint):
    """LLaDA3.0-Live Thinker checkpoint carrying resolved ``text_hidden`` dimension."""

    text_hidden: int = _HIDDEN_SIZE


def _align256(nbytes: int) -> int:
    return (nbytes + 255) & ~255


def continuation_row_bytes_for_geometry(
    *,
    kda_layers: int = _KDA_LAYERS,
    mla_layers: int = _MLA_LAYERS,
    heads: int = _HEADS,
    head_dim: int = _HEAD_DIM,
    hidden_size: int = _HIDDEN_SIZE,
) -> int:
    """Exact 256-byte-aligned continuation row size matching ``LLaDA3LivePool.layout.row_bytes``."""
    width = heads * head_dim
    kda_conv = _align256(3 * width * _CONV_HISTORY * 2)
    kda_rec = _align256(heads * head_dim * head_dim * 4)
    mla_page = _align256(LATENT_PAGE_BYTES)
    tail = _align256(hidden_size * 2) + _align256(8)
    return kda_layers * (kda_conv + kda_rec) + mla_layers * mla_page + tail


def page_bytes_for_geometry(*, mla_layers: int = _MLA_LAYERS) -> int:
    """Device bytes per 64-token page across all Dense MLA LATENT_576 layers."""
    return mla_layers * LATENT_PAGE_BYTES


_DEFAULT_PAGE_BYTES = page_bytes_for_geometry()  # 442,368 B (432 KiB)
_DEFAULT_STATE_ROW_BYTES = continuation_row_bytes_for_geometry()
_PLAIN_RANKS = MappingProxyType(
    {
        1: RankCosts(
            state_row_bytes=_DEFAULT_STATE_ROW_BYTES,
            page_bytes=_DEFAULT_PAGE_BYTES,
            graph_bytes=_GRAPH_BYTES,
            page_tokens=PAGE_TOKENS,
        )
    }
)


def _audio_buffer_bytes(hidden: int, max_chunks: int, max_concurrency: int) -> int:
    slots = request_capacity(max_concurrency)
    upload_bytes = audio_max_samples(max_chunks) * 4
    arena_bytes = slots * audio_max_tokens(max_chunks) * hidden * 2
    return upload_bytes + arena_bytes


def _shard_names(snapshot: Path) -> tuple[str, ...] | None:
    """Locate ``thinker/model.safetensors`` when given the unified LLaDA3.0-Live root snapshot."""
    root = Path(snapshot)
    if (root / "thinker" / "config.json").is_file() or (root / "thinker" / "model.safetensors").is_file():
        return ("thinker/model.safetensors",)
    return None


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Resolve exact RankCosts and context bounds for custom or miniature Thinker checkpoints."""
    thinker_dir = resolve_thinker_dir(metadata)
    cfg_path = thinker_dir / "config.json"
    if not cfg_path.is_file():
        return None
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "thinker_config" not in raw and "text_config" not in raw:
        return None
    cfg = LLaDA3LiveConfig.from_dict(raw)
    row_bytes = continuation_row_bytes_for_geometry(
        kda_layers=len(cfg.kda_layer_indices),
        mla_layers=len(cfg.mla_layer_indices),
        heads=cfg.num_attention_heads,
        head_dim=cfg.head_dim,
        hidden_size=cfg.hidden_size,
    )
    pbytes = page_bytes_for_geometry(mla_layers=len(cfg.mla_layer_indices))
    ranks = MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=row_bytes,
                page_bytes=pbytes,
                graph_bytes=_GRAPH_BYTES,
                page_tokens=PAGE_TOKENS,
            )
        }
    )
    eff_ctx = (min(cfg.max_position_embeddings, DEFAULT_CONTEXT) // PAGE_TOKENS) * PAGE_TOKENS
    if eff_ctx < PAGE_TOKENS:
        raise UsageError(f"LLaDA3.0-Live max_position_embeddings must be at least {PAGE_TOKENS}")
    ctx_override = None if eff_ctx == DEFAULT_CONTEXT else eff_ctx
    mxfp8_ok = cfg.num_experts == 0 or (
        cfg.num_experts > 0
        and (cfg.num_experts & (cfg.num_experts - 1)) == 0
        and cfg.hidden_size % 128 == 0
        and cfg.moe_intermediate_size % 128 == 0
    )
    st_path = thinker_dir / "model.safetensors"
    stored = st_path.stat().st_size if st_path.is_file() and st_path.stat().st_size > 0 else replacement.stored_bytes
    scale = stored / _STORED_BYTES if stored > 0 and stored != _STORED_BYTES else 1.0
    dev_bytes = (
        replacement.device_bytes
        if scale == 1.0
        else min(stored, max(1, round(_DEVICE_BYTES_BF16 * scale)))
    )
    exp_bytes = (
        replacement.expansion_bytes
        if scale == 1.0
        else max(0, round(_ROUTER_PROMOTION_BYTES * scale))
    )
    if mxfp8_ok:
        base_mx = int((replacement.online_quantized_device_bytes or {}).get("mxfp8", _DEVICE_BYTES_MXFP8))
        mx_bytes = base_mx if scale == 1.0 else min(dev_bytes, max(1, round(_DEVICE_BYTES_MXFP8 * scale)))
        qmap = MappingProxyType({"mxfp8": mx_bytes})
    else:
        qmap = MappingProxyType({})
    if isinstance(replacement, LLaDA3LiveCheckpoint):
        updated = replace(
            replacement,
            stored_bytes=stored,
            device_bytes=dev_bytes,
            expansion_bytes=exp_bytes,
            ranks=ranks,
            plain_ranks=ranks,
            context=ctx_override,
            online_quantized_device_bytes=qmap,
            text_hidden=cfg.hidden_size,
        )
    else:
        from dataclasses import fields as _dc_fields

        base_kw = {f.name: getattr(replacement, f.name) for f in _dc_fields(Checkpoint)}
        base_kw.update(
            stored_bytes=stored,
            device_bytes=dev_bytes,
            expansion_bytes=exp_bytes,
            ranks=ranks,
            plain_ranks=ranks,
            context=ctx_override,
            online_quantized_device_bytes=qmap,
        )
        updated = LLaDA3LiveCheckpoint(**base_kw, text_hidden=cfg.hidden_size)
    return None if updated == replacement else updated


@dataclass(frozen=True)
class LLaDA3LiveParameters(RecipeParameters):
    """Preparation parameters for single-GPU LLaDA3.0-Live Thinker cores."""

    quantization: str = param(
        "bf16",
        flag="--quantization",
        choices=_VALID_QUANTIZATIONS,
        scope=ParameterScope.TARGET_WEIGHT,
        group="capacity and compression",
        manifest_key="quantization",
        dict_key="quantization",
        default_label="bf16",
        help="weight storage precision for Thinker linear projections and routed MoE experts (bf16 or online b12x mxfp8)",
        status_label=lambda v: "online MXFP8" if v == "mxfp8" else None,
    )
    max_audio_chunks: int = param(
        DEFAULT_MAX_AUDIO_CHUNKS,
        flag="--max-audio-chunks",
        metavar="N",
        min_value=MIN_MAX_AUDIO_CHUNKS,
        max_value=MAX_MAX_AUDIO_CHUNKS,
        scope=ParameterScope.COMBINE,
        manifest_key="max_audio_chunks",
        dict_key="max_audio_chunks",
        default_label="2 (60 s / 780 tokens)",
        help="maximum 30-second 16 kHz audio chunks accepted per request (1..60; each chunk adds 480,000 samples / 390 tokens)",
        status_label=lambda v: f"{v}x30s audio" if v != DEFAULT_MAX_AUDIO_CHUNKS else None,
    )
    max_compute_sms: int | None = param(
        None,
        flag="--max-compute-sms",
        metavar="N",
        value_type=int,
        min_value=MIN_MAX_COMPUTE_SMS,
        max_value=MAX_MAX_COMPUTE_SMS,
        scope=ParameterScope.COMBINE,
        group="capacity and compression",
        manifest_key="max_compute_sms",
        dict_key="max_compute_sms",
        default_label="device default",
        help="upper bound on active compute SMs during kernel planning, tuning, and capture for cross-SKU SM120 portability (for example 62 for RTX 5070 Ti+ or 162 for RTX 5090+ with GPU KV codec headroom)",
        status_label=lambda v: f"<={v} SMs" if v is not None else None,
    )
    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    prompt_logprobs: PromptLogprobsParameters = PromptLogprobsParameters()

    def __post_init__(self) -> None:
        if self.quantization not in _VALID_QUANTIZATIONS:
            raise ValueError(
                f"unsupported LLaDA3.0-Live quantization {self.quantization!r}; expected one of {_VALID_QUANTIZATIONS}"
            )
        validate_max_compute_sms(self.max_compute_sms)

    def validate(self, context: ParameterContext) -> None:
        if self.speculation is not None:
            raise UsageError(f"{context.alias}: multi-token speculation flags are not supported")
        super().validate(context)
        if self.max_compute_sms is not None and (
            type(self.max_compute_sms) is not int
            or not (MIN_MAX_COMPUTE_SMS <= self.max_compute_sms <= MAX_MAX_COMPUTE_SMS)
        ):
            raise UsageError(
                f"{context.alias}: --max-compute-sms must be an integer in "
                f"[{MIN_MAX_COMPUTE_SMS}, {MAX_MAX_COMPUTE_SMS}], got {self.max_compute_sms!r}"
            )
        if context.world_size is not None and context.world_size != 1:
            raise UsageError(f"{context.alias}: single-GPU preparation requires world_size=1, got {context.world_size}")
        if type(self.max_audio_chunks) is not int or not (
            MIN_MAX_AUDIO_CHUNKS <= self.max_audio_chunks <= MAX_MAX_AUDIO_CHUNKS
        ):
            raise UsageError(
                f"{context.alias}: --max-audio-chunks must be an integer in "
                f"[{MIN_MAX_AUDIO_CHUNKS}, {MAX_MAX_AUDIO_CHUNKS}], got {self.max_audio_chunks!r}"
            )
        context_limit = DEFAULT_CONTEXT
        if context.checkpoint is not None and getattr(context.checkpoint, "context", None) is not None:
            context_limit = int(context.checkpoint.context)
        elif context.recipe is not None:
            context_limit = int(context.recipe.context)
        needed_tokens = self.max_audio_chunks * AUDIO_TOKENS_PER_CHUNK + 64
        if needed_tokens > context_limit:
            raise UsageError(
                f"{context.alias}: --max-audio-chunks {self.max_audio_chunks} requires "
                f"{needed_tokens} prompt tokens, exceeding context limit {context_limit}"
            )
        max_audio_toks = audio_max_tokens(self.max_audio_chunks)
        if self.prefill_chunk < max_audio_toks:
            raise UsageError(
                f"{context.alias}: --prefill-chunk-size {self.prefill_chunk} must be at least "
                f"{max_audio_toks} for --max-audio-chunks {self.max_audio_chunks}"
            )
        if self.quantization == "mxfp8":
            if context.checkpoint is not None:
                qmap = getattr(context.checkpoint, "online_quantized_device_bytes", None) or {}
                if "mxfp8" not in qmap:
                    raise UsageError(
                        f"{context.alias}: --quantization mxfp8 requires power-of-two num_experts and "
                        "128-aligned hidden_size and moe_intermediate_size"
                    )
            unsupported = sorted(
                {
                    gpu.capability
                    for gpu in context.gpus
                    if gpu.capability is not None and gpu.capability not in _SUPPORTED_CAPABILITIES
                }
            )
            if unsupported:
                caps = ", ".join(f"sm_{maj}{min_}" for maj, min_ in unsupported)
                raise UsageError(
                    f"{context.alias}: --quantization mxfp8 requires SM120/SM121 GPUs; unsupported capability: {caps}"
                )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        base = super().adjust_weights_bytes(weights_bytes, context)
        if self.quantization == "mxfp8" and context.checkpoint is not None:
            qmap = getattr(context.checkpoint, "online_quantized_device_bytes", None) or {}
            if "mxfp8" in qmap:
                return int(qmap["mxfp8"])
        return base

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        costs = super().adjust_rank_costs(costs, context)
        hidden = int(getattr(context.checkpoint, "text_hidden", None) or _HIDDEN_SIZE)
        extra = _audio_buffer_bytes(hidden, self.max_audio_chunks, self.max_concurrency)
        return replace(costs, graph_bytes=costs.graph_bytes + extra)


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    """Prepare single-GPU LLaDA3.0-Live Thinker AUDIO_ENCODE and hybrid KDA+MLA text graphs."""
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise UsageError("LLaDA3.0-Live Thinker preparation supports one local GPU (world_size=1)")
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        device=0,
        minimum_pages=plan.minimum_pages,
    )
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    """Report realized KV pages and free device memory from ``PreparedModel.memory_report``."""
    report = prepared.memory_report
    return tuple(
        RankUsage(rank["pages"], rank["free_device_bytes"])
        for rank in report.get("ranks", (report,))
    )


RECIPE = Recipe(
    name="llada3_live",
    served_model_name="LLaDA3.0-Live",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    shard_names=_shard_names,
    # Verified against inclusionAI/LLaDA3.0-Live README.md and thinker/duplex_llada_live.py:
    # greedy decoding is default (clamped to Helios's positive floor 0.01 when temperature=0 is requested;
    # duplex speech sampling uses temperature=0.3, top_k=10, top_p=0.9, repetition_penalty=1.05).
    sampling_defaults=SamplingDefaults(
        temperature=0.3,
        top_p=0.9,
        top_k=10,
        min_p=0.0,
        repetition_penalty=1.05,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        ranges={
            "temperature": SamplingRange(0.01, 2.0),
            "top_p": SamplingRange(0.01, 1.0),
            "top_k": SamplingRange(-1, 128),
            "repetition_penalty": SamplingRange(1.0, 2.0),
        },
    ),
    checkpoints=(
        LLaDA3LiveCheckpoint(
            alias="llada3.0-live",
            repository="inclusionAI/LLaDA3.0-Live",
            revision="b7a2ee167b7ef057a8708a5daf357c5baaa76d3f",
            architecture="LLaDA3LiveForConditionalGeneration",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES_BF16,
            expansion_bytes=_ROUTER_PROMOTION_BYTES,
            online_quantized_device_bytes=MappingProxyType({"mxfp8": _DEVICE_BYTES_MXFP8}),
            text_hidden=_HIDDEN_SIZE,
        ),
    ),
    context=DEFAULT_CONTEXT,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    parameters=LLaDA3LiveParameters(
        max_concurrency=8,
        max_concurrency_limit=64,
        prefill_chunk=4096,
    ),
    ranks=_PLAIN_RANKS,
    plain_ranks=_PLAIN_RANKS,
)
