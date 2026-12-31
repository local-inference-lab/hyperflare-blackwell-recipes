# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Voxtral Mini 3B and Small 24B Flare recipe declarations (torch-free)."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.components.capacity import request_capacity
from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    UsageError,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    KvCacheDtypeParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
)

from .config import (
    AUDIO_TOKENS_PER_CHUNK,
    DEFAULT_CONTEXT,
    DEFAULT_MAX_AUDIO_CHUNKS,
    MAX_MAX_AUDIO_CHUNKS,
    MIN_MAX_AUDIO_CHUNKS,
    PAGE_TOKENS,
    VoxtralConfig,
    audio_max_tokens,
    audio_tower_bytes,
    audio_upload_bytes,
    online_mxfp8_device_bytes,
    online_mxfp8_device_bytes_for_geometry,
)

_MINI_HIDDEN = 3_072
_MINI_INTERMEDIATE = 8_192
_MINI_LAYERS = 30
_SMALL_HIDDEN = 5_120
_SMALL_INTERMEDIATE = 32_768
_SMALL_LAYERS = 40
_DEFAULT_NUM_HEADS = 32
_DEFAULT_NUM_KV_HEADS = 8
_DEFAULT_HEAD_DIM = 128
_DEFAULT_Q_DIM = _DEFAULT_NUM_HEADS * _DEFAULT_HEAD_DIM
_DEFAULT_VOCAB_SIZE = 131_072
_GRAPH_BYTES = 2 << 30

_CHECKPOINT_SUPPORTS_ONLINE_QUANTIZED_BYTES = any(
    item.name == "online_quantized_device_bytes" for item in fields(Checkpoint)
)


def _online_mxfp8_kwargs(quantized_device_bytes: int | None) -> dict[str, Any]:
    if not _CHECKPOINT_SUPPORTS_ONLINE_QUANTIZED_BYTES:
        return {}
    if quantized_device_bytes is None:
        return {"online_quantized_device_bytes": MappingProxyType({})}
    return {"online_quantized_device_bytes": MappingProxyType({"all": quantized_device_bytes})}

# Exact FP8 E4M3 paged KV and continuation row bytes (StateLayout 256-byte aligned).
# Mini 3B: 30 layers, 8 KV heads, head_dim=128, tail = align256(3072*2) + 256 = 6,400 B.
_MINI_RANKS = MappingProxyType(
    {
        1: RankCosts(7_870_720, 7_864_320, _GRAPH_BYTES),
        2: RankCosts(3_938_560, 3_932_160, _GRAPH_BYTES),
        4: RankCosts(1_972_480, 1_966_080, _GRAPH_BYTES),
    }
)
# Small 24B: 40 layers, 8 KV heads, head_dim=128, tail = align256(5120*2) + 256 = 10,496 B.
_SMALL_RANKS = MappingProxyType(
    {
        1: RankCosts(10_496_256, 10_485_760, _GRAPH_BYTES),
        2: RankCosts(5_253_376, 5_242_880, _GRAPH_BYTES),
        4: RankCosts(2_631_936, 2_621_440, _GRAPH_BYTES),
    }
)


@dataclass(frozen=True)
class VoxtralCheckpoint(Checkpoint):
    """Voxtral checkpoint carrying its text geometry for pickle-safe audio and TP weight planning."""

    text_hidden: int = _MINI_HIDDEN
    vocab_size: int = _DEFAULT_VOCAB_SIZE
    q_dim: int = _DEFAULT_Q_DIM
    intermediate_size: int = _MINI_INTERMEDIATE


def _checkpoint_text_hidden(checkpoint: Any) -> int:
    hidden = getattr(checkpoint, "text_hidden", None)
    return int(hidden) if type(hidden) is int and hidden > 0 else _MINI_HIDDEN


def _checkpoint_vocab_size(checkpoint: Any) -> int:
    vocab = getattr(checkpoint, "vocab_size", None)
    return int(vocab) if type(vocab) is int and vocab > 0 else _DEFAULT_VOCAB_SIZE


def _checkpoint_q_dim(checkpoint: Any) -> int:
    q_dim = getattr(checkpoint, "q_dim", None)
    return int(q_dim) if type(q_dim) is int and q_dim > 0 else _DEFAULT_Q_DIM


def _checkpoint_intermediate_size(checkpoint: Any) -> int:
    inter = getattr(checkpoint, "intermediate_size", None)
    return int(inter) if type(inter) is int and inter > 0 else _MINI_INTERMEDIATE


def _online_mxfp8_cols_valid(checkpoint: Any, world_size: int) -> bool:
    hidden = _checkpoint_text_hidden(checkpoint)
    q_dim = _checkpoint_q_dim(checkpoint)
    intermediate = _checkpoint_intermediate_size(checkpoint)
    return (
        hidden % 32 == 0
        and q_dim % world_size == 0
        and (q_dim // world_size) % 32 == 0
        and intermediate % world_size == 0
        and (intermediate // world_size) % 32 == 0
    )


def _voxtral_bf16_rank_costs(costs: RankCosts, context: ParameterContext) -> tuple[int, int]:
    """Compute exact BF16 continuation row and KV page byte costs from FP8 costs.

    Every Voxtral continuation row stores ``page_bytes`` of partial KV pages plus a
    KV-dtype-independent tail (``last_hidden`` + ``consumed_tokens``), so switching
    from 1-byte FP8 KV to 2-byte BF16 KV adds exactly ``page_bytes`` to both fields.
    """
    if (
        type(costs.state_row_bytes) is not int
        or type(costs.page_bytes) is not int
        or costs.state_row_bytes <= 0
        or costs.page_bytes <= 0
    ):
        raise UsageError(
            f"--kv-cache-dtype bf16 requires positive FP8 rank costs for {context.alias} "
            f"(state_row_bytes={costs.state_row_bytes}, page_bytes={costs.page_bytes})"
        )
    return costs.state_row_bytes + costs.page_bytes, costs.page_bytes * 2


def _align256(value: int) -> int:
    return (value + 255) // 256 * 256


def _ranks_for_config(config: VoxtralConfig) -> dict[int, RankCosts]:
    """Build exact FP8 per-rank continuation and KV page costs from a validated VoxtralConfig."""
    from hyperflare_recipes.components.parallel import TensorParallelShard

    tail = _align256(config.hidden * 2) + 256
    ranks: dict[int, RankCosts] = {}
    for world_size in (1, 2, 4):
        shard = TensorParallelShard(0, world_size)
        try:
            config.validate_shard(shard)
        except ValueError:
            continue
        pbytes = config.num_layers * 2 * PAGE_TOKENS * config.local_kv_heads(shard) * config.head_dim
        ranks[world_size] = RankCosts(pbytes + tail, pbytes, _GRAPH_BYTES)
    if not ranks:
        raise UsageError("Voxtral checkpoint does not support tensor-parallel world_size in (1, 2, 4)")
    return ranks


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Validate local or replacement Voxtral checkpoints and resolve exact RankCosts and device bytes."""
    raw = json.loads((metadata / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw.get("text_config"), dict):
        from .config import validate_modeling_overrides

        try:
            validate_modeling_overrides(raw)
        except ValueError as exc:
            raise UsageError(str(exc)) from exc
        return None
    try:
        config = VoxtralConfig.from_dict(raw)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    ranks = _ranks_for_config(config)
    effective_context = (min(config.max_position_embeddings, RECIPE.context) // PAGE_TOKENS) * PAGE_TOKENS
    if effective_context < PAGE_TOKENS:
        raise UsageError(f"Voxtral max_position_embeddings must be at least {PAGE_TOKENS}")
    context = None if effective_context == RECIPE.context else effective_context
    replicated_bytes = audio_tower_bytes(config.hidden)
    device_bytes = (
        replacement.stored_bytes - replicated_bytes
        if replacement.stored_bytes > replicated_bytes
        else replacement.device_bytes
    )
    online_quant_kwargs = _online_mxfp8_kwargs(online_mxfp8_device_bytes(config, device_bytes))
    q_dim = config.num_heads * config.head_dim
    if isinstance(replacement, VoxtralCheckpoint):
        updated = replace(
            replacement,
            device_bytes=device_bytes,
            ranks=ranks,
            plain_ranks=ranks,
            context=context,
            text_hidden=config.hidden,
            vocab_size=config.vocabulary,
            q_dim=q_dim,
            intermediate_size=config.intermediate,
            **online_quant_kwargs,
        )
    else:
        base_kwargs = {f.name: getattr(replacement, f.name) for f in fields(Checkpoint)}
        base_kwargs.update(
            device_bytes=device_bytes,
            ranks=ranks,
            plain_ranks=ranks,
            context=context,
            text_hidden=config.hidden,
            vocab_size=config.vocabulary,
            q_dim=q_dim,
            intermediate_size=config.intermediate,
            **online_quant_kwargs,
        )
        updated = VoxtralCheckpoint(**base_kwargs)
    return None if updated == replacement else updated


def _audio_resident_bytes(hidden: int, max_chunks: int, max_concurrency: int) -> int:
    """Return total replicated per-rank resident bytes for audio weights, upload buffer, and feature arena."""
    slots = request_capacity(max_concurrency)
    arena_bytes = slots * audio_max_tokens(max_chunks) * hidden * 2
    return audio_tower_bytes(hidden) + audio_upload_bytes(max_chunks) + arena_bytes


@dataclass(frozen=True)
class VoxtralParameters(RecipeParameters):
    """Preparation parameters for Voxtral checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters()
    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(
        supported_dtypes=("fp8", "bf16"),
        bf16_rank_costs_fn=_voxtral_bf16_rank_costs,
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
        default_label="2 (60 s / 750 tokens)",
        help="maximum 30-second audio chunks accepted per request (1..60; each chunk adds 480,000 samples / 375 tokens)",
        status_label=lambda v: f"{v}x30s audio" if v != DEFAULT_MAX_AUDIO_CHUNKS else None,
    )

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.online_mxfp8.enabled and context.checkpoint is not None:
            sizes = tuple(size for size in sizes if _online_mxfp8_cols_valid(context.checkpoint, size))
        return sizes

    def validate(self, context: ParameterContext) -> None:
        if self.speculation is not None:
            raise UsageError(f"{context.alias}: speculative decoding is not supported")
        super().validate(context)
        if self.online_mxfp8.enabled and context.checkpoint is not None:
            world_size = 1 if context.world_size is None else int(context.world_size)
            hidden = _checkpoint_text_hidden(context.checkpoint)
            q_dim = _checkpoint_q_dim(context.checkpoint)
            intermediate = _checkpoint_intermediate_size(context.checkpoint)
            if hidden % 32 != 0:
                raise UsageError(
                    f"{context.alias}: --online-mxfp8 requires hidden_size divisible by 32, got {hidden}"
                )
            if q_dim % world_size != 0 or (q_dim // world_size) % 32 != 0:
                raise UsageError(
                    f"{context.alias}: --online-mxfp8 at TP{world_size} requires local attention input width "
                    f"(q_dim={q_dim} / {world_size}) divisible by 32"
                )
            if intermediate % world_size != 0 or (intermediate // world_size) % 32 != 0:
                raise UsageError(
                    f"{context.alias}: --online-mxfp8 at TP{world_size} requires local MLP intermediate width "
                    f"(intermediate_size={intermediate} / {world_size}) divisible by 32"
                )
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

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if context.world_size is not None and context.world_size > 1:
            # The base estimate divides one BF16 token embedding across ranks, but each rank loads it whole.
            embedding_bytes = (
                _checkpoint_vocab_size(context.checkpoint)
                * _checkpoint_text_hidden(context.checkpoint)
                * 2
            )
            weights_bytes += embedding_bytes - embedding_bytes // context.world_size
        return weights_bytes

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        costs = super().adjust_rank_costs(costs, context)
        hidden = _checkpoint_text_hidden(context.checkpoint)
        extra = _audio_resident_bytes(hidden, self.max_audio_chunks, self.max_concurrency)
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
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="voxtral",
    served_model_name="Voxtral",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    # Voxtral model cards (https://huggingface.co/mistralai/Voxtral-Mini-3B-2507 and
    # https://huggingface.co/mistralai/Voxtral-Small-24B-2507): temperature=0.2, top_p=0.95
    # for chat/audio understanding and temperature=0.0 for transcription (clamped to the
    # positive floor 0.01 because Helios requires strictly positive temperatures).
    sampling_defaults=SamplingDefaults(
        temperature=0.2,
        top_p=0.95,
        top_k=-1,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        ranges={"temperature": SamplingRange(0.01, 0.2)},
    ),
    checkpoints=(
        VoxtralCheckpoint(
            alias="voxtral-mini-3b-2507",
            repository="mistralai/Voxtral-Mini-3B-2507",
            revision="3060fe34b35ba5d44202ce9ff3c097642914f8f3",
            architecture="VoxtralForConditionalGeneration",
            stored_bytes=9_356_382_208,
            device_bytes=9_356_382_208 - audio_tower_bytes(_MINI_HIDDEN),
            **_online_mxfp8_kwargs(
                online_mxfp8_device_bytes_for_geometry(
                    num_layers=_MINI_LAYERS,
                    hidden=_MINI_HIDDEN,
                    intermediate=_MINI_INTERMEDIATE,
                    num_heads=_DEFAULT_NUM_HEADS,
                    num_kv_heads=_DEFAULT_NUM_KV_HEADS,
                    head_dim=_DEFAULT_HEAD_DIM,
                    base_device_bytes=9_356_382_208 - audio_tower_bytes(_MINI_HIDDEN),
                )
            ),
            ranks=_MINI_RANKS,
            plain_ranks=_MINI_RANKS,
            text_hidden=_MINI_HIDDEN,
            vocab_size=_DEFAULT_VOCAB_SIZE,
            q_dim=_DEFAULT_Q_DIM,
            intermediate_size=_MINI_INTERMEDIATE,
        ),
        VoxtralCheckpoint(
            alias="voxtral-small-24b-2507",
            repository="mistralai/Voxtral-Small-24B-2507",
            revision="da5b42409f279fdd92febee0511a6c32828569c1",
            architecture="VoxtralForConditionalGeneration",
            stored_bytes=48_527_441_920,
            device_bytes=48_527_441_920 - audio_tower_bytes(_SMALL_HIDDEN),
            **_online_mxfp8_kwargs(
                online_mxfp8_device_bytes_for_geometry(
                    num_layers=_SMALL_LAYERS,
                    hidden=_SMALL_HIDDEN,
                    intermediate=_SMALL_INTERMEDIATE,
                    num_heads=_DEFAULT_NUM_HEADS,
                    num_kv_heads=_DEFAULT_NUM_KV_HEADS,
                    head_dim=_DEFAULT_HEAD_DIM,
                    base_device_bytes=48_527_441_920 - audio_tower_bytes(_SMALL_HIDDEN),
                )
            ),
            ranks=_SMALL_RANKS,
            plain_ranks=_SMALL_RANKS,
            text_hidden=_SMALL_HIDDEN,
            vocab_size=_DEFAULT_VOCAB_SIZE,
            q_dim=_DEFAULT_Q_DIM,
            intermediate_size=_SMALL_INTERMEDIATE,
        ),
    ),
    context=DEFAULT_CONTEXT,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    parameters=VoxtralParameters(
        max_concurrency=8,
        max_concurrency_limit=64,
        prefill_chunk=4096,
    ),
    ranks=_MINI_RANKS,
    plain_ranks=_MINI_RANKS,
)
