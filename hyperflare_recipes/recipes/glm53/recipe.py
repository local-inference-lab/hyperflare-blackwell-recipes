# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoint, parameters, serving range, and memory costs of the GLM 5.3 recipe."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from math import prod
import re
from pathlib import Path
from types import MappingProxyType

from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.components.steering_header import STEERING_KEY, is_schema_v3_sidecar, read_sidecar_header
from hyperflare_recipes.parameters import (
    ContextParallelParameters,
    DraftQuantizationParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)

# Each sparse-attention layer stores four latent blocks and one index block per
# 256-token page on every rank. The target has eleven such layers; learned drafts
# add the draft layer's.
_PAGE_LAYER_BYTES = 4 * 64 * 528 + 64 * 132
_TARGET_PAGE_LAYERS = 11
# Rough estimate of what a rank holds beyond stored weights, state rows, and
# pages: operator scratch, graphs, collectives, and the CUDA context. It serves
# every rank count and speculation setting.
_GRAPH_BYTES = 6656 << 20
_VOCAB_SIZE = 154_880
_HIDDEN_SIZE = 4_096


_NATIVE = re.compile(r"layers\.([0-9]+)\.([a-z_]+)\.lora_([ab])")
_PEFT = re.compile(
    r"(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?"
    r"layers\.([0-9]+)\.self_attn\.([a-z_]+)\.lora_([AB])(?:\.default)?\.weight"
)


def pop_steering_tensors(tensors):
    """Separate steering entries from the adapter's header or decoded tensors."""
    keys = [key for key in tensors if STEERING_KEY.fullmatch(key)]
    return {key: tensors.pop(key) for key in keys}


def lora_pairs(tensors):
    """Pair factors by decoder layer and projection for both planning and loading."""
    pairs = {}
    for key, tensor in tensors.items():
        match = _NATIVE.fullmatch(key) or _PEFT.fullmatch(key)
        if match is None:
            raise ValueError(f"unexpected GLM LoRA tensor key: {key!r}")
        layer, name, factor = match.groups()
        style, factors = pairs.setdefault((int(layer), name), (factor.isupper(), {}))
        if style != factor.isupper():
            raise ValueError(f"mixed native and PEFT LoRA keys for layer {layer} {name}")
        if factor.lower() in factors:
            raise ValueError(f"duplicate GLM LoRA factor: {key}")
        factors[factor.lower()] = tensor
    if not pairs:
        raise ValueError("GLM schema v3 requires attention LoRA factors")
    for (index, name), (_, factors) in sorted(pairs.items()):
        if len(factors) != 2:
            raise ValueError(f"layer {index} {name} requires both LoRA factors")
        yield index, name, factors["a"], factors["b"]


def head_factor(name: str) -> str | None:
    if name == "kv_a_proj_with_mqa":
        return None
    return "a" if name == "o_proj" else "b"


def _nvfp4_draft_head_bytes(world_size: int) -> int:
    """Per-rank persistent NVFP4 vocabulary head bytes (4-bit values, 128-padded swizzled E4M3 scales, FP32 gain)."""
    local_rows = -(-_VOCAB_SIZE // world_size)
    local_rows = (local_rows + 63) // 64 * 64
    padded_rows = (local_rows + 127) // 128 * 128
    return local_rows * (_HIDDEN_SIZE // 2) + padded_rows * (_HIDDEN_SIZE // 16) + 4


def _costs(state_row_bytes, graph_bytes, *, ranks, speculating):
    layers = _TARGET_PAGE_LAYERS + int(speculating)
    # Decode context parallelism shards each page's latent records over the ranks.
    return RankCosts(state_row_bytes, layers * _PAGE_LAYER_BYTES, graph_bytes,
                     page_tokens=256 * ranks)


@dataclass(frozen=True)
class Glm53Parameters(RecipeParameters):
    """Preparation parameters for GLM-5.3 Flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    context_parallel: ContextParallelParameters = ContextParallelParameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4",),
        draft_head_help_extra="adds ~340 MiB / world_size per rank on MXFP8-head checkpoints (~170 MiB/rank at TP2)",
    )
    tiered_moe_offload: TieredMoeOffloadParameters = TieredMoeOffloadParameters(
        offloaded_expert_bytes=171_231_969_280,
        default_predictor_model="glm53",
    )
    row_shard_prefill: bool = param(
        False,
        flag="--row-shard-prefill",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="full-row all-reduce",
        help="reduce eligible prefill branch outputs into one contiguous row shard per rank,"
             " run row-local residual mixing on that shard, and gather normalized branch inputs back to full rows",
        status_label=lambda v: "row-sharded prefill" if v else None,
    )
    row_shard_attention: bool = param(
        False,
        flag="--row-shard-attention",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="also run eligible prefill attention layers on each rank's row shard by gathering"
             " sharded attention weights on the fly with sequence-parallel KDA/MLA; requires --row-shard-prefill",
        status_label=lambda v: "row-sharded attention" if v else None,
    )
    draft_projection_quantization: str | None = param(
        None,
        flag="--draft-projection-quantization",
        choices=("nvfp4",),
        group="advanced options",
        scope=ParameterScope.DRAFT_WEIGHT,
        manifest_key="speculation.draft_projection_quantization",
        dict_key="draft_projection_quantization",
        requires_speculation=True,
        default_label="checkpoint precision",
        help="quantize MTP draft-only eh_proj and layer-45 attention o_proj to NVFP4 while keeping target"
             " verification exact (replaces source draft weights; ~61 MiB/rank less resident weight memory at TP2)",
        status_label=lambda v: f"draft projections {v.upper()}" if v else None,
        in_dict=False,
    )
    vocabulary_parallel_sampling: bool = param(
        False,
        flag="--vocabulary-parallel-sampling",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        manifest_key="speculation.vocabulary_parallel_sampling",
        requires_speculation=True,
        default_label="full-vocabulary sampling",
        help="prepare vocabulary-sharded MTP proposals and filtered block rejection sampling on single-host SM120 TP2/TP4",
        status_label=lambda v: "vocabulary-parallel block sampling" if v else None,
        in_dict=False,
    )
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a steering safetensors sidecar; v2 supports rank 1..3 orthonormal directions, scalar or vector"
             " strength, optional post_o_proj read_basis or required pre_o_proj read_basis; v3 adds rank 1..32"
             " attention LoRA alone or with steering. Both use core_parameters.steering_scale in [0, 1]."
             " Neither pre_o_proj nor v3 is qualified for serving",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    # Recipe capability constraints (never CLI flags or manifest entries).
    vocabulary_parallel_world_sizes: tuple[int, ...] = (2, 4)
    row_shard_prefill_world_sizes: tuple[int, ...] = (2, 4)

    def __post_init__(self):
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if self.draft_projection_quantization not in (None, "nvfp4"):
            raise ValueError("draft_projection_quantization must be None or 'nvfp4'")
        if type(self.vocabulary_parallel_sampling) is not bool:
            raise TypeError("vocabulary_parallel_sampling must be a boolean")
        if self.steering_sidecar is not None and (
            not isinstance(self.steering_sidecar, str) or not self.steering_sidecar.strip()
        ):
            raise ValueError("steering_sidecar must be None or a non-empty path string")

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.vocabulary_parallel_sampling:
            sizes = tuple(size for size in sizes if size in self.vocabulary_parallel_world_sizes)
        if self.row_shard_prefill:
            sizes = tuple(size for size in sizes if size in self.row_shard_prefill_world_sizes)
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.draft_projection_quantization is not None:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("draft projection quantization requires positive learned draft depth")
        if self.vocabulary_parallel_sampling:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("vocabulary-parallel sampling requires positive learned draft depth")
            if context.world_size is not None and context.world_size not in self.vocabulary_parallel_world_sizes:
                supported = " or ".join(map(str, self.vocabulary_parallel_world_sizes))
                raise UsageError(
                    f"--vocabulary-parallel-sampling is not supported at TP{context.world_size} for {context.alias};"
                    f" select {supported} GPUs"
                )
            if context.gpus and not all(gpu.capability == (12, 0) for gpu in context.gpus):
                raise UsageError("--vocabulary-parallel-sampling on GLM-5.3 currently requires SM120 GPUs")
            hosts = {getattr(gpu, "host", None) for gpu in context.gpus if getattr(gpu, "host", None) is not None}
            if len(hosts) > 1:
                raise UsageError("--vocabulary-parallel-sampling on GLM-5.3 currently requires a single host")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise UsageError("--row-shard-attention requires --row-shard-prefill")
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
        if self.row_shard_prefill:
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--row-shard-prefill requires tensor parallelism")
                if context.world_size not in self.row_shard_prefill_world_sizes:
                    supported = ", ".join(map(str, self.row_shard_prefill_world_sizes))
                    raise UsageError(
                        f"--row-shard-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")

    def _inspect_attention_lora_sidecar(self, *, world_size: int | None = None,
                                        with_digest: bool = False) -> tuple[int, str | None]:
        if self.steering_sidecar is None:
            return 0, None
        path = Path(self.steering_sidecar).expanduser()
        try:
            if not path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {path}")
            with path.open("rb") as stream:
                metadata, tensors = read_sidecar_header(stream)
                if not is_schema_v3_sidecar(metadata, tensors):
                    return 0, None
                total = 0
                sharded = world_size is not None and world_size > 1
                for key, entry in pop_steering_tensors(tensors).items():
                    # Scalar strength is a Python constant. Vector strengths and both bases are FP32.
                    if entry["shape"]:
                        nbytes = 4 * prod(entry["shape"])
                        total += nbytes
                        if sharded and key.endswith(".read_basis") and metadata.get("read_site") == "pre_o_proj":
                            total += nbytes // world_size
                for _, name, a, b in lora_pairs(tensors):
                    for factor, entry in (("a", a), ("b", b)):
                        if entry["dtype"] not in ("F32", "F16", "BF16"):
                            raise ValueError("LoRA factors must be FP32, FP16 or BF16")
                        nbytes = 2 * prod(entry["shape"])
                        total += nbytes
                        if sharded and factor == head_factor(name):
                            total += nbytes // world_size
                digest = None
                if with_digest:
                    stream.seek(0)
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                return total, digest
        except (OSError, ValueError) as exc:
            raise UsageError(f"cannot read --steering-sidecar {path}: {exc}") from exc

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if context.world_size is not None and context.world_size > 1:
            # The base estimate divides one BF16 token embedding across ranks, but each rank loads it whole.
            embedding_bytes = _VOCAB_SIZE * _HIDDEN_SIZE * 2
            weights_bytes += embedding_bytes - embedding_bytes // context.world_size
        if (
            self.draft_quantization.draft_head_quantization == "nvfp4"
            and self.speculation is not None
            and self.speculation.draft_tokens > 0
            and context.checkpoint is not None
            and context.checkpoint.expansion_bytes == 0
            and context.world_size is not None
        ):
            weights_bytes += _nvfp4_draft_head_bytes(context.world_size)
        factor_bytes, _ = self._inspect_attention_lora_sidecar(world_size=context.world_size)
        return weights_bytes + factor_bytes

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        _, digest = self._inspect_attention_lora_sidecar(with_digest=True)
        if digest is not None:
            entries.append(("glm53.attention_lora_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest))
        if self.speculation is None:
            entries = [item for item in entries if item[0] != "speculation.draft_projection_quantization"]
        if self.speculation is None or not self.vocabulary_parallel_sampling:
            entries = [item for item in entries if item[0] != "speculation.vocabulary_parallel_sampling"]
        return entries

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        args = super().reproduction_args(context)
        if self.speculation is None or self.speculation.draft_tokens < 1:
            filtered: list[str] = []
            skip_next = False
            for arg in args:
                if skip_next:
                    skip_next = False
                    continue
                if arg == "--draft-projection-quantization":
                    skip_next = True
                    continue
                if arg == "--vocabulary-parallel-sampling":
                    continue
                filtered.append(arg)
            return filtered
        return args

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        result = super().to_dict(context)
        if (
            self.speculation is not None
            and self.draft_projection_quantization is not None
            and isinstance(result.get("speculation"), dict)
        ):
            result["speculation"] = {
                **result["speculation"],
                "draft_projection_quantization": self.draft_projection_quantization,
            }
        if (
            self.speculation is not None
            and self.vocabulary_parallel_sampling
            and isinstance(result.get("speculation"), dict)
        ):
            result["speculation"] = {
                **result["speculation"],
                "vocabulary_parallel_sampling": True,
            }
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    """Prepare the plan's catalog and speculation settings on process-local GPUs 0 through N-1.

    With `ranks`, rank zero's multi-host rendezvous, each rank uses its own host's GPU 0.
    KV pages fill the free memory measured after graph capture, not the plan's estimate.
    """
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank
    from .frontend import chat_template_asset

    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        resolved_offload = TieredMoeAttachment.resolve_parameters(
            plan.parameters.tiered_moe_offload,
            model_tag="glm53",
            hub_cache=plan.hub_cache,
            world_size=plan.world_size,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        # SM103 runs routed experts through trtllm-gen with NVFP4 activations at every size.
        expert_activation="a4" if any(gpu.capability == (10, 3) for gpu in plan.gpus) else "a16",
        # Expanded scales take 2 x 288 x 4096 x 2048 / 16 bytes per routed layer over the ranks: about
        # 4.9 GB per rank at TP4 and 9.7 GB at TP2. On SM121 (GB10), keeping inline CSF scales avoids
        # the 4.9 GB footprint and speeds up higher-concurrency decode (C>=8), trading ~1 ms at 1x4/2x4
        # and ~1-2% prefill throughput.
        expand_expert_scales=(
            (plan.world_size >= 4 and not any(gpu.capability == (12, 1) for gpu in plan.gpus))
            or plan.parameters.tiered_moe_offload.uses_shared_extents
        ),
    )
    # A refusal or a failed template download is reported here, before any rank starts, so that its guidance
    # reaches the command line at every rank count; a rank that fails during preparation prints a traceback.
    if plan.speculation is not None and any(gpu.capability == (10, 3) for gpu in plan.gpus):
        from ignition.preparation.quantization import quantized_layers
        from .weights import require_draft_experts_supported

        require_draft_experts_supported(
            quantized_layers(json.loads((Path(snapshot) / "config.json").read_text())), sm103=True,
        )
    config = replace(config, chat_template=chat_template_asset(Path(snapshot).resolve(), cache_dir=plan.hub_cache))
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="glm53",
    served_model_name="GLM-5.3-Flash",
    prepare=prepare,
    usage=usage,
    # Bounds span HLE, BabyVision, and coding presets: https://huggingface.co/zai-org/GLM-5.3-Flash#footnotes.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=-1,
        ranges={"temperature": SamplingRange(.95, 1.), "top_p": SamplingRange(.95, 1.)},
    ),
    checkpoints=(
        Checkpoint(
            alias="glm-5.3-flash", repository="nvidia/GLM-5.3-Flash-FP4-Local",
            revision="76348ddb2be2e35e39ecfc00e75dc07703f4f3d5", architecture="Glm5NextForConditionalGeneration",
            stored_bytes=177_421_592_008,
            # Language model, draft layer, output head, and replicated vision tower.
            device_bytes=177_421_592_008,
            # Decoder layer 45, the MTP module.
            draft_bytes=4_301_658_112,
        ),
        Checkpoint(
            alias="glm-5.3-flash-nvfp4", repository="local-inference-lab/GLM-5.3-Flash-NVFP4",
            revision="378ca54585c46542bad1f3cb3ed0d73ae51cdb62", architecture="Glm5NextForConditionalGeneration",
            stored_bytes=198_042_331_512, device_bytes=198_042_331_512,
            draft_bytes=7_843_920_512,
            # The draft layer proposes with an NVFP4 copy of the BF16 vocabulary head, made at load: for the
            # 154,880 x 4096 head, 4-bit values, one E4M3 scale per 16 values with each TP4 shard's rows padded
            # to 128 for the swizzle, and an FP32 gain per shard, summed over four shards. Weights estimates add
            # it without speculation too, which overstates them by 89 MB per rank at TP4 with --no-mtp.
            expansion_bytes=356_909_072,
        ),
    ),
    context=1048576,
    page_tokens=256,
    parameters=Glm53Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=128),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=4,
    image_bytes=32 << 20,
    # b12x retains activation scales for A4 prefill launches in W4A16 expert paths when set.
    b12x_environment=MappingProxyType({"B12X_W4A16_A4_PREFILL": "1"}),
    ranks=MappingProxyType({
        # DGX Station can hold GLM on one GPU; TP1 must remain a supported rank count.
        # One rank holds every head: twice TP2's recurrent rows less the replicated part.
        1: _costs(161_267_200, _GRAPH_BYTES, ranks=1, speculating=True),
        2: _costs(81_608_192, _GRAPH_BYTES, ranks=2, speculating=True),
        4: _costs(41_778_688, _GRAPH_BYTES, ranks=4, speculating=True),
    }),
    plain_ranks=MappingProxyType({
        1: _costs(149_230_592, _GRAPH_BYTES, ranks=1, speculating=False),
        2: _costs(75_420_672, _GRAPH_BYTES, ranks=2, speculating=False),
        4: _costs(38_515_712, _GRAPH_BYTES, ranks=4, speculating=False),
    }),
)
