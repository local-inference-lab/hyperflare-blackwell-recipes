# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3 MXFP4-CSF preparation capacities, parameters, and serving defaults."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    BpeShadowGuardParameters,
    ContextParallelParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)


@dataclass(frozen=True)
class ThinkCloseGuardParameters(ParameterGroup):
    """Opt-in XTML reasoning-section premature close-token guard for Kimi K3 and K3.1."""

    default_group: ClassVar[str | None] = "advanced options"

    enabled: bool = param(
        False,
        flag="--think-close-guard",
        manifest_key="think_close_guard",
        dict_key="think_close_guard",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="off",
        help="suppress premature mid-sentence <|close|> emission inside XTML reasoning blocks"
             " after a minimum reasoning token count or mid-UTF-8 character boundary",
    )
    min_tokens: int | None = param(
        None,
        flag="--think-close-min-tokens",
        metavar="N",
        value_type=int,
        manifest_key="think_close_min_tokens",
        dict_key="think_close_min_tokens",
        scope=ParameterScope.DEPLOYMENT,
        default_label="192",
        help="minimum reasoning tokens before applying the think-close guard (1..511;"
             " requires --think-close-guard)",
    )
    penalty: float | None = param(
        None,
        flag="--think-close-penalty",
        metavar="DELTA",
        value_type=float,
        manifest_key="think_close_penalty",
        dict_key="think_close_penalty",
        scope=ParameterScope.DEPLOYMENT,
        default_label="-10.0",
        help="negative FP32 logit delta added to <|close|> when the think-close guard is active"
             " ([-100.0, 0.0); requires --think-close-guard)",
    )
    default_min_tokens: int = 192
    default_penalty: float = -10.0
    state_row_bytes: int = 256

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise TypeError("think_close_guard.enabled must be a boolean")
        if type(self.default_min_tokens) is not int or not (1 <= self.default_min_tokens <= 511):
            raise ValueError("default_min_tokens must be an integer in [1, 511]")
        if (
            type(self.default_penalty) is bool
            or not isinstance(self.default_penalty, (int, float))
            or not math.isfinite(float(self.default_penalty))
            or float(self.default_penalty) >= 0.0
            or float(self.default_penalty) < -100.0
        ):
            raise ValueError("default_penalty must be finite in [-100.0, 0.0)")
        if type(self.state_row_bytes) is not int or self.state_row_bytes <= 0 or self.state_row_bytes % 256:
            raise ValueError("state_row_bytes must be a positive 256-aligned integer")

    @property
    def effective_min_tokens(self) -> int:
        return self.default_min_tokens if self.min_tokens is None else self.min_tokens

    @property
    def effective_penalty(self) -> float:
        return float(self.default_penalty if self.penalty is None else self.penalty)

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.min_tokens is not None and not self.enabled:
            raise UsageError("--think-close-min-tokens requires --think-close-guard")
        if self.penalty is not None and not self.enabled:
            raise UsageError("--think-close-penalty requires --think-close-guard")
        if not self.enabled:
            return
        min_tok = self.effective_min_tokens
        if type(min_tok) is not int or not (1 <= min_tok <= 511):
            raise UsageError(f"--think-close-min-tokens must be an integer in [1, 511], got {min_tok!r}")
        pen = self.effective_penalty
        if not math.isfinite(pen) or pen >= 0.0 or pen < -100.0:
            raise UsageError(f"--think-close-penalty must be finite in [-100.0, 0.0), got {pen!r}")

    def adjust_rank_costs(self, costs: Any, context: ParameterContext) -> Any:
        costs = super().adjust_rank_costs(costs, context)
        if not self.enabled:
            return costs
        return replace(costs, state_row_bytes=costs.state_row_bytes + self.state_row_bytes)

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        if not self.enabled:
            return []
        return [
            ("think_close_guard", ParameterScope.TARGET_WEIGHT, True),
            ("think_close_min_tokens", ParameterScope.DEPLOYMENT, int(self.effective_min_tokens)),
            ("think_close_penalty", ParameterScope.DEPLOYMENT, float(self.effective_penalty)),
        ]

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not self.enabled:
            return []
        args = ["--think-close-guard"]
        if self.min_tokens is not None and self.min_tokens != self.default_min_tokens:
            args.extend(["--think-close-min-tokens", str(self.min_tokens)])
        if self.penalty is not None and float(self.penalty) != float(self.default_penalty):
            args.extend(["--think-close-penalty", f"{float(self.penalty):g}"])
        return args


@dataclass(frozen=True)
class Kimi3Parameters(RecipeParameters):
    """Preparation parameters for Kimi K3."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    context_parallel: ContextParallelParameters = ContextParallelParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(
        encoding="csf", implicit_default=True,
    )
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        default_scope="all",
        supported_scopes=("all", "kda-input", "kda-all"),
    )
    tiered_moe_offload: TieredMoeOffloadParameters = TieredMoeOffloadParameters(
        # Native uncompressed routed experts included in Kimi K3 / K3.1 device_bytes
        # (92 MoE layers x 896 latent MXFP4 experts; offloaded and shared slabs bypass CSF).
        offloaded_expert_bytes=1_446_106_255_360,
    )
    bpe_shadow_guard: BpeShadowGuardParameters = BpeShadowGuardParameters()
    think_close_guard: ThinkCloseGuardParameters = ThinkCloseGuardParameters()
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
    # Recipe capability constraint (never a CLI flag or manifest entry).
    row_shard_prefill_world_sizes: tuple[int, ...] = (16,)

    def __post_init__(self):
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")

    def _effective_parameters(self) -> Kimi3Parameters:
        if self.tiered_moe_offload.uses_shared_extents and self.expert_scale_compression.encoding is not None:
            # Offloaded and shared-slab routed experts always store native uncompressed scales.
            return replace(self, expert_scale_compression=ExpertScaleCompressionParameters(encoding=None))
        return self

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        effective = self._effective_parameters()
        if effective is not self:
            weights_bytes = RecipeParameters.adjust_weights_bytes(
                effective, weights_bytes, replace(context, root=effective),
            )
        else:
            weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if not self.online_mxfp8.enabled or context.checkpoint is None or context.world_size is None:
            return weights_bytes
        savings = _exl3_scope_savings_for(context.checkpoint)
        if not savings:
            return weights_bytes
        total_saving = savings.get(self.online_mxfp8.effective_scope, 0)
        if total_saving > 0:
            weights_bytes = max(0, weights_bytes - total_saving // context.world_size)
        return weights_bytes

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.row_shard_prefill:
            sizes = tuple(size for size in sizes if size in self.row_shard_prefill_world_sizes)
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if (
            self.tiered_moe_offload.uses_shared_extents
            and self.expert_scale_compression.encoding is not None
            and not self.expert_scale_compression.is_implicit_default(context)
        ):
            raise UsageError("--expert-scale-compression cannot accompany tiered MoE offload")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill:
            raise UsageError("--enable-offload cannot accompany --row-shard-prefill")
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

    def manifest_parameters(self, context: ParameterContext):
        effective = self._effective_parameters()
        if effective is not self:
            return RecipeParameters.manifest_parameters(effective, replace(context, root=effective))
        return super().manifest_parameters(context)

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        effective = self._effective_parameters()
        if effective is not self:
            return RecipeParameters.reproduction_args(effective, replace(context, root=effective))
        return super().reproduction_args(context)

    def to_dict(self, context: ParameterContext | None = None) -> dict:
        effective = self._effective_parameters()
        if effective is not self:
            ctx = None if context is None else replace(context, root=effective)
            return RecipeParameters.to_dict(effective, ctx)
        return super().to_dict(context)

    def status_parts(self, context: ParameterContext) -> list[str]:
        effective = self._effective_parameters()
        if effective is not self:
            return RecipeParameters.status_parts(effective, replace(context, root=effective))
        return super().status_parts(context)


def _checkpoint_config(metadata: Path) -> dict:
    config_path = metadata / "config.json"
    if not config_path.is_file():
        return {}
    raw = json.loads(config_path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("checkpoint configuration must be an object")
    return raw


def _exl3_quantization(raw: dict) -> dict | None:
    text = raw.get("text_config", {})
    if not isinstance(text, dict):
        raise ValueError("Kimi text_config must be an object")
    quant = text.get("quantization_config", {})
    if not isinstance(quant, dict):
        raise ValueError("Kimi quantization_config must be an object")
    if quant.get("quant_method") != "exl3":
        return None
    if not isinstance(quant.get("exl3"), dict) or quant["exl3"].get("manifest") != "exl3-manifest.json":
        raise ValueError("EXL3 requires exl3-manifest.json")
    return quant


def _exl3_files(metadata: Path, quant: dict) -> tuple[str, ...]:
    manifest_name = quant["exl3"]["manifest"]
    manifest = json.loads((metadata / manifest_name).read_text())
    if (not isinstance(manifest, dict) or manifest.get("schema") != "exl3-v1"
            or manifest.get("kind") != "exl3-manifest"):
        raise ValueError("unsupported EXL3 expert manifest")
    layers = manifest.get("layers")
    if not isinstance(layers, dict) or not layers:
        raise ValueError("EXL3 manifest has no expert layers")
    if not all(isinstance(ref, dict) for ref in layers.values()):
        raise ValueError("EXL3 layer references must be objects")
    files = tuple(ref.get("file") for ref in layers.values())
    if any(not isinstance(name, str) or not name.endswith(".safetensors") or Path(name).name != name
           for name in files):
        raise ValueError("EXL3 expert filenames must be local safetensors basenames")
    if len(set(files)) != len(files):
        raise ValueError("EXL3 expert layer files must be distinct")
    return files


def _exl3_stored_bytes(metadata: Path, quant: dict, base_stored_bytes: int) -> int:
    total = quant["exl3"].get("weight_file_bytes")
    if total is not None:
        if type(total) is not int or total <= base_stored_bytes:
            raise ValueError("EXL3 weight_file_bytes must be an integer larger than safetensors total_size")
        return total
    index = json.loads((metadata / "model.safetensors.index.json").read_text())
    files = set(index["weight_map"].values()) | set(_exl3_files(metadata, quant))
    return sum((metadata / name).stat().st_size for name in files)


def _exl3_mxfp8_savings(raw: dict) -> dict[str, int]:
    """Estimate Kimi's aligned KDA/attention/shared projection savings by scope for EXL3 checkpoints."""
    c = raw.get("text_config", {})
    if not isinstance(c, dict):
        return {}
    hidden, layers = c["hidden_size"], c["num_hidden_layers"]
    linear = c["linear_attn_config"]
    kda_columns = linear["num_heads"] * 128
    attention_columns = c["num_attention_heads"] * 128
    kda_layers = len(linear["kda_layers"])
    kda_input_elements = kda_layers * hidden * (4 * kda_columns + 128 + linear["num_heads"])
    kda_all_elements = kda_input_elements + kda_layers * hidden * kda_columns
    all_elements = hidden * (3 * kda_layers * kda_columns
        + 2 * (kda_layers * kda_columns + (layers - kda_layers) * attention_columns)
        + 3 * (layers - c["first_k_dense_replace"]) * c["num_shared_experts"] * c["moe_intermediate_size"])
    return {
        "kda-input": 2 * kda_input_elements * 7 // 16,
        "kda-all": 2 * kda_all_elements * 7 // 16,
        "all": 2 * all_elements * 3 // 8,
    }


_EXL3_SCOPE_SAVINGS: dict[tuple[str, str], dict[str, int]] = {}


def _exl3_scope_savings_for(checkpoint: Checkpoint) -> dict[str, int]:
    key = (checkpoint.repository, checkpoint.revision)
    cached = _EXL3_SCOPE_SAVINGS.get(key)
    if cached is not None:
        return cached
    repo_path = Path(checkpoint.repository)
    if repo_path.is_dir():
        raw = _checkpoint_config(repo_path)
        if _exl3_quantization(raw) is not None:
            savings = _exl3_mxfp8_savings(raw)
            _EXL3_SCOPE_SAVINGS[key] = savings
            return savings
    return {}


def _mxfp4_storage(metadata: Path, repository: str, raw: dict) -> tuple[bool, int | None]:
    """Return whether scales are compressed and the logical native size, if recorded."""
    index = metadata / "model.safetensors.index.json"
    if metadata.parent == Path(repository):
        manifest = json.loads((metadata.parent / "manifest.json").read_text())
        if manifest.get("schema") == "lil-mxfp4-csf-checkpoint/1":
            # A LiL manifest sizes the physical shards, but its index describes the native source.
            from ignition.preparation.checkpoint import parse_safetensors_index

            if not index.is_file():
                return True, None
            logical, _ = parse_safetensors_index(json.loads(index.read_text()), str(index))
            return True, logical
    quant = raw.get("text_config", {}).get("quantization_config")
    if quant is not None:
        encoding = quant.get("weight_scale_encoding")
        if encoding not in (None, "csf_32x2_v1"):
            raise ValueError(f"unsupported Kimi MXFP4 scale encoding: {encoding!r}")
        return encoding is not None, None
    if not index.is_file():
        return False, None
    suffixes = (".weight_scale.csf32_bases", ".weight_scale.mxfp4_csf_fixed")
    weights = json.loads(index.read_text()).get("weight_map") or {}
    return any(name.endswith(suffixes) for name in weights), None


def _inspect_replacement(metadata: Path, replacement: Checkpoint, *, native: Checkpoint) -> Checkpoint:
    """Estimate target weights from their on-disk encoding; the draft is a separate checkpoint."""
    raw = _checkpoint_config(metadata)
    quant = _exl3_quantization(raw)
    if quant is None:
        csf, logical = _mxfp4_storage(metadata, replacement.repository, raw)
        saving = native.device_bytes - native.scale_compressed_device_bytes["csf"]
        reference = native.stored_bytes - (saving if csf else 0)
        stored = replacement.stored_bytes
        if (metadata == Path(replacement.repository) and not (metadata / "model.safetensors.index.json").is_file()
                and not (metadata / "model.safetensors").is_file()):
            # With only a config the registry defaults to its first declared format.
            stored = reference
        if logical is not None:
            delta = max(0, logical - stored)
        else:
            # Round the estimated native expansion up, or the inferred compression saving down.
            delta = -(-stored * saving // reference) if csf else stored * saving // reference
        device = stored + native.draft_bytes
        return replace(replacement, stored_bytes=stored, device_bytes=device, draft_bytes=native.draft_bytes,
                       expansion_bytes=delta if csf else 0,
                       scale_compressed_device_bytes={"csf": device - delta})
    manifest_path = metadata / quant["exl3"]["manifest"]
    if manifest_path.is_file():
        _exl3_files(metadata, quant)
    stored = _exl3_stored_bytes(metadata, quant, replacement.stored_bytes)
    savings = _exl3_mxfp8_savings(raw)
    _EXL3_SCOPE_SAVINGS[(replacement.repository, replacement.revision)] = savings
    return replace(
        replacement,
        stored_bytes=stored,
        device_bytes=stored + replacement.draft_bytes,
        mapped_host_bytes=0,
        expansion_bytes=0,
        scale_compressed_device_bytes={},
    )


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None, recipe=None, draft_source=None, draft_directory=None):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank
    from .config import DRAFT_DIRECTORY, DSPARK_REPOSITORY, DSPARK_REVISION

    recipe = RECIPE if recipe is None else recipe
    if recipe.speculation is None and plan.speculation is not None:
        raise ValueError(f"{recipe.served_model_name} preparation does not support speculation")
    if ranks is not None:
        raise ValueError("Kimi K3 preparation requires GPUs on one host")
    draft_checkpoint = None
    if plan.speculation is not None:
        from hyperflare_recipes.components.draft_snapshot import (
            SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            has_draft_checkpoint_files,
        )

        directory = DRAFT_DIRECTORY if draft_directory is None else draft_directory
        local_draft = Path(snapshot) / directory
        if has_draft_checkpoint_files(local_draft, allow_sharded=True):
            draft_checkpoint = str(local_draft)
        else:
            from huggingface_hub import snapshot_download

            repository, revision = (DSPARK_REPOSITORY, DSPARK_REVISION) if draft_source is None else draft_source
            draft_checkpoint = snapshot_download(
                repository, revision=revision, cache_dir=plan.hub_cache,
                allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            )
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        resolved_offload = TieredMoeAttachment.resolve_parameters(
            plan.parameters.tiered_moe_offload,
            model_tag=recipe.name,
            hub_cache=plan.hub_cache,
            world_size=plan.world_size,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)),
        benchmark_selection=plan.benchmark_selection,
        draft_checkpoint=draft_checkpoint,
        sampling_defaults=recipe.sampling_defaults.as_dict(),
        frontend_template=str(Path(__file__).parent.parent / recipe.name / "assets" / "chat_template.jinja"),
    )
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         checkpoint=plan.checkpoint)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


_NATIVE_CHECKPOINT = Checkpoint(
    alias="kimi-k3", repository="moonshotai/Kimi-K3",
    revision="2496450e92e425c886db095102a52a6682ca3970", architecture="KimiK3ForConditionalGeneration",
    stored_bytes=1_560_860_324_864, device_bytes=1_568_760_324_864, draft_bytes=7_900_000_000,
    scale_compressed_device_bytes={"csf": 1_498_926_420_236},
)


RECIPE = Recipe(
    name="kimi3",
    served_model_name="Kimi-K3",
    prepare=prepare,
    usage=usage,
    # Agentic defaults; top-p spans single-step/agentic presets: https://huggingface.co/moonshotai/Kimi-K3#3-evaluation-results.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=1., top_k=-1,
        ranges={"top_p": SamplingRange(.95, 1.)},
    ),
    checkpoints=(
        # Pre-compressed CSF checkpoints expand block scales by 69,833,904,628 bytes when native is
        # selected; keeping default CSF encoding avoids that expansion.
        Checkpoint(
            alias="kimi-k3-mxfp4-csf", repository="/data/models/Kimi-K3-MXFP4-CSF",
            revision="local", architecture="KimiK3ForConditionalGeneration",
            stored_bytes=1_491_026_420_236, device_bytes=1_498_926_420_236, draft_bytes=7_900_000_000,
            expansion_bytes=69_833_904_628,
            scale_compressed_device_bytes={"csf": 1_498_926_420_236 - 69_833_904_628},
        ),
        _NATIVE_CHECKPOINT,
        # A local target checkpoint carrying Red Hat's DSpark weights in dspark/.
        Checkpoint(
            alias="kimi-k3-dspark", repository="/data/kimi-k3-dspark", revision="local",
            architecture="KimiK3ForConditionalGeneration", stored_bytes=1_500_516_228_062,
            device_bytes=1_498_926_420_236, draft_bytes=7_900_000_000,
            expansion_bytes=69_833_904_628,
            scale_compressed_device_bytes={"csf": 1_498_926_420_236 - 69_833_904_628},
        ),
    ),
    context=1048576,
    page_tokens=128,
    parameters=Kimi3Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7, max_draft_tokens=7, token_capacity=128, packed_verification=True, graph_budget=64,
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    max_images=4,
    image_bytes=32 << 20,
    verification_rows=0,
    inspect_replacement=partial(_inspect_replacement, native=_NATIVE_CHECKPOINT),
    # Kimi K3 small-M W4A16 expert host-barrier setting. PCIe all-reduce and DCP settings
    # are passed as explicit runtime kwargs in bootstrap.py rather than process-global env vars.
    b12x_environment=MappingProxyType({
        "B12X_W4A16_SMALL_M_HOST_BARRIER_RESET": "0",
    }),
    # Target MLA pages are context-parallel; DSpark keeps its sliding KV windows in continuation rows.
    ranks=MappingProxyType({16: RankCosts(state_row_bytes=34_716_928, page_bytes=1_769_472,
                                          graph_bytes=9 << 29, page_tokens=128 * 16)}),
    plain_ranks=MappingProxyType({16: RankCosts(state_row_bytes=29_869_824, page_bytes=1_769_472,
                                                graph_bytes=9 << 29, page_tokens=128 * 16)}),
)
