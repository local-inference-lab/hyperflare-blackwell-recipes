# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 checkpoint declarations and preparation entry points."""

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext, ParameterScope, RecipeParameters, SpeculationParameters, VisionParameters, param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    KvCacheDtypeParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    PackedPrefillParameters,
)

from .config import TEXT_PREFIX
from .frontend import SAMPLING_DEFAULTS

# Pinned incoai/Inkling-2-Mini-DFlash2 safetensors byte count (matches dflash.WEIGHT_BYTES;
# kept inline so recipe declaration import stays free of torch/dflash2_preparation).
_DFLASH_WEIGHT_BYTES = 989_966_848

# Online MXFP8 weight savings measured on RTX 5090 (Inkling-2-Mini, TP=1):
# - all: 24 layers x fused QKVGR + o_proj BF16 -> MXFP8 (609,429,504 B / 581.2 MiB)
# - with-vocabulary-head: all + 201,024 x 2,304 lm_head BF16 -> MXFP8 (1,043,948,032 B / 995.6 MiB)
MINI_ONLINE_MXFP8_SAVINGS = MappingProxyType({
    "all": 609_429_504,
    "with-vocabulary-head": 1_043_948_032,
})


def resolve_speculative_method(speculation) -> str:
    return "dspark" if speculation is None or not speculation.method else speculation.method


def _check_small_csf_support() -> None:
    """Fail closed at planning time if the installed b12x lacks dual NVFP4 A4/A16 SiTU CSF."""
    try:
        import torch
        from b12x.moe import fused_moe as moe

        moe.plan_weights(
            source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            activation=moe.ActivationSpec(
                mode="a4", nonlinearity="situ", io_dtype=torch.bfloat16, a16_max_tokens=64,
            ),
            geometry=moe.MoEGeometry(num_experts=384, hidden_size=4608, intermediate_size=576),
            constraints=moe.WeightPlanConstraints(scale_compression="csf"),
        )
    except Exception as error:
        raise UsageError(
            "--expert-scale-compression csf: installed flashinfer/b12x does not support dual"
            f" NVFP4 A4/A16 SiTU CSF scale compression ({error})"
        ) from error


def _check_mini_csf_support(prefill_chunk: int) -> None:
    """Fail closed at planning time if the installed b12x lacks inline NVFP4 SiTU CSF."""
    try:
        from b12x.moe import situ_moe

        for max_tokens in dict.fromkeys((1, int(prefill_chunk))):
            if not situ_moe.supports(
                weight_format="nvfp4",
                hidden=2304,
                intermediate=1152,
                num_experts=128,
                top_k=8,
                max_tokens=max_tokens,
                has_csf=True,
            ):
                raise RuntimeError(
                    f"situ_moe.supports(..., max_tokens={max_tokens}, has_csf=True) returned False"
                )
    except Exception as error:
        raise UsageError(
            "--expert-scale-compression csf: installed flashinfer/b12x does not support"
            f" Inkling 2 Mini inline NVFP4 SiTU CSF scale compression ({error})"
        ) from error


@dataclass(frozen=True)
class Inkling2Parameters(RecipeParameters):
    """Preparation parameters for Inkling 2 checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    kv_cache_dtype: KvCacheDtypeParameters | None = KvCacheDtypeParameters(
        nvfp4_global_page_bytes=((4, 524_288),),
    )
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        supported_scopes=("all", "with-vocabulary-head", "q8", "q8-head", "q8-all"),
        inherit_draft_body_methods=("dflash2",),
        inherit_draft_body_scopes=("all", "with-vocabulary-head"),
    )
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()
    draft_quantization: DraftQuantizationParameters | None = None
    row_shard_prefill: bool = param(
        False,
        flag="--row-shard-prefill",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="full-row all-reduce",
        help="reduce eligible RoCE prefill branch outputs into one contiguous row shard per rank,"
             " run row-local mixtures, convolutions, and routing on that shard, and gather back to full rows",
        status_label=lambda v: "row-sharded prefill" if v else None,
    )
    # Recipe capability constraint (never a CLI flag or manifest entry).
    row_shard_prefill_world_sizes: tuple[int, ...] = (4,)

    def __post_init__(self):
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.row_shard_prefill:
            sizes = tuple(size for size in sizes if size in self.row_shard_prefill_world_sizes)
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        spec = self.speculation
        method = resolve_speculative_method(spec)
        if (
            spec is not None
            and method == "dflash2"
            and context.checkpoint is not None
            and context.checkpoint.alias == "tml-d24-varloop-research"
        ):
            raise UsageError(
                "--speculative-method dflash2: pinned incoai/Inkling-2-Mini-DFlash2 is trained for"
                " inkling-2-mini, not tml-d24-varloop-research"
            )
        if (
            self.draft_quantization is not None
            and self.draft_quantization.markov_head_quantization is not None
            and spec is not None
            and method == "dflash2"
        ):
            raise UsageError("Inkling 2 DFlash2 does not use a Markov head")
        if self.expert_scale_compression.encoding is not None:
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--expert-scale-compression requires SM120/121 GPUs")
            if self.expert_scale_compression.encoding == "csf":
                is_mini = (
                    context.checkpoint.architecture == "Inkling2LoopForConditionalGeneration"
                    if context.checkpoint is not None
                    else getattr(context.recipe, "name", None) == "inkling2_mini"
                )
                if is_mini:
                    _check_mini_csf_support(self.prefill_chunk)
                else:
                    _check_small_csf_support()
        if self.row_shard_prefill:
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--row-shard-prefill requires tensor parallelism")
                if context.world_size not in self.row_shard_prefill_world_sizes:
                    if not self.row_shard_prefill_world_sizes:
                        raise UsageError(f"--row-shard-prefill is not supported for {context.alias}")
                    supported = ", ".join(map(str, self.row_shard_prefill_world_sizes))
                    raise UsageError(
                        f"--row-shard-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            elif not self.row_shard_prefill_world_sizes:
                raise UsageError(f"--row-shard-prefill is not supported for {context.alias}")
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if (
            self.online_mxfp8.enabled
            and context.checkpoint is not None
            and context.checkpoint.alias in ("inkling-2-mini", "tml-d24-varloop-research")
            and context.world_size is not None
        ):
            saving = MINI_ONLINE_MXFP8_SAVINGS.get(self.online_mxfp8.effective_scope, 0)
            if saving > 0:
                weights_bytes = max(0, weights_bytes - saving // context.world_size)
        return weights_bytes


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    """Prepare Mini on one GPU or Small on four GPUs.

    With `ranks`, rank zero's multi-host rendezvous, each rank uses its own host's GPU 0.
    """
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank

    if plan.parameters.prompt_logprobs is not None and plan.parameters.prompt_logprobs.enabled:
        raise ValueError("Inkling 2 preparation does not capture prompt scoring graphs")
    draft_snapshot = None
    if plan.speculation is not None and resolve_speculative_method(plan.speculation) == "dflash2":
        from huggingface_hub import snapshot_download
        from .dflash import REPOSITORY, REVISION

        draft_snapshot = Path(snapshot_download(
            REPOSITORY, revision=REVISION, cache_dir=plan.hub_cache,
            allow_patterns=("config.json", "model.safetensors"),
        ))
    config = PreparationConfig(
        **common_preparation_kwargs(plan, compile_forwards=compile_forwards,
                                    kernel_cache=kernel_cache, retain_graphs=retain_graphs),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        draft_snapshot=draft_snapshot,
        benchmark_selection=plan.benchmark_selection,
    )
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


def _mixed_replacement_has_nvfp4_routed_experts(metadata: Path, raw: dict, qcfg: dict) -> bool:
    """Return whether checkpoint metadata establishes at least one NVFP4 routed-expert layer.

    When `model.safetensors.index.json` is present, inspect the same per-layer routed-expert
    `weight_scale_2` tensor that `InklingWeightLoader` requires for CSF, ignoring attention
    projections that also carry `weight_scale_2`. Without a safetensors index, require
    complete per-layer `quantized_layers` declarations across all decoder layers and fail
    closed when declarations are missing or incomplete.
    """
    import json

    text = raw.get("text_config")
    num_layers = text.get("num_hidden_layers") if isinstance(text, dict) else None
    if type(num_layers) is not int or num_layers < 1:
        return False

    index_path = metadata / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            return False
        return any(
            f"{TEXT_PREFIX}.layers.{layer}.mlp.experts.0.up_proj.weight_scale_2" in weight_map
            for layer in range(num_layers)
        )

    qlayers = qcfg.get("quantized_layers")
    if not isinstance(qlayers, dict):
        return False
    has_nvfp4 = False
    for layer in range(num_layers):
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"
        entry = qlayers.get(prefix)
        if not isinstance(entry, dict):
            entry = qlayers.get(f"{prefix}.0.up_proj")
        if not isinstance(entry, dict):
            return False
        layer_algo = entry.get("quant_algo")
        if layer_algo not in ("NVFP4", "MXFP8"):
            return False
        if layer_algo == "NVFP4":
            has_nvfp4 = True
    return has_nvfp4


def inspect_replacement(metadata, replacement):
    """Align Inkling 2 Small replacement CSF eligibility and VRAM budget with routed-expert precision."""
    import json

    config_path = metadata / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    # Inkling 2 Mini resolves quantization from hf_quant_config.json and carries fixed CSF budgets.
    if raw.get("model_type") == "inkling2_loop":
        return None
    qcfg = raw.get("quantization_config")
    if not isinstance(qcfg, dict):
        return None
    algo = qcfg.get("quant_algo")
    if algo == "MXFP8":
        return replace(replacement, scale_compressed_device_bytes=MappingProxyType({}))
    if algo == "MIXED_PRECISION" and replacement.scale_compressed_device_bytes:
        if not _mixed_replacement_has_nvfp4_routed_experts(metadata, raw, qcfg):
            return replace(replacement, scale_compressed_device_bytes=MappingProxyType({}))
        return replace(
            replacement,
            scale_compressed_device_bytes=MappingProxyType(
                {encoding: replacement.device_bytes for encoding in replacement.scale_compressed_device_bytes}
            ),
        )
    return None


RECIPE = Recipe(name="inkling2", served_model_name="Inkling-2-Small-NVFP4", prepare=prepare, usage=usage,
    sampling_defaults=SAMPLING_DEFAULTS,
    inspect_replacement=inspect_replacement,
    checkpoints=(Checkpoint(alias="inkling-2-small-nvfp4", repository="/data/models/Inkling-2-Small-NVFP4",
        revision="local", architecture="Inkling2ForConditionalGeneration", stored_bytes=344_366_116_864,
        device_bytes=344_366_116_864, expansion_bytes=5_673_717_760, draft_bytes=2_684_203_392,
        # Conservative TP4 planning estimate (~3.58 GiB/rank below device_bytes), leaving
        # headroom for shared scale scratch and per-rank compression variance.
        scale_compressed_device_bytes={"csf": 329_000_000_000}),),
    context=1048576, page_tokens=128, max_images=4, image_bytes=32 << 20, verification_rows=0,
    parameters=Inkling2Parameters(
        max_concurrency=8, max_concurrency_limit=32, prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=7, max_draft_tokens=7, token_capacity=128,
                                          packed_verification=True, graph_budget=64),
        vision=VisionParameters(separable_encoder=True),
        draft_quantization=DraftQuantizationParameters(
            draft_head_choices=("nvfp4", "mxfp8"),
            draft_body_choices=("mxfp8",),
            draft_body_methods=("dspark",),
            default_method="dspark",
            markov_head_choices=("nvfp4", "mxfp8", "fp8"),
        ),
    ),
    ranks=MappingProxyType({4: RankCosts(29_130_752, 589_824, 5 << 30)}),
    plain_ranks=MappingProxyType({4: RankCosts(26_935_296, 524_288, 5 << 30)}))


# Mini serves the same evaluated sampling policy and fixed DSpark filter ranges as
# Small; the TML encoder supplies reasoning effort 0.9.
MINI_SAMPLING_DEFAULTS = replace(SAMPLING_DEFAULTS)

# Image feature slot: 16,384 BF16 vectors at Mini's language-model width 2,304.
MINI_VISION_SLOT_BYTES = 16_384 * 2_304 * 2  # 75,497,472
# Persistent VisionInputs upload and metadata tensors (vision_state.VisionInputs.allocate):
# (65,536, 1,200) f32 pixels + (65,537, 2) i64 positions + (65,536, 4) i64 indices
# + (65,536, 4) f32 weights + 6 scalar/counter tensors (32 B).
MINI_VISION_INPUT_BYTES = (
    65_536 * 1_200 * 4 + 65_537 * 2 * 8 + 65_536 * 4 * 8 + 65_536 * 4 * 4 + 32
)  # 318,767,152
# Resident BF16 vision tower weights measured on RTX 5090 (vision=True - vision=False).
MINI_VISION_TOWER_BYTES = 637_200_384
# Fixed persistent vision storage (weights and upload buffers); per-slot feature
# arenas scale with MINI_VISION_SLOT_BYTES via RankCosts.with_image_slots.
MINI_VISION_BYTES = MINI_VISION_TOWER_BYTES + MINI_VISION_INPUT_BYTES

MINI_RECIPE = replace(RECIPE, name="inkling2_mini", served_model_name="inkling-2-mini",
    sampling_defaults=MINI_SAMPLING_DEFAULTS,
    inspect_replacement=None,
    parameters=replace(RECIPE.parameters, max_concurrency_limit=32, prefill_chunk=8192,
        kv_cache_dtype=KvCacheDtypeParameters(nvfp4_global_page_bytes=((1, 2_097_152),)),
        row_shard_prefill_world_sizes=(),
        speculation=SpeculationParameters(draft_tokens=7, max_draft_tokens=7, token_capacity=64,
                                          packed_verification=True, graph_budget=64,
                                          supported_methods=("dspark", "dflash2")),
        draft_quantization=DraftQuantizationParameters(
            draft_head_choices=("nvfp4", "mxfp8"),
            draft_body_choices=("mxfp8",),
            draft_body_methods=("dspark", "dflash2"),
            default_method="dspark",
            markov_head_choices=("nvfp4", "mxfp8", "fp8"),
        )),
    checkpoints=(Checkpoint(alias="inkling-2-mini", repository="thinkingmachines/Inkling-2-Mini",
        revision="ed40e7da625f594fc9c4990f5f66be24873c22d7", architecture="Inkling2LoopForConditionalGeneration",
        stored_bytes=19_525_870_752, device_bytes=19_678_212_096, draft_bytes=742_661_120,
        scale_compressed_device_bytes={"csf": 19_068_838_224}),
        Checkpoint(alias="tml-d24-varloop-research", repository="thinkingmachines/TML-d24-varloop-research",
        revision="657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2", architecture="Inkling2LoopForConditionalGeneration",
        served_model_name="TML-d24-varloop-research",
        stored_bytes=19_525_870_752, device_bytes=19_678_212_096, draft_bytes=742_661_120,
        scale_compressed_device_bytes={"csf": 19_068_838_224}),),
    ranks=MappingProxyType({1: RankCosts(102_891_520, 2_359_296, 3 << 30,
        vision_bytes=MINI_VISION_BYTES, vision_slot_bytes=MINI_VISION_SLOT_BYTES)}),
    plain_ranks=MappingProxyType({1: RankCosts(98_435_072, 2_097_152, 2 << 30,
        vision_bytes=MINI_VISION_BYTES, vision_slot_bytes=MINI_VISION_SLOT_BYTES)}),
    speculative_methods=MappingProxyType({
        "dflash2": SpeculativeMethod(
            MappingProxyType({1: RankCosts(119_406_592, 2_097_152, 4 << 30,
                vision_bytes=MINI_VISION_BYTES, vision_slot_bytes=MINI_VISION_SLOT_BYTES)}),
            draft_bytes=_DFLASH_WEIGHT_BYTES,
            label="DFlash2",
            mixed_prefill=False,
        ),
    }))
