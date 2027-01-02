# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Explicit TP1 expert placement and reference attention preparation on SM103."""

from dataclasses import dataclass, replace
from fractions import Fraction
import heapq
import json
from math import isqrt, lcm
from pathlib import Path

from hyperflare_recipes.components.expert_placement import (
    ExpertPlacement,
    PrefillExpertStaging,
    plan_knapsack_layer_placements,
)


def packed_speculative_depth_shapes(concurrency, widths, token_capacity=None, graph_budget=64):
    """Budget complete rounds across prepared draft depths and physical rows.

    Delegates to ``ignition.components.capacity.packed_speculative_depth_shapes``
    when available in core Ignition; otherwise computes the identical depth-budgeted
    shape catalog locally so SM103 TP1 preparation has no unmerged core dependency.
    """
    from ignition.components import capacity as cap

    upstream = getattr(cap, "packed_speculative_depth_shapes", None)
    if upstream is not None:
        return upstream(concurrency, widths, token_capacity, graph_budget)

    cap.speculative_shapes(concurrency, widths, token_capacity)
    capacity = cap.speculative_token_capacity(concurrency, widths[-1], token_capacity)
    shapes, intervals, total = set(), [], 0

    def interval(batch, width, lower, upper):
        if upper - lower > 1:
            heapq.heappush(intervals, (-Fraction(upper, lower), batch, width, lower, upper))

    for batch in cap.batch_capacities(concurrency):
        for width in widths[1:]:
            upper = min(capacity, batch * width)
            if upper <= batch:
                continue
            shapes.add((batch, width, upper))
            total += upper - batch
            lower = batch
            if width == widths[-1]:
                lower += 1
                shapes.add((batch, width, lower))
            interval(batch, width, lower, upper)
    if type(graph_budget) is not int or graph_budget < len(shapes):
        raise ValueError(f"speculative graph budget must be an integer of at least {len(shapes)} "
                         "to cover every draft depth and eligible batch")
    while len(shapes) < min(graph_budget, total):
        _, batch, width, lower, upper = heapq.heappop(intervals)
        root = isqrt(lower * upper)
        middle = min((value for value in (root, root + 1) if lower < value < upper),
                     key=lambda value: (max(Fraction(value, lower), Fraction(upper, value)), value))
        shapes.add((batch, width, middle))
        interval(batch, width, lower, middle)
        interval(batch, width, middle, upper)
    return tuple(sorted(shapes))


def _reference_cache_costs(model, *, verification_width, dspark, page_tokens=128):
    def align(size, step=256):
        return (size + step - 1) // step * step

    window_bytes = align((model.text["sliding_window"] + verification_width - 1) * 528)
    layers = model.layers + (model.draft.layers if dspark else 0)
    row = layers * window_bytes
    pages = 0
    for source in model.sources:
        records = source.records(page_tokens)
        pages += records * (288 + 68)
        row += align(records * 288) + align(records * 68)
        if source.ratio == 2:
            row += align((source.ratio + verification_width - 1) * 2 * model.text["head_dim"] * 4)
    row += align(model.text["hidden_size"] * 2) + align(8) + align(24)
    return align(row, lcm(256, 528)), pages


@dataclass(frozen=True)
class DynamicExpertMoverConfig:
    """Configuration for the SM103 GPU-side persistent expert mover and inline predictor."""

    worker_sm_count: int = 8
    spare_slots: int = 2
    queue_capacity: int = 1024
    decay_shift: int = 6
    promote_threshold: int = 256
    min_age_steps: int = 64
    interval_steps: int = 8
    cooldown_steps: int = 16
    max_enqueues: int = 1
    max_predict_rows: int = 128
    max_score_multiplier: int = 16
    shadow_lookahead_distance: int = 0
    shadow_lookahead_max_prefetch: int = 2
    shadow_lookahead_max_rows: int = 64

    def __post_init__(self):
        if any(type(v) is not int for v in vars(self).values()):
            raise ValueError("dynamic_mover fields must be integers")
        if not 1 <= self.worker_sm_count < 64:
            raise ValueError("dynamic_mover worker_sm_count must be in [1, 63]")
        if self.spare_slots < 1:
            raise ValueError("dynamic_mover requires at least one spare HBM slot")
        if self.queue_capacity < 16 or (self.queue_capacity & (self.queue_capacity - 1)) != 0:
            raise ValueError("dynamic_mover queue_capacity must be a power of two >= 16")
        if not 0 <= self.shadow_lookahead_distance <= 8:
            raise ValueError("dynamic_mover shadow_lookahead_distance must be in [0, 8]")
        if not 1 <= self.shadow_lookahead_max_prefetch <= 4:
            raise ValueError("dynamic_mover shadow_lookahead_max_prefetch must be in [1, 4]")
        if not 1 <= self.shadow_lookahead_max_rows <= 64:
            raise ValueError("dynamic_mover shadow_lookahead_max_rows must be in [1, 64]")
        # Delegate predictor parameter validation to PredictorConfig to avoid duplicating range checks.
        self.predictor_config()

    def predictor_config(self):
        from hyperflare_recipes.components.sm103_expert_mover import PredictorConfig

        return PredictorConfig(
            decay_shift=self.decay_shift,
            promote_threshold=self.promote_threshold,
            min_age_steps=self.min_age_steps,
            interval_steps=self.interval_steps,
            cooldown_steps=self.cooldown_steps,
            max_enqueues=self.max_enqueues,
            max_predict_rows=self.max_predict_rows,
            max_score_multiplier=self.max_score_multiplier,
        )

    def to_dict(self):
        result = {
            "worker_sm_count": self.worker_sm_count,
            "spare_slots": self.spare_slots,
            "queue_capacity": self.queue_capacity,
            "decay_shift": self.decay_shift,
            "promote_threshold": self.promote_threshold,
            "min_age_steps": self.min_age_steps,
            "interval_steps": self.interval_steps,
            "cooldown_steps": self.cooldown_steps,
            "max_enqueues": self.max_enqueues,
            "max_predict_rows": self.max_predict_rows,
            "max_score_multiplier": self.max_score_multiplier,
        }
        if self.shadow_lookahead_distance > 0:
            result["shadow_lookahead_distance"] = self.shadow_lookahead_distance
            result["shadow_lookahead_max_prefetch"] = self.shadow_lookahead_max_prefetch
            result["shadow_lookahead_max_rows"] = self.shadow_lookahead_max_rows
        return result


@dataclass(frozen=True)
class SM103Config:
    placements: tuple[tuple[str, ExpertPlacement], ...]
    host_lane_clusters: int = 4
    prefill_staging: PrefillExpertStaging | None = None
    execution: str = "reference"
    context: int | None = None
    dynamic_mover: DynamicExpertMoverConfig | None = None
    inline_csf: bool = False
    host_embed_tokens: bool = False
    zero_trim_hbm_cache: bool = False
    tiled_weights: bool = False

    @classmethod
    def load(cls, path):
        path = Path(path).resolve(strict=True)
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"duplicate SM103 preparation field: {key}")
                result[key] = value
            return result
        value = json.loads(path.read_text(), object_pairs_hook=unique)
        if not isinstance(value, dict) or type(value.get("version")) is not int or value["version"] != 1:
            raise ValueError("SM103 preparation requires version 1")
        execution = value.get("execution", "reference")
        if execution != "reference":
            raise ValueError("SM103 execution must be 'reference'")
        required = {"version", "placements", "host_lane_clusters"}
        optional = {
            "execution", "context", "prefill_staging", "dynamic_mover",
            "inline_csf", "host_embed_tokens", "zero_trim_hbm_cache",
            "tiled_weights",
        }
        if not required <= set(value) or set(value) - required - optional or not isinstance(value["placements"], dict):
            raise ValueError("SM103 preparation fields do not match reference execution")
        placements = []
        for name, rows in value["placements"].items():
            if (not isinstance(rows, dict) or set(rows) != {"experts", "host", "hbm"}
                    or not isinstance(rows["host"], list) or not isinstance(rows["hbm"], list)):
                raise ValueError(f"{name}: placement requires experts, host and hbm arrays")
            placements.append((name, ExpertPlacement(rows["experts"], tuple(rows["host"]), tuple(rows["hbm"]))))
        staging = value.get("prefill_staging")
        if staging is not None:
            if not isinstance(staging, dict) or set(staging) != {"min_rows", "min_cold_experts"}:
                raise ValueError("prefill_staging requires min_rows and min_cold_experts")
            staging = PrefillExpertStaging(**staging)
        mover = value.get("dynamic_mover")
        if mover is not None:
            allowed_mover = set(DynamicExpertMoverConfig.__dataclass_fields__)
            if not isinstance(mover, dict) or set(mover) - allowed_mover:
                raise ValueError("dynamic_mover contains unsupported fields")
            mover = DynamicExpertMoverConfig(**mover)
        inline_csf = value.get("inline_csf", False)
        host_embed_tokens = value.get("host_embed_tokens", False)
        zero_trim_hbm_cache = value.get("zero_trim_hbm_cache", False)
        tiled_weights = value.get("tiled_weights", False)
        if any(type(flag) is not bool for flag in (inline_csf, host_embed_tokens, zero_trim_hbm_cache, tiled_weights)):
            raise ValueError("inline_csf, host_embed_tokens, zero_trim_hbm_cache, and tiled_weights must be booleans")
        return cls(tuple(placements), value["host_lane_clusters"], staging,
                   execution=execution, context=value.get("context"), dynamic_mover=mover,
                   inline_csf=inline_csf, host_embed_tokens=host_embed_tokens,
                   zero_trim_hbm_cache=zero_trim_hbm_cache, tiled_weights=tiled_weights)

    def __post_init__(self):
        if (not isinstance(self.placements, tuple) or not self.placements
                or any(not isinstance(item, tuple) or len(item) != 2
                       or not isinstance(item[0], str) or not isinstance(item[1], ExpertPlacement)
                       for item in self.placements)
                or len(dict(self.placements)) != len(self.placements)):
            raise ValueError("SM103 preparation requires distinct named expert placements")
        if self.execution != "reference":
            raise ValueError("SM103 execution must be 'reference'")
        if self.context is not None and (
                type(self.context) is not int or not 128 <= self.context <= 1048576 or self.context % 128):
            raise ValueError("SM103 context must be 128-aligned in [128, 1048576]")
        if type(self.host_lane_clusters) is not int or not 0 <= self.host_lane_clusters < 76:
            raise ValueError("SM103 host lane clusters must be in [0, 75]")
        if self.prefill_staging is not None and not isinstance(self.prefill_staging, PrefillExpertStaging):
            raise ValueError("SM103 prefill staging requires explicit row and cold-demand thresholds")
        if any(type(flag) is not bool for flag in (self.inline_csf, self.host_embed_tokens, self.zero_trim_hbm_cache, self.tiled_weights)):
            raise ValueError("inline_csf, host_embed_tokens, zero_trim_hbm_cache, and tiled_weights must be booleans")
        if self.zero_trim_hbm_cache and self.dynamic_mover is None:
            raise ValueError("SM103 zero_trim_hbm_cache requires dynamic_mover")
        if self.dynamic_mover is not None:
            if not isinstance(self.dynamic_mover, DynamicExpertMoverConfig):
                raise ValueError("SM103 dynamic_mover must be a DynamicExpertMoverConfig")
            tiered_target = False
            for name, placement in self.placements:
                if name.startswith("layers.") and placement.host:
                    tiered_target = True
                    if len(placement.hbm) + self.dynamic_mover.spare_slots > placement.experts:
                        raise ValueError(
                            f"{name}: HBM active slots plus spare_slots exceeds total canonical experts"
                        )
            if not tiered_target:
                raise ValueError("SM103 dynamic_mover requires at least one tiered target layer with host experts")

    def validate_model(self, model, *, dspark):
        expected = {f"layers.{i}.ffn": model.text["n_routed_experts"] for i in range(model.layers)}
        if dspark:
            expected.update({f"mtp.{i}.ffn": model.draft.experts for i in range(model.draft.layers)})
        if {name: placement.experts for name, placement in self.placements} != expected:
            raise ValueError("SM103 placements must match every enabled target and draft layer's canonical experts")

    def to_dict(self):
        result = dict(version=1, execution="reference",
                      placements={name: placement.to_dict() for name, placement in self.placements},
                      host_lane_clusters=self.host_lane_clusters)
        if self.prefill_staging is not None:
            result["prefill_staging"] = self.prefill_staging.to_dict()
        if self.context is not None:
            result["context"] = self.context
        if any(type(flag) is not bool for flag in (self.inline_csf, self.host_embed_tokens, self.zero_trim_hbm_cache, self.tiled_weights)):
            raise ValueError("inline_csf, host_embed_tokens, zero_trim_hbm_cache, and tiled_weights must be booleans")
        if self.zero_trim_hbm_cache and self.dynamic_mover is None:
            raise ValueError("SM103 zero_trim_hbm_cache requires dynamic_mover")
        if self.dynamic_mover is not None:
            result["dynamic_mover"] = self.dynamic_mover.to_dict()
        if self.inline_csf:
            result["inline_csf"] = True
        if self.host_embed_tokens:
            result["host_embed_tokens"] = True
        if self.zero_trim_hbm_cache:
            result["zero_trim_hbm_cache"] = True
        if self.tiled_weights:
            result["tiled_weights"] = True
        return result

    def staging_bytes(self, model):
        """Conservative three-plane-set allowance for two-consumer lookahead."""
        if self.prefill_staging is None:
            return 0
        elements = 3 * model.text["hidden_size"] * model.text["moe_intermediate_size"]
        # Static host tiers stage the native scale planes alongside the packed weights.
        inline = self.inline_csf and self.dynamic_mover is not None
        per_expert = elements // 2 if inline else elements * 17 // 32
        rows = [
            (min(len(p.host), p.experts - len(p.hbm)) if self.dynamic_mover is not None else len(p.host))
            for name, p in self.placements
            if name.startswith("layers.")
            and (min(len(p.host), p.experts - len(p.hbm)) if self.dynamic_mover is not None else len(p.host))
            >= self.prefill_staging.min_cold_experts
        ]
        if not rows:
            raise ValueError("prefill staging requires a target host tier that can meet its cold-demand threshold")
        return 3 * max(rows) * per_expert

    def expert_bytes(self, model, *, dspark):
        """Native packed MXFP4 payload and scales, including copies and dynamic spare slots."""
        self.validate_model(model, dspark=dspark)
        elements = 3 * model.text["hidden_size"] * model.text["moe_intermediate_size"]
        per_expert_full = elements // 2 + elements // 32
        per_expert_csf_payload = elements // 2
        hbm_bytes = 0
        host_bytes = 0
        for name, placement in self.placements:
            is_csf_layer = (self.inline_csf and name.startswith("layers.")
                            and (not placement.host or self.dynamic_mover is not None))
            per_row = per_expert_csf_payload if is_csf_layer else per_expert_full
            host_bytes += len(placement.host) * per_row
            if self.dynamic_mover is not None and name.startswith("layers.") and placement.host:
                hbm_bytes += (len(placement.hbm) + self.dynamic_mover.spare_slots) * per_row
            else:
                hbm_bytes += len(placement.hbm) * per_row
            if is_csf_layer:
                # Compact 1-bit CSF fixed + exception + tile-offset overhead (~160 KiB per canonical expert).
                hbm_bytes += placement.experts * (164 << 10)
        return {"hbm": hbm_bytes, "host": host_bytes}

    def planning_inputs(self, recipe, checkpoint, snapshot, *, dspark, draft_tokens=None):
        """Estimate native tensor extents from headers, independently of CSF file sizes."""
        from ignition.preparation.checkpoint import inspect_indexed_checkpoint
        from ignition.declaration import RankCosts
        from .config import ModelConfig

        if recipe.name != "deepseek41":
            raise ValueError("SM103 reference preparation is integrated with DeepSeek V4.1")
        model = ModelConfig.load(snapshot)
        has_draft = dspark and (draft_tokens is None or draft_tokens > 0)
        tier = self.expert_bytes(model, dspark=has_draft)
        manifest = inspect_indexed_checkpoint(snapshot)
        other = draft = 0
        for name, tensor in manifest.tensors.items():
            if ".ffn.experts." in name or ".engram.embed." in name:
                continue
            is_draft = name.startswith("mtp.")
            if is_draft and not has_draft:
                continue
            # Native 1x32 scale planes replace block scales for eligible FP8
            # projections. Retaining the source scale bytes makes this an upper
            # estimate, including projections that retain their block format.
            size = tensor.nbytes + (tensor.nbytes // 32 if tensor.dtype == "F8_E4M3" else 0)
            size = (size + 511) // 512 * 512
            other += size
            if is_draft:
                draft += size
        if has_draft:
            # Draft context uses another grouped copy of each layer's KV weight.
            context = sum(t.nbytes + (t.nbytes // 32 if t.dtype == "F8_E4M3" else 0)
                for name, t in manifest.tensors.items() if name.startswith("mtp.") and ".attn.wkv." in name)
            other += context
            draft += context
            per_expert = 3 * model.text["hidden_size"] * model.text["moe_intermediate_size"] * 17 // 32
            draft += sum(len(p.hbm) for name, p in self.placements if name.startswith("mtp.")) * per_expert
        # Physical row/page costs are checked against ReferenceContinuationPool in tests.
        # Graph storage is an estimate; measured capture accounting supersedes it.
        graph_bytes = (8 << 30) + self.staging_bytes(model)
        width = ((recipe.max_draft_tokens if draft_tokens is None else draft_tokens) + 1
                 if has_draft else 1)
        spec_row, ref_page = _reference_cache_costs(model, verification_width=width, dspark=has_draft)
        plain_row, _ = _reference_cache_costs(model, verification_width=1, dspark=False)
        ranks = {1: RankCosts(spec_row, ref_page, graph_bytes)}
        plain = {1: RankCosts(plain_row, ref_page, graph_bytes)}
        recipe_updates = dict(ranks=ranks, plain_ranks=plain, verification_rows=0)
        if "speculative_methods" in recipe.__dataclass_fields__ and recipe.speculative_methods:
            from types import MappingProxyType

            dspark_method = recipe.speculative_methods.get("dspark")
            if dspark_method is not None:
                recipe_updates["speculative_methods"] = MappingProxyType({
                    "dspark": replace(
                        dspark_method,
                        ranks=MappingProxyType(ranks),
                        draft_bytes=draft if draft > 0 else dspark_method.draft_bytes,
                    ),
                })
            else:
                recipe_updates["speculative_methods"] = MappingProxyType({})
        if "expert_scale_compression" in recipe.__dataclass_fields__:
            recipe_updates["expert_scale_compression"] = None
        if "row_shard_prefill_world_sizes" in recipe.__dataclass_fields__:
            recipe_updates["row_shard_prefill_world_sizes"] = ()
        if "replicated_attention_bytes" in recipe.__dataclass_fields__:
            recipe_updates["replicated_attention_bytes"] = None
        if "vocabulary_parallel_world_sizes" in recipe.__dataclass_fields__:
            recipe_updates["vocabulary_parallel_world_sizes"] = ()
        if "packed_speculative_depths" in recipe.__dataclass_fields__:
            recipe_updates["packed_speculative_depths"] = True
        if "parameters" in recipe.__dataclass_fields__ and hasattr(recipe.parameters, "expert_scale_compression"):
            from hyperflare_recipes.parameters import ExpertScaleCompressionParameters

            param_updates = {
                "expert_scale_compression": ExpertScaleCompressionParameters(encoding=None),
            }
            if hasattr(recipe.parameters, "row_shard_prefill_world_sizes"):
                param_updates["row_shard_prefill_world_sizes"] = ()
            if hasattr(recipe.parameters, "vocabulary_parallel_world_sizes"):
                param_updates["vocabulary_parallel_world_sizes"] = ()
            recipe_updates["parameters"] = replace(recipe.parameters, **param_updates)
        if self.context is not None:
            recipe_updates["context"] = self.context
        return (replace(recipe, **recipe_updates),
                replace(checkpoint, device_bytes=tier["hbm"] + other, draft_bytes=draft,
                    mapped_host_bytes=tier["host"], expansion_bytes=0,
                    scale_compressed_device_bytes={}, ranks=ranks, plain_ranks=plain))


def plan_deepseek41_sm103_config(
    layer_route_counts,
    *,
    total_hbm_slots: int,
    min_slots_per_layer: int = 96,
    min_slots_by_layer=None,
    host_lane_clusters: int = 8,
    context: int | None = 262144,
    dspark: bool = True,
    draft_layers: int = 3,
    draft_experts: int = 128,
    prefill_staging: PrefillExpertStaging | None = None,
    dynamic_mover: DynamicExpertMoverConfig | None = None,
    inline_csf: bool = True,
    host_embed_tokens: bool = True,
    zero_trim_hbm_cache: bool = True,
    pinned_full_layers: tuple[str, ...] = (),
    tiled_weights: bool = False,
) -> SM103Config:
    """Build a knapsack-allocated DeepSeek V4.1 SM103Config from per-layer routing counts."""
    if type(dspark) is not bool:
        raise ValueError("dspark must be a boolean")
    if dspark and (type(draft_layers) is not int or draft_layers < 1 or type(draft_experts) is not int or draft_experts < 1):
        raise ValueError("enabled dspark requires positive draft_layers and draft_experts")
    mover = (
        dynamic_mover
        if dynamic_mover is not None
        else DynamicExpertMoverConfig(
            worker_sm_count=8,
            spare_slots=2,
            promote_threshold=512,
            interval_steps=4,
            max_enqueues=1,
            max_score_multiplier=16,
            shadow_lookahead_distance=2,
            shadow_lookahead_max_prefetch=2,
        )
    )
    all_full = total_hbm_slots >= sum(len(v) for v in layer_route_counts.values())
    use_mover = None if all_full else mover
    target_placements = plan_knapsack_layer_placements(
        layer_route_counts,
        total_hbm_slots=total_hbm_slots,
        min_slots_per_layer=min_slots_per_layer,
        min_slots_by_layer=min_slots_by_layer,
        spare_slots=0 if use_mover is None else use_mover.spare_slots,
        all_movable=use_mover is not None,
        pinned_full_layers=pinned_full_layers,
        require_dynamic_layer=use_mover is not None,
    )
    placements = list(target_placements)
    if dspark:
        draft_placement = ExpertPlacement(draft_experts, (), tuple(range(draft_experts)))
        placements.extend((f"mtp.{i}.ffn", draft_placement) for i in range(draft_layers))
    return SM103Config(
        tuple(placements),
        host_lane_clusters=host_lane_clusters,
        prefill_staging=prefill_staging,
        execution="reference",
        context=context,
        dynamic_mover=use_mover,
        inline_csf=inline_csf,
        host_embed_tokens=host_embed_tokens,
        zero_trim_hbm_cache=bool(zero_trim_hbm_cache and use_mover is not None),
        tiled_weights=tiled_weights,
    )
