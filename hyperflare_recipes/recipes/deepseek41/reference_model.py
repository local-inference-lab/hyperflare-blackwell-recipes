# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compose reference target, draft and vision computation for Ignition capture."""

from dataclasses import dataclass

import torch
from torch import nn

from hyperflare_recipes.components.megamoe import MegaMoeGeometry, MegaMoeWorkspace
from hyperflare_recipes.components.megamoe_tiers import MegaMoeLayerLayout
from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tensor_metadata import record_numeric_tensor
from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
from hyperflare_recipes.recipes.deepseek41.reference_experts import ReferenceExperts


def _record_model_numeric_tensors(root):
    """Register learned, scale and derived numeric tensors with the core exporter."""
    def record(value):
        if isinstance(value, torch.Tensor) and value.is_cuda and value.layout == torch.strided:
            record_numeric_tensor(value)
            sf = getattr(value, "sf", None)
            if isinstance(sf, torch.Tensor):
                record(sf)
            for extra in getattr(value, "ue8m0_sf", ()):
                record(extra)

    for module in root.modules():
        for tensor in (*module._parameters.values(), *module._buffers.values()):
            if tensor is not None:
                record(tensor)
        for key, value in vars(module).items():
            if key in ("_parameters", "_buffers", "_modules", "operations", "delivery", "engram_runtime"):
                continue
            if isinstance(value, torch.Tensor):
                record(value)
            elif isinstance(value, tuple):
                for item in value:
                    if isinstance(item, torch.Tensor):
                        record(item)


@dataclass(frozen=True)
class ReferenceDeclaredWeights:
    """Semantic weight container pairing per-layer MegaMoE storage with reference modules."""

    layers: tuple
    draft_experts: tuple
    draft_heads: tuple
    model: object
    scales: tuple
    steering: object | None = None


def declare_reference_weights(model, *, zero_trim_layers=()):
    """Build the prepared-weight declaration matching target expert row bindings."""
    from hyperflare_recipes.components.megamoe_tiers import MegaMoeZeroTrimmedLayerWeights

    target_count = len(model.model.layers)
    draft_count = 0 if model.draft is None else len(model.draft.layers)
    trimmed = frozenset(zero_trim_layers)
    scales, seen_scales = [], set()
    for parameter in model.parameters():
        for extra in (getattr(parameter, "sf", None), *getattr(parameter, "ue8m0_sf", ())):
            if isinstance(extra, torch.Tensor) and extra.data_ptr() not in seen_scales:
                seen_scales.add(extra.data_ptr())
                scales.append(extra)
    seen_heads, derived_heads = set(), []
    for head in (
        getattr(model, "draft_head", None),
        getattr(model, "target_head", None),
        getattr(model, "markov_head", None),
    ):
        if head is not None and id(head) not in seen_heads:
            seen_heads.add(id(head))
            derived_heads.append(head)
    derived_heads = tuple(derived_heads)
    declared_layers = []
    for i in range(target_count):
        key = f"layers.{i}.ffn"
        w = model.experts.weights[key]
        if key in trimmed:
            declared_layers.append(
                MegaMoeZeroTrimmedLayerWeights(
                    shared=w.shared,
                    host_tier=w.host_tier,
                    csf_scales=w.csf_scales,
                    split_down=w.split_down,
                )
            )
        else:
            declared_layers.append(w)
    steering = getattr(model, "steering", None)
    roots = ReferenceDeclaredWeights(
        layers=tuple(declared_layers),
        draft_experts=tuple(model.experts.weights[f"mtp.{i}.ffn"] for i in range(draft_count)),
        draft_heads=derived_heads,
        model=model,
        scales=tuple(scales),
        steering=steering,
    )
    components = ["model", "scales"]
    if draft_count:
        components.insert(0, "draft_experts")
    if derived_heads:
        components.insert(0, "draft_heads")
    if steering is not None:
        components.append("steering")
    aliases = ()
    if draft_count:
        alias_list = [("weights.model.draft.embed_tokens.weight", "weights.model.model.embed_tokens.weight")]
        if getattr(model.lm_head, "weight", None) is not None:
            alias_list.append(("weights.model.draft.lm_head.weight", "weights.model.lm_head.weight"))
        aliases = tuple(alias_list)
    return declare_weights(roots, components=tuple(components), layers=("layers",), aliases=aliases)


@dataclass(frozen=True)
class ReferenceExpertPreparation:
    modules: dict
    weights: dict
    mover: object | None = None
    extra_host_regions: list = None

    @classmethod
    def load(cls, checkpoint, placements, *, target_rows, draft_rows=(), storage,
             kernel_cache, session, host_lane_clusters=4, dspark=True,
             dynamic_mover=None, compute_sm_count=0, inline_csf=False,
             tiled_weights=False):
        """Load all target/draft experts into explicit tiers using bounded batches.

        The caller owns the native storage context and retains this preparation
        until graph execution drains. Scale expansion preserves checkpoint bits;
        when ``inline_csf=True``, target layers keep compact 1-bit CSF scales in
        HBM and decode them inline inside MegaMoE.
        """
        from hyperflare_recipes.components.megamoe_tiers import (
            CsfLayerHandle, MegaMoeDynamicHostTier, MegaMoeLayerWeights, make_hbm_csf_control,
        )
        from hyperflare_recipes.components.megamoe_weights import (
            allocate_mxfp4_weights, allocate_mxfp4_weights_csf, has_mxfp4_csf_scales,
            load_mxfp4_csf_scales, load_mxfp4_weights_into, load_mxfp4_weights_only_into,
            load_shared_fp8_planes, pack_shared_fp8_planes,
        )
        from hyperflare_recipes.components.sm103_expert_mover import SM103ExpertMoverRuntime
        from ignition.preparation.persistent import persistent_copy

        model = ModelConfig.load(checkpoint.source.metadata_path)
        placements = dict(placements)
        required = [f"layers.{i}.ffn" for i in range(model.layers)]
        if dspark:
            required.extend(f"mtp.{i}.ffn" for i in range(model.draft.layers))
        if set(placements) != set(required):
            raise ValueError("reference preparation requires placements for every enabled target and draft layer")
        if not target_rows or (dspark and not draft_rows):
            raise ValueError("reference preparation requires row capacities for every enabled expert group")
        device = torch.device("cuda", storage.device)
        workspaces, modules, owners = {}, {}, {}
        dynamic_layers = []
        dynamic_warm_orders = []
        for name in required:
            draft = name.startswith("mtp.")
            rows = tuple(draft_rows if draft else target_rows)
            placement = placements[name]
            experts = model.draft.experts if draft else model.text["n_routed_experts"]
            if placement.experts != experts:
                raise ValueError(f"reference placement differs from checkpoint expert count: {name}")
            use_dynamic = dynamic_mover is not None and not draft and bool(placement.host)
            physical_rows = experts if use_dynamic else placement.physical_rows
            geometry = MegaMoeGeometry(physical_rows, max(rows),
                model.draft.top_k if draft else model.text["num_experts_per_tok"],
                model.text["hidden_size"], model.text["moe_intermediate_size"], model.text["n_shared_experts"])
            if geometry not in workspaces:
                workspaces[geometry] = MegaMoeWorkspace(geometry, device=device, kernel_cache=kernel_cache)
            ws = workspaces[geometry]
            with DirectWeightLoader(checkpoint.source, device, prefixes=(name + ".",)) as loader:
                layer_use_csf = bool(inline_csf) and not draft
                if layer_use_csf and not has_mxfp4_csf_scales(
                    loader, (f"{name}.experts.{e}" for e in range(experts)),
                    projection_names=("w1", "w3", "w2"), scale_name="scale",
                ):
                    raise ValueError(
                        f"{name}: inline_csf=True requires a uniform MXFP4 scale encoding across all {experts} experts"
                    )
                if use_dynamic:
                    from hyperflare_recipes.components.megamoe_weights import MegaMoeWeights

                    host_experts = placement.host
                    host_set = set(host_experts)
                    pinned_experts = tuple(e for e in placement.hbm if e not in host_set)
                    overlapped_hbm = tuple(e for e in placement.hbm if e in host_set)
                    internal_order = host_experts + pinned_experts
                    canonical_to_internal = [0] * experts
                    for internal_idx, canonical in enumerate(internal_order):
                        canonical_to_internal[canonical] = internal_idx
                    initial_hbm_canonical = pinned_experts + overlapped_hbm
                    initial_hbm_internal = tuple(canonical_to_internal[e] for e in initial_hbm_canonical)
                    hbm_slots = len(placement.hbm) + dynamic_mover.spare_slots
                    csf_scales = csf_desc = csf_handle = None
                    if layer_use_csf:
                        csf_scales, csf_desc = load_mxfp4_csf_scales(
                            loader,
                            [f"{name}.experts.{e}" for e in internal_order],
                            hidden_size=ws.geometry.hidden, intermediate_size=ws.geometry.intermediate,
                            device=device, projection_names=("w1", "w3", "w2"), scale_name="scale",
                        )
                        csf_handle = CsfLayerHandle(csf_desc, None)
                    tier = MegaMoeDynamicHostTier(
                        ws.geometry,
                        hbm_slots=hbm_slots,
                        initial_hbm_experts=initial_hbm_internal,
                        storage=storage,
                        name=name,
                        host_experts=len(host_experts),
                        host_lane_clusters=host_lane_clusters,
                        csf_desc=csf_desc,
                    )
                    if layer_use_csf:
                        load_mxfp4_weights_only_into(
                            loader,
                            [f"{name}.experts.{e}" for e in host_experts],
                            tier.cpu_weights,
                            hidden_size=ws.geometry.hidden, intermediate_size=ws.geometry.intermediate,
                            projection_names=("w1", "w3", "w2"),
                            tiled_weights=tiled_weights,
                        )
                        routed = allocate_mxfp4_weights_csf(
                            hbm_slots, ws.geometry.hidden, ws.geometry.intermediate, device=device,
                        )
                    else:
                        load_mxfp4_weights_into(
                            loader,
                            [f"{name}.experts.{e}" for e in host_experts],
                            tier.cpu_weights,
                            hidden_size=ws.geometry.hidden, intermediate_size=ws.geometry.intermediate,
                            projection_names=("w1", "w3", "w2"), scale_name="scale",
                            tiled_weights=tiled_weights,
                        )
                        routed = allocate_mxfp4_weights(hbm_slots, ws.geometry.hidden, ws.geometry.intermediate, device=device)
                    n_pinned = len(pinned_experts)
                    if n_pinned > 0:
                        pinned_view = MegaMoeWeights(
                            (routed.gate_up[0][:n_pinned], routed.gate_up[1] if layer_use_csf else routed.gate_up[1][:n_pinned]),
                            (routed.down[0][:n_pinned], routed.down[1] if layer_use_csf else routed.down[1][:n_pinned]),
                        )
                        if layer_use_csf:
                            load_mxfp4_weights_only_into(
                                loader,
                                [f"{name}.experts.{e}" for e in pinned_experts],
                                pinned_view,
                                hidden_size=ws.geometry.hidden, intermediate_size=ws.geometry.intermediate,
                                projection_names=("w1", "w3", "w2"),
                                tiled_weights=tiled_weights,
                            )
                        else:
                            load_mxfp4_weights_into(
                                loader,
                                [f"{name}.experts.{e}" for e in pinned_experts],
                                pinned_view,
                                hidden_size=ws.geometry.hidden, intermediate_size=ws.geometry.intermediate,
                                projection_names=("w1", "w3", "w2"), scale_name="scale",
                                tiled_weights=tiled_weights,
                            )
                    for dst, src_cpu in zip((*routed.gate_up, *routed.down), tier.host_views):
                        if dst.numel() == 0:
                            continue
                        for offset, canonical in enumerate(overlapped_hbm):
                            dst[n_pinned + offset].copy_(src_cpu[canonical_to_internal[canonical]].to(device))
                        dst[len(placement.hbm):].zero_()
                    shared = pack_shared_fp8_planes(load_shared_fp8_planes(
                        loader, name + ".shared_experts",
                        hidden_size=ws.geometry.hidden, intermediate_size=ws.geometry.intermediate,
                        block_size=tuple(model.quantization["weight_block_size"]),
                        projection_names=("w1", "w3", "w2"), scale_name="scale",
                    ))
                    expert_map = persistent_copy(torch.tensor(canonical_to_internal, dtype=torch.int32, device=device))
                    record_numeric_tensor(expert_map)
                    weights = MegaMoeLayerWeights(
                        routed, shared, ws, tier, expert_map,
                        host_experts, initial_hbm_canonical,
                        csf_scales=csf_scales, csf_handle=csf_handle,
                    )
                    dynamic_layers.append((tier, routed))
                    # Calibrated warm-fill order over movable internal IDs 0..len(host_experts)-1:
                    # initially resident movable experts first, followed by remaining cold host experts.
                    warm_hot = [canonical_to_internal[e] for e in overlapped_hbm]
                    warm_hot_set = set(warm_hot)
                    warm_seq = warm_hot + [i for i in range(len(host_experts)) if i not in warm_hot_set]
                    warm_tensor = persistent_copy(torch.tensor(warm_seq, dtype=torch.int32, device=device))
                    record_numeric_tensor(warm_tensor)
                    dynamic_warm_orders.append(warm_tensor)
                elif layer_use_csf and not placement.host:
                    # All-HBM target layer (e.g. L0) with inline 1-bit CSF scales.
                    csf_scales, csf_desc = load_mxfp4_csf_scales(
                        loader,
                        [f"{name}.experts.{e}" for e in placement.hbm],
                        hidden_size=ws.geometry.hidden, intermediate_size=ws.geometry.intermediate,
                        device=device, projection_names=("w1", "w3", "w2"), scale_name="scale",
                    )
                    routed = allocate_mxfp4_weights_csf(
                        len(placement.hbm), ws.geometry.hidden, ws.geometry.intermediate, device=device,
                    )
                    load_mxfp4_weights_only_into(
                        loader,
                        [f"{name}.experts.{e}" for e in placement.hbm],
                        routed,
                        hidden_size=ws.geometry.hidden, intermediate_size=ws.geometry.intermediate,
                        projection_names=("w1", "w3", "w2"),
                        tiled_weights=tiled_weights,
                    )
                    shared = pack_shared_fp8_planes(load_shared_fp8_planes(
                        loader, name + ".shared_experts",
                        hidden_size=ws.geometry.hidden, intermediate_size=ws.geometry.intermediate,
                        block_size=tuple(model.quantization["weight_block_size"]),
                        projection_names=("w1", "w3", "w2"), scale_name="scale",
                    ))
                    mapping = [0] * experts
                    for row, canonical in enumerate(placement.hbm):
                        mapping[canonical] = row
                    expert_map = persistent_copy(torch.tensor(mapping, dtype=torch.int32, device=device))
                    record_numeric_tensor(expert_map)
                    csf_control = make_hbm_csf_control(experts, csf_desc, device=device)
                    weights = MegaMoeLayerWeights(
                        routed, shared, ws, None, expert_map,
                        (), placement.hbm,
                        csf_scales=csf_scales, csf_handle=CsfLayerHandle(csf_desc, csf_control),
                    )
                else:
                    layout = MegaMoeLayerLayout(ws, placement.host, placement.hbm,
                                                storage, host_lane_clusters)
                    weights = layout.load(loader, (f"{name}.experts.{i}" for i in range(experts)),
                        shared_prefix=name + ".shared_experts", block_size=tuple(model.quantization["weight_block_size"]),
                        projection_names=("w1", "w3", "w2"), name=name, tiled_weights=tiled_weights)
                weight = loader.load_tensor(name + ".gate.weight")
                bias = loader.load_tensor(name + ".gate.bias")
                image_bias = loader.load_tensor(name + ".gate.bias_vl") if model.vision is not None else None
            owners[name] = weights
            modules[name] = ReferenceExperts.prepare(weights, rows, weight=weight, bias=bias, image_bias=image_bias,
                scaling=model.text["routed_scaling_factor"], scoring_func=model.text["scoring_func"],
                clamp=model.text["swiglu_limit"], session=session, name=name,
                compute_sm_count=compute_sm_count, tiled_weights=tiled_weights)
            if modules[name].placement.data_ptr() != weights.expert_map.data_ptr():
                raise RuntimeError(f"reference router placement lost its tier mapping alias: {name}")
        mover = None
        if dynamic_layers:
            mover = SM103ExpertMoverRuntime(
                dynamic_layers,
                storage=storage,
                kernel_cache=kernel_cache,
                worker_sm_count=dynamic_mover.worker_sm_count,
                queue_capacity=dynamic_mover.queue_capacity,
                warm_orders=dynamic_warm_orders,
                elastic_reserved_spares=dynamic_mover.spare_slots,
            )
            mover.attach_predictors(dynamic_mover.predictor_config())
        return cls(modules, owners, mover=mover, extra_host_regions=[])

    def close_host_regions(self):
        """Release mapped host weights after every reader and graph has drained."""
        if self.mover is not None:
            self.mover.close()
        for weights in self.weights.values():
            if weights.host_tier is not None:
                for region in weights.host_tier.regions:
                    region.close()
        if self.extra_host_regions:
            for region in self.extra_host_regions:
                region.close()


def relocate_embed_tokens_to_host(model, storage) -> None:
    """Move embed_tokens.weight into mapped Grace HOST_NUMA storage to reclaim ~1.23 GiB HBM."""
    weight = model.model.embed_tokens.weight
    shape = tuple(weight.shape)
    dtype = weight.dtype
    region = storage.host_allocate("model.embed_tokens.weight", (weight.numel(),), dtype)
    region.host_view.view(shape).copy_(weight.detach().to("cpu"))
    host_param = nn.Parameter(region.device_view.view(shape), requires_grad=False)
    record_numeric_tensor(host_param)
    model.model.embed_tokens.weight = host_param
    if getattr(model, "draft", None) is not None and getattr(model.draft, "embed_tokens", None) is not None:
        model.draft.embed_tokens.weight = host_param
    if model.experts is not None and model.experts.extra_host_regions is not None:
        model.experts.extra_host_regions.append(region)
    else:
        pending = getattr(model, "_pending_extra_host_regions", None)
        if pending is None:
            pending = []
            model._pending_extra_host_regions = pending
        pending.append(region)
    del weight


REFERENCE_YOCO_MIN_KEEP_TOKENS = 144


def reference_yoco_keep_tokens(n_prefill_layer, num_layers, window_size, verification_width, prefill_tokens):
    """Return the 16-aligned YOCO consumer suffix width when CED truncation applies."""
    if not 0 < n_prefill_layer < num_layers:
        return None
    keep = max(REFERENCE_YOCO_MIN_KEEP_TOKENS, (window_size + verification_width - 1 + 15) // 16 * 16)
    return keep if prefill_tokens > keep else None


def _restore_reference_process_globals(compute_sm_count: int = 0) -> None:
    """Initialize process-global single-rank DeepInfer and DeepGEMM state in compile workers."""
    try:
        from deepinfer.model_executor.parallel_utils.parallel_state import PG
        from deepinfer.timer import cpu_timer, cuda_graph_timer, cuda_timer
    except ImportError:
        pass
    else:
        cpu_timer.active = cuda_graph_timer.active = cuda_timer.active = False
        if PG.world is None:
            PG.initialize_local()
    try:
        from deepinfer.model_executor.layers import index_ops
    except ImportError:
        pass
    else:
        if not getattr(index_ops, "_sm103_dsa_patched", False):
            def _sm103_metadata_size(candidates, dtype, block_size, paged, sms):
                assert dtype in (torch.int8, torch.float8_e4m3fn)
                rows, blocks = candidates.shape
                assert 0 < blocks <= 4096 and blocks % 4 == 0 and block_size in (8, 16)
                split_kv = 256 if rows <= 16 else (640 if dtype == torch.int8 else 512)
                per_split = split_kv // block_size
                splits = (
                    rows * ((blocks + per_split - 1) // per_split)
                    if paged
                    else ((rows + 1) // 2) * ((2 * blocks + per_split - 1) // per_split)
                )
                return 16 + splits * (16 + per_split * 8) + index_ops._align(splits, sms) * 16

            index_ops._metadata_size = _sm103_metadata_size
            index_ops._sm103_dsa_patched = True
    try:
        from deepinfer.model_executor.models.v4_modules.index_attn import MQA
    except ImportError:
        pass
    else:
        if not getattr(MQA, "_sm103_dsa_patched", False):
            def _short_ctx_iota_kv_index(self, klen, block_tables, compressed_block_size):
                """Build paged physical KV slots [0..klen-1] padded with -1 without MQA scoring."""
                rows = klen.shape[0]
                device = klen.device
                logical = torch.arange(
                    self.topk_tokens, dtype=torch.int32, device=device
                ).unsqueeze(0).expand(rows, -1)
                valid = logical < klen.unsqueeze(1)
                safe_logical = torch.where(valid, logical, 0)
                logical_block = torch.div(safe_logical, compressed_block_size, rounding_mode="floor")
                phys_block = block_tables.gather(1, logical_block.long()).to(torch.int32)
                phys_slots = phys_block * compressed_block_size + (safe_logical % compressed_block_size)
                return torch.where(valid, phys_slots, -1).to(torch.int32)

            def _host_short_ctx_bound(self, input_metadata):
                """Return True when host metadata guarantees klen <= topk_tokens without device sync."""
                max_klen_map = getattr(input_metadata, "max_klen_by_ratio", None)
                if max_klen_map is not None and self.ratio_key in max_klen_map:
                    return int(max_klen_map[self.ratio_key]) <= self.topk_tokens
                max_klen = getattr(input_metadata, "max_klen", None)
                if max_klen is not None:
                    return (int(max_klen) // self.kv_compress_ratio) <= self.topk_tokens
                return False

            _orig_topk_decode = MQA._topk_decode

            def _sm103_topk_decode(self, q_fp8or4, q_sf, weights, kv_cache, input_metadata,
                                   cross_layer_runtime=None):
                klen = input_metadata.klen[self.ratio_key]
                compressed_block_size = kv_cache.shape[1]
                if self._host_short_ctx_bound(input_metadata):
                    return self._short_ctx_iota_kv_index(klen, input_metadata.block_tables, compressed_block_size)
                return _orig_topk_decode(
                    self, q_fp8or4, q_sf, weights, kv_cache, input_metadata, cross_layer_runtime
                )

            MQA._short_ctx_iota_kv_index = _short_ctx_iota_kv_index
            MQA._host_short_ctx_bound = _host_short_ctx_bound
            MQA._topk_decode = _sm103_topk_decode
            MQA._sm103_dsa_patched = True
    if torch.cuda.is_available():
        try:
            import deep_gemm
        except ImportError:
            pass
        else:
            deep_gemm.set_pdl(True)
            # Dynamo guard unpickling can leave _compute_sm_count as a non-int sentinel (e.g. _Missing).
            if (
                isinstance(compute_sm_count, int)
                and not isinstance(compute_sm_count, bool)
                and compute_sm_count > 0
            ):
                deep_gemm.set_num_sms(compute_sm_count)


def prepare_target_head_projection(model, rows: int, *, device, session, workspace, name: str):
    """Prepare a functional quantized target-head projection when ``model.target_head`` is bound."""
    target_head = getattr(model, "target_head", None)
    if target_head is None:
        return None, torch.float32
    from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

    source = torch.empty((rows, model.cfg.hidden_size), dtype=torch.bfloat16, device=device)
    output = torch.empty((rows, model.cfg.vocab_size), dtype=torch.bfloat16, device=device)
    projection = PreparedVocabularyProjection(
        source, target_head, output, output, runtime=None, session=session,
        coordinator=None, name=name, workspace=workspace, gather=False,
    ).functional(session=session)
    return projection, torch.bfloat16


class ReferenceModel(nn.Module):
    """Own the original computation with Flare expert and Engram storage bindings.

    This is a preparation/capture component. Sampling, accepted-state commit,
    vision input packing and native graph publication belong to the enclosing
    recipe. Construction consumes reference parameter storage; it cannot be
    retried with the same parameter tree after a partial failure.
    """

    def __init__(self, parameters, experts, delivery, *, execution, context,
                 request_capacity, prefill_tokens, verification_tokens, yoco_keep_tokens=None):
        from deepinfer import AttrDict
        from deepinfer.engine.engine_type import EngineType
        from deepinfer.hugging_face import build_mm_processor, load_processor_config
        from deepinfer.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
        from deepinfer.model_executor.models.deepseek import DeepseekModel
        from deepinfer.model_executor.models.deepseek_vl import DeepseekVLForCausalLM
        from deepinfer.model_executor.models.mtp.dflash import DFlash
        from deepinfer.model_executor.models.v4_modules.cross_layer import build_shared_layer_topology
        from deepinfer.model_executor.models.vision_encoder.vl_aligner import VisionLanguageInstructTuner
        from deepinfer.timer import cpu_timer, cuda_graph_timer, cuda_timer

        super().__init__()
        cpu_timer.active = cuda_graph_timer.active = cuda_timer.active = False
        if not parameters.loaded or parameters.assembled:
            raise ValueError("reference model requires loaded, unconsumed parameters")
        if (any(type(value) is not int or value < 1 for value in
                (context, request_capacity, prefill_tokens, verification_tokens))
                or prefill_tokens > context or execution.draft_tokens < 0):
            raise ValueError("reference assembly requires positive capacities within the context limit")
        if yoco_keep_tokens is None:
            if execution.yoco_prefill_truncation != "off":
                raise ValueError("reference YOCO compaction requires an explicit suffix token capacity")
        elif (type(yoco_keep_tokens) is not int or execution.yoco_prefill_truncation != "compact"
                or yoco_keep_tokens < parameters.config.gpt.window_size[0] + execution.draft_tokens
                or yoco_keep_tokens >= prefill_tokens):
            raise ValueError("reference YOCO suffix capacity must cover the sliding-window ring within prefill chunks")
        self.yoco_keep_tokens = yoco_keep_tokens
        self._compute_sm_count = 0
        self.expert_stagers = {}
        self.stage_min_rows = 1024
        self.draft_head = None
        self.target_head = None
        self.markov_head = None
        self.steering = None
        self._active_steering_scales = None
        cfg = AttrDict(parameters.config.gpt, runtime_max_model_len=context,
            max_num_seqs=request_capacity, max_num_batched_tokens=max(prefill_tokens, verification_tokens),
            max_num_decoding_tokens=verification_tokens, max_num_prefilling_tokens=prefill_tokens,
            engine_type=EngineType.NORMAL)
        target_keys = [f"layers.{i}.ffn" for i in range(cfg.num_hidden_layers)]
        draft_keys = ([f"mtp.{i}.ffn" for i in range(cfg.num_nextn_predict_layers)]
                      if execution.draft_tokens else [])
        if experts is not None and set(experts.modules) != set(target_keys + draft_keys):
            raise ValueError("reference model requires every prepared target and draft expert module")
        cfg.vision = parameters.config.vl_aligner.vision.params
        cfg.aligner = parameters.config.vl_aligner.aligner.params
        processor = build_mm_processor(load_processor_config(parameters.checkpoint.source.metadata_path))
        DeepseekVLForCausalLM.derive_image_transform_cfg(processor.image_processor, cfg)
        self.cfg, self.experts, self.delivery = cfg, experts, delivery
        parameters.assembled = True
        sources = parameters.model.module.module
        total_layers = cfg.num_hidden_layers + (cfg.num_nextn_predict_layers if execution.draft_tokens else 0)
        topology = build_shared_layer_topology(cfg, total_layers)
        target_mlps = ([experts.modules[key] for key in target_keys]
                       if experts is not None else [nn.Identity() for _ in target_keys])
        draft_mlps = ([experts.modules[key] for key in draft_keys]
                      if experts is not None else [nn.Identity() for _ in draft_keys])
        self.model = DeepseekModel(sources[:cfg.num_hidden_layers + 1], sources[cfg.num_hidden_layers + 1],
            cfg, execution.draft_tokens, topology,
            prepared_mlps=target_mlps, execution=execution)
        self.lm_head = ParallelLMHead(cfg.vocab_size, cfg.hidden_size,
            weight=sources[cfg.num_hidden_layers + 1].shared_head.head.weight)
        self.draft = (DFlash(parameters.model, cfg, self.model.embed_tokens, self.lm_head,
            prepared_mlps=draft_mlps, execution=execution)
            if execution.draft_tokens else None)
        layers = [self.model.layers[index].engram for index in cfg.engram.engram_layer_ids]
        delivery.bind(layers)
        self.model.engram_runtime = delivery
        with torch.device(self.lm_head.weight.device):
            self.vision_language_tuner = VisionLanguageInstructTuner(cfg, sources[0],
                vision_source=parameters.model.vision_pipeline.aligner)
        _record_model_numeric_tensors(self)

    def attach_experts(self, experts: ReferenceExpertPreparation) -> None:
        """Bind prepared target and draft expert modules after ordinary-parameter assembly."""
        target_keys = [f"layers.{i}.ffn" for i in range(self.cfg.num_hidden_layers)]
        draft_keys = ([f"mtp.{i}.ffn" for i in range(self.cfg.num_nextn_predict_layers)]
                      if self.draft is not None else [])
        if set(experts.modules) != set(target_keys + draft_keys):
            raise ValueError("reference model requires every prepared target and draft expert module")
        self.experts = experts
        pending = getattr(self, "_pending_extra_host_regions", None)
        if pending and experts.extra_host_regions is not None:
            experts.extra_host_regions.extend(pending)
            pending.clear()
        for index, key in enumerate(target_keys):
            self.model.layers[index].mlp = experts.modules[key]
        if self.draft is not None:
            for index, key in enumerate(draft_keys):
                self.draft.layers[index].mlp = experts.modules[key]
        _record_model_numeric_tensors(self)

    def _special_image_token_mask(self, input_ids):
        from deepinfer.model_executor.models.deepseek_vl import DeepseekVLForCausalLM

        return DeepseekVLForCausalLM._special_image_token_mask(self, input_ids)

    def bind_draft_heads(self, *, draft_head=None, target_head=None, markov_head=None):
        """Attach quantized target/draft vocabulary or Markov heads derived from checkpoint weights."""
        if (draft_head is not None or markov_head is not None) and self.draft is None:
            raise ValueError("derived draft heads require an enabled draft model")
        if markov_head is not None and not self.draft.enable_markov:
            raise ValueError("derived Markov head requires an enabled Markov head")
        self.draft_head = draft_head
        self.target_head = target_head
        self.markov_head = markov_head
        for obj in (draft_head, target_head, markov_head):
            if obj is None:
                continue
            for value in vars(obj).values():
                if isinstance(value, torch.Tensor):
                    record_numeric_tensor(value)
        if target_head is not None and getattr(self.lm_head, "weight", None) is not None:
            # Release the BF16 checkpoint weight once the quantized target head replaces it.
            self.lm_head.register_parameter("weight", None)

    def bind_steering(self, steering) -> None:
        """Attach runtime per-layer steering to target attention and combined FFN outputs."""
        from hyperflare_recipes.components.sm103_mhc_overlap import (
            _OverlappedAttnNorm,
            _OverlappedFFNNorm,
        )

        if steering is None:
            return
        self.steering = steering
        layers = self.model.layers
        yoco_boundary = getattr(self.model, "yoco_boundary_layer_idx", None)
        for index, layer_steering in steering.layers.items():
            layer = layers[index]
            attn_fused_norm = None
            ffn_norm = getattr(layer, "ffn_norm_forward", None)
            if isinstance(ffn_norm, _OverlappedFFNNorm) and ffn_norm.attach_steering(layer_steering):
                attn_fused_norm = ffn_norm
            if not isinstance(layer.self_attn.forward, _SteeredReferenceAttentionForward):
                layer.self_attn.forward = _SteeredReferenceAttentionForward(
                    layer.self_attn, layer_steering, self, fused_norm=attn_fused_norm,
                )
            mlp_fused_norm = None
            next_is_yoco = yoco_boundary is not None and (index + 1) == yoco_boundary
            if index + 1 < len(layers):
                next_layer = layers[index + 1]
                next_attn_norm = getattr(next_layer, "attn_norm_forward", None)
                if (getattr(next_layer, "engram", None) is None
                        and isinstance(next_attn_norm, _OverlappedAttnNorm)
                        and next_attn_norm.attach_steering(layer_steering)):
                    mlp_fused_norm = next_attn_norm
            if not isinstance(layer.mlp.forward, _SteeredReferenceMlpForward):
                layer.mlp.forward = _SteeredReferenceMlpForward(
                    layer.mlp, layer_steering, self,
                    fused_norm=mlp_fused_norm, next_is_yoco_boundary=next_is_yoco,
                )

    def bind_prefill_staging(self, expert_stagers, *, min_rows=1024):
        """Attach prepared double-buffered cold-expert stagers for prompt execution."""
        if type(min_rows) is not int or min_rows < 1:
            raise ValueError("prefill staging requires a positive row threshold")
        self.expert_stagers = dict(expert_stagers)
        self.stage_min_rows = min_rows

    def bind_low_latency_fp8_projections(self, *, target_rows, draft_rows=(), session, kernel_cache=None):
        """Wrap eligible FP8 attention and draft projections with tuned SM103 GEMMs for M <= 192."""
        from deepinfer.model_executor.layers.linear import ReplicatedLinear
        from ignition.preparation.persistent import persistent_copy
        from hyperflare_recipes.components.sm103_batched_wv import bind_sm103_batched_wv
        from hyperflare_recipes.components.sm103_projection import (
            LOW_LATENCY_FP8_MAX_ROWS, LowLatencyFP8Linear, is_sm103,
        )

        if not is_sm103(self.model.embed_tokens.weight.device):
            return
        small_target = tuple(sorted({r for r in target_rows if 1 <= r <= LOW_LATENCY_FP8_MAX_ROWS}))
        small_draft = tuple(sorted({r for r in draft_rows if 1 <= r <= LOW_LATENCY_FP8_MAX_ROWS}))

        def wrap_linear(owner, attr, rows, full_name, *, pre_swizzled_input=False, bf16_input=False):
            mod = getattr(owner, attr, None)
            if (isinstance(mod, ReplicatedLinear)
                    and mod.weight.dtype == torch.float8_e4m3fn
                    and mod.bias is None and not mod.use_fp32_output
                    and mod.input_size % 128 == 0 and mod.output_size % 128 == 0):
                setattr(owner, attr, LowLatencyFP8Linear(
                    mod, rows, session=session, name=full_name,
                    pre_swizzled_input=pre_swizzled_input, bf16_input=bf16_input,
                    kernel_cache=kernel_cache,
                ))

        yoco_boundary = self.model.yoco_boundary_layer_idx
        can_fuse_yoco_swa = (
            bool(small_target)
            and yoco_boundary is not None
            and 0 < yoco_boundary < len(self.model.layers)
            and all(
                getattr(layer.self_attn, "yoco_swa_share_hidden", False)
                and isinstance(getattr(layer.self_attn, "kv_swa_proj", None), ReplicatedLinear)
                and layer.self_attn.kv_swa_proj.weight.dtype == torch.float8_e4m3fn
                and layer.self_attn.kv_swa_proj.bias is None
                and not layer.self_attn.kv_swa_proj.use_fp32_output
                for layer in self.model.layers[yoco_boundary:]
            )
            and isinstance(getattr(self.model.layers[yoco_boundary].self_attn, "q_a_kv_swa_proj", None), ReplicatedLinear)
        )

        def wrap_attention(attn, rows, prefix, *, skip_kv_swa=False):
            if not rows:
                return
            for attr, pre_swz, bf16_in in (
                ("q_a_kv_swa_proj", True, False),
                ("q_a_kv_proj", True, False),
                ("kv_swa_proj", True, True),
                ("q_b_proj", True, False),
                ("out_proj", False, False),
            ):
                if skip_kv_swa and attr == "kv_swa_proj":
                    continue
                wrap_linear(attn, attr, rows, f"{prefix}.{attr}",
                            pre_swizzled_input=pre_swz, bf16_input=bf16_in)

        if can_fuse_yoco_swa:
            producer_attn = self.model.layers[yoco_boundary].self_attn
            consumer_attns = [layer.self_attn for layer in self.model.layers[yoco_boundary:]]
            q_base = producer_attn.q_a_kv_swa_proj
            all_weights = [q_base.weight, *(attn.kv_swa_proj.weight for attn in consumer_attns)]
            merged_data = persistent_copy(torch.cat([w.data for w in all_weights], dim=0))
            merged_sf = persistent_copy(torch.cat([w.sf for w in all_weights], dim=0))
            merged_w = nn.Parameter(merged_data, requires_grad=False)
            merged_w.sf = merged_sf
            record_numeric_tensor(merged_data)
            record_numeric_tensor(merged_sf)
            merged_base = ReplicatedLinear(
                q_base.input_size,
                merged_w.shape[0],
                weight=merged_w,
            )
            fused_proj = LowLatencyFP8Linear(
                merged_base, small_target, session=session,
                name=f"layers.{yoco_boundary}.attn.fused_yoco_q_a_swa_proj",
                pre_swizzled_input=True, bf16_input=False, kernel_cache=kernel_cache,
            )
            holder = _YocoSwaBankHolder()
            target_row_set = frozenset(small_target)
            producer_attn._project_q_and_swa = _FusedYocoProducerProjectQAndSwa(
                producer_attn, fused_proj, int(producer_attn.q_lora_rank),
                int(producer_attn.qk_head_dim), len(consumer_attns), target_row_set, holder,
            )
            last_idx = len(consumer_attns) - 1
            for offset, c_attn in enumerate(consumer_attns[1:], start=1):
                c_attn._project_q_and_swa = _FusedYocoConsumerProjectQAndSwa(
                    c_attn, offset, offset == last_idx, holder,
                )

        for index, layer in enumerate(self.model.layers):
            wrap_attention(layer.self_attn, small_target, f"layers.{index}.attn",
                           skip_kv_swa=(can_fuse_yoco_swa and index >= yoco_boundary))
            bind_sm103_batched_wv(
                layer.self_attn, small_target, session=session,
                name=f"layers.{index}.attn.wv", kernel_cache=kernel_cache,
            )
            if layer.engram is not None and small_target:
                proj = getattr(layer.engram, "fused_kv_projection", None)
                if hasattr(proj, "bind_low_latency_fp8"):
                    proj.bind_low_latency_fp8(
                        small_target, session=session,
                        name=f"layers.{index}.engram.fused_kv_projection",
                        kernel_cache=kernel_cache,
                    )
                else:
                    wrap_linear(layer.engram, "fused_kv_projection", small_target,
                                f"layers.{index}.engram.fused_kv_projection", pre_swizzled_input=False)
        if self.draft is not None:
            if small_target:
                wrap_linear(self.draft, "projection", small_target, "mtp.projection",
                            pre_swizzled_input=True, bf16_input=True)
                wrap_linear(self.draft, "main_kv_proj", small_target, "mtp.main_kv_proj",
                            pre_swizzled_input=True, bf16_input=False)
            if small_draft:
                for index, layer in enumerate(self.draft.layers):
                    wrap_attention(layer.self_attn, small_draft, f"mtp.{index}.attn")
                    bind_sm103_batched_wv(
                        layer.self_attn, small_draft, session=session,
                        name=f"mtp.{index}.attn.wv", kernel_cache=kernel_cache,
                    )

    def bind_sm103_decode_optimizations(self, *, target_rows, draft_rows=(), kernel_cache,
                                        session, stream_overlap: bool = True, compute_sm_count: int = 0,
                                        dynamic_mover=None, shadow_weights=None):
        """Bind SM103 direct F8_128x4 norms, fused decode attention, and overlapped mHC seams.

        Returns non-picklable lifetime owners (auxiliary CUDA streams and shared workspaces)
        for the caller to retain in ``PreparedModel.resources``.
        """
        from deepinfer.model_executor.layers.layernorm import RMSNorm
        from hyperflare_recipes.components.mega_attention import (
            MEGA_ATTENTION_MAX_ROWS, MegaAttentionDecoder, MegaAttentionWorkspace,
        )
        from hyperflare_recipes.components.sm103_mhc_overlap import (
            MHC_SEAM_MAX_ROWS, FastRMSNormF8, bind_engram_mhc_fusion,
            bind_indexer_kv_overlap, bind_mhc_overlap_layer,
            bind_sm103_prefill_optimizations, bind_swa_kv_overlap,
        )
        from hyperflare_recipes.components.sm103_projection import is_sm103
        from hyperflare_recipes.components.sm103_router import SM103RouterWorkspace, supports_sm103_router

        device = self.model.embed_tokens.weight.device
        if not is_sm103(device):
            return ()
        self._compute_sm_count = int(compute_sm_count)
        _restore_reference_process_globals(self._compute_sm_count)
        resources = []
        small_target = tuple(sorted({r for r in target_rows if 1 <= r <= MHC_SEAM_MAX_ROWS}))
        small_draft = tuple(sorted({r for r in draft_rows if 1 <= r <= MHC_SEAM_MAX_ROWS}))
        attn_rows = tuple(r for r in small_target if r <= MEGA_ATTENTION_MAX_ROWS)
        swa_target_rows = tuple(r for r in small_target if r <= MEGA_ATTENTION_MAX_ROWS)
        swa_draft_rows = tuple(r for r in small_draft if r <= MEGA_ATTENTION_MAX_ROWS)
        yoco_boundary = self.model.yoco_boundary_layer_idx

        def wrap_rmsnorm(owner, norm_attr, consumer, rows, full_name, *, return_bf16=False):
            norm = getattr(owner, norm_attr, None)
            if (rows and isinstance(norm, RMSNorm) and norm.use_fp8
                    and norm.weight.dtype == torch.bfloat16 and norm.weight.numel() % 128 == 0
                    and consumer is not None and hasattr(consumer, "prefers_f8_128x4_scales")):
                setattr(owner, norm_attr, FastRMSNormF8(
                    norm, consumer, rows, session=session, name=full_name, return_bf16=return_bf16,
                    kernel_cache=kernel_cache))

        for index, layer in enumerate(self.model.layers):
            wrap_rmsnorm(layer.self_attn, "q_a_norm", getattr(layer.self_attn, "q_b_proj", None),
                         small_target, f"layers.{index}.attn.q_a_norm")
            if index == 0 or layer.engram is not None or not stream_overlap:
                attn_consumer = (getattr(layer.self_attn, "q_a_kv_swa_proj", None)
                                 or getattr(layer.self_attn, "q_a_kv_proj", None))
                wrap_rmsnorm(layer, "attn_layernorm", attn_consumer, small_target,
                             f"layers.{index}.attn_layernorm", return_bf16=True)
        if self.draft is not None:
            wrap_rmsnorm(self.draft, "projection_norm", getattr(self.draft, "main_kv_proj", None),
                         small_target, "mtp.projection_norm")
            for index, layer in enumerate(self.draft.layers):
                wrap_rmsnorm(layer.self_attn, "q_a_norm", getattr(layer.self_attn, "q_b_proj", None),
                             small_draft, f"mtp.{index}.attn.q_a_norm")
                if index == 0 or not stream_overlap:
                    attn_consumer = (getattr(layer.self_attn, "q_a_kv_swa_proj", None)
                                     or getattr(layer.self_attn, "q_a_kv_proj", None))
                    wrap_rmsnorm(layer, "attn_layernorm", attn_consumer, small_draft,
                                 f"mtp.{index}.attn_layernorm", return_bf16=True)

        all_attn_rows = (*attn_rows, *swa_target_rows, *swa_draft_rows)
        if all_attn_rows and kernel_cache is not None:
            workspace = MegaAttentionWorkspace(
                max(all_attn_rows), device=device, compute_sm_count=compute_sm_count)
            resources.append(workspace)
            for index, layer in enumerate(self.model.layers):
                attn = layer.self_attn
                has_comp = bool(getattr(attn, "has_packed_kv", False) and getattr(attn, "is_sparse", False))
                is_pure_swa = bool(getattr(attn, "use_swa", False) and not getattr(attn, "has_packed_kv", False))
                layer_rows = attn_rows if has_comp else (swa_target_rows if is_pure_swa else ())
                if not (layer_rows and getattr(attn, "use_swa", False)
                        and getattr(attn, "use_fused_norm_rope_attn_rope_cast", False)
                        and not getattr(attn, "use_q_b_norm", True)
                        and attn.num_heads == 64 and attn.qk_head_dim == 512
                        and attn.qk_rope_head_dim == 64 and attn.n_wv_group == 8
                        and not attn.rotary_emb.is_neox_style
                        and attn.rotary_emb.cos_sin_cache.dtype == torch.float32
                        and attn.attn_sink_params is not None
                        and attn.attn_sink_params.dtype == torch.float32):
                    continue
                decoder = MegaAttentionDecoder(
                    layer_rows, scale=attn.softmax_scale, workspace=workspace,
                    kernel_cache=kernel_cache, session=session,
                    name=f"layers.{index}.mega_attn", compressed=has_comp,
                    swa_width=attn.window_size,
                    comp_width=attn.layer_cfg.get("index_topk", 512) if has_comp else 0,
                    token_interleaved=True, compute_sm_count=compute_sm_count,
                )
                resources.append(decoder)
                attn._decode_attention = _BoundMegaDecodeAttention(attn, decoder)
            if self.draft is not None and swa_draft_rows:
                for index, layer in enumerate(self.draft.layers):
                    attn = layer.self_attn
                    if not (getattr(attn, "use_fused_norm_rope_attn_rope_cast", False)
                            and not getattr(attn, "use_q_b_norm", True)
                            and attn.num_heads == 64 and attn.qk_head_dim == 512
                            and attn.qk_rope_head_dim == 64 and attn.n_wv_group == 8
                            and not attn.rotary_emb.is_neox_style
                            and attn.rotary_emb.cos_sin_cache.dtype == torch.float32
                            and attn.attn_sink_params is not None
                            and attn.attn_sink_params.dtype == torch.float32):
                        continue
                    decoder = MegaAttentionDecoder(
                        swa_draft_rows, scale=attn.softmax_scale, workspace=workspace,
                        kernel_cache=kernel_cache, session=session,
                        name=f"mtp.{index}.mega_attn", compressed=False,
                        swa_width=self.draft.window_size, comp_width=0,
                        token_interleaved=True, compute_sm_count=compute_sm_count,
                    )
                    resources.append(decoder)
                    attn._mega_swa_decoder = decoder

        router_target = tuple(r for r in small_target if r <= 64)
        router_draft = tuple(r for r in small_draft if r <= 64)
        if kernel_cache is not None and (router_target or router_draft):
            router_layers = []
            for index, layer in enumerate(self.model.layers):
                mlp = layer.mlp
                if hasattr(mlp, "bind_sm103_router") and router_target:
                    first_op = next(iter(mlp.operations.values()))
                    g = first_op.workspace.geometry
                    if supports_sm103_router(int(mlp.weight.shape[0]), int(g.hidden), int(g.top_k)):
                        router_layers.append((mlp, router_target, f"layers.{index}.router"))
            if self.draft is not None and router_draft:
                for index, layer in enumerate(self.draft.layers):
                    mlp = layer.mlp
                    if hasattr(mlp, "bind_sm103_router"):
                        first_op = next(iter(mlp.operations.values()))
                        g = first_op.workspace.geometry
                        if supports_sm103_router(int(mlp.weight.shape[0]), int(g.hidden), int(g.top_k)):
                            router_layers.append((mlp, router_draft, f"mtp.{index}.router"))
            if router_layers:
                max_router_rows = max(max(rows) for _, rows, _ in router_layers)
                max_router_experts = max(int(mlp.weight.shape[0]) for mlp, _, _ in router_layers)
                router_ws = SM103RouterWorkspace(
                    max_rows=max_router_rows, max_experts=max_router_experts, device=device,
                )
                resources.append(router_ws)
                for mlp, rows, rname in router_layers:
                    plans = mlp.bind_sm103_router(
                        rows, workspace=router_ws, kernel_cache=kernel_cache,
                        session=session, name=rname,
                    )
                    resources.extend(plans)

        if stream_overlap and (small_target or small_draft):
            aux_stream = torch.cuda.Stream(device=device, priority=-1)
            aux_swa_stream = torch.cuda.Stream(device=device, priority=-1)
            aux_kv_stream = torch.cuda.Stream(device=device)
            self._sm103_aux_stream = aux_stream
            self._sm103_aux_swa_stream = aux_swa_stream
            self._sm103_aux_kv_stream = aux_kv_stream
            resources.extend((aux_stream, aux_swa_stream, aux_kv_stream))
            num_layers = len(self.model.layers)
            for index, layer in enumerate(self.model.layers):
                allow_attn = index > 0 and layer.engram is None
                join_after = (index == num_layers - 1 or (yoco_boundary is not None and index == yoco_boundary - 1))
                bind_mhc_overlap_layer(
                    layer, small_target, aux_stream=aux_stream, session=session,
                    name=f"layers.{index}", allow_attn_overlap=allow_attn,
                    allow_ffn_overlap=True, join_after_forward=join_after, is_draft=False,
                    kernel_cache=kernel_cache,
                )
                bind_swa_kv_overlap(layer.self_attn, small_target, aux_stream=aux_swa_stream, is_draft=False)
                bind_indexer_kv_overlap(layer.self_attn, small_target, aux_kv_stream=aux_kv_stream)
                bind_sm103_prefill_optimizations(layer.self_attn, aux_swa_stream=aux_swa_stream)
                if hasattr(layer.mlp, "bind_sm103_aux_stream"):
                    layer.mlp.bind_sm103_aux_stream(aux_stream.cuda_stream)
            if small_target:
                resources.extend(bind_engram_mhc_fusion(
                    self, small_target, aux_stream=aux_stream, kernel_cache=kernel_cache,
                    max_prefill_rows=int(getattr(self.cfg, "max_num_prefilling_tokens", 8192)),
                ))
            if self.draft is not None and small_draft:
                draft_count = len(self.draft.layers)
                for index, layer in enumerate(self.draft.layers):
                    bind_mhc_overlap_layer(
                        layer, small_draft, aux_stream=aux_stream, session=session,
                        name=f"mtp.{index}", allow_attn_overlap=(index > 0),
                        allow_ffn_overlap=True, join_after_forward=(index == draft_count - 1),
                        is_draft=True, kernel_cache=kernel_cache,
                    )
                    bind_swa_kv_overlap(layer.self_attn, small_draft, aux_stream=aux_swa_stream, is_draft=True)
                    if hasattr(layer.mlp, "bind_sm103_aux_stream"):
                        layer.mlp.bind_sm103_aux_stream(aux_stream.cuda_stream)
        if (
            dynamic_mover is not None
            and getattr(dynamic_mover, "shadow_lookahead_distance", 0) > 0
            and kernel_cache is not None
            and small_target
        ):
            resources.extend(
                self.bind_sm103_shadow_lookahead(
                    distance=dynamic_mover.shadow_lookahead_distance,
                    max_prefetch=dynamic_mover.shadow_lookahead_max_prefetch,
                    max_rows=min(max(small_target), dynamic_mover.shadow_lookahead_max_rows),
                    kernel_cache=kernel_cache,
                    shadow_weights=shadow_weights,
                )
            )
        return tuple(resources)

    def bind_sm103_shadow_lookahead(
        self,
        *,
        distance: int,
        max_prefetch: int = 2,
        max_rows: int = 64,
        kernel_cache,
        shadow_weights=None,
    ):
        """Bind sqrtsoftplus cross-layer shadow lookahead publishers targeting dynamic MoE layers.

        Target router weights and biases are permuted into the target tier's internal expert
        ordering (``host_experts + pinned_experts``) at preparation time so published cold IDs
        address ``target_live_slot_map`` directly without runtime indirection. When a layer's
        internal order is identity and no calibrated override is supplied, the target router's
        existing weight and bias buffers are aliased with zero additional HBM allocation.
        """
        from pathlib import Path
        from hyperflare_recipes.components.sm103_shadow_lookahead import (
            ShadowLookaheadConfig,
            ShadowLookaheadWorkspace,
        )
        from ignition.preparation.persistent import persistent_copy

        if type(distance) is not int or distance < 1:
            raise ValueError("shadow lookahead distance must be a positive integer")
        if self.experts is None or self.experts.mover is None:
            return ()

        mover = self.experts.mover
        mover_layer_indices = {id(tier): idx for idx, (tier, _) in enumerate(mover.layers)}
        num_layers = len(self.model.layers)
        pairs = []
        for src_idx in range(num_layers - distance):
            dst_idx = src_idx + distance
            src_mlp = self.model.layers[src_idx].mlp
            dst_mlp = self.model.layers[dst_idx].mlp
            dst_weights = self.experts.weights.get(f"layers.{dst_idx}.ffn")
            if (
                dst_weights is None
                or dst_weights.host_tier is None
                or id(dst_weights.host_tier) not in mover_layer_indices
                or not hasattr(src_mlp, "bind_sm103_shadow_lookahead")
            ):
                continue
            pairs.append((src_idx, dst_idx, src_mlp, dst_mlp, dst_weights))
        if not pairs:
            return ()

        device = self.model.embed_tokens.weight.device
        max_experts = max(int(dst_mlp.weight.shape[0]) for _, _, _, dst_mlp, _ in pairs)
        ws = ShadowLookaheadWorkspace(max_rows=max_rows, max_experts=max_experts, device=device)
        cache_path = Path(kernel_cache).resolve()
        override_map = {} if shadow_weights is None else dict(shadow_weights)
        warm_weight = None

        for src_idx, dst_idx, src_mlp, dst_mlp, dst_weights in pairs:
            dst_tier = dst_weights.host_tier
            experts = int(dst_mlp.weight.shape[0])
            host_experts = tuple(dst_weights.host_experts)
            host_set = set(host_experts)
            pinned_experts = tuple(e for e in dst_weights.hbm_experts if e not in host_set)
            internal_order = host_experts + pinned_experts
            if len(internal_order) != experts:
                raise ValueError(
                    f"layers.{dst_idx}.ffn internal order length {len(internal_order)} != {experts}"
                )
            is_identity = internal_order == tuple(range(experts))
            override = override_map.get(src_idx)

            if override is not None:
                raw_w, raw_b = override
                raw_w = raw_w.to(device=device, dtype=torch.bfloat16)
                raw_b = None if raw_b is None else raw_b.to(device=device, dtype=torch.bfloat16)
                if not is_identity:
                    perm = torch.tensor(internal_order, dtype=torch.long, device=device)
                    w_eff = persistent_copy(raw_w.index_select(0, perm).contiguous())
                    b_eff = None if raw_b is None else persistent_copy(raw_b.index_select(0, perm).contiguous())
                else:
                    w_eff = persistent_copy(raw_w.contiguous())
                    b_eff = None if raw_b is None else persistent_copy(raw_b.contiguous())
                record_numeric_tensor(w_eff)
                if b_eff is not None:
                    record_numeric_tensor(b_eff)
            elif is_identity:
                w_eff = dst_mlp.weight
                b_eff = None
            else:
                perm = torch.tensor(internal_order, dtype=torch.long, device=device)
                w_eff = persistent_copy(dst_mlp.weight.index_select(0, perm).contiguous())
                record_numeric_tensor(w_eff)
                b_eff = None

            if is_identity:
                corr_bias = dst_mlp.bias
            else:
                perm = torch.tensor(internal_order, dtype=torch.long, device=device)
                corr_bias = persistent_copy(dst_mlp.bias.index_select(0, perm).contiguous())
                record_numeric_tensor(corr_bias)

            dst_first_op = next(iter(dst_mlp.operations.values()))
            cfg = ShadowLookaheadConfig(
                target_layer_idx=mover_layer_indices[id(dst_tier)],
                num_host_experts=int(dst_tier.rows),
                top_k=int(dst_first_op.workspace.geometry.top_k),
                max_prefetch=int(max_prefetch),
                router_kind="sqrtsoftplus",
                shadow_admit=True,
            )
            src_mlp.bind_sm103_shadow_lookahead(
                config=cfg,
                weight=w_eff,
                logit_bias=b_eff,
                correction_bias=corr_bias,
                target_live_slot_map=dst_tier.live_slot_map,
                queue_header=mover.queue_header,
                out_logits=ws.out_logits,
                workspace_buffer=ws.workspace_buffer,
                kernel_cache=cache_path,
                max_rows=max_rows,
            )
            if warm_weight is None:
                warm_weight = w_eff

        # Seed cuBLASLt BF16 GEMM on aux_stream (or default stream) before CUDA graph capture.
        if warm_weight is not None and warm_weight.is_cuda and not torch.cuda.is_current_stream_capturing():
            from flashinfer.gemm import mm_bf16

            seed_stream = getattr(self, "_sm103_aux_stream", None)
            seed_ctx = torch.cuda.stream(seed_stream) if seed_stream is not None else torch.cuda.stream(torch.cuda.current_stream(device))
            with seed_ctx:
                x_warm = torch.zeros((1, int(warm_weight.shape[1])), dtype=torch.bfloat16, device=device)
                mm_bf16(
                    x_warm,
                    warm_weight.T,
                    out=ws.out_logits[:1, :int(warm_weight.shape[0])],
                    out_dtype=torch.bfloat16,
                    backend="cublaslt",
                    workspace_buffer=ws.workspace_buffer,
                )
            if seed_stream is not None:
                seed_stream.synchronize()
        return (ws,)

    def __setstate__(self, state):
        super().__setstate__(state)
        _restore_reference_process_globals(getattr(self, "_compute_sm_count", 0))

    def forward(self, caches, metadata, hidden_states=None, *, speculation_enabled=True, terminal=True):
        from deepinfer.model_executor.models.deepseek_vl import DeepseekVLForCausalLM

        if type(terminal) is not bool:
            raise TypeError("terminal must be a boolean")
        if hidden_states is None and metadata.is_prompt:
            hidden_states = DeepseekVLForCausalLM.get_input_embeddings(self, metadata)
        dflash = self.draft if (speculation_enabled and terminal) else None
        if self.steering is not None:
            self._active_steering_scales = (
                getattr(metadata, "steering_scale", None),
                getattr(metadata, "compact_steering_scale", None),
            )
        try:
            return self.model(caches, metadata, hidden_states=hidden_states, dflash=dflash,
                              terminal=terminal, expert_stagers=self.expert_stagers,
                              stage_min_rows=self.stage_min_rows)
        finally:
            self._active_steering_scales = None
            if self.steering is not None:
                for layer in self.model.layers:
                    for attr in ("attn_norm_forward", "ffn_norm_forward"):
                        norm = getattr(layer, attr, None)
                        if getattr(norm, "_pending_token_scale", None) is not None:
                            norm._pending_token_scale = None


class _YocoSwaBankHolder:
    """Transient per-forward container sharing Layer 20's fused SWA projections with Layers 21..39."""

    def __init__(self):
        self.bank = None
        self.rows = 0

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        del state
        self.bank = None
        self.rows = 0


class _FusedYocoProducerProjectQAndSwa:
    """Picklable Layer-20 _project_q_and_swa fusing q_a_proj with all 20 consumer kv_swa_proj."""

    def __init__(self, attn, fused_linear, q_dim: int, swa_dim: int,
                 num_consumers: int, rows: frozenset[int], holder: _YocoSwaBankHolder):
        self.attn = attn
        self.fused_linear = fused_linear
        self.q_dim = q_dim
        self.swa_dim = swa_dim
        self.num_consumers = num_consumers
        self.rows = rows
        self.holder = holder

    def __call__(self, hidden_states, shared_hidden_bf16):
        x0 = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
        m = x0.shape[0]
        if (shared_hidden_bf16 is not None and m in self.rows
                and shared_hidden_bf16.shape[0] == m):
            combined = self.fused_linear(hidden_states)
            q_a = combined[:, :self.q_dim].contiguous()
            swa_bank = (
                combined[:, self.q_dim:]
                .view(m, self.num_consumers, self.swa_dim)
                .permute(1, 0, 2)
                .contiguous()
            )
            self.holder.bank = swa_bank
            self.holder.rows = m
            return q_a, swa_bank[0]
        self.holder.bank = None
        self.holder.rows = 0
        return type(self.attn)._project_q_and_swa(self.attn, hidden_states, shared_hidden_bf16)


class _FusedYocoConsumerProjectQAndSwa:
    """Picklable YOCO consumer _project_q_and_swa slicing precomputed kv_swa from Layer 20."""

    def __init__(self, attn, consumer_index: int, is_last: bool, holder: _YocoSwaBankHolder):
        self.attn = attn
        self.consumer_index = consumer_index
        self.is_last = is_last
        self.holder = holder

    def __call__(self, hidden_states, shared_hidden_bf16):
        bank = self.holder.bank
        if (bank is not None and shared_hidden_bf16 is not None
                and self.holder.rows == shared_hidden_bf16.shape[0]):
            q_a = self.attn.q_a_kv_swa_proj(hidden_states)
            kv_swa = bank[self.consumer_index]
            if self.is_last:
                self.holder.bank = None
                self.holder.rows = 0
            return q_a, kv_swa
        return type(self.attn)._project_q_and_swa(self.attn, hidden_states, shared_hidden_bf16)


class _BoundMegaDecodeAttention:
    """Picklable decode-attention dispatcher for token-interleaved SM103 MegaAttention."""

    def __init__(self, attn, decoder):
        self.attn = attn
        self.decoder = decoder

    def __call__(self, q_b, kv_ca_index, kv_swa_index, kv_cache, input_metadata):
        attn = self.attn
        decoder = self.decoder
        rows = q_b.shape[0]
        if (q_b.ndim == 3 and q_b.stride(1) == 512 and q_b.stride(2) == 1
                and q_b.stride(0) >= 64 * 512 and q_b.stride(0) % 8 == 0
                and kv_swa_index is not None and kv_cache.swa_cache is not None
                and kv_cache.swa_cache.shape[-1] == 528
                and decoder.supports(rows, kv_swa_index.shape[1])):
            swa_view = kv_cache.swa_cache.squeeze(2) if kv_cache.swa_cache.ndim == 4 else kv_cache.swa_cache
            if not decoder.compressed:
                return decoder(
                    q_b, input_metadata.positions, attn.rotary_emb.cos_sin_cache,
                    attn.attn_sink_params, swa_view, kv_swa_index,
                    prefetch_t0=attn.wv_weight, prefetch_t1=attn.out_proj.weight,
                )
            if (kv_ca_index is not None and kv_cache.ca_cache is not None
                    and kv_swa_index.shape[1] == decoder.swa_width
                    and kv_ca_index.shape[1] == decoder.comp_width
                    and kv_cache.ca_cache.shape[-1] == 288):
                cache_lens = getattr(input_metadata, "_mega_attn_comp_lens", None)
                if cache_lens is None:
                    cache_lens = {}
                    input_metadata._mega_attn_comp_lens = cache_lens
                comp_lens = cache_lens.get(attn.ratio_key)
                if comp_lens is None:
                    klen = input_metadata.klen[attn.ratio_key]
                    comp_lens = klen.clamp(0, decoder.comp_width).to(torch.int32)
                    cache_lens[attn.ratio_key] = comp_lens
                ca_view = kv_cache.ca_cache.squeeze(2) if kv_cache.ca_cache.ndim == 4 else kv_cache.ca_cache
                return decoder(
                    q_b, input_metadata.positions, attn.rotary_emb.cos_sin_cache,
                    attn.attn_sink_params, swa_view, kv_swa_index,
                    ca_view, kv_ca_index, comp_lens,
                    prefetch_t0=attn.wv_weight, prefetch_t1=attn.out_proj.weight,
                )
        return type(attn)._decode_attention(attn, q_b, kv_ca_index, kv_swa_index, kv_cache, input_metadata)


def _resolve_reference_token_scale(input_metadata, rows: int, owner=None) -> torch.Tensor:
    token_scale = getattr(input_metadata, "steering_scale", None)
    compact = getattr(input_metadata, "compact_steering_scale", None)
    if token_scale is None and owner is not None:
        active = getattr(owner, "_active_steering_scales", None)
        if active is not None:
            token_scale, compact = active
    if token_scale is None:
        raise ValueError("steering-enabled SM103 decoder layer requires per-token scale")
    if token_scale.shape[0] == rows:
        return token_scale
    if compact is not None and compact.shape[0] == rows:
        return compact
    raise ValueError(
        f"steering scale rows ({token_scale.shape[0]}) do not match layer rows ({rows})"
    )


class _SteeredReferenceAttentionForward:
    """Picklable forward hook applying per-token steering to V4Attention outputs while preserving SM103 overlap wrappers."""

    def __init__(self, attn, steering, owner=None, *, fused_norm=None):
        self.attn = attn
        self.inner = attn.__dict__.get("forward")
        self.steering = steering
        self.owner = owner
        self.fused_norm = fused_norm

    def __call__(self, *args, **kwargs):
        from .steering import steer_attention

        if self.inner is not None:
            out = self.inner(*args, **kwargs)
        else:
            out = type(self.attn).forward(self.attn, *args, **kwargs)
        input_metadata = kwargs.get("input_metadata")
        if input_metadata is None and len(args) >= 3:
            input_metadata = args[2]
        token_scale = _resolve_reference_token_scale(input_metadata, out.shape[0], self.owner)
        if self.fused_norm is not None:
            if self.fused_norm.can_fuse_steering(out.shape[0], out):
                self.fused_norm._pending_token_scale = token_scale
                return out
            self.fused_norm._pending_token_scale = None
        return steer_attention(out, self.steering, token_scale)


class _SteeredReferenceMlpForward:
    """Picklable forward hook applying per-token steering to combined routed-and-shared FFN outputs."""

    def __init__(self, mlp, steering, owner=None, *, fused_norm=None, next_is_yoco_boundary: bool = False):
        self.mlp = mlp
        self.inner = mlp.__dict__.get("forward")
        self.steering = steering
        self.owner = owner
        self.fused_norm = fused_norm
        self.next_is_yoco_boundary = bool(next_is_yoco_boundary)

    def __call__(self, hidden_states, hidden_states_bf16, input_metadata, *args, **kwargs):
        from .steering import steer_ffn

        if self.inner is not None:
            out = self.inner(hidden_states, hidden_states_bf16, input_metadata, *args, **kwargs)
        else:
            out = type(self.mlp).forward(self.mlp, hidden_states, hidden_states_bf16, input_metadata, *args, **kwargs)
        token_scale = _resolve_reference_token_scale(input_metadata, out.shape[0], self.owner)
        if self.fused_norm is not None:
            if (not (getattr(input_metadata, "is_prompt", False) and self.next_is_yoco_boundary)
                    and self.fused_norm.can_fuse_steering(out.shape[0], out)):
                self.fused_norm._pending_token_scale = token_scale
                return out
            self.fused_norm._pending_token_scale = None
        return steer_ffn(out, self.steering, token_scale)
