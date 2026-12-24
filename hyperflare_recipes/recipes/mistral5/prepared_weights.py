# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct Mistral 5 weights and configuration from `PreparedWeightCatalog`."""

from __future__ import annotations

from math import isqrt

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prepared_weights import (
    PreparedViewStore,
    linear_in_features,
    linear_out_features,
    reconstruct_linear_weight,
    reconstruct_mlp_weights,
    reconstruct_prepared_experts,
    reconstruct_steering_sidecar,
)
from ignition.preparation.persistent import allocated_tensor_bytes
from ignition.preparation.prepared_weights import PreparedWeightImporter
from ignition.progress import phase

from .config import (
    DSAConfig,
    FusedBlockSpec,
    GDPConfig,
    MTPConfig,
    Mistral5Config,
    MoEConfig,
    PixtralVisionConfig,
    WideResidualConfig,
    _build_fused_blocks,
)
from .localspark import GlobalKVTapWeights
from .mlp import UngatedMLPWeights
from .vision import (
    VISION_HEAD_DIM,
    VISION_IMAGE_BREAK_TOKEN_ID,
    VISION_IMAGE_END_TOKEN_ID,
    VISION_IMAGE_TOKEN_ID,
    VISION_MAX_IMAGE_SIZE,
    VISION_NUM_CHANNELS,
    VISION_NUM_HEADS,
    VISION_ROPE_THETA,
    VISION_SPATIAL_MERGE_SIZE,
    PixtralLayerWeights,
    PixtralVisionSpec,
    PixtralVisionWeights,
)
from .weights import (
    BlockWeights,
    DSAIndexerWeights,
    GDPWeights,
    HostWeightAllocator,
    LatentMoEWeights,
    MTPWeights,
    Mistral5Weights,
    SparseMQAWeights,
    WideResidualWeights,
)

_FLASH_DIM = 5_632


def _linear_spec_shape(store: PreparedViewStore, prefix: str) -> tuple[int, int]:
    """Return `(out_features, in_features)` for a BF16 or MXFP8 linear weight in `store`."""
    if store.has(prefix):
        shape = store.shape(prefix)
        if len(shape) != 2:
            raise ValueError(f"{prefix}: expected 2D BF16 linear weight, got shape {shape}")
        return int(shape[0]), int(shape[1])
    if store.has(f"{prefix}.weight.values"):
        shape = store.shape(f"{prefix}.weight.values")
        if len(shape) != 2:
            raise ValueError(f"{prefix}.weight.values: expected 2D MXFP8 weight, got shape {shape}")
        return int(shape[0]), int(shape[1])
    if store.has(f"{prefix}.values"):
        shape = store.shape(f"{prefix}.values")
        if len(shape) != 2:
            raise ValueError(f"{prefix}.values: expected 2D linear weight, got shape {shape}")
        val_spec = store.spec(f"{prefix}.values")
        if val_spec is not None and val_spec.dtype == "uint8":
            return int(shape[0]), int(shape[1]) * 2
        return int(shape[0]), int(shape[1])
    raise ValueError(f"cannot determine linear shape for {prefix!r} from PreparedWeightCatalog")


def _infer_gdp_config(
    store: PreparedViewStore,
    gdp_block_indices: list[int],
    *,
    world_size: int,
    decay_lower_bound: float | None,
) -> GDPConfig:
    if not gdp_block_indices:
        raise ValueError("Mistral 5 PreparedWeightCatalog contains no GDP mixer blocks")
    prefix = f"weights.blocks[{gdp_block_indices[0]}].mixer"
    local_heads = int(store.shape(f"{prefix}.A_log")[0])
    n_v_heads = local_heads * world_size
    conv_shape = store.shape(f"{prefix}.conv1d")
    conv_rows, conv_kernel_size = int(conv_shape[0]), int(conv_shape[1])
    local_output_dim = int(store.shape(f"{prefix}.o_norm")[0])
    if local_output_dim % local_heads != 0:
        raise ValueError(f"{prefix}.o_norm width {local_output_dim} is not divisible by local_heads {local_heads}")
    v_head_dim = local_output_dim // local_heads
    beta_rows = int(store.shape(f"{prefix}.w_decay_beta")[0])
    if beta_rows % local_heads != 0 or beta_rows <= local_heads:
        raise ValueError(f"{prefix}.w_decay_beta rows {beta_rows} incompatible with local_heads {local_heads}")
    num_householder = beta_rows // local_heads - 1
    local_v_dim = local_heads * num_householder * v_head_dim
    remaining = conv_rows - local_v_dim
    denom = local_heads * (1 + num_householder)
    if remaining <= 0 or remaining % denom != 0:
        raise ValueError(
            f"{prefix}.conv1d rows {conv_rows} incompatible with local_heads={local_heads}, "
            f"v_head_dim={v_head_dim}, num_householder={num_householder}"
        )
    qk_head_dim = remaining // denom
    return GDPConfig(
        n_qk_heads=n_v_heads,
        n_v_heads=n_v_heads,
        qk_head_dim=qk_head_dim,
        v_head_dim=v_head_dim,
        conv_kernel_size=conv_kernel_size,
        output_gate="mamba2",
        decay_activation="softplus",
        decay_lower_bound=decay_lower_bound,
        num_householder=num_householder,
    )


def _infer_dsa_config(
    store: PreparedViewStore,
    indexer_prefixes: list[str],
    *,
    sharing: tuple[str, ...] | None,
    fp8_kv_cache: bool,
) -> DSAConfig:
    if not indexer_prefixes:
        raise ValueError("Mistral 5 PreparedWeightCatalog contains no DSA lightning indexer views")
    prefix = indexer_prefixes[0]
    head_dim = int(store.shape(f"{prefix}.k_norm_weight")[0])
    wk_rows = int(store.shape(f"{prefix}.wk_weights_proj")[0])
    n_heads = wk_rows - head_dim
    wq_b_rows, _ = _linear_spec_shape(store, f"{prefix}.wq_b")
    if n_heads <= 0 or n_heads * head_dim != wq_b_rows:
        raise ValueError(
            f"{prefix}: inconsistent DSA geometry (k_norm={head_dim}, wk_weights_proj={wk_rows}, wq_b={wq_b_rows})"
        )
    return DSAConfig(
        topk=2048,
        n_heads=n_heads,
        head_dim=head_dim,
        rope_head_dim=0,
        match_nope=True,
        ssmax_scaling=False,
        norm_eps=1e-6,
        sharing=sharing,
        fp8_indexer=True,
        fp8_kv_cache=fp8_kv_cache,
    )


def _infer_vision_config(
    store: PreparedViewStore,
    *,
    world_size: int,
) -> PixtralVisionConfig | None:
    if not store.has_prefix("vision"):
        return None
    hidden_size = int(store.shape("vision.ln_pre")[0])
    layer_indices = store.child_indices("vision.layers")
    if not layer_indices or layer_indices != list(range(len(layer_indices))):
        raise ValueError(f"vision.layers has invalid indices {layer_indices}")
    gate_up_rows = int(store.shape("vision.layers[0].mlp.gate_up")[0])
    if gate_up_rows % 2 != 0:
        raise ValueError(f"vision.layers[0].mlp.gate_up rows {gate_up_rows} must be even")
    intermediate_size = (gate_up_rows // 2) * world_size
    patch_features = int(store.shape("vision.patch_conv")[1])
    if patch_features % VISION_NUM_CHANNELS != 0:
        raise ValueError(f"vision.patch_conv input width {patch_features} not divisible by {VISION_NUM_CHANNELS}")
    patch_area = patch_features // VISION_NUM_CHANNELS
    patch_size = isqrt(patch_area)
    if patch_size * patch_size != patch_area:
        raise ValueError(f"vision.patch_conv patch area {patch_area} is not a square")
    num_heads = VISION_NUM_HEADS if hidden_size == VISION_NUM_HEADS * VISION_HEAD_DIM else max(
        world_size, hidden_size // min(VISION_HEAD_DIM, max(4, hidden_size // world_size))
    )
    if hidden_size % num_heads != 0 or (hidden_size // num_heads) % 4 != 0:
        num_heads = world_size
    merge = VISION_SPATIAL_MERGE_SIZE
    merged_patch = patch_size * merge
    max_image_size = (
        VISION_MAX_IMAGE_SIZE
        if VISION_MAX_IMAGE_SIZE % merged_patch == 0
        else merged_patch * 16
    )
    return PixtralVisionConfig(
        image_token_id=VISION_IMAGE_TOKEN_ID,
        image_break_token_id=VISION_IMAGE_BREAK_TOKEN_ID,
        image_end_token_id=VISION_IMAGE_END_TOKEN_ID,
        intermediate_size=intermediate_size,
        num_hidden_layers=len(layer_indices),
        num_attention_heads=num_heads,
        mm_projector_id="patch_merge",
        spatial_merge_size=merge,
        hidden_size=hidden_size,
        num_channels=VISION_NUM_CHANNELS,
        image_size=max_image_size,
        max_image_size=max_image_size,
        patch_size=patch_size,
        rope_theta=VISION_ROPE_THETA,
        add_pre_mm_projector_layer_norm=True,
        adapter_bias=False,
        projector_gelu_tanh_approximate=True,
    )


def reconstruct_mistral5_config(
    store: PreparedViewStore,
    *,
    shard: TensorParallelShard,
    max_position_embeddings: int = 1_048_576,
) -> Mistral5Config:
    """Reconstruct `Mistral5Config` from the declared `PreparedWeightCatalog` views."""
    store.reject_external_extents("mistral5")
    if store.has("weights.lm_head.packed_dense"):
        raise ValueError(
            "Mistral 5 prepared-weight rebuild does not support --lm-head-quantization bf12 cores "
            "(BF12+CSR exp_lut is not stored in PreparedWeightCatalog)"
        )

    world_size = shard.world_size
    vocab_size, dim = (int(v) for v in store.shape("weights.embedding"))
    num_residuals = int(store.shape("weights.readout_logit")[0])

    block_indices = store.child_indices("weights.blocks")
    if not block_indices or block_indices != list(range(len(block_indices))):
        raise ValueError(f"weights.blocks has invalid indices {block_indices}")

    pattern_chars: list[str] = []
    sharing_entries: list[str] = []
    gdp_blocks: list[int] = []
    sparse_blocks: list[int] = []
    dense_ffn_blocks: list[int] = []
    moe_blocks: list[int] = []
    indexer_prefixes: list[str] = []

    for idx in block_indices:
        bp = f"weights.blocks[{idx}]"
        if store.has(f"{bp}.mixer.conv1d"):
            gdp_blocks.append(idx)
            pattern_chars.append("M")
            sharing_entries.append("off")
        elif store.has_prefix(f"{bp}.mixer.qkv_proj"):
            sparse_blocks.append(idx)
            pattern_chars.append("*")
            if store.has(f"{bp}.mixer.indexer.wk_weights_proj"):
                sharing_entries.append("full")
                indexer_prefixes.append(f"{bp}.mixer.indexer")
            else:
                sharing_entries.append("shared")
        else:
            raise ValueError(f"{bp}.mixer: unrecognized Mistral 5 mixer views")

        if store.has(f"{bp}.ffn.gate"):
            moe_blocks.append(idx)
            pattern_chars.append("E")
            sharing_entries.append("off")
        elif store.has_prefix(f"{bp}.ffn.w1"):
            dense_ffn_blocks.append(idx)
            pattern_chars.append("-")
            sharing_entries.append("off")

    if not sparse_blocks:
        raise ValueError("Mistral 5 PreparedWeightCatalog contains no Sparse MQA blocks")

    sp = f"weights.blocks[{sparse_blocks[0]}].mixer"
    qkv_rows, _ = _linear_spec_shape(store, f"{sp}.qkv_proj")
    _, q_size = _linear_spec_shape(store, f"{sp}.wo")
    kv_total = qkv_rows - q_size
    if kv_total <= 0 or kv_total % 2 != 0:
        raise ValueError(f"{sp}: inconsistent qkv_proj ({qkv_rows}) and wo ({q_size}) widths")
    kv_size = kv_total // 2
    n_kv_heads = 1
    head_dim = kv_size // n_kv_heads
    if head_dim <= 0 or q_size % head_dim != 0:
        raise ValueError(f"{sp}: q_size {q_size} is not divisible by head_dim {head_dim}")
    n_heads = (q_size // head_dim) * world_size

    is_flash = dim >= _FLASH_DIM
    gdp = _infer_gdp_config(
        store,
        gdp_blocks,
        world_size=world_size,
        decay_lower_bound=-20.0 if is_flash else None,
    )
    dsa = _infer_dsa_config(
        store,
        indexer_prefixes,
        sharing=tuple(sharing_entries),
        fp8_kv_cache=True,
    )

    if dense_ffn_blocks:
        dense_local, _ = _linear_spec_shape(store, f"weights.blocks[{dense_ffn_blocks[0]}].ffn.w1")
        hidden_dim = dense_local * world_size
    else:
        hidden_dim = 4 * dim

    if not moe_blocks:
        raise ValueError("Mistral 5 PreparedWeightCatalog contains no MoE blocks")
    mp = f"weights.blocks[{moe_blocks[0]}].ffn"
    num_experts = int(store.shape(f"{mp}.gate")[0])
    expert_latent_dim = int(store.shape(f"{mp}.routed_expert_norm")[0])
    use_load_balancing_bias = store.has(f"{mp}.router_biases")
    shortcut_moe_pos1 = store.has(f"{mp}.shortcut_norm")
    shared_local, _ = _linear_spec_shape(store, f"{mp}.shared_experts.w1")
    shared_inter = shared_local * world_size
    w2_prefix = f"{mp}.experts._impl.w2_fp4" if store.has(f"{mp}.experts._impl.w2_fp4") else f"{mp}.experts.w2_fp4"
    if store.has(w2_prefix):
        w2_shape = store.shape(w2_prefix)
        local_expert_inter = int(w2_shape[2]) * 2
    elif store.has(f"{mp}.experts.w2_weight"):
        local_expert_inter = int(store.shape(f"{mp}.experts.w2_weight")[2]) * 2
    else:
        raise ValueError(f"{mp}.experts: missing routed expert weights in PreparedWeightCatalog")
    expert_hidden_dim = local_expert_inter * world_size
    if shared_inter % expert_hidden_dim != 0:
        raise ValueError(
            f"{mp}.shared_experts intermediate width {shared_inter} is not a multiple of "
            f"expert_hidden_dim {expert_hidden_dim}"
        )
    num_shared_experts = shared_inter // expert_hidden_dim

    moe = MoEConfig(
        num_experts=num_experts,
        num_experts_per_tok=min(10, num_experts),
        num_expert_groups=1,
        num_expert_groups_per_tok=1,
        routed_scale=3.16,
        expert_hidden_dim=expert_hidden_dim,
        num_shared_experts=num_shared_experts,
        expert_latent_dim=expert_latent_dim,
        expert_latent_rms_norm=True,
        shortcut_moe_pos1=shortcut_moe_pos1,
        experts_fake_quant="mxfp4",
        renorm_strategy="NORMALIZED_SIGMOID",
        use_load_balancing_bias=use_load_balancing_bias,
        router_bias_space="logit" if is_flash else "score",
        route_every_n=1,
        first_k_dense_replace=0,
    )
    wide_residual = WideResidualConfig(
        num_residuals=num_residuals,
        wide_embedding=False,
        write_init_scale=0.01,
        retention_init=0.999,
        max_forget=0.1,
    )
    vision = _infer_vision_config(store, world_size=world_size)

    mtp: MTPConfig | None = None
    if store.has_prefix("weights.mtp"):
        norm_strategy = "megatron" if store.has("weights.mtp.norm_e") else "eagle"
        mtp_is_moe = store.has("weights.mtp.ffn.gate")
        mtp_shortcut = store.has("weights.mtp.ffn.shortcut_norm")
        mtp_dsa = DSAConfig(
            topk=dsa.topk,
            n_heads=dsa.n_heads,
            head_dim=dsa.head_dim,
            rope_head_dim=dsa.rope_head_dim,
            match_nope=dsa.match_nope,
            ssmax_scaling=dsa.ssmax_scaling,
            norm_eps=dsa.norm_eps,
            sharing=None,
            fp8_indexer=dsa.fp8_indexer,
            fp8_kv_cache=False,
        )
        mtp = MTPConfig(
            n_layers=1,
            depth=3,
            target_activation_layers="-1",
            norm_strategy=norm_strategy,
            is_moe=mtp_is_moe,
            nope="nope",
            shortcut_moe=mtp_shortcut,
            dsa=mtp_dsa,
        )

    pattern = "".join(pattern_chars)
    blocks = _build_fused_blocks(pattern, dsa, moe)
    return Mistral5Config(
        dim=dim,
        n_layers=len(pattern),
        head_dim=head_dim,
        hidden_dim=hidden_dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        rope_theta=10000.0,
        norm_eps=1e-5,
        vocab_size=vocab_size,
        tied_embeddings=False,
        max_position_embeddings=max_position_embeddings,
        nope="nope",
        hybrid_layer_pattern=pattern,
        layer_naming_convention="megatron",
        ffn_type="squared_relu",
        squared_relu_tanh_clamp_scale=16.0,
        unemb_logits_in_fp32=True,
        gdp=gdp,
        dsa=dsa,
        moe=moe,
        wide_residual=wide_residual,
        quantization=None,
        vision=vision,
        mtp=mtp,
        blocks=blocks,
        pack_mxfp4_routed_experts=True,
    )


def _reconstruct_wide_residual(store: PreparedViewStore, prefix: str) -> WideResidualWeights:
    return WideResidualWeights(
        read_logit=store.require(f"{prefix}.read_logit"),
        write_logit=store.require(f"{prefix}.write_logit"),
        retention_logit=store.require(f"{prefix}.retention_logit"),
    )


def _reconstruct_ungated_mlp(
    store: PreparedViewStore,
    prefix: str,
    *,
    hidden_size: int,
    intermediate_size: int,
) -> UngatedMLPWeights:
    w1 = reconstruct_linear_weight(store, f"{prefix}.w1", out_features=intermediate_size, in_features=hidden_size)
    w2 = reconstruct_linear_weight(store, f"{prefix}.w2", out_features=hidden_size, in_features=intermediate_size)
    return UngatedMLPWeights(w1=w1, w2=w2)


def _reconstruct_gdp(
    store: PreparedViewStore,
    prefix: str,
    *,
    config: Mistral5Config,
    shard: TensorParallelShard,
    expected_gdp_quantization: str | None,
) -> GDPWeights:
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    gdp = config.gdp
    ws = shard.world_size
    local_heads = gdp.n_v_heads // ws
    q_dim = gdp.q_dim // ws
    k_dim = gdp.k_dim // ws
    v_dim = gdp.v_dim // ws
    output_dim = gdp.output_dim // ws

    wqkv_gate = reconstruct_linear_weight(
        store,
        f"{prefix}.wqkv_gate",
        out_features=q_dim + k_dim + v_dim + output_dim,
        in_features=config.dim,
    )
    wo = reconstruct_linear_weight(
        store,
        f"{prefix}.wo",
        out_features=config.dim,
        in_features=output_dim,
    )
    if expected_gdp_quantization == "mxfp8":
        if not isinstance(wqkv_gate, MXFP8LinearWeight) or not isinstance(wo, MXFP8LinearWeight):
            raise ValueError(
                f"{prefix}: --gdp-quantization mxfp8 requested, but source core stores BF16 GDP projections"
            )
    elif isinstance(wqkv_gate, MXFP8LinearWeight) or isinstance(wo, MXFP8LinearWeight):
        raise ValueError(
            f"{prefix}: source core stores MXFP8 GDP projections, but --gdp-quantization mxfp8 is not set"
        )
    return GDPWeights(
        wqkv_gate=wqkv_gate,
        w_decay_beta=store.require(f"{prefix}.w_decay_beta"),
        wo=wo,
        conv1d=store.require(f"{prefix}.conv1d"),
        A_log=store.require(f"{prefix}.A_log"),
        dt_bias=store.require(f"{prefix}.dt_bias"),
        o_norm=store.require(f"{prefix}.o_norm"),
        q_dim=q_dim,
        k_dim=k_dim,
        v_dim=v_dim,
        output_dim=output_dim,
        local_heads=local_heads,
    )


def _reconstruct_dsa_indexer(
    store: PreparedViewStore,
    prefix: str,
    *,
    dsa: DSAConfig,
    dim: int,
) -> DSAIndexerWeights:
    return DSAIndexerWeights(
        q_input_norm_weight=store.require(f"{prefix}.q_input_norm_weight"),
        q_input_norm_bias=store.require(f"{prefix}.q_input_norm_bias"),
        wq_b=reconstruct_linear_weight(
            store,
            f"{prefix}.wq_b",
            out_features=dsa.n_heads * dsa.head_dim,
            in_features=dim,
        ),
        wk_weights_proj=store.require(f"{prefix}.wk_weights_proj"),
        k_norm_weight=store.require(f"{prefix}.k_norm_weight"),
        k_norm_bias=store.require(f"{prefix}.k_norm_bias"),
        head_dim=dsa.head_dim,
        n_heads=dsa.n_heads,
    )


def _reconstruct_sparse_mqa(
    store: PreparedViewStore,
    prefix: str,
    *,
    config: Mistral5Config,
    shard: TensorParallelShard,
    dsa: DSAConfig,
    has_indexer: bool,
) -> SparseMQAWeights:
    local_q_heads = config.n_heads // shard.world_size
    q_size = local_q_heads * config.head_dim
    kv_size = config.n_kv_heads * config.head_dim
    qkv_proj = reconstruct_linear_weight(
        store,
        f"{prefix}.qkv_proj",
        out_features=q_size + 2 * kv_size,
        in_features=config.dim,
    )
    wo = reconstruct_linear_weight(
        store,
        f"{prefix}.wo",
        out_features=config.dim,
        in_features=q_size,
    )
    indexer = (
        _reconstruct_dsa_indexer(store, f"{prefix}.indexer", dsa=dsa, dim=config.dim)
        if has_indexer
        else None
    )
    return SparseMQAWeights(
        qkv_proj=qkv_proj,
        wo=wo,
        indexer=indexer,
        q_size=q_size,
        kv_size=kv_size,
        local_q_heads=local_q_heads,
    )


def _reconstruct_latent_moe(
    store: PreparedViewStore,
    prefix: str,
    *,
    config: Mistral5Config,
    shard: TensorParallelShard,
    with_wide_residual: bool,
    with_shortcut: bool,
) -> LatentMoEWeights:
    from b12x.moe import fused_moe as moe

    moe_cfg = config.moe
    local_inter = moe_cfg.expert_hidden_dim // shard.world_size
    clamp_scale = config.squared_relu_tanh_clamp_scale
    activation = (
        moe.ActivationSpec(
            mode="a8",
            nonlinearity="clamped_relu2",
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=clamp_scale,
        )
        if clamp_scale is not None
        else moe.ActivationSpec(mode="a8", nonlinearity="relu2", io_dtype=torch.bfloat16)
    )
    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=activation,
        geometry=moe.MoEGeometry(
            num_experts=moe_cfg.num_experts,
            hidden_size=moe_cfg.expert_latent_dim,
            intermediate_size=local_inter,
        ),
    )
    experts = reconstruct_prepared_experts(store, f"{prefix}.experts", plan=plan)
    shared = _reconstruct_ungated_mlp(
        store,
        f"{prefix}.shared_experts",
        hidden_size=config.dim,
        intermediate_size=moe_cfg.shared_intermediate_dim // shard.world_size,
    )
    return LatentMoEWeights(
        shortcut_read_logit=(
            store.require(f"{prefix}.shortcut_read_logit")
            if (with_wide_residual and with_shortcut)
            else None
        ),
        shortcut_norm=(
            store.require(f"{prefix}.shortcut_norm") if with_shortcut else None
        ),
        gate=store.require(f"{prefix}.gate"),
        router_biases=(
            store.require(f"{prefix}.router_biases")
            if moe_cfg.use_load_balancing_bias
            else None
        ),
        routed_expert_down_proj=reconstruct_linear_weight(
            store,
            f"{prefix}.routed_expert_down_proj",
            out_features=moe_cfg.expert_latent_dim,
            in_features=config.dim,
        ),
        routed_expert_norm=store.require(f"{prefix}.routed_expert_norm"),
        routed_expert_up_proj=reconstruct_linear_weight(
            store,
            f"{prefix}.routed_expert_up_proj",
            out_features=config.dim,
            in_features=moe_cfg.expert_latent_dim,
        ),
        experts=experts,
        shared_experts=shared,
    )


def _reconstruct_global_kv_tap(store: PreparedViewStore, prefix: str) -> GlobalKVTapWeights | None:
    if not store.has_prefix(prefix):
        return None
    return GlobalKVTapWeights(
        in_norm=store.require(f"{prefix}.in_norm"),
        q_down=store.require(f"{prefix}.q_down"),
        q_norm=store.require(f"{prefix}.q_norm"),
        q_up=store.require(f"{prefix}.q_up"),
        attn_sink=store.require(f"{prefix}.attn_sink"),
        o_down=store.require(f"{prefix}.o_down"),
        o_up=store.require(f"{prefix}.o_up"),
    )


def _reconstruct_vision_weights(
    store: PreparedViewStore,
    *,
    config: Mistral5Config,
    shard: TensorParallelShard,
    device: torch.device,
) -> PixtralVisionWeights:
    if config.vision is None:
        raise ValueError("Mistral 5 vision requested, but source PreparedWeightCatalog has no vision weights")
    spec = PixtralVisionSpec.from_config(config)
    layers: list[PixtralLayerWeights] = []
    for idx in range(spec.num_hidden_layers):
        lp = f"vision.layers[{idx}]"
        layers.append(
            PixtralLayerWeights(
                attention_norm=store.require(f"{lp}.attention_norm"),
                qkv=store.require(f"{lp}.qkv"),
                wo=store.require(f"{lp}.wo"),
                ffn_norm=store.require(f"{lp}.ffn_norm"),
                mlp=reconstruct_mlp_weights(store, f"{lp}.mlp"),
            )
        )
    allocated = sum(
        int(view.nbytes)
        for name, view in store.catalog.views.items()
        if name.startswith("vision.") and view.memory == "device"
    )
    mapped = sum(
        int(view.nbytes)
        for name, view in store.catalog.views.items()
        if name.startswith("vision.") and view.memory == "mapped_host"
    )
    return PixtralVisionWeights(
        spec=spec,
        patch_conv=store.require("vision.patch_conv"),
        ln_pre=store.require("vision.ln_pre"),
        layers=tuple(layers),
        pre_mm_projector_norm=store.require("vision.pre_mm_projector_norm"),
        patch_merger=store.require("vision.patch_merger"),
        adapter_w_in=store.require("vision.adapter_w_in"),
        adapter_w_out=store.require("vision.adapter_w_out"),
        allocated_bytes=allocated if device.type == "cuda" else 0,
        shard=shard,
        mapped_host_bytes=mapped,
    )


def load_prepared_mistral5_weights_from_store(
    store: PreparedViewStore,
    device: torch.device | str,
    *,
    shard: TensorParallelShard,
    include_mtp: bool = True,
    include_vision: bool = True,
    expected_gdp_quantization: str | None = None,
    expected_draft_head_quantization: str | None = None,
    expected_mtp_local_window: int | None = None,
    expected_steering_sha256: str | None = None,
    host_allocator: HostWeightAllocator | None = None,
) -> tuple[Mistral5Config, Mistral5Weights, PixtralVisionWeights | None]:
    """Reconstruct `(Mistral5Config, Mistral5Weights, PixtralVisionWeights | None)` from `store`."""
    target_device = torch.device(device)
    model_cfg = reconstruct_mistral5_config(store, shard=shard)
    model_cfg.validate_shard(shard)

    if include_mtp and model_cfg.mtp is None:
        raise ValueError("Mistral 5 MTP speculation requested, but source core carries no MTP weights")
    if include_vision and model_cfg.vision is None:
        raise ValueError(
            "Mistral 5 vision requested, but source core was exported without vision weights "
            "(pass --language-model-only)"
        )

    mapped_host_bytes = 0
    if host_allocator is not None:
        from ignition.preparation import provenance
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        for name in list(store.tensors):
            spec = store.spec(name)
            tensor = store.tensors[name]
            if spec is not None and spec.memory == "mapped_host" and tensor.device.type == "cpu":
                region = host_allocator(name, tuple(tensor.shape), tensor.dtype)
                region.host_view.copy_(tensor)
                origin = provenance.lookup(tensor)
                if origin is not None:
                    provenance.record_sources(region.device_view, **origin)
                record_numeric_tensor(region.device_view)
                store.tensors[name] = region.device_view
                mapped_host_bytes += int(region.nbytes)

    before = allocated_tensor_bytes(target_device) if target_device.type == "cuda" else 0
    embedding = store.require("weights.embedding")
    readout_logit = store.require("weights.readout_logit")
    norm = store.require("weights.norm")
    lm_head = reconstruct_linear_weight(
        store,
        "weights.lm_head",
        out_features=model_cfg.vocab_size // shard.world_size,
        in_features=model_cfg.dim,
    )

    blocks: list[BlockWeights] = []
    for spec in model_cfg.blocks:
        bp = f"weights.blocks[{spec.block_idx}]"
        attention_norm = store.require(f"{bp}.attention_norm")
        attention_connection = _reconstruct_wide_residual(store, f"{bp}.attention_connection")
        if spec.is_gdp:
            mixer: GDPWeights | SparseMQAWeights = _reconstruct_gdp(
                store,
                f"{bp}.mixer",
                config=model_cfg,
                shard=shard,
                expected_gdp_quantization=expected_gdp_quantization,
            )
        else:
            mixer = _reconstruct_sparse_mqa(
                store,
                f"{bp}.mixer",
                config=model_cfg,
                shard=shard,
                dsa=model_cfg.dsa,
                has_indexer=spec.has_indexer,
            )
        ffn_norm: torch.Tensor | None = None
        ffn_connection: WideResidualWeights | None = None
        ffn: UngatedMLPWeights | LatentMoEWeights | None = None
        if spec.has_ffn:
            ffn_norm = store.require(f"{bp}.ffn_norm")
            ffn_connection = _reconstruct_wide_residual(store, f"{bp}.ffn_connection")
            if spec.is_dense_ffn:
                ffn = _reconstruct_ungated_mlp(
                    store,
                    f"{bp}.ffn",
                    hidden_size=model_cfg.dim,
                    intermediate_size=model_cfg.hidden_dim // shard.world_size,
                )
            else:
                ffn = _reconstruct_latent_moe(
                    store,
                    f"{bp}.ffn",
                    config=model_cfg,
                    shard=shard,
                    with_wide_residual=True,
                    with_shortcut=spec.has_shortcut_moe,
                )
        blocks.append(
            BlockWeights(
                spec=spec,
                attention_norm=attention_norm,
                attention_connection=attention_connection,
                mixer=mixer,
                ffn_norm=ffn_norm,
                ffn_connection=ffn_connection,
                ffn=ffn,
            )
        )

    mtp: MTPWeights | None = None
    if include_mtp:
        assert model_cfg.mtp is not None
        mtp_cfg = model_cfg.mtp
        mtp_dsa = mtp_cfg.dsa if mtp_cfg.dsa is not None else model_cfg.dsa
        source_has_mtp_indexer = store.has("weights.mtp.attention.indexer.wk_weights_proj")
        if expected_mtp_local_window is None and not source_has_mtp_indexer:
            raise ValueError(
                "source core omits MTP DSA indexer weights (--mtp-local-window core); "
                "pass --mtp-local-window to rebuild"
            )
        if expected_mtp_local_window is not None and source_has_mtp_indexer:
            raise ValueError(
                "source core includes full-context MTP DSA indexer weights; "
                "cannot switch to --mtp-local-window during rebuild"
            )
        norm_e = store.require("weights.mtp.norm_e") if mtp_cfg.norm_strategy == "megatron" else None
        norm_h = store.require("weights.mtp.norm_h") if mtp_cfg.norm_strategy == "megatron" else None
        linear = reconstruct_linear_weight(
            store,
            "weights.mtp.linear",
            out_features=model_cfg.dim,
            in_features=(2 * model_cfg.dim) // shard.world_size,
        )
        mtp_norm = store.require("weights.mtp.norm")
        mtp_attn_norm = store.require("weights.mtp.attention_norm")
        mtp_attn = _reconstruct_sparse_mqa(
            store,
            "weights.mtp.attention",
            config=model_cfg,
            shard=shard,
            dsa=mtp_dsa,
            has_indexer=source_has_mtp_indexer,
        )
        mtp_ffn_norm = store.require("weights.mtp.ffn_norm")
        if mtp_cfg.is_moe:
            mtp_ffn: LatentMoEWeights | UngatedMLPWeights = _reconstruct_latent_moe(
                store,
                "weights.mtp.ffn",
                config=model_cfg,
                shard=shard,
                with_wide_residual=False,
                with_shortcut=mtp_cfg.shortcut_moe,
            )
        else:
            mtp_ffn = _reconstruct_ungated_mlp(
                store,
                "weights.mtp.ffn",
                hidden_size=model_cfg.dim,
                intermediate_size=model_cfg.hidden_dim // shard.world_size,
            )
        draft_head: object | None = None
        has_draft_head = store.has_prefix("weights.mtp.draft_head")
        if expected_draft_head_quantization is not None:
            if not has_draft_head:
                raise ValueError(
                    f"--draft-head-quantization {expected_draft_head_quantization!r} requested, "
                    "but source core carries no quantized MTP draft_head"
                )
            draft_head = reconstruct_linear_weight(
                store,
                "weights.mtp.draft_head",
                out_features=model_cfg.vocab_size // shard.world_size,
                in_features=model_cfg.dim,
            )
            from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight
            from b12x.gemm.blockscaled._linear import MXFP8LinearWeight

            expected_type = NVFP4LinearWeight if expected_draft_head_quantization == "nvfp4" else MXFP8LinearWeight
            if not isinstance(draft_head, expected_type):
                raise ValueError(
                    f"--draft-head-quantization {expected_draft_head_quantization!r} disagrees with "
                    f"source core draft_head type {type(draft_head).__name__}"
                )
        elif has_draft_head:
            raise ValueError(
                "source core carries a quantized MTP draft_head, but --draft-head-quantization is unset"
            )
        global_kv_tap = _reconstruct_global_kv_tap(store, "weights.mtp.global_kv_tap")
        mtp = MTPWeights(
            norm_e=norm_e,
            norm_h=norm_h,
            linear=linear,
            norm=mtp_norm,
            attention_norm=mtp_attn_norm,
            attention=mtp_attn,
            ffn_norm=mtp_ffn_norm,
            ffn=mtp_ffn,
            draft_head=draft_head,
            global_kv_tap=global_kv_tap,
        )

    steering = reconstruct_steering_sidecar(
        store,
        "weights.steering",
        expected_sha256=expected_steering_sha256,
    )
    vision_weights = (
        _reconstruct_vision_weights(store, config=model_cfg, shard=shard, device=target_device)
        if include_vision
        else None
    )

    text_allocated = sum(
        int(view.nbytes)
        for name, view in store.catalog.views.items()
        if name.startswith("weights.") and view.memory == "device"
    )
    if target_device.type == "cuda":
        text_allocated = max(text_allocated, allocated_tensor_bytes(target_device) - before)
    text_mapped = (
        mapped_host_bytes
        if mapped_host_bytes > 0
        else sum(
            int(view.nbytes)
            for name, view in store.catalog.views.items()
            if name.startswith("weights.") and view.memory == "mapped_host"
        )
    )
    weights = Mistral5Weights(
        config=model_cfg,
        shard=shard,
        embedding=embedding,
        readout_logit=readout_logit,
        norm=norm,
        lm_head=lm_head,
        blocks=tuple(blocks),
        mtp=mtp,
        allocated_bytes=text_allocated if target_device.type == "cuda" else 0,
        steering=steering,
        mapped_host_bytes=text_mapped,
    )
    return model_cfg, weights, vision_weights


def load_prepared_mistral5_weights(
    importer: PreparedWeightImporter,
    device: torch.device | str,
    *,
    shard: TensorParallelShard,
    include_mtp: bool = True,
    include_vision: bool = True,
    expected_gdp_quantization: str | None = None,
    expected_draft_head_quantization: str | None = None,
    expected_mtp_local_window: int | None = None,
    host_allocator: HostWeightAllocator | None = None,
    progress=None,
) -> tuple[Mistral5Config, Mistral5Weights, PixtralVisionWeights | None]:
    """Load Mistral 5 config, text/MTP weights, and optional vision weights from `importer`."""
    catalog = importer.rank_catalog(shard.rank)
    names = [
        name
        for name in catalog.views
        if (include_mtp or not name.startswith("weights.mtp."))
        and (include_vision or not name.startswith("vision."))
    ]
    with phase(progress, "Load prepared weights"):
        store = PreparedViewStore.from_importer(
            importer,
            rank=shard.rank,
            device=device,
            names=names,
        )
    params = importer.preparation_parameters()
    steering_sha = params.get("mistral5.steering_sidecar_sha256")
    return load_prepared_mistral5_weights_from_store(
        store,
        device,
        shard=shard,
        include_mtp=include_mtp,
        include_vision=include_vision,
        expected_gdp_quantization=expected_gdp_quantization,
        expected_draft_head_quantization=expected_draft_head_quantization,
        expected_mtp_local_window=expected_mtp_local_window,
        expected_steering_sha256=None if steering_sha is None else str(steering_sha),
        host_allocator=host_allocator,
    )
