# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer W4A16 draft projections, selector and grouped convolutions."""

from hyperflare_recipes.components.dflash2_weights import DraftLayerWeights, DraftWeights
from hyperflare_recipes.components.weights import DirectWeightLoader, GroupedLinearWeights, MLPWeights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint


def _nvfp4_linear_shapes(config) -> dict[str, tuple[int, int]]:
    c = config.text
    h, i = int(c["hidden_size"]), int(c["intermediate_size"])
    q = int(c["num_attention_heads"]) * int(c["head_dim"])
    kv = int(c["num_key_value_heads"]) * int(c["head_dim"])
    shapes: dict[str, tuple[int, int]] = {"fc": (h, h * len(config.target_layers))}
    for layer in range(config.layers):
        p = f"layers.{layer}."
        shapes[p + "self_attn.q_proj"] = (q, h)
        shapes[p + "self_attn.k_proj"] = (kv, h)
        shapes[p + "self_attn.v_proj"] = (kv, h)
        shapes[p + "self_attn.o_proj"] = (h, q)
        shapes[p + "mlp.gate_proj"] = (i, h)
        shapes[p + "mlp.up_proj"] = (i, h)
        shapes[p + "mlp.down_proj"] = (h, i)
    return shapes


def validate_metadata(manifest, config) -> None:
    """Check the shape and storage of every assistant tensor before loading."""
    c = config.text
    h = int(c["hidden_size"])
    head = int(c["head_dim"])
    d = c["dflash_config"]
    expected: dict[str, tuple[tuple[int, ...], str]] = {
        "hidden_norm.weight": ((h,), "BF16"),
        "norm.weight": ((h,), "BF16"),
        "candidate_selector.hidden_projection.weight": ((d["selector_rank"], h), "BF16"),
        "candidate_selector.predecessor_codebook": ((c["vocab_size"], d["selector_rank"]), "BF16"),
        "candidate_selector.successor_codebook": ((c["vocab_size"], d["selector_rank"]), "BF16"),
    }
    for prefix, (out_dim, in_dim) in _nvfp4_linear_shapes(config).items():
        if in_dim % 16 != 0:
            raise ValueError(f"{prefix}: W4A16_NVFP4 requires 16-aligned in_features, got {in_dim}")
        expected[f"{prefix}.weight"] = ((out_dim, in_dim // 2), "U8")
        expected[f"{prefix}.weight_scale"] = ((out_dim, in_dim // 16), "F8_E4M3")
        expected[f"{prefix}.weight_scale_2"] = ((), "F32")
    for layer in range(config.layers):
        p = f"layers.{layer}."
        for name, shape in (
            ("self_attn.q_norm.weight", (head,)),
            ("self_attn.k_norm.weight", (head,)),
            ("input_layernorm.weight", (h,)),
            ("post_attention_layernorm.weight", (h,)),
        ):
            expected[p + name] = (shape, "BF16")
        for conv_name in ("attention_conv", "mlp_conv"):
            expected[p + conv_name + ".base_kernel"] = ((2, d["conv_kernel_size"], h), "BF16")
            expected[p + conv_name + ".kernel_projection.weight"] = (
                (2 * d["conv_kernel_size"] * (h // d["conv_group_size"]), h),
                "BF16",
            )
    if set(manifest.tensors) != set(expected):
        missing = sorted(set(expected) - set(manifest.tensors))
        extra = sorted(set(manifest.tensors) - set(expected))
        raise ValueError(
            f"DFlash-2 W4A16_NVFP4 tensor names disagree with architecture "
            f"(missing={missing[:4]}, extra={extra[:4]})"
        )
    for name, (shape, dtype) in expected.items():
        tensor = manifest.tensors[name]
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(
                f"{name}: DFlash-2 W4A16_NVFP4 requires {dtype} storage with shape {shape}, "
                f"got {tensor.dtype} {tensor.shape}"
            )


def load_draft(snapshot, config, device, shard, *, progress=None):
    config.validate_shard(shard)
    manifest = inspect_indexed_checkpoint(snapshot)
    validate_metadata(manifest, config)
    c = config.text
    d = c["dflash_config"]
    h = shard.partition(c["hidden_size"], alignment=128)
    q_rows = shard.partition(c["num_attention_heads"] * c["head_dim"], alignment=c["head_dim"])
    kv = shard.partition(c["num_key_value_heads"] * c["head_dim"], alignment=c["head_dim"])
    intermediate = shard.partition(c["intermediate_size"], alignment=128)
    conv_channels = 2 * d["conv_kernel_size"] * (c["hidden_size"] // d["conv_group_size"])
    conv_rows = shard.partition(conv_channels, alignment=4)
    layers = []
    context = []
    with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load DFlash2 weights") as loader:
        # ModelOpt declares the assistant precision once for all dense layers.
        loader.quantization = {
            name: {"quant_algo": "W4A16_NVFP4", "group_size": 16}
            for name in _nvfp4_linear_shapes(config)
        }
        projection = loader.load_linear("fc", rows=h)
        hidden_norm, norm = loader.load_tensors(("hidden_norm.weight", "norm.weight"))
        for i in range(config.layers):
            p = f"layers.{i}"
            q, k, v, o = (f"{p}.self_attn.{key}_proj" for key in ("q", "k", "v", "o"))
            qkv = loader.load_linear_group((q, k, v), row_ranges=(q_rows, kv, kv))
            # Each layer has its own global NVFP4 gain. Retain it for context projection.
            context.append(loader.load_linear_group((k, v), row_ranges=(kv, kv)))
            output = loader.load_linear(o, columns=q_rows)
            qn, kn, inn, post = loader.load_tensors(tuple(
                f"{p}.{n}.weight" for n in ("self_attn.q_norm", "self_attn.k_norm",
                                            "input_layernorm", "post_attention_layernorm")
            ))
            mlp = MLPWeights(
                loader.load_linear_group((p + ".mlp.gate_proj", p + ".mlp.up_proj"),
                                         row_ranges=(intermediate, intermediate)),
                loader.load_linear(p + ".mlp.down_proj", columns=intermediate),
            )

            def conv(name):
                base, projection = loader.load_tensors(
                    (f"{p}.{name}.base_kernel", f"{p}.{name}.kernel_projection.weight"),
                    extents=(None, (slice(*conv_rows), slice(None))),
                )
                return dict(base=base, projection=projection)

            layers.append(DraftLayerWeights(
                qkv, output, qn, kn, inn, post, mlp, conv("attention_conv"), conv("mlp_conv")
            ))
        values = loader.load_tensors((
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ))
    kv = GroupedLinearWeights(tuple(context), tuple(part.out_features for part in context))
    selector = dict(zip(("projection", "predecessor", "successor"), values, strict=True))
    return DraftWeights(projection, hidden_norm, kv, norm, tuple(layers), selector)
