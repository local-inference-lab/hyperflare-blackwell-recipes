# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer DFlash-2 draft projections (checkpoint W4A16_NVFP4/BF16 or opt-in online MSE-NVFP4)."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.dflash2_weights import DraftLayerWeights, DraftWeights
from hyperflare_recipes.components.vocabulary import nvfp4_draft_projection
from hyperflare_recipes.components.weights import DirectWeightLoader, GroupedLinearWeights, MLPWeights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat


def _draft_linear_shapes(config) -> dict[str, tuple[int, int]]:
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
    """Check the shape and storage of every assistant tensor before loading (W4A16_NVFP4 or BF16)."""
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
    if config.is_nvfp4:
        for prefix, (out_dim, in_dim) in _draft_linear_shapes(config).items():
            if in_dim % 16 != 0:
                raise ValueError(f"{prefix}: W4A16_NVFP4 requires 16-aligned in_features, got {in_dim}")
            expected[f"{prefix}.weight"] = ((out_dim, in_dim // 2), "U8")
            expected[f"{prefix}.weight_scale"] = ((out_dim, in_dim // 16), "F8_E4M3")
            expected[f"{prefix}.weight_scale_2"] = ((), "F32")
    else:
        for prefix, (out_dim, in_dim) in _draft_linear_shapes(config).items():
            expected[f"{prefix}.weight"] = ((out_dim, in_dim), "BF16")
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
    fmt_label = "W4A16_NVFP4" if config.is_nvfp4 else "BF16"
    if set(manifest.tensors) != set(expected):
        missing = sorted(set(expected) - set(manifest.tensors))
        extra = sorted(set(manifest.tensors) - set(expected))
        raise ValueError(
            f"DFlash-2 {fmt_label} tensor names disagree with architecture "
            f"(missing={missing[:4]}, extra={extra[:4]})"
        )
    for name, (shape, dtype) in expected.items():
        tensor = manifest.tensors[name]
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(
                f"{name}: DFlash-2 {fmt_label} requires {dtype} storage with shape {shape}, "
                f"got {tensor.dtype} {tensor.shape}"
            )


def _quantize_bf16_temp(weight_bf16: torch.Tensor):
    """Quantize a temporary contiguous BF16 matrix to persistent W4A16 NVFP4 via MSE scale search."""
    return nvfp4_draft_projection(weight_bf16.contiguous(), rows_per_chunk=1024)


def load_draft(
    snapshot,
    config,
    device,
    shard,
    *,
    progress=None,
    draft_body_quantization: str | None = None,
):
    if draft_body_quantization not in (None, "nvfp4"):
        raise ValueError(
            f"Muse-Glimmer DFlash-2 draft_body_quantization must be None or 'nvfp4', got {draft_body_quantization!r}"
        )
    quantize_body = draft_body_quantization == "nvfp4"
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
    conv_rows = shard.partition(conv_channels)
    layers = []
    context = []
    with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load DFlash2 weights") as loader:
        if config.is_nvfp4:
            # ModelOpt declares the assistant precision once for all dense layers.
            loader.quantization = {
                name: {"quant_algo": "W4A16_NVFP4", "group_size": 16}
                for name in _draft_linear_shapes(config)
            }
            projection = loader.load_linear("fc", rows=h)
        elif quantize_body:
            projection = _quantize_bf16_temp(
                loader.load_tensor("fc.weight", extent=(slice(*h), slice(None)), dtype=torch.bfloat16, temporary=True)
            )
        else:
            projection = loader.load_tensor("fc.weight", extent=(slice(*h), slice(None)), dtype=torch.bfloat16)
        hidden_norm, norm = loader.load_tensors(("hidden_norm.weight", "norm.weight"))

        def load_bf16_slice(prefix: str, *, rows=None, columns=None, temporary: bool = True) -> torch.Tensor:
            row_slice = slice(*rows) if rows is not None else slice(None)
            col_slice = slice(*columns) if columns is not None else slice(None)
            return loader.load_tensor(
                f"{prefix}.weight",
                extent=(row_slice, col_slice),
                dtype=torch.bfloat16,
                temporary=temporary,
            )

        for i in range(config.layers):
            p = f"layers.{i}"
            q, k, v, o = (f"{p}.self_attn.{key}_proj" for key in ("q", "k", "v", "o"))
            if config.is_nvfp4:
                qkv = loader.load_linear_group((q, k, v), row_ranges=(q_rows, kv, kv))
                # Each layer has its own global NVFP4 gain. Retain it for context projection.
                context.append(loader.load_linear_group((k, v), row_ranges=(kv, kv)))
                output = loader.load_linear(o, columns=q_rows)
            elif quantize_body:
                q_bf16 = load_bf16_slice(q, rows=q_rows)
                k_bf16 = load_bf16_slice(k, rows=kv)
                v_bf16 = load_bf16_slice(v, rows=kv)
                qkv = _quantize_bf16_temp(torch.cat((q_bf16, k_bf16, v_bf16), dim=0))
                del q_bf16
                context.append(_quantize_bf16_temp(torch.cat((k_bf16, v_bf16), dim=0)))
                del k_bf16, v_bf16
                output = _quantize_bf16_temp(load_bf16_slice(o, columns=q_rows))
            else:
                q_bf16 = load_bf16_slice(q, rows=q_rows)
                k_bf16 = load_bf16_slice(k, rows=kv)
                v_bf16 = load_bf16_slice(v, rows=kv)
                qkv = persistent_cat((q_bf16, k_bf16, v_bf16))
                del q_bf16, k_bf16, v_bf16
                context.append(qkv[q_rows[1] - q_rows[0]:])
                output = load_bf16_slice(o, columns=q_rows, temporary=False)
            qn, kn, inn, post = loader.load_tensors(tuple(
                f"{p}.{n}.weight" for n in ("self_attn.q_norm", "self_attn.k_norm",
                                            "input_layernorm", "post_attention_layernorm")
            ))
            if config.is_nvfp4:
                mlp = MLPWeights(
                    loader.load_linear_group((p + ".mlp.gate_proj", p + ".mlp.up_proj"),
                                             row_ranges=(intermediate, intermediate)),
                    loader.load_linear(p + ".mlp.down_proj", columns=intermediate),
                )
            elif quantize_body:
                gate_bf16 = load_bf16_slice(p + ".mlp.gate_proj", rows=intermediate)
                up_bf16 = load_bf16_slice(p + ".mlp.up_proj", rows=intermediate)
                gate_up = _quantize_bf16_temp(torch.cat((gate_bf16, up_bf16), dim=0))
                del gate_bf16, up_bf16
                down = _quantize_bf16_temp(load_bf16_slice(p + ".mlp.down_proj", columns=intermediate))
                mlp = MLPWeights(gate_up, down)
            else:
                gate_bf16 = load_bf16_slice(p + ".mlp.gate_proj", rows=intermediate)
                up_bf16 = load_bf16_slice(p + ".mlp.up_proj", rows=intermediate)
                gate_up = persistent_cat((gate_bf16, up_bf16))
                del gate_bf16, up_bf16
                down = load_bf16_slice(p + ".mlp.down_proj", columns=intermediate, temporary=False)
                mlp = MLPWeights(gate_up, down)

            def conv(name):
                base = loader.load_tensor(f"{p}.{name}.base_kernel")
                if quantize_body:
                    # Replicate NVFP4-quantized conv projections (62.3 MB/rank total across 10 convs)
                    # to eliminate all 10 per-round RoCE AllGathers when --draft-body-quantization nvfp4 is set.
                    proj = _quantize_bf16_temp(
                        loader.load_tensor(f"{p}.{name}.kernel_projection.weight", dtype=torch.bfloat16, temporary=True)
                    )
                else:
                    proj = loader.load_tensor(
                        f"{p}.{name}.kernel_projection.weight",
                        extent=(slice(*conv_rows), slice(None)),
                        dtype=torch.bfloat16,
                    )
                return dict(base=base, projection=proj)

            layers.append(DraftLayerWeights(
                qkv, output, qn, kn, inn, post, mlp, conv("attention_conv"), conv("mlp_conv")
            ))
        values = loader.load_tensors((
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ))
    if not config.is_nvfp4 and not quantize_body:
        kv = persistent_cat(context)
    else:
        kv = GroupedLinearWeights(tuple(context), tuple(part.out_features for part in context))
    selector = dict(zip(("projection", "predecessor", "successor"), values, strict=True))
    return DraftWeights(projection, hidden_norm, kv, norm, tuple(layers), selector)
