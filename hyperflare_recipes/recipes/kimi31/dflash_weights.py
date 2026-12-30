# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel MLA DFlash2 weights with explicit online MXFP8 conversion."""

from dataclasses import dataclass
from functools import partial

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights, quantize_bf16_linear_as_mxfp8
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(('attention', 'input_norm', 'post_attention_norm', 'mlp', 'attention_conv', 'mlp_conv'))
@dataclass(frozen=True)
class LayerWeights:
    attention: dict
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights
    attention_conv: dict
    mlp_conv: dict


@weight_container(('projection', 'hidden_norm', 'context_kv', 'norm', 'layers', 'selector', 'head'))
@dataclass(frozen=True)
class DraftWeights:
    projection: object
    hidden_norm: torch.Tensor
    context_kv: object
    norm: torch.Tensor
    layers: tuple[LayerWeights, ...]
    selector: dict
    head: object = None

    @classmethod
    def load(cls, snapshot, config, device, shard, *, target_head, progress=None,
             online_mxfp8=False, draft_head_quantization=None):
        manifest = inspect_indexed_checkpoint(snapshot)
        validate_metadata(manifest, config.draft)
        d, h = config.draft, config.hidden
        d.validate_shard(shard)
        h0, h1 = shard.partition(d.heads)
        q_range, kv_range = shard.partition(1536), shard.partition(576)
        intermediate = shard.partition(d.text["intermediate_size"], alignment=32)
        conv_range = shard.partition(4 * h // 16, alignment=8)
        pack = (partial(quantize_bf16_linear_as_mxfp8, retain_scale_rows=False)
                if online_mxfp8 else lambda weight: weight)
        cat = torch.cat if online_mxfp8 else persistent_cat
        fc_rows = shard.partition(h, alignment=64)
        with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load draft weights") as loader:
            def matrix_extent(rows=None, columns=None):
                return slice(*(rows or (None, None))), slice(*(columns or (None, None)))

            persistent_specs = [
                ("hidden_norm.weight", None),
                ("norm.weight", None),
                ("candidate_selector.hidden_projection.weight", None),
                ("candidate_selector.predecessor_codebook", None),
                ("candidate_selector.successor_codebook", None),
            ]
            if not online_mxfp8:
                persistent_specs.append(("fc.weight", matrix_extent(rows=fc_rows)))
            for i in range(d.layers):
                p = f"layers.{i}"
                a = p + ".self_attn"
                persistent_specs.extend((
                    (a + ".q_a_layernorm.weight", None),
                    (a + ".kv_a_layernorm.weight", None),
                    (p + ".input_layernorm.weight", None),
                    (p + ".post_attention_layernorm.weight", None),
                    (p + ".attention_conv.base_kernel", None),
                    (p + ".attention_conv.kernel_projection.weight", matrix_extent(rows=conv_range)),
                    (p + ".mlp_conv.base_kernel", None),
                    (p + ".mlp_conv.kernel_projection.weight", matrix_extent(rows=conv_range)),
                ))
                if not online_mxfp8:
                    persistent_specs.extend((
                        (a + ".q_b_proj.weight", matrix_extent(rows=(h0 * 192, h1 * 192))),
                        (a + ".o_proj.weight", matrix_extent(columns=(h0 * 128, h1 * 128))),
                        (p + ".mlp.down_proj.weight", matrix_extent(columns=intermediate)),
                    ))
            pers_iter = iter(loader.load_tensors(
                tuple(name for name, _ in persistent_specs),
                extents=tuple(ext for _, ext in persistent_specs),
                temporary=False,
            ))
            hidden_norm = next(pers_iter)
            norm = next(pers_iter)
            values = (next(pers_iter), next(pers_iter), next(pers_iter))
            if online_mxfp8:
                project = pack(loader.load_tensor("fc.weight", extent=matrix_extent(rows=fc_rows), temporary=True))
            else:
                project = next(pers_iter)
            layers, context = [], []
            for i in range(d.layers):
                p = f"layers.{i}"
                a = p + ".self_attn"
                q_a_norm = next(pers_iter)
                kv_a_norm = next(pers_iter)
                input_norm = next(pers_iter)
                post_norm = next(pers_iter)
                attn_conv = dict(base=next(pers_iter), projection=next(pers_iter))
                mlp_conv = dict(base=next(pers_iter), projection=next(pers_iter))
                if not online_mxfp8:
                    q_b_w = next(pers_iter)
                    o_w = next(pers_iter)
                    down_w = next(pers_iter)
                temp_specs = [
                    (a + ".q_a_proj.weight", matrix_extent(rows=q_range)),
                    (a + ".kv_a_proj_with_mqa.weight", matrix_extent(rows=kv_range)),
                    (a + ".kv_b_proj.weight", matrix_extent(rows=(h0 * 256, h1 * 256))),
                    (p + ".mlp.gate_proj.weight", matrix_extent(rows=intermediate)),
                    (p + ".mlp.up_proj.weight", matrix_extent(rows=intermediate)),
                ]
                if online_mxfp8:
                    temp_specs.extend((
                        (a + ".q_b_proj.weight", matrix_extent(rows=(h0 * 192, h1 * 192))),
                        (a + ".o_proj.weight", matrix_extent(columns=(h0 * 128, h1 * 128))),
                        (p + ".mlp.down_proj.weight", matrix_extent(columns=intermediate)),
                    ))
                temp_iter = iter(loader.load_tensors(
                    tuple(name for name, _ in temp_specs),
                    extents=tuple(ext for _, ext in temp_specs),
                    temporary=True,
                ))
                qa = next(temp_iter)
                ka = next(temp_iter)
                kv = next(temp_iter).view(h1 - h0, 256, 512)
                gate_w = next(temp_iter)
                up_w = next(temp_iter)
                if online_mxfp8:
                    q_b_w = next(temp_iter)
                    o_w = next(temp_iter)
                    down_w = next(temp_iter)
                del temp_iter
                context.append(ka)
                fused = cat((qa, ka, qa.new_zeros((-(qa.shape[0] + ka.shape[0]) % 8, h))))
                attention = dict(
                    latent_gate=pack(fused),
                    q_b=pack(q_b_w),
                    key=persistent_empty((h1 - h0, 128, 512), dtype=kv.dtype, device=kv.device).copy_(kv[:, :128]),
                    value=persistent_empty((h1 - h0, 512, 128), dtype=kv.dtype, device=kv.device).copy_(kv[:, 128:].transpose(1, 2)),
                    query_norm=q_a_norm,
                    kv_norm=kv_a_norm,
                    output=pack(o_w),
                )
                mlp = MLPWeights(pack(cat((gate_w, up_w))), pack(down_w))
                layers.append(LayerWeights(attention, input_norm, post_norm, mlp, attn_conv, mlp_conv))
                del qa, kv, gate_w, up_w, q_b_w, o_w, down_w
            del pers_iter
        head = None
        if draft_head_quantization is not None:
            from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
            head = {"mxfp8": mxfp8_draft_head, "nvfp4": nvfp4_draft_head}[draft_head_quantization](target_head)
        context = cat((*context, context[0].new_zeros((-sum(weight.shape[0] for weight in context) % 8, h))))
        return cls(project, hidden_norm, pack(context), norm, tuple(layers),
                   dict(zip(("projection", "predecessor", "successor"), values, strict=True)), head)


def validate_metadata(manifest, config):
    c, d = config.text, config.text["dflash_config"]
    h, i, heads = c["hidden_size"], c["intermediate_size"], c["num_attention_heads"]
    expected = {"fc.weight": (h, h * len(config.auxiliary_layers)), "hidden_norm.weight": (h,), "norm.weight": (h,),
        "candidate_selector.hidden_projection.weight": (d["selector_rank"], h),
        "candidate_selector.predecessor_codebook": (c["vocab_size"], d["selector_rank"]),
        "candidate_selector.successor_codebook": (c["vocab_size"], d["selector_rank"])}
    for layer in range(config.layers):
        p = f"layers.{layer}."
        for name, shape in {"self_attn.q_a_proj": (1536, h), "self_attn.kv_a_proj_with_mqa": (576, h),
                "self_attn.q_b_proj": (heads*192, 1536), "self_attn.kv_b_proj": (heads*256, 512),
                "self_attn.q_a_layernorm": (1536,), "self_attn.kv_a_layernorm": (512,),
                "self_attn.o_proj": (h, heads*128), "input_layernorm": (h,), "post_attention_layernorm": (h,),
                "mlp.gate_proj": (i, h), "mlp.up_proj": (i, h), "mlp.down_proj": (h, i)}.items():
            expected[p + name + ".weight"] = shape
        for kind in ("attention_conv", "mlp_conv"):
            expected[p + kind + ".base_kernel"] = (2, 2, h)
            expected[p + kind + ".kernel_projection.weight"] = (4 * h // 16, h)
    if set(manifest.tensors) != set(expected):
        raise ValueError("MLA DFlash2 checkpoint tensor names disagree with its architecture")
    for name, shape in expected.items():
        if manifest.tensors[name].shape != shape or manifest.tensors[name].dtype != "BF16":
            raise ValueError(f"{name}: MLA DFlash2 requires BF16 storage with shape {shape}")
