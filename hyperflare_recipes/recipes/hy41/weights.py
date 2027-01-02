# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash checkpoint tensor map, host Engram table loader, and weight-tree plan."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.preparation.rebuild_manifest import weight_container

from .byte_levers import (
    SWA_KV_QUANTIZATION_CHOICES,
    pack_mxfp8_weight,
    park_embedding_on_host,
    mark_host_embedded,
)
from .config import (
    DENSE_FORMAT,
    DENSE_FORMATS,
    ENGRAM_TABLE_FILE,
    MOE_MLP_LAYERS,
    ENGRAM_TABLE_HEAD_DIM,
    ENGRAM_WEIGHT_LAYERS,
    SPARSE_LAYER_IDS,
    ModelConfig,
    TEXT_GEOMETRY,
)

__all__ = [
    "NGRAM_LAYER_KEYS",
    "Hy41WeightLoader",
    "load_host_ngram_table",
    "ngram_table_spec",
]

# Names inside `ngram_embedding.safetensors` for one decoder layer's Engram table.
NGRAM_LAYER_KEYS = ("trellis", "head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers")


@weight_container(("attention", "mlp", "residual", "engram"))
@dataclass(frozen=True)
class LayerWeights:
    """One decoder layer: gated MLA + LatentMoE or dense MLP + pre-only iHC (+ Engram projections)."""

    attention: dict
    mlp: dict
    residual: dict
    engram: dict | None


# The serving weight bundles (``model.static_layer_weights``) declare exactly the
# tensors the captured graphs read: the fused ``gate_up``/``shared_gate_up``
# weights, the split ``key_half``/``value_half`` kv_b halves (or the packed
# ``attention.kv_b_proj`` under the MXFP8 lever), the iHC coefficients, norms,
# indexer and Engram tables. ``Hy41AttentionWeights``, ``Hy41DenseMLPWeights``,
# ``Hy41MoEWeights`` and ``Hy41EngramWeights`` each register their own declared
# field allowlist so oracle-only tensors are never declared twice.
@weight_container((
    "layer", "sparse", "attention", "key_half", "value_half", "indexer",
    "attn_hc", "ffn_hc", "input_layernorm", "post_attention_layernorm",
    "post_proj_norm", "dense_mlp", "moe", "engram",
))
@dataclass(frozen=True)
class Hy41StaticLayerWeights:
    """One decoder layer's shared serving weight bundle (built once per export)."""

    layer: int
    sparse: bool
    attention: object
    key_half: object
    value_half: object
    indexer: dict | None
    attn_hc: object
    ffn_hc: object
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    post_proj_norm: torch.Tensor
    dense_mlp: object | None
    moe: dict | None
    engram: object | None

    def validate(self) -> None:
        """Reuse the reference batch's shape validation on the serving bundle.

        The serving bundle carries the same ``Hy41DenseMLPWeights``/``Hy41MoEWeights``/
        ``Hy41EngramWeights``/``Hy41IHCWeights`` classes the CPU reference validates, so
        the shapes can be checked once at preparation instead of only on the oracle path.
        """
        from .decoder_layer import Hy41LayerWeights

        mlp = self.dense_mlp if self.dense_mlp is not None else (self.moe or {}).get("weights")
        if mlp is None:
            raise ValueError(f"layer {self.layer}: serving bundle has neither dense_mlp nor moe")
        Hy41LayerWeights(
            layer=self.layer, attention=self.attention, attn_hc=self.attn_hc, ffn_hc=self.ffn_hc,
            input_layernorm=self.input_layernorm,
            post_attention_layernorm=self.post_attention_layernorm,
            post_proj_norm=self.post_proj_norm, mlp=mlp, engram=self.engram,
        ).validate()


@weight_container(("layers",))
@dataclass(frozen=True)
class Hy41StaticWeights:
    """Root wrapper giving ``declare_weights`` a ``layers`` attribute to walk."""

    layers: tuple[Hy41StaticLayerWeights, ...]


@dataclass(frozen=True)
class WeightPlan:
    """Which checkpoint tensors each layer kind owns (without reading payloads)."""

    layer: int
    sparse_attention: bool
    dense_mlp: bool
    has_engram: bool
    sparse_indexer: bool


def weight_plan(config: ModelConfig) -> tuple[WeightPlan, ...]:
    return tuple(
        WeightPlan(
            layer=layer,
            sparse_attention=layer in config.sparse_layers,
            dense_mlp=layer not in MOE_MLP_LAYERS,
            has_engram=layer in config.engram_weight_layers,
            sparse_indexer=layer in config.sparse_layers,
        )
        for layer in range(config.layers)
    )


def ngram_table_spec(config: ModelConfig, layer: int) -> tuple[int, int]:
    """Return ``(rows, row_int16_words)`` of layer's pooled Engram trellis shard."""
    if layer not in ENGRAM_WEIGHT_LAYERS:
        raise ValueError(f"layer {layer} carries no Engram table")
    sizes = config.text["engram_layer_head_vocab_sizes"][str(layer + 1)]
    rows = sum(int(size) for order in sizes for size in order)
    return rows, (ENGRAM_TABLE_HEAD_DIM // 16) * 4 + 1


def load_host_ngram_table(snapshot: Path, layer: int, *, host_allocator=None) -> dict[str, torch.Tensor | object]:
    """Map one layer's K=4 MUL1 Engram trellis into device-visible host RAM.

    ``host_allocator(name, shape, dtype)`` allocates a mapped ``HostRegion``;
    the trellis is copied into its ``device_view`` so attention kernels can read
    it without a 30.7 GiB VRAM table. Returns per-layer metadata tensors plus the
    mapped table (or a CPU tensor when no allocator is given, e.g. tests).
    """
    from safetensors import safe_open

    path = Path(snapshot) / ENGRAM_TABLE_FILE
    if not path.is_file():
        raise ValueError(f"Hy4.1-flash Engram table {path.name} is missing")
    prefix = f"model.layers.{layer}.engram_layer.multi_head_embedding.embedding"
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if (metadata.get("format") != "exl3_ngram_trellis" or metadata.get("K") != "4"
                or metadata.get("codebook") != "mul1"):
            raise ValueError("Hy4.1-flash Engram table requires K=4 MUL1 trellis format")
        trellis = handle.get_tensor(f"{prefix}.trellis")
    if trellis.dtype != torch.int16 or trellis.ndim != 2 or trellis.shape[1] != 25:
        raise ValueError(f"Engram table trellis must be int16 [rows, 25], got {trellis.dtype} {tuple(trellis.shape)}")
    if host_allocator is None:
        mapped = trellis
    else:
        region = host_allocator(f"layer{layer}.engram.trellis", tuple(trellis.shape), torch.int16)
        region.device_view.copy_(trellis)
        mapped = region.device_view
    result: dict[str, torch.Tensor | object] = {"trellis": mapped}
    # Sidecar hash/dequant metadata (present in the published table; absent in synthetic tests).
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        for key, suffix in (("head_bias", "head_bias"), ("head_offsets", "head_offsets"),
                            ("head_vocab_sizes", "head_vocab_sizes"),
                            ("layer_multipliers", "layer_multipliers")):
            full = f"{prefix}.{suffix}"
            if full in keys:
                result[key] = handle.get_tensor(full).to(mapped.device)
    return result


class Hy41WeightLoader(DirectWeightLoader):
    """Layer-wise loader for the Xylolabs EXL3 Hy4.1-flash checkpoint.

    The name/shape inspection half (``layer_tensor_names``, ``missing``,
    ``validate``) works on an inspected manifest without opening the CUDA
    transport. Opening the context enables the real transfers:

    * EXL3 dense projections are decoded and re-quantized according to the
      selected ``dense_format``: ``mxfp8`` (default,
      ``quantize_mul1_to_mxfp8_blocks`` + ``pack_weight(recipe='mxfp8')``),
      ``nvfp4`` (``quantize_mul1_to_nvfp4_blocks`` + ``pack_weight(recipe='nvfp4')``),
      or ``mxfp4`` (``quantize_mul1_to_mxfp4_blocks`` + ``pack_weight(recipe='mxfp4')``);
    * MLP expert projections go through ``load_exl3_mul1_experts`` into b12x
      uniform-K4 MUL1 trellis weights;
    * FP16 ``kv_b_proj`` / indexer / Engram projections are widened to BF16;
    * iHC gates stay FP32; norms/embedding stay BF16; ``lm_head`` is EXL3
      MXFP8; Engram tables map into host memory via ``host_allocator``
      (``core_storage.host_allocate`` in preparation).

    Two opt-in byte-saving levers are accepted as keyword arguments, all
    defaulting to the checkpoint/current behavior:

    * ``swa_kv_quantization="mxfp8"`` packs the 30 sliding-window ``kv_b_proj``
      matrices as MXFP8 (E4M3 values + E8M0 K/32 scales) instead of BF16;
    * ``host_embedding=True`` parks the BF16 ``embed_tokens`` table in
      device-visible mapped host memory instead of VRAM.
    """

    def __init__(
        self, manifest, device, *, progress=None, host_allocator=None, dense_format=None,
        swa_kv_quantization=None, host_embedding=False,
    ):
        from .exl3 import Exl3DequantCache

        self.config = ModelConfig.load(manifest.metadata_path)
        self._names = frozenset(manifest.tensors)
        self.host_allocator = host_allocator
        dense_format = DENSE_FORMAT if dense_format is None else dense_format
        if dense_format not in DENSE_FORMATS:
            raise ValueError(
                f"unsupported Hy4.1 dense format {dense_format!r}; expected one of {DENSE_FORMATS}")
        if swa_kv_quantization not in (None, *SWA_KV_QUANTIZATION_CHOICES):
            raise ValueError(
                f"unsupported Hy4.1 SWA kv_b quantization {swa_kv_quantization!r}; "
                f"expected None or one of {SWA_KV_QUANTIZATION_CHOICES}")
        self.dense_format = dense_format
        self.swa_kv_quantization = swa_kv_quantization
        self.host_embedding = bool(host_embedding)
        self._exl3_cache = Exl3DequantCache()
        super().__init__(manifest, device, progress=progress, progress_label="Load Hy4.1 weights")

    def _manifest_names(self) -> frozenset[str]:
        return self._names

    def close(self) -> None:
        self._exl3_cache.clear()

    def __exit__(self, *exc):
        try:
            return super().__exit__(*exc)
        finally:
            self.close()

    # -- shape map (CPU-inspectable, no transport needed) -----------------

    def layer_tensor_names(self, layer: int) -> dict[str, tuple[str, ...]]:
        """Return the checkpoint names each sub-block of `layer` needs."""
        plan = weight_plan(self.config)[layer]
        attn = f"model.layers.{layer}.self_attn"
        mlp = f"model.layers.{layer}.mlp"
        names: dict[str, tuple[str, ...]] = {
            "residual": (
                f"model.layers.{layer}.hc_attn_layer.hc_pre.hc_fn",
                f"model.layers.{layer}.hc_attn_layer.hc_pre.hc_scale",
                f"model.layers.{layer}.hc_attn_layer.hc_pre.hc_base",
                f"model.layers.{layer}.hc_mlp_layer.hc_pre.hc_fn",
                f"model.layers.{layer}.hc_mlp_layer.hc_pre.hc_scale",
                f"model.layers.{layer}.hc_mlp_layer.hc_pre.hc_base",
                f"model.layers.{layer}.input_layernorm.weight",
                f"model.layers.{layer}.post_attention_layernorm.weight",
                f"{attn}.post_proj_norm.weight",
            ),
            "attention": (
                f"{attn}.q_a_proj", f"{attn}.q_a_layernorm.weight",
                f"{attn}.q_b_proj", f"{attn}.kv_a_proj_with_mqa", f"{attn}.kv_a_layernorm.weight",
                f"{attn}.kv_b_proj.weight", f"{attn}.o_proj",
                f"{attn}.linear_gate", f"{attn}.learnable_sink_param",
            ),
        }
        if plan.sparse_indexer:
            indexer = f"{attn}.compressed_indexer"
            names["indexer"] = (
                f"{indexer}.query_projection", f"{indexer}.token_key_projection.weight",
                f"{indexer}.token_key_norm.weight", f"{indexer}.head_weight_projection.weight",
                f"{indexer}.key_value_projection.weight", f"{indexer}.key_gate_projection.weight",
                f"{indexer}.key_norm.weight", f"{indexer}.intra_group_ape",
            )
        if plan.dense_mlp:
            names["mlp"] = (
                f"{mlp}.gate_proj", f"{mlp}.up_proj", f"{mlp}.down_proj",
                f"{mlp}.post_fc2_norm.weight",
            )
        else:
            names["mlp"] = (
                f"{mlp}.gate.weight", f"{mlp}.gate.e_score_correction_bias",
                f"{mlp}.routed_expert_up_proj", f"{mlp}.routed_expert_down_proj",
                f"{mlp}.shared_experts.gate_proj", f"{mlp}.shared_experts.up_proj",
                f"{mlp}.shared_experts.down_proj", f"{mlp}.combine_output_norm.weight",
            )
        if plan.has_engram:
            e = f"model.layers.{layer}.engram_layer"
            names["engram"] = (
                f"{e}.key_proj.weight", f"{e}.key_proj.bias",
                f"{e}.value_proj.weight", f"{e}.value_proj.bias",
                f"{e}.head_norm.weight", f"{e}.norm_key.weight", f"{e}.norm_query.weight",
                f"{e}.unified_pre_gamma", f"{e}.branch_scales", f"{e}.lookup_table",
            )
        return names

    def missing(self, layer: int) -> list[str]:
        """Return layer tensor names (or EXL3 prefixes) absent from the manifest."""
        absent = []
        for key, entries in self.layer_tensor_names(layer).items():
            for entry in entries:
                if f"{entry}.trellis" in self._names:
                    continue
                if entry in self._names:
                    continue
                absent.append(entry)
        return absent

    def validate(self) -> None:
        """Fail closed when any layer lacks a required tensor or EXL3 companion."""
        problems = []
        for layer in range(self.config.layers):
            absent = self.missing(layer)
            if absent:
                problems.append(f"layer {layer}: {', '.join(absent[:4])}")
        if "model.embed_tokens.weight" not in self._names:
            problems.append("model.embed_tokens.weight")
        if not any(name.startswith("lm_head.") for name in self._names):
            problems.append("lm_head")
        if problems:
            raise ValueError("Hy4.1-flash checkpoint is missing tensors: " + "; ".join(problems))

    def expected_mxfp8_prefixed(self, layer: int) -> tuple[str, ...]:
        """Dense EXL3 projections of `layer` decoded to MXFP8."""
        attn = f"model.layers.{layer}.self_attn"
        names = [f"{attn}.q_a_proj", f"{attn}.q_b_proj", f"{attn}.kv_a_proj_with_mqa",
                 f"{attn}.o_proj", f"{attn}.linear_gate"]
        if layer in SPARSE_LAYER_IDS:
            names.append(f"{attn}.compressed_indexer.query_projection")
        mlp = f"model.layers.{layer}.mlp"
        if layer == 0:
            names += [f"{mlp}.gate_proj", f"{mlp}.up_proj", f"{mlp}.down_proj"]
        else:
            names += [f"{mlp}.routed_expert_down_proj", f"{mlp}.routed_expert_up_proj",
                      f"{mlp}.shared_experts.gate_proj", f"{mlp}.shared_experts.up_proj",
                      f"{mlp}.shared_experts.down_proj"]
        return tuple(names)

    def expert_prefixes(self, layer: int) -> tuple[str, ...]:
        count = int(self.config.text["n_routed_experts"])
        return tuple(f"model.layers.{layer}.mlp.experts.{e}" for e in range(count))

    def shape_table(self, layer: int) -> dict[str, tuple[tuple[int, ...], str]]:
        """Checkpoint name -> (shape, dtype) for every tensor ``load_layer`` reads.

        Built from the validated geometry so a CPU test can compare it against the
        inspected manifest headers without opening the direct-load transport.
        """
        from .exl3 import expected_exl3_linear_shape

        text = self.config.text
        hidden = int(text["hidden_size"])
        heads = 32 if layer in SPARSE_LAYER_IDS else 64
        dense = layer == 0
        latent = int(text["routed_expert_hidden_size"])
        inter = int(text["moe_intermediate_size"])
        table: dict[str, tuple[tuple[int, ...], str]] = {}

        def exl3(prefix: str):
            shape = expected_exl3_linear_shape(self.config, prefix)
            if shape is None:
                raise ValueError(f"no EXL3 shape for {prefix}")
            n_dim, k_dim = shape
            # EXL3 trellis storage pads the output dimension to a 128-row block
            # (text kv_a_proj_with_mqa 576 -> 640 with zero rows 576..639).
            stored_n = (n_dim + 127) // 128 * 128
            stored_k = (k_dim + 127) // 128 * 128
            tile = 80 if (layer == 0 and prefix.startswith(f"model.layers.0.mlp.")) else 96
            table[f"{prefix}.trellis"] = ((stored_k // 16, stored_n // 16, tile), "I16")
            table[f"{prefix}.suh"] = ((stored_k,), "F16")
            table[f"{prefix}.svh"] = ((stored_n,), "F16")
            table[f"{prefix}.mul1"] = ((), "I32")

        for prefix in self.expected_mxfp8_prefixed(layer):
            exl3(prefix)
        attn = f"model.layers.{layer}.self_attn"
        table[f"{attn}.kv_b_proj.weight"] = ((heads * (192 + 256), 512), "F16")
        table[f"{attn}.q_a_layernorm.weight"] = ((1024,), "BF16")
        table[f"{attn}.kv_a_layernorm.weight"] = ((512,), "BF16")
        table[f"{attn}.learnable_sink_param"] = ((heads,), "F32")
        prefix = f"model.layers.{layer}"
        for hc in ("hc_attn_layer.hc_pre", "hc_mlp_layer.hc_pre"):
            table[f"{prefix}.{hc}.hc_fn"] = ((8, 4 * hidden), "F32")
            table[f"{prefix}.{hc}.hc_scale"] = ((2,), "F32")
            table[f"{prefix}.{hc}.hc_base"] = ((8,), "F32")
        table[f"{prefix}.input_layernorm.weight"] = ((hidden,), "BF16")
        table[f"{prefix}.post_attention_layernorm.weight"] = ((hidden,), "BF16")
        table[f"{attn}.post_proj_norm.weight"] = ((hidden,), "BF16")
        if layer in SPARSE_LAYER_IDS:
            idx = f"{attn}.compressed_indexer"
            table[f"{idx}.token_key_projection.weight"] = ((128, hidden), "F16")
            table[f"{idx}.token_key_norm.weight"] = ((128,), "BF16")
            table[f"{idx}.head_weight_projection.weight"] = ((16, hidden), "F16")
            table[f"{idx}.key_value_projection.weight"] = ((128, 128), "F32")
            table[f"{idx}.key_gate_projection.weight"] = ((128, 128), "F32")
            table[f"{idx}.key_norm.weight"] = ((128,), "F32")
            table[f"{idx}.intra_group_ape"] = ((4, 128), "F32")
        mlp = f"{prefix}.mlp"
        if dense:
            table[f"{mlp}.post_fc2_norm.weight"] = ((hidden,), "BF16")
        else:
            table[f"{mlp}.gate.weight"] = ((int(text["n_routed_experts"]), hidden), "F16")
            table[f"{mlp}.gate.e_score_correction_bias"] = ((int(text["n_routed_experts"]),), "F32")
            table[f"{mlp}.combine_output_norm.weight"] = ((hidden,), "BF16")
            for e_prefix in self.expert_prefixes(layer):
                for proj, (n_dim, k_dim) in (("gate_proj", (inter, latent)), ("up_proj", (inter, latent)),
                                             ("down_proj", (latent, inter))):
                    base = f"{e_prefix}.{proj}"
                    table[f"{base}.trellis"] = ((k_dim // 16, n_dim // 16, 64), "I16")
                    table[f"{base}.suh"] = ((k_dim,), "F16")
                    table[f"{base}.svh"] = ((n_dim,), "F16")
                    table[f"{base}.mul1"] = ((), "I32")
        if layer in ENGRAM_WEIGHT_LAYERS:
            e = f"{prefix}.engram_layer"
            table[f"{e}.key_proj.weight"] = ((4 * hidden, 1536), "F16")
            table[f"{e}.key_proj.bias"] = ((4 * hidden,), "F16")
            table[f"{e}.value_proj.weight"] = ((hidden, 1536), "F16")
            table[f"{e}.value_proj.bias"] = ((hidden,), "F16")
            table[f"{e}.head_norm.weight"] = ((16, 96), "F16")
            table[f"{e}.norm_key.weight"] = ((4, hidden), "F16")
            table[f"{e}.norm_query.weight"] = ((4, hidden), "F16")
            table[f"{e}.unified_pre_gamma"] = ((hidden,), "BF16")
            table[f"{e}.branch_scales"] = ((4, hidden), "F16")
            table[f"{e}.lookup_table"] = ((int(text["vocab_size"]),), "I32")
        return table

    def check_shapes(self, layer: int) -> list[str]:
        """Compare ``shape_table(layer)`` against inspected manifest headers; return mismatches."""
        table = self.shape_table(layer)
        problems = []
        for name, (shape, dtype) in table.items():
            entry = self.manifest.tensors.get(name)
            if entry is None:
                problems.append(f"{name}: missing from manifest")
                continue
            if tuple(entry.shape) != shape or entry.dtype != dtype:
                problems.append(f"{name}: expected {shape} {dtype}, manifest has {tuple(entry.shape)} {entry.dtype}")
        return problems

    # -- real loading ------------------------------------------------------

    def _mul1_sentinel(self, prefix: str):
        """Read and validate a projection's EXL3 MUL1 sentinel."""
        import torch
        from ignition.preparation.persistent import persistent_empty

        from .exl3 import validate_mul1_sentinel

        self._require_open()
        source = self._sources[f"{prefix}.mul1"]
        target = persistent_empty(source.shape, source.dtype, self.device)
        self._copy(target, source, numeric=False)
        self._session.flush()
        validate_mul1_sentinel(target, name=f"{prefix}.mul1")
        return target

    def _dense_spec(self, prefix: str):
        """Validate one EXL3 dense projection and return its decode geometry."""
        from types import SimpleNamespace

        from .exl3 import expected_exl3_linear_shape

        expected = expected_exl3_linear_shape(self.config, prefix)
        if expected is None:
            raise ValueError(f"{prefix}: not an EXL3 dense projection")
        n_dim, k_dim = expected
        trellis_src = self._sources[f"{prefix}.trellis"]
        suh_src = self._sources[f"{prefix}.suh"]
        svh_src = self._sources[f"{prefix}.svh"]
        tile_i16 = int(trellis_src.shape[2])
        k_tiles, n_tiles = int(trellis_src.shape[0]), int(trellis_src.shape[1])
        stored_k, stored_n = k_tiles * 16, n_tiles * 16
        if n_dim % 16 or k_dim % 16:
            raise ValueError(f"{prefix}: EXL3 dimensions must be 16-aligned, got {(n_dim, k_dim)}")
        if stored_k != (k_dim + 127) // 128 * 128 or stored_n != (n_dim + 127) // 128 * 128:
            raise ValueError(
                f"{prefix}.trellis: expected stored grid {((k_dim + 127) // 128 * 8, (n_dim + 127) // 128 * 8)}, "
                f"got {(k_tiles, n_tiles)}")
        if int(suh_src.shape[0]) != stored_k or int(svh_src.shape[0]) != stored_n:
            raise ValueError(f"{prefix}: scale lengths must match the stored padded dimensions")
        self._mul1_sentinel(prefix)
        return SimpleNamespace(
            prefix=prefix, n_dim=n_dim, k_dim=k_dim, trellis_src=trellis_src, suh_src=suh_src,
            svh_src=svh_src, tile_i16=tile_i16, k_tiles=k_tiles, n_tiles=n_tiles,
            stored_k=stored_k, stored_n=stored_n)

    def _iter_dense_blocks(self, spec, chunk_n: int):
        """Yield ``(row0, row1, w_nk)`` FP32 decoded row blocks of one dense projection."""
        import torch
        from .exl3 import (
            _apply_h128_and_scales,
            dequantize_mul1_tiles,
            hadamard_128_matrix,
            mul1_codebook_lut,
        )

        lut = mul1_codebook_lut(self.device, cache=self._exl3_cache)
        h128 = hadamard_128_matrix(self.device, cache=self._exl3_cache)
        suh = torch.empty((spec.stored_k,), dtype=torch.float16, device=self.device)
        self._copy(suh, spec.suh_src, numeric=False)
        self._session.flush()
        if spec.n_dim <= chunk_n:
            trellis = torch.empty((spec.k_tiles, spec.n_tiles, spec.tile_i16),
                                  dtype=torch.int16, device=self.device)
            svh = torch.empty((spec.stored_n,), dtype=torch.float16, device=self.device)
            self._copy(trellis, spec.trellis_src, numeric=False)
            self._copy(svh, spec.svh_src, numeric=False)
            self._session.flush()
            q_kn = dequantize_mul1_tiles(trellis, lut=lut, cache=self._exl3_cache)
            del trellis
            w_nk = _apply_h128_and_scales(q_kn, suh, svh, h128)
            del q_kn, svh, suh
            yield 0, spec.n_dim, w_nk[:spec.n_dim, :spec.k_dim]
            del w_nk
            self._session.flush()
            return
        for r0 in range(0, spec.n_dim, chunk_n):
            r1 = min(r0 + chunk_n, spec.n_dim)
            trellis = torch.empty((spec.k_tiles, (r1 - r0) // 16, spec.tile_i16),
                                  dtype=torch.int16, device=self.device)
            svh = torch.empty((r1 - r0,), dtype=torch.float16, device=self.device)
            self._copy(trellis, spec.trellis_src[:, r0 // 16:r1 // 16, :], numeric=False)
            self._copy(svh, spec.svh_src[r0:r1], numeric=False)
            self._session.flush()
            q_kn = dequantize_mul1_tiles(trellis, lut=lut, cache=self._exl3_cache)
            del trellis
            w_nk = _apply_h128_and_scales(q_kn, suh, svh, h128)
            del q_kn, svh
            yield r0, r1, w_nk[:, :spec.k_dim]
            del w_nk
        self._session.flush()
        del suh

    def _mxfp8_blocks(self, specs, chunk_n: int):
        """Quantize one or more dense projections into concatenated MXFP8 blocks."""
        import torch
        from .exl3 import _quantize_fp32_to_mxfp8_blocks

        k_dim = specs[0].k_dim
        if any(spec.k_dim != k_dim for spec in specs):
            raise ValueError("fused MXFP8 projections must share the input width")
        rows = sum(spec.n_dim for spec in specs)
        values = torch.empty((rows, k_dim), dtype=torch.float8_e4m3fn, device=self.device)
        scales = torch.empty((rows, k_dim // 32), dtype=torch.uint8, device=self.device)
        row = 0
        for spec in specs:
            for r0, r1, w_nk in self._iter_dense_blocks(spec, chunk_n):
                v_chunk, s_chunk = _quantize_fp32_to_mxfp8_blocks(w_nk, name=spec.prefix)
                values[row + r0:row + r1].copy_(v_chunk)
                scales[row + r0:row + r1].copy_(s_chunk)
            row += spec.n_dim
        return values, scales

    def load_mxfp8_linear(self, prefix: str, *, chunk_n: int = 2048):
        """Decode one EXL3 dense projection and pack it as a b12x MXFP8 linear weight.

        EXL3 storage pads the output rows to 128-row blocks (text
        ``kv_a_proj_with_mqa`` 576 -> 640 with zero tail rows); the logical
        projection is the leading ``n_dim x k_dim`` slice, so padded rows are
        dropped after decode. Wide projections (``lm_head``, layer-0 MLP) are
        decoded and quantized in row chunks to bound transient FP32 memory.
        """
        from b12x.gemm.blockscaled import pack_weight
        from ignition.preparation.persistent import persistent_empty

        self._require_open()
        values, scales = self._mxfp8_blocks([self._dense_spec(prefix)], chunk_n)
        return pack_weight(values, scales, recipe="mxfp8", allocate=persistent_empty)

    def _mxfp4_blocks(self, specs, chunk_n: int):
        """Quantize one or more dense projections into concatenated MXFP4 blocks."""
        import torch
        from .exl3 import _quantize_fp32_to_mxfp4_blocks

        k_dim = specs[0].k_dim
        if any(spec.k_dim != k_dim for spec in specs):
            raise ValueError("fused MXFP4 projections must share the input width")
        if k_dim % 32:
            raise ValueError(f"fused MXFP4 projections require a 32-aligned input width, got {k_dim}")
        rows = sum(spec.n_dim for spec in specs)
        values = torch.empty((rows, k_dim // 2), dtype=torch.uint8, device=self.device)
        scales = torch.empty((rows, k_dim // 32), dtype=torch.uint8, device=self.device)
        row = 0
        for spec in specs:
            for r0, r1, w_nk in self._iter_dense_blocks(spec, chunk_n):
                v_chunk, s_chunk = _quantize_fp32_to_mxfp4_blocks(w_nk, name=spec.prefix)
                values[row + r0:row + r1].copy_(v_chunk)
                scales[row + r0:row + r1].copy_(s_chunk)
            row += spec.n_dim
        return values, scales

    def load_mxfp4_linear(self, prefix: str, *, chunk_n: int = 2048):
        """Decode one EXL3 dense projection and pack it as a b12x MXFP4 linear weight.

        Opt-in counterpart of ``load_mxfp8_linear``: identical EXL3 MUL1 decode,
        then E2M1 values (two per byte) plus swizzled E8M0 K/32 block scales.
        """
        from b12x.gemm.blockscaled import pack_weight
        from b12x.quantization import swizzle_block_scale
        from ignition.preparation.persistent import persistent_empty

        self._require_open()
        values, scales = self._mxfp4_blocks([self._dense_spec(prefix)], chunk_n)
        return pack_weight(values, swizzle_block_scale(scales, allocate=persistent_empty),
                           recipe="mxfp4", allocate=persistent_empty)

    def _nvfp4_blocks(self, specs, chunk_n: int):
        """Quantize one or more dense projections into concatenated NVFP4 blocks with one gain."""
        import torch
        from .exl3 import _nvfp4_global_scale, _quantize_fp32_to_nvfp4_blocks

        k_dim = specs[0].k_dim
        if any(spec.k_dim != k_dim for spec in specs):
            raise ValueError("fused NVFP4 projections must share the input width")
        if k_dim % 16:
            raise ValueError(f"fused NVFP4 projections require a 16-aligned input width, got {k_dim}")
        max_abs = torch.zeros((), dtype=torch.float32, device=self.device)
        for spec in specs:
            for _r0, _r1, w_nk in self._iter_dense_blocks(spec, chunk_n):
                max_abs = torch.maximum(max_abs, w_nk.abs().amax())
        global_scale = _nvfp4_global_scale(max_abs)
        rows = sum(spec.n_dim for spec in specs)
        values = torch.empty((rows, k_dim // 2), dtype=torch.uint8, device=self.device)
        scales = torch.empty((rows, k_dim // 16), dtype=torch.float8_e4m3fn, device=self.device)
        row = 0
        for spec in specs:
            for r0, r1, w_nk in self._iter_dense_blocks(spec, chunk_n):
                v_chunk, s_chunk = _quantize_fp32_to_nvfp4_blocks(
                    w_nk, global_scale=global_scale, name=spec.prefix)
                values[row + r0:row + r1].copy_(v_chunk)
                scales[row + r0:row + r1].copy_(s_chunk)
            row += spec.n_dim
        return values, scales, global_scale

    def load_nvfp4_linear(self, prefix: str, *, chunk_n: int = 2048):
        """Decode one EXL3 dense projection and pack it as a b12x NVFP4 linear weight.

        Opt-in counterpart of ``load_mxfp8_linear``: identical EXL3 MUL1 decode,
        then E2M1 values (two per byte), per-block E4M3 K/16 scales selected by
        the MSE search around ``amax / 6``, and one FP32 global gain
        (``global_scale_kind='multiplier'``). Wide projections are decoded in two
        row-chunk passes so the global scale covers the whole matrix while
        transient FP32 memory stays bounded.
        """
        from b12x.gemm.blockscaled import pack_weight
        from b12x.quantization import swizzle_block_scale
        from ignition.preparation.persistent import persistent_empty

        self._require_open()
        values, scales, global_scale = self._nvfp4_blocks([self._dense_spec(prefix)], chunk_n)
        gain = persistent_empty((1,), dtype=torch.float32, device=self.device)
        gain.copy_((1.0 / global_scale).reshape(1).to(torch.float32))
        return pack_weight(values, swizzle_block_scale(scales, allocate=persistent_empty),
                           recipe="nvfp4", global_scale=gain,
                           global_scale_kind="multiplier", allocate=persistent_empty)

    def load_dense_gate_up(self, gate_prefix: str, up_prefix: str, *, chunk_n: int = 2048):
        """Load a dense MLP gate/up pair as ONE fused packed weight (gate rows, then up).

        The serving graphs read a single fused gate-up projection, so the pair is
        decoded and packed once here instead of materialising separate packed
        gate/up weights that would be re-packed per graph.
        """
        from b12x.gemm.blockscaled import pack_weight
        from b12x.quantization import swizzle_block_scale
        from ignition.preparation.persistent import persistent_empty

        self._require_open()
        specs = [self._dense_spec(gate_prefix), self._dense_spec(up_prefix)]
        if self.dense_format == "nvfp4":
            values, scales, global_scale = self._nvfp4_blocks(specs, chunk_n)
            gain = persistent_empty((1,), dtype=torch.float32, device=self.device)
            gain.copy_((1.0 / global_scale).reshape(1).to(torch.float32))
            return pack_weight(values, swizzle_block_scale(scales, allocate=persistent_empty),
                               recipe="nvfp4", global_scale=gain,
                               global_scale_kind="multiplier", allocate=persistent_empty)
        if self.dense_format == "mxfp4":
            values, scales = self._mxfp4_blocks(specs, chunk_n)
            return pack_weight(values, swizzle_block_scale(scales, allocate=persistent_empty),
                               recipe="mxfp4", allocate=persistent_empty)
        values, scales = self._mxfp8_blocks(specs, chunk_n)
        return pack_weight(values, scales, recipe="mxfp8", allocate=persistent_empty)

    def load_dense_linear(self, prefix: str, *, chunk_n: int = 2048):
        """Pack one EXL3 dense projection using the configured dense format."""
        if self.dense_format == "nvfp4":
            return self.load_nvfp4_linear(prefix, chunk_n=chunk_n)
        if self.dense_format == "mxfp4":
            return self.load_mxfp4_linear(prefix, chunk_n=chunk_n)
        return self.load_mxfp8_linear(prefix, chunk_n=chunk_n)

    def load_bf16_tensor(self, name: str):
        """Load a checkpoint tensor promoted to BF16 (FP16/FP32 sources)."""
        return self.load_tensor(name, dtype=torch.bfloat16)

    def load_fp32_tensor(self, name: str):
        return self.load_tensor(name, dtype=torch.float32)

    def load_bf16_linear(self, name: str, *, temporary: bool = False):
        """Load an unquantized FP16 2D weight (e.g. kv_b_proj) widened to BF16."""
        return self.load_tensor(name, dtype=torch.bfloat16, temporary=temporary)

    def load_mxfp8_kv_b_proj(self, name: str, *, heads: int):
        """Load a sliding-window ``kv_b_proj`` FP16 weight packed as MXFP8.

        Returns a :class:`byte_levers.PackedKvBProjection` wrapping b12x's packed
        ``MXFP8LinearWeight`` (values, retained row scales, swizzled MMA scales)
        on CUDA, or the CPU reference :class:`byte_levers.Mxfp8Weight` container.
        The decoder runs the per-head absorption/expansion through
        ``BatchedQuantizedProjection`` on SM120/121.
        """
        from ignition.preparation.persistent import persistent_empty

        from .byte_levers import PackedKvBProjection

        raw = self.load_tensor(name, dtype=torch.bfloat16, temporary=True)
        allocate = persistent_empty if raw.is_cuda else None
        packed = pack_mxfp8_weight(raw, allocate=allocate)
        del raw
        return PackedKvBProjection(packed, heads=heads)

    def _decode_exl3_dense_bf16(self, prefix: str, *, chunk_n: int = 2048):
        """Decode one EXL3 dense projection to a temporary BF16 ``[N, K]`` in row chunks."""
        import torch

        from .exl3 import (
            _apply_h128_and_scales,
            dequantize_mul1_tiles,
            expected_exl3_linear_shape,
            hadamard_128_matrix,
            mul1_codebook_lut,
        )

        self._require_open()
        expected = expected_exl3_linear_shape(self.config, prefix)
        if expected is None:
            raise ValueError(f"{prefix}: not an EXL3 dense projection")
        n_dim, k_dim = expected
        trellis_src = self._sources[f"{prefix}.trellis"]
        suh_src = self._sources[f"{prefix}.suh"]
        svh_src = self._sources[f"{prefix}.svh"]
        tile_i16 = int(trellis_src.shape[2])
        k_tiles, n_tiles = int(trellis_src.shape[0]), int(trellis_src.shape[1])
        stored_k, stored_n = k_tiles * 16, n_tiles * 16
        if n_dim % 16 or k_dim % 16:
            raise ValueError(f"{prefix}: EXL3 dimensions must be 16-aligned, got {(n_dim, k_dim)}")
        if stored_k != (k_dim + 127) // 128 * 128 or stored_n != (n_dim + 127) // 128 * 128:
            raise ValueError(
                f"{prefix}.trellis: expected stored grid {((k_dim + 127) // 128 * 8, (n_dim + 127) // 128 * 8)}, "
                f"got {(k_tiles, n_tiles)}")
        if int(suh_src.shape[0]) != stored_k or int(svh_src.shape[0]) != stored_n:
            raise ValueError(f"{prefix}: scale lengths must match the stored padded dimensions")
        self._mul1_sentinel(prefix)
        suh = torch.empty((stored_k,), dtype=torch.float16, device=self.device)
        self._copy(suh, suh_src, numeric=False)
        self._session.flush()
        lut = mul1_codebook_lut(self.device, cache=self._exl3_cache)
        h128 = hadamard_128_matrix(self.device, cache=self._exl3_cache)
        out = torch.empty((n_dim, k_dim), dtype=torch.bfloat16, device=self.device)
        for r0 in range(0, n_dim, chunk_n):
            r1 = min(r0 + chunk_n, n_dim)
            trellis = torch.empty((k_tiles, (r1 - r0) // 16, tile_i16),
                                  dtype=torch.int16, device=self.device)
            svh = torch.empty((r1 - r0,), dtype=torch.float16, device=self.device)
            self._copy(trellis, trellis_src[:, r0 // 16:r1 // 16, :], numeric=False)
            self._copy(svh, svh_src[r0:r1], numeric=False)
            self._session.flush()
            q_kn = dequantize_mul1_tiles(trellis, lut=lut, cache=self._exl3_cache)
            del trellis
            w_nk = _apply_h128_and_scales(q_kn, suh, svh, h128)
            del q_kn, svh
            out[r0:r1].copy_(w_nk[:, :k_dim].to(torch.bfloat16))
            del w_nk
        self._session.flush()
        del suh
        return out

    def load_engram_table(self, layer: int):
        """Map the layer's 30.7 GiB-class Engram trellis into host memory plus its hash metadata."""
        loaded = load_host_ngram_table(self.manifest.snapshot, layer, host_allocator=self.host_allocator)
        return loaded

    def load_layer_weights(self, layer: int) -> "LayerWeights":
        """Load one decoder layer's tensors into serving representations."""
        from .exl3 import load_exl3_mul1_experts

        self._require_open()
        text = self.config.text
        hidden = int(text["hidden_size"])
        prefix = f"model.layers.{layer}"
        attn = f"{prefix}.self_attn"
        mlp = f"{prefix}.mlp"
        heads = 32 if layer in SPARSE_LAYER_IDS else 64

        def mxfp8s(names):
            return {name: self.load_dense_linear(name) for name in names}

        attn_prefixes = [f"{attn}.q_a_proj", f"{attn}.q_b_proj", f"{attn}.kv_a_proj_with_mqa",
                         f"{attn}.o_proj", f"{attn}.linear_gate"]
        dense = mxfp8s(attn_prefixes)
        from types import SimpleNamespace

        attention = {
            "weights": SimpleNamespace(
                heads=heads,
                q_a_proj=dense[f"{attn}.q_a_proj"],
                q_a_layernorm=self.load_bf16_tensor(f"{attn}.q_a_layernorm.weight"),
                q_b_proj=dense[f"{attn}.q_b_proj"],
                kv_a_proj_with_mqa=dense[f"{attn}.kv_a_proj_with_mqa"],
                kv_a_layernorm=self.load_bf16_tensor(f"{attn}.kv_a_layernorm.weight"),
                # The BF16 kv_b_proj is only consumed by ``static_layer_weights`` to
                # build the split ``key_half``/``value_half`` tensors the graphs read,
                # so it is loaded temporary instead of retaining a second ~1 GiB copy
                # in persistent storage alongside the halves.
                kv_b_proj=(
                    self.load_mxfp8_kv_b_proj(f"{attn}.kv_b_proj.weight", heads=heads)
                    if layer not in SPARSE_LAYER_IDS and self.swa_kv_quantization == "mxfp8"
                    else self.load_bf16_linear(f"{attn}.kv_b_proj.weight", temporary=True)),
                linear_gate=dense[f"{attn}.linear_gate"],
                o_proj=dense[f"{attn}.o_proj"],
                sink=self.load_fp32_tensor(f"{attn}.learnable_sink_param"),
            ),
        }
        if layer in SPARSE_LAYER_IDS:
            idx = f"{attn}.compressed_indexer"
            attention["indexer"] = {
                "query_projection": self.load_dense_linear(f"{idx}.query_projection"),
                "token_key_projection": self.load_bf16_tensor(f"{idx}.token_key_projection.weight"),
                "token_key_norm": self.load_bf16_tensor(f"{idx}.token_key_norm.weight"),
                "head_weight_projection": self.load_bf16_tensor(f"{idx}.head_weight_projection.weight"),
                "key_value_projection": self.load_bf16_tensor(f"{idx}.key_value_projection.weight"),
                "key_gate_projection": self.load_bf16_tensor(f"{idx}.key_gate_projection.weight"),
                "key_norm": self.load_bf16_tensor(f"{idx}.key_norm.weight"),
                "intra_group_ape": self.load_bf16_tensor(f"{idx}.intra_group_ape"),
            }
        residual = {
            "attn_fn": self.load_fp32_tensor(f"{prefix}.hc_attn_layer.hc_pre.hc_fn"),
            "attn_scale": self.load_fp32_tensor(f"{prefix}.hc_attn_layer.hc_pre.hc_scale"),
            "attn_base": self.load_fp32_tensor(f"{prefix}.hc_attn_layer.hc_pre.hc_base"),
            "ffn_fn": self.load_fp32_tensor(f"{prefix}.hc_mlp_layer.hc_pre.hc_fn"),
            "ffn_scale": self.load_fp32_tensor(f"{prefix}.hc_mlp_layer.hc_pre.hc_scale"),
            "ffn_base": self.load_fp32_tensor(f"{prefix}.hc_mlp_layer.hc_pre.hc_base"),
            "input_layernorm": self.load_bf16_tensor(f"{prefix}.input_layernorm.weight"),
            "post_attention_layernorm": self.load_bf16_tensor(f"{prefix}.post_attention_layernorm.weight"),
            "post_proj_norm": self.load_bf16_tensor(f"{attn}.post_proj_norm.weight"),
        }
        if layer == 0:
            gate_up = self.load_dense_gate_up(f"{mlp}.gate_proj", f"{mlp}.up_proj")
            dense_mlp = {"down": self.load_dense_linear(f"{mlp}.down_proj")}
            mlp_weights = {
                "kind": "dense",
                "gate_up": gate_up,
                "down": dense_mlp["down"],
                "post_fc2_norm": self.load_bf16_tensor(f"{mlp}.post_fc2_norm.weight"),
            }
        else:
            shared_gate_up = self.load_dense_gate_up(
                f"{mlp}.shared_experts.gate_proj", f"{mlp}.shared_experts.up_proj")
            latent_prefixes = [f"{mlp}.routed_expert_down_proj", f"{mlp}.routed_expert_up_proj",
                               f"{mlp}.shared_experts.down_proj"]
            dense_mlp = mxfp8s(latent_prefixes)
            expert_prefixes = self.expert_prefixes(layer)
            experts = load_exl3_mul1_experts(
                self, expert_prefixes,
                hidden_size=int(text["routed_expert_hidden_size"]),
                intermediate_size=int(text["moe_intermediate_size"]),
                intermediate_range=None,
                swiglu_limit=float(text["swiglu_limit"]),
                layer=layer,
            )
            mlp_weights = {
                "kind": "latent_moe",
                "router_weight": self.load_bf16_tensor(f"{mlp}.gate.weight"),
                "correction_bias": self.load_fp32_tensor(f"{mlp}.gate.e_score_correction_bias"),
                "pre_expert": dense_mlp[f"{mlp}.routed_expert_down_proj"],
                "post_expert": dense_mlp[f"{mlp}.routed_expert_up_proj"],
                "shared_gate_up": shared_gate_up,
                "shared_down": dense_mlp[f"{mlp}.shared_experts.down_proj"],
                "combine_output_norm": self.load_bf16_tensor(f"{mlp}.combine_output_norm.weight"),
                "experts": experts,
                "top_k": int(text["num_experts_per_tok"]),
                "routed_scaling_factor": float(text["routed_scaling_factor"]),
                "swiglu_limit": float(text["swiglu_limit"]),
            }
        engram = None
        if layer in ENGRAM_WEIGHT_LAYERS:
            e = f"{prefix}.engram_layer"
            table = self.load_engram_table(layer)
            engram = {
                "table": table,
                "key_proj": self.load_bf16_tensor(f"{e}.key_proj.weight"),
                "key_bias": self.load_bf16_tensor(f"{e}.key_proj.bias"),
                "value_proj": self.load_bf16_tensor(f"{e}.value_proj.weight"),
                "value_bias": self.load_bf16_tensor(f"{e}.value_proj.bias"),
                "head_norm": self.load_bf16_tensor(f"{e}.head_norm.weight"),
                "norm_key": self.load_bf16_tensor(f"{e}.norm_key.weight"),
                "norm_query": self.load_bf16_tensor(f"{e}.norm_query.weight"),
                "unified_pre_gamma": self.load_tensor(f"{e}.unified_pre_gamma"),
                "branch_scales": self.load_bf16_tensor(f"{e}.branch_scales"),
                "lookup_table": self.load_tensor(f"{e}.lookup_table"),
            }
        return LayerWeights(attention=attention, mlp=mlp_weights, residual=residual, engram=engram)

    def load_model_weights(self):
        """Load the checkpoint-level tensors (embedding, final norm, hc_head, lm_head)."""
        self._require_open()
        if self.host_embedding:
            temporary = self.load_tensor(
                "model.embed_tokens.weight", dtype=torch.bfloat16, temporary=True)
            device = torch.device(self.device)
            embed, owner = park_embedding_on_host(
                temporary, device, host_allocator=self.host_allocator)
            del temporary
            embed = mark_host_embedded(embed, owner)
        else:
            embed = self.load_bf16_tensor("model.embed_tokens.weight")
        norm = self.load_bf16_tensor("model.norm.weight")
        hc_head = {
            "fn": self.load_fp32_tensor("model.hc_head.hc_head_fn"),
            "base": self.load_fp32_tensor("model.hc_head.hc_head_base"),
            "scale": self.load_fp32_tensor("model.hc_head.hc_head_scale"),
        }
        # lm_head: chunked EXL3 -> configured dense format (vocabulary-sized, never fully decoded in FP32).
        head = self.load_dense_linear("lm_head", chunk_n=2048)
        return {"embed_tokens": embed, "norm": norm, "hc_head": hc_head, "lm_head": head}


def model_tensor_names() -> tuple[str, ...]:
    """Checkpoint-level tensors outside the decoder layer stack."""
    return (
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.hc_head.hc_head_fn",
        "model.hc_head.hc_head_base",
        "model.hc_head.hc_head_scale",
        "lm_head.trellis",
    )


# Expose the static geometry for tests without importing torch at declaration time.
GEOMETRY = TEXT_GEOMETRY
