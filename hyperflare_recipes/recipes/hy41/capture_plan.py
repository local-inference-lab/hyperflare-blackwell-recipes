# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash captured-forward plan: 42 layer nodes on the DeepSeek V4.1 machinery.

The DeepSeek V4.1 recipe captures a decoder whose per-layer nodes are prepared
components (iHC/MHC hyperconnection, compressed MLA attention, FP8 indexer with
gated compression, Engram lookup, SwiGLU MLP, sigmoid/sqrtsoftplus router, and
routed MUL1 experts). Hy4.1-flash reuses that assembled graph-catalog machinery
(``serving_modes`` / ``prefill_modes`` / ``prefill_variants`` and the Ignition
graph signatures) with prepared compositions that now exist and were verified
against CPU oracles (``reference.py``: pre-only iHC, dense_mla
576/512 BF16 latent attention with learned sink, LatentMoE at latent 1536,
layer-0 dense MLP, Engram over the K=4 MUL1 host table, and the kpool-4
compressed indexer over pooled index pages). Every layer node's components are
``CPU_VERIFIED``; ``GPU_MISSING_KERNELS`` is empty.

This module is CPU-only: ``capture_plan`` builds the catalog descriptions and
the 42 ``LayerNode`` entries without touching CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass

from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.parameters import SpeculationParameters

from hyperflare_recipes.components.prompt_logprobs import (
    prefill_modes,
    prefill_variants,
    terminal_prefill_capacities,
)

from .config import (
    DENSE_MLP_LAYERS,
    DFLY_NUM_LAYERS,
    ENGRAM_WEIGHT_LAYERS,
    PAGE_TOKENS,
    SPARSE_LAYER_IDS,
    ModelConfig,
)

__all__ = [
    "GPU_MISSING_KERNELS",
    "CapturePlan",
    "DFlyDraftNode",
    "LayerNode",
    "MissingKernel",
    "NodeComponent",
    "capture_plan",
    "draft_graphs",
    "draft_nodes",
    "graph_catalog_signatures",
    "layer_nodes",
]

# Status vocabulary: "cpu-verified" has a CPU-tested implementation in this
# worktree; "gpu-kernel-missing" needs a production GPU kernel or captured path.
CPU_VERIFIED = "cpu-verified"
GPU_KERNEL_MISSING = "gpu-kernel-missing"


@dataclass(frozen=True)
class MissingKernel:
    """One GPU-side production piece a captured Hy4.1 forward needs."""

    name: str
    reason: str
    layers: str
    deepseek41_reference: str

    def to_dict(self) -> dict:
        return {"name": self.name, "reason": self.reason, "layers": self.layers,
                "deepseek41_reference": self.deepseek41_reference}


GPU_MISSING_KERNELS: tuple[MissingKernel, ...] = ()


@dataclass(frozen=True)
class NodeComponent:
    """One captured sub-operation of a decoder layer and its implementation status."""

    role: str
    deepseek41_reference: str
    hy41_implementation: str
    status: str

    def to_dict(self) -> dict:
        return {"role": self.role, "deepseek41_reference": self.deepseek41_reference,
                "hy41_implementation": self.hy41_implementation, "status": self.status}


@dataclass(frozen=True)
class LayerNode:
    """One registered graph node for decoder layer ``index`` in the capture catalog."""

    index: int
    register_name: str
    attention: str
    heads: int
    has_indexer: bool
    dense_mlp: bool
    has_engram: bool
    components: tuple[NodeComponent, ...]

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(component.role for component in self.components if component.status != CPU_VERIFIED)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "register_name": self.register_name,
            "attention": self.attention,
            "heads": self.heads,
            "has_indexer": self.has_indexer,
            "dense_mlp": self.dense_mlp,
            "has_engram": self.has_engram,
            "components": [component.to_dict() for component in self.components],
            "missing": list(self.missing),
        }


@dataclass(frozen=True)
class DFlyDraftNode:
    """One DFly2.1 draft layer node (5 layers sharing target KV at sparse layers 25/29/33/37/41)."""

    index: int
    target_kv_layer: int
    heads: int
    dense_mlp: bool
    components: tuple[NodeComponent, ...]

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "target_kv_layer": self.target_kv_layer,
            "heads": self.heads,
            "dense_mlp": self.dense_mlp,
            "components": [component.to_dict() for component in self.components],
        }


@dataclass(frozen=True)
class CapturePlan:
    """CPU-only description of the Hy4.1-flash captured catalog and per-layer nodes."""

    layers: tuple[LayerNode, ...]
    graphs: tuple[dict, ...]
    missing_kernels: tuple[MissingKernel, ...]
    page_tokens: int
    max_concurrency: int
    prefill_chunk: int
    draft_layers: tuple[DFlyDraftNode, ...] = ()

    @property
    def layer_count(self) -> int:
        return len(self.layers)

    @property
    def graph_count(self) -> int:
        return len(self.graphs)

    @property
    def ready_layers(self) -> tuple[int, ...]:
        return tuple(layer.index for layer in self.layers if not layer.missing)

    def to_dict(self) -> dict:
        return {
            "graph_count": self.graph_count,
            "layer_count": self.layer_count,
            "page_tokens": self.page_tokens,
            "max_concurrency": self.max_concurrency,
            "prefill_chunk": self.prefill_chunk,
            "graphs": list(self.graphs),
            "layers": [layer.to_dict() for layer in self.layers],
            "draft_layers": [node.to_dict() for node in self.draft_layers],
            "missing_kernels": [kernel.to_dict() for kernel in self.missing_kernels],
        }


def _layer_components(index: int, sparse: bool, dense_mlp: bool, has_engram: bool) -> tuple[NodeComponent, ...]:
    components: list[NodeComponent] = []
    if has_engram:
        components.append(NodeComponent(
            "engram", "PreparedEngram / PreparedTableRequests",
            "decoder_layer.PreparedHy41Engram + b12x/sequence/engram/_ngram.py", CPU_VERIFIED))
    components.append(NodeComponent(
        "attention_ihc", "PreparedMHC (Sinkhorn comb)",
        "components/ihc.py (pre-only, no comb) + b12x/norm/mhc/_ihc.py", CPU_VERIFIED))
    components.append(NodeComponent(
        "attention", "PreparedAttention + PreparedCompressedMLA",
        "components/dense_mla.py PreparedDenseMLA (576/512 BF16 record, sink, window)", CPU_VERIFIED))
    if sparse:
        components.append(NodeComponent(
            "indexer", "PreparedFP8Indexer + PreparedGatedCompressor",
            "components/hy41_indexer.py HY41IndexerGeometry + dsa_indexer/hy41_kpool.py", CPU_VERIFIED))
    components.append(NodeComponent(
        "ffn_ihc", "PreparedMHC (Sinkhorn comb)",
        "components/ihc.py (pre-only, no comb) + b12x/norm/mhc/_ihc.py", CPU_VERIFIED))
    if dense_mlp:
        components.append(NodeComponent(
            "mlp", "PreparedMLP (unclamped SwiGLU)",
            "decoder_layer.PreparedHy41DenseMLP (swiglu_limit=inf)", CPU_VERIFIED))
    else:
        components.append(NodeComponent(
            "latent_moe", "PreparedRouter(sigmoid) + PreparedRoutedExperts (direct hidden)",
            "decoder_layer.PreparedHy41LatentMoE + exl3.load_exl3_mul1_experts", CPU_VERIFIED))
    return tuple(components)


def layer_nodes(config: ModelConfig | None = None, *, max_concurrency: int = 4,
                prefill_chunk: int = 4096) -> tuple[LayerNode, ...]:
    """Return one registered ``LayerNode`` per decoder layer (42 for the published checkpoint)."""
    del max_concurrency, prefill_chunk
    sparse = set(SPARSE_LAYER_IDS)
    dense = set(DENSE_MLP_LAYERS)
    layers = tuple(range((config.layers if config is not None else 42)))
    current_sparse = [i for i in layers if i in sparse]
    if layers != tuple(range(42)) or current_sparse != list(SPARSE_LAYER_IDS):
        raise ValueError("Hy4.1 layer schedule requires the published 42-layer sparse/sliding pattern")
    nodes = []
    for index in layers:
        is_sparse = index in sparse
        dense_mlp = index in dense
        has_engram = index in ENGRAM_WEIGHT_LAYERS
        nodes.append(LayerNode(
            index=index,
            register_name=f"layer{index}",
            attention="sparse" if is_sparse else "sliding",
            heads=32 if is_sparse else 64,
            has_indexer=is_sparse,
            dense_mlp=dense_mlp,
            has_engram=has_engram,
            components=_layer_components(index, is_sparse, dense_mlp, has_engram),
        ))
    return tuple(nodes)


def draft_nodes(config: ModelConfig | None = None) -> tuple[DFlyDraftNode, ...]:
    """Return one ``DFlyDraftNode`` per DFly2.1 draft layer."""
    from .config import DFLY_HEADS, DFLY_TARGET_KV_LAYERS

    draft = None if config is None else config.draft
    target_layers = DFLY_TARGET_KV_LAYERS if draft is None else draft.target_kv_layers
    heads = DFLY_HEADS if draft is None else draft.heads
    nodes = []
    for index, target_layer in enumerate(target_layers):
        components = (
            NodeComponent(
                "draft_attention", "PreparedDFlyLayer.history_attention + block attention",
                "dfly.py DFlyReference._layer_attention (CPU reference; target-cache "
                "history over 1152-B Hy4.1 latent records + causal draft block)", CPU_VERIFIED),
            NodeComponent(
                "draft_mlp", "PreparedMLP (dense SwiGLU)",
                "dfly.py DFlyReference (dense 9216 intermediate MLP)", CPU_VERIFIED),
        )
        nodes.append(DFlyDraftNode(
            index=index,
            target_kv_layer=target_layer,
            heads=heads,
            dense_mlp=True,
            components=components,
        ))
    return tuple(nodes)


def _speculative_graph_records(*, max_concurrency: int,
                               speculation: SpeculationParameters | None) -> tuple[tuple, ...]:
    """Single source of the speculative ``(batch, width)`` graph enumeration.

    Returns ``(name, batch, width, packed_tokens, draft_tokens, draft_layers,
    enabled)`` records in the catalog's emission order: the width-one
    continuation rounds first (batch descending, up to the request capacity),
    then the width > 1 verification rounds sorted by packed tokens, width, and
    batch descending. ``()`` when speculation is off.
    """
    if speculation is None:
        return ()
    widths = speculation.widths
    capacity = speculative_token_capacity(max_concurrency, widths[-1], speculation.token_capacity)
    shapes = speculative_shapes(max_concurrency, widths, capacity)
    records: list[tuple] = []
    # Width-one continuation rounds (no proposals) use row-capacity tokens = batch.
    # One per distinct batch capacity, not one per (batch, width) shape.
    for batch in reversed(batch_capacities(max_concurrency)):
        records.append((f"speculative{batch}x1", batch, 1, batch, 0, DFLY_NUM_LAYERS, True))
    for batch, width in sorted(shapes, key=lambda shape: (shape[0] * shape[1], shape[1], shape[0]),
                               reverse=True):
        if width == 1:
            continue
        records.append((f"speculative{batch}x{width}", batch, width, batch * width, width - 1,
                        DFLY_NUM_LAYERS, True))
    return tuple(records)


def draft_graphs(*, max_concurrency: int = 4, speculation: SpeculationParameters | None = None,
                 config: ModelConfig | None = None) -> tuple[dict, ...]:
    """Describe the DFly2.1 speculative-round graphs for a speculation configuration.

    Each ``(batch, width)`` shape gets one ``speculative`` graph descriptor carrying
    the draft depth (``width - 1`` for width > 1, ``0`` for the width-one
    continuation round). Returns ``()`` when speculation is off, so the default
    catalog is unchanged. Derived from :func:`_speculative_graph_records`, the same
    source as the ``speculative`` entries of :func:`graph_catalog_signatures`,
    focused on the draft-round graphs the speculative preparation builds
    (``PreparedParallelDraftRound``).
    """
    del config
    graphs: list[dict] = []
    for name, batch, width, packed, draft_tokens, draft_layers, enabled in _speculative_graph_records(
            max_concurrency=max_concurrency, speculation=speculation):
        graphs.append({
            "name": name,
            "kind": "speculative",
            "batch_capacity": batch,
            "token_capacity": width,
            "rows": batch,
            "sample": True,
            "speculation_enabled": enabled,
            "packed_token_capacity": packed,
            "draft_tokens": draft_tokens,
            "draft_layers": draft_layers,
        })
    return tuple(graphs)


def graph_catalog_signatures(*, max_concurrency: int = 4, prefill_chunk: int = 4096,
                             prompt_logprobs: bool = False,
                             terminal_prefill: bool = True,
                             speculation: SpeculationParameters | None = None,
                             vision: bool = False) -> tuple[dict, ...]:
    """Describe the serving graph catalog using the DeepSeek V4.1 catalog machinery.

    With ``speculation=None`` (the default) the catalog is today's single
    no-speculation mode: init/restore/snapshot/resume per batch capacity, prefill
    (with terminal split above 256 tokens when supported), scored prefill when
    requested, and decode. With a :class:`SpeculationParameters`, the catalog also
    carries the DFly2.1 speculative-round graphs for every ``(batch, width)`` in
    :func:`ignition.components.capacity.speculative_shapes`, plus the no-draft
    graphs when ``mtp_only`` is disabled.
    """
    batches = batch_capacities(max_concurrency)
    prefills = prefill_capacities(prefill_chunk)
    terminals = set(terminal_prefill_capacities(prefills, has_terminal_op=terminal_prefill))
    graphs: list[dict] = []

    def add(kind: str, batch: int, tokens: int, rows: int, sample: bool,
            *, name: str | None = None, enabled: bool | None = None,
            packed_tokens: int = 0, draft_tokens: int | None = None) -> None:
        entry = {"name": name or
                 f"{kind}{tokens if kind in ('prefill', 'terminal_prefill', 'scored_prefill') else batch}",
                 "kind": kind, "batch_capacity": batch, "token_capacity": tokens,
                 "rows": rows, "sample": sample}
        if speculation is not None:
            entry["speculation_enabled"] = enabled
            if kind == "speculative":
                entry["packed_token_capacity"] = packed_tokens
                entry["draft_tokens"] = draft_tokens
        graphs.append(entry)

    modes = (None,) if speculation is None else (
        (True,) if speculation.mtp_only else (True, False))
    for enabled in modes:
        suffix = "" if enabled in (None, True) else "-no-mtp"
        # In a speculation-enabled mode the draft reuses target KV, so the
        # target prefill/decode graphs save the anchor layers' top-2048 indices.
        # Decode graphs exist only in the no-mtp mode: enabled decode is
        # replaced by the speculative round graphs below.
        for kind, mode, capacities in prefill_modes(
                prefills, () if enabled else batches, prompt_logprobs):
            for capacity in capacities:
                rows = 1 if mode == "prefill" else capacity
                if kind == "decode":
                    add("decode", capacity, 1, rows, True, name=f"decode{capacity}{suffix}",
                        enabled=enabled)
                    continue
                for graph_kind, sample in prefill_variants(kind, capacity, terminals):
                    add(graph_kind, 1, capacity, rows, sample,
                        name=f"{graph_kind}{capacity}{suffix}", enabled=enabled)
        for batch in batches:
            add("resume", batch, 1, batch, True, name=f"resume{batch}{suffix}", enabled=enabled)
            for kind in ("init", "restore", "snapshot"):
                add(kind, batch, 1, batch, True, name=f"{kind}{batch}{suffix}", enabled=enabled)

    for name, batch, width, packed_tokens, draft_tokens, _, enabled in _speculative_graph_records(
            max_concurrency=max_concurrency, speculation=speculation):
        add("speculative", batch, width, batch, True, name=name,
            enabled=enabled, packed_tokens=packed_tokens, draft_tokens=draft_tokens)

    if vision:
        for cap in (256, 1024, 4096, 16384):
            graphs.append({
                "name": f"vision{cap}",
                "kind": "vision",
                "batch_capacity": 1,
                "token_capacity": cap,
                "rows": 1,
                "sample": False,
            })
    if speculation is None:
        # Keep the historical catalog byte-for-byte unchanged: identical names and
        # field order without speculation metadata.
        return tuple(
            {key: graph[key] for key in ("name", "kind", "batch_capacity", "token_capacity", "rows", "sample")}
            for graph in graphs
        )
    return tuple(graphs)


def capture_plan(config: ModelConfig | None = None, *, max_concurrency: int = 4,
                 prefill_chunk: int = 4096, prompt_logprobs: bool = False,
                 speculation: SpeculationParameters | None = None,
                 vision: bool = False) -> CapturePlan:
    """Build the CPU-only Hy4.1 captured catalog: graph signatures plus 42 layer nodes."""
    if prefill_chunk % 64 or prefill_chunk <= 0:
        raise ValueError("prefill_chunk must be a positive multiple of 64")
    graphs = graph_catalog_signatures(max_concurrency=max_concurrency, prefill_chunk=prefill_chunk,
                                      prompt_logprobs=prompt_logprobs, speculation=speculation,
                                      vision=vision)
    if prompt_logprobs:
        # scored prefill capacities repeat prefill sizes as scored graphs
        assert any(graph["kind"] == "scored_prefill" for graph in graphs)
    layers = layer_nodes(config, max_concurrency=max_concurrency, prefill_chunk=prefill_chunk)
    drafts = draft_nodes(config) if speculation is not None else ()
    return CapturePlan(
        layers=layers,
        graphs=graphs,
        missing_kernels=GPU_MISSING_KERNELS,
        page_tokens=PAGE_TOKENS,
        max_concurrency=max_concurrency,
        prefill_chunk=prefill_chunk,
        draft_layers=drafts,
    )
