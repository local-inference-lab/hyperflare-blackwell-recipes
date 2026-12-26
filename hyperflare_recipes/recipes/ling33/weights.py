# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block-FP8 + BF16 checkpoint weight loader for inclusionAI/Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from hyperflare_recipes.components.block_fp8 import BlockFP8Weight
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    transient_storage_context,
)
from ignition.preparation.checkpoint import (
    IndexedCheckpoint,
    inspect_indexed_checkpoint,
)
from ignition.preparation.persistent import (
    active_core_storage,
    persistent_cat,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container

from .config import DSparkConfig, Ling33Config
from .dspark import DSparkWeights
from .indexer import CSAIndexerWeights
from .kda import KDALayerWeights
from .mla import MLALayerWeights
from .moe import (
    BF16ExpertsWeights,
    BlockFP8ExpertsWeights,
    DenseMLPWeights,
    MoELayerWeights,
)
from .vision import VisionBlockWeights, VisionWeights

BLOCK_SIZE = 128


class _CheckpointReader:
    """Thin adapter over ``DirectWeightLoader`` on CUDA and ``safetensors.safe_open`` on CPU."""

    def __init__(self, manifest: IndexedCheckpoint, device: torch.device) -> None:
        self.manifest = manifest
        self.device = device
        self._direct: DirectWeightLoader | None = None
        self._handles: dict[str, object] = {}

    def __enter__(self) -> _CheckpointReader:
        if self.device.type == "cuda":
            self._direct = DirectWeightLoader(self.manifest, self.device)
            self._direct.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        if self._direct is not None:
            self._direct.__exit__(*exc)
            self._direct = None
        self._handles.clear()

    def has(self, name: str) -> bool:
        return name in self.manifest.tensors

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.manifest.tensors[name].shape)

    def _cpu_slice(self, name: str):
        from safetensors import safe_open

        meta = self.manifest.tensors[name]
        path = str(self.manifest.snapshot / meta.shard)
        handle = self._handles.get(path)
        if handle is None:
            handle = safe_open(path, framework="pt", device="cpu")
            self._handles[path] = handle
        return handle.get_slice(name)

    def load(self, name: str, *, temporary: bool = True) -> torch.Tensor:
        if self._direct is not None:
            return self._direct.load_tensor(name, temporary=temporary)
        return self._cpu_slice(name)[:]

    def load_rows(
        self, name: str, start: int, end: int, *, temporary: bool = True
    ) -> torch.Tensor:
        if self._direct is not None:
            return self._direct.load_tensor(
                name, extent=slice(start, end), temporary=temporary
            )
        return self._cpu_slice(name)[start:end]

    def load_cols(
        self, name: str, start: int, end: int, *, temporary: bool = True
    ) -> torch.Tensor:
        if self._direct is not None:
            return self._direct.load_tensor(
                name, extent=(slice(None), slice(start, end)), temporary=temporary
            )
        return self._cpu_slice(name)[:, start:end]


def _align_up(value: int, align: int = BLOCK_SIZE) -> int:
    return ((value + align - 1) // align) * align


def _block_aligned_partition(
    total: int, rank: int, world: int, block_size: int = BLOCK_SIZE
) -> tuple[int, int, int]:
    """Partition ``total`` (a multiple of ``block_size``) into 128-aligned rank slices with uniform padded extent.

    Every rank starts and ends on a ``block_size`` boundary so Block-FP8 ``128x128`` scale blocks are
    never split mid-block, while all ranks share the same padded dimension for uniform TP/CUDA-graph shapes.
    """
    if total % block_size != 0:
        raise ValueError(f"total={total} must be a multiple of block_size={block_size}")
    total_blocks = total // block_size
    base, rem = divmod(total_blocks, world)
    b0 = rank * base + min(rank, rem)
    b1 = b0 + base + (1 if rank < rem else 0)
    padded_blocks = base + (1 if rem else 0)
    return b0 * block_size, b1 * block_size, padded_blocks * block_size


@weight_container(("input_layernorm", "post_attention_layernorm", "attention", "mlp"))
@dataclass(frozen=True)
class Ling33LayerWeights:
    """Weights for one Ling-3.3-flash decoder layer (KDA or CSA MLA + Dense MLP or MoE)."""

    kind: str  # "kda" or "csa_mla"
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    attention: KDALayerWeights | MLALayerWeights
    mlp: DenseMLPWeights | MoELayerWeights


@weight_container(("embedding", "norm", "head", "layers", "vision", "draft"))
@dataclass(frozen=True)
class Ling33Weights:
    """Complete loaded rank weights for Ling-3.3-flash (optionally including Vision & DSpark)."""

    config: Ling33Config
    rank: int
    world_size: int
    embedding: torch.Tensor  # [V, H] BF16 (replicated)
    norm: torch.Tensor  # [H] BF16
    head: (
        torch.Tensor
    )  # [V_local, H] BF16 (vocabulary-sharded across TP ranks, 64-aligned)
    layers: tuple[Ling33LayerWeights, ...]
    vision: VisionWeights | None = None
    draft: DSparkWeights | None = None
    allocated_bytes: int = 0
    shard: TensorParallelShard = TensorParallelShard(0, 1)


def _pad_block_fp8_rows_persistent(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    target_rows: int,
) -> BlockFP8Weight:
    """Zero-pad Block-FP8 rows to ``target_rows`` (multiple of 128) directly in persistent storage."""
    rows, cols = weight.shape
    if rows == target_rows:
        w = persistent_copy(weight.contiguous())
        s = persistent_copy(scale_inv.contiguous().to(torch.float32))
        return BlockFP8Weight(w, s)
    if target_rows < rows or target_rows % BLOCK_SIZE != 0:
        raise ValueError(
            f"target_rows ({target_rows}) must be >= {rows} and a multiple of {BLOCK_SIZE}"
        )
    w_pad = persistent_zeros((target_rows, cols), weight.dtype, weight.device)
    w_pad[:rows].copy_(weight)
    s_rows = target_rows // BLOCK_SIZE
    s_cols = (cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    s_pad = persistent_zeros((s_rows, s_cols), torch.float32, scale_inv.device)
    s_pad[: scale_inv.shape[0], : scale_inv.shape[1]].copy_(scale_inv.float())
    return BlockFP8Weight(w_pad, s_pad)


def _pad_block_fp8_cols_persistent(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    target_cols: int,
) -> BlockFP8Weight:
    """Zero-pad Block-FP8 columns to ``target_cols`` (multiple of 128) directly in persistent storage."""
    rows, cols = weight.shape
    if cols == target_cols:
        w = persistent_copy(weight.contiguous())
        s = persistent_copy(scale_inv.contiguous().to(torch.float32))
        return BlockFP8Weight(w, s)
    if target_cols < cols or target_cols % BLOCK_SIZE != 0:
        raise ValueError(
            f"target_cols ({target_cols}) must be >= {cols} and a multiple of {BLOCK_SIZE}"
        )
    w_pad = persistent_zeros((rows, target_cols), weight.dtype, weight.device)
    w_pad[:, :cols].copy_(weight)
    s_rows = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    s_cols = target_cols // BLOCK_SIZE
    s_pad = persistent_zeros((s_rows, s_cols), torch.float32, scale_inv.device)
    s_pad[: scale_inv.shape[0], : scale_inv.shape[1]].copy_(scale_inv.float())
    return BlockFP8Weight(w_pad, s_pad)


def _load_linear(
    loader: _CheckpointReader,
    prefix: str,
    *,
    row_slice: tuple[int, int] | None = None,
    col_slice: tuple[int, int] | None = None,
    pad_rows_to: int | None = None,
    pad_cols_to: int | None = None,
) -> BlockFP8Weight | torch.Tensor:
    """Load one linear weight (Block-FP8 or BF16) with zero persistent-storage intermediate leaks."""
    w_key = f"{prefix}.weight"
    s_key = f"{prefix}.weight_scale_inv"
    is_fp8 = loader.has(s_key)

    with transient_storage_context(active_core_storage()):
        if row_slice is not None:
            r0, r1 = row_slice
            if r0 < r1:
                w = loader.load_rows(w_key, r0, r1)
                s = (
                    loader.load_rows(
                        s_key, r0 // BLOCK_SIZE, (r1 + BLOCK_SIZE - 1) // BLOCK_SIZE
                    )
                    if is_fp8
                    else None
                )
            else:
                cols = loader.shape(w_key)[1]
                w = torch.zeros(
                    (0, cols),
                    dtype=torch.float8_e4m3fn if is_fp8 else torch.bfloat16,
                    device=loader.device,
                )
                s = (
                    torch.zeros(
                        (0, cols // BLOCK_SIZE),
                        dtype=torch.float32,
                        device=loader.device,
                    )
                    if is_fp8
                    else None
                )
        elif col_slice is not None:
            c0, c1 = col_slice
            if c0 < c1:
                w = loader.load_cols(w_key, c0, c1)
                s = (
                    loader.load_cols(
                        s_key, c0 // BLOCK_SIZE, (c1 + BLOCK_SIZE - 1) // BLOCK_SIZE
                    )
                    if is_fp8
                    else None
                )
            else:
                rows = loader.shape(w_key)[0]
                w = torch.zeros(
                    (rows, 0),
                    dtype=torch.float8_e4m3fn if is_fp8 else torch.bfloat16,
                    device=loader.device,
                )
                s = (
                    torch.zeros(
                        (rows // BLOCK_SIZE, 0),
                        dtype=torch.float32,
                        device=loader.device,
                    )
                    if is_fp8
                    else None
                )
        else:
            w = loader.load(w_key)
            s = loader.load(s_key) if is_fp8 else None

        if not is_fp8:
            w = w.to(torch.bfloat16)
            if pad_rows_to is not None and w.shape[0] < pad_rows_to:
                tmp = torch.zeros(
                    (pad_rows_to, w.shape[1]), dtype=w.dtype, device=w.device
                )
                tmp[: w.shape[0]].copy_(w)
                w = tmp
            if pad_cols_to is not None and w.shape[1] < pad_cols_to:
                tmp = torch.zeros(
                    (w.shape[0], pad_cols_to), dtype=w.dtype, device=w.device
                )
                tmp[:, : w.shape[1]].copy_(w)
                w = tmp

    if not is_fp8:
        return persistent_copy(w.contiguous())

    assert s is not None
    if pad_rows_to is not None and w.shape[0] < pad_rows_to:
        return _pad_block_fp8_rows_persistent(w, s, target_rows=pad_rows_to)
    if pad_cols_to is not None and w.shape[1] < pad_cols_to:
        return _pad_block_fp8_cols_persistent(w, s, target_cols=pad_cols_to)
    return BlockFP8Weight(
        persistent_copy(w.contiguous()),
        persistent_copy(s.contiguous().to(torch.float32)),
    )


def _load_fused_linears(
    loader: _CheckpointReader,
    prefixes: tuple[str, ...],
    *,
    row_slice: tuple[int, int] | None = None,
    pad_each_rows_to: int | None = None,
) -> BlockFP8Weight | torch.Tensor:
    """Fuse multiple row-aligned projections along dim=0 with zero leaked intermediates."""
    is_fp8 = loader.has(f"{prefixes[0]}.weight_scale_inv")
    ws: list[torch.Tensor] = []
    ss: list[torch.Tensor] = []
    with transient_storage_context(active_core_storage()):
        for pref in prefixes:
            w_key = f"{pref}.weight"
            s_key = f"{pref}.weight_scale_inv"
            if row_slice is not None:
                r0, r1 = row_slice
                if r0 < r1:
                    w = loader.load_rows(w_key, r0, r1)
                    s = (
                        loader.load_rows(
                            s_key, r0 // BLOCK_SIZE, (r1 + BLOCK_SIZE - 1) // BLOCK_SIZE
                        )
                        if is_fp8
                        else None
                    )
                else:
                    cols = loader.shape(w_key)[1]
                    w = torch.zeros(
                        (0, cols),
                        dtype=torch.float8_e4m3fn if is_fp8 else torch.bfloat16,
                        device=loader.device,
                    )
                    s = (
                        torch.zeros(
                            (0, cols // BLOCK_SIZE),
                            dtype=torch.float32,
                            device=loader.device,
                        )
                        if is_fp8
                        else None
                    )
            else:
                w = loader.load(w_key)
                s = loader.load(s_key) if is_fp8 else None

            if pad_each_rows_to is not None and w.shape[0] < pad_each_rows_to:
                w_pad = torch.zeros(
                    (pad_each_rows_to, w.shape[1]), dtype=w.dtype, device=w.device
                )
                w_pad[: w.shape[0]].copy_(w)
                w = w_pad
                if is_fp8 and s is not None:
                    s_rows = pad_each_rows_to // BLOCK_SIZE
                    s_pad = torch.zeros(
                        (s_rows, s.shape[1]), dtype=torch.float32, device=s.device
                    )
                    s_pad[: s.shape[0]].copy_(s.float())
                    s = s_pad
            ws.append(w if is_fp8 else w.to(torch.bfloat16))
            if is_fp8 and s is not None:
                ss.append(s.to(torch.float32))

    if not is_fp8:
        return persistent_cat(ws, dim=0)
    return BlockFP8Weight(persistent_cat(ws, dim=0), persistent_cat(ss, dim=0))


class Ling33WeightLoader:
    """Direct safetensors loader for ``inclusionAI/Ling-3.3-flash`` (and optional DSpark draft)."""

    def __init__(
        self,
        snapshot: str | Path,
        config: Ling33Config,
        shard: TensorParallelShard,
        device: torch.device | str,
        *,
        load_vision: bool = True,
        dspark_snapshot: str | Path | None = None,
    ) -> None:
        self.snapshot = Path(snapshot)
        self.config = config
        self.shard = shard
        self.device = torch.device(device)
        self.load_vision = bool(load_vision)
        self.dspark_snapshot = (
            Path(dspark_snapshot) if dspark_snapshot is not None else None
        )

    def load(self, *, progress=None) -> Ling33Weights:
        manifest = inspect_indexed_checkpoint(self.snapshot)
        cfg = self.config
        shard = self.shard
        world = shard.world_size
        device = self.device

        if cfg.num_attention_heads % world != 0:
            raise ValueError(
                f"num_attention_heads={cfg.num_attention_heads} not divisible by world_size={world}"
            )
        h_local = cfg.num_attention_heads // world
        h_start = shard.rank * h_local
        h_end = h_start + h_local
        kda_r0, kda_r1 = h_start * cfg.head_dim, h_end * cfg.head_dim

        dense_inter = cfg.intermediate_size
        dense_r0, dense_r1, dense_padded = _block_aligned_partition(
            dense_inter, shard.rank, world
        )
        dense_local = dense_r1 - dense_r0

        if cfg.num_experts % world != 0:
            raise ValueError(
                f"num_experts={cfg.num_experts} not divisible by world_size={world}"
            )
        e_local = cfg.num_experts // world
        e_start = shard.rank * e_local

        # Shared expert is TP-sharded along exact 128-row Block-FP8 boundaries (1280 = 10x128:
        # TP4 -> [384, 384, 256, 256] padded to 384; TP8 -> [256, 256, 128x6] padded to 256;
        # TP16 -> [128x10, 0x6] padded to 128) so scale blocks are never split mid-block.
        shared_total = cfg.shared_intermediate_size
        shared_r0, shared_r1, shared_padded = _block_aligned_partition(
            shared_total, shard.rank, world
        )
        shared_local = shared_r1 - shared_r0

        vocab_r0, vocab_r1 = shard.padded_partition(cfg.vocab_size, alignment=64)
        vocab_local = vocab_r1 - vocab_r0

        before_bytes = (
            torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
        )
        with _CheckpointReader(manifest, device) as loader:
            with transient_storage_context(active_core_storage()):
                emb_tmp = loader.load("model.word_embeddings.weight").to(torch.bfloat16)
                norm_tmp = loader.load("model.norm.weight").to(torch.bfloat16)
                raw_head = loader.load_rows(
                    "lm_head.weight", vocab_r0, min(vocab_r1, cfg.vocab_size)
                ).to(torch.bfloat16)
            embedding = persistent_copy(emb_tmp.contiguous())
            norm = persistent_copy(norm_tmp.contiguous())
            head = persistent_zeros(
                (vocab_local, cfg.hidden_size), torch.bfloat16, device
            )
            head[: raw_head.shape[0]].copy_(raw_head)
            del raw_head

            layers: list[Ling33LayerWeights] = []
            for idx, kind in enumerate(cfg.layer_types):
                if progress is not None and idx % 8 == 0:
                    progress(f"Loading Ling-3.3-flash layer {idx}/{cfg.num_layers}")
                prefix = f"model.layers.{idx}"
                with transient_storage_context(active_core_storage()):
                    in_ln_tmp = loader.load(f"{prefix}.input_layernorm.weight").to(
                        torch.bfloat16
                    )
                    post_ln_tmp = loader.load(
                        f"{prefix}.post_attention_layernorm.weight"
                    ).to(torch.bfloat16)
                in_ln = persistent_copy(in_ln_tmp.contiguous())
                post_ln = persistent_copy(post_ln_tmp.contiguous())

                if kind == "kda":
                    ap = f"{prefix}.attention"
                    qkv_proj = _load_fused_linears(
                        loader,
                        (f"{ap}.q_proj", f"{ap}.k_proj", f"{ap}.v_proj"),
                        row_slice=(kda_r0, kda_r1),
                    )
                    fg_proj = _load_fused_linears(
                        loader,
                        (f"{ap}.f_proj", f"{ap}.g_proj"),
                        row_slice=(kda_r0, kda_r1),
                    )
                    with transient_storage_context(active_core_storage()):
                        b_tmp = loader.load_rows(
                            f"{ap}.b_proj.weight", h_start, h_end
                        ).to(torch.bfloat16)
                        q_conv = (
                            loader.load_rows(f"{ap}.q_conv1d.weight", kda_r0, kda_r1)
                            .squeeze(1)
                            .to(torch.bfloat16)
                        )
                        k_conv = (
                            loader.load_rows(f"{ap}.k_conv1d.weight", kda_r0, kda_r1)
                            .squeeze(1)
                            .to(torch.bfloat16)
                        )
                        v_conv = (
                            loader.load_rows(f"{ap}.v_conv1d.weight", kda_r0, kda_r1)
                            .squeeze(1)
                            .to(torch.bfloat16)
                        )
                        a_log_tmp = loader.load_rows(f"{ap}.A_log", h_start, h_end).to(
                            torch.float32
                        )
                        dt_bias_tmp = loader.load_rows(
                            f"{ap}.dt_bias", kda_r0, kda_r1
                        ).to(torch.float32)
                        o_norm_tmp = loader.load(f"{ap}.o_norm.weight").to(
                            torch.bfloat16
                        )
                    b_proj = persistent_copy(b_tmp.contiguous())
                    convolution = persistent_cat((q_conv, k_conv, v_conv), dim=0)
                    a_log = persistent_copy(a_log_tmp.contiguous())
                    dt_bias = persistent_copy(dt_bias_tmp.contiguous())
                    o_norm = persistent_copy(o_norm_tmp.contiguous())
                    o_proj = _load_linear(
                        loader, f"{ap}.o_proj", col_slice=(kda_r0, kda_r1)
                    )
                    attention: KDALayerWeights | MLALayerWeights = KDALayerWeights(
                        qkv_proj=qkv_proj,
                        fg_proj=fg_proj,
                        b_proj=b_proj,
                        convolution=convolution,
                        A_log=a_log,
                        dt_bias=dt_bias,
                        o_norm=o_norm,
                        o_proj=o_proj,
                    )
                else:
                    ap = f"{prefix}.attention"
                    qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
                    q_a_proj = _load_linear(loader, f"{ap}.q_a_proj")
                    q_b_proj = _load_linear(
                        loader,
                        f"{ap}.q_b_proj",
                        row_slice=(h_start * qk_dim, h_end * qk_dim),
                    )
                    kv_a_proj = _load_linear(
                        loader,
                        f"{ap}.kv_a_proj_with_mqa",
                        pad_rows_to=_align_up(
                            cfg.kv_lora_rank + cfg.qk_rope_head_dim, BLOCK_SIZE
                        ),
                    )
                    with transient_storage_context(active_core_storage()):
                        q_a_ln_tmp = loader.load(f"{ap}.q_a_layernorm.weight").to(
                            torch.bfloat16
                        )
                        kv_a_ln_tmp = loader.load(f"{ap}.kv_a_layernorm.weight").to(
                            torch.bfloat16
                        )
                        w_kc_tmp = loader.load_rows(f"{ap}.w_kc", h_start, h_end).to(
                            torch.bfloat16
                        )
                        w_vc_tmp = loader.load_rows(f"{ap}.w_vc", h_start, h_end).to(
                            torch.bfloat16
                        )
                        g_tmp = (
                            loader.load_rows(f"{ap}.g_proj.weight", h_start, h_end).to(
                                torch.bfloat16
                            )
                            if loader.has(f"{ap}.g_proj.weight")
                            else None
                        )
                        ip = f"{ap}.indexer"
                        idx_wq_b = loader.load(f"{ip}.wq_b.weight").to(torch.bfloat16)
                        idx_wk = loader.load(f"{ip}.wk.weight").to(torch.bfloat16)
                        idx_wkg = loader.load(f"{ip}.wk_gate.weight").to(torch.bfloat16)
                        idx_ape = loader.load(f"{ip}.wk_gate_ape").to(torch.bfloat16)
                        idx_knw = loader.load(f"{ip}.k_norm.weight").to(torch.bfloat16)
                        idx_knb = loader.load(f"{ip}.k_norm.bias").to(torch.bfloat16)
                        idx_wp = loader.load(f"{ip}.weights_proj.weight").to(
                            torch.bfloat16
                        )
                    dense = _load_linear(
                        loader,
                        f"{ap}.dense",
                        col_slice=(h_start * cfg.v_head_dim, h_end * cfg.v_head_dim),
                    )
                    indexer_w = CSAIndexerWeights(
                        wq_b=persistent_copy(idx_wq_b.contiguous()),
                        wk=persistent_copy(idx_wk.contiguous()),
                        wk_gate=persistent_copy(idx_wkg.contiguous()),
                        wk_gate_ape=persistent_copy(idx_ape.contiguous()),
                        k_norm_weight=persistent_copy(idx_knw.contiguous()),
                        k_norm_bias=persistent_copy(idx_knb.contiguous()),
                        weights_proj=persistent_copy(idx_wp.contiguous()),
                    )
                    attention = MLALayerWeights(
                        q_a_proj=q_a_proj,
                        q_a_layernorm=persistent_copy(q_a_ln_tmp.contiguous()),
                        q_b_proj=q_b_proj,
                        kv_a_proj=kv_a_proj,
                        kv_a_layernorm=persistent_copy(kv_a_ln_tmp.contiguous()),
                        w_kc=persistent_copy(w_kc_tmp.contiguous()),
                        w_vc=persistent_copy(w_vc_tmp.contiguous()),
                        g_proj=(
                            persistent_copy(g_tmp.contiguous())
                            if g_tmp is not None
                            else None
                        ),
                        dense=dense,
                        indexer=indexer_w,
                    )

                mp = f"{prefix}.mlp"
                if idx < cfg.first_k_dense_replace:
                    mlp: DenseMLPWeights | MoELayerWeights = DenseMLPWeights(
                        gate_up_proj=_load_fused_linears(
                            loader,
                            (f"{mp}.gate_proj", f"{mp}.up_proj"),
                            row_slice=(dense_r0, dense_r1),
                            pad_each_rows_to=dense_padded,
                        ),
                        down_proj=_load_linear(
                            loader,
                            f"{mp}.down_proj",
                            col_slice=(dense_r0, dense_r1),
                            pad_cols_to=dense_padded,
                        ),
                        valid_intermediate=dense_local,
                    )
                else:
                    with transient_storage_context(active_core_storage()):
                        router_tmp = loader.load(f"{mp}.gate.weight").to(torch.bfloat16)
                        bias_tmp = (
                            loader.load(f"{mp}.gate.expert_bias").to(torch.float32)
                            if loader.has(f"{mp}.gate.expert_bias")
                            else None
                        )
                    router_w = persistent_copy(router_tmp.contiguous())
                    expert_bias = (
                        persistent_copy(bias_tmp.contiguous())
                        if bias_tmp is not None
                        else None
                    )
                    shared_expert = DenseMLPWeights(
                        gate_up_proj=_load_fused_linears(
                            loader,
                            (
                                f"{mp}.shared_experts.gate_proj",
                                f"{mp}.shared_experts.up_proj",
                            ),
                            row_slice=(shared_r0, shared_r1),
                            pad_each_rows_to=shared_padded,
                        ),
                        down_proj=_load_linear(
                            loader,
                            f"{mp}.shared_experts.down_proj",
                            col_slice=(shared_r0, shared_r1),
                            pad_cols_to=shared_padded,
                        ),
                        valid_intermediate=shared_local,
                    )
                    experts = self._load_experts(
                        loader, mp, e_start, e_local, cfg.num_experts
                    )
                    mlp = MoELayerWeights(
                        router_weight=router_w,
                        expert_bias=expert_bias,
                        experts=experts,
                        shared_expert=shared_expert,
                    )

                layers.append(
                    Ling33LayerWeights(
                        kind=kind,
                        input_layernorm=in_ln,
                        post_attention_layernorm=post_ln,
                        attention=attention,
                        mlp=mlp,
                    )
                )

            vision: VisionWeights | None = None
            if (
                self.load_vision
                and cfg.vision is not None
                and loader.has("model.visual.patch_embed.proj.weight")
            ):
                vision = self._load_vision(loader)

        draft: DSparkWeights | None = None
        if self.dspark_snapshot is not None:
            dspark_cfg = (
                cfg.dspark
                if cfg.dspark is not None
                else DSparkConfig.load(self.dspark_snapshot)
            )
            draft = DSparkWeights.load(self.dspark_snapshot, dspark_cfg, shard, device)

        after_bytes = (
            torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
        )
        return Ling33Weights(
            config=cfg,
            rank=shard.rank,
            world_size=world,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=tuple(layers),
            vision=vision,
            draft=draft,
            allocated_bytes=max(0, after_bytes - before_bytes),
            shard=shard,
        )

    def _load_experts(
        self,
        loader: _CheckpointReader,
        mlp_prefix: str,
        e_start: int,
        e_local: int,
        total_experts: int,
    ) -> BlockFP8ExpertsWeights | BF16ExpertsWeights:
        """Stack ``e_local`` routed experts directly into persistent buffers (zero intermediate leaks)."""
        cfg = self.config
        inter = cfg.moe_intermediate_size
        hidden = cfg.hidden_size
        is_fp8 = loader.has(
            f"{mlp_prefix}.experts.{e_start}.gate_proj.weight_scale_inv"
        )

        if is_fp8:
            w1 = persistent_empty(
                (e_local, 2 * inter, hidden), torch.float8_e4m3fn, self.device
            )
            w1_sf = persistent_empty(
                (e_local, hidden // BLOCK_SIZE, (2 * inter) // BLOCK_SIZE),
                torch.float32,
                self.device,
            )
            w2 = persistent_empty(
                (e_local, hidden, inter), torch.float8_e4m3fn, self.device
            )
            w2_sf = persistent_empty(
                (e_local, inter // BLOCK_SIZE, hidden // BLOCK_SIZE),
                torch.float32,
                self.device,
            )
            for le in range(e_local):
                ep = f"{mlp_prefix}.experts.{e_start + le}"
                with transient_storage_context(active_core_storage()):
                    # FlashInfer SM12x FC1 expects [:inter]=up_proj, [inter:2*inter]=gate_proj,
                    # and K-major scales [K // 128, N // 128].
                    uw = loader.load(f"{ep}.up_proj.weight")
                    us = loader.load(f"{ep}.up_proj.weight_scale_inv").float()
                    gw = loader.load(f"{ep}.gate_proj.weight")
                    gs = loader.load(f"{ep}.gate_proj.weight_scale_inv").float()
                    dw = loader.load(f"{ep}.down_proj.weight")
                    ds = loader.load(f"{ep}.down_proj.weight_scale_inv").float()
                    w1_sf_e = torch.cat((us, gs), dim=0).transpose(0, 1).contiguous()
                    w2_sf_e = ds.transpose(0, 1).contiguous()
                w1[le, :inter].copy_(uw)
                w1[le, inter:].copy_(gw)
                w1_sf[le].copy_(w1_sf_e)
                w2[le].copy_(dw)
                w2_sf[le].copy_(w2_sf_e)
            return BlockFP8ExpertsWeights(
                w1_weight=w1,
                w1_weight_sf=w1_sf,
                w2_weight=w2,
                w2_weight_sf=w2_sf,
                expert_offset=e_start,
                total_experts=total_experts,
            )

        w1_bf = persistent_empty(
            (e_local, 2 * inter, hidden), torch.bfloat16, self.device
        )
        w2_bf = persistent_empty((e_local, hidden, inter), torch.bfloat16, self.device)
        for le in range(e_local):
            ep = f"{mlp_prefix}.experts.{e_start + le}"
            with transient_storage_context(active_core_storage()):
                g = loader.load(f"{ep}.gate_proj.weight").to(torch.bfloat16)
                u = loader.load(f"{ep}.up_proj.weight").to(torch.bfloat16)
                d = loader.load(f"{ep}.down_proj.weight").to(torch.bfloat16)
            w1_bf[le, :inter].copy_(g)
            w1_bf[le, inter:].copy_(u)
            w2_bf[le].copy_(d)
        return BF16ExpertsWeights(
            w1_weight=w1_bf,
            w2_weight=w2_bf,
            expert_offset=e_start,
            total_experts=total_experts,
        )

    def _load_vision(self, loader: _CheckpointReader) -> VisionWeights:
        assert self.config.vision is not None
        vcfg = self.config.vision
        vp = "model.visual"

        def _lp(key: str) -> torch.Tensor:
            with transient_storage_context(active_core_storage()):
                t = loader.load(key).to(torch.bfloat16)
            return persistent_copy(t.contiguous())

        blocks: list[VisionBlockWeights] = []
        for idx in range(vcfg.depth):
            bp = f"{vp}.blocks.{idx}"
            blocks.append(
                VisionBlockWeights(
                    norm1_weight=_lp(f"{bp}.norm1.weight"),
                    norm1_bias=_lp(f"{bp}.norm1.bias"),
                    qkv_weight=_lp(f"{bp}.attn.qkv.weight"),
                    qkv_bias=_lp(f"{bp}.attn.qkv.bias"),
                    proj_weight=_lp(f"{bp}.attn.proj.weight"),
                    proj_bias=_lp(f"{bp}.attn.proj.bias"),
                    norm2_weight=_lp(f"{bp}.norm2.weight"),
                    norm2_bias=_lp(f"{bp}.norm2.bias"),
                    fc1_weight=_lp(f"{bp}.mlp.linear_fc1.weight"),
                    fc1_bias=_lp(f"{bp}.mlp.linear_fc1.bias"),
                    fc2_weight=_lp(f"{bp}.mlp.linear_fc2.weight"),
                    fc2_bias=_lp(f"{bp}.mlp.linear_fc2.bias"),
                )
            )
        return VisionWeights(
            patch_weight=_lp(f"{vp}.patch_embed.proj.weight").view(
                vcfg.hidden_size, -1
            ),
            patch_bias=_lp(f"{vp}.patch_embed.proj.bias"),
            pos_embed=_lp(f"{vp}.pos_embed.weight"),
            blocks=tuple(blocks),
            merger_norm_weight=_lp(f"{vp}.merger.norm.weight"),
            merger_norm_bias=_lp(f"{vp}.merger.norm.bias"),
            linear_proj_0_weight=_lp("linear_proj.0.weight"),
            linear_proj_0_bias=_lp("linear_proj.0.bias"),
            linear_proj_2_weight=_lp("linear_proj.2.weight"),
            linear_proj_2_bias=_lp("linear_proj.2.bias"),
        )
