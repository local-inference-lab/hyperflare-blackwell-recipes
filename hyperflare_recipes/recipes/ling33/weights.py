# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block-FP8 + BF16 checkpoint weight loader for inclusionAI/Ling-3.3-flash."""

from __future__ import annotations

from collections.abc import Sequence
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

from .config import Ling33Config
from .indexer import CSAIndexerWeights
from .kda import KDALayerWeights
from .mla import MLALayerWeights
from .moe import (
    BlockFP8ExpertsWeights,
    DenseMLPWeights,
    MoELayerWeights,
)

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

    def load_many(
        self,
        specs: Sequence[tuple[str, object | None]],
        *,
        temporary: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        if not specs:
            return ()
        if self._direct is not None:
            return self._direct.load_tensors(
                tuple(name for name, _ in specs),
                extents=tuple(extent for _, extent in specs),
                temporary=temporary,
            )
        out: list[torch.Tensor] = []
        for name, extent in specs:
            sl = self._cpu_slice(name)
            out.append(sl[:] if extent is None else sl[extent])
        return tuple(out)

    def load_experts_direct(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        mlp_prefix: str,
        e_start: int,
        e_local: int,
        inter: int,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Populate persistent ``w1``/``w2`` and return temporary per-expert scale tensors."""
        us_list: list[torch.Tensor] = []
        gs_list: list[torch.Tensor] = []
        ds_list: list[torch.Tensor] = []
        if e_local <= 0:
            return us_list, gs_list, ds_list

        direct = self._direct
        if direct is not None:
            direct._require_open()
            for le in range(e_local):
                ep = f"{mlp_prefix}.experts.{e_start + le}"
                for dest, name in (
                    (w1[le, :inter], f"{ep}.up_proj.weight"),
                    (w1[le, inter:], f"{ep}.gate_proj.weight"),
                    (w2[le], f"{ep}.down_proj.weight"),
                ):
                    source = direct._sources[name]
                    if source.dtype != dest.dtype or source.shape != dest.shape:
                        raise ValueError(
                            f"{name}: expected {dest.dtype} {tuple(dest.shape)} "
                            f"Block-FP8 expert weight, got {source.dtype} {tuple(source.shape)}"
                        )
                    direct._copy(dest, source, numeric=False)
                us_list.append(
                    direct._queue_tensor(f"{ep}.up_proj.weight_scale_inv", temporary=True)
                )
                gs_list.append(
                    direct._queue_tensor(f"{ep}.gate_proj.weight_scale_inv", temporary=True)
                )
                ds_list.append(
                    direct._queue_tensor(f"{ep}.down_proj.weight_scale_inv", temporary=True)
                )
            direct._session.flush()
            return us_list, gs_list, ds_list

        chunk_size = 16
        for chunk_start in range(0, e_local, chunk_size):
            chunk_end = min(e_local, chunk_start + chunk_size)
            specs: list[tuple[str, object | None]] = []
            for le in range(chunk_start, chunk_end):
                ep = f"{mlp_prefix}.experts.{e_start + le}"
                specs.extend(
                    (
                        (f"{ep}.up_proj.weight", None),
                        (f"{ep}.up_proj.weight_scale_inv", None),
                        (f"{ep}.gate_proj.weight", None),
                        (f"{ep}.gate_proj.weight_scale_inv", None),
                        (f"{ep}.down_proj.weight", None),
                        (f"{ep}.down_proj.weight_scale_inv", None),
                    )
                )
            loaded = self.load_many(specs, temporary=True)
            for offset, le in enumerate(range(chunk_start, chunk_end)):
                ep = f"{mlp_prefix}.experts.{e_start + le}"
                base = offset * 6
                for dest, src, name in (
                    (w1[le, :inter], loaded[base], f"{ep}.up_proj.weight"),
                    (w1[le, inter:], loaded[base + 2], f"{ep}.gate_proj.weight"),
                    (w2[le], loaded[base + 4], f"{ep}.down_proj.weight"),
                ):
                    if src.dtype != dest.dtype or src.shape != dest.shape:
                        raise ValueError(
                            f"{name}: expected {dest.dtype} {tuple(dest.shape)} "
                            f"Block-FP8 expert weight, got {src.dtype} {tuple(src.shape)}"
                        )
                    dest.copy_(src)
                us_list.append(loaded[base + 1])
                gs_list.append(loaded[base + 3])
                ds_list.append(loaded[base + 5])
            del loaded
        return us_list, gs_list, ds_list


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


@weight_container(("embedding", "norm", "head", "layers"))
@dataclass(frozen=True)
class Ling33Weights:
    """Complete loaded rank weights for Ling-3.3-flash."""

    config: Ling33Config
    rank: int
    world_size: int
    embedding: torch.Tensor  # [V, H] BF16 (replicated)
    norm: torch.Tensor  # [H] BF16
    head: (
        torch.Tensor
    )  # [V_local, H] BF16 (vocabulary-sharded across TP ranks, 64-aligned)
    layers: tuple[Ling33LayerWeights, ...]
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
                w_ext: object | None = slice(r0, r1)
                if is_fp8:
                    s_ext: object | None = slice(
                        r0 // BLOCK_SIZE, (r1 + BLOCK_SIZE - 1) // BLOCK_SIZE
                    )
                    w, s = loader.load_many(((w_key, w_ext), (s_key, s_ext)))
                else:
                    (w,) = loader.load_many(((w_key, w_ext),))
                    s = None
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
                w_ext = (slice(None), slice(c0, c1))
                if is_fp8:
                    s_ext = (
                        slice(None),
                        slice(c0 // BLOCK_SIZE, (c1 + BLOCK_SIZE - 1) // BLOCK_SIZE),
                    )
                    w, s = loader.load_many(((w_key, w_ext), (s_key, s_ext)))
                else:
                    (w,) = loader.load_many(((w_key, w_ext),))
                    s = None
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
            if is_fp8:
                w, s = loader.load_many(((w_key, None), (s_key, None)))
            else:
                (w,) = loader.load_many(((w_key, None),))
                s = None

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
                del tmp
            result: BlockFP8Weight | torch.Tensor = persistent_copy(w.contiguous())
            del w, s
        else:
            assert s is not None
            if pad_rows_to is not None and w.shape[0] < pad_rows_to:
                result = _pad_block_fp8_rows_persistent(w, s, target_rows=pad_rows_to)
            elif pad_cols_to is not None and w.shape[1] < pad_cols_to:
                result = _pad_block_fp8_cols_persistent(w, s, target_cols=pad_cols_to)
            else:
                result = BlockFP8Weight(
                    persistent_copy(w.contiguous()),
                    persistent_copy(s.contiguous().to(torch.float32)),
                )
            del w, s
    return result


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
        empty_slice = row_slice is not None and row_slice[0] >= row_slice[1]
        loaded_iter = None
        if not empty_slice:
            specs: list[tuple[str, object | None]] = []
            w_ext = slice(*row_slice) if row_slice is not None else None
            s_ext = (
                slice(
                    row_slice[0] // BLOCK_SIZE,
                    (row_slice[1] + BLOCK_SIZE - 1) // BLOCK_SIZE,
                )
                if row_slice is not None
                else None
            )
            for pref in prefixes:
                specs.append((f"{pref}.weight", w_ext))
                if is_fp8:
                    specs.append((f"{pref}.weight_scale_inv", s_ext))
            loaded_iter = iter(loader.load_many(specs))

        for pref in prefixes:
            w_key = f"{pref}.weight"
            if empty_slice:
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
                assert loaded_iter is not None
                w = next(loaded_iter)
                s = next(loaded_iter) if is_fp8 else None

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
            del w, s
        del loaded_iter
        if not is_fp8:
            result: BlockFP8Weight | torch.Tensor = persistent_cat(ws, dim=0)
        else:
            result = BlockFP8Weight(
                persistent_cat(ws, dim=0), persistent_cat(ss, dim=0)
            )
        ws.clear()
        ss.clear()
    return result


class Ling33WeightLoader:
    """Direct safetensors loader for ``inclusionAI/Ling-3.3-flash``."""

    def __init__(
        self,
        snapshot: str | Path,
        config: Ling33Config,
        shard: TensorParallelShard,
        device: torch.device | str,
    ) -> None:
        self.snapshot = Path(snapshot)
        self.config = config
        self.shard = shard
        self.device = torch.device(device)
        self.manifest: IndexedCheckpoint | None = None

    def load(self, *, progress=None) -> Ling33Weights:
        manifest = inspect_indexed_checkpoint(self.snapshot)
        self.manifest = manifest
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
                emb_raw, norm_raw, head_raw = loader.load_many(
                    (
                        ("model.word_embeddings.weight", None),
                        ("model.norm.weight", None),
                        ("lm_head.weight", slice(vocab_r0, min(vocab_r1, cfg.vocab_size))),
                    )
                )
                emb_tmp = emb_raw.to(torch.bfloat16)
                norm_tmp = norm_raw.to(torch.bfloat16)
                raw_head = head_raw.to(torch.bfloat16)
                embedding = persistent_copy(emb_tmp.contiguous())
                norm = persistent_copy(norm_tmp.contiguous())
                head = persistent_zeros(
                    (vocab_local, cfg.hidden_size), torch.bfloat16, device
                )
                head[: raw_head.shape[0]].copy_(raw_head)
                del emb_raw, norm_raw, head_raw, emb_tmp, norm_tmp, raw_head

            layers: list[Ling33LayerWeights] = []
            for idx, kind in enumerate(cfg.layer_types):
                if progress is not None and idx % 8 == 0:
                    progress(f"Loading Ling-3.3-flash layer {idx}/{cfg.num_layers}")
                prefix = f"model.layers.{idx}"
                ap = f"{prefix}.attention"
                mp = f"{prefix}.mlp"
                is_moe = idx >= cfg.first_k_dense_replace
                has_mla_g = kind != "kda" and loader.has(f"{ap}.g_proj.weight")
                has_expert_bias = is_moe and loader.has(f"{mp}.gate.expert_bias")

                # Load all small non-projection tensors for this layer in one batched flush.
                small_specs: list[tuple[str, object | None]] = [
                    (f"{prefix}.input_layernorm.weight", None),
                    (f"{prefix}.post_attention_layernorm.weight", None),
                ]
                if kind == "kda":
                    small_specs.extend(
                        (
                            (f"{ap}.b_proj.weight", slice(h_start, h_end)),
                            (f"{ap}.q_conv1d.weight", slice(kda_r0, kda_r1)),
                            (f"{ap}.k_conv1d.weight", slice(kda_r0, kda_r1)),
                            (f"{ap}.v_conv1d.weight", slice(kda_r0, kda_r1)),
                            (f"{ap}.A_log", slice(h_start, h_end)),
                            (f"{ap}.dt_bias", slice(kda_r0, kda_r1)),
                            (f"{ap}.o_norm.weight", None),
                        )
                    )
                else:
                    ip = f"{ap}.indexer"
                    small_specs.extend(
                        (
                            (f"{ap}.q_a_layernorm.weight", None),
                            (f"{ap}.kv_a_layernorm.weight", None),
                            (f"{ap}.w_kc", slice(h_start, h_end)),
                            (f"{ap}.w_vc", slice(h_start, h_end)),
                        )
                    )
                    if has_mla_g:
                        small_specs.append((f"{ap}.g_proj.weight", slice(h_start, h_end)))
                    small_specs.extend(
                        (
                            (f"{ip}.wq_b.weight", None),
                            (f"{ip}.wk.weight", None),
                            (f"{ip}.wk_gate.weight", None),
                            (f"{ip}.wk_gate_ape", None),
                            (f"{ip}.k_norm.weight", None),
                            (f"{ip}.k_norm.bias", None),
                            (f"{ip}.weights_proj.weight", None),
                        )
                    )
                if is_moe:
                    small_specs.append((f"{mp}.gate.weight", None))
                    if has_expert_bias:
                        small_specs.append((f"{mp}.gate.expert_bias", None))

                router_w: torch.Tensor | None = None
                expert_bias: torch.Tensor | None = None
                with transient_storage_context(active_core_storage()):
                    small_vals = loader.load_many(small_specs)
                    it = iter(small_vals)
                    in_ln = persistent_copy(next(it).to(torch.bfloat16).contiguous())
                    post_ln = persistent_copy(next(it).to(torch.bfloat16).contiguous())
                    if kind == "kda":
                        b_proj = persistent_copy(next(it).to(torch.bfloat16).contiguous())
                        q_conv = next(it).squeeze(1).to(torch.bfloat16)
                        k_conv = next(it).squeeze(1).to(torch.bfloat16)
                        v_conv = next(it).squeeze(1).to(torch.bfloat16)
                        convolution = persistent_cat((q_conv, k_conv, v_conv), dim=0)
                        a_log = persistent_copy(next(it).to(torch.float32).contiguous())
                        dt_bias = persistent_copy(next(it).to(torch.float32).contiguous())
                        o_norm = persistent_copy(next(it).to(torch.bfloat16).contiguous())
                        del q_conv, k_conv, v_conv
                    else:
                        q_a_ln_p = persistent_copy(next(it).to(torch.bfloat16).contiguous())
                        kv_a_ln_p = persistent_copy(next(it).to(torch.bfloat16).contiguous())
                        w_kc_p = persistent_copy(next(it).to(torch.bfloat16).contiguous())
                        w_vc_p = persistent_copy(next(it).to(torch.bfloat16).contiguous())
                        g_p = (
                            persistent_copy(next(it).to(torch.bfloat16).contiguous())
                            if has_mla_g
                            else None
                        )
                        indexer_w = CSAIndexerWeights(
                            wq_b=persistent_copy(next(it).to(torch.bfloat16).contiguous()),
                            wk=persistent_copy(next(it).to(torch.bfloat16).contiguous()),
                            wk_gate=persistent_copy(next(it).to(torch.bfloat16).contiguous()),
                            wk_gate_ape=persistent_copy(
                                next(it).to(torch.bfloat16).contiguous()
                            ),
                            k_norm_weight=persistent_copy(
                                next(it).to(torch.bfloat16).contiguous()
                            ),
                            k_norm_bias=persistent_copy(
                                next(it).to(torch.bfloat16).contiguous()
                            ),
                            weights_proj=persistent_copy(
                                next(it).to(torch.bfloat16).contiguous()
                            ),
                        )
                    if is_moe:
                        router_w = persistent_copy(next(it).to(torch.float32).contiguous())
                        expert_bias = (
                            persistent_copy(next(it).to(torch.float32).contiguous())
                            if has_expert_bias
                            else None
                        )
                    del it, small_vals

                if kind == "kda":
                    qkv_proj = _load_fused_linears(
                        loader,
                        (f"{ap}.q_proj", f"{ap}.k_proj", f"{ap}.v_proj"),
                        row_slice=(kda_r0, kda_r1),
                    )
                    f_proj = _load_linear(
                        loader, f"{ap}.f_proj", row_slice=(kda_r0, kda_r1)
                    )
                    g_proj = _load_linear(
                        loader, f"{ap}.g_proj", row_slice=(kda_r0, kda_r1)
                    )
                    o_proj = _load_linear(
                        loader, f"{ap}.o_proj", col_slice=(kda_r0, kda_r1)
                    )
                    attention: KDALayerWeights | MLALayerWeights = KDALayerWeights(
                        qkv_proj=qkv_proj,
                        f_proj=f_proj,
                        g_proj=g_proj,
                        b_proj=b_proj,
                        convolution=convolution,
                        A_log=a_log,
                        dt_bias=dt_bias,
                        o_norm=o_norm,
                        o_proj=o_proj,
                    )
                else:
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
                    dense = _load_linear(
                        loader,
                        f"{ap}.dense",
                        col_slice=(h_start * cfg.v_head_dim, h_end * cfg.v_head_dim),
                    )
                    attention = MLALayerWeights(
                        q_a_proj=q_a_proj,
                        q_a_layernorm=q_a_ln_p,
                        q_b_proj=q_b_proj,
                        kv_a_proj=kv_a_proj,
                        kv_a_layernorm=kv_a_ln_p,
                        w_kc=w_kc_p,
                        w_vc=w_vc_p,
                        g_proj=g_p,
                        dense=dense,
                        indexer=indexer_w,
                    )

                if not is_moe:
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
                    assert router_w is not None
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
    ) -> BlockFP8ExpertsWeights:
        """Stack ``e_local`` Block-FP8 routed experts directly into persistent buffers (zero intermediate leaks)."""
        cfg = self.config
        inter = cfg.moe_intermediate_size
        hidden = cfg.hidden_size
        scale_key = f"{mlp_prefix}.experts.{e_start}.gate_proj.weight_scale_inv"
        if not loader.has(scale_key):
            raise ValueError(
                f"Ling-3.3-flash routed experts require Block-FP8 weight_scale_inv (missing {scale_key})"
            )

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
        with transient_storage_context(active_core_storage()):
            # FlashInfer SM12x FC1 expects [:inter]=up_proj, [inter:2*inter]=gate_proj,
            # and K-major scales [K // 128, N // 128].
            us_list, gs_list, ds_list = loader.load_experts_direct(
                w1, w2, mlp_prefix, e_start, e_local, inter
            )
            if e_local > 0:
                us_all = torch.stack(us_list, dim=0).float()
                gs_all = torch.stack(gs_list, dim=0).float()
                ds_all = torch.stack(ds_list, dim=0).float()
                w1_sf.copy_(
                    torch.cat((us_all, gs_all), dim=1).transpose(1, 2).contiguous()
                )
                w2_sf.copy_(ds_all.transpose(1, 2).contiguous())
                del us_all, gs_all, ds_all
            us_list.clear()
            gs_list.clear()
            ds_list.clear()
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        for tensor in (w1, w2, w1_sf, w2_sf):
            record_numeric_tensor(tensor)
        return BlockFP8ExpertsWeights(
            w1_weight=w1,
            w1_weight_sf=w1_sf,
            w2_weight=w2,
            w2_weight_sf=w2_sf,
            expert_offset=e_start,
            total_experts=total_experts,
        )
