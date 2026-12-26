# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM head-sharded latent attention with replicated C4 index and KV caches."""

import itertools
import weakref
from dataclasses import dataclass, replace
from functools import partial

import torch
from b12x.attention import sparse_mla
from b12x.gemm.blockscaled import NVFP4LinearWeight
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.linear import (
    BatchedQuantizedProjection,
    BatchedUnquantizedProjection,
    QuantizedProjection,
    ensure_persistent_flags,
    prepare_projection,
)
from hyperflare_recipes.components import sm103
from hyperflare_recipes.components.lora import apply_lora_cuda_, lora_launch_geometry
from hyperflare_recipes.components.block_fp8 import BlockFP8Projection, _workspace_bytes
from hyperflare_recipes.components.sparse_mla import PreparedLatentCacheWriter, PreparedSparseMLA
from hyperflare_recipes.components.sparse_mla_sm103 import Sm103PrefillSparseMLA, Sm103SparseMLA
from ignition.preparation.tuning import register_finalizer

from .indexer import IndexMetadata, IndexScratch, IndexState, PreparedGlmIndexer
from .lora import LayerAttentionLora, LoraProjection
from .steering import project_attention_output


@dataclass(frozen=True)
class MLAState:
    cache: torch.Tensor
    index: IndexState
    # Every rank's latent cache address when ranks share the context; prefill reads peer records through it.
    peers: torch.Tensor | None = None

    @classmethod
    def allocate(cls, pages, slots, device, *, ring=4):
        index = IndexState.allocate(pages, slots, device, ring=ring)
        return cls(torch.zeros((pages * 4, 64, 528), dtype=torch.uint8, device=device), index)


@dataclass(frozen=True)
class MLAScratch:
    projected_input: torch.Tensor
    query_input: torch.Tensor
    query_residual: torch.Tensor
    latent_input: torch.Tensor
    latent: torch.Tensor
    query: torch.Tensor
    absorbed_query: torch.Tensor
    attended: torch.Tensor
    expanded: torch.Tensor
    output: torch.Tensor
    visible: torch.Tensor
    index: IndexScratch
    # Context-parallel decode exchanges every rank's heads for one slice of rows; context-parallel
    # prefill gathers every rank's records of the whole prepared context into the slab.
    gathered: torch.Tensor
    partial: torch.Tensor
    lse: torch.Tensor
    slab: torch.Tensor
    # Ranks on separate hosts stage the head shards each peer combines, and every rank's packs.
    exchange_send: torch.Tensor
    exchange_received: torch.Tensor
    # Prefill gathers one window of every rank's latent records at a time, [world, window * 528]
    # bytes, with each rank's byte count in the window.
    records: torch.Tensor
    record_counts: torch.Tensor

    @classmethod
    def allocate_row_shard(cls, total_tokens, shard_rows, blocks, device, *, context_ranks,
                           remote=False, gather_context=False, shared_slab=None):
        if total_tokens <= 0 or shard_rows <= 0 or context_ranks < 1:
            raise ValueError("row-sharded GLM MLA scratch requires positive capacities and context_ranks >= 1")
        from .dcp import WINDOW_RECORDS

        index = IndexScratch.allocate_row_shard(total_tokens, shard_rows, blocks, device,
                                                context_ranks=context_ranks)
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)
        projected = zeros(shard_rows, 2208)
        positions = blocks * 256 * context_ranks if context_ranks > 1 else 0
        window = min(WINDOW_RECORDS, blocks * 256) if (context_ranks > 1 and (remote or gather_context)) else 0
        return cls(
            projected, projected[:, :1536], zeros(shard_rows, 1536), projected[:, 1536:2048],
            zeros(total_tokens, 512), zeros(shard_rows, 64, 256), zeros(shard_rows, 64, 512),
            zeros(shard_rows, 64, 512), zeros(shard_rows, 64, 256), zeros(shard_rows, 4096),
            zeros(shard_rows, dtype=torch.int32), index,
            zeros(0, 64, 512), zeros(0, 64, 512), zeros(0, 64, dtype=torch.float32),
            shared_slab if (shared_slab is not None and context_ranks > 1) else zeros(positions, 528, dtype=torch.uint8),
            zeros(0, 0), zeros(0, 0),
            zeros(context_ranks if window else 0, window * 528, dtype=torch.uint8),
            zeros(context_ranks if window else 0, dtype=torch.int64),
        )

    def rows_row_shard(self, total_tokens, shard_rows):
        if (type(total_tokens) is not int or type(shard_rows) is not int
                or not 0 < total_tokens <= self.latent.shape[0]
                or not 0 < shard_rows <= self.output.shape[0]):
            raise ValueError("row-sharded GLM MLA rows exceed scratch capacity")
        return MLAScratch(
            self.projected_input[:shard_rows], self.query_input[:shard_rows],
            self.query_residual[:shard_rows], self.latent_input[:shard_rows],
            self.latent[:total_tokens], self.query[:shard_rows],
            self.absorbed_query[:shard_rows], self.attended[:shard_rows],
            self.expanded[:shard_rows], self.output[:shard_rows],
            self.visible[:shard_rows], self.index.rows_row_shard(total_tokens, shard_rows),
            self.gathered, self.partial, self.lse, self.slab,
            self.exchange_send, self.exchange_received, self.records, self.record_counts,
        )

    @classmethod
    def allocate(cls, tokens, heads, blocks, mode, device, *, context_ranks=1, remote=False,
                 gather_context=False, empty=False):
        if heads not in (16, 32, 64):
            raise ValueError("GLM MLA scratch requires TP1, TP2 or TP4 head partitions")
        from .dcp import PREFILL_SLICE_ROWS, SLICE_ROWS

        index = IndexScratch.allocate(tokens, blocks, mode, device, context_ranks=context_ranks, empty=empty)
        alloc = torch.empty if empty else torch.zeros
        def tensor(*shape, dtype=torch.bfloat16):
            return alloc(shape, dtype=dtype, device=device)
        def buffer(*shape):
            return tensor(tokens, *shape)
        # Fused layer-input projection: query 1536, latent 512, index key 128 and index head weights 32.
        projected = buffer(2208)
        prefill = context_ranks > 1 and mode == "prefill"
        query = buffer(heads, 256)
        # CP prefill consumes each query slice before expanding values into the same rows.
        expanded = query if prefill else buffer(heads, 256)
        exchange = min(tokens, SLICE_ROWS) if context_ranks > 1 and not prefill else 0
        # Context-parallel rows absorb, attend and expand one slice at a time; otherwise every row at once.
        absorbed = exchange or (min(tokens, PREFILL_SLICE_ROWS) if prefill else tokens)
        # One 528-byte record per global position: `blocks` pages of 256 records on every rank.
        positions = blocks * 256 * context_ranks if prefill else 0
        from hyperflare_recipes.components.head_exchange import pack_width

        width = pack_width(context_ranks, heads * context_ranks, 512) if remote and exchange else 0
        from .dcp import WINDOW_RECORDS

        window = min(WINDOW_RECORDS, blocks * 256) if prefill and (remote or gather_context) else 0
        return cls(projected, projected[:, :1536], buffer(1536), projected[:, 1536:2048], buffer(512),
            query, tensor(absorbed, heads, 512), tensor(absorbed, heads, 512), expanded,
            buffer(4096), tensor(tokens, dtype=torch.int32), index,
            tensor(exchange, heads * context_ranks, 512), tensor(exchange, heads * context_ranks, 512),
            tensor(exchange, heads * context_ranks, dtype=torch.float32), tensor(positions, 528, dtype=torch.uint8),
            tensor(exchange if width else 0, width), tensor(exchange if width else 0, width * context_ranks),
            tensor(context_ranks if window else 0, window * 528, dtype=torch.uint8),
            tensor(context_ranks if window else 0, dtype=torch.int64))

    def rows(self, tokens, mode):
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("GLM MLA rows exceed scratch capacity")
        return MLAScratch(self.projected_input[:tokens], self.query_input[:tokens],
            self.query_residual[:tokens], self.latent_input[:tokens],
            self.latent[:tokens], self.query[:tokens], self.absorbed_query[:tokens], self.attended[:tokens],
            self.expanded[:tokens], self.output[:tokens], self.visible[:tokens], self.index.rows(tokens, mode),
            self.gathered[:tokens], self.partial[:tokens], self.lse[:tokens], self.slab,
            self.exchange_send[:tokens], self.exchange_received[:tokens], self.records, self.record_counts)


_CHAINS = weakref.WeakValueDictionary()
_CHAIN_HANDLES = itertools.count()
_SELECT_CHAINS = weakref.WeakValueDictionary()
_SELECT_HANDLES = itertools.count()


@torch.library.custom_op("flare::start_glm_query_chain", mutates_args=("query", "absorbed", "gathered", "workspace", "encoded"))
def _start_query_chain(source: torch.Tensor, query: torch.Tensor, absorbed: torch.Tensor, gathered: torch.Tensor,
                       workspace: torch.Tensor, encoded: list[torch.Tensor],
                       extra_weights: list[torch.Tensor], dependencies: list[torch.Tensor],
                       handle: int, stream: int) -> None:
    auxiliary = torch.cuda.ExternalStream(stream, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(auxiliary):
        _CHAINS[handle].run(source, query, absorbed, gathered, workspace, encoded, extra_weights, dependencies)


@_start_query_chain.register_fake
def _fake_start_query_chain(source, query, absorbed, gathered, workspace, encoded, extra_weights, dependencies, handle, stream):
    pass


@torch.library.custom_op("flare::join_glm_query_chain", mutates_args=("query", "absorbed", "gathered", "workspace", "encoded"))
def _join_query_chain(source: torch.Tensor, dependency: torch.Tensor, query: torch.Tensor,
                      absorbed: torch.Tensor, gathered: torch.Tensor, workspace: torch.Tensor,
                      encoded: list[torch.Tensor], extra_weights: list[torch.Tensor],
                      dependencies: list[torch.Tensor], stream: int) -> None:
    torch.cuda.current_stream(query.device).wait_stream(torch.cuda.ExternalStream(stream, device=query.device))


@_join_query_chain.register_fake
def _fake_join_query_chain(source, dependency, query, absorbed, gathered, workspace, encoded, extra_weights, dependencies, stream):
    pass


@torch.library.custom_op(
    "flare::start_glm_query_chain_flags",
    mutates_args=("query", "absorbed", "gathered", "workspace", "encoded", "flags"),
)
def _start_query_chain_flags(
    source: torch.Tensor, query: torch.Tensor, absorbed: torch.Tensor, gathered: torch.Tensor,
    workspace: torch.Tensor, encoded: list[torch.Tensor], flags: torch.Tensor,
    extra_weights: list[torch.Tensor], dependencies: list[torch.Tensor],
    handle: int, stream: int,
) -> None:
    auxiliary = torch.cuda.ExternalStream(stream, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(auxiliary):
        _CHAINS[handle].run(source, query, absorbed, gathered, workspace, encoded, extra_weights, dependencies, flags=flags)


@_start_query_chain_flags.register_fake
def _fake_start_query_chain_flags(
    source, query, absorbed, gathered, workspace, encoded, flags, extra_weights, dependencies, handle, stream
):
    pass


@torch.library.custom_op(
    "flare::join_glm_query_chain_flags",
    mutates_args=("query", "absorbed", "gathered", "workspace", "encoded", "flags"),
)
def _join_query_chain_flags(
    source: torch.Tensor, dependency: torch.Tensor, query: torch.Tensor,
    absorbed: torch.Tensor, gathered: torch.Tensor, workspace: torch.Tensor,
    encoded: list[torch.Tensor], flags: torch.Tensor, extra_weights: list[torch.Tensor],
    dependencies: list[torch.Tensor], stream: int,
) -> None:
    torch.cuda.current_stream(query.device).wait_stream(torch.cuda.ExternalStream(stream, device=query.device))


@_join_query_chain_flags.register_fake
def _fake_join_query_chain_flags(
    source, dependency, query, absorbed, gathered, workspace, encoded, flags, extra_weights, dependencies, stream
):
    pass


@dataclass(frozen=True)
class PendingQueryChain:
    source: torch.Tensor
    query: torch.Tensor
    absorbed: torch.Tensor
    gathered: torch.Tensor
    workspace: torch.Tensor
    encoded: list[torch.Tensor]
    extra_weights: list[torch.Tensor]
    dependencies: list[torch.Tensor]


@torch.library.custom_op(
    "flare::start_glm_select_shards",
    mutates_args=(
        "weights_a", "weights_b",
        "qfp8_a", "qsc_a", "pools_a", "phys_a", "sel_a",
        "qfp8_b", "qsc_b", "pools_b", "phys_b", "sel_b",
        "scratches",
    ),
)
def _start_select_shards(
    idxq_a: torch.Tensor, weights_a: torch.Tensor, plen_a: torch.Tensor, pos_a: torch.Tensor,
    idxq_b: torch.Tensor, weights_b: torch.Tensor, plen_b: torch.Tensor, pos_b: torch.Tensor,
    global_cache: torch.Tensor,
    qfp8_a: torch.Tensor, qsc_a: torch.Tensor, pools_a: torch.Tensor, phys_a: torch.Tensor, sel_a: torch.Tensor,
    qfp8_b: torch.Tensor, qsc_b: torch.Tensor, pools_b: torch.Tensor, phys_b: torch.Tensor, sel_b: torch.Tensor,
    scratches: list[torch.Tensor], dependencies: list[torch.Tensor], handle: int, stream: int,
) -> None:
    auxiliary = torch.cuda.ExternalStream(stream, device=global_cache.device)
    auxiliary.wait_stream(torch.cuda.current_stream(global_cache.device))
    indexer = _SELECT_CHAINS[handle].indexer
    with torch.cuda.stream(auxiliary):
        indexer.select_shard_into(idxq_a, weights_a, plen_a, pos_a, global_cache,
                                  qfp8_a, qsc_a, pools_a, phys_a, sel_a, scratches)
        indexer.select_shard_into(idxq_b, weights_b, plen_b, pos_b, global_cache,
                                  qfp8_b, qsc_b, pools_b, phys_b, sel_b, scratches)


@_start_select_shards.register_fake
def _fake_start_select_shards(
    idxq_a, weights_a, plen_a, pos_a, idxq_b, weights_b, plen_b, pos_b, global_cache,
    qfp8_a, qsc_a, pools_a, phys_a, sel_a, qfp8_b, qsc_b, pools_b, phys_b, sel_b,
    scratches, dependencies, handle, stream,
):
    pass


@torch.library.custom_op(
    "flare::join_glm_select_shards",
    mutates_args=(
        "weights_a", "weights_b",
        "qfp8_a", "qsc_a", "pools_a", "phys_a", "sel_a",
        "qfp8_b", "qsc_b", "pools_b", "phys_b", "sel_b",
        "scratches",
    ),
)
def _join_select_shards(
    idxq_a: torch.Tensor, weights_a: torch.Tensor, plen_a: torch.Tensor, pos_a: torch.Tensor,
    idxq_b: torch.Tensor, weights_b: torch.Tensor, plen_b: torch.Tensor, pos_b: torch.Tensor,
    global_cache: torch.Tensor, dependency: torch.Tensor,
    qfp8_a: torch.Tensor, qsc_a: torch.Tensor, pools_a: torch.Tensor, phys_a: torch.Tensor, sel_a: torch.Tensor,
    qfp8_b: torch.Tensor, qsc_b: torch.Tensor, pools_b: torch.Tensor, phys_b: torch.Tensor, sel_b: torch.Tensor,
    scratches: list[torch.Tensor], dependencies: list[torch.Tensor], stream: int,
) -> None:
    torch.cuda.current_stream(phys_a.device).wait_stream(torch.cuda.ExternalStream(stream, device=phys_a.device))


@_join_select_shards.register_fake
def _fake_join_select_shards(
    idxq_a, weights_a, plen_a, pos_a, idxq_b, weights_b, plen_b, pos_b, global_cache, dependency,
    qfp8_a, qsc_a, pools_a, phys_a, sel_a, qfp8_b, qsc_b, pools_b, phys_b, sel_b,
    scratches, dependencies, stream,
):
    pass


@dataclass(frozen=True)
class PendingSelectShards:
    inputs: tuple
    outputs: tuple
    scratches: list[torch.Tensor]
    dependencies: list[torch.Tensor]


class SelectShardChain:
    """Run C4 top-k index selection for both halves on the auxiliary stream behind VarlenRing slab gather."""

    def __init__(self, indexer, *, workspace, parallel_plans):
        self.indexer = indexer
        for main_plan in parallel_plans:
            for side_plan in indexer.scratch_plans:
                workspace.register_parallel(main_plan, side_plan)
        self.stream_handle = workspace.auxiliary_stream.cuda_stream
        self.handle = next(_SELECT_HANDLES)
        _SELECT_CHAINS[self.handle] = self

    def start(self, idxq_a, win_a, pos_a, idxq_b, win_b, pos_b, global_cache, *, dependencies=()):
        rows = idxq_a.shape[0]
        device = global_cache.device
        weights_a = win_a.to(torch.float32).contiguous()
        weights_b = win_b.to(torch.float32).contiguous()
        plen_a = ((pos_a + 1) // 4).clamp_min(0).to(torch.int32)
        plen_b = ((pos_b + 1) // 4).clamp_min(0).to(torch.int32)
        qfp8_a = torch.empty((rows, 4096), dtype=torch.float8_e4m3fn, device=device)
        qsc_a = torch.empty((rows, 32), dtype=torch.float32, device=device)
        pools_a = torch.empty((rows, 512), dtype=torch.int32, device=device)
        phys_a = torch.empty((rows, 2051), dtype=torch.int32, device=device)
        sel_a = torch.empty(rows, dtype=torch.int32, device=device)
        qfp8_b = torch.empty((rows, 4096), dtype=torch.float8_e4m3fn, device=device)
        qsc_b = torch.empty((rows, 32), dtype=torch.float32, device=device)
        pools_b = torch.empty((rows, 512), dtype=torch.int32, device=device)
        phys_b = torch.empty((rows, 2051), dtype=torch.int32, device=device)
        sel_b = torch.empty(rows, dtype=torch.int32, device=device)
        max_scratch_bytes = 0
        for selector in self.indexer.selectors:
            for shape, dtype in selector.scratch_layout:
                nbytes = dtype.itemsize
                for dim in shape:
                    nbytes *= dim
                if nbytes > max_scratch_bytes:
                    max_scratch_bytes = nbytes
        scratches = [torch.empty((max_scratch_bytes,), dtype=torch.uint8, device=device)]
        deps = list(dependencies)
        _start_select_shards(
            idxq_a, weights_a, plen_a, pos_a, idxq_b, weights_b, plen_b, pos_b, global_cache,
            qfp8_a, qsc_a, pools_a, phys_a, sel_a, qfp8_b, qsc_b, pools_b, phys_b, sel_b,
            scratches, deps, self.handle, self.stream_handle,
        )
        return PendingSelectShards(
            inputs=(idxq_a, weights_a, plen_a, pos_a, idxq_b, weights_b, plen_b, pos_b, global_cache),
            outputs=(qfp8_a, qsc_a, pools_a, phys_a, sel_a, qfp8_b, qsc_b, pools_b, phys_b, sel_b),
            scratches=scratches,
            dependencies=deps,
        )

    def finish(self, pending, dependency):
        _join_select_shards(
            *pending.inputs, dependency, *pending.outputs,
            pending.scratches, pending.dependencies, self.stream_handle,
        )
        _, _, _, phys_a, sel_a, _, _, _, phys_b, sel_b = pending.outputs
        return (phys_a, sel_a), (phys_b, sel_b)


class QueryChain:
    """Project and absorb queries while the main stream selects or gathers records.

    The chain reads the normalized query and optional adapter inputs. It writes the query, absorbed query
    and gathered heads, which the main stream's latent writes and record selection never touch. Its projection uses
    a disjoint arena suffix and the absorption BMM none. PCIe head exchange uses a separate channel on
    the auxiliary stream. RoCE gathers run after the join on the main stream because the runtime shares
    one ordered transport channel with the model's other collectives.
    """

    query_lora: LoraProjection | None = None

    def __init__(self, projection, absorb, source, query,
                 absorbed, gather=None, gathered=None, *, session, workspace, parallel_plans, query_lora=None):
        from b12x.gemm.blockscaled import weight_parts as _weight_parts

        if projection.bias is not None:
            raise ValueError("the query chain requires an unbiased query projection")
        self.projection, self.absorb, self.gather = projection, absorb, gather
        self.query_lora = query_lora
        self.gather_on_main = gather is not None and not gather.single and gather.roce
        if isinstance(projection, QuantizedProjection):
            values, scales, gain, fp4 = _weight_parts(projection.weight)
            if gain is not None or fp4:
                raise ValueError("the query chain requires BF16, block-FP8, MXFP8 or MXFP4 weights")
            self.values, self.scales = values, scales.view(torch.uint8)
        self.source, self.query, self.absorbed = source, query, absorbed
        self.gathered = gathered if gathered is not None else absorbed
        self.query_layout = (tuple(query.shape), tuple(query.stride()), query.dtype)
        self.absorbed_layout = (tuple(absorbed.shape), tuple(absorbed.stride()), absorbed.dtype)
        self.gathered_layout = (tuple(self.gathered.shape), tuple(self.gathered.stride()), self.gathered.dtype)
        self.arena, self.parallel_plans = workspace, tuple(parallel_plans)
        for main in self.parallel_plans:
            workspace.register_parallel(main, projection.plan)
        self.stream_handle = workspace.auxiliary_stream.cuda_stream
        self.persistent_flags: torch.Tensor | None = None
        self.handle = next(_CHAIN_HANDLES)
        _CHAINS[self.handle] = self
        register_finalizer(session, partial(self.refresh, self.parallel_plans, workspace), workspace=workspace)

    def refresh(self, parallel_plans, arena):
        main_bytes = max((plan.memory_requirements().scratch_nbytes for plan in parallel_plans), default=0)
        side_bytes = self.projection.plan.memory_requirements().scratch_nbytes
        _, self.workspace = arena.views(((main_bytes,), torch.uint8), ((side_bytes,), torch.uint8))
        self.persistent_flags = ensure_persistent_flags(self.projection)

    def functional(self, *, session, release_weight=False):
        self._release_weight = bool(release_weight)
        self.projection.functional(session=session, release_weight=release_weight)
        self.absorb.functional(session=session, release_weight=release_weight)
        if self.gather is not None:
            self.gather.functional(session=session)
        register_finalizer(session, self._finalize_functional, workspace=self.arena)
        return self

    def _finalize_functional(self):
        plans = [self.projection.plan]
        if getattr(self.projection, "quantizer_plan", None) is not None:
            plans.append(self.projection.quantizer_plan)
        self.workspace_nbytes = max(plan.memory_requirements().scratch_nbytes for plan in plans)
        self.encoded_layouts = ()
        if isinstance(self.projection, BlockFP8Projection):
            rows, columns = self.query_layout[0][0], self.projection.in_features
            self.encoded_layouts = (((rows, columns), torch.float8_e4m3fn),
                                   ((rows, columns // 128), torch.float32))
            if self.projection.sm103 and rows <= 32:
                self.encoded_layouts += (((columns // 128, rows), torch.float32),
                                        (tuple(self.projection.weight.scales.T.shape), torch.float32))
            self.workspace_nbytes = _workspace_bytes(self.projection.plan)
        elif getattr(self.projection, "dense", False):
            from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE

            self.workspace_nbytes = DEFAULT_WORKSPACE_SIZE
        self.persistent_flags = ensure_persistent_flags(self.projection)
        self.source = self.query = self.absorbed = self.gathered = None
        self.arena = self.workspace = self.parallel_plans = None
        if getattr(self, "_release_weight", False) and hasattr(self, "values"):
            self.values = self.scales = None

    def _pack_extra_weights(self, runtime_weights):
        if runtime_weights is None:
            return []
        qb = runtime_weights.q_b_proj
        ab = runtime_weights.absorb
        if isinstance(self.projection, BlockFP8Projection):
            items = [qb.values, qb.scales]
        elif isinstance(self.projection, QuantizedProjection):
            items = [qb.weight.values, qb.weight.scale_mma.view(torch.uint8)]
        else:
            items = [qb]
        if isinstance(ab, tuple):
            items.extend(
                t.view(torch.uint8) if t.dtype == torch.float8_e8m0fnu else t
                for t in ab
            )
        else:
            items.append(ab)
        return items

    def run(self, source, query, absorbed, gathered, workspace, encoded, extra_weights=(), dependencies=(), *, flags=None):
        from hyperflare_recipes.components.sm103_projection import bf16_out, packed_out_workspace, _dense_out_workspace

        if self.query_lora is not None:
            a, b, token_scale = dependencies[-3:]
            encoded, partials = encoded[:-1], encoded[-1]
        step = query.shape[0]
        total_rows = source.shape[0]
        proj_flags = getattr(self, "persistent_flags", None) if flags is None else flags
        for start in range(0, total_rows, step):
            end = start + step
            src_slice = source if total_rows == step else source[start:end]
            abs_slice = absorbed if total_rows == step else absorbed[start:end]
            output = query.view(step, -1)
            idx = 0
            if isinstance(self.projection, BlockFP8Projection):
                from hyperflare_recipes.components.block_fp8 import _project_out, _quantize_out

                _quantize_out(src_slice, encoded[0], encoded[1])
                if extra_weights:
                    w_vals, weight_scales = extra_weights[0], extra_weights[1]
                    idx = 2
                else:
                    w_vals, weight_scales = self.projection.weight.values, self.projection.weight.scales
                activation_scales = encoded[1]
                if len(encoded) == 4:
                    encoded[2].copy_(activation_scales.T)
                    encoded[3].copy_(weight_scales.T)
                    activation_scales, weight_scales = encoded[2:]
                _project_out(encoded[0], activation_scales, w_vals, weight_scales,
                             output, workspace, self.projection.plan.handle)
            elif isinstance(self.projection, QuantizedProjection):
                if extra_weights:
                    vals, sc = extra_weights[0], extra_weights[1]
                    idx = 2
                else:
                    vals, sc = self.values, self.scales
                packed_extra = {} if proj_flags is None else {"flags": proj_flags}
                packed_out_workspace(src_slice, vals, sc, None, None, output, workspace, "none",
                                     None, self.projection.plan.handle, "any", **packed_extra)
            elif self.projection.dense:
                w = extra_weights[0] if extra_weights else self.projection.weight
                idx = 1 if extra_weights else 0
                _dense_out_workspace(src_slice, w, output, workspace, self.projection.plan.handle)
            else:
                w = extra_weights[0] if extra_weights else self.projection.weight
                idx = 1 if extra_weights else 0
                bf16_out(
                    src_slice,
                    w,
                    output,
                    self.projection.plan.handle,
                    flags=proj_flags,
                    workspace=workspace,
                )
            if self.query_lora is not None:
                scale = token_scale if total_rows == step else token_scale[start:end]
                if output.is_cuda:
                    apply_lora_cuda_(output, src_slice, a, b, scale, partials=partials)
                else:
                    LoraProjection(a, b).apply(output, src_slice, scale)
            absorb_w = None
            if extra_weights:
                rem = extra_weights[idx:]
                absorb_w = tuple(rem) if len(rem) > 1 else rem[0]
            self.absorb(query.transpose(0, 1), output=abs_slice.transpose(0, 1), weight=absorb_w)
        if self.gather is not None and not self.gather_on_main:
            self.gather(absorbed.view(absorbed.shape[0], -1), output=gathered.view(gathered.shape[0], -1))

    def start(self, source, query, absorbed, gathered, *, dependencies=(), runtime_weights=None, token_scale=None):
        if self.source is None:
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
        else:
            workspace = self.workspace
        encoded = [torch.empty(shape, dtype=dtype, device=source.device) for shape, dtype in self.encoded_layouts]
        extra = self._pack_extra_weights(runtime_weights)
        deps = list(dependencies)
        if self.query_lora is not None:
            if (token_scale is None or token_scale.shape != (source.shape[0], 1)
                    or token_scale.dtype != torch.float32 or token_scale.device != source.device):
                raise ValueError("GLM attention LoRA requires per-token scale metadata in FP32 [M,1] on the query device")
            # Both barriers retain the read operands and the writable split-K buffer. Slices reuse it serially.
            a, b = self.query_lora.lora_a, self.query_lora.lora_b
            deps.extend((a, b, token_scale))
            rows, rank = query.shape[0], a.shape[0]
            split_k = lora_launch_geometry(rows, source.shape[1], rank).split_k
            encoded.append(torch.empty((split_k, rows, rank), dtype=torch.float32, device=source.device))
        proj_flags = getattr(self, "persistent_flags", None)
        if proj_flags is not None:
            _start_query_chain_flags(source, query, absorbed, gathered, workspace, encoded, proj_flags,
                                     extra, deps, self.handle, self.stream_handle)
        else:
            _start_query_chain(source, query, absorbed, gathered, workspace, encoded, extra, deps,
                               self.handle, self.stream_handle)
        return PendingQueryChain(source, query, absorbed, gathered, workspace, encoded, extra, deps)

    def finish(self, pending, dependency):
        source, query, absorbed, gathered, workspace, encoded, extra, deps = (
            pending.source, pending.query, pending.absorbed, pending.gathered,
            pending.workspace, pending.encoded, pending.extra_weights, pending.dependencies)
        proj_flags = getattr(self, "persistent_flags", None)
        if proj_flags is not None:
            _join_query_chain_flags(source, dependency, query, absorbed, gathered, workspace, encoded, proj_flags,
                                    extra, deps, self.stream_handle)
        else:
            _join_query_chain(source, dependency, query, absorbed, gathered, workspace, encoded, extra, deps,
                              self.stream_handle)
        if self.gather_on_main:
            self.gather(absorbed.view(absorbed.shape[0], -1), output=gathered.view(gathered.shape[0], -1))
        return gathered if self.gather is not None else absorbed


def _output_width(weight):
    """Rows of a BF16 projection tensor, or the declared output width of a quantized one."""
    return weight.shape[0] if isinstance(weight, torch.Tensor) else weight.out_features


@dataclass(frozen=True)
class _ContextBuffers:
    slab: torch.Tensor
    records: torch.Tensor | None
    record_counts: torch.Tensor | None


class PreparedGlmMLA:
    """One rank's sparse attention before the row-parallel output reduction.

    Each rank holds identical low-rank projections, latent records, and C4
    indexing state. Query and value expansion partition the 64 heads. Packed
    KV weights retain BF16 or MXFP8 storage and supply key/value views to native BMMs.
    Physical model pages contain 256 tokens, or four 64-record latent pages.
    """

    steering = None
    attention_lora: LayerAttentionLora | None = None

    def __init__(self, module, weights, source, scratch: MLAScratch, state: MLAState,
                 metadata: IndexMetadata, *, mode, session, name, workspace, max_cache_pages=None, context=None,
                 row_shard_rows=None, replicated_weights=None, runtime_weights=False, steering=None,
                 attention_lora: LayerAttentionLora | None = None):
        self.steering = steering
        rows, heads = scratch.query.shape[:2]
        self.row_shard = row_shard_rows is not None
        self.runtime_weights = bool(runtime_weights) if self.row_shard else False
        if self.row_shard:
            if (mode != "prefill" or (context is not None and context.records is None) or replicated_weights is None
                    or rows != row_shard_rows or heads != 64):
                raise ValueError("row-sharded GLM MLA requires prefill (with DCP records if CP>1), full 64-head weights/template, and matching shard rows")
        active_weights = (
            {**weights, **replicated_weights} if self.row_shard else weights
        )
        if (source.shape != (rows, 4096) or source.dtype != torch.bfloat16
                or source.device != scratch.query.device or scratch.projected_input.shape[1] != 2208
                or scratch.latent_input.shape[1] != 512):
            raise ValueError("GLM MLA requires BF16 [token_capacity, 4096] input on the scratch device")
        if (module.num_heads, module.q_lora_rank, module.kv_lora_rank, module.qk_nope_head_dim,
                module.qk_rope_head_dim, module.v_head_dim) != (64, 1536, 512, 256, 0, 256):
            raise ValueError("canonical MLA geometry differs from GLM 5.3 Flash")
        if module.indexer is None or module.skip_topk or heads not in (16, 32, 64):
            raise ValueError("GLM MLA requires a full indexer and TP1, TP2 or TP4 head partitions")
        if (state.cache.shape != (state.index.cache.shape[0] * 4, 64, 528)
                or _output_width(active_weights["q_b_proj"]) != heads * 256
                or _output_width(active_weights["kv_b_proj"]) != heads * 512):
            raise ValueError("GLM MLA cache or head partition geometry mismatch")
        self.module, self.scratch, self.state, self.cache, self.metadata = module, scratch, state, state.cache, metadata
        self.attention_lora = attention_lora
        query_lora = None if attention_lora is None else attention_lora.projections.get("q_b_proj")
        self.query_chain = self.select_chain = None
        # Only context-parallel prefill gathers context into a slab.
        self.context_gather = None
        for key in ("q_a_layernorm", "kv_a_layernorm"):
            module.get_submodule(key).weight = torch.nn.Parameter(weights[f"{key}.weight"], requires_grad=False)
        self.projections = {}
        # Slice large row-sharded MLA query/attention stages into <=1024-row chunks (largest
        # power-of-two divisor <= 1024, e.g. 1024 for 4096/3072/2048, 512 for 3584/2560) to cut
        # transient graph-pool peak by ~480-700 MiB (query, absorbed, attended, expanded).
        if self.row_shard and rows > 1024:
            self.row_shard_slice = next((s for s in (1024, 512, 256, 128) if rows % s == 0), rows)
        else:
            self.row_shard_slice = rows
        rs_s = self.row_shard_slice
        for key, input, output in (
            ("qkv_a_proj", source, scratch.projected_input),
            ("q_b_proj", scratch.query_residual[:rs_s], scratch.query[:rs_s].view(rs_s, -1)),
            ("o_proj", scratch.expanded[:rs_s].view(rs_s, -1), scratch.output[:rs_s]),
        ):
            proj_weight = active_weights[key]
            proj_activation_mode = (
                "a16" if (isinstance(proj_weight, NVFP4LinearWeight)
                          and getattr(proj_weight, "activation_global_scale", None) is None)
                else "auto"
            )
            self.projections[key] = prepare_projection(input, proj_weight, output,
                session=session, name=f"{name}.{key}", workspace=workspace, activation_mode=proj_activation_mode,
                # Grouped packed qkv_a_proj writes into strided columns of projected_input; scratch.output is dead here.
                staging=scratch.output if key == "qkv_a_proj" else None)
        if isinstance(active_weights["kv_b_proj"], torch.Tensor):
            values = active_weights["kv_b_proj"].view(heads, 512, 512)
            self.absorb_weights, self.expand_weights = values[:, :256], values[:, 256:]
            batched_projection = BatchedUnquantizedProjection
        else:
            packed = active_weights["kv_b_proj"].weight
            values, scales = packed.values.view(heads, 512, 512), packed.scale_rows.view(heads, 512, 16)
            self.absorb_weights, self.expand_weights = (values[:, :256], scales[:, :256]), (values[:, 256:], scales[:, 256:])
            batched_projection = BatchedQuantizedProjection
        self.mode = mode
        self.heads, self.device, self.blocks = heads, source.device, metadata.block_table.shape[1]
        self.context_ranks = 1 if context is None else context.shards.world
        self.remote = context is not None and context.remote
        self.sm103_prefill = context is None and mode == "prefill" and sm103.is_sm103(source.device)
        if context is None or self.row_shard:
            self.query_absorption = batched_projection(scratch.query[:rs_s].transpose(0, 1),
                self.absorb_weights, scratch.absorbed_query[:rs_s].transpose(0, 1), major="n",
                session=session, name=f"{name}.absorb_query")
            self.value_expansion = batched_projection(scratch.attended[:rs_s].transpose(0, 1),
                self.expand_weights, scratch.expanded[:rs_s].transpose(0, 1), major="k",
                session=session, name=f"{name}.expand_value")
        self.indexer = PreparedGlmIndexer(module.indexer, weights, source, scratch.query_residual,
            scratch.projected_input[:, 2048:2176], scratch.projected_input[:, 2176:2208],
            scratch.index, state.index, metadata, mode=mode, session=session, name=f"{name}.indexer",
            workspace=workspace, max_cache_pages=max_cache_pages, context=context,
            row_shard_queries=row_shard_rows)
        self.writer = PreparedLatentCacheWriter(scratch.latent, state.cache, metadata.token_slots,
            session=session, name=f"{name}.cache_write")
        self.context = context
        ranks = 1 if context is None else context.shards.world
        slices = [(0, rows)] if context is None else context.slices(rows)
        caps = sparse_mla.Caps(device=source.device, num_q_heads=heads * ranks, max_q_rows=slices[0][1],
            max_width=2051, softmax_scale=module.scaling, max_batch=slices[0][1],
            max_kv_rows=max(state.cache.shape[0], 4 * (max_cache_pages or 0)) * 64,
            kv_dtype=torch.uint8, head_dim=512, v_head_dim=512, page_size=64,
            model_type=sparse_mla.ModelType.GLM_NEXT, cache_record_bytes=528,
            mode="decode" if mode == "decode" else "extend",
            **({} if context is None else {"return_lse": True, "lse_scale": "natural"}))
        self.end = None
        if self.row_shard:
            if context is None:
                # CP=1 row-owned prefill attends directly to the rank's replicated local paged cache
                # with all 64 heads on this rank's owned query rows (promoting b12x sparse MLA to mg_n_hg=2).
                rs_caps = replace(caps, num_q_heads=64, max_q_rows=rs_s, max_batch=rs_s, mode="extend")
                self.attention = PreparedSparseMLA(
                    scratch.absorbed_query[:rs_s], state.cache,
                    scratch.index.physical[:rs_s], scratch.visible[:rs_s],
                    scratch.index.selected_lengths[:rs_s], scratch.attended[:rs_s],
                    caps=rs_caps, session=session, name=f"{name}.attention", workspace=workspace,
                )
                return
            # Row-owned DCP prefill gathers the global latent slab once per chunk and runs all 64 heads
            # directly on this rank's owned query rows (promoting b12x sparse MLA to mg_n_hg=2).
            from .dcp import PreparedContextGather

            slab_caps = replace(
                caps, num_q_heads=64, max_q_rows=rs_s, max_batch=rs_s,
                max_kv_rows=scratch.slab.shape[0], mode="extend", return_lse=False, lse_scale="base2",
            )
            if scratch.slab.shape[0] != metadata.block_table.shape[1] * context.shards.page_tokens:
                raise ValueError("GLM prefill slab must hold every position of the prepared context")
            self.context_gather = PreparedContextGather(state, scratch, context, session=session, name=name)
            self.select_chain = None
            if workspace.overlap:
                cg_plans = tuple(g.plan for _, g in self.context_gather.windows)
                parallel_plans = cg_plans
                if self.indexer.pool_gather is not None:
                    parallel_plans = (*parallel_plans, self.indexer.pool_gather.gather.plan)
                self.query_chain = QueryChain(
                    self.projections["q_b_proj"], self.query_absorption,
                    scratch.query_residual[:rs_s], scratch.query[:rs_s], scratch.absorbed_query[:rs_s],
                    session=session, workspace=workspace, parallel_plans=parallel_plans, query_lora=query_lora)
                self.select_chain = SelectShardChain(
                    self.indexer, workspace=workspace, parallel_plans=cg_plans)
            self.attention = PreparedSparseMLA(scratch.absorbed_query[:rs_s], scratch.slab.view(-1, 64, 528),
                scratch.index.physical[:rs_s], scratch.visible[:rs_s], scratch.index.selected_lengths[:rs_s],
                scratch.attended[:rs_s], caps=slab_caps, session=session, name=f"{name}.attention",
                workspace=workspace)
            self.slab_shape = tuple(scratch.slab.shape)
            self.records_shape = tuple(scratch.records.shape)
            self.record_counts_shape = tuple(scratch.record_counts.shape)
            return
        if context is None and mode == "prefill" and sm103.is_sm103(source.device):
            # SM103 prefill dequantizes the request's records into a slab and attends to selected positions.
            self.end = torch.zeros(1, dtype=torch.int64, device=source.device)
            self.attention = Sm103PrefillSparseMLA(scratch.absorbed_query, state.cache, scratch.index.physical,
                scratch.index.selected_lengths, metadata.block_table[0], self.end, scratch.attended, caps=caps,
                session=session, name=f"{name}.attention", workspace=workspace)
            return
        if context is None:
            # SM103 decode attends through Triton or Cake; b12x's sparse MLA serves SM120/SM121.
            attend = Sm103SparseMLA if sm103.is_sm103(source.device) else PreparedSparseMLA
            self.attention = attend(scratch.absorbed_query, state.cache, scratch.index.physical,
                scratch.visible, scratch.index.selected_lengths, scratch.attended, caps=caps,
                session=session, name=f"{name}.attention", workspace=workspace)
            if mode != "prefill" and workspace.overlap:
                self.query_chain = QueryChain(self.projections["q_b_proj"], self.query_absorption,
                    scratch.query_residual, scratch.query, scratch.absorbed_query, session=session,
                    workspace=workspace, parallel_plans=self.indexer.scratch_plans, query_lora=query_lora)
            return
        if mode == "prefill":
            # Prefill gathers every rank's records of the context into the slab, where a record's index is its
            # global position, and attends with this rank's heads, so neither queries nor outputs cross ranks.
            from .dcp import PREFILL_SLICE_ROWS

            step = min(rows, PREFILL_SLICE_ROWS)
            slab_caps = sparse_mla.Caps(device=source.device, num_q_heads=heads, max_q_rows=step, max_width=2051,
                softmax_scale=module.scaling, max_batch=step, max_kv_rows=scratch.slab.shape[0],
                kv_dtype=torch.uint8, head_dim=512, v_head_dim=512, page_size=64,
                model_type=sparse_mla.ModelType.GLM_NEXT, cache_record_bytes=528, mode="extend")
            if scratch.slab.shape[0] != metadata.block_table.shape[1] * context.shards.page_tokens:
                raise ValueError("GLM prefill slab must hold every position of the prepared context")
            from .dcp import PreparedContextGather

            self.context_gather = PreparedContextGather(state, scratch, context, session=session, name=name)
            self.slices = []
            for start in range(0, rows, step):
                end = min(start + step, rows)
                count = end - start
                absorbed, attended = scratch.absorbed_query[:count], scratch.attended[:count]
                absorb = batched_projection(scratch.query[start:end].transpose(0, 1), self.absorb_weights,
                    absorbed.transpose(0, 1), major="n", session=session, name=f"{name}.absorb_query{start}")
                attention = PreparedSparseMLA(absorbed, scratch.slab.view(-1, 64, 528),
                    scratch.index.physical[start:end], scratch.visible[start:end],
                    scratch.index.selected_lengths[start:end], attended, caps=slab_caps, session=session,
                    name=f"{name}.attention{start}", workspace=workspace)
                expand = batched_projection(attended.transpose(0, 1), self.expand_weights,
                    scratch.expanded[start:end].transpose(0, 1), major="k", session=session,
                    name=f"{name}.expand_value{start}")
                self.slices.append((start, end, absorb, attention, expand))
            return
        # Each slice gathers every rank's query heads, attends to local records, and keeps this rank's heads.
        from hyperflare_recipes.components.collectives import PreparedAllGather
        from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter

        self.slices = []
        for start, end in slices:
            count = end - start
            gathered, partial, lse = scratch.gathered[:count], scratch.partial[:count], scratch.lse[:count]
            absorbed, attended = scratch.absorbed_query[:count], scratch.attended[:count]
            absorb = batched_projection(scratch.query[start:end].transpose(0, 1), self.absorb_weights,
                absorbed.transpose(0, 1), major="n", session=session, name=f"{name}.absorb_query{start}")
            expand = batched_projection(attended.transpose(0, 1), self.expand_weights,
                scratch.expanded[start:end].transpose(0, 1), major="k", session=session,
                name=f"{name}.expand_value{start}")
            gather = PreparedAllGather(absorbed.view(count, -1), gathered.view(count, -1),
                runtime=context.heads, session=session, coordinator=context.coordinator,
                name=f"{name}.gather_heads{start}")
            attention = PreparedSparseMLA(gathered, state.cache, scratch.index.physical[start:end],
                scratch.visible[start:end], scratch.index.selected_lengths[start:end], partial, caps=caps,
                session=session, name=f"{name}.attention{start}", workspace=workspace, lse=lse)
            remote = {} if not context.remote else {"rank": context.shards.index,
                "staging": (scratch.exchange_send[:count], scratch.exchange_received[:count])}
            combine = PreparedLseReduceScatter(partial, lse, attended, runtime=context.heads,
                session=session, coordinator=context.coordinator, name=f"{name}.combine{start}", **remote)
            self.slices.append((start, end, absorb, gather, attention, combine, expand))
        if len(self.slices) == 1 and workspace.overlap:
            start, end, absorb, gather = self.slices[0][:4]
            self.query_chain = QueryChain(self.projections["q_b_proj"], absorb, scratch.query_residual,
                scratch.query, scratch.absorbed_query[:end - start], gather, scratch.gathered[:end - start],
                session=session, workspace=workspace, parallel_plans=self.indexer.scratch_plans, query_lora=query_lora)

    def attend_gathered_context(self, s, m, query, physical, selected_lengths):
        """Attend one prefill request over its context gathered from every rank, one query slice at a time."""
        end = (m.positions.max() + 1).reshape(1)
        self.context_gather(s, m.block_table[0], end)
        # Selected indices are global positions, which index the slab directly.
        s.visible.copy_(m.positions + 1)
        for start, end, absorb, attention, expand in self.slices:
            absorbed = absorb(query[start:end].transpose(0, 1)).transpose(0, 1)
            attended = attention(absorbed, physical[start:end], s.visible[start:end],
                selected_lengths[start:end], cache=s.slab.view(-1, 64, 528))
            expanded = expand(attended.transpose(0, 1)).transpose(0, 1)
            s.expanded[start:end].copy_(expanded)

    def rebind_pages(self):
        """Write and attend through the state's current page pools after they were replaced."""
        self.cache = self.state.cache
        self.writer.cache = self.state.cache
        self.indexer.rebind_pages()
        if getattr(self, "row_shard", False):
            if self.context is None:
                self.attention.rebind_cache(self.state.cache)
            return
        if self.context is None:
            self.attention.rebind_cache(self.state.cache)
        elif self.mode != "prefill":
            for slice in self.slices:
                slice[4].rebind_cache(self.state.cache)

    def functional(self, *, session):
        if self.query_chain is not None:
            self.query_chain.functional(session=session, release_weight=self.runtime_weights)
        for key, projection in self.projections.items():
            if key == "q_b_proj" and self.query_chain is not None:
                continue
            release = self.runtime_weights and key != "qkv_a_proj"
            projection.functional(session=session, release_weight=release)
        if hasattr(self, "query_absorption"):
            self.query_absorption.functional(session=session, release_weight=self.runtime_weights)
            self.value_expansion.functional(session=session, release_weight=self.runtime_weights)
        if self.runtime_weights:
            register_finalizer(session, self._release_runtime_templates)
        self.indexer.functional(session=session)
        self.writer.functional(session=session)
        if hasattr(self, "attention"):
            self.attention.functional(session=session)
        for item in getattr(self, "slices", ()):
            for operator in item[2:]:
                if hasattr(operator, "functional"):
                    operator.functional(session=session)
        if self.context_gather is not None:
            self.context_gather.functional(session=session)
            register_finalizer(session, self._release_slab_cache)
        self.scratch = self.metadata = self.end = None
        return self

    def _release_slab_cache(self):
        if hasattr(self, "attention") and getattr(self, "row_shard", False):
            self.attention.inputs["kv_cache"] = None
        if self.mode == "prefill":
            for item in getattr(self, "slices", ()):
                if len(item) == 5:
                    item[3].inputs["kv_cache"] = None

    def _release_runtime_templates(self):
        self.absorb_weights = self.expand_weights = None

    def _project(self, name, source, token_scale, *, weight=None):
        projection = self.projections[name]
        output = projection(source) if weight is None else projection(source, weight=weight)
        if self.attention_lora is not None:
            packed = name == "qkv_a_proj"
            adapter = self.attention_lora.projections.get("kv_a_proj_with_mqa" if packed else name)
            if adapter is not None:
                target = output
                if packed:
                    # The packed group places KV after q_a and before both indexer projections.
                    start = self.module.q_lora_rank
                    end = start + self.module.kv_lora_rank + self.module.qk_rope_head_dim
                    target = output[:, start:end]
                adapter.apply(target, source, token_scale)
        return output

    def __call__(self, source, metadata, *, token_scale=None):
        output, _ = self.forward(source, metadata, token_scale=token_scale)
        return output

    def forward(self, source, metadata, *, token_scale=None):
        # A prefill forward allocates records only for a gather that packs them: its selected ring windows.
        gather = self.context_gather
        s = MLAScratch.allocate(source.shape[0], self.heads, self.blocks, self.mode, self.device,
            context_ranks=self.context_ranks, remote=self.remote,
            gather_context=gather is not None and gather.uses_records, empty=True)
        projected = self._project("qkv_a_proj", source, token_scale)
        s.projected_input.copy_(projected)
        rms_norm(s.query_input, self.module.q_a_layernorm.weight, s.query_residual,
            self.module.q_a_layernorm.variance_epsilon, round_before_weight=True)
        chain = self.query_chain
        chain_pending = None
        if chain is not None:
            chain_pending = chain.start(s.query_residual, s.query, s.absorbed_query, s.gathered, token_scale=token_scale)
            # Anchor the auxiliary query-chain fork ahead of main-stream latent norm, cache write,
            # and indexer stages so TorchInductor cannot sink start_glm_query_chain to its join.
            order_barrier(s.projected_input, [s.absorbed_query])
            order_barrier(s.query_residual, [s.absorbed_query])
            query = s.query
        else:
            query = self._project("q_b_proj", s.query_residual, token_scale).view(source.shape[0], self.heads, 256)
            if self.context is None:
                absorbed_query = self.query_absorption(query.transpose(0, 1)).transpose(0, 1)
                s.absorbed_query.copy_(absorbed_query)
        rms_norm(s.latent_input, self.module.kv_a_layernorm.weight, s.latent,
            self.module.kv_a_layernorm.variance_epsilon, round_before_weight=True)
        self.writer(s.latent, metadata.token_slots)
        selection, index_scratch = self.indexer.forward(source, s.query_residual,
            s.projected_input[:, 2048:2176], s.projected_input[:, 2176:2208], metadata, s.index)
        selected_indices, selected_lengths, page_table = selection
        s = replace(s, index=index_scratch, query=query)
        chain_result = chain.finish(chain_pending, selected_indices) if chain is not None else None
        if self.context is None:
            s.visible.copy_(metadata.positions + 1)
            if self.sm103_prefill:
                end = metadata.positions.max().reshape(1) + 1
                attended = self.attention(chain_result if chain_result is not None else s.absorbed_query,
                    selected_indices, selected_lengths, page_table[0], end, cache=self.cache)
            else:
                attended = self.attention(chain_result if chain_result is not None else s.absorbed_query,
                    selected_indices, s.visible, selected_lengths, cache=self.cache)
            expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1)
            s.expanded.copy_(expanded)
        elif self.mode == "prefill":
            self.attend_gathered_context(s, metadata, query, selected_indices, selected_lengths)
        else:
            s.visible.copy_(self.context.shards.local_tokens(metadata.positions + 1))
            for start, end, absorb, gather, attention, combine, expand in self.slices:
                count = end - start
                absorbed = s.absorbed_query[start:end] if chain is not None else absorb(query[start:end].transpose(0, 1)).transpose(0, 1)
                gathered = (chain_result[start:end] if chain is not None else
                            gather(absorbed.view(count, -1)).view(count, self.heads * self.context_ranks, 512))
                # The head exchange uses its own channel, so it reads the partial output and LSE in place.
                partial, lse = attention(gathered, selected_indices[start:end], s.visible[start:end],
                    selected_lengths[start:end], cache=self.cache)
                attended = combine(partial, lse)
                expanded = expand(attended.transpose(0, 1)).transpose(0, 1)
                s.expanded[start:end].copy_(expanded)
        output = project_attention_output(self.projections["o_proj"], s.expanded, self.steering, token_scale,
                                          attention_lora=self.attention_lora)
        return output, replace(s, output=output)


    def project_shard(self, source_sh, *, token_scale=None):
        """Project this rank's owned rows for MLA queries and narrow cache-write payloads [S, 768]."""
        rows = source_sh.shape[0]
        device = source_sh.device
        projected = self._project("qkv_a_proj", source_sh, token_scale)
        query_res = torch.empty((rows, 1536), dtype=torch.bfloat16, device=device)
        rms_norm(projected[:, :1536].contiguous(), self.module.q_a_layernorm.weight, query_res,
            self.module.q_a_layernorm.variance_epsilon, round_before_weight=True)
        latent = torch.empty((rows, 512), dtype=torch.bfloat16, device=device)
        rms_norm(projected[:, 1536:2048].contiguous(), self.module.kv_a_layernorm.weight, latent,
            self.module.kv_a_layernorm.variance_epsilon, round_before_weight=True)
        idx_query, norm_key, gate = self.indexer.project_shard(
            source_sh, query_res, projected[:, 2048:2176].contiguous())
        weight_in = projected[:, 2176:2208].contiguous()
        cache_payload = torch.cat((latent, norm_key, gate), dim=-1)
        return query_res, idx_query, weight_in, cache_payload

    def _prepare_query_slice(self, query_res_s, *, out=None, weights=None, token_scale=None):
        rows = query_res_s.shape[0]
        qb_w = None if weights is None else weights.q_b_proj
        ab_w = None if weights is None else weights.absorb
        query = self._project("q_b_proj", query_res_s, token_scale, weight=qb_w).view(rows, 64, 256)
        if out is not None:
            self.query_absorption(query.transpose(0, 1), output=out.transpose(0, 1), weight=ab_w)
            return out
        return self.query_absorption(query.transpose(0, 1), weight=ab_w).transpose(0, 1).contiguous()

    def prepare_query_shard(self, query_res_sh, *, weights=None, token_scale=None):
        """Project and absorb 64-head queries on owned rows (independent of cache/context gathers)."""
        rows = query_res_sh.shape[0]
        step = self.row_shard_slice
        if rows == step:
            return self._prepare_query_slice(query_res_sh, weights=weights, token_scale=token_scale)
        absorbed = torch.empty((rows, 64, 512), dtype=torch.bfloat16, device=query_res_sh.device)
        for start in range(0, rows, step):
            end = start + step
            scale = None if token_scale is None else token_scale[start:end]
            self._prepare_query_slice(query_res_sh[start:end], out=absorbed[start:end], weights=weights, token_scale=scale)
        return absorbed

    def start_query_shard(self, query_res_sh, *, dependencies=(), weights=None, token_scale=None):
        """Launch 64-head query projection and absorption on the auxiliary stream."""
        if self.query_chain is None:
            return None
        rows = query_res_sh.shape[0]
        device = query_res_sh.device
        query = torch.empty((self.row_shard_slice, 64, 256), dtype=torch.bfloat16, device=device)
        absorbed = torch.empty((rows, 64, 512), dtype=torch.bfloat16, device=device)
        gathered = torch.empty((1,), dtype=torch.bfloat16, device=device)
        return self.query_chain.start(
            query_res_sh, query, absorbed, gathered, dependencies=dependencies, runtime_weights=weights,
            token_scale=token_scale)

    def finish_query_shard(self, pending, query_res_sh, dependency, *, weights=None, token_scale=None):
        """Join an in-flight auxiliary query chain or compute synchronously."""
        if pending is not None:
            return self.query_chain.finish(pending, dependency)
        return self.prepare_query_shard(query_res_sh, weights=weights, token_scale=token_scale)

    def write_and_gather_pools(self, cache_payload_all, metadata):
        """Write full-chunk caches and gather global C4 pools on main stream (or return local cache at CP=1)."""
        latent_all = cache_payload_all[:, :512].contiguous()
        norm_key_all = cache_payload_all[:, 512:640].contiguous()
        gate_all = cache_payload_all[:, 640:768].contiguous()
        self.writer(latent_all, metadata.token_slots)
        self.indexer.update_cache(norm_key_all, gate_all, metadata)
        if self.context is None:
            return self.indexer.cache, None
        end = (metadata.positions.max() + 1).clamp_min(0).reshape(1)
        global_index_cache = self.indexer.gather_pools(metadata.block_table[0], end)
        return global_index_cache, end

    def gather_slab(self, metadata, end):
        """Gather the global latent KV slab on main stream (or return local paged cache at CP=1)."""
        if self.context is None:
            return self.cache
        device = metadata.positions.device
        slab = torch.empty(self.slab_shape, dtype=torch.uint8, device=device)
        if self.context_gather.uses_records:
            records = torch.empty(self.records_shape, dtype=torch.uint8, device=device)
            record_counts = torch.empty(self.record_counts_shape, dtype=torch.int64, device=device)
        else:
            records = record_counts = None
        self.context_gather(_ContextBuffers(slab=slab, records=records, record_counts=record_counts),
                            metadata.block_table[0], end)
        return slab

    def write_and_gather_context(self, cache_payload_all, metadata):
        """Write full-chunk caches and gather global C4 pools + latent slab (or return local caches at CP=1)."""
        global_index_cache, end = self.write_and_gather_pools(cache_payload_all, metadata)
        if self.context is None:
            return global_index_cache, self.cache
        order_barrier(end, [global_index_cache])
        slab = self.gather_slab(metadata, end)
        return global_index_cache, slab

    def start_select_shards(self, idxq_a, win_a, pos_a, idxq_b, win_b, pos_b, global_index_cache, *, dependencies=()):
        """Launch both halves' C4 top-k selection on the auxiliary stream."""
        if self.select_chain is None:
            return None
        return self.select_chain.start(idxq_a, win_a, pos_a, idxq_b, win_b, pos_b,
                                       global_index_cache, dependencies=dependencies)

    def finish_select_shards(self, pending, idxq_a, win_a, pos_a, idxq_b, win_b, pos_b, global_index_cache,
                             dependency, *, metadata=None):
        """Join auxiliary C4 selection or run synchronously."""
        if pending is not None:
            return self.select_chain.finish(pending, dependency)
        return (self.select_shard(idxq_a, win_a, pos_a, global_index_cache, metadata=metadata),
                self.select_shard(idxq_b, win_b, pos_b, global_index_cache, metadata=metadata))

    def select_shard(self, idx_query_sh, weight_in_sh, positions_sh, global_index_cache, *, metadata=None):
        """Select top-k physical (CP=1) or global (DCP) positions for owned rows."""
        return self.indexer.select_shard(idx_query_sh, weight_in_sh, positions_sh, global_index_cache, metadata=metadata)

    def _attend_prepared_slice(self, absorbed_s, physical_s, selected_lengths_s, positions_s, cache, *,
                               weights=None, attach_o=None, token_scale=None):
        visible = (positions_s + 1).clamp_min(0).to(torch.int32)
        if (isinstance(self.value_expansion, BatchedUnquantizedProjection)
                and self.attention.output is None and not self.attention.return_lse):
            expand_w = self.value_expansion.weight if weights is None else weights.expand.transpose(1, 2)
            expanded = self.attention.attend_and_expand(
                absorbed_s, physical_s, visible, selected_lengths_s, expand_w, cache=cache)
        else:
            attended = self.attention(absorbed_s, physical_s, visible, selected_lengths_s, cache=cache)
            expand_w = None if weights is None else weights.expand
            expanded = self.value_expansion(attended.transpose(0, 1), weight=expand_w).transpose(0, 1)
        if attach_o is not None:
            weights = attach_o(expanded)
        o_w = None if weights is None else weights.o_proj
        output = project_attention_output(self.projections["o_proj"], expanded, self.steering, token_scale,
                                          weight=o_w, attention_lora=self.attention_lora)
        return output, weights

    def attend_prepared_shard(self, absorbed_sh, physical, selected_lengths, positions_sh, slab, *,
                              weights=None, token_scale=None):
        """Run 64-head sparse MLA, value expansion, and output projection on owned rows."""
        rows = absorbed_sh.shape[0]
        step = self.row_shard_slice
        cache = slab.view(-1, 64, 528)
        if rows == step:
            out, _ = self._attend_prepared_slice(
                absorbed_sh, physical, selected_lengths, positions_sh, cache, weights=weights, token_scale=token_scale)
            return out
        output = torch.empty((rows, 4096), dtype=torch.bfloat16, device=absorbed_sh.device)
        for start in range(0, rows, step):
            end = start + step
            scale = None if token_scale is None else token_scale[start:end]
            out_s, _ = self._attend_prepared_slice(
                absorbed_sh[start:end], physical[start:end], selected_lengths[start:end],
                positions_sh[start:end], cache, weights=weights, token_scale=scale)
            output[start:end].copy_(out_s)
        return output

    def attend_selected_shard(self, query_res_sh, physical, selected_lengths, positions_sh, slab, *,
                              weights=None, attach_o=None, token_scale=None):
        """Run 64-head sparse MLA and output projection using pre-selected top-k positions."""
        rows = query_res_sh.shape[0]
        step = self.row_shard_slice
        cache = slab.view(-1, 64, 528)
        if rows == step:
            absorbed = self._prepare_query_slice(query_res_sh, weights=weights, token_scale=token_scale)
            out, _ = self._attend_prepared_slice(
                absorbed, physical, selected_lengths, positions_sh, cache,
                weights=weights, attach_o=attach_o, token_scale=token_scale)
            return out
        # Fused per-slice execution avoids materializing full-shard query/absorbed/attended/expanded.
        output = torch.empty((rows, 4096), dtype=torch.bfloat16, device=query_res_sh.device)
        for start in range(0, rows, step):
            end = start + step
            scale = None if token_scale is None else token_scale[start:end]
            absorbed_s = self._prepare_query_slice(query_res_sh[start:end], weights=weights, token_scale=scale)
            out_s, weights = self._attend_prepared_slice(
                absorbed_s, physical[start:end], selected_lengths[start:end],
                positions_sh[start:end], cache, weights=weights, token_scale=scale,
                attach_o=attach_o if start == 0 else None)
            output[start:end].copy_(out_s)
        return output
