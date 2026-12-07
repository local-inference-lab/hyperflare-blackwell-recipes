# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU lowered-storage DAG tests for ExternalStream overlap anchoring and snapshot avoidance."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import collectives, column_pair_gather, dspark, mhc_overlap
from hyperflare_recipes.recipes.kimi3 import decoder as kimi3_decoder
from ignition.preparation.compilation import _lower_storage


@torch.library.custom_op("flare::test_anchor_main_rw", mutates_args=("out",))
def _main_rw(inp: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_main_rw.register_fake
def _fake_main_rw(inp, out):
    pass


@torch.library.custom_op("flare::test_anchor_main_rw2", mutates_args=("out",))
def _main_rw2(inp1: torch.Tensor, inp2: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_main_rw2.register_fake
def _fake_main_rw2(inp1, inp2, out):
    pass


@torch.library.custom_op("flare::test_anchor_pack_stub", mutates_args=("send",))
def _pack_stub(first: torch.Tensor, second: torch.Tensor, send: torch.Tensor, first_width: int) -> None:
    pass


@_pack_stub.register_fake
def _fake_pack_stub(first, second, send, first_width):
    pass


@torch.library.custom_op("flare::test_anchor_unpack_stub", mutates_args=("out_first", "out_second"))
def _unpack_stub(
    raw: torch.Tensor,
    out_first: torch.Tensor,
    out_second: torch.Tensor,
    world: int,
    first_width: int,
    second_width: int,
) -> None:
    pass


@_unpack_stub.register_fake
def _fake_unpack_stub(raw, out_first, out_second, world, first_width, second_width):
    pass


def _storage_root(node):
    """Resolve an FX tensor node through view/slice/alias ops to its storage allocation root."""
    seen = set()
    cur = node
    while isinstance(cur, torch.fx.Node) and cur not in seen:
        seen.add(cur)
        if cur.op == "call_function" and isinstance(cur.target, torch._ops.OpOverload):
            schema = cur.target._schema
            if len(schema.returns) == 1 and schema.returns[0].alias_info is not None:
                aliases = schema.returns[0].alias_info.before_set
                next_node = None
                for idx, arg_spec in enumerate(schema.arguments):
                    if arg_spec.alias_info is not None and aliases & arg_spec.alias_info.before_set:
                        val = cur.args[idx] if idx < len(cur.args) else cur.kwargs.get(arg_spec.name)
                        if isinstance(val, torch.fx.Node):
                            next_node = val
                            break
                if next_node is not None:
                    cur = next_node
                    continue
        break
    return cur


def _trace_storage_dag(fn):
    """Trace fn with make_fx + _lower_storage and build the storage-dependency DAG."""
    module = make_fx(fn, tracing_mode="fake", _allow_non_fake_inputs=True, _disable_torch_fn_metadata_mode=True)()
    calls = _lower_storage(module)
    lowered_ops = [
        node.target._schema.name
        for node in module.graph.nodes
        if node.op == "call_function" and isinstance(node.target, torch._ops.OpOverload)
    ]
    call_names = [
        inv.target._schema.name
        if isinstance(inv.target, torch._ops.OpOverload)
        else getattr(inv.target, "__name__", str(inv.target))
        for inv in calls
    ]
    storage_nodes = []
    # Track storage roots referenced transitively through pure ATen ops (e.g. torch.cat).
    transitive_roots = {}
    for node in module.graph.nodes:
        if node.op == "call_function" and node.target is torch.ops.flare.storage_call.default:
            reads = set()
            for x in node.args[0]:
                if isinstance(x, torch.fx.Node):
                    reads.add(_storage_root(x))
                    reads.update(transitive_roots.get(x, ()))
            writes = {_storage_root(x) for x in node.args[1] if isinstance(x, torch.fx.Node)}
            handle = int(node.args[2])
            storage_nodes.append((handle, reads, writes))
        else:
            root = _storage_root(node)
            acc = {root} if root is not node else set()
            for inp in node.all_input_nodes:
                acc.add(_storage_root(inp))
                acc.update(transitive_roots.get(inp, ()))
            if acc:
                transitive_roots[node] = acc

    n = len(storage_nodes)
    adj = {h: set() for h, _, _ in storage_nodes}
    for i in range(n):
        hi, ri, wi = storage_nodes[i]
        for j in range(i + 1, n):
            hj, rj, wj = storage_nodes[j]
            if (wi & rj) or (wi & wj) or (ri & wj):
                adj[hi].add(hj)
    return lowered_ops, call_names, adj


def _has_dep_path(adj, src_handle: int, dst_handle: int) -> bool:
    """Whether dst_handle is transitively constrained to execute after src_handle."""
    visited = {src_handle}
    queue = deque([src_handle])
    while queue:
        u = queue.popleft()
        if u == dst_handle:
            return True
        for v in adj.get(u, ()):
            if v not in visited:
                visited.add(v)
                queue.append(v)
    return False


def _indices(names: list[str], op_name: str) -> list[int]:
    return [i for i, n in enumerate(names) if n == op_name]


def _make_concurrent_all_reduce(*, has_send_buffer: bool, shape=(4, 8), handle=101):
    cr = object.__new__(collectives.ConcurrentAllReduce)
    cr.reduce = SimpleNamespace(
        output=None,
        output_layout=(shape, (shape[1], 1), torch.bfloat16),
        concurrent_input=torch.zeros(shape, dtype=torch.bfloat16) if has_send_buffer else None,
        handle=handle,
    )
    cr.stream_handle = 41
    return cr


def _make_concurrent_chunked_all_reduce(*, num_chunks: int, has_send_buffer: bool):
    rows = 4 * num_chunks
    cols = 8
    bounds = tuple((i * 4, (i + 1) * 4) for i in range(num_chunks))
    parts = tuple(
        _make_concurrent_all_reduce(has_send_buffer=has_send_buffer, shape=(4, cols), handle=200 + i)
        for i in range(num_chunks)
    )
    ccr = object.__new__(collectives.ConcurrentChunkedAllReduce)
    ccr.bounds = bounds
    ccr.rows = rows
    ccr.parts = parts
    ccr.has_send_buffer = has_send_buffer
    ccr.stream_handle = 41
    ccr.output_layout = ((rows, cols), (cols, 1), torch.bfloat16)
    return ccr


def _make_concurrent_reduce_scatter(*, has_send_buffer: bool = False, shape=(2, 8), handle=301):
    crs = object.__new__(collectives.ConcurrentReduceScatter)
    crs.reduce = SimpleNamespace(
        output=None,
        output_layout=(shape, (shape[1], 1), torch.bfloat16),
        concurrent_input=torch.zeros(shape, dtype=torch.bfloat16) if has_send_buffer else None,
        handle=handle,
    )
    crs.stream_handle = 42
    return crs


def _make_concurrent_gather_shards(*, has_send_buffer: bool = False, shape=(4, 8), handle=351):
    cgs = object.__new__(collectives.ConcurrentGatherShards)
    cgs.gather = SimpleNamespace(
        output=None,
        output_layout=(shape, (shape[1], 1), torch.bfloat16),
        concurrent_input=torch.zeros(shape, dtype=torch.bfloat16) if has_send_buffer else None,
        handle=handle,
    )
    cgs.stream_handle = 43
    return cgs


def _make_concurrent_all_to_all(*, cls, shape=(4, 8), handle=401):
    ca2a = object.__new__(cls)
    ca2a.all_to_all = SimpleNamespace(
        output=None,
        output_layout=(shape, (shape[1], 1), torch.bfloat16),
        concurrent_input=None,
        handle=handle,
    )
    ca2a.stream_handle = 44
    return ca2a


def _make_concurrent_all_gather(*, shape=(4, 8), handle=501):
    cag = object.__new__(collectives.ConcurrentAllGather)
    cag.gather = SimpleNamespace(
        output=None,
        output_layout=(shape, (shape[1], 1), torch.bfloat16),
        dependencies=(),
        handle=handle,
    )
    cag.stream_handle = 45
    return cag


@pytest.mark.parametrize(
    "kind,extra_kwargs,start_op,join_op,expected_starts",
    [
        ("ar_clone", {}, "flare::start_all_reduce", "flare::join_all_reduce", 1),
        ("ar_buf", {}, "flare::start_all_reduce", "flare::join_all_reduce", 1),
        ("chunked_ar_1_clone", {}, "flare::start_all_reduce", "flare::join_all_reduce", 1),
        ("chunked_ar_2_clone", {}, "flare::start_all_reduce", "flare::join_all_reduce", 2),
        ("chunked_ar_2_buf", {}, "flare::start_all_reduce", "flare::join_all_reduce", 2),
        ("rs_clone", {"clone": True}, "flare::start_reduce_scatter", "flare::join_reduce_scatter", 1),
        ("rs_noclone", {"clone": False}, "flare::start_reduce_scatter", "flare::join_reduce_scatter", 1),
        ("a2a_clone", {"clone": True}, "flare::start_all_to_all", "flare::join_all_to_all", 1),
        ("a2a_noclone", {"clone": False}, "flare::start_all_to_all", "flare::join_all_to_all", 1),
        (
            "r2c_a2a_clone",
            {"clone": True},
            "flare::start_row_to_col_all_to_all",
            "flare::join_row_to_col_all_to_all",
            1,
        ),
        (
            "r2c_a2a_noclone",
            {"clone": False},
            "flare::start_row_to_col_all_to_all",
            "flare::join_row_to_col_all_to_all",
            1,
        ),
        ("ag", {}, "flare::start_all_gather", "flare::join_all_gather", 1),
    ],
)
def test_concurrent_collectives_anchoring_and_negative_controls(
    kind, extra_kwargs, start_op, join_op, expected_starts
):
    if kind == "ar_clone":
        op = _make_concurrent_all_reduce(has_send_buffer=False)
        src = torch.zeros((4, 8), dtype=torch.bfloat16)
    elif kind == "ar_buf":
        op = _make_concurrent_all_reduce(has_send_buffer=True)
        src = torch.zeros((4, 8), dtype=torch.bfloat16)
    elif kind == "chunked_ar_1_clone":
        op = _make_concurrent_chunked_all_reduce(num_chunks=1, has_send_buffer=False)
        src = torch.zeros((4, 8), dtype=torch.bfloat16)
    elif kind == "chunked_ar_2_clone":
        op = _make_concurrent_chunked_all_reduce(num_chunks=2, has_send_buffer=False)
        src = torch.zeros((8, 8), dtype=torch.bfloat16)
    elif kind == "chunked_ar_2_buf":
        op = _make_concurrent_chunked_all_reduce(num_chunks=2, has_send_buffer=True)
        src = torch.zeros((8, 8), dtype=torch.bfloat16)
    elif kind in ("rs_clone", "rs_noclone"):
        op = _make_concurrent_reduce_scatter(shape=(2, 8))
        src = torch.zeros((4, 8), dtype=torch.bfloat16)
    elif kind in ("a2a_clone", "a2a_noclone"):
        op = _make_concurrent_all_to_all(cls=collectives.ConcurrentAllToAll)
        src = torch.zeros((4, 8), dtype=torch.bfloat16)
    elif kind in ("r2c_a2a_clone", "r2c_a2a_noclone"):
        op = _make_concurrent_all_to_all(cls=collectives.ConcurrentRowToColAllToAll)
        src = torch.zeros((4, 8), dtype=torch.bfloat16)
    else:
        op = _make_concurrent_all_gather(shape=(8, 8))
        src = torch.zeros((4, 8), dtype=torch.bfloat16)

    main_in = torch.zeros((4, 8), dtype=torch.bfloat16)

    def _run(use_anchor: bool):
        def forward():
            pending = op.start(src, anchors=(main_in,) if use_anchor else (), **extra_kwargs)
            main_out = torch.empty((4, 8), dtype=torch.bfloat16)
            _main_rw(main_in, main_out)
            comm_out = op.finish(pending, main_out)
            return comm_out.sum() + main_out.sum()

        return _trace_storage_dag(forward)

    lowered_ops, names, adj = _run(True)
    assert "flare::snapshot" not in lowered_ops
    starts = _indices(names, start_op)
    assert len(starts) == expected_starts
    main_h = names.index("flare::test_anchor_main_rw")
    join_h = names.index(join_op)
    for sh in starts:
        assert _has_dep_path(adj, sh, main_h)
    assert _has_dep_path(adj, main_h, join_h)

    _, names_no, adj_no = _run(False)
    main_h_no = names_no.index("flare::test_anchor_main_rw")
    for sh in _indices(names_no, start_op):
        assert not _has_dep_path(adj_no, sh, main_h_no)


@pytest.mark.parametrize("island", [True, False])
@pytest.mark.parametrize("num_chunks", [1, 2])
def test_column_pair_gather_anchoring_and_negative_controls(monkeypatch, island, num_chunks):
    monkeypatch.setattr(column_pair_gather, "_pack_columns", _pack_stub)
    monkeypatch.setattr(column_pair_gather, "_unpack_dma_columns", _unpack_stub)

    rows = 4 * num_chunks
    first_w, second_w = 4, 2
    cols = first_w + 2 * second_w
    world = 2
    bounds = tuple((i * 4, (i + 1) * 4) for i in range(num_chunks))

    cpg = object.__new__(column_pair_gather.PreparedColumnPairGather)
    cpg.island = island
    cpg.rank_major = island
    cpg.world = world
    cpg.first_width = first_w
    cpg.second_width = second_w
    cpg.columns = cols
    cpg.rows = rows
    cpg.bounds = bounds
    if island:
        cpg.concurrent = tuple(
            _make_concurrent_gather_shards(shape=(world * 4, cols), handle=600 + i)
            for i in range(num_chunks)
        )
        start_op = "flare::start_gather_shards"
        join_op = "flare::join_gather_shards"
    else:
        cpg.concurrent = tuple(
            _make_concurrent_all_gather(shape=(4 * world, cols), handle=620 + i)
            for i in range(num_chunks)
        )
        start_op = "flare::start_all_gather"
        join_op = "flare::join_all_gather"

    first = torch.zeros((rows, first_w), dtype=torch.bfloat16)
    second = torch.zeros((rows, second_w), dtype=torch.float32)
    main_in = torch.zeros((4, 8), dtype=torch.bfloat16)

    def _run(use_anchor: bool):
        def forward():
            pending = cpg.start(first, second, anchors=(main_in,) if use_anchor else ())
            main_out = torch.empty((4, 8), dtype=torch.bfloat16)
            _main_rw(main_in, main_out)
            out_a, out_b = cpg.finish(pending, main_out)
            return out_a.sum() + out_b.sum() + main_out.sum()

        return _trace_storage_dag(forward)

    lowered_ops, names, adj = _run(True)
    assert "flare::snapshot" not in lowered_ops
    starts = _indices(names, start_op)
    joins = _indices(names, join_op)
    assert len(starts) == num_chunks
    assert len(joins) == num_chunks
    main_h = names.index("flare::test_anchor_main_rw")
    for sh in starts:
        assert _has_dep_path(adj, sh, main_h)
    for jh in joins:
        assert _has_dep_path(adj, main_h, jh)

    _, names_no, adj_no = _run(False)
    main_h_no = names_no.index("flare::test_anchor_main_rw")
    for sh in _indices(names_no, start_op):
        assert not _has_dep_path(adj_no, sh, main_h_no)


@pytest.mark.parametrize("mode", ["trigger1", "trigger2", "extra_anchor"])
def test_split_lagged_mhc_start_sinkhorn_anchoring_and_negative_control(monkeypatch, mode):
    mhc = object.__new__(mhc_overlap.SplitLaggedMHC)
    mhc.partials_shape = (2, 16)
    mhc.weights = SimpleNamespace(
        fn=torch.zeros((24, 16), dtype=torch.bfloat16),
        scale=torch.zeros((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
    )
    mhc.rms_eps = 1e-6
    mhc.hc_eps = 1e-6
    mhc.sinkhorn_iters = 5
    mhc.stream_handle = 51

    residual = torch.zeros((2, 4, 4), dtype=torch.bfloat16)
    trigger = torch.zeros((2, 4), dtype=torch.bfloat16)
    trigger2 = torch.zeros((2, 4), dtype=torch.bfloat16)
    extra = torch.zeros((2, 4), dtype=torch.bfloat16)

    def forward():
        if mode == "trigger1":
            pending = mhc.start_sinkhorn(residual, trigger)
            main_out = torch.empty((2, 4), dtype=torch.bfloat16)
            _main_rw(trigger, main_out)
        elif mode == "trigger2":
            pending = mhc.start_sinkhorn(residual, trigger, trigger2)
            main_out = torch.empty((2, 4), dtype=torch.bfloat16)
            _main_rw(trigger2, main_out)
        else:
            pending = mhc.start_sinkhorn(residual, trigger, anchors=(extra,))
            main_out = torch.empty((2, 4), dtype=torch.bfloat16)
            _main_rw(extra, main_out)
        post_out, comb_out, pre_out = mhc.finish_sinkhorn(pending, main_out)
        return post_out.sum() + comb_out.sum() + pre_out.sum() + main_out.sum()

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    start_h = names.index("flare::start_mhc_fn_sinkhorn")
    main_h = names.index("flare::test_anchor_main_rw")
    join_h = names.index("flare::join_mhc_fn_sinkhorn")
    assert _has_dep_path(adj, start_h, main_h)
    assert _has_dep_path(adj, main_h, join_h)

    # Negative control: removing order_barrier leaves start_mhc_fn_sinkhorn free to sink to join.
    monkeypatch.setattr(mhc_overlap, "order_barrier", lambda anchor, deps: None)
    _, names_no, adj_no = _trace_storage_dag(forward)
    assert not _has_dep_path(
        adj_no,
        names_no.index("flare::start_mhc_fn_sinkhorn"),
        names_no.index("flare::test_anchor_main_rw"),
    )


def _make_dspark_context():
    ctx = object.__new__(dspark.PreparedContext)
    ctx._overlap_supported = True
    ctx._main_overlap_supported = True
    ctx._overlap_buffer_layouts = (((2, 4), torch.bfloat16), ((2, 4), torch.bfloat16))
    ctx._overlap_workspace_nbytes = 16
    ctx._main_output_layout = ((2, 4), torch.bfloat16)
    ctx._main_workspace_nbytes = 16
    ctx._main_weights = (torch.zeros((4, 4), dtype=torch.bfloat16), None)
    ctx._main_gain = None
    ctx._main_act_scale = None
    ctx._main_scale_kind = 0
    ctx._kv_weights = (torch.zeros((4, 4), dtype=torch.bfloat16), None)
    ctx._kv_gain = None
    ctx._kv_act_scale = None
    ctx._kv_scale_kind = 0
    ctx.plans = (1, 2, 3)
    ctx.norm = SimpleNamespace(weight=torch.zeros((4,), dtype=torch.float32), eps=1e-6, zero_centered=False)
    ctx.kv_norm_weights = torch.zeros((2, 512), dtype=torch.float32)
    ctx.rotary = SimpleNamespace(frequencies={False: torch.zeros((4, 256), dtype=torch.float32)})
    ctx.stages = [
        (None, lambda x, slots: _main_rw(x, torch.empty_like(x))),
        (None, lambda x, slots: _main_rw(x, torch.empty_like(x))),
    ]
    ctx.eps = 1e-6
    ctx._gather_parts = (SimpleNamespace(single=True, handle=-1),)
    ctx._gather_starts = [0]
    ctx._gather_ends = [4]
    ctx.stream_handle = 61
    return ctx


@pytest.mark.parametrize("variant", ["full_context", "main_proj_only"])
def test_dspark_context_overlap_anchoring_and_negative_controls(variant):
    ctx = _make_dspark_context()
    auxiliary = torch.zeros((2, 4), dtype=torch.bfloat16)
    logits = torch.zeros((2, 8), dtype=torch.bfloat16)
    counts = torch.ones((1,), dtype=torch.int32)
    meta = SimpleNamespace(positions=torch.zeros((2,), dtype=torch.int64))

    def _run(use_anchor: bool):
        def forward():
            anchors = (logits,) if use_anchor else ()
            if variant == "full_context":
                state = ctx.start_prepare(auxiliary, meta, anchors=anchors)
                target_probs = torch.empty((2, 8), dtype=torch.bfloat16)
                _main_rw(logits, target_probs)
                accepted_counts = torch.empty((1,), dtype=torch.int32)
                _main_rw(target_probs, accepted_counts)
                aux, pos, bufs, ws, norm_all = state
                dspark._join_dspark_context(accepted_counts, aux, pos, bufs, ws, norm_all, ctx.stream_handle)
                return target_probs.sum() + norm_all.sum()
            else:
                state = ctx.start_prepare_main(auxiliary, anchors=anchors)
                target_probs = torch.empty((2, 8), dtype=torch.bfloat16)
                _main_rw(logits, target_probs)
                aux, local_proj, ws = state
                dspark._join_dspark_main_proj(counts, [target_probs], aux, local_proj, ws, ctx.stream_handle)
                return target_probs.sum() + local_proj.sum()

        return _trace_storage_dag(forward)

    start_op = "flare::start_dspark_context" if variant == "full_context" else "flare::start_dspark_main_proj"
    join_op = "flare::join_dspark_context" if variant == "full_context" else "flare::join_dspark_main_proj"

    lowered_ops, names, adj = _run(True)
    assert "flare::snapshot" not in lowered_ops
    start_h = names.index(start_op)
    main_h = names.index("flare::test_anchor_main_rw")
    join_h = names.index(join_op)
    assert _has_dep_path(adj, start_h, main_h)
    assert _has_dep_path(adj, main_h, join_h)

    _, names_no, adj_no = _run(False)
    assert not _has_dep_path(adj_no, names_no.index(start_op), names_no.index("flare::test_anchor_main_rw"))


def test_kimi3_prepared_mlp_and_latent_moe_shared_anchoring(monkeypatch):
    shared = object.__new__(kimi3_decoder.PreparedMLP)
    shared.concurrent = True
    shared.intermediate_width = 8
    shared.workspace_nbytes = 16
    shared.weights = [torch.zeros((16, 4), dtype=torch.bfloat16), torch.zeros((4, 8), dtype=torch.bfloat16)]
    shared.scales = [None, None]
    shared.gate_up = SimpleNamespace(plan=SimpleNamespace(handle=1))
    shared.down = SimpleNamespace(plan=SimpleNamespace(handle=2))
    shared.stream_handle = 71

    moe = object.__new__(kimi3_decoder.PreparedLatentMoE)
    moe.dual_down_router = None
    moe.concurrent_down = None
    moe.shared = shared
    monkeypatch.setattr(kimi3_decoder, "rms_norm_columns", lambda x, w, out, eps, begin=0: _main_rw(x, out))
    moe.pipelined = False
    moe.world = 1
    moe.latent_width = 4
    moe.latent_begin = 0
    moe.latent_norm = torch.ones((4,), dtype=torch.float32)
    moe.eps = 1e-6

    def _router_proj(x):
        out = torch.empty((2, 4), dtype=torch.float32)
        _main_rw(x, out)
        return out

    def _down(x):
        out = torch.empty((2, 4), dtype=torch.bfloat16)
        _main_rw(x, out)
        return out

    def _route_gather(down, logits):
        latent = torch.empty((2, 4), dtype=torch.bfloat16)
        _main_rw2(down, logits, latent)
        return latent, torch.zeros((2, 2), dtype=torch.int32), torch.ones((2, 2), dtype=torch.bfloat16)

    def _experts(latent, ids, weights, **kw):
        out = torch.empty((2, 4), dtype=torch.bfloat16)
        _main_rw(latent, out)
        return out

    moe.router_projection = _router_proj
    moe.down = _down
    moe.route_gather = _route_gather
    moe.prefill_route_gather = None
    moe.experts = _experts
    moe.row_norm = None
    moe.expert_reduce = lambda x: x
    moe.up = lambda x: x
    moe.post_moe = lambda latent_sum, shared_out: latent_sum + shared_out

    source = torch.zeros((2, 4), dtype=torch.bfloat16)

    def forward():
        return moe(source)

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    start_h = names.index("flare::kimi3_start_shared_expert")
    rg_h = names.index("flare::test_anchor_main_rw2")
    join_h = names.index("flare::kimi3_join_shared_expert")
    assert _has_dep_path(adj, start_h, rg_h)
    assert _has_dep_path(adj, rg_h, join_h)

    # Negative control: dropping anchors=(logits,) leaves shared fork unordered vs route_gather.
    orig_start = shared.start
    monkeypatch.setattr(shared, "start", lambda s, *, anchors=(): orig_start(s))
    _, names_no, adj_no = _trace_storage_dag(forward)
    assert not _has_dep_path(
        adj_no,
        names_no.index("flare::kimi3_start_shared_expert"),
        names_no.index("flare::test_anchor_main_rw2"),
    )


def test_deepseek41_row_shard_roce_ffn_vals_zero_snapshot_vs_clone_snapshot():
    """Verify clone=False + anchors=(ffn_norm_sh,) stays ordered with zero flare::snapshot."""
    cr_ffn_vals = _make_concurrent_gather_shards(shape=(8, 8), handle=701)
    ffn_norm_sh = torch.zeros((4, 8), dtype=torch.bfloat16)

    def _run(*, clone: bool, use_anchor: bool):
        def forward():
            p_vals = cr_ffn_vals.start(
                ffn_norm_sh,
                clone=clone,
                anchors=(ffn_norm_sh,) if use_anchor else (),
            )
            logits = torch.empty((4, 8), dtype=torch.bfloat16)
            _main_rw(ffn_norm_sh, logits)
            vals_full = cr_ffn_vals.finish(p_vals, logits)
            return vals_full.sum() + logits.sum()

        return _trace_storage_dag(forward)

    # Safe production wiring: clone=False + anchor -> strict DAG edge, zero snapshot.
    lowered_ok, names_ok, adj_ok = _run(clone=False, use_anchor=True)
    assert "flare::snapshot" not in lowered_ok
    assert _has_dep_path(
        adj_ok,
        names_ok.index("flare::start_gather_shards"),
        names_ok.index("flare::test_anchor_main_rw"),
    )
    assert _has_dep_path(
        adj_ok,
        names_ok.index("flare::test_anchor_main_rw"),
        names_ok.index("flare::join_gather_shards"),
    )

    # Negative control: unanchored fork has no edge to router_projection.
    _, names_no, adj_no = _run(clone=False, use_anchor=False)
    assert not _has_dep_path(
        adj_no,
        names_no.index("flare::start_gather_shards"),
        names_no.index("flare::test_anchor_main_rw"),
    )

    # Regression guard: clone=True + barriering source itself triggers flare::snapshot.
    lowered_clone, _, _ = _run(clone=True, use_anchor=True)
    assert "flare::snapshot" in lowered_clone


def test_multistage_row_shard_pipeline_all_forks_anchored_zero_snapshots():
    """Verify a 3-stage GatherShards -> ReduceScatter -> AllReduce pipeline stays strictly ordered."""
    cr_ag = _make_concurrent_gather_shards(shape=(8, 8), handle=801)
    cr_rs = _make_concurrent_reduce_scatter(shape=(4, 8), handle=802)
    cr_ar = _make_concurrent_all_reduce(has_send_buffer=False, shape=(4, 8), handle=803)

    x_a = torch.zeros((4, 8), dtype=torch.bfloat16)
    x_b = torch.zeros((4, 8), dtype=torch.bfloat16)

    def _run(use_anchors: bool):
        def forward():
            # Stage 1: gather half-B while computing half-A
            p_ag = cr_ag.start(x_b, clone=False, anchors=(x_a,) if use_anchors else ())
            out_a = torch.empty((4, 8), dtype=torch.bfloat16)
            _main_rw(x_a, out_a)
            full_b = cr_ag.finish(p_ag, out_a)

            # Stage 2: RS half-A while computing half-B on full_b
            p_rs = cr_rs.start(out_a, dependencies=(full_b,), clone=False, anchors=(full_b,) if use_anchors else ())
            out_b = torch.empty((4, 8), dtype=torch.bfloat16)
            _main_rw(full_b[:4], out_b)
            att_a = cr_rs.finish(p_rs, out_b)

            # Stage 3: AR half-B while computing next stage on att_a
            p_ar = cr_ar.start(out_b, dependencies=(att_a,), anchors=(att_a,) if use_anchors else ())
            mlp_a = torch.empty((4, 8), dtype=torch.bfloat16)
            _main_rw(att_a, mlp_a)
            att_b = cr_ar.finish(p_ar, mlp_a)
            return mlp_a.sum() + att_b.sum()

        return _trace_storage_dag(forward)

    lowered_ops, names, adj = _run(True)
    assert "flare::snapshot" not in lowered_ops
    mains = _indices(names, "flare::test_anchor_main_rw")
    assert len(mains) == 3
    assert _has_dep_path(adj, names.index("flare::start_gather_shards"), mains[0])
    assert _has_dep_path(adj, mains[0], names.index("flare::join_gather_shards"))
    assert _has_dep_path(adj, names.index("flare::start_reduce_scatter"), mains[1])
    assert _has_dep_path(adj, mains[1], names.index("flare::join_reduce_scatter"))
    assert _has_dep_path(adj, names.index("flare::start_all_reduce"), mains[2])
    assert _has_dep_path(adj, mains[2], names.index("flare::join_all_reduce"))

    _, names_no, adj_no = _run(False)
    mains_no = _indices(names_no, "flare::test_anchor_main_rw")
    assert not _has_dep_path(adj_no, names_no.index("flare::start_gather_shards"), mains_no[0])
    assert not _has_dep_path(adj_no, names_no.index("flare::start_reduce_scatter"), mains_no[1])
    assert not _has_dep_path(adj_no, names_no.index("flare::start_all_reduce"), mains_no[2])


@torch.library.custom_op("flare::test_anchor_router_proj", mutates_args=("out",))
def _router_proj_stub(x: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_router_proj_stub.register_fake
def _fake_router_proj_stub(x, out):
    pass


@torch.library.custom_op("flare::test_anchor_ffn_gathered", mutates_args=("out",))
def _ffn_gathered_stub(vals: torch.Tensor, meta: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_ffn_gathered_stub.register_fake
def _fake_ffn_gathered_stub(vals, meta, out):
    pass


@torch.library.custom_op("flare::test_anchor_mxfp8_quant", mutates_args=("vals", "srows", "smma"))
def _mxfp8_quant_stub(
    x: torch.Tensor, vals: torch.Tensor, srows: torch.Tensor, smma: torch.Tensor
) -> None:
    pass


@_mxfp8_quant_stub.register_fake
def _fake_mxfp8_quant_stub(x, vals, srows, smma):
    pass


@torch.library.custom_op("flare::test_anchor_mix_att_b", mutates_args=("out",))
def _mix_att_b_stub(res: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_mix_att_b_stub.register_fake
def _fake_mix_att_b_stub(res, out):
    pass


@torch.library.custom_op("flare::test_anchor_combine_a", mutates_args=("out",))
def _combine_a_stub(res: torch.Tensor, mlp: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_combine_a_stub.register_fake
def _fake_combine_a_stub(res, mlp, out):
    pass


@torch.library.custom_op("flare::test_anchor_local_shared_b", mutates_args=("out",))
def _local_shared_b_stub(src: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_local_shared_b_stub.register_fake
def _fake_local_shared_b_stub(src, out):
    pass


@pytest.mark.parametrize("quantized", [False, True])
def test_deepseek41_run_row_shard_roce_actual_caller_ordered_and_zero_snapshots(monkeypatch, quantized):
    """Trace real PreparedLayer._run_row_shard_roce through _lower_storage for BF16 and MXFP8 + Engram."""
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

    s_tok, hidden, world = 2, 64, 2
    layer = object.__new__(ds41_decoder.PreparedLayer)
    layer.shard_tokens = s_tok
    layer.shard_offset = 0
    layer.shard_rows = torch.arange(s_tok, dtype=torch.int64)
    layer.engram = None
    layer.row_shard_attn = True
    layer.has_image_mask = False
    layer.steering = None
    layer.ffn_packed_gather = False
    layer.post = None

    def _attn_hc(*inc, pre_mix, pre_out):
        _main_rw(inc[0], pre_out)
        norm_sh = torch.empty((s_tok, hidden), dtype=torch.bfloat16)
        _main_rw(inc[0], norm_sh)
        return inc[0], torch.empty((s_tok, 4), dtype=torch.float32), torch.empty((s_tok, 4, 4), dtype=torch.float32), norm_sh

    def _attention(norm_sh, metadata, selection, **kw):
        att = torch.empty_like(norm_sh)
        _main_rw(norm_sh, att)
        return att, None, selection

    def _ffn_hc(att, res, post, comb, *, pre_mix, pre_out):
        _main_rw(att, pre_out)
        ffn_norm = torch.empty((s_tok, hidden), dtype=torch.bfloat16)
        _main_rw(att, ffn_norm)
        return res, post, comb, ffn_norm

    def _router_proj(x):
        out = torch.empty((s_tok, 8), dtype=torch.float32)
        _router_proj_stub(x, out)
        return out

    def _router(logits, **kw):
        ids = torch.empty((s_tok, 2), dtype=torch.int32)
        weights = torch.empty((s_tok, 2), dtype=torch.bfloat16)
        _main_rw(logits, ids)
        return SimpleNamespace(ids=ids, weights=weights)

    class _FakeRouteRecord:
        def __init__(self, packed):
            self.packed = packed

        @classmethod
        def empty(cls, rows, topk, device):
            return cls(torch.empty((rows, 4), dtype=torch.bfloat16, device=device))

        def write(self, ids, weights):
            _main_rw2(ids, weights, self.packed)

    monkeypatch.setattr(ds41_decoder, "RouteRecord", _FakeRouteRecord)

    if quantized:
        import sys
        import types

        fake_mxfp8 = types.SimpleNamespace(
            quantize_dense_rows=lambda x, v, sr, sm, plan=None: _mxfp8_quant_stub(x, v, sr, sm)
        )
        fake_quant_pkg = types.ModuleType("b12x.quantization")
        fake_quant_pkg.mxfp8 = fake_mxfp8
        monkeypatch.setitem(sys.modules, "b12x.quantization", fake_quant_pkg)
        monkeypatch.setitem(sys.modules, "b12x.quantization.mxfp8", fake_mxfp8)
        layer.ffn_quantizer_plan = SimpleNamespace(handle=1)
        layer.ffn_local_shapes = ((s_tok, hidden), (s_tok, hidden // 32), (s_tok, hidden // 32))
        vals_gather_cols = hidden // 2
    else:
        layer.ffn_quantizer_plan = None
        vals_gather_cols = hidden

    layer.attention_hc = _attn_hc
    layer.attention = _attention
    layer.ffn_hc = _ffn_hc
    layer.router_projection = _router_proj
    layer.router = _router
    layer.cr_ffn_vals = _make_concurrent_gather_shards(shape=(world * s_tok, vals_gather_cols), handle=901)
    layer.ffn_meta_gather = lambda meta_sh: (
        (lambda out: (_main_rw(meta_sh, out), out)[1])(torch.empty((world * s_tok, meta_sh.shape[1]), dtype=meta_sh.dtype))
    )
    layer._run_ffn_gathered = lambda vals_full, meta_full, **kw: (
        (lambda out: (_ffn_gathered_stub(vals_full, meta_full, out), out)[1])(
            torch.empty((world * s_tok, hidden), dtype=torch.bfloat16)
        ),
        None,
    )
    layer.mlp_reduce = lambda partial, dependencies=(): (
        (lambda out: (_main_rw(partial, out), out)[1])(torch.empty((s_tok, hidden), dtype=torch.bfloat16))
    )

    cr_eng_0 = _make_concurrent_gather_shards(shape=(4, 8), handle=902)
    cr_eng_1 = _make_concurrent_gather_shards(shape=(4, 8), handle=903)
    eng_partial = torch.zeros((4, 8), dtype=torch.bfloat16)

    def _run():
        eng_st = {"partial": eng_partial, "chunks": []}
        engram_overlaps = [
            (None, cr_eng_0, (0, 2), eng_st, False),
            (None, cr_eng_1, (2, 4), eng_st, False),
        ]
        incoming = (torch.zeros((s_tok, hidden), dtype=torch.bfloat16),)
        pre_mix = torch.zeros((s_tok, 4), dtype=torch.float32)
        meta = SimpleNamespace(live_counts=torch.tensor([world * s_tok], dtype=torch.int32))
        out_inc, next_mix, _, _ = layer._run_row_shard_roce(
            incoming, pre_mix, meta, None, ("sel", None, None), ffn_engram_overlaps=engram_overlaps
        )
        return out_inc[0].sum() + next_mix.sum() + eng_st["chunks"][-1].sum()

    lowered_ops, names, adj = _trace_storage_dag(_run)
    assert "flare::snapshot" not in lowered_ops
    starts = _indices(names, "flare::start_gather_shards")
    joins = _indices(names, "flare::join_gather_shards")
    assert len(starts) == 3  # cr_ffn_vals + 2 engram overlaps
    assert len(joins) == 3
    router_h = names.index("flare::test_anchor_router_proj")
    ffn_h = names.index("flare::test_anchor_ffn_gathered")
    # cr_ffn_vals start must strictly precede router_projection and join after router_projection.
    assert _has_dep_path(adj, starts[0], router_h)
    assert _has_dep_path(adj, router_h, joins[0])
    # Both engram forks must strictly precede _run_ffn_gathered and join after it.
    assert _has_dep_path(adj, starts[1], ffn_h)
    assert _has_dep_path(adj, starts[2], ffn_h)
    assert _has_dep_path(adj, ffn_h, joins[1])
    assert _has_dep_path(adj, ffn_h, joins[2])


def test_qwen38_row_shard_dma_actual_caller_prologue_and_ffn1_shared_ordered(monkeypatch):
    """Trace real qwen38 PreparedDecoder._run_row_shard_dma across Layer 0, Layer 1 prologue, and a4_routes FFN."""
    from hyperflare_recipes.recipes.qwen38 import decoder as qwen38_decoder

    h, s_tok, hidden = 2, 2, 16
    dec = object.__new__(qwen38_decoder.PreparedDecoder)
    dec.weights = SimpleNamespace(steering=None)
    dec.half_tokens = h
    dec.tokens = 2 * h
    dec.shard_tokens = s_tok
    dec.shard_rows_a = torch.arange(0, s_tok, dtype=torch.int64)
    dec.shard_rows_b = torch.arange(h, h + s_tok, dtype=torch.int64)
    dec.shard_offset_a = torch.tensor([0], dtype=torch.int64)
    dec.shard_offset_b = torch.tensor([h], dtype=torch.int64)
    dec.context_layers = ()
    dec.capture_mixed_input = False
    dec.sample = False
    dec._single_row_final_mixer = False
    dec.last_layer_single_row_tail = False
    dec.final_res_gather_a = None
    dec.final_res_gather_b = None
    dec.final_row_reduce = None
    dec.row_shard_att_pack = [SimpleNamespace(mode="bf16"), SimpleNamespace(mode="bf16")]
    dec.row_shard_ffn_pack = ["bf16", "a4_routes"]

    monkeypatch.setattr(qwen38_decoder, "_split_prefill_metadata", lambda gdn, qsa, half: (gdn, gdn, qsa, qsa))
    monkeypatch.setattr(dec, "_unpack_att_full", lambda idx, gathered: (None, None))
    monkeypatch.setattr(dec, "_capture_mixed_att_shard", lambda *a, **kw: None)
    monkeypatch.setattr(dec, "_finish_sharded_context_capture", lambda *a, **kw: None)

    def _alloc(x):
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)

    class _StubHC:
        def __init__(self, *, tag_combine_a=False):
            self.tag_combine_a = tag_combine_a
            self.combine_calls = 0

        def mix_runtime(self, res, norm):
            out = _alloc(res)
            _main_rw(res, out)
            return out, res

        def combine_norm_runtime(self, res, block, inj):
            out = _alloc(res)
            norm = _alloc(res)
            _main_rw2(res, block, out)
            _main_rw(out, norm)
            return out, norm

        def combine_runtime(self, res, block, inj):
            out = _alloc(res)
            if self.tag_combine_a and self.combine_calls == 0:
                _combine_a_stub(res, block, out)
            else:
                _main_rw2(res, block, out)
            self.combine_calls += 1
            return out

    class _StubGDN0:
        def __call__(self, x, metadata=None):
            out = _alloc(x)
            _main_rw(x, out)
            return out

    class _StubGDN1:
        sharded = None

        def project_input_runtime(self, x, input_encoded_bases=None, precomputed_ba=None):
            p0 = _alloc(x)
            _main_rw(x, p0)
            return (p0, p0, p0, p0, p0, p0)

        def finish_sequence_runtime(self, a, b, c, d, qkvz=None, ba=None, metadata=None):
            out = _alloc(a)
            _main_rw(a, out)
            return out

    class _StubMoE0:
        def __call__(self, x, *, num_valid_tokens=None):
            out = _alloc(x)
            _main_rw(x, out)
            return out

    class _StubMoE1:
        _packed_router_gate = False

        def route_shard_runtime(self, x, include_shared_gate=False, *, num_valid_tokens=None):
            ids = torch.empty((x.shape[0], 2), dtype=torch.int32)
            w = torch.empty((x.shape[0], 2), dtype=torch.bfloat16)
            _main_rw(x, ids)
            return ids, w, None

        def a4_quant_shard_runtime(self, x):
            q = _alloc(x)
            sf = _alloc(x)
            _main_rw(x, q)
            return q, sf

        def local_shared_runtime(self, x, gate=None):
            out = _alloc(x)
            _local_shared_b_stub(x, out)
            return out

    def _stub_prepare_layer_ffn_shard(layer_index, moe, mixed_shard, *, num_valid_tokens=None):
        if layer_index == 1:
            send = _alloc(mixed_shard)
            _main_rw(mixed_shard, send)
            return send, (mixed_shard, None)
        send = _alloc(mixed_shard)
        _main_rw(mixed_shard, send)
        return send, None

    def _stub_mix_att_shard(layer_index, res_sh, norm_sh):
        out = _alloc(res_sh)
        if layer_index == 1 and norm_sh is None:
            _mix_att_b_stub(res_sh, out)
        else:
            _main_rw(res_sh, out)
        return out, res_sh, out

    def _stub_run_layer_ffn_gathered(layer_index, moe, packed_full):
        out = torch.empty((h, hidden), dtype=torch.bfloat16)
        _main_rw(packed_full, out)
        return out

    monkeypatch.setattr(dec, "_prepare_layer_ffn_shard", _stub_prepare_layer_ffn_shard)
    monkeypatch.setattr(dec, "_mix_att_shard", _stub_mix_att_shard)
    monkeypatch.setattr(dec, "_run_layer_ffn_gathered", _stub_run_layer_ffn_gathered)

    dec.ple = SimpleNamespace(
        add_to_residual=lambda res, ple, parts=None: (
            (lambda out: (_main_rw(res, out), out)[1])(torch.empty_like(res)),
            None,
        )
    )
    dec.layers = [
        (_StubHC(), _StubGDN0(), _StubHC(), _StubMoE0()),
        (_StubHC(), _StubGDN1(), _StubHC(tag_combine_a=True), _StubMoE1()),
    ]
    dec.pipelined_reductions = [
        (
            _make_concurrent_all_reduce(has_send_buffer=True, shape=(h, hidden), handle=910),
            _make_concurrent_all_reduce(has_send_buffer=True, shape=(h, hidden), handle=911),
            _make_concurrent_all_reduce(has_send_buffer=True, shape=(h, hidden), handle=912),
            _make_concurrent_all_reduce(has_send_buffer=True, shape=(h, hidden), handle=913),
        ),
        (
            _make_concurrent_gather_shards(has_send_buffer=True, shape=(h, hidden), handle=920),  # cr_ag_0_1
            _make_concurrent_gather_shards(has_send_buffer=True, shape=(h, hidden), handle=921),  # cr_ag_1
            _make_concurrent_reduce_scatter(has_send_buffer=True, shape=(s_tok, hidden), handle=922),  # cr_att_0
            _make_concurrent_reduce_scatter(has_send_buffer=True, shape=(s_tok, hidden), handle=923),  # cr_att_1
            _make_concurrent_gather_shards(has_send_buffer=True, shape=(h, hidden), handle=924),  # cr_ffn_0
            _make_concurrent_gather_shards(has_send_buffer=True, shape=(h, hidden), handle=925),  # cr_ffn_1
            _make_concurrent_reduce_scatter(has_send_buffer=True, shape=(s_tok, hidden), handle=926),  # cr_mlp_0
            _make_concurrent_reduce_scatter(has_send_buffer=True, shape=(s_tok, hidden), handle=927),  # cr_mlp_1
        ),
    ]

    residual = torch.zeros((2 * h, hidden), dtype=torch.bfloat16)
    runtime = SimpleNamespace(
        gdn=SimpleNamespace(num_tokens=torch.tensor([2 * h], dtype=torch.int32)),
        qsa=None,
        ple=None,
    )

    def forward():
        out_res, _ = dec._run_row_shard_dma(runtime, residual, None)
        return out_res.sum()

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops

    # Layer 0: all 4 AllReduce forks must be followed by an order_barrier before their joins.
    ar_starts = _indices(names, "flare::start_all_reduce")
    ar_joins = _indices(names, "flare::join_all_reduce")
    barriers = _indices(names, "flare::order_barrier")
    assert len(ar_starts) == 4
    assert len(ar_joins) == 4
    for s, j in zip(ar_starts, ar_joins, strict=True):
        assert any(_has_dep_path(adj, s, b) and _has_dep_path(adj, b, j) for b in barriers)

    # Layer 1 prologue cr_ag_0_1 (first gather_shards start) must strictly precede _mix_att_shard(1, res_b, None).
    gs_starts = _indices(names, "flare::start_gather_shards")
    mix_att_b_calls = _indices(names, "flare::test_anchor_mix_att_b")
    assert len(gs_starts) == 4  # cr_ag_0_1, cr_ag_1, cr_ffn_0, cr_ffn_1
    assert len(mix_att_b_calls) == 2  # half-A then half-B
    assert _has_dep_path(adj, gs_starts[0], mix_att_b_calls[1])

    # Layer 1 cr_ffn_1 (last gather_shards start) must strictly precede BOTH combine_runtime(mlp_a) AND local_shared_runtime(shared_src_b).
    combine_a_h = names.index("flare::test_anchor_combine_a")
    local_shared_calls = _indices(names, "flare::test_anchor_local_shared_b")
    assert len(local_shared_calls) == 2  # shared_a_sh then shared_b_sh
    assert _has_dep_path(adj, gs_starts[3], combine_a_h)
    assert _has_dep_path(adj, gs_starts[3], local_shared_calls[1])


@pytest.mark.parametrize("mode", ["overlap_context", "overlap_context_main"])
def test_parallel_draft_actual_caller_anchors_dspark_context_before_target_run(monkeypatch, mode):
    """Trace real SpeculativeStep.verify dispatch into PreparedContext.start_prepare / start_prepare_main."""
    from hyperflare_recipes.components import parallel_draft

    ctx = _make_dspark_context()
    ctx.gather = lambda x: x
    ctx.context_projection = lambda x: x
    ctx.norm = lambda x: x
    ctx.norm.weight = torch.zeros((4,), dtype=torch.float32)
    ctx.norm.eps = 1e-6
    ctx.norm.zero_centered = False
    ctx._commit_kv = lambda kv, positions, slots: None

    b, w = 1, 2
    logits = torch.zeros((b * w, 8), dtype=torch.bfloat16)
    hidden = torch.zeros((b * w, 4), dtype=torch.bfloat16)
    aux = torch.zeros((b * w, 4), dtype=torch.bfloat16)

    step = object.__new__(parallel_draft.PreparedParallelDraftRound)
    step.batch = b
    step.width = w
    step.target_token_capacity = b * w
    step.vocabulary_parallel = True
    step.use_compact_target_logits = True
    step.target_mass_shape = (b, w)
    step.sparse_verification = False
    step.overlap_context = mode == "overlap_context"
    step.overlap_context_main = mode == "overlap_context_main"
    step.context = ctx
    step.draft = None
    step.decoder = lambda metadata, **kw: (hidden, logits, aux, None)
    step.decoder.commit = lambda counts, records, metadata: None
    step.owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros((b,), dtype=torch.int32),
            query_lengths=torch.full((b,), w, dtype=torch.int32),
            request_state_rows=torch.zeros((1, 1), dtype=torch.int32),
            page_tables=torch.zeros((1, 4), dtype=torch.int32),
            live_rows=torch.tensor([b], dtype=torch.int32),
        ),
        requests=SimpleNamespace(capacity=1),
        pool=SimpleNamespace(last_hidden=torch.zeros((1, 4), dtype=torch.bfloat16)),
        weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": 4})),
        completion=None,
    )

    def _target_run(lg, drafts, **kw):
        probs = torch.empty(lg.shape, dtype=lg.dtype, device=lg.device)
        _main_rw(lg, probs)
        return probs, torch.ones((b, w), dtype=torch.bool), None

    def _verify_run(draft_p, drafts, target_p, d_valid, t_valid, **kw):
        counts = torch.empty((b,), dtype=torch.int32)
        _main_rw(target_p, counts)
        return SimpleNamespace(counts=counts, valid=torch.ones((b,), dtype=torch.bool))

    def _commit_run(lg, *, acceptance, inputs, **kw):
        return SimpleNamespace(emitted_count=acceptance.counts)

    step.operations = (
        SimpleNamespace(run=_target_run),
        None,
        SimpleNamespace(run=_verify_run),
        _commit_run,
    )

    monkeypatch.setattr(
        parallel_draft.Metadata,
        "pack",
        staticmethod(
            lambda *a, **kw: SimpleNamespace(
                positions=torch.arange(b * w, dtype=torch.int64),
                starts=torch.zeros((1,), dtype=torch.int64),
                requests=torch.zeros((b * w,), dtype=torch.int64),
                state_rows=torch.zeros((1,), dtype=torch.int64),
                sample_indices=torch.arange(b * w, dtype=torch.int64),
                lengths=torch.full((b,), w, dtype=torch.int32),
            )
        ),
    )
    monkeypatch.setattr(parallel_draft, "save_hidden", lambda h_sel, dst, sr, mask: _main_rw(h_sel, dst))

    proposal = SimpleNamespace(
        active=torch.ones((b,), dtype=torch.bool),
        before=torch.zeros((b,), dtype=torch.int32),
        candidates=torch.zeros((b, w), dtype=torch.int32),
        drafts=torch.zeros((b, w), dtype=torch.int32),
        valid=torch.ones((b, w), dtype=torch.bool),
        tile_masses=torch.ones((b, w), dtype=torch.float32),
        rotary_offsets=torch.zeros((b,), dtype=torch.int32),
        early_embed_prefetched=False,
        limits=None,
    )

    def forward():
        _, acc, _ = step.verify(probabilities=torch.ones((b, w), dtype=torch.float32), proposal=proposal)
        return acc.counts.sum() + step.owner.pool.last_hidden.sum()

    start_op = "flare::start_dspark_context" if mode == "overlap_context" else "flare::start_dspark_main_proj"
    join_op = "flare::join_dspark_context" if mode == "overlap_context" else "flare::join_dspark_main_proj"

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    start_h = names.index(start_op)
    target_h = names.index("flare::test_anchor_main_rw")
    join_h = names.index(join_op)
    assert _has_dep_path(adj, start_h, target_h)
    assert _has_dep_path(adj, target_h, join_h)


def test_mixed_dtype_view_anchor_snapshot_regression_guard():
    """Verify differently typed temporary views stay snapshot-free for custom ops and catch live ATen reads."""
    cr = _make_concurrent_gather_shards(shape=(8, 16), handle=950)
    raw_u8 = torch.zeros((4, 32), dtype=torch.uint8)

    def _run(*, live_aten_read: bool):
        def forward():
            bf16_view = raw_u8.view(torch.bfloat16)
            aux_src = torch.empty((4, 16), dtype=torch.bfloat16)
            _main_rw(bf16_view, aux_src)
            stale_aten = bf16_view + 1.0 if live_aten_read else None
            p = cr.start(aux_src, clone=False, anchors=(bf16_view,))
            main_out = torch.empty((4, 16), dtype=torch.bfloat16)
            _main_rw(bf16_view, main_out)
            gathered = cr.finish(p, main_out)
            total = gathered.sum() + main_out.sum()
            if stale_aten is not None:
                total = total + stale_aten.sum()
            return total

        return _trace_storage_dag(forward)

    lowered_ok, names_ok, adj_ok = _run(live_aten_read=False)
    assert "flare::snapshot" not in lowered_ok
    mains = _indices(names_ok, "flare::test_anchor_main_rw")
    assert _has_dep_path(adj_ok, names_ok.index("flare::start_gather_shards"), mains[1])
    assert _has_dep_path(adj_ok, mains[1], names_ok.index("flare::join_gather_shards"))

    # Regression guard: a live fresh ATen read of the differently typed view triggers flare::snapshot.
    lowered_bad, _, _ = _run(live_aten_read=True)
    assert "flare::snapshot" in lowered_bad


def test_deepseek41_nonpacked_ffn_gather_chain_orders_both_vals_and_meta():
    """Verify non-packed _start_ffn_gather (p_vals -> p_meta -> anchors) transitively orders both forks."""
    cr_vals = _make_concurrent_gather_shards(shape=(8, 8), handle=961)
    cr_meta = _make_concurrent_gather_shards(shape=(8, 4), handle=962)
    vals_sh = torch.zeros((4, 8), dtype=torch.bfloat16)
    meta_sh = torch.zeros((4, 4), dtype=torch.bfloat16)
    dep = torch.zeros((4, 8), dtype=torch.bfloat16)

    def _run(use_anchor: bool):
        def forward():
            p_vals = cr_vals.start(vals_sh, dependencies=(dep,), clone=False)
            p_meta = cr_meta.start(
                meta_sh,
                dependencies=(p_vals.output,),
                clone=False,
                anchors=(dep,) if use_anchor else (),
            )
            main_out = torch.empty((4, 8), dtype=torch.bfloat16)
            _main_rw(dep, main_out)
            vals_full = cr_vals.finish(p_vals, main_out)
            meta_full = cr_meta.finish(p_meta, vals_full)
            return vals_full.sum() + meta_full.sum() + main_out.sum()

        return _trace_storage_dag(forward)

    lowered_ops, names, adj = _run(True)
    assert "flare::snapshot" not in lowered_ops
    starts = _indices(names, "flare::start_gather_shards")
    joins = _indices(names, "flare::join_gather_shards")
    main_h = names.index("flare::test_anchor_main_rw")
    assert len(starts) == 2
    assert _has_dep_path(adj, starts[0], main_h)  # p_vals transitively ordered via p_meta
    assert _has_dep_path(adj, starts[1], main_h)  # p_meta directly ordered
    assert _has_dep_path(adj, main_h, joins[0])
    assert _has_dep_path(adj, main_h, joins[1])

    _, names_no, adj_no = _run(False)
    main_h_no = names_no.index("flare::test_anchor_main_rw")
    for sh in _indices(names_no, "flare::start_gather_shards"):
        assert not _has_dep_path(adj_no, sh, main_h_no)


def test_kimi31_prepared_dsa_query_overlap_anchors_all_gather_before_indexer_project(monkeypatch):
    """Trace real kimi31 PreparedDSA._run with query_overlap and verify DAG ordering + zero snapshot."""
    from hyperflare_recipes.recipes.kimi31 import attention as kimi31_attention

    op = object.__new__(kimi31_attention.PreparedDSA)
    op.mode = "decode"
    op.heads = 1
    op.cache = torch.zeros((4, kimi31_attention.RECORD_BYTES), dtype=torch.float8_e4m3fn)
    op.history = None
    op.reuse_records = False

    query_norm_buf = torch.zeros((1, 8), dtype=torch.bfloat16)
    absorbed_buf = torch.zeros((1, 1, kimi31_attention.RECORD_BYTES), dtype=torch.bfloat16)
    latent_buf = torch.zeros((1, kimi31_attention.RECORD_BYTES), dtype=torch.float8_e4m3fn)
    gate_buf = torch.zeros((1, 8), dtype=torch.bfloat16)
    projected_out = kimi31_attention.MLAProjectionOutput(
        absorbed=absorbed_buf,
        rope=None,
        latent=latent_buf,
        query_norm=query_norm_buf,
        gate=gate_buf,
    )
    op.project = lambda source, metadata, skip_tail_copy=False: projected_out
    op.shards = SimpleNamespace(token_slots=lambda pos, tbl: pos, world=2)

    # Mock write_records and quantize as custom-op / non-ATen-read steps.
    monkeypatch.setattr(kimi31_attention, "write_records", lambda latent, slots, cache: None)
    monkeypatch.setattr(kimi31_attention, "selection_slots", lambda *args, **kwargs: None)

    q_out_buf = torch.empty((1, 8), dtype=torch.bfloat16)
    w_out_buf = torch.empty((1, 8), dtype=torch.bfloat16)

    def _indexer_project(source, q_norm, metadata, **kwargs):
        _main_rw(q_norm, q_out_buf)
        _main_rw(source, w_out_buf)
        return q_out_buf, w_out_buf

    op.indexer = SimpleNamespace(
        sharded=None,
        bounds=[(0, 1)],
        project=_indexer_project,
    )

    ag = _make_concurrent_all_gather(shape=(1, 2 * kimi31_attention.RECORD_BYTES), handle=971)
    ag.gather.output_layout = ((1, 2 * kimi31_attention.RECORD_BYTES), (2 * kimi31_attention.RECORD_BYTES, 1), torch.float8_e4m3fn)
    op.query_overlap = ag

    packed_buf = torch.zeros((1, 8), dtype=torch.bfloat16)

    class _FakeSelector:
        def prepare_local_result(self, q, w, positions, tables, **kwargs):
            _main_rw(q, packed_buf)
            return (packed_buf, None, None, None, None, None)

        def exchange_result(self, packed, positions, dependencies=()):
            return packed, packed

    def _fake_attend(gathered_q, **kwargs):
        return torch.zeros((1, 1, 512), dtype=torch.bfloat16), torch.zeros((1, 1), dtype=torch.float32)

    op.parts = {
        1: dict(
            selector=_FakeSelector(),
            local_slots=None,
            attention=_fake_attend,
            combine=lambda partial, lse: partial,
            starts=None,
        )
    }
    op.finish = lambda attended, projected: attended.sum() + projected.gate.sum()

    source = torch.zeros((1, 8), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        positions=torch.zeros((1,), dtype=torch.int32),
        token_page_table=torch.zeros((1, 1), dtype=torch.int32),
    )

    def forward():
        res = op._run(source, metadata, observe_selection=False)
        return res.output

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    start_ag = names.index("flare::start_all_gather")
    join_ag = names.index("flare::join_all_gather")
    main_calls = _indices(names, "flare::test_anchor_main_rw")
    assert len(main_calls) == 3
    # start_all_gather must precede indexer.project (both query_norm and source reads)
    # and prepare_local_result, all of which precede join_all_gather.
    assert _has_dep_path(adj, start_ag, main_calls[0])
    assert _has_dep_path(adj, start_ag, main_calls[1])
    assert _has_dep_path(adj, main_calls[0], main_calls[2])
    assert _has_dep_path(adj, main_calls[2], join_ag)


def test_deepseek41_split_mhc_preencoded_mxfp8_anchors_sinkhorn_without_normalized_readers(monkeypatch):
    """Verify deepseek41/decoder.py:2504 anchors pre-encoded MXFP8 tensors when normalized has no readers."""
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

    def _make_hc():
        hc = object.__new__(mhc_overlap.SplitLaggedMHC)
        hc.partials_shape = (2, 16)
        hc.weights = SimpleNamespace(
            fn=torch.zeros((24, 16), dtype=torch.bfloat16),
            scale=torch.zeros((3,), dtype=torch.float32),
            base=torch.zeros((24,), dtype=torch.float32),
        )
        hc.rms_eps = 1e-6
        hc.hc_eps = 1e-6
        hc.sinkhorn_iters = 5
        hc.stream_handle = 51
        return hc

    residual = torch.zeros((2, 4, 4), dtype=torch.bfloat16)
    normalized = torch.zeros((2, 32), dtype=torch.bfloat16)
    prequant_v = torch.zeros((2, 32), dtype=torch.uint8)
    prequant_s = torch.zeros((2, 1), dtype=torch.uint8)
    smma_out = torch.empty((2, 1), dtype=torch.uint8)
    qkv_out = torch.empty((2, 32), dtype=torch.bfloat16)

    monkeypatch.setattr(
        ds41_decoder,
        "pack_mxfp8_scale_mma",
        lambda s, hidden: (_main_rw(s, smma_out), smma_out)[1],
    )

    # 1. Direct real PreparedLayer.__call__ call-site verification (deepseek41/decoder.py:2504):
    #    ensure pre-encoded MXFP8 path forwards anchors=(attn_prequant_v, attn_prequant_s)
    #    into SplitLaggedMHC.start_sinkhorn and orders start_mhc_fn_sinkhorn before pack_mxfp8_scale_mma / qkv_a
    #    even when normalized has ZERO downstream readers.
    layer = object.__new__(ds41_decoder.PreparedLayer)
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.pipelined_ffn = None
    layer.pipelined_ffn_hc = False
    layer.split_mhc = True
    layer.has_image_mask = False
    layer.steering = None
    layer.engram = None
    layer.ffn_fused_mhc = object()
    layer.attn_fused_mhc = None
    hc = _make_hc()
    hc.post_y_norm = lambda *args, pre_mix=None: (residual, normalized, prequant_v, prequant_s)
    layer.attention_hc = hc

    def _fake_attention(norm_arg, metadata, selection, **kwargs):
        encoded_v, _srows, encoded_smma = kwargs["qkv_encoded_bases"]
        # Mirrors QuantizedProjection.__call__ with encoded_bases: never reads norm_arg.
        _main_rw(encoded_v, qkv_out)
        _main_rw(encoded_smma, qkv_out)
        return qkv_out, None, selection

    layer.attention = _fake_attention
    layer.attention_reduce = lambda x, **kwargs: x
    layer.ffn_hc = None
    layer.ffn_reduce = None
    layer.ffn = None

    # Stop right after finish_sinkhorn (line ~2640) by intercepting ffn_fused_mhc / post-attention path:
    # We test both the real SplitLaggedMHC.start_sinkhorn DAG AND verify PreparedLayer calls start_sinkhorn
    # with anchors=(prequant_v, prequant_s).
    captured_anchors = []
    orig_start = hc.start_sinkhorn

    def _spy_start(res_arg, trig_arg, trig2_arg=None, *, anchors=()):
        captured_anchors.append(anchors)
        raise StopIteration

    hc.start_sinkhorn = _spy_start

    def _stop_after_attention(x, *args, **kwargs):
        raise StopIteration(x)

    layer.attention_reduce = _stop_after_attention

    try:
        layer(
            (torch.zeros((2, 32), dtype=torch.bfloat16),),
            torch.zeros((2, 4), dtype=torch.bfloat16),
            SimpleNamespace(),
            None,
            None,
        )
    except StopIteration:
        pass
    assert captured_anchors == [(prequant_v, prequant_s)]

    # Restore real start_sinkhorn and trace full lowered-storage DAG with and without prequant anchors.
    hc2 = _make_hc()

    def _run(pass_prequant_anchors: bool):
        def forward():
            anchors = (prequant_v, prequant_s) if pass_prequant_anchors else ()
            pending = hc2.start_sinkhorn(residual, normalized, anchors=anchors)
            qkv_smma = ds41_decoder.pack_mxfp8_scale_mma(prequant_s, 32)
            _main_rw(prequant_v.view(torch.float8_e4m3fn), qkv_out)
            _main_rw(qkv_smma, qkv_out)
            post, comb, pre_out = hc2.finish_sinkhorn(pending, qkv_out)
            return post.sum() + comb.sum() + pre_out.sum() + qkv_out.sum()

        return _trace_storage_dag(forward)

    lowered_ok, names_ok, adj_ok = _run(True)
    assert "flare::snapshot" not in lowered_ok
    start_s = names_ok.index("flare::start_mhc_fn_sinkhorn")
    join_s = names_ok.index("flare::join_mhc_fn_sinkhorn")
    mains_ok = _indices(names_ok, "flare::test_anchor_main_rw")
    assert len(mains_ok) == 3
    assert _has_dep_path(adj_ok, start_s, mains_ok[0])  # pack_mxfp8_scale_mma(prequant_s)
    assert _has_dep_path(adj_ok, start_s, mains_ok[1])  # qkv_a(prequant_v)
    assert _has_dep_path(adj_ok, mains_ok[2], join_s)

    _, names_bad, adj_bad = _run(False)
    start_bad = names_bad.index("flare::start_mhc_fn_sinkhorn")
    mains_bad = _indices(names_bad, "flare::test_anchor_main_rw")
    assert not _has_dep_path(adj_bad, start_bad, mains_bad[0])
    assert not _has_dep_path(adj_bad, start_bad, mains_bad[1])
