# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU lowered-storage dependency-graph tests for dual-stream overlap barriers."""

from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import collectives, compressor_overlap, expert_overlap, projection_overlap
from hyperflare_recipes.recipes.deepseek4 import attention as ds4_attn
from hyperflare_recipes.recipes.deepseek41 import attention as ds41_attn
from hyperflare_recipes.recipes.glm53 import mla as glm_mla
from hyperflare_recipes.recipes.glm53 import moe as glm_moe
from ignition.preparation.compilation import _lower_storage


# Module-scoped test custom ops (safe across repeated test invocations in one process).
@torch.library.custom_op("flare::test_dep_read_write", mutates_args=("out",))
def _dep_read_write(inp: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_dep_read_write.register_fake
def _fake_dep_read_write(inp, out):
    pass



@torch.library.custom_op("flare::test_mla_rms_stub", mutates_args=("out",))
def _mla_rms_stub(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_mla_rms_stub.register_fake
def _fake_mla_rms_stub(x, w, out):
    pass


@torch.library.custom_op("flare::test_mla_writer_stub", mutates_args=("cache",))
def _mla_writer_stub(latent: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor) -> None:
    pass


@_mla_writer_stub.register_fake
def _fake_mla_writer_stub(latent, slots, cache):
    pass


@torch.library.custom_op("flare::test_mla_indexer_stub", mutates_args=("physical", "selected_lengths"))
def _mla_indexer_stub(
    source: torch.Tensor,
    query_residual: torch.Tensor,
    key_in: torch.Tensor,
    weight_in: torch.Tensor,
    physical: torch.Tensor,
    selected_lengths: torch.Tensor,
) -> None:
    pass


@_mla_indexer_stub.register_fake
def _fake_mla_indexer_stub(source, query_residual, key_in, weight_in, physical, selected_lengths):
    pass


@torch.library.custom_op("flare::test_moe_router_stub", mutates_args=("ids", "weights"))
def _moe_router_stub(logits: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> None:
    pass


@_moe_router_stub.register_fake
def _fake_moe_router_stub(logits, ids, weights):
    pass


@torch.library.custom_op("flare::test_moe_experts_stub", mutates_args=("out",))
def _moe_experts_stub(source: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_moe_experts_stub.register_fake
def _fake_moe_experts_stub(source, ids, weights, out):
    pass


@torch.library.custom_op("flare::test_attn_qkv_stub", mutates_args=("out",))
def _attn_qkv_stub(source: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_attn_qkv_stub.register_fake
def _fake_attn_qkv_stub(source, out):
    pass


@torch.library.custom_op("flare::test_attn_qnorm_stub", mutates_args=("out",))
def _attn_qnorm_stub(x: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_attn_qnorm_stub.register_fake
def _fake_attn_qnorm_stub(x, out):
    pass


@torch.library.custom_op("flare::test_attn_kvnorm_stub", mutates_args=("out",))
def _attn_kvnorm_stub(x: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_attn_kvnorm_stub.register_fake
def _fake_attn_kvnorm_stub(x, out):
    pass


@torch.library.custom_op("flare::test_attn_writer_stub", mutates_args=("cache",))
def _attn_writer_stub(values: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor) -> None:
    pass


@_attn_writer_stub.register_fake
def _fake_attn_writer_stub(values, slots, cache):
    pass


@torch.library.custom_op("flare::test_attn_qb_stub", mutates_args=("out",))
def _attn_qb_stub(query_low: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_attn_qb_stub.register_fake
def _fake_attn_qb_stub(query_low, out):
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
    """Trace fn with make_fx + _lower_storage and build the true storage-dependency DAG."""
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
    for node in module.graph.nodes:
        if node.op == "call_function" and node.target is torch.ops.flare.storage_call.default:
            reads = {_storage_root(x) for x in node.args[0] if isinstance(x, torch.fx.Node)}
            writes = {_storage_root(x) for x in node.args[1] if isinstance(x, torch.fx.Node)}
            handle = int(node.args[2])
            storage_nodes.append((handle, reads, writes))

    # Build directed dependency edges (RAW / WAW / WAR on shared storage roots).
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
    """Whether dst_handle is transitively constrained to execute after src_handle in the storage DAG."""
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


def _make_shared_expert(defer_launch: bool, functional: bool):
    owner = object.__new__(expert_overlap.ConcurrentSharedExpert)
    owner.weights = [torch.zeros((8, 4), dtype=torch.bfloat16), torch.zeros((4, 4), dtype=torch.bfloat16)]
    owner.scales = [None, None]
    owner.gains = [None, None]
    owner.activation_scales = [None, None]
    owner.scale_kinds = [0, 0]
    owner.plans = [1, 2, 3]
    owner.activation = "swiglu"
    owner.limit = float("inf")
    owner.round_silu = True
    owner.stream_handle = 17
    owner.launch_order = int(defer_launch)
    owner.encoding_offsets = [0, 0, 0]
    owner.quantizers = [0, 0]
    owner.fused_down_layout = None
    if functional:
        owner.outputs = None
        owner.output_layouts = (
            ((2, 8), (8, 1), torch.bfloat16),
            ((2, 4), (4, 1), torch.bfloat16),
            ((2, 4), (4, 1), torch.bfloat16),
        )
        owner.workspace_nbytes = 16
        owner.encoded_layouts = []
    else:
        owner.outputs = [
            torch.zeros((2, 8), dtype=torch.bfloat16),
            torch.zeros((2, 4), dtype=torch.bfloat16),
            torch.zeros((2, 4), dtype=torch.bfloat16),
        ]
        owner.workspace = torch.zeros(16, dtype=torch.uint8)
        owner.bound_encoded = []
        owner.mlp = SimpleNamespace(down_projection=SimpleNamespace(output=owner.outputs[2]))
    return owner


@pytest.mark.parametrize("defer_launch", [False, True])
@pytest.mark.parametrize("functional", [True, False])
def test_concurrent_shared_expert_dependency_path_and_negative_control(monkeypatch, defer_launch, functional):
    owner = _make_shared_expert(defer_launch, functional)
    source = torch.zeros((2, 4), dtype=torch.bfloat16)
    routed = torch.zeros((2, 4), dtype=torch.bfloat16)

    def forward():
        pending = owner.start(source)
        _dep_read_write(source, routed)
        out = owner.finish(pending if functional else source, routed)
        return out + routed

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    start_h = names.index("flare::start_shared_expert")
    main_h = names.index("flare::test_dep_read_write")
    join_h = names.index("flare::join_shared_expert")
    assert _has_dep_path(adj, start_h, main_h)
    assert _has_dep_path(adj, main_h, join_h)

    # Negative control: without order_barrier, the DAG has NO path from start to main-stream work.
    monkeypatch.setattr(expert_overlap, "order_barrier", lambda anchor, deps: None)
    _, names_no, adj_no = _trace_storage_dag(forward)
    assert not _has_dep_path(
        adj_no,
        names_no.index("flare::start_shared_expert"),
        names_no.index("flare::test_dep_read_write"),
    )

    # Negative control: anchoring an unrelated same-shaped tensor also leaves start unordered vs main.
    decoy = torch.zeros_like(source)
    monkeypatch.setattr(expert_overlap, "order_barrier", lambda anchor, deps: collectives.order_barrier(decoy, deps))
    _, names_decoy, adj_decoy = _trace_storage_dag(forward)
    assert not _has_dep_path(
        adj_decoy,
        names_decoy.index("flare::start_shared_expert"),
        names_decoy.index("flare::test_dep_read_write"),
    )


def test_glm53_moe_functional_call_anchors_router_logits(monkeypatch):
    moe = object.__new__(glm_moe.PreparedGlmMoe)
    source = torch.zeros((2, 4), dtype=torch.bfloat16)
    moe.concurrent_shared = _make_shared_expert(defer_launch=True, functional=True)
    moe.shared = None

    def _router_proj(x):
        out = torch.empty((2, 4), dtype=torch.bfloat16)
        _dep_read_write(x, out)
        return out

    def _routing(logits, **kw):
        ids = torch.empty((2, 2), dtype=torch.int32)
        weights = torch.empty((2, 2), dtype=torch.bfloat16)
        _moe_router_stub(logits, ids, weights)
        return SimpleNamespace(ids=ids, weights=weights)

    def _experts(x, ids, weights, **kw):
        out = torch.empty((2, 4), dtype=torch.bfloat16)
        _moe_experts_stub(x, ids, weights, out)
        return out

    moe.router_projection = _router_proj
    moe.routing = _routing
    moe.experts = _experts

    def forward():
        return moe(source)

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    router_proj_h = names.index("flare::test_dep_read_write")
    start_h = names.index("flare::start_shared_expert")
    router_h = names.index("flare::test_moe_router_stub")
    experts_h = names.index("flare::test_moe_experts_stub")
    join_h = names.index("flare::join_shared_expert")
    assert _has_dep_path(adj, router_proj_h, start_h)
    assert _has_dep_path(adj, start_h, router_h)
    assert _has_dep_path(adj, start_h, experts_h)
    assert _has_dep_path(adj, experts_h, join_h)

    # Negative control: dropping anchors=(logits,) leaves start unordered vs router_proj and routing(logits).
    orig_start = moe.concurrent_shared.start
    monkeypatch.setattr(moe.concurrent_shared, "start", lambda s, *, anchors=(): orig_start(s))
    _, names_no_logits, adj_no_logits = _trace_storage_dag(forward)
    assert not _has_dep_path(
        adj_no_logits,
        names_no_logits.index("flare::test_dep_read_write"),
        names_no_logits.index("flare::start_shared_expert"),
    )
    assert not _has_dep_path(
        adj_no_logits,
        names_no_logits.index("flare::start_shared_expert"),
        names_no_logits.index("flare::test_moe_router_stub"),
    )


def test_bound_shared_expert_helper_anchors_extra_tensor():
    shared = _make_shared_expert(defer_launch=True, functional=False)
    source = torch.zeros((2, 4), dtype=torch.bfloat16)
    logits = torch.zeros((2, 4), dtype=torch.bfloat16)

    def _run(use_anchor: bool):
        def forward():
            shared.start(source, anchors=(logits,) if use_anchor else ())
            ids = torch.empty((2, 2), dtype=torch.int32)
            weights = torch.empty((2, 2), dtype=torch.bfloat16)
            _moe_router_stub(logits, ids, weights)
            routed = torch.empty((2, 4), dtype=torch.bfloat16)
            _moe_experts_stub(source, ids, weights, routed)
            return shared.finish(source, routed)

        return _trace_storage_dag(forward)

    lowered_ops, names, adj = _run(True)
    assert "flare::snapshot" not in lowered_ops
    assert _has_dep_path(adj, names.index("flare::start_shared_expert"), names.index("flare::test_moe_router_stub"))
    assert _has_dep_path(adj, names.index("flare::start_shared_expert"), names.index("flare::test_moe_experts_stub"))
    assert _has_dep_path(adj, names.index("flare::test_moe_experts_stub"), names.index("flare::join_shared_expert"))

    _, names_no, adj_no = _run(False)
    assert not _has_dep_path(
        adj_no, names_no.index("flare::start_shared_expert"), names_no.index("flare::test_moe_router_stub")
    )
    assert _has_dep_path(
        adj_no, names_no.index("flare::start_shared_expert"), names_no.index("flare::test_moe_experts_stub")
    )


@pytest.mark.parametrize(
    "mode",
    [
        "plain_functional",
        "plain_bound",
        "encoded_functional",
        "encoded_bound",
        "preencoded_functional",
        "preencoded_bound",
    ],
)
def test_concurrent_projection_chain_dependency_path_all_modes(mode):
    chain = object.__new__(projection_overlap.ConcurrentProjectionChain)
    chain.stream_handle = 23
    chain.return_all = False
    source = torch.zeros((2, 4), dtype=torch.bfloat16)
    dep = torch.zeros((2, 4), dtype=torch.bfloat16)
    extra_anchor = torch.zeros((2, 4), dtype=torch.bfloat16)
    extra_out = torch.zeros((2, 4), dtype=torch.bfloat16)

    bases = (
        torch.zeros((2, 4), dtype=torch.uint8),
        torch.zeros((2, 1), dtype=torch.uint8),
        torch.zeros((2, 1), dtype=torch.uint8),
    )

    if mode == "plain_functional":
        chain.projections = None
        chain.output_layouts = (((2, 4), (4, 1), torch.bfloat16),)
        chain.workspace_nbytes = 16
        chain.encoded_layouts = None
        chain.weights = [torch.zeros((4, 4), dtype=torch.bfloat16)]
        chain.scales = [None]
        chain.gains = [None]
        chain.activation_scales = [None]
        chain.scale_kinds = [0]
        chain.input_indices = [-1]
        chain.slice_starts = [0]
        chain.plans = [1]
        start_op, join_op, call_bases = "flare::start_projection_chain", "flare::join_projection_chain", None
    elif mode == "plain_bound":
        chain.projections = (object(),)
        chain.encoded_projection = None
        chain.weights = [torch.zeros((4, 4), dtype=torch.bfloat16)]
        chain.scales = [None]
        chain.gains = [None]
        chain.activation_scales = [None]
        chain.scale_kinds = [0]
        chain.input_indices = [-1]
        chain.slice_starts = [0]
        chain.outputs = [torch.zeros((2, 4), dtype=torch.bfloat16)]
        chain.workspace = torch.zeros(16, dtype=torch.uint8)
        chain.plans = [1]
        start_op, join_op, call_bases = "flare::start_projection_chain", "flare::join_projection_chain", None
    elif mode == "encoded_functional":
        chain.projections = None
        chain.output_layouts = (((2, 4), (4, 1), torch.bfloat16),)
        chain.workspace_nbytes = 16
        chain.encoded_layouts = (((2, 4), torch.uint8), ((2, 1), torch.uint8), ((2, 1), torch.uint8))
        chain.encoded_weights = (torch.zeros((4, 4), dtype=torch.uint8), torch.zeros((4, 1), dtype=torch.uint8))
        chain.quantizer_handle = 11
        chain.dense_handle = 12
        start_op, join_op, call_bases = "flare::start_encoded_projection", "flare::join_encoded_projection", None
    elif mode == "encoded_bound":
        proj = SimpleNamespace(
            parts=(torch.zeros((4, 4), dtype=torch.uint8), torch.zeros((4, 1), dtype=torch.uint8)),
            output=torch.zeros((2, 4), dtype=torch.bfloat16),
            encoded_bases=bases,
            quantizer_plan=SimpleNamespace(handle=11),
            plan=SimpleNamespace(handle=12),
        )
        chain.projections = (proj,)
        chain.encoded_projection = proj
        chain.workspace = torch.zeros(16, dtype=torch.uint8)
        start_op, join_op, call_bases = "flare::start_encoded_projection", "flare::join_encoded_projection", None
    elif mode == "preencoded_functional":
        chain.projections = None
        chain.output_layouts = (((2, 4), (4, 1), torch.bfloat16),)
        chain.workspace_nbytes = 16
        chain.encoded_layouts = (((2, 4), torch.uint8), ((2, 1), torch.uint8), ((2, 1), torch.uint8))
        chain.encoded_weights = (torch.zeros((4, 4), dtype=torch.uint8), torch.zeros((4, 1), dtype=torch.uint8))
        chain.quantizer_handle = None
        chain.dense_handle = 12
        start_op, join_op, call_bases = "flare::start_preencoded_projection", "flare::join_encoded_projection", bases
    else:
        proj = SimpleNamespace(
            parts=(torch.zeros((4, 4), dtype=torch.uint8), torch.zeros((4, 1), dtype=torch.uint8)),
            output=torch.zeros((2, 4), dtype=torch.bfloat16),
            encoded_bases=bases,
            quantizer_plan=None,
            plan=SimpleNamespace(handle=12),
        )
        chain.projections = (proj,)
        chain.encoded_projection = proj
        chain.workspace = torch.zeros(16, dtype=torch.uint8)
        start_op, join_op, call_bases = "flare::start_preencoded_projection", "flare::join_encoded_projection", None

    def _run(use_extra_anchor: bool):
        def forward():
            pending = chain.start(
                source,
                encoded_bases=call_bases,
                anchors=(extra_anchor,) if use_extra_anchor else (),
            )
            _dep_read_write(source, dep)
            _attn_kvnorm_stub(extra_anchor, extra_out)
            out = chain.finish(pending, dep)
            return out + extra_out

        return _trace_storage_dag(forward)

    lowered_ops, names, adj = _run(True)
    assert "flare::snapshot" not in lowered_ops
    start_h = names.index(start_op)
    src_reader_h = names.index("flare::test_dep_read_write")
    anchor_reader_h = names.index("flare::test_attn_kvnorm_stub")
    join_h = names.index(join_op)
    assert _has_dep_path(adj, start_h, src_reader_h)
    assert _has_dep_path(adj, start_h, anchor_reader_h)
    assert _has_dep_path(adj, src_reader_h, join_h)

    # Negative control: with anchors=(), only the independent extra_anchor reader loses its dependency.
    _, names_no, adj_no = _run(False)
    start_no = names_no.index(start_op)
    assert _has_dep_path(adj_no, start_no, names_no.index("flare::test_dep_read_write"))
    assert not _has_dep_path(adj_no, start_no, names_no.index("flare::test_attn_kvnorm_stub"))


@pytest.mark.parametrize(
    ("has_indexer", "q_preencoded", "with_source"),
    [
        pytest.param(False, False, True, id="query_only-plain-with_source"),
        pytest.param(False, False, False, id="query_only-plain-no_source"),
        pytest.param(False, True, True, id="query_only-preencoded-with_source"),
        pytest.param(False, True, False, id="query_only-preencoded-no_source"),
        pytest.param(True, False, True, id="indexer-plain-with_source"),
        pytest.param(True, True, True, id="indexer-preencoded-with_source"),
    ],
)
def test_concurrent_attention_aux_dependency_path_all_modes(has_indexer, q_preencoded, with_source):
    aux = object.__new__(projection_overlap.ConcurrentAttentionAux)
    aux.has_indexer = has_indexer
    aux.q_preencoded = q_preencoded
    aux.q_layout = ((2, 8), (8, 1), torch.bfloat16)
    aux.workspace_nbytes = 16
    aux.q_weights = (torch.zeros((8, 4), dtype=torch.uint8), torch.zeros((8, 1), dtype=torch.uint8))
    aux.q_gain = None
    aux.q_act_scale = None
    aux.q_scale_kind = 0
    aux.q_handle = 5
    aux.q_head_dim = 8
    aux.iq_head_dim = 4
    aux.rope_dim = 2
    aux.stream_handle = 29
    aux.handle = 3
    if has_indexer:
        aux.iq_layout = ((2, 4), (4, 1), torch.bfloat16)
        aux.iw_layout = ((2, 2), (2, 1), torch.bfloat16)
        aux.quant_layouts = ((((2, 2), (2, 1), torch.uint8), ((2, 1), (1, 1), torch.uint8)),)
        aux.iq_weights = (torch.zeros((4, 4), dtype=torch.uint8), torch.zeros((4, 1), dtype=torch.uint8))
        aux.iq_gain = None
        aux.iq_act_scale = None
        aux.iq_scale_kind = 0
        aux.iq_handle = 6
        aux.iw_weight = torch.zeros((2, 4), dtype=torch.bfloat16)
        aux.iw_handle = 7
        aux.selector_handles = [8]
        aux.selector_starts = [0]
        aux.selector_ends = [2]

    query_low = torch.zeros((2, 4), dtype=torch.bfloat16)
    source = torch.zeros((2, 4), dtype=torch.bfloat16) if with_source else None
    window_buf = torch.zeros((2, 4), dtype=torch.bfloat16)
    angles = torch.zeros((2, 2), dtype=torch.float32)
    dep = torch.zeros((2, 4), dtype=torch.bfloat16)
    bases = (
        (
            torch.zeros((2, 4), dtype=torch.uint8),
            torch.zeros((2, 1), dtype=torch.uint8),
            torch.zeros((2, 1), dtype=torch.uint8),
        )
        if q_preencoded
        else None
    )

    q_dep = torch.zeros((2, 4), dtype=torch.bfloat16)
    win_dep = torch.zeros((2, 4), dtype=torch.bfloat16)

    def _run(use_window_anchor: bool):
        def forward():
            pending = aux.start(
                query_low,
                source,
                angles,
                index_angles=angles if has_indexer else None,
                encoded_bases=bases,
                anchors=(window_buf,) if use_window_anchor else (),
            )
            _attn_qnorm_stub(query_low, q_dep)
            if with_source:
                _dep_read_write(source, dep)
            _attn_kvnorm_stub(window_buf, win_dep)
            out = aux.finish(pending, win_dep)
            return (out, q_dep, dep, win_dep)

        return _trace_storage_dag(forward)

    lowered_ops, names, adj = _run(True)
    assert "flare::snapshot" not in lowered_ops
    if has_indexer:
        start_op, join_op = "flare::start_attention_aux_indexed", "flare::join_attention_aux_indexed"
    elif q_preencoded:
        start_op, join_op = "flare::start_attention_preencoded_rope", "flare::join_attention_preencoded_rope"
    else:
        start_op, join_op = "flare::start_attention_query_rope", "flare::join_attention_query_rope"
    start_h = names.index(start_op)
    assert _has_dep_path(adj, start_h, names.index("flare::test_attn_qnorm_stub"))
    if with_source:
        assert _has_dep_path(adj, start_h, names.index("flare::test_dep_read_write"))
    assert _has_dep_path(adj, start_h, names.index("flare::test_attn_kvnorm_stub"))
    assert _has_dep_path(adj, names.index("flare::test_attn_kvnorm_stub"), names.index(join_op))

    # Negative control: with anchors=(), query_low (and source when present) stay ordered,
    # while the independent window_buf reader loses its dependency on the fork.
    _, names_no, adj_no = _run(False)
    start_no = names_no.index(start_op)
    assert _has_dep_path(adj_no, start_no, names_no.index("flare::test_attn_qnorm_stub"))
    if with_source:
        assert _has_dep_path(adj_no, start_no, names_no.index("flare::test_dep_read_write"))
    assert not _has_dep_path(adj_no, start_no, names_no.index("flare::test_attn_kvnorm_stub"))


@pytest.mark.parametrize("non_contiguous", [False, True])
def test_concurrent_compressor_dependency_path_contiguous_and_strided(non_contiguous):
    comp = object.__new__(compressor_overlap.ConcurrentGatedCompression)
    comp.output_layouts = (((2, 4), (4, 1), torch.bfloat16),)
    comp.weights = [torch.zeros((4, 4), dtype=torch.bfloat16)]
    comp.history = [torch.zeros((2, 4), dtype=torch.bfloat16)]
    comp.frequencies = torch.zeros((2, 2), dtype=torch.float32)
    comp.caches = [torch.zeros((2, 4), dtype=torch.bfloat16)]
    comp.plans = [1]
    comp.ratio = 4
    comp.eps = 1e-6
    comp.stream_handle = 31

    backing = torch.zeros((2, 8), dtype=torch.bfloat16)
    source = backing[:, :4] if non_contiguous else torch.zeros((2, 4), dtype=torch.bfloat16)
    dep = torch.zeros((2, 4), dtype=torch.bfloat16)
    meta = SimpleNamespace(
        requests=torch.zeros(2, dtype=torch.int32),
        positions=torch.zeros(2, dtype=torch.int64),
        starts=torch.zeros(2, dtype=torch.int32),
        query_start_loc=torch.zeros(3, dtype=torch.int32),
        state_rows=torch.zeros(2, dtype=torch.int32),
    )
    positions = torch.zeros(2, dtype=torch.int64)
    slots = torch.zeros(2, dtype=torch.int64)

    def forward():
        pending = comp.start(source, meta, positions, slots)
        _dep_read_write(source, dep)
        outputs = comp.finish(pending, [dep])
        return outputs[0]

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    assert _has_dep_path(adj, names.index("flare::start_compressor_chain"), names.index("flare::test_dep_read_write"))
    assert _has_dep_path(adj, names.index("flare::test_dep_read_write"), names.index("flare::join_compressor_chain"))


@pytest.mark.parametrize("clone", [False, True])
def test_concurrent_gather_shards_anchors_main_stream_input(clone):
    gather = object.__new__(collectives.ConcurrentGatherShards)
    gather.gather = SimpleNamespace(
        output=None,
        output_layout=((4, 4), (4, 1), torch.bfloat16),
        concurrent_input=None,
        handle=77,
    )
    gather.stream_handle = 53
    window_values = torch.zeros((2, 4), dtype=torch.bfloat16)
    query_low = torch.zeros((2, 4), dtype=torch.bfloat16)
    query_out = torch.zeros((2, 4), dtype=torch.bfloat16)

    def _run(use_anchor: bool):
        def forward():
            pending = gather.start(
                window_values,
                clone=clone,
                anchors=(query_low,) if use_anchor else (),
            )
            _attn_qb_stub(query_low, query_out)
            gathered = gather.finish(pending, query_out)
            return gathered

        return _trace_storage_dag(forward)

    lowered_ops, names, adj = _run(True)
    assert "flare::snapshot" not in lowered_ops
    assert _has_dep_path(adj, names.index("flare::start_gather_shards"), names.index("flare::test_attn_qb_stub"))
    assert _has_dep_path(adj, names.index("flare::test_attn_qb_stub"), names.index("flare::join_gather_shards"))

    lowered_no, names_no, adj_no = _run(False)
    assert "flare::snapshot" not in lowered_no
    assert not _has_dep_path(
        adj_no, names_no.index("flare::start_gather_shards"), names_no.index("flare::test_attn_qb_stub")
    )


@pytest.mark.parametrize("step", [4, 2])
@pytest.mark.parametrize("flagged", [False, True])
def test_glm53_query_lora_precedes_absorption_on_auxiliary_stream(monkeypatch, step, flagged):
    from hyperflare_recipes.components import sm103_projection

    events = []
    main = SimpleNamespace(wait_stream=lambda other: events.append(("join", other is auxiliary)))
    auxiliary = SimpleNamespace(wait_stream=lambda other: events.append(("fork", other is main)))

    @contextmanager
    def stream(active):
        assert active is auxiliary
        events.append("enter")
        yield
        events.append("exit")

    def project(x, w, output, workspace, handle):
        events.append("project")
        torch.mm(x, w.T, out=output)

    def absorb(q, *, output, weight):
        events.append("absorb")
        torch.bmm(q, weight, out=output)

    def project_flagged(x, w, output, handle, *, flags, workspace):
        assert flags is chain.persistent_flags
        project(x, w, output, workspace, handle)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: main)
    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda handle, device: auxiliary)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(sm103_projection, "_dense_out_workspace", project)
    monkeypatch.setattr(sm103_projection, "bf16_out", project_flagged)
    chain = object.__new__(glm_mla.QueryChain)
    chain.source = chain.gather = None
    chain.gather_on_main = False
    chain.workspace_nbytes = 16
    chain.encoded_layouts = ()
    chain.handle = next(glm_mla._CHAIN_HANDLES)
    chain.stream_handle = 37
    monkeypatch.setitem(glm_mla._CHAINS, chain.handle, chain)
    chain.projection = SimpleNamespace(dense=not flagged, plan=SimpleNamespace(handle=1))
    chain.persistent_flags = torch.zeros(1, dtype=torch.uint32) if flagged else None
    chain.absorb = absorb
    chain.query_lora = glm_mla.LoraProjection(torch.tensor([[1., -1.]]), torch.tensor([[1.], [-1.]]))
    x = torch.tensor([[1., 2.], [2., 1.], [3., 1.], [1., 3.]], dtype=torch.bfloat16)
    scale = torch.tensor([[0.], [1.], [0.5], [0.25]])
    weights = SimpleNamespace(q_b_proj=x.new_tensor([[2., 0.], [0., 3.]]), absorb=x.new_tensor([[[2.], [-1.]]]))
    pending = chain.start(x, x.new_empty((step, 1, 2)), x.new_empty((4, 1, 1)), x.new_empty((1,)),
                          dependencies=(x.new_empty((1,)),), runtime_weights=weights, token_scale=scale)
    result = chain.finish(pending, x.new_empty((1,)))
    left, right = x.float().unbind(1)
    expected = 4 * left - 3 * right + 3 * scale[:, 0] * (left - right)
    torch.testing.assert_close(result[:, 0, 0].float(), expected)
    assert events == [("fork", True), "enter", *(["project", "absorb"] * (4 // step)), "exit", ("join", True)]


@pytest.mark.parametrize("adapted", [False, True])
def test_glm53_mla_forward_dependency_paths_and_negative_control(monkeypatch, adapted):
    attn = object.__new__(glm_mla.PreparedGlmMLA)
    device = torch.device("cpu")
    rows, heads, blocks = 1, 16, 4
    attn.heads = heads
    attn.blocks = blocks
    attn.mode = "decode"
    attn.device = device
    attn.context_ranks = 1
    attn.remote = False
    attn.context = None
    attn.context_gather = None
    attn.sm103_prefill = False
    attn.cache = torch.zeros((4, 64, 528), dtype=torch.uint8, device=device)
    attn.module = SimpleNamespace(
        q_a_layernorm=SimpleNamespace(weight=torch.ones(1536, dtype=torch.bfloat16), variance_epsilon=1e-6),
        kv_a_layernorm=SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16), variance_epsilon=1e-6),
    )

    chain = object.__new__(glm_mla.QueryChain)
    chain.source = None
    chain.workspace_nbytes = 16
    chain.encoded_layouts = ()
    chain.handle = 99
    chain.stream_handle = 37
    chain.gather = None
    chain.gather_on_main = False
    attn.query_chain = chain
    scale = None
    operands = ()
    if adapted:
        pair = glm_mla.LoraProjection(torch.ones(1, 1536), torch.ones(heads * 256, 1))
        attn.attention_lora = glm_mla.LayerAttentionLora({"q_b_proj": pair}, heads)
        chain.query_lora = pair
        scale = torch.ones(rows, 1)
        operands = (pair.lora_a, pair.lora_b, scale)

    proj_out = torch.zeros((rows, 2208), dtype=torch.bfloat16)
    attn.projections = {
        "qkv_a_proj": lambda x: proj_out,
        "o_proj": lambda x: torch.zeros((rows, 4096), dtype=torch.bfloat16),
    }

    monkeypatch.setattr(
        glm_mla,
        "rms_norm",
        lambda x, w, out, eps, round_before_weight=True: _mla_rms_stub(x, w, out),
    )
    attn.writer = lambda latent, slots: _mla_writer_stub(latent, slots, attn.cache)

    def _indexer_forward(source, query_residual, key_in, weight_in, metadata, scratch):
        _mla_indexer_stub(source, query_residual, key_in, weight_in, scratch.physical, scratch.selected_lengths)
        return (scratch.physical, scratch.selected_lengths, scratch.page_table), scratch

    attn.indexer = SimpleNamespace(forward=_indexer_forward)
    attn.attention = lambda q, phys, vis, sel_len, cache=None: torch.zeros_like(q)
    attn.value_expansion = lambda x: torch.zeros((heads, rows, 256), dtype=torch.bfloat16)

    source = torch.zeros((rows, 4096), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        token_slots=torch.zeros(rows, dtype=torch.int64),
        positions=torch.zeros(rows, dtype=torch.int64),
    )

    def forward():
        for operand in operands:
            _dep_read_write(source, operand)
        out, _ = attn.forward(source, metadata, token_scale=scale)
        for operand in operands:
            _attn_qb_stub(source, operand)
        return out

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    start_h = names.index("flare::start_glm_query_chain")
    rms_handles = [i for i, n in enumerate(names) if n == "flare::test_mla_rms_stub"]
    writer_h = names.index("flare::test_mla_writer_stub")
    indexer_h = names.index("flare::test_mla_indexer_stub")
    join_h = names.index("flare::join_glm_query_chain")
    assert len(rms_handles) == 2
    assert _has_dep_path(adj, rms_handles[0], start_h)
    assert _has_dep_path(adj, start_h, rms_handles[1])
    assert _has_dep_path(adj, start_h, writer_h)
    assert _has_dep_path(adj, start_h, indexer_h)
    assert _has_dep_path(adj, indexer_h, join_h)
    if adapted:
        # Each factor and scale must be produced before the fork and cannot be reused until the join.
        producers = [i for i, n in enumerate(names) if n == "flare::test_dep_read_write"]
        reuses = [i for i, n in enumerate(names) if n == "flare::test_attn_qb_stub"]
        assert len(producers) == len(reuses) == len(operands)
        assert all(_has_dep_path(adj, i, start_h) for i in producers)
        assert all(_has_dep_path(adj, join_h, i) for i in reuses)

    # Negative control: disabling order_barrier breaks EVERY path from start_glm_query_chain to main work.
    monkeypatch.setattr(glm_mla, "order_barrier", lambda anchor, deps: None)
    _, names_no, adj_no = _trace_storage_dag(forward)
    start_no = names_no.index("flare::start_glm_query_chain")
    rms_no = [i for i, n in enumerate(names_no) if n == "flare::test_mla_rms_stub"]
    assert not _has_dep_path(adj_no, start_no, rms_no[1])
    assert not _has_dep_path(adj_no, start_no, names_no.index("flare::test_mla_writer_stub"))
    assert not _has_dep_path(adj_no, start_no, names_no.index("flare::test_mla_indexer_stub"))


@pytest.mark.parametrize("functional", [True, False])
def test_deepseek4_attention_dependency_paths_functional_and_bound(monkeypatch, functional):
    attn = object.__new__(ds4_attn.PreparedAttention)
    attn.owns_indices = False
    attn.mode = "decode"
    attn.ratio = 1
    attn.window = torch.zeros((2, 4), dtype=torch.uint8)
    attn.heads = 8
    attn.angles = None
    attn.eps = 1e-6
    attn.rotary = SimpleNamespace(frequencies={True: torch.ones((2, 2), dtype=torch.float32)})
    attn.compressor = SimpleNamespace(spec=SimpleNamespace(state_shape=(2, 4)))
    attn.index_compressor = SimpleNamespace(spec=SimpleNamespace(state_shape=(2, 4)))

    comp = object.__new__(compressor_overlap.ConcurrentGatedCompression)
    comp.output_layouts = (((2, 16), (16, 1), torch.bfloat16), ((2, 64), (64, 1), torch.float32))
    comp.weights = [torch.zeros((16, 64), dtype=torch.bfloat16)]
    comp.history = [torch.zeros((2, 4), dtype=torch.bfloat16)]
    comp.frequencies = torch.zeros((2, 2), dtype=torch.float32)
    comp.caches = [torch.zeros((2, 4), dtype=torch.bfloat16)]
    comp.plans = [1]
    comp.ratio = 4
    comp.eps = 1e-6
    comp.stream_handle = 31
    attn.concurrent_compression = comp

    chain = object.__new__(projection_overlap.ConcurrentProjectionChain)
    chain.stream_handle = 41
    chain.return_all = False
    chain.weights = [torch.zeros((64 * 128, 1024), dtype=torch.bfloat16)]
    chain.scales = [None]
    chain.gains = [None]
    chain.activation_scales = [None]
    chain.scale_kinds = [0]
    chain.input_indices = [-1]
    chain.slice_starts = [0]
    chain.plans = [1]
    if functional:
        chain.projections = None
        chain.output_layouts = (((2, 64 * 128), (64 * 128, 1), torch.bfloat16),)
        chain.workspace_nbytes = 16
        chain.encoded_layouts = None
    else:
        chain.projections = (object(),)
        chain.encoded_projection = None
        chain.outputs = [torch.zeros((2, 64 * 128), dtype=torch.bfloat16)]
        chain.workspace = torch.zeros(16, dtype=torch.uint8)
    attn.concurrent_index = chain

    def _qkv(x):
        out = torch.empty((2, 1088), dtype=torch.bfloat16)
        _attn_qkv_stub(x, out)
        return out

    def _qnorm(x):
        out = torch.empty((2, 1024), dtype=torch.bfloat16)
        _attn_qnorm_stub(x, out)
        return out

    def _kvnorm(x):
        out = torch.empty((2, 64), dtype=torch.bfloat16)
        _attn_kvnorm_stub(x, out)
        return out

    def _qb(x):
        out = torch.empty((2, 8 * 512), dtype=torch.bfloat16)
        _attn_qb_stub(x, out)
        return out

    attn.qkv = _qkv
    attn.qnorm = _qnorm
    attn.kvnorm = _kvnorm
    attn.qb = _qb
    monkeypatch.setattr(ds4_attn, "normalize_rotate", lambda *a, **kw: None)
    attn.rotate = lambda *a, **kw: None
    attn.window_writer = lambda w, slots, cache=None: _attn_writer_stub(w, slots, cache)
    attn.selectors = (lambda q, w, pt, lengths, active_width: torch.zeros((2, 4), dtype=torch.int32),)
    attn.attention = lambda *a, **kw: torch.zeros((2, 8, 512), dtype=torch.bfloat16)
    attn.output_projection = lambda x, **kw: torch.zeros((2, 64), dtype=torch.bfloat16)

    source = torch.zeros((2, 64), dtype=torch.bfloat16)
    meta = SimpleNamespace(
        requests=torch.zeros(2, dtype=torch.int32),
        positions=torch.zeros(2, dtype=torch.int64),
        starts=torch.zeros(2, dtype=torch.int32),
        query_start_loc=torch.zeros(3, dtype=torch.int32),
        state_rows=torch.zeros(2, dtype=torch.int32),
        token_page_table=torch.zeros((2, 4), dtype=torch.int32),
        page_table=torch.zeros((2, 4), dtype=torch.int32),
    )
    shared = SimpleNamespace(
        position=torch.zeros(2, dtype=torch.int64),
        emitted_slots=torch.zeros(2, dtype=torch.int64),
        lengths=torch.zeros(2, dtype=torch.int32),
        active_width=torch.zeros(1, dtype=torch.int32),
        index_lengths=torch.zeros(2, dtype=torch.int32),
    )
    indices = SimpleNamespace(
        window_slots=torch.zeros(2, dtype=torch.int64),
        window_indices=torch.zeros((2, 4), dtype=torch.int32),
        window_lengths=torch.zeros(2, dtype=torch.int32),
        dense=None,
        ratios={1: shared},
        angles={(True, 1): torch.zeros((2, 2), dtype=torch.float32)},
    )

    def forward():
        out, _ = attn(source, meta, indices)
        return out

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    assert _has_dep_path(adj, names.index("flare::start_compressor_chain"), names.index("flare::test_attn_qkv_stub"))
    assert _has_dep_path(adj, names.index("flare::test_attn_qnorm_stub"), names.index("flare::start_projection_chain"))
    assert _has_dep_path(adj, names.index("flare::start_projection_chain"), names.index("flare::test_attn_kvnorm_stub"))
    assert _has_dep_path(adj, names.index("flare::test_attn_kvnorm_stub"), names.index("flare::test_attn_writer_stub"))
    assert _has_dep_path(adj, names.index("flare::test_attn_qb_stub"), names.index("flare::join_projection_chain"))
    assert _has_dep_path(adj, names.index("flare::test_attn_writer_stub"), names.index("flare::join_compressor_chain"))
    assert _has_dep_path(adj, names.index("flare::join_projection_chain"), names.index("flare::join_compressor_chain"))


@pytest.mark.parametrize(
    "branch",
    [
        "window_norm",
        "fused_qkv_norm_rope",
        "norm_quant_fused_kv",
        "norm_quant_unfused_kv",
        "cr_window_gather",
        "cr_window_gather_norm_quant",
    ],
)
def test_deepseek41_attention_dependency_paths_all_branches(monkeypatch, branch):
    attn = object.__new__(ds41_attn.PreparedAttention)
    attn.mode = "decode"
    attn.ratio = 0
    attn.dfly_indexed = False
    attn.use_compressed_rope = False
    attn.row_shard_attention = False
    attn.shard_rows = None
    attn.shard_index = 0
    attn.owns_window_metadata = False
    attn.window = torch.zeros((2, 64), dtype=torch.uint8)
    attn.token_offsets = torch.zeros(2, dtype=torch.int64)
    attn.query_shape = (2, 2, 512)
    attn.eps = 1e-6
    attn.q_norm_weight = torch.ones(1280, dtype=torch.bfloat16)
    attn.kv_norm_weight = torch.ones(64, dtype=torch.bfloat16)
    attn.global_kv = None
    attn.selectors = ()
    attn.window_gather = None
    attn.cr_window_gather = None
    attn.concurrent_query = None

    def _qkv(x):
        out = torch.empty((2, 1344), dtype=torch.bfloat16)
        _attn_qkv_stub(x, out)
        return out

    def _qnorm(x):
        out = torch.empty((2, 1280), dtype=torch.bfloat16)
        _attn_qnorm_stub(x, out)
        return out

    def _wnorm(x):
        out = torch.empty((2, 64), dtype=torch.bfloat16)
        _attn_kvnorm_stub(x, out)
        return out

    def _norm_quant(proj, cos=None, sin=None):
        q = torch.empty((2, 1280), dtype=torch.bfloat16)
        w = torch.empty((2, 64), dtype=torch.bfloat16)
        _attn_qnorm_stub(proj, q)
        _attn_kvnorm_stub(proj, w)
        return q, w, None

    def _fused_qkv_norm_rope(proj, qw, kvw, angles, eps):
        q = torch.empty((2, 1280), dtype=torch.bfloat16)
        w = torch.empty((2, 64), dtype=torch.bfloat16)
        _attn_qnorm_stub(proj, q)
        _attn_kvnorm_stub(proj, w)
        return q, w

    monkeypatch.setattr(ds41_attn, "_q_kv_norm_rope", _fused_qkv_norm_rope)
    attn.projections = {"qkv_a": _qkv}
    attn.angles = SimpleNamespace(apply=lambda w, a: None)
    attn.window_writer = lambda w, slots, history_rows=None, cache=None: _attn_writer_stub(w, slots, cache)
    attn.attention = lambda q, wi, wl, **kw: torch.zeros((2, 2, 512), dtype=torch.bfloat16)
    attn.output_projection = lambda x, **kw: torch.zeros((2, 64), dtype=torch.bfloat16)

    if branch in ("cr_window_gather", "cr_window_gather_norm_quant"):
        if branch == "cr_window_gather_norm_quant":
            def _norm_quant_encoded(proj, cos=None, sin=None):
                q = torch.empty((2, 1280), dtype=torch.bfloat16)
                w = torch.empty((2, 64), dtype=torch.bfloat16)
                enc_q = torch.empty((2, 1280), dtype=torch.uint8)
                enc_s = torch.empty((2, 40), dtype=torch.uint8)
                _attn_qnorm_stub(proj, q)
                _attn_kvnorm_stub(proj, w)
                _dep_read_write(proj, enc_q)
                return q, w, (enc_q, enc_s, enc_s)

            attn.fused_qkv_norm_rope = False
            attn.norm_quant = _norm_quant_encoded
            attn.norm_quant_fused_kv_rope = True
        else:
            attn.fused_qkv_norm_rope = True
            attn.norm_quant = None
            attn.norm_quant_fused_kv_rope = False
        attn.query_norm = None
        attn.window_norm = None
        gather = object.__new__(collectives.ConcurrentGatherShards)
        gather.gather = SimpleNamespace(
            output=None,
            output_layout=((2, 64), (64, 1), torch.bfloat16),
            concurrent_input=None,
            handle=88,
        )
        gather.stream_handle = 61
        attn.cr_window_gather = gather

        def _proj_qb(q_low, layer_angles, *, encoded_bases=None):
            out = torch.empty((2, 2 * 512), dtype=torch.bfloat16)
            # On the norm_quant MXFP8 prefill path, q_b reads encoded_bases[0], NOT q_low!
            _attn_qb_stub(encoded_bases[0] if encoded_bases is not None else q_low, out)
            return out.view(attn.query_shape)

        attn._project_q_b_with_rope = _proj_qb
    else:
        aux = object.__new__(projection_overlap.ConcurrentAttentionAux)
        aux.has_indexer = False
        aux.q_preencoded = False
        aux.q_layout = ((2, 2 * 512), (2 * 512, 1), torch.bfloat16)
        aux.workspace_nbytes = 16
        aux.q_weights = (torch.zeros((2 * 512, 1280), dtype=torch.uint8), torch.zeros((2 * 512, 40), dtype=torch.uint8))
        aux.q_gain = None
        aux.q_act_scale = None
        aux.q_scale_kind = 0
        aux.q_handle = 5
        aux.q_head_dim = 512
        aux.iq_head_dim = 128
        aux.rope_dim = 64
        aux.stream_handle = 29
        aux.handle = 3
        attn.concurrent_query = aux
        if branch == "window_norm":
            attn.fused_qkv_norm_rope = False
            attn.norm_quant = None
            attn.norm_quant_fused_kv_rope = False
            attn.query_norm = _qnorm
            attn.window_norm = _wnorm
        elif branch == "fused_qkv_norm_rope":
            attn.fused_qkv_norm_rope = True
            attn.norm_quant = None
            attn.norm_quant_fused_kv_rope = False
            attn.query_norm = None
            attn.window_norm = None
        elif branch == "norm_quant_fused_kv":
            attn.fused_qkv_norm_rope = False
            attn.norm_quant = _norm_quant
            attn.norm_quant_fused_kv_rope = True
            attn.query_norm = None
            attn.window_norm = None
        else:
            attn.fused_qkv_norm_rope = False
            attn.norm_quant = _norm_quant
            attn.norm_quant_fused_kv_rope = False
            attn.query_norm = None
            attn.window_norm = None

    source = torch.zeros((2, 64), dtype=torch.bfloat16)
    meta = SimpleNamespace(state_rows=torch.zeros(2, dtype=torch.int32))
    indices = SimpleNamespace(
        angles={(False, 0): torch.zeros((2, 64), dtype=torch.float32)},
        window_slots=torch.zeros(2, dtype=torch.int64),
        window_indices=torch.zeros((2, 4), dtype=torch.int32),
        window_lengths=torch.zeros(2, dtype=torch.int32),
    )

    def forward():
        out, _, _, _ = attn._run(source, meta, (None, None, None), indices=indices)
        return out

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    if branch in ("cr_window_gather", "cr_window_gather_norm_quant"):
        assert _has_dep_path(adj, names.index("flare::start_gather_shards"), names.index("flare::test_attn_qb_stub"))
        assert _has_dep_path(adj, names.index("flare::test_attn_qb_stub"), names.index("flare::join_gather_shards"))
    else:
        start_h = names.index("flare::start_attention_query_rope")
        writer_h = names.index("flare::test_attn_writer_stub")
        join_h = names.index("flare::join_attention_query_rope")
        if branch == "window_norm":
            assert _has_dep_path(adj, start_h, names.index("flare::test_attn_kvnorm_stub"))
        assert _has_dep_path(adj, start_h, writer_h)
        assert _has_dep_path(adj, writer_h, join_h)


def test_deepseek41_compressor_cr_gates_gather_anchors_project_values(monkeypatch):
    """PreparedCompressor ratio=2 cr_gates_gather must order start ahead of project_values."""
    import b12x.attention.mla_compress as mla_compress

    comp = object.__new__(ds41_attn.PreparedCompressor)
    comp.ratio = 2
    comp.layer = 0
    comp.pool = SimpleNamespace(
        region=lambda name: torch.zeros((4, 512), dtype=torch.float32)
        if "position" not in name
        else torch.zeros(4, dtype=torch.int64)
    )
    comp.values_gather = None
    comp.gates_gather = object()
    comp.weight = torch.ones(512, dtype=torch.bfloat16)
    comp.deferred = True
    comp.state_ids = torch.zeros(2, dtype=torch.int32)
    comp.plan = SimpleNamespace(handle=0)

    gather = object.__new__(collectives.ConcurrentGatherShards)
    gather.gather = SimpleNamespace(
        output=None,
        output_layout=((2, 1024), (1024, 1), torch.bfloat16),
        concurrent_input=None,
        handle=91,
    )
    gather.stream_handle = 63
    comp.cr_gates_gather = gather

    def _proj_gates(src):
        out = torch.empty((2, 512), dtype=torch.float32)
        _dep_read_write(src, out)
        return out

    def _proj_values(src):
        out = torch.empty((2, 512), dtype=torch.bfloat16)
        _attn_qb_stub(src, out)
        return out

    comp.project_gates = _proj_gates
    comp.project_values = _proj_values

    monkeypatch.setattr(ds41_attn, "gather_rows_three", lambda regs, rows, outs: None)
    monkeypatch.setattr(
        mla_compress,
        "run_ratio2",
        lambda handle, values, gates, weight, qsl, starts, sids, slots, lc, pv, pg, pp, out, em, es: _attn_writer_stub(
            values, gates, out
        ),
    )

    source = torch.zeros((2, 64), dtype=torch.bfloat16)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        starts=torch.zeros(2, dtype=torch.int32),
        lengths=torch.ones(2, dtype=torch.int32),
        state_rows=torch.zeros(2, dtype=torch.int32),
        live_counts=torch.tensor([2], dtype=torch.int32),
    )
    slots = torch.zeros(2, dtype=torch.int64)

    def forward():
        out, _, _ = comp(source, meta, slots)
        return out

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    assert _has_dep_path(
        adj, names.index("flare::start_gather_shards"), names.index("flare::test_attn_qb_stub")
    )
    assert _has_dep_path(
        adj, names.index("flare::test_attn_qb_stub"), names.index("flare::join_gather_shards")
    )

    # Negative control: dropping anchors=(source,) removes the DAG edge to project_values.
    orig_start = gather.start
    monkeypatch.setattr(gather, "start", lambda g, *, anchors=(): orig_start(g, anchors=()))
    _, neg_names, neg_adj = _trace_storage_dag(forward)
    assert not _has_dep_path(
        neg_adj, neg_names.index("flare::start_gather_shards"), neg_names.index("flare::test_attn_qb_stub")
    )


@pytest.mark.parametrize(
    "indexer,expected",
    [
        (
            SimpleNamespace(cache=torch.zeros((1, 64 * 132), dtype=torch.uint8), hadamard=False, key_power_of_two=False),
            (False, False),
        ),
        (
            SimpleNamespace(cache=torch.zeros((1, 64 * 132), dtype=torch.uint8), hadamard=True, key_power_of_two=False),
            (True, False),
        ),
        (
            SimpleNamespace(cache=torch.zeros((1, 64 * 132), dtype=torch.uint8)),
            (True, True),
        ),
    ],
)
def test_concurrent_compressor_propagates_index_key_flags(monkeypatch, indexer, expected):
    monkeypatch.setattr(compressor_overlap, "register_finalizer", lambda *args, **kwargs: None)
    def plan(handle):
        return SimpleNamespace(handle=handle, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0))
    projection = SimpleNamespace(
        weight=torch.zeros((4, 4), dtype=torch.bfloat16),
        output=torch.zeros((2, 4), dtype=torch.bfloat16),
        plan=plan(1),
    )
    compressor = SimpleNamespace(
        deferred=True,
        projected=True,
        spec=SimpleNamespace(ratio=4),
        ape=torch.zeros((4, 4), dtype=torch.float32),
        normalize=SimpleNamespace(
            eps=1e-6,
            weight=torch.zeros(4, dtype=torch.float32),
            plan=plan(2),
        ),
        pooled=torch.zeros((2, 4), dtype=torch.float32),
        output=torch.zeros((2, 4), dtype=torch.bfloat16),
        state_values=torch.zeros((2, 4), dtype=torch.float32),
        state_scores=torch.zeros((2, 4), dtype=torch.float32),
    )
    writer = SimpleNamespace(
        cache=torch.zeros((2, 4), dtype=torch.bfloat16),
        plan=plan(3),
        slots=torch.zeros(2, dtype=torch.int64),
    )
    index_weight = SimpleNamespace(
        weight=torch.zeros((4, 4), dtype=torch.bfloat16),
        output=torch.zeros((2, 4), dtype=torch.bfloat16),
        plan=plan(4),
    )
    meta = SimpleNamespace(
        requests=torch.zeros(2, dtype=torch.int32),
        positions=torch.zeros(2, dtype=torch.int64),
        starts=torch.zeros(2, dtype=torch.int32),
        query_start_loc=torch.zeros(3, dtype=torch.int32),
        state_rows=torch.zeros(2, dtype=torch.int32),
    )
    workspace = SimpleNamespace(
        register_parallel=lambda main, side: None,
        auxiliary_stream=SimpleNamespace(cuda_stream=31),
    )
    comp = compressor_overlap.ConcurrentGatedCompression(
        projection,
        [compressor],
        writer,
        indexer=indexer,
        index_weight=index_weight,
        metadata=meta,
        positions=torch.zeros(2, dtype=torch.int64),
        frequencies=torch.zeros((2, 2), dtype=torch.float32),
        parallel_plans=(),
        session=SimpleNamespace(),
        workspace=workspace,
    )
    comp.functional(session=SimpleNamespace())

    seen = []
    monkeypatch.setattr(compressor_overlap, "_start", lambda *args: seen.append(args[-2:]))
    source = torch.zeros((2, 4), dtype=torch.bfloat16)
    comp.start(source, meta, torch.zeros(2, dtype=torch.int64), torch.zeros(2, dtype=torch.int64))
    assert seen == [expected]


def test_start_compressor_chain_accepts_legacy_15_arg_arity():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        source = torch.empty((2, 4), dtype=torch.bfloat16)
        weights = [torch.empty((4, 4), dtype=torch.bfloat16)]
        history = [torch.empty((2, 4), dtype=torch.bfloat16)]
        meta = [
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, dtype=torch.int64),
            torch.empty(2, dtype=torch.int32),
            torch.empty(3, dtype=torch.int32),
            torch.empty(2, dtype=torch.int32),
        ]
        positions = torch.empty(2, dtype=torch.int64)
        frequencies = torch.empty((2, 2), dtype=torch.float32)
        slots = torch.empty(2, dtype=torch.int64)
        borrowed = [torch.empty_like(t) for t in (source, *meta, positions, slots)]
        outputs = [torch.empty((2, 4), dtype=torch.bfloat16)]
        caches = [torch.empty((2, 4), dtype=torch.bfloat16)]
        # Old 15-argument arity must remain valid via True/True schema defaults.
        torch.ops.flare.start_compressor_chain(
            source, weights, history, meta, positions, frequencies, None,
            slots, borrowed, outputs, caches, [1], 4, 1e-6, 31,
        )
        # Explicit 17-argument arity must also remain valid.
        torch.ops.flare.start_compressor_chain(
            source, weights, history, meta, positions, frequencies, None,
            slots, borrowed, outputs, caches, [1], 4, 1e-6, 31, False, True,
        )


@pytest.mark.parametrize("split_mhc", [False, True])
def test_deepseek41_layer_orders_router_projection_before_shared_expert_start(monkeypatch, split_mhc):
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

    layer = object.__new__(ds41_decoder.PreparedLayer)
    layer.engram = layer.boundary = layer.post = None
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.split_mhc = split_mhc
    layer.has_valid_tokens = False
    layer.has_image_mask = False
    layer.ffn_fused_mhc = None
    layer.defer_mlp_reduce = False
    layer.concurrent_shared = _make_shared_expert(defer_launch=True, functional=True)
    layer.shared = None

    pending_hc = SimpleNamespace(pre_out=torch.zeros((2, 4)))
    if split_mhc:
        layer.attention_hc = SimpleNamespace(
            post_y_norm=lambda *args, **kwargs: (args[0], args[0], None, None),
            start_sinkhorn=lambda *args, anchors=(): pending_hc,
            finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
        )
        layer.ffn_hc = SimpleNamespace(
            post_y_norm=lambda *args, **kwargs: (args[0], args[0], None, None),
            start_sinkhorn=lambda *args, anchors=(): pending_hc,
            finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
        )
    else:
        layer.attention_hc = lambda source, **kwargs: (source, source, source, source)
        layer.ffn_hc = lambda source, *args, **kwargs: (source, source, source, source)
    layer.attention = lambda source, m, selected, **kwargs: (source, None, selected)
    layer.attention_reduce = lambda source, **kwargs: source
    layer.mlp_reduce = lambda source, **kwargs: source

    def _router_proj(x):
        out = torch.empty((2, 4), dtype=torch.bfloat16)
        _dep_read_write(x, out)
        return out

    def _route(logits, **kw):
        ids = torch.empty((2, 2), dtype=torch.int32)
        weights = torch.empty((2, 2), dtype=torch.bfloat16)
        _moe_router_stub(logits, ids, weights)
        return SimpleNamespace(ids=ids, weights=weights, selected_logits=logits[:, :2])

    def _experts(x, ids, weights, **kw):
        out = torch.empty((2, 4), dtype=torch.bfloat16)
        _moe_experts_stub(x, ids, weights, out)
        return out

    layer.router_projection = _router_proj
    layer.router = _route
    layer.experts = _experts

    residual = torch.zeros((2, 4), dtype=torch.bfloat16)
    pre_mix = torch.zeros((2, 4), dtype=torch.float32)
    meta = SimpleNamespace(token_ids=torch.zeros(2, dtype=torch.int64))
    selection = (torch.zeros((2, 1), dtype=torch.int32), None, None)

    def forward():
        incoming, _, _, _ = layer((residual,), pre_mix, meta, None, selection)
        return incoming[0]

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    router_proj_h = names.index("flare::test_dep_read_write")
    start_h = names.index("flare::start_shared_expert")
    router_h = names.index("flare::test_moe_router_stub")
    experts_h = names.index("flare::test_moe_experts_stub")
    join_h = names.index("flare::join_shared_expert")
    assert _has_dep_path(adj, router_proj_h, start_h)
    assert _has_dep_path(adj, start_h, router_h)
    assert _has_dep_path(adj, start_h, experts_h)
    assert _has_dep_path(adj, experts_h, join_h)

    orig_start = layer.concurrent_shared.start
    monkeypatch.setattr(layer.concurrent_shared, "start", lambda s, *, anchors=(): orig_start(s))
    _, names_no_anchor, adj_no_anchor = _trace_storage_dag(forward)
    assert not _has_dep_path(
        adj_no_anchor,
        names_no_anchor.index("flare::test_dep_read_write"),
        names_no_anchor.index("flare::start_shared_expert"),
    )
    assert not _has_dep_path(
        adj_no_anchor,
        names_no_anchor.index("flare::start_shared_expert"),
        names_no_anchor.index("flare::test_moe_router_stub"),
    )
