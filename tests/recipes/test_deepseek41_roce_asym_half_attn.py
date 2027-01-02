# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for asymmetric half-attention single-MoE RoCE prefill in DeepSeek-V4.1."""

from collections import deque
import os
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.overrides import TorchFunctionMode

from hyperflare_recipes.components import collectives as recipe_collectives
from hyperflare_recipes.components.collectives import (
    ConcurrentGatherShards,
    ConcurrentReduceScatter,
    PreparedGatherShards,
    PreparedReduceScatter,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import decoder
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy
from ignition.preparation.compilation import _lower_storage
from ignition.preparation.scratch import ScratchArena


@torch.library.custom_op("flare::test_roce_asym_op1", mutates_args=("out",))
def _test_op1(inp: torch.Tensor, out: torch.Tensor, tag: int) -> None:
    pass


@_test_op1.register_fake
def _fake_test_op1(inp, out, tag):
    pass


@torch.library.custom_op("flare::test_roce_asym_op2", mutates_args=("out",))
def _test_op2(inp1: torch.Tensor, inp2: torch.Tensor, out: torch.Tensor, tag: int) -> None:
    pass


@_test_op2.register_fake
def _fake_test_op2(inp1, inp2, out, tag):
    pass


@torch.library.custom_op("flare::test_roce_asym_op1_two_out", mutates_args=("out1", "out2"))
def _test_op1_two_out(inp: torch.Tensor, out1: torch.Tensor, out2: torch.Tensor, tag: int) -> None:
    pass


@_test_op1_two_out.register_fake
def _fake_test_op1_two_out(inp, out1, out2, tag):
    pass


class _FakeRoceRuntime:
    def __init__(self, *, world_size: int = 4, pipe_bytes: int = 160 << 20):
        self.world_size = world_size
        self.ring = False
        self.ring_rs_ag = False
        self.pipe_bytes = pipe_bytes
        self.group = object()

    def should_reduce_scatter(self, tensor):
        return tensor.numel() * tensor.element_size() <= self.pipe_bytes

    def should_gather_shards(self, tensor):
        return tensor.numel() * tensor.element_size() * self.world_size <= self.pipe_bytes

    def should_allreduce(self, tensor):
        return True

    def plan_gather_shards(self, source, *, out):
        return SimpleNamespace(memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0))


class _CudaDeviceMetaMode(TorchFunctionMode):
    """Redirect CUDA tensor factory calls to meta storage during CPU-only capability tests."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else dict(kwargs)
        dev = kwargs.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kwargs["device"] = "meta"
        elif isinstance(dev, str) and dev.startswith("cuda"):
            kwargs["device"] = "meta"
        return func(*args, **kwargs)


class _CudaDeviceTensorProxy:
    """Expose a CUDA device attribute on a meta tensor for CPU-only capability checks."""

    def __init__(self, tensor: torch.Tensor, cuda_device: torch.device):
        self._tensor = tensor
        self.device = cuda_device

    @property
    def ndim(self):
        return self._tensor.ndim

    @property
    def shape(self):
        return self._tensor.shape

    @property
    def dtype(self):
        return self._tensor.dtype

    def numel(self):
        return self._tensor.numel()

    def element_size(self):
        return self._tensor.element_size()

    def __getitem__(self, item):
        return _CudaDeviceTensorProxy(self._tensor[item], self.device)

    def __getattr__(self, name):
        return getattr(self._tensor, name)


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
    """Trace fn with make_fx and _lower_storage, returning op names, call handles, and the storage DAG."""
    module = make_fx(fn, tracing_mode="fake", _allow_non_fake_inputs=True, _disable_torch_fn_metadata_mode=True)()
    calls = _lower_storage(module)
    lowered_ops = [
        node.target._schema.name
        for node in module.graph.nodes
        if node.op == "call_function" and isinstance(node.target, torch._ops.OpOverload)
    ]
    call_records = []
    for idx, inv in enumerate(calls):
        op_name = (
            inv.target._schema.name
            if isinstance(inv.target, torch._ops.OpOverload)
            else getattr(inv.target, "__name__", str(inv.target))
        )
        call_records.append((idx, op_name, tuple(inv.leaves)))

    storage_nodes = []
    node_rw = {}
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
            node_rw[handle] = (reads, writes)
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
    return lowered_ops, call_records, node_rw, adj


def _has_dep_path(adj, src_handle: int, dst_handle: int) -> bool:
    """Return True when dst_handle is transitively constrained to execute after src_handle."""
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


def _build_decoder(
    monkeypatch,
    *,
    world_size: int,
    tokens: int,
    policy: DeepSeek41TP3Policy,
    row_shard_attention: bool = True,
    overlap: bool = True,
    encoder_only: bool = True,
    with_engram_overlap: bool = False,
):
    rt = _FakeRoceRuntime(world_size=world_size)
    monkeypatch.setattr(recipe_collectives, "_roce", lambda runtime: isinstance(runtime, _FakeRoceRuntime))
    monkeypatch.setattr(
        recipe_collectives, "row_shard_surfaces", lambda runtime: isinstance(runtime, _FakeRoceRuntime)
    )
    monkeypatch.setattr(decoder, "row_shard_surfaces", recipe_collectives.row_shard_surfaces)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 1))
    if with_engram_overlap:
        monkeypatch.setattr(recipe_collectives, "declare", lambda *args, **kwargs: None)
        monkeypatch.setattr(recipe_collectives, "register_finalizer", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            torch.distributed, "get_process_group_ranks", lambda group: list(range(rt.world_size))
        )
        monkeypatch.setattr(
            recipe_collectives,
            "_roce_plan",
            lambda runtime, coord, surface: SimpleNamespace(
                request=lambda **kw: None,
                memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0),
            ),
        )

    built_layers = []
    built_boundaries = []

    class FakeComponent:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, *args, **kwargs):
            return None

    class FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.pipelined_ffn = kwargs["pipelined_ffn"]
            self.pipelined_attn = kwargs["pipelined_attn"]
            self.row_shard_dma = kwargs["row_shard_dma"]
            self.row_shard_roce = kwargs["row_shard_roce"]
            self.row_shard_roce_asym = kwargs["row_shard_roce_asym"]
            self.row_shard_attn = kwargs["row_shard_attn"]
            self.defer_mlp_b = kwargs["defer_mlp_b"]
            self.prev_cr_mlp_1 = kwargs["prev_cr_mlp_1"]
            self.defer_engram_reduce = kwargs["defer_engram_reduce"]
            self.boundary = kwargs["boundary"]
            self.shard_rows = kwargs["shard_rows"]
            self.attn_plan = SimpleNamespace(name=f"attn_plan_{index}")
            self.prep_plan = SimpleNamespace(name=f"prep_plan_{index}")
            self.shard_prep_plans = (self.prep_plan,)
            self.ffn_compute_plans = (SimpleNamespace(name=f"ffn_plan_{index}"),) if with_engram_overlap else ()
            self.engram = None
            if with_engram_overlap and index in (1, 14):
                world = rt.world_size
                local_cols = 6144 // world
                chunks = kwargs["engram_min_gather_chunks"]
                step = (tokens + chunks - 1) // chunks
                bounds = tuple((start, min(start + step, tokens)) for start in range(0, tokens, step))
                parts = tuple(
                    PreparedGatherShards(
                        torch.zeros(end - begin, local_cols, dtype=torch.bfloat16),
                        torch.zeros(world * (end - begin), local_cols, dtype=torch.bfloat16),
                        runtime=rt,
                        session=kwargs["session"],
                        coordinator=SimpleNamespace(hosts=()),
                        name=f"layer{index}.engram.gather.{part_idx}",
                    )
                    for part_idx, (begin, end) in enumerate(bounds)
                )
                self.engram = SimpleNamespace(
                    use_all_gather=True,
                    use_all_to_all=False,
                    gather_parts=parts,
                    gather_bounds=bounds,
                    projection=SimpleNamespace(plan=SimpleNamespace(name=f"engram_proj_{index}"), quantizer_plan=None),
                    mix_plan=None,
                    reduce=None,
                )
            self.attention = SimpleNamespace(selectors=[object()], plans=lambda: (self.attn_plan,))
            self.post = None if kwargs["defer_post"] else object()
            self.cr_mlp_1 = (
                SimpleNamespace(reduce=SimpleNamespace(plan=SimpleNamespace(name=f"mlp1_rs_{index}")))
                if (kwargs["defer_mlp_b"] and (kwargs["row_shard_dma"] or kwargs["row_shard_roce_asym"]))
                else None
            )
            self.attention_hc = SimpleNamespace(plan=None)
            built_layers.append(self)

    class FakeBoundary:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.row_shard_dma = kwargs.get("row_shard_dma", False)
            self.row_shard_roce = kwargs.get("row_shard_roce", False)
            self.half_batch_row_shard = kwargs.get("half_batch_row_shard", False)
            self.deferred_mlp_reduce = kwargs.get("deferred_mlp_reduce")
            built_boundaries.append(self)

    monkeypatch.setattr(decoder, "PreparedTableRequests", FakeComponent)
    monkeypatch.setattr(decoder, "PreparedEmbedding", FakeComponent)
    monkeypatch.setattr(decoder, "Rotary", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "AttentionIndices", FakeComponent)
    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", FakeBoundary)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        decoder.PreparedDecoder,
        "_prepare_head",
        lambda self, *args, **kwargs: setattr(self, "head", lambda h, **kw: torch.zeros((1, 16))),
    )

    @dataclass(frozen=True)
    class FakeLayerWeights:
        engram: object
        attention: dict

    layers = tuple(
        FakeLayerWeights(
            engram={"projection_full": object(), "projection": object()} if i in (1, 14) else None,
            attention={"compressor": object()} if i in (2, 8, 14, 20) else {},
        )
        for i in range(40)
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20,
            sources=(
                SimpleNamespace(layer=2),
                SimpleNamespace(layer=8),
                SimpleNamespace(layer=14),
                SimpleNamespace(layer=20),
            ),
            text={"compress_ratios": [0, 0, *([2] * 18), *([1] * 20)], "rms_norm_eps": 1e-6},
            draft=SimpleNamespace(target_layers=(37, 38, 39)),
        ),
        draft=None,
        layers=layers,
        replicated_attention={
            i: {"q_b_full": object(), "output_full": object(), "sink_full": object()} for i in range(20)
        },
        shard=TensorParallelShard(1, world_size),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
    )
    residual = _CudaDeviceTensorProxy(
        torch.empty((tokens, 4, 5120), dtype=torch.bfloat16, device="meta"), torch.device("cuda", 0)
    )
    scratch = SimpleNamespace(
        embedding=torch.empty((tokens, 5120), dtype=torch.bfloat16, device="meta"),
        residual=residual,
        attention=SimpleNamespace(
            output=torch.empty((tokens, 5120), dtype=torch.bfloat16, device="meta"),
            window_values=torch.empty((tokens, 512), dtype=torch.bfloat16, device="meta"),
        ),
        attention_output=torch.empty((tokens, 5120), dtype=torch.bfloat16, device="meta"),
        attention_hc=SimpleNamespace(normalized=torch.empty((tokens, 5120), dtype=torch.bfloat16, device="meta")),
        hidden=torch.empty((1, 5120), dtype=torch.bfloat16, device="meta"),
        local_logits=torch.empty((1, 16), dtype=torch.float32, device="meta"),
        logits=torch.empty((1, 16), dtype=torch.float32, device="meta"),
    )
    metadata = Metadata.allocate(tokens, 1, max(2, tokens // 128 + 2), "cpu")
    metadata.lengths.fill_(tokens)
    metadata.live_counts.copy_(torch.tensor([tokens, 1], dtype=torch.int32))
    workspace = ScratchArena("cpu", overlap=overlap)
    if with_engram_overlap:
        workspace._auxiliary_stream = SimpleNamespace(cuda_stream=17)
    registered_parallel = []
    orig_register_parallel = workspace.register_parallel

    def _track_register_parallel(a, b, *, reserve_sms=0):
        registered_parallel.append((a, b, reserve_sms))
        return orig_register_parallel(a, b, reserve_sms=reserve_sms)

    workspace.register_parallel = _track_register_parallel

    with _CudaDeviceMetaMode():
        dec = decoder.PreparedDecoder(
            weights,
            None,
            scratch,
            metadata,
            None,
            mode="prefill",
            runtime=rt,
            vocabulary_runtime=None,
            coordinator=None,
            session=object(),
            name=f"test_roce_asym_{world_size}_{tokens}",
            workspace=workspace,
            encoder_only=encoder_only,
            row_shard_prefill=True,
            row_shard_attention=row_shard_attention,
            policy=policy,
        )
    return dec, built_layers, built_boundaries, registered_parallel


# ---------------------------------------------------------------------------
# 1. Policy resolution and PreparedDecoder selection tests
# ---------------------------------------------------------------------------


def test_sm121_roce_policy_resolves_roce_asym_half_attn_for_tp4_and_tp3():
    tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=8192,
        row_shard_prefill=True,
        row_shard_attention=True,
        is_sm121=True,
        is_roce=True,
    )
    tp3 = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=7680,
        row_shard_prefill=True,
        row_shard_attention=True,
        is_sm121=True,
        is_roce=True,
    )
    no_rsa = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=8192,
        row_shard_prefill=True,
        row_shard_attention=False,
        is_sm121=True,
        is_roce=True,
    )
    sm120_roce = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=8192,
        row_shard_prefill=True,
        row_shard_attention=True,
        is_sm121=False,
        is_roce=True,
    )
    pcie = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=8192,
        row_shard_prefill=True,
        row_shard_attention=True,
        is_roce=False,
    )
    assert tp4.prefill.roce_asym_half_attn is True
    assert tp3.prefill.roce_asym_half_attn is True
    assert no_rsa.prefill.roce_asym_half_attn is False
    assert sm120_roce.prefill.roce_asym_half_attn is False
    assert pcie.prefill.roce_asym_half_attn is False


@pytest.mark.parametrize(
    ("world_size", "tokens", "expected_st_h", "encoder_only"),
    [
        pytest.param(4, 8192, 1024, True, id="tp4-8192-encoder-only"),
        pytest.param(4, 8192, 1024, False, id="tp4-8192-packed"),
        pytest.param(3, 7680, 1280, True, id="tp3-7680-encoder-only"),
    ],
)
def test_prepared_decoder_enables_roce_asym_for_tp4_8k_and_tp3_7680(
    monkeypatch, world_size, tokens, expected_st_h, encoder_only
):
    policy = DeepSeek41TP3Policy.resolve(
        world_size=world_size,
        prefill_chunk_size=tokens,
        row_shard_prefill=True,
        row_shard_attention=True,
        is_sm121=True,
        is_roce=True,
    )
    dec, layers, boundaries, reg_parallel = _build_decoder(
        monkeypatch,
        world_size=world_size,
        tokens=tokens,
        policy=policy,
        encoder_only=encoder_only,
        with_engram_overlap=True,
    )
    assert dec.row_shard_dma is False
    assert dec.row_shard_roce is True
    assert dec.row_shard_roce_asym is True
    assert dec.row_shard_roce_attn is False
    assert dec.shard_tokens == expected_st_h
    assert dec.half_tokens == tokens // 2

    enc_layers = layers[:20]
    assert all(layer.row_shard_roce and layer.row_shard_roce_asym and not layer.row_shard_dma for layer in enc_layers)
    for layer in enc_layers:
        expected_attn_mode = "mla_wo" if layer.index in (2, 8, 14) else "full"
        assert layer.pipelined_attn == expected_attn_mode
        assert len(layer.shard_rows) == 4
        # Flush before Engram consumers (L1, L14) and before decoder_start boundary (L20).
        expected_defer = layer.index not in (0, 13, 19)
        assert layer.defer_mlp_b is expected_defer
        expected_has_prev = layer.index > 0 and (layer.index - 1) not in (0, 13, 19)
        assert (layer.prev_cr_mlp_1 is not None) is expected_has_prev

    # Deferred prev_cr_mlp_1 plans must be registered parallel with next layer attention and FFN prep plans.
    for layer in enc_layers:
        if layer.prev_cr_mlp_1 is not None:
            prev_plan = layer.prev_cr_mlp_1.reduce.plan
            assert any(a is prev_plan and b is layer.attn_plan and sms > 0 for a, b, sms in reg_parallel)
            assert any(a is prev_plan and b is layer.prep_plan and sms > 0 for a, b, sms in reg_parallel)

    # Boundary uses half-batch tuple layout while preserving true RoCE transport flags.
    assert len(boundaries) == 1
    assert boundaries[0].row_shard_dma is False
    assert boundaries[0].row_shard_roce is True
    assert boundaries[0].half_batch_row_shard is True
    assert boundaries[0].deferred_mlp_reduce is None

    # Engram overlaps still attach to preceding encoder layers.
    assert 0 in dec.ffn_engram_overlaps
    assert 13 in dec.ffn_engram_overlaps
    assert set(dec.engram_consumers) == {1, 14}


def test_prepared_decoder_roce_asym_chunk_thresholds_and_fallbacks(monkeypatch):
    policy = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=8192,
        row_shard_prefill=True,
        row_shard_attention=True,
        is_sm121=True,
        is_roce=True,
    )
    # Below 2048 tokens stays single-pass row_shard_roce.
    for small_tokens in (512, 1024):
        dec_small, layers_small, boundaries_small, _ = _build_decoder(
            monkeypatch, world_size=4, tokens=small_tokens, policy=policy, encoder_only=True
        )
        assert dec_small.row_shard_dma is False
        assert dec_small.row_shard_roce is True
        assert dec_small.row_shard_roce_asym is False
        assert dec_small.row_shard_roce_attn is True
        assert dec_small.shard_tokens == small_tokens // 4
        assert all(not layer.row_shard_roce_asym and layer.pipelined_attn is None for layer in layers_small)
        assert boundaries_small[0].row_shard_roce is True and boundaries_small[0].row_shard_dma is False
        assert boundaries_small[0].half_batch_row_shard is False

    # 16384 tokens on SM121 enters full half-chunk row_shard_dma overlap.
    dec_16k, layers_16k, boundaries_16k, _ = _build_decoder(
        monkeypatch, world_size=4, tokens=16384, policy=policy, encoder_only=True
    )
    assert dec_16k.row_shard_dma is True
    assert dec_16k.row_shard_roce is False
    assert dec_16k.row_shard_roce_asym is False
    assert all(layer.row_shard_dma and layer.pipelined_ffn for layer in layers_16k)
    assert boundaries_16k[0].row_shard_dma is True
    assert boundaries_16k[0].row_shard_roce is False
    assert boundaries_16k[0].half_batch_row_shard is True

    # Without overlap or replicated attention, 8192 falls back cleanly.
    dec_no_ov, _, _, _ = _build_decoder(
        monkeypatch, world_size=4, tokens=8192, policy=policy, overlap=False, encoder_only=True
    )
    assert dec_no_ov.row_shard_roce is True
    assert dec_no_ov.row_shard_roce_asym is False

    dec_no_rsa, _, _, _ = _build_decoder(
        monkeypatch, world_size=4, tokens=8192, policy=policy, row_shard_attention=False, encoder_only=True
    )
    assert dec_no_rsa.row_shard_roce is True
    assert dec_no_rsa.row_shard_roce_asym is False


@pytest.mark.parametrize(
    ("row_shard_roce_asym", "defer_mlp_b", "ffn_overlaps_roce", "pipe_blocks", "expected_reserve"),
    [
        pytest.param(True, True, False, 4, 0, id="asym-defer-mlp-b-honors-ffn-overlaps-false"),
        pytest.param(True, True, True, 4, 4, id="asym-defer-mlp-b-honors-ffn-overlaps-true"),
        pytest.param(True, True, True, 8, 8, id="asym-defer-mlp-b-pipe8-honors-ffn-overlaps-true"),
        pytest.param(True, False, False, 4, 0, id="asym-no-defer-mlp-b-honors-ffn-overlaps-false"),
        pytest.param(True, False, True, 4, 4, id="asym-no-defer-mlp-b-honors-ffn-overlaps-true"),
        pytest.param(False, False, False, 4, 0, id="plain-roce-honors-ffn-overlaps-false"),
    ],
)
def test_prepared_layer_roce_asym_defer_mlp_b_honors_ffn_overlaps_roce(
    monkeypatch,
    row_shard_roce_asym,
    defer_mlp_b,
    ffn_overlaps_roce,
    pipe_blocks,
    expected_reserve,
):
    """PreparedLayer preserves ffn_overlaps_roce SM reservation on routed experts even when
    row_shard_roce_asym defers cr_mlp_1, because cr_mlp_1 runs in layer L+1 rather than
    alongside layer L's routed experts.
    """
    expert_calls = []

    class _FakeRocePipeRuntime(_FakeRoceRuntime):
        def __init__(self):
            super().__init__(world_size=4)
            self.pipe_blocks = pipe_blocks

        def plan_reduce_scatter(self, source, *, out):
            return SimpleNamespace(memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0))

    rt = _FakeRocePipeRuntime()
    monkeypatch.setattr(recipe_collectives, "_roce", lambda runtime: isinstance(runtime, _FakeRoceRuntime))
    monkeypatch.setattr(
        recipe_collectives, "row_shard_surfaces", lambda runtime: isinstance(runtime, _FakeRoceRuntime)
    )
    monkeypatch.setattr(decoder, "row_shard_surfaces", recipe_collectives.row_shard_surfaces)
    monkeypatch.setattr(recipe_collectives, "declare", lambda *args, **kwargs: None)
    monkeypatch.setattr(recipe_collectives, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: list(range(rt.world_size)))
    monkeypatch.setattr(
        recipe_collectives,
        "_roce_plan",
        lambda runtime, coord, surface: SimpleNamespace(
            request=lambda **kw: None,
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0),
        ),
    )

    class _StubComponent:
        plan = None
        single = True
        kv_pack_cols = 576
        up_projection = SimpleNamespace(plan=None)
        down_projection = SimpleNamespace(plan=None)
        activation_plan = None

        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace(name=kwargs.get("name", "stub"))

        def plans(self):
            return (self.plan,)

        def functional(self, **kwargs):
            return self

    class _SpyRoutedExperts:
        def __init__(self, *args, workspace=None, reserve_sms=0, **kwargs):
            self.plan = SimpleNamespace(name=kwargs.get("name", "experts"))
            expert_calls.append({"reserve_sms": reserve_sms, "kwargs": dict(kwargs)})
            if isinstance(workspace, ScratchArena):
                workspace.register_cooperative_plan(self.plan, reserve_sms=reserve_sms)

        def functional(self, **kwargs):
            return self

    for attr in (
        "PreparedMHC",
        "PreparedAttention",
        "UnquantizedProjection",
        "PreparedRouter",
        "PreparedMLP",
    ):
        monkeypatch.setattr(decoder, attr, _StubComponent)
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", _SpyRoutedExperts)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)

    text = dict(
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        swiglu_limit=10.0,
    )
    weights = SimpleNamespace(
        engram=None,
        attention=None,
        experts=SimpleNamespace(
            vision_correction=None,
            router=None,
            correction=None,
            experts=SimpleNamespace(num_experts=384),
            shared=None,
        ),
    )
    tokens = 2048
    scratch = decoder.Scratch.allocate(tokens, 1, 4, "meta")
    metadata = SimpleNamespace(
        token_ids=torch.empty(tokens, dtype=torch.int64, device="meta"),
        live_counts=torch.empty(2, dtype=torch.int32, device="meta"),
    )
    if row_shard_roce_asym:
        shard_size = tokens // (2 * rt.world_size)
        shard_rows = (
            torch.empty(shard_size, dtype=torch.int64, device="meta"),
            torch.empty(shard_size, dtype=torch.int64, device="meta"),
            torch.empty(1, dtype=torch.int32, device="meta"),
            torch.empty(1, dtype=torch.int32, device="meta"),
        )
    else:
        shard_size = tokens // rt.world_size
        shard_rows = (
            torch.empty(shard_size, dtype=torch.int64, device="meta"),
            torch.empty(1, dtype=torch.int32, device="meta"),
        )

    workspace = ScratchArena("cpu", overlap=True)
    workspace._auxiliary_stream = SimpleNamespace(cuda_stream=29)
    layer = decoder.PreparedLayer(
        3,
        weights,
        None,
        scratch,
        metadata,
        SimpleNamespace(config=SimpleNamespace(text=text)),
        None,
        shard=TensorParallelShard(1, rt.world_size),
        mode="prefill",
        runtime=rt,
        coordinator=SimpleNamespace(hosts=()),
        session=object(),
        name="layer3",
        workspace=workspace,
        carry=False,
        defer_post=True,
        pipelined_ffn=False,
        pipelined_attn="full" if row_shard_roce_asym else None,
        defer_mlp_b=defer_mlp_b,
        row_shard_roce=True,
        row_shard_roce_asym=row_shard_roce_asym,
        shard_rows=shard_rows,
        replicated_attention={"q_b_full": object()} if row_shard_roce_asym else None,
        ffn_overlaps_roce=ffn_overlaps_roce,
    )

    assert len(expert_calls) == 1
    assert expert_calls[0]["reserve_sms"] == expected_reserve
    if "exact_reserve_sms" in expert_calls[0]["kwargs"]:
        assert expert_calls[0]["kwargs"]["exact_reserve_sms"] is (expected_reserve == 0)
    assert id(layer.experts.plan) not in workspace._parallel_reserve_sms
    if row_shard_roce_asym:
        assert len(layer.shard_prep_plans) > 0
    else:
        assert layer.shard_prep_plans == ()
    if row_shard_roce_asym and defer_mlp_b:
        assert isinstance(layer.cr_mlp_1, ConcurrentReduceScatter)
        assert workspace._parallel_reserve_sms[id(layer.attention.plan)] == pipe_blocks
    else:
        assert layer.cr_mlp_1 is None


# ---------------------------------------------------------------------------
# 2. _lower_storage DAG & single-flight RoCE anchoring tests
# ---------------------------------------------------------------------------


def _make_concurrent_gather_stub(shape, handle, stream_handle=41):
    cgs = object.__new__(ConcurrentGatherShards)
    cgs.gather = SimpleNamespace(
        output=None,
        output_layout=(shape, (shape[1], 1), torch.bfloat16),
        concurrent_input=None,
        handle=handle,
    )
    cgs.stream_handle = stream_handle
    return cgs


def _make_concurrent_rs_stub(shape, handle, stream_handle=41):
    crs = object.__new__(ConcurrentReduceScatter)
    crs.reduce = SimpleNamespace(
        output=None,
        output_layout=(shape, (shape[1], 1), torch.bfloat16),
        concurrent_input=None,
        handle=handle,
    )
    crs.stream_handle = stream_handle
    return crs


def _make_serial_gather_stub(shape, handle):
    gs = object.__new__(PreparedGatherShards)
    gs.single = False
    gs.pcie = False
    gs.roce = True
    gs.output = None
    gs.output_layout = (shape, (shape[1], 1), torch.bfloat16)
    gs.handle = handle
    return gs


def _make_serial_rs_stub(shape, handle):
    rs = object.__new__(PreparedReduceScatter)
    rs.single = False
    rs.pcie = False
    rs.roce = True
    rs.output = None
    rs.output_layout = (shape, (shape[1], 1), torch.bfloat16)
    rs.handle = handle
    return rs


@pytest.mark.parametrize(
    ("pipelined_attn", "with_index_side", "with_engram_overlap"),
    [
        pytest.param("full", False, False, id="full-steady-state"),
        pytest.param("full", False, True, id="full-with-ffn-engram-overlap"),
        pytest.param("mla_wo", False, False, id="mla-wo-no-index-side"),
        pytest.param("mla_wo", True, False, id="mla-wo-with-index-side"),
    ],
)
def test_roce_asym_half_attn_lower_storage_dag_and_single_flight_ordering(
    pipelined_attn, with_index_side, with_engram_overlap
):
    world = 4
    tokens = 16
    h = tokens // 2
    st_h = h // world
    d = 16
    kv_cols = 32 if pipelined_attn == "mla_wo" else 8
    meta_cols = 8

    # Distinct tags to identify every main-stream compute stage in the lowered call table.
    TAG_ATTN_HC = (10, 20)
    TAG_QKV_A = (11, 21)
    TAG_Q_B = (12, 22)
    TAG_MLA_WO = (13, 23)
    TAG_FFN_HC = (14, 24)
    TAG_FFN_PREP = (15, 25)
    TAG_W4A8 = 30
    TAG_ENGRAM_LOOKUP = 31

    H_KV0 = 1001
    H_PREV_MLP1 = 1002
    H_KV1 = 1003
    H_FFN_VALS0 = 1004
    H_FFN_META0 = 1005
    H_FFN_VALS1 = 1006
    H_FFN_META1 = 1007
    H_ENGRAM = 1008
    H_MLP0 = 1009

    hc_call_idx = [0]
    ffn_hc_idx = [0]
    prep_idx = [0]

    def fake_attention_hc(mlp_in, res_in, post_in, comb_in, *, pre_mix, pre_out):
        half = hc_call_idx[0]
        hc_call_idx[0] += 1
        norm = torch.empty((st_h, d), dtype=torch.bfloat16)
        _test_op1(mlp_in, norm, TAG_ATTN_HC[half])
        return res_in, post_in, comb_in, norm

    def fake_ffn_hc(att_in, res_in, post_in, comb_in, *, pre_mix, pre_out):
        half = ffn_hc_idx[0]
        ffn_hc_idx[0] += 1
        norm = torch.empty((st_h, d), dtype=torch.bfloat16)
        _test_op1(att_in, norm, TAG_FFN_HC[half])
        return res_in, post_in, comb_in, norm

    def fake_prepare_ffn_shard(norm_sh, mask, valid):
        half = prep_idx[0]
        prep_idx[0] += 1
        vals = torch.empty((st_h, d), dtype=torch.bfloat16)
        meta = torch.empty((st_h, meta_cols), dtype=torch.bfloat16)
        _test_op1_two_out(norm_sh, vals, meta, TAG_FFN_PREP[half])
        return vals, meta

    def fake_run_ffn_gathered(vals_full, meta_full, **kwargs):
        partial = torch.empty((tokens, d), dtype=torch.bfloat16)
        _test_op2(vals_full, meta_full, partial, TAG_W4A8)
        return partial, meta_full

    class FakeAttention:
        mode = "prefill"
        index_side = object() if with_index_side else None

        def init_window_cache(self, metadata, device):
            return torch.empty((1, 8), dtype=torch.uint8, device=device)

        def commit(self, lengths, records, metadata):
            return None

        def run_shard_qkv_q(self, norm_sh, *, indices, shard_rows, on_kv_ready=None, half_idx=0, **kw):
            q_low = torch.empty((st_h, d), dtype=torch.bfloat16)
            kv_sh = torch.empty((st_h, kv_cols), dtype=torch.bfloat16)
            _test_op1_two_out(norm_sh, q_low, kv_sh, TAG_QKV_A[half_idx])
            if on_kv_ready is not None:
                on_kv_ready(q_low, kv_sh)
            q_out = torch.empty((st_h, d), dtype=torch.bfloat16)
            _test_op1(q_low, q_out, TAG_Q_B[half_idx])
            return q_out, kv_sh, None

        def run_shard_mla_wo_local(self, norm_sh, *, indices, shard_rows, on_kv_ready=None, half_idx=0, **kw):
            q_low = torch.empty((st_h, d), dtype=torch.bfloat16)
            kv_sh = torch.empty((st_h, kv_cols), dtype=torch.bfloat16)
            _test_op1_two_out(norm_sh, q_low, kv_sh, TAG_QKV_A[half_idx])
            if with_index_side:
                # Simulate index_side.start reading q_low before on_kv_ready.
                side_tmp = torch.empty((st_h, d), dtype=torch.bfloat16)
                _test_op1(q_low, side_tmp, 900 + half_idx)
            if on_kv_ready is not None:
                on_kv_ready(q_low, kv_sh)
            q_out = torch.empty((st_h, d), dtype=torch.bfloat16)
            _test_op1(q_low, q_out, TAG_Q_B[half_idx])
            if with_index_side:
                return q_out, kv_sh, q_out, q_out, None, None
            return q_out, kv_sh, q_out, q_out, None

        def run_shard_mla_wo(self, q, kv_full, metadata, selection, *, half_idx=0, **kw):
            att_out = torch.empty((st_h, d), dtype=torch.bfloat16)
            _test_op2(q, kv_full, att_out, TAG_MLA_WO[half_idx])
            return att_out

        def run_shard_mla_wo_source(self, q, kv_full, iq, iw, metadata, selection, *, half_idx=0, **kw):
            att_out = torch.empty((st_h, d), dtype=torch.bfloat16)
            _test_op2(q, kv_full, att_out, TAG_MLA_WO[half_idx])
            return att_out, None

    layer = object.__new__(decoder.PreparedLayer)
    layer.shard_tokens = st_h
    layer.half_tokens = h
    layer.tokens = tokens
    layer.world_size = world
    layer.steering = None
    layer.engram = None
    layer.has_image_mask = False
    layer.attn_hc_emit_mxfp8 = False
    layer.pipelined_attn = pipelined_attn
    layer.defer_mlp_b = True
    layer.post = None
    layer.shard_rows_a = torch.arange(0, st_h, dtype=torch.int64)
    layer.shard_rows_b = torch.arange(h, h + st_h, dtype=torch.int64)
    layer.shard_offset_a = torch.tensor([0], dtype=torch.int32)
    layer.shard_offset_b = torch.tensor([h], dtype=torch.int32)
    layer.attention_hc = fake_attention_hc
    layer.ffn_hc = fake_ffn_hc
    layer._prepare_ffn_shard = fake_prepare_ffn_shard
    layer._run_ffn_gathered = fake_run_ffn_gathered
    layer.attention = FakeAttention()
    layer.cr_kv_gather_0 = _make_concurrent_gather_stub((h, kv_cols), H_KV0)
    layer.prev_cr_mlp_1 = _make_concurrent_rs_stub((st_h, d), H_PREV_MLP1)
    layer.cr_kv_gather_1 = _make_concurrent_gather_stub((h, kv_cols), H_KV1)
    layer.cr_ffn_vals_0 = _make_concurrent_gather_stub((h, d), H_FFN_VALS0)
    layer.cr_ffn_meta_0 = _make_concurrent_gather_stub((h, meta_cols), H_FFN_META0)
    layer.ffn_vals_1 = _make_serial_gather_stub((h, d), H_FFN_VALS1)
    layer.ffn_meta_1 = _make_serial_gather_stub((h, meta_cols), H_FFN_META1)
    layer.mlp_reduce_0 = _make_serial_rs_stub((st_h, d), H_MLP0)
    layer.mlp_reduce_1 = _make_serial_rs_stub((st_h, d), 1010)

    engram_overlaps = None
    if with_engram_overlap:
        cr_eng = _make_concurrent_gather_stub((tokens, 8), H_ENGRAM)

        class FakeEngramPrep:
            def lookup_local(self, dep, meta):
                out = torch.empty((st_h, 8), dtype=torch.bfloat16)
                _test_op1(dep, out, TAG_ENGRAM_LOOKUP)
                return out

        engram_state = {"chunks": []}
        engram_overlaps = ((FakeEngramPrep(), cr_eng, (0, st_h), engram_state, True),)

    mlp_a_in = torch.zeros((st_h, d), dtype=torch.bfloat16)
    res_a_in = torch.zeros((st_h, 4, d), dtype=torch.bfloat16)
    post_a_in = torch.zeros((st_h, 4), dtype=torch.bfloat16)
    comb_a_in = torch.zeros((st_h, 4, 4), dtype=torch.bfloat16)
    partial_b_prev = torch.zeros((h, d), dtype=torch.bfloat16)
    res_b_in = torch.zeros((st_h, 4, d), dtype=torch.bfloat16)
    post_b_in = torch.zeros((st_h, 4), dtype=torch.bfloat16)
    comb_b_in = torch.zeros((st_h, 4, 4), dtype=torch.bfloat16)
    pre_mix_a = torch.zeros((st_h, 4), dtype=torch.bfloat16)
    pre_mix_b = torch.zeros((st_h, 4), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        live_counts=torch.tensor([tokens], dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
    )

    def traced():
        hc_call_idx[0] = ffn_hc_idx[0] = prep_idx[0] = 0
        inc_out, _, _, _ = layer._run_row_shard_roce_asym(
            (mlp_a_in, res_a_in, post_a_in, comb_a_in, partial_b_prev, res_b_in, post_b_in, comb_b_in),
            (pre_mix_a, pre_mix_b),
            metadata,
            None,
            ((None, None), None, None),
            ffn_engram_overlaps=engram_overlaps,
            shard_inputs=SimpleNamespace(),
        )
        return inc_out[0], inc_out[4]

    lowered_ops, call_records, node_rw, adj = _trace_storage_dag(traced)

    # Zero flare::snapshot across every op, including mla_wo + index_side.
    assert "flare::snapshot" not in lowered_ops, f"unexpected flare::snapshot in {lowered_ops}"

    def _find_call(op_name, *, tag=None, handle=None):
        matches = []
        for idx, name, leaves in call_records:
            if name != op_name:
                continue
            if tag is not None and (not leaves or leaves[-1] != tag):
                continue
            if handle is not None and handle not in leaves:
                continue
            matches.append(idx)
        assert len(matches) == 1, f"expected 1 call for {(op_name, tag, handle)}, got {matches}"
        return matches[0]

    def _find_join_for(start_idx, join_op_name):
        start_writes = node_rw[start_idx][1]
        matches = [
            idx
            for idx, name, _ in call_records
            if name == join_op_name and idx > start_idx and bool(node_rw[idx][1] & start_writes)
        ]
        assert len(matches) == 1, f"expected 1 {join_op_name} matching start {start_idx}, got {matches}"
        return matches[0]

    s_kv0 = _find_call("flare::start_gather_shards", handle=H_KV0)
    j_kv0 = _find_join_for(s_kv0, "flare::join_gather_shards")
    s_mlp1 = _find_call("flare::start_reduce_scatter", handle=H_PREV_MLP1)
    j_mlp1 = _find_join_for(s_mlp1, "flare::join_reduce_scatter")
    s_kv1 = _find_call("flare::start_gather_shards", handle=H_KV1)
    j_kv1 = _find_join_for(s_kv1, "flare::join_gather_shards")
    s_ffn_v0 = _find_call("flare::start_gather_shards", handle=H_FFN_VALS0)
    j_ffn_v0 = _find_join_for(s_ffn_v0, "flare::join_gather_shards")
    s_ffn_m0 = _find_call("flare::start_gather_shards", handle=H_FFN_META0)
    j_ffn_m0 = _find_join_for(s_ffn_m0, "flare::join_gather_shards")
    op_ffn_v1 = _find_call("flare::roce_gather_shards_dep", handle=H_FFN_VALS1)
    op_ffn_m1 = _find_call("flare::roce_gather_shards_dep", handle=H_FFN_META1)
    op_mlp0 = _find_call(
        "flare::roce_reduce_scatter_dep" if with_engram_overlap else "flare::roce_reduce_scatter", handle=H_MLP0
    )

    op_qb0 = _find_call("flare::test_roce_asym_op1", tag=TAG_Q_B[0])
    op_mla0 = _find_call("flare::test_roce_asym_op2", tag=TAG_MLA_WO[0])
    op_prep0 = _find_call("flare::test_roce_asym_op1_two_out", tag=TAG_FFN_PREP[0])
    op_hc1 = _find_call("flare::test_roce_asym_op1", tag=TAG_ATTN_HC[1])
    op_qb1 = _find_call("flare::test_roce_asym_op1", tag=TAG_Q_B[1])
    op_mla1 = _find_call("flare::test_roce_asym_op2", tag=TAG_MLA_WO[1])
    op_prep1 = _find_call("flare::test_roce_asym_op1_two_out", tag=TAG_FFN_PREP[1])
    op_w4a8 = _find_call("flare::test_roce_asym_op2", tag=TAG_W4A8)

    # Strict single-flight RoCE ordering: no two RoCE collectives overlap on the wire.
    assert _has_dep_path(adj, j_kv0, s_mlp1)
    assert _has_dep_path(adj, j_mlp1, op_hc1)
    assert _has_dep_path(adj, j_mlp1, s_kv1)
    assert _has_dep_path(adj, j_kv1, s_ffn_v0)
    assert _has_dep_path(adj, s_ffn_v0, s_ffn_m0)
    assert _has_dep_path(adj, j_ffn_v0, j_ffn_m0)
    assert _has_dep_path(adj, j_ffn_m0, op_ffn_v1)
    assert _has_dep_path(adj, op_ffn_v1, op_ffn_m1)
    assert _has_dep_path(adj, op_ffn_m1, op_w4a8)
    assert _has_dep_path(adj, op_w4a8, op_mlp0)

    # Confirmed compute/communication overlap for every concurrent RoCE phase.
    if not with_index_side:
        assert _has_dep_path(adj, s_kv0, op_qb0)
        assert _has_dep_path(adj, s_kv1, op_qb1)
    assert not _has_dep_path(adj, j_kv0, op_qb0)
    assert _has_dep_path(adj, op_qb0, j_kv0)

    assert _has_dep_path(adj, s_mlp1, op_mla0)
    assert not _has_dep_path(adj, j_mlp1, op_mla0)
    assert not _has_dep_path(adj, j_mlp1, op_prep0)
    assert _has_dep_path(adj, op_prep0, j_mlp1)

    assert not _has_dep_path(adj, j_kv1, op_qb1)
    assert _has_dep_path(adj, op_qb1, j_kv1)

    assert _has_dep_path(adj, s_ffn_v0, op_mla1)
    assert _has_dep_path(adj, s_ffn_m0, op_mla1)
    assert not _has_dep_path(adj, j_ffn_v0, op_mla1)
    assert not _has_dep_path(adj, j_ffn_m0, op_prep1)
    assert _has_dep_path(adj, op_prep1, j_ffn_v0)

    if with_engram_overlap:
        s_eng = _find_call("flare::start_gather_shards", handle=H_ENGRAM)
        j_eng = _find_join_for(s_eng, "flare::join_gather_shards")
        assert _has_dep_path(adj, op_ffn_m1, s_eng)
        assert _has_dep_path(adj, s_eng, op_w4a8)
        assert not _has_dep_path(adj, j_eng, op_w4a8)
        assert _has_dep_path(adj, op_w4a8, j_eng)
        assert _has_dep_path(adj, j_eng, op_mlp0)


@pytest.mark.parametrize(
    "with_post",
    [
        pytest.param(False, id="steered-8-tuple-handoff"),
        pytest.param(True, id="post-2-tuple-handoff"),
    ],
)
def test_roce_asym_non_deferred_handoff_orders_mlp_reduce_1_before_next_kv_gather_0(with_post):
    """When layer L runs synchronous mlp_reduce_1 (defer_mlp_b=False) and layer L+1 has no
    Engram consumer, layer L+1's cr_kv_gather_0 depends on inc_b[0] with zero flare::snapshot.
    """
    world = 4
    tokens = 16
    h = tokens // 2
    st_h = h // world
    d = 16
    kv_cols = 8
    meta_cols = 8

    H_L0_MLP1 = 2010
    H_L1_KV0 = 2101

    def _make_layer(handle_base: int, *, defer_mlp_b: bool, has_post: bool):
        hc_idx = [0]
        ffn_hc_idx = [0]
        prep_idx = [0]

        def fake_attention_hc(*inc, pre_mix, pre_out):
            half = hc_idx[0]
            hc_idx[0] += 1
            if len(inc) == 4:
                mlp_in, res_in, post_in, comb_in = inc
                norm = torch.empty((st_h, d), dtype=torch.bfloat16)
                _test_op1(mlp_in, norm, handle_base + 10 + half)
                return res_in, post_in, comb_in, norm
            res_in = inc[0]
            norm = torch.empty((st_h, d), dtype=torch.bfloat16)
            _test_op1(res_in[:, 0, :], norm, handle_base + 10 + half)
            return (
                res_in,
                torch.zeros((st_h, 4), dtype=torch.bfloat16),
                torch.zeros((st_h, 4, 4), dtype=torch.bfloat16),
                norm,
            )

        def fake_ffn_hc(att_in, res_in, post_in, comb_in, *, pre_mix, pre_out):
            half = ffn_hc_idx[0]
            ffn_hc_idx[0] += 1
            norm = torch.empty((st_h, d), dtype=torch.bfloat16)
            _test_op1(att_in, norm, handle_base + 20 + half)
            return res_in, post_in, comb_in, norm

        def fake_prepare_ffn_shard(norm_sh, mask, valid):
            half = prep_idx[0]
            prep_idx[0] += 1
            vals = torch.empty((st_h, d), dtype=torch.bfloat16)
            meta = torch.empty((st_h, meta_cols), dtype=torch.bfloat16)
            _test_op1_two_out(norm_sh, vals, meta, handle_base + 30 + half)
            return vals, meta

        def fake_run_ffn_gathered(vals_full, meta_full, **kwargs):
            partial = torch.empty((tokens, d), dtype=torch.bfloat16)
            _test_op2(vals_full, meta_full, partial, handle_base + 40)
            return partial, meta_full

        def fake_post(mlp_in, res_in, post_in, comb_in):
            flat_out = torch.empty((st_h, d), dtype=torch.bfloat16)
            _test_op2(mlp_in, res_in[:, 0, :], flat_out, handle_base + 50)
            return flat_out[:, None, :].expand(-1, 4, -1).contiguous()

        class FakeAttention:
            mode = "prefill"
            index_side = None

            def init_window_cache(self, metadata, device):
                return torch.empty((1, 8), dtype=torch.uint8, device=device)

            def commit(self, lengths, records, metadata):
                return None

            def run_shard_qkv_q(self, norm_sh, *, indices, shard_rows, on_kv_ready=None, half_idx=0, **kw):
                q_low = torch.empty((st_h, d), dtype=torch.bfloat16)
                kv_sh = torch.empty((st_h, kv_cols), dtype=torch.bfloat16)
                _test_op1_two_out(norm_sh, q_low, kv_sh, handle_base + 60 + half_idx)
                if on_kv_ready is not None:
                    on_kv_ready(q_low, kv_sh)
                q_out = torch.empty((st_h, d), dtype=torch.bfloat16)
                _test_op1(q_low, q_out, handle_base + 70 + half_idx)
                return q_out, kv_sh, None

            def run_shard_mla_wo(self, q, kv_full, metadata, selection, *, half_idx=0, **kw):
                att_out = torch.empty((st_h, d), dtype=torch.bfloat16)
                _test_op2(q, kv_full, att_out, handle_base + 80 + half_idx)
                return att_out

        layer = object.__new__(decoder.PreparedLayer)
        layer.shard_tokens = st_h
        layer.half_tokens = h
        layer.tokens = tokens
        layer.world_size = world
        layer.steering = None
        layer.engram = None
        layer.has_image_mask = False
        layer.attn_hc_emit_mxfp8 = False
        layer.pipelined_attn = "full"
        layer.defer_mlp_b = defer_mlp_b
        layer.post = fake_post if has_post else None
        layer.prev_cr_mlp_1 = None
        layer.shard_rows_a = torch.arange(0, st_h, dtype=torch.int64)
        layer.shard_rows_b = torch.arange(h, h + st_h, dtype=torch.int64)
        layer.shard_offset_a = torch.tensor([0], dtype=torch.int32)
        layer.shard_offset_b = torch.tensor([h], dtype=torch.int32)
        layer.attention_hc = fake_attention_hc
        layer.ffn_hc = fake_ffn_hc
        layer._prepare_ffn_shard = fake_prepare_ffn_shard
        layer._run_ffn_gathered = fake_run_ffn_gathered
        layer.attention = FakeAttention()
        layer.cr_kv_gather_0 = _make_concurrent_gather_stub((h, kv_cols), handle_base + 1)
        layer.cr_kv_gather_1 = _make_concurrent_gather_stub((h, kv_cols), handle_base + 3)
        layer.cr_ffn_vals_0 = _make_concurrent_gather_stub((h, d), handle_base + 4)
        layer.cr_ffn_meta_0 = _make_concurrent_gather_stub((h, meta_cols), handle_base + 5)
        layer.ffn_vals_1 = _make_serial_gather_stub((h, d), handle_base + 6)
        layer.ffn_meta_1 = _make_serial_gather_stub((h, meta_cols), handle_base + 7)
        layer.mlp_reduce_0 = _make_serial_rs_stub((st_h, d), handle_base + 9)
        layer.mlp_reduce_1 = _make_serial_rs_stub((st_h, d), handle_base + 10)
        return layer, (hc_idx, ffn_hc_idx, prep_idx)

    layer0, c0 = _make_layer(2000, defer_mlp_b=False, has_post=with_post)
    layer1, c1 = _make_layer(2100, defer_mlp_b=True, has_post=False)

    res_a0 = torch.zeros((st_h, 4, d), dtype=torch.bfloat16)
    res_b0 = torch.zeros((st_h, 4, d), dtype=torch.bfloat16)
    pre_mix_a = torch.zeros((st_h, 4), dtype=torch.bfloat16)
    pre_mix_b = torch.zeros((st_h, 4), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        live_counts=torch.tensor([tokens], dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
    )

    def traced():
        for counter in (*c0, *c1):
            counter[0] = 0
        inc0, mix0, _, sel0 = layer0._run_row_shard_roce_asym(
            (res_a0, res_b0),
            (pre_mix_a, pre_mix_b),
            metadata,
            None,
            ((None, None), None, None),
            shard_inputs=SimpleNamespace(),
        )
        inc1, _, _, _ = layer1._run_row_shard_roce_asym(
            inc0,
            mix0,
            metadata,
            None,
            sel0,
            shard_inputs=SimpleNamespace(),
        )
        return inc1[0], inc1[4]

    lowered_ops, call_records, _, adj = _trace_storage_dag(traced)
    assert "flare::snapshot" not in lowered_ops, f"unexpected flare::snapshot in {lowered_ops}"

    def _find_handle(op_name: str, handle: int) -> int:
        matches = [idx for idx, name, leaves in call_records if name == op_name and handle in leaves]
        assert len(matches) == 1, f"expected 1 call for {(op_name, handle)}, got {matches}"
        return matches[0]

    op_l0_mlp1 = _find_handle("flare::roce_reduce_scatter_dep", H_L0_MLP1)
    s_l1_kv0 = _find_handle("flare::start_gather_shards", H_L1_KV0)
    assert _has_dep_path(adj, op_l0_mlp1, s_l1_kv0)


def test_roce_asym_rejects_mismatched_prev_cr_mlp_1_row_count():
    """_run_row_shard_roce_asym raises ValueError immediately when prev_cr_mlp_1 and incoming[4] disagree."""
    layer = object.__new__(decoder.PreparedLayer)
    layer.shard_tokens = 2
    layer.half_tokens = 8
    layer.engram = None
    layer.steering = None
    metadata = SimpleNamespace(live_counts=torch.tensor([16], dtype=torch.int32))
    pre_mix = (torch.zeros((2, 4)), torch.zeros((2, 4)))
    stub_a = (torch.zeros((2, 16)), torch.zeros((2, 4, 16)), torch.zeros((2, 4)), torch.zeros((2, 4, 4)))
    stub_b_tail = (torch.zeros((2, 4, 16)), torch.zeros((2, 4)), torch.zeros((2, 4, 4)))

    # prev_cr_mlp_1 present expects h=8 rows in incoming[4], not s_tok=2.
    layer.prev_cr_mlp_1 = object()
    with pytest.raises(ValueError, match="deferred_partial_b expects 8 rows, got 2"):
        layer._run_row_shard_roce_asym(
            (*stub_a, torch.zeros((2, 16)), *stub_b_tail), pre_mix, metadata, None, None
        )

    # prev_cr_mlp_1 absent expects s_tok=2 rows in incoming[4], not h=8.
    layer.prev_cr_mlp_1 = None
    with pytest.raises(ValueError, match="inc_b\\[0\\] expects 2 rows, got 8"):
        layer._run_row_shard_roce_asym(
            (*stub_a, torch.zeros((8, 16)), *stub_b_tail), pre_mix, metadata, None, None
        )


# ---------------------------------------------------------------------------
# 3. Multi-rank numerical and token-order equivalence test (TP=4 and TP=3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("world_size", "tokens"),
    [
        pytest.param(4, 32, id="tp4-multi-layer-engram-boundary"),
        pytest.param(3, 24, id="tp3-multi-layer-engram-boundary"),
    ],
)
def test_roce_asym_half_attn_multi_layer_token_order_equivalence(world_size, tokens):
    """Verify exact token-for-token numerical equivalence against single-pass row_shard_roce
    across 3 layers, an Engram consumer boundary, a deferred cr_mlp_1 handoff, and decoder exit.
    """
    gen = torch.Generator().manual_seed(20261217 + world_size)
    h = tokens // 2
    st_h = h // world_size
    st_single = tokens // world_size
    d = 16
    kv_dim = 8
    top_k = 2
    num_experts = 6

    # Distinct per-token embeddings so any row permutation produces immediate divergence.
    pos_signal = torch.arange(tokens, dtype=torch.float32).unsqueeze(1) * 0.03
    embeddings = (torch.randn((tokens, d), generator=gen) * 0.25 + pos_signal).to(torch.bfloat16)

    # Layer-specific deterministic weights (3 encoder layers: L0 full, L1 mla_wo + Engram, L2 full).
    layer_specs = []
    for l_idx in range(3):
        layer_specs.append(
            SimpleNamespace(
                attn_w_qkv=torch.randn((d, d + kv_dim), generator=gen) * 0.15,
                attn_w_qb=torch.randn((d, kv_dim), generator=gen) * 0.15,
                attn_w_o=torch.randn((kv_dim, d), generator=gen) * 0.15,
                attn_hc_scale=torch.randn((4,), generator=gen) * 0.1 + 1.0,
                ffn_hc_scale=torch.randn((4,), generator=gen) * 0.1 + 1.0,
                router_w=torch.randn((d, num_experts), generator=gen) * 0.2,
                expert_w=torch.randn((world_size, num_experts, d, d), generator=gen) * 0.1,
                shared_w=torch.randn((world_size, d, d), generator=gen) * 0.1,
                engram_table=torch.randn((tokens, d), generator=gen) * 0.2 if l_idx == 1 else None,
            )
        )

    def _mhc_pre(scale, *inc, pre_mix, pre_out):
        if len(inc) == 4:
            mlp_in, prev_res, prev_post, prev_comb = inc
            res = prev_res + mlp_in.unsqueeze(1) * prev_post.unsqueeze(-1)
        else:
            res = inc[0]
        # Simple deterministic 4-stream norm + weights preserving per-row independence.
        norm = (res.float() * scale.view(1, 4, 1)).mean(dim=1).to(torch.bfloat16)
        post = torch.full((res.shape[0], 4), 0.25, dtype=torch.bfloat16)
        comb = torch.eye(4, dtype=torch.bfloat16).unsqueeze(0).expand(res.shape[0], 4, 4).contiguous()
        pre_out.copy_(pre_mix)
        return res, post, comb, norm

    def _mhc_post(mlp_in, res_in, post_in, comb_in):
        return res_in + mlp_in.unsqueeze(1) * post_in.unsqueeze(-1)

    def _causal_mla(q_sh, kv_all, shard_rows, spec):
        # Exact causal attention: each shard query at global position p attends to kv_all[0..p].
        qf = q_sh.float()
        kf = kv_all.float()
        scores = qf @ kf.t() / (kv_dim ** 0.5)
        key_pos = torch.arange(kv_all.shape[0], dtype=torch.int64).unsqueeze(0)
        q_pos = shard_rows.unsqueeze(1)
        scores = scores.masked_fill(key_pos > q_pos, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attended = probs @ kf
        return (attended @ spec.attn_w_o).to(torch.bfloat16)

    def _run_rank_ffn(vals_full, meta_full, rank, spec):
        route_words = meta_full.contiguous().view(torch.int32)
        route_ids = route_words[:, :top_k].long()
        route_weights = route_words[:, top_k:].contiguous().view(torch.float32)
        xf = vals_full.float()
        routed = torch.zeros_like(xf)
        for k_i in range(top_k):
            e_ids = route_ids[:, k_i]
            w_k = route_weights[:, k_i].unsqueeze(-1)
            for row_i in range(xf.shape[0]):
                routed[row_i] += w_k[row_i] * (xf[row_i] @ spec.expert_w[rank, e_ids[row_i]])
        shared = xf @ spec.shared_w[rank]
        return (routed + shared).to(torch.bfloat16), route_ids

    class MultiRankFabric:
        """Lockstep multi-rank simulation of GatherShards and ReduceScatter."""

        def __init__(self):
            self.slots = {}

        def make_gather(self, op_key, rank):
            def _run(src, output=None, *, dependencies=()):
                self.slots.setdefault(op_key, {})[rank] = src.clone()
                return None

            return _run

        def resolve_gather(self, op_key):
            return torch.cat([self.slots[op_key][r] for r in range(world_size)], dim=0)

        def resolve_rs(self, op_key):
            total = sum(self.slots[op_key][r].float() for r in range(world_size)).to(torch.bfloat16)
            return total

    # --- Reference: Single-pass row_shard_roce across all ranks ---
    def _run_single_pass_reference():
        # Per-rank incoming (res_sh,) where rank r owns [r*st_single .. (r+1)*st_single - 1].
        rank_inc = [
            (embeddings[r * st_single : (r + 1) * st_single, None, :].expand(-1, 4, -1).contiguous(),)
            for r in range(world_size)
        ]
        rank_mix = [torch.zeros((st_single, 4), dtype=torch.bfloat16) for _ in range(world_size)]
        for l_idx, spec in enumerate(layer_specs):
            # Step 1: Engram mix on L1 (token-indexed by global position).
            if l_idx == 1:
                for r in range(world_size):
                    rows_r = torch.arange(r * st_single, (r + 1) * st_single)
                    eng_r = spec.engram_table[rows_r].unsqueeze(1).to(torch.bfloat16)
                    rank_inc[r] = (rank_inc[r][0] + eng_r,)
            # Step 2: attention_hc + qkv_a + GatherShards(kv) + q_b + causal MLA + ffn_hc + router.
            kv_shards = []
            q_shards = []
            attn_states = []
            for r in range(world_size):
                attn_mix = torch.empty_like(rank_mix[r])
                res, post, comb, norm_sh = _mhc_pre(spec.attn_hc_scale, *rank_inc[r], pre_mix=rank_mix[r], pre_out=attn_mix)
                proj = norm_sh.float() @ spec.attn_w_qkv
                q_low = proj[:, :d]
                kv_sh = proj[:, d:].to(torch.bfloat16)
                q_sh = (q_low @ spec.attn_w_qb).to(torch.bfloat16)
                kv_shards.append(kv_sh)
                q_shards.append(q_sh)
                attn_states.append((res, post, comb, attn_mix))
            kv_full = torch.cat(kv_shards, dim=0)
            vals_shards = []
            meta_shards = []
            ffn_states = []
            for r in range(world_size):
                rows_r = torch.arange(r * st_single, (r + 1) * st_single, dtype=torch.int64)
                res, post, comb, attn_mix = attn_states[r]
                att_sh = _causal_mla(q_shards[r], kv_full, rows_r, spec)
                next_mix = torch.empty_like(attn_mix)
                res, post, comb, ffn_norm = _mhc_pre(
                    spec.ffn_hc_scale, att_sh, res, post, comb, pre_mix=attn_mix, pre_out=next_mix
                )
                logits = ffn_norm.float() @ spec.router_w
                w_top, id_top = torch.topk(logits, top_k, dim=-1)
                w_top = torch.softmax(w_top, dim=-1)
                meta_sh = torch.cat(
                    (id_top.to(torch.int32).view(torch.bfloat16), w_top.to(torch.float32).view(torch.bfloat16)),
                    dim=1,
                )
                vals_shards.append(ffn_norm)
                meta_shards.append(meta_sh)
                ffn_states.append((res, post, comb, next_mix))
            vals_full = torch.cat(vals_shards, dim=0)
            meta_full = torch.cat(meta_shards, dim=0)
            partials = [_run_rank_ffn(vals_full, meta_full, r, spec)[0] for r in range(world_size)]
            reduced = sum(p.float() for p in partials).to(torch.bfloat16)
            for r in range(world_size):
                res, post, comb, next_mix = ffn_states[r]
                mlp_sh = reduced[r * st_single : (r + 1) * st_single]
                if l_idx == 0:
                    rank_inc[r] = (_mhc_post(mlp_sh, res, post, comb),)
                else:
                    rank_inc[r] = (mlp_sh, res, post, comb)
                rank_mix[r] = next_mix
        # Final boundary post-add to recover global (tokens, 4, d) residual.
        global_out = torch.cat([_mhc_post(*rank_inc[r]) for r in range(world_size)], dim=0)
        return global_out

    # --- Candidate: Real PreparedLayer._run_row_shard_roce_asym across all ranks ---
    def _run_asym_candidate():
        # Execute each rank in a worker thread synchronized by threading.Barrier at each
        # GatherShards and ReduceScatter collective.
        import threading

        barrier = threading.Barrier(world_size)
        shared_bufs = {}

        def _sync_gather(key, rank, tensor):
            shared_bufs.setdefault(key, {})[rank] = tensor.clone()
            barrier.wait()
            out = torch.cat([shared_bufs[key][r] for r in range(world_size)], dim=0)
            barrier.wait()
            return out

        def _sync_rs(key, rank, tensor):
            shared_bufs.setdefault(key, {})[rank] = tensor.clone()
            barrier.wait()
            total = sum(shared_bufs[key][r].float() for r in range(world_size)).to(torch.bfloat16)
            s_r = total.shape[0] // world_size
            out = total[rank * s_r : (rank + 1) * s_r].clone()
            barrier.wait()
            return out

        class _SyncConcurrentGather:
            def __init__(self, key, rank):
                self.key = key
                self.rank = rank

            def start(self, source, output=None, *, dependencies=(), clone=True, anchors=()):
                return SimpleNamespace(source=source, output=torch.empty((1,), dtype=source.dtype))

            def finish(self, pending, dependency):
                return _sync_gather(self.key, self.rank, pending.source)

        class _SyncSerialGather:
            def __init__(self, key, rank):
                self.key = key
                self.rank = rank

            def __call__(self, source, output=None, *, dependencies=()):
                return _sync_gather(self.key, self.rank, source)

        class _SyncConcurrentRS:
            def __init__(self, key, rank):
                self.key = key
                self.rank = rank

            def start(self, source, output=None, *, dependencies=(), clone=True, anchors=()):
                return SimpleNamespace(source=source, output=torch.empty((1,), dtype=source.dtype))

            def finish(self, pending, dependency):
                return _sync_rs(self.key, self.rank, pending.source)

        class _SyncSerialRS:
            def __init__(self, key, rank):
                self.key = key
                self.rank = rank

            def __call__(self, source, output=None, *, dependencies=()):
                return _sync_rs(self.key, self.rank, source)

        rank_results = [None] * world_size
        errors = []

        def _worker(rank):
            try:
                rows_a = torch.arange(rank * st_h, (rank + 1) * st_h, dtype=torch.int64)
                rows_b = torch.arange(h + rank * st_h, h + (rank + 1) * st_h, dtype=torch.int64)
                off_a = torch.tensor([rank * st_h], dtype=torch.int32)
                off_b = torch.tensor([h + rank * st_h], dtype=torch.int32)

                # Entry sharding matches PreparedDecoder._embed_incoming for row_shard_roce_asym.
                res_a0 = embeddings[rows_a, None, :].expand(-1, 4, -1).contiguous()
                res_b0 = embeddings[rows_b, None, :].expand(-1, 4, -1).contiguous()
                incoming = (res_a0, res_b0)
                pre_mix = (
                    torch.zeros((st_h, 4), dtype=torch.bfloat16),
                    torch.zeros((st_h, 4), dtype=torch.bfloat16),
                )
                metadata = SimpleNamespace(
                    live_counts=torch.tensor([tokens], dtype=torch.int32),
                    lengths=torch.tensor([tokens], dtype=torch.int32),
                )

                prev_cr_mlp_1 = None
                for l_idx, spec in enumerate(layer_specs):
                    use_mla_wo = l_idx == 1
                    defer_mlp_b = l_idx == 1  # L0 flushes before L1 Engram; L1 defers to L2; L2 flushes before boundary.
                    has_post = l_idx == 0

                    layer = object.__new__(decoder.PreparedLayer)
                    layer.shard_tokens = st_h
                    layer.half_tokens = h
                    layer.tokens = tokens
                    layer.world_size = world_size
                    layer.steering = None
                    layer.has_image_mask = False
                    layer.attn_hc_emit_mxfp8 = False
                    layer.pipelined_attn = "mla_wo" if use_mla_wo else "full"
                    layer.defer_mlp_b = defer_mlp_b
                    layer.prev_cr_mlp_1 = prev_cr_mlp_1
                    layer.shard_rows_a = rows_a
                    layer.shard_rows_b = rows_b
                    layer.shard_offset_a = off_a
                    layer.shard_offset_b = off_b
                    layer.post = _mhc_post if has_post else None

                    if l_idx == 1:
                        eng_rows = torch.cat((rows_a, rows_b), dim=0)

                        class _FakeEngram:
                            def __call__(self, combined_in, meta):
                                return combined_in + spec.engram_table[eng_rows].unsqueeze(1).to(torch.bfloat16)

                        layer.engram = _FakeEngram()
                    else:
                        layer.engram = None

                    layer.attention_hc = lambda *a, _s=spec, **kw: _mhc_pre(_s.attn_hc_scale, *a, **kw)
                    layer.ffn_hc = lambda *a, _s=spec, **kw: _mhc_pre(_s.ffn_hc_scale, *a, **kw)

                    def _prep_ffn(norm_sh, mask, valid, _s=spec):
                        logits = norm_sh.float() @ _s.router_w
                        w_top, id_top = torch.topk(logits, top_k, dim=-1)
                        w_top = torch.softmax(w_top, dim=-1)
                        meta_sh = torch.cat(
                            (id_top.to(torch.int32).view(torch.bfloat16), w_top.to(torch.float32).view(torch.bfloat16)),
                            dim=1,
                        )
                        return norm_sh, meta_sh

                    layer._prepare_ffn_shard = _prep_ffn
                    layer._run_ffn_gathered = lambda vf, mf, _s=spec, **kw: _run_rank_ffn(vf, mf, rank, _s)

                    kv_cache = {}

                    class _FakeCausalAttention:
                        mode = "prefill"
                        index_side = None

                        def init_window_cache(self, meta, device):
                            return kv_cache

                        def commit(self, lengths, records, meta):
                            return None

                        def run_shard_qkv_q(self, norm_sh, *, indices, shard_rows, on_kv_ready=None, half_idx=0, **kw):
                            proj = norm_sh.float() @ spec.attn_w_qkv
                            q_low = proj[:, :d]
                            kv_sh = proj[:, d:].to(torch.bfloat16)
                            if on_kv_ready is not None:
                                on_kv_ready(q_low, kv_sh)
                            q_sh = (q_low @ spec.attn_w_qb).to(torch.bfloat16)
                            return q_sh, kv_sh, None

                        def run_shard_mla_wo_local(
                            self, norm_sh, *, indices, shard_rows, on_kv_ready=None, half_idx=0, **kw
                        ):
                            proj = norm_sh.float() @ spec.attn_w_qkv
                            q_low = proj[:, :d]
                            kv_sh = proj[:, d:].to(torch.bfloat16)
                            if on_kv_ready is not None:
                                on_kv_ready(q_low, kv_sh)
                            q_sh = (q_low @ spec.attn_w_qb).to(torch.bfloat16)
                            return q_sh, kv_sh, q_sh, q_sh, None

                        def run_shard_mla_wo(self, q_sh, kv_half_full, meta, sel, *, half_idx, shard_rows, **kw):
                            kv_cache[half_idx] = kv_half_full
                            kv_visible = kv_cache[0] if half_idx == 0 else torch.cat((kv_cache[0], kv_cache[1]), dim=0)
                            return _causal_mla(q_sh, kv_visible, shard_rows, spec)

                        def run_shard_mla_wo_source(
                            self, q_sh, kv_half_full, iq, iw, meta, sel, *, half_idx, shard_rows, **kw
                        ):
                            return self.run_shard_mla_wo(
                                q_sh, kv_half_full, meta, sel, half_idx=half_idx, shard_rows=shard_rows, **kw
                            ), None

                    layer.attention = _FakeCausalAttention()
                    layer.cr_kv_gather_0 = _SyncConcurrentGather((l_idx, "kv0"), rank)
                    layer.cr_kv_gather_1 = _SyncConcurrentGather((l_idx, "kv1"), rank)
                    layer.cr_ffn_vals_0 = _SyncConcurrentGather((l_idx, "ffn_v0"), rank)
                    layer.cr_ffn_meta_0 = _SyncConcurrentGather((l_idx, "ffn_m0"), rank)
                    layer.ffn_vals_1 = _SyncSerialGather((l_idx, "ffn_v1"), rank)
                    layer.ffn_meta_1 = _SyncSerialGather((l_idx, "ffn_m1"), rank)
                    layer.mlp_reduce_0 = _SyncSerialRS((l_idx, "mlp0"), rank)
                    layer.mlp_reduce_1 = _SyncSerialRS((l_idx, "mlp1"), rank)
                    layer.cr_mlp_1 = _SyncConcurrentRS((l_idx, "mlp1"), rank) if defer_mlp_b else None

                    incoming, pre_mix, _, _ = layer._run_row_shard_roce_asym(
                        incoming,
                        pre_mix,
                        metadata,
                        None,
                        ((None, None), None, None),
                        shard_inputs=SimpleNamespace(),
                    )
                    prev_cr_mlp_1 = layer.cr_mlp_1

                # Boundary exit: L2 flushed (defer_mlp_b=False, post=None) -> 8-tuple (a_4, b_4).
                assert len(incoming) == 8
                out_a = _mhc_post(*incoming[:4])
                out_b = _mhc_post(*incoming[4:])
                rank_results[rank] = (out_a, out_b)
            except BaseException as exc:
                errors.append(exc)
                barrier.abort()

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"worker raised: {errors}"
        half0_global = torch.cat([rank_results[r][0] for r in range(world_size)], dim=0)
        half1_global = torch.cat([rank_results[r][1] for r in range(world_size)], dim=0)
        return torch.cat((half0_global, half1_global), dim=0)

    ref_global = _run_single_pass_reference()
    asym_global = _run_asym_candidate()
    assert asym_global.shape == ref_global.shape == (tokens, 4, d)
    torch.testing.assert_close(asym_global, ref_global, atol=1e-4, rtol=1e-4)



# ---------------------------------------------------------------------------
# 4. Main-stream preinit-scatter, _CaptureCollectives, q_anchor, and staged proposal tests
# ---------------------------------------------------------------------------


def test_main_stream_preinit_scatter_release_examples_and_run_ffn_gathered():
    """Main-stream preinit-scatter resolves shared output layout without concurrent_shared
    and passes shared_out directly to routed experts with skip_zero_scatter=True.
    """
    layout = ((16, 8), (8, 1), torch.bfloat16)

    layer = object.__new__(decoder.PreparedLayer)
    layer._preinit_scatter_requested = True
    layer._strided_ffn_a_requested = False
    layer.ffn_packed_gather = False
    layer.concurrent_shared = None
    layer.shared = SimpleNamespace(_functional_layout=(None,) * 6 + layout)
    layer.experts = SimpleNamespace(supports_preinit_scatter=True, output_layout=layout)
    layer.release_examples()
    assert layer.prefill_shared_preinit_scatter is True

    # Mismatched layout must keep prefill_shared_preinit_scatter disabled.
    layer.shared = SimpleNamespace(_functional_layout=(None,) * 6 + ((16, 4), (4, 1), torch.bfloat16))
    layer.release_examples()
    assert layer.prefill_shared_preinit_scatter is False

    # Exercise _run_ffn_gathered on both BF16 and MXFP8 paths with preinit_scatter enabled.
    layer.shared = SimpleNamespace(_functional_layout=(None,) * 6 + layout)
    layer.release_examples()
    assert layer.prefill_shared_preinit_scatter is True

    calls = []

    def fake_shared(x, **kw):
        out = x + 1.0
        calls.append(("shared", kw, out))
        return out

    def fake_experts(x, route_ids, route_weights, **kw):
        calls.append(("experts", kw))
        return kw["output"] + 2.0

    layer.shared = fake_shared
    layer.experts = fake_experts
    layer.steering = None
    layer.hot_map = None
    layer.row_shard_mxfp8 = False
    layer.ffn_quantizer_plan = None
    layer.ffn_route_top_k = 2
    layer.ffn_scale_bf16_cols = 0

    vals = torch.zeros((4, 8), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.full((4, 2), 0.5, dtype=torch.float32)
    meta = torch.cat((ids.view(torch.bfloat16), weights.view(torch.bfloat16)), dim=1)

    out_bf16, out_ids = layer._run_ffn_gathered(vals, meta)
    assert len(calls) == 2
    assert calls[0][0] == "shared"
    assert calls[1][0] == "experts"
    assert calls[1][1]["output"] is calls[0][2]
    assert calls[1][1]["skip_zero_scatter"] is True
    assert calls[1][1]["pre_phase2_stream"] == 0
    assert torch.equal(out_bf16, torch.full((4, 8), 3.0, dtype=torch.bfloat16))
    assert torch.equal(out_ids, ids)

    # Exercise the paired MXFP8 _run_ffn_gathered path with main-stream preinit_scatter enabled.
    calls_mx = []

    def fake_shared_mx(x, **kw):
        out = torch.full((4, 128), 1.0, dtype=torch.bfloat16)
        calls_mx.append(("shared", x, kw, out))
        return out

    def fake_experts_mx(x, route_ids, route_weights, **kw):
        calls_mx.append(("experts", x, kw))
        return kw["output"] + 2.0

    layer.shared = fake_shared_mx
    layer.experts = fake_experts_mx
    layer.ffn_quantizer_plan = object()
    layer.ffn_meta_scale_cols = 2
    vals_mx = torch.zeros((4, 64), dtype=torch.bfloat16)
    scale_rows_bf16 = torch.full((4, 4), 127, dtype=torch.uint8).view(torch.bfloat16)
    meta_mx = torch.cat((scale_rows_bf16, ids.view(torch.bfloat16), weights.view(torch.bfloat16)), dim=1)

    out_mx, out_ids_mx = layer._run_ffn_gathered(vals_mx, meta_mx)
    assert len(calls_mx) == 2
    assert calls_mx[0][0] == "shared"
    assert calls_mx[0][1].dtype == torch.float8_e4m3fn
    assert calls_mx[0][1].shape == (4, 128)
    enc_bases = calls_mx[0][2]["encoded_bases"]
    assert len(enc_bases) == 3
    assert enc_bases[0] is calls_mx[0][1]
    assert enc_bases[1].shape == (1, 4, 4)
    assert calls_mx[1][0] == "experts"
    assert calls_mx[1][1] is enc_bases[0]
    assert calls_mx[1][2]["a_scales"] is enc_bases[1]
    assert calls_mx[1][2]["output"] is calls_mx[0][3]
    assert calls_mx[1][2]["skip_zero_scatter"] is True
    assert calls_mx[1][2]["pre_phase2_stream"] == 0
    assert torch.equal(out_mx, torch.full((4, 128), 3.0, dtype=torch.bfloat16))
    assert torch.equal(out_ids_mx, ids)


def test_capture_collective_target_bundles_distinct_runtimes_and_restores_spin_limit():
    """_capture_collective_target wraps distinct runtimes into _CaptureCollectives
    supporting context-manager capture() and spin_limit save/restore.
    """
    from contextlib import contextmanager
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        _CaptureCollectives,
        _capture_collective_target,
    )

    events = []

    class FakeCollective:
        def __init__(self, name, spin_limit):
            self.name = name
            self.spin_limit = spin_limit

        @contextmanager
        def capture(self, stream=None):
            events.append(("enter", self.name, stream))
            try:
                yield
            finally:
                events.append(("exit", self.name, stream))

    c1 = FakeCollective("decode", 100)
    c2 = FakeCollective("prefill", 250)

    assert _capture_collective_target(None, c2) is c2
    assert _capture_collective_target(c1, None) is c1
    assert _capture_collective_target(c1, c1) is c1

    bundled = _capture_collective_target(c1, c2)
    assert isinstance(bundled, _CaptureCollectives)
    assert bundled.spin_limit == 100

    prev = bundled.spin_limit
    bundled.spin_limit = 999
    assert c1.spin_limit == 999 and c2.spin_limit == 999
    bundled.spin_limit = prev
    assert c1.spin_limit == 100 and c2.spin_limit == 250

    with bundled.capture(stream="s0"):
        events.append(("body",))
    assert events == [
        ("enter", "decode", "s0"),
        ("enter", "prefill", "s0"),
        ("body",),
        ("exit", "prefill", "s0"),
        ("exit", "decode", "s0"),
    ]


def test_run_shard_qkv_core_anchors_kv_callbacks_on_encoded_bases_when_qb_preencoded():
    """_run_shard_qkv_core passes encoded_bases[0] to on_kv_ready and before_q_b when
    q_b consumes pre-encoded MXFP8 bases, and query_low otherwise.
    """
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention

    q_low = torch.zeros((4, 8), dtype=torch.bfloat16)
    wv = torch.zeros((4, 8), dtype=torch.bfloat16)
    enc0 = torch.zeros((4, 8), dtype=torch.uint8)
    enc_bases = (enc0, None, None)

    for has_encoded_layout, fused_rope, expected in (
        (True, False, enc0),
        (True, True, q_low),
        (False, False, q_low),
    ):
        attn = object.__new__(PreparedAttention)
        attn.q_b_fused_rope = fused_rope
        attn.projections = {
            "q_b": SimpleNamespace(encoded_layout=((4, 8),) if has_encoded_layout else None)
        }
        attn._run_shard_qkv_norm = lambda *a, **kw: (q_low, wv, None, enc_bases)
        attn._project_q_b_with_rope = lambda *a, **kw: q_low

        seen = []
        attn._run_shard_qkv_core(
            q_low,
            indices=None,
            shard_rows=None,
            on_kv_ready=lambda anchor, kv: seen.append(("kv", anchor, kv)),
            before_q_b=lambda anchor, kv: seen.append(("qb", anchor, kv)),
        )
        assert seen[0][0] == "kv" and seen[0][1] is expected and seen[0][2] is wv
        assert seen[1][0] == "qb" and seen[1][1] is expected and seen[1][2] is wv


def test_packed_proposal_stage_preserves_fused_gather_offsets():
    """_PackedProposalStage captures slot_offset, pl_offset, sv_offset, and sub_offset."""
    from hyperflare_recipes.recipes.deepseek41.staged import _PackedProposalStage

    packed = SimpleNamespace(
        source=SimpleNamespace(owner=SimpleNamespace(inputs=None, requests=None, frame=None), batch=4),
        world=4,
        prefix_limits=torch.zeros((4,), dtype=torch.int32),
        confidence_output=torch.zeros((2, 4, 4), dtype=torch.float32),
        confidence_head=None,
        fuse_decode_prologue=False,
        on_tokens_ready=None,
        fused_gather=True,
        gather=object(),
        broadcast=None,
        send_shape=(64,),
        slot_offset=16,
        pl_offset=48,
        sv_offset=64,
        sub_offset=68,
        row_bytes=72,
    )
    stage = _PackedProposalStage(packed, object())
    assert stage.slot_offset == 16
    assert stage.pl_offset == 48
    assert stage.sv_offset == 64
    assert stage.sub_offset == 68
    assert stage.row_bytes == 72


def test_layer_structural_signature_distinguishes_row_shard_roce_asym():
    """_layer_structural_signature includes row_shard_roce_asym so staged compilation cannot collide."""
    from hyperflare_recipes.recipes.deepseek41.staged import _layer_structural_signature

    layer_plain = SimpleNamespace(row_shard_roce_asym=False)
    layer_asym = SimpleNamespace(row_shard_roce_asym=True)
    assert _layer_structural_signature(
        layer_plain, in_mode="single", out_mode="single"
    ) != _layer_structural_signature(layer_asym, in_mode="single", out_mode="single")


def test_prepared_decoder_boundary_rejects_half_batch_without_row_shard():
    """PreparedDecoderBoundary rejects half_batch_row_shard=True when neither DMA nor RoCE row-sharding is set."""
    with pytest.raises(ValueError, match="half_batch_row_shard requires row_shard_dma or row_shard_roce"):
        decoder.PreparedDecoderBoundary(
            20,
            None,
            None,
            None,
            None,
            SimpleNamespace(config=SimpleNamespace(text={"compress_ratios": [1] * 21})),
            None,
            carry=False,
            session=None,
            name="boundary",
            workspace=None,
            window_metadata=None,
            source_indices=None,
            row_shard_dma=False,
            row_shard_roce=False,
            half_batch_row_shard=True,
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@torch.no_grad()
def test_main_stream_preinit_scatter_4096_cuda_graph_replay_parity():
    """Main-stream preinit_scatter (skip_zero_scatter=True, pre_phase2_stream=0, exact_reserve_sms=True)
    captures and replays on CUDA at 4,096 tokens with disposable scratch poisoning and parity against
    separate routed + shared execution.
    """
    from b12x.moe import fused_moe as fm
    from b12x.moe._shared.kernels.reference import moe_reference_w4a8_mx
    from b12x.preparation import autotune_effort as b12x_autotune_effort
    from hyperflare_recipes.components import moe as moe_component
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    E, H, inter, K, M = 64, 512, 256, 8, 4096
    torch.manual_seed(530)

    w13 = torch.randint(0, 256, (E, 2 * inter, H // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, H, inter // 2), dtype=torch.uint8, device=device)
    s13 = torch.full((E, 2 * inter, H // 32), 124, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    s2 = torch.full((E, H, inter // 32), 124, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    gs = torch.ones(E, dtype=torch.float32, device=device)
    w13_ref, w2_ref = w13.clone(), w2.clone()
    s13_ref, s2_ref = s13.clone(), s2.clone()

    plan = fm.plan_weights(
        source=fm.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fm.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=fm.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=inter),
    )
    experts = fm.prepare_weights(
        plan=plan,
        weights=fm.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=gs,
            w2_global_scales=gs,
        ),
    )

    x = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.25
    ids = torch.randint(0, E, (M, K), dtype=torch.int32, device=device)
    probs = torch.softmax(torch.randn((M, K), dtype=torch.float32, device=device), dim=-1)
    shared_w = (torch.randn((H, H), dtype=torch.bfloat16, device=device) * 0.05).contiguous()

    def _pack_meta(route_ids: torch.Tensor, route_probs: torch.Tensor) -> torch.Tensor:
        return torch.cat((route_ids.view(torch.bfloat16), route_probs.view(torch.bfloat16)), dim=1).contiguous()

    meta = _pack_meta(ids, probs)

    def _stub_plan(name: str):
        return SimpleNamespace(name=name, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0))

    def _build_and_capture(*, use_preinit: bool):
        arena = ScratchArena(device, overlap=True)
        # Register an unrelated parallel collective on the arena to confirm exact_reserve_sms=True
        # keeps reserve_sms=0 on non-overlapping MoE layers.
        arena.register_parallel(_stub_plan("attn_gather"), _stub_plan("attn_proj"), reserve_sms=4)
        out_decl = torch.empty((M, H), dtype=torch.bfloat16, device=device)
        with b12x_autotune_effort("off"):
            session = RecordedPreparationSession(
                device=device,
                checkpoint=f"ds41-roce-asym-preinit-{int(use_preinit)}",
                workload_schema="unit-roce-asym-preinit",
                numerical_policy="default",
                autotune_effort="off",
                compile_workers=1,
            )
            session.__enter__()
            session.register_scratch(arena)
            op = moe_component.PreparedRoutedExperts(
                x,
                experts,
                ids,
                probs,
                out_decl,
                session=session,
                name="experts",
                workspace=arena,
                reserve_sms=0,
                exact_reserve_sms=True,
                skip_zero_scatter=use_preinit,
            )
            assert op.reserve_sms == 0
            op.functional(session=session)
            session.tune(show_progress=False)
        arena.release_preparation()

        layer = object.__new__(decoder.PreparedLayer)
        layer.concurrent_shared = None
        layer.experts = op
        layer.shared = lambda inp: torch.matmul(inp, shared_w)
        layer.steering = None
        layer.hot_map = None
        layer.ffn_packed_gather = False
        layer.ffn_quantizer_plan = None
        layer.prefill_shared_preinit_scatter = bool(use_preinit and op.supports_preinit_scatter)
        if use_preinit:
            assert op.supports_preinit_scatter is True

        # Warm up outside capture.
        warm_out, _ = layer._run_ffn_gathered(x, meta)
        out_buf = torch.empty_like(warm_out)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            res, _ = layer._run_ffn_gathered(x, meta)
            out_buf.copy_(res)
        torch.cuda.synchronize(device)
        return session, arena, graph, out_buf

    s_base, a_base, g_base, out_base = _build_and_capture(use_preinit=False)
    s_pre, a_pre, g_pre, out_pre = _build_and_capture(use_preinit=True)
    try:
        for step in range(3):
            x.normal_(0, 0.25)
            ids.random_(0, E)
            probs.copy_(torch.softmax(torch.randn((M, K), dtype=torch.float32, device=device), dim=-1))
            if step == 2:
                # Zero out trailing 129 rows to exercise inactive-row behavior.
                probs[M - 129 :].zero_()
            meta.copy_(_pack_meta(ids, probs))
            a_base.tensor.fill_(255)
            a_pre.tensor.fill_(255)
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            g_base.replay()
            g_pre.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before

            shared_ref = torch.matmul(x, shared_w).float()
            routed_ref = moe_reference_w4a8_mx(
                x,
                w13_ref,
                s13_ref.view(torch.uint8),
                None,
                gs,
                w2_ref,
                s2_ref.view(torch.uint8),
                None,
                gs,
                ids,
                probs,
                E,
                H,
                inter,
                activation="silu",
            )
            full_ref = routed_ref + shared_ref
            ref_rms = full_ref.square().mean().sqrt().item()
            assert ref_rms > 0.0
            base_err = (out_base.float() - full_ref).square().mean().sqrt().item() / ref_rms
            pre_err = (out_pre.float() - full_ref).square().mean().sqrt().item() / ref_rms
            assert base_err < 0.02, f"step {step} baseline vs reference drift: rel_rms={base_err}"
            assert pre_err < 0.02, f"step {step} preinit_scatter vs reference drift: rel_rms={pre_err}"
            pair_rms = (out_pre.float() - out_base.float()).square().mean().sqrt().item() / max(
                out_base.float().square().mean().sqrt().item(), 1e-12
            )
            assert pair_rms < (1.0 / 128.0), f"step {step} preinit_scatter vs baseline drift: pair_rms={pair_rms}"
            if step == 2:
                # Trailing inactive rows must match shared_ref exactly (zero routed contribution).
                tail_err = (out_pre[M - 129 :].float() - shared_ref[M - 129 :]).abs().max().item()
                assert tail_err == 0.0, f"inactive tail rows perturbed by preinit_scatter: max_err={tail_err}"
    finally:
        s_pre.__exit__(None, None, None)
        s_base.__exit__(None, None, None)


def test_sm121_roce_tp3_6144_policy_and_weight_layout_parity():
    """TP=3 SM121 RoCE 6144 uses 768-aligned asym ladder, tight capture budget, and matches TP=4 weights."""
    from dataclasses import replace as dc_replace
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import default_tp3_skip_suffix

    p_tp3 = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=6144,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
        is_sm121=True,
        is_roce=True,
        dspark=True,
    )
    p_tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=8192,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
        is_sm121=True,
        is_roce=True,
        dspark=True,
    )
    assert p_tp3.prefill.prefill_graphs == (64, 128, 256, 512, 768, 1536, 3072, 6144)
    assert default_tp3_skip_suffix(6144, p_tp3.prefill.prefill_graphs) == (3072, 6144)
    assert p_tp4.prefill.prefill_graphs == (64, 128, 256, 512, 1024, 2048, 4096, 6144, 8192)
    assert p_tp3.prefill.roce_asym_half_attn is True
    assert p_tp3.memory.tight_vram_export is True
    assert p_tp3.memory.indexer_bench_mib == 32
    assert p_tp3.memory.unmap_dynamic_during_compile is True
    assert p_tp3.memory.tuning_growth_mib is None
    assert p_tp3.memory.compiler_worker_device_bytes is None
    assert p_tp4.memory.tight_vram_export is False
    assert p_tp4.memory.indexer_bench_mib == 96
    assert p_tp4.memory.tuning_growth_mib is None
    assert p_tp4.memory.compiler_worker_device_bytes is None
    assert p_tp4.memory.unmap_dynamic_during_compile is False
    assert p_tp3.prefill.packed_prefill_candidates == (
        (8, 128, 256),
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
    )
    assert p_tp3.target_weight_layout_fingerprint() == p_tp4.target_weight_layout_fingerprint()
    assert p_tp3.draft_weight_layout_fingerprint() == p_tp4.draft_weight_layout_fingerprint()

    # Validate both ladders through cross-host SM121 RoCE PreparationConfig.prefill_capacities checks.
    base = PreparationConfig()
    cfg_tp3 = PreparationConfig(
        devices=(0, 0, 0),
        hosts=("h0", "h1", "h2"),
        is_sm121=True,
        parameters=dc_replace(base.parameters, prefill_chunk=6144, row_shard_prefill=True, row_shard_attention=True),
        policy=p_tp3,
    )
    cfg_tp4 = PreparationConfig(
        devices=(0, 0, 0, 0),
        hosts=("h0", "h1", "h2", "h3"),
        is_sm121=True,
        parameters=dc_replace(base.parameters, prefill_chunk=8192, row_shard_prefill=True, row_shard_attention=True),
        policy=p_tp4,
    )
    assert cfg_tp3.prefill_capacities == (64, 128, 256, 512, 768, 1536, 3072, 6144)
    assert cfg_tp4.prefill_capacities == (64, 128, 256, 512, 1024, 2048, 4096, 6144, 8192)

    # Boundary checks: non-row-shard RoCE leaves prefill_graphs=None; unlisted TP=3 3072 leaves
    # prefill_graphs=None; TP=4 1024-aligned chunks use bounded aligned_prefill_capacities ladders.
    p_tp3_no_rs = DeepSeek41TP3Policy.resolve(
        world_size=3, prefill_chunk_size=6144, row_shard_prefill=False, is_sm121=True, is_roce=True
    )
    p_tp3_3072 = DeepSeek41TP3Policy.resolve(
        world_size=3, prefill_chunk_size=3072, row_shard_prefill=True, is_sm121=True, is_roce=True
    )
    assert p_tp3_no_rs.prefill.prefill_graphs is None
    assert p_tp3_3072.prefill.prefill_graphs is None
    expected_tp4_ladders = {
        4096: (64, 128, 256, 512, 1024, 2048, 3072, 4096),
        6144: (64, 128, 256, 512, 1024, 2048, 4096, 6144),
        16384: (64, 128, 256, 512, 1024, 2048, 4096, 8192, 12288, 16384),
        32768: (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768),
    }
    for chunk, expected_ladder in expected_tp4_ladders.items():
        pol = DeepSeek41TP3Policy.resolve(
            world_size=4, prefill_chunk_size=chunk, row_shard_prefill=True, is_sm121=True, is_roce=True
        )
        assert pol.prefill.prefill_graphs == expected_ladder
