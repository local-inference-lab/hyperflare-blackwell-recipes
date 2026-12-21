# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for per-call persistent split-K flag ownership and gating."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from b12x.gemm import bf16_gemv, blockscaled, wo_projection

from hyperflare_recipes.components import (
    attention_output,
    dspark,
    expert_overlap,
    linear,
    projection_overlap,
    sm103_projection,
)
from hyperflare_recipes.fixtures import blockscaled_gemm as bs_fixtures
from hyperflare_recipes.recipes.glm53 import mla as glm53_mla
from hyperflare_recipes.recipes.kimi3 import decoder as kimi3_decoder
from hyperflare_recipes.recipes.qwen38 import qsa_sharded
from ignition.preparation import persistent as persistent_mod


class _FakePlan:
    def __init__(self, handle: int, state, *, component_id: str = "gemm.blockscaled", scratch_nbytes: int = 0):
        self.handle = handle
        self.prepared = state
        self._prepared = state
        self.component_id = component_id
        self._scratch_nbytes = scratch_nbytes

    def memory_requirements(self):
        return SimpleNamespace(scratch_nbytes=self._scratch_nbytes)


def _cuda_device_stub():
    return SimpleNamespace(type="cuda", index=0)


def test_pack_and_ensure_persistent_flags_are_idempotent_and_preserve_order():
    t0 = torch.zeros(32, dtype=torch.uint32)
    t2 = torch.zeros(64, dtype=torch.uint32)
    packed, indices = linear.pack_persistent_flags((t0, None, t2, None))
    assert packed == [t0, t2]
    assert indices == [0, -1, 1, -1]

    empty_packed, empty_indices = linear.pack_persistent_flags((None, None))
    assert empty_packed == []
    assert empty_indices == [-1, -1]

    calls = [0]

    class _Proj:
        def __init__(self):
            self.plan = SimpleNamespace(prepared=object())
            self.persistent_flags = None

        def _finalize_persistent_flags(self):
            calls[0] += 1
            self.persistent_flags = t0

    proj = _Proj()
    assert linear.ensure_persistent_flags(proj) is t0
    assert linear.ensure_persistent_flags(proj) is t0
    assert calls[0] == 1

    # Unprepared plan does not attempt premature finalization.
    unprepared = _Proj()
    unprepared.plan = SimpleNamespace(prepared=None, _prepared=None)
    assert linear.ensure_persistent_flags(unprepared) is None
    assert calls[0] == 1


def test_wo_projection_finalize_allocates_distinct_persistent_zeros_and_forwards_flags(monkeypatch):
    allocated = []

    def fake_persistent_zeros(shape, dtype, device):
        tensor = torch.zeros(shape, dtype=dtype)
        allocated.append((tuple(shape), dtype, device, tensor))
        return tensor

    monkeypatch.setattr(persistent_mod, "persistent_zeros", fake_persistent_zeros)
    monkeypatch.setattr(
        wo_projection,
        "allocate_persistent_flags",
        lambda plan, *, device=None: (
            torch.zeros(32, dtype=torch.uint32),
            torch.zeros(48, dtype=torch.uint32),
        ),
        raising=False,
    )

    shared_plan = _FakePlan(77, SimpleNamespace())
    dev = _cuda_device_stub()

    def make_instance(*, inv_rope: bool = False, fused_inv_rope: bool = False, prequantized: bool = False):
        op = object.__new__(attention_output.PreparedGroupedOutputProjection)
        op.plan = shared_plan
        op.device = dev
        op.prequantized = prequantized
        op.inv_rope = inv_rope
        op._fused_inv_rope = fused_inv_rope
        op.micro_chunks = 1
        op.micro_rows = 4
        op.weights = SimpleNamespace(groups=2, group_width=64)
        op.output = torch.empty((4, 32), dtype=torch.bfloat16)
        op.scratch = torch.empty(16, dtype=torch.uint8)
        op.positions = torch.arange(4, dtype=torch.int64)
        op.cos_sin_cache = torch.zeros((8, 64), dtype=torch.float32)
        op.woa_persistent_flags = None
        op.wob_persistent_flags = None
        op._persistent_flags_finalized = False
        return op

    op_a = make_instance()
    op_b = make_instance(inv_rope=True, fused_inv_rope=True)
    op_preq = make_instance(prequantized=True)

    op_a._finalize_persistent_flags()
    op_a._finalize_persistent_flags()  # idempotent
    op_b._finalize_persistent_flags()
    op_preq._finalize_persistent_flags()

    assert len(allocated) == 4
    assert op_a.woa_persistent_flags is not None and op_a.wob_persistent_flags is not None
    assert op_b.woa_persistent_flags is not None and op_b.wob_persistent_flags is not None
    assert op_a.woa_persistent_flags is not op_b.woa_persistent_flags
    assert op_a.wob_persistent_flags is not op_b.wob_persistent_flags
    assert op_a.woa_persistent_flags.data_ptr() != op_b.woa_persistent_flags.data_ptr()
    assert op_preq.woa_persistent_flags is None and op_preq.wob_persistent_flags is None

    plain_calls = []
    inv_calls = []
    monkeypatch.setattr(wo_projection, "run_out", lambda *a, **kw: plain_calls.append(kw))
    monkeypatch.setattr(wo_projection, "run_inv_rope_out", lambda *a, **kw: inv_calls.append(kw))

    src = torch.zeros((4, 2, 64), dtype=torch.bfloat16)
    op_a(src)
    op_b(src)
    assert plain_calls[0]["woa_flags"] is op_a.woa_persistent_flags
    assert plain_calls[0]["wob_flags"] is op_a.wob_persistent_flags
    assert inv_calls[0]["woa_flags"] is op_b.woa_persistent_flags
    assert inv_calls[0]["wob_flags"] is op_b.wob_persistent_flags

    # Micro-chunked WO forwards the same per-instance flags to every sequential chunk.
    op_a.micro_chunks = 2
    op_a.micro_rows = 2
    plain_calls.clear()
    op_a(src)
    assert len(plain_calls) == 2
    assert all(
        c["woa_flags"] is op_a.woa_persistent_flags and c["wob_flags"] is op_a.wob_persistent_flags
        for c in plain_calls
    )


def test_wo_projection_omits_flag_kwargs_when_api_absent(monkeypatch):
    seen = []
    # 5-arg signature with no woa_flags/wob_flags matches origin/main FlashInfer.
    legacy_wo = SimpleNamespace(
        run_out=lambda source, w, *, out, scratch, plan: seen.append((source.shape, plan.handle)),
    )
    monkeypatch.setattr(attention_output, "wo_projection", legacy_wo)

    op = object.__new__(attention_output.PreparedGroupedOutputProjection)
    op.plan = _FakePlan(78, SimpleNamespace())
    op.device = _cuda_device_stub()
    op.prequantized = False
    op.inv_rope = False
    op._fused_inv_rope = False
    op.micro_chunks = 1
    op.weights = SimpleNamespace(groups=2, group_width=64)
    op.output = torch.empty((2, 32), dtype=torch.bfloat16)
    op.scratch = torch.empty(16, dtype=torch.uint8)
    op.woa_persistent_flags = None
    op.wob_persistent_flags = None
    op._persistent_flags_finalized = False

    op._finalize_persistent_flags()
    assert op.woa_persistent_flags is None
    assert op.wob_persistent_flags is None

    op(torch.zeros((2, 2, 64), dtype=torch.bfloat16))
    assert seen == [((2, 2, 64), 78)]


def test_quantized_projection_persistent_flags_gating_and_forwarding(monkeypatch):
    from b12x.preparation import types as prep_types

    allocated = []

    def fake_persistent_zeros(shape, dtype, device):
        tensor = torch.zeros(shape, dtype=dtype)
        allocated.append((tuple(shape), dtype, device, tensor))
        return tensor

    monkeypatch.setattr(persistent_mod, "persistent_zeros", fake_persistent_zeros)
    monkeypatch.setattr(prep_types, "require_prepared", lambda plan, cid, dev=None: plan.prepared)

    mm_calls = []
    monkeypatch.setattr(
        linear,
        "blockscaled",
        SimpleNamespace(
            allocate_persistent_flags=lambda plan, *, device=None: None,
            mm=lambda *a, **kw: mm_calls.append(kw),
        ),
    )

    state = SimpleNamespace(persistent_flags_bytes=128)
    shared_plan = _FakePlan(91, state)
    dev = _cuda_device_stub()

    def make_qproj():
        proj = object.__new__(linear.QuantizedProjection)
        proj.plan = shared_plan
        proj.sm103 = False
        proj.encoded = None
        proj.encoded_layout = None
        proj._device = dev
        proj.persistent_flags = None
        proj._persistent_flags_finalized = False
        proj.weight = SimpleNamespace()
        proj.bias = None
        proj.workspace = torch.empty(64, dtype=torch.uint8)
        proj.output = torch.empty((4, 32), dtype=torch.bfloat16)
        proj.output_layout = ((4, 32), (32, 1), torch.bfloat16)
        proj.workspace_nbytes = 64
        proj.activation_scale = None
        proj.dense_mode = "any"
        return proj

    p1, p2 = make_qproj(), make_qproj()
    p1._finalize_persistent_flags()
    p1._finalize_persistent_flags()
    p2._finalize_persistent_flags()
    assert len(allocated) == 2
    assert p1.persistent_flags is not None and p2.persistent_flags is not None
    assert p1.persistent_flags.shape == (32,)
    assert p1.persistent_flags.dtype == torch.uint32
    assert p1.persistent_flags is not p2.persistent_flags

    src = torch.zeros((4, 64), dtype=torch.bfloat16)
    p1.run_into(src, p1.output, p1.workspace)
    p2.run_into(src, p2.output, p2.workspace)
    assert mm_calls[0]["flags"] is p1.persistent_flags
    assert mm_calls[1]["flags"] is p2.persistent_flags

    # Misaligned persistent_flags_bytes raises explicitly.
    bad = make_qproj()
    bad.plan = _FakePlan(92, SimpleNamespace(persistent_flags_bytes=6))
    with pytest.raises(ValueError, match="multiple of 4"):
        bad._finalize_persistent_flags()

    # Absent API on origin/main FlashInfer skips allocation and omits flags kwarg.
    legacy_calls = []
    monkeypatch.setattr(
        linear,
        "blockscaled",
        SimpleNamespace(
            mm=lambda source, weight, *, out, plan, workspace: legacy_calls.append(plan.handle),
        ),
    )
    legacy = make_qproj()
    legacy._finalize_persistent_flags()
    assert legacy.persistent_flags is None
    legacy.run_into(src, legacy.output, legacy.workspace)
    assert legacy_calls == [91]


def test_blockscaled_fixture_candidate_flags_and_benchmark_call(monkeypatch):
    monkeypatch.setattr(
        bs_fixtures,
        "blockscaled",
        SimpleNamespace(allocate_persistent_flags=lambda plan, *, device=None: None),
    )
    state_zero = SimpleNamespace(persistent_flags_bytes=0)
    assert bs_fixtures.candidate_flags(state_zero, torch.device("cpu")) is None

    state_bad = SimpleNamespace(persistent_flags_bytes=10)
    with pytest.raises(ValueError, match="multiple of 4"):
        bs_fixtures.candidate_flags(state_bad, torch.device("cpu"))

    run_calls = []

    class _FakeState:
        required_workspace = 0
        persistent_flags_bytes = 128

        def run(self, src, values, scales, gain, *, out, workspace=None, activation_scale=None, flags=None):
            run_calls.append(flags)
            return out

    source = torch.zeros((4, 64), dtype=torch.bfloat16)
    output = torch.empty((4, 32), dtype=torch.bfloat16)
    operands = SimpleNamespace(source=source, output=output, produce=lambda: None)
    prepared = bs_fixtures.benchmark_call(
        _FakeState(),
        inputs=lambda: operands,
        values=torch.zeros((32, 64), dtype=torch.uint8),
        scales=torch.zeros((32, 2), dtype=torch.uint8),
        gain=None,
        bias=None,
        weight=SimpleNamespace(),
        selected_workspace=lambda nbytes: torch.empty(nbytes, dtype=torch.uint8),
    )
    prepared.run()
    assert len(run_calls) == 1
    assert isinstance(run_calls[0], torch.Tensor)
    assert run_calls[0].shape == (32,) and run_calls[0].dtype == torch.uint32
    assert any(owner is run_calls[0] for owner in prepared.owners)

    # Absent API on origin/main FlashInfer omits flags kwarg cleanly.
    monkeypatch.setattr(bs_fixtures, "blockscaled", SimpleNamespace())
    legacy_runs = []

    class _LegacyState:
        required_workspace = 0
        persistent_flags_bytes = 128

        def run(self, src, values, scales, gain, *, out, workspace=None, activation_scale=None):
            legacy_runs.append(out.shape)
            return out

    prepared_legacy = bs_fixtures.benchmark_call(
        _LegacyState(),
        inputs=lambda: operands,
        values=torch.zeros((32, 64), dtype=torch.uint8),
        scales=torch.zeros((32, 2), dtype=torch.uint8),
        gain=None,
        bias=None,
        weight=SimpleNamespace(),
        selected_workspace=lambda nbytes: torch.empty(nbytes, dtype=torch.uint8),
    )
    prepared_legacy.run()
    assert legacy_runs == [(4, 32)]


def test_sm103_projection_wrappers_dispatch_flagged_ops(monkeypatch):
    # packed_out_workspace routes to blockscaled_bf16_out_workspace_flags when flags present & supported.
    flagged_calls = []
    unflagged_calls = []
    monkeypatch.setattr(sm103_projection, "owns", lambda handle: False)
    monkeypatch.setattr(blockscaled, "allocate_persistent_flags", lambda plan, *, device=None: None, raising=False)
    monkeypatch.setattr(blockscaled, "out_workspace", lambda *a: unflagged_calls.append(a))
    monkeypatch.setattr(
        torch.ops.b12x,
        "blockscaled_bf16_out_workspace_flags",
        lambda *a: flagged_calls.append(a),
        raising=False,
    )

    t = torch.zeros((2, 16), dtype=torch.bfloat16)
    ws = torch.zeros(32, dtype=torch.uint8)
    flags = torch.zeros(32, dtype=torch.uint32)
    sm103_projection.packed_out_workspace(t, t, t, None, None, t, ws, "none", None, 11, "any", flags=flags)
    assert len(flagged_calls) == 1 and flagged_calls[0][7] is flags
    assert unflagged_calls == []

    sm103_projection.packed_out_workspace(t, t, t, None, None, t, ws, "none", None, 11, "any", flags=None)
    assert len(unflagged_calls) == 1

    # bf16_out prefers workspace+flags op when workspace is non-empty, flags-only op otherwise.
    monkeypatch.setattr(
        sm103_projection,
        "plan_from_handle",
        lambda handle: SimpleNamespace(component_id="gemm.bf16_gemv"),
    )
    bf16_ws_flags = []
    bf16_flags_only = []
    bf16_plain = []
    monkeypatch.setattr(bf16_gemv, "mm", lambda *a, **kw: None)
    monkeypatch.setattr(
        torch.ops.b12x,
        "bf16_gemv_small_n_out_workspace_flags",
        lambda *a: bf16_ws_flags.append(a),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.b12x,
        "bf16_gemv_small_n_out_flags",
        lambda *a: bf16_flags_only.append(a),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.b12x,
        "bf16_gemv_small_n_out",
        lambda *a: bf16_plain.append(a),
        raising=False,
    )

    sm103_projection.bf16_out(t, t, t, 22, flags=flags, workspace=ws)
    assert len(bf16_ws_flags) == 1 and bf16_ws_flags[0][3] is ws and bf16_ws_flags[0][4] is flags

    sm103_projection.bf16_out(t, t, t, 22, flags=flags, workspace=torch.empty(0, dtype=torch.uint8))
    assert len(bf16_flags_only) == 1 and bf16_flags_only[0][3] is flags

    sm103_projection.bf16_out(t, t, t, 22)
    assert len(bf16_plain) == 1


def test_register_tc_gemv_rope_caches_flagless_runner_and_passes_per_call_flags(monkeypatch):
    import inspect

    assert "flags" not in inspect.signature(projection_overlap.register_tc_gemv_rope).parameters

    prepared_calls = []
    run_calls = []
    monkeypatch.setattr(
        projection_overlap,
        "blockscaled",
        SimpleNamespace(
            allocate_persistent_flags=lambda plan, *, device=None: None,
            prepare_tc_gemv_rope=lambda plan, *, head_dim, rope_dim=64: (
                prepared_calls.append((plan.handle, head_dim, rope_dim)) or SimpleNamespace(tc_flags=None)
            ),
            run_tc_gemv_rope=lambda entry, src, vals, sc, out, angles, ws, *, stream=None, flags=None: (
                run_calls.append((entry, flags))
            ),
        ),
    )

    plan = _FakePlan(301, SimpleNamespace(persistent_flags_bytes=128, device=_cuda_device_stub()))
    caller_flags = torch.zeros(32, dtype=torch.uint32)
    src = torch.zeros((2, 64), dtype=torch.bfloat16)
    vals = torch.zeros((512, 64), dtype=torch.uint8)
    scales = torch.zeros((512, 2), dtype=torch.uint8)
    out = torch.zeros((2, 512), dtype=torch.bfloat16)
    angles = torch.zeros((2, 64), dtype=torch.float32)
    ws = torch.zeros(64, dtype=torch.uint8)
    try:
        assert projection_overlap.register_tc_gemv_rope(plan, head_dim=512, rope_dim=64)
        assert prepared_calls == [(301, 512, 64)]
        runner = projection_overlap._TC_GEMV_ROPE_RUNNERS[(301, 512, 64)]
        assert runner.tc_flags is None

        projection_overlap._run_mxfp8_with_rope(
            src, vals, scales, None, None, 0, out, ws, 301, angles, 512, 64, None, flags=caller_flags
        )
        assert len(run_calls) == 1
        assert run_calls[0] == (runner, caller_flags)
    finally:
        projection_overlap._TC_GEMV_ROPE_RUNNERS.pop((301, 512, 64), None)

    legacy_prepared = []
    legacy_runs = []
    monkeypatch.setattr(
        projection_overlap,
        "blockscaled",
        SimpleNamespace(
            prepare_tc_gemv_rope=lambda plan, *, head_dim, rope_dim=64: (
                legacy_prepared.append((plan.handle, head_dim, rope_dim)) or SimpleNamespace()
            ),
            run_tc_gemv_rope=lambda entry, src, vals, sc, out, angles, ws, *, stream=None: (
                legacy_runs.append(entry)
            ),
        ),
    )
    try:
        assert projection_overlap.register_tc_gemv_rope(plan, head_dim=512, rope_dim=64)
        assert legacy_prepared == [(301, 512, 64)]
        projection_overlap._run_mxfp8_with_rope(
            src, vals, scales, None, None, 0, out, ws, 301, angles, 512, 64, None, flags=caller_flags
        )
        assert len(legacy_runs) == 1
    finally:
        projection_overlap._TC_GEMV_ROPE_RUNNERS.pop((301, 512, 64), None)


def test_overlap_wrappers_route_to_flagged_ops_when_flags_present(monkeypatch):
    # 1. ParallelProjections
    par_calls = []
    monkeypatch.setattr(linear, "_parallel_mx_projections_flags", lambda *a: par_calls.append(a))
    pp = object.__new__(linear.ParallelProjections)
    pp.values = [torch.zeros((4, 4), dtype=torch.uint8)] * 2
    pp.scales = [torch.zeros((4, 1), dtype=torch.uint8)] * 2
    pp.plans = [1, 2]
    pp.stream_handle = 0
    pp.output_layouts = [((2, 4), (4, 1), torch.bfloat16)] * 2
    pp.workspace_sizes = [32, 32]
    f0 = torch.zeros(32, dtype=torch.uint32)
    pp.flag_tensors = [f0]
    pp.flag_indices = [0, -1]
    pp.outputs = None
    pp.workspaces = None
    pp(torch.zeros((2, 4), dtype=torch.bfloat16))
    assert len(par_calls) == 1
    assert par_calls[0][5] == [f0]
    assert par_calls[0][6] == [0, -1]

    # 2. ConcurrentSharedExpert
    exp_starts, exp_joins = [], []
    monkeypatch.setattr(expert_overlap, "_start_shared_expert_flags", lambda *a: exp_starts.append(a))
    monkeypatch.setattr(expert_overlap, "_join_shared_expert_flags", lambda *a: exp_joins.append(a))
    exp = object.__new__(expert_overlap.ConcurrentSharedExpert)
    exp.outputs = None
    exp.output_layouts = (((2, 8), (8, 1), torch.bfloat16), ((2, 4), (4, 1), torch.bfloat16),
                          ((2, 4), (4, 1), torch.bfloat16))
    exp.workspace_nbytes = 32
    exp.encoded_layouts = []
    exp.encoding_offsets = [0, 0, 0]
    exp.quantizers = [0, 0]
    exp.weights = [torch.zeros((8, 4), dtype=torch.bfloat16), torch.zeros((4, 4), dtype=torch.bfloat16)]
    exp.scales = [None, None]
    exp.gains = [None, None]
    exp.activation_scales = [None, None]
    exp.scale_kinds = [0, 0]
    exp.plans = [10, 11, 12]
    exp.activation = "swiglu"
    exp.limit = float("inf")
    exp.round_silu = True
    exp.stream_handle = 0
    exp.launch_order = 0
    exp.flag_tensors = [f0]
    exp.flag_indices = [0, -1]
    src = torch.zeros((2, 4), dtype=torch.bfloat16)
    pending = exp.start(src)
    exp.finish(pending, src)
    assert len(exp_starts) == 1 and exp_starts[0][8] == [f0] and exp_starts[0][9] == [0, -1]
    assert len(exp_joins) == 1 and exp_joins[0][9] == [f0] and exp_joins[0][10] == [0, -1]

    # 3. GLM53 QueryChain
    q_starts, q_joins = [], []
    monkeypatch.setattr(glm53_mla, "_start_query_chain_flags", lambda *a: q_starts.append(a))
    monkeypatch.setattr(glm53_mla, "_join_query_chain_flags", lambda *a: q_joins.append(a))
    qc = object.__new__(glm53_mla.QueryChain)
    qc.source = None
    qc.workspace_nbytes = 32
    qc.encoded_layouts = ()
    qc.persistent_flags = f0
    qc.handle = 55
    qc.stream_handle = 0
    qc.absorb = SimpleNamespace(output=None)
    qc.gather = None
    qc.gather_on_main = False
    qc.projection = SimpleNamespace()
    q_buf = torch.zeros((2, 4), dtype=torch.bfloat16)
    abs_buf = torch.zeros((2, 4), dtype=torch.bfloat16)
    pending_qc = qc.start(src, q_buf, abs_buf, abs_buf)
    qc.finish(pending_qc, src)
    assert len(q_starts) == 1 and q_starts[0][6] is f0
    assert len(q_joins) == 1 and q_joins[0][7] is f0

    # 4. Kimi3 PreparedMLP
    k_starts, k_joins = [], []
    monkeypatch.setattr(kimi3_decoder, "_start_shared_expert_flags", lambda *a: k_starts.append(a))
    monkeypatch.setattr(kimi3_decoder, "_join_shared_expert_flags", lambda *a: k_joins.append(a))
    kmlp = object.__new__(kimi3_decoder.PreparedMLP)
    kmlp.intermediate_width = 4
    kmlp.workspace_nbytes = 32
    kmlp.weights = [torch.zeros((8, 4), dtype=torch.bfloat16), torch.zeros((4, 4), dtype=torch.bfloat16)]
    kmlp.scales = [None, None]
    kmlp.gate_up = SimpleNamespace(plan=SimpleNamespace(handle=1))
    kmlp.down = SimpleNamespace(plan=SimpleNamespace(handle=2))
    kmlp.stream_handle = 0
    kmlp.flag_tensors = [f0]
    kmlp.flag_indices = [0, -1]
    pending_k = kmlp.start(src)
    kmlp.finish(pending_k, src)
    assert len(k_starts) == 1 and k_starts[0][5] == [f0] and k_starts[0][6] == [0, -1]
    assert len(k_joins) == 1 and k_joins[0][4] == [f0]

    # 5. Every flagged overlap custom op declares a mutable flags operand in its Torch schema.
    flagged_ops = (
        ("parallel_mx_projections_flags", "flags"),
        ("mxfp8_projection_rope_flags", "flags"),
        ("start_projection_chain_flags", "flags"),
        ("join_projection_chain_flags", "flags"),
        ("start_attention_query_rope_flags", "q_flags"),
        ("join_attention_query_rope_flags", "q_flags"),
        ("start_attention_aux_indexed_flags", "flags"),
        ("join_attention_aux_indexed_flags", "flags"),
        ("start_shared_expert_flags", "flags"),
        ("join_shared_expert_flags", "flags"),
        ("start_shared_expert_preencoded", "flags"),
        ("join_shared_expert_preencoded", "flags"),
        ("start_dspark_context_flags", "flags"),
        ("join_dspark_context_flags", "flags"),
        ("start_dspark_main_proj_flags", "flags"),
        ("join_dspark_main_proj_flags", "flags"),
        ("start_glm_query_chain_flags", "flags"),
        ("join_glm_query_chain_flags", "flags"),
        ("kimi3_start_shared_expert_flags", "flags"),
        ("kimi3_join_shared_expert_flags", "flags"),
        ("qsa_group_select_async_flags", "proj_flags"),
        ("qsa_attend_joined_flags", "proj_flags"),
        ("wo_projection_inv_rope_padded_out", "flags"),
    )
    assert dspark._start_dspark_context_flags is not None
    assert qsa_sharded._qsa_group_select_async_flags_op is not None
    for op_name, arg_name in flagged_ops:
        overload = getattr(torch.ops.flare, op_name).default
        matching = [arg for arg in overload._schema.arguments if arg.name == arg_name]
        assert len(matching) == 1, f"{op_name} missing {arg_name} argument"
        assert matching[0].alias_info is not None and matching[0].alias_info.is_write, (
            f"{op_name}.{arg_name} must be declared in mutates_args"
        )

    # mxfp8_projection_rope_flags allows angles=None just like mxfp8_projection_rope.
    rope_schema = torch.ops.flare.mxfp8_projection_rope_flags.default._schema
    angles_arg = next(arg for arg in rope_schema.arguments if arg.name == "angles")
    assert angles_arg.type.kind() == "OptionalType"


def test_glm53_query_chain_run_delegates_bf16_through_bf16_out_and_handles_legacy_fallback(monkeypatch):
    monkeypatch.setattr(
        sm103_projection,
        "plan_from_handle",
        lambda handle: SimpleNamespace(component_id="gemm.bf16_gemv"),
    )
    monkeypatch.setattr(bf16_gemv, "mm", lambda *a, **kw: None)

    ws_flags_calls = []
    flags_only_calls = []
    plain_calls = []
    monkeypatch.setattr(
        torch.ops.b12x,
        "bf16_gemv_small_n_out_workspace_flags",
        lambda *a: ws_flags_calls.append(a),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.b12x,
        "bf16_gemv_small_n_out_flags",
        lambda *a: flags_only_calls.append(a),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.b12x,
        "bf16_gemv_small_n_out",
        lambda *a: plain_calls.append(a),
        raising=False,
    )

    absorb_calls = []
    qc = object.__new__(glm53_mla.QueryChain)
    qc.projection = SimpleNamespace(
        dense=False,
        weight=torch.zeros((8, 4), dtype=torch.bfloat16),
        plan=SimpleNamespace(handle=601),
        bias=None,
    )
    qc.absorb = lambda q, *, output, weight=None: absorb_calls.append((q.shape, output.shape))
    qc.gather = None
    qc.gather_on_main = False

    flags = torch.zeros(32, dtype=torch.uint32)
    qc.persistent_flags = flags
    source = torch.zeros((2, 4), dtype=torch.bfloat16)
    query = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
    absorbed = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
    workspace = torch.zeros(64, dtype=torch.uint8)

    # With workspace+flags op available, QueryChain.run passes workspace and flags via bf16_out.
    qc.run(source, query, absorbed, absorbed, workspace, ())
    assert len(ws_flags_calls) == 1
    assert ws_flags_calls[0][3] is workspace
    assert ws_flags_calls[0][4] is flags
    assert ws_flags_calls[0][5] == 601
    assert len(absorb_calls) == 1

    # Without workspace_flags op (e.g. origin/main FlashInfer with #281 only), QueryChain.run
    # falls back cleanly to bf16_gemv_small_n_out_flags without raising TypeError.
    orig_b12x = torch.ops.b12x
    legacy_b12x = SimpleNamespace(
        bf16_gemv_small_n_out_flags=lambda *a: flags_only_calls.append(a),
        bf16_gemv_small_n_out=lambda *a: plain_calls.append(a),
    )
    monkeypatch.setattr(torch.ops, "b12x", legacy_b12x)
    qc.run(source, query, absorbed, absorbed, workspace, ())
    assert len(flags_only_calls) == 1
    assert flags_only_calls[0][3] is flags
    assert flags_only_calls[0][4] == 601

    # Without persistent flags, QueryChain.run dispatches to unflagged bf16_gemv_small_n_out.
    qc.persistent_flags = None
    qc.run(source, query, absorbed, absorbed, workspace, ())
    assert len(plain_calls) == 1
    assert plain_calls[0][3] == 601
    monkeypatch.setattr(torch.ops, "b12x", orig_b12x)

    # QuantizedProjection path in QueryChain.run forwards flags to packed_out_workspace.
    packed_calls = []
    monkeypatch.setattr(
        sm103_projection,
        "packed_out_workspace",
        lambda *a, **kw: packed_calls.append((a, kw)),
    )
    qproj = object.__new__(linear.QuantizedProjection)
    qproj.plan = SimpleNamespace(handle=602)
    qc.projection = qproj
    qc.values = torch.zeros((8, 4), dtype=torch.uint8)
    qc.scales = torch.zeros((8, 1), dtype=torch.uint8)
    qc.persistent_flags = flags
    qc.run(source, query, absorbed, absorbed, workspace, ())
    assert len(packed_calls) == 1
    assert packed_calls[0][1]["flags"] is flags


def test_tc_gemv_rope_cache_miss_never_allocates_persistent_flags_and_index_side_chain_passes_per_layer_flags(
    monkeypatch,
):
    from b12x.preparation import types as prep_types
    from hyperflare_recipes.recipes.deepseek41 import attention as ds41_attention

    def forbid_persistent_zeros(*args, **kwargs):
        raise AssertionError("persistent_zeros must not be called on register_tc_gemv_rope / cache-miss")

    monkeypatch.setattr(persistent_mod, "persistent_zeros", forbid_persistent_zeros)

    run_rope_calls = []
    prepare_calls = []

    # Runner intentionally omits tc_flags attribute to verify no unguarded attribute access.
    monkeypatch.setattr(
        projection_overlap,
        "blockscaled",
        SimpleNamespace(
            allocate_persistent_flags=lambda plan, *, device=None: None,
            prepare_tc_gemv_rope=lambda plan, *, head_dim, rope_dim=64: (
                prepare_calls.append((plan.handle, head_dim, rope_dim))
                or SimpleNamespace(tc_flags_bytes=128)
            ),
            run_tc_gemv_rope=lambda entry, src, vals, sc, out, angles, ws, *, stream=None, flags=None: (
                run_rope_calls.append((entry, out, flags))
            ),
        ),
    )

    shared_plan = _FakePlan(711, SimpleNamespace(persistent_flags_bytes=128, device=_cuda_device_stub()))
    monkeypatch.setattr(prep_types, "plan_from_handle", lambda h: shared_plan)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    monkeypatch.setattr(
        blockscaled,
        "weight_parts",
        lambda w: (w.values, w.scales, None, False),
    )

    flags_l0 = torch.zeros(32, dtype=torch.uint32)
    flags_l1 = torch.zeros(32, dtype=torch.uint32)

    def make_side_chain(layer_flags):
        iq = SimpleNamespace(
            weight=SimpleNamespace(
                values=torch.zeros((128, 64), dtype=torch.uint8),
                scales=torch.zeros((128, 2), dtype=torch.uint8),
                global_scale_kind="none",
            ),
            activation_scale=None,
            plan=shared_plan,
            encoded_layout=None,
            persistent_flags=layer_flags,
        )
        iw = SimpleNamespace(run_into=lambda src, dst: None)
        attn = SimpleNamespace(
            index_query_fused_rope=True,
            index_query_dense_rope=False,
            index_query=iq,
            index_weight=iw,
            selectors=(),
            index_angles=None,
        )
        chain = object.__new__(ds41_attention.IndexSideChain)
        chain.attention = attn
        return chain

    chain_l0 = make_side_chain(flags_l0)
    chain_l1 = make_side_chain(flags_l1)

    query_low = torch.zeros((2, 64), dtype=torch.bfloat16)
    source = torch.zeros((2, 64), dtype=torch.bfloat16)
    angles = torch.zeros((2, 64), dtype=torch.float32)
    out_l0 = torch.zeros((2, 128), dtype=torch.bfloat16)
    out_l1 = torch.zeros((2, 128), dtype=torch.bfloat16)
    ws = torch.zeros(64, dtype=torch.uint8)
    iw_out = torch.zeros((2, 32), dtype=torch.bfloat16)

    projection_overlap._TC_GEMV_ROPE_RUNNERS.pop((711, 128, 64), None)
    try:
        # First call hits cache miss -> register_tc_gemv_rope prepares a flagless runner with no persistent_zeros.
        chain_l0._run_query_core(query_low, source, angles, (), out_l0, ws, iw_out, None, None, ())
        # Second layer shares plan handle 711 and must pass its own distinct flags_l1 without aliasing.
        chain_l1._run_query_core(query_low, source, angles, (), out_l1, ws, iw_out, None, None, ())
        assert prepare_calls == [(711, 128, 64)]
        assert len(run_rope_calls) == 2
        assert run_rope_calls[0][2] is flags_l0
        assert run_rope_calls[1][2] is flags_l1
        assert run_rope_calls[0][2] is not run_rope_calls[1][2]

        # When fused runner is absent (unfused fallback path), IndexSideChain still forwards per-layer flags.
        projection_overlap._TC_GEMV_ROPE_RUNNERS.pop((711, 128, 64), None)
        packed_calls = []
        monkeypatch.setattr(
            projection_overlap,
            "blockscaled",
            SimpleNamespace(
                allocate_persistent_flags=lambda plan, *, device=None: None,
                prepare_tc_gemv_rope=lambda plan, *, head_dim, rope_dim=64: None,
            ),
        )
        monkeypatch.setattr(projection_overlap, "run_quantized_dense_rope", lambda *a, **kw: False)
        monkeypatch.setattr(
            sm103_projection,
            "packed_out_workspace",
            lambda *a, **kw: packed_calls.append(kw),
        )
        class _NoopGridKernel:
            def __getitem__(self, grid):
                return lambda *a, **kw: None

        monkeypatch.setattr(projection_overlap, "_rotate_grouped", _NoopGridKernel())
        chain_l0._run_query_core(query_low, source, angles, (), out_l0, ws, iw_out, None, None, ())
        chain_l1._run_query_core(query_low, source, angles, (), out_l1, ws, iw_out, None, None, ())
        assert len(packed_calls) == 2
        assert packed_calls[0]["flags"] is flags_l0
        assert packed_calls[1]["flags"] is flags_l1
    finally:
        projection_overlap._TC_GEMV_ROPE_RUNNERS.pop((711, 128, 64), None)


def test_wo_projection_padded_inv_rope_and_run_split_forward_persistent_flags(monkeypatch):
    packed_plan = SimpleNamespace(
        handle=801,
        query=SimpleNamespace(groups=2, group_width=64, rank=16, hidden=32, sfb_k_replicated=False),
    )
    monkeypatch.setattr(attention_output, "plan_from_handle", lambda handle: packed_plan)

    def make_matrix():
        return SimpleNamespace(
            values=torch.zeros((2, 16, 64), dtype=torch.uint8),
            scale_mma=torch.zeros((2, 16, 2), dtype=torch.uint8),
            scale_rows=None,
            values_tiled=None,
        )

    weights = SimpleNamespace(
        wo_a=make_matrix(),
        wo_b=make_matrix(),
        groups=2,
        group_width=64,
        rank=16,
        hidden=32,
        sfb_k_replicated=False,
    )
    monkeypatch.setattr(
        attention_output,
        "_wo_weights_from_parts",
        lambda w, sra, srb, ta, tb, plan: weights,
    )

    woa_flags = torch.zeros(32, dtype=torch.uint32)
    wob_flags = torch.zeros(48, dtype=torch.uint32)

    op = object.__new__(attention_output.PreparedGroupedOutputProjection)
    op.plan = packed_plan
    op.device = torch.device("cpu")
    op.prequantized = False
    op.inv_rope = True
    op._fused_inv_rope = True
    op.micro_chunks = 1
    op.micro_rows = 4
    op.weights = weights
    op.output = None
    op.scratch = None
    op.output_layout = ((4, 32), (32, 1), torch.bfloat16)
    op.scratch_layout = (((64,), torch.uint8),)
    op.positions = torch.arange(4, dtype=torch.int64)
    op.cos_sin_cache = torch.zeros((8, 64), dtype=torch.float32)
    op.woa_persistent_flags = woa_flags
    op.wob_persistent_flags = wob_flags
    op._persistent_flags_finalized = True

    inv_calls = []
    monkeypatch.setattr(
        attention_output,
        "wo_projection",
        SimpleNamespace(
            run_inv_rope_out=lambda o, pos, cs, w, *, out, scratch, plan, **kw: inv_calls.append(
                (o.shape, out.shape, plan.handle, kw)
            ),
            run_inv_rope_wo_a=lambda o, pos, cs, wo_a, *, scratch, plan, **kw: (
                inv_calls.append(("wo_a", kw)) or scratch[:1]
            ),
            run_wo_b=lambda dep, wo_b, *, out, scratch, plan, **kw: inv_calls.append(("wo_b", kw)),
        ),
    )

    src = torch.zeros((4, 2, 64), dtype=torch.bfloat16)
    padded_out = op(src, pad_rows=8)
    assert padded_out.shape == (8, 32)
    assert len(inv_calls) == 1
    assert inv_calls[0][0] == (4, 2, 64)
    assert inv_calls[0][1] == (4, 32)
    assert inv_calls[0][2] == 801
    assert inv_calls[0][3]["woa_flags"] is woa_flags
    assert inv_calls[0][3]["wob_flags"] is wob_flags

    # run_split forwards per-instance woa_persistent_flags and wob_persistent_flags.
    inv_calls.clear()
    split_out = op.run_split(src, wo_a=weights.wo_a, finish_wo_b_fn=lambda dep: weights.wo_b, pad_rows=8)
    assert split_out.shape == (8, 32)
    assert inv_calls == [("wo_a", {"flags": woa_flags}), ("wo_b", {"flags": wob_flags})]

    # Absent persistent flags (origin/main FlashInfer) omits flag kwargs on padded inv-RoPE and run_split.
    legacy_calls = []
    monkeypatch.setattr(
        attention_output,
        "wo_projection",
        SimpleNamespace(
            run_inv_rope_out=lambda o, pos, cs, w, *, out, scratch, plan: legacy_calls.append(
                ("padded", out.shape)
            ),
            run_inv_rope_wo_a=lambda o, pos, cs, wo_a, *, scratch, plan: (
                legacy_calls.append(("wo_a",)) or scratch[:1]
            ),
            run_wo_b=lambda dep, wo_b, *, out, scratch, plan: legacy_calls.append(("wo_b", out.shape)),
        ),
    )
    op.woa_persistent_flags = None
    op.wob_persistent_flags = None
    assert op(src, pad_rows=8).shape == (8, 32)
    assert op.run_split(src, wo_a=weights.wo_a, finish_wo_b_fn=lambda dep: weights.wo_b, pad_rows=8).shape == (8, 32)
    assert legacy_calls == [("padded", (4, 32)), ("wo_a",), ("wo_b", (4, 32))]


def test_packed_out_workspace_falls_back_when_flagged_op_absent_and_preencoded_shared_expert_forwards_flags(
    monkeypatch,
):
    # packed_out_workspace falls back to blockscaled.out_workspace if blockscaled_bf16_out_workspace_flags is missing.
    unflagged_calls = []
    monkeypatch.setattr(sm103_projection, "owns", lambda handle: False)
    monkeypatch.setattr(blockscaled, "allocate_persistent_flags", lambda plan, *, device=None: None, raising=False)
    monkeypatch.setattr(blockscaled, "out_workspace", lambda *a: unflagged_calls.append(a))
    monkeypatch.setattr(torch.ops, "b12x", SimpleNamespace())

    t = torch.zeros((2, 16), dtype=torch.bfloat16)
    ws = torch.zeros(32, dtype=torch.uint8)
    f0 = torch.zeros(32, dtype=torch.uint32)
    sm103_projection.packed_out_workspace(t, t, t, None, None, t, ws, "none", None, 11, "any", flags=f0)
    assert len(unflagged_calls) == 1

    # ConcurrentSharedExpert forwards persistent flags when external_encoded is active.
    pre_starts, pre_joins = [], []
    monkeypatch.setattr(expert_overlap, "_start_shared_expert_preencoded", lambda *a: pre_starts.append(a))
    monkeypatch.setattr(expert_overlap, "_join_shared_expert_preencoded", lambda *a: pre_joins.append(a))
    exp = object.__new__(expert_overlap.ConcurrentSharedExpert)
    exp.outputs = None
    exp.output_layouts = (
        ((2, 8), (8, 1), torch.bfloat16),
        ((2, 4), (4, 1), torch.bfloat16),
        ((2, 4), (4, 1), torch.bfloat16),
    )
    exp.workspace_nbytes = 32
    exp.encoded_layouts = []
    exp.encoding_offsets = [0, 0, 0]
    exp.quantizers = [0, 0]
    exp.weights = [torch.zeros((8, 4), dtype=torch.bfloat16), torch.zeros((4, 4), dtype=torch.bfloat16)]
    exp.scales = [None, None]
    exp.gains = [None, None]
    exp.activation_scales = [None, None]
    exp.scale_kinds = [0, 0]
    exp.plans = [10, 11, 12]
    exp.activation = "swiglu"
    exp.limit = float("inf")
    exp.round_silu = True
    exp.stream_handle = 0
    exp.launch_order = 0
    exp.accept_external_encoded = True
    exp.flag_tensors = [f0]
    exp.flag_indices = [-1, 0]
    src = torch.zeros((2, 4), dtype=torch.bfloat16)
    ext_bases = (
        torch.zeros((2, 4), dtype=torch.uint8),
        torch.zeros((2, 1), dtype=torch.uint8),
        torch.zeros((2, 1), dtype=torch.uint8),
    )
    pending = exp.start(src, encoded_bases=ext_bases)
    exp.finish(pending, src)
    assert len(pre_starts) == 1 and pre_starts[0][9] == [f0] and pre_starts[0][10] == [-1, 0]
    assert len(pre_joins) == 1 and pre_joins[0][10] == [f0] and pre_joins[0][11] == [-1, 0]
