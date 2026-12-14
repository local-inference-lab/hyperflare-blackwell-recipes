# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for the DeepSeek V4.1 DP-EP Layer 2 qualification driver."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from ignition.cli import environment
from ignition.cli.config import Configuration
from ignition.errors import UsageError

from hyperflare_recipes.components.collectives import PreparedEpAllToAll
from hyperflare_recipes.recipes.deepseek41.config import EP_NUM_BANKS
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, RECIPE
from qualify import deepseek41_dp_ep as qual


def _quantize_mxfp8_row_major(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode BF16/FP32 2-D tensor into block-32 float8_e4m3fn + row-major UE8M0 uint8 scales."""
    f32 = x.float().reshape(x.shape[0], -1, 32)
    amax = f32.abs().amax(dim=-1, keepdim=True)
    needed = amax / 448.0
    exp = torch.where(
        needed > 0,
        torch.ceil(torch.log2(needed.clamp_min(2.0**-126))),
        torch.full_like(needed, -127.0),
    )
    ue8m0 = (exp + 127.0).clamp(0.0, 254.0).to(torch.uint8)
    scale = (ue8m0.to(torch.int32) << 23).view(torch.float32)
    inv_scale = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    q = (f32 * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape_as(x)
    return q, ue8m0.squeeze(-1).contiguous()


def _parse_and_resolve(argv: list[str], *, world_size: int = 4, config: Configuration | None = None, require_dp_ep: bool = True):
    parser, _ = qual.build_parser(world_size=world_size)
    full = ["--gpus", ",".join(map(str, range(world_size))), "--output", "/tmp/unused.json", *argv]
    args = parser.parse_args(full)
    gpus = tuple(SimpleNamespace(capability=(12, 0)) for _ in range(world_size))
    with patch.object(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", return_value=True):
        return args, qual.resolve_parameters(args, config, world_size=world_size, require_dp_ep=require_dp_ep, gpus=gpus)


class _SimulatedEpRuntime:
    """In-process multi-rank EP runtime implementing PreparedEpAllToAll's buffer contract on CPU."""

    def __init__(
        self,
        shared_state: dict,
        *,
        rank: int,
        world_size: int,
        max_local_tokens: int,
        hidden_size: int,
        local_experts: int,
        topk: int,
        dispatch_codec: str,
        expert_layout: str,
        expose_valid_tokens: bool = False,
    ):
        self._shared = shared_state
        self.rank = rank
        self.world_size = world_size
        self.max_local_tokens = max_local_tokens
        self.hidden_size = hidden_size
        self.local_experts = local_experts
        self.total_experts = local_experts * world_size
        self.topk = topk
        self.dispatch_codec = dispatch_codec
        self.expert_layout = expert_layout
        self.device = torch.device("cpu")
        max_ep = world_size * max_local_tokens
        if dispatch_codec == "mxfp8":
            self._ep_values = torch.zeros((max_ep, hidden_size), dtype=torch.float8_e4m3fn)
            self._ep_scales = torch.zeros((max_ep, hidden_size // 32), dtype=torch.uint8)
        else:
            self._ep_values = torch.zeros((max_ep, hidden_size), dtype=torch.bfloat16)
            self._ep_scales = None
        self._ep_topk_ids = torch.full((max_ep, topk), -1, dtype=torch.int32)
        self._ep_topk_weights = torch.zeros((max_ep, topk), dtype=torch.float32)
        self._recv_meta: list[tuple[int, int]] = []
        if expose_valid_tokens:
            self.ep_valid_tokens = torch.zeros((1,), dtype=torch.int32)

    def dispatch_buffers(self, max_ep_tokens: int):
        scales = None if self._ep_scales is None else self._ep_scales[:max_ep_tokens]
        return (
            self._ep_values[:max_ep_tokens],
            scales,
            self._ep_topk_ids[:max_ep_tokens],
            self._ep_topk_weights[:max_ep_tokens],
        )

    def dispatch_start(self, source, topk_ids, topk_weights, *, live_local_tokens, max_local_tokens):
        live = int(live_local_tokens.item())
        self._shared.setdefault("sent", {})[self.rank] = (
            source[:live].clone(),
            topk_ids[:live].clone(),
            topk_weights[:live].clone(),
        )

    def dispatch_wait(self, *, live_local_tokens, max_local_tokens, max_ep_tokens):
        self._ep_values.zero_()
        if self._ep_scales is not None:
            self._ep_scales.zero_()
        self._ep_topk_ids.fill_(-1)
        self._ep_topk_weights.zero_()
        self._recv_meta = []
        cursor = 0
        interleaved = self.expert_layout == "interleaved"
        for src in range(self.world_size):
            src_x, src_ids, src_w = self._shared["sent"][src]
            for tok in range(src_x.shape[0]):
                local_ids = [-1] * self.topk
                hit = False
                for slot in range(self.topk):
                    expert = int(src_ids[tok, slot].item())
                    if 0 <= expert < self.total_experts:
                        owner = expert % self.world_size if interleaved else expert // self.local_experts
                        loc = expert // self.world_size if interleaved else expert - owner * self.local_experts
                        if owner == self.rank:
                            local_ids[slot] = loc
                            hit = True
                if hit:
                    if self.dispatch_codec == "mxfp8":
                        q, s = _quantize_mxfp8_row_major(src_x[tok : tok + 1])
                        self._ep_values[cursor] = q[0]
                        self._ep_scales[cursor] = s[0]
                    else:
                        self._ep_values[cursor] = src_x[tok]
                    self._ep_topk_ids[cursor] = torch.tensor(local_ids, dtype=torch.int32)
                    self._ep_topk_weights[cursor] = src_w[tok]
                    self._recv_meta.append((src, tok))
                    cursor += 1
        vals, scales, ids, weights = self.dispatch_buffers(max_ep_tokens)
        if hasattr(self, "ep_valid_tokens"):
            self.ep_valid_tokens.fill_(cursor)
            return SimpleNamespace(
                values=vals,
                scales=scales,
                topk_ids=ids,
                topk_weights=weights,
                num_valid_tokens=self.ep_valid_tokens,
            )
        return SimpleNamespace(values=vals, scales=scales, topk_ids=ids, topk_weights=weights)

    def combine(self, ep_out, *, out, addend, live_local_tokens, max_local_tokens, max_ep_tokens):
        partials = self._shared.setdefault("partials", {})
        for row_idx, (src, tok) in enumerate(self._recv_meta):
            key = (src, tok)
            value = ep_out[row_idx].float()
            partials[key] = value if key not in partials else partials[key] + value
        self._shared["combine_ready"] = self._shared.get("combine_ready", 0) + 1
        if self._shared["combine_ready"] == self.world_size:
            for r, (target_out, target_add, target_live) in self._shared.pop("pending_outs", {}).items():
                self._finish_rank(r, target_out, target_add, target_live)
            self._finish_rank(self.rank, out, addend, int(live_local_tokens.item()))
            self._shared.clear()
        else:
            self._shared.setdefault("pending_outs", {})[self.rank] = (out, addend, int(live_local_tokens.item()))

    def _finish_rank(self, rank, out, addend, live):
        partials = self._shared.get("partials", {})
        out.zero_()
        for tok in range(live):
            acc = partials.get((rank, tok), torch.zeros(self.hidden_size, dtype=torch.float32))
            if addend is not None:
                acc = acc + addend[tok].float()
            out[tok] = acc.to(out.dtype)

    def reset_state(self, *, reallocate: bool = False):
        if reallocate:
            self._ep_values = self._ep_values.clone()
        else:
            self._ep_values.zero_()
            if self._ep_scales is not None:
                self._ep_scales.zero_()
            self._ep_topk_ids.fill_(-1)
            self._ep_topk_weights.zero_()


def test_parse_gpu_list_and_environment_apply(monkeypatch, tmp_path):
    assert qual.parse_gpu_list("0, 1,2,3") == ("0", "1", "2", "3")
    assert qual.parse_gpu_list("GPU-aaa,GPU-bbb") == ("GPU-aaa", "GPU-bbb")
    for bad in ("", "   ", "0,,1", "0,1,0", ",0"):
        with pytest.raises(ValueError):
            qual.parse_gpu_list(bad)

    cfg = Configuration.load(None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    environment.apply(cfg, qual.gpu_descriptors(("0", "1", "2", "3")))
    assert environment.os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    environment.apply(cfg, qual.gpu_descriptors(("GPU-aaa", "GPU-bbb")))
    assert environment.os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-aaa,GPU-bbb"


def test_resolve_parameters_enforces_shipped_dp_ep_contract(tmp_path):
    args, params = _parse_and_resolve(["--dp-ep", "--max-concurrency-per-rank", "64"])
    assert params.dp_ep is True
    assert params.max_concurrency == 64
    assert params.max_concurrency_per_rank is None
    assert params.ep_dispatch_codec == "mxfp8"
    assert params.ep_combine_codec == "bf16"
    assert params.ep_expert_layout == "interleaved"
    spec = qual.validate_ep_ops_spec(args, params, world_size=4)
    assert spec.local_experts == 96

    _, alt = _parse_and_resolve(
        [
            "--dp-ep",
            "--max-concurrency-per-rank",
            "16",
            "--ep-dispatch-codec",
            "bf16",
            "--ep-combine-codec",
            "mxfp8",
            "--ep-expert-layout",
            "contiguous",
            "--ep-hetero-recv-tokens",
            "8192",
        ],
        world_size=8,
    )
    assert alt.max_concurrency == 16
    assert alt.ep_dispatch_codec == "bf16"
    assert alt.ep_combine_codec == "mxfp8"
    assert alt.ep_expert_layout == "contiguous"
    assert alt.ep_hetero_recv_tokens == 8192

    with pytest.raises(UsageError, match="--dp-ep is required"):
        _parse_and_resolve([])
    with pytest.raises(UsageError, match="--max-concurrency is ambiguous with --dp-ep"):
        _parse_and_resolve(["--dp-ep", "--max-concurrency", "64"])
    limit = RECIPE.parameters.max_concurrency_limit
    with pytest.raises(UsageError, match=f"1 through {limit}"):
        _parse_and_resolve(["--dp-ep", "--max-concurrency-per-rank", str(limit + 1)])
    with pytest.raises(UsageError, match="world size 3"):
        _parse_and_resolve(["--dp-ep", "--max-concurrency-per-rank", "16"], world_size=3)
    with pytest.raises(UsageError, match="ep-hetero-recv-tokens"):
        _parse_and_resolve(["--dp-ep", "--ep-hetero-recv-tokens", "16385"], world_size=4)

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("[defaults]\nmax_concurrency = 16\n")
    cfg = Configuration.load(cfg_path)
    with pytest.raises(UsageError, match="ambiguous with --dp-ep"):
        _parse_and_resolve(["--dp-ep"], config=cfg)
    _, overridden = _parse_and_resolve(["--dp-ep", "--max-concurrency-per-rank", "32"], config=cfg)
    assert overridden.max_concurrency == 32


def test_build_model_subprocess_argv_rewrites_reference_flags(tmp_path):
    raw = [
        "--gpus=0,1,2,3",
        "--output",
        str(tmp_path / "out.json"),
        "--mode",
        "all",
        "--dp-ep",
        "--max-concurrency-per-rank",
        "64",
        "--ep-dispatch-codec=bf16",
        "--ep-combine-codec",
        "mxfp8",
        "--ep-expert-layout",
        "contiguous",
        "--ep-hetero-recv-tokens",
        "8192",
        "--dp-ep-narrow-max-fleet-concurrency",
        "32",
        "--reference-gpus",
        "0,1",
        "--save-reference",
        str(tmp_path / "ref.pt"),
        "--prefill-chunk",
        "4096",
        "--no-stream-overlap",
    ]
    cand = qual.build_model_subprocess_argv(
        raw, role="candidate", gpus=("0", "1", "2", "3"), output_path=tmp_path / "c.json", trace_path=tmp_path / "c.pt"
    )
    assert "--dp-ep" in cand
    assert "--max-concurrency-per-rank" in cand and "64" in cand
    assert "--ep-dispatch-codec=bf16" in cand
    assert "--dp-ep-narrow-max-fleet-concurrency" in cand and "32" in cand
    assert "--reference-gpus" not in cand and "--save-reference" not in cand
    assert cand[-10:] == [
        "--gpus", "0,1,2,3", "--mode", "model", "--internal-role", "candidate",
        "--output", str(tmp_path / "c.json"), "--trace-out", str(tmp_path / "c.pt"),
    ]

    ref = qual.build_model_subprocess_argv(
        raw, role="reference", gpus=("0", "1"), output_path=tmp_path / "r.json", trace_path=tmp_path / "r.pt"
    )
    assert "--dp-ep" not in ref
    assert "--max-concurrency-per-rank" not in ref
    assert "--max-concurrency" in ref and ref[ref.index("--max-concurrency") + 1] == "64"
    assert not any(token.startswith(("--ep-", "--dp-ep-")) for token in ref)
    assert "32" not in ref
    assert "--prefill-chunk" in ref and "--no-stream-overlap" in ref

    ref_eq = qual.build_model_subprocess_argv(
        ["--gpus", "0,1,2,3", "--output", str(tmp_path / "out.json"), "--dp-ep", "--max-concurrency-per-rank=64", "--dp-ep-narrow-max-fleet-concurrency=32"],
        role="reference",
        gpus=("0", "1", "2", "3"),
        output_path=tmp_path / "r2.json",
        trace_path=tmp_path / "r2.pt",
    )
    assert not any(token.startswith(("--ep-", "--dp-ep-")) for token in ref_eq)
    assert "--max-concurrency" in ref_eq and "64" in ref_eq


def test_validate_reference_plan_and_preparation_config(tmp_path):
    assert qual.validate_reference_plan(4, None, None) is None
    assert qual.validate_reference_plan(8, ("0", "1", "2", "3"), None) == ("0", "1", "2", "3")
    with pytest.raises(UsageError, match="unsupported for world size 2"):
        qual.validate_reference_plan(2, None, None)
    with pytest.raises(UsageError, match="unsupported for world size 8"):
        qual.validate_reference_plan(8, None, None)
    artifact = tmp_path / "ref.pt"
    artifact.write_bytes(b"placeholder")
    assert qual.validate_reference_plan(8, None, artifact) is None
    with pytest.raises(UsageError, match="not both"):
        qual.validate_reference_plan(4, ("0", "1", "2", "3"), artifact)
    with pytest.raises(UsageError, match="does not exist"):
        qual.validate_reference_plan(4, None, tmp_path / "missing.pt")

    _, params = _parse_and_resolve(["--dp-ep", "--max-concurrency-per-rank", "48"])
    with patch.object(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", return_value=True):
        cfg = qual.build_preparation_config(params, world_size=4, kernel_cache=tmp_path)
        assert cfg.dp_ep is True
        assert cfg.max_active == 48
        assert cfg.devices == (0, 1, 2, 3)
        assert cfg.kernel_cache == tmp_path
        assert cfg.snapshot_budget_bytes > 0
        _, dspark_params = _parse_and_resolve(["--dp-ep", "--max-concurrency-per-rank", "48", "--speculative-method", "dspark"])
        assert qual.build_preparation_config(dspark_params, world_size=4, kernel_cache=tmp_path).snapshot_budget_bytes == cfg.snapshot_budget_bytes


def test_strip_geometry_and_heterogeneous_live_schedule():
    assert qual.validate_strip_geometry(64, 95) == (64, 2, 31)
    assert qual.validate_strip_geometry(4096, 4225) == (4096, 2, 129)
    for cap, total in ((0, 16), (64, 64), (64, 32), (64, 96), (64, 128), (4097, 5000)):
        with pytest.raises(ValueError):
            qual.validate_strip_geometry(cap, total)

    schedule = qual.heterogeneous_live_schedule(4, 64, epochs=EP_NUM_BANKS * 2 + 1)
    flat = {value for row in schedule for value in row}
    assert len(schedule) == 5 and all(len(row) == 4 for row in schedule)
    assert {0, 1, 64}.issubset(flat)
    assert any(1 < value < 64 for value in flat)

    multi = qual.heterogeneous_live_schedule(4, 95, epochs=EP_NUM_BANKS * 2 + 1, strip_tokens=64)
    multi_flat = {value for row in multi for value in row}
    assert {0, 1, 64, 95}.issubset(multi_flat)
    assert any(1 < value < 64 for value in multi_flat)
    assert any(64 < value < 95 for value in multi_flat)


@pytest.mark.parametrize("expert_layout", ("interleaved", "contiguous"))
@pytest.mark.parametrize("dispatch_codec", ("bf16", "mxfp8"))
@pytest.mark.parametrize("include_addend", (True, False))
def test_simulated_multirank_ep_parity_and_reset_buffer_identity(expert_layout, dispatch_codec, include_addend):
    world_size, strip_cap, hidden, total_experts, topk = 4, 8, 64, 16, 4
    shared: dict = {}
    runtimes = [
        _SimulatedEpRuntime(
            shared,
            rank=r,
            world_size=world_size,
            max_local_tokens=strip_cap,
            hidden_size=hidden,
            local_experts=total_experts // world_size,
            topk=topk,
            dispatch_codec=dispatch_codec,
            expert_layout=expert_layout,
        )
        for r in range(world_size)
    ]
    ops = [
        PreparedEpAllToAll(rt, max_local_tokens=strip_cap, hidden_size=hidden, topk=topk, dispatch_codec=dispatch_codec)
        for rt in runtimes
    ]
    expert_fns = [
        qual.make_local_expert_fn(total_experts, rank=r, world_size=world_size, expert_layout=expert_layout, device="cpu")
        for r in range(world_size)
    ]
    before = [qual.snapshot_ep_dispatch_buffers(op, runtime=rt) for op, rt in zip(ops, runtimes, strict=True)]
    for rt, op, snap in zip(runtimes, ops, before, strict=True):
        rt.reset_state(reallocate=False)
        qual.assert_dispatch_buffers_preserved(
            snap, qual.snapshot_ep_dispatch_buffers(op, runtime=rt), label=f"rank{rt.rank}"
        )

    counts = [0, 3, 7, 8]
    inputs = [
        qual.make_rank_step_inputs(r, world_size, strip_cap, hidden, total_experts, topk, live_tokens=counts[r], epoch=2, seed=42)
        for r in range(world_size)
    ]
    pending = [
        ops[r].start_dispatch(*inputs[r], live_local=torch.tensor([counts[r]], dtype=torch.int32))
        for r in range(world_size)
    ]
    dispatched = [ops[r].finish_dispatch(pending[r]) for r in range(world_size)]
    ep_outs = [expert_fns[r](v, i, w, a_scales=s) for r, (v, s, i, w) in enumerate(dispatched)]
    outputs = [
        ops[r].combine(
            ep_outs[r],
            addend=(inputs[r][0] * qual._SHARED_SCALE).to(torch.bfloat16) if include_addend else None,
            live_local=torch.tensor([counts[r]], dtype=torch.int32),
        )
        for r in range(world_size)
    ]
    for r in range(world_size):
        ref = qual.reference_dp_ep_ffn(
            *inputs[r], live_tokens=counts[r], total_experts=total_experts, include_addend=include_addend
        )
        qual.check_ep_step_output(
            outputs[r], ref, live_tokens=counts[r], dispatch_codec=dispatch_codec, combine_codec="bf16", label=f"rank{r}"
        )

    # Swapping expert_layout must fail parity (proves expert gains detect owner/layout mismatch).
    wrong_layout = "contiguous" if expert_layout == "interleaved" else "interleaved"
    wrong_fn = qual.make_local_expert_fn(total_experts, rank=3, world_size=world_size, expert_layout=wrong_layout, device="cpu")
    assert not torch.equal(expert_fns[3](dispatched[3][0], dispatched[3][2], dispatched[3][3], a_scales=dispatched[3][1]),
                           wrong_fn(dispatched[3][0], dispatched[3][2], dispatched[3][3], a_scales=dispatched[3][1]))

    # Reallocating a runtime-owned dispatch buffer behind the existing wrapper must fail storage-identity validation.
    runtimes[0].reset_state(reallocate=True)
    with pytest.raises(AssertionError, match="runtime\\.ep_values"):
        qual.assert_dispatch_buffers_preserved(
            before[0], qual.snapshot_ep_dispatch_buffers(ops[0], runtime=runtimes[0]), label="reallocated"
        )


def test_single_rank_multistrip_padded_tail_matches_reference():
    strip_cap, total_tokens, hidden, total_experts, topk = 8, 13, 64, 8, 2
    shared: dict = {}
    rt = _SimulatedEpRuntime(
        shared, rank=0, world_size=1, max_local_tokens=strip_cap, hidden_size=hidden,
        local_experts=total_experts, topk=topk, dispatch_codec="bf16", expert_layout="interleaved",
    )
    ep_op = PreparedEpAllToAll(rt, max_local_tokens=strip_cap, hidden_size=hidden, topk=topk, dispatch_codec="bf16")
    layer = object.__new__(PreparedLayer)
    layer.ep_strip_tokens, layer.ep_num_strips, tail_tokens = qual.validate_strip_geometry(strip_cap, total_tokens)
    layer.ep_tail_live = ep_op.live_count_tensor(tail_tokens)
    layer.ep_a2a = ep_op
    layer.shared = lambda norm: (norm * qual._SHARED_SCALE).to(norm.dtype)
    layer.experts = qual.make_local_expert_fn(total_experts, rank=0, world_size=1, expert_layout="interleaved", device="cpu")

    x, ids, w = qual.make_rank_step_inputs(0, 1, total_tokens, hidden, total_experts, topk, live_tokens=total_tokens, epoch=0, seed=7)
    static_out = layer._run_dp_ep_ffn(x, ids, w, live_local=None)
    static_ref = qual.reference_dp_ep_ffn(x, ids, w, live_tokens=total_tokens, total_experts=total_experts)
    qual.check_ep_step_output(static_out, static_ref, live_tokens=total_tokens, dispatch_codec="bf16", combine_codec="bf16", label="static")

    for live in (0, 5, 8, 11, 13):
        xd, idsd, wd = qual.make_rank_step_inputs(0, 1, total_tokens, hidden, total_experts, topk, live_tokens=live, epoch=live, seed=9)
        dyn_out = layer._run_dp_ep_ffn(xd, idsd, wd, live_local=torch.tensor([live], dtype=torch.int32))
        dyn_ref = qual.reference_dp_ep_ffn(xd, idsd, wd, live_tokens=live, total_experts=total_experts)
        qual.check_ep_step_output(dyn_out, dyn_ref, live_tokens=live, dispatch_codec="bf16", combine_codec="bf16", label=f"dyn-{live}")


def test_inactive_zero_fill_metrics_allocator_and_prompt_helpers():
    clean = torch.zeros((4, 32), dtype=torch.bfloat16)
    clean[0] = 1.0
    qual.assert_inactive_rows_bitwise_zero(clean, 1, label="clean")
    for bad_val in (float("nan"), float("inf"), 0.25, -0.0):
        dirty = clean.clone()
        dirty[2, 5] = bad_val
        with pytest.raises(AssertionError, match="non-zero raw byte"):
            qual.assert_inactive_rows_bitwise_zero(dirty, 1, label="dirty")

    empty_metrics = qual.vector_parity_metrics(torch.empty((0, 32)), torch.empty((0, 32)))
    assert empty_metrics["rows"] == 0 and empty_metrics["cosine_similarity"] == 1.0
    with pytest.raises(ValueError, match="shape mismatch"):
        qual.vector_parity_metrics(torch.zeros((2, 32)), torch.zeros((3, 32)))
    with pytest.raises(ValueError, match="non-finite"):
        qual.vector_parity_metrics(torch.tensor([1.0, float("nan")]), torch.tensor([1.0, 2.0]))

    ref = torch.ones((2, 32), dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="parity out of bounds"):
        qual.check_ep_step_output(-ref, ref, live_tokens=2, dispatch_codec="bf16", combine_codec="bf16", label="negated")

    base_stats = {key: 10 for key in qual.ALLOCATOR_STAT_KEYS}
    assert qual.allocator_stable(base_stats, dict(base_stats)) is True
    for key in qual.ALLOCATOR_STAT_KEYS:
        mutated = dict(base_stats, **{key: 11})
        assert qual.allocator_stable(base_stats, mutated) is False

    assert qual.extend_prompt_tokens([10, 20, 30], 7) == [10, 20, 30, 10, 20, 30, 10]
    assert qual.extend_prompt_tokens([10, 20, 30], 2) == [10, 20, 30]
    with pytest.raises(ValueError):
        qual.extend_prompt_tokens([], 4)
    with pytest.raises(ValueError):
        qual.extend_prompt_tokens([10], 0)


def test_memory_report_audit_and_model_trace_comparison():
    _, params = _parse_and_resolve(["--dp-ep", "--max-concurrency-per-rank", "64"])
    good_rank = {
        "world_size": 4,
        "dp_ep": True,
        "ep_dispatch_codec": "mxfp8",
        "ep_combine_codec": "bf16",
        "ep_expert_layout": "interleaved",
        "ep_max_local_tokens": 4096,
        "ep_hetero_recv_tokens": 0,
        "dp_ep_narrow_max_fleet_concurrency": 0,
        "ep_slab_bytes": 573_308_928,
        "narrow_collective_slab_bytes": 0,
    }
    audit = qual.validate_dp_ep_memory_reports([dict(good_rank) for _ in range(4)], params)
    assert audit["world_size"] == 4 and len(audit["ep_slab_bytes_per_rank"]) == 4
    assert audit["dp_ep_narrow_max_fleet_concurrency"] == 0
    with pytest.raises(AssertionError, match="ep_slab_bytes"):
        qual.validate_dp_ep_memory_reports([dict(good_rank), dict(good_rank), dict(good_rank), {**good_rank, "ep_slab_bytes": 0}], params)
    with pytest.raises(AssertionError, match="dp_ep"):
        qual.validate_dp_ep_memory_reports([{**good_rank, "dp_ep": False}, *(dict(good_rank) for _ in range(3))], params)
    with pytest.raises(AssertionError, match="narrow_collective_slab_bytes"):
        qual.validate_dp_ep_memory_reports([{**good_rank, "narrow_collective_slab_bytes": 4096}, *(dict(good_rank) for _ in range(3))], params)
    with pytest.raises(AssertionError, match="narrow_graphs"):
        qual.validate_dp_ep_memory_reports([{**good_rank, "narrow_graphs": 1}, *(dict(good_rank) for _ in range(3))], params)

    _, narrow_params = _parse_and_resolve(["--dp-ep", "--max-concurrency-per-rank", "64", "--dp-ep-narrow-max-fleet-concurrency", "32"])
    narrow_rank = {
        **good_rank,
        "dp_ep_narrow_max_fleet_concurrency": 32,
        "narrow_collective_slab_bytes": 4_194_304,
        "narrow_graphs": 42,
    }
    narrow_audit = qual.validate_dp_ep_memory_reports([dict(narrow_rank) for _ in range(4)], narrow_params)
    assert narrow_audit["dp_ep_narrow_max_fleet_concurrency"] == 32
    assert narrow_audit["narrow_collective_slab_bytes_per_rank"] == [4_194_304] * 4
    assert narrow_audit["narrow_graphs_per_rank"] == [42] * 4
    for bad_override, match in (
        ({"dp_ep_narrow_max_fleet_concurrency": 16}, "dp_ep_narrow_max_fleet_concurrency"),
        ({"narrow_collective_slab_bytes": 0}, "narrow_collective_slab_bytes"),
        ({"narrow_graphs": 0}, "narrow_graphs"),
    ):
        with pytest.raises(AssertionError, match=match):
            qual.validate_dp_ep_memory_reports([{**narrow_rank, **bad_override}, *(dict(narrow_rank) for _ in range(3))], narrow_params)

    h0 = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
    h1 = torch.tensor([1.0, 2.0, 3.0, 4.0625], dtype=torch.bfloat16)
    reference = {
        "checkpoint_revision": "rev1",
        "workloads": {
            "math": {
                "prompt_token_ids": [1, 2, 3],
                "tokens": [10, 20, 30],
                "prefill_last_hidden": h0,
                "step_hidden": [
                    {"consumed_tokens": 4, "hidden": h0},
                    {"consumed_tokens": 6, "hidden": h0},
                ],
            }
        },
    }
    candidate = {
        "checkpoint_revision": "rev1",
        "workloads": {
            "math": {
                "prompt_token_ids": [1, 2, 3],
                "tokens": [10, 99, 30],
                "prefill_last_hidden": h1,
                "step_hidden": [
                    {"consumed_tokens": 4, "hidden": h1},
                    {"consumed_tokens": 5, "hidden": -h0},  # Misaligned consumed count must be skipped.
                ],
            }
        },
    }
    diff = qual.compare_model_traces(candidate, reference, max_hidden_rel_l2=0.05, min_hidden_cosine=0.999)
    assert diff["math"]["first_token_difference"] == 1
    assert diff["math"]["matching_prefix_tokens"] == 1
    assert diff["math"]["tokens_equal"] is False
    assert [step["consumed_tokens"] for step in diff["math"]["aligned_decode_steps"]] == [4]

    with pytest.raises(AssertionError, match="max-hidden-rel-l2"):
        qual.compare_model_traces(candidate, reference, max_hidden_rel_l2=1e-6)
    with pytest.raises(AssertionError, match="checkpoint revision mismatch"):
        qual.compare_model_traces({**candidate, "checkpoint_revision": "rev2"}, reference)


def test_replay_driver_intervals_inactive_row_and_scratch_poison():
    driver = qual.ReplayDriver.__new__(qual.ReplayDriver)
    driver.world_size = 4
    driver.model = SimpleNamespace(device=0)
    driver.indices = {"decode1": 2}
    driver.last_fence = 0
    value = SimpleNamespace(fence=5, graph_index=2, records=[[0] * 16], gpu_ns=[11, 17, 13, 19, None], wall_ns=42, queued=False)
    driver.executor = SimpleNamespace(submit=lambda idx, uploads: 5, poll=lambda: value)
    driver._synchronize_device = lambda: None

    completion, _ = driver.execute("decode1", [])
    assert completion.gpu_ns == 19 and driver.last_fence == 5

    for bad_intervals in ([11, 17, 13, None], [11, 17, 13, 0]):
        value.gpu_ns = bad_intervals
        with pytest.raises(AssertionError, match="expected 4 positive GPU intervals"):
            driver.execute("decode1", [])

    # Inactive row check must replace live_rows with int32(0), verify status == 0, and detect mutation.
    value.gpu_ns = [10, 10, 10, 10]
    seen_uploads: list = []
    state_tensor = torch.tensor([7], dtype=torch.int32)
    mutate_on_run = {"flag": False}

    def _submit(idx, uploads):
        seen_uploads.append(uploads)
        if mutate_on_run["flag"]:
            state_tensor.fill_(99)
        return 5

    driver.executor = SimpleNamespace(submit=_submit, poll=lambda: value)
    driver.layout = SimpleNamespace(page_tokens=128)
    step = SimpleNamespace(graph="decode1", kind="decode")
    fake_sched = SimpleNamespace(
        advance_to=lambda ns: None,
        plan=lambda: step,
        pack=lambda s: [("live_rows", 0, np.array([1], dtype=np.int32).tobytes())],
    )
    driver._initialize = lambda tokens, **kw: (fake_sched, SimpleNamespace(), [])
    driver.snapshot = lambda pages: {"state": state_tensor.clone()}
    result = driver.inactive_row_check([1, 2, 3], seed=1)
    assert result == {"graph": "decode1", "status": 0, "state_unchanged": True}
    assert seen_uploads[0][0] == ("live_rows", 0, np.array([0], dtype=np.int32).tobytes())

    mutate_on_run["flag"] = True
    with pytest.raises(AssertionError, match="state differs"):
        driver.inactive_row_check([1, 2, 3], seed=1)

    fake_sched.pack = lambda s: [("other_buffer", 0, b"\x01\x00\x00\x00")]
    with pytest.raises(AssertionError, match="live_rows"):
        driver.inactive_row_check([1, 2, 3], seed=1)

    # Scratch poisoning fills ScratchArena.tensor with 0xFF and fails closed when arena is absent.
    driver.arena = SimpleNamespace(tensor=torch.zeros(16, dtype=torch.uint8))
    driver._poison_scratch()
    assert torch.equal(driver.arena.tensor, torch.full((16,), 255, dtype=torch.uint8))
    driver.arena = None
    with pytest.raises(AssertionError, match="ScratchArena"):
        driver._poison_scratch()


def test_reset_ep_runtime_synchronizes_device_before_barrier():
    import ast
    from pathlib import Path

    import torch.distributed as dist

    events: list[tuple[str, object]] = []
    runtime = SimpleNamespace(reset_state=lambda: events.append(("reset", None)))
    sentinel_device = object()
    sentinel_group = object()
    with (
        patch.object(torch.cuda, "synchronize", side_effect=lambda dev: events.append(("sync", dev))),
        patch.object(dist, "barrier", side_effect=lambda group=None: events.append(("barrier", group))),
    ):
        qual._reset_ep_runtime(runtime, device=sentinel_device, group=sentinel_group)
    assert events == [("reset", None), ("sync", sentinel_device), ("barrier", sentinel_group)]

    tree = ast.parse(Path(qual.__file__).read_text())
    reset_callers: list[str] = []
    replay_calls_helper = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for child in ast.walk(node):
                if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr == "reset_state":
                    reset_callers.append(node.name)
                if (
                    node.name == "_replay_and_reset"
                    and isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Name)
                    and child.func.id == "_reset_ep_runtime"
                ):
                    replay_calls_helper = True
    assert reset_callers == ["_reset_ep_runtime"]
    assert replay_calls_helper is True


def test_model_parity_gate_validation_and_main_reporting(tmp_path, capsys):
    import json
    from pathlib import Path

    for bad_kwargs, match in (
        ({"mode": "all", "max_hidden_rel_l2": None, "min_hidden_cosine": None, "record_only": False}, "requires explicit"),
        ({"mode": "model", "max_hidden_rel_l2": None, "min_hidden_cosine": None, "record_only": False}, "requires explicit"),
        ({"mode": "model", "max_hidden_rel_l2": 0.05, "min_hidden_cosine": None, "record_only": False}, "requires explicit"),
        ({"mode": "model", "max_hidden_rel_l2": None, "min_hidden_cosine": 0.99, "record_only": False}, "requires explicit"),
        ({"mode": "model", "max_hidden_rel_l2": 0.05, "min_hidden_cosine": 0.99, "record_only": True}, "cannot accompany"),
        ({"mode": "ep-ops", "max_hidden_rel_l2": None, "min_hidden_cosine": None, "record_only": True}, "only to --mode model"),
    ):
        with pytest.raises(ValueError, match=match):
            qual.resolve_model_parity_gate(**bad_kwargs)

    assert qual.resolve_model_parity_gate(
        mode="ep-ops", max_hidden_rel_l2=None, min_hidden_cosine=None, record_only=False
    ) is None
    enforced = qual.resolve_model_parity_gate(
        mode="model", max_hidden_rel_l2=0.05, min_hidden_cosine=0.999, record_only=False
    )
    assert enforced.enforced is True and enforced.record_only is False
    recorded = qual.resolve_model_parity_gate(
        mode="all", max_hidden_rel_l2=None, min_hidden_cosine=None, record_only=True
    )
    assert recorded.enforced is False and recorded.record_only is True
    assert qual.collect_model_parity_failures({}, max_hidden_rel_l2=0.05, min_hidden_cosine=0.999) == [
        "model trace contains zero workloads"
    ]

    for flag_pair in (
        ["--record-only"],
        ["--max-hidden-rel-l2", "0.05", "--min-hidden-cosine=0.999"],
    ):
        sub = qual.build_model_subprocess_argv(
            ["--gpus", "0,1,2,3", "--output", str(tmp_path / "o.json"), "--mode", "model", "--dp-ep", *flag_pair],
            role="candidate",
            gpus=("0", "1", "2", "3"),
            output_path=tmp_path / "c.json",
            trace_path=tmp_path / "c.pt",
        )
        assert not any(tok.startswith(("--record-only", "--max-hidden-rel-l2", "--min-hidden-cosine")) for tok in sub)

    # Top-level main() rejects un-gated --mode model / --mode all before loading configs or GPUs.
    for mode in ("model", "all"):
        with pytest.raises(SystemExit) as exc:
            qual.main(["--gpus", "0,1,2,3", "--mode", mode, "--output", str(tmp_path / f"reject-{mode}.json")])
        assert exc.value.code == 2

    h0 = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
    h1 = torch.tensor([1.0, 2.0, 3.0, 4.0625], dtype=torch.bfloat16)
    ref_trace = {
        "checkpoint_revision": "rev1",
        "workloads": {"w": {"prompt_token_ids": [1, 2], "tokens": [5, 6], "prefill_last_hidden": h0, "step_hidden": []}},
    }
    cand_trace = {
        "checkpoint_revision": "rev1",
        "workloads": {"w": {"prompt_token_ids": [1, 2], "tokens": [5, 9], "prefill_last_hidden": h1, "step_hidden": []}},
    }
    _, params = _parse_and_resolve(["--dp-ep", "--max-concurrency-per-rank", "64"])

    def _fake_subprocess(cmd, check=True):
        out_path = Path(cmd[cmd.index("--output") + 1])
        trace_path = Path(cmd[cmd.index("--trace-out") + 1])
        role = cmd[cmd.index("--internal-role") + 1]
        out_path.write_text(json.dumps({"role": role}))
        torch.save(cand_trace if role == "candidate" else ref_trace, trace_path)

    def _run_main(out_name: str, extra_args: list[str]):
        out = tmp_path / out_name
        argv = ["--gpus", "0,1,2,3", "--output", str(out), "--dp-ep", "--max-concurrency-per-rank", "64", *extra_args]
        with (
            patch.object(Configuration, "load", return_value=Configuration(path=tmp_path / "cfg.toml", values={}, exists=False)),
            patch.object(qual, "resolve_parameters", return_value=params),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=4),
            patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
            patch.object(qual.subprocess, "run", side_effect=_fake_subprocess),
            patch.object(qual, "run_ep_ops_suite", return_value={"ok": True}),
        ):
            code = 0
            try:
                qual.main(argv)
            except SystemExit as exc:
                code = exc.code
        stdout_summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        return code, json.loads(out.read_text()), stdout_summary

    code, report, summary = _run_main("record.json", ["--mode", "model", "--record-only"])
    assert code == 0
    assert report["passed"] is None and report["status"] == "recorded_only" and report["parity_gate_enforced"] is False
    assert summary["passed"] is None and summary["status"] == "recorded_only" and summary["parity_gate_enforced"] is False
    assert report["model"]["parity_gate"]["enforced"] is False
    assert report["model"]["parity_gate"]["record_only"] is True
    assert report["model"]["parity_gate"]["passed"] is None
    assert report["model"]["parity_gate"]["all_tokens_equal"] is False

    code, report, summary = _run_main("pass.json", ["--mode", "model", "--max-hidden-rel-l2", "0.05", "--min-hidden-cosine", "0.999"])
    assert code == 0
    assert report["passed"] is True and report["status"] == "passed" and report["parity_gate_enforced"] is True
    assert summary["passed"] is True and summary["status"] == "passed" and summary["parity_gate_enforced"] is True
    assert report["model"]["parity_gate"]["passed"] is True and report["model"]["parity_gate"]["failures"] == []

    code, report, summary = _run_main("fail.json", ["--mode", "model", "--max-hidden-rel-l2", "1e-6", "--min-hidden-cosine", "0.999999"])
    assert code == 1
    assert report["passed"] is False and report["status"] == "failed" and report["parity_gate_enforced"] is True
    assert summary["passed"] is False and summary["status"] == "failed" and summary["failure_count"] == 2
    assert len(report["model"]["parity_gate"]["failures"]) == 2

    code, report, summary = _run_main("ep.json", ["--mode", "ep-ops"])
    assert code == 0
    assert report["passed"] is True and report["status"] == "passed" and report["parity_gate_enforced"] is True
    assert summary["passed"] is True and summary["status"] == "passed" and summary["parity_gate_enforced"] is True


def test_local_expert_fn_accepts_live_tokens_in_mxfp8_layer_replay():
    strip_cap, total_tokens, hidden, total_experts, topk = 8, 13, 64, 8, 2
    shared: dict = {}
    rt = _SimulatedEpRuntime(
        shared,
        rank=0,
        world_size=1,
        max_local_tokens=strip_cap,
        hidden_size=hidden,
        local_experts=total_experts,
        topk=topk,
        dispatch_codec="mxfp8",
        expert_layout="interleaved",
        expose_valid_tokens=True,
    )
    ep_op = PreparedEpAllToAll(rt, max_local_tokens=strip_cap, hidden_size=hidden, topk=topk, dispatch_codec="mxfp8")
    assert ep_op.ep_valid_tokens is rt.ep_valid_tokens

    base_fn = qual.make_local_expert_fn(total_experts, rank=0, world_size=1, expert_layout="interleaved", device="cpu")

    def _checking_experts(vals, ids, weights, a_scales=None, live_tokens=None):
        assert live_tokens is ep_op.ep_valid_tokens
        out_with_live = base_fn(vals, ids, weights, a_scales=a_scales, live_tokens=live_tokens)
        out_without_live = base_fn(vals, ids, weights, a_scales=a_scales)
        assert torch.equal(out_with_live, out_without_live)
        return out_with_live

    # Single-strip replay exercises the num_strips == 1 mxfp8 path.
    single_layer = object.__new__(PreparedLayer)
    single_layer.ep_num_strips = 1
    single_layer.ep_strip_tokens = strip_cap
    single_layer.ep_tail_live = None
    single_layer.ep_a2a = ep_op
    single_layer.shared = lambda norm: (norm * qual._SHARED_SCALE).to(norm.dtype)
    single_layer.experts = _checking_experts

    xs, idss, ws = qual.make_rank_step_inputs(0, 1, strip_cap, hidden, total_experts, topk, live_tokens=5, epoch=1, seed=11)
    single_out = single_layer._run_dp_ep_ffn(xs, idss, ws, live_local=torch.tensor([5], dtype=torch.int32))
    single_ref = qual.reference_dp_ep_ffn(xs, idss, ws, live_tokens=5, total_experts=total_experts)
    qual.check_ep_step_output(single_out, single_ref, live_tokens=5, dispatch_codec="mxfp8", combine_codec="bf16", label="mxfp8-single")

    # Multi-strip replay exercises the num_strips > 1 mxfp8 path (static and dynamic live).
    multi_layer = object.__new__(PreparedLayer)
    multi_layer.ep_strip_tokens, multi_layer.ep_num_strips, tail_tokens = qual.validate_strip_geometry(strip_cap, total_tokens)
    multi_layer.ep_tail_live = ep_op.live_count_tensor(tail_tokens)
    multi_layer.ep_a2a = ep_op
    multi_layer.shared = lambda norm: (norm * qual._SHARED_SCALE).to(norm.dtype)
    multi_layer.experts = _checking_experts

    xm, idsm, wm = qual.make_rank_step_inputs(0, 1, total_tokens, hidden, total_experts, topk, live_tokens=total_tokens, epoch=2, seed=13)
    multi_out = multi_layer._run_dp_ep_ffn(xm, idsm, wm, live_local=None)
    multi_ref = qual.reference_dp_ep_ffn(xm, idsm, wm, live_tokens=total_tokens, total_experts=total_experts)
    qual.check_ep_step_output(multi_out, multi_ref, live_tokens=total_tokens, dispatch_codec="mxfp8", combine_codec="bf16", label="mxfp8-multi")


def test_load_combine_inputs_is_in_place_and_matches_reference():
    from torch.utils._python_dispatch import TorchDispatchMode

    strip_cap, hidden, total_experts, topk = 8, 64, 16, 4
    x_single = torch.zeros((strip_cap, hidden), dtype=torch.bfloat16)
    ids_single = torch.full((strip_cap, topk), -1, dtype=torch.int32)
    w_single = torch.zeros((strip_cap, topk), dtype=torch.float32)
    add_buf = torch.zeros((strip_cap, hidden), dtype=torch.bfloat16)
    live_buf = torch.zeros((1,), dtype=torch.int32)
    nan_out = torch.zeros((strip_cap, hidden), dtype=torch.bfloat16)

    for live_r in (0, 1, 5, strip_cap):
        x_cpu, ids_cpu, w_cpu = qual.make_rank_step_inputs(
            0, 4, strip_cap, hidden, total_experts, topk, live_tokens=live_r, epoch=live_r, seed=29
        )
        known_ptrs = {
            t.untyped_storage().data_ptr()
            for t in (x_single, ids_single, w_single, add_buf, live_buf, nan_out, x_cpu, ids_cpu, w_cpu)
        }
        allocated_ops: list[str] = []

        class _NoTempAllocMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                items = result if isinstance(result, tuple) else (result,)
                for item in items:
                    if isinstance(item, torch.Tensor) and item.numel() > 1:
                        if item.untyped_storage().data_ptr() not in known_ptrs:
                            allocated_ops.append(str(func))
                return result

        with _NoTempAllocMode():
            qual._load_combine_inputs(
                x_single, ids_single, w_single, add_buf, live_buf, nan_out, x_cpu, ids_cpu, w_cpu, live_r
            )

        assert allocated_ops == [], f"unexpected temporary allocations for live_r={live_r}: {allocated_ops}"
        assert torch.equal(x_single, x_cpu)
        assert torch.equal(ids_single, ids_cpu)
        assert torch.equal(w_single, w_cpu)
        if live_r > 0:
            expected_add = (x_cpu[:live_r] * qual._SHARED_SCALE).to(torch.bfloat16)
            assert torch.equal(add_buf[:live_r], expected_add)
        if live_r < strip_cap:
            inactive = torch.full((strip_cap - live_r, hidden), qual._INACTIVE_ADDEND_FILL, dtype=torch.bfloat16)
            assert torch.equal(add_buf[live_r:], inactive)
        assert int(live_buf.item()) == live_r
        assert bool(torch.isnan(nan_out).all().item())


def test_deepseek41_chat_template_loader_and_prompt_loading(tmp_path):
    from ignition.preparation import checkpoint as checkpoint_mod
    import tokenizers as tokenizers_mod
    from qualify import deepseek41_split as split_qual

    assert qual.DEEPSEEK41_CHAT_TEMPLATE_PATH.is_file()
    vendored = qual.load_deepseek41_chat_template(None)
    assert "<｜Assistant｜>" in vendored and "reasoning_effort" in vendored
    assert qual.load_deepseek41_chat_template(tmp_path) == vendored

    override_dir = tmp_path / "override"
    override_dir.mkdir()
    custom_template = "{{ messages[0]['content'] }}"
    (override_dir / "chat_template.jinja").write_text(custom_template, encoding="utf-8")
    assert qual.load_deepseek41_chat_template(override_dir) == custom_template

    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    (metadata_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    fake_tok = SimpleNamespace(encode=lambda text, add_special_tokens=False: SimpleNamespace(ids=[ord(c) % 251 for c in text]))

    with (
        patch.object(checkpoint_mod, "inspect_indexed_checkpoint", return_value=SimpleNamespace(metadata_path=metadata_dir)),
        patch.object(tokenizers_mod, "Tokenizer", SimpleNamespace(from_file=lambda _path: fake_tok)),
    ):
        dp_requests, dp_prompts = qual._load_prompts(tmp_path, None, long_prompt_tokens=64)
        split_requests, split_prompts = split_qual._load_prompts(tmp_path, None)

    assert set(dp_requests) == set(split_qual.PROMPTS)
    assert set(split_requests) == set(split_qual.PROMPTS)
    for workload in split_qual.PROMPTS:
        assert dp_prompts[workload] == split_prompts[workload]
        assert len(dp_prompts[workload]) > 0
    assert len(dp_prompts["long_prefill"]) >= 64
