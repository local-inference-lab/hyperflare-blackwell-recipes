# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for SM103 NVFP4-CSF MoE accumulation, selective staging, and struct contracts."""

from contextlib import contextmanager
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import sm103_mover_kernel, sm103_nvfp4_csf_moe as csf_moe
from hyperflare_recipes.components.sm103_expert_mover import QUEUE_HEADER_BYTES


REPO_ROOT = Path(__file__).resolve().parents[2]
MOVER_CU = REPO_ROOT / "hyperflare_recipes/components/sm103_mover_kernel/mover_kernels.cu"
CSF_CU = REPO_ROOT / "hyperflare_recipes/components/sm103_nvfp4_csf_kernel/nvfp4_csf_kernels.cu"


class _FakeStream:
    def __init__(self, name: str, trace: list[tuple], priority: int = 0):
        self.name = name
        self.trace = trace
        self.priority = priority

    def wait_stream(self, other: "_FakeStream") -> None:
        self.trace.append(("wait_stream", self.name, other.name))


class _FakeCsfExt:
    def __init__(self, trace: list[tuple], active_stream: list[_FakeStream]):
        self.trace = trace
        self.active_stream = active_stream

    def __getattr__(self, name: str):
        def _record(*args, **kwargs):
            self.trace.append((name, self.active_stream[0].name, args, kwargs))

        return _record


class _FakeMoverExt:
    def __init__(self, trace: list[tuple], active_stream: list[_FakeStream]):
        self.trace = trace
        self.active_stream = active_stream

    def __getattr__(self, name: str):
        def _record(*args, **kwargs):
            self.trace.append((name, self.active_stream[0].name, args, kwargs))

        return _record


def _aligned_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    raw = torch.empty((int(torch.tensor(shape).prod().item()) * torch.empty((), dtype=dtype).element_size() + 64,), dtype=torch.uint8)
    offset = (-raw.data_ptr()) % 64
    byte_count = int(torch.tensor(shape).prod().item()) * torch.empty((), dtype=dtype).element_size()
    return raw[offset : offset + byte_count].view(dtype).view(shape)


def _setup_fake_moe(
    monkeypatch,
    *,
    num_tokens: int = 8,
    num_experts: int = 16,
    hbm_slots: int = 10,
    cold_local_experts: int = 6,
    hidden_size: int = 256,
    intermediate_size: int = 128,
    top_k: int = 4,
    num_buffers: int = 1,
    max_staged_rows: int = 6,
):
    trace: list[tuple] = []
    main_stream = _FakeStream("main", trace)
    cold_stream = _FakeStream("cold", trace)
    shared_stream = _FakeStream("shared", trace)
    active_stream = [main_stream]

    created_streams = [cold_stream, shared_stream]

    def _make_stream(*, device=None, priority: int = 0):
        del device
        stream = created_streams.pop(0)
        stream.priority = priority
        return stream

    @contextmanager
    def _stream_ctx(stream):
        prev = active_stream[0]
        active_stream[0] = stream
        try:
            yield
        finally:
            active_stream[0] = prev

    class _FakeRunner:
        def __init__(self, *, num_local_experts: int, **kwargs):
            del kwargs
            self.num_local_experts = num_local_experts

        def run(self, x_fp4, x_sf, ids, weights, w13, w13_scale, w2, w2_scale, o1, o1g, o2, gate_alpha, output, *, gate_beta=None):
            del x_fp4, x_sf, ids, weights, w13, w13_scale, w2, w2_scale, o1, o1g, o2, gate_alpha, gate_beta
            tag = "hbm_runner" if self.num_local_experts == hbm_slots else "cold_runner"
            trace.append((tag, active_stream[0].name, output))
            return output

    fake_csf_ext = _FakeCsfExt(trace, active_stream)
    fake_mover_ext = _FakeMoverExt(trace, active_stream)

    monkeypatch.setattr(torch.cuda, "Stream", _make_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)
    monkeypatch.setattr(csf_moe, "prepare_csf_kernels", lambda cache: fake_csf_ext)
    monkeypatch.setattr(sm103_mover_kernel, "prepare", lambda cache: fake_mover_ext)
    monkeypatch.setattr(csf_moe, "PreparedTrtllmTierRunner", _FakeRunner)
    monkeypatch.setattr(
        csf_moe,
        "_fp4_quantizer",
        lambda: SimpleNamespace(
            fp4_quantize=lambda *args: trace.append(("fp4_quantize", active_stream[0].name))
        ),
    )

    device = torch.device("cpu")
    scale_scratch = csf_moe.Nvfp4CsfSharedScaleScratch.allocate(
        num_experts, hbm_slots, hidden_size, intermediate_size, device, num_host_experts=num_experts
    )
    queue_header = torch.zeros((QUEUE_HEADER_BYTES,), dtype=torch.uint8, device=device)
    moe = csf_moe.PreparedSm103Nvfp4CsfMoE(
        num_tokens=num_tokens,
        num_experts=num_experts,
        hbm_slots=hbm_slots,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        scaling_factor=1.0,
        scale_scratch=scale_scratch,
        kernel_cache=Path("/tmp"),
        device=device,
        queue_header=queue_header,
        cold_local_experts=cold_local_experts,
    )
    moe.x_fp4 = _aligned_tensor((num_tokens, hidden_size // 2), torch.uint8)
    sf_rows = (num_tokens + 15) // 16 * 16
    moe.x_sf_raw = _aligned_tensor((sf_rows, hidden_size // 16), torch.uint8)

    stager = csf_moe.Nvfp4CsfPrefillStager(
        num_host_experts=num_experts,
        max_staged_rows=max_staged_rows,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        max_csf_row_bytes=256,
        kernel_cache=Path("/tmp"),
        device=device,
        num_buffers=num_buffers,
        gate_alpha_val=4.0,
        gate_beta_val=25.0,
    )
    host_tier = SimpleNamespace(
        live_slot_map=torch.zeros((num_experts,), dtype=torch.int32),
        layer_epoch=torch.zeros((1,), dtype=torch.int32),
        w13_device=torch.empty((num_experts, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8),
        w2_device=torch.empty((num_experts, hidden_size, intermediate_size // 2), dtype=torch.uint8),
        csf_device=torch.empty((num_experts, 256), dtype=torch.uint8),
    )
    layer = csf_moe.Nvfp4CsfLayerWeights(
        layer_idx=3,
        num_experts=num_experts,
        hbm_slots=hbm_slots,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        w13_hbm=torch.empty((hbm_slots, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8),
        w2_hbm=torch.empty((hbm_slots, hidden_size, intermediate_size // 2), dtype=torch.uint8),
        scalars_hbm=torch.empty((hbm_slots, 4), dtype=torch.float32),
        cold_o1=torch.ones((num_experts,), dtype=torch.float32),
        cold_o1g=torch.ones((num_experts,), dtype=torch.float32),
        cold_o2=torch.ones((num_experts,), dtype=torch.float32),
        gate_alpha_hbm=torch.ones((hbm_slots,), dtype=torch.float32),
        gate_alpha_cold=torch.ones((num_experts,), dtype=torch.float32),
        gate_beta_hbm=torch.ones((hbm_slots,), dtype=torch.float32),
        gate_beta_cold=torch.ones((num_experts,), dtype=torch.float32),
        input_global_scale=torch.ones((1,), dtype=torch.float32),
        csf_hbm=torch.empty((hbm_slots, 256), dtype=torch.uint8),
        csf_row_bytes=256,
        host_tier=host_tier,
    )
    x_bf16 = _aligned_tensor((num_tokens, hidden_size), torch.bfloat16)
    out = _aligned_tensor((num_tokens, hidden_size), torch.bfloat16)
    router_logits = torch.zeros((num_tokens, num_experts), dtype=torch.float32)
    correction_bias = torch.zeros((num_experts,), dtype=torch.float32)
    return trace, moe, stager, layer, x_bf16, router_logits, correction_bias, out


def test_cuda_struct_parity_pdl_and_rcu_guards():
    mover_src = MOVER_CU.read_text()
    csf_src = CSF_CU.read_text()

    assert QUEUE_HEADER_BYTES == 270784
    assert re.search(r"static_assert\(sizeof\(StageRequest\)\s*==\s*64", mover_src)
    assert re.search(r"static_assert\(sizeof\(StageRequestMirror\)\s*==\s*64", csf_src)
    assert re.search(r"static_assert\(sizeof\(MoverQueueHeader\)\s*==\s*270784", mover_src)
    assert re.search(r"static_assert\(sizeof\(MoverQueueHeaderMirror\)\s*==\s*270784", csf_src)

    for field, expected_off in (
        ("staged_mask", 32),
        ("min_cold", 44),
        ("req_seq", 48),
        ("done_seq", 52),
        ("staged_count", 56),
        ("max_staged_rows", 60),
    ):
        assert f"offsetof(StageRequest, {field}) == {expected_off}" in mover_src
        assert f"offsetof(StageRequestMirror, {field}) == {expected_off}" in csf_src

    for field, expected_off in (
        ("worker_running", 80),
        ("stage_req_seq", 84),
        ("stage_head_seq", 88),
        ("stage_in_flight", 92),
        ("stage_slots", 128),
        ("stage_cold_rows", 384),
        ("predict_ring", 4544),
    ):
        assert f"offsetof(MoverQueueHeader, {field}) == {expected_off}" in mover_src
        assert f"offsetof(MoverQueueHeaderMirror, {field}) == {expected_off}" in csf_src

    for sym in (
        "launch_accum_cold_bf16",
        "launch_selective_cold_prepare",
        "launch_selective_cold_fallback_copy",
    ):
        assert f'm.def("{sym}"' in csf_src
    assert 'm.def("launch_selective_stage_request"' in mover_src
    assert 'pybind11::arg("selective_stage") = false' in csf_src

    # Verify launch_layer_exit does not enable PDL so layer_epoch increments only after all tier reads retire.
    exit_match = re.search(r"void launch_layer_exit\([^)]*\)\s*\{[^}]*\}", csf_src)
    assert exit_match is not None
    assert "ProgrammaticStreamSerialization" not in exit_match.group(0)
    assert "sm103_layer_exit_kernel<<<" in exit_match.group(0)

    # Verify launch_accum_cold_bf16 enables PDL and skips memory traffic when cold_active_count <= 0.
    accum_match = re.search(r"void launch_accum_cold_bf16\([^)]*\)\s*\{.*?\n\}", csf_src, re.S)
    assert accum_match is not None
    assert "cudaLaunchAttributeProgrammaticStreamSerialization" in accum_match.group(0)
    assert "if (*cold_active_count <= 0)" in csf_src

    # Verify wrap-safe non-zero stage sequence progression, backpressure-safe FIFO reservation,
    # urgent seqlock writer CAS serialization, and 1-to-1 selective slot alignment.
    assert "advance_stage_seq(" in mover_src
    assert "try_reserve_stage_slot(hdr)" in mover_src
    assert "hdr->stage_head_seq = req_now;" in mover_src
    assert "hdr->stage_cold_rows[i] =" in mover_src
    assert "cold_count = copy_limit;" in mover_src
    assert "dst_slots[i] = valid_e ? static_cast<int32_t>(i) : -1;" in csf_src
    assert "const uint32_t e = ~static_cast<uint32_t>(raw_id);" in csf_src
    assert "if (done_final != seq)" in csf_src and "*req_seq_ptr = 0u;" in csf_src
    assert "atom.acq_rel.gpu.global.cas.b32" in mover_src and "&queue_hdr->urgent_seq" in mover_src
    assert "atom.acq_rel.gpu.global.cas.b32" in csf_src and "&queue_hdr->urgent_seq" in csf_src
    assert "offsetof(PredictorLayerState, max_score_multiplier) == 76" in mover_src

    # Verify every victim-key site across both per-layer and global-pool helpers uses the
    # wrap-safe recency key rather than raw timestamps, and validate victim ordering directly.
    fb_shift_sites = re.findall(r"static_cast<uint64_t>\(fb\)\s*<<\s*48", mover_src)
    rec_key_sites = re.findall(r"const uint32_t rec_key = 0x7FFFFFFFu - idle;", mover_src)
    assert len(fb_shift_sites) >= 6
    assert len(rec_key_sites) == len(fb_shift_sites)
    for helper_name in ("refresh_layer_best_victims", "find_global_victim_predictor"):
        helper_match = re.search(rf"{helper_name}\([^)]*\)\s*\{{.*?\n\}}", mover_src, re.S)
        assert helper_match is not None
        assert "const uint32_t rec_key = 0x7FFFFFFFu - idle;" in helper_match.group(0)

    def _victim_key(sc: int, last_seen: int, step_now: int, expert: int, *, promote_threshold: int, max_score_mult: int) -> int:
        if max_score_mult == 0:
            fb = min(sc >> 9, 0xFFFF)
        else:
            fb = 0 if sc < promote_threshold else min(sc >> 6, 0xFFFF)
        idle = (step_now - last_seen) & 0x7FFFFFFF
        rec_key = 0x7FFFFFFF - idle
        return (fb << 48) | (rec_key << 16) | expert

    # Across a 31-bit clock wraparound, more-idle residents sort strictly ahead (smaller key) of
    # more-recently-seen residents in both uncapped TinyLFU and bounded decayed-LRU pool modes.
    wrapped_step = 5
    old_seen = (1 << 31) - 100  # idle = 105
    recent_seen = (1 << 31) - 2  # idle = 7
    for mult in (0, 16):
        k_idle = _victim_key(128, old_seen, wrapped_step, 1, promote_threshold=256, max_score_mult=mult)
        k_recent = _victim_key(128, recent_seen, wrapped_step, 2, promote_threshold=256, max_score_mult=mult)
        k_hot = _victim_key(4096, old_seen, wrapped_step, 3, promote_threshold=256, max_score_mult=mult)
        assert k_idle < k_recent < k_hot


def test_buddy_pool_runner_prepares_cold_runner_and_executes_forward(monkeypatch):
    """Buddy pools with hbm_slots > num_experts and a host_tier must prepare cold_runner and run dynamic forward."""
    num_tokens, num_experts, hbm_slots, hidden_size, intermediate_size, top_k = 4, 16, 20, 256, 128, 4
    trace, _, _, _, _, _, _, _ = _setup_fake_moe(
        monkeypatch, num_tokens=num_tokens, num_experts=num_experts, hbm_slots=hbm_slots,
        cold_local_experts=num_experts, hidden_size=hidden_size, intermediate_size=intermediate_size,
        top_k=top_k, max_staged_rows=num_experts,
    )
    trace.clear()

    device = torch.device("cpu")
    scale_scratch = csf_moe.Nvfp4CsfSharedScaleScratch.allocate(
        num_experts, hbm_slots, hidden_size, intermediate_size, device, num_host_experts=num_experts
    )
    host_tier = SimpleNamespace(
        live_slot_map=torch.zeros((num_experts,), dtype=torch.int32),
        layer_epoch=torch.zeros((1,), dtype=torch.int32),
        w13_device=torch.empty((num_experts, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8),
        w2_device=torch.empty((num_experts, hidden_size, intermediate_size // 2), dtype=torch.uint8),
        csf_device=torch.empty((num_experts, 256), dtype=torch.uint8),
    )
    buddy_layer = csf_moe.Nvfp4CsfLayerWeights(
        layer_idx=0,
        num_experts=num_experts,
        hbm_slots=hbm_slots,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        w13_hbm=torch.empty((hbm_slots, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8),
        w2_hbm=torch.empty((hbm_slots, hidden_size, intermediate_size // 2), dtype=torch.uint8),
        scalars_hbm=torch.empty((hbm_slots, 4), dtype=torch.float32),
        cold_o1=torch.ones((num_experts,), dtype=torch.float32),
        cold_o1g=torch.ones((num_experts,), dtype=torch.float32),
        cold_o2=torch.ones((num_experts,), dtype=torch.float32),
        gate_alpha_hbm=torch.ones((hbm_slots,), dtype=torch.float32),
        gate_alpha_cold=torch.ones((num_experts,), dtype=torch.float32),
        gate_beta_hbm=torch.ones((hbm_slots,), dtype=torch.float32),
        gate_beta_cold=torch.ones((num_experts,), dtype=torch.float32),
        input_global_scale=torch.ones((1,), dtype=torch.float32),
        csf_hbm=torch.empty((hbm_slots, 256), dtype=torch.uint8),
        csf_row_bytes=256,
        host_tier=host_tier,
    )
    assert buddy_layer.is_full_hbm is False

    # Re-create fake streams for the new runner instance.
    extra_streams = [_FakeStream("cold2", trace), _FakeStream("shared2", trace)]
    monkeypatch.setattr(torch.cuda, "Stream", lambda *, device=None, priority=0: extra_streams.pop(0))

    runner = csf_moe.PreparedSm103Nvfp4CsfMoE(
        num_tokens=num_tokens,
        num_experts=num_experts,
        hbm_slots=hbm_slots,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        scaling_factor=1.0,
        scale_scratch=scale_scratch,
        kernel_cache=Path("/tmp"),
        device=device,
        sample_layer=buddy_layer,
    )
    assert runner.full_hbm_only is False
    assert runner.cold_runner is not None
    runner.x_fp4 = _aligned_tensor((num_tokens, hidden_size // 2), torch.uint8)
    runner.x_sf_raw = _aligned_tensor((16, hidden_size // 16), torch.uint8)

    x_bf16 = _aligned_tensor((num_tokens, hidden_size), torch.bfloat16)
    out = _aligned_tensor((num_tokens, hidden_size), torch.bfloat16)
    logits = torch.zeros((num_tokens, num_experts), dtype=torch.float32)
    bias = torch.zeros((num_experts,), dtype=torch.float32)
    runner.forward_layer(x_bf16, logits, bias, buddy_layer, None, out)
    names = [entry[0] for entry in trace]
    assert "hbm_runner" in names and "cold_runner" in names

    with pytest.raises(ValueError, match="full_hbm_only=True is incompatible"):
        csf_moe.PreparedSm103Nvfp4CsfMoE(
            num_tokens=num_tokens,
            num_experts=num_experts,
            hbm_slots=hbm_slots,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            scaling_factor=1.0,
            scale_scratch=scale_scratch,
            kernel_cache=Path("/tmp"),
            device=device,
            sample_layer=buddy_layer,
            full_hbm_only=True,
        )


def test_forward_layer_zero_cold_miss_direct_out_and_shared_path(monkeypatch):
    trace, moe, _, layer, x_bf16, router_logits, correction_bias, out = _setup_fake_moe(monkeypatch)

    assert moe.cold_stream.priority == -1 and moe.shared_stream.priority == 0
    moe.forward_layer(x_bf16, router_logits, correction_bias, layer, None, out)
    names = [entry[0] for entry in trace]
    hbm_runs = [entry for entry in trace if entry[0] == "hbm_runner"]
    assert len(hbm_runs) == 1 and hbm_runs[0][2] is out
    assert "launch_add2_bf16" not in names and "launch_add3_bf16" not in names
    hbm_idx = names.index("hbm_runner")
    exit_idx = names.index("launch_layer_exit")
    wait_idx = trace.index(("wait_stream", "main", "cold"))
    accum_idx = names.index("launch_accum_cold_bf16")
    assert hbm_idx < exit_idx < wait_idx < accum_idx
    assert trace[accum_idx][2] == (out, moe.cold_out, moe.cold_active_count)

    trace.clear()
    shared_out = torch.zeros_like(out)
    moe.forward_layer(
        x_bf16,
        router_logits,
        correction_bias,
        layer,
        lambda x: shared_out,
        out,
    )
    names = [entry[0] for entry in trace]
    hbm_runs = [entry for entry in trace if entry[0] == "hbm_runner"]
    assert len(hbm_runs) == 1 and hbm_runs[0][2] is moe.hbm_out
    assert "launch_accum_cold_bf16" not in names
    add3_idx = names.index("launch_add3_bf16")
    assert trace[add3_idx][2] == (moe.hbm_out, moe.cold_out, shared_out, out)


def test_forward_layer_pingpong_and_selective_staging_contracts(monkeypatch):
    # Ping-pong mode (selective_stage=False) waits before routing and passes staged_mask.
    trace, moe, stager, layer, x_bf16, router_logits, correction_bias, out = _setup_fake_moe(
        monkeypatch, num_buffers=2, max_staged_rows=6
    )
    moe.forward_layer(
        x_bf16,
        router_logits,
        correction_bias,
        layer,
        None,
        out,
        prefill_stager=stager,
        stage_buf_idx=3,
        wait_stage=True,
        selective_stage=False,
    )
    names = [entry[0] for entry in trace]
    assert names.index("launch_wait_stage_complete") < names.index("launch_glm_route_split")
    route_entry = trace[names.index("launch_glm_route_split")]
    assert route_entry[2][18] is None
    assert route_entry[2][26] is stager.staged_mask[1]
    assert route_entry[2][32] is False
    assert "launch_selective_stage_request" not in names
    assert "launch_selective_cold_prepare" not in names

    # Selective mode (selective_stage=True, num_buffers=1) publishes the mover request
    # and prepares compact metadata on main_stream before launching 144-SM HBM MoE,
    # then overlaps wait/fallback/cold_runner on cold_stream with HBM MoE.
    trace2, moe2, stager2, layer2, x_bf16_2, logits2, bias2, out2 = _setup_fake_moe(
        monkeypatch, num_buffers=1, max_staged_rows=6
    )
    moe2.forward_layer(
        x_bf16_2,
        logits2,
        bias2,
        layer2,
        None,
        out2,
        prefill_stager=stager2,
        stage_buf_idx=5,
        wait_stage=True,
        selective_stage=True,
    )
    names2 = [entry[0] for entry in trace2]
    route_idx = names2.index("launch_glm_route_split")
    route_entry2 = trace2[route_idx]
    assert route_entry2[2][18] is moe2.queue_header
    assert route_entry2[2][26] is None
    assert route_entry2[2][32] is True

    sel_req_idx = names2.index("launch_selective_stage_request")
    prep_idx = names2.index("launch_selective_cold_prepare")
    wait_idx = names2.index("launch_wait_stage_complete")
    fb_idx = names2.index("launch_selective_cold_fallback_copy")
    cold_run_idx = names2.index("cold_runner")
    hbm_run_idx = names2.index("hbm_runner")
    join_idx = trace2.index(("wait_stream", "main", "cold"))
    accum_idx = names2.index("launch_accum_cold_bf16")

    assert route_idx < sel_req_idx < prep_idx < wait_idx < fb_idx < cold_run_idx
    assert sel_req_idx < hbm_run_idx
    assert prep_idx < hbm_run_idx
    assert trace2[sel_req_idx][1] == "main"
    assert trace2[prep_idx][1] == "main"
    assert trace2[wait_idx][1] == "cold"
    assert trace2[fb_idx][1] == "cold"
    assert trace2[hbm_run_idx][1] == "main"
    assert cold_run_idx < join_idx
    assert hbm_run_idx < join_idx < accum_idx
    # Selective staging waits on cold_stream after routing rather than blocking main_stream beforehand.
    assert route_idx < wait_idx

    # When persistent mover is active (worker_running != 0), selective_cold_fallback_copy is skipped.
    trace2.clear()
    moe2.queue_header[80:84].view(torch.int32).fill_(1)
    moe2.forward_layer(
        x_bf16_2,
        logits2,
        bias2,
        layer2,
        None,
        out2,
        prefill_stager=stager2,
        stage_buf_idx=5,
        wait_stage=True,
        selective_stage=True,
    )
    assert "launch_selective_cold_fallback_copy" not in [entry[0] for entry in trace2]


def test_fused_bf16_router_dispatch_and_shape_guards(monkeypatch):
    trace, moe, _, layer, x_bf16, _, correction_bias, out = _setup_fake_moe(
        monkeypatch, num_tokens=8, num_experts=384, hbm_slots=234, cold_local_experts=384,
        hidden_size=4608, intermediate_size=1536, top_k=8,
    )
    rw_ok = torch.empty((384, 4608), dtype=torch.bfloat16)
    rw_bad_shape = torch.empty((384, 256), dtype=torch.bfloat16)
    rw_bad_dtype = torch.empty((384, 4608), dtype=torch.float32)
    assert moe.supports_fused_bf16_router(rw_ok) is True
    assert moe.supports_fused_bf16_router(rw_bad_shape) is False
    assert moe.supports_fused_bf16_router(rw_bad_dtype) is False

    moe.forward_layer(x_bf16, None, correction_bias, layer, None, out, router_weight=rw_ok)
    names = [entry[0] for entry in trace]
    assert "launch_inkling2_bf16_router_split" in names
    assert "launch_glm_route_split" not in names


def test_selective_stager_capacity_guard_and_direct_fallback(monkeypatch):
    trace, moe, bad_stager, layer, x_bf16, router_logits, correction_bias, out = _setup_fake_moe(
        monkeypatch, cold_local_experts=8, max_staged_rows=6
    )
    with pytest.raises(ValueError, match="max_staged_rows"):
        moe.forward_layer(
            x_bf16,
            router_logits,
            correction_bias,
            layer,
            None,
            out,
            prefill_stager=bad_stager,
            selective_stage=True,
        )

    # Even when selective_stage=True, prefill_stager=None uses the direct HOST_NUMA path.
    trace.clear()
    moe.forward_layer(
        x_bf16,
        router_logits,
        correction_bias,
        layer,
        None,
        out,
        prefill_stager=None,
        selective_stage=True,
    )
    names = [entry[0] for entry in trace]
    route_entry = trace[names.index("launch_glm_route_split")]
    assert route_entry[2][18] is moe.queue_header
    assert route_entry[2][32] is False
    assert "launch_selective_stage_request" not in names

    # Reject prefill_stager whose max_csf_row_bytes is smaller than layer.csf_row_bytes.
    _, moe_csf, _, layer_csf, x_csf, logits_csf, bias_csf, out_csf = _setup_fake_moe(
        monkeypatch, cold_local_experts=6, max_staged_rows=6
    )
    small_csf_stager = csf_moe.Nvfp4CsfPrefillStager(
        num_host_experts=16,
        max_staged_rows=6,
        hidden_size=256,
        intermediate_size=128,
        max_csf_row_bytes=128,
        kernel_cache=Path("/tmp"),
        device=torch.device("cpu"),
        num_buffers=1,
    )
    with pytest.raises(ValueError, match="max_csf_row_bytes"):
        moe_csf.forward_layer(
            x_csf,
            logits_csf,
            bias_csf,
            layer_csf,
            None,
            out_csf,
            prefill_stager=small_csf_stager,
            selective_stage=True,
        )


def test_stage_seq_wraparound_and_selective_slot_alignment_invariants():
    num_slots = 4
    slot_mask = num_slots - 1

    def advance_stage_seq(cur: int) -> int:
        nxt = (cur + 1) & 0xFFFFFFFF
        return num_slots if nxt == 0 else nxt

    # Verify non-zero sequence and +1 mod 4 slot continuity across 32-bit wraparound.
    seq = 0xFFFFFFFC
    visited_slots = []
    for _ in range(8):
        assert seq != 0
        visited_slots.append((seq - 1) & slot_mask)
        seq = advance_stage_seq(seq)
    assert visited_slots == [3, 0, 1, 2, 3, 0, 1, 2]

    # Verify 1-to-1 compact slot alignment when an out-of-range entry appears in cold_src_experts.
    host_limit = 16
    cold_local_experts = 6
    src_experts = [5, -1, 19, 11]
    stage_cold_rows = [r if 0 <= r < host_limit else 0 for r in src_experts]
    assert len(stage_cold_rows) == len(src_experts)
    assert stage_cold_rows == [5, 0, 0, 11]

    compact_map = [-1] * host_limit
    dst_slots = []
    for i, e in enumerate(src_experts):
        valid = 0 <= e < host_limit
        if valid:
            compact_map[e] = i
        dst_slots.append(i if valid else -1)
    assert dst_slots == [0, -1, -1, 3]
    assert compact_map[5] == 0 and stage_cold_rows[compact_map[5]] == 5
    assert compact_map[11] == 3 and stage_cold_rows[compact_map[11]] == 11
    # Out-of-range encoded cold_id (~e) maps to sentinel cold_local_experts rather than compact slots 1 or 2.
    for bad_raw_id in (~19, -(1 << 31)):
        decoded_e = (~bad_raw_id) & 0xFFFFFFFF
        mapped = compact_map[decoded_e] if decoded_e < host_limit else -1
        resolved_id = mapped if mapped >= 0 else cold_local_experts
        assert resolved_id == cold_local_experts


def test_pre_expanded_hbm_scales_skip_main_stream_csf_expand(monkeypatch):
    from dataclasses import replace

    trace, moe, _, layer, x_bf16, router_logits, correction_bias, out = _setup_fake_moe(monkeypatch)
    scale_scratch = csf_moe.Nvfp4CsfSharedScaleScratch.allocate(
        16, 10, 256, 128, torch.device("cpu"), num_host_experts=16, pre_expanded_hbm=True
    )
    assert scale_scratch.hbm_w13_scale is None
    assert scale_scratch.hbm_w2_scale is None
    moe.scale_scratch = scale_scratch
    w13_s = torch.zeros((10, 256, 16), dtype=torch.float8_e4m3fn)
    w2_s = torch.zeros((10, 256, 8), dtype=torch.float8_e4m3fn)
    layer_pre = replace(layer, csf_hbm=None, w13_scale_hbm=w13_s, w2_scale_hbm=w2_s)
    assert len(layer_pre.hbm_mover_planes) == 6
    assert layer_pre.hbm_mover_planes[3] is None
    assert layer_pre.hbm_mover_planes[4] is w13_s
    assert layer_pre.hbm_mover_planes[5] is w2_s

    moe.forward_layer(x_bf16, router_logits, correction_bias, layer_pre, None, out)
    expand_calls = [e for e in trace if e[0] == "launch_expand_nvfp4_csf_rows"]
    assert len(expand_calls) == 1
    assert expand_calls[0][1] == "cold"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="Requires SM103 GB300 GPU",
)
def test_mover_pre_expanded_hbm_csf_swap_bitwise_parity():
    import numpy as np
    import time
    from hyperflare_recipes.components.sm103_expert_mover import PredictorConfig, SM103ExpertMoverRuntime
    from ignition.preparation.core_storage import CoreStorage

    device = torch.device("cuda:0")
    num_experts = 6
    hbm_active = 3
    spare_slots = 2
    hbm_slots = hbm_active + spare_slots
    hidden_size = 512
    intermediate_size = 256
    rows13, cols13 = 2 * intermediate_size, hidden_size // 16
    rows2, cols2 = hidden_size, intermediate_size // 16

    rng = np.random.default_rng(12345)
    raw_s13 = [rng.integers(0, 240, size=(rows13, cols13), dtype=np.uint8) for _ in range(num_experts)]
    raw_s2 = [rng.integers(0, 240, size=(rows2, cols2), dtype=np.uint8) for _ in range(num_experts)]
    csf_rows_np, csf_row_bytes = csf_moe.pack_expert_csf_pair_rows(
        raw_s13, np.arange(rows13), raw_s2, np.arange(rows2), workers=1
    )

    torch.cuda.set_device(0)
    with CoreStorage(world=1) as storage:
        tier = csf_moe.Nvfp4CsfDynamicHostTier(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hbm_slots=hbm_slots,
            initial_hbm_experts=tuple(range(hbm_active)),
            storage=storage,
            name="test_tier",
            csf_row_bytes=csf_row_bytes,
        )
        host_w13 = torch.randint(0, 255, (num_experts, rows13, hidden_size // 2), dtype=torch.uint8)
        host_w2 = torch.randint(0, 255, (num_experts, rows2, intermediate_size // 2), dtype=torch.uint8)
        host_scalars = torch.randn((num_experts, 4), dtype=torch.float32)
        tier.w13_host.copy_(host_w13)
        tier.w2_host.copy_(host_w2)
        tier.scalars_host.copy_(host_scalars)
        tier.csf_host.copy_(torch.from_numpy(csf_rows_np))

        w13_hbm = torch.zeros((hbm_slots, rows13, hidden_size // 2), dtype=torch.uint8, device=device)
        w2_hbm = torch.zeros((hbm_slots, rows2, intermediate_size // 2), dtype=torch.uint8, device=device)
        scalars_hbm = torch.zeros((hbm_slots, 4), dtype=torch.float32, device=device)
        w13_scale_hbm = torch.zeros((hbm_slots, rows13, cols13), dtype=torch.float8_e4m3fn, device=device)
        w2_scale_hbm = torch.zeros((hbm_slots, rows2, cols2), dtype=torch.float8_e4m3fn, device=device)

        kcache = Path("/data/checkpoints/flare-research/kernels-sm103")
        ext_csf = csf_moe.prepare_csf_kernels(kcache)
        ref_s13 = torch.zeros((num_experts, rows13, cols13), dtype=torch.float8_e4m3fn, device=device)
        ref_s2 = torch.zeros((num_experts, rows2, cols2), dtype=torch.float8_e4m3fn, device=device)
        cnt_t = torch.tensor([num_experts], dtype=torch.int32, device=device)
        idx_t = torch.arange(num_experts, dtype=torch.int32, device=device)
        ext_csf.launch_expand_nvfp4_csf_rows(
            tier.csf_device, csf_row_bytes, ref_s13, rows13, cols13, ref_s2, rows2, cols2,
            cnt_t, idx_t, idx_t, num_experts, False,
        )
        torch.cuda.synchronize()
        for s in range(hbm_active):
            w13_hbm[s].copy_(host_w13[s])
            w2_hbm[s].copy_(host_w2[s])
            scalars_hbm[s].copy_(host_scalars[s])
            w13_scale_hbm[s].copy_(ref_s13[s])
            w2_scale_hbm[s].copy_(ref_s2[s])
        torch.cuda.synchronize()

        runtime = SM103ExpertMoverRuntime(
            [(tier, (w13_hbm, w2_hbm, scalars_hbm, None, w13_scale_hbm, w2_scale_hbm))],
            storage=storage,
            kernel_cache=kcache,
            worker_sm_count=8,
        )
        runtime.attach_predictors(PredictorConfig(max_enqueues=2))
        assert runtime.csf_swap_scratch is not None
        assert runtime.csf_swap_scratch.shape == (1, csf_row_bytes)

        worker_stream = torch.cuda.Stream(device=device)
        compute_stream = torch.cuda.Stream(device=device)
        host_map = torch.empty((num_experts,), dtype=torch.int32, pin_memory=True)
        with torch.cuda.stream(compute_stream):
            runtime.enqueue_swap(0, 4, 0)
            runtime.enqueue_swap(0, 5, 1)
        compute_stream.synchronize()
        runtime.launch_worker(stream_handle=int(worker_stream.cuda_stream))
        try:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with torch.cuda.stream(compute_stream):
                    host_map.copy_(tier.live_slot_map, non_blocking=True)
                compute_stream.synchronize()
                m_cpu = host_map.tolist()
                if m_cpu[4] >= 0 and m_cpu[5] >= 0:
                    break
                time.sleep(0.005)
        finally:
            runtime.signal_stop()
            worker_stream.synchronize()
            runtime.close()

        m_cpu = tier.live_slot_map.cpu().tolist()
        assert m_cpu[4] >= 0 and m_cpu[5] >= 0, f"Cold experts 4 and 5 were not promoted: {m_cpu}"
        assert m_cpu[0] == -1 and m_cpu[1] == -1
        for promoted_e in (4, 5):
            slot = m_cpu[promoted_e]
            assert torch.equal(w13_hbm[slot].cpu(), host_w13[promoted_e])
            assert torch.equal(w2_hbm[slot].cpu(), host_w2[promoted_e])
            assert torch.equal(scalars_hbm[slot].cpu(), host_scalars[promoted_e])
            assert torch.equal(w13_scale_hbm[slot].view(torch.uint8), ref_s13[promoted_e].view(torch.uint8))
            assert torch.equal(w2_scale_hbm[slot].view(torch.uint8), ref_s2[promoted_e].view(torch.uint8))

