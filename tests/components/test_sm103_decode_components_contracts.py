# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract checks for SM103 decode MLA, BF16 router, mHC overlap, and low-latency FP8 projections."""

import fnmatch
import importlib
from pathlib import Path
import tomllib
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import (
    mega_attention,
    mega_attention_kernel,
    sm103_mhc_overlap,
    sm103_projection,
    sm103_router,
)


def _resolve_compile_target(target: str):
    module_name, _, attr_name = target.partition(":")
    assert module_name.startswith("hyperflare_recipes.components."), target
    module = importlib.import_module(module_name)
    fn = getattr(module, attr_name)
    assert callable(fn)
    return fn


@pytest.mark.parametrize("rows", [1, 32, 33, 8192])
@pytest.mark.parametrize("in_features", [96, 128, 4096])
def test_dense_bf16_tuning_cache_tracks_cute_dsl_eligibility(rows, in_features):
    query = sm103_projection.DenseProjectionQuery(rows, in_features, 128, "bfloat16")
    contract = sm103_projection.DENSE_TUNING
    assert contract.semantic_version == 2
    tactics = contract.parameters(query, None)["tactic"]
    assert ("cute-dsl" in tactics) == (rows <= 32 and in_features % 128 == 0)
    assert "cublaslt" in tactics


def test_proxy_trace_skips_preloaded_sm103_seams(monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components import sm103_inkling2_seams_kernel as seams

    loaded = object()
    monkeypatch.setattr(seams, "_LOADED_MODULE", loaded)
    assert seams.loaded_if_ready() is loaded

    def forward(value):
        assert seams.loaded_if_ready() is None
        return value + 1

    traced = make_fx(forward)(torch.tensor(0))
    assert traced(torch.tensor(2)).item() == 3


def test_mega_attention_workspace_and_kernel_argument_validation():
    for bad_cap in (0, -1, 77, True, 8.0):
        with pytest.raises(ValueError, match="capacity from 1 through 76"):
            mega_attention.MegaAttentionWorkspace(bad_cap, device="cpu")

    for bad_sms in (-1, True, 144.0):
        with pytest.raises(ValueError, match="non-negative integer"):
            mega_attention.MegaAttentionWorkspace(8, device="cpu", compute_sm_count=bad_sms)
        with pytest.raises(ValueError, match="non-negative integer"):
            mega_attention_kernel.prepare(Path("/tmp/unused"), num_sms=bad_sms)

    q = mega_attention.MegaAttentionQuery(
        rows=8,
        mode=-1,
        nsub=0,
        scale_log2=0.0625,
        token_interleaved=True,
        max_ctas=144,
    )
    encoded = mega_attention.CONTRACT.encode_query(q)
    assert mega_attention.MegaAttentionQuery(**dict(encoded)) == q
    assert mega_attention.CONTRACT.semantic_version == 2


def test_mega_attention_operand_validation_and_outputs():
    def make_operands(rows: int, swa_slots: int = 128, comp_slots: int | None = 512,
                      *, token_interleaved: bool = True, swa_page_stride: int | None = None):
        q = torch.empty((rows, 64, 512), dtype=torch.bfloat16)
        pos = torch.zeros((rows,), dtype=torch.int32)
        cos_sin = torch.zeros((16, 64), dtype=torch.float32)
        sink = torch.zeros((64,), dtype=torch.float32)
        if swa_page_stride is None:
            window = torch.empty((2, 128, 528), dtype=torch.uint8)
        else:
            storage = torch.empty((2 * swa_page_stride,), dtype=torch.uint8)
            window = storage.as_strided((2, 128, 528), (swa_page_stride, 528, 1))
        indices = torch.zeros((rows, swa_slots), dtype=torch.int32)
        lengths = torch.full((rows,), swa_slots, dtype=torch.int32)
        if comp_slots is None:
            comp = ci = cl = None
        else:
            comp = torch.empty((4, 64, 288), dtype=torch.uint8)
            ci = torch.zeros((rows, comp_slots), dtype=torch.int32)
            cl = torch.full((rows,), comp_slots, dtype=torch.int32)
        return q, pos, cos_sin, sink, window, indices, lengths, comp, ci, cl

    ws = SimpleNamespace(device=torch.device("cpu"), capacity=76)

    # Window-only mode (-2) supports up to 24 rows.
    _, mode = mega_attention._validate_operands(*make_operands(8, comp_slots=None), ws, token_interleaved=True)
    assert mode == -2
    with pytest.raises(ValueError, match="at most 24 rows"):
        mega_attention._validate_operands(*make_operands(25, comp_slots=None), ws, token_interleaved=True)

    # Compressed mode selects -1 (<= 16 rows) and -3 (> 16 rows, window <= 128 slots).
    _, mode = mega_attention._validate_operands(*make_operands(16, swa_slots=128, comp_slots=512), ws, token_interleaved=True)
    assert mode == -1
    _, mode = mega_attention._validate_operands(*make_operands(32, swa_slots=128, comp_slots=512), ws, token_interleaved=True)
    assert mode == -3
    with pytest.raises(ValueError, match="window of at most 128 slots"):
        mega_attention._validate_operands(*make_operands(32, swa_slots=192, comp_slots=384), ws, token_interleaved=True)

    # Total slots capped at 640 (ten 64-key blocks).
    with pytest.raises(ValueError, match="at most ten 64-key blocks"):
        mega_attention._validate_operands(*make_operands(8, swa_slots=129, comp_slots=512), ws, token_interleaved=True)

    # Non-interleaved cache requires 512-byte page stride; token-interleaved relaxes to 16-byte.
    # 128 * 528 = 67584 is divisible by 512; adding 16 bytes makes it 16-byte aligned only.
    ops_16 = make_operands(8, comp_slots=None, swa_page_stride=128 * 528 + 16)
    _, mode = mega_attention._validate_operands(*ops_16, ws, token_interleaved=True)
    assert mode == -2
    with pytest.raises(ValueError, match="512-byte aligned page stride"):
        mega_attention._validate_operands(*ops_16, ws, token_interleaved=False)

    # Partial compressed arguments are rejected.
    q, pos, cs, sink, win, idx, lens, comp, ci, _ = make_operands(8, comp_slots=64)
    with pytest.raises(ValueError, match="supplied together"):
        mega_attention._validate_operands(q, pos, cs, sink, win, idx, lens, comp, ci, None, ws)

    # Output tensor layout and scale stride permutation.
    out, scales = mega_attention._outputs(5, torch.device("cpu"))
    assert out.shape == (5, 8, 4096) and out.dtype == torch.float8_e4m3fn
    assert scales.shape == (5, 8, 32) and scales.dtype == torch.int32
    assert scales.stride() == (1, 32 * 8, 8)


def test_sm103_router_geometry_query_and_workspace_contracts():
    assert sm103_router.supports_sm103_router(384, 5120, 6)
    assert sm103_router.supports_sm103_router(128, 5120, 3)
    for bad in ((256, 5120, 6), (384, 4096, 6), (384, 5120, 8), (128, 5120, 6)):
        assert not sm103_router.supports_sm103_router(*bad)

    q = sm103_router.SM103RouterQuery(rows=8, experts=384, hidden=5120, top_k=6)
    assert sm103_router.SM103RouterQuery(**dict(sm103_router.CONTRACT.encode_query(q))) == q

    for kwargs in (
        {"rows": 0, "experts": 384, "hidden": 5120, "top_k": 6},
        {"rows": 65, "experts": 384, "hidden": 5120, "top_k": 6},
        {"rows": True, "experts": 384, "hidden": 5120, "top_k": 6},
        {"rows": 8, "experts": 256, "hidden": 5120, "top_k": 6},
    ):
        with pytest.raises(ValueError, match="unsupported SM103 BF16 router"):
            sm103_router.SM103RouterQuery(**kwargs)

    for bad_rows in (0, -1, 65, True):
        with pytest.raises(ValueError, match="1..64 rows"):
            sm103_router.SM103RouterWorkspace(max_rows=bad_rows, device="cpu")
    for kwargs in (
        {"max_experts": 0},
        {"max_experts": True},
        {"splits": 0},
        {"splits": -1},
    ):
        with pytest.raises(ValueError, match="positive expert and split counts"):
            sm103_router.SM103RouterWorkspace(device="cpu", **kwargs)


def test_sm103_mhc_overlap_queries_compile_targets_and_binding_guards():
    seam_q = sm103_mhc_overlap.MHCSeamQuery(rows=8, hidden_size=5120, mode=1, shared_block_m=16)
    seam_q_192 = sm103_mhc_overlap.MHCSeamQuery(rows=192, hidden_size=5120, mode=0, shared_block_m=0)
    assert sm103_mhc_overlap.MHCSeamQuery(**dict(sm103_mhc_overlap.MHC_SEAM_CONTRACT.encode_query(seam_q))) == seam_q
    assert sm103_mhc_overlap.MHCSeamQuery(**dict(sm103_mhc_overlap.MHC_SEAM_CONTRACT.encode_query(seam_q_192))) == seam_q_192
    for kwargs in (
        {"rows": 0, "hidden_size": 5120, "mode": 0, "shared_block_m": 0},
        {"rows": 193, "hidden_size": 5120, "mode": 0, "shared_block_m": 0},
        {"rows": True, "hidden_size": 5120, "mode": 0, "shared_block_m": 0},
        {"rows": 8, "hidden_size": 5100, "mode": 0, "shared_block_m": 0},
        {"rows": 8, "hidden_size": 5120, "mode": 2, "shared_block_m": 0},
        {"rows": 8, "hidden_size": 5120, "mode": 1, "shared_block_m": -1},
    ):
        with pytest.raises(ValueError, match="SM103 mHC seam"):
            sm103_mhc_overlap.MHCSeamQuery(**kwargs)

    norm_big = sm103_mhc_overlap.RMSNormF8Query(rows=192, hidden_size=5120, return_bf16=True)
    norm_small = sm103_mhc_overlap.RMSNormF8Query(rows=8, hidden_size=2048, return_bf16=False)
    assert sm103_mhc_overlap.RMSNormF8Query(**dict(sm103_mhc_overlap.RMSNORM_F8_CONTRACT.encode_query(norm_big))) == norm_big
    assert sm103_mhc_overlap.RMSNORM_F8_CONTRACT.parameters(norm_big, None)["tactic"] == (16,)
    assert sm103_mhc_overlap.RMSNORM_F8_CONTRACT.parameters(norm_small, None)["tactic"] == (4,)
    for kwargs in (
        {"rows": 0, "hidden_size": 5120},
        {"rows": 193, "hidden_size": 5120},
        {"rows": 8, "hidden_size": 192},
        {"rows": 8, "hidden_size": 5120, "return_bf16": 1},
    ):
        with pytest.raises(ValueError, match="SM103 RMSNorm F8_128x4"):
            sm103_mhc_overlap.RMSNormF8Query(**kwargs)

    detected = SimpleNamespace(ordinal=0)
    seam_plan = sm103_mhc_overlap.mhc_seam_plan(seam_q, torch.device("cpu"))
    seam_jobs = seam_plan._compile_jobs(SimpleNamespace(tactic=16), detected)
    assert len(seam_jobs) == 1
    assert _resolve_compile_target(seam_jobs[0].factory) is sm103_mhc_overlap.compile_mhc_seam

    norm_plan = sm103_mhc_overlap.rmsnorm_f8_plan(norm_big, torch.device("cpu"))
    norm_jobs = norm_plan._compile_jobs(SimpleNamespace(tactic=16), detected)
    assert len(norm_jobs) == 1
    assert _resolve_compile_target(norm_jobs[0].factory) is sm103_mhc_overlap.compile_rmsnorm_f8_128x4

    # No-op joins when no auxiliary launch is pending.
    anchor = torch.empty((1,), dtype=torch.bfloat16)
    sm103_mhc_overlap.join_pending_mhc(anchor, SimpleNamespace())
    sm103_mhc_overlap.join_pending_swa_kv(anchor, SimpleNamespace())

    # Binding guards skip ineligible layers/attentions without touching attributes.
    fake_stream = SimpleNamespace(cuda_stream=1234)
    ineligible_layer = SimpleNamespace(hc_enabled=True, hc_shifted=False, use_mega_mhc=True, hc_mult=4)
    sm103_mhc_overlap.bind_mhc_overlap_layer(
        ineligible_layer, (1, 8), aux_stream=fake_stream, session=None, name="noop",
        allow_attn_overlap=True, allow_ffn_overlap=True,
    )
    assert not hasattr(ineligible_layer, "attn_norm_forward")

    ineligible_attn = SimpleNamespace(
        has_local_index=True,
        has_packed_kv=True,
        current_hidden_proj=SimpleNamespace(weight=torch.empty((32, 128), dtype=torch.float8_e4m3fn)),
        shared_hidden_kv_proj=None,
        index_attn=SimpleNamespace(store_index_k=False),
        current_hidden_proj_layout=(("index_weights", 32),),
    )
    sm103_mhc_overlap.bind_indexer_kv_overlap(ineligible_attn, (1, 8), aux_kv_stream=fake_stream)
    assert not hasattr(ineligible_attn, "forward")


def test_sm103_low_latency_fp8_query_swizzle_and_compile_targets():
    q = sm103_projection.LowLatencyFP8Query(
        rows=192, in_features=5120, out_features=2048, pre_swizzled_input=True, bf16_input=True,
    )
    assert sm103_projection.LowLatencyFP8Query(**dict(sm103_projection.LOW_LATENCY_FP8_CONTRACT.encode_query(q))) == q

    for kwargs in (
        {"rows": 0, "in_features": 128, "out_features": 128},
        {"rows": 193, "in_features": 128, "out_features": 128},
        {"rows": True, "in_features": 128, "out_features": 128},
        {"rows": 8, "in_features": 192, "out_features": 128},
        {"rows": 8, "in_features": 128, "out_features": 192},
        {"rows": 8, "in_features": 128, "out_features": 128, "pre_swizzled_input": 1},
        {"rows": 8, "in_features": 128, "out_features": 128, "bf16_input": 0},
    ):
        with pytest.raises(ValueError, match="SM103 low-latency FP8 projection"):
            sm103_projection.LowLatencyFP8Query(**kwargs)

    # Verify deepgemm_weight_sf_to_f8_128x4 exact byte permutation.
    out_features, in_features = 256, 256
    k_blk = in_features // 32  # 8 groups of 32, packed as 2 int32s per row
    raw_u8 = torch.arange(out_features * k_blk, dtype=torch.int64).remainder(251).to(torch.uint8)
    w_sf_int32 = raw_u8.view(torch.int32).reshape(out_features, k_blk // 4).contiguous()
    swizzled = sm103_projection.deepgemm_weight_sf_to_f8_128x4(w_sf_int32, out_features, in_features)
    assert swizzled.dtype == torch.uint8 and swizzled.shape == (out_features * k_blk,)
    raw_2d = raw_u8.reshape(out_features, k_blk)
    swizzled_5d = swizzled.view(out_features // 128, k_blk // 4, 32, 4, 4)
    for n_tile in range(out_features // 128):
        for k_tile in range(k_blk // 4):
            for r32 in range(32):
                for q4 in range(4):
                    for g4 in range(4):
                        row = n_tile * 128 + q4 * 32 + r32
                        grp = k_tile * 4 + g4
                        assert swizzled_5d[n_tile, k_tile, r32, q4, g4].item() == raw_2d[row, grp].item()

    with pytest.raises(ValueError, match="128-aligned"):
        sm103_projection.deepgemm_weight_sf_to_f8_128x4(w_sf_int32.to(torch.uint8), 256, 256)
    with pytest.raises(ValueError, match="128-aligned"):
        sm103_projection.deepgemm_weight_sf_to_f8_128x4(w_sf_int32, 192, 256)

    # Verify CompileJob targets resolve cleanly into hyperflare_recipes.components.sm103_projection.
    detected = SimpleNamespace(ordinal=0)
    pdl_packed_q = sm103_projection.PackedProjectionQuery(
        recipe="mxfp8", rows=8, in_features=128, padded_in_features=128,
        out_features=128, global_scale_kind="none", workspace_form="provided",
    )
    assert sm103_projection.plan(pdl_packed_q)._compile_jobs(None, detected) == ()
    packed_q = sm103_projection.PackedProjectionQuery(
        recipe="mxfp8", rows=8, in_features=96, padded_in_features=128,
        out_features=128, global_scale_kind="none", workspace_form="provided",
    )
    packed_plan = sm103_projection.plan(packed_q)
    packed_jobs = packed_plan._compile_jobs(None, detected)
    assert len(packed_jobs) == 1
    assert _resolve_compile_target(packed_jobs[0].factory) is sm103_projection.compile_programs

    ll_plan = sm103_projection.low_latency_fp8_plan(q, torch.device("cpu"))
    assert ll_plan._compile_jobs(SimpleNamespace(tactic=("deep_gemm", None)), detected) == ()
    assert ll_plan._compile_jobs(SimpleNamespace(tactic=("cutedsl_low_latency", (128, 6, 1, 2))), detected) == ()

    q_no_bf16 = sm103_projection.LowLatencyFP8Query(rows=8, in_features=5120, out_features=2048, bf16_input=False)
    ll_plan_no_bf16 = sm103_projection.low_latency_fp8_plan(q_no_bf16, torch.device("cpu"))
    assert ll_plan_no_bf16._compile_jobs(SimpleNamespace(tactic=("cute-dsl", -1)), detected) == ()

    from hyperflare_recipes.components import sm103_batched_wv

    wv_q = sm103_batched_wv.LowLatencyFP8BatchedWvQuery(
        rows=4, groups=8, out_head_dim=1024, group_in_dim=4096, quantize_output=True,
    )
    assert sm103_batched_wv.LOW_LATENCY_BATCHED_WV_CONTRACT.semantic_version >= 2
    assert sm103_batched_wv._batched_wv_tactics(wv_q)[0] == ("sm103_tcgen05_v2", 2)
    wv_plan = sm103_batched_wv.low_latency_batched_wv_plan(wv_q, torch.device("cpu"))
    assert wv_plan._compile_jobs(SimpleNamespace(tactic=("sm103_tcgen05_v2", 2)), detected) == ()
    assert wv_plan._compile_jobs(SimpleNamespace(tactic=("deep_gemm", None)), detected) == ()


def test_pyproject_packages_decode_cuda_sources_and_notices():
    repo_root = Path(__file__).resolve().parents[2]
    data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    license_files = set(data["project"]["license-files"])
    package_data = data["tool"]["setuptools"]["package-data"]

    for rel in (
        "hyperflare_recipes/components/mega_attention_kernel/LICENSE.ds41",
        "hyperflare_recipes/components/mega_attention_kernel/NOTICE",
        "hyperflare_recipes/components/mega_attention_kernel/NOTICE.upstream",
    ):
        assert rel in license_files
        assert (repo_root / rel).is_file()

    for pkg, rel_dir in (
        ("hyperflare_recipes.components.mega_attention_kernel", "hyperflare_recipes/components/mega_attention_kernel"),
        ("hyperflare_recipes.components.sm103_mover_kernel", "hyperflare_recipes/components/sm103_mover_kernel"),
        ("hyperflare_recipes.components.sm103_router_kernel", "hyperflare_recipes/components/sm103_router_kernel"),
        ("hyperflare_recipes.components.sm103_swizzle_kernel", "hyperflare_recipes/components/sm103_swizzle_kernel"),
    ):
        patterns = package_data[pkg]
        root = repo_root / rel_dir
        expected_files = [
            str(p.relative_to(root))
            for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix in (".cu", ".cuh") or (p.is_file() and p.name.startswith(("LICENSE", "NOTICE")))
        ]
        assert expected_files
        for rel_file in expected_files:
            assert any(fnmatch.fnmatch(rel_file, pat) for pat in patterns), (
                f"{pkg} package-data {patterns!r} does not match {rel_file!r}"
            )

    router_cu = (repo_root / "hyperflare_recipes/components/sm103_router_kernel/csrc/sm103_router.cu").read_text(
        encoding="utf-8"
    )
    assert router_cu.count("griddepcontrol.launch_dependents;") == 2
    assert "griddepcontrol.wait;" in router_cu
    assert "cudaLaunchAttributeProgrammaticStreamSerialization" in router_cu

    w1_attn_cu = (repo_root / "hyperflare_recipes/components/mega_attention_kernel/csrc/w1_attn.cu").read_text(
        encoding="utf-8"
    )
    assert "void set_num_sms(int n)" in w1_attn_cu
    assert "int get_num_sms()" in w1_attn_cu


def test_sm103_predict_only_survives_torch_compile_dce(monkeypatch):
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.aot_autograd import make_boxed_compiler
    from hyperflare_recipes.components import megamoe

    monkeypatch.setattr(megamoe, "plan_from_handle", lambda h: SimpleNamespace(component_id="test", query=None))
    monkeypatch.setattr(megamoe, "require_prepared", lambda p, c, d: SimpleNamespace(mover_binding=None))

    observed_ops = []

    def inspect_fw(gm, example_inputs):
        gm.graph.eliminate_dead_code()
        for node in gm.graph.nodes:
            if node.op == "call_function":
                observed_ops.append(f"{node.target}({node.args[:1]})")
        return make_boxed_compiler(lambda g, _: g)(gm, example_inputs)

    def fn(ids, live_slot_map, queue_header, out):
        torch.ops.flare.sm103_predict_only(ids, live_slot_map, queue_header, 1, 0)
        return out + 1.0

    ids = torch.zeros((4, 6), dtype=torch.int64)
    live_slot_map = torch.zeros((384,), dtype=torch.int32)
    queue_header = torch.zeros((256,), dtype=torch.uint8)
    out = torch.zeros((4, 8), dtype=torch.bfloat16)

    torch._dynamo.reset()
    compiled = torch.compile(fn, backend=aot_autograd(fw_compiler=inspect_fw), fullgraph=True)
    with torch.no_grad():
        res = compiled(ids, live_slot_map, queue_header, out)
    assert res.shape == out.shape
    assert any("sm103_predict_only" in op for op in observed_ops), f"DCE removed predict_only: {observed_ops}"

    # Also verify Inductor codegen keeps the custom_op fallback call intact.
    from torch._inductor.utils import run_and_get_code

    torch._dynamo.reset()
    ind_fn = torch.compile(fn, backend="inductor", fullgraph=True)
    with torch.no_grad():
        ind_res, codes = run_and_get_code(ind_fn, ids, live_slot_map, queue_header, out)
    assert ind_res.shape == out.shape
    assert any("sm103_predict_only" in code for code in codes), "Inductor eliminated sm103_predict_only"


def test_batched_wv_per_device_attrs_and_device_parity_host_harness(tmp_path):
    """Compile the host dispatch of sm103_batched_wv_kernel.cu and verify per-device opt-in and operand parity."""
    import shutil
    import subprocess

    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable for sm103_batched_wv host harness")

    repo_root = Path(__file__).resolve().parents[2]
    cu_path = repo_root / "hyperflare_recipes/components/sm103_swizzle_kernel/csrc/sm103_batched_wv_kernel.cu"
    src = cu_path.read_text(encoding="utf-8")
    start = src.index("constexpr int kMaxCachedDevices = 64;")
    end = src.index("}  // namespace batched_wv", start)
    snippet = src[start:end]

    harness = f"""
#include <atomic>
#include <cassert>
#include <cstdint>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using CUtensorMap = uint64_t;
using cudaStream_t = void*;
enum cudaError_t {{ cudaSuccess = 0, cudaErrorInvalidValue = 1 }};
enum cudaFuncAttribute {{
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
    cudaFuncAttributeNonPortableClusterSizeAllowed = 10,
}};
enum cudaLaunchAttributeID {{
    cudaLaunchAttributeProgrammaticStreamSerialization = 1,
    cudaLaunchAttributeClusterDimension = 2,
}};

struct dim3 {{
    unsigned int x, y, z;
    dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {{}}
}};
struct cudaLaunchAttributeValue {{
    int programmaticStreamSerializationAllowed;
    struct {{ unsigned int x, y, z; }} clusterDim;
}};
struct cudaLaunchAttribute {{
    cudaLaunchAttributeID id;
    cudaLaunchAttributeValue val;
}};
struct cudaLaunchConfig_t {{
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    cudaLaunchAttribute* attrs;
    int numAttrs;
}};

static const char* cudaGetErrorString(cudaError_t err) {{
    return err == cudaSuccess ? "cudaSuccess" : "cudaErrorInvalidValue";
}}

static int g_active_dev = 0;
static int g_fail_attr_dev = -1;
static int g_fail_attr_kind = -1;
static std::map<std::tuple<int, const void*, int>, int> g_attr_calls;
static std::vector<std::tuple<int, uintptr_t, size_t>> g_launches;

template <typename T>
static cudaError_t cudaFuncSetAttribute(T fn, cudaFuncAttribute attr, int value) {{
    if (value <= 0) return cudaErrorInvalidValue;
    if (g_active_dev == g_fail_attr_dev && static_cast<int>(attr) == g_fail_attr_kind) {{
        return cudaErrorInvalidValue;
    }}
    g_attr_calls[{{g_active_dev, reinterpret_cast<const void*>(fn), static_cast<int>(attr)}}] += 1;
    return cudaSuccess;
}}

template <typename Fn, typename... Args>
static cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* cfg, Fn, Args&&...) {{
    g_launches.push_back({{g_active_dev, reinterpret_cast<uintptr_t>(cfg->stream), cfg->dynamicSmemBytes}});
    return cudaSuccess;
}}

namespace c10 {{
template <typename T>
using optional = std::optional<T>;
struct Device {{
    bool cuda;
    int idx;
    bool operator==(const Device& o) const {{ return cuda == o.cuda && idx == o.idx; }}
    int index() const {{ return idx; }}
}};
static std::ostream& operator<<(std::ostream& os, const Device& d) {{
    return os << (d.cuda ? "cuda:" : "cpu:") << d.idx;
}}
namespace cuda {{
struct CUDAGuard {{
    int prev;
    explicit CUDAGuard(Device d) : prev(g_active_dev) {{
        if (!d.cuda) throw std::logic_error("CUDAGuard requires CUDA device");
        g_active_dev = d.idx;
    }}
    ~CUDAGuard() {{ g_active_dev = prev; }}
}};
struct CUDAStream {{
    int dev;
    cudaStream_t stream() const {{ return reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(0x1000 + dev * 0x100)); }}
}};
static CUDAStream getCurrentCUDAStream(int dev = -1) {{
    return CUDAStream{{dev >= 0 ? dev : g_active_dev}};
}}
}}  // namespace cuda
}}  // namespace c10

namespace torch {{
struct Tensor {{
    c10::Device dev;
    int64_t m_rows;
    bool is_cuda() const {{ return dev.cuda; }}
    c10::Device device() const {{ return dev; }}
    int64_t size(int) const {{ return m_rows; }}
    int64_t stride(int) const {{ return 1; }}
    void* data_ptr() const {{ return reinterpret_cast<void*>(0x4000); }}
    template <typename T>
    T* data_ptr() const {{ return reinterpret_cast<T*>(0x4000); }}
}};
}}  // namespace torch

template <typename... Args>
static std::string _fmt_msg(Args&&... args) {{
    std::ostringstream oss;
    (oss << ... << args);
    return oss.str();
}}
#define TORCH_CHECK(cond, ...) do {{ if (!(cond)) throw std::runtime_error(_fmt_msg(__VA_ARGS__)); }} while (0)

namespace batched_wv {{
namespace {{
template <int M_TILE, int SPLIT_K, int NUM_STAGES>
struct SmemStorageV2 {{ char buf[65536]; }};

template <int M_TILE, int SPLIT_K, int NUM_STAGES, bool QUANTIZE_OUT>
static void sm103_batched_wv_v2_kernel(CUtensorMap, CUtensorMap, const uint8_t*, const int32_t*, int64_t, int64_t, int64_t, void*, int32_t*, int) {{}}

static CUtensorMap get_or_build_w_tmap(const void*) {{ return 1; }}
template <int M_TILE>
static CUtensorMap build_x_tmap(const void*, int) {{ return 2; }}

{snippet}
}}  // namespace batched_wv

static torch::Tensor mk(bool cuda, int dev, int64_t m = 8) {{
    return torch::Tensor{{c10::Device{{cuda, dev}}, m}};
}}

template <typename F>
static void expect_throws(F&& f) {{
    bool threw = false;
    try {{
        f();
    }} catch (const std::runtime_error&) {{
        threw = true;
    }}
    assert(threw);
}}

int main() {{
    g_active_dev = 0;

    // 1. Per-device cudaFuncSetAttribute opt-in (SPLIT_K=2 requires both SMEM and cluster attributes).
    auto run_on = [](int dev, int64_t split_k, bool quant) {{
        auto t = mk(true, dev, 8);
        c10::optional<torch::Tensor> sf = quant ? c10::optional<torch::Tensor>(t) : std::nullopt;
        batched_wv::run_batched_wv(t, t, t, t, t, sf, split_k, quant);
    }};

    run_on(0, 2, false);
    assert(g_active_dev == 0);
    assert(g_attr_calls.size() == 2);
    assert(g_launches.size() == 1 && std::get<0>(g_launches.back()) == 0 && std::get<1>(g_launches.back()) == 0x1000);

    // Repeated call on cuda:0 is idempotent.
    run_on(0, 2, false);
    for (const auto& kv : g_attr_calls) assert(kv.second == 1);

    // Launch on cuda:1 while ambient is cuda:0 must switch device, query cuda:1 stream, and configure cuda:1 attrs.
    run_on(1, 2, false);
    assert(g_active_dev == 0);
    assert(g_attr_calls.size() == 4);
    assert(std::get<0>(g_launches.back()) == 1 && std::get<1>(g_launches.back()) == 0x1100);
    int dev1_attrs = 0;
    for (const auto& kv : g_attr_calls) {{
        if (std::get<0>(kv.first) == 1) {{
            assert(kv.second == 1);
            dev1_attrs += 1;
        }}
    }}
    assert(dev1_attrs == 2);

    // Overflow device index (>= 64) still configures attributes without latching out.
    run_on(64, 2, false);
    assert(g_active_dev == 0);
    assert(g_attr_calls.size() == 6);

    // 2. Failed cudaFuncSetAttribute (either SMEM or cluster opt-in) raises TORCH_CHECK and does NOT latch.
    g_fail_attr_dev = 2;
    g_fail_attr_kind = cudaFuncAttributeMaxDynamicSharedMemorySize;
    expect_throws([&]() {{ run_on(2, 2, false); }});
    assert(g_active_dev == 0);
    g_fail_attr_kind = cudaFuncAttributeNonPortableClusterSizeAllowed;
    expect_throws([&]() {{ run_on(2, 2, false); }});
    assert(g_active_dev == 0);
    // Retrying after clearing the fault succeeds and configures both attributes on cuda:2.
    g_fail_attr_dev = -1;
    g_fail_attr_kind = -1;
    run_on(2, 2, false);
    assert(g_active_dev == 0);
    int dev2_cluster_calls = 0;
    for (const auto& kv : g_attr_calls) {{
        if (std::get<0>(kv.first) == 2 && std::get<2>(kv.first) == cudaFuncAttributeNonPortableClusterSizeAllowed) {{
            dev2_cluster_calls += kv.second;
        }}
    }}
    assert(dev2_cluster_calls == 1);

    // 3. Symmetric CPU and cross-device operand rejection before launch.
    const size_t launches_before = g_launches.size();
    auto d1 = mk(true, 1, 8);
    auto d0 = mk(true, 0, 8);
    auto cpu = mk(false, 0, 8);
    expect_throws([&]() {{ batched_wv::run_batched_wv(cpu, d1, d1, d1, d1, std::nullopt, 1, false); }});
    expect_throws([&]() {{ batched_wv::run_batched_wv(d1, cpu, d1, d1, d1, std::nullopt, 1, false); }});
    expect_throws([&]() {{ batched_wv::run_batched_wv(d1, d0, d1, d1, d1, std::nullopt, 1, false); }});
    expect_throws([&]() {{ batched_wv::run_batched_wv(d1, d1, d0, d1, d1, std::nullopt, 1, false); }});
    expect_throws([&]() {{ batched_wv::run_batched_wv(d1, d1, d1, d0, d1, std::nullopt, 1, false); }});
    expect_throws([&]() {{ batched_wv::run_batched_wv(d1, d1, d1, d1, d0, std::nullopt, 1, false); }});
    expect_throws([&]() {{ batched_wv::run_batched_wv(d1, d1, d1, d1, d1, cpu, 1, false); }});
    expect_throws([&]() {{ batched_wv::run_batched_wv(d1, d1, d1, d1, d1, d0, 1, true); }});
    assert(g_launches.size() == launches_before);
    assert(g_active_dev == 0);
    return 0;
}}
"""
    cpp_path = tmp_path / "batched_wv_host_harness.cpp"
    bin_path = tmp_path / "batched_wv_host_harness"
    cpp_path.write_text(harness, encoding="utf-8")
    subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(cpp_path), "-o", str(bin_path)],
        check=True,
    )
    subprocess.run([str(bin_path)], check=True)
