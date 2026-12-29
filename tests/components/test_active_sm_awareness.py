# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests verifying components consume get_active_sm_count instead of physical SMs."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _forbid_device_properties(*_args, **_kwargs):
    raise AssertionError("physical torch.cuda.get_device_properties must not supply SM count")


def test_dense_epilogues_device_sm_count_uses_get_active_sm_count(monkeypatch):
    from hyperflare_recipes.components import dense_epilogues

    seen = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(
        dense_epilogues,
        "get_active_sm_count",
        lambda dev: (seen.append(dev), 32)[1],
    )

    cuda_dev = torch.device("cuda", 0)
    assert dense_epilogues._device_sm_count(cuda_dev) == 32
    assert seen == [cuda_dev]

    sess_40 = SimpleNamespace(device_identity=SimpleNamespace(sm_count=40))
    assert dense_epilogues._device_sm_count(torch.device("cpu"), sess_40) == 40
    assert dense_epilogues._device_sm_count(torch.device("cpu"), None) == 170


def test_megamoe_workspace_uses_get_active_sm_count(monkeypatch, tmp_path):
    from hyperflare_recipes.components import megamoe

    set_calls = []

    class _FakeLib:
        def __init__(self):
            self._sms = 160
            self._C = SimpleNamespace(
                get_token_alignment_for_mega_moe=lambda: 16,
                get_symm_buffer_size_for_mega_moe=lambda *_a, **_kw: (64, lambda buf: (buf,)),
            )

        def get_num_sms(self):
            return self._sms

        def set_num_sms(self, n):
            set_calls.append(n)
            self._sms = n

    fake_lib = _FakeLib()
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (10, 3))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(megamoe, "initialize", lambda _cache: fake_lib)
    monkeypatch.setattr(
        megamoe,
        "persistent_zeros",
        lambda shape, *, dtype, device: torch.zeros(shape, dtype=dtype),
    )
    monkeypatch.setattr(megamoe, "get_active_sm_count", lambda _dev: 144)

    geom = megamoe.MegaMoeGeometry(
        experts=8, capacity=32, top_k=2, hidden=128, intermediate=128, shared_experts=1,
    )
    ws = megamoe.MegaMoeWorkspace(geom, device="cuda:0", kernel_cache=tmp_path)
    assert ws.device_sms == 144
    assert set_calls == [144, 160]


def test_megamoe_tiers_validate_host_lane_clusters_against_active_sms(monkeypatch):
    from hyperflare_recipes.components import megamoe_tiers

    # Physical device has 160 SMs (80 clusters), but active Green Context has 16 SMs (8 clusters).
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(major=10, minor=3, multi_processor_count=160),
    )
    monkeypatch.setattr(megamoe_tiers, "get_active_sm_count", lambda _dev: 16)

    geom = SimpleNamespace(experts=8, hidden=128, intermediate=128, gated=True)
    storage = SimpleNamespace(device=0)

    with pytest.raises(ValueError, match="at least one cluster"):
        megamoe_tiers.MegaMoeHostTier(geom, rows=4, storage=storage, name="t0", host_lane_clusters=8)

    with pytest.raises(ValueError, match="at least one cluster"):
        megamoe_tiers.MegaMoeStaticL1HostTier(geom, rows=4, storage=storage, name="t1", host_lane_clusters=8)

    with pytest.raises(ValueError, match="at least one cluster"):
        megamoe_tiers.MegaMoeStaticCsfHostTier(
            geom, rows=4, storage=storage, name="t2", csf_desc=SimpleNamespace(), host_lane_clusters=8,
        )

    with pytest.raises(ValueError, match="at least one cluster"):
        megamoe_tiers.MegaMoeDynamicHostTier(
            geom,
            host_experts=4,
            hbm_slots=5,
            initial_hbm_experts=(4, 5, 6, 7),
            storage=storage,
            name="t3",
            host_lane_clusters=8,
        )


def test_mega_attention_uses_get_active_sm_count(monkeypatch):
    from hyperflare_recipes.components import mega_attention

    captured_queries = []
    materialized_states = []
    prepare_calls = []
    decode_max_ctas = []
    lib_num_sms = [160]

    class _FakeAttnLib:
        def get_num_sms(self):
            return lib_num_sms[0]

        def w1_attn_decode(self, *args):
            # max_ctas is positional arg index 21 (after *state=4 tensors, None, mode, nsub, True).
            decode_max_ctas.append(args[21])

    def fake_prepare(_cache, *, num_sms=0):
        prepare_calls.append(num_sms)
        return _FakeAttnLib()

    def fake_native_plan(*, contract, query, device, scratch_bytes, materialize):
        captured_queries.append(query)
        materialized_states.append(materialize(None))
        return SimpleNamespace(
            query=query,
            handle=1,
            request=lambda **kw: SimpleNamespace(**kw),
        )

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(mega_attention, "get_active_sm_count", lambda _dev: 48)
    monkeypatch.setattr(mega_attention, "prepare", fake_prepare)
    monkeypatch.setattr(mega_attention, "native_plan", fake_native_plan)
    monkeypatch.setattr(mega_attention, "declare", lambda _sess, _reqs: None)
    monkeypatch.setattr(mega_attention, "register_finalizer", lambda _sess, _fn: None)
    monkeypatch.setattr(mega_attention, "persistent_copy", lambda t: t)
    monkeypatch.setattr(mega_attention, "record_numeric_tensor", lambda _t: None)

    ws = SimpleNamespace(capacity=64, compute_sm_count=0, device=torch.device("cpu"), tensors=[])
    rows = 8
    q = torch.empty((rows, 64, 512), dtype=torch.bfloat16)
    pos = torch.zeros((rows,), dtype=torch.int32)
    cos_sin = torch.zeros((16, 64), dtype=torch.float32)
    sink = torch.zeros((64,), dtype=torch.float32)
    window = torch.empty((2, 128, 528), dtype=torch.uint8)
    indices = torch.zeros((rows, 128), dtype=torch.int32)
    lengths = torch.full((rows,), 128, dtype=torch.int32)

    # Under 48 active SMs, mode=-2 with rows=8 has 8*8=64 > 48 and 4*8=32 <= 48 -> nsub=2.
    mega_attention.PreparedMegaAttention(
        q, pos, cos_sin, sink, window, indices, lengths,
        workspace=ws, scale=0.125, kernel_cache=Path("/tmp/unused"),
        session=SimpleNamespace(), name="attn.gc48", token_interleaved=True,
    )
    assert captured_queries[-1].nsub == 2
    assert captured_queries[-1].max_ctas == 48
    # Default compute_sm_count=0 must not mutate process-global g_num_sms_override via prepare().
    assert prepare_calls == [0]

    # _State.run enforces active max_ctas=48 under full lib SM count and honors smaller set_num_sms() overrides.
    operands = (q, pos, cos_sin, sink, window, indices, lengths, None, None, None)
    fake_state = [None, None, None, None]
    materialized_states[-1].run(operands, None, None, fake_state)
    lib_num_sms[0] = 32
    materialized_states[-1].run(operands, None, None, fake_state)
    assert decode_max_ctas == [48, 32]

    # MegaAttentionDecoder with default compute_sm_count=0 propagates active 48 SMs into max_ctas
    # without mutating g_num_sms_override via prepare().
    decoder_default = mega_attention.MegaAttentionDecoder(
        [36], scale=0.125, workspace=ws, kernel_cache=Path("/tmp/unused"),
        session=SimpleNamespace(), name="dec.gc48.default", compressed=False, compute_sm_count=0,
    )
    assert decoder_default.compute_sm_count == 48
    assert len(captured_queries) == 2
    assert captured_queries[-1].rows == 36
    assert captured_queries[-1].nsub == 4
    assert captured_queries[-1].max_ctas == 48
    assert prepare_calls == [0, 0]

    # Explicit compute_sm_count=144 clamps to active 48 SMs and passes 48 to prepare().
    decoder_clamped = mega_attention.MegaAttentionDecoder(
        [36], scale=0.125, workspace=ws, kernel_cache=Path("/tmp/unused"),
        session=SimpleNamespace(), name="dec.gc48.clamped", compressed=False, compute_sm_count=144,
    )
    assert decoder_clamped.compute_sm_count == 48
    assert len(captured_queries) == 3
    assert captured_queries[-1].rows == 36
    assert captured_queries[-1].nsub == 4
    assert captured_queries[-1].max_ctas == 48
    assert prepare_calls == [0, 0, 48]


def test_gdn_recovery_commit_wave_ctas_uses_get_active_sm_count_on_cuda(monkeypatch):
    from hyperflare_recipes.components import gdn_recovery

    props = SimpleNamespace(
        max_threads_per_multi_processor=1536,
        regs_per_multiprocessor=65536,
        shared_memory_per_multiprocessor=101376,
        multi_processor_count=160,
    )
    compiled = SimpleNamespace(n_regs=-1, metadata=SimpleNamespace(shared=0))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: props)
    monkeypatch.setattr(gdn_recovery, "get_active_sm_count", lambda _dev: 40)

    # 1536 / 32 / 4 = 12 CTAs/SM -> 40 active SMs gives 480 CTAs on CUDA, not 160 * 12 = 1920.
    assert gdn_recovery._commit_wave_ctas(compiled, torch.device("cuda", 0), num_warps=4) == 480
    # Non-CUDA CPU mock retains props.multi_processor_count.
    assert gdn_recovery._commit_wave_ctas(compiled, torch.device("cpu"), num_warps=4) == 1920


def test_mamba_verification_uses_get_active_sm_count(monkeypatch):
    from hyperflare_recipes.components import mamba_speculation

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(mamba_speculation, "get_active_sm_count", lambda _dev: 44)
    monkeypatch.setattr(
        mamba_speculation.mamba_ssd,
        "query_from_call",
        lambda *_a, **_kw: SimpleNamespace(
            heads=4, groups=2, head_dim=16, dstate=16, max_seqs=2, max_tokens=4,
            state_dtype="bfloat16", dt_dtype="float32", index_dtype="int64",
            state_stride=(1, 1, 1, 1), x_stride=(1, 1, 1), dt_stride=(1, 1),
            b_stride=(1, 1, 1), c_stride=(1, 1, 1),
        ),
    )
    monkeypatch.setattr(
        mamba_speculation,
        "native_plan",
        lambda *, contract, query, device, scratch_bytes, materialize: SimpleNamespace(
            query=query, handle=1, request=lambda **kw: SimpleNamespace(**kw),
        ),
    )
    monkeypatch.setattr(mamba_speculation, "declare", lambda _sess, _reqs: None)

    slots, width, ring = 3, 2, 4
    args = {
        "x": torch.empty((4, 4, 16), dtype=torch.bfloat16),
        "dt": torch.empty((4, 4), dtype=torch.float32),
        "A": torch.empty((4,), dtype=torch.float32),
        "B": torch.empty((4, 2, 16), dtype=torch.bfloat16),
        "C": torch.empty((4, 2, 16), dtype=torch.bfloat16),
        "D": torch.empty((4,), dtype=torch.float32),
        "dt_bias": torch.empty((4,), dtype=torch.float32),
        "recurrent_state": torch.empty((slots, 4, 16, 16), dtype=torch.bfloat16),
        "cu_seqlens": torch.tensor([0, 2, 4], dtype=torch.int32),
        "initial_state_indices": torch.zeros((2,), dtype=torch.int64),
        "final_state_indices": torch.zeros((2,), dtype=torch.int64),
        "state_is_fresh": torch.zeros((2,), dtype=torch.bool),
        "num_seqs": torch.tensor([2], dtype=torch.int32),
        "num_tokens": torch.tensor([4], dtype=torch.int32),
        "out": torch.empty((4, 4, 16), dtype=torch.bfloat16),
    }
    records = (
        torch.empty((slots, 4, ring, 16), dtype=torch.bfloat16),
        torch.empty((slots, 2, ring, 16), dtype=torch.bfloat16),
        torch.empty((slots, 4, ring), dtype=torch.float32),
    )
    ring_start = torch.zeros((slots,), dtype=torch.int32)
    pending_count = torch.zeros((slots,), dtype=torch.int32)
    indices = torch.zeros((2,), dtype=torch.int64)

    op = mamba_speculation.PreparedMambaVerification(
        args, records, ring_start, pending_count, indices,
        width=width, session=SimpleNamespace(), workspace=None, name="mamba.verify",
    )
    assert op.query.sms == 44


def test_persistent_decode_trellismx_p8_uses_get_active_sm_count(monkeypatch):
    import sys
    from hyperflare_recipes.components import persistent_decode as pd_mod

    seen_dev_ids = []
    seen_sm_devs = []

    fake_p8_moe = SimpleNamespace(
        full_coupled=True,
        deterministic_output=True,
        launch_spec=lambda _cfg: SimpleNamespace(rp2_stride=64),
    )
    fake_attachment = SimpleNamespace(
        runtime=fake_p8_moe,
        contract=SimpleNamespace(
            top_k=6,
            hidden_size=5120,
            intermediate_size=1152,
            num_experts=32,
            device=torch.device("cuda:0"),
            bits=2,
            rate_set=("k2",),
            alphabet="e4m3",
        ),
        backend=SimpleNamespace(identity="p8_test", package="p8_pkg"),
        options=SimpleNamespace(identity="opts_test"),
        program_spec=lambda: SimpleNamespace(
            mac_override=None,
            grouped_tile_m=16,
            csf_inline_scales=True,
        ),
    )
    fake_entry = SimpleNamespace(require_live=lambda: fake_attachment)

    def _fake_p8_default_config(_query, dev_id):
        seen_dev_ids.append(dev_id)
        return SimpleNamespace(fc1_warps=4, fc1_pipeline_stages=2)

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    monkeypatch.setattr(
        pd_mod,
        "get_active_sm_count",
        lambda dev: (seen_sm_devs.append(dev), 44)[1],
    )
    monkeypatch.setitem(
        sys.modules,
        "b12x.moe._shared.p8.p8_native_kernel",
        SimpleNamespace(
            _select_arm=lambda _l_spec, _m: (False, True),
            _use_fp16_route_output=lambda *_a: True,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "b12x.moe._shared.p8.plan",
        SimpleNamespace(
            arm_key=lambda *_a, **_kw: (0, 0, 16),
            arm_capabilities=lambda *_a, **_kw: (True, False, False),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "b12x.moe.fused_moe.trellismx_p8",
        SimpleNamespace(
            TrellisMxP8Query=lambda **kw: SimpleNamespace(**kw),
            _direct_tokens=lambda _spec: 8,
            _p8_default_config=_fake_p8_default_config,
            trellismx_p8_attachment=lambda _experts: fake_entry,
        ),
    )

    cuda_dev = torch.device("cuda", 0)
    res = pd_mod._inspect_trellismx_p8(
        object(), tokens=4, hidden_size=5120, top_k=6, device=cuda_dev
    )
    assert res is not None
    assert res[0] == "rp2"
    assert res[1] == 64
    assert res[2] is True
    assert seen_sm_devs == [cuda_dev]
    assert len(seen_dev_ids) == 1
    assert seen_dev_ids[0].sm_count == 44
    assert seen_dev_ids[0].compute_capability == (12, 0)

    # Zero active SMs fails closed cleanly.
    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev: 0)
    assert (
        pd_mod._inspect_trellismx_p8(
            object(), tokens=4, hidden_size=5120, top_k=6, device=cuda_dev
        )
        is None
    )


def test_all_get_active_sm_count_imports_use_public_b12x_preparation() -> None:
    import ast
    import importlib
    from pathlib import Path

    from b12x.preparation import get_active_sm_count as public_get_active_sm_count

    repo_root = Path(__file__).resolve().parents[2]
    private_imports: list[str] = []
    for sub in ("hyperflare_recipes", "tests"):
        for fp in sorted((repo_root / sub).rglob("*.py")):
            src = fp.read_text(encoding="utf-8")
            if "get_active_sm_count" not in src:
                continue
            tree = ast.parse(src, filename=str(fp))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "b12x._lib.utils.device":
                    if any(alias.name == "get_active_sm_count" for alias in node.names):
                        private_imports.append(f"{fp.relative_to(repo_root)}:{node.lineno}")
    assert private_imports == [], f"Private get_active_sm_count imports remain: {private_imports}"

    # Verify top-level-importing production modules bind the exact public callable.
    for mod_name in (
        "hyperflare_recipes.components.dense_epilogues",
        "hyperflare_recipes.components.expert_overlap",
        "hyperflare_recipes.components.gdn_recovery",
        "hyperflare_recipes.components.hyperconnection_combine",
        "hyperflare_recipes.components.hyperconnection_decode_pdl",
        "hyperflare_recipes.components.hyperconnection_gate",
        "hyperflare_recipes.components.mamba_speculation",
        "hyperflare_recipes.components.mega_attention",
        "hyperflare_recipes.components.megamoe",
        "hyperflare_recipes.components.megamoe_tiers",
        "hyperflare_recipes.components.persistent_decode",
        "hyperflare_recipes.components.shortlist_topk",
        "hyperflare_recipes.components.vocabulary_topk",
        "hyperflare_recipes.recipes.dots_ocr.cute_decode_megakernel",
        "hyperflare_recipes.recipes.ergo_parallax.bootstrap",
        "hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks",
        "hyperflare_recipes.recipes.mistral5.localspark",
        "hyperflare_recipes.recipes.nemotron_h.overlap_tuning",
        "hyperflare_recipes.recipes.nemotron_parse.cute_decode_megakernel",
        "hyperflare_recipes.recipes.ovis_ocr3.cute_decode_megakernel",
    ):
        mod = importlib.import_module(mod_name)
        assert mod.get_active_sm_count is public_get_active_sm_count


def test_ergo_parallax_configure_deep_gemm_num_sms_uses_get_active_sm_count(monkeypatch) -> None:
    import sys

    from hyperflare_recipes.recipes.ergo_parallax import bootstrap as ergo_bootstrap

    seen_sms: list[int] = []
    seen_devs: list[object] = []

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(
        ergo_bootstrap,
        "get_active_sm_count",
        lambda dev: (seen_devs.append(dev), 40)[1],
    )
    monkeypatch.setitem(
        sys.modules,
        "deep_gemm",
        SimpleNamespace(set_num_sms=lambda n: seen_sms.append(n)),
    )

    dev = torch.device("cuda", 0)
    assert ergo_bootstrap._configure_deep_gemm_num_sms(SimpleNamespace(dynamic_mover=None), dev) == 0
    assert seen_devs == [dev]
    assert seen_sms == [40]

    monkeypatch.setitem(
        sys.modules,
        "hyperflare_recipes.components.sm103_expert_mover",
        SimpleNamespace(query_green_context_compute_sms=lambda dev_idx, worker_sms: (dev_idx, 128 - worker_sms)),
    )
    assert (
        ergo_bootstrap._configure_deep_gemm_num_sms(
            SimpleNamespace(dynamic_mover=SimpleNamespace(worker_sm_count=16)), dev
        )
        == 112
    )
    assert seen_sms == [40, 112]


def test_inkling2_parallax_sm103_blocks_use_get_active_sm_count(monkeypatch) -> None:
    from hyperflare_recipes.recipes.inkling2_parallax import sm103_blocks

    seen_devs: list[object] = []
    seen_split_sms: list[int] = []

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(
        sm103_blocks,
        "get_active_sm_count",
        lambda dev: (seen_devs.append(dev), 40)[1],
    )
    orig_plan = sm103_blocks.plan_decode_splits

    def _spy_plan(*args, **kwargs):
        seen_split_sms.append(int(args[6]))
        return orig_plan(*args, **kwargs)

    monkeypatch.setattr(sm103_blocks, "plan_decode_splits", _spy_plan)
    monkeypatch.setattr(sm103_blocks, "persistent_copy", lambda t: t)

    text = SimpleNamespace(
        heads=8,
        kv_heads=2,
        head_dim=64,
        window=128,
        hidden=512,
        convolution_width=4,
        local=lambda layer: layer == 0,
    )
    scratch = sm103_blocks.allocate_sm103_decoder_scratch(
        max_tokens=16,
        max_requests=2,
        max_query_tokens=16,
        text=text,
        device=torch.device("cpu"),
        compute_sms=None,
    )
    assert seen_devs == [torch.device("cpu")]
    assert seen_split_sms == [40, 40]

    weights = SimpleNamespace(
        key_convolution=torch.zeros((2, 4), dtype=torch.bfloat16),
        value_convolution=torch.zeros((2, 4), dtype=torch.bfloat16),
        output=torch.zeros((512, 512), dtype=torch.bfloat16),
    )
    cache = SimpleNamespace(
        key_history=torch.zeros((2, 2, 3, 64), dtype=torch.bfloat16),
        value_history=torch.zeros((2, 2, 3, 64), dtype=torch.bfloat16),
    )
    meta = SimpleNamespace(lengths=torch.zeros((1,), dtype=torch.int32), max_query_tokens=16)
    monkeypatch.setattr(sm103_blocks, "PreparedCausalConvolution", lambda *_a, **_kw: SimpleNamespace())

    attn = sm103_blocks.PreparedSm103Attention(
        0,
        weights,
        text,
        cache,
        meta,
        mode="decode",
        tokens=1,
        mm_workspace=torch.empty((1,), dtype=torch.uint8),
        shared_attn_scratch=scratch,
        compute_sms=None,
    )
    assert attn.num_sms == 40
    assert len(seen_devs) == 2

    draft_cfg = SimpleNamespace(
        heads=8,
        kv_heads=2,
        head_dim=64,
        block_size=8,
        window=128,
        local_layers=(0,),
        text={"rms_norm_eps": 1e-6, "rope_theta": 10000.0},
    )
    monkeypatch.setattr(sm103_blocks, "inverse_frequencies", lambda _d, _dev: torch.ones((32,), dtype=torch.float32))
    pool = SimpleNamespace(kv_cache=lambda _i, draft=True: torch.zeros((4, 64, 2, 2, 64), dtype=torch.bfloat16))
    draft_attn = sm103_blocks.Sm103DraftAttention(
        0,
        SimpleNamespace(qkv=torch.zeros((1,), dtype=torch.bfloat16)),
        SimpleNamespace(draft=draft_cfg),
        meta,
        pool,
        mm_ws=torch.empty((1,), dtype=torch.uint8),
        compute_sms=None,
    )
    assert draft_attn.splits == orig_plan(True, 1, 8, 8, 2, 136, 40)
    assert seen_split_sms[-1] == 40
    assert len(seen_devs) == 3


def test_w1_attn_cu_cap_sms_honors_override_and_per_device_sm_count(tmp_path) -> None:
    import shutil
    import subprocess

    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable for w1_attn.cu host SM-cap test")

    w1_path = (
        Path(__file__).resolve().parents[2]
        / "hyperflare_recipes/components/mega_attention_kernel/csrc/w1_attn.cu"
    )
    src = w1_path.read_text(encoding="utf-8")
    start = src.index("std::atomic<int> g_num_sms_override{0};")
    end = src.index("constexpr uint32_t kSmemPar", start)
    snippet = src[start:end]

    harness = f"""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>

enum cudaError_t {{ cudaSuccess = 0, cudaErrorInvalidValue = 1 }};
enum cudaDeviceAttr {{ cudaDevAttrMultiProcessorCount = 16 }};

static int g_mock_dev = 0;
static int g_mock_sms[4] = {{160, 48, 84, 188}};

static cudaError_t cudaGetDevice(int* dev) {{
    *dev = g_mock_dev;
    return cudaSuccess;
}}

static cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int dev) {{
    if (attr != cudaDevAttrMultiProcessorCount || dev < 0 || dev >= 4) return cudaErrorInvalidValue;
    *value = g_mock_sms[dev];
    return cudaSuccess;
}}

#define TORCH_CHECK(cond, ...) do {{ assert(cond); }} while (0)

{snippet}

int main() {{
    g_mock_dev = 0;
    assert(device_num_sms() == 160);
    assert(num_sms() == 160);
    assert(cap_sms(0) == 160);
    assert(cap_sms(120) == 120);

    // Switching devices must not return device 0's cached SM count.
    g_mock_dev = 1;
    assert(device_num_sms() == 48);
    assert(num_sms() == 48);
    assert(cap_sms(120) == 48);

    // cap_sms(max_ctas) must clamp against num_sms() when set_num_sms() is active.
    set_num_sms(32);
    assert(get_num_sms() == 32);
    assert(cap_sms(0) == 32);
    assert(cap_sms(120) == 32);
    assert(cap_sms(16) == 16);

    g_mock_dev = 0;
    assert(get_num_sms() == 32);
    assert(cap_sms(144) == 32);

    // Clearing override restores per-device SM count.
    set_num_sms(0);
    assert(get_num_sms() == 160);
    assert(cap_sms(144) == 144);
    g_mock_dev = 1;
    assert(get_num_sms() == 48);
    assert(cap_sms(144) == 48);
    return 0;
}}
"""
    cpp_file = tmp_path / "test_w1_attn_sms.cpp"
    exe_file = tmp_path / "test_w1_attn_sms"
    cpp_file.write_text(harness, encoding="utf-8")
    subprocess.run([compiler, "-std=c++20", "-O2", str(cpp_file), "-o", str(exe_file)], check=True)
    subprocess.run([str(exe_file)], check=True)
