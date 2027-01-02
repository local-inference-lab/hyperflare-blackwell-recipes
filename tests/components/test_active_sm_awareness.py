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

    def fake_prepare(_cache, *, num_sms=0, device=None):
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
        "hyperflare_recipes.components.ergo_split_down",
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
        "hyperflare_recipes.recipes.deepseek41.attention",
        "hyperflare_recipes.recipes.deepseek41.bootstrap",
        "hyperflare_recipes.recipes.dots_ocr.cute_decode_megakernel",
        "hyperflare_recipes.recipes.ergo_parallax.bootstrap",
        "hyperflare_recipes.recipes.inkling2_parallax.sm103_blocks",

        "hyperflare_recipes.recipes.mistral5.decoder",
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
    start = src.index("constexpr int kMaxCachedDevices = 64;")
    end = src.index("void launch_cx(", start)
    snippet = src[start:end]
    prep_start = src.index("void w1_attn_prepare() {")
    prep_end = src.index("PYBIND11_MODULE(", prep_start)
    prep_snippet = src[prep_start:prep_end]

    # Verify w1_attn_decode also uses per-device latches instead of process-global static bool.
    assert "static bool cfg_seq" not in src
    assert "static bool configured" not in src
    assert "configure_smem_for_current_device(cfg_seq, attn_seq_kernel" in src
    assert "configure_smem_for_current_device(configured, attn_kernel" in src

    harness = f"""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <map>
#include <utility>

enum cudaError_t {{ cudaSuccess = 0, cudaErrorInvalidValue = 1 }};
enum cudaDeviceAttr {{ cudaDevAttrMultiProcessorCount = 16 }};
enum cudaFuncAttribute {{ cudaFuncAttributeMaxDynamicSharedMemorySize = 8 }};

static int g_mock_dev = 0;
static int g_mock_sms[4] = {{160, 48, 84, 188}};
static std::map<std::pair<int, const void*>, int> g_func_attr_calls;

static cudaError_t cudaGetDevice(int* dev) {{
    *dev = g_mock_dev;
    return cudaSuccess;
}}

static cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int dev) {{
    if (attr != cudaDevAttrMultiProcessorCount || dev < 0 || dev >= 4) return cudaErrorInvalidValue;
    *value = g_mock_sms[dev];
    return cudaSuccess;
}}

template <typename T>
static cudaError_t cudaFuncSetAttribute(T fn, cudaFuncAttribute attr, int value) {{
    if (attr != cudaFuncAttributeMaxDynamicSharedMemorySize || value <= 0) return cudaErrorInvalidValue;
    g_func_attr_calls[{{g_mock_dev, reinterpret_cast<const void*>(fn)}}] += 1;
    return cudaSuccess;
}}

namespace w1 {{
struct ParScore {{ static constexpr uint32_t kSmemBytes = 198720; }};
struct ParPV {{ static constexpr uint32_t kSmemBytes = 198720; }};
template <int T, int HS = 1>
struct AttnSS {{ static constexpr uint32_t kSmemBytes = 227328; }};
struct AttnCX {{ static constexpr uint32_t kSmemBytes = 229376; }};
}}

static void attn_par_kernel() {{}}
template <int T, int HS = 1>
static void attn_ss_kernel() {{}}
static void attn_cx_kernel() {{}}

#define TORCH_CHECK(cond, ...) do {{ assert(cond); }} while (0)

{snippet}
{prep_snippet}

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

    // set_num_sms() must isolate per CUDA device without clobbering device 0.
    set_num_sms(32);
    assert(get_num_sms() == 32);
    assert(cap_sms(0) == 32);
    assert(cap_sms(120) == 32);
    assert(cap_sms(16) == 16);

    g_mock_dev = 0;
    assert(get_num_sms() == 160);
    assert(cap_sms(144) == 144);
    set_num_sms(64);
    assert(get_num_sms() == 64);
    assert(cap_sms(144) == 64);

    // Device 1 retains its independent override of 32.
    g_mock_dev = 1;
    assert(get_num_sms() == 32);

    // Clearing override on each device restores its own physical SM count.
    set_num_sms(0);
    assert(get_num_sms() == 48);
    assert(cap_sms(144) == 48);
    g_mock_dev = 0;
    assert(get_num_sms() == 64);
    set_num_sms(0);
    assert(get_num_sms() == 160);
    assert(cap_sms(144) == 144);

    // w1_attn_prepare() must configure cudaFuncSetAttribute on BOTH device 0 and device 1.
    g_mock_dev = 0;
    w1_attn_prepare();
    assert(g_func_attr_calls.size() == 6);
    for (const auto& kv : g_func_attr_calls) {{
        assert(kv.first.first == 0 && kv.second == 1);
    }}
    // Repeated prepare on device 0 is idempotent.
    w1_attn_prepare();
    for (const auto& kv : g_func_attr_calls) {{
        assert(kv.second == 1);
    }}

    // Preparing device 1 must configure all 6 kernels on device 1 rather than no-oping.
    g_mock_dev = 1;
    w1_attn_prepare();
    assert(g_func_attr_calls.size() == 12);
    int dev1_configured = 0;
    for (const auto& kv : g_func_attr_calls) {{
        if (kv.first.first == 1) {{
            assert(kv.second == 1);
            dev1_configured += 1;
        }}
    }}
    assert(dev1_configured == 6);

    // Overflow device index (>= 64) still applies cudaFuncSetAttribute without latching out.
    g_mock_dev = 64;
    w1_attn_prepare();
    assert(g_func_attr_calls.size() == 18);
    return 0;
}}
"""
    cpp_file = tmp_path / "test_w1_attn_sms.cpp"
    exe_file = tmp_path / "test_w1_attn_sms"
    cpp_file.write_text(harness, encoding="utf-8")
    subprocess.run([compiler, "-std=c++20", "-O2", str(cpp_file), "-o", str(exe_file)], check=True)
    subprocess.run([str(exe_file)], check=True)

def test_ergo_split_down_run_prefill_down_forwards_dynamic_active_sm_count(monkeypatch):
    """run_prefill_down resolves live get_active_sm_count per call without caching physical SMs."""
    from hyperflare_recipes.components import ergo_split_down

    sms_values = iter([144, 96])
    seen_devs: list[object] = []
    recorded_sms: list[int] = []

    class _FakeMod:
        def run_prefill_down(self, *args):
            recorded_sms.append(args[-1])

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(
        ergo_split_down,
        "get_active_sm_count",
        lambda dev: (seen_devs.append(dev), next(sms_values))[1],
    )
    monkeypatch.setattr(ergo_split_down, "_require_module", lambda: _FakeMod())

    empty = torch.empty((1,), dtype=torch.uint8)
    y_out = torch.empty((1, 8192), dtype=torch.bfloat16)
    v_buf = torch.empty((256 * 512,), dtype=torch.float32)
    kwargs = dict(
        w_hbm=empty,
        w_host=empty,
        down_slot_map=empty,
        s_base=empty,
        s_delta=empty,
        dense_act_val=torch.empty((128, 4096), dtype=torch.bfloat16),
        sparse_meta=torch.empty((1, 258), dtype=torch.int32),
        sparse_num_blocks=torch.empty((1,), dtype=torch.int32),
        post_norm_w=torch.empty((8192,), dtype=torch.bfloat16),
        topk_idx=torch.empty((1, 1), dtype=torch.int64),
        topk_weights=torch.empty((1, 1), dtype=torch.float32),
        slot_out=torch.empty((1, 1, 8192), dtype=torch.bfloat16),
        sum_sq_buf=torch.empty((1, 1), dtype=torch.float32),
        shared_out=None,
        y_out=y_out,
        block_m=128,
        v_buf=v_buf,
    )

    ergo_split_down.run_prefill_down(**kwargs)
    ergo_split_down.run_prefill_down(**kwargs)
    assert recorded_sms == [144, 96]
    assert seen_devs == [y_out.device, y_out.device]

    # Explicit positive active_sms override bypasses get_active_sm_count; non-positive fails closed.
    ergo_split_down.run_prefill_down(**kwargs, active_sms=64)
    assert recorded_sms[-1] == 64
    with pytest.raises(ValueError, match="active_sms"):
        ergo_split_down.run_prefill_down(**kwargs, active_sms=0)
    with pytest.raises(ValueError, match="active_sms"):
        ergo_split_down.run_prefill_down(**kwargs, active_sms=-8)


def test_megamoe_prefill_down_forwards_live_active_sms_and_compute_cap(monkeypatch):
    """MegaMoE l1_only_sparse prefill passes live get_active_sm_count clamped by compute_sm_count."""
    from hyperflare_recipes.components import ergo_split_down, megamoe

    recorded_sms: list[int] = []

    class _FakeSplitMod:
        def run_prefill_down(self, *args):
            recorded_sms.append(args[-1])

    class _FakeLib:
        def get_num_sms(self):
            return 160

        def set_num_sms(self, _n):
            pass

        def fp8_fp4_mega_moe_tiered(self, *_a, **_kw):
            pass

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(ergo_split_down, "_require_module", lambda: _FakeSplitMod())

    def _run_case(active_sms: int, compute_sm_count: int) -> int:
        recorded_sms.clear()
        monkeypatch.setattr(megamoe, "get_active_sm_count", lambda _dev: active_sms)
        q = megamoe.MegaMoeQuery(
            rows=64,
            experts=4,
            capacity=64,
            top_k=2,
            hidden=8192,
            intermediate=4096,
            shared_experts=0,
            x_sf_stride=(1, 64),
            shared_sf_stride=(0, 0),
            shared_block_m=1,
            clamp=0.0,
            host_rows=0,
            host_lane_clusters=0,
            activation="relu2",
            l1_only_sparse=True,
            prefill_block_m=128,
            compute_sm_count=compute_sm_count,
        )
        ws = SimpleNamespace(
            library=_FakeLib(),
            device_sms=160,
            sparse_meta=torch.zeros((16, 258), dtype=torch.int32),
            sparse_num_blocks=torch.zeros((1,), dtype=torch.int32),
            dense_act_val=torch.zeros((16 * 128, 4096), dtype=torch.bfloat16),
            slot_out=torch.zeros((64, 2, 8192), dtype=torch.bfloat16),
            sum_sq_buf=torch.zeros((64, 2), dtype=torch.float32),
            v_buf=torch.zeros((256 * 512,), dtype=torch.float32),
            views=(None, None, torch.zeros((64, 2), dtype=torch.int64), torch.zeros((64, 2), dtype=torch.float32)),
        )
        state = megamoe._State.__new__(megamoe._State)
        state.query = q
        state.workspace = ws
        state.mover_binding = None
        dummy = torch.empty((1,), dtype=torch.uint8)
        matrices = [dummy] * 10
        state.run_encoded(matrices, torch.empty((64, 8192), dtype=torch.bfloat16), torch.empty((64,), dtype=torch.int8))
        assert len(recorded_sms) == 1
        return recorded_sms[0]

    assert _run_case(active_sms=112, compute_sm_count=0) == 112
    assert _run_case(active_sms=112, compute_sm_count=80) == 80
    assert _run_case(active_sms=64, compute_sm_count=80) == 64

def test_mistral5_decoder_moe_reserve_sms_uses_get_active_sm_count(monkeypatch):
    from hyperflare_recipes.recipes.mistral5 import decoder as m5_decoder

    seen = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(
        m5_decoder,
        "get_active_sm_count",
        lambda dev: (seen.append(dev), 40)[1],
    )

    cuda_dev = torch.device("cuda", 0)
    assert (
        m5_decoder._decoder_moe_reserve_sms(
            stream_overlap=True, mode="decode", device=cuda_dev, collective_sms=0
        )
        == 10
    )
    assert seen == [cuda_dev]

    monkeypatch.setattr(m5_decoder, "get_active_sm_count", lambda _dev: 44)
    assert (
        m5_decoder._decoder_moe_reserve_sms(
            stream_overlap=True, mode="decode", device=cuda_dev, collective_sms=0
        )
        == 11
    )
    assert (
        m5_decoder._decoder_moe_reserve_sms(
            stream_overlap=True, mode="decode", device=cuda_dev, collective_sms=16
        )
        == 16
    )
    assert (
        m5_decoder._decoder_moe_reserve_sms(
            stream_overlap=True, mode="prefill", device=cuda_dev, collective_sms=2
        )
        == 2
    )


def test_deepseek41_kv_gather_runtime_dcp_uses_get_active_sm_count(monkeypatch):
    import sys
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap

    seen_devs = []
    ag_calls = []
    active_sms = [48]

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(
        ds_bootstrap,
        "get_active_sm_count",
        lambda dev: (seen_devs.append(dev), active_sms[0])[1],
    )
    monkeypatch.setattr(
        ds_bootstrap,
        "create_all_gather_runtime",
        lambda group, dev, *, max_rows, columns, ipc=None: (
            ag_calls.append((dev, max_rows, columns)),
            f"ag_{max_rows}_{columns}",
        )[1],
    )
    monkeypatch.setitem(
        sys.modules,
        "b12x.comm.pcie.pcie_dcp_a2a",
        SimpleNamespace(DCP_A2A_REQUIRED_SMS=64, SUPPORTED_WORLD_SIZES=(2, 3, 4)),
    )

    cfg = SimpleNamespace(
        devices=(0, 1, 2, 3),
        row_shard_attention=True,
        prefill_chunk_size=8192,
        policy=None,
    )
    coord = SimpleNamespace(spans_hosts=False)
    storage = SimpleNamespace(peer_storage="ipc")
    cuda_dev = torch.device("cuda", 0)

    # Partitioned SM120 or 48-SM GB10 below DCP_A2A_REQUIRED_SMS (64) must reject DCP A2A.
    for sms in (40, 48, 63):
        active_sms[0] = sms
        assert (
            ds_bootstrap._kv_gather_runtime(
                cfg, "grp", cuda_dev, coordinator=coord, core_storage=storage
            )
            is None
        )
    assert ag_calls == []

    # Active SM count at the floor admits DCP A2A.
    active_sms[0] = 64
    rt = ds_bootstrap._kv_gather_runtime(
        cfg, "grp", cuda_dev, coordinator=coord, core_storage=storage
    )
    assert rt == "ag_5120_2048"
    assert ag_calls == [(cuda_dev, 5120, 2048)]
    assert seen_devs == [cuda_dev] * 4


def test_deepseek41_compressor_dual_tc_uses_get_active_sm_count(monkeypatch):
    import importlib
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn

    cuda_dev = torch.device("cuda", 0)

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def device(self):
            return cuda_dev

    seen_devs = []
    compile_calls = []
    active_sms = [48]
    real_arange = torch.arange

    def _aligned_bf16(shape):
        base = torch.zeros(shape, dtype=torch.bfloat16)
        assert base.data_ptr() % 16 == 0
        return _FakeCudaTensor(base)

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(
        ds_attn,
        "get_active_sm_count",
        lambda dev: (seen_devs.append(dev), active_sms[0])[1],
    )
    monkeypatch.setattr(ds_attn.sm103_projection, "is_sm103", lambda _dev: False)
    monkeypatch.setattr(ds_attn, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(
        ds_attn,
        "declaration_tensor",
        lambda _ex, _role, shape, dtype, _dev: _FakeCudaTensor(torch.zeros(shape, dtype=dtype)),
    )
    monkeypatch.setattr(
        ds_attn,
        "persistent_zeros",
        lambda shape, dtype, _dev: _FakeCudaTensor(torch.zeros(shape, dtype=dtype)),
    )
    monkeypatch.setattr(ds_attn, "persistent_copy", lambda t: t)
    monkeypatch.setattr(
        torch,
        "arange",
        lambda *a, **kw: (
            _FakeCudaTensor(real_arange(*a, **{**kw, "device": "cpu"}))
            if kw.get("device") == cuda_dev
            else real_arange(*a, **kw)
        ),
    )
    monkeypatch.setattr(
        ds_attn.mla_compress,
        "plan",
        lambda _caps: SimpleNamespace(request=lambda **kw: SimpleNamespace(**kw)),
    )
    monkeypatch.setattr(ds_attn, "declare", lambda _sess, _reqs: None)
    monkeypatch.setattr(ds_attn, "_ratio2_supports_skip_commit", lambda: False)
    monkeypatch.setattr(ds_attn, "rebase_view", lambda t: t)

    bf16_gemv_mod = importlib.import_module("b12x.gemm.bf16_gemv")
    monkeypatch.setattr(bf16_gemv_mod, "DUAL_TC_SUPPORTS_FP32_OUT_A", True)
    monkeypatch.setattr(
        bf16_gemv_mod,
        "compile_dual_tc_projection",
        lambda dev_idx, tokens, split_k, n_a, n_b, hidden, out_a_fp32=False: (
            compile_calls.append((dev_idx, tokens, split_k, n_a, n_b, hidden, out_a_fp32)),
            "prog",
        )[1],
    )

    pool = SimpleNamespace(
        config=SimpleNamespace(text={"compress_ratios": {2: 2}}),
        region=lambda _key: torch.zeros((1, 512), dtype=torch.float32),
    )
    source = _aligned_bf16((4, 5120))
    weights = {
        "values": _aligned_bf16((512, 5120)),
        "gates": _aligned_bf16((512, 5120)),
        "norm": _FakeCudaTensor(torch.zeros((512,), dtype=torch.float32)),
    }
    metadata = SimpleNamespace(
        starts=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((4,), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        live_counts=torch.tensor([4, 1], dtype=torch.int32),
    )
    slots = torch.zeros((4,), dtype=torch.int64)

    # 48 active SMs with n_a=512, n_b=512 (total_blocks=64 >= 48) -> split_k=1.
    active_sms[0] = 48
    comp_48 = ds_attn.PreparedCompressor(
        2, weights, source, metadata, pool, slots,
        session=SimpleNamespace(), name="comp.gc48",
    )
    assert comp_48._dual_proj is not None
    assert comp_48._dual_proj[6] == 1

    # 188 active SMs with n_a=512, n_b=512 (188 // 64 = 2) -> split_k=2.
    active_sms[0] = 188
    comp_188 = ds_attn.PreparedCompressor(
        2, weights, source, metadata, pool, slots,
        session=SimpleNamespace(), name="comp.gc188",
    )
    assert comp_188._dual_proj is not None
    assert comp_188._dual_proj[6] == 2
    assert seen_devs == [cuda_dev, cuda_dev]
    assert [c[2] for c in compile_calls] == [1, 2]
