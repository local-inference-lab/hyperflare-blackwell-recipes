# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 E2E parity, scratch reduction, and CUDA-graph tests for fused MLA->MXFP8 WO."""

import os

import pytest
import torch
from b12x.attention._shared.mla.compressed_reference import pack_deepseek_v41_cache_reference
from b12x.gemm import wo_projection
from b12x.preparation import PreparationSession
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.attention_output import PreparedGroupedOutputProjection
from hyperflare_recipes.components.compressed_mla import PreparedCompressedMLA, supports_fused_mxfp8_wo
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention
from hyperflare_recipes.recipes.deepseek41 import config as ds_config
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def _require_sm12x(device: torch.device) -> None:
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("fused inv-RoPE MXFP8 WO MLA epilogue requires SM120/SM121")


def _require_fused_mxfp8_wo(device: torch.device) -> None:
    _require_sm12x(device)
    if not supports_fused_mxfp8_wo():
        pytest.skip("installed b12x does not support fused MLA->MXFP8 WO")


def _pack_wo_weights(
    *, groups: int, group_width: int, rank: int, hidden: int, device: torch.device, seed: int
) -> wo_projection.Weights:
    gen = torch.Generator(device=device).manual_seed(seed)

    def make_w(shape):
        vals = (torch.randn(shape, device=device, generator=gen) * 16.0).to(torch.float8_e4m3fn)
        scales = torch.full(
            (shape[0] // 32, shape[1] // 32), 118, dtype=torch.uint8, device=device
        ).view(torch.float8_e8m0fnu)
        return vals, scales

    a, sa = make_w((groups * rank, group_width))
    b, sb = make_w((hidden, groups * rank))
    return wo_projection.pack_weights(
        a, sa, b, sb, groups=groups, group_width=group_width, rank=rank, hidden=hidden, block_size=(32, 32)
    )


def _make_split_cos_sin(num_rows: int, device: torch.device) -> torch.Tensor:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0))
    freqs = torch.outer(torch.arange(num_rows, device=device, dtype=torch.float32), inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


def _qualified_model_config() -> ds_config.ModelConfig:
    text = {
        **ds_config.TEXT_GEOMETRY,
        **ds_config.QUALIFIED_ENCODER_SCHEDULE,
        "rms_norm_eps": 1e-20,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "rope_theta": 10000.0,
        "compress_rope_theta": 10000.0,
        "rope_scaling": {
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 40.0,
        },
    }
    return ds_config.ModelConfig(text, {})


@pytest.mark.parametrize(
    ("heads", "groups", "m_rows", "dual", "ratio", "compute_mode"),
    [
        (16, 2, 64, True, 2, "bf16"),
        (24, 3, 129, True, 1, "bf16"),
        (64, 8, 128, False, 0, "bf16"),
        (64, 8, 128, True, 2, "auto"),
    ],
)
@torch.no_grad()
def test_fused_mxfp8_wo_components_compile_replay_0ulp(
    tmp_path, monkeypatch, heads, groups, m_rows, dual, ratio, compute_mode
):
    device = torch.device("cuda:0")
    _require_fused_mxfp8_wo(device)
    monkeypatch.setattr("ignition.preparation.compilation.DEFAULT_CACHE_ROOT", tmp_path)

    hpg = heads // groups
    group_width = hpg * 512
    rank, hidden = 1024, 5120
    window_page_size = 128
    indexed_page_size = 128 // ratio if dual else None

    gen = torch.Generator(device=device).manual_seed(4100 + m_rows + heads)
    query = (torch.randn((m_rows, heads, 512), device=device, generator=gen) * 0.2).bfloat16()
    sink = torch.linspace(-0.4, 0.3, heads, device=device, dtype=torch.float32)

    swa_raw = (torch.randn((2 * window_page_size, 512), device=device, generator=gen) * 0.25).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(swa_raw, page_size=window_page_size, cache_kind="swa")
    swa_indices = torch.arange(window_page_size, device=device, dtype=torch.int32).unsqueeze(0).repeat(m_rows, 1)
    swa_lengths = torch.full((m_rows,), window_page_size, device=device, dtype=torch.int32)
    swa_lengths[0] = 0
    swa_lengths[1] = 37

    idx_cache = idx_indices = idx_lengths = page_table = None
    if dual:
        idx_width = 128 // ratio
        idx_raw = (torch.randn((4 * indexed_page_size, 512), device=device, generator=gen) * 0.25).bfloat16()
        idx_cache = pack_deepseek_v41_cache_reference(
            idx_raw, page_size=indexed_page_size, cache_kind="indexed"
        )
        idx_indices = torch.arange(idx_width, device=device, dtype=torch.int32).unsqueeze(0).repeat(m_rows, 1)
        idx_lengths = torch.full((m_rows,), idx_width, device=device, dtype=torch.int32)
        idx_lengths[0] = 0
        idx_lengths[2] = idx_width // 2 + 3
        page_table = torch.tensor([[1, 2]], device=device, dtype=torch.int32).repeat(m_rows, 1)

    positions = torch.arange(m_rows, device=device, dtype=torch.int32)
    cos_sin = _make_split_cos_sin(m_rows + 8, device)
    weights = _pack_wo_weights(
        groups=groups, group_width=group_width, rank=rank, hidden=hidden, device=device, seed=7100 + heads
    )

    bf16_attended = torch.empty((m_rows, heads, 512), dtype=torch.bfloat16, device=device)
    val_shape, sr_shape, sm_shape = wo_projection.input_storage_shapes(m_rows, groups, group_width)
    mxfp8_bases = (
        torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device),
        torch.empty(sr_shape, dtype=torch.uint8, device=device),
        torch.empty(sm_shape, dtype=torch.uint8, device=device),
    )
    out_ref = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
    out_fused = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
        mla_ref = PreparedCompressedMLA(
            query, swa_cache, swa_indices, swa_lengths, sink, bf16_attended,
            indexed=idx_cache, indexed_indices=idx_indices, indexed_lengths=idx_lengths,
            page_table=page_table, indexed_page_size=indexed_page_size,
            window_page_size=window_page_size, mode="extend",
            session=session, name="mla_ref", workspace=None, compute_mode=compute_mode,
        ).functional(session=session)
        wo_ref = PreparedGroupedOutputProjection(
            bf16_attended, weights, out_ref,
            session=session, name="wo_ref", workspace=None,
            inv_rope=True, heads_per_group=hpg, nope_dim=448, rope_dim=64,
            positions=positions, cos_sin_cache=cos_sin,
        ).functional(session=session)

        mla_fused = PreparedCompressedMLA(
            query, swa_cache, swa_indices, swa_lengths, sink, None,
            indexed=idx_cache, indexed_indices=idx_indices, indexed_lengths=idx_lengths,
            page_table=page_table, indexed_page_size=indexed_page_size,
            window_page_size=window_page_size, mode="extend",
            session=session, name="mla_fused", workspace=None, compute_mode=compute_mode,
            mxfp8_wo_bases=mxfp8_bases, positions=positions, cos_sin_cache=cos_sin,
            mxfp8_heads_per_group=hpg,
        ).functional(session=session)
        wo_fused = PreparedGroupedOutputProjection(
            mxfp8_bases, weights, out_fused,
            session=session, name="wo_fused", workspace=None, prequantized=True,
        ).functional(session=session)

    # Verify scratch savings: MLA omits tmp_output, WO omits x_q.
    mla_ref_bytes = sum(s.nbytes for s in mla_ref.plan.scratch_specs())
    mla_fused_bytes = sum(s.nbytes for s in mla_fused.plan.scratch_specs())
    wo_ref_bytes = sum(s.nbytes for s in wo_ref.plan.scratch_specs())
    wo_fused_bytes = sum(s.nbytes for s in wo_fused.plan.scratch_specs())
    assert mla_fused_bytes <= mla_ref_bytes
    assert mla_fused_bytes < m_rows * heads * 512 * 2
    assert wo_ref_bytes - wo_fused_bytes >= m_rows * heads * 512

    def ref_fn():
        att = mla_ref(
            query, swa_indices, swa_lengths,
            indexed_indices=idx_indices, indexed_lengths=idx_lengths, page_table=page_table,
        )
        out_ref.copy_(wo_ref(att, positions=positions, cos_sin_cache=cos_sin))

    def fused_fn():
        bases = mla_fused(
            query, swa_indices, swa_lengths,
            indexed_indices=idx_indices, indexed_lengths=idx_lengths, page_table=page_table,
            positions=positions, cos_sin_cache=cos_sin,
        )
        out_fused.copy_(wo_fused(bases))

    ref_compiled = compile_forward(ref_fn)
    fused_compiled = compile_forward(fused_fn)
    ref_compiled()
    fused_compiled()
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_fused).all()
    assert torch.equal(out_fused, out_ref)

    # CUDA graph capture + allocation-free replay.
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            fused_compiled()
        for _ in range(3):
            out_fused.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            assert torch.equal(out_fused, out_ref)
    finally:
        graph.reset()


def _assert_prepared_attention_fused_mxfp8_wo_parity(
    tmp_path, monkeypatch, *, world: int, tokens: int, mla_compute_mode: str,
    pipelined_mode: str | None = None, seed: int, wo_seed: int,
    expect_want_mxfp8_wo: bool | None = None, expect_mla_q_rope_on_ref: bool = False,
    disable_prefill_mg_mxfp8_wo: bool = False,
) -> None:
    device = torch.device("cuda:0")
    _require_fused_mxfp8_wo(device)
    if expect_mla_q_rope_on_ref and not ds_attention.supports_prefill_mg_q_angles():
        pytest.skip("installed b12x does not support prefill fused Q-RoPE")
    monkeypatch.setattr("ignition.preparation.compilation.DEFAULT_CACHE_ROOT", tmp_path)

    config = _qualified_model_config()
    heads = 64 // world
    groups = 8 // world
    group_width = (heads // groups) * 512

    gen = torch.Generator(device=device).manual_seed(seed)
    weights = {
        "qkv_a": quantize_bf16_linear_as_mxfp8(
            (torch.randn((1792, 5120), device=device, generator=gen) * 0.02).bfloat16()
        ),
        "q_b": quantize_bf16_linear_as_mxfp8(
            (torch.randn((heads * 512, 1280), device=device, generator=gen) * 0.02).bfloat16()
        ),
        "output": _pack_wo_weights(
            groups=groups, group_width=group_width, rank=1024, hidden=5120, device=device, seed=wo_seed
        ),
        "q_norm": torch.ones((1280,), dtype=torch.bfloat16, device=device),
        "kv_norm": torch.ones((512,), dtype=torch.bfloat16, device=device),
        "sink": torch.linspace(-0.2, 0.2, heads, dtype=torch.float32, device=device),
    }

    batch = 2
    per_req = tokens // batch
    pool_ref = ContinuationPool.allocate(config, batch + 1, 8, device)
    pool_fused = ContinuationPool.allocate(config, batch + 1, 8, device)
    metadata = Metadata.allocate(tokens, batch, 2, device, max_query_tokens=per_req)
    counts = torch.full((batch,), per_req, dtype=torch.int32, device=device)
    starts = torch.tensor([0, 37], dtype=torch.int64, device=device)
    states = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    pages = torch.arange(1, batch * 2 + 1, dtype=torch.int32, device=device).view(batch, 2)
    metadata.set(
        starts, counts, states, pages,
        torch.zeros((batch, per_req), dtype=torch.int64, device=device),
        torch.tensor([batch], dtype=torch.int32, device=device),
    )

    source = (torch.randn((tokens, 5120), device=device, generator=gen) * 0.1).bfloat16()
    rotary = ds_attention.Rotary(config, device)

    def build_and_run(*, enable_fused: bool):
        pool = pool_fused if enable_fused else pool_ref
        pool.clear_for_preparation()
        scratch = ds_attention.AttentionScratch.allocate(tokens, world, device)
        arena = ScratchArena(device, overlap=True)
        out = torch.empty((tokens, 5120), dtype=torch.bfloat16, device=device)
        with monkeypatch.context() as mp:
            if disable_prefill_mg_mxfp8_wo:
                mp.setattr(ds_attention, "supports_prefill_mg_mxfp8_inv_rope_out", lambda: False)
            if not enable_fused:
                mp.setattr(ds_attention, "_supports_fused_mxfp8_wo", lambda **_kw: False)
            with RecordedPreparationSession(
                device=device,
                checkpoint=f"ds41-fused-wo-w{world}-{mla_compute_mode}-{tokens}-{pipelined_mode}-{enable_fused}",
                workload_schema=f"prefill-fused-wo-w{world}-{mla_compute_mode}",
                numerical_policy="checkpoint",
                autotune_effort="off",
                compile_workers=2,
            ) as session:
                session.register_scratch(arena)
                attn = ds_attention.PreparedAttention(
                    0, weights, source, scratch, metadata, pool, rotary,
                    mode="prefill", world=world, session=session,
                    name=f"attn.w{world}.{mla_compute_mode}.{tokens}.{enable_fused}",
                    workspace=arena, mla_compute_mode=mla_compute_mode,
                    pipelined_mode=pipelined_mode,
                )
                if expect_want_mxfp8_wo is not None:
                    assert attn._want_mxfp8_wo is expect_want_mxfp8_wo
                assert attn.fused_mxfp8_wo is enable_fused
                assert attn.attention.fused_mxfp8_wo is enable_fused
                assert attn.output_projection.prequantized is enable_fused
                session.tune(show_progress=False)
                if expect_want_mxfp8_wo is False:
                    assert not attn.mla_fuses_mxfp8_wo
                if expect_mla_q_rope_on_ref:
                    assert attn.mla_fused_q_rope is (not enable_fused)

                if pipelined_mode is None:
                    def step():
                        selected = torch.full_like(scratch.selected, -1)
                        result, _, _, _ = attn._run(source, metadata, (selected, None, None))
                        out.copy_(result)
                else:
                    half = tokens // 2
                    def step():
                        selected = torch.full_like(scratch.selected, -1)
                        indices = attn.window_metadata(metadata)
                        window_cache = attn.init_window_cache(metadata, device)
                        out0 = attn.run_half(
                            source[:half], metadata, (selected, None, None),
                            indices=indices, window_cache=window_cache, half_idx=0,
                        )
                        out1 = attn.run_half(
                            source[half:], metadata, (selected, None, None),
                            indices=indices, window_cache=window_cache, half_idx=1,
                        )
                        out[:half].copy_(out0)
                        out[half:].copy_(out1)

                compiled = compile_forward(step)
                compiled()
                torch.cuda.synchronize(device)
                eager_out = out.clone()

                graph = torch.cuda.CUDAGraph()
                try:
                    with session.capture(), torch.cuda.graph(graph):
                        compiled()
                    out.fill_(float("nan"))
                    before = torch.cuda.memory_stats()["allocation.all.allocated"]
                    graph.replay()
                    torch.cuda.synchronize(device)
                    assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
                    replay_out = out.clone()
                finally:
                    graph.reset()
        assert torch.equal(replay_out, eager_out)
        return replay_out

    ref_out = build_and_run(enable_fused=False)
    fused_out = build_and_run(enable_fused=True)
    assert torch.isfinite(ref_out).all()
    assert torch.isfinite(fused_out).all()
    assert fused_out.abs().max().item() > 0
    assert torch.equal(fused_out, ref_out)


@pytest.mark.parametrize(("tokens", "pipelined_mode"), [(128, None), (256, "full")])
@torch.no_grad()
def test_deepseek41_prepared_attention_fused_mxfp8_wo_prefill_parity_and_graph(
    tmp_path, monkeypatch, tokens, pipelined_mode
):
    _assert_prepared_attention_fused_mxfp8_wo_parity(
        tmp_path, monkeypatch,
        world=4, tokens=tokens, mla_compute_mode="bf16", pipelined_mode=pipelined_mode,
        seed=9100 + tokens, wo_seed=9200 + tokens,
        expect_want_mxfp8_wo=False, disable_prefill_mg_mxfp8_wo=True,
    )


@torch.no_grad()
def test_deepseek41_prepared_attention_decode_stays_unfused():
    device = torch.device("cuda:0")
    _require_sm12x(device)

    config = _qualified_model_config()
    world, tokens = 4, 8
    heads, groups = 16, 2
    weights = {
        "qkv_a": torch.zeros((1792, 5120), dtype=torch.bfloat16, device=device),
        "q_b": torch.zeros((heads * 512, 1280), dtype=torch.bfloat16, device=device),
        "output": _pack_wo_weights(
            groups=groups, group_width=4096, rank=1024, hidden=5120, device=device, seed=9300
        ),
        "q_norm": torch.ones((1280,), dtype=torch.bfloat16, device=device),
        "kv_norm": torch.ones((512,), dtype=torch.bfloat16, device=device),
        "sink": torch.zeros((heads,), dtype=torch.float32, device=device),
    }
    pool = ContinuationPool.allocate(config, tokens + 1, 8, device)
    metadata = Metadata.allocate(tokens, tokens, 2, device, max_query_tokens=1)
    scratch = ds_attention.AttentionScratch.allocate(tokens, world, device)
    source = torch.zeros((tokens, 5120), dtype=torch.bfloat16, device=device)
    rotary = ds_attention.Rotary(config, device)
    with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
        attn = ds_attention.PreparedAttention(
            0, weights, source, scratch, metadata, pool, rotary,
            mode="decode", world=world, session=session, name="decode.attn", workspace=None,
        )
        assert not attn.fused_mxfp8_wo
        assert not attn.attention.fused_mxfp8_wo
        assert not attn.output_projection.prequantized


@torch.no_grad()
def test_deepseek41_prepared_attention_h64_auto_fused_mxfp8_wo_plans_without_q_angles(tmp_path, monkeypatch):
    """64-head extend with mla_compute_mode="auto" plans and replays fused MXFP8 WO on SM120/SM121 without fused Q-RoPE."""
    _assert_prepared_attention_fused_mxfp8_wo_parity(
        tmp_path, monkeypatch,
        world=1, tokens=64, mla_compute_mode="auto",
        seed=9400, wo_seed=9401,
        expect_want_mxfp8_wo=False, expect_mla_q_rope_on_ref=True,
    )
