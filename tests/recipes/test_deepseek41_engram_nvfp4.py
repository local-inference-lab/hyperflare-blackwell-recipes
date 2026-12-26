# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Contract, quantization, tracing, and SM121 CUDA tests for DeepSeek V4.1 NVFP4 Engram."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41.engram import Tables
from hyperflare_recipes.recipes.deepseek41.engram_nvfp4 import (
    ENGRAM_NVFP4_ENCODING,
    ENGRAM_NVFP4_GLOBAL_SCALE,
    ENGRAM_NVFP4_ROW_BYTES,
    ENGRAM_NVFP4_SCALE_BLOCK,
    ENGRAM_NVFP4_SCALE_BYTES,
    ENGRAM_NVFP4_WEIGHT_BYTES,
    PreparedNvfp4EngramLookup,
    _lookup_a2a_chunk_nvfp4_cpu,
    _lookup_nvfp4,
    _lookup_nvfp4_cpu,
    dequantize_fp8_e8m0_rows,
    dequantize_nvfp4_rows_cpu,
    engram_lookup_a2a_chunk_nvfp4,
    quantize_fp32_engram_chunk_to_nvfp4,
    quantize_fp8_engram_chunk_to_nvfp4,
    quantize_fp8_engram_spans_to_nvfp4,
    run_lookup_a2a_chunk_nvfp4,
)
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from ignition.components.engram import EngramInputs
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.runtime_core import FileSource


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def _make_synthetic_fp8_engram(rows: int, *, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic isotropic Gaussian Engram rows and pack them as FP8_E4M3_E8M0."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((rows, 256), dtype=torch.float32, generator=gen) * 0.85
    blocks = x.reshape(rows, 8, 32)
    bmax = blocks.abs().amax(dim=-1).clamp(min=1e-6)
    exp = torch.ceil(torch.log2(bmax / 448.0)).clamp(-126, 127).to(torch.int32) + 127
    scale = torch.pow(2.0, (exp - 127).to(torch.float32))
    q = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w_u8 = q.view(torch.uint8).reshape(rows, 256).contiguous()
    s_u8 = exp.to(torch.uint8).contiguous()
    return w_u8, s_u8, dequantize_fp8_e8m0_rows(w_u8, s_u8)


def test_nvfp4_mse_optimal_quantizer_beats_naive_absmax_and_is_deterministic():
    w_u8, s_u8, ref = _make_synthetic_fp8_engram(512, seed=19)
    q_mse_w, q_mse_s = quantize_fp8_engram_chunk_to_nvfp4(w_u8, s_u8)
    q_mse_w2, q_mse_s2 = quantize_fp8_engram_chunk_to_nvfp4(w_u8, s_u8)
    assert torch.equal(q_mse_w, q_mse_w2)
    assert torch.equal(q_mse_s, q_mse_s2)
    assert q_mse_w.shape == (512, ENGRAM_NVFP4_WEIGHT_BYTES)
    assert q_mse_s.shape == (512, ENGRAM_NVFP4_SCALE_BYTES)

    q_naive_w, q_naive_s = quantize_fp8_engram_chunk_to_nvfp4(w_u8, s_u8, scale_factors=(1.0,))
    recon_mse = dequantize_nvfp4_rows_cpu(q_mse_w, q_mse_s)
    recon_naive = dequantize_nvfp4_rows_cpu(q_naive_w, q_naive_s)

    mse_opt = float(((ref - recon_mse) ** 2).mean().item())
    mse_naive = float(((ref - recon_naive) ** 2).mean().item())
    snr_opt_db = 10.0 * torch.log10((ref**2).mean() / ((ref - recon_mse) ** 2).mean()).item()
    snr_naive_db = 10.0 * torch.log10((ref**2).mean() / ((ref - recon_naive) ** 2).mean()).item()
    assert mse_opt < mse_naive * 0.90, f"expected >=10% MSE reduction, got {mse_opt:.6f} vs {mse_naive:.6f}"
    assert snr_opt_db > snr_naive_db + 0.5, f"expected >0.5 dB SNR gain, got {snr_opt_db:.2f} vs {snr_naive_db:.2f}"
    assert snr_opt_db > 19.0


def test_nvfp4_streaming_span_quantizer_matches_direct_quantization(tmp_path: Path):
    w_u8, s_u8, _ = _make_synthetic_fp8_engram(97, seed=42)
    src_w = tmp_path / "src_w.bin"
    src_s = tmp_path / "src_s.bin"
    src_w.write_bytes(b"\xaa" * 17 + w_u8.numpy().tobytes())
    src_s.write_bytes(b"\xbb" * 11 + s_u8.numpy().tobytes())

    spans = ((5, 29), (40, 91))
    out_w = tmp_path / "out_w.bin"
    out_s = tmp_path / "out_s.bin"
    fs_w, fs_s, packed_spans = quantize_fp8_engram_spans_to_nvfp4(
        FileSource(src_w, 17, w_u8.numel()),
        FileSource(src_s, 11, s_u8.numel()),
        spans=spans,
        out_weight_path=out_w,
        out_scale_path=out_s,
        device="cpu",
        chunk_rows=13,
    )
    assert packed_spans == ((0, 24), (24, 75))
    assert fs_w.nbytes == 75 * ENGRAM_NVFP4_WEIGHT_BYTES
    assert fs_s.nbytes == 75 * ENGRAM_NVFP4_SCALE_BYTES

    expected_w_parts, expected_s_parts = [], []
    for a, b in spans:
        qw, qs = quantize_fp8_engram_chunk_to_nvfp4(w_u8[a:b], s_u8[a:b])
        expected_w_parts.append(qw)
        expected_s_parts.append(qs)
    expected_w = torch.cat(expected_w_parts, dim=0)
    expected_s = torch.cat(expected_s_parts, dim=0)

    got_w = torch.frombuffer(bytearray(out_w.read_bytes()), dtype=torch.uint8).reshape(75, ENGRAM_NVFP4_WEIGHT_BYTES)
    got_s = torch.frombuffer(bytearray(out_s.read_bytes()), dtype=torch.uint8).reshape(75, ENGRAM_NVFP4_SCALE_BYTES)
    assert torch.equal(got_w, expected_w)
    assert torch.equal(got_s, expected_s)


def test_deepseek41_parameters_engram_quantization_flag_and_sm103_rejection():
    default_params = DeepSeek41Parameters()
    assert default_params.engram_quantization == "fp8"
    assert DeepSeek41Parameters(engram_quantization="nvfp4").engram_quantization == "nvfp4"

    field = DeepSeek41Parameters.__dataclass_fields__["engram_quantization"]
    spec = next(iter(field.metadata.values()))
    assert spec.flag == "--engram-quantization"
    assert spec.scope is ParameterScope.TARGET_WEIGHT

    ctx = ParameterContext(gpus=(SimpleNamespace(capability=(12, 1), total_bytes=128 << 30, sm_count=48, is_integrated=True),), world_size=2)
    fp8_entries = default_params.manifest_parameters(ctx)
    assert all(k != "engram_quantization" for k, _, _ in fp8_entries)
    nvfp4_entries = DeepSeek41Parameters(engram_quantization="nvfp4").manifest_parameters(ctx)
    assert ("engram_quantization", ParameterScope.TARGET_WEIGHT, "nvfp4") in nvfp4_entries

    with pytest.raises(ValueError, match="engram_quantization"):
        DeepSeek41Parameters(engram_quantization="int2")

    sm103_multi_ctx = ParameterContext(
        gpus=(
            SimpleNamespace(index=0, capability=(10, 3), free_bytes=200 << 30),
            SimpleNamespace(index=1, capability=(10, 3), free_bytes=200 << 30),
        )
    )
    with pytest.raises(UsageError, match="SM103"):
        DeepSeek41Parameters(engram_quantization="nvfp4").validate(sm103_multi_ctx)

    sm103_probe_ctx = ParameterContext(
        gpus=(SimpleNamespace(index=0, capability=(10, 3), free_bytes=200 << 30),)
    )
    # Single-GPU SM103 probe is disqualified via adjust_headroom_bytes (preserving mixed hosts)
    # and rejected on homogeneous SM103 hosts in filter_world_sizes.
    DeepSeek41Parameters(engram_quantization="nvfp4").validate(sm103_probe_ctx)
    assert (
        DeepSeek41Parameters(engram_quantization="nvfp4").adjust_headroom_bytes(0, sm103_probe_ctx)
        > 200 << 30
    )
    with pytest.raises(UsageError, match="SM103"):
        DeepSeek41Parameters(engram_quantization="nvfp4").filter_world_sizes((1, 2), sm103_probe_ctx)

    sm121_ctx = ParameterContext(gpus=(SimpleNamespace(capability=(12, 1)),))
    DeepSeek41Parameters(engram_quantization="nvfp4").validate(sm121_ctx)


@pytest.mark.parametrize("world_size,lcm_shards", [(1, None), (2, 2), (2, 4), (3, None)])
def test_tables_export_metadata_and_resident_catalog_nvfp4_and_cleanup(
    tmp_path: Path, world_size: int, lcm_shards: int | None
):
    # Build tiny synthetic geometry with 24 heads per layer (2 layers: 1 and 14).
    layer_ids = (1, 14)
    primes_per_layer = tuple(tuple(3 + (i % 5) for i in range(24)) for _ in layer_ids)
    offsets_per_layer = []
    num_embeddings = []
    for primes in primes_per_layer:
        cur = 0
        offs = []
        for p in primes:
            offs.append(cur)
            cur += p
        offsets_per_layer.append(tuple(offs))
        num_embeddings.append(cur)
    geometry = SimpleNamespace(
        layer_ids=layer_ids,
        num_embeddings=tuple(num_embeddings),
        offsets=tuple(offsets_per_layer),
        primes=primes_per_layer,
        multipliers=tuple(tuple(11 + i for i in range(24)) for _ in layer_ids),
        compressed_vocab_size=4,
    )

    tempdir_path = tmp_path / f"td_{world_size}_{lcm_shards}"
    tempdir_path.mkdir()

    class _FakeTempDir:
        def __init__(self, path: Path):
            self.name = str(path)
            self.cleaned = False

        def cleanup(self):
            self.cleaned = True

    td = _FakeTempDir(tempdir_path)
    sources = {}
    inputs = {}
    mailboxes = {}
    row_mapping = {}
    staged_heads = 24 // world_size if world_size > 1 else 24
    timings = SimpleNamespace(buffers=lambda: {})
    for ordinal, layer in enumerate(layer_ids):
        rows = num_embeddings[ordinal]
        w_path = tempdir_path / f"l{layer}.w"
        s_path = tempdir_path / f"l{layer}.s"
        w_path.write_bytes(bytes(rows * ENGRAM_NVFP4_WEIGHT_BYTES))
        s_path.write_bytes(bytes(rows * ENGRAM_NVFP4_SCALE_BYTES))
        sources[layer] = (
            FileSource(w_path, 0, rows * ENGRAM_NVFP4_WEIGHT_BYTES),
            FileSource(s_path, 0, rows * ENGRAM_NVFP4_SCALE_BYTES),
        )
        part = EmbeddingHeadPartition.for_rank(offsets_per_layer[ordinal], rows, 0, world_size, lcm_shards=lcm_shards)
        row_mapping[layer] = torch.tensor(part.row_mapping, dtype=torch.int64)
        inputs[layer] = EngramInputs(
            torch.zeros((4 * staged_heads, ENGRAM_NVFP4_WEIGHT_BYTES), dtype=torch.uint8),
            torch.zeros((4 * staged_heads, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.uint8),
            torch.full((4, staged_heads), -1, dtype=torch.int64),
            SimpleNamespace(cuda_event=1),
            timings,
            ordinal,
        )
        mailboxes[layer] = SimpleNamespace(device_view=torch.zeros(4 * staged_heads + 1, dtype=torch.int64))

    tables = Tables(
        geometry=geometry,
        token_map=(0, 1, 2, 3),
        sources=sources,
        inputs=inputs,
        mailboxes=mailboxes,
        sequence=torch.zeros(1, dtype=torch.int64),
        shard=TensorParallelShard(0, world_size),
        row_mapping=row_mapping,
        columns=torch.arange(staged_heads * 256, dtype=torch.int64),
        lcm_shards=lcm_shards,
        encoding=ENGRAM_NVFP4_ENCODING,
        global_scale=ENGRAM_NVFP4_GLOBAL_SCALE,
        _tempdir=td,
    )
    assert tables.is_nvfp4
    assert tables.row_bytes == ENGRAM_NVFP4_ROW_BYTES == 144

    meta = tables.export_metadata()
    assert len(meta["tables"]) == 2
    for ordinal, tbl in enumerate(meta["tables"]):
        assert tbl["encoding"] == ENGRAM_NVFP4_ENCODING
        assert tbl["scale_block"] == ENGRAM_NVFP4_SCALE_BLOCK == 16
        assert tbl["embedding_width"] == 256
        assert tbl["global_scale"] == pytest.approx(ENGRAM_NVFP4_GLOBAL_SCALE)
        if world_size == 1 and lcm_shards is None:
            assert sum(seg["nbytes"] for seg in tbl["weights"]) == num_embeddings[ordinal] * 128
            assert sum(seg["nbytes"] for seg in tbl["scales"]) == num_embeddings[ordinal] * 16
        else:
            shards = tbl["shards"]
            assert sum(s["rows"] for s in shards) == num_embeddings[ordinal]
            assert sum(seg["nbytes"] for s in shards for seg in s["weights"]) == num_embeddings[ordinal] * 128
            assert sum(seg["nbytes"] for s in shards for seg in s["scales"]) == num_embeddings[ordinal] * 16

    cat = tables.resident_catalog()
    for tbl in cat["tables"]:
        assert [plane["row_bytes"] for plane in tbl["planes"]] == [128, 16]

    tables.close()
    assert td.cleaned
    # Repeated close is idempotent.
    tables.close()


def test_nvfp4_engram_custom_ops_trace_under_fake_tensor_mode():
    graphs = []

    def backend(module, examples):
        graphs.append(module)
        return module.forward

    with FakeTensorMode():
        src = torch.empty((4, 16), dtype=torch.bfloat16)
        w = torch.empty((4 * 12, 128), dtype=torch.uint8)
        s = torch.empty((4 * 12, 16), dtype=torch.uint8)
        h = torch.empty((4, 12), dtype=torch.int64)
        cnt = torch.empty((1,), dtype=torch.int32)
        out = torch.empty((4, 12 * 256), dtype=torch.bfloat16)
        ts = torch.empty((2, 2), dtype=torch.int64)
        frame = torch.empty((1,), dtype=torch.int32)
        bi = torch.empty((1,), dtype=torch.int32)
        bo = torch.empty((1,), dtype=torch.int32)
        out_a2a = torch.empty((2, 2, 12 * 256), dtype=torch.bfloat16)

        def fn(src_t, w_t, s_t, h_t, cnt_t, out_t, ts_t, fr_t, bi_t, bo_t, a2a_t):
            _lookup_nvfp4(src_t, w_t, s_t, h_t, cnt_t, out_t, ts_t, fr_t, bi_t, bo_t, 0, -1, 1000, 0, 0.03125)
            engram_lookup_a2a_chunk_nvfp4(
                src_t, w_t, s_t, h_t, cnt_t, cnt_t, a2a_t,
                0, 2, 2, 4, 2, 12, 12, 1000, False, 0.03125,
            )
            return out_t, a2a_t

        compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
        o1, o2 = compiled(src, w, s, h, cnt, out, ts, frame, bi, bo, out_a2a)
        assert o1.shape == (4, 12 * 256)
        assert o2.shape == (2, 2, 12 * 256)
    assert len(graphs) == 1
    targets = {node.target for node in graphs[0].graph.nodes}
    assert torch.ops.flare.staged_engram_nvfp4.default in targets
    assert torch.ops.flare.engram_lookup_a2a_chunk_nvfp4.default in targets


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("heads", [12, 24])
def test_nvfp4_compact_lookup_triton_and_cuda_graph_parity_cuda(heads: int):
    dev = torch.device("cuda:0")
    tokens = 16
    table_rows = 1000
    w_fp8, s_fp8, _ = _make_synthetic_fp8_engram(tokens * heads, seed=100 + heads)
    qw_cpu, qs_cpu = quantize_fp8_engram_chunk_to_nvfp4(w_fp8, s_fp8)

    hashes_cpu = torch.randint(0, table_rows, (tokens, heads), dtype=torch.int64)
    # Include negative and out-of-range hash rows to verify inactive masking.
    hashes_cpu[0, 0] = -1
    hashes_cpu[2, heads - 1] = table_rows + 5
    count_cpu = torch.tensor([11], dtype=torch.int32)

    ref = torch.full((tokens, heads * 256), float("nan"), dtype=torch.bfloat16)
    _lookup_nvfp4_cpu(qw_cpu, qs_cpu, hashes_cpu, count_cpu, ref, table_rows, ENGRAM_NVFP4_GLOBAL_SCALE)

    qw = qw_cpu.to(dev)
    qs = qs_cpu.to(dev)
    hashes = hashes_cpu.to(dev)
    count = count_cpu.to(dev)
    out = torch.full((tokens, heads * 256), float("nan"), dtype=torch.bfloat16, device=dev)
    src = torch.zeros(1, dtype=torch.bfloat16, device=dev)
    ts = torch.zeros((2, 2), dtype=torch.int64, device=dev)
    frame = torch.zeros(1, dtype=torch.int32, device=dev)
    bi = torch.zeros(1, dtype=torch.int32, device=dev)
    bo = torch.zeros(1, dtype=torch.int32, device=dev)

    ready_ev = torch.cuda.Event(external=True)
    ready_ev.record(torch.cuda.current_stream(dev))
    ev_handle = int(ready_ev.cuda_event)
    _lookup_nvfp4(src, qw, qs, hashes, count, out, ts, frame, bi, bo, 0, -1, table_rows, ev_handle, ENGRAM_NVFP4_GLOBAL_SCALE)
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), ref)

    # CUDAGraph capture & replay parity
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _lookup_nvfp4(
            src, qw, qs, hashes, count, out, ts, frame, bi, bo, 0, -1, table_rows, ev_handle, ENGRAM_NVFP4_GLOBAL_SCALE
        )
    out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), ref)


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    "world,local_heads,staged_heads,chunk_rows,shard_rows,half_tokens,r_splits",
    [
        (2, 12, 12, 3, 4, 8, (0, 0, 0)),
        (3, 8, 8, 3, 4, 10, (4, 3, 3)),
    ],
)
def test_nvfp4_a2a_chunk_triton_and_cuda_graph_parity_cuda(
    world: int,
    local_heads: int,
    staged_heads: int,
    chunk_rows: int,
    shard_rows: int,
    half_tokens: int,
    r_splits: tuple[int, int, int],
):
    dev = torch.device("cuda:0")
    tokens = half_tokens * 2
    table_rows = 500
    w_fp8, s_fp8, _ = _make_synthetic_fp8_engram(tokens * staged_heads, seed=300 + world)
    qw_cpu, qs_cpu = quantize_fp8_engram_chunk_to_nvfp4(w_fp8, s_fp8)
    hashes_cpu = torch.randint(0, table_rows, (tokens, staged_heads), dtype=torch.int64)
    hashes_cpu[1, 0] = -1
    hashes_cpu[3, staged_heads - 1] = table_rows + 1
    count_cpu = torch.tensor([tokens - 2], dtype=torch.int32)
    rank_cpu = torch.tensor([0], dtype=torch.int32)

    ref = torch.full((world, chunk_rows, local_heads * 256), float("nan"), dtype=torch.bfloat16)
    _lookup_a2a_chunk_nvfp4_cpu(
        qw_cpu, qs_cpu, hashes_cpu, count_cpu, rank_cpu, ref,
        begin=1, chunk_rows=chunk_rows, shard_rows=shard_rows, half_tokens=half_tokens,
        world=world, local_heads=local_heads, staged_heads=staged_heads, table_rows=table_rows,
        strided_rank=False, global_scale=ENGRAM_NVFP4_GLOBAL_SCALE,
        rank_splits=r_splits if r_splits[0] > 0 else None,
    )

    qw, qs, hashes, count, rank_t = (
        qw_cpu.to(dev), qs_cpu.to(dev), hashes_cpu.to(dev), count_cpu.to(dev), rank_cpu.to(dev)
    )
    out = torch.full((world, chunk_rows, local_heads * 256), float("nan"), dtype=torch.bfloat16, device=dev)
    run_lookup_a2a_chunk_nvfp4(
        qw, qs, hashes, count, rank_t, out,
        1, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows,
        False, ENGRAM_NVFP4_GLOBAL_SCALE, r_splits[0], r_splits[1], r_splits[2],
    )
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), ref)

    # CUDAGraph capture & replay parity
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_lookup_a2a_chunk_nvfp4(
            qw, qs, hashes, count, rank_t, out,
            1, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows,
            False, ENGRAM_NVFP4_GLOBAL_SCALE, r_splits[0], r_splits[1], r_splits[2],
        )
    out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), ref)


def test_tables_nvfp4_peer_rank_rejects_full_export_metadata_and_staged_sig_differs(tmp_path: Path):
    from hyperflare_recipes.recipes.deepseek41.staged import _engram_obj_sig

    layer_ids = (1,)
    primes = (tuple(3 + (i % 5) for i in range(24)),)
    cur = 0
    offs = []
    for pr in primes[0]:
        offs.append(cur)
        cur += pr
    geometry = SimpleNamespace(
        layer_ids=layer_ids,
        num_embeddings=(cur,),
        offsets=(tuple(offs),),
        primes=primes,
        multipliers=(tuple(11 + i for i in range(24)),),
        compressed_vocab_size=4,
    )
    w_path = tmp_path / "l1_r1.w"
    s_path = tmp_path / "l1_r1.s"
    w_path.write_bytes(bytes(10 * ENGRAM_NVFP4_WEIGHT_BYTES))
    s_path.write_bytes(bytes(10 * ENGRAM_NVFP4_SCALE_BYTES))
    part = EmbeddingHeadPartition.for_rank(tuple(offs), cur, 1, 2)
    timings = SimpleNamespace(
        buffers=lambda: {},
        timestamps=torch.zeros((2, 3), dtype=torch.int64),
        frame=torch.zeros(1, dtype=torch.int32),
    )
    inp = EngramInputs(
        torch.zeros((4 * 12, ENGRAM_NVFP4_WEIGHT_BYTES), dtype=torch.uint8),
        torch.zeros((4 * 12, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.uint8),
        torch.full((4, 12), -1, dtype=torch.int64),
        SimpleNamespace(cuda_event=1),
        timings,
        0,
    )
    tables_r1 = Tables(
        geometry=geometry,
        token_map=(0, 1, 2, 3),
        sources={1: (FileSource(w_path, 0, 10 * 128), FileSource(s_path, 0, 10 * 16))},
        inputs={1: inp},
        mailboxes={1: SimpleNamespace(device_view=torch.zeros(49, dtype=torch.int64))},
        sequence=torch.zeros(1, dtype=torch.int64),
        shard=TensorParallelShard(1, 2),
        row_mapping={1: torch.tensor(part.row_mapping, dtype=torch.int64)},
        columns=torch.arange(12 * 256, dtype=torch.int64),
        encoding=ENGRAM_NVFP4_ENCODING,
        global_scale=ENGRAM_NVFP4_GLOBAL_SCALE,
    )
    with pytest.raises(RuntimeError, match="rank 0"):
        tables_r1.export_metadata()

    lookup = PreparedNvfp4EngramLookup(
        inp,
        torch.zeros((4, 12 * 256), dtype=torch.bfloat16),
        torch.tensor([2], dtype=torch.int32),
        layer=1,
        geometry=geometry,
    )
    sess = SimpleNamespace()
    lookup.functional(session=sess)
    lookup.functional(session=sess)
    with pytest.raises(ValueError, match="explicit count"):
        lookup(torch.zeros((4, 16), dtype=torch.bfloat16))

    eng_nvfp4 = SimpleNamespace(lookup=lookup)
    eng_fp8 = SimpleNamespace(lookup=SimpleNamespace())
    assert _engram_obj_sig(eng_nvfp4) != _engram_obj_sig(eng_fp8)


def _write_synthetic_engram_checkpoint(root: Path, *, layer_ids=(1,), base_table_size=101, vocab_size=32):
    """Create a minimal synthetic checkpoint with tokenizer.json and FP8 Engram safetensors."""
    import json
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from b12x.sequence import engram as b12x_engram
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    vocab = {f"tok{i}": i for i in range(vocab_size)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="tok0"))
    tok.pre_tokenizer = Whitespace()
    tok_path = root / "tokenizer.json"
    tok.save(str(tok_path))
    fast_tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_path))
    token_map, compressed_size = b12x_engram.build_compressed_token_map(fast_tok)
    geometry = b12x_engram.build_geometry(
        layer_ids=layer_ids,
        base_table_size=base_table_size,
        compressed_vocab_size=compressed_size,
    )
    tensors = {}
    weight_map = {}
    shard_name = "model-00001-of-00001.safetensors"
    gen = torch.Generator(device="cpu").manual_seed(2026)
    for idx, layer in enumerate(layer_ids):
        rows = geometry.num_embeddings[idx]
        w_f32 = torch.randn((rows, 256), generator=gen, dtype=torch.float32) * 0.25
        # Quantize to FP8_E4M3_E8M0 matching DeepSeek V4.1 checkpoint layout.
        blocks = w_f32.reshape(rows, 8, 32)
        bmax = blocks.abs().amax(dim=-1).clamp(min=1e-6)
        exp = torch.ceil(torch.log2(bmax / 448.0)).clamp(min=-126, max=127).to(torch.int32)
        s_u8 = (exp + 127).to(torch.uint8)
        s_f32 = torch.pow(2.0, exp.to(torch.float32)).unsqueeze(-1)
        w_fp8 = (blocks / s_f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(rows, 256)
        w_key = f"layers.{layer}.engram.embed.weight"
        s_key = f"layers.{layer}.engram.embed.scale"
        tensors[w_key] = w_fp8
        tensors[s_key] = s_u8.view(torch.float8_e8m0fnu)
        weight_map[w_key] = shard_name
        weight_map[s_key] = shard_name
    save_file(tensors, str(root / shard_name))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    manifest = inspect_indexed_checkpoint(root)
    cfg = SimpleNamespace(
        text={
            "engram_compressed_vocab_size": compressed_size,
            "engram_layer_ids": list(layer_ids),
            "engram_vocab_size": base_table_size,
            "engram_num_embeddings": list(geometry.num_embeddings),
        }
    )
    return manifest, cfg, geometry, token_map, tensors


class _CpuHostAlloc:
    def __init__(self, shape, dtype):
        self.host_view = torch.zeros(shape, dtype=dtype)
        self.device_view = self.host_view


def test_dedupe_close_resources_handles_unhashable_tables_and_preserves_order(tmp_path):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _dedupe_close_resources
    from hyperflare_recipes.recipes.deepseek41.engram import Tables

    geometry = SimpleNamespace(
        layer_ids=(1,),
        num_embeddings=(8,),
        offsets=((0,) * 24,),
        primes=((1,) * 24,),
        multipliers=((11,) * 24,),
        compressed_vocab_size=4,
    )
    tables = Tables(
        geometry=geometry,
        token_map=(0, 1, 2, 3),
        sources={},
        inputs={},
        mailboxes={},
        sequence=torch.zeros(1, dtype=torch.int64),
        shard=TensorParallelShard(0, 1),
        row_mapping={},
        columns=torch.arange(256, dtype=torch.int64),
    )
    with pytest.raises(TypeError, match="unhashable"):
        hash(tables)
    other = object()
    deduped = _dedupe_close_resources((None, tables, other, tables, None, other))
    assert deduped == (tables, other)


def test_forward_namespace_separates_engram_quantization_and_preserves_fp8_default():
    from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace

    weights = SimpleNamespace(steering=None)
    assert build_forward_namespace(weights, None) == {}
    assert build_forward_namespace(weights, None, engram_quantization="fp8") == {}
    assert build_forward_namespace(weights, None, engram_quantization="nvfp4") == {
        "engram_quantization": "nvfp4"
    }


def test_quantize_fp32_engram_rejects_non_finite():
    rows_nan = torch.zeros((2, 256), dtype=torch.float32)
    rows_nan[1, 17] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp32_engram_chunk_to_nvfp4(rows_nan)

    rows_inf = torch.zeros((2, 256), dtype=torch.float32)
    rows_inf[0, 3] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp32_engram_chunk_to_nvfp4(rows_inf)


def test_nvfp4_lookup_and_supports_a2a_validate_dtype_and_global_scale():
    from hyperflare_recipes.recipes.deepseek41.engram import PreparedEngram

    geometry = SimpleNamespace(layer_ids=(1,), num_embeddings=(32,))
    timings = SimpleNamespace(
        timestamps=torch.zeros((2, 3), dtype=torch.int64),
        frame=torch.zeros(1, dtype=torch.int32),
    )
    base_inp = EngramInputs(
        torch.zeros((4 * 12, ENGRAM_NVFP4_WEIGHT_BYTES), dtype=torch.uint8),
        torch.zeros((4 * 12, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.uint8),
        torch.zeros((4, 12), dtype=torch.int64),
        SimpleNamespace(cuda_event=1),
        timings,
        0,
    )
    out = torch.zeros((4, 12 * 256), dtype=torch.bfloat16)
    count = torch.tensor([4], dtype=torch.int32)

    bad_w_inp = EngramInputs(
        torch.zeros((4 * 12, ENGRAM_NVFP4_WEIGHT_BYTES), dtype=torch.int8),
        base_inp.scales,
        base_inp.hashes,
        base_inp.ready,
        timings,
        0,
    )
    with pytest.raises(ValueError, match="uint8 weights"):
        PreparedNvfp4EngramLookup(bad_w_inp, out, count, layer=1, geometry=geometry)

    bad_s_inp = EngramInputs(
        base_inp.weights,
        torch.zeros((4 * 12, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.int8),
        base_inp.hashes,
        base_inp.ready,
        timings,
        0,
    )
    with pytest.raises(ValueError, match="uint8 scales"):
        PreparedNvfp4EngramLookup(bad_s_inp, out, count, layer=1, geometry=geometry)

    for bad_scale in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite positive global_scale"):
            PreparedNvfp4EngramLookup(base_inp, out, count, layer=1, geometry=geometry, global_scale=bad_scale)

    valid_lookup = PreparedNvfp4EngramLookup(base_inp, out, count, layer=1, geometry=geometry)
    eng = object.__new__(PreparedEngram)
    eng._split_mb_pool = True
    eng.use_all_to_all = True
    eng.direct_local = True
    eng.shard_rows = 2
    eng.half_tokens = 2
    eng.world_size = 2
    eng.lookup = valid_lookup
    assert eng.supports_a2a_chunk_lookup() is True

    valid_lookup.global_scale = 0.0
    assert eng.supports_a2a_chunk_lookup() is False
    valid_lookup.global_scale = ENGRAM_NVFP4_GLOBAL_SCALE
    valid_lookup.weights = valid_lookup.weights.to(torch.int8)
    assert eng.supports_a2a_chunk_lookup() is False


def test_nvfp4_capability_probe_fails_fast_in_validate_and_tables_prepare(tmp_path, monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import engram as ds41_engram

    from ignition.components.engram import EngramInputs

    manifest, cfg, _geom, _tmap, _tensors = _write_synthetic_engram_checkpoint(tmp_path)

    def _legacy_allocate(cls, tokens, device, *, timings, interval=0, world=None):
        raise AssertionError("should fail before calling allocate")

    monkeypatch.setattr(EngramInputs, "allocate", classmethod(_legacy_allocate))

    params = DeepSeek41Parameters(engram_quantization="nvfp4")
    ctx = ParameterContext(gpus=(SimpleNamespace(capability=(12, 1)),), world_size=2)
    with pytest.raises(UsageError, match="EngramInputs.allocate"):
        params.validate(ctx)

    with pytest.raises(RuntimeError, match="EngramInputs.allocate"):
        ds41_engram.Tables.prepare(
            manifest,
            cfg,
            tokens=4,
            device=torch.device("cpu"),
            sequence=torch.zeros(1, dtype=torch.int64),
            frame=torch.zeros(1, dtype=torch.int32),
            host_allocator=lambda _name, shape, dtype: _CpuHostAlloc(shape, dtype),
            engram_quantization="nvfp4",
            staging_dir=tmp_path,
        )


def test_sm103_reference_rejects_nvfp4_before_session_enter(tmp_path, monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds41_boot

    entered = {"count": 0}

    class _SentinelSession:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            entered["count"] += 1
            return self

    monkeypatch.setattr(ds41_boot, "RecordedPreparationSession", _SentinelSession)
    cfg = SimpleNamespace(
        sm103=SimpleNamespace(to_dict=lambda: {}, dynamic_mover=None),
        devices=(0,),
        context=4096,
        prefill_chunk_size=128,
        decode_tokens=16,
        request_capacity=4,
        draft_tokens=0,
        speculative_widths=(1,),
        packed_verification=False,
        page_tokens=128,
        engram_quantization="nvfp4",
        compile_workers=1,
        autotune_effort="off",
        tuning_replica=False,
        native_dense_activations=False,
        lock_gpu_clocks=False,
        headroom_bytes=0,
    )
    with pytest.raises(ValueError, match="SM103 reference"):
        ds41_boot._prepare_reference_rank(
            tmp_path,
            cfg,
            rank=0,
            group=None,
            progress=None,
            core_storage=SimpleNamespace(host_allocate=lambda *a, **k: None),
        )
    assert entered["count"] == 0


def test_tables_prepare_nvfp4_end_to_end_cpu_and_disk_precheck(tmp_path, monkeypatch):
    import shutil
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import engram as ds41_engram
    from hyperflare_recipes.recipes.deepseek41.engram import Tables

    manifest, cfg, geometry, _tmap, tensors = _write_synthetic_engram_checkpoint(tmp_path)
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()

    def _cpu_timings_allocate(frame, intervals, **_kw):
        return SimpleNamespace(
            buffers=lambda: {},
            timestamps=torch.zeros((2, intervals * 3), dtype=torch.int64),
            frame=frame,
        )

    alloc_calls = []

    def _cpu_inputs_allocate(tokens, device, *, timings, interval=0, heads=24, world=None, packed_fp4=False, scale_bytes=8):
        alloc_calls.append((tokens, heads, packed_fp4, scale_bytes))
        w_cols = ENGRAM_NVFP4_WEIGHT_BYTES if packed_fp4 else 256
        return EngramInputs(
            torch.zeros((tokens * heads, w_cols), dtype=torch.uint8),
            torch.zeros((tokens * heads, scale_bytes), dtype=torch.uint8),
            torch.full((tokens, heads), -1, dtype=torch.int64),
            SimpleNamespace(cuda_event=1),
            timings,
            interval,
        )

    monkeypatch.setattr(ds41_engram.ReadinessTimings, "allocate", staticmethod(_cpu_timings_allocate))
    monkeypatch.setattr(ds41_engram.EngramInputs, "allocate", staticmethod(_cpu_inputs_allocate))

    # 1. Verify disk_usage precheck fails fast when free space is below required bytes.
    orig_disk_usage = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(total=1024, used=1024, free=1024))
    with pytest.raises(RuntimeError, match="insufficient free space"):
        Tables.prepare(
            manifest,
            cfg,
            tokens=4,
            device=torch.device("cpu"),
            sequence=torch.zeros(1, dtype=torch.int64),
            frame=torch.zeros(1, dtype=torch.int32),
            host_allocator=lambda _name, shape, dtype: _CpuHostAlloc(shape, dtype),
            shard=TensorParallelShard(0, 2),
            engram_quantization="nvfp4",
            staging_dir=stage_dir,
        )
    monkeypatch.setattr(shutil, "disk_usage", orig_disk_usage)

    # 2. Rank 0 full export + resident catalog + export_metadata + close cleanup.
    t0 = Tables.prepare(
        manifest,
        cfg,
        tokens=4,
        device=torch.device("cpu"),
        sequence=torch.zeros(1, dtype=torch.int64),
        frame=torch.zeros(1, dtype=torch.int32),
        host_allocator=lambda _name, shape, dtype: _CpuHostAlloc(shape, dtype),
        shard=TensorParallelShard(0, 2),
        engram_quantization="nvfp4",
        staging_dir=stage_dir,
    )
    try:
        assert t0.is_nvfp4
        assert t0.encoding == ENGRAM_NVFP4_ENCODING
        assert t0.row_bytes == ENGRAM_NVFP4_ROW_BYTES
        assert t0.inputs[1].weights.shape == (4 * 12, ENGRAM_NVFP4_WEIGHT_BYTES)
        assert t0.inputs[1].scales.shape == (4 * 12, ENGRAM_NVFP4_SCALE_BYTES)
        assert alloc_calls[-1] == (4, 12, True, ENGRAM_NVFP4_SCALE_BYTES)
        cat0 = t0.resident_catalog()
        meta0 = t0.export_metadata()
        assert [plane["row_bytes"] for plane in cat0["tables"][0]["planes"]] == [
            ENGRAM_NVFP4_WEIGHT_BYTES,
            ENGRAM_NVFP4_SCALE_BYTES,
        ]
        meta_tbl0 = meta0["tables"][0]
        assert meta_tbl0["encoding"] == ENGRAM_NVFP4_ENCODING
        assert meta_tbl0["global_scale"] == pytest.approx(ENGRAM_NVFP4_GLOBAL_SCALE)
        assert meta_tbl0["scale_block"] == ENGRAM_NVFP4_SCALE_BLOCK
        temp_path_0 = t0.sources[1][0].path
        assert temp_path_0.is_file()
        assert temp_path_0.stat().st_size == geometry.num_embeddings[0] * ENGRAM_NVFP4_WEIGHT_BYTES
    finally:
        t0.close()
    assert not temp_path_0.exists()
    t0.close()  # idempotent

    # 3. Rank 1 peer compact spans + resident catalog + export_metadata fail-closed + close cleanup.
    t1 = Tables.prepare(
        manifest,
        cfg,
        tokens=4,
        device=torch.device("cpu"),
        sequence=torch.zeros(1, dtype=torch.int64),
        frame=torch.zeros(1, dtype=torch.int32),
        host_allocator=lambda _name, shape, dtype: _CpuHostAlloc(shape, dtype),
        shard=TensorParallelShard(1, 2),
        engram_quantization="nvfp4",
        staging_dir=stage_dir,
    )
    try:
        cat1 = t1.resident_catalog()
        assert [plane["row_bytes"] for plane in cat1["tables"][0]["planes"]] == [
            ENGRAM_NVFP4_WEIGHT_BYTES,
            ENGRAM_NVFP4_SCALE_BYTES,
        ]
        with pytest.raises(RuntimeError, match="rank 0"):
            t1.export_metadata()
        temp_path_1 = t1.sources[1][0].path
        assert temp_path_1.is_file()
        assert temp_path_1.stat().st_size < geometry.num_embeddings[0] * ENGRAM_NVFP4_WEIGHT_BYTES
    finally:
        t1.close()
    assert not temp_path_1.exists()


def test_nvfp4_a2a_custom_ops_execute_cpu_and_decoder_dispatch(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import engram_nvfp4 as ds41_nvfp4
    from hyperflare_recipes.recipes.deepseek41.decoder import _engram_lookup_a2a_chunk_nvfp4_on_stream
    from hyperflare_recipes.recipes.deepseek41.engram_nvfp4 import (
        engram_lookup_a2a_chunk_nvfp4,
        engram_lookup_a2a_chunk_nvfp4_wait,
        engram_lookup_a2a_chunk_nvfp4_wait_on_stream,
    )

    wait_calls = []
    monkeypatch.setattr(
        ds41_nvfp4,
        "wait_for_readiness",
        lambda *args, **kwargs: wait_calls.append(len(args)),
    )

    world = 2
    tokens = 8
    local_heads = 12
    staged_heads = 12
    table_rows = 64
    shard_rows = 4
    half_tokens = 4
    gen = torch.Generator(device="cpu").manual_seed(91)
    raw = torch.randn((tokens * staged_heads, 256), generator=gen, dtype=torch.float32) * 0.5
    q_w, q_s = quantize_fp32_engram_chunk_to_nvfp4(raw)
    ref_rows = dequantize_nvfp4_rows_cpu(q_w, q_s).reshape(tokens, staged_heads, 256).to(torch.bfloat16)

    hashes = torch.randint(0, table_rows, (tokens, staged_heads), generator=gen, dtype=torch.int64)
    hashes[6:, :] = -1
    count = torch.tensor([6], dtype=torch.int32)
    source = torch.zeros((tokens, 16), dtype=torch.bfloat16)
    timings = torch.zeros((2, 3), dtype=torch.int64)
    frame = torch.zeros(1, dtype=torch.int32)
    b_in = torch.zeros(1, dtype=torch.int32)
    b_out = torch.zeros(1, dtype=torch.int32)

    expected = torch.zeros((world, shard_rows, local_heads * 256), dtype=torch.bfloat16)
    for r in range(world):
        for i in range(shard_rows):
            tok = r * half_tokens + i
            if tok < 6:
                expected[r, i] = ref_rows[tok].reshape(-1)

    for op_kind in ("wait", "wait_stream", "chunk", "decoder_on_stream"):
        out = torch.full((world, shard_rows, local_heads * 256), float("nan"), dtype=torch.bfloat16)
        if op_kind == "wait":
            engram_lookup_a2a_chunk_nvfp4_wait(
                source, q_w, q_s, hashes, count, count, out, timings, frame, b_in, b_out,
                0, -1, 0, 0, shard_rows, shard_rows, half_tokens, world, local_heads, staged_heads,
                table_rows, False, ENGRAM_NVFP4_GLOBAL_SCALE, 0, 0, 0,
            )
        elif op_kind == "wait_stream":
            engram_lookup_a2a_chunk_nvfp4_wait_on_stream(
                source, q_w, q_s, hashes, count, count, out, timings, frame, b_in, b_out,
                0, -1, 0, 0, shard_rows, shard_rows, half_tokens, world, local_heads, staged_heads,
                table_rows, False, 0, ENGRAM_NVFP4_GLOBAL_SCALE, 0, 0, 0, -1,
            )
        elif op_kind == "chunk":
            engram_lookup_a2a_chunk_nvfp4(
                source, q_w, q_s, hashes, count, count, out, 0, shard_rows, shard_rows, half_tokens,
                world, local_heads, staged_heads, table_rows, False, ENGRAM_NVFP4_GLOBAL_SCALE,
                0, 0, 0, -1, None,
            )
        else:
            _engram_lookup_a2a_chunk_nvfp4_on_stream(
                source, q_w, q_s, hashes, count, count, out, 0, shard_rows, shard_rows, half_tokens,
                world, local_heads, staged_heads, table_rows, False, 0, ENGRAM_NVFP4_GLOBAL_SCALE,
                0, 0, 0, -1, 0, -1,
            )
        torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)
    assert len(wait_calls) == 2


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_nvfp4_a2a_custom_ops_cuda_streams_and_events():
    from hyperflare_recipes.recipes.deepseek41.decoder import _engram_lookup_a2a_chunk_nvfp4_on_stream
    from hyperflare_recipes.recipes.deepseek41.engram import _EngramEventSlot
    from hyperflare_recipes.recipes.deepseek41.engram_nvfp4 import (
        engram_lookup_a2a_chunk_nvfp4,
        engram_lookup_a2a_chunk_nvfp4_wait_on_stream,
    )

    device = torch.device("cuda", 0)
    world = 2
    tokens = 8
    local_heads = 12
    staged_heads = 12
    table_rows = 64
    shard_rows = 4
    half_tokens = 4
    gen = torch.Generator(device="cpu").manual_seed(2027)
    raw = torch.randn((tokens * staged_heads, 256), generator=gen, dtype=torch.float32) * 0.5
    q_w, q_s = quantize_fp32_engram_chunk_to_nvfp4(raw)
    ref_rows = dequantize_nvfp4_rows_cpu(q_w, q_s).reshape(tokens, staged_heads, 256).to(torch.bfloat16)

    hashes = torch.randint(0, table_rows, (tokens, staged_heads), generator=gen, dtype=torch.int64)
    hashes[7:, :] = -1
    expected = torch.zeros((world, shard_rows, local_heads * 256), dtype=torch.bfloat16)
    for r in range(world):
        for i in range(shard_rows):
            tok = r * half_tokens + i
            if tok < 7:
                expected[r, i] = ref_rows[tok].reshape(-1)

    w_gpu = q_w.to(device)
    s_gpu = q_s.to(device)
    h_gpu = hashes.to(device)
    count = torch.tensor([7], dtype=torch.int32, device=device)
    source = torch.zeros((tokens, 16), dtype=torch.bfloat16, device=device)
    timings = torch.zeros((2, 3), dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    b_in = torch.zeros(1, dtype=torch.int32, device=device)
    b_out = torch.zeros(1, dtype=torch.int32, device=device)
    ready_ev = torch.cuda.Event(external=True)
    ready_ev.record(torch.cuda.current_stream(device))

    aux_stream = torch.cuda.Stream(device=device)
    sig_stream = torch.cuda.Stream(device=device)
    ev_slot = _EngramEventSlot()

    out_wait_stream = torch.full((world, shard_rows, local_heads * 256), float("nan"), dtype=torch.bfloat16, device=device)
    engram_lookup_a2a_chunk_nvfp4_wait_on_stream(
        source, w_gpu, s_gpu, h_gpu, count, count, out_wait_stream, timings, frame, b_in, b_out,
        0, -1, ready_ev.cuda_event, 0, shard_rows, shard_rows, half_tokens, world, local_heads,
        staged_heads, table_rows, False, aux_stream.cuda_stream, ENGRAM_NVFP4_GLOBAL_SCALE,
        0, 0, 0, ev_slot.handle,
    )
    out_chunk = torch.full((world, shard_rows, local_heads * 256), float("nan"), dtype=torch.bfloat16, device=device)
    engram_lookup_a2a_chunk_nvfp4(
        source, w_gpu, s_gpu, h_gpu, count, count, out_chunk, 0, shard_rows, shard_rows, half_tokens,
        world, local_heads, staged_heads, table_rows, False, ENGRAM_NVFP4_GLOBAL_SCALE,
        0, 0, 0, ev_slot.handle, None,
    )
    out_dec = torch.full((world, shard_rows, local_heads * 256), float("nan"), dtype=torch.bfloat16, device=device)
    _engram_lookup_a2a_chunk_nvfp4_on_stream(
        source, w_gpu, s_gpu, h_gpu, count, count, out_dec, 0, shard_rows, shard_rows, half_tokens,
        world, local_heads, staged_heads, table_rows, False, aux_stream.cuda_stream,
        ENGRAM_NVFP4_GLOBAL_SCALE, 0, 0, 0, -1, sig_stream.cuda_stream, 9001,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_wait_stream.cpu(), expected, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_chunk.cpu(), expected, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_dec.cpu(), expected, atol=0.0, rtol=0.0)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_nvfp4_tables_prepare_heliopause_embedding_tables_round_trip_cuda(tmp_path):
    """End-to-end SM121 CUDA test: Tables.prepare(nvfp4) -> flare_heliopause.EmbeddingTables -> GraphExecutor."""
    import time
    from contextlib import ExitStack
    import flare_heliopause
    from ignition.components.engram import publish_requests
    from ignition.preparation.storage_views import MappedHostAllocation
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.execution import GraphSignature, PreparedExecution
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.engram import Tables

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    manifest, cfg, geometry, _token_map, _tensors = _write_synthetic_engram_checkpoint(tmp_path)
    stage_dir = tmp_path / "stage_gpu"
    stage_dir.mkdir()

    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    host_allocs = []

    def host_allocator(_name, shape, dtype):
        alloc = MappedHostAllocation(shape, dtype, device)
        host_allocs.append(alloc)
        return alloc

    tables = Tables.prepare(
        manifest,
        cfg,
        tokens=4,
        device=device,
        sequence=sequence,
        frame=frame,
        host_allocator=host_allocator,
        shard=TensorParallelShard(0, 1),
        engram_quantization="nvfp4",
        staging_dir=stage_dir,
    )
    rows = geometry.num_embeddings[0]
    # Read quantized ground truth before sealing and closing tempdir.
    q_w_src, q_s_src = tables.sources[1]
    q_w_all = torch.frombuffer(bytearray(q_w_src.path.read_bytes()), dtype=torch.uint8).reshape(rows, 128)
    q_s_all = torch.frombuffer(bytearray(q_s_src.path.read_bytes()), dtype=torch.uint8).reshape(rows, 16)
    ref_table_bf16 = dequantize_nvfp4_rows_cpu(q_w_all, q_s_all).to(torch.bfloat16)

    inputs = tables.inputs[1]
    mailbox = tables.mailboxes[1]
    output = torch.empty((4, 24 * 256), dtype=torch.bfloat16, device=device)
    count = torch.full((1,), 4, dtype=torch.int32, device=device)
    source = torch.zeros(1, dtype=torch.int32, device=device)
    records = torch.zeros((2, 4, 32), dtype=torch.int64, device=device)
    worker = graph = None
    try:
        with PreparationSession(device=device, autotune=False, compile_workers=1) as session, ExitStack() as native:
            lookup = PreparedNvfp4EngramLookup(
                inputs,
                output,
                count,
                layer=1,
                geometry=geometry,
                global_scale=tables.global_scale,
            )

            def forward():
                source.add_(1)
                publish_requests(inputs.hashes, mailbox.device_view, sequence)
                lookup(source)
                records.zero_()
                records[:, 0, 0] = 1
                records[:, 0, 1].copy_(sequence[0].expand(2))
                records[:, 0, 4] = -1
                records[:, 0, 5] = 1
                records[:, 0, 12] = -1
                records[:, 0, 15] = 1
                records[:, 0, 16:] = -1

            compiled = compile_forward(forward)
            compiled()
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                compiled()

            catalog = tables.resident_catalog()
            buffers = dict(
                tables.buffers(),
                output=output,
                live_count=count,
                frame_index=frame,
                submission_sequence=sequence,
                completion_records=records,
            )
            buffers.pop("readiness_timestamps", None)
            execution = PreparedExecution(
                device=0,
                graphs={"decode": graph},
                buffers=buffers,
                signatures={"decode": GraphSignature("decode", 4, 1, ("engram_1_hashes", "live_count"))},
                max_active=4,
                resources=(tables, lookup, compiled, session),
                export_events=tables.events(),
            )
            manifest_exec = execution.manifest()
            # Seal NVFP4_E4M3_GLOBAL planes into stock Helios Rust EmbeddingTables, then delete temp files!
            resident = flare_heliopause.EmbeddingTables(catalog)
            tables.close()
            assert not q_w_src.path.exists()
            manifest_exec["engram"] = resident.bind(manifest_exec, execution.export_events)
            execution._resident_owner = resident
            torch.cuda.synchronize(device)

            worker = flare_heliopause.GraphExecutor(execution, manifest_exec)
            native.callback(worker.close)
            before = torch.cuda.memory_stats(device)
            for generation, live in enumerate((4, 2, 0, 4), 1):
                ids = (torch.arange(4 * 24).reshape(4, 24) * 19 + generation) % rows
                ids[live:] = -1
                output.fill_(float("nan"))
                torch.cuda.synchronize(device)
                fence = worker.submit(
                    0,
                    [
                        ("engram_1_hashes", 0, ids.numpy().tobytes()),
                        ("live_count", 0, torch.tensor([live], dtype=torch.int32).numpy().tobytes()),
                    ],
                )
                completion = None
                deadline = time.monotonic() + 30.0
                while completion is None and time.monotonic() < deadline:
                    completion = worker.poll()
                    if completion is None:
                        time.sleep(0.001)
                assert completion is not None and completion.fence == fence
                expected = torch.zeros((4, 24, 256), dtype=torch.bfloat16)
                if live > 0:
                    expected[:live] = ref_table_bf16[ids[:live]]
                torch.testing.assert_close(output.cpu(), expected.flatten(1), rtol=0.0, atol=0.0)
            after = torch.cuda.memory_stats(device)
            for key in (
                "allocation.all.allocated",
                "allocation.all.freed",
                "segment.all.allocated",
                "segment.all.freed",
            ):
                assert before[key] == after[key]
            worker.close()
            assert worker.drained
            worker = None
    finally:
        if worker is not None:
            worker.close()
        if graph is not None:
            graph.reset()
        tables.close()
        for alloc in host_allocs:
            alloc.close()


def test_quantize_fp8_engram_spans_fdatasyncs_and_evicts_integrated_page_cache(
    tmp_path: Path, monkeypatch
):
    from hyperflare_recipes.recipes.deepseek41 import engram_nvfp4, trellismx

    rows = 64
    w_in_path = tmp_path / "w.bin"
    s_in_path = tmp_path / "s.bin"
    w_in_path.write_bytes(bytes(rows * engram_nvfp4.ENGRAM_NVFP4_WIDTH))
    s_in_path.write_bytes(bytes([127] * (rows * 8)))

    synced_fds: list[int] = []
    fadvise_calls: list[tuple[int, int, int]] = []
    released_paths: list[tuple[Path, ...]] = []

    monkeypatch.setattr(trellismx, "_should_release_page_cache", lambda _dev=None: True)
    monkeypatch.setattr(
        trellismx,
        "release_integrated_page_cache",
        lambda paths, *, device=None: released_paths.append(tuple(paths)),
    )
    monkeypatch.setattr(engram_nvfp4, "_sync_fd", lambda fd: synced_fds.append(fd))
    monkeypatch.setattr(
        engram_nvfp4,
        "_drop_file_range",
        lambda fd, off, length: fadvise_calls.append((fd, off, length)),
    )

    out_w = tmp_path / "out_w.bin"
    out_s = tmp_path / "out_s.bin"
    engram_nvfp4.quantize_fp8_engram_spans_to_nvfp4(
        FileSource(w_in_path, 0, rows * engram_nvfp4.ENGRAM_NVFP4_WIDTH),
        FileSource(s_in_path, 0, rows * 8),
        spans=((0, rows),),
        out_weight_path=out_w,
        out_scale_path=out_s,
        device="cpu",
        chunk_rows=16,
        evict_interval_bytes=16 * ENGRAM_NVFP4_ROW_BYTES,
    )
    # 4 chunks of 16 rows -> 4 periodic sync pairs (8) + final sync pair (2) = 10 fdatasync calls
    assert len(synced_fds) >= 10
    # Each periodic eviction drops 4 fds (out_w, out_s, in_w, in_s)
    assert len(fadvise_calls) >= 16
    assert released_paths == [(w_in_path, s_in_path, out_w, out_s)]


def test_sync_fd_propagates_writeback_errors_and_cleans_up_tempdir(
    tmp_path: Path, monkeypatch
):
    """Blocker 1: periodic and final fdatasync/fsync OSErrors must propagate and clean up staging."""
    import errno
    import os

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import engram as engram_mod
    from hyperflare_recipes.recipes.deepseek41 import engram_nvfp4
    from hyperflare_recipes.recipes.deepseek41 import trellismx
    from ignition.preparation.runtime_core import FileSource

    assert engram_nvfp4._MSE_SCALE_FACTORS == (0.78, 0.84, 0.90, 0.96, 1.00, 1.06, 1.12)

    rows = 32
    w_in = tmp_path / "w_in.bin"
    s_in = tmp_path / "s_in.bin"
    w_in.write_bytes(bytes([0x38] * (rows * engram_nvfp4.ENGRAM_NVFP4_WIDTH)))
    s_in.write_bytes(bytes([127] * (rows * 8)))

    monkeypatch.setattr(trellismx, "_should_release_page_cache", lambda _dev=None: True)
    monkeypatch.setattr(
        trellismx, "release_integrated_page_cache", lambda _paths, *, device=None: None
    )
    monkeypatch.setattr(engram_nvfp4, "_drop_file_range", lambda _fd, _o, _l: None)

    sync_attr = "fdatasync" if hasattr(os, "fdatasync") else "fsync"

    # (a) Periodic sync error must propagate immediately without returning FileSources
    def fail_on_first_sync(_fd: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, sync_attr, fail_on_first_sync)
    with pytest.raises(OSError) as exc_info:
        engram_nvfp4.quantize_fp8_engram_spans_to_nvfp4(
            FileSource(w_in, 0, rows * engram_nvfp4.ENGRAM_NVFP4_WIDTH),
            FileSource(s_in, 0, rows * 8),
            spans=((0, rows),),
            out_weight_path=tmp_path / "out_w_periodic.bin",
            out_scale_path=tmp_path / "out_s_periodic.bin",
            device="cpu",
            chunk_rows=16,
            evict_interval_bytes=16 * engram_nvfp4.ENGRAM_NVFP4_ROW_BYTES,
        )
    assert exc_info.value.errno == errno.ENOSPC

    # (b) Final sync error (after loop completes) must propagate through Tables.prepare and delete tempdir
    (tmp_path / "ckpt").mkdir(exist_ok=True)
    manifest, cfg, _geom, _tmap, _tensors = _write_synthetic_engram_checkpoint(tmp_path / "ckpt")
    stage_root = tmp_path / "stage_sync_fail"
    stage_root.mkdir()
    monkeypatch.setattr(engram_mod, "_is_ram_backed_filesystem", lambda _p: False)
    monkeypatch.setattr(
        engram_mod.ReadinessTimings,
        "allocate",
        lambda frame, intervals, **_kw: SimpleNamespace(
            buffers=lambda: {},
            timestamps=torch.zeros((2, intervals * 3), dtype=torch.int64),
            frame=frame,
        ),
    )

    sync_calls = [0]

    def fail_on_final_sync(_fd: int) -> None:
        sync_calls[0] += 1
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, sync_attr, fail_on_final_sync)
    with pytest.raises(OSError) as exc_io:
        engram_mod.Tables.prepare(
            manifest,
            cfg,
            tokens=4,
            device=torch.device("cpu"),
            sequence=torch.zeros(1, dtype=torch.int64),
            frame=torch.zeros(1, dtype=torch.int32),
            host_allocator=None,
            shard=TensorParallelShard(0, 1),
            engram_quantization="nvfp4",
            staging_dir=stage_root,
        )
    assert exc_io.value.errno == errno.EIO
    assert sync_calls[0] >= 1
    assert list(stage_root.iterdir()) == [], "staging tempdir leaked after sync OSError"


def test_disjoint_input_spans_evict_unreadvised_tail_at_span_boundary(
    tmp_path: Path, monkeypatch
):
    """Should-Fix 2: two disjoint spans crossing the eviction threshold only in combination must both evict input ranges."""
    import os

    from hyperflare_recipes.recipes.deepseek41 import engram_nvfp4
    from hyperflare_recipes.recipes.deepseek41 import trellismx
    from ignition.preparation.runtime_core import FileSource

    rows = 300
    w_in = tmp_path / "w_spans.bin"
    s_in = tmp_path / "s_spans.bin"
    w_in.write_bytes(bytes([0x38] * (rows * engram_nvfp4.ENGRAM_NVFP4_WIDTH)))
    s_in.write_bytes(bytes([127] * (rows * 8)))

    fadvise_calls: list[tuple[int, int, int]] = []
    monkeypatch.setattr(trellismx, "_should_release_page_cache", lambda _dev=None: True)
    monkeypatch.setattr(
        trellismx, "release_integrated_page_cache", lambda _paths, *, device=None: None
    )
    sync_attr = "fdatasync" if hasattr(os, "fdatasync") else "fsync"
    monkeypatch.setattr(os, sync_attr, lambda _fd: None)
    monkeypatch.setattr(
        engram_nvfp4,
        "_drop_file_range",
        lambda fd, off, length: fadvise_calls.append((fd, off, length)),
    )

    # Span 1 = 64 rows (9,216 B < 12,000 B threshold); Span 2 = 64 rows (combined 18,432 B > 12,000 B)
    engram_nvfp4.quantize_fp8_engram_spans_to_nvfp4(
        FileSource(w_in, 0, rows * engram_nvfp4.ENGRAM_NVFP4_WIDTH),
        FileSource(s_in, 0, rows * 8),
        spans=((0, 64), (200, 264)),
        out_weight_path=tmp_path / "out_w_spans.bin",
        out_scale_path=tmp_path / "out_s_spans.bin",
        device="cpu",
        chunk_rows=64,
        evict_interval_bytes=12_000,
    )
    # Span 1 weight tail: (offset=0, length=64*256=16384); Span 2 weight: (offset=200*256=51200, length=16384)
    ranges = {(off, length) for _fd, off, length in fadvise_calls}
    assert (0, 64 * engram_nvfp4.ENGRAM_NVFP4_WIDTH) in ranges
    assert (0, 64 * 8) in ranges
    assert (200 * engram_nvfp4.ENGRAM_NVFP4_WIDTH, 64 * engram_nvfp4.ENGRAM_NVFP4_WIDTH) in ranges
    assert (200 * 8, 64 * 8) in ranges


def test_ram_backed_filesystem_decodes_octal_mount_escapes(tmp_path: Path, monkeypatch):
    """Should-Fix 1: /proc/mounts octal escapes like \040 (space) must be decoded without mocking the detector."""
    from hyperflare_recipes.recipes.deepseek41 import engram as engram_mod

    fake_mounts = tmp_path / "mounts"
    space_dir = tmp_path / "fast scratch" / "nested"
    disk_dir = tmp_path / "disk_vol" / "nested"
    space_dir.mkdir(parents=True)
    disk_dir.mkdir(parents=True)
    escaped_mount = str((tmp_path / "fast scratch").resolve()).replace(" ", r"\040")
    disk_mount = str((tmp_path / "disk_vol").resolve())
    fake_mounts.write_text(
        f"ext4 / ext4 rw 0 0\n"
        f"tmpfs {escaped_mount} tmpfs rw,nosuid,nodev 0 0\n"
        f"/dev/nvme0n1 {disk_mount} ext4 rw 0 0\n",
        encoding="utf-8",
    )

    real_path_cls = engram_mod.Path

    def fake_path(arg, *rest):
        if arg == "/proc/mounts" and not rest:
            return real_path_cls(fake_mounts)
        return real_path_cls(arg, *rest)

    monkeypatch.setattr(engram_mod, "Path", fake_path)
    assert engram_mod._is_ram_backed_filesystem(space_dir) is True
    assert engram_mod._is_ram_backed_filesystem(disk_dir) is False


def test_tables_prepare_staggered_tp2_peer_only_host_and_barrier_check(
    tmp_path: Path, monkeypatch
):
    """Blocker 2: exact participating rank IDs, staggered TP2 start, peer-only host, and coordinated pre-write check."""
    from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import engram as engram_mod
    from hyperflare_recipes.recipes.deepseek41.engram_nvfp4 import ENGRAM_NVFP4_ROW_BYTES

    (tmp_path / "ckpt").mkdir(exist_ok=True)
    manifest, cfg, geom, _tmap, _tensors = _write_synthetic_engram_checkpoint(tmp_path / "ckpt")
    seq = torch.zeros(1, dtype=torch.int64)
    frm = torch.zeros(1, dtype=torch.int32)

    monkeypatch.setattr(engram_mod, "_is_ram_backed_filesystem", lambda _p: False)
    monkeypatch.setattr(
        engram_mod.ReadinessTimings,
        "allocate",
        lambda frame, intervals, **_kw: SimpleNamespace(
            buffers=lambda: {},
            timestamps=torch.zeros((2, intervals * 3), dtype=torch.int64),
            frame=frame,
        ),
    )
    monkeypatch.setattr(
        engram_mod.EngramInputs,
        "allocate",
        lambda *a, heads=24, packed_fp4=False, scale_bytes=8, **kw: SimpleNamespace(
            buffers=lambda: {}
        ),
    )

    full_rows = sum(int(r) for r in geom.num_embeddings)
    margin = 64 << 20

    def rows_for(rank_id: int, world: int) -> int:
        if rank_id == 0:
            return full_rows
        tot = 0
        for idx in range(len(geom.layer_ids)):
            p = EmbeddingHeadPartition.for_rank(geom.offsets[idx], geom.num_embeddings[idx], rank_id, world)
            tot += sum(e - s for s, e in p.source_rows)
        return tot

    # 1. Staggered TP2 start (no barrier): free space is BELOW full + peer + margin (rank 0 already wrote),
    #    but ABOVE rank 1's own output + margin -> rank 1 must SUCCEED rather than false-reject!
    tp2_peer_bytes = rows_for(1, 2) * ENGRAM_NVFP4_ROW_BYTES
    tp2_full_bytes = full_rows * ENGRAM_NVFP4_ROW_BYTES
    # Pick remaining free space strictly between (peer + margin) and (full + peer + margin)
    staggered_free = tp2_peer_bytes + margin + (tp2_full_bytes // 2)
    assert staggered_free < tp2_full_bytes + tp2_peer_bytes + margin

    monkeypatch.setattr(
        engram_mod.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=1 << 30, used=1 << 30, free=staggered_free),
    )
    t_staggered = engram_mod.Tables.prepare(
        manifest,
        cfg,
        tokens=4,
        device=torch.device("cpu"),
        sequence=seq,
        frame=frm,
        host_allocator=lambda _n, shape, dtype: SimpleNamespace(host_view=torch.zeros(shape, dtype=dtype), device_view=torch.zeros(shape, dtype=dtype)),
        shard=TensorParallelShard(1, 2),
        engram_quantization="nvfp4",
        staging_dir=tmp_path,
        same_host_rank_ids=(0, 1),
    )
    t_staggered.close()

    # 2. Peer-only host on TP4 (ranks (2, 3) share host, rank 0 is on another host):
    #    free space fits rank2 + rank3 + margin, but is strictly smaller than full + rank2 + margin.
    tp4_r2 = rows_for(2, 4) * ENGRAM_NVFP4_ROW_BYTES
    tp4_r3 = rows_for(3, 4) * ENGRAM_NVFP4_ROW_BYTES
    peer_host_free = tp4_r2 + tp4_r3 + margin + 4096
    assert peer_host_free < tp2_full_bytes + tp4_r2 + margin

    barrier_hits = [0]
    monkeypatch.setattr(
        engram_mod.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=1 << 30, used=1 << 30, free=peer_host_free),
    )
    t_peer = engram_mod.Tables.prepare(
        manifest,
        cfg,
        tokens=4,
        device=torch.device("cpu"),
        sequence=seq,
        frame=frm,
        host_allocator=lambda _n, shape, dtype: SimpleNamespace(host_view=torch.zeros(shape, dtype=dtype), device_view=torch.zeros(shape, dtype=dtype)),
        shard=TensorParallelShard(2, 4),
        engram_quantization="nvfp4",
        staging_dir=tmp_path,
        same_host_rank_ids=(2, 3),
        staging_barrier=lambda: barrier_hits.__setitem__(0, barrier_hits[0] + 1),
    )
    t_peer.close()
    assert barrier_hits[0] == 2

    # 3. Undersized volume with staging_barrier rejects BEFORE writing any staging files
    undersized_free = tp4_r2 + tp4_r3 + margin - 1
    stage_fail = tmp_path / "stage_under"
    stage_fail.mkdir()
    monkeypatch.setattr(
        engram_mod.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=1 << 30, used=1 << 30, free=undersized_free),
    )
    fail_barriers: list[int] = []
    with pytest.raises(RuntimeError, match=r"for same-host ranks \(2, 3\)"):
        engram_mod.Tables.prepare(
            manifest,
            cfg,
            tokens=4,
            device=torch.device("cpu"),
            sequence=seq,
            frame=frm,
            host_allocator=lambda _n, shape, dtype: SimpleNamespace(host_view=torch.zeros(shape, dtype=dtype), device_view=torch.zeros(shape, dtype=dtype)),
            shard=TensorParallelShard(2, 4),
            engram_quantization="nvfp4",
            staging_dir=stage_fail,
            same_host_rank_ids=(2, 3),
            staging_barrier=lambda: fail_barriers.append(len(fail_barriers) + 1),
        )
    # Both pre- and post-check barriers must complete before raising so peers never deadlock.
    assert fail_barriers == [1, 2]
    assert list(stage_fail.iterdir()) == []


def test_prepared_engram_nvfp4_lookup_only_and_a2a_chunk_dispatch(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import engram as engram_mod
    from hyperflare_recipes.recipes.deepseek41.engram_nvfp4 import PreparedNvfp4EngramLookup

    calls: list[tuple[str, float]] = []
    monkeypatch.setattr(
        engram_mod,
        "_lookup_nvfp4",
        lambda *args: calls.append(("wait", float(args[14]))),
    )
    monkeypatch.setattr(
        engram_mod,
        "engram_lookup_a2a_chunk_nvfp4",
        lambda *args: calls.append(("a2a", float(args[16]))),
    )
    monkeypatch.setattr(
        engram_mod,
        "engram_lookup_a2a_chunk_nvfp4_wait",
        lambda *args: calls.append(("a2a_wait", float(args[23]))),
    )
    monkeypatch.setattr(
        engram_mod,
        "engram_lookup_a2a_chunk_nvfp4_wait_on_stream",
        lambda *args: calls.append(("a2a_wait_stream", float(args[24]))),
    )

    fake_wait = SimpleNamespace(
        timings=SimpleNamespace(timestamps=torch.zeros(2), frame=torch.zeros(1, dtype=torch.int32)),
        interval=0,
        handle=7,
        operands=lambda _src: (torch.zeros(1), torch.zeros(1)),
    )
    nvfp4_lookup = PreparedNvfp4EngramLookup.__new__(PreparedNvfp4EngramLookup)
    nvfp4_lookup.weights = torch.zeros((4 * 12, 128), dtype=torch.uint8)
    nvfp4_lookup.scales = torch.zeros((4 * 12, 16), dtype=torch.uint8)
    nvfp4_lookup.hashes = torch.zeros((4, 12), dtype=torch.int64)
    nvfp4_lookup.wait = fake_wait
    nvfp4_lookup.handle = 11
    nvfp4_lookup.table_rows = 8
    nvfp4_lookup.global_scale = 2.5
    pe = engram_mod.PreparedEngram.__new__(engram_mod.PreparedEngram)
    pe.lookup = nvfp4_lookup
    pe.compact_lookup = True
    pe.world_size = 2
    pe.local_heads = 12
    pe.staged_heads = 12
    pe.local_cols = 12 * 256
    pe.half_tokens = 2
    pe.is_asym_row_shard = False
    pe.a2a_shard_rows = 2
    pe.a2a_asym_rows = (0, 0, 0)
    pe.rank_tensor = torch.tensor([0], dtype=torch.int32)
    pe._lookup_ready_ev = SimpleNamespace(handle=3)

    anchor = torch.zeros(4, dtype=torch.int32)
    count = torch.tensor([4], dtype=torch.int32)
    local = torch.zeros((4, pe.local_cols), dtype=torch.bfloat16)
    pe._run_lookup_only(anchor, count, torch.zeros(1), torch.zeros(1), torch.zeros(1), local)
    meta = SimpleNamespace(live_counts=count)
    pe.lookup_local_a2a_chunk(anchor, meta, begin=0, end=2, wait_ready=False)
    pe.lookup_local_a2a_chunk(anchor, meta, begin=0, end=2, wait_ready=True, stream_handle=None)
    pe.lookup_local_a2a_chunk(anchor, meta, begin=0, end=2, wait_ready=True, stream_handle=99, record_ready_ev=True)
    assert calls == [
        ("wait", 2.5),
        ("a2a", 2.5),
        ("a2a_wait", 2.5),
        ("a2a_wait_stream", 2.5),
    ]


def test_tables_prepare_staging_barrier_completes_on_ramfs_and_disk_usage_errors(
    tmp_path: Path, monkeypatch
):
    """Both barriers must execute even when local tmpfs or disk_usage checks fail so peers never deadlock."""
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import engram as engram_mod

    (tmp_path / "ckpt").mkdir(exist_ok=True)
    manifest, cfg, _geom, _tmap, _tensors = _write_synthetic_engram_checkpoint(tmp_path / "ckpt")
    seq = torch.zeros(1, dtype=torch.int64)
    frm = torch.zeros(1, dtype=torch.int32)
    def alloc(_n, shape, dtype):
        return SimpleNamespace(
            host_view=torch.zeros(shape, dtype=dtype),
            device_view=torch.zeros(shape, dtype=dtype),
        )

    monkeypatch.setattr(
        engram_mod.ReadinessTimings,
        "allocate",
        lambda frame, intervals, **_kw: SimpleNamespace(
            buffers=lambda: {},
            timestamps=torch.zeros((2, intervals * 3), dtype=torch.int64),
            frame=frame,
        ),
    )
    monkeypatch.setattr(
        engram_mod.EngramInputs,
        "allocate",
        lambda *a, heads=24, packed_fp4=False, scale_bytes=8, **kw: SimpleNamespace(
            buffers=lambda: {}
        ),
    )

    # Case A: tmpfs on one host -> must STILL complete barrier #1 and barrier #2 before raising
    ram_barriers: list[int] = []
    monkeypatch.setattr(engram_mod, "_is_ram_backed_filesystem", lambda _p: True)
    with pytest.raises(RuntimeError, match="RAM-backed filesystem"):
        engram_mod.Tables.prepare(
            manifest,
            cfg,
            tokens=4,
            device=torch.device("cpu"),
            sequence=seq,
            frame=frm,
            host_allocator=alloc,
            shard=TensorParallelShard(1, 2),
            engram_quantization="nvfp4",
            staging_dir=tmp_path,
            same_host_rank_ids=(1,),
            staging_barrier=lambda: ram_barriers.append(len(ram_barriers) + 1),
        )
    assert ram_barriers == [1, 2]

    # Case B: shutil.disk_usage raises FileNotFoundError -> must STILL complete barrier #2 before raising
    du_barriers: list[int] = []
    monkeypatch.setattr(engram_mod, "_is_ram_backed_filesystem", lambda _p: False)

    def _boom(_p):
        raise FileNotFoundError("missing TMPDIR")

    monkeypatch.setattr(engram_mod.shutil, "disk_usage", _boom)
    with pytest.raises(FileNotFoundError, match="missing TMPDIR"):
        engram_mod.Tables.prepare(
            manifest,
            cfg,
            tokens=4,
            device=torch.device("cpu"),
            sequence=seq,
            frame=frm,
            host_allocator=alloc,
            shard=TensorParallelShard(0, 2),
            engram_quantization="nvfp4",
            staging_dir=tmp_path,
            same_host_rank_ids=(0,),
            staging_barrier=lambda: du_barriers.append(len(du_barriers) + 1),
        )
    assert du_barriers == [1, 2]


@pytest.mark.parametrize(
    ("world", "local_heads", "chunk_rows", "rank_splits"),
    [
        (3, 8, 2, None),       # TP=3 symmetric CONTIG_ALL_HEADS (total_rows=6, HAS_ROW_TAIL=True)
        (3, 8, 4, (5, 4, 3)),  # TP=3 asymmetric CONTIG_ALL_HEADS (total_rows=12, HAS_ASYM=True)
        (6, 4, 2, None),       # TP=6 symmetric CONTIG_ALL_HEADS (total_rows=12, LOCAL_HEADS=4)
    ],
)
def test_lookup_a2a_chunk_nvfp4_contig_all_heads_cuda_parity(
    world: int, local_heads: int, chunk_rows: int, rank_splits: tuple[int, int, int] | None
):
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and CUDA")
    from hyperflare_recipes.recipes.deepseek41.engram_nvfp4 import (
        ENGRAM_NVFP4_GLOBAL_SCALE,
        ENGRAM_NVFP4_SCALE_BYTES,
        ENGRAM_NVFP4_WEIGHT_BYTES,
        _lookup_a2a_chunk_nvfp4_cpu,
        quantize_fp32_engram_chunk_to_nvfp4,
        run_lookup_a2a_chunk_nvfp4,
    )

    gen = torch.Generator().manual_seed(1337 + world * 10 + local_heads)
    if rank_splits is not None:
        r0, r1, r2 = rank_splits
        shard_rows = max(rank_splits)
        half_tokens = sum(rank_splits)
    else:
        r0 = r1 = r2 = 0
        shard_rows = chunk_rows
        half_tokens = world * shard_rows
    tokens = 2 * half_tokens
    table_rows = 64

    raw = torch.randn((tokens * local_heads, 256), generator=gen, dtype=torch.float32) * 0.75
    w_cpu, s_cpu = quantize_fp32_engram_chunk_to_nvfp4(raw, global_scale=ENGRAM_NVFP4_GLOBAL_SCALE)
    assert w_cpu.shape == (tokens * local_heads, ENGRAM_NVFP4_WEIGHT_BYTES)
    assert s_cpu.shape == (tokens * local_heads, ENGRAM_NVFP4_SCALE_BYTES)

    hashes_cpu = torch.randint(-4, table_rows + 4, (tokens, local_heads), generator=gen, dtype=torch.int64)
    count_cpu = torch.tensor([tokens - 2], dtype=torch.int32)
    rank_cpu = torch.tensor([0], dtype=torch.int32)

    ref = torch.full((world * chunk_rows, local_heads * 256), float("nan"), dtype=torch.bfloat16)
    _lookup_a2a_chunk_nvfp4_cpu(
        w_cpu,
        s_cpu,
        hashes_cpu,
        count_cpu,
        rank_cpu,
        ref,
        begin=0,
        chunk_rows=chunk_rows,
        shard_rows=shard_rows,
        half_tokens=half_tokens,
        world=world,
        local_heads=local_heads,
        staged_heads=local_heads,
        table_rows=table_rows,
        strided_rank=False,
        global_scale=ENGRAM_NVFP4_GLOBAL_SCALE,
        rank_splits=rank_splits,
    )

    out_gpu = torch.full((world * chunk_rows, local_heads * 256), float("nan"), dtype=torch.bfloat16, device="cuda")
    run_lookup_a2a_chunk_nvfp4(
        w_cpu.cuda(),
        s_cpu.cuda(),
        hashes_cpu.cuda(),
        count_cpu.cuda(),
        rank_cpu.cuda(),
        out_gpu,
        begin=0,
        chunk_rows=chunk_rows,
        shard_rows=shard_rows,
        half_tokens=half_tokens,
        world=world,
        local_heads=local_heads,
        staged_heads=local_heads,
        table_rows=table_rows,
        strided_rank=False,
        global_scale=ENGRAM_NVFP4_GLOBAL_SCALE,
        r0=r0,
        r1=r1,
        r2=r2,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_gpu.cpu(), ref)
