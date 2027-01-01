# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer-1 CPU unit tests for Ergo ``ergoq-2`` EXL3 MUL1 configuration, exponent coding, and byte estimates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.ergo.config import ModelConfig
from hyperflare_recipes.recipes.ergo.exl3 import (
    decode_exact_exponents_cpu,
    estimate_ergo_exl3_bytes,
    validate_ergoq2_quantization,
)


def _encode_exact_exponents(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference encoder matching HawkBearPig ``exponent.cpp`` for roundtrip unit tests."""
    assert values.ndim == 2 and values.shape[1] % 256 == 0
    width = values.element_size()
    assert width in (2, 4)
    vocab, hidden = values.shape
    raw_u8 = values.contiguous().view(torch.uint8).reshape(vocab, hidden, width)

    # Extract exponent byte per element.
    hi = raw_u8[..., width - 1].to(torch.int32)
    lo = raw_u8[..., width - 2].to(torch.int32)
    exps = ((hi << 1) | (lo >> 7)) & 0xFF

    # Build a canonical LSB-first Huffman code from empirical frequencies (deterministic).
    import heapq

    freq: dict[int, int] = {}
    for v in exps.flatten().tolist():
        freq[v] = freq.get(v, 0) + 1
    code = torch.zeros((256,), dtype=torch.int64)
    length = torch.zeros((256,), dtype=torch.uint8)
    if len(freq) == 1:
        only = next(iter(freq))
        code[only] = 0
        length[only] = 1
    else:
        heap: list[tuple[int, int, object]] = []
        uid = 0
        for sym, cnt in sorted(freq.items()):
            heapq.heappush(heap, (cnt, uid, sym))
            uid += 1
        while len(heap) > 1:
            c0, _, n0 = heapq.heappop(heap)
            c1, _, n1 = heapq.heappop(heap)
            heapq.heappush(heap, (c0 + c1, uid, (n0, n1)))
            uid += 1

        def _walk(node, bits: int, depth: int) -> None:
            if isinstance(node, int):
                code[node] = bits
                length[node] = depth
            else:
                _walk(node[0], bits, depth + 1)
                _walk(node[1], bits | (1 << depth), depth + 1)

        _walk(heap[0][2], 0, 0)

    # Pack sign + fraction bytes.
    raw = torch.empty((vocab, hidden, width - 1), dtype=torch.uint8)
    if width == 4:
        raw[..., 0] = raw_u8[..., 0]
        raw[..., 1] = raw_u8[..., 1]
    raw[..., width - 2] = (raw_u8[..., width - 2] & 0x7F) | (raw_u8[..., width - 1] & 0x80)

    # Encode each 256-value block LSB-first.
    row_blocks = hidden // 256
    exps_list = exps.reshape(vocab * row_blocks, 256).tolist()
    code_list = code.tolist()
    len_list = length.tolist()
    offsets = [0]
    stream_buf = bytearray()
    for blk in exps_list:
        bits = 0
        count = 0
        for e in blk:
            l = int(len_list[e])
            bits |= int(code_list[e]) << count
            count += l
            while count >= 8:
                stream_buf.append(bits & 0xFF)
                bits >>= 8
                count -= 8
        if count:
            stream_buf.append(bits & 0xFF)
        offsets.append(len(stream_buf))

    offset = torch.tensor(offsets, dtype=torch.int32)
    stream = torch.frombuffer(stream_buf, dtype=torch.uint8).clone()
    return code, length, offset, raw, stream


def _real_ergo_exl3_config_dict() -> dict:
    """Return a synthetic 64-layer ergoq-2 config matching Ergo geometry (no external scratch file)."""
    layers = 64
    num_experts = 256
    return {
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "first_dense_intermediate_size": 32768,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": None,
        "head_dim": 128,
        "hidden_size": 8192,
        "intermediate_size": 4096,
        "local_attention_window": 512,
        "max_position_embeddings": 1048576,
        "model_flavor": "55b",
        "model_type": "ergo",
        "moe_expert_output_rms_norm": True,
        "moe_intermediate_size": 4096,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": 64,
        "num_dense_blocks": 1,
        "num_experts": num_experts,
        "num_experts_per_tok": 8,
        "num_hidden_layers": layers,
        "num_key_value_heads": 8,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": 8192,
        "source_tp_size": 1,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 262144,
        "quantization_config": {
            "quant_method": "exl3",
            "codebook": "mul1",
            "layout": "ergoq-2",
            "bits_per_weight": 3.1158,
            "head_bits": 16,
            "head_format": "bf16_exact",
            "top_layout": "exact_exponents_v1",
            "embedding": "fp32_exact",
            "widths": {
                "dense": [4] * layers,
                "head": 16,
                "expert_up": [None] + [[3] * num_experts for _ in range(layers - 1)],
                "expert_down": [None] + [[3] * num_experts for _ in range(layers - 1)],
            },
        },
    }


def test_ergoq2_model_config_accepts_real_config_and_validates_shards() -> None:
    raw = _real_ergo_exl3_config_dict()
    cfg = ModelConfig.from_dict(raw)
    assert cfg.expert_quantization == "exl3"
    assert cfg.layers == 64
    assert cfg.hidden == 8192
    for ws in (4, 8, 16):
        for r in range(ws):
            cfg.validate_shard(TensorParallelShard(r, ws))
    bad_cfg = ModelConfig.from_dict(dict(raw, moe_intermediate_size=4096))
    with pytest.raises(ValueError, match="128-channel"):
        bad_cfg.validate_shard(TensorParallelShard(0, 64))


def test_ergoq2_validation_rejects_bad_metadata() -> None:
    raw = _real_ergo_exl3_config_dict()

    bad = json.loads(json.dumps(raw))
    bad["quantization_config"]["codebook"] = "mcg"
    with pytest.raises(ValueError, match="mul1"):
        validate_ergoq2_quantization(bad)

    bad = json.loads(json.dumps(raw))
    bad["quantization_config"]["layout"] = "ergoq-1"
    with pytest.raises(ValueError, match="ergoq-2"):
        validate_ergoq2_quantization(bad)

    bad = json.loads(json.dumps(raw))
    bad["quantization_config"]["head_bits"] = 6
    with pytest.raises(ValueError, match="head_bits"):
        validate_ergoq2_quantization(bad)

    bad = json.loads(json.dumps(raw))
    bad["quantization_config"]["widths"]["expert_up"][1][0] = 7
    with pytest.raises(ValueError, match="invalid bitrate"):
        validate_ergoq2_quantization(bad)

    bad = json.loads(json.dumps(raw))
    bad["quantization_config"]["widths"]["expert_up"][0] = [3] * 256
    with pytest.raises(ValueError, match="None"):
        validate_ergoq2_quantization(bad)


def test_exact_exponents_cpu_roundtrip_fp32_col_shard_and_bf16_row_shard() -> None:
    gen = torch.Generator(device="cpu").manual_seed(99)

    emb = (torch.randn((32, 512), generator=gen) * 0.25).float()
    emb[0, 0] = -0.0
    emb[1, 7] = float("inf")
    emb[2, 13] = float("nan")
    code, length, offset, raw, stream = _encode_exact_exponents(emb)
    for col_start, col_stop in ((0, 512), (0, 256), (128, 384), (256, 512)):
        got = decode_exact_exponents_cpu(
            4, code, length, offset, raw, stream, col_start=col_start, col_stop=col_stop
        )
        assert torch.equal(
            got.view(torch.uint8), emb[:, col_start:col_stop].contiguous().view(torch.uint8)
        )

    head = (torch.randn((24, 512), generator=gen) * 0.5).bfloat16()
    code, length, offset, raw, stream = _encode_exact_exponents(head)
    for r0, r1 in ((0, 24), (5, 19)):
        got = decode_exact_exponents_cpu(
            2, code, length, offset, raw, stream, start_row=r0, stop_row=r1
        )
        assert torch.equal(
            got.view(torch.uint8), head[r0:r1].contiguous().view(torch.uint8)
        )


def test_exact_exponents_rejects_corrupt_stream() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7)
    head = torch.randn((4, 256), generator=gen).bfloat16()
    code, length, offset, raw, stream = _encode_exact_exponents(head)
    bad_offset = offset.clone()
    bad_offset[-1] = bad_offset[-1] - 1
    with pytest.raises(ValueError, match="endpoints"):
        decode_exact_exponents_cpu(2, code, length, bad_offset, raw, stream)

    bad_len = length.clone()
    bad_len[0] = 56
    with pytest.raises(ValueError, match="exceeds 55"):
        decode_exact_exponents_cpu(2, code, bad_len, offset, raw, stream)


def test_exact_exponents_rejects_invalid_row_and_col_ranges() -> None:
    gen = torch.Generator(device="cpu").manual_seed(11)
    emb = (torch.randn((8, 256), generator=gen) * 0.25).float()
    code, length, offset, raw, stream = _encode_exact_exponents(emb)
    for kwargs, match in (
        ({"start_row": -1, "stop_row": 4}, "invalid row range"),
        ({"start_row": 0, "stop_row": 9}, "invalid row range"),
        ({"start_row": 4, "stop_row": 4}, "invalid row range"),
        ({"start_row": 5, "stop_row": 4}, "invalid row range"),
        ({"col_start": -1, "col_stop": 64}, "invalid col range"),
        ({"col_start": 0, "col_stop": 257}, "invalid col range"),
        ({"col_start": 128, "col_stop": 128}, "invalid col range"),
    ):
        with pytest.raises(ValueError, match=match):
            decode_exact_exponents_cpu(4, code, length, offset, raw, stream, **kwargs)


def test_estimate_ergo_exl3_bytes_matches_tp4_budget() -> None:
    raw = _real_ergo_exl3_config_dict()
    est = estimate_ergo_exl3_bytes(raw, draft_bytes=6_476_228_114)
    gib = float(1 << 30)
    routed_per_rank = est.routed_bytes / 4 / gib
    dense_per_rank = est.dense_bytes / 4 / gib
    total_per_rank = est.device_bytes / 4 / gib
    assert 94.0 < routed_per_rank < 99.0, f"routed/rank={routed_per_rank:.2f} GiB"
    assert 2.0 < dense_per_rank < 4.0, f"dense/rank={dense_per_rank:.2f} GiB"
    assert 100.0 < total_per_rank < 108.0, f"total/rank={total_per_rank:.2f} GiB"


def _write_ergoq_w7_fixture(tmp_path: Path, *, u: list[list[int]] | None = None, d: list[list[int]] | None = None) -> dict:
    import numpy as np

    layers = 3
    num_dense = 1
    num_experts = 4
    dense_bits = [6] * layers
    u_arr = np.array(u if u is not None else [[2, 3, 4, 3], [3, 4, 4, 3]], dtype=np.uint8)
    d_arr = np.array(d if d is not None else [[3, 3, 4, 2], [4, 3, 4, 4]], dtype=np.uint8)
    np.savez(
        tmp_path / "recipe_widths.npz",
        u=u_arr,
        d=d_arr,
        dense_bits_layer=np.array(dense_bits, dtype=np.uint8),
    )
    cfg = {
        "architectures": ["ErgoForCausalLM"],
        "model_type": "ergo",
        "hidden_size": 256,
        "num_hidden_layers": layers,
        "num_dense_blocks": num_dense,
        "first_dense_intermediate_size": 512,
        "moe_intermediate_size": 256,
        "shared_intermediate_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_experts": num_experts,
        "num_experts_per_tok": 2,
        "global_attention_every_n_layers": 2,
        "local_attention_window": 256,
        "max_position_embeddings": 4096,
        "vocab_size": 512,
        "moe_routed_scaling_factor": 1.0,
        "moe_routing_method": "sigmoid_topk",
        "moe_expert_output_rms_norm": True,
        "moe_latent_size": 0,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "quantization_config": {
            "quant_method": "exl3",
            "codebook": "mul1",
            "layout": "ergoq-w7-1",
            "head_bits": 16,
            "head_format": "bf16_exact",
            "dense_bits_layer": dense_bits,
            "per_expert_widths": True,
            "widths_file": "recipe_widths.npz",
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return cfg


def test_ergoq_w7_validation_model_config_load_and_bytes(tmp_path: Path) -> None:
    from hyperflare_recipes.recipes.ergo.exl3 import is_ergoq2_quantization

    cfg = _write_ergoq_w7_fixture(tmp_path)
    assert is_ergoq2_quantization(cfg["quantization_config"]) is True

    widths = validate_ergoq2_quantization(cfg, snapshot=tmp_path)
    assert widths["dense"] == [6, 6, 6]
    assert widths["expert_up"] == [None, [2, 3, 4, 3], [3, 4, 4, 3]]
    assert widths["expert_down"] == [None, [3, 3, 4, 2], [4, 3, 4, 4]]
    assert widths["head"] == 16

    loaded = ModelConfig.load(tmp_path)
    assert loaded.expert_quantization == "exl3"
    assert loaded.quantization is not None
    assert loaded.quantization["widths"] == widths

    est = estimate_ergo_exl3_bytes(cfg, snapshot=tmp_path, draft_bytes=1234)
    assert est.draft_bytes == 1234
    assert est.routed_bytes > 0
    assert est.dense_bytes > 0
    assert est.device_bytes == (
        est.routed_bytes
        + est.dense_bytes
        + est.embedding_bytes
        + est.head_bytes
        + est.native_bytes
        + est.draft_bytes
    )


def test_ergoq_w7_validation_fails_closed(tmp_path: Path) -> None:
    import numpy as np

    cfg = _write_ergoq_w7_fixture(tmp_path)

    with pytest.raises(ValueError, match="requires snapshot path"):
        validate_ergoq2_quantization(cfg)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="missing widths file"):
        validate_ergoq2_quantization(cfg, snapshot=empty_dir)

    bad_path_cfg = json.loads(json.dumps(cfg))
    bad_path_cfg["quantization_config"]["widths_file"] = "../recipe_widths.npz"
    with pytest.raises(ValueError, match="invalid widths_file"):
        validate_ergoq2_quantization(bad_path_cfg, snapshot=tmp_path)

    bad_dense_cfg = json.loads(json.dumps(cfg))
    bad_dense_cfg["quantization_config"]["dense_bits_layer"] = [5, 6, 6]
    with pytest.raises(ValueError, match="does not match config.json"):
        validate_ergoq2_quantization(bad_dense_cfg, snapshot=tmp_path)

    bad_rate_dir = tmp_path / "bad_rate"
    bad_rate_dir.mkdir()
    np.savez(
        bad_rate_dir / "recipe_widths.npz",
        u=np.array([[2, 3, 7, 3], [3, 4, 4, 3]], dtype=np.uint8),
        d=np.array([[3, 3, 4, 2], [4, 3, 4, 4]], dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="invalid bitrate"):
        validate_ergoq2_quantization(cfg, snapshot=bad_rate_dir)


def test_moe_chunk_sizes_and_tight_integrated_preparation(monkeypatch) -> None:
    from types import SimpleNamespace

    import torch

    from hyperflare_recipes.recipes.ergo.bootstrap import (
        _TIGHT_INTEGRATED_HEADROOM_BYTES,
        _is_tight_integrated_preparation,
    )
    from hyperflare_recipes.recipes.ergo.moe import (
        MOE_EXPERT_CHUNK_TOKENS,
        MOE_REDUCE_CHUNK_TOKENS,
        _moe_chunk_sizes,
    )

    assert MOE_EXPERT_CHUNK_TOKENS == 4096
    assert MOE_REDUCE_CHUNK_TOKENS == 512
    assert _moe_chunk_sizes(1) == (1, 1)
    assert _moe_chunk_sizes(128) == (128, 128)
    assert _moe_chunk_sizes(512) == (512, 512)
    assert _moe_chunk_sizes(576) == (576, 512)
    assert _moe_chunk_sizes(1024) == (1024, 512)
    assert _moe_chunk_sizes(2048) == (2048, 512)
    assert _moe_chunk_sizes(3072) == (3072, 512)
    assert _moe_chunk_sizes(4096) == (4096, 512)
    assert _moe_chunk_sizes(4160) == (4096, 512)
    assert _moe_chunk_sizes(8192) == (4096, 512)

    assert _TIGHT_INTEGRATED_HEADROOM_BYTES == 1 << 30
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(is_integrated=True))
    assert _is_tight_integrated_preparation(torch.device("cpu"), allocated_bytes=80, total_memory=100) is True
    assert _is_tight_integrated_preparation(torch.device("cpu"), allocated_bytes=75, total_memory=100) is True
    assert _is_tight_integrated_preparation(torch.device("cpu"), allocated_bytes=74, total_memory=100) is False
    assert _is_tight_integrated_preparation(torch.device("cpu"), allocated_bytes=80, total_memory=0) is False

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(is_integrated=False))
    assert _is_tight_integrated_preparation(torch.device("cpu"), allocated_bytes=95, total_memory=100) is False


@pytest.mark.parametrize(
    "world_size, rows, rs_fits, ag_fits, ring",
    [
        (4, 512, True, True, True),
        (2, 512, True, True, True),
        (4, 128, True, True, False),
        (4, 512, False, True, False),
        (4, 512, True, False, False),
        (4, 513, True, True, False),
        (1, 512, True, True, False),
    ],
)
def test_prepare_ring_or_chunked_all_reduce_selection_contract(
    monkeypatch, world_size: int, rows: int, rs_fits: bool, ag_fits: bool, ring: bool
) -> None:
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.ergo import moe

    constructed = []
    forward_calls = []

    class _FakeReduceScatter:
        def __init__(self, source, output, *, runtime, coordinator, session, name):
            self.output = output
            constructed.append(("rs", source, output, name))

        @staticmethod
        def fits(runtime, source, output):
            return rs_fits

        def functional(self, *, session):
            return self

        def __call__(self, source):
            forward_calls.append("rs")
            return self.output

    class _FakeGatherShards:
        def __init__(self, source, output, *, runtime, coordinator, session, name):
            self.source = source
            self.output = output
            self.name = name
            constructed.append(("ag", source, output, name))

        @staticmethod
        def fits(runtime, source, output):
            return ag_fits

        def functional(self, *, session):
            return self

        def __call__(self, source, output=None):
            forward_calls.append("ag")
            target = self.output if output is None else output
            repeats = target.shape[0] // source.shape[0]
            target.copy_(source.repeat(repeats, 1))
            return target

    class _FakeChunkedAllReduce:
        def __init__(self, source, output, *, runtime, coordinator, session, name):
            self.source = source
            self.output = output
            self.name = name
            constructed.append(("chunked", source, output, name))

        def functional(self, *, session):
            return self

        def __call__(self, source):
            forward_calls.append("chunked")
            self.output.copy_(source)
            return self.output

    monkeypatch.setattr(moe, "PreparedReduceScatter", _FakeReduceScatter)
    monkeypatch.setattr(moe, "PreparedGatherShards", _FakeGatherShards)
    monkeypatch.setattr(moe, "PreparedChunkedAllReduce", _FakeChunkedAllReduce)

    columns = 64
    source = torch.full((rows, columns), 1.0, dtype=torch.bfloat16)
    output = torch.zeros((rows, columns), dtype=torch.bfloat16)
    op = moe.prepare_ring_or_chunked_all_reduce(
        source,
        output,
        shard=SimpleNamespace(world_size=world_size),
        runtime=object(),
        coordinator=None,
        session=None,
        name="ergo.test.reduce",
        examples={},
        role="ergo.test.reduce",
    )
    if ring:
        assert isinstance(op, moe._RingAllReduce)
        assert [entry[0] for entry in constructed] == ["rs", "ag"]
        local_rows = rows // world_size
        assert constructed[0][1] is source
        assert constructed[0][2].shape == (local_rows, columns)
        assert constructed[1][1] is constructed[0][2]
        assert constructed[1][2] is output
        assert op(source) is output
        assert forward_calls == ["rs", "ag"]
    else:
        assert isinstance(op, _FakeChunkedAllReduce)
        assert [entry[0] for entry in constructed] == ["chunked"]
        assert op(source) is output
        assert forward_calls == ["chunked"]


def test_dspark_config_accepts_exl3_pruned_vocab_and_validates_shards() -> None:
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.ergo.dspark_config import DSparkConfig

    target = SimpleNamespace(hidden=8192, vocabulary=262144, layers=64)
    raw = {
        "architectures": ["DSparkDraftModel"],
        "model_type": "qwen3",
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "hidden_size": 8192,
        "intermediate_size": 16384,
        "num_hidden_layers": 5,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 262144,
        "draft_vocab_size": 152064,
        "num_target_layers": 64,
        "block_size": 8,
        "sliding_window": 32768,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * 5,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000},
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "dflash_config": {
            "attention_mode": "gqa",
            "projector_type": "dspark",
            "markov_head_type": "vanilla",
            "markov_rank": 256,
            "mask_token_id": 4,
            "target_layer_ids": [1, 16, 31, 46, 61],
        },
        "exl3": {"qkv": 4, "o": 4, "gate": 4, "up": 4, "down": 4, "fc": 6, "head": 4},
        "exl3_input_shift": {"layers.4.mlp.down_proj": 13},
    }
    cfg = DSparkConfig.from_dict(raw, target)
    assert cfg.has_pruned_vocab is True
    assert cfg.draft_vocab_size == 152064
    assert cfg.exl3_bits == {"qkv": 4, "o": 4, "gate": 4, "up": 4, "down": 4, "fc": 6, "head": 4}
    for r in range(4):
        cfg.validate_shard(TensorParallelShard(r, 4))

    bf16_pruned = dict(raw)
    bf16_pruned.pop("exl3")
    with pytest.raises(ValueError, match="only for EXL3"):
        DSparkConfig.from_dict(bf16_pruned, target)

    bad_exl3 = dict(raw, exl3={"qkv": 4, "o": 4})
    with pytest.raises(ValueError, match="missing"):
        DSparkConfig.from_dict(bad_exl3, target)

    missing_head = dict(raw)
    missing_head["exl3"] = {k: v for k, v in raw["exl3"].items() if k != "head"}
    with pytest.raises(ValueError, match="pruned draft_vocab_size requires EXL3 'head'"):
        DSparkConfig.from_dict(missing_head, target)

    full_vocab_no_head = dict(missing_head, draft_vocab_size=262144)
    assert DSparkConfig.from_dict(full_vocab_no_head, target).exl3_bits is not None


def test_synthetic_exl3_dspark_checkpoint_head_variants(tmp_path: Path) -> None:
    from hyperflare_recipes.reference.ergo import create_synthetic_exl3_dspark_checkpoint
    from hyperflare_recipes.recipes.ergo.dspark_config import DSparkConfig
    from hyperflare_recipes.recipes.ergo.dspark_weights import (
        _inspect_draft_checkpoint,
        _validate_exl3_draft_checkpoint,
    )

    target_dir = tmp_path / "target"
    target_dir.mkdir()
    target_config = {
        "architectures": ["ErgoForCausalLM"],
        "model_type": "ergo",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "moe_intermediate_size": 256,
        "shared_intermediate_size": 256,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "num_dense_blocks": 0,
        "global_attention_every_n_layers": 2,
        "max_position_embeddings": 512,
        "vocab_size": 256,
        "moe_routed_scaling_factor": 1.0,
        "moe_routing_method": "sigmoid_topk",
        "moe_expert_output_rms_norm": True,
        "tie_word_embeddings": False,
        "local_attention_window": 128,
        "global_attention_scale": None,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1_000_000.0,
    }
    (target_dir / "config.json").write_text(json.dumps(target_config), encoding="utf-8")
    target = ModelConfig.load(target_dir)

    with_head = create_synthetic_exl3_dspark_checkpoint(
        tmp_path / "draft-head", target_dir, target_layer_ids=(0, 1), seed=11
    )
    head_cfg = DSparkConfig.load(with_head, target)
    head_manifest = _inspect_draft_checkpoint(with_head)
    _validate_exl3_draft_checkpoint(head_manifest, head_cfg)
    assert head_cfg.exl3_bits["head"] == 4
    assert "draft_head.trellis" in head_manifest.tensors

    no_head = create_synthetic_exl3_dspark_checkpoint(
        tmp_path / "draft-nohead",
        target_dir,
        target_layer_ids=(0, 1),
        include_head=False,
        seed=12,
    )
    no_head_cfg = DSparkConfig.load(no_head, target)
    no_head_manifest = _inspect_draft_checkpoint(no_head)
    _validate_exl3_draft_checkpoint(no_head_manifest, no_head_cfg)
    assert "head" not in no_head_cfg.exl3_bits
    assert not any(name.startswith("draft_head.") for name in no_head_manifest.tensors)

    with pytest.raises(ValueError, match="pruned draft_vocab_size requires EXL3 'head'"):
        create_synthetic_exl3_dspark_checkpoint(
            tmp_path / "draft-pruned-nohead",
            target_dir,
            target_layer_ids=(0, 1),
            pruned_vocab_size=128,
            include_head=False,
            seed=13,
        )


def test_ergoq2_shard_names_and_recipe_hook(tmp_path: Path) -> None:
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from safetensors.torch import save_file

    from hyperflare_recipes.recipes.ergo.exl3 import ergoq2_shard_names
    from hyperflare_recipes.recipes.ergo.recipe import RECIPE

    # Missing config.json returns None.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert ergoq2_shard_names(empty_dir) is None
    assert RECIPE.shard_names is not None
    assert RECIPE.shard_names(empty_dir) is None

    # Non-EXL3 config returns None.
    bf16_dir = tmp_path / "bf16"
    bf16_dir.mkdir()
    (bf16_dir / "config.json").write_text(json.dumps({"model_type": "ergo", "num_hidden_layers": 2}))
    assert ergoq2_shard_names(bf16_dir) is None
    assert RECIPE.shard_names(bf16_dir) is None

    # Valid ergoq-2 and ergoq-w7-1 layouts return ("top.safetensors", "layer-000.safetensors", ...).
    for layout in ("ergoq-2", "ergoq-w7-1"):
        ckpt_dir = tmp_path / layout
        ckpt_dir.mkdir()
        raw = _real_ergo_exl3_config_dict()
        raw["num_hidden_layers"] = 2
        raw["quantization_config"]["layout"] = layout
        (ckpt_dir / "config.json").write_text(json.dumps(raw))
        expected = ("top.safetensors", "layer-000.safetensors", "layer-001.safetensors")
        assert ergoq2_shard_names(ckpt_dir) == expected
        assert RECIPE.shard_names(ckpt_dir) == expected

    # Invalid num_hidden_layers raises ValueError.
    for bad_layers in (0, -1, True, 4096, "2"):
        bad_dir = tmp_path / f"bad_{type(bad_layers).__name__}_{bad_layers}"
        bad_dir.mkdir()
        raw = _real_ergo_exl3_config_dict()
        raw["num_hidden_layers"] = bad_layers
        (bad_dir / "config.json").write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="num_hidden_layers"):
            ergoq2_shard_names(bad_dir)

    # Integration with core inspect_indexed_checkpoint(..., shard_names=...).
    integ_dir = tmp_path / "integ"
    integ_dir.mkdir()
    raw = _real_ergo_exl3_config_dict()
    raw["num_hidden_layers"] = 2
    (integ_dir / "config.json").write_text(json.dumps(raw))
    save_file({"top_w": torch.zeros((4,), dtype=torch.float32)}, str(integ_dir / "top.safetensors"))
    save_file({"l0_w": torch.zeros((4,), dtype=torch.float32)}, str(integ_dir / "layer-000.safetensors"))
    save_file({"l1_w": torch.zeros((4,), dtype=torch.float32)}, str(integ_dir / "layer-001.safetensors"))
    manifest = inspect_indexed_checkpoint(integ_dir, shard_names=RECIPE.shard_names(integ_dir))
    assert [s.path for s in manifest.shards] == [
        "top.safetensors",
        "layer-000.safetensors",
        "layer-001.safetensors",
    ]
    assert set(manifest.tensors) == {"top_w", "l0_w", "l1_w"}


def test_resolve_draft_snapshot_refuses_hub_fallback_when_explicit(tmp_path: Path, monkeypatch) -> None:
    from hyperflare_recipes.components.draft_snapshot import resolve_draft_snapshot

    downloads: list[str] = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda repo, **_kw: downloads.append(repo) or str(tmp_path / "hub"),
    )
    missing = tmp_path / "missing-local-draft"
    with pytest.raises(FileNotFoundError, match="refusing to fall back"):
        resolve_draft_snapshot(
            missing,
            repository="Amazon-FMR/Ergo-dspark",
            revision="deadbeef",
            rank=1,
            hosts=("spark-0", "spark-1"),
            allow_sharded=True,
            expect_local_subdir=False,
            allow_hub_fallback=False,
        )
    assert downloads == []


def test_ergo_parameters_reject_draft_checkpoint_without_speculation(tmp_path: Path) -> None:
    from ignition.parameters import ParameterContext, UsageError

    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters

    draft_dir = tmp_path / "draft"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text("{}")
    (draft_dir / "model.safetensors").write_bytes(b"")

    params = ErgoParameters(speculation=None, draft_checkpoint=str(draft_dir))
    spec = ErgoParameters.__dataclass_fields__["draft_checkpoint"].metadata["ignition_param_spec"]
    assert spec.requires_speculation is True
    assert spec.scope.name == "DRAFT_WEIGHT"
    with pytest.raises(UsageError, match="requires enabled speculation"):
        params.validate(ParameterContext(world_size=4))


def test_ergo_native_bits_rejects_7_and_8_bpw_and_bad_input_shift(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.ergo.dspark_config import DSparkConfig
    from hyperflare_recipes.recipes.ergo.exl3 import validate_ergoq2_quantization

    target = SimpleNamespace(hidden=128, vocabulary=256, layers=4)
    for bad_bits in (1, 7, 8):
        raw = _real_ergo_exl3_config_dict()
        raw["quantization_config"]["widths"]["dense"][0] = bad_bits
        with pytest.raises(ValueError, match="widths.dense\\[0\\]"):
            validate_ergoq2_quantization(raw)

        draft_raw = {
            "architectures": ["DSparkDraftModel"],
            "model_type": "qwen3",
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 5,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": 256,
            "draft_vocab_size": 256,
            "num_target_layers": 4,
            "block_size": 4,
            "sliding_window": 128,
            "use_sliding_window": True,
            "layer_types": ["sliding_attention"] * 5,
            "markov_rank": 32,
            "markov_head_type": "vanilla",
            "rms_norm_eps": 1e-12,
            "rope_theta": 1000000,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1000000},
            "dflash_config": {
                "attention_mode": "gqa",
                "projector_type": "dspark",
                "markov_head_type": "vanilla",
                "markov_rank": 32,
                "mask_token_id": 4,
                "target_layer_ids": [0, 1, 2, 3, 3],
            },
            "exl3": {
                "qkv": bad_bits,
                "o": 3,
                "gate": 3,
                "up": 3,
                "down": 3,
                "fc": 3,
            },
        }
        with pytest.raises(ValueError, match="exl3.qkv"):
            DSparkConfig.from_dict(draft_raw, target)

    # Non-integer exl3_input_shift entry is rejected.
    bad_shift = {
        "architectures": ["DSparkDraftModel"],
        "model_type": "qwen3",
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 5,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "vocab_size": 256,
        "draft_vocab_size": 256,
        "num_target_layers": 4,
        "block_size": 4,
        "sliding_window": 128,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * 5,
        "markov_rank": 32,
        "markov_head_type": "vanilla",
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000},
        "dflash_config": {
            "attention_mode": "gqa",
            "projector_type": "dspark",
            "markov_head_type": "vanilla",
            "markov_rank": 32,
            "mask_token_id": 4,
            "target_layer_ids": [0, 1, 2, 3, 3],
        },
        "exl3": {"qkv": 3, "o": 3, "gate": 3, "up": 3, "down": 3, "fc": 3},
        "exl3_input_shift": {"layers.0.mlp.down_proj": True},
    }
    with pytest.raises(ValueError, match="exl3_input_shift"):
        DSparkConfig.from_dict(bad_shift, target)


def test_load_ergo_exl3_experts_validates_mul1_sentinel_dtype_and_shape() -> None:
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.ergo.exl3 import load_ergo_exl3_experts

    def _make_loader(bad_mul1: torch.Tensor):
        sources: dict[str, torch.Tensor] = {}
        for e in range(2):
            for proj, h_in, h_out in (("up_proj", 128, 128), ("down_proj", 128, 128)):
                name = f"layers.0.feed_forward.{proj}.{e}"
                sources[f"{name}.trellis"] = torch.zeros((h_in // 16, h_out // 16, 48), dtype=torch.int16)
                sources[f"{name}.suh"] = torch.ones((h_in,), dtype=torch.float16)
                sources[f"{name}.svh"] = torch.ones((h_out,), dtype=torch.float16)
                sources[f"{name}.mul1"] = (
                    bad_mul1
                    if e == 1 and proj == "down_proj"
                    else torch.tensor(0x83DCD12D - (1 << 32), dtype=torch.int32)
                )
        session = SimpleNamespace(flush=lambda: None)
        return SimpleNamespace(
            device=torch.device("cpu"),
            _sources=sources,
            _session=session,
            _copy=lambda dst, src, numeric=False: dst.copy_(src),
        )

    for bad, match in (
        (torch.tensor(1, dtype=torch.float32), "expected sentinel dtype"),
        (torch.tensor(0x83DCD12D, dtype=torch.int64), "expected sentinel dtype"),
        (torch.zeros((2,), dtype=torch.int32), "scalar sentinel"),
    ):
        with pytest.raises(ValueError, match=match):
            load_ergo_exl3_experts(
                _make_loader(bad),
                layer=0,
                hidden=128,
                inter=128,
                num_experts=2,
                first=0,
                last=128,
                up_bits_list=[3, 3],
                down_bits_list=[3, 3],
            )


def test_ergo_roce_gather_bytes_uses_pruned_draft_vocab() -> None:
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.ergo.bootstrap import _roce_gather_bytes

    def _config(*, has_pruned_vocab: bool) -> SimpleNamespace:
        return SimpleNamespace(
            hidden=256,
            draft=SimpleNamespace(has_pruned_vocab=has_pruned_vocab, draft_vocab_size=1024),
        )

    common = dict(
        world_size=4,
        drafting=True,
        vocabulary_rows=1,
        local_vocab=4096,
        tokens=128,
        slots=8,
        draft_block=20,
    )
    # Pruned EXL3 drafts shard their draft vocabulary: 1024 // 4 = 256 local columns.
    assert _roce_gather_bytes(_config(has_pruned_vocab=True), **common) == 8 * 20 * 256 * 2
    # Unpruned drafts gather full local_vocab columns.
    assert _roce_gather_bytes(_config(has_pruned_vocab=False), **common) == 8 * 20 * 4096 * 2
    # Non-speculative preparation omits the draft-logit gather term.
    assert _roce_gather_bytes(
        _config(has_pruned_vocab=True), **{**common, "drafting": False}
    ) == 128 * (256 // 4) * 4


class _FakeHeadLoader:
    def __init__(self, sources, *, vocabulary: int = 100, hidden: int = 256, device=None):
        from types import SimpleNamespace

        self._sources = sources
        self.config = SimpleNamespace(vocabulary=vocabulary, hidden=hidden)
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self._session = SimpleNamespace(flush=lambda: None)

    def load_tensors(self, names, *, extents=None, temporary=True):
        del temporary
        outputs = []
        for index, name in enumerate(names):
            tensor = self._sources[name]
            extent = None if extents is None else extents[index]
            if extent is not None:
                tensor = tensor[extent]
            outputs.append(tensor.contiguous().to(self.device))
        return tuple(outputs)

    def _copy(self, dst, src, *, numeric=True):
        del numeric
        dst.copy_(src)


def test_load_ergo_exl3_padded_head_empty_and_partial_ranks() -> None:
    from hyperflare_recipes.recipes.ergo.exl3 import _load_top_table, load_ergo_exl3_head
    from hyperflare_recipes.recipes.ergo.weights import _load_bf16_head_rows

    vocab, hidden, width = 100, 256, 64
    gen = torch.Generator(device="cpu").manual_seed(2026)
    head = (torch.randn((vocab, hidden), generator=gen) * 0.5).bfloat16()
    code, length, offset, raw, stream = _encode_exact_exponents(head)
    exl3_sources = {
        "head.code": code,
        "head.length": length,
        "head.offset": offset,
        "head.raw": raw,
        "head.stream": stream,
        "output.weight": head,
    }
    loader = _FakeHeadLoader(exl3_sources, vocabulary=vocab, hidden=hidden)
    cpu = torch.device("cpu")

    # Rank 2 of TP4 starts past the unaligned vocabulary and must be fully zeroed.
    empty = load_ergo_exl3_head(loader, cpu, v0=128, v1=100, width=width)
    assert empty.shape == (width, hidden) and empty.dtype == torch.bfloat16
    assert not empty.count_nonzero()

    # Rank 1 has 36 live rows followed by 28 zero-padded rows.
    partial = load_ergo_exl3_head(loader, cpu, v0=64, v1=100, width=width)
    assert partial.shape == (width, hidden)
    assert torch.equal(partial[:36].contiguous().view(torch.uint8), head[64:100].contiguous().view(torch.uint8))
    assert not partial[36:].count_nonzero()

    # Exact zero-row range and inverted range handling.
    zero = _load_top_table(
        loader, "head", cpu, start_row=0, stop_row=0, col_start=0, col_stop=hidden, pad_rows=width
    )
    assert zero.shape == (width, hidden) and not zero.count_nonzero()
    for kwargs, match in (
        (dict(start_row=100, stop_row=64, col_start=0, col_stop=hidden), "invalid row range"),
        (dict(start_row=-1, stop_row=0, col_start=0, col_stop=hidden), "invalid row range"),
        (dict(start_row=0, stop_row=vocab + 1, col_start=0, col_stop=hidden), "invalid row range"),
        (dict(start_row=0, stop_row=vocab, col_start=0, col_stop=hidden + 1), "invalid col range"),
        (dict(start_row=0, stop_row=vocab, col_start=hidden, col_stop=hidden), "invalid col range"),
        (dict(start_row=0, stop_row=vocab, col_start=-1, col_stop=0), "invalid col range"),
    ):
        with pytest.raises(ValueError, match=match):
            _load_top_table(loader, "head", cpu, pad_rows=width, **kwargs)

    # Non-EXL3 fallback and EXL3 fallback without head.raw share the same empty-rank behavior.
    bf16_loader = _FakeHeadLoader({"output.weight": head}, vocabulary=vocab, hidden=hidden)
    bf16_empty = _load_bf16_head_rows(bf16_loader, cpu, v0=128, v1=100, width=width)
    assert bf16_empty.shape == (width, hidden) and not bf16_empty.count_nonzero()
    bf16_partial = _load_bf16_head_rows(bf16_loader, cpu, v0=64, v1=100, width=width)
    assert torch.equal(bf16_partial[:36], head[64:100])
    assert not bf16_partial[36:].count_nonzero()
    fallback_empty = load_ergo_exl3_head(bf16_loader, cpu, v0=128, v1=100, width=width)
    assert fallback_empty.shape == (width, hidden) and not fallback_empty.count_nonzero()
    fallback_partial = load_ergo_exl3_head(bf16_loader, cpu, v0=64, v1=100, width=width)
    assert torch.equal(fallback_partial[:36], head[64:100])
    assert not fallback_partial[36:].count_nonzero()


def test_dspark_pruned_scratch_skips_full_vocabulary_logits() -> None:
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.ergo.dspark import DraftScratch
    from hyperflare_recipes.recipes.ergo.dspark_config import DSparkConfig

    target = SimpleNamespace(hidden=256, vocabulary=256, layers=2)
    raw = {
        "architectures": ["DSparkDraftModel"],
        "model_type": "qwen3",
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": 256,
        "draft_vocab_size": 128,
        "num_target_layers": 2,
        "block_size": 4,
        "sliding_window": 128,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * 2,
        "markov_rank": 64,
        "markov_head_type": "vanilla",
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000},
        "dflash_config": {
            "attention_mode": "gqa",
            "projector_type": "dspark",
            "markov_head_type": "vanilla",
            "markov_rank": 64,
            "mask_token_id": 4,
            "target_layer_ids": [0, 1],
        },
        "exl3": {"qkv": 4, "o": 4, "gate": 4, "up": 4, "down": 4, "fc": 6, "head": 4},
    }
    draft = DSparkConfig.from_dict(raw, target)
    config = SimpleNamespace(
        draft=draft,
        hidden=256,
        vocabulary=256,
        vocabulary_partition=lambda _shard: (0, 256, 256),
    )
    shard = TensorParallelShard(0, 1)
    pruned = DraftScratch.allocate(config, shard, 8, 4, torch.device("cpu"))
    assert pruned.logits is None
    assert pruned.pruned_logits is not None and pruned.pruned_logits.shape == (8, 128)
    trimmed = pruned.rows(4, 4)
    assert trimmed.logits is None
    assert trimmed.pruned_logits is not None and trimmed.pruned_logits.shape == (4, 128)

    full_cfg = SimpleNamespace(
        draft=DSparkConfig.from_dict(dict(raw, draft_vocab_size=256), target),
        hidden=256,
        vocabulary=256,
        vocabulary_partition=lambda _shard: (0, 256, 256),
    )
    full = DraftScratch.allocate(full_cfg, shard, 8, 4, torch.device("cpu"))
    assert full.logits is not None and full.logits.shape == (8, 256)
    assert full.pruned_logits is None


def test_load_ergo_exl3_wqkv_and_kv_flush_before_prepare(monkeypatch) -> None:
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.ergo import exl3 as ergo_exl3

    hidden, q_heads, kv_heads, dim, bits = 128, 2, 1, 128, 4
    q_total = q_heads * dim
    kv_total = kv_heads * dim
    total_n = q_total + 2 * kv_total
    tile_words = 16 * bits
    prefix = "layers.0.attn.qkv_proj"
    events: list[str] = []

    class _FakeSession:
        def flush(self) -> None:
            events.append("flush")

    class _FakeLoader:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self._session = _FakeSession()
            self._sources = {
                f"{prefix}.trellis": torch.zeros(
                    (hidden // 16, total_n // 16, tile_words), dtype=torch.int16
                ),
                f"{prefix}.suh": torch.ones((hidden,), dtype=torch.float16),
                f"{prefix}.svh": torch.ones((total_n,), dtype=torch.float16),
                f"{prefix}.mul1": torch.tensor([0x83DCD12D], dtype=torch.int64),
            }

        def _copy(self, dst, src, *, numeric=True) -> None:
            del dst, src, numeric
            events.append("copy")

        def load_tensors(self, names, *, temporary=None):
            del temporary
            return tuple(self._sources[n] for n in names)

    def _fake_prepare(trellis, suh, svh, **kwargs):
        del trellis, suh, svh, kwargs
        events.append("prepare")
        return SimpleNamespace(prepared=True)

    monkeypatch.setattr(ergo_exl3, "prepare_trellis_linear_weight", _fake_prepare)
    monkeypatch.setattr(ergo_exl3, "persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))

    loader = _FakeLoader()
    ergo_exl3.load_ergo_exl3_wqkv(
        loader,
        prefix,
        bits=bits,
        hidden=hidden,
        q_total=q_total,
        kv_total=kv_total,
        q0=0,
        q1=q_heads,
        k0=0,
        k1=kv_heads,
        dim=dim,
    )
    assert events[-2:] == ["flush", "prepare"]
    assert events.count("copy") >= 6

    events.clear()
    ergo_exl3.load_ergo_exl3_kv_from_wqkv(
        loader,
        prefix,
        bits=bits,
        hidden=hidden,
        q_total=q_total,
        kv_total=kv_total,
        k0=0,
        k1=kv_heads,
        dim=dim,
    )
    assert events[-2:] == ["flush", "prepare"]
    assert events.count("copy") >= 4


def test_trellis_linear_projection_unfinalized_and_c_tmp_spec_validation(monkeypatch) -> None:
    from types import SimpleNamespace

    from hyperflare_recipes.components import linear as linear_mod

    finalizers: list = []

    class _FakePlan:
        def __init__(self, scratch_specs):
            self._scratch_specs = scratch_specs

        def request(self, **kwargs):
            return kwargs

        def memory_requirements(self):
            return SimpleNamespace(scratch=self._scratch_specs)

    class _FakeTrellisLinear:
        @staticmethod
        def query_from_weight(*args, **kwargs):
            del args, kwargs
            return SimpleNamespace()

        def __init__(self, scratch_specs):
            self._plan = _FakePlan(scratch_specs)

        def plan(self, *args, **kwargs):
            del args, kwargs
            return self._plan

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(linear_mod, "declare", lambda session, reqs: None)
    monkeypatch.setattr(
        linear_mod,
        "register_finalizer",
        lambda session, fn, workspace=None: finalizers.append(fn),
    )

    packed = SimpleNamespace(
        in_features=128,
        out_features=128,
        params_dtype=torch.float16,
        suh=torch.ones((128,), dtype=torch.float16),
        svh=torch.ones((128,), dtype=torch.float16),
        scale=torch.ones((1,), dtype=torch.uint8),
        global_scale=torch.ones((1,), dtype=torch.float32),
    )
    weight = SimpleNamespace(packed=packed)
    source = torch.zeros((16, 128), dtype=torch.bfloat16)
    output = torch.zeros((16, 128), dtype=torch.bfloat16)

    def _build(name: str, scratch_specs):
        import b12x.gemm

        finalizers.clear()
        monkeypatch.setattr(b12x.gemm, "trellis_linear", _FakeTrellisLinear(scratch_specs))
        return linear_mod.TrellisLinearProjection(
            session=SimpleNamespace(),
            name=name,
            weight=weight,
            source=source,
            output=output,
        )

    # Unfinalized bound projection fails closed.
    bound = _build("proj_bound", (SimpleNamespace(name="trellis_linear.c_tmp", nbytes=64),))
    with pytest.raises(RuntimeError, match="projection requires preparation before execution"):
        bound(source)

    # Unfinalized functional projection fails closed.
    func = _build("proj_func", (SimpleNamespace(name="trellis_linear.c_tmp", nbytes=64),))
    func.functional(session=SimpleNamespace())
    assert func.c_tmp_elements is None
    with pytest.raises(
        RuntimeError, match="functional projection requires preparation before execution"
    ):
        func(source, output=output)

    # Missing, zero, and misaligned c_tmp scratch specs fail with contextual ValueError.
    for label, specs in (
        ("missing", ()),
        ("zero", (SimpleNamespace(name="trellis_linear.c_tmp", nbytes=0),)),
        ("misaligned", (SimpleNamespace(name="trellis_linear.c_tmp", nbytes=6),)),
    ):
        _build(f"proj_{label}", specs)
        with pytest.raises(ValueError, match=f"proj_{label}:.*trellis_linear\\.c_tmp"):
            finalizers[-1]()


def test_trellis_linear_projection_shares_single_benchmark_fixture(monkeypatch) -> None:
    from types import SimpleNamespace

    from hyperflare_recipes.components import linear as linear_mod

    requests: list = []
    cache: dict = {}
    lookups: list = []

    def _benchmark_resource(session, key, factory):
        del session
        lookups.append(key)
        if key not in cache:
            # Mirror RecordedPreparationSession.benchmark_resource: a key miss retires the
            # active fixture, so separate operand and scratch keys evict each other.
            cache.clear()
            cache[key] = factory()
        return cache[key]

    class _FakePlan:
        def request(self, **kwargs):
            return kwargs

        def memory_requirements(self):
            return SimpleNamespace(scratch=(SimpleNamespace(name="trellis_linear.c_tmp", nbytes=64),))

    class _FakeTrellisLinear:
        @staticmethod
        def query_from_weight(*args, **kwargs):
            del args, kwargs
            return SimpleNamespace()

        def plan(self, *args, **kwargs):
            del args, kwargs
            return _FakePlan()

    monkeypatch.setattr(linear_mod, "benchmark_resource", _benchmark_resource)
    monkeypatch.setattr(linear_mod, "declare", lambda session, reqs: requests.extend(reqs))
    monkeypatch.setattr(linear_mod, "register_finalizer", lambda session, fn, workspace=None: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    import b12x.gemm

    monkeypatch.setattr(b12x.gemm, "trellis_linear", _FakeTrellisLinear())

    packed = SimpleNamespace(
        in_features=128,
        out_features=128,
        params_dtype=torch.float16,
        suh=torch.ones((128,), dtype=torch.float16),
        svh=torch.ones((128,), dtype=torch.float16),
        scale=torch.ones((1,), dtype=torch.uint8),
        global_scale=torch.ones((1,), dtype=torch.float32),
    )
    weight = SimpleNamespace(packed=packed)
    source = torch.zeros((16, 128), dtype=torch.bfloat16)
    output = torch.zeros((16, 128), dtype=torch.bfloat16)
    linear_mod.TrellisLinearProjection(
        session=SimpleNamespace(),
        name="trellis_shared_fixture",
        weight=weight,
        source=source,
        output=output,
    )
    request, = requests
    runs: list = []

    def _run(*args, **kwargs):
        runs.append((args, kwargs))

    state = SimpleNamespace(c_tmp_elements=16, run=_run)
    first = request["benchmark_call"](state)
    second = request["benchmark_call"](state)
    assert first.owners[0] is weight and second.owners[0] is weight
    assert first.owners[1] is second.owners[1]
    assert len(cache) == 1
    assert {key[0] for key in lookups} == {"trellis_linear.fixture"}

    serve = request["prepare_call"](state)
    assert serve.owners == (weight,)
    first.run()
    second.run()
    serve.run()
    assert runs[0][0][0] is runs[1][0][0]
    assert runs[0][0][0].untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
    for name in ("gemm_output", "rotated_f16", "c_tmp"):
        assert runs[0][1][name] is runs[1][1][name]
        assert runs[2][1][name] is runs[0][1][name]
    assert runs[2][0][0] is source
    assert runs[2][1]["output"] is output
