# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, planning, weight catalog, tokenization, and miniature numerical parity tests for qwen3_embedding."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import pytest
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.qwen3_embedding.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.qwen3_embedding.config import (
    BF16_DEVICE_BYTES,
    DEFAULT_CONTEXT,
    DEFAULT_MAX_CONCURRENCY,
    ENDOFTEXT_TOKEN_ID,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    MAX_POSITION_EMBEDDINGS,
    MXFP8_DEVICE_BYTES,
    NUM_ATTENTION_HEADS,
    NUM_HIDDEN_LAYERS,
    NUM_KEY_VALUE_HEADS,
    PINNED_REPOSITORY,
    PINNED_REVISION,
    RMS_NORM_EPS,
    ROPE_THETA,
    STORED_BYTES,
    VOCAB_SIZE,
    Qwen3EmbeddingConfig,
    encode_buckets_for,
    frontend_contract,
    matches_qwen3_embedding_config,
    prepare_frontend_settings,
    prepare_model_contract,
    runtime_assets,
)
from hyperflare_recipes.recipes.qwen3_embedding.model import (
    COMPLETION_FRAMES,
    COMPLETION_RECORD_WORDS,
    STATUS_COMPLETED,
    EncodeIOBuffers,
    Qwen3EmbeddingLayerWeights,
    Qwen3EmbeddingWeights,
    _detect_weight_prefix,
    assemble_weights_from_reader,
    build_cu_seqlens,
    declare_qwen3_embedding_weights,
    eager_encode_step,
    publish_encode_completion,
)
from hyperflare_recipes.recipes.qwen3_embedding.recipe import (
    RECIPE,
    Qwen3EmbeddingParameters,
)
from ignition import planning
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.components.capacity import request_capacity
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.core_proto import serving
from ignition.preparation.encode import encode_server_config
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import PromptEncoder
from ignition.preparation.rebuild_manifest import (
    declared_views,
    rebuild_weights_metadata,
    weight_payload_declaration,
)


def _valid_config_dict(**overrides) -> dict:
    base = {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "bos_token_id": ENDOFTEXT_TOKEN_ID,
        "eos_token_id": 151645,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "max_position_embeddings": MAX_POSITION_EMBEDDINGS,
        "model_type": "qwen3",
        "num_attention_heads": NUM_ATTENTION_HEADS,
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "num_key_value_heads": NUM_KEY_VALUE_HEADS,
        "rms_norm_eps": RMS_NORM_EPS,
        "rope_scaling": None,
        "rope_theta": ROPE_THETA,
        "torch_dtype": "bfloat16",
        "use_sliding_window": False,
        "vocab_size": VOCAB_SIZE,
    }
    base.update(overrides)
    return base


def _write_qwen3_embedding_fixture(
    directory: Path,
    *,
    config_overrides: dict | None = None,
    pooling_overrides: dict | None = None,
    suffix_token_id: int = ENDOFTEXT_TOKEN_ID,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    cfg = _valid_config_dict(**(config_overrides or {}))
    (directory / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": STORED_BYTES}}),
        encoding="utf-8",
    )
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": None, "eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>"}),
        encoding="utf-8",
    )
    tokenizer_json = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": {"a": 0, "<|endoftext|>": suffix_token_id}, "merges": []},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
            ],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}},
                {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
            ],
            "special_tokens": {
                "<|endoftext|>": {"id": "<|endoftext|>", "ids": [suffix_token_id], "tokens": ["<|endoftext|>"]}
            },
        },
    }
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer_json), encoding="utf-8")
    pooling_dir = directory / "1_Pooling"
    pooling_dir.mkdir(exist_ok=True)
    pooling = {
        "word_embedding_dimension": cfg["hidden_size"],
        "pooling_mode_cls_token": False,
        "pooling_mode_mean_tokens": False,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
        "pooling_mode_weightedmean_tokens": False,
        "pooling_mode_lasttoken": True,
        "include_prompt": True,
    }
    if pooling_overrides:
        pooling.update(pooling_overrides)
    (pooling_dir / "config.json").write_text(json.dumps(pooling), encoding="utf-8")
    return directory


def _parse_params(*argv: str) -> Qwen3EmbeddingParameters:
    resolved = resolve("qwen3-embedding-4b")
    args = parse_args(["export", "qwen3-embedding-4b", *argv], recipes=recipes())
    return resolve_parameters(resolved, args)


def _matryoshka_project_reference(vector: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Reproduce Helios ``helios/src/server/embeddings.rs:matryoshka_project`` (f64 norm -> f32)."""
    if target_dim >= vector.shape[-1]:
        return vector
    sliced = vector[..., :target_dim].to(torch.float64)
    norm = torch.linalg.vector_norm(sliced, ord=2, dim=-1, keepdim=True)
    normalized = torch.where(norm > 0.0, sliced / norm, torch.zeros_like(sliced))
    return normalized.to(torch.float32)


def test_recipe_declaration_and_checkpoint_resolution(tmp_path):
    resolved = resolve("qwen3-embedding-4b")
    assert resolved.recipe is RECIPE
    assert resolved.checkpoint.alias == "qwen3-embedding-4b"
    assert resolved.checkpoint.repository == PINNED_REPOSITORY
    assert resolved.checkpoint.revision == PINNED_REVISION
    assert resolved.checkpoint.stored_bytes == STORED_BYTES == 8_043_548_672
    assert resolved.checkpoint.device_bytes == BF16_DEVICE_BYTES == 8_043_548_672
    assert resolved.checkpoint.online_quantized_device_bytes["mxfp8"] == MXFP8_DEVICE_BYTES == 4_637_315_072
    assert resolve(PINNED_REPOSITORY).checkpoint is resolved.checkpoint
    assert resolve(f"{PINNED_REPOSITORY}@{PINNED_REVISION}").checkpoint is resolved.checkpoint

    assert RECIPE.sampling_defaults is None
    assert RECIPE.page_tokens == 0
    assert RECIPE.verification_rows == 0
    assert RECIPE.tensor_parallel == (1,)
    assert RECIPE.context == DEFAULT_CONTEXT == 8_192
    assert RECIPE.concurrency == DEFAULT_MAX_CONCURRENCY == 16
    assert RECIPE.max_concurrency == 64
    assert RECIPE.ranks[1].graph_bytes == 5 << 30

    local = _write_qwen3_embedding_fixture(tmp_path / "valid_local")
    local_resolved = resolve(str(local))
    assert local_resolved.recipe is RECIPE

    short_ctx = _write_qwen3_embedding_fixture(
        tmp_path / "short_ctx",
        config_overrides={"max_position_embeddings": 2048},
    )
    assert resolve(str(short_ctx)).checkpoint.context == 2048

    wrong_dim = _write_qwen3_embedding_fixture(
        tmp_path / "wrong_dim",
        config_overrides={"hidden_size": 2048},
    )
    with pytest.raises(UsageError, match="Qwen3-Embedding-4B"):
        resolve(str(wrong_dim))

    wrong_pool = _write_qwen3_embedding_fixture(
        tmp_path / "wrong_pool",
        pooling_overrides={"pooling_mode_lasttoken": False, "pooling_mode_mean_tokens": True},
    )
    with pytest.raises(UsageError, match="pooling_mode_lasttoken"):
        resolve(str(wrong_pool))


def test_config_validation_and_post_processor_suffix_detection(tmp_path):
    snapshot = _write_qwen3_embedding_fixture(tmp_path / "snap")
    cfg = Qwen3EmbeddingConfig.load(snapshot)
    assert cfg.hidden_size == HIDDEN_SIZE
    assert cfg.num_hidden_layers == NUM_HIDDEN_LAYERS
    assert cfg.suffix_token_id == ENDOFTEXT_TOKEN_ID
    assert cfg.pad_token_id == ENDOFTEXT_TOKEN_ID

    assert matches_qwen3_embedding_config(_valid_config_dict(architectures=["Qwen3Model"]))
    assert not matches_qwen3_embedding_config(_valid_config_dict(attention_bias=True))
    assert not matches_qwen3_embedding_config(_valid_config_dict(use_sliding_window=True))

    mismatch = _write_qwen3_embedding_fixture(tmp_path / "mismatch", suffix_token_id=151645)
    with pytest.raises(ValueError, match="post_processor suffix token"):
        Qwen3EmbeddingConfig.load(mismatch)

    null_ids = _write_qwen3_embedding_fixture(
        tmp_path / "null_ids",
        config_overrides={"pad_token_id": None, "bos_token_id": None},
    )
    null_cfg = Qwen3EmbeddingConfig.load(null_ids)
    assert null_cfg.pad_token_id == ENDOFTEXT_TOKEN_ID
    assert null_cfg.suffix_token_id == ENDOFTEXT_TOKEN_ID


def test_parameters_cli_manifest_and_stateless_memory_planning(tmp_path):
    checkpoint = RECIPE.checkpoints[0]
    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=checkpoint,
        defaults=RECIPE.parameters,
    )
    sm120_32gb = (planning.Gpu(0, "NVIDIA RTX 5090", "GPU-0000", 32 << 30, 31 << 30, (12, 0)),)
    sm120_96gb = (planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0001", 96 << 30, 95 << 30, (12, 0)),)

    default_params = _parse_params()
    assert default_params.quantization == "bf16"
    assert default_params.max_sequence_tokens is None
    manifest_map = {k: v for k, _scope, v in default_params.manifest_parameters(ctx)}
    assert manifest_map["quantization"] == "bf16"
    default_repro = default_params.reproduction_args(ctx)
    assert "--quantization" not in default_repro
    assert "--max-sequence-tokens" not in default_repro

    bf16_plan = planning.fit(RECIPE, checkpoint, sm120_32gb, parameters=default_params, reserve_bytes=0)
    assert bf16_plan.fits is True
    assert bf16_plan.world_size == 1
    assert bf16_plan.pages == 0
    assert bf16_plan.tokens == 0
    assert bf16_plan.cache_states == 0
    assert bf16_plan.context == 8_192
    assert bf16_plan.weights_bytes == BF16_DEVICE_BYTES
    assert bf16_plan.graph_bytes == 5 << 30

    bf16_32k_plan = planning.fit(
        RECIPE,
        checkpoint,
        sm120_96gb,
        parameters=_parse_params("--max-sequence-tokens", "32768"),
        reserve_bytes=0,
    )
    assert bf16_32k_plan.fits is True
    assert bf16_32k_plan.context == 32_768
    assert bf16_32k_plan.graph_bytes == 8 << 30

    bf16_40k_plan = planning.fit(
        RECIPE,
        checkpoint,
        sm120_96gb,
        parameters=_parse_params("--max-sequence-tokens", "40960"),
        reserve_bytes=0,
    )
    assert bf16_40k_plan.fits is True
    assert bf16_40k_plan.context == 40_960
    assert bf16_40k_plan.graph_bytes == 19 << 29  # 9.5 GiB

    bf16_8k_plan = bf16_plan

    # Short-context replacement checkpoint (max_position_embeddings=2048) scales down to 5.0 GiB graph_bytes.
    short_dir = _write_qwen3_embedding_fixture(
        tmp_path / "short_2048",
        config_overrides={"max_position_embeddings": 2048},
    )
    short_resolved = resolve(str(short_dir))
    assert short_resolved.checkpoint.context == 2048
    short_plan = planning.fit(
        RECIPE,
        short_resolved.checkpoint,
        sm120_32gb,
        parameters=default_params,
        reserve_bytes=0,
    )
    assert short_plan.fits is True
    assert short_plan.context == 2048
    assert short_plan.graph_bytes == 5 << 30

    # Mid-context replacement checkpoint (max_position_embeddings=16384, between DEFAULT_CONTEXT=8192
    # and MAX_POSITION_EMBEDDINGS=40960) keeps default 8,192 context and 5.0 GiB graph budget under
    # default CLI flags, expands cleanly under explicit 16,384, and rejects explicit 32,768.
    mid_dir = _write_qwen3_embedding_fixture(
        tmp_path / "mid_16384",
        config_overrides={"max_position_embeddings": 16384},
    )
    mid_resolved = resolve(str(mid_dir))
    assert mid_resolved.checkpoint.context == 16384
    mid_default_plan = planning.fit(
        RECIPE,
        mid_resolved.checkpoint,
        sm120_32gb,
        parameters=default_params,
        reserve_bytes=0,
    )
    assert mid_default_plan.context == 8_192
    assert mid_default_plan.graph_bytes == 5 << 30
    mid_16k_plan = planning.fit(
        RECIPE,
        mid_resolved.checkpoint,
        sm120_32gb,
        parameters=_parse_params("--max-sequence-tokens", "16384"),
        reserve_bytes=0,
    )
    assert mid_16k_plan.context == 16_384
    assert mid_16k_plan.graph_bytes == 8 << 30
    too_long_for_mid = _parse_params("--max-sequence-tokens", "32768")
    with pytest.raises(UsageError, match="exceeds"):
        planning.fit(
            RECIPE,
            mid_resolved.checkpoint,
            sm120_96gb,
            parameters=too_long_for_mid,
            reserve_bytes=0,
        )

    # 16K context at concurrency 16 expands max_packed_tokens to 32,768 (8.0 GiB graph_bytes).
    params_16k = _parse_params("--max-sequence-tokens", "16384")
    plan_16k = planning.fit(RECIPE, checkpoint, sm120_32gb, parameters=params_16k, reserve_bytes=0)
    assert plan_16k.graph_bytes == (8 << 30) > bf16_8k_plan.graph_bytes

    mxfp8_default_params = _parse_params("--quantization", "mxfp8", "--native-dense-activations")
    mxfp8_default_plan = planning.fit(
        RECIPE,
        checkpoint,
        sm120_32gb,
        parameters=mxfp8_default_params,
        reserve_bytes=0,
    )
    assert mxfp8_default_plan.fits is True
    assert mxfp8_default_plan.weights_bytes == MXFP8_DEVICE_BYTES
    assert mxfp8_default_plan.weights_bytes < bf16_plan.weights_bytes
    assert mxfp8_default_plan.context == 8_192
    assert mxfp8_default_plan.graph_bytes == 5 << 30

    mxfp8_params = _parse_params(
        "--quantization",
        "mxfp8",
        "--max-sequence-tokens",
        "32768",
        "--native-dense-activations",
    )
    assert mxfp8_params.quantization == "mxfp8"
    assert mxfp8_params.max_sequence_tokens == 32_768
    assert mxfp8_params.native_dense_activations.enabled is True
    repro = mxfp8_params.reproduction_args(ctx)
    assert "--quantization" in repro
    assert "--max-sequence-tokens" in repro
    assert "--native-dense-activations" in repro
    hydrated = RECIPE.parameters.from_manifest(
        {k: v for k, _scope, v in mxfp8_params.manifest_parameters(ctx)}
    )
    assert hydrated.quantization == "mxfp8"
    assert hydrated.max_sequence_tokens == 32_768
    assert mxfp8_params.to_dict(ctx)["max_sequence_tokens"] == 32_768

    mxfp8_32k_plan = planning.fit(RECIPE, checkpoint, sm120_32gb, parameters=mxfp8_params, reserve_bytes=0)
    assert mxfp8_32k_plan.fits is True
    assert mxfp8_32k_plan.context == 32_768
    assert mxfp8_32k_plan.graph_bytes == 8 << 30

    params_40k = _parse_params("--quantization", "mxfp8", "--max-sequence-tokens", "40960")
    plan_40k = planning.fit(RECIPE, checkpoint, sm120_32gb, parameters=params_40k, reserve_bytes=0)
    assert plan_40k.fits is True
    assert plan_40k.context == 40_960
    assert plan_40k.graph_bytes == (19 << 29) > mxfp8_default_plan.graph_bytes

    for bad_args in (
        ("--max-sequence-tokens", "100"),
        ("--max-sequence-tokens", "0"),
        ("--max-sequence-tokens", "40961"),
    ):
        with pytest.raises(UsageError, match="--max-sequence-tokens"):
            _parse_params(*bad_args)


@pytest.mark.parametrize(
    "context,max_active",
    [
        (8192, 16),
        (32768, 16),
        (40960, 16),
        (8192, 64),
        (4096, 6),
        (64, 1),
    ],
)
def test_encode_bucket_catalog_and_contract_validation(tmp_path, context, max_active):
    snapshot = _write_qwen3_embedding_fixture(tmp_path / f"snap_{context}_{max_active}")
    cfg = Qwen3EmbeddingConfig.load(snapshot)
    buckets = encode_buckets_for(context, max_active)
    assert buckets
    assert max(t for _, t, _ in buckets) == context
    assert max(b for b, _, _ in buckets) == max_active

    if (context, max_active) == (8192, 16):
        assert len(buckets) == 16
        assert sorted({p for _, _, p in buckets}) == [128, 512, 1024, 2048, 4096, 8192, 16384]
    elif (context, max_active) == (32768, 16):
        assert len(buckets) == 20
        assert sorted({p for _, _, p in buckets}) == [128, 512, 1024, 2048, 4096, 8192, 16384, 32768]
        assert {(1, 16384, 16384), (4, 16384, 32768), (1, 32768, 32768), (4, 32768, 32768)}.issubset(buckets)
    elif (context, max_active) == (40960, 16):
        assert len(buckets) == 22
        assert sorted({p for _, _, p in buckets}) == [128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 40960]
        assert {(1, 40960, 40960), (4, 40960, 40960)}.issubset(buckets)

    for batch_cap, seq_cap, packed_cap in buckets:
        assert 1 <= batch_cap <= max_active <= 64
        assert 1 <= seq_cap <= context <= MAX_POSITION_EMBEDDINGS
        assert max(batch_cap, seq_cap) <= packed_cap <= batch_cap * seq_cap

    max_packed = max(p for _, _, p in buckets)
    max_batch = max(b for b, _, _ in buckets)
    req_slots = request_capacity(max_active)
    assert req_slots >= max_active

    io = EncodeIOBuffers(
        token_ids=torch.full((max_packed,), ENDOFTEXT_TOKEN_ID, dtype=torch.int32),
        positions=torch.zeros((max_packed,), dtype=torch.int32),
        query_lengths=torch.zeros((req_slots,), dtype=torch.int32),
        row_generations=torch.zeros((req_slots,), dtype=torch.int64),
        live_rows=torch.zeros((1,), dtype=torch.int32),
        frame_index=torch.zeros((1,), dtype=torch.int32),
        submission_sequence=torch.zeros((1,), dtype=torch.int64),
        completion_records=torch.zeros((COMPLETION_FRAMES, req_slots, COMPLETION_RECORD_WORDS), dtype=torch.int64),
        cu_seqlens=torch.zeros((max_batch + 1,), dtype=torch.int32),
        bucket_outputs={
            b: torch.zeros((b, HIDDEN_SIZE), dtype=torch.float32)
            for b in sorted({b for b, _, _ in buckets})
        },
        request_slots=req_slots,
    )
    buffers = io.execution_buffers()
    signatures = {
        f"encode_b{b}_t{t}_p{p}": GraphSignature(
            kind="encode",
            batch_capacity=b,
            token_capacity=t,
            packed_token_capacity=p,
            inputs=("live_rows", "row_generations", "query_lengths", "token_ids", "positions"),
            output_bindings=(OutputReadback(f"embeddings_b{b}", rank_zero_only=True),),
        )
        for b, t, p in buckets
    }
    for sig in signatures.values():
        for inp in sig.inputs:
            assert inp in buffers
        assert sig.output_bindings[0].buffer_name in buffers

    source = encode_server_config(
        model_id=RECIPE.served_model_name,
        identity=PINNED_REVISION,
        model_contract=prepare_model_contract(signatures, cfg),
        max_sequence_tokens=context,
        frontend=prepare_frontend_settings(snapshot),
        assets={"tokenizer": {}},
        max_active=max_active,
        served_names=(RECIPE.checkpoints[0].alias,),
    )
    index = pb.ModelIndex()
    serving(index, source)
    assert len(index.contract.model_contract.graphs) == len(buckets)

    prep_cfg = PreparationConfig(
        parameters=Qwen3EmbeddingParameters(
            max_concurrency=max_active,
            max_concurrency_limit=64,
            prefill_chunk=context,
            max_sequence_tokens=context,
        ),
        context=context,
    )
    assert prep_cfg.max_active == max_active
    assert prep_cfg.resolved_buckets() == buckets


def test_helios_model_contract_and_native_protobuf_round_trip(tmp_path):
    snapshot = _write_qwen3_embedding_fixture(tmp_path / "snap")
    cfg = Qwen3EmbeddingConfig.load(snapshot)
    buckets = encode_buckets_for(DEFAULT_CONTEXT, DEFAULT_MAX_CONCURRENCY)
    signatures = {
        f"encode_b{b}_t{t}_p{p}": GraphSignature(
            kind="encode",
            batch_capacity=b,
            token_capacity=t,
            packed_token_capacity=p,
            inputs=("live_rows", "row_generations", "query_lengths", "token_ids", "positions"),
            output_bindings=(OutputReadback(f"embeddings_b{b}", rank_zero_only=True),),
        )
        for b, t, p in buckets
    }
    contract = prepare_model_contract(signatures, cfg)
    assert contract["vocabulary"] == 0
    assert contract["input_vocabulary"] == VOCAB_SIZE
    assert contract["cache"]["page_tokens"] == 0
    assert contract["frontend"] == frontend_contract(cfg)
    assert contract["frontend"]["encode"]["single_prefix_tokens"] == []
    assert contract["frontend"]["encode"]["single_suffix_tokens"] == [ENDOFTEXT_TOKEN_ID]
    assert contract["frontend"]["encode"]["allow_pretokenized"] is True

    assets = runtime_assets(snapshot)
    assert set(assets) == {"tokenizer"}
    assert len(assets["tokenizer"]["sha256"]) == 64

    source = encode_server_config(
        model_id=RECIPE.served_model_name,
        identity=PINNED_REVISION,
        model_contract=contract,
        max_sequence_tokens=DEFAULT_CONTEXT,
        frontend=prepare_frontend_settings(snapshot),
        assets={"tokenizer": {}},
        max_active=DEFAULT_MAX_CONCURRENCY,
        served_names=(RECIPE.checkpoints[0].alias,),
    )
    assert "sampling_defaults" not in source

    index = pb.ModelIndex()
    serving(index, source)
    restored = pb.ModelIndex.FromString(index.SerializeToString())

    assert restored.contract.model_id == PINNED_REPOSITORY
    assert list(restored.contract.served_names) == ["qwen3-embedding-4b"]
    assert restored.contract.max_sequence_tokens == DEFAULT_CONTEXT
    assert restored.contract.page_tokens == 0
    assert restored.contract.pages == 0
    assert restored.contract.state_rows == 0
    assert restored.contract.snapshots == 0
    assert restored.contract.model_contract.vocabulary == 0
    assert restored.contract.model_contract.input_vocabulary == VOCAB_SIZE
    assert restored.contract.model_contract.cache.page_tokens == 0
    assert not restored.HasField("sampling_defaults")
    assert restored.frontend.prompt_encoder == int(PromptEncoder.PROMPT_RAW_TEXT)
    assert list(restored.contract.model_contract.frontend.encode.single_prefix_tokens) == []
    assert list(restored.contract.model_contract.frontend.encode.single_suffix_tokens) == [ENDOFTEXT_TOKEN_ID]
    assert restored.contract.model_contract.frontend.encode.allow_pretokenized is True
    assert len(restored.contract.model_contract.graphs) == len(buckets)
    default_variants = [graph.outputs[0].default_variant for graph in restored.contract.model_contract.graphs]
    assert default_variants == [True] + [False] * (len(buckets) - 1)
    for graph in restored.contract.model_contract.graphs:
        assert graph.kind == pb.ENCODE
        assert len(graph.outputs) == 1
        assert graph.outputs[0].kind == pb.EMBEDDING_F32


def test_cached_qwen3_embedding_tokenizer_matches_tei_endoftext_framing():
    from tokenizers import Tokenizer

    snapshot = (
        Path.home()
        / ".cache/huggingface/hub"
        / f"models--{PINNED_REPOSITORY.replace('/', '--')}"
        / "snapshots"
        / PINNED_REVISION
    )
    tok_file = snapshot / "tokenizer.json"
    if not tok_file.is_file():
        pytest.skip("Qwen/Qwen3-Embedding-4B tokenizer.json is not cached locally")

    cfg = Qwen3EmbeddingConfig.load(snapshot)
    assert cfg.suffix_token_id == ENDOFTEXT_TOKEN_ID
    tokenizer = Tokenizer.from_file(str(tok_file))
    samples = [
        "What is the capital of China?",
        "La mémoire Honcho stocke des vecteurs denses de dimension 1536 et 2560.",
        "def matryoshka_project(vec, dim): return vec[:dim] / norm(vec[:dim])",
        "Long retrieval passage. " * 250,
    ]
    for sample in samples:
        ordinary = tokenizer.encode(sample, add_special_tokens=False).ids
        framed = list(ordinary) + [cfg.suffix_token_id]
        with_post_processor = tokenizer.encode(sample, add_special_tokens=True).ids
        assert framed == with_post_processor
        assert framed[-1] == ENDOFTEXT_TOKEN_ID


@pytest.mark.parametrize("prefix", ["", "model."])
def test_checkpoint_inspection_weight_assembly_and_semantic_declarations_on_cpu(tmp_path, prefix):
    mini_cfg = Qwen3EmbeddingConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=512,
        pad_token_id=120,
        suffix_token_id=120,
    )
    snap = tmp_path / f"mini_{prefix.rstrip('.') or 'plain'}"
    snap.mkdir(parents=True)

    tensors: dict[str, torch.Tensor] = {
        f"{prefix}embed_tokens.weight": torch.randn((128, 64), dtype=torch.bfloat16),
        f"{prefix}norm.weight": torch.ones((64,), dtype=torch.bfloat16),
    }
    for idx in range(2):
        lp = f"{prefix}layers.{idx}."
        tensors[f"{lp}input_layernorm.weight"] = torch.ones((64,), dtype=torch.bfloat16)
        tensors[f"{lp}self_attn.q_proj.weight"] = torch.randn((64, 64), dtype=torch.bfloat16)
        tensors[f"{lp}self_attn.k_proj.weight"] = torch.randn((32, 64), dtype=torch.bfloat16)
        tensors[f"{lp}self_attn.v_proj.weight"] = torch.randn((32, 64), dtype=torch.bfloat16)
        tensors[f"{lp}self_attn.q_norm.weight"] = torch.ones((16,), dtype=torch.bfloat16)
        tensors[f"{lp}self_attn.k_norm.weight"] = torch.ones((16,), dtype=torch.bfloat16)
        tensors[f"{lp}self_attn.o_proj.weight"] = torch.randn((64, 64), dtype=torch.bfloat16)
        tensors[f"{lp}post_attention_layernorm.weight"] = torch.ones((64,), dtype=torch.bfloat16)
        tensors[f"{lp}mlp.gate_proj.weight"] = torch.randn((128, 64), dtype=torch.bfloat16)
        tensors[f"{lp}mlp.up_proj.weight"] = torch.randn((128, 64), dtype=torch.bfloat16)
        tensors[f"{lp}mlp.down_proj.weight"] = torch.randn((64, 128), dtype=torch.bfloat16)

    shard_name = "model.safetensors"
    save_file(tensors, str(snap / shard_name))
    total_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    (snap / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": total_bytes},
                "weight_map": {name: shard_name for name in tensors},
            }
        ),
        encoding="utf-8",
    )

    manifest = inspect_indexed_checkpoint(snap)
    assert _detect_weight_prefix(manifest) == prefix
    stored = load_file(str(snap / shard_name), device="cpu")
    loaded = assemble_weights_from_reader(
        mini_cfg,
        lambda name, *, temporary=False: stored[name],
        prefix=prefix,
        quantization="bf16",
        persistent=False,
    )
    assert loaded.embed_tokens.shape == (128, 64)
    assert loaded.norm.shape == (64,)
    assert len(loaded.layers) == 2
    assert loaded.layers[0].qkv.shape == (128, 64)
    assert loaded.layers[0].mlp.gate_up.shape == (256, 64)
    assert loaded.layers[0].mlp.down.shape == (64, 128)

    declaration = declare_qwen3_embedding_weights(loaded)
    views = list(declared_views(declaration))
    groups = {group for _, _, _, group, _ in views}
    assert groups == {"misc", "layer-000", "layer-001"}
    payload = weight_payload_declaration(declaration)
    assert len(payload["views"]) == 2 + 2 * 8
    catalog = rebuild_weights_metadata(declaration)
    assert catalog["unavailable"] == []

    bad_stored = dict(stored)
    bad_stored[f"{prefix}norm.weight"] = torch.ones((32,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="expected shape"):
        assemble_weights_from_reader(
            mini_cfg,
            lambda name, *, temporary=False: bad_stored[name],
            prefix=prefix,
            quantization="bf16",
            persistent=False,
        )


def _weights_from_hf_qwen3(hf_model: Qwen3Model) -> Qwen3EmbeddingWeights:
    state = hf_model.state_dict()
    layers = []
    for idx in range(hf_model.config.num_hidden_layers):
        lp = f"layers.{idx}."
        qkv = torch.cat(
            (
                state[f"{lp}self_attn.q_proj.weight"],
                state[f"{lp}self_attn.k_proj.weight"],
                state[f"{lp}self_attn.v_proj.weight"],
            ),
            dim=0,
        ).contiguous()
        gate_up = torch.cat(
            (
                state[f"{lp}mlp.gate_proj.weight"],
                state[f"{lp}mlp.up_proj.weight"],
            ),
            dim=0,
        ).contiguous()
        layers.append(
            Qwen3EmbeddingLayerWeights(
                input_norm=state[f"{lp}input_layernorm.weight"].contiguous(),
                qkv=qkv,
                q_norm=state[f"{lp}self_attn.q_norm.weight"].contiguous(),
                k_norm=state[f"{lp}self_attn.k_norm.weight"].contiguous(),
                o_proj=state[f"{lp}self_attn.o_proj.weight"].contiguous(),
                post_attention_norm=state[f"{lp}post_attention_layernorm.weight"].contiguous(),
                mlp=MLPWeights(
                    gate_up=gate_up,
                    down=state[f"{lp}mlp.down_proj.weight"].contiguous(),
                ),
            )
        )
    return Qwen3EmbeddingWeights(
        embed_tokens=state["embed_tokens.weight"].contiguous(),
        layers=tuple(layers),
        norm=state["norm.weight"].contiguous(),
    )


@pytest.mark.parametrize(
    "dtype,min_cosine,max_abs_tol",
    [
        (torch.float32, 0.999999, 1e-5),
        (torch.bfloat16, 0.99995, 5e-3),
    ],
)
@torch.no_grad()
def test_miniature_qwen3_numerical_parity_zero_leakage_matryoshka_and_completion(
    dtype,
    min_cosine,
    max_abs_tol,
):
    torch.manual_seed(20260417)
    pad_id = 250
    hf_cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_act="silu",
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        attention_bias=False,
        use_sliding_window=False,
        pad_token_id=pad_id,
        dtype="float32" if dtype == torch.float32 else "bfloat16",
    )
    hf_model = Qwen3Model(hf_cfg).to(dtype=dtype).eval()
    for name, param in hf_model.named_parameters():
        if "norm" in name:
            param.copy_((0.75 + 0.5 * torch.rand_like(param, dtype=torch.float32)).to(dtype))

    mini_cfg = Qwen3EmbeddingConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=512,
        pad_token_id=pad_id,
        suffix_token_id=pad_id,
    )
    weights = _weights_from_hf_qwen3(hf_model)

    seqs = [
        [11, 42, 87, 19, pad_id],                                       # len = 5
        [3, 99, 14, 71, 205, 8, 63, 129, 17, 54, 211, 31, pad_id],      # len = 13
        [144, 23, 7, pad_id],                                           # len = 4
    ]
    batch_cap, seq_cap, packed_cap = 4, 32, 64
    request_slots = 8

    # Canonical left-padded 2D Qwen3Model reference (SentenceTransformers / Transformers Qwen3-Embedding recipe).
    max_len = max(len(s) for s in seqs)
    left_padded_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for row, s in enumerate(seqs):
        left_padded_ids[row, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
        attn_mask[row, max_len - len(s) :] = 1
    hf_hidden = hf_model(input_ids=left_padded_ids, attention_mask=attn_mask).last_hidden_state
    hf_pooled = hf_hidden[:, -1, :]
    hf_expected = F.normalize(hf_pooled.to(torch.float32), p=2.0, dim=-1, eps=1e-12)

    def _pack_inputs(seq_list: list[list[int]], *, tail_fill_token: int, tail_fill_pos: int):
        token_ids = torch.full((packed_cap,), tail_fill_token, dtype=torch.int32)
        positions = torch.full((packed_cap,), tail_fill_pos, dtype=torch.int32)
        cursor = 0
        for s in seq_list:
            n = len(s)
            token_ids[cursor : cursor + n] = torch.tensor(s, dtype=torch.int32)
            positions[cursor : cursor + n] = torch.arange(n, dtype=torch.int32)
            cursor += n
        query_lengths = torch.tensor([len(seq_list[0]), len(seq_list[1]), len(seq_list[2]), 11, 9, 0, 0, 0], dtype=torch.int32)
        row_generations = torch.tensor([101, 102, 103, 999, 888, 0, 0, 0], dtype=torch.int64)
        return token_ids, positions, query_lengths, row_generations

    tok_a, pos_a, qlen_a, gen_a = _pack_inputs(seqs, tail_fill_token=pad_id, tail_fill_pos=0)
    live_rows = torch.tensor([3], dtype=torch.int32)
    frame_index = torch.tensor([1], dtype=torch.int32)
    submission_seq = torch.tensor([77], dtype=torch.int64)
    completion_records = torch.full(
        (COMPLETION_FRAMES, request_slots, COMPLETION_RECORD_WORDS),
        -55,
        dtype=torch.int64,
    )
    frame0_snapshot = completion_records[0].clone()
    out_buf = torch.full((batch_cap, 64), 9.0, dtype=torch.float32)

    emb_a, cu_a = eager_encode_step(
        mini_cfg,
        weights,
        token_ids=tok_a,
        positions=pos_a,
        query_lengths=qlen_a,
        live_rows=live_rows,
        row_generations=gen_a,
        frame_index=frame_index,
        submission_sequence=submission_seq,
        completion_records=completion_records,
        batch_cap=batch_cap,
        seq_cap=seq_cap,
        packed_cap=packed_cap,
        output=out_buf,
    )
    assert cu_a.tolist() == [0, 5, 18, 22, 22]
    assert torch.equal(emb_a, out_buf)

    for row in range(3):
        cos = F.cosine_similarity(emb_a[row : row + 1], hf_expected[row : row + 1]).item()
        max_diff = (emb_a[row] - hf_expected[row]).abs().max().item()
        norm = torch.linalg.vector_norm(emb_a[row]).item()
        assert cos > min_cosine, f"row {row} cosine {cos} <= {min_cosine}"
        assert max_diff < max_abs_tol, f"row {row} max_abs_diff {max_diff} >= {max_abs_tol}"
        assert math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-6)

        proj_actual = _matryoshka_project_reference(emb_a[row], 32)
        proj_expected = _matryoshka_project_reference(hf_expected[row], 32)
        proj_cos = F.cosine_similarity(proj_actual.unsqueeze(0), proj_expected.unsqueeze(0)).item()
        assert proj_cos > min_cosine
        assert math.isclose(torch.linalg.vector_norm(proj_actual).item(), 1.0, rel_tol=1e-6, abs_tol=1e-6)

    assert torch.all(emb_a[3] == 0.0)

    assert torch.equal(completion_records[0], frame0_snapshot)
    for slot, expected_len, expected_gen in ((0, 5, 101), (1, 13, 102), (2, 4, 103)):
        rec = completion_records[1, slot].tolist()
        assert rec == [
            expected_gen,       # 0: generation
            77,                 # 1: submission_sequence
            expected_len,       # 2: consumed_tokens
            0,                  # 3: generated_tokens
            -1,                 # 4: token_id
            STATUS_COMPLETED,   # 5: status == 2
            0,                  # 6: error_code
            0,                  # 7: reserved
            0,                  # 8: emitted_count
            0,                  # 9: offered_drafts
            0,                  # 10: accepted_drafts
            0,                  # 11: copy_offered_mask
            -1,                 # 12: model_reserved
            0,                  # 13: draft_cache_consumed
            0,                  # 14: padding
            1,                  # 15: verification_width
            -1,                 # 16: tokens[0]
        ]
    idle_expected = [0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, -1]
    for inactive_slot in range(3, request_slots):
        assert completion_records[1, inactive_slot].tolist() == idle_expected

    mutated_seqs = [
        seqs[0],
        [200, 199, 198, 197, 196, 195, 194, 193, 192, 191, 190, 189, pad_id],
        seqs[2],
    ]
    tok_b, pos_b, qlen_b, gen_b = _pack_inputs(mutated_seqs, tail_fill_token=177, tail_fill_pos=39)
    comp_b = torch.zeros_like(completion_records)
    emb_b, _ = eager_encode_step(
        mini_cfg,
        weights,
        token_ids=tok_b,
        positions=pos_b,
        query_lengths=qlen_b,
        live_rows=live_rows,
        row_generations=gen_b,
        frame_index=torch.tensor([0], dtype=torch.int32),
        submission_sequence=torch.tensor([78], dtype=torch.int64),
        completion_records=comp_b,
        batch_cap=batch_cap,
        seq_cap=seq_cap,
        packed_cap=packed_cap,
    )
    assert torch.equal(emb_a[0], emb_b[0]), "row 0 leaked across packed sequences or unused tail tokens"
    assert torch.equal(emb_a[2], emb_b[2]), "row 2 leaked from preceding row 1 or unused tail tokens"
    assert not torch.equal(emb_a[1], emb_b[1])
    assert torch.all(emb_b[3] == 0.0)


def test_varlen_attention_component_defaults_to_bidirectional_and_accepts_causal(monkeypatch):
    import hyperflare_recipes.components.varlen_attention as va_mod

    sig = inspect.signature(PreparedVarlenAttention.__init__)
    assert "causal" in sig.parameters
    assert sig.parameters["causal"].default is False

    q = torch.zeros((16, 4, 32), dtype=torch.bfloat16)
    k = torch.zeros((16, 2, 32), dtype=torch.bfloat16)
    v = torch.zeros((16, 2, 32), dtype=torch.bfloat16)
    cu = torch.tensor([0, 16], dtype=torch.int32)
    out = torch.zeros_like(q)

    with pytest.raises(TypeError, match="causal flag must be a bool"):
        PreparedVarlenAttention(
            q, k, v, cu, out, session=None, workspace=None, name="bad", causal=1  # type: ignore[arg-type]
        )

    recorded: dict[str, object] = {}

    class _FakePlan:
        def request(self, **kwargs):
            recorded["request_name"] = kwargs["name"]
            return "fake-req"

        @staticmethod
        def scratch_specs():
            return ()

    def _fake_plan(*args, **kwargs):
        recorded["plan_causal"] = kwargs["causal"]
        recorded["max_seqlen_q"] = kwargs["max_seqlen_q"]
        return _FakePlan()

    monkeypatch.setattr(va_mod.varlen, "plan", _fake_plan)
    monkeypatch.setattr(va_mod, "declare", lambda session, reqs: recorded.setdefault("declared", reqs))
    monkeypatch.setattr(va_mod, "register_finalizer", lambda *a, **kw: None)

    PreparedVarlenAttention(
        q, k, v, cu, out, session="sess", workspace="ws", name="qwen3_emb.attn", max_seqlen=16, causal=True
    )
    assert recorded["plan_causal"] is True
    assert recorded["max_seqlen_q"] == 16
    assert recorded["request_name"] == "qwen3_emb.attn"


def test_encode_scratch_aliases_attention_and_mlp_slabs_and_bootstrap_scopes_transient(monkeypatch, tmp_path):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.qwen3_embedding import bootstrap
    from hyperflare_recipes.recipes.qwen3_embedding.model import EncodeScratch

    cfg = Qwen3EmbeddingConfig()
    scratch = EncodeScratch.allocate(cfg, 64, torch.device("cpu"))
    assert len(scratch.all_tensors()) == 3
    assert scratch.qkv.data_ptr() == scratch.gate_up.data_ptr()
    assert scratch.q_attn.data_ptr() != scratch.k_attn.data_ptr()
    assert scratch.gate_up.data_ptr() != scratch.intermediate.data_ptr()

    def _byte_interval(t: torch.Tensor) -> tuple[int, int]:
        start = t.data_ptr()
        return start, start + t.numel() * t.element_size()

    attn_intervals = [_byte_interval(t) for t in (scratch.qkv, scratch.q_attn, scratch.k_attn, scratch.v_attn, scratch.att_out)]
    for i, (a0, a1) in enumerate(attn_intervals):
        for b0, b1 in attn_intervals[i + 1 :]:
            assert a1 <= b0 or b1 <= a0, "EncodeScratch attention buffers overlap within work_slab"
    mlp_g0, mlp_g1 = _byte_interval(scratch.gate_up)
    mlp_i0, mlp_i1 = _byte_interval(scratch.intermediate)
    assert mlp_g1 <= mlp_i0 or mlp_i1 <= mlp_g0, "EncodeScratch MLP buffers overlap within work_slab"

    snap = _write_qwen3_embedding_fixture(tmp_path / "transient_snap")
    events: list[tuple[str, object]] = []

    class _RecordingStorage:
        def __init__(self):
            self.depth = 0

        @contextmanager
        def transient(self, *, allow_pinned: bool = False):
            self.depth += 1
            events.append(("enter_transient", allow_pinned))
            try:
                yield
            finally:
                self.depth -= 1
                events.append(("exit_transient", allow_pinned))

    storage = _RecordingStorage()
    cpu_dev = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(bootstrap.torch, "device", lambda *a, **kw: cpu_dev)
    monkeypatch.setattr(bootstrap, "allocated_tensor_bytes", lambda dev: 0)

    def _fake_load_weights(*args, **kwargs):
        events.append(("load_weights", storage.depth))
        return SimpleNamespace(layers=(SimpleNamespace(),), embed_tokens=None, norm=None)

    def _stop_at_io(*args, **kwargs):
        events.append(("allocate_io_outside_transient", storage.depth))
        raise RuntimeError("stop after weight load")

    monkeypatch.setattr(bootstrap, "load_weights", _fake_load_weights)
    monkeypatch.setattr(bootstrap, "EncodeIOBuffers", _stop_at_io)

    with pytest.raises(RuntimeError, match="stop after weight load"):
        bootstrap.prepare(
            snap,
            bootstrap.PreparationConfig(device=0),
            core_storage=storage,
        )

    assert storage.depth == 0
    assert events == [
        ("enter_transient", False),
        ("load_weights", 1),
        ("exit_transient", False),
        ("allocate_io_outside_transient", 0),
    ]


def test_build_cu_seqlens_and_publish_encode_completion_edge_cases():
    cu = build_cu_seqlens(
        torch.tensor([10, 20, 30, 40], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        batch_cap=4,
        seq_cap=64,
        packed_cap=128,
    )
    assert cu.tolist() == [0, 0, 0, 0, 0]

    bad_records = torch.zeros((2, 4, 16), dtype=torch.int64)
    with pytest.raises(ValueError, match="completion_records"):
        publish_encode_completion(
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int32),
            torch.ones((4,), dtype=torch.int64),
            torch.ones((4,), dtype=torch.int32),
            bad_records,
        )

    # Sub-rectangular bucket (batch_cap=4, seq_cap=64, packed_cap=80):
    # row 0 (len=50) fits, row 1 (len=0) is zero-length, row 2 (len=40) overflows packed_cap (50+40=90->80),
    # row 3 (len=10) collapses to [80, 80], and slots 4..5 exceed batch_cap despite live_rows=5.
    from hyperflare_recipes.recipes.qwen3_embedding.model import last_token_pool_and_normalize

    qlens = torch.tensor([50, 0, 40, 10, 10, 10], dtype=torch.int32)
    live = torch.tensor([5], dtype=torch.int32)
    cu_over = build_cu_seqlens(qlens, live, batch_cap=4, seq_cap=64, packed_cap=80)
    assert cu_over.tolist() == [0, 50, 50, 80, 80]

    hidden = torch.ones((80, 8), dtype=torch.bfloat16)
    hidden[49] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=torch.bfloat16)
    hidden[79] = torch.tensor([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=torch.bfloat16)
    norm_w = torch.ones((8,), dtype=torch.bfloat16)
    pooled = last_token_pool_and_normalize(
        hidden,
        norm_w,
        cu_over,
        qlens,
        live,
        batch_cap=4,
        eps=1e-6,
    )
    assert torch.linalg.vector_norm(pooled[0]).item() == pytest.approx(1.0, abs=1e-5)
    assert torch.all(pooled[1] == 0.0)
    assert torch.all(pooled[2] == 0.0)
    assert torch.all(pooled[3] == 0.0)

    records = torch.ones((2, 6, 17), dtype=torch.int64)
    publish_encode_completion(
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([9], dtype=torch.int64),
        live,
        torch.tensor([101, 102, 103, 104, 105, 106], dtype=torch.int64),
        qlens,
        records,
        cu_over,
        batch_cap=4,
    )
    # Only row 0 has a valid non-empty unclipped segment -> status 2; rows 1..5 must be canonical ABI6 idle rows.
    assert records[0, :, 5].tolist() == [2, 0, 0, 0, 0, 0]
    assert records[0, :, 2].tolist() == [50, 0, 0, 0, 0, 0]
    idle_expected = [0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, -1]
    for idle_slot in range(1, 6):
        assert records[0, idle_slot].tolist() == idle_expected

    cu_buf = torch.full((5,), -9, dtype=torch.int32)
    returned_cu = build_cu_seqlens(qlens, live, batch_cap=4, seq_cap=64, packed_cap=80, out=cu_buf)
    assert returned_cu.data_ptr() == cu_buf.data_ptr()
    assert cu_buf.tolist() == [0, 50, 50, 80, 80]

    from hyperflare_recipes.recipes.qwen3_embedding.model import (
        apply_qwen3_qk_norm_rope,
        compute_inv_freq,
        precompute_rope_cos_sin,
    )

    qkv_in = torch.randn((6, (4 + 2 + 2) * 16), dtype=torch.bfloat16)
    qn_w = torch.ones((16,), dtype=torch.bfloat16)
    kn_w = torch.ones((16,), dtype=torch.bfloat16)
    pos = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32)
    inv = compute_inv_freq(16, 1_000_000.0, torch.device("cpu"))
    q_eager, k_eager, v_eager = apply_qwen3_qk_norm_rope(
        qkv_in, pos, qn_w, kn_w, inv, num_q_heads=4, num_kv_heads=2, head_dim=16, eps=1e-6
    )
    cos_sin = precompute_rope_cos_sin(pos, inv, tokens=6, dtype=torch.bfloat16)
    q_dst = torch.empty_like(q_eager)
    k_dst = torch.empty_like(k_eager)
    v_dst = torch.empty_like(v_eager)
    q_cap, k_cap, v_cap = apply_qwen3_qk_norm_rope(
        qkv_in,
        pos,
        qn_w,
        kn_w,
        inv,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        eps=1e-6,
        cos_sin=cos_sin,
        q_out=q_dst,
        k_out=k_dst,
        v_out=v_dst,
    )
    assert q_cap.data_ptr() == q_dst.data_ptr() and torch.equal(q_dst, q_eager)
    assert k_cap.data_ptr() == k_dst.data_ptr() and torch.equal(k_dst, k_eager)
    assert v_cap.data_ptr() == v_dst.data_ptr() and torch.equal(v_dst, v_eager)
