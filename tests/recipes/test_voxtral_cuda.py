# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer-2 SM120/SM121 CUDA parity, CUDAGraph replay, and audio-state isolation tests for Voxtral."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_copy
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.linear import QuantizedProjection
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import MLPWeights, quantize_bf16_linear_as_mxfp8
from hyperflare_recipes.recipes.voxtral.audio import PreparedVoxtralAudioEncoder, VoxtralAudioFrontend
from hyperflare_recipes.recipes.voxtral.audio_state import (
    AudioInputs,
    AudioState,
    ERR_AUDIO_INPUT_INVALID,
    ERR_AUDIO_OUTPUT_NONFINITE,
    PrefillAudioInputs,
    PreparedAudioEncode,
)
from hyperflare_recipes.recipes.voxtral.config import (
    AUDIO_CHUNK_SAMPLES,
    AUDIO_ENCODER_HIDDEN,
    AUDIO_ENCODER_INTERMEDIATE,
    AUDIO_ENCODER_LAYERS,
    AUDIO_NUM_MEL_BINS,
    AUDIO_PROJECTOR_INPUT_DIM,
    AUDIO_SAMPLE_RATE,
    AUDIO_SOURCE_POSITIONS,
    AUDIO_TOKEN_ID,
    AUDIO_TOKENS_PER_CHUNK,
    PAGE_TOKENS,
    VoxtralConfig,
    audio_chunk_count,
    audio_max_samples,
    audio_tower_bytes,
    online_mxfp8_device_bytes,
)
from hyperflare_recipes.recipes.voxtral.decoder import DecoderScratch, PreparedDecoder
from hyperflare_recipes.recipes.voxtral.pool import ContinuationPool
from hyperflare_recipes.recipes.voxtral.weights import (
    AudioEncoderLayerWeights,
    AudioEncoderWeights,
    DecoderLayerWeights,
    ModelWeights,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="CUDA tests require FLARE_RUN_CUDA_TESTS=1 on a CUDA device",
)


def _synthetic_voxtral_config(*, hidden: int = 256, inter: int = 512, num_layers: int = 2) -> VoxtralConfig:
    return VoxtralConfig.from_dict(
        {
            "architectures": ["VoxtralForConditionalGeneration"],
            "model_type": "voxtral",
            "torch_dtype": "bfloat16",
            "audio_token_id": AUDIO_TOKEN_ID,
            "hidden_size": hidden,
            "vocab_size": 1024,
            "projector_hidden_act": "gelu",
            "audio_config": {
                "model_type": "voxtral_encoder",
                "hidden_size": AUDIO_ENCODER_HIDDEN,
                "num_hidden_layers": AUDIO_ENCODER_LAYERS,
                "num_attention_heads": 20,
                "num_key_value_heads": 20,
                "head_dim": 64,
                "intermediate_size": AUDIO_ENCODER_INTERMEDIATE,
                "num_mel_bins": AUDIO_NUM_MEL_BINS,
                "max_source_positions": AUDIO_SOURCE_POSITIONS,
                "activation_function": "gelu",
                "scale_embedding": False,
            },
            "text_config": {
                "model_type": "llama",
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 128,  # explicit head_dim != hidden // num_heads (512 != 256)
                "hidden_act": "silu",
                "rms_norm_eps": 1e-5,
                "rope_theta": 100000000.0,
                "rope_scaling": None,
                "sliding_window": None,
                "attention_bias": False,
                "mlp_bias": False,
                "max_position_embeddings": 4096,
                "vocab_size": 1024,
            },
        }
    )


def _synthetic_audio_weights(text_hidden: int, device: torch.device, seed: int = 7) -> AudioEncoderWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand_bf16(shape, scale=0.02):
        return persistent_copy((torch.randn(shape, generator=gen) * scale).to(torch.bfloat16).to(device))

    def ones_bf16(shape):
        return persistent_copy(torch.ones(shape, dtype=torch.bfloat16, device=device))

    def zeros_bf16(shape):
        return persistent_copy(torch.zeros(shape, dtype=torch.bfloat16, device=device))

    h, inter = AUDIO_ENCODER_HIDDEN, AUDIO_ENCODER_INTERMEDIATE
    embed_pos = persistent_copy((torch.randn((AUDIO_SOURCE_POSITIONS, h), generator=gen) * 0.02).to(torch.float32).to(device))
    layers = tuple(
        AudioEncoderLayerWeights(
            self_attn_layer_norm_weight=ones_bf16((h,)),
            self_attn_layer_norm_bias=zeros_bf16((h,)),
            q_proj_weight=rand_bf16((h, h)),
            q_proj_bias=rand_bf16((h,), 0.01),
            k_proj_weight=rand_bf16((h, h)),
            v_proj_weight=rand_bf16((h, h)),
            v_proj_bias=rand_bf16((h,), 0.01),
            out_proj_weight=rand_bf16((h, h)),
            out_proj_bias=rand_bf16((h,), 0.01),
            final_layer_norm_weight=ones_bf16((h,)),
            final_layer_norm_bias=zeros_bf16((h,)),
            fc1_weight=rand_bf16((inter, h)),
            fc1_bias=rand_bf16((inter,), 0.01),
            fc2_weight=rand_bf16((h, inter)),
            fc2_bias=rand_bf16((h,), 0.01),
        )
        for _ in range(AUDIO_ENCODER_LAYERS)
    )
    return AudioEncoderWeights(
        conv1_weight=rand_bf16((h, AUDIO_NUM_MEL_BINS, 3)),
        conv1_bias=rand_bf16((h,), 0.01),
        conv2_weight=rand_bf16((h, h, 3)),
        conv2_bias=rand_bf16((h,), 0.01),
        embed_positions=embed_pos,
        layer_norm_weight=ones_bf16((h,)),
        layer_norm_bias=zeros_bf16((h,)),
        layers=layers,
        projector_linear_1=rand_bf16((text_hidden, AUDIO_PROJECTOR_INPUT_DIM)),
        projector_linear_2=rand_bf16((text_hidden, text_hidden)),
    )


@torch.no_grad()
def test_voxtral_audio_frontend_cuda_parity_and_cudagraph_replay():
    from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor

    device = torch.device("cuda", 0)
    fe = WhisperFeatureExtractor(
        feature_size=AUDIO_NUM_MEL_BINS,
        sampling_rate=AUDIO_SAMPLE_RATE,
        hop_length=160,
        chunk_length=30,
        n_fft=400,
        dither=0.0,
        padding_value=0.0,
    )
    frontend = VoxtralAudioFrontend(device, max_chunks=2)
    audio_buf = torch.zeros((1, 1, audio_max_samples(2)), dtype=torch.float32, device=device)
    length_buf = torch.zeros((1,), dtype=torch.int32, device=device)
    mel_out = torch.empty((2, AUDIO_NUM_MEL_BINS, 3000), dtype=torch.bfloat16, device=device)
    tok_out = torch.empty((1,), dtype=torch.int32, device=device)

    # Warmup and capture inside a single static CUDA graph.
    length_buf.fill_(16_000)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        for _ in range(2):
            m, t = frontend(audio_buf, length_buf)
            mel_out.copy_(m)
            tok_out.copy_(t)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        m, t = frontend(audio_buf, length_buf)
        mel_out.copy_(m)
        tok_out.copy_(t)
    stream.synchronize()

    rng = np.random.default_rng(123)
    for n_samples in (0, 16, 16_000, 479_850, 480_000, 480_016, 720_000, 960_000, 16_000):
        audio_buf.fill_(99.0)
        if n_samples > 0:
            wav = (rng.standard_normal(n_samples) * 0.1).astype(np.float32)
            if n_samples > AUDIO_CHUNK_SAMPLES:
                wav[:AUDIO_CHUNK_SAMPLES] *= 0.05
                wav[AUDIO_CHUNK_SAMPLES:] *= 4.0
            audio_buf[0, 0, :n_samples].copy_(torch.from_numpy(wav).to(device))
        length_buf.fill_(n_samples)

        graph.replay()
        torch.cuda.synchronize(device)

        expected_chunks = audio_chunk_count(n_samples, max_chunks=2)
        assert int(tok_out.item()) == expected_chunks * AUDIO_TOKENS_PER_CHUNK
        if expected_chunks > 0:
            ref = fe(
                wav,
                sampling_rate=AUDIO_SAMPLE_RATE,
                padding=True,
                truncation=False,
                pad_to_multiple_of=AUDIO_CHUNK_SAMPLES,
                return_tensors="pt",
            )["input_features"].reshape(AUDIO_NUM_MEL_BINS, -1, 3000).transpose(0, 1).to(device)
            max_diff = (mel_out[:expected_chunks].float() - ref).abs().max().item()
            assert max_diff < 0.016, f"CUDA graph replay mismatch at n_samples={n_samples}: {max_diff}"
        if expected_chunks < 2:
            assert torch.all(mel_out[expected_chunks:] == 0)


@torch.no_grad()
def test_voxtral_audio_encoder_cuda_parity_against_hf_reference():
    from transformers.models.voxtral.configuration_voxtral import VoxtralConfig as HFVoxtralConfig
    from transformers.models.voxtral.modeling_voxtral import VoxtralEncoder, VoxtralMultiModalProjector

    device = torch.device("cuda", 0)
    cfg = _synthetic_voxtral_config(hidden=256)
    weights = _synthetic_audio_weights(cfg.hidden, device)
    encoder = PreparedVoxtralAudioEncoder(weights, cfg, max_chunks=2, device=device)

    hf_cfg = HFVoxtralConfig(audio_config=cfg.audio, text_config=cfg.text, projector_hidden_act="gelu")
    hf_encoder = VoxtralEncoder(hf_cfg.audio_config).to(device=device, dtype=torch.bfloat16).eval()
    hf_encoder.embed_positions = torch.nn.Embedding(
        AUDIO_SOURCE_POSITIONS, AUDIO_ENCODER_HIDDEN, dtype=torch.float32, device=device
    )
    hf_proj = VoxtralMultiModalProjector(hf_cfg).to(device=device, dtype=torch.bfloat16).eval()

    # Load identical weights into HF reference modules.
    hf_encoder.conv1.weight.copy_(weights.conv1_weight)
    hf_encoder.conv1.bias.copy_(weights.conv1_bias)
    hf_encoder.conv2.weight.copy_(weights.conv2_weight)
    hf_encoder.conv2.bias.copy_(weights.conv2_bias)
    hf_encoder.embed_positions.weight.copy_(weights.embed_positions)
    hf_encoder.layer_norm.weight.copy_(weights.layer_norm_weight)
    hf_encoder.layer_norm.bias.copy_(weights.layer_norm_bias)
    for hf_layer, lw in zip(hf_encoder.layers, weights.layers, strict=True):
        hf_layer.self_attn_layer_norm.weight.copy_(lw.self_attn_layer_norm_weight)
        hf_layer.self_attn_layer_norm.bias.copy_(lw.self_attn_layer_norm_bias)
        hf_layer.self_attn.q_proj.weight.copy_(lw.q_proj_weight)
        hf_layer.self_attn.q_proj.bias.copy_(lw.q_proj_bias)
        hf_layer.self_attn.k_proj.weight.copy_(lw.k_proj_weight)
        hf_layer.self_attn.v_proj.weight.copy_(lw.v_proj_weight)
        hf_layer.self_attn.v_proj.bias.copy_(lw.v_proj_bias)
        hf_layer.self_attn.out_proj.weight.copy_(lw.out_proj_weight)
        hf_layer.self_attn.out_proj.bias.copy_(lw.out_proj_bias)
        hf_layer.final_layer_norm.weight.copy_(lw.final_layer_norm_weight)
        hf_layer.final_layer_norm.bias.copy_(lw.final_layer_norm_bias)
        hf_layer.fc1.weight.copy_(lw.fc1_weight)
        hf_layer.fc1.bias.copy_(lw.fc1_bias)
        hf_layer.fc2.weight.copy_(lw.fc2_weight)
        hf_layer.fc2.bias.copy_(lw.fc2_bias)
    hf_proj.linear_1.weight.copy_(weights.projector_linear_1)
    hf_proj.linear_2.weight.copy_(weights.projector_linear_2)

    mel = torch.randn((2, AUDIO_NUM_MEL_BINS, 3000), dtype=torch.bfloat16, device=device)
    actual = encoder.encode_mel(mel)
    ref_hidden = hf_encoder(mel).last_hidden_state.reshape(-1, AUDIO_PROJECTOR_INPUT_DIM)
    expected = hf_proj(ref_hidden)
    max_diff = (actual.float() - expected.float()).abs().max().item()
    assert max_diff < 0.02, f"Voxtral audio encoder parity drift: max_diff={max_diff}"


@torch.no_grad()
def test_audio_encode_cudagraph_multi_slot_errors_and_inactive_isolation():
    device = torch.device("cuda", 0)
    capacity, hidden = 4, 32
    inputs = BatchInputs.allocate(16, 4, device, capacity=capacity)
    requests = DeviceRequestState.allocate(device, vocab_size=1024, capacity=capacity)
    prefill = PrefillAudioInputs.allocate(capacity, device)
    state = AudioState(
        inputs, prefill, requests, audio_token_id=AUDIO_TOKEN_ID, hidden=hidden, feature_slots=capacity, max_chunks=2
    )
    audio_inputs = AudioInputs.allocate(device, max_chunks=2)
    completion = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + 1), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    seq = torch.zeros(1, dtype=torch.int64, device=device)
    nan_toggle = torch.zeros(1, dtype=torch.int32, device=device)
    nan_val = torch.tensor(float("nan"), dtype=torch.bfloat16, device=device)

    def _fast_encoder(audio_tensor, audio_length):
        # Deterministic GPU-resident encoder proportional to audio_length and sample 0.
        n_chunks = torch.where(audio_length > 0, ((audio_length - 1) // AUDIO_CHUNK_SAMPLES) + 1, 0).clamp(0, 2)
        valid = (n_chunks * AUDIO_TOKENS_PER_CHUNK).to(torch.int32).reshape(1)
        scale = audio_tensor[0, 0, 0].to(torch.bfloat16)
        feats = torch.ones((750, hidden), dtype=torch.bfloat16, device=device) * scale
        feats = torch.where((nan_toggle > 0)[:, None], nan_val, feats)
        return feats, valid

    encode_op = PreparedAudioEncode(_fast_encoder, audio_inputs, state, completion, frame, seq)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        encode_op()
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        encode_op()
    stream.synchronize()

    # Encode slot 0 (gen 11) into feature_slot 1 (value 2.0) and slot 2 (gen 22) into feature_slot 3 (value 5.0).
    requests.status[0] = RUNNING
    requests.generation[0] = 11
    requests.status[2] = RUNNING
    requests.generation[2] = 22

    audio_inputs.audio_slot.fill_(0)
    audio_inputs.audio_generation.fill_(11)
    audio_inputs.audio_feature_slot.fill_(1)
    audio_inputs.audio_length.fill_(16_000)
    audio_inputs.audio_tensor.zero_()
    audio_inputs.audio_tensor[0, 0, 0] = 2.0
    seq.fill_(101)
    graph.replay()
    torch.cuda.synchronize(device)
    assert int(requests.status[0]) == RUNNING
    assert int(completion.records[0, 0, 0]) == 11 and int(completion.records[0, 0, 1]) == 101
    assert int(completion.records[0, 0, 5]) == RUNNING and int(completion.records[0, 0, 6]) == 0
    assert int(state.feature_owner_slot[1]) == 0 and int(state.feature_count[1]) == 375
    assert torch.all(state.arena[1, :375] == 2.0)

    audio_inputs.audio_slot.fill_(2)
    audio_inputs.audio_generation.fill_(22)
    audio_inputs.audio_feature_slot.fill_(3)
    audio_inputs.audio_length.fill_(600_000)
    audio_inputs.audio_tensor.zero_()
    audio_inputs.audio_tensor[0, 0, 0] = 5.0
    seq.fill_(102)
    graph.replay()
    torch.cuda.synchronize(device)
    assert int(requests.status[2]) == RUNNING
    assert int(completion.records[0, 2, 0]) == 22 and int(completion.records[0, 2, 1]) == 102
    assert int(completion.records[0, 2, 5]) == RUNNING and int(completion.records[0, 2, 6]) == 0
    assert int(state.feature_owner_slot[3]) == 2 and int(state.feature_count[3]) == 750
    assert torch.all(state.arena[3, :750] == 5.0)
    # Slot 1 remained untouched.
    assert torch.all(state.arena[1, :375] == 2.0)

    # NaN live sample -> error code 129 in both requests and completion.records, arena untouched.
    audio_inputs.audio_tensor[0, 0, 100] = float("nan")
    seq.fill_(103)
    graph.replay()
    torch.cuda.synchronize(device)
    assert int(requests.status[2]) == ERROR and int(requests.error_code[2]) == ERR_AUDIO_INPUT_INVALID
    assert int(completion.records[0, 2, 1]) == 103
    assert int(completion.records[0, 2, 5]) == ERROR and int(completion.records[0, 2, 6]) == ERR_AUDIO_INPUT_INVALID
    assert torch.all(state.arena[3, :750] == 5.0)

    # Non-finite encoder output -> error code 192 in both requests and completion.records.
    requests.status[2] = RUNNING
    requests.error_code[2] = 0
    audio_inputs.audio_tensor.zero_()
    audio_inputs.audio_tensor[0, 0, 0] = 7.0
    nan_toggle.fill_(1)
    seq.fill_(104)
    graph.replay()
    torch.cuda.synchronize(device)
    assert int(requests.status[2]) == ERROR and int(requests.error_code[2]) == ERR_AUDIO_OUTPUT_NONFINITE
    assert int(completion.records[0, 2, 1]) == 104
    assert int(completion.records[0, 2, 5]) == ERROR and int(completion.records[0, 2, 6]) == ERR_AUDIO_OUTPUT_NONFINITE
    assert torch.all(state.arena[3, :750] == 5.0)

    # Inactive slot (wrong generation) -> zero state mutation and inactive completion record.
    nan_toggle.fill_(0)
    requests.status[0] = RUNNING
    requests.error_code[0] = 0
    audio_inputs.audio_slot.fill_(0)
    audio_inputs.audio_generation.fill_(999)  # stale generation
    audio_inputs.audio_feature_slot.fill_(1)
    audio_inputs.audio_tensor[0, 0, 0] = 9.0
    seq.fill_(105)
    graph.replay()
    torch.cuda.synchronize(device)
    assert int(requests.status[0]) == RUNNING and int(requests.error_code[0]) == 0
    assert int(completion.records[0, 0, 0]) == 0 and int(completion.records[0, 0, 1]) == 0
    assert int(completion.records[0, 0, 5]) == 0 and int(completion.records[0, 0, 6]) == 0
    assert torch.all(state.arena[1, :375] == 2.0)


@pytest.mark.parametrize("kv_dtype", ["fp8", "bf16"])
@torch.no_grad()
def test_voxtral_decoder_cuda_prefill_decode_and_audio_injection_parity(kv_dtype):
    from transformers import LlamaConfig, LlamaForCausalLM

    device = torch.device("cuda", 0)
    cfg = _synthetic_voxtral_config(hidden=256, inter=512, num_layers=2)
    gen = torch.Generator(device="cpu").manual_seed(42)

    def rand_w(shape, scale=0.04):
        return persistent_copy((torch.randn(shape, generator=gen) * scale).to(torch.bfloat16).to(device))

    def ones_w(shape):
        return persistent_copy(torch.ones(shape, dtype=torch.bfloat16, device=device))

    llama_cfg = LlamaConfig(**cfg.text)
    hf_lm = LlamaForCausalLM(llama_cfg).to(device=device, dtype=torch.bfloat16).eval()

    emb = rand_w((cfg.vocabulary, cfg.hidden))
    norm = ones_w((cfg.hidden,))
    head = rand_w((cfg.vocabulary, cfg.hidden))
    hf_lm.model.embed_tokens.weight.copy_(emb)
    hf_lm.model.norm.weight.copy_(norm)
    hf_lm.lm_head.weight.copy_(head)

    layers = []
    for idx in range(cfg.num_layers):
        in_norm = ones_w((cfg.hidden,))
        post_norm = ones_w((cfg.hidden,))
        q_w = rand_w((cfg.num_heads * cfg.head_dim, cfg.hidden))
        k_w = rand_w((cfg.num_kv_heads * cfg.head_dim, cfg.hidden))
        v_w = rand_w((cfg.num_kv_heads * cfg.head_dim, cfg.hidden))
        o_w = rand_w((cfg.hidden, cfg.num_heads * cfg.head_dim))
        g_w = rand_w((cfg.intermediate, cfg.hidden))
        u_w = rand_w((cfg.intermediate, cfg.hidden))
        d_w = rand_w((cfg.hidden, cfg.intermediate))

        hl = hf_lm.model.layers[idx]
        hl.input_layernorm.weight.copy_(in_norm)
        hl.post_attention_layernorm.weight.copy_(post_norm)
        hl.self_attn.q_proj.weight.copy_(q_w)
        hl.self_attn.k_proj.weight.copy_(k_w)
        hl.self_attn.v_proj.weight.copy_(v_w)
        hl.self_attn.o_proj.weight.copy_(o_w)
        hl.mlp.gate_proj.weight.copy_(g_w)
        hl.mlp.up_proj.weight.copy_(u_w)
        hl.mlp.down_proj.weight.copy_(d_w)

        layers.append(
            DecoderLayerWeights(
                input_norm=in_norm,
                qkv=persistent_cat((q_w, k_w, v_w)),
                output=o_w,
                post_attention_norm=post_norm,
                mlp=MLPWeights(persistent_cat((g_w, u_w)), d_w),
            )
        )

    weights = ModelWeights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=emb,
        layers=tuple(layers),
        norm=norm,
        head=head,
        audio=None,
        allocated_bytes=0,
    )
    pool = ContinuationPool.for_model(cfg, slots=8, pages=16, device=device, kv_dtype=kv_dtype)
    requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocabulary, capacity=4)
    requests.status[0] = RUNNING
    requests.generation[0] = 1
    inputs = BatchInputs.allocate(16, 8, device, capacity=4)
    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = 1
    inputs.live_rows[0] = 1
    prefill_audio = PrefillAudioInputs.allocate(4, device)
    prefill_audio.audio_feature_slots[0] = 0
    audio_state = AudioState(
        inputs,
        prefill_audio,
        requests,
        audio_token_id=AUDIO_TOKEN_ID,
        hidden=cfg.hidden,
        feature_slots=4,
        max_chunks=1,
    )
    audio_state.feature_owner_slot[0] = 0
    audio_state.feature_owner_generation[0] = 1
    audio_state.feature_count[0] = 4
    audio_feats = (torch.randn((4, cfg.hidden), generator=gen) * 0.2).to(torch.bfloat16).to(device)
    audio_state.arena[0, :4].copy_(audio_feats)

    with RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        device=device,
        checkpoint=f"voxtral-synth-dec-{kv_dtype}",
        workload_schema="voxtral-test",
        numerical_policy="default",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)

        m_pre = Metadata.allocate(16, 1, 8, device)
        s_pre = DecoderScratch.allocate(cfg, 16, 1, device)
        dec_pre = PreparedDecoder(
            weights, s_pre, m_pre, pool, mode="prefill", session=session, workspace=arena, name="pre16", audio_state=audio_state, sample=True
        )
        m_dec = Metadata.allocate(4, 4, 8, device)
        s_dec = DecoderScratch.allocate(cfg, 4, 4, device)
        dec_step = PreparedDecoder(
            weights, s_dec, m_dec, pool, mode="decode", session=session, workspace=arena, name="dec4", sample=True
        )
        session.tune(show_progress=False)
        arena.release_preparation()
        dec_pre.release_outputs()
        dec_step.release_outputs()

        # Prefill prompt with 4 audio placeholders at positions 3..6 (total 10 live tokens, 6 inactive pad rows).
        prompt = [1, 3, 25, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 4, 34, 100]
        m_pre.token_ids.zero_()
        m_pre.token_ids[: len(prompt)] = torch.tensor(prompt, dtype=torch.int64, device=device)
        m_pre.positions.fill_(-1)
        m_pre.positions[: len(prompt)] = torch.arange(len(prompt), dtype=torch.int64, device=device)
        m_pre.starts[0] = 0
        m_pre.lengths[0] = len(prompt)
        m_pre.query_start_loc[0] = 0
        m_pre.query_start_loc[1] = len(prompt)
        m_pre.sample_indices[0] = len(prompt) - 1
        m_pre.live_counts[0] = len(prompt)
        m_pre.live_counts[1] = 1
        m_pre.page_table.fill_(-1)
        m_pre.page_table[0, 0] = 0
        m_pre.token_page_table.fill_(-1)
        m_pre.token_page_table[: len(prompt), 0] = 0

        _, pre_logits, _, _ = dec_pre(m_pre)

        # Reference HF forward with injected audio embeddings.
        hf_embeds = emb[torch.tensor(prompt, dtype=torch.long, device=device)].clone()
        hf_embeds[3:7] = audio_feats
        hf_out = hf_lm(inputs_embeds=hf_embeds.unsqueeze(0), use_cache=True)
        ref_pre_logits = hf_out.logits[0, -1]
        tol = 0.08 if kv_dtype == "bf16" else 0.25
        assert (pre_logits[0].float() - ref_pre_logits.float()).abs().max().item() < tol

        # Decode 1 step (token_id = 77 at position 10) with 3 inactive rows in batch=4.
        next_tok = 77
        m_dec.token_ids.zero_()
        m_dec.token_ids[0] = next_tok
        m_dec.positions.fill_(-1)
        m_dec.positions[0] = len(prompt)
        m_dec.starts.zero_()
        m_dec.starts[0] = len(prompt)
        m_dec.lengths.zero_()
        m_dec.lengths[0] = 1
        m_dec.query_start_loc.copy_(torch.tensor([0, 1, 1, 1, 1], dtype=torch.int32, device=device))
        m_dec.sample_indices.zero_()
        m_dec.live_counts[0] = 1
        m_dec.live_counts[1] = 1
        m_dec.page_table.fill_(-1)
        m_dec.page_table[0, 0] = 0
        m_dec.token_page_table.fill_(-1)
        m_dec.token_page_table[0, 0] = 0

        _, dec_logits, _, _ = dec_step(m_dec)
        hf_dec_out = hf_lm(
            input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=device),
            past_key_values=hf_out.past_key_values,
            use_cache=True,
        )
        ref_dec_logits = hf_dec_out.logits[0, -1]
        assert (dec_logits[0].float() - ref_dec_logits.float()).abs().max().item() < tol


@pytest.mark.skipif(
    not os.environ.get("FLARE_VOXTRAL_MINI_SNAPSHOT") and not os.environ.get("FLARE_VOXTRAL_SMALL_SNAPSHOT"),
    reason="Real-checkpoint parity requires FLARE_VOXTRAL_MINI_SNAPSHOT or FLARE_VOXTRAL_SMALL_SNAPSHOT",
)
@torch.no_grad()
def test_voxtral_real_checkpoint_audio_encoder_parity():
    from transformers import VoxtralForConditionalGeneration, WhisperFeatureExtractor

    snapshot = Path(os.environ.get("FLARE_VOXTRAL_MINI_SNAPSHOT") or os.environ["FLARE_VOXTRAL_SMALL_SNAPSHOT"])
    device = torch.device("cuda", 0)
    manifest = inspect_indexed_checkpoint(snapshot)
    weights = ModelWeights.load(manifest, device)
    encoder = PreparedVoxtralAudioEncoder(weights.audio, weights.config, max_chunks=2, device=device)

    rng = np.random.default_rng(7)
    wav = (rng.standard_normal(480_000 + 80_000) * 0.05).astype(np.float32)  # 35 s -> 2 chunks
    buf = torch.zeros((1, 1, audio_max_samples(2)), dtype=torch.float32, device=device)
    buf[0, 0, : wav.shape[0]].copy_(torch.from_numpy(wav).to(device))
    actual_feats, valid_tokens = encoder(buf, torch.tensor([wav.shape[0]], dtype=torch.int32, device=device))
    assert int(valid_tokens.item()) == 750

    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)
    ref_mel = fe(
        wav, sampling_rate=16000, padding=True, truncation=False, pad_to_multiple_of=480_000, return_tensors="pt"
    )["input_features"].reshape(128, -1, 3000).transpose(0, 1).to(device=device, dtype=torch.bfloat16)

    del weights
    torch.cuda.empty_cache()
    hf_model = VoxtralForConditionalGeneration.from_pretrained(
        snapshot, dtype=torch.bfloat16, device_map={"": device}
    ).eval()
    ref_feats = hf_model.get_audio_features(ref_mel)
    if hasattr(ref_feats, "pooler_output"):
        ref_feats = ref_feats.pooler_output
    assert torch.isfinite(actual_feats).all()
    per_tok_cos = torch.nn.functional.cosine_similarity(actual_feats.float(), ref_feats.float(), dim=-1)
    mean_cos = per_tok_cos.mean().item()
    p05_cos = torch.quantile(per_tok_cos, 0.05).item()
    mean_diff = (actual_feats.float() - ref_feats.float()).abs().mean().item()
    # Across 32 BF16 Whisper layers, HF's own SDPA default vs MATH backends vary by ~0.0015 mean_cos.
    assert mean_cos > 0.995, f"Real-checkpoint audio encoder mean cosine similarity too low: {mean_cos}"
    assert p05_cos > 0.98, f"Real-checkpoint audio encoder p05 cosine similarity too low: {p05_cos}"
    assert mean_diff < 0.01, f"Real-checkpoint audio encoder mean_diff too large: {mean_diff}"


@pytest.mark.parametrize("native_dense_activations", [False, True])
@torch.no_grad()
def test_voxtral_decoder_cuda_online_mxfp8_parity(native_dense_activations):
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from transformers import LlamaConfig, LlamaForCausalLM

    device = torch.device("cuda", 0)
    cfg = _synthetic_voxtral_config(hidden=256, inter=512, num_layers=2)
    gen = torch.Generator(device="cpu").manual_seed(42)

    def rand_bf16(shape, scale=0.04):
        return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16).to(device)

    def ones_w(shape):
        return persistent_copy(torch.ones(shape, dtype=torch.bfloat16, device=device))

    llama_cfg = LlamaConfig(**cfg.text)
    hf_lm = LlamaForCausalLM(llama_cfg).to(device=device, dtype=torch.bfloat16).eval()

    emb = persistent_copy(rand_bf16((cfg.vocabulary, cfg.hidden)))
    norm = ones_w((cfg.hidden,))
    head = persistent_copy(rand_bf16((cfg.vocabulary, cfg.hidden)))
    hf_lm.model.embed_tokens.weight.copy_(emb)
    hf_lm.model.norm.weight.copy_(norm)
    hf_lm.lm_head.weight.copy_(head)

    layers = []
    for idx in range(cfg.num_layers):
        in_norm = ones_w((cfg.hidden,))
        post_norm = ones_w((cfg.hidden,))
        q_w = rand_bf16((cfg.num_heads * cfg.head_dim, cfg.hidden))
        k_w = rand_bf16((cfg.num_kv_heads * cfg.head_dim, cfg.hidden))
        v_w = rand_bf16((cfg.num_kv_heads * cfg.head_dim, cfg.hidden))
        o_w = rand_bf16((cfg.hidden, cfg.num_heads * cfg.head_dim))
        g_w = rand_bf16((cfg.intermediate, cfg.hidden))
        u_w = rand_bf16((cfg.intermediate, cfg.hidden))
        d_w = rand_bf16((cfg.hidden, cfg.intermediate))

        hl = hf_lm.model.layers[idx]
        hl.input_layernorm.weight.copy_(in_norm)
        hl.post_attention_layernorm.weight.copy_(post_norm)
        hl.self_attn.q_proj.weight.copy_(q_w)
        hl.self_attn.k_proj.weight.copy_(k_w)
        hl.self_attn.v_proj.weight.copy_(v_w)
        hl.self_attn.o_proj.weight.copy_(o_w)
        hl.mlp.gate_proj.weight.copy_(g_w)
        hl.mlp.up_proj.weight.copy_(u_w)
        hl.mlp.down_proj.weight.copy_(d_w)

        qkv_mxfp8 = quantize_bf16_linear_as_mxfp8(torch.cat((q_w, k_w, v_w)))
        o_mxfp8 = quantize_bf16_linear_as_mxfp8(o_w)
        gu_mxfp8 = quantize_bf16_linear_as_mxfp8(torch.cat((g_w, u_w)))
        d_mxfp8 = quantize_bf16_linear_as_mxfp8(d_w)
        assert isinstance(qkv_mxfp8, MXFP8LinearWeight)
        assert isinstance(o_mxfp8, MXFP8LinearWeight)
        assert isinstance(gu_mxfp8, MXFP8LinearWeight)
        assert isinstance(d_mxfp8, MXFP8LinearWeight)

        layers.append(
            DecoderLayerWeights(
                input_norm=in_norm,
                qkv=qkv_mxfp8,
                output=o_mxfp8,
                post_attention_norm=post_norm,
                mlp=MLPWeights(gu_mxfp8, d_mxfp8),
            )
        )

    weights = ModelWeights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=emb,
        layers=tuple(layers),
        norm=norm,
        head=head,
        audio=None,
        allocated_bytes=0,
    )
    # Verify declare_weights covers every MXFP8LinearWeight storage plane in its layer group.
    decl = declare_weights(weights, components=("embedding", "norm", "head"))
    views = list(declared_views(decl))
    layer_view_ids = {id(tensor) for _, _, tensor, group, _ in views if group.startswith("layer-")}
    for lw in weights.layers:
        for proj in (lw.qkv, lw.output, lw.mlp.gate_up, lw.mlp.down):
            assert id(proj.weight.values) in layer_view_ids
            assert id(proj.weight.scale_rows) in layer_view_ids
            assert id(proj.weight.scale_mma) in layer_view_ids

    pool = ContinuationPool.for_model(cfg, slots=8, pages=16, device=device, kv_dtype="fp8")
    requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocabulary, capacity=4)
    requests.status[0] = RUNNING
    requests.generation[0] = 1
    inputs = BatchInputs.allocate(16, 8, device, capacity=4)
    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = 1
    inputs.live_rows[0] = 1
    prefill_audio = PrefillAudioInputs.allocate(4, device)
    prefill_audio.audio_feature_slots[0] = 0
    audio_state = AudioState(
        inputs,
        prefill_audio,
        requests,
        audio_token_id=AUDIO_TOKEN_ID,
        hidden=cfg.hidden,
        feature_slots=4,
        max_chunks=1,
    )
    audio_state.feature_owner_slot[0] = 0
    audio_state.feature_owner_generation[0] = 1
    audio_state.feature_count[0] = 4
    audio_feats = (torch.randn((4, cfg.hidden), generator=gen) * 0.2).to(torch.bfloat16).to(device)
    audio_state.arena[0, :4].copy_(audio_feats)

    with RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        native_dense_activations=native_dense_activations,
        device=device,
        checkpoint=f"voxtral-synth-mxfp8-native-{int(native_dense_activations)}",
        workload_schema="voxtral-test",
        numerical_policy="default",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)

        m_pre = Metadata.allocate(16, 1, 8, device)
        s_pre = DecoderScratch.allocate(cfg, 16, 1, device)
        dec_pre = PreparedDecoder(
            weights,
            s_pre,
            m_pre,
            pool,
            mode="prefill",
            session=session,
            workspace=arena,
            name="pre16",
            audio_state=audio_state,
            activation_mode="auto",
            sample=True,
        )
        m_dec = Metadata.allocate(4, 4, 8, device)
        s_dec = DecoderScratch.allocate(cfg, 4, 4, device)
        dec_step = PreparedDecoder(
            weights,
            s_dec,
            m_dec,
            pool,
            mode="decode",
            session=session,
            workspace=arena,
            name="dec4",
            activation_mode="auto",
            sample=True,
        )

        expected_act = "quantized" if native_dense_activations else "auto"
        for dec in (dec_pre, dec_step):
            for layer in dec.layers:
                assert isinstance(layer.qkv, QuantizedProjection)
                assert isinstance(layer.o_proj, QuantizedProjection)
                assert isinstance(layer.mlp.up_projection, QuantizedProjection)
                assert layer.qkv.activation_mode == expected_act
                assert layer.o_proj.activation_mode == expected_act
                assert layer.mlp.up_projection.activation_mode == expected_act
                if isinstance(layer.mlp.down_projection, QuantizedProjection):
                    assert layer.mlp.down_projection.activation_mode == expected_act

        session.tune(show_progress=False)
        arena.release_preparation()
        dec_pre.release_outputs()
        dec_step.release_outputs()

        prompt = [1, 3, 25, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 4, 34, 100]
        m_pre.token_ids.zero_()
        m_pre.token_ids[: len(prompt)] = torch.tensor(prompt, dtype=torch.int64, device=device)
        m_pre.positions.fill_(-1)
        m_pre.positions[: len(prompt)] = torch.arange(len(prompt), dtype=torch.int64, device=device)
        m_pre.starts[0] = 0
        m_pre.lengths[0] = len(prompt)
        m_pre.query_start_loc[0] = 0
        m_pre.query_start_loc[1] = len(prompt)
        m_pre.sample_indices[0] = len(prompt) - 1
        m_pre.live_counts[0] = len(prompt)
        m_pre.live_counts[1] = 1
        m_pre.page_table.fill_(-1)
        m_pre.page_table[0, 0] = 0
        m_pre.token_page_table.fill_(-1)
        m_pre.token_page_table[: len(prompt), 0] = 0

        _, pre_logits, _, _ = dec_pre(m_pre)
        assert torch.isfinite(pre_logits[0]).all()

        hf_embeds = emb[torch.tensor(prompt, dtype=torch.long, device=device)].clone()
        hf_embeds[3:7] = audio_feats
        hf_out = hf_lm(inputs_embeds=hf_embeds.unsqueeze(0), use_cache=True)
        ref_pre_logits = hf_out.logits[0, -1]
        pre_cos = torch.nn.functional.cosine_similarity(
            pre_logits[0].float().unsqueeze(0), ref_pre_logits.float().unsqueeze(0), dim=-1
        ).item()
        pre_max_diff = (pre_logits[0].float() - ref_pre_logits.float()).abs().max().item()
        assert pre_cos > 0.99, f"online-MXFP8 prefill cosine similarity too low: {pre_cos}"
        assert pre_max_diff < 0.35, f"online-MXFP8 prefill max abs diff too large: {pre_max_diff}"
        if not native_dense_activations:
            assert int(pre_logits[0].argmax()) == int(ref_pre_logits.argmax())
        else:
            assert int(ref_pre_logits.argmax()) in pre_logits[0].topk(5).indices.tolist()

        next_tok = 77
        m_dec.token_ids.zero_()
        m_dec.token_ids[0] = next_tok
        m_dec.positions.fill_(-1)
        m_dec.positions[0] = len(prompt)
        m_dec.starts.zero_()
        m_dec.starts[0] = len(prompt)
        m_dec.lengths.zero_()
        m_dec.lengths[0] = 1
        m_dec.query_start_loc.copy_(torch.tensor([0, 1, 1, 1, 1], dtype=torch.int32, device=device))
        m_dec.sample_indices.zero_()
        m_dec.live_counts[0] = 1
        m_dec.live_counts[1] = 1
        m_dec.page_table.fill_(-1)
        m_dec.page_table[0, 0] = 0
        m_dec.token_page_table.fill_(-1)
        m_dec.token_page_table[0, 0] = 0

        _, dec_logits, _, _ = dec_step(m_dec)
        assert torch.isfinite(dec_logits[0]).all()
        hf_dec_out = hf_lm(
            input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=device),
            past_key_values=hf_out.past_key_values,
            use_cache=True,
        )
        ref_dec_logits = hf_dec_out.logits[0, -1]
        dec_cos = torch.nn.functional.cosine_similarity(
            dec_logits[0].float().unsqueeze(0), ref_dec_logits.float().unsqueeze(0), dim=-1
        ).item()
        dec_max_diff = (dec_logits[0].float() - ref_dec_logits.float()).abs().max().item()
        assert dec_cos > 0.99, f"online-MXFP8 decode cosine similarity too low: {dec_cos}"
        assert dec_max_diff < 0.35, f"online-MXFP8 decode max abs diff too large: {dec_max_diff}"
        if not native_dense_activations:
            assert int(dec_logits[0].argmax()) == int(ref_dec_logits.argmax())
        else:
            assert int(ref_dec_logits.argmax()) in dec_logits[0].topk(5).indices.tolist()


@pytest.mark.skipif(
    not os.environ.get("FLARE_VOXTRAL_MINI_SNAPSHOT") and not os.environ.get("FLARE_VOXTRAL_SMALL_SNAPSHOT"),
    reason="Real-checkpoint parity requires FLARE_VOXTRAL_MINI_SNAPSHOT or FLARE_VOXTRAL_SMALL_SNAPSHOT",
)
@torch.no_grad()
def test_voxtral_real_checkpoint_online_mxfp8_loader_and_parity():
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    snapshots = [
        Path(env_val)
        for key in ("FLARE_VOXTRAL_MINI_SNAPSHOT", "FLARE_VOXTRAL_SMALL_SNAPSHOT")
        if (env_val := os.environ.get(key))
    ]
    device = torch.device("cuda", 0)
    prompt = [1, 3, 25, 4, 34, 1000, 1001, 1002]

    def _run_prefill_decode(weights, *, tag: str, native_dense_activations: bool):
        cfg = weights.config
        pool = ContinuationPool.for_model(cfg, slots=4, pages=16, device=device, kv_dtype="fp8")
        with RecordedPreparationSession(
            compile_workers=1,
            autotune_effort="off",
            native_dense_activations=native_dense_activations,
            device=device,
            checkpoint=tag,
            workload_schema="voxtral-real-test",
            numerical_policy="default",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            m_pre = Metadata.allocate(16, 1, 8, device)
            s_pre = DecoderScratch.allocate(cfg, 16, 1, device)
            dec_pre = PreparedDecoder(
                weights, s_pre, m_pre, pool, mode="prefill", session=session, workspace=arena, name="pre16", sample=True
            )
            m_dec = Metadata.allocate(4, 4, 8, device)
            s_dec = DecoderScratch.allocate(cfg, 4, 4, device)
            dec_step = PreparedDecoder(
                weights, s_dec, m_dec, pool, mode="decode", session=session, workspace=arena, name="dec4", sample=True
            )
            session.tune(show_progress=False)
            arena.release_preparation()
            dec_pre.release_outputs()
            dec_step.release_outputs()

            m_pre.token_ids.zero_()
            m_pre.token_ids[: len(prompt)] = torch.tensor(prompt, dtype=torch.int64, device=device)
            m_pre.positions.fill_(-1)
            m_pre.positions[: len(prompt)] = torch.arange(len(prompt), dtype=torch.int64, device=device)
            m_pre.starts[0] = 0
            m_pre.lengths[0] = len(prompt)
            m_pre.query_start_loc[0] = 0
            m_pre.query_start_loc[1] = len(prompt)
            m_pre.sample_indices[0] = len(prompt) - 1
            m_pre.live_counts[0] = len(prompt)
            m_pre.live_counts[1] = 1
            m_pre.page_table.fill_(-1)
            m_pre.page_table[0, 0] = 0
            m_pre.token_page_table.fill_(-1)
            m_pre.token_page_table[: len(prompt), 0] = 0

            _, pre_logits, _, _ = dec_pre(m_pre)
            next_tok = int(pre_logits[0].argmax())

            m_dec.token_ids.zero_()
            m_dec.token_ids[0] = next_tok
            m_dec.positions.fill_(-1)
            m_dec.positions[0] = len(prompt)
            m_dec.starts.zero_()
            m_dec.starts[0] = len(prompt)
            m_dec.lengths.zero_()
            m_dec.lengths[0] = 1
            m_dec.query_start_loc.copy_(torch.tensor([0, 1, 1, 1, 1], dtype=torch.int32, device=device))
            m_dec.sample_indices.zero_()
            m_dec.live_counts[0] = 1
            m_dec.live_counts[1] = 1
            m_dec.page_table.fill_(-1)
            m_dec.page_table[0, 0] = 0
            m_dec.token_page_table.fill_(-1)
            m_dec.token_page_table[0, 0] = 0

            _, dec_logits, _, _ = dec_step(m_dec)
            return pre_logits[0].float().cpu(), dec_logits[0].float().cpu()

    for snapshot in snapshots:
        manifest = inspect_indexed_checkpoint(snapshot)
        bf16_weights = ModelWeights.load(manifest, device, online_mxfp8=False)
        bf16_allocated = bf16_weights.allocated_bytes
        cfg = bf16_weights.config
        ref_pre, ref_dec = _run_prefill_decode(
            bf16_weights, tag=f"voxtral-real-bf16-{snapshot.name}", native_dense_activations=False
        )
        del bf16_weights
        torch.cuda.empty_cache()

        mxfp8_weights = ModelWeights.load(manifest, device, online_mxfp8=True)
        try:
            assert mxfp8_weights.embedding.dtype == torch.bfloat16
            assert mxfp8_weights.norm.dtype == torch.bfloat16
            assert mxfp8_weights.head.dtype == torch.bfloat16
            assert mxfp8_weights.audio.embed_positions.dtype == torch.float32
            assert mxfp8_weights.audio.projector_linear_1.dtype == torch.bfloat16
            assert mxfp8_weights.audio.projector_linear_2.dtype == torch.bfloat16
            for lw in mxfp8_weights.layers:
                assert lw.input_norm.dtype == torch.bfloat16
                assert lw.post_attention_norm.dtype == torch.bfloat16
                assert isinstance(lw.qkv, MXFP8LinearWeight)
                assert isinstance(lw.output, MXFP8LinearWeight)
                assert isinstance(lw.mlp.gate_up, MXFP8LinearWeight)
                assert isinstance(lw.mlp.down, MXFP8LinearWeight)

            tower = audio_tower_bytes(cfg.hidden)
            expected_total = online_mxfp8_device_bytes(cfg, bf16_allocated - tower) + tower
            assert abs(mxfp8_weights.allocated_bytes - expected_total) / expected_total < 0.02

            for native in (False, True):
                pre_logits, dec_logits = _run_prefill_decode(
                    mxfp8_weights,
                    tag=f"voxtral-real-mxfp8-{snapshot.name}-n{int(native)}",
                    native_dense_activations=native,
                )
                assert torch.isfinite(pre_logits).all() and torch.isfinite(dec_logits).all()
                pre_cos = torch.nn.functional.cosine_similarity(
                    pre_logits.unsqueeze(0), ref_pre.unsqueeze(0), dim=-1
                ).item()
                dec_cos = torch.nn.functional.cosine_similarity(
                    dec_logits.unsqueeze(0), ref_dec.unsqueeze(0), dim=-1
                ).item()
                assert pre_cos > 0.995, f"{snapshot.name} native={native}: prefill cos={pre_cos}"
                assert dec_cos > 0.995, f"{snapshot.name} native={native}: decode cos={dec_cos}"
                assert int(pre_logits.argmax()) == int(ref_pre.argmax())
                assert int(dec_logits.argmax()) == int(ref_dec.argmax())
        finally:
            del mxfp8_weights
            torch.cuda.empty_cache()
