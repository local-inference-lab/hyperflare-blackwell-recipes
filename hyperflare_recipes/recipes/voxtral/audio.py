# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured Voxtral Whisper log-mel frontend, 32-layer audio encoder, and 4x multimodal projector."""

from __future__ import annotations

import math
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import (
    AUDIO_CHUNK_SAMPLES,
    AUDIO_ENCODER_HEAD_DIM,
    AUDIO_ENCODER_HEADS,
    AUDIO_ENCODER_HIDDEN,
    AUDIO_ENCODER_LAYERS,
    AUDIO_HOP_LENGTH,
    AUDIO_MEL_FRAMES_PER_CHUNK,
    AUDIO_N_FFT,
    AUDIO_NUM_MEL_BINS,
    AUDIO_PROJECTOR_INPUT_DIM,
    AUDIO_SAMPLE_RATE,
    AUDIO_SOURCE_POSITIONS,
    AUDIO_TOKENS_PER_CHUNK,
    DEFAULT_MAX_AUDIO_CHUNKS,
    VoxtralConfig,
    audio_max_samples,
    audio_max_tokens,
    validate_max_audio_chunks,
)
from .weights import AudioEncoderWeights

_STFT_PAD = AUDIO_N_FFT // 2  # 200 samples reflect pad for center=True STFT
_MEL_FLOOR = 1e-10
_LOG_MEL_DYNAMIC_RANGE = 8.0


class VoxtralAudioFrontend:
    """CUDA-graph-capturable Whisper log-mel frontend matching ``WhisperFeatureExtractor`` + ``VoxtralProcessor``.

    Replaces cuFFT with precomputed real/imaginary DFT projection matrices
    (periodic Hann window folded in) and Slaney mel filterbanks so CUDA graph
    capture performs zero transient plan allocations.
    """

    def __init__(self, device: torch.device, *, max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS):
        from transformers.audio_utils import mel_filter_bank

        self.max_chunks = validate_max_audio_chunks(max_chunks)
        self.max_samples = audio_max_samples(self.max_chunks)
        self.max_frames = self.max_chunks * AUDIO_MEL_FRAMES_PER_CHUNK
        self.max_tokens = audio_max_tokens(self.max_chunks)

        # Periodic Hann window matches torch.hann_window(400) and transformers window_function(400, "hann").
        n = np.arange(AUDIO_N_FFT, dtype=np.float64)
        win = 0.5 * (1.0 - np.cos(2.0 * math.pi * n / AUDIO_N_FFT))
        k = np.arange(AUDIO_N_FFT // 2 + 1, dtype=np.float64)[None, :]
        angles = 2.0 * math.pi * n[:, None] * k / AUDIO_N_FFT
        dft_cos = torch.from_numpy((win[:, None] * np.cos(angles)).astype(np.float32))
        dft_sin = torch.from_numpy((-win[:, None] * np.sin(angles)).astype(np.float32))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mel_fb = mel_filter_bank(
                num_frequency_bins=AUDIO_N_FFT // 2 + 1,
                num_mel_filters=AUDIO_NUM_MEL_BINS,
                min_frequency=0.0,
                max_frequency=8000.0,
                sampling_rate=AUDIO_SAMPLE_RATE,
                norm="slaney",
                mel_scale="slaney",
            ).astype(np.float32)

        self.dft_cos = persistent_copy(dft_cos.to(device=device))
        self.dft_sin = persistent_copy(dft_sin.to(device=device))
        self.mel_filters = persistent_copy(torch.from_numpy(mel_fb).to(device=device))
        self.sample_idx = persistent_copy(torch.arange(self.max_samples, dtype=torch.int32, device=device))
        self.frame_idx = persistent_copy(torch.arange(self.max_frames, dtype=torch.int32, device=device))
        self.reflect_offsets = persistent_copy(torch.arange(_STFT_PAD, dtype=torch.int64, device=device))
        self._log_floor = persistent_copy(torch.tensor(-10.0, dtype=torch.float32, device=device))
        for tensor in (
            self.dft_cos,
            self.dft_sin,
            self.mel_filters,
            self.sample_idx,
            self.frame_idx,
            self.reflect_offsets,
            self._log_floor,
        ):
            record_numeric_tensor(tensor)

    def __call__(
        self,
        audio_tensor: torch.Tensor,
        audio_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert fixed-capacity mono 16 kHz PCM into ``([max_chunks, 128, 3000] bf16, valid_tokens [1] int32)``."""
        length = audio_length.reshape(1).to(torch.int32).clamp(0, self.max_samples)
        waveform = audio_tensor.reshape(self.max_samples).to(torch.float32)
        waveform = torch.where(self.sample_idx < length, waveform, 0.0)

        num_chunks = torch.where(
            length > 0,
            ((length - 1) // AUDIO_CHUNK_SAMPLES) + 1,
            0,
        ).clamp(0, self.max_chunks)
        active_samples = num_chunks.to(torch.int64) * AUDIO_CHUNK_SAMPLES
        active_frames = num_chunks * AUDIO_MEL_FRAMES_PER_CHUNK

        # Reflect-pad by 200 samples on both sides to match torch.stft(..., center=True, pad_mode="reflect").
        # When active_samples < max_samples, mirror the active tail into the immediately following 200
        # inactive samples so frame (active_frames - 1) matches STFT on waveform[:active_samples] exactly.
        padded = F.pad(waveform.unsqueeze(0), (_STFT_PAD, _STFT_PAD), mode="reflect").squeeze(0)
        needs_tail_reflect = (num_chunks > 0) & (num_chunks < self.max_chunks)
        tail_src = (active_samples - 2 - self.reflect_offsets).clamp(0, self.max_samples - 1)
        tail_dst = (_STFT_PAD + active_samples + self.reflect_offsets).clamp(0, self.max_samples + 2 * _STFT_PAD - 1)
        tail_vals = torch.where(needs_tail_reflect, waveform[tail_src], padded[tail_dst])
        padded = padded.scatter(0, tail_dst, tail_vals)

        frames = padded.unfold(0, AUDIO_N_FFT, AUDIO_HOP_LENGTH)[: self.max_frames]
        real = frames @ self.dft_cos
        imag = frames @ self.dft_sin
        power = real * real + imag * imag
        mel = power @ self.mel_filters
        log_spec = torch.clamp(mel, min=_MEL_FLOOR).log10()

        frame_live = self.frame_idx < active_frames
        max_val = torch.where(frame_live[:, None], log_spec, self._log_floor).max()
        log_spec = torch.maximum(log_spec, max_val - _LOG_MEL_DYNAMIC_RANGE)
        log_spec = (log_spec + 4.0) / 4.0
        log_spec = torch.where(frame_live[:, None], log_spec, 0.0)

        mel_chunks = (
            log_spec.view(self.max_chunks, AUDIO_MEL_FRAMES_PER_CHUNK, AUDIO_NUM_MEL_BINS)
            .transpose(1, 2)
            .contiguous()
            .to(torch.bfloat16)
        )
        valid_tokens = (num_chunks * AUDIO_TOKENS_PER_CHUNK).to(torch.int32).reshape(1)
        return mel_chunks, valid_tokens


class PreparedVoxtralAudioEncoder:
    """Encode fixed-capacity mono 16 kHz PCM into text-space Voxtral audio embeddings.

    Runs the Whisper log-mel frontend, 2-layer convolutional stem, 32-layer
    bidirectional Transformer encoder, and 4x downsampling GELU multimodal
    projector inside one captured CUDA graph with zero host-device sync.
    """

    def __init__(
        self,
        weights: AudioEncoderWeights,
        config: VoxtralConfig,
        *,
        max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS,
        device: torch.device,
    ):
        if len(weights.layers) != AUDIO_ENCODER_LAYERS:
            raise ValueError(
                f"Voxtral audio encoder requires {AUDIO_ENCODER_LAYERS} layers, got {len(weights.layers)}"
            )
        weight_tensors = [
            weights.conv1_weight,
            weights.conv1_bias,
            weights.conv2_weight,
            weights.conv2_bias,
            weights.embed_positions,
            weights.layer_norm_weight,
            weights.layer_norm_bias,
            weights.projector_linear_1,
            weights.projector_linear_2,
        ]
        for layer in weights.layers:
            weight_tensors.extend(
                (
                    layer.self_attn_layer_norm_weight,
                    layer.self_attn_layer_norm_bias,
                    layer.q_proj_weight,
                    layer.q_proj_bias,
                    layer.k_proj_weight,
                    layer.v_proj_weight,
                    layer.v_proj_bias,
                    layer.out_proj_weight,
                    layer.out_proj_bias,
                    layer.final_layer_norm_weight,
                    layer.final_layer_norm_bias,
                    layer.fc1_weight,
                    layer.fc1_bias,
                    layer.fc2_weight,
                    layer.fc2_bias,
                )
            )
        if any(t.device != device for t in weight_tensors):
            raise ValueError(f"Voxtral audio weights must reside on {device}")
        self.weights = weights
        self.config = config
        self.device = device
        self.max_chunks = validate_max_audio_chunks(max_chunks)
        self.max_tokens = audio_max_tokens(self.max_chunks)
        self.frontend = VoxtralAudioFrontend(device, max_chunks=self.max_chunks)
        self._scale = AUDIO_ENCODER_HEAD_DIM**-0.5
        self._token_idx = persistent_copy(torch.arange(self.max_tokens, dtype=torch.int32, device=device))
        record_numeric_tensor(self._token_idx)

    def encode_mel(self, mel_chunks: torch.Tensor) -> torch.Tensor:
        """Encode ``[batch, 128, 3000]`` BF16 log-mel chunks into ``[batch * 375, text_hidden]`` BF16."""
        w = self.weights
        bsz = mel_chunks.shape[0]
        x = F.gelu(F.conv1d(mel_chunks, w.conv1_weight, w.conv1_bias, stride=1, padding=1))
        x = F.gelu(F.conv1d(x, w.conv2_weight, w.conv2_bias, stride=2, padding=1))
        x = x.transpose(1, 2)
        # Match VoxtralEncoder.forward: add FP32 embed_positions and cast back to BF16.
        x = (x + w.embed_positions).to(x.dtype)

        norm_shape = (AUDIO_ENCODER_HIDDEN,)
        for layer in w.layers:
            residual = x
            h = F.layer_norm(x, norm_shape, layer.self_attn_layer_norm_weight, layer.self_attn_layer_norm_bias, 1e-5)
            q = (
                (F.linear(h, layer.q_proj_weight, layer.q_proj_bias) * self._scale)
                .view(bsz, AUDIO_SOURCE_POSITIONS, AUDIO_ENCODER_HEADS, AUDIO_ENCODER_HEAD_DIM)
                .transpose(1, 2)
            )
            k = (
                F.linear(h, layer.k_proj_weight)
                .view(bsz, AUDIO_SOURCE_POSITIONS, AUDIO_ENCODER_HEADS, AUDIO_ENCODER_HEAD_DIM)
                .transpose(1, 2)
            )
            v = (
                F.linear(h, layer.v_proj_weight, layer.v_proj_bias)
                .view(bsz, AUDIO_SOURCE_POSITIONS, AUDIO_ENCODER_HEADS, AUDIO_ENCODER_HEAD_DIM)
                .transpose(1, 2)
            )
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=1.0)
            attn = attn.transpose(1, 2).reshape(bsz, AUDIO_SOURCE_POSITIONS, AUDIO_ENCODER_HIDDEN)
            x = residual + F.linear(attn, layer.out_proj_weight, layer.out_proj_bias)

            residual = x
            h = F.layer_norm(x, norm_shape, layer.final_layer_norm_weight, layer.final_layer_norm_bias, 1e-5)
            h = F.gelu(F.linear(h, layer.fc1_weight, layer.fc1_bias))
            x = residual + F.linear(h, layer.fc2_weight, layer.fc2_bias)

        x = F.layer_norm(x, norm_shape, w.layer_norm_weight, w.layer_norm_bias, 1e-5)
        x = x.reshape(-1, AUDIO_PROJECTOR_INPUT_DIM)
        x = F.gelu(F.linear(x, w.projector_linear_1))
        return F.linear(x, w.projector_linear_2)

    def __call__(
        self,
        audio_tensor: torch.Tensor,
        audio_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(features [max_tokens, text_hidden] bf16, valid_tokens [1] int32)``."""
        mel_chunks, valid_tokens = self.frontend(audio_tensor, audio_length)
        projected = self.encode_mel(mel_chunks)
        valid_mask = self._token_idx < valid_tokens
        features = torch.where(valid_mask[:, None], projected, 0)
        return features, valid_tokens
