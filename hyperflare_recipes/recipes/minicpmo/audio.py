# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured MiniCPM-o 5.5 Whisper-medium audio encoder, 5x pooler, and GPU log-mel frontend."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import (
    AUDIO_ATTENTION_CHUNK_FRAMES,
    AUDIO_CHUNK_LENGTH_S,
    AUDIO_D_MODEL,
    AUDIO_DYNAMIC_RANGE_DB,
    AUDIO_HOP_LENGTH,
    AUDIO_MAX_CNN_FRAMES,
    AUDIO_MAX_MEL_FRAMES,
    AUDIO_MAX_SAMPLES,
    AUDIO_MAX_TOKENS,
    AUDIO_MEL_FLOOR,
    AUDIO_N_FFT,
    AUDIO_NUM_MEL_BINS,
    AUDIO_POOL_STEP,
    AUDIO_SAMPLE_RATE,
    matches_supported_audio_contract,
    supports_audio_config,
)

__all__ = [
    "AudioWeights",
    "MiniCPMOAudioFrontend",
    "PreparedAudioEncoder",
    "matches_supported_audio_contract",
    "supports_audio_config",
]


@weight_container(("apm_parameters", "proj_w1", "proj_b1", "proj_w2", "proj_b2"))
@dataclass(frozen=True)
class AudioWeights:
    """BF16 ``apm.*`` Whisper-medium encoder weights and ``audio_projection_layer.*`` MLP weights."""

    apm_parameters: dict[str, torch.Tensor]
    proj_w1: torch.Tensor
    proj_b1: torch.Tensor
    proj_w2: torch.Tensor
    proj_b2: torch.Tensor

    @classmethod
    def load(cls, module: torch.nn.Module, text_hidden: int, loader) -> AudioWeights:
        named_params = list(module.named_parameters())
        param_keys = tuple(f"apm.{path}" for path, _ in named_params)
        proj_keys = (
            "audio_projection_layer.linear1.weight",
            "audio_projection_layer.linear1.bias",
            "audio_projection_layer.linear2.weight",
            "audio_projection_layer.linear2.bias",
        )
        loaded = loader.load_tensors((*param_keys, *proj_keys))
        loaded_apm = loaded[: len(param_keys)]
        proj_w1, proj_b1, proj_w2, proj_b2 = loaded[len(param_keys) :]

        apm_parameters: dict[str, torch.Tensor] = {}
        for (path, expected), tensor in zip(named_params, loaded_apm, strict=True):
            if tensor.dtype != torch.bfloat16:
                raise ValueError(
                    f"MiniCPM-o audio requires BF16 apm weights; parameter {path} has dtype {tensor.dtype}"
                )
            if tensor.shape != expected.shape:
                raise ValueError(
                    f"MiniCPM-o audio parameter {path} shape {tuple(tensor.shape)} != {tuple(expected.shape)}"
                )
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"MiniCPM-o audio parameter {path} contains non-finite values")
            apm_parameters[path] = tensor

        expected_proj = (
            ("linear1.weight", proj_w1, (text_hidden, AUDIO_D_MODEL)),
            ("linear1.bias", proj_b1, (text_hidden,)),
            ("linear2.weight", proj_w2, (text_hidden, text_hidden)),
            ("linear2.bias", proj_b2, (text_hidden,)),
        )
        for label, tensor, shape in expected_proj:
            if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
                raise ValueError(
                    f"MiniCPM-o audio_projection_layer.{label} must be BF16 {shape}, "
                    f"got {tensor.dtype} {tuple(tensor.shape)}"
                )
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"MiniCPM-o audio_projection_layer.{label} contains non-finite values")

        return cls(
            apm_parameters=apm_parameters,
            proj_w1=proj_w1,
            proj_b1=proj_b1,
            proj_w2=proj_w2,
            proj_b2=proj_b2,
        )

    @classmethod
    def from_checkpoint(
        cls,
        loader,
        audio_config,
        text_hidden: int,
        *,
        pool_step: int = AUDIO_POOL_STEP,
        chunk_length: float = AUDIO_CHUNK_LENGTH_S,
    ) -> AudioWeights:
        if not matches_supported_audio_contract(
            audio_config,
            pool_step=pool_step,
            chunk_length=chunk_length,
        ):
            raise ValueError(
                "MiniCPM-o audio requires the 24-layer 1024-dim Whisper-medium audio tower (pool_step=5, chunk_length=1.0)"
            )
        from transformers.models.whisper.configuration_whisper import WhisperConfig
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        whisper_cfg = (
            audio_config
            if isinstance(audio_config, WhisperConfig)
            else WhisperConfig.from_dict(audio_config)
        )
        if not matches_supported_audio_contract(
            whisper_cfg,
            pool_step=pool_step,
            chunk_length=chunk_length,
        ):
            raise ValueError(
                "MiniCPM-o audio requires the 24-layer 1024-dim Whisper-medium audio tower (pool_step=5, chunk_length=1.0)"
            )
        with torch.device("meta"):
            module = WhisperEncoder(whisper_cfg)
        return cls.load(module, text_hidden, loader)


class MiniCPMOAudioFrontend:
    """CUDA-graph-capturable 80-bin Whisper log-mel frontend matching ``MiniCPMAAudioProcessor``.

    Replaces cuFFT with precomputed Hann-windowed cosine/sine DFT matrices over a
    reflect-padded 30 s (480,000-sample) mono 16 kHz buffer so CUDA graph capture
    allocates zero dynamic cuFFT plans while matching ``WhisperFeatureExtractor``
    (Slaney filterbank, ``log10`` floor ``1e-10``, dynamic ``max - 8.0`` clamp,
    and ``(x + 4.0) / 4.0`` scaling) to FP32 rounding.
    """

    def __init__(self, device: torch.device) -> None:
        from transformers.audio_utils import window_function
        from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor

        win = window_function(AUDIO_N_FFT, "hann").astype(np.float64)
        n = np.arange(AUDIO_N_FFT, dtype=np.float64)[:, None]
        k = np.arange(AUDIO_N_FFT // 2 + 1, dtype=np.float64)[None, :]
        angles = 2.0 * math.pi * n * k / float(AUDIO_N_FFT)
        dft_cos = torch.from_numpy((win[:, None] * np.cos(angles)).astype(np.float32))
        dft_sin = torch.from_numpy((-win[:, None] * np.sin(angles)).astype(np.float32))

        extractor = WhisperFeatureExtractor(
            feature_size=AUDIO_NUM_MEL_BINS,
            sampling_rate=AUDIO_SAMPLE_RATE,
            hop_length=AUDIO_HOP_LENGTH,
            chunk_length=AUDIO_MAX_SAMPLES // AUDIO_SAMPLE_RATE,
            n_fft=AUDIO_N_FFT,
        )
        mel_fb = torch.from_numpy(extractor.mel_filters.astype(np.float32))

        self.dft_cos = persistent_copy(dft_cos.to(device=device))
        self.dft_sin = persistent_copy(dft_sin.to(device=device))
        self.mel_filters = persistent_copy(mel_fb.to(device=device))
        self.sample_idx = persistent_copy(torch.arange(AUDIO_MAX_SAMPLES, dtype=torch.int32, device=device))
        self.frame_idx = persistent_copy(torch.arange(AUDIO_MAX_MEL_FRAMES, dtype=torch.int32, device=device))
        for tensor in (self.dft_cos, self.dft_sin, self.mel_filters, self.sample_idx, self.frame_idx):
            record_numeric_tensor(tensor)

    def __call__(
        self,
        audio_tensor: torch.Tensor,
        audio_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert fixed-capacity 16 kHz PCM into ``(log_mel [1, 80, 3000] bf16, mask [1, 3000] bool, mel_frames [1] int32)``."""
        length = audio_length.reshape(1).to(torch.int32).clamp(0, AUDIO_MAX_SAMPLES)
        waveform = torch.where(self.sample_idx < length, audio_tensor.reshape(AUDIO_MAX_SAMPLES), 0.0)
        half = AUDIO_N_FFT // 2
        padded = torch.cat(
            (
                waveform[1 : half + 1].flip(0),
                waveform,
                waveform[AUDIO_MAX_SAMPLES - half - 1 : AUDIO_MAX_SAMPLES - 1].flip(0),
            ),
            dim=0,
        )
        frames = padded.unfold(0, AUDIO_N_FFT, AUDIO_HOP_LENGTH)[:AUDIO_MAX_MEL_FRAMES]
        real = frames @ self.dft_cos
        imag = frames @ self.dft_sin
        power = real.square() + imag.square()
        mel = power @ self.mel_filters
        log_spec = torch.clamp(mel, min=AUDIO_MEL_FLOOR).log10()
        threshold = log_spec.amax() - AUDIO_DYNAMIC_RANGE_DB
        log_spec = (torch.maximum(log_spec, threshold) + 4.0) * 0.25

        mel_frames = torch.where(
            length > 0,
            (length + (AUDIO_HOP_LENGTH - 1)) // AUDIO_HOP_LENGTH,
            0,
        ).clamp(0, AUDIO_MAX_MEL_FRAMES)
        mask = self.frame_idx < mel_frames
        log_mel = torch.where(mask[:, None], log_spec, 0.0).transpose(0, 1).contiguous().to(torch.bfloat16)
        return log_mel.unsqueeze(0), mask.unsqueeze(0), mel_frames


class PreparedAudioEncoder:
    """Encode fixed-capacity mono 16 kHz PCM into 10 Hz text-space MiniCPM-o 5.5 audio soft tokens.

    Executes ``MiniCPMOAudioFrontend`` -> ``apm`` (24-layer Whisper-medium with
    1.0 s = 50-frame block-causal attention matching ``MiniCPMO.get_audio_embedding``
    at ``audio_chunk_length=1.0``) -> ``audio_projection_layer`` -> ``AvgPool1d(5, 5)``
    inside a single static-shape CUDA graph with zero host-device synchronization.
    """

    def __init__(self, module: torch.nn.Module, weights: AudioWeights, *, device: torch.device) -> None:
        config = module.config
        if not matches_supported_audio_contract(config):
            raise ValueError(
                "MiniCPM-o Whisper configuration differs from the 24-layer 1024-dim audio contract"
            )
        config._attn_implementation = "sdpa"
        self.device = device
        self.module = module
        self.text_hidden = int(weights.proj_w2.shape[0])
        self.frontend = MiniCPMOAudioFrontend(device)

        expected_params = {path for path, _ in module.named_parameters()}
        if set(weights.apm_parameters) != expected_params:
            raise ValueError("MiniCPM-o audio weights do not match expected WhisperEncoder parameter keys")
        all_tensors = (
            *weights.apm_parameters.values(),
            weights.proj_w1,
            weights.proj_b1,
            weights.proj_w2,
            weights.proj_b2,
        )
        if any(t.device != device for t in all_tensors):
            raise ValueError(f"MiniCPM-o audio weights must reside on {device}")

        for path, tensor in weights.apm_parameters.items():
            parent, _, attribute = path.rpartition(".")
            target = module.get_submodule(parent) if parent else module
            setattr(target, attribute, torch.nn.Parameter(tensor, requires_grad=False))

        self.proj_w1 = weights.proj_w1
        self.proj_b1 = weights.proj_b1
        self.proj_w2 = weights.proj_w2
        self.proj_b2 = weights.proj_b2

        cnn_idx = torch.arange(AUDIO_MAX_CNN_FRAMES, dtype=torch.int32, device=device)
        block_upper = (((cnn_idx // AUDIO_ATTENTION_CHUNK_FRAMES) + 1) * AUDIO_ATTENTION_CHUNK_FRAMES)[:, None]
        self.cnn_idx = persistent_copy(cnn_idx)
        self.block_upper = persistent_copy(block_upper)
        self.pool_idx = persistent_copy(torch.arange(AUDIO_MAX_TOKENS, dtype=torch.int32, device=device))
        self._zero_bf16 = persistent_copy(torch.zeros((), dtype=torch.bfloat16, device=device))
        self._neg_inf_bf16 = persistent_copy(torch.full((), float("-inf"), dtype=torch.bfloat16, device=device))
        for tensor in (
            self.cnn_idx,
            self.block_upper,
            self.pool_idx,
            self._zero_bf16,
            self._neg_inf_bf16,
        ):
            record_numeric_tensor(tensor)

    def __call__(
        self,
        audio_tensor: torch.Tensor,
        audio_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(features [300, text_hidden] bf16, valid_tokens [1] int32)``."""
        log_mel, mel_mask, mel_frames = self.frontend(audio_tensor, audio_length)
        conv1_out = F.gelu(self.module.conv1(log_mel))
        # Zero padded mel frames after conv1 so stride-2 conv2 matches dynamic-length slicing exactly.
        conv1_out = torch.where(mel_mask[:, None, :], conv1_out, 0.0)
        inputs_embeds = F.gelu(self.module.conv2(conv1_out)).permute(0, 2, 1)
        hidden_states = inputs_embeds + self.module.embed_positions.weight

        cnn_len = torch.where(mel_frames > 0, (mel_frames - 1) // 2 + 1, 0)
        safe_cnn_len = cnn_len.clamp(1, AUDIO_MAX_CNN_FRAMES)
        allowed = (self.cnn_idx[None, :] < self.block_upper) & (self.cnn_idx[None, :] < safe_cnn_len)
        attention_mask = torch.where(allowed, self._zero_bf16, self._neg_inf_bf16)[None, None, :, :]

        for encoder_layer in self.module.layers:
            hidden_states = encoder_layer(hidden_states, attention_mask=attention_mask)
        hidden_states = self.module.layer_norm(hidden_states)

        projected = F.linear(
            F.relu(F.linear(hidden_states[0], self.proj_w1, self.proj_b1)),
            self.proj_w2,
            self.proj_b2,
        )
        pooled = F.avg_pool1d(
            projected.transpose(0, 1).unsqueeze(0),
            kernel_size=AUDIO_POOL_STEP,
            stride=AUDIO_POOL_STEP,
        ).squeeze(0).transpose(0, 1)

        valid_tokens = torch.where(
            cnn_len >= AUDIO_POOL_STEP,
            (cnn_len - AUDIO_POOL_STEP) // AUDIO_POOL_STEP + 1,
            0,
        ).reshape(1)
        valid_mask = self.pool_idx < valid_tokens
        features = torch.where(valid_mask[:, None], pooled, 0)
        return features, valid_tokens
