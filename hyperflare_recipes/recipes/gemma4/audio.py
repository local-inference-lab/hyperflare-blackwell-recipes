# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured Gemma 4 E2B/E4B USM Conformer audio encoder and GPU log-mel frontend."""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import (
    AUDIO_ATTENTION_CHUNK_SIZE,
    AUDIO_ATTENTION_CONTEXT_LEFT,
    AUDIO_ATTENTION_CONTEXT_RIGHT,
    AUDIO_CONV_KERNEL_SIZE,
    AUDIO_FFT_LENGTH,
    AUDIO_FRAME_LENGTH,
    AUDIO_HEADS,
    AUDIO_HIDDEN,
    AUDIO_HOP_LENGTH,
    AUDIO_LAYERS,
    AUDIO_MAX_FREQUENCY,
    AUDIO_MAX_MEL_FRAMES,
    AUDIO_MAX_SAMPLES,
    AUDIO_MAX_TOKENS,
    AUDIO_MEL_FLOOR,
    AUDIO_MIN_FREQUENCY,
    AUDIO_NUM_MEL_BINS,
    AUDIO_OUTPUT_PROJ_DIMS,
    AUDIO_SAMPLE_RATE,
    AUDIO_SUBSAMPLING_CONV_CHANNELS,
)


def _matches_numeric(value, expected: float) -> bool:
    return type(value) in (int, float) and float(value) == expected


def matches_supported_audio_contract(config) -> bool:
    """Return whether ``config`` matches the 12-layer 1024-dim Gemma 4 USM Conformer audio contract."""
    if config is None:
        return False
    get = config.get if isinstance(config, dict) else (lambda key, default=None: getattr(config, key, default))
    subsampling = get("subsampling_conv_channels")
    if isinstance(subsampling, list):
        subsampling = tuple(subsampling)
    return (
        get("model_type", "gemma4_audio") == "gemma4_audio"
        and get("hidden_size") == AUDIO_HIDDEN
        and get("num_hidden_layers") == AUDIO_LAYERS
        and get("num_attention_heads") == AUDIO_HEADS
        and get("hidden_act", "silu") == "silu"
        and subsampling == AUDIO_SUBSAMPLING_CONV_CHANNELS
        and get("conv_kernel_size", AUDIO_CONV_KERNEL_SIZE) == AUDIO_CONV_KERNEL_SIZE
        and get("attention_chunk_size", AUDIO_ATTENTION_CHUNK_SIZE) == AUDIO_ATTENTION_CHUNK_SIZE
        and get("attention_context_left", AUDIO_ATTENTION_CONTEXT_LEFT) == AUDIO_ATTENTION_CONTEXT_LEFT
        and get("attention_context_right", AUDIO_ATTENTION_CONTEXT_RIGHT) == AUDIO_ATTENTION_CONTEXT_RIGHT
        and get("output_proj_dims") == AUDIO_OUTPUT_PROJ_DIMS
        and bool(get("use_clipped_linears", True))
        and _matches_numeric(get("residual_weight", 0.5), 0.5)
        and _matches_numeric(get("attention_logit_cap", 50.0), 50.0)
    )


def supports_audio_config(config) -> bool:
    """Return whether a Gemma 4 ModelConfig carries the supported USM Conformer audio tower contract."""
    return (
        config.architecture == "Gemma4ForConditionalGeneration"
        and matches_supported_audio_contract(config.audio_config)
    )


@weight_container(("parameters", "buffers", "projection"))
@dataclass(frozen=True)
class AudioWeights:
    parameters: dict[str, torch.Tensor]
    buffers: dict[str, torch.Tensor]
    projection: torch.Tensor

    @classmethod
    def load(cls, module, embed, loader):
        text_hidden = embed.embedding_projection.out_features
        named_params = list(module.named_parameters())
        param_names = tuple(f"model.audio_tower.{path}" for path, _ in named_params)
        loaded_params = loader.load_tensors(param_names)
        parameters = {}
        for (path, param), tensor in zip(named_params, loaded_params, strict=True):
            if tensor.dtype != torch.bfloat16:
                raise ValueError(
                    f"Gemma 4 audio requires a BF16 tower; parameter {path} has dtype {tensor.dtype}"
                )
            if tensor.shape != param.shape:
                raise ValueError(
                    f"Gemma 4 audio parameter {path} shape {tuple(tensor.shape)} != {tuple(param.shape)}"
                )
            parameters[path] = tensor

        # Persistent clip-bound buffers (input_min/input_max/output_min/output_max) live in state_dict.
        param_key_set = {path for path, _ in named_params}
        state_keys = [path for path in module.state_dict().keys() if path not in param_key_set]
        buffer_map = dict(module.named_buffers(remove_duplicate=False))
        loaded_buffers = loader.load_tensors(tuple(f"model.audio_tower.{path}" for path in state_keys))
        buffers = {}
        scalar_buffers = []
        for path, tensor in zip(state_keys, loaded_buffers, strict=True):
            expected = buffer_map[path]
            if tensor.dtype != torch.bfloat16:
                raise ValueError(
                    f"Gemma 4 audio buffer {path} must be BF16, got {tensor.dtype}"
                )
            if tensor.shape != expected.shape:
                raise ValueError(
                    f"Gemma 4 audio buffer {path} shape {tuple(tensor.shape)} != {tuple(expected.shape)}"
                )
            buffers[path] = tensor
            if tensor.ndim == 0:
                scalar_buffers.append((path, tensor))
            elif torch.isnan(tensor).any():
                raise ValueError(f"Gemma 4 audio buffer {path} contains NaN")
        if scalar_buffers and torch.isnan(torch.stack([t for _, t in scalar_buffers])).any():
            for path, tensor in scalar_buffers:
                if torch.isnan(tensor).any():
                    raise ValueError(f"Gemma 4 audio buffer {path} contains NaN")

        projection = loader.load_tensor("model.embed_audio.embedding_projection.weight")
        if projection.dtype != torch.bfloat16 or projection.shape != (text_hidden, AUDIO_OUTPUT_PROJ_DIMS):
            raise ValueError(
                f"Gemma 4 audio projection must be BF16 ({text_hidden}, {AUDIO_OUTPUT_PROJ_DIMS}), "
                f"got {projection.dtype} {tuple(projection.shape)}"
            )
        return cls(parameters=parameters, buffers=buffers, projection=projection)

    @classmethod
    def from_checkpoint(cls, loader, audio_config, text_config):
        if not matches_supported_audio_contract(audio_config):
            raise ValueError(
                "Gemma 4 audio requires the 12-layer 1024-dim clipped-linear USM Conformer audio tower"
            )
        from transformers.models.gemma4.configuration_gemma4 import (
            Gemma4AudioConfig,
            Gemma4TextConfig,
        )
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4AudioModel,
            Gemma4MultimodalEmbedder,
        )

        audio = (
            audio_config
            if isinstance(audio_config, Gemma4AudioConfig)
            else Gemma4AudioConfig.from_dict(audio_config)
        )
        if not matches_supported_audio_contract(audio):
            raise ValueError(
                "Gemma 4 audio requires the 12-layer 1024-dim clipped-linear USM Conformer audio tower"
            )
        text = (
            text_config
            if isinstance(text_config, Gemma4TextConfig)
            else Gemma4TextConfig.from_dict(text_config)
        )
        with torch.device("meta"):
            module = Gemma4AudioModel(audio)
            embed = Gemma4MultimodalEmbedder(audio, text)
        return cls.load(module, embed, loader)


class Gemma4AudioFrontend:
    """CUDA-graph-capturable log-mel frontend matching ``Gemma4AudioFeatureExtractor``.

    Replaces cuFFT with precomputed real/imaginary DFT projection matrices
    (Hann window folded in) so capture performs zero transient plan allocations.
    """

    def __init__(self, device: torch.device):
        from transformers.audio_utils import mel_filter_bank, window_function

        win = window_function(AUDIO_FRAME_LENGTH).astype(np.float64)
        n = np.arange(AUDIO_FRAME_LENGTH, dtype=np.float64)[:, None]
        k = np.arange(AUDIO_FFT_LENGTH // 2 + 1, dtype=np.float64)[None, :]
        angles = 2.0 * math.pi * n * k / AUDIO_FFT_LENGTH
        dft_cos = torch.from_numpy((win[:, None] * np.cos(angles)).astype(np.float32))
        dft_sin = torch.from_numpy((-win[:, None] * np.sin(angles)).astype(np.float32))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mel_fb = mel_filter_bank(
                num_frequency_bins=AUDIO_FFT_LENGTH // 2 + 1,
                num_mel_filters=AUDIO_NUM_MEL_BINS,
                min_frequency=AUDIO_MIN_FREQUENCY,
                max_frequency=AUDIO_MAX_FREQUENCY,
                sampling_rate=AUDIO_SAMPLE_RATE,
                norm=None,
                mel_scale="htk",
            ).astype(np.float32)

        self.dft_cos = persistent_copy(dft_cos.to(device=device))
        self.dft_sin = persistent_copy(dft_sin.to(device=device))
        self.mel_filters = persistent_copy(torch.from_numpy(mel_fb).to(device=device))
        self.sample_idx = persistent_copy(torch.arange(AUDIO_MAX_SAMPLES, dtype=torch.int32, device=device))
        self.frame_idx = persistent_copy(torch.arange(AUDIO_MAX_MEL_FRAMES, dtype=torch.int32, device=device))
        for tensor in (self.dft_cos, self.dft_sin, self.mel_filters, self.sample_idx, self.frame_idx):
            record_numeric_tensor(tensor)

    def __call__(
        self,
        audio_tensor: torch.Tensor,
        audio_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert fixed-capacity mono 16 kHz PCM into padded BF16 log-mel frames and bool mask."""
        length = audio_length.reshape(1).to(torch.int32).clamp(0, AUDIO_MAX_SAMPLES)
        waveform = audio_tensor.reshape(AUDIO_MAX_SAMPLES)
        waveform = torch.where(self.sample_idx < length, waveform, 0.0)
        # Semicausal left padding matches Gemma4AudioFeatureExtractor._extract_spectrogram.
        padded = F.pad(waveform, (AUDIO_FRAME_LENGTH // 2, 0))
        frames = padded.unfold(0, AUDIO_FRAME_LENGTH + 1, AUDIO_HOP_LENGTH)[:, :-1]
        real = frames @ self.dft_cos
        imag = frames @ self.dft_sin
        magnitude = torch.hypot(real, imag)
        mel = magnitude @ self.mel_filters
        log_mel = torch.log(mel + AUDIO_MEL_FLOOR)

        num_mel_frames = (length - 1).clamp_min(0) // AUDIO_HOP_LENGTH
        mask = self.frame_idx < num_mel_frames
        log_mel = torch.where(mask[:, None], log_mel, 0.0).to(torch.bfloat16)
        return log_mel.unsqueeze(0), mask.unsqueeze(0)


class PreparedAudioEncoder:
    """Encode fixed-capacity mono 16 kHz PCM into text-space Gemma 4 audio soft tokens.

    Wraps the canonical ``Gemma4AudioModel`` and ``Gemma4MultimodalEmbedder`` with
    precomputed relative position embeddings and static/dynamic 5-D blocked local
    attention masking so the entire frontend + Conformer + projection runs inside
    a single captured CUDA graph with zero host-device synchronization.
    """

    def __init__(self, module, embed, weights: AudioWeights, *, device: torch.device):
        config = module.config
        if not matches_supported_audio_contract(config):
            raise ValueError(
                "Gemma 4 audio configuration differs from the 12-layer USM Conformer checkpoint contract"
            )
        self.device = device
        self.module = module
        self.embed = embed
        self.text_hidden = weights.projection.shape[0]
        self.frontend = Gemma4AudioFrontend(device)

        expected_params = {path for path, _ in module.named_parameters()}
        expected_buffers = {path for path in module.state_dict().keys() if path not in expected_params}
        if set(weights.parameters) != expected_params or set(weights.buffers) != expected_buffers:
            raise ValueError("Gemma 4 audio weights do not match the expected USM Conformer state_dict keys")
        if weights.projection.device != device or any(
            t.device != device for t in (*weights.parameters.values(), *weights.buffers.values())
        ):
            raise ValueError(f"Gemma 4 audio weights must reside on {device}")

        for path, tensor in weights.parameters.items():
            parent, _, attribute = path.rpartition(".")
            setattr(module.get_submodule(parent), attribute, torch.nn.Parameter(tensor, requires_grad=False))
        for path, tensor in weights.buffers.items():
            parent, _, attribute = path.rpartition(".")
            module.get_submodule(parent).register_buffer(attribute, tensor, persistent=True)
        embed.embedding_projection.weight = torch.nn.Parameter(weights.projection, requires_grad=False)

        # Materialize non-persistent buffers (softcap) on the target device.
        for layer in module.layers:
            softcap = persistent_copy(
                torch.tensor(config.attention_logit_cap, dtype=torch.float32, device=device)
            )
            record_numeric_tensor(softcap)
            layer.self_attn.register_buffer("softcap", softcap, persistent=False)

        # Precompute static sinusoidal relative position embeddings once at preparation.
        from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioRelPositionalEncoding

        rel_pos = Gemma4AudioRelPositionalEncoding(config).to(device)
        dummy = torch.zeros((1, AUDIO_MAX_TOKENS, AUDIO_HIDDEN), dtype=torch.bfloat16, device=device)
        self.position_embeddings = persistent_copy(rel_pos(dummy))
        record_numeric_tensor(self.position_embeddings)

        # Precompute 5-D blocked local causal attention geometry matching
        # Gemma4AudioModel._convert_4d_mask_to_blocked_5d + sliding_window_mask_function.
        chunk = config.attention_chunk_size
        max_past = config.attention_context_left - 1
        max_future = config.attention_context_right
        context_size = chunk + max_past + max_future
        num_blocks = (AUDIO_MAX_TOKENS + chunk - 1) // chunk

        b_idx = torch.arange(num_blocks, dtype=torch.int64, device=device)[:, None, None]
        q_off = torch.arange(chunk, dtype=torch.int64, device=device)[None, :, None]
        c_off = torch.arange(context_size, dtype=torch.int64, device=device)[None, None, :]
        q_idx = b_idx * chunk + q_off
        kv_idx = b_idx * chunk + c_off - max_past
        dist = q_idx - kv_idx
        left_mask = (dist >= 0) & (dist < max_past)
        right_mask = (dist < 0) & (-dist < max_future)
        static_allowed = (q_idx < AUDIO_MAX_TOKENS) & (kv_idx >= 0) & (kv_idx < AUDIO_MAX_TOKENS) & (
            left_mask | right_mask
        )

        self.static_allowed = persistent_copy(static_allowed)
        self.safe_kv_indices = persistent_copy(kv_idx.clamp(0, AUDIO_MAX_TOKENS - 1))
        for tensor in (self.static_allowed, self.safe_kv_indices):
            record_numeric_tensor(tensor)

    def __call__(
        self,
        audio_tensor: torch.Tensor,
        audio_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(features [750, text_hidden] bf16, valid_tokens [1] int32)``."""
        log_mel, mel_mask = self.frontend(audio_tensor, audio_length)
        hidden_states, output_mask = self.module.subsample_conv_projection(log_mel, mel_mask)

        # Build exact 5-D blocked invalid-logit mask [1, 1, num_blocks, chunk_size, context_size].
        kv_valid = output_mask[0][self.safe_kv_indices]
        blocked_invalid = (~(self.static_allowed & kv_valid))[None, None, :, :, :]

        for layer in self.module.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=blocked_invalid,
                position_embeddings=self.position_embeddings,
            )

        hidden_states = self.module.output_proj(hidden_states)
        projected = self.embed(inputs_embeds=hidden_states)[0]
        valid_mask = output_mask[0]
        features = torch.where(valid_mask[:, None], projected, 0)
        valid_tokens = valid_mask.sum(dtype=torch.int32).reshape(1)
        return features, valid_tokens
