# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-capturable Whisper log-mel frontend and 32-layer LLaDA3.0-Live audio encoder.

Uses a precomputed 400-point periodic-Hann real DFT basis (``[400, 402]`` FP32)
instead of ``torch.stft`` so CUDA graph capture allocates zero cuFFT plan
workspaces outside PyTorch's 44-bit ``CoreStorage`` virtual address pool, and
disables cuDNN on ``Conv2d`` downsampling layers for deterministic ATen execution.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import (
    AUDIO_HOP_LENGTH,
    AUDIO_MEL_WINDOW,
    AUDIO_MIN_SAMPLES,
    AUDIO_N_FFT,
    AUDIO_NUM_MEL_BINS,
    AUDIO_SAMPLE_RATE,
    AUDIO_TOKENS_PER_100_FRAMES,
    DEFAULT_MAX_AUDIO_CHUNKS,
    LLaDA3LiveConfig,
    audio_max_mel_frames,
    audio_max_samples,
    audio_max_tokens,
    audio_padded_window_tokens,
    validate_max_audio_chunks,
)
from .weights import AudioEncoderWeights

_STFT_PAD = AUDIO_N_FFT // 2  # 200-sample reflect padding matching center=True 400-pt STFT
_FREQ_BINS = AUDIO_N_FFT // 2 + 1  # 201 real/imag frequency bins
_MEL_FLOOR = 1e-10
_LOG_MEL_DYNAMIC_RANGE = 8.0


def _apply_audio_linear(
    x: torch.Tensor,
    weight: object,
    bias: torch.Tensor | None = None,
    *,
    native_dense_activations: bool = False,
    a8_plans: dict[tuple[int, int, int, int], object] | None = None,
) -> torch.Tensor:
    """Apply a BF16 ``torch.Tensor`` or ``b12x`` ``MXFP8LinearWeight`` projection."""
    if isinstance(weight, torch.Tensor):
        return F.linear(x, weight, bias)
    from b12x.gemm import mxfp8_linear

    prefix = x.shape[:-1]
    src_2d = x.reshape(-1, weight.in_features).contiguous()
    plan = None
    req_mode = "any"
    if native_dense_activations:
        req_mode = "quantized"
        m_rows = int(src_2d.shape[0])
        key = (m_rows, int(weight.in_features), int(weight.padded_in_features), int(weight.out_features))
        if a8_plans is not None:
            plan = a8_plans.get(key)
        if plan is None:
            from b12x.gemm.blockscaled import BlockscaledQuery
            from b12x.gemm.blockscaled._preparation import heuristic_plan

            plan = heuristic_plan(
                BlockscaledQuery(
                    recipe="mxfp8",
                    num_tokens=m_rows,
                    in_features=int(weight.in_features),
                    padded_in_features=int(weight.padded_in_features),
                    out_features=int(weight.out_features),
                    global_scale_kind="none",
                    activation_mode="quantized",
                    activation_scale_available=False,
                    source_contiguous=True,
                    source_aligned=True,
                    output_mode="functional",
                    workspace_form="owned",
                    workspace_nbytes=None,
                ),
                src_2d.device,
            )
            if a8_plans is not None:
                a8_plans[key] = plan
    out = mxfp8_linear.mm(src_2d, weight, plan=plan, required_mode=req_mode)
    out = out.reshape(*prefix, weight.out_features)
    if bias is not None:
        out = out + bias
    return out


class LLaDA3LiveAudioFrontend:
    """CUDA-graph-safe 16 kHz Whisper 128-bin log-mel frontend matching ``WhisperFeatureExtractor(padding=False)``."""

    def __init__(
        self,
        device: torch.device,
        *,
        max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS,
    ) -> None:
        from transformers.audio_utils import mel_filter_bank

        self.max_chunks = validate_max_audio_chunks(max_chunks)
        self.max_samples = audio_max_samples(self.max_chunks)
        self.max_mel_frames = audio_max_mel_frames(self.max_chunks)
        self.max_100_chunks = self.max_mel_frames // AUDIO_MEL_WINDOW

        n = np.arange(AUDIO_N_FFT, dtype=np.float64)
        win = 0.5 * (1.0 - np.cos(2.0 * math.pi * n / AUDIO_N_FFT))
        k = np.arange(_FREQ_BINS, dtype=np.float64)[None, :]
        angles = 2.0 * math.pi * n[:, None] * k / AUDIO_N_FFT
        dft_cos = (win[:, None] * np.cos(angles)).astype(np.float32)
        dft_sin = (-win[:, None] * np.sin(angles)).astype(np.float32)
        stft_basis = torch.from_numpy(np.concatenate([dft_cos, dft_sin], axis=1))  # [400, 402]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mel_fb = mel_filter_bank(
                num_frequency_bins=_FREQ_BINS,
                num_mel_filters=AUDIO_NUM_MEL_BINS,
                min_frequency=0.0,
                max_frequency=8000.0,
                sampling_rate=AUDIO_SAMPLE_RATE,
                norm="slaney",
                mel_scale="slaney",
            ).astype(np.float32)

        self.stft_basis = persistent_copy(stft_basis.to(device=device))
        self.mel_filters = persistent_copy(torch.from_numpy(mel_fb).to(device=device))
        self.sample_idx = persistent_copy(torch.arange(self.max_samples, dtype=torch.int32, device=device))
        self.frame_idx = persistent_copy(torch.arange(self.max_mel_frames, dtype=torch.int32, device=device))
        self.reflect_offsets = persistent_copy(torch.arange(_STFT_PAD, dtype=torch.int64, device=device))
        self._log_floor = persistent_copy(torch.tensor(-10.0, dtype=torch.float32, device=device))
        for tensor in (
            self.stft_basis,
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
        """Convert 16 kHz mono PCM into ``([max_100_chunks, 128, 100] bf16, valid_tokens [1] int32)``."""
        length = audio_length.reshape(1).to(torch.int32).clamp(0, self.max_samples)
        has_frames = length >= AUDIO_MIN_SAMPLES
        active_samples = torch.where(has_frames, length, 0).to(torch.int64)
        active_frames = torch.where(has_frames, length // AUDIO_HOP_LENGTH, 0)

        waveform = audio_tensor.reshape(self.max_samples).to(torch.float32)
        waveform = torch.where(self.sample_idx < length, waveform, 0.0)

        # Reflect-pad both sides by 200 samples; mirror the exact active right boundary
        # at `active_samples` when `active_samples < max_samples` so trailing frames match
        # `WhisperFeatureExtractor(..., padding=False)` without slicing on CPU.
        padded = F.pad(waveform.unsqueeze(0), (_STFT_PAD, _STFT_PAD), mode="reflect").squeeze(0)
        needs_tail_reflect = has_frames & (active_samples < self.max_samples)
        tail_src = (active_samples - 2 - self.reflect_offsets).abs().clamp(0, self.max_samples - 1)
        tail_dst = (_STFT_PAD + active_samples + self.reflect_offsets).clamp(
            0, self.max_samples + 2 * _STFT_PAD - 1
        )
        tail_vals = torch.where(needs_tail_reflect, waveform[tail_src], padded[tail_dst])
        padded = padded.scatter(0, tail_dst, tail_vals)

        frames = padded.unfold(0, AUDIO_N_FFT, AUDIO_HOP_LENGTH)[: self.max_mel_frames]
        real_imag = frames @ self.stft_basis  # [max_mel_frames, 402]
        real, imag = real_imag[:, :_FREQ_BINS], real_imag[:, _FREQ_BINS:]
        power = real * real + imag * imag
        mel = power @ self.mel_filters
        log_spec = torch.clamp(mel, min=_MEL_FLOOR).log10()

        frame_live = self.frame_idx < active_frames
        max_val = torch.where(frame_live[:, None], log_spec, self._log_floor).max()
        log_spec = torch.maximum(log_spec, max_val - _LOG_MEL_DYNAMIC_RANGE)
        log_spec = (log_spec + 4.0) / 4.0
        log_spec = torch.where(frame_live[:, None], log_spec, 0.0)

        mel_100_chunks = (
            log_spec.view(self.max_100_chunks, AUDIO_MEL_WINDOW, AUDIO_NUM_MEL_BINS)
            .transpose(1, 2)
            .contiguous()
            .to(torch.bfloat16)
        )
        valid_tokens = torch.where(
            active_frames > 0,
            (active_frames // AUDIO_MEL_WINDOW) * AUDIO_TOKENS_PER_100_FRAMES
            + ((active_frames % AUDIO_MEL_WINDOW + 7) // 8),
            0,
        ).to(torch.int32).reshape(1)
        return mel_100_chunks, valid_tokens


class PreparedLLaDA3LiveAudioEncoder:
    """Static-shape LLaDA3.0-Live 3x Conv2d + 32-layer windowed audio encoder + 2-layer GELU projector."""

    def __init__(
        self,
        weights: AudioEncoderWeights,
        config: LLaDA3LiveConfig,
        *,
        max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS,
        device: torch.device,
        native_dense_activations: bool = False,
    ) -> None:
        ac = config.audio
        if len(weights.layers) != ac.encoder_layers:
            raise ValueError(
                f"LLaDA3.0-Live audio encoder requires {ac.encoder_layers} layers, got {len(weights.layers)}"
            )
        self.weights = weights
        self.config = config
        self.audio_cfg = ac
        self.device = device
        self.native_dense_activations = bool(native_dense_activations)
        self._a8_plans: dict[tuple[int, int, int, int], object] = {}
        self.max_chunks = validate_max_audio_chunks(max_chunks)
        self.max_tokens = audio_max_tokens(self.max_chunks)
        self.window_tokens = ac.window_tokens  # 104
        self.padded_tokens = audio_padded_window_tokens(self.max_tokens, self.window_tokens)
        self.num_windows = self.padded_tokens // self.window_tokens
        self.frontend = LLaDA3LiveAudioFrontend(device, max_chunks=self.max_chunks)

        # Precompute 13-step per-chunk sinusoidal positional embedding [1, 13, d_model] matching `cnn()`.
        steps = ac.max_position_embeddings  # 13
        half = ac.d_model // 2
        freq = torch.exp(
            torch.arange(half, dtype=torch.float32, device=device) * (-math.log(10000.0) / max(half - 1, 1))
        )
        pos = torch.arange(steps, dtype=torch.float32, device=device)[:, None] * freq[None, :]
        pos_emb = torch.cat([pos.sin(), pos.cos()], dim=-1).to(torch.bfloat16).unsqueeze(0)

        self._chunk_pos_emb = persistent_copy(pos_emb)
        self._token_idx = persistent_copy(torch.arange(self.max_tokens, dtype=torch.int32, device=device))
        self._padded_idx = persistent_copy(
            torch.arange(self.padded_tokens, dtype=torch.int32, device=device).view(self.num_windows, self.window_tokens)
        )
        self._window_diag = persistent_copy(
            torch.eye(self.window_tokens, dtype=torch.bool, device=device).unsqueeze(0)
        )
        for tensor in (self._chunk_pos_emb, self._token_idx, self._padded_idx, self._window_diag):
            record_numeric_tensor(tensor)

    def warm_mxfp8(self) -> None:
        """Prepare b12x MXFP8 GEMM plans for audio linear projections prior to CUDA graph capture."""
        w = self.weights
        ac = self.audio_cfg
        cnn_rows = self.frontend.max_100_chunks * ac.max_position_embeddings
        win_rows = self.padded_tokens
        out_rows = self.max_tokens
        candidates = [
            (cnn_rows, ac.cnn_out_features, w.conv_out_weight),
            (out_rows, ac.d_model, w.projector_0_weight),
            (out_rows, ac.adapter_hidden_dim, w.projector_2_weight),
        ]
        if w.layers:
            l0 = w.layers[0]
            candidates.extend(
                [
                    (win_rows, ac.d_model, l0.q_proj_weight),
                    (win_rows, ac.d_model, l0.k_proj_weight),
                    (win_rows, ac.d_model, l0.v_proj_weight),
                    (win_rows, ac.d_model, l0.out_proj_weight),
                    (win_rows, ac.d_model, l0.fc1_weight),
                    (win_rows, ac.encoder_ffn_dim, l0.fc2_weight),
                ]
            )
        seen: set[tuple[int, int, int, bool]] = set()
        for m_rows, in_f, weight in candidates:
            if isinstance(weight, torch.Tensor):
                continue
            key = (m_rows, in_f, weight.out_features, self.native_dense_activations)
            if key in seen:
                continue
            seen.add(key)
            dummy = torch.zeros((m_rows, in_f), dtype=torch.bfloat16, device=self.device)
            _ = self._linear(dummy, weight)

    def _linear(self, x: torch.Tensor, weight: object, bias: torch.Tensor | None = None) -> torch.Tensor:
        return _apply_audio_linear(
            x,
            weight,
            bias,
            native_dense_activations=self.native_dense_activations,
            a8_plans=self._a8_plans,
        )

    def encode_mel(self, mel_100_chunks: torch.Tensor, valid_tokens: torch.Tensor) -> torch.Tensor:
        """Encode ``[max_100_chunks, 128, 100]`` BF16 mel chunks into ``[max_tokens, text_hidden]`` BF16."""
        w = self.weights
        ac = self.audio_cfg
        with torch.backends.cudnn.flags(enabled=False):
            x = mel_100_chunks.unsqueeze(1)
            x = F.gelu(F.conv2d(x, w.conv1_weight, w.conv1_bias, stride=2, padding=1))
            x = F.gelu(F.conv2d(x, w.conv2_weight, w.conv2_bias, stride=2, padding=1))
            x = F.gelu(F.conv2d(x, w.conv3_weight, w.conv3_bias, stride=2, padding=1))

        x = x.permute(0, 3, 1, 2).flatten(2).contiguous()  # [max_100_chunks, 13, 7680]
        x = self._linear(x, w.conv_out_weight) + self._chunk_pos_emb
        flat = x.reshape(-1, ac.d_model)[: self.max_tokens]
        if self.padded_tokens > self.max_tokens:
            flat = F.pad(flat, (0, 0, 0, self.padded_tokens - self.max_tokens))

        win_x = flat.view(self.num_windows, self.window_tokens, ac.d_model)
        tok_valid = self._padded_idx < valid_tokens.reshape(1, 1)  # [num_windows, window_tokens]
        win_x = torch.where(tok_valid.unsqueeze(-1), win_x, 0.0)

        # Valid tokens attend strictly to valid tokens in the same 104-token window;
        # padded queries attend only to their own diagonal to prevent all-(-inf) softmax NaNs.
        attn_mask = (
            (tok_valid.unsqueeze(2) & tok_valid.unsqueeze(1))
            | ((~tok_valid).unsqueeze(2) & self._window_diag)
        ).unsqueeze(1)  # [num_windows, 1, window_tokens, window_tokens]

        heads = ac.encoder_attention_heads
        head_dim = ac.head_dim
        norm_shape = (ac.d_model,)
        for layer in w.layers:
            residual = win_x
            h = F.layer_norm(
                win_x,
                norm_shape,
                layer.self_attn_layer_norm_weight,
                layer.self_attn_layer_norm_bias,
                1e-5,
            )
            q = self._linear(h, layer.q_proj_weight, layer.q_proj_bias).view(
                self.num_windows, self.window_tokens, heads, head_dim
            ).transpose(1, 2)
            k = self._linear(h, layer.k_proj_weight, layer.k_proj_bias).view(
                self.num_windows, self.window_tokens, heads, head_dim
            ).transpose(1, 2)
            v = self._linear(h, layer.v_proj_weight, layer.v_proj_bias).view(
                self.num_windows, self.window_tokens, heads, head_dim
            ).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
            attn = attn.transpose(1, 2).reshape(self.num_windows, self.window_tokens, ac.d_model)
            win_x = residual + self._linear(attn, layer.out_proj_weight, layer.out_proj_bias)
            win_x = torch.where(tok_valid.unsqueeze(-1), win_x, 0.0)

            residual = win_x
            h = F.layer_norm(
                win_x,
                norm_shape,
                layer.final_layer_norm_weight,
                layer.final_layer_norm_bias,
                1e-5,
            )
            h = F.gelu(self._linear(h, layer.fc1_weight, layer.fc1_bias))
            win_x = residual + self._linear(h, layer.fc2_weight, layer.fc2_bias)
            win_x = torch.where(tok_valid.unsqueeze(-1), win_x, 0.0)

        out = win_x.reshape(self.padded_tokens, ac.d_model)[: self.max_tokens]
        out = F.layer_norm(out, norm_shape, w.layer_norm_weight, w.layer_norm_bias, 1e-5)
        out = F.gelu(self._linear(out, w.projector_0_weight, w.projector_0_bias))
        out = self._linear(out, w.projector_2_weight, w.projector_2_bias)
        return out

    def __call__(
        self,
        audio_tensor: torch.Tensor,
        audio_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(features [max_tokens, text_hidden] bf16, valid_tokens [1] int32)``."""
        mel_100_chunks, valid_tokens = self.frontend(audio_tensor, audio_length)
        projected = self.encode_mel(mel_100_chunks, valid_tokens)
        valid_mask = self._token_idx < valid_tokens
        features = torch.where(valid_mask[:, None], projected, 0)
        return features, valid_tokens
