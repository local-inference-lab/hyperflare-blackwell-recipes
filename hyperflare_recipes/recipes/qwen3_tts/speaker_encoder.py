# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe 24 kHz Slaney log-mel + ECAPA-TDNN speaker encoder for Qwen3-TTS."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MAX_REF_SAMPLES, SAMPLE_RATE

N_FFT = 1024
HOP_SIZE = 256
WIN_SIZE = 1024
NUM_MELS = 128
FMIN = 0.0
FMAX = 12_000.0


def _slaney_mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> torch.Tensor:
    """Exact librosa Slaney-normalized mel filterbank without requiring librosa at export time."""
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)

    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz):
        hz = np.asarray(hz, dtype=np.float64)
        return np.where(hz >= min_log_hz, min_log_mel + np.log(np.maximum(hz, 1e-12) / min_log_hz) / logstep, hz / f_sp)

    def mel_to_hz(mel):
        mel = np.asarray(mel, dtype=np.float64)
        return np.where(mel >= min_log_mel, min_log_hz * np.exp(logstep * (mel - min_log_mel)), f_sp * mel)

    mels = np.linspace(float(hz_to_mel(fmin)), float(hz_to_mel(fmax)), n_mels + 2, dtype=np.float64)
    mel_f = mel_to_hz(mels)
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return torch.from_numpy(weights.astype(np.float32))


def _dft_conv_kernels(n_fft: int, win_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Precomputed periodic Hann-windowed real/imag DFT conv1d kernels [n_fft//2+1, 1, n_fft]."""
    n_freqs = n_fft // 2 + 1
    t = np.arange(n_fft, dtype=np.float64)
    # PyTorch torch.hann_window(win_size) defaults to periodic=True
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * t / win_size)
    k = np.arange(n_freqs, dtype=np.float64)[:, None]
    angles = 2.0 * np.pi * k * t[None, :] / n_fft
    cos_k = (np.cos(angles) * win[None, :]).astype(np.float32)[:, None, :]
    sin_k = (-np.sin(angles) * win[None, :]).astype(np.float32)[:, None, :]
    return torch.from_numpy(cos_k), torch.from_numpy(sin_k)


def _reflect_conv1d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, dilation: int = 1) -> torch.Tensor:
    k = weight.shape[-1]
    pad = (k - 1) * dilation // 2
    if pad > 0:
        x = F.pad(x, (pad, pad), mode="reflect")
    return F.conv1d(x, weight, bias, dilation=dilation)


class GraphSafeSpeakerEncoder(nn.Module):
    """Static-shape CUDA-graph-compatible Qwen3-TTS ECAPA-TDNN speaker encoder.

    Takes raw 24 kHz mono PCM `[1, max_samples]` + valid sample count `audio_length`
    and returns a `[enc_dim]` BF16 speaker embedding, masking padded frames in SE and ASP.
    """

    def __init__(self, state_dict: dict[str, torch.Tensor], device: torch.device, max_samples: int = MAX_REF_SAMPLES):
        super().__init__()
        self.max_samples = max_samples
        self.pad_len = (N_FFT - HOP_SIZE) // 2  # 384
        self.max_frames = (max_samples + 2 * self.pad_len - N_FFT) // HOP_SIZE + 1

        cos_k, sin_k = _dft_conv_kernels(N_FFT, WIN_SIZE)
        mel_fb = _slaney_mel_filterbank(SAMPLE_RATE, N_FFT, NUM_MELS, FMIN, FMAX)
        self.register_buffer("dft_cos", cos_k.to(device))
        self.register_buffer("dft_sin", sin_k.to(device))
        self.register_buffer("mel_basis", mel_fb.to(device))
        self.register_buffer("frame_indices", torch.arange(self.max_frames, device=device, dtype=torch.int64))
        self.register_buffer("pad_indices", torch.arange(-self.pad_len, max_samples + self.pad_len, device=device, dtype=torch.int64))

        # Store all ECAPA-TDNN weights in FP32 (total ~48 MB) for exact numerical parity
        self.w = nn.ParameterDict()
        for k, v in state_dict.items():
            if k.startswith("speaker_encoder."):
                key = k[len("speaker_encoder.") :].replace(".", "__")
                self.w[key] = nn.Parameter(v.to(device=device, dtype=torch.float32), requires_grad=False)

    def _p(self, name: str) -> torch.Tensor:
        return self.w[name.replace(".", "__")]

    def _tdnn(self, x: torch.Tensor, prefix: str, dilation: int = 1) -> torch.Tensor:
        return F.relu(_reflect_conv1d(x, self._p(f"{prefix}.conv.weight"), self._p(f"{prefix}.conv.bias"), dilation))

    def _se_res2net(self, x: torch.Tensor, idx: int, dilation: int, mask: torch.Tensor, inv_len: torch.Tensor) -> torch.Tensor:
        prefix = f"blocks.{idx}"
        h = self._tdnn(x, f"{prefix}.tdnn1", dilation=1)
        chunks = torch.chunk(h, 8, dim=1)
        outs = [chunks[0]]
        for i in range(1, 8):
            inp = chunks[i] if i == 1 else (chunks[i] + outs[-1])
            outs.append(self._tdnn(inp, f"{prefix}.res2net_block.blocks.{i - 1}", dilation=dilation))
        h = torch.cat(outs, dim=1)
        h = self._tdnn(h, f"{prefix}.tdnn2", dilation=1)
        # Masked Squeeze-Excitation mean over valid frames only
        se_mean = (h * mask).sum(dim=2, keepdim=True) * inv_len
        se = F.relu(F.conv1d(se_mean, self._p(f"{prefix}.se_block.conv1.weight"), self._p(f"{prefix}.se_block.conv1.bias")))
        se = torch.sigmoid(F.conv1d(se, self._p(f"{prefix}.se_block.conv2.weight"), self._p(f"{prefix}.se_block.conv2.bias")))
        return (h * se + x) * mask

    def _extract_log_mel(self, pcm: torch.Tensor, audio_length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract length-aware reflect-padded log-mel spectrogram matching Qwen3-TTS ECAPA-TDNN."""
        x_flat = pcm.reshape(self.max_samples).float()
        raw_len = audio_length.reshape(1).long()
        length = raw_len.clamp(min=2, max=self.max_samples)
        idx = self.pad_indices
        # Exact F.pad(x[:L], (pad_len, pad_len), mode="reflect") via branchless index arithmetic (zero host syncs).
        ref_idx = torch.where(idx < 0, -idx, idx)
        ref_idx = torch.where(ref_idx >= length, 2 * (length - 1) - ref_idx, ref_idx)
        ref_idx = ref_idx.clamp(0, self.max_samples - 1)
        ref_idx = torch.where(raw_len <= 1, torch.zeros_like(ref_idx), ref_idx)
        x = x_flat.index_select(0, ref_idx).view(1, 1, -1)
        real = F.conv1d(x, self.dft_cos, stride=HOP_SIZE)
        imag = F.conv1d(x, self.dft_sin, stride=HOP_SIZE)
        mag = torch.sqrt(real * real + imag * imag + 1e-9)  # [1, 513, max_frames]
        mel = torch.matmul(self.mel_basis, mag[0]).unsqueeze(0)  # [1, 128, max_frames]
        mel = torch.log(torch.clamp(mel, min=1e-5))
        valid_frames = ((raw_len.clamp(min=1, max=self.max_samples) + 2 * self.pad_len - N_FFT) // HOP_SIZE + 1).clamp(1, self.max_frames)
        return mel, valid_frames

    def forward(self, pcm: torch.Tensor, audio_length: torch.Tensor) -> torch.Tensor:
        # pcm: [1, max_samples] float32, audio_length: [1] int32/int64
        mel, valid_frames = self._extract_log_mel(pcm, audio_length)
        mask = (self.frame_indices[None, None, :] < valid_frames[:, None, None]).float()  # [1, 1, max_frames]
        inv_len = 1.0 / valid_frames.float().view(1, 1, 1)

        h0 = self._tdnn(mel * mask, "blocks.0", dilation=1) * mask
        h1 = self._se_res2net(h0, 1, dilation=2, mask=mask, inv_len=inv_len)
        h2 = self._se_res2net(h1, 2, dilation=3, mask=mask, inv_len=inv_len)
        h3 = self._se_res2net(h2, 3, dilation=4, mask=mask, inv_len=inv_len)

        mfa = self._tdnn(torch.cat([h1, h2, h3], dim=1), "mfa", dilation=1) * mask

        # Masked Attentive Statistics Pooling
        w_unif = mask * inv_len
        mean0 = (w_unif * mfa).sum(dim=2, keepdim=True)
        std0 = torch.sqrt(((w_unif * (mfa - mean0).pow(2)).sum(dim=2, keepdim=True)).clamp(min=1e-12))
        asp_in = torch.cat([mfa, mean0.expand_as(mfa), std0.expand_as(mfa)], dim=1)
        attn = self._tdnn(asp_in, "asp.tdnn", dilation=1)
        attn = F.conv1d(torch.tanh(attn), self._p("asp.conv.weight"), self._p("asp.conv.bias"))
        attn = attn.masked_fill(mask == 0.0, float("-inf"))
        attn = F.softmax(attn, dim=2)
        mean = (attn * mfa).sum(dim=2)
        std = torch.sqrt(((attn * (mfa - mean.unsqueeze(2)).pow(2)).sum(dim=2)).clamp(min=1e-12))
        pooled = torch.cat([mean, std], dim=1).unsqueeze(2)  # [1, 3072, 1]
        emb = F.conv1d(pooled, self._p("fc.weight"), self._p("fc.bias")).squeeze(2).squeeze(0)  # [2048]
        return emb.to(torch.bfloat16)
