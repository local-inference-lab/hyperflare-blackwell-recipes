# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Qwen3-TTS speaker encoder reflect padding, vocoder slot isolation, and recipe registration."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes import recipes
from hyperflare_recipes.recipes.qwen3_tts.speaker_encoder import (
    FMAX,
    FMIN,
    HOP_SIZE,
    N_FFT,
    NUM_MELS,
    SAMPLE_RATE,
    WIN_SIZE,
    GraphSafeSpeakerEncoder,
    _slaney_mel_filterbank,
)
from hyperflare_recipes.recipes.qwen3_tts.vocoder import StreamingCausalConv1d, StreamingCausalTransConv1d


def test_qwen3_tts_recipe_registered():
    tts = [r for r in recipes() if r.name == "qwen3_tts"]
    assert len(tts) == 1
    assert any(c.alias == "qwen3-tts-1.7b-base" for c in tts[0].checkpoints)


def test_speaker_encoder_reflect_pad_matches_torch_stft_on_short_clip():
    max_samples = 4096
    clip_len = 2400
    enc = GraphSafeSpeakerEncoder({}, device=torch.device("cpu"), max_samples=max_samples)
    wav = torch.sin(torch.linspace(0.0, 40.0, clip_len)) * 0.5 + 0.1 * torch.cos(torch.linspace(0.0, 173.0, clip_len))
    buf = torch.zeros((1, max_samples), dtype=torch.float32)
    buf[0, :clip_len] = wav

    mel, valid_frames = enc._extract_log_mel(buf, torch.tensor([clip_len], dtype=torch.int32))
    n_valid = int(valid_frames.item())

    pad_len = (N_FFT - HOP_SIZE) // 2
    ref_x = F.pad(wav.unsqueeze(0), (pad_len, pad_len), mode="reflect")
    win = torch.hann_window(WIN_SIZE, periodic=True)
    spec = torch.stft(ref_x, n_fft=N_FFT, hop_length=HOP_SIZE, win_length=WIN_SIZE, window=win, center=False, return_complex=True)
    mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
    mel_fb = _slaney_mel_filterbank(SAMPLE_RATE, N_FFT, NUM_MELS, FMIN, FMAX)
    ref_mel = torch.log(torch.clamp(torch.matmul(mel_fb, mag[0]).unsqueeze(0), min=1e-5))

    assert n_valid == ref_mel.shape[-1]
    torch.testing.assert_close(mel[:, :, :n_valid], ref_mel, atol=5e-3, rtol=1e-3)


def test_padded_vocoder_lane_routed_to_scratch_slot_preserves_slot0():
    # Live slots = 4 (0..3); scratch slot = 4 -> allocate slots = 5.
    live_slots = 4
    scratch_slot = live_slots
    torch.manual_seed(0)
    w = torch.randn(8, 4, 5)
    b = torch.randn(8)
    cpu = torch.device("cpu")
    conv_solo = StreamingCausalConv1d(w, b, dilation=2, groups=1, slots=live_slots + 1, device=cpu)
    conv_batch = StreamingCausalConv1d(w.clone(), b.clone(), dilation=2, groups=1, slots=live_slots + 1, device=cpu)

    wt = torch.randn(4, 8, 6)
    bt = torch.randn(8)
    tconv_solo = StreamingCausalTransConv1d(wt, bt, stride=3, slots=live_slots + 1, device=cpu)
    tconv_batch = StreamingCausalTransConv1d(wt.clone(), bt.clone(), stride=3, slots=live_slots + 1, device=cpu)

    for step in range(4):
        x0 = torch.randn(1, 4, 1)
        x_pad = torch.randn(4, 4, 1)
        x_pad[0] = x0[0]
        # 3 active lanes (slots 0, 1, 2) + 1 padded lane (-1 routed to scratch_slot=4)
        raw_slots = torch.tensor([0, 1, 2, -1], dtype=torch.int64)
        active = torch.tensor([True, True, True, False])
        voc_slots = torch.where(active, raw_slots.clamp(0, live_slots - 1), torch.full_like(raw_slots, scratch_slot))

        y_solo = conv_solo(x0, torch.tensor([0]))
        y_batch = conv_batch(x_pad, voc_slots)
        torch.testing.assert_close(y_batch[:1], y_solo, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(conv_batch.buf[0], conv_solo.buf[0], atol=1e-6, rtol=1e-6)

        yt_solo = tconv_solo(x0, torch.tensor([0]))
        yt_batch = tconv_batch(x_pad, voc_slots)
        torch.testing.assert_close(yt_batch[:1], yt_solo, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(tconv_batch.tail[0], tconv_solo.tail[0], atol=1e-6, rtol=1e-6)
