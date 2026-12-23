# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 audio PCM uploads, persistent feature slots, and prefill injection."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.components.sampling import ERROR, RUNNING, PreparedCompletion
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import AUDIO_CHANNELS, AUDIO_MAX_SAMPLES, AUDIO_MAX_TOKENS


@dataclass(frozen=True)
class AudioInputs:
    """Host-uploaded staging buffers for the ``audio_encode`` graph."""

    audio_tensor: torch.Tensor
    audio_length: torch.Tensor
    audio_feature_slot: torch.Tensor
    audio_slot: torch.Tensor
    audio_generation: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> AudioInputs:
        return cls(
            audio_tensor=torch.zeros((1, AUDIO_CHANNELS, AUDIO_MAX_SAMPLES), dtype=torch.float32, device=device),
            audio_length=torch.zeros(1, dtype=torch.int32, device=device),
            audio_feature_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            audio_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            audio_generation=torch.zeros(1, dtype=torch.int64, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class PrefillAudioInputs:
    """Per-request audio feature slot binding uploaded on prefill graphs."""

    audio_feature_slots: torch.Tensor

    @classmethod
    def allocate(cls, capacity: int, device: torch.device) -> PrefillAudioInputs:
        return cls(torch.full((capacity,), -1, dtype=torch.int32, device=device))

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class AudioState:
    """Generation-scoped audio features injected into Gemma 4 prefill hidden states."""

    def __init__(
        self,
        inputs,
        prefill: PrefillAudioInputs,
        requests,
        *,
        audio_token_id: int,
        hidden: int,
        feature_slots: int,
    ):
        if type(feature_slots) is not int or feature_slots <= 0:
            raise ValueError("Gemma 4 audio requires a positive feature slot capacity")
        self.inputs = inputs
        self.prefill = prefill
        self.requests = requests
        self.audio_token_id = int(audio_token_id)
        device = inputs.token_ids.device
        self.arena = torch.zeros((feature_slots, AUDIO_MAX_TOKENS, hidden), dtype=torch.bfloat16, device=device)
        self.generation = torch.zeros(requests.capacity, dtype=torch.int64, device=device)
        self.count = torch.zeros(requests.capacity, dtype=torch.int32, device=device)
        self.consumed = torch.zeros(requests.capacity, dtype=torch.int32, device=device)

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.arena, self.generation, self.count, self.consumed)

    def validate_prefill(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        b = self.inputs
        req_slot = b.row_slot_ids[:1].long().clamp(0, self.requests.capacity - 1)
        live = torch.arange(tokens.numel(), device=tokens.device) < lengths[:1]
        is_audio = (tokens == self.audio_token_id) & live
        audio_in_chunk = is_audio.sum(dtype=torch.int32).reshape(1)
        has_audio = audio_in_chunk > 0
        a_slot = self.prefill.audio_feature_slots[:1]
        slot_ok = (a_slot >= 0) & (a_slot < self.arena.shape[0])
        gen_ok = self.generation[req_slot] == b.row_generations[:1]
        bounds_ok = (self.consumed[req_slot] + audio_in_chunk) <= self.count[req_slot]
        return (~has_audio | (slot_ok & gen_ok & bounds_ok)).all()

    def inject(self, metadata, hidden: torch.Tensor) -> None:
        b = self.inputs
        req_slot = b.row_slot_ids[:1].long().clamp(0, self.requests.capacity - 1)
        req_gen = b.row_generations[:1]
        a_slot = self.prefill.audio_feature_slots[:1].long()
        active_req = (
            (b.live_rows[:1] > 0)
            & (b.row_slot_ids[:1] >= 0)
            & (b.row_slot_ids[:1] < self.requests.capacity)
            & (self.requests.status[req_slot] == RUNNING)
            & (self.requests.generation[req_slot] == req_gen)
        )
        slot_valid = active_req & (a_slot >= 0) & (a_slot < self.arena.shape[0]) & (self.generation[req_slot] == req_gen)

        token_live = torch.arange(hidden.shape[0], device=hidden.device) < metadata.lengths[:1]
        is_audio = (metadata.token_ids == self.audio_token_id) & token_live & slot_valid
        base = self.consumed[req_slot].long()
        audio_idx = (base + torch.cumsum(is_audio.long(), dim=0) - 1).clamp(0, AUDIO_MAX_TOKENS - 1)
        safe_slot = a_slot.clamp(0, self.arena.shape[0] - 1)
        slot_feats = self.arena.index_select(0, safe_slot)[0]
        hidden.copy_(torch.where(is_audio[:, None], slot_feats[audio_idx], hidden))

        chunk_audio = is_audio.sum(dtype=torch.int32).reshape(1)
        updated_consumed = torch.where(slot_valid, self.consumed[req_slot] + chunk_audio, self.consumed[req_slot])
        self.consumed.index_copy_(0, req_slot, updated_consumed)


class PreparedAudioEncode:
    """Captured ``audio_encode`` graph runnable writing features and a completion record."""

    def __init__(self, encoder, inputs: AudioInputs, state: AudioState, completion, frame, sequence):
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        device = inputs.audio_tensor.device
        self._live_rows = persistent_copy(torch.ones(1, dtype=torch.int32, device=device))
        self._sample_idx = persistent_copy(torch.arange(AUDIO_MAX_SAMPLES, dtype=torch.int64, device=device))
        self._token_idx = persistent_copy(torch.arange(AUDIO_MAX_TOKENS, dtype=torch.int32, device=device))
        self._zero_i32 = persistent_copy(torch.zeros(1, dtype=torch.int32, device=device))
        self._error_status = persistent_copy(torch.full((1,), ERROR, dtype=torch.int32, device=device))
        for tensor in (self._live_rows, self._sample_idx, self._token_idx, self._zero_i32, self._error_status):
            record_numeric_tensor(tensor)

        self._complete = PreparedCompletion(
            state.requests,
            inputs.audio_slot,
            inputs.audio_generation,
            self._live_rows,
            completion,
            frame,
            sequence,
        )
        self._complete.prepare()

    def __call__(self) -> None:
        i, s = self.inputs, self.state
        r = s.requests

        raw_slot = i.audio_slot
        safe_slot = raw_slot.long().clamp(0, r.capacity - 1)
        raw_feat_slot = i.audio_feature_slot
        safe_feat_slot = raw_feat_slot.long().clamp(0, s.arena.shape[0] - 1)
        raw_len = i.audio_length

        current = (
            (raw_slot >= 0)
            & (raw_slot < r.capacity)
            & (i.audio_generation == r.generation[safe_slot])
            & (r.status[safe_slot] == RUNNING)
        )
        len_ok = (raw_len >= 0) & (raw_len <= AUDIO_MAX_SAMPLES)
        feat_slot_ok = (raw_feat_slot >= 0) & (raw_feat_slot < s.arena.shape[0])
        clamped_len = raw_len.long().clamp(0, AUDIO_MAX_SAMPLES)
        live_samples = self._sample_idx < clamped_len
        wav = i.audio_tensor.reshape(AUDIO_MAX_SAMPLES)
        samples_finite = (~live_samples | torch.isfinite(wav)).all().reshape(1)

        input_valid = current & len_ok & feat_slot_ok & samples_finite
        masked_audio = torch.where(input_valid & live_samples, wav, 0.0).reshape_as(i.audio_tensor)
        masked_len = torch.where(input_valid, raw_len, self._zero_i32)

        features, valid_tokens = self.encoder(masked_audio, masked_len)
        feature_live = self._token_idx < valid_tokens
        output_finite = (~feature_live[:, None] | torch.isfinite(features)).all().reshape(1)
        ok = input_valid & output_finite

        # Update persistent feature arena and per-slot metadata only when valid.
        existing_feats = s.arena.index_select(0, safe_feat_slot)[0]
        next_feats = torch.where(ok[:, None], features, existing_feats)
        s.arena.index_copy_(0, safe_feat_slot, next_feats.unsqueeze(0))

        next_gen = torch.where(ok, i.audio_generation, s.generation[safe_slot])
        next_count = torch.where(ok, valid_tokens, s.count[safe_slot])
        next_consumed = torch.where(ok, self._zero_i32, s.consumed[safe_slot])
        s.generation.index_copy_(0, safe_slot, next_gen)
        s.count.index_copy_(0, safe_slot, next_count)
        s.consumed.index_copy_(0, safe_slot, next_consumed)

        # Fail active slot cleanly on invalid audio inputs or non-finite encoder outputs.
        failed = current & (~ok)
        err_code = torch.where(
            ~input_valid,
            torch.full((1,), 129, dtype=torch.int32, device=raw_slot.device),
            torch.full((1,), 192, dtype=torch.int32, device=raw_slot.device),
        )
        next_status = torch.where(failed, self._error_status, r.status[safe_slot])
        next_err = torch.where(failed, err_code, r.error_code[safe_slot])
        r.status.index_copy_(0, safe_slot, next_status)
        r.error_code.index_copy_(0, safe_slot, next_err)

        self._complete()
