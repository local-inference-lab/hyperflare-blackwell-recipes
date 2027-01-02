# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Voxtral PCM uploads, owner-bound feature slots, and restore-safe prefill injection."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.components.sampling import ERROR, RUNNING, PreparedCompletion
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import (
    AUDIO_CHANNELS,
    DEFAULT_MAX_AUDIO_CHUNKS,
    audio_max_samples,
    audio_max_tokens,
    validate_max_audio_chunks,
)

ERR_AUDIO_INPUT_INVALID = 129
ERR_AUDIO_OUTPUT_NONFINITE = 192


@dataclass(frozen=True)
class AudioInputs:
    """Host-uploaded staging buffers for the ``audio_encode`` graph."""

    audio_tensor: torch.Tensor
    audio_length: torch.Tensor
    audio_feature_slot: torch.Tensor
    audio_slot: torch.Tensor
    audio_generation: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device,
        *,
        max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS,
    ) -> AudioInputs:
        max_samples = audio_max_samples(max_chunks)
        return cls(
            audio_tensor=torch.zeros((1, AUDIO_CHANNELS, max_samples), dtype=torch.float32, device=device),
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
    """Owner-bound audio features injected into Voxtral prefill hidden states.

    Each feature slot records ``(owner_slot, owner_generation, count, start_pos)``
    for the clip stored in ``arena[feature_slot]``. Prefill derives every audio
    feature index from ``pos - start_pos`` so multi-chunk prefills and
    same-generation rewinds map identically. Cross-generation mid-clip restores
    after re-encoding (where ``feature_start_pos`` resets to ``-1``) fail closed
    in ``validate_prefill`` rather than silently shifting features.
    """

    def __init__(
        self,
        inputs,
        prefill: PrefillAudioInputs,
        requests,
        *,
        audio_token_id: int,
        hidden: int,
        feature_slots: int,
        max_chunks: int = DEFAULT_MAX_AUDIO_CHUNKS,
    ):
        if type(feature_slots) is not int or feature_slots <= 0:
            raise ValueError("Voxtral audio requires a positive feature slot capacity")
        validate_max_audio_chunks(max_chunks)
        vocab_size = getattr(requests, "vocab_size", None)
        if type(audio_token_id) is not int or audio_token_id < 0 or (
            vocab_size is not None and audio_token_id >= vocab_size
        ):
            raise ValueError(f"Voxtral audio_token_id {audio_token_id!r} is outside vocabulary")
        self.inputs = inputs
        self.prefill = prefill
        self.requests = requests
        self.audio_token_id = int(audio_token_id)
        self.max_chunks = int(max_chunks)
        self.max_tokens = audio_max_tokens(self.max_chunks)
        device = inputs.token_ids.device
        self.arena = torch.zeros((feature_slots, self.max_tokens, hidden), dtype=torch.bfloat16, device=device)
        self.feature_owner_slot = torch.full((feature_slots,), -1, dtype=torch.int32, device=device)
        self.feature_owner_generation = torch.zeros(feature_slots, dtype=torch.int64, device=device)
        self.feature_count = torch.zeros(feature_slots, dtype=torch.int32, device=device)
        self.feature_start_pos = torch.full((feature_slots,), -1, dtype=torch.int64, device=device)

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        # Only zero-initialized buffers belong in export_zero_ranges; feature_owner_slot
        # and feature_start_pos are initialized to -1.
        return (
            self.arena,
            self.feature_owner_generation,
            self.feature_count,
        )

    def _effective_start(
        self,
        safe_feat_slot: torch.Tensor,
        positions: torch.Tensor,
        is_audio: torch.Tensor,
    ) -> torch.Tensor:
        recorded = self.feature_start_pos[safe_feat_slot]
        sentinel = torch.full_like(positions, (1 << 62) - 1)
        first_in_chunk = torch.where(is_audio, positions, sentinel).min().reshape(1)
        has_recorded = recorded >= 0
        return torch.where(has_recorded, recorded, first_in_chunk)

    def validate_prefill(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        b = self.inputs
        req_slot = b.row_slot_ids[:1].long().clamp(0, self.requests.capacity - 1)
        offsets = torch.arange(tokens.numel(), dtype=torch.int64, device=tokens.device)
        live = offsets < lengths[:1].to(torch.int64)
        is_audio = (tokens == self.audio_token_id) & live
        has_audio = is_audio.any().reshape(1)

        a_slot = self.prefill.audio_feature_slots[:1]
        slot_in_range = (a_slot >= 0) & (a_slot < self.arena.shape[0])
        safe_feat_slot = a_slot.long().clamp(0, self.arena.shape[0] - 1)
        owner_ok = (
            (self.feature_owner_slot[safe_feat_slot] == b.row_slot_ids[:1])
            & (self.feature_owner_generation[safe_feat_slot] == b.row_generations[:1])
        )

        base_pos = self.requests.consumed_tokens[req_slot].reshape(1).to(torch.int64)
        positions = base_pos + offsets
        recorded = self.feature_start_pos[safe_feat_slot]
        sentinel = torch.full_like(positions, (1 << 62) - 1)
        first_in_chunk = torch.where(is_audio, positions, sentinel).min().reshape(1)
        last_in_chunk = torch.where(is_audio, positions, -1).max().reshape(1)
        start_pos = torch.where(recorded >= 0, recorded, first_in_chunk)
        audio_idx = positions - start_pos
        feat_count = self.feature_count[safe_feat_slot].to(torch.int64)
        idx_ok = (~is_audio | ((audio_idx >= 0) & (audio_idx < feat_count))).all().reshape(1)

        # Enforce contiguous audio spans within each chunk, disallow gaps on continuation chunks
        # (base_pos > recorded), and fail closed on cross-generation mid-clip restores where
        # feature_start_pos was reset to -1.
        chunk_audio_count = is_audio.to(torch.int64).sum().reshape(1)
        contiguous_ok = (last_in_chunk - first_in_chunk + 1) == chunk_audio_count
        continuation_ok = ~((recorded >= 0) & (base_pos > recorded)) | (first_in_chunk == base_pos)
        boundary_unlatched = (recorded < 0) & (start_pos == base_pos) & (base_pos > 0)
        mid_clip_ok = ~boundary_unlatched | (chunk_audio_count == feat_count)
        return (~has_audio | (slot_in_range & owner_ok & idx_ok & contiguous_ok & continuation_ok & mid_clip_ok)).all()

    def inject(self, metadata, hidden: torch.Tensor) -> None:
        b = self.inputs
        req_slot = b.row_slot_ids[:1].long().clamp(0, self.requests.capacity - 1)
        req_gen = b.row_generations[:1]
        a_slot = self.prefill.audio_feature_slots[:1]
        safe_feat_slot = a_slot.long().clamp(0, self.arena.shape[0] - 1)
        active_req = (
            (b.live_rows[:1] > 0)
            & (b.row_slot_ids[:1] >= 0)
            & (b.row_slot_ids[:1] < self.requests.capacity)
            & (self.requests.status[req_slot] == RUNNING)
            & (self.requests.generation[req_slot] == req_gen)
        )
        owner_ok = (
            (a_slot >= 0)
            & (a_slot < self.arena.shape[0])
            & (self.feature_owner_slot[safe_feat_slot] == b.row_slot_ids[:1])
            & (self.feature_owner_generation[safe_feat_slot] == req_gen)
        )
        slot_valid = active_req & owner_ok

        offsets = torch.arange(hidden.shape[0], dtype=torch.int64, device=hidden.device)
        token_live = offsets < metadata.lengths[:1].to(torch.int64)
        is_audio = (metadata.token_ids == self.audio_token_id) & token_live & slot_valid
        has_audio = is_audio.any().reshape(1)

        positions = metadata.positions.to(torch.int64)
        start_pos = self._effective_start(safe_feat_slot, positions, is_audio)
        recorded = self.feature_start_pos[safe_feat_slot]
        latch = slot_valid & has_audio & (recorded < 0)
        next_start = torch.where(latch, start_pos, recorded)
        self.feature_start_pos.index_copy_(0, safe_feat_slot, next_start)

        audio_idx = (positions - start_pos).clamp(0, self.max_tokens - 1)
        feat_count = self.feature_count[safe_feat_slot].to(torch.int64)
        in_bounds = (positions >= start_pos) & ((positions - start_pos) < feat_count)
        inject_mask = is_audio & in_bounds
        gathered = self.arena[safe_feat_slot, audio_idx]
        hidden.copy_(torch.where(inject_mask[:, None], gathered, hidden))


class VoxtralPrefillValidator:
    """Module-level picklable prefill validator for CompilePool workers."""

    def __init__(self, audio_state: AudioState):
        self.audio_state = audio_state

    def __call__(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.audio_state.validate_prefill(tokens, lengths)


class PreparedAudioEncode:
    """Captured ``audio_encode`` graph runnable writing owner-bound features and completion."""

    def __init__(self, encoder, inputs: AudioInputs, state: AudioState, completion, frame, sequence):
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.max_samples = audio_max_samples(state.max_chunks)
        self.max_tokens = state.max_tokens
        device = inputs.audio_tensor.device
        self._live_rows = persistent_copy(torch.ones(1, dtype=torch.int32, device=device))
        existing_sample_idx = getattr(getattr(encoder, "frontend", None), "sample_idx", None)
        existing_token_idx = getattr(encoder, "_token_idx", None)
        created_tensors = [self._live_rows]
        if existing_sample_idx is not None and existing_sample_idx.device == device and existing_sample_idx.numel() == self.max_samples:
            self._sample_idx = existing_sample_idx
        else:
            self._sample_idx = persistent_copy(torch.arange(self.max_samples, dtype=torch.int32, device=device))
            created_tensors.append(self._sample_idx)
        if existing_token_idx is not None and existing_token_idx.device == device and existing_token_idx.numel() == self.max_tokens:
            self._token_idx = existing_token_idx
        else:
            self._token_idx = persistent_copy(torch.arange(self.max_tokens, dtype=torch.int32, device=device))
            created_tensors.append(self._token_idx)
        self._zero_i32 = persistent_copy(torch.zeros(1, dtype=torch.int32, device=device))
        self._neg_one_i64 = persistent_copy(torch.full((1,), -1, dtype=torch.int64, device=device))
        self._error_status = persistent_copy(torch.full((1,), ERROR, dtype=torch.int32, device=device))
        self._err_input_invalid = persistent_copy(
            torch.full((1,), ERR_AUDIO_INPUT_INVALID, dtype=torch.int32, device=device)
        )
        self._err_output_nonfinite = persistent_copy(
            torch.full((1,), ERR_AUDIO_OUTPUT_NONFINITE, dtype=torch.int32, device=device)
        )
        created_tensors.extend(
            (
                self._zero_i32,
                self._neg_one_i64,
                self._error_status,
                self._err_input_invalid,
                self._err_output_nonfinite,
            )
        )
        for tensor in created_tensors:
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
        len_ok = (raw_len >= 0) & (raw_len <= self.max_samples)
        feat_slot_ok = (raw_feat_slot >= 0) & (raw_feat_slot < s.arena.shape[0])
        clamped_len = raw_len.to(torch.int32).clamp(0, self.max_samples)
        live_samples = self._sample_idx < clamped_len
        wav = i.audio_tensor.reshape(self.max_samples)
        samples_finite = (~live_samples | torch.isfinite(wav)).all().reshape(1)

        input_valid = current & len_ok & feat_slot_ok & samples_finite
        masked_audio = torch.where(input_valid & live_samples, wav, 0.0).reshape_as(i.audio_tensor)
        masked_len = torch.where(input_valid, raw_len, self._zero_i32)

        features, valid_tokens = self.encoder(masked_audio, masked_len)
        feature_live = self._token_idx < valid_tokens
        output_finite = (~feature_live[:, None] | torch.isfinite(features)).all().reshape(1)
        ok = input_valid & output_finite

        existing_feats = s.arena.index_select(0, safe_feat_slot)[0]
        next_feats = torch.where(ok[:, None], features, existing_feats)
        s.arena.index_copy_(0, safe_feat_slot, next_feats.unsqueeze(0))

        next_owner_slot = torch.where(ok, raw_slot, s.feature_owner_slot[safe_feat_slot])
        next_owner_gen = torch.where(ok, i.audio_generation, s.feature_owner_generation[safe_feat_slot])
        next_count = torch.where(ok, valid_tokens, s.feature_count[safe_feat_slot])
        next_start = torch.where(ok, self._neg_one_i64, s.feature_start_pos[safe_feat_slot])
        s.feature_owner_slot.index_copy_(0, safe_feat_slot, next_owner_slot)
        s.feature_owner_generation.index_copy_(0, safe_feat_slot, next_owner_gen)
        s.feature_count.index_copy_(0, safe_feat_slot, next_count)
        s.feature_start_pos.index_copy_(0, safe_feat_slot, next_start)

        failed = current & (~ok)
        err_code = torch.where(~input_valid, self._err_input_invalid, self._err_output_nonfinite)
        next_status = torch.where(failed, self._error_status, r.status[safe_slot])
        next_err = torch.where(failed, err_code, r.error_code[safe_slot])
        r.status.index_copy_(0, safe_slot, next_status)
        r.error_code.index_copy_(0, safe_slot, next_err)

        self._complete()
