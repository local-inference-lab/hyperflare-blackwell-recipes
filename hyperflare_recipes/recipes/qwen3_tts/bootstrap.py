# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU Hyperflare #1140 native preparation for Qwen3-TTS-12Hz-1.7B-Base."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path

import safetensors.torch
import torch

from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from types import SimpleNamespace
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.paged_state import PagedStateStorage
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.capacity import batch_capacities, prefill_capacities, request_capacity
from ignition.components.completion import CompletionOutputs, TOKEN_FIELD, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState, PreparedSampling
from ignition.components.state import StateLayout
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import PromptEncoder, frontend_assets, prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.scratch import GraphBufferPool, ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .code_predictor import GraphSafeCodePredictor
from .config import (
    AUDIO_FEATURE_SLOTS,
    FRAME_SAMPLES,
    MAX_REF_SAMPLES,
    PAGE_TOKENS,
    Qwen3TTSConfig,
)
from .contract import prepare as prepare_contract
from .recipe import Qwen3TTSParameters, RECIPE
from .speaker_encoder import GraphSafeSpeakerEncoder
from .talker import Qwen3TTSTalker
from .vocoder import StreamingVocoder12Hz

AUDIO_SAMPLES_FIELD = 7  # CompletionRecord word 7 (`reserved`) = emitted PCM samples per lane


def _default_parameters() -> Qwen3TTSParameters:
    return replace(RECIPE.parameters)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Qwen3TTSParameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    hosts: tuple[str, ...] | None = None


@dataclass(frozen=True)
class AudioEncodeInputs:
    audio_slot: torch.Tensor
    audio_generation: torch.Tensor
    audio_feature_slot: torch.Tensor
    audio_length: torch.Tensor
    audio_tensor: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> "AudioEncodeInputs":
        return cls(
            audio_slot=persistent_zeros((1,), torch.int32, device),
            audio_generation=persistent_zeros((1,), torch.int64, device),
            audio_feature_slot=persistent_zeros((1,), torch.int32, device),
            audio_length=persistent_zeros((1,), torch.int32, device),
            audio_tensor=persistent_zeros((1, MAX_REF_SAMPLES), torch.float32, device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            "audio_slot": self.audio_slot,
            "audio_generation": self.audio_generation,
            "audio_feature_slot": self.audio_feature_slot,
            "audio_length": self.audio_length,
            "audio_tensor": self.audio_tensor,
        }


@dataclass(frozen=True)
class SpeechPrefillInputs:
    language_indices: torch.Tensor
    audio_feature_slots: torch.Tensor

    @classmethod
    def allocate(cls, rows: int, device: torch.device) -> "SpeechPrefillInputs":
        return cls(
            language_indices=persistent_zeros((rows,), torch.int32, device),
            audio_feature_slots=persistent_zeros((rows,), torch.int32, device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            "language_indices": self.language_indices,
            "audio_feature_slots": self.audio_feature_slots,
        }


class PreparedAudioEncode:
    """Exclusive AUDIO_ENCODE graph: runs 24 kHz ECAPA-TDNN into audio_feature_arena[slot]."""

    def __init__(self, encoder: GraphSafeSpeakerEncoder, arena: torch.Tensor, ae_inputs: AudioEncodeInputs,
                 completion: CompletionOutputs, frame: torch.Tensor, sequence: torch.Tensor,
                 requests: DeviceRequestState):
        self.encoder = encoder
        self.arena = arena
        self.ae = ae_inputs
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.requests = requests
        self.token_cap = completion.token_capacity

    def __call__(self):
        emb = self.encoder(self.ae.audio_tensor, self.ae.audio_length)  # [2048] bf16
        fslot = self.ae.audio_feature_slot.long().clamp(0, AUDIO_FEATURE_SLOTS - 1)
        self.arena.index_copy_(0, fslot, emb.unsqueeze(0))

        # Zero-sync CUDA-graph-safe completion record write for exclusive audio_encode
        f_idx = self.frame.long().reshape(1)
        slots_n = self.completion.records.shape[1]
        fields_n = self.completion.records.shape[2]
        slot = self.ae.audio_slot.long().clamp(0, slots_n - 1)
        rec = torch.zeros((slots_n, fields_n), dtype=torch.int64, device=self.frame.device)
        rec[:, 4] = -1
        rec[:, 12] = -1
        rec[:, 13] = -1
        rec[:, 15] = 1
        rec[:, VECTOR_TOKENS_FIELD : VECTOR_TOKENS_FIELD + self.token_cap] = -1
        row_val = torch.zeros((1, fields_n), dtype=torch.int64, device=self.frame.device)
        row_val[:, 0] = self.ae.audio_generation.long().reshape(1)
        row_val[:, 1] = self.sequence.long().reshape(1)
        row_val[:, 2] = self.requests.consumed_tokens.index_select(0, slot).reshape(1).long()
        row_val[:, 3] = self.requests.generated_tokens.index_select(0, slot).reshape(1).long()
        row_val[:, 4] = -1
        row_val[:, 5] = 1  # status = OK
        row_val[:, 12] = -1
        row_val[:, 13] = -1
        row_val[:, 15] = 1
        row_val[:, VECTOR_TOKENS_FIELD : VECTOR_TOKENS_FIELD + self.token_cap] = -1
        rec.index_copy_(0, slot, row_val)
        self.completion.records.index_copy_(0, f_idx, rec.unsqueeze(0))


class PreparedTTSPrefill:
    """Non-terminal or terminal prefill step for Qwen3-TTS (batch=1)."""

    def __init__(
        self,
        talker: Qwen3TTSTalker,
        code_predictor: GraphSafeCodePredictor,
        vocoder: StreamingVocoder12Hz,
        batch: PreparedBatch,
        speech_in: SpeechPrefillInputs,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        audio_pcm_out: torch.Tensor | None,
        *,
        terminal: bool,
        session,
        name: str,
        talker_projs: dict,
        cp_projs: dict | None = None,
    ):
        self.talker = talker
        self.code_predictor = code_predictor
        self.vocoder = vocoder
        self.batch = batch
        self.speech_in = speech_in
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.audio_pcm_out = audio_pcm_out
        self.terminal = terminal
        self.talker_projs = talker_projs
        self.cp_projs = cp_projs
        self.logits_buf = torch.zeros((1, talker.codec_vocab_size), dtype=torch.bfloat16, device=frame.device)

        b, rows = batch.inputs, batch.rows
        self.sampling = PreparedSampling(
            self.logits_buf,
            batch.requests,
            b.row_slot_ids[:rows],
            b.row_generations[:rows],
            b.live_rows,
            completion,
            frame,
            sequence,
            sample_enabled=b.sample_enabled[:rows],
        )
        self.sampling.prepare()
        self.sampling.functional(session=session)
        self.batch.functional()

    def __call__(self):
        validation, present = self.batch.validate()
        metadata = self.batch.begin(validation, present=present)
        slot_id = self.batch.inputs.row_slot_ids[:1].long().clamp(0, self.talker.slots - 1)
        active = metadata.lengths[:1] > 0  # [1]
        raw_state_row = self.batch.inputs.request_state_rows.index_select(0, slot_id)[:, 0].long()
        state_row = torch.where(active, raw_state_row.clamp(0, self.talker.pool_rows - 1), torch.zeros_like(raw_state_row))
        if self.terminal:
            self.vocoder.reset_slots_if(slot_id, active)

        hidden, logits = self.talker.prefill_chunk(
            metadata.token_ids,
            metadata.lengths[:1],
            metadata.starts[:1],
            state_row,
            self.speech_in.language_indices[:1],
            self.speech_in.audio_feature_slots[:1],
            terminal=self.terminal,
            projs=self.talker_projs,
        )
        # Persist post-prefill hidden state into continuation row so Snapshot -> Restore -> Resume can emit frame 0.
        self.batch.pool.last_hidden.index_copy_(0, state_row, hidden)
        self.logits_buf.copy_(logits)
        self.batch.finish(metadata)
        f_idx = self.frame.long().reshape(1)
        if not self.terminal:
            self.sampling.record_completion()
            rec = self.completion.records.index_select(0, f_idx).squeeze(0).clone()
            rec[:, AUDIO_SAMPLES_FIELD].zero_()
            self.completion.records.index_copy_(0, f_idx, rec.unsqueeze(0))
            return

        self.sampling.run(self.logits_buf)
        rec = self.completion.records.index_select(0, f_idx).squeeze(0).clone()
        rec[:, AUDIO_SAMPLES_FIELD].zero_()

        sampled_tok = rec.index_select(0, slot_id)[:, TOKEN_FIELD]  # [1]
        emit = active & (sampled_tok >= 0) & (sampled_tok < 2048) & (sampled_tok != self.talker.codec_eos_id)
        code0 = sampled_tok.clamp(0, 2047)
        code0_emb = self.talker.codec_embed(code0)
        codes, summed = self.code_predictor(hidden, code0, code0_emb, projs=self.cp_projs, temperature=0.0)
        next_emb = summed + self.talker.tts_pad_embed[None, :]
        old_emb = self.talker.last_codec_embed.index_select(0, state_row)
        self.talker.last_codec_embed.index_copy_(0, state_row, torch.where(emit.view(1, 1), next_emb, old_emb))

        pcm = self.vocoder.decode_frame(codes, torch.where(active, slot_id, torch.full_like(slot_id, self.talker.slots)))  # [1, 1, 1920]
        self.audio_pcm_out.copy_(pcm)
        col7 = torch.zeros((rec.shape[0],), dtype=torch.int64, device=rec.device)
        col7.index_copy_(0, slot_id, torch.where(emit, FRAME_SAMPLES, 0).to(torch.int64))
        rec[:, AUDIO_SAMPLES_FIELD] = col7
        self.completion.records.index_copy_(0, f_idx, rec.unsqueeze(0))


class PreparedTTSDecode:
    """Autoregressive 1-frame streaming decode step (12.5 Hz -> 1920 f32 PCM samples/lane)."""

    def __init__(
        self,
        talker: Qwen3TTSTalker,
        code_predictor: GraphSafeCodePredictor,
        vocoder: StreamingVocoder12Hz,
        batch: PreparedBatch,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        audio_pcm_out: torch.Tensor,
        *,
        session,
        name: str,
        talker_projs: dict,
        cp_projs: dict,
    ):
        self.talker = talker
        self.code_predictor = code_predictor
        self.vocoder = vocoder
        self.batch = batch
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.audio_pcm_out = audio_pcm_out
        self.talker_projs = talker_projs
        self.cp_projs = cp_projs
        self.rows = batch.rows
        self.logits_buf = torch.zeros((self.rows, talker.codec_vocab_size), dtype=torch.bfloat16, device=frame.device)

        b, rows = batch.inputs, batch.rows
        self.sampling = PreparedSampling(
            self.logits_buf,
            batch.requests,
            b.row_slot_ids[:rows],
            b.row_generations[:rows],
            b.live_rows,
            completion,
            frame,
            sequence,
            sample_enabled=b.sample_enabled[:rows],
        )
        self.sampling.prepare()
        self.sampling.functional(session=session)
        self.batch.functional()

    def __call__(self):
        validation, present = self.batch.validate()
        metadata = self.batch.begin(validation, present=present)
        slot_ids = self.batch.inputs.row_slot_ids[: self.rows].long().clamp(0, self.talker.slots - 1)
        active = metadata.lengths > 0
        raw_state_rows = self.batch.inputs.request_state_rows.index_select(0, slot_ids)[:, 0].long()
        state_rows = torch.where(active, raw_state_rows.clamp(0, self.talker.pool_rows - 1), torch.zeros_like(raw_state_rows))

        hidden, logits = self.talker.decode_step(state_rows, active, projs=self.talker_projs)
        self.logits_buf.copy_(logits)
        self.batch.finish(metadata)
        self.sampling.run(self.logits_buf)

        f_idx = self.frame.long().reshape(1)
        rec = self.completion.records.index_select(0, f_idx).squeeze(0).clone()
        rec[:, AUDIO_SAMPLES_FIELD].zero_()

        sampled_toks = rec.index_select(0, slot_ids)[:, TOKEN_FIELD]  # [B]
        emit = active & (sampled_toks >= 0) & (sampled_toks < 2048) & (sampled_toks != self.talker.codec_eos_id)
        code0 = sampled_toks.clamp(0, 2047)
        code0_emb = self.talker.codec_embed(code0)
        codes, summed = self.code_predictor(hidden, code0, code0_emb, projs=self.cp_projs, temperature=0.0)
        next_emb = summed + self.talker.tts_pad_embed[None, :]
        old_emb = self.talker.last_codec_embed.index_select(0, state_rows)
        self.talker.last_codec_embed.index_copy_(0, state_rows, torch.where(emit[:, None], next_emb, old_emb))

        # Route inactive/padded lanes to dedicated vocoder scratch slot `talker.slots` so they never collide with live slot 0.
        voc_slots = torch.where(active, slot_ids, torch.full_like(slot_ids, self.talker.slots))
        pcm = self.vocoder.decode_frame(codes, voc_slots)  # [B, 1, 1920]
        self.audio_pcm_out.copy_(pcm)
        samples_i64 = torch.where(emit, FRAME_SAMPLES, 0).to(torch.int64)
        col7 = torch.zeros((rec.shape[0],), dtype=torch.int64, device=rec.device)
        # Scatter active lanes into col7 (inactive lanes contribute 0 without overwriting active lanes)
        slot_range = torch.arange(rec.shape[0], device=rec.device, dtype=torch.int64)
        for r in range(self.rows):
            hit = (slot_range == slot_ids[r : r + 1]) & active[r : r + 1]
            col7 = torch.where(hit, samples_i64[r : r + 1], col7)
        rec[:, AUDIO_SAMPLES_FIELD] = col7
        self.completion.records.index_copy_(0, f_idx, rec.unsqueeze(0))


class PreparedTTSResume:
    """Prefix-cache resume step: projects restored last_hidden -> frame 0 audio PCM."""

    def __init__(
        self,
        talker: Qwen3TTSTalker,
        code_predictor: GraphSafeCodePredictor,
        vocoder: StreamingVocoder12Hz,
        pool,
        requests: DeviceRequestState,
        inputs: BatchInputs,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        audio_pcm_out: torch.Tensor,
        *,
        rows: int,
        session,
        name: str,
        cp_projs: dict,
    ):
        self.talker = talker
        self.code_predictor = code_predictor
        self.vocoder = vocoder
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.audio_pcm_out = audio_pcm_out
        self.rows = rows
        self.cp_projs = cp_projs
        self.logits_buf = torch.zeros((rows, talker.codec_vocab_size), dtype=torch.bfloat16, device=frame.device)

        self.sampling = PreparedSampling(
            self.logits_buf,
            requests,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
            completion,
            frame,
            sequence,
            sample_enabled=None,
        )
        self.sampling.prepare()
        self.sampling.functional(session=session)

    def __call__(self):
        dev = self.frame.device
        slot_ids = self.inputs.row_slot_ids[: self.rows].long().clamp(0, self.talker.slots - 1)
        active = torch.arange(self.rows, device=dev, dtype=torch.int64) < self.inputs.live_rows.long()
        raw_state_rows = self.inputs.request_state_rows.index_select(0, slot_ids)[:, 0].long()
        state_rows = torch.where(active, raw_state_rows.clamp(0, self.talker.pool_rows - 1), torch.zeros_like(raw_state_rows))

        self.vocoder.reset_slots_if(slot_ids, active)
        hidden = self.pool.last_hidden.index_select(0, state_rows)
        logits = self.talker.project_logits(hidden)
        self.logits_buf.copy_(logits)
        self.sampling.run(self.logits_buf)

        f_idx = self.frame.long().reshape(1)
        rec = self.completion.records.index_select(0, f_idx).squeeze(0).clone()
        rec[:, AUDIO_SAMPLES_FIELD].zero_()

        sampled_toks = rec.index_select(0, slot_ids)[:, TOKEN_FIELD]
        emit = active & (sampled_toks >= 0) & (sampled_toks < 2048) & (sampled_toks != self.talker.codec_eos_id)
        code0 = sampled_toks.clamp(0, 2047)
        code0_emb = self.talker.codec_embed(code0)
        codes, summed = self.code_predictor(hidden, code0, code0_emb, projs=self.cp_projs, temperature=0.0)
        next_emb = summed + self.talker.tts_pad_embed[None, :]
        old_emb = self.talker.last_codec_embed.index_select(0, state_rows)
        self.talker.last_codec_embed.index_copy_(0, state_rows, torch.where(emit[:, None], next_emb, old_emb))

        # Route inactive/padded lanes to dedicated vocoder scratch slot `talker.slots` so they never collide with live slot 0.
        voc_slots = torch.where(active, slot_ids, torch.full_like(slot_ids, self.talker.slots))
        pcm = self.vocoder.decode_frame(codes, voc_slots)
        self.audio_pcm_out.copy_(pcm)
        samples_i64 = torch.where(emit, FRAME_SAMPLES, 0).to(torch.int64)
        col7 = torch.zeros((rec.shape[0],), dtype=torch.int64, device=rec.device)
        slot_range = torch.arange(rec.shape[0], device=rec.device, dtype=torch.int64)
        for r in range(self.rows):
            hit = (slot_range == slot_ids[r : r + 1]) & active[r : r + 1]
            col7 = torch.where(hit, samples_i64[r : r + 1], col7)
        rec[:, AUDIO_SAMPLES_FIELD] = col7
        self.completion.records.index_copy_(0, f_idx, rec.unsqueeze(0))


class MinimalTTSPool(PagedStateStorage):
    """Helios continuation pool owning Talker KV cache & state so Snapshot/Restore/Resume work natively."""

    @classmethod
    def allocate_minimal(
        cls,
        slots: int,
        pages: int,
        hidden_size: int,
        num_layers: int,
        max_kv_len: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        *,
        storage,
        maximum_rows: int | None = None,
    ) -> "MinimalTTSPool":
        layout = StateLayout.from_specs([
            ("dummy.key", (PAGE_TOKENS * 16,), torch.uint8),
            ("last_hidden", (hidden_size,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
            ("talker_k", (num_layers, max_kv_len, num_kv_heads, head_dim), torch.bfloat16),
            ("talker_v", (num_layers, max_kv_len, num_kv_heads, head_dim), torch.bfloat16),
            ("talker_kv_len", (1,), torch.int64),
            ("talker_last_codec_embed", (hidden_size,), torch.bfloat16),
        ])
        specs = [("dummy.key", (PAGE_TOKENS * 16,))]
        backing = PagedStateStorage.allocate(
            layout, specs, slots, pages, device, storage=storage,
            maximum_pages=max(pages, 1024), maximum_rows=maximum_rows,
        )
        return cls(backing.backing, backing.layout, backing.memory_capacity, backing.pages, backing.reserved_backing)

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.reserved_region("last_hidden")


@torch.no_grad()
@with_autotune_effort
def prepare_model(snapshot, config: PreparationConfig, *, progress=None, core_storage):
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        model_cfg = Qwen3TTSConfig.from_snapshot(snapshot)
        identity = hashlib.sha256(
            json.dumps({"model": "qwen3_tts", "size": model_cfg.raw.get("tts_model_size", "1b7")}, sort_keys=True).encode()
        ).hexdigest()

    with phase(progress, "Load weights"):
        main_sd = safetensors.torch.load_file(str(snapshot / "model.safetensors"), device="cpu")
        st_sd = safetensors.torch.load_file(str(snapshot / "speech_tokenizer" / "model.safetensors"), device="cpu")
        slots = request_capacity(config.max_active)
        max_kv_len = config.context + Qwen3TTSTalker.PREFIX_TOKENS + Qwen3TTSTalker.SUFFIX_TOKENS + 16

        speaker_enc = GraphSafeSpeakerEncoder(main_sd, device=device, max_samples=MAX_REF_SAMPLES)
        talker = Qwen3TTSTalker(model_cfg, main_sd, slots=slots, max_kv_len=max_kv_len, device=device)
        code_pred = GraphSafeCodePredictor(model_cfg, main_sd, device=device)
        vocoder = StreamingVocoder12Hz(model_cfg, st_sd, slots=slots + 1, device=device)
        del main_sd, st_sd
        release_unused()

    blocks = config.context // PAGE_TOKENS
    snapshots = 2
    state_rows = slots + snapshots
    pages = max(64, (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots)

    with phase(progress, "Allocate model state"):
        pool = MinimalTTSPool.allocate_minimal(
            state_rows + 1, pages, model_cfg.hidden_size,
            model_cfg.num_layers, max_kv_len, model_cfg.num_key_value_heads, model_cfg.head_dim,
            device, storage=core_storage, maximum_rows=state_rows + 1,
        )
        talker.bind_pool(pool)
        requests = DeviceRequestState.allocate(device, vocab_size=model_cfg.codec_vocab_size, capacity=slots)
        tokens = max(config.prefill_chunk_size, slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=model_cfg.codec_vocab_size, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        ae_inputs = AudioEncodeInputs.allocate(device)
        speech_in = SpeechPrefillInputs.allocate(slots, device)
        frame = persistent_zeros((1,), torch.int32, device)
        sequence = persistent_zeros((1,), torch.int64, device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)

        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="qwen3_tts",
            numerical_policy="default",
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)
        private_buffers = GraphBufferPool(device, chunk_bytes=1 << 20)

        batches = batch_capacities(config.max_active)
        audio_pcm_buffers = {
            f"audio_pcm_b{b}": persistent_zeros((b, 1, FRAME_SAMPLES), torch.float32, device)
            for b in batches
        }

        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            **ae_inputs.buffers(),
            **speech_in.buffers(),
            **audio_pcm_buffers,
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )

    forwards, signatures, metadata = {}, {}, {}
    prefills = prefill_capacities(config.prefill_chunk_size)
    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, toks, fields, *, enabled=None, output_bindings=()):
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind, rows, toks, tuple(fields),
                speculation_enabled=enabled,
                output_bindings=tuple(output_bindings),
            )

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        prefill_inputs = (*forward_inputs, *speech_in.buffers())

        cp_projs_by_batch = {
            cap: code_pred.prepare_projections(cap, session=session, workspace=arena, tag=f"b{cap}")
            for cap in batches
        }

        for cap in prefills:
            # Non-terminal prefill
            pname = f"prefill{cap}"
            priv_p = private_buffers.cursor()
            mp = metadata[pname] = Metadata.allocate(cap, 1, blocks, device, buffers=priv_p)
            mp.live_counts.zero_(); mp.lengths.zero_(); mp.state_rows.fill_(-1)
            bp = PreparedBatch(inputs, requests, mp, mode="prefill", shard=TensorParallelShard(0, 1), pool=pool, page_tokens=PAGE_TOKENS, buffers=priv_p, input_vocabulary=model_cfg.text_vocab_size)
            p_tprojs = talker.prepare_projections(Qwen3TTSTalker.PREFIX_TOKENS + cap, session=session, workspace=arena, tag=pname)
            add(
                pname,
                PreparedTTSPrefill(talker, code_pred, vocoder, bp, speech_in, completion, frame, sequence, None,
                                   terminal=False, session=session, name=pname, talker_projs=p_tprojs, cp_projs=None),
                "prefill", 1, cap, prefill_inputs, enabled=False,
            )

            # Terminal prefill (emits first 80 ms audio frame into audio_pcm_b1)
            tname = f"terminal_prefill{cap}"
            priv_t = private_buffers.cursor()
            mt = metadata[tname] = Metadata.allocate(cap, 1, blocks, device, buffers=priv_t)
            mt.live_counts.zero_(); mt.lengths.zero_(); mt.state_rows.fill_(-1)
            bt = PreparedBatch(inputs, requests, mt, mode="prefill", shard=TensorParallelShard(0, 1), pool=pool, page_tokens=PAGE_TOKENS, buffers=priv_t, input_vocabulary=model_cfg.text_vocab_size)
            t_tprojs = talker.prepare_projections(Qwen3TTSTalker.PREFIX_TOKENS + cap + Qwen3TTSTalker.SUFFIX_TOKENS, session=session, workspace=arena, tag=tname)
            add(
                tname,
                PreparedTTSPrefill(talker, code_pred, vocoder, bt, speech_in, completion, frame, sequence,
                                   audio_pcm_buffers["audio_pcm_b1"], terminal=True, session=session, name=tname,
                                   talker_projs=t_tprojs, cp_projs=cp_projs_by_batch[1]),
                "terminal_prefill", 1, cap, prefill_inputs, enabled=False,
                output_bindings=(OutputReadback("audio_pcm_b1"),),
            )

        for cap in reversed(batches):
            dname = f"decode{cap}"
            priv_d = private_buffers.cursor()
            md = metadata[dname] = Metadata.allocate(cap, cap, blocks, device, buffers=priv_d)
            md.live_counts.zero_(); md.lengths.zero_(); md.state_rows.fill_(-1)
            bd = PreparedBatch(inputs, requests, md, mode="decode", shard=TensorParallelShard(0, 1), pool=pool, page_tokens=PAGE_TOKENS, buffers=priv_d)
            d_tprojs = talker.prepare_projections(cap, session=session, workspace=arena, tag=dname)
            add(
                dname,
                PreparedTTSDecode(talker, code_pred, vocoder, bd, completion, frame, sequence,
                                  audio_pcm_buffers[f"audio_pcm_b{cap}"], session=session, name=dname,
                                  talker_projs=d_tprojs, cp_projs=cp_projs_by_batch[cap]),
                "decode", cap, 1, forward_inputs, enabled=False,
                output_bindings=(OutputReadback(f"audio_pcm_b{cap}"),),
            )

        # Exclusive AUDIO_ENCODE graph for 24 kHz reference speaker embedding
        add(
            "audio_encode",
            PreparedAudioEncode(speaker_enc, talker.audio_feature_arena, ae_inputs, completion, frame, sequence, requests),
            "audio_encode", 1, 1, tuple(ae_inputs.buffers()), enabled=None,
        )

        # Resume + maintenance graphs (resume emits frame 0 from restored last_hidden; init/restore/snapshot transfer pool)
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for cap in reversed(batches):
            rname = f"resume{cap}"
            rfwd = PreparedTTSResume(
                talker, code_pred, vocoder, pool, requests, inputs, completion, frame, sequence,
                audio_pcm_buffers[f"audio_pcm_b{cap}"],
                rows=cap, session=session, name=rname, cp_projs=cp_projs_by_batch[cap],
            )
            add(
                rname, rfwd, "resume", cap, 1, row_inputs, enabled=False,
                output_bindings=(OutputReadback(f"audio_pcm_b{cap}"),),
            )
            for mode in ("init", "restore", "snapshot"):
                mname = f"{mode}{cap}"
                fwd = PreparedMaintenance(
                    mode, requests, pool, commands, inputs, completion, frame, sequence,
                    runtime=None, coordinator=None, session=session,
                    name=mname, capacity=cap, admission_buffers=admission,
                    draft_state=False, page_tokens=PAGE_TOKENS,
                )
                fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                add(mname, fwd, mode, cap, 1, (*fields, "page_tables", *commands.buffers()), enabled=False)

        # Register a b12x projection for codec_head so RecordedPreparationSession tunes & freezes cleanly
        _ch_in = torch.zeros((1, model_cfg.hidden_size), dtype=torch.bfloat16, device=device)
        _ch_out = torch.zeros((1, model_cfg.codec_vocab_size), dtype=torch.bfloat16, device=device)
        _codec_head_proj = prepare_projection(_ch_in, talker._p("codec_head.weight"), _ch_out, session=session, name="talker.codec_head", workspace=arena)

    with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
        tuning = session.tune(show_progress=progress is not None, console=stage.console)

    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    graphs, compiled = capture_forwards(
        forwards, signatures, session=session, device=device, stream=stream,
        pool=graph_pool, collective=None, coordinator=None,
        compile_decoder=False, progress=progress,
        cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
        warmup_storage=core_storage,
    )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    # Use a minimal marked pass-through template so export works on stock main before speech-only
    # PromptRawText support lands; /v1/audio/speech encodes input text directly via the tokenizer.
    _tpl = "{%- for m in messages %}{{ m.content }}{%- mark -%}{%- endfor %}"
    assets = frontend_assets(snapshot, prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT)
    assets["chat_template"] = {"text": _tpl, "sha256": hashlib.sha256(_tpl.encode("utf-8")).hexdigest()}
    frontend = prepare_frontend(
        snapshot,
        eos_token_ids=[model_cfg.codec_eos_id],
        prompt_encoder=PromptEncoder.PROMPT_JINJA,
    )
    server_config = dict(
        identity=identity,
        model_id=snapshot.name,
        max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=frontend,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=prepare_contract(
            signatures, buffers, pool,
            vocabulary=model_cfg.codec_vocab_size,
            input_vocabulary=model_cfg.text_vocab_size,
        ),
    )
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=0, world_size=1, device=config.devices[0],
        continuation_bytes=pool.backing.nbytes, state_rows=state_rows,
        pages=pages, page_bytes=PAGE_TOKENS * 16, page_tokens=PAGE_TOKENS,
        kv_bytes=talker.k_cache.nbytes + talker.v_cache.nbytes, kv_dtype="bfloat16",
        completion_output_bytes=completion.nbytes, operator_scratch_bytes=arena.nbytes,
        graphs=len(graphs), graph_buffer_bytes=0, private_buffer_bytes=private_buffers.nbytes,
        prefill_capacities=prefills, free_device_bytes=free, total_device_bytes=total,
        headroom_bytes=config.headroom_bytes, tuning=tuning, compiled_decoder=False,
    )
    disposable = [arena.tensor, metadata, private_buffers.chunks]
    return PreparedModel(
        rebuild_weights={},
        device=config.devices[0],
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        export_zero_ranges=(*storage_ranges(disposable), *completion.zero_ranges()),
        resources=(
            speaker_enc, talker, code_pred, vocoder, pool, requests, inputs, admission, commands,
            ae_inputs, speech_in, audio_pcm_buffers, arena, forwards, metadata, compiled,
            stream, graph_pool, session, private_buffers,
        ),
        close_resources=(),
    )
