# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU preparation, CUDA graph capture, and CoreStorage export for LLaDA3.0-Live Talker."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import hashlib
import json
from pathlib import Path
from typing import Any

import b12x
import torch

from hyperflare_recipes.components.weights import transient_storage_context
from ignition.components.capacity import request_capacity
from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import (
    ERROR,
    FINISHED,
    INVALID_ADMISSION,
    RUNNING,
    AdmissionBuffers,
    DeviceRequestState,
    PreparedAdmission,
    PreparedSampling,
)
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import tokenizer_settings, verified_text_asset
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import (
    DEFAULT_CONTEXT,
    LANGUAGES,
    MAX_HEADER_TOKENS,
    PAGE_TOKENS,
    LLaDA3LiveTalkerConfig,
    resolve_talker_dir,
)
from .model import PreparedLLaDA3LiveTalker, _resolve_slot_routing
from .recipe import RECIPE, LLaDA3LiveTalkerParameters

_SPEECH_CHAT_TEMPLATE = "{{- messages[0].content if messages else '' -}}"
_NEWLINE_TOKEN_ID = 198  # '\n' in Qwen2 / Talker BPE tokenizer
_USER_TOKEN_ID = 872  # 'user' in Qwen2 / Talker BPE tokenizer
_ASSISTANT_TOKEN_ID = 77091  # 'assistant' in Qwen2 / Talker BPE tokenizer
_CHINESE_CODEC_LANG_ID = 2055
_ENGLISH_CODEC_LANG_ID = 2050


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU LLaDA3.0-Live Talker CUDA graph capture."""

    parameters: LLaDA3LiveTalkerParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    context: int = DEFAULT_CONTEXT
    model_id: str = "inclusionAI/LLaDA3.0-Live"
    served_model_name: str = RECIPE.served_model_name

    @property
    def quantization(self) -> str:
        return self.parameters.quantization

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def prefill_chunk(self) -> int:
        return self.prefill_chunk_size

    @property
    def max_context(self) -> int:
        return self.context

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        return ()

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, LLaDA3LiveTalkerParameters):
            raise TypeError("LLaDA3.0-Live Talker PreparationConfig requires LLaDA3LiveTalkerParameters")
        if self.parameters.speculation is not None:
            raise ValueError("LLaDA3.0-Live Talker preparation does not support multi-token speculation flags")
        if self.quantization not in ("bf16", "mxfp8"):
            raise ValueError(f"Unsupported quantization {self.quantization!r}; expected 'bf16' or 'mxfp8'")
        if self.context < PAGE_TOKENS or self.context % PAGE_TOKENS != 0:
            raise ValueError(f"context must be a positive multiple of {PAGE_TOKENS}")
        if self.prefill_chunk_size <= 0 or self.prefill_chunk_size > self.context:
            raise ValueError("prefill_chunk_size must be positive and not exceed context")
        if type(self.max_active) is not int or not (1 <= self.max_active <= 8):
            raise ValueError(f"LLaDA3.0-Live Talker requires max_active in [1, 8], got {self.max_active!r}")


def build_isolated_newline_tokenizer_json(tokenizer_path: Path) -> str:
    """Ensure ``\\n`` always tokenizes to isolated token ``198`` when Helios joins ``instructions\\ninput``."""
    raw = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    pre = raw.get("pre_tokenizer")
    split_nl = {
        "type": "Split",
        "pattern": {"String": "\n"},
        "behavior": "Isolated",
        "invert": False,
    }
    if isinstance(pre, dict):
        if pre.get("type") == "Sequence":
            pretoks = list(pre.get("pretokenizers", []))
            if not pretoks or pretoks[0] != split_nl:
                pre["pretokenizers"] = [split_nl, *pretoks]
        elif pre != split_nl:
            raw["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [split_nl, pre]}
    return json.dumps(raw, ensure_ascii=False)


def runtime_assets(snapshot: Path | str) -> dict[str, dict[str, str]]:
    """Build verified Talker ``tokenizer.json`` (with isolated newline boundary) and speech template."""
    talker_dir = resolve_talker_dir(snapshot)
    tok_path = talker_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"LLaDA3.0-Live Talker snapshot {talker_dir} requires tokenizer.json")
    return {
        "tokenizer": verified_text_asset(build_isolated_newline_tokenizer_json(tok_path)),
        "chat_template": verified_text_asset(_SPEECH_CHAT_TEMPLATE),
    }


def _build_token_script_counts(
    talker_dir: Path,
    text_vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute per-token CJK character and ASCII letter counts matching ``resolve_language('auto', text)``."""
    zh_counts = torch.zeros(text_vocab_size, dtype=torch.int32)
    en_counts = torch.zeros(text_vocab_size, dtype=torch.int32)
    tok_path = talker_dir / "tokenizer.json"
    if not tok_path.is_file():
        return zh_counts, en_counts

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    vocab_limit = min(text_vocab_size, tok.get_vocab_size())
    special_ids = set()
    cfg_path = talker_dir / "tokenizer_config.json"
    if cfg_path.is_file():
        tcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for k, entry in tcfg.get("added_tokens_decoder", {}).items():
            if isinstance(entry, dict) and entry.get("special"):
                special_ids.add(int(k))

    batch_ids = [[tid] for tid in range(vocab_limit)]
    decoded = tok.decode_batch(batch_ids, skip_special_tokens=False)
    for tid, piece in enumerate(decoded):
        if tid in special_ids:
            continue
        zh = 0
        en = 0
        for ch in piece:
            if "\u4e00" <= ch <= "\u9fff":
                zh += 1
            elif "a" <= ch <= "z" or "A" <= ch <= "Z":
                en += 1
        if zh:
            zh_counts[tid] = zh
        if en:
            en_counts[tid] = en
    return zh_counts, en_counts


def _record_numeric_buffers(*items: Any) -> None:
    for item in items:
        if isinstance(item, torch.Tensor):
            record_numeric_tensor(item)
        elif isinstance(item, (tuple, list)):
            for sub in item:
                if isinstance(sub, torch.Tensor):
                    record_numeric_tensor(sub)
        elif hasattr(item, "__dataclass_fields__"):
            for f in fields(item):
                val = getattr(item, f.name)
                if isinstance(val, torch.Tensor):
                    record_numeric_tensor(val)


def _session_identity(talker_dir: Path, config: PreparationConfig) -> str:
    cfg_bytes = (talker_dir / "config.json").read_bytes()
    payload = {
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "quantization": config.quantization,
        "native_dense_activations": config.native_dense_activations,
        "prefill_chunk": config.prefill_chunk,
        "max_context": config.max_context,
        "max_active": config.max_active,
        "contract": "llada3_live_talker.v2",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass
class TalkerRuntimeBundle:
    """Device-agnostic Talker runtime buffers, signatures, and step closures."""

    max_active: int
    total_pages: int
    prefill_name: str
    prefill_audio_buf_name: str
    codec_eos_id: int
    buffers: dict[str, torch.Tensor]
    signatures: dict[str, GraphSignature]
    forwards: dict[str, Any]
    reset_all_state: Any
    req_state: DeviceRequestState
    admit_bufs: AdmissionBuffers
    completion: CompletionOutputs
    prepared_admission: Any
    prepared_prefill_sampling: Any
    prepared_sampling: Any
    prepared_resume_sampling: Any
    audio_pcm: torch.Tensor
    audio_pcm_prefill: torch.Tensor
    talker_kv_k: torch.Tensor
    talker_kv_v: torch.Tensor
    mtp_kv_k: torch.Tensor
    mtp_kv_v: torch.Tensor
    mtp_plen: torch.Tensor
    mtp_len: torch.Tensor
    c2w_state: Any
    staged_tokens: torch.Tensor
    staged_len: torch.Tensor
    body_tokens: torch.Tensor
    body_len: torch.Tensor
    pos_cursor: torch.Tensor
    frame_step: torch.Tensor
    last_feedback: torch.Tensor
    last_detail: torch.Tensor
    seen_ring: torch.Tensor
    logits_buf: torch.Tensor
    prefill_logits_buf: torch.Tensor
    resume_logits_buf: torch.Tensor
    resume_h_step: torch.Tensor
    resume_detail: torch.Tensor
    resume_valid: torch.Tensor
    resume_sample_enabled: torch.Tensor
    const_resources: tuple[torch.Tensor, ...]


def build_talker_runtime(
    model: PreparedLLaDA3LiveTalker,
    cfg: LLaDA3LiveTalkerConfig,
    talker_dir: Path,
    config: PreparationConfig,
    *,
    device: torch.device,
    state_pool: torch.Tensor,
    kv_pages: torch.Tensor,
    alloc_fn: Any = None,
    prepared_admission: Any = None,
    prepared_prefill_sampling: Any = None,
    prepared_sampling: Any = None,
    prepared_resume_sampling: Any = None,
) -> TalkerRuntimeBundle:
    """Allocate multi-slot Talker state and construct lifecycle, prefill, decode, and resume closures."""
    max_active = request_capacity(config.max_active)
    prefill_chunk = config.prefill_chunk
    max_ctx = config.max_context
    pages_per_seq = max_ctx // PAGE_TOKENS
    total_pages = max_active * pages_per_seq
    vocab = cfg.talker.vocab_size
    text_vocab = cfg.talker.text_vocab_size
    samples_per_step = cfg.samples_per_frame
    header_cap = min(MAX_HEADER_TOKENS, max(16, max_ctx // 2))
    mtp_cache_cap = header_cap + max(cfg.mtp_keep_recent_frames, 4) + 4

    def _const_tensor(src: torch.Tensor) -> torch.Tensor:
        if alloc_fn is not None:
            dst = alloc_fn(tuple(src.shape), src.dtype, device)
            dst.copy_(src)
        else:
            dst = src.to(device=device)
        record_numeric_tensor(dst)
        return dst

    # Precomputed FP32 RoPE frequency vectors and MTP delta = -1 rotation tables.
    talker_inv_freq = _const_tensor(
        1.0
        / (
            cfg.talker.rope_theta
            ** (torch.arange(0, cfg.talker.head_dim, 2, dtype=torch.float32) / cfg.talker.head_dim)
        )
    )
    mtp_inv_freq_cpu = 1.0 / (
        cfg.mtp.rope_theta ** (torch.arange(0, cfg.mtp.head_dim, 2, dtype=torch.float32) / cfg.mtp.head_dim)
    )
    mtp_inv_freq = _const_tensor(mtp_inv_freq_cpu)
    mtp_cos_m1 = _const_tensor((-mtp_inv_freq_cpu).cos().view(1, 1, 1, 1, -1))
    mtp_sin_m1 = _const_tensor((-mtp_inv_freq_cpu).sin().view(1, 1, 1, 1, -1))
    c2w_inv_freq = _const_tensor(
        1.0
        / (
            cfg.decoder.rope_theta
            ** (torch.arange(0, cfg.decoder.head_dim, 2, dtype=torch.float32) / cfg.decoder.head_dim)
        )
    )

    language_ids = _const_tensor(torch.tensor([lid for _, lid in cfg.talker.language_ids], dtype=torch.int64))
    zh_counts_cpu, en_counts_cpu = _build_token_script_counts(talker_dir, text_vocab)
    tok_zh_counts = _const_tensor(zh_counts_cpu)
    tok_en_counts = _const_tensor(en_counts_cpu)

    # Clamp special framing IDs into text_vocab / codec_vocab so miniature synthetic tests with smaller vocabs work.
    def _t_id(val: int) -> int:
        return min(val, text_vocab - 1)

    def _c_id(val: int) -> int:
        return min(val, vocab - 1)

    im_start_id = _t_id(cfg.im_start_token_id)
    im_end_id = _t_id(cfg.im_end_token_id)
    nl_id = _t_id(_NEWLINE_TOKEN_ID)
    user_id = _t_id(_USER_TOKEN_ID)
    asst_id = _t_id(_ASSISTANT_TOKEN_ID)
    tts_pad_id = _t_id(cfg.tts_pad_token_id)
    tts_bos_id = _t_id(cfg.tts_bos_token_id)
    tts_eos_id = _t_id(cfg.tts_eos_token_id)

    codec_eos_id = _c_id(cfg.talker.codec_eos_token_id)
    codec_bos_id = _c_id(cfg.talker.codec_bos_id)
    codec_pad_id = _c_id(cfg.talker.codec_pad_id)
    codec_think_id = _c_id(cfg.talker.codec_think_id)
    codec_think_bos_id = _c_id(cfg.talker.codec_think_bos_id)
    codec_think_eos_id = _c_id(cfg.talker.codec_think_eos_id)
    speaker_id = _c_id(cfg.default_speaker_id)
    zh_lang_id = _c_id(_CHINESE_CODEC_LANG_ID)
    en_lang_id = _c_id(_ENGLISH_CODEC_LANG_ID)
    acoustic_vocab = min(cfg.mtp.vocab_size, vocab)

    role_ids = _const_tensor(torch.tensor([[im_start_id, asst_id, nl_id]], dtype=torch.int64))
    user_open_ids = _const_tensor(torch.tensor([im_start_id, user_id, nl_id], dtype=torch.int64))
    user_close_ids = _const_tensor(torch.tensor([im_end_id, nl_id], dtype=torch.int64))

    tts_pad_emb = _const_tensor(model.talker.embed_text(torch.tensor([[tts_pad_id]], device=device)).detach().cpu())
    tts_bos_emb = _const_tensor(model.talker.embed_text(torch.tensor([[tts_bos_id]], device=device)).detach().cpu())
    tts_eos_emb = _const_tensor(model.talker.embed_text(torch.tensor([[tts_eos_id]], device=device)).detach().cpu())
    role_emb = _const_tensor(model.talker.embed_text(role_ids).detach().cpu())
    spk_dual_emb = _const_tensor(
        (
            model.talker.embed_codec(torch.tensor([[speaker_id]], device=device)) + tts_pad_emb
        ).detach().cpu()
    )
    bos_dual_emb = _const_tensor(
        (
            model.talker.embed_codec(torch.tensor([[codec_pad_id]], device=device)) + tts_bos_emb
        ).detach().cpu()
    )
    codec_bos_emb = _const_tensor(
        model.talker.embed_codec(torch.tensor([[codec_bos_id]], device=device)).detach().cpu()
    )
    ctrl_open_emb = _const_tensor(
        (
            model.talker.embed_codec(torch.tensor([[codec_think_id, codec_think_bos_id]], device=device))
            + tts_pad_emb
        ).detach().cpu()
    )
    ctrl_close_emb = _const_tensor(
        (
            model.talker.embed_codec(torch.tensor([[codec_think_eos_id]], device=device)) + tts_pad_emb
        ).detach().cpu()
    )

    suppress_all_above_acoustic = torch.ones((1, vocab), dtype=torch.bool)
    suppress_all_above_acoustic[:, :acoustic_vocab] = False
    suppress_no_eos = _const_tensor(suppress_all_above_acoustic)
    suppress_allow_eos_cpu = suppress_all_above_acoustic.clone()
    suppress_allow_eos_cpu[:, codec_eos_id] = False
    suppress_with_eos = _const_tensor(suppress_allow_eos_cpu)

    force_eos_logits = torch.full((max_active, vocab), -1e9, dtype=torch.float32)
    force_eos_logits[:, codec_eos_id] = 0.0
    force_eos_logits = _const_tensor(force_eos_logits)

    maint_record_cpu = torch.zeros((max_active, 24), dtype=torch.int64)
    maint_record_cpu[:, 4] = -1
    maint_record_cpu[:, 12] = -1
    maint_record_cpu[:, 15] = 1
    maint_record_cpu[:, 16:] = -1
    maint_record_base = _const_tensor(maint_record_cpu)

    slot_arange_i32 = _const_tensor(torch.arange(max_active, dtype=torch.int32))
    samples_per_step_vec = _const_tensor(torch.full((max_active,), samples_per_step, dtype=torch.int64))
    zero_samples_vec = _const_tensor(torch.zeros((max_active,), dtype=torch.int64))

    # Standard Helios AR streaming speech runtime buffers.
    completion = CompletionOutputs.allocate((2, max_active, 24), device=device)
    req_state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=max_active)
    admit_bufs = AdmissionBuffers.allocate(device, vocab_size=vocab, capacity=max_active)
    frame_index = torch.zeros(1, device=device, dtype=torch.int32)
    submission_sequence = torch.zeros(1, device=device, dtype=torch.int64)

    row_slot_ids = torch.zeros(max_active, device=device, dtype=torch.int32)
    row_generations = torch.zeros(max_active, device=device, dtype=torch.int64)
    live_rows = torch.ones(1, device=device, dtype=torch.int32)
    query_lengths = torch.ones(max_active, device=device, dtype=torch.int32)
    sample_enabled = torch.ones(max_active, device=device, dtype=torch.int32)
    token_ids = torch.zeros(prefill_chunk, device=device, dtype=torch.int32)
    language_indices = torch.full((max_active,), -1, device=device, dtype=torch.int32)
    page_tables = torch.zeros((max_active, pages_per_seq), device=device, dtype=torch.int32)
    request_pending_token = req_state.pending_token

    # Audio output readback buffers:
    # - `audio_pcm`: [max_active, 1, 1920] float32 @ 24,000 Hz indexed by batch row for `decode_1` and `resume`.
    # - `audio_pcm_prefill`: [1, 1, 1920] float32 @ 24,000 Hz for `prefill` (`batch_capacity=1`),
    #   aliasing `audio_pcm` when `max_active == 1`.
    audio_pcm = torch.zeros((max_active, 1, samples_per_step), device=device, dtype=torch.float32)
    if max_active == 1:
        audio_pcm_prefill = audio_pcm
        prefill_audio_buf_name = "audio_pcm"
    else:
        audio_pcm_prefill = torch.zeros((1, 1, samples_per_step), device=device, dtype=torch.float32)
        prefill_audio_buf_name = "audio_pcm_prefill"

    # Persistent per-slot Talker, MTP, Code2Wav, and sliding repetition-penalty state.
    backbone_dtype = model.talker.model.norm.weight.dtype
    talker_kv_k = torch.zeros(
        (cfg.talker.num_hidden_layers, max_active, cfg.talker.num_key_value_heads, max_ctx, cfg.talker.head_dim),
        device=device,
        dtype=backbone_dtype,
    )
    talker_kv_v = torch.zeros(
        (cfg.talker.num_hidden_layers, max_active, cfg.talker.num_key_value_heads, max_ctx, cfg.talker.head_dim),
        device=device,
        dtype=backbone_dtype,
    )
    mtp_kv_k = torch.zeros(
        (cfg.mtp.total_layers, max_active, cfg.mtp.num_kv_heads, mtp_cache_cap, cfg.mtp.head_dim),
        device=device,
        dtype=backbone_dtype,
    )
    mtp_kv_v = torch.zeros(
        (cfg.mtp.total_layers, max_active, cfg.mtp.num_kv_heads, mtp_cache_cap, cfg.mtp.head_dim),
        device=device,
        dtype=backbone_dtype,
    )
    mtp_plen = torch.zeros(max_active, device=device, dtype=torch.int64)
    mtp_len = torch.zeros(max_active, device=device, dtype=torch.int64)
    c2w_state = model.speech_decoder.allocate_state(device, batch_size=max_active)

    staged_tokens = torch.full((max_active, max_ctx), tts_pad_id, device=device, dtype=torch.int64)
    staged_len = torch.zeros(max_active, device=device, dtype=torch.int64)
    body_tokens = torch.full((max_active, max_ctx), tts_pad_id, device=device, dtype=torch.int64)
    body_len = torch.ones(max_active, device=device, dtype=torch.int64)
    pos_cursor = torch.zeros(max_active, device=device, dtype=torch.int64)
    frame_step = torch.zeros(max_active, device=device, dtype=torch.int64)
    last_feedback = torch.zeros((max_active, 1, cfg.talker.hidden_size), device=device, dtype=backbone_dtype)
    last_detail = torch.zeros((max_active, 1, cfg.talker.hidden_size), device=device, dtype=backbone_dtype)
    sliding_win = max(1, cfg.sliding_seen)
    seen_ring = torch.full((max_active, sliding_win), -1, device=device, dtype=torch.int64)
    logits_buf = torch.zeros((max_active, vocab), device=device, dtype=torch.float32)
    prefill_logits_buf = logits_buf if max_active == 1 else torch.zeros((1, vocab), device=device, dtype=torch.float32)
    resume_logits_buf = torch.zeros((max_active, vocab), device=device, dtype=torch.float32)
    resume_h_step = torch.zeros((max_active, 1, cfg.talker.hidden_size), device=device, dtype=backbone_dtype)
    resume_detail = torch.zeros((max_active, 1, cfg.talker.hidden_size), device=device, dtype=backbone_dtype)
    resume_valid = torch.zeros(max_active, device=device, dtype=torch.bool)
    resume_sample_enabled = torch.zeros(max_active, device=device, dtype=torch.int32)

    if prepared_admission is None:
        prepared_admission = PreparedAdmission(
            req_state,
            admit_bufs,
            completion,
            frame_index,
            submission_sequence,
            capacity=max_active,
        )
        prepared_admission.prepare()

    if prepared_sampling is None:
        prepared_sampling = PreparedSampling(
            logits_buf,
            req_state,
            row_slot_ids,
            row_generations,
            live_rows,
            completion,
            frame_index,
            submission_sequence,
            sample_enabled=sample_enabled,
        )
        prepared_sampling.prepare()

    if prepared_prefill_sampling is None:
        if max_active == 1:
            prepared_prefill_sampling = prepared_sampling
        else:
            prepared_prefill_sampling = PreparedSampling(
                prefill_logits_buf,
                req_state,
                row_slot_ids[:1],
                row_generations[:1],
                live_rows,
                completion,
                frame_index,
                submission_sequence,
                sample_enabled=sample_enabled[:1],
            )
            prepared_prefill_sampling.prepare()

    if prepared_resume_sampling is None:
        prepared_resume_sampling = PreparedSampling(
            logits_buf,
            req_state,
            row_slot_ids,
            row_generations,
            live_rows,
            completion,
            frame_index,
            submission_sequence,
            sample_enabled=resume_sample_enabled,
        )
        prepared_resume_sampling.prepare()

    _record_numeric_buffers(
        req_state,
        admit_bufs,
        prepared_admission.errors,
        frame_index,
        submission_sequence,
        row_slot_ids,
        row_generations,
        live_rows,
        query_lengths,
        sample_enabled,
        token_ids,
        language_indices,
        page_tables,
        audio_pcm,
        audio_pcm_prefill,
        talker_kv_k,
        talker_kv_v,
        mtp_kv_k,
        mtp_kv_v,
        mtp_plen,
        mtp_len,
        c2w_state.tensors(),
        staged_tokens,
        staged_len,
        body_tokens,
        body_len,
        pos_cursor,
        frame_step,
        last_feedback,
        last_detail,
        seen_ring,
        logits_buf,
        prefill_logits_buf,
        resume_logits_buf,
        resume_h_step,
        resume_detail,
        resume_valid,
        resume_sample_enabled,
    )

    def _active_rows(n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        r_idx = slot_arange_i32[:n_rows]
        r_slots = row_slot_ids[:n_rows]
        r_gens = row_generations[:n_rows]
        slot = r_slots.long().clamp(0, max_active - 1)
        slot_valid = (r_idx < live_rows[0:1]) & (r_slots >= 0) & (r_slots < max_active)
        status_ok = req_state.status.index_select(0, slot) == RUNNING
        gen_ok = req_state.generation.index_select(0, slot) == r_gens
        same_slot = slot_valid.unsqueeze(0) & slot_valid.unsqueeze(1) & (r_slots.unsqueeze(0) == r_slots.unsqueeze(1))
        unique_slot = same_slot.to(torch.int32).sum(dim=1) == 1
        return slot_valid & status_ok & gen_ok & unique_slot, slot

    def _commit_to_slots(
        slot_buf: torch.Tensor,
        row_val: torch.Tensor,
        slot: torch.Tensor,
        row_mask: torch.Tensor,
    ) -> None:
        _, slot_commit, slot_row = _resolve_slot_routing(
            slot,
            row_mask,
            batch_size=row_val.shape[0],
            num_slots=max_active,
        )
        cand = row_val.index_select(0, slot_row)
        view_shape = (max_active, *([1] * (slot_buf.ndim - 1)))
        slot_buf.copy_(torch.where(slot_commit.view(*view_shape), cand, slot_buf))

    def _emit_frame_from_c0(
        talker_h_step: torch.Tensor,
        detail_in: torch.Tensor,
        emit_gate: torch.Tensor,
        *,
        slot: torch.Tensor,
        out_pcm: torch.Tensor,
    ) -> None:
        """Predict 15 residual RVQ codes when ``c_0`` is acoustic and emit 1,920 PCM samples per active row."""
        bsz = talker_h_step.shape[0]
        frame_idx = (frame_index & 1).long()
        frame_records = completion.records.index_select(0, frame_idx)[0]
        status = frame_records.index_select(0, slot)[:, 5]
        c0 = request_pending_token.index_select(0, slot).long()
        should_emit = emit_gate & ((status == RUNNING) | (status == FINISHED)) & (c0 >= 0) & (c0 < acoustic_vocab)

        temp = req_state.parameters.index_select(0, slot)[:, 0]
        seed_i64 = req_state.seed.view(torch.int64).index_select(0, slot)
        row_fstep = frame_step.index_select(0, slot)

        full_codes = model.mtp.decode_frame(
            talker_h_step,
            c0.clamp(0, acoustic_vocab - 1),
            detail_in,
            mtp_plen,
            mtp_len,
            mtp_inv_freq,
            mtp_cos_m1,
            mtp_sin_m1,
            mtp_kv_k,
            mtp_kv_v,
            temperature=temp,
            top_k=cfg.mtp_top_k,
            seed_i64=seed_i64,
            step_i64=row_fstep,
            keep_recent_frames=cfg.mtp_keep_recent_frames,
            commit=should_emit,
            slot=slot,
        )
        main_fb, next_detail = model.feedback(full_codes)
        next_fb = model.talker.embed_codec(c0.clamp(0, vocab - 1)).view(bsz, 1, -1) + main_fb
        _commit_to_slots(last_feedback, next_fb, slot, should_emit)
        _commit_to_slots(last_detail, next_detail, slot, should_emit)

        _, emit_slot_commit, emit_slot_row = _resolve_slot_routing(
            slot,
            should_emit,
            batch_size=bsz,
            num_slots=max_active,
        )
        ring_col = (row_fstep % sliding_win).clamp(0, sliding_win - 1)
        slot_ring_col = ring_col.index_select(0, emit_slot_row).unsqueeze(1)
        old_ring_val = seen_ring.gather(1, slot_ring_col)
        cand_c0 = c0.index_select(0, emit_slot_row).unsqueeze(1)
        seen_ring.scatter_(1, slot_ring_col, torch.where(emit_slot_commit.unsqueeze(1), cand_c0, old_ring_val))

        pcm = model.speech_decoder.decode_frame(
            full_codes[:, 0, :],
            c2w_state,
            c2w_inv_freq,
            should_emit,
            slot=slot,
        )
        # Helios reads AUDIO_PCM_F32 OutputReadback by batch row `0..B-1`, while CompletionRecord
        # word 7 (`output_samples`) is indexed by physical slot `0..max_active-1` and must be 0 on
        # all inactive, non-emitting, or error slots.
        next_pcm = torch.where(should_emit.view(bsz, 1, 1), pcm, torch.zeros_like(pcm))
        out_pcm.copy_(next_pcm)
        if out_pcm is not audio_pcm:
            audio_pcm[0:1].copy_(next_pcm)

        frame_plane = completion.records.index_select(0, frame_idx).clone()
        frame_plane[0, :, 7] = torch.where(emit_slot_commit, samples_per_step_vec, zero_samples_vec)
        completion.records.index_copy_(0, frame_idx, frame_plane)

    def _write_failed_maintenance_record(
        slots_buf: torch.Tensor,
        epochs_buf: torch.Tensor,
        count_buf: torch.Tensor,
    ) -> None:
        """Write ERROR / INVALID_ADMISSION completion records per targeted slot without mutating req_state."""
        cmd_valid = (slot_arange_i32 < count_buf[0:1]) & (slots_buf >= 0) & (slots_buf < max_active)
        cmd_match = cmd_valid.unsqueeze(0) & (slots_buf.unsqueeze(0) == slot_arange_i32.unsqueeze(1))
        slot_has_cmd = cmd_match.any(dim=1)
        slot_cmd_row = cmd_match.to(torch.int64).argmax(dim=1)
        slot_epochs = epochs_buf.index_select(0, slot_cmd_row)

        rec = maint_record_base.clone()
        rec[:, 0] = torch.where(slot_has_cmd, slot_epochs, rec[:, 0])
        rec[:, 1] = torch.where(slot_has_cmd, submission_sequence.expand(max_active), rec[:, 1])
        rec[:, 5].masked_fill_(slot_has_cmd, ERROR)
        rec[:, 6].masked_fill_(slot_has_cmd, INVALID_ADMISSION)
        frame_idx = (frame_index & 1).long()
        completion.records.index_copy_(0, frame_idx, rec.unsqueeze(0))

    def run_init() -> None:
        prepared_admission.validate()
        valid_adm = (
            (slot_arange_i32 < admit_bufs.admission_count[0:1])
            & (admit_bufs.admission_slots >= 0)
            & (admit_bufs.admission_slots < max_active)
            & (prepared_admission.errors == 0)
        )
        reset_mask = (
            valid_adm.unsqueeze(1)
            & (admit_bufs.admission_slots.unsqueeze(1) == slot_arange_i32.unsqueeze(0))
        ).any(dim=0)
        mask_5d = reset_mask.view(1, max_active, 1, 1, 1)
        mask_3d = reset_mask.view(max_active, 1, 1)
        mask_2d = reset_mask.unsqueeze(1)

        req_state.consumed_tokens.masked_fill_(reset_mask, 0)
        talker_kv_k.masked_fill_(mask_5d, 0)
        talker_kv_v.masked_fill_(mask_5d, 0)
        mtp_kv_k.masked_fill_(mask_5d, 0)
        mtp_kv_v.masked_fill_(mask_5d, 0)
        mtp_plen.masked_fill_(reset_mask, 0)
        mtp_len.masked_fill_(reset_mask, 0)
        c2w_state.kv_k.masked_fill_(mask_5d, 0)
        c2w_state.kv_v.masked_fill_(mask_5d, 0)
        for conv_buf in c2w_state.conv_states:
            conv_buf.masked_fill_(mask_3d, 0)
        for trans_buf in c2w_state.transconv_states:
            trans_buf.masked_fill_(mask_3d, 0)
        c2w_state.frame_index.masked_fill_(reset_mask, 0)
        staged_tokens.masked_fill_(mask_2d, tts_pad_id)
        staged_len.masked_fill_(reset_mask, 0)
        body_tokens.masked_fill_(mask_2d, tts_pad_id)
        body_len.masked_fill_(reset_mask, 1)
        pos_cursor.masked_fill_(reset_mask, 0)
        frame_step.masked_fill_(reset_mask, 0)
        last_feedback.masked_fill_(mask_3d, 0)
        last_detail.masked_fill_(mask_3d, 0)
        seen_ring.masked_fill_(mask_2d, -1)
        resume_logits_buf.masked_fill_(mask_2d, 0)
        resume_h_step.masked_fill_(mask_3d, 0)
        resume_detail.masked_fill_(mask_3d, 0)
        resume_valid.masked_fill_(reset_mask, False)
        prepared_admission.apply()

    def run_restore() -> None:
        """Fail closed on prefix restore (snapshots=0) without mutating resident req_state or Talker state."""
        _write_failed_maintenance_record(
            admit_bufs.admission_slots,
            admit_bufs.admission_generations,
            admit_bufs.admission_count,
        )

    def run_snapshot() -> None:
        """Fail closed on prefix snapshot (snapshots=0) without mutating resident req_state or Talker state."""
        _write_failed_maintenance_record(row_slot_ids, row_generations, live_rows)

    def run_resume() -> None:
        """Sample and emit deferred decode frames for valid rows; reject invalid resume rows with error code 33."""
        active, slot = _active_rows(max_active)
        can_resume = (
            active
            & (req_state.consumed_tokens.index_select(0, slot) > 0)
            & (request_pending_token.index_select(0, slot) < 0)
            & resume_valid.index_select(0, slot)
        )
        bad_resume = active & ~can_resume
        _commit_to_slots(
            req_state.status,
            torch.full((max_active,), ERROR, device=device, dtype=req_state.status.dtype),
            slot,
            bad_resume,
        )
        _commit_to_slots(
            req_state.error_code,
            torch.full((max_active,), 33, device=device, dtype=req_state.error_code.dtype),
            slot,
            bad_resume,
        )
        logits_buf.copy_(resume_logits_buf.index_select(0, slot))
        resume_sample_enabled.copy_(can_resume.to(torch.int32))
        prepared_resume_sampling()
        row_h_step = resume_h_step.index_select(0, slot)
        row_detail = resume_detail.index_select(0, slot)
        _emit_frame_from_c0(row_h_step, row_detail, can_resume, slot=slot, out_pcm=audio_pcm)
        cf = frame_step.index_select(0, slot).clamp(0, max_ctx - 1)
        _commit_to_slots(frame_step, (cf + 1).clamp(max=max_ctx - 1), slot, can_resume)
        _commit_to_slots(resume_valid, torch.zeros((max_active,), device=device, dtype=torch.bool), slot, can_resume)

    def run_prefill() -> None:
        active, slot = _active_rows(1)
        do_sample = active & (sample_enabled[0:1] != 0)

        n_tok = query_lengths[0:1].long().clamp(1, prefill_chunk)
        t_chunk = token_ids.long().clamp(0, text_vocab - 1)

        # Append current chunk into staged_tokens[slot, cur_staged_len : cur_staged_len + n_tok].
        cur_staged_tokens = staged_tokens.index_select(0, slot)[0]
        cur_staged_len = staged_len.index_select(0, slot)
        ctx_idx = torch.arange(max_ctx, device=device, dtype=torch.int64)
        rel_idx = (ctx_idx - cur_staged_len).clamp(0, prefill_chunk - 1)
        gathered_chunk = t_chunk.index_select(0, rel_idx)
        in_append = active & (ctx_idx >= cur_staged_len) & (ctx_idx < (cur_staged_len + n_tok))
        combined_tokens = torch.where(in_append, gathered_chunk, cur_staged_tokens)
        total_tok = (cur_staged_len + n_tok).clamp(1, max_ctx)

        next_staged_tokens = torch.where(
            do_sample,
            torch.full_like(combined_tokens, tts_pad_id),
            combined_tokens,
        ).unsqueeze(0)
        next_staged_len = torch.where(do_sample, torch.zeros_like(total_tok), total_tok)
        _commit_to_slots(staged_tokens, next_staged_tokens, slot, active)
        _commit_to_slots(staged_len, next_staged_len, slot, active)

        # Parse optional instructions prefix:
        # 1) Explicit ChatML `<|im_start|>...<|im_end|>[\n]` at offset 0, or
        # 2) Helios `f"{instructions}\n{input}"` separated by the first isolated `\n` (198) in `1 .. total_tok - 2`.
        max_ins_raw = max(1, header_cap - 14)
        starts_chatml = combined_tokens[0:1] == im_start_id
        im_end_hits = (ctx_idx < (total_tok - 1)) & (combined_tokens == im_end_id)
        first_im_end = torch.where(im_end_hits, ctx_idx, torch.full_like(ctx_idx, max_ctx)).min().view(1)
        has_chatml_ins = starts_chatml & (first_im_end < (total_tok - 1)) & ((first_im_end + 2) <= max_ins_raw)
        next_after_im_end = combined_tokens.index_select(0, (first_im_end + 1).clamp(max=max_ctx - 1))
        chatml_has_nl = (first_im_end + 2 < total_tok) & (next_after_im_end == nl_id)
        chatml_ins_end = torch.where(chatml_has_nl, first_im_end + 2, first_im_end + 1)

        nl_hits = (ctx_idx > 0) & (ctx_idx < (total_tok - 1)) & (ctx_idx <= max_ins_raw) & (combined_tokens == nl_id)
        first_nl = torch.where(nl_hits, ctx_idx, torch.full_like(ctx_idx, max_ctx)).min().view(1)
        has_plain_ins = (~starts_chatml) & (first_nl < (total_tok - 1))

        body_start = torch.where(
            has_chatml_ins,
            chatml_ins_end,
            torch.where(has_plain_ins, first_nl + 1, torch.zeros_like(total_tok)),
        )
        raw_body_len = (total_tok - body_start).clamp(1, max_ctx)

        # Build spoken body tokens and insert `tts_pad` (151671) after `pad_after = 4` tokens when len >= pad_after.
        pad_after = cfg.pad_after
        insert_pad = (pad_after > 0) & (raw_body_len >= pad_after)
        b_idx = ctx_idx
        raw_before = combined_tokens.index_select(0, (body_start + b_idx).clamp(0, max_ctx - 1))
        raw_shifted = combined_tokens.index_select(0, (body_start + (b_idx - 1).clamp(min=0)).clamp(0, max_ctx - 1))
        with_pad = torch.where(
            b_idx < pad_after,
            raw_before,
            torch.where(b_idx == pad_after, torch.full_like(raw_before, tts_pad_id), raw_shifted),
        )
        candidate_body = torch.where(insert_pad, with_pad, raw_before)
        eff_body_len = torch.where(insert_pad, (raw_body_len + 1).clamp(max=max_ctx), raw_body_len)
        valid_body_mask = b_idx < eff_body_len
        clean_body = torch.where(valid_body_mask, candidate_body, torch.full_like(candidate_body, tts_pad_id))
        _commit_to_slots(body_tokens, clean_body.unsqueeze(0), slot, do_sample)
        _commit_to_slots(body_len, eff_body_len, slot, do_sample)

        # Resolve language ID: explicit `language_indices[0] >= 0` or automatic ZH/EN script detection over spoken body.
        raw_body_valid = (ctx_idx >= body_start) & (ctx_idx < total_tok)
        zh_total = torch.where(raw_body_valid, tok_zh_counts.index_select(0, combined_tokens), 0).sum().view(1)
        en_total = torch.where(raw_body_valid, tok_en_counts.index_select(0, combined_tokens), 0).sum().view(1)
        auto_is_en = ((zh_total == 0) & (en_total > 0)) | ((en_total > zh_total * 3) & (zh_total < 6))
        auto_lang = torch.where(
            auto_is_en,
            torch.full((1,), en_lang_id, device=device, dtype=torch.int64),
            torch.full((1,), zh_lang_id, device=device, dtype=torch.int64),
        )
        l_idx = language_indices[0:1].long()
        explicit_lang = language_ids.index_select(0, l_idx.clamp(0, len(LANGUAGES) - 1)).clamp(0, vocab - 1)
        resolved_lang_id = torch.where(l_idx >= 0, explicit_lang, auto_lang)

        # Build 9-token base header `[role (3), ctrl_open (2), lang+pad (1), ctrl_close (1), spk+pad (1), cp+bos (1)]`
        # preceded by optional `<|im_start|>user\n{ins}<|im_end|>\n` instruction block.
        lang_dual_emb = model.talker.embed_codec(resolved_lang_id.view(1, 1)) + tts_pad_emb
        base_header = torch.cat(
            (role_emb, ctrl_open_emb, lang_dual_emb, ctrl_close_emb, spk_dual_emb, bos_dual_emb),
            dim=1,
        )  # [1, 9, H]

        h_idx = torch.arange(header_cap, device=device, dtype=torch.int64)
        plain_ins_len = first_nl.clamp(0, max_ins_raw)
        wrapped_ins_len = torch.where(
            has_chatml_ins,
            chatml_ins_end,
            torch.where(has_plain_ins, plain_ins_len + 5, torch.zeros_like(total_tok)),
        )
        open_tok = user_open_ids.index_select(0, h_idx.clamp(0, 2))
        mid_tok = combined_tokens.index_select(0, (h_idx - 3).clamp(0, max_ctx - 1))
        close_tok = user_close_ids.index_select(0, (h_idx - 3 - plain_ins_len).clamp(0, 1))
        plain_wrapped_ids = torch.where(
            h_idx < 3,
            open_tok,
            torch.where(h_idx < (3 + plain_ins_len), mid_tok, close_tok),
        )
        chatml_ids = combined_tokens.index_select(0, h_idx.clamp(0, max_ctx - 1))
        ins_token_seq = torch.where(has_chatml_ins, chatml_ids, plain_wrapped_ids).clamp(0, text_vocab - 1)
        ins_embeds = model.talker.embed_text(ins_token_seq.unsqueeze(0))  # [1, header_cap, H]

        plen = (wrapped_ins_len + 9).clamp(9, header_cap)
        base_rel = (h_idx - wrapped_ins_len).clamp(0, 8)
        base_gathered = base_header.index_select(1, base_rel)
        header_padded = torch.where(
            (h_idx < wrapped_ins_len).view(1, header_cap, 1),
            ins_embeds,
            torch.where((h_idx < plen).view(1, header_cap, 1), base_gathered, torch.zeros_like(ins_embeds)),
        )

        # 1. Prefill Talker & Temporal MTP over the `plen`-token header for the target slot.
        header_hidden = model.talker.prefill_header(
            header_padded,
            plen,
            talker_inv_freq,
            talker_kv_k,
            talker_kv_v,
            do_sample,
            slot=slot,
        )
        model.mtp.prefill_prefix(
            header_hidden,
            plen,
            mtp_inv_freq,
            mtp_kv_k,
            mtp_kv_v,
            do_sample,
            slot=slot,
        )
        _commit_to_slots(mtp_plen, plen, slot, do_sample)
        _commit_to_slots(mtp_len, plen, slot, do_sample)

        # 2. Execute acoustic frame `cf = 0` at `pos = plen` (`codec_bos` + `body_tokens[0]`).
        first_body_emb = model.talker.embed_text(clean_body[0:1].view(1, 1))
        zero_detail = torch.zeros((1, 1, cfg.talker.hidden_size), device=device, dtype=backbone_dtype)
        h_cf0, logits_cf0 = model.talker.decode_step(
            codec_bos_emb + first_body_emb,
            plen,
            talker_inv_freq,
            talker_kv_k,
            talker_kv_v,
            do_sample,
            slot=slot,
        )
        logits_f32 = logits_cf0.float().masked_fill(suppress_no_eos, -1e9)
        prefill_logits_buf.copy_(torch.where(do_sample.unsqueeze(1), logits_f32, prefill_logits_buf))
        _commit_to_slots(resume_valid, torch.zeros((1,), device=device, dtype=torch.bool), slot, active)

        # Reset output-token histogram before sampling `cf = 0` so input text IDs < 3072 never penalize codec_0.
        _commit_to_slots(
            req_state.histogram,
            torch.zeros((1, vocab), device=device, dtype=req_state.histogram.dtype),
            slot,
            do_sample,
        )

        prev_consumed = req_state.consumed_tokens.index_select(0, slot)
        _commit_to_slots(req_state.consumed_tokens, prev_consumed + n_tok, slot, active)
        _commit_to_slots(frame_step, torch.zeros_like(plen), slot, do_sample)

        prepared_prefill_sampling()
        _emit_frame_from_c0(h_cf0, zero_detail, do_sample, slot=slot, out_pcm=audio_pcm_prefill)

        _commit_to_slots(pos_cursor, plen + 1, slot, do_sample)
        _commit_to_slots(frame_step, torch.ones_like(plen), slot, do_sample)

    def run_decode() -> None:
        active, slot = _active_rows(max_active)
        do_sample = active & (sample_enabled != 0)
        defer_sample = active & (sample_enabled == 0)

        _commit_to_slots(
            request_pending_token,
            torch.full((max_active,), -1, device=device, dtype=request_pending_token.dtype),
            slot,
            active,
        )

        cf = frame_step.index_select(0, slot).clamp(0, max_ctx - 1)
        b_tok = body_tokens.index_select(0, slot).gather(1, cf.unsqueeze(1))
        b_emb = model.talker.embed_text(b_tok)
        row_body_len = body_len.index_select(0, slot)
        in_body = cf < row_body_len
        at_eos = cf == row_body_len
        text_add = torch.where(
            in_body.view(max_active, 1, 1),
            b_emb,
            torch.where(at_eos.view(max_active, 1, 1), tts_eos_emb, tts_pad_emb),
        )

        # Slide each active slot's 128-frame `codec_0` repetition-penalty window before sampling `cf`.
        _, active_slot_commit, _ = _resolve_slot_routing(
            slot,
            active,
            batch_size=max_active,
            num_slots=max_active,
        )
        slot_cf = frame_step.clamp(0, max_ctx - 1)
        slot_ring_col = (slot_cf % sliding_win).clamp(0, sliding_win - 1).unsqueeze(1)
        evicted_tok = seen_ring.gather(1, slot_ring_col).squeeze(1)
        has_evict = active_slot_commit & (slot_cf >= sliding_win) & (evicted_tok >= 0) & (evicted_tok < vocab)
        evict_col = evicted_tok.clamp(0, vocab - 1).unsqueeze(1)
        cur_count = req_state.histogram.gather(1, evict_col)
        dec_count = torch.where(has_evict.unsqueeze(1), (cur_count - 1).clamp(min=0), cur_count)
        req_state.histogram.scatter_(1, evict_col, dec_count)

        pos = pos_cursor.index_select(0, slot).clamp(0, max_ctx - 1)
        row_feedback = last_feedback.index_select(0, slot)
        detail_prev = last_detail.index_select(0, slot).clone()
        h_step, logits_raw = model.talker.decode_step(
            row_feedback + text_add,
            pos,
            talker_inv_freq,
            talker_kv_k,
            talker_kv_v,
            active,
            slot=slot,
        )

        allow_eos = (cf >= 2) & (cf >= row_body_len)
        at_kv_limit = pos >= (max_ctx - 2)
        mask = torch.where(allow_eos.unsqueeze(1), suppress_with_eos, suppress_no_eos)
        masked_logits = logits_raw.float().masked_fill(mask, -1e9)
        final_logits = torch.where(at_kv_limit.unsqueeze(1), force_eos_logits, masked_logits)
        logits_buf.copy_(torch.where(active.unsqueeze(1), final_logits, logits_buf))

        _commit_to_slots(resume_logits_buf, final_logits, slot, defer_sample)
        _commit_to_slots(resume_h_step, h_step, slot, defer_sample)
        _commit_to_slots(resume_detail, detail_prev, slot, defer_sample)
        _commit_to_slots(resume_valid, torch.zeros((max_active,), device=device, dtype=torch.bool), slot, do_sample)
        _commit_to_slots(resume_valid, torch.ones((max_active,), device=device, dtype=torch.bool), slot, defer_sample)

        prev_consumed = req_state.consumed_tokens.index_select(0, slot)
        _commit_to_slots(req_state.consumed_tokens, prev_consumed + 1, slot, active)
        prepared_sampling()

        _emit_frame_from_c0(h_step, detail_prev, do_sample, slot=slot, out_pcm=audio_pcm)

        _commit_to_slots(pos_cursor, (pos + 1).clamp(max=max_ctx - 1), slot, active)
        _commit_to_slots(frame_step, (cf + 1).clamp(max=max_ctx - 1), slot, do_sample)

    def _reset_all_state() -> None:
        """Restore all request, completion, and Talker buffers to their initial idle state before export."""
        req_state.generation.zero_()
        req_state.consumed_tokens.zero_()
        req_state.generated_tokens.zero_()
        req_state.pending_token.fill_(-1)
        req_state.status.zero_()
        req_state.error_code.zero_()
        req_state.seed.zero_()
        req_state.rng_counter.zero_()
        req_state.histogram.zero_()
        req_state.parameters.zero_()
        req_state.top_k.zero_()
        req_state.max_new_tokens.zero_()
        req_state.eos_token_ids.fill_(-1)
        req_state.eos_count.zero_()
        req_state.grammar_mask.fill_(-1)
        req_state.grammar_enabled.zero_()
        if req_state.grammar_delivery is not None:
            for slot_idx in range(req_state.capacity):
                req_state.grammar_delivery.reset_slot(slot_idx)
        prepared_admission.errors.zero_()
        for buf in completion.buffers().values():
            if buf.is_floating_point():
                buf.fill_(-1.0)
            else:
                buf.zero_()
        frame_index.zero_()
        submission_sequence.zero_()
        row_slot_ids.zero_()
        row_generations.zero_()
        live_rows.fill_(1)
        query_lengths.fill_(1)
        sample_enabled.fill_(1)
        token_ids.zero_()
        language_indices.fill_(-1)
        page_tables.zero_()
        talker_kv_k.zero_()
        talker_kv_v.zero_()
        mtp_kv_k.zero_()
        mtp_kv_v.zero_()
        mtp_plen.zero_()
        mtp_len.zero_()
        c2w_state.zero_()
        staged_tokens.fill_(tts_pad_id)
        staged_len.zero_()
        body_tokens.fill_(tts_pad_id)
        body_len.fill_(1)
        pos_cursor.zero_()
        frame_step.zero_()
        last_feedback.zero_()
        last_detail.zero_()
        seen_ring.fill_(-1)
        audio_pcm.zero_()
        audio_pcm_prefill.zero_()
        logits_buf.zero_()
        prefill_logits_buf.zero_()
        resume_logits_buf.zero_()
        resume_h_step.zero_()
        resume_detail.zero_()
        resume_valid.zero_()
        resume_sample_enabled.zero_()

    admit_map = {f.name: getattr(admit_bufs, f.name) for f in fields(admit_bufs)}
    memory_capacity = torch.tensor([max_active + 1, total_pages], device=device, dtype=torch.int64)
    record_numeric_tensor(memory_capacity)

    buffers = {
        **completion.buffers(),
        **admit_map,
        "memory_capacity": memory_capacity,
        "frame_index": frame_index,
        "submission_sequence": submission_sequence,
        "row_slot_ids": row_slot_ids,
        "row_generations": row_generations,
        "live_rows": live_rows,
        "query_lengths": query_lengths,
        "sample_enabled": sample_enabled,
        "token_ids": token_ids,
        "language_indices": language_indices,
        "page_tables": page_tables,
        "state_pool": state_pool,
        "kv_pages": kv_pages,
        "request_pending_token": request_pending_token,
        "sampling_grammar_mask": req_state.grammar_mask,
        "audio_pcm": audio_pcm,
    }
    if audio_pcm_prefill is not audio_pcm:
        buffers[prefill_audio_buf_name] = audio_pcm_prefill

    init_inputs = ("row_slot_ids", "row_generations", "live_rows", *admit_map.keys())
    prefill_inputs = (
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "sample_enabled",
        "token_ids",
        "language_indices",
        "page_tables",
    )
    decode_inputs = (
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "sample_enabled",
        "page_tables",
    )
    audio_rb_batch = (OutputReadback("audio_pcm", rank_zero_only=True),)
    audio_rb_prefill = (OutputReadback(prefill_audio_buf_name, rank_zero_only=True),)
    prefill_name = f"prefill_{prefill_chunk}"

    signatures = {
        "init": GraphSignature(kind="init", batch_capacity=max_active, token_capacity=1, inputs=init_inputs),
        "restore": GraphSignature(kind="restore", batch_capacity=max_active, token_capacity=1, inputs=init_inputs),
        "snapshot": GraphSignature(
            kind="snapshot",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=("row_slot_ids", "row_generations", "live_rows"),
        ),
        "resume": GraphSignature(
            kind="resume",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=("row_slot_ids", "row_generations", "live_rows", "sampling_grammar_mask"),
            output_bindings=audio_rb_batch,
        ),
        prefill_name: GraphSignature(
            kind="prefill",
            batch_capacity=1,
            token_capacity=prefill_chunk,
            inputs=prefill_inputs,
            output_bindings=audio_rb_prefill,
        ),
        "decode_1": GraphSignature(
            kind="decode",
            batch_capacity=max_active,
            token_capacity=1,
            inputs=decode_inputs,
            output_bindings=audio_rb_batch,
        ),
    }
    forwards = {
        "init": run_init,
        "restore": run_restore,
        "snapshot": run_snapshot,
        "resume": run_resume,
        prefill_name: run_prefill,
        "decode_1": run_decode,
    }

    return TalkerRuntimeBundle(
        max_active=max_active,
        total_pages=total_pages,
        prefill_name=prefill_name,
        prefill_audio_buf_name=prefill_audio_buf_name,
        codec_eos_id=codec_eos_id,
        buffers=buffers,
        signatures=signatures,
        forwards=forwards,
        reset_all_state=_reset_all_state,
        req_state=req_state,
        admit_bufs=admit_bufs,
        completion=completion,
        prepared_admission=prepared_admission,
        prepared_prefill_sampling=prepared_prefill_sampling,
        prepared_sampling=prepared_sampling,
        prepared_resume_sampling=prepared_resume_sampling,
        audio_pcm=audio_pcm,
        audio_pcm_prefill=audio_pcm_prefill,
        talker_kv_k=talker_kv_k,
        talker_kv_v=talker_kv_v,
        mtp_kv_k=mtp_kv_k,
        mtp_kv_v=mtp_kv_v,
        mtp_plen=mtp_plen,
        mtp_len=mtp_len,
        c2w_state=c2w_state,
        staged_tokens=staged_tokens,
        staged_len=staged_len,
        body_tokens=body_tokens,
        body_len=body_len,
        pos_cursor=pos_cursor,
        frame_step=frame_step,
        last_feedback=last_feedback,
        last_detail=last_detail,
        seen_ring=seen_ring,
        logits_buf=logits_buf,
        prefill_logits_buf=prefill_logits_buf,
        resume_logits_buf=resume_logits_buf,
        resume_h_step=resume_h_step,
        resume_detail=resume_detail,
        resume_valid=resume_valid,
        resume_sample_enabled=resume_sample_enabled,
        const_resources=(
            talker_inv_freq,
            mtp_inv_freq,
            mtp_cos_m1,
            mtp_sin_m1,
            c2w_inv_freq,
            language_ids,
            tok_zh_counts,
            tok_en_counts,
            role_ids,
            user_open_ids,
            user_close_ids,
            tts_pad_emb,
            tts_bos_emb,
            tts_eos_emb,
            role_emb,
            spk_dual_emb,
            bos_dual_emb,
            codec_bos_emb,
            ctrl_open_emb,
            ctrl_close_emb,
            suppress_no_eos,
            suppress_with_eos,
            force_eos_logits,
            maint_record_base,
            slot_arange_i32,
            samples_per_step_vec,
            zero_samples_vec,
        ),
    )


@torch.no_grad()
def prepare(
    snapshot: Path | str,
    config: PreparationConfig | None = None,
    *,
    progress=None,
    core_storage: Any = None,
) -> PreparedModel:
    """Load LLaDA3.0-Live Talker, capture CUDA graphs, and return a ``PreparedModel``."""
    config = config or PreparationConfig()
    snap_root = Path(snapshot).resolve()
    talker_dir = resolve_talker_dir(snap_root)
    cfg = LLaDA3LiveTalkerConfig.from_snapshot(talker_dir)
    quantization = config.quantization

    device = torch.device(f"cuda:{config.device}")
    torch.cuda.set_device(device)

    max_active = request_capacity(config.max_active)
    prefill_chunk = config.prefill_chunk
    max_ctx = config.max_context
    total_pages = max_active * (max_ctx // PAGE_TOKENS)
    vocab = cfg.talker.vocab_size
    text_vocab = cfg.talker.text_vocab_size
    header_cap = min(MAX_HEADER_TOKENS, max(16, max_ctx // 2))

    # Helios validates page_tokens > 0, pages > 0, and a Capacity::KV_PAGES history
    # plane on every autoregressive core for --kv-cache-limit sequence-budget accounting.
    # Sizing `kv_pages` to `max_active * (max_ctx // PAGE_TOKENS)` prevents Helios's paged
    # scheduler from serializing concurrent requests while Talker's heterogeneous multi-tier
    # acoustic caches reside in private per-slot buffers.
    if core_storage is not None:
        state_pool = core_storage.device_allocate(
            "continuations",
            (max_active + 1, 512),
            torch.uint8,
            group="STATE_ROWS",
            maximum=max_active + 1,
            units=max_active + 1,
        )
        kv_pages = core_storage.device_allocate(
            "kv_pages",
            (total_pages, 1024),
            torch.uint8,
            group="KV_PAGES",
            maximum=max(4096, total_pages),
            units=total_pages,
        )
    else:
        state_pool = torch.zeros((max_active + 1, 512), device=device, dtype=torch.uint8)
        kv_pages = torch.zeros((total_pages, 1024), device=device, dtype=torch.uint8)

    alloc_fn = persistent_empty if core_storage is not None else None
    with transient_storage_context(core_storage):
        model = PreparedLLaDA3LiveTalker.empty_on_meta(cfg)
        weights_bytes = model.load_from_safetensors(
            talker_dir / "model.safetensors",
            device=device,
            quantization=quantization,
            allocate=alloc_fn,
            native_dense_activations=config.native_dense_activations,
        )
    release_unused()

    if quantization == "mxfp8":
        model.warm_mxfp8(device=device, token_counts=tuple(sorted({1, max_active, header_cap})))
        torch.cuda.synchronize(device)

    rt = build_talker_runtime(
        model,
        cfg,
        talker_dir,
        config,
        device=device,
        state_pool=state_pool,
        kv_pages=kv_pages,
        alloc_fn=alloc_fn,
    )
    buffers = rt.buffers
    signatures = rt.signatures
    forwards = rt.forwards
    _reset_all_state = rt.reset_all_state
    prefill_name = rt.prefill_name
    prefill_audio_buf_name = rt.prefill_audio_buf_name
    codec_eos_id = rt.codec_eos_id
    req_state = rt.req_state
    admit_bufs = rt.admit_bufs
    completion = rt.completion
    prepared_admission = rt.prepared_admission
    prepared_prefill_sampling = rt.prepared_prefill_sampling
    prepared_sampling = rt.prepared_sampling
    prepared_resume_sampling = rt.prepared_resume_sampling
    audio_pcm = rt.audio_pcm
    audio_pcm_prefill = rt.audio_pcm_prefill
    talker_kv_k = rt.talker_kv_k
    talker_kv_v = rt.talker_kv_v
    mtp_kv_k = rt.mtp_kv_k
    mtp_kv_v = rt.mtp_kv_v
    mtp_plen = rt.mtp_plen
    mtp_len = rt.mtp_len
    c2w_state = rt.c2w_state
    staged_tokens = rt.staged_tokens
    staged_len = rt.staged_len
    body_tokens = rt.body_tokens
    body_len = rt.body_len
    pos_cursor = rt.pos_cursor
    frame_step = rt.frame_step
    last_feedback = rt.last_feedback
    last_detail = rt.last_detail
    seen_ring = rt.seen_ring
    logits_buf = rt.logits_buf
    prefill_logits_buf = rt.prefill_logits_buf
    resume_logits_buf = rt.resume_logits_buf
    resume_h_step = rt.resume_h_step
    resume_detail = rt.resume_detail
    resume_valid = rt.resume_valid
    resume_sample_enabled = rt.resume_sample_enabled

    identity = _session_identity(talker_dir, config)
    session = b12x.PreparationSession(
        device=device,
        autotune=config.autotune_effort != "off",
        compile_workers=config.compile_workers,
    )
    stream = torch.cuda.Stream(device=device)
    graph_pool = core_storage.graph_pool.id if core_storage is not None else torch.cuda.graph_pool_handle()

    graphs_map, _ = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        compile_decoder=False,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        warmup_storage=core_storage,
    )

    _reset_all_state()
    torch.cuda.synchronize(device)
    release_unused()

    inputs_map = {kind: c.text_inputs(kind) for kind in ("init", "restore", "snapshot", "resume", "prefill", "decode")}
    continuation = c.state_view("state_pool", 64 * 8)
    pending = c.state_view("request_pending_token", 8)
    audio_out_prefill = [
        c.output_binding(prefill_audio_buf_name, p.AUDIO_PCM_F32, rate_hz=cfg.sample_rate, default_variant=False)
    ]
    audio_out_resume = [c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=cfg.sample_rate, default_variant=False)]
    audio_out_decode = [c.output_binding("audio_pcm", p.AUDIO_PCM_F32, rate_hz=cfg.sample_rate, default_variant=True)]
    graphs = c.graph_contracts(
        signatures,
        inputs_map,
        continuation=continuation,
        pending=pending,
        outputs={prefill_name: audio_out_prefill, "resume": audio_out_resume, "decode_1": audio_out_decode},
    )
    # Helios catalog validation requires a PAGED_KEY_VALUE history region and page_tables
    # view on every autoregressive core for --kv-cache-limit token-budget admission, even
    # when snapshots=0 and Talker's multi-tier acoustic state lives in private buffers.
    regions = [
        {"kind": p.CONTINUATION_STATE, "storage": continuation, "tokens_per_record": 1, "window_tokens": 0},
        c.history_region(buffers, "kv_pages", kv_pages, p.PAGED_KEY_VALUE),
    ]
    model_contract = c.model_contract(
        vocabulary=vocab,
        input_vocabulary=text_vocab,
        page_tokens=PAGE_TOKENS,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        regions=regions,
        graphs=graphs,
        core_parameters=[],
        frontend={
            "tools": None,
            "reasoning": None,
            "image_preparation": None,
            "image_layout": None,
            "position_dimensions": 0,
            "rejected_tokens": [],
            "assistant_marker": "",
            "message_end_markers": [],
            "prefix_boundary": None,
            "image_tokens": None,
            "speech": c.speech_frontend(
                languages=LANGUAGES,
                default_language="",
                supports_instructions=True,
                default_max_tokens_per_input_token=14,
                default_max_tokens_offset=64,
            ),
        },
    )

    tok_cfg = {}
    tok_cfg_path = talker_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    frontend = {
        "tokenizer": tokenizer_settings(tok_cfg, encode_only=False),
        "eos_token_ids": [codec_eos_id],
    }
    assets = runtime_assets(talker_dir)
    served_names = [config.served_model_name, "llada3.0-live-talker"]
    if quantization == "mxfp8":
        served_names.append("llada3.0-live-talker-mxfp8")

    server_config = {
        "model_id": config.model_id,
        "served_names": served_names,
        "identity": identity,
        "model_contract": model_contract,
        "max_sequence_tokens": max_ctx,
        "prefill_chunk_size": prefill_chunk,
        "pages": total_pages,
        "state_rows": max_active,
        "snapshots": 0,
        "page_tokens": PAGE_TOKENS,
        "frontend": frontend,
        "assets": assets,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
    }

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    weights_roots = {"talker_model": model}
    extra_zero_tensors = (
        *([] if audio_pcm_prefill is audio_pcm else [audio_pcm_prefill]),
        *([] if prefill_logits_buf is logits_buf else [prefill_logits_buf]),
    )
    extra_resources = (
        *rt.const_resources,
        *extra_zero_tensors,
        *([] if prepared_prefill_sampling is prepared_sampling else [prepared_prefill_sampling]),
    )
    zero_tensors = [
        kv_pages,
        audio_pcm,
        talker_kv_k,
        talker_kv_v,
        mtp_kv_k,
        mtp_kv_v,
        *c2w_state.tensors(),
        logits_buf,
        resume_logits_buf,
        resume_h_step,
        resume_detail,
        resume_valid,
        resume_sample_enabled,
        *extra_zero_tensors,
    ]

    dense_kv_bytes = sum(
        t.numel() * t.element_size()
        for t in (talker_kv_k, talker_kv_v, mtp_kv_k, mtp_kv_v, *c2w_state.tensors())
    )
    kv_pool_bytes = kv_pages.numel() * kv_pages.element_size()
    state_pool_bytes = state_pool.numel() * state_pool.element_size()

    return PreparedModel(
        rebuild_weights=declare_weights(
            weights_roots,
            components=("talker_model",),
            layers=(),
        ),
        device=config.device,
        graphs=graphs_map,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        server_config=server_config,
        memory_report={
            "pages": total_pages,
            "weights_bytes": weights_bytes,
            "kv_bytes": kv_pool_bytes + dense_kv_bytes,
            "state_bytes": state_pool_bytes,
            "free_device_bytes": free_bytes,
            "total_device_bytes": total_bytes,
        },
        session=session,
        export_zero_ranges=(
            *storage_ranges(zero_tensors),
            *completion.zero_ranges(),
        ),
        resources=(
            model,
            *extra_resources,
            req_state,
            admit_bufs,
            completion,
            prepared_admission,
            prepared_sampling,
            prepared_resume_sampling,
            talker_kv_k,
            talker_kv_v,
            mtp_kv_k,
            mtp_kv_v,
            mtp_plen,
            mtp_len,
            c2w_state,
            staged_tokens,
            staged_len,
            body_tokens,
            body_len,
            pos_cursor,
            frame_step,
            last_feedback,
            last_detail,
            seen_ring,
            logits_buf,
            resume_logits_buf,
            resume_h_step,
            resume_detail,
            resume_valid,
            resume_sample_enabled,
            forwards,
            stream,
            graph_pool,
        ),
    )
