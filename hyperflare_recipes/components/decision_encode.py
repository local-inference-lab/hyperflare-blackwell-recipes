# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared bucket planning, Helios contracts, I/O buffers, and completion publishing for stateless ENCODE decision recipes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ignition.components.capacity import MAX_CONCURRENCY

if TYPE_CHECKING:
    import torch

COMPLETION_FRAMES = 2
COMPLETION_RECORD_WORDS = 17
STATUS_COMPLETED = 2
STATUS_ERROR = 3
ERROR_INVALID_ADMISSION = 5

BASE_ENCODE_BUCKETS_8K: tuple[tuple[int, int, int], ...] = (
    (1, 128, 128),
    (1, 512, 512),
    (1, 2048, 2048),
    (1, 8192, 8192),
    (4, 256, 512),
    (4, 1024, 2048),
    (4, 4096, 8192),
    (4, 8192, 16384),
    (8, 256, 1024),
    (8, 1024, 4096),
    (8, 4096, 8192),
    (8, 8192, 16384),
    (16, 256, 2048),
    (16, 512, 4096),
    (16, 2048, 8192),
    (16, 8192, 16384),
)


def encode_decision_buckets(
    context: int,
    max_concurrency: int,
    *,
    max_input_tokens: int,
    long_step_anchors: tuple[int, ...] = (16384, 32768, 65536),
) -> tuple[tuple[int, int, int], ...]:
    """Build sorted ``(batch_capacity, token_capacity, packed_token_capacity)`` ENCODE buckets."""
    if type(context) is not int or not 64 <= context <= max_input_tokens or context % 64 != 0:
        raise ValueError(
            f"context must be a 64-aligned integer in [64, {max_input_tokens}], got {context!r}"
        )
    if type(max_concurrency) is not int or not 1 <= max_concurrency <= MAX_CONCURRENCY:
        raise ValueError(
            f"max_concurrency must be an integer in [1, {MAX_CONCURRENCY}], got {max_concurrency!r}"
        )

    candidates: set[tuple[int, int, int]] = set()
    for b_raw, t_raw, p_raw in BASE_ENCODE_BUCKETS_8K:
        b = min(b_raw, max_concurrency)
        t = min(t_raw, context)
        p = max(b, t, min(p_raw, b * t, max(16384, context)))
        candidates.add((b, t, p))

    batch_tiers = sorted({min(b, max_concurrency) for b in (1, 4, 8, 16, max_concurrency)})
    if context > 8192:
        long_steps = sorted({s for s in (*long_step_anchors, context) if 8192 < s <= context})
        for t_long in long_steps:
            candidates.add((1, t_long, t_long))
            if max_concurrency >= 4 and t_long <= 32768:
                b_long = min(4, max_concurrency)
                p_long = min(b_long * t_long, max(t_long, 32768))
                candidates.add((b_long, t_long, p_long))
    else:
        for b in batch_tiers:
            p = min(b * context, max(b, context, min(16384, b * context)))
            candidates.add((b, context, p))

    if max_concurrency > 16:
        for t_wide in sorted({min(t, context) for t in (256, 1024, min(context, 8192))}):
            p_wide = min(max_concurrency * t_wide, max(max_concurrency, t_wide, 16384))
            candidates.add((max_concurrency, t_wide, p_wide))

    return tuple(sorted(candidates, key=lambda item: (item[2], item[1], item[0])))


def prepare_decision_frontend_settings(snapshot: Path) -> dict[str, Any]:
    """Extract serialized Helios FrontendSettings for Jinja-rendered encode-only decision serving."""
    from ignition.preparation.frontend import PromptEncoder, prepare_frontend

    return prepare_frontend(
        Path(snapshot),
        eos_token_ids=(),
        prompt_encoder=PromptEncoder.PROMPT_JINJA,
        encode_only=True,
    )


def decision_runtime_assets(snapshot: Path, synthesized_chat_template: str) -> dict[str, dict[str, str]]:
    """Return verified ``tokenizer.json`` and synthesized ``chat_template`` asset descriptors."""
    from hyperflare_recipes.components.frontend_assets import verified_file_asset, verified_text_asset

    tok_path = Path(snapshot) / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"missing tokenizer.json in {snapshot}")
    return {
        "tokenizer": verified_file_asset(tok_path),
        "chat_template": verified_text_asset(synthesized_chat_template),
    }


def prepare_decision_model_contract(
    signatures: Mapping[str, Any],
    *,
    pad_token_id: int,
    vocab_size: int,
) -> dict[str, Any]:
    """Build the stateless zero-KV Helios ModelContract for SCORE_F32 decision graphs."""
    from ignition.preparation import contract as c
    from ignition.preparation import runtime_core_pb2 as pb

    enc_inputs = c.encode_inputs()
    enc_inputs["token_ids"] = c.binding(
        "token_ids", pb.PROMPT_TOKEN, pb.PACKED_TOKEN, padding=pad_token_id
    )
    enc_inputs["positions"] = c.binding(
        "positions", pb.PROMPT_POSITION, pb.PACKED_TOKEN, offset=0, padding=0
    )
    enc_inputs["query_lengths"] = c.binding(
        "query_lengths", pb.QUERY_LENGTH, pb.SUBMISSION_ROW, padding=0
    )
    enc_inputs["row_generations"] = c.binding(
        "row_generations", pb.REQUEST_GENERATION, pb.SUBMISSION_ROW, padding=0
    )

    outputs = {
        name: [
            c.output_binding(
                sig.output_bindings[0].buffer_name,
                pb.SCORE_F32,
                default_variant=(idx == 0),
            )
        ]
        for idx, (name, sig) in enumerate(signatures.items())
    }
    graphs = c.graph_contracts(
        signatures,
        {"encode": enc_inputs},
        continuation=None,
        outputs=outputs,
    )
    return c.model_contract(
        vocabulary=0,
        input_vocabulary=vocab_size,
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=graphs,
        frontend=c.encode_frontend(
            single_prefix_tokens=(),
            single_suffix_tokens=(),
            allow_pretokenized=False,
        ),
    )


def build_cu_seqlens(
    query_lengths: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    batch_cap: int,
    seq_cap: int,
    packed_cap: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Populate ``int32[batch_cap + 1]`` cumulative sequence lengths with zero host-device sync."""
    import torch

    device = query_lengths.device
    row_ids = torch.arange(batch_cap, device=device, dtype=torch.int32)
    active = row_ids < live_rows.reshape(1).to(torch.int32)
    clean_lengths = torch.where(active, query_lengths[:batch_cap].to(torch.int32), 0).clamp(
        min=0, max=seq_cap
    )
    if out is None:
        out = torch.empty((batch_cap + 1,), dtype=torch.int32, device=device)
    out[0].zero_()
    torch.cumsum(clean_lengths, dim=0, dtype=torch.int32, out=out[1 : batch_cap + 1])
    out[1 : batch_cap + 1].clamp_(min=0, max=packed_cap)
    return out


def valid_encode_rows(
    cu_seqlens: torch.Tensor,
    query_lengths: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    batch_cap: int,
) -> torch.Tensor:
    """Return boolean mask of active non-empty rows whose clamped cumulative span matches ``query_lengths``."""
    import torch

    device = query_lengths.device
    row_ids = torch.arange(batch_cap, device=device, dtype=torch.int32)
    lengths = query_lengths[:batch_cap].to(torch.int32)
    seg_len = cu_seqlens[1 : batch_cap + 1].to(torch.int32) - cu_seqlens[:batch_cap].to(torch.int32)
    return (
        (row_ids < live_rows.reshape(1).to(torch.int32))
        & (lengths > 0)
        & (seg_len > 0)
        & (seg_len == lengths)
    )


def publish_encode_completion(
    frame_index: torch.Tensor,
    submission_sequence: torch.Tensor,
    live_rows: torch.Tensor,
    row_generations: torch.Tensor,
    query_lengths: torch.Tensor,
    completion_records: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    batch_cap: int | None = None,
) -> torch.Tensor:
    """Write two-frame Helios CompletionRecords into ``completion_records[frame_index]`` without host sync."""
    import torch

    request_slots = completion_records.shape[1]
    device = completion_records.device
    eff_cap = request_slots if batch_cap is None else max(0, min(int(batch_cap), request_slots))
    if cu_seqlens is not None:
        valid_head = valid_encode_rows(cu_seqlens, query_lengths, live_rows, batch_cap=eff_cap)
    else:
        head_ids = torch.arange(eff_cap, device=device, dtype=torch.int32)
        valid_head = (head_ids < live_rows.reshape(1).to(torch.int32)) & (
            query_lengths[:eff_cap].to(torch.int32) > 0
        )
    if eff_cap < request_slots:
        valid = torch.cat(
            (valid_head, torch.zeros((request_slots - eff_cap,), dtype=torch.bool, device=device)),
            dim=0,
        )
    else:
        valid = valid_head

    slot_ids = torch.arange(request_slots, device=device, dtype=torch.int32)
    live_slot = slot_ids < live_rows.reshape(1).to(torch.int32)
    failed = live_slot & (~valid)
    present = valid | failed

    gen = torch.where(present, row_generations[:request_slots].to(torch.int64), 0)
    seq = torch.where(present, submission_sequence.reshape(1).to(torch.int64), 0)
    consumed = torch.where(valid, query_lengths[:request_slots].to(torch.int64), 0)
    zeros = torch.zeros_like(gen)
    neg_one = torch.full_like(gen, -1)
    status = torch.where(
        valid,
        STATUS_COMPLETED,
        torch.where(failed, STATUS_ERROR, 0),
    )
    error_code = torch.where(failed, ERROR_INVALID_ADMISSION, 0)
    ver_width = torch.where(valid, 1, 0)

    frame_words = torch.stack(
        (
            gen,
            seq,
            consumed,
            zeros,
            neg_one,
            status,
            error_code,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            neg_one,
            zeros,
            zeros,
            ver_width,
            neg_one,
        ),
        dim=-1,
    )
    frame_sel = frame_index.reshape(1).clamp(min=0, max=COMPLETION_FRAMES - 1).to(torch.int64)
    completion_records.index_copy_(0, frame_sel, frame_words.unsqueeze(0))
    return completion_records


@dataclass(frozen=True)
class EncodeIOBuffers:
    """Registered Helios host-upload, frame-telemetry, and SCORE_F32 readback buffers."""

    token_ids: torch.Tensor
    positions: torch.Tensor
    query_lengths: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    frame_index: torch.Tensor
    submission_sequence: torch.Tensor
    completion_records: torch.Tensor
    cu_seqlens: torch.Tensor
    bucket_outputs: dict[int, torch.Tensor]
    request_slots: int

    @classmethod
    def allocate(
        cls,
        *,
        max_packed_tokens: int,
        max_batch: int,
        request_slots: int,
        pad_token_id: int,
        score_dim: int,
        unique_batches: tuple[int, ...] | list[int],
        device: torch.device,
    ) -> EncodeIOBuffers:
        import torch
        from ignition.components.completion import COMPLETION_FRAMES as _CF, VECTOR_TOKENS_FIELD as _VTF

        assert _CF == COMPLETION_FRAMES and _VTF + 1 == COMPLETION_RECORD_WORDS
        bucket_outputs = {
            batch_cap: torch.zeros((batch_cap, score_dim), dtype=torch.float32, device=device)
            for batch_cap in unique_batches
        }
        return cls(
            token_ids=torch.full((max_packed_tokens,), pad_token_id, dtype=torch.int32, device=device),
            positions=torch.zeros((max_packed_tokens,), dtype=torch.int32, device=device),
            query_lengths=torch.zeros((request_slots,), dtype=torch.int32, device=device),
            row_generations=torch.zeros((request_slots,), dtype=torch.int64, device=device),
            live_rows=torch.zeros((1,), dtype=torch.int32, device=device),
            frame_index=torch.zeros((1,), dtype=torch.int32, device=device),
            submission_sequence=torch.zeros((1,), dtype=torch.int64, device=device),
            completion_records=torch.zeros(
                (COMPLETION_FRAMES, request_slots, COMPLETION_RECORD_WORDS),
                dtype=torch.int64,
                device=device,
            ),
            cu_seqlens=torch.zeros((max_batch + 1,), dtype=torch.int32, device=device),
            bucket_outputs=bucket_outputs,
            request_slots=request_slots,
        )

    def execution_buffers(self) -> dict[str, torch.Tensor]:
        buffers: dict[str, torch.Tensor] = {
            "frame_index": self.frame_index,
            "submission_sequence": self.submission_sequence,
            "completion_records": self.completion_records,
            "live_rows": self.live_rows,
            "row_generations": self.row_generations,
            "query_lengths": self.query_lengths,
            "token_ids": self.token_ids,
            "positions": self.positions,
        }
        for batch_cap, tensor in sorted(self.bucket_outputs.items()):
            buffers[f"scores_b{batch_cap}"] = tensor
        return buffers

    def completion_zero_tensors(self) -> list[torch.Tensor]:
        """Return frame completion tensors that should start zeroed when a core loads."""
        return [self.completion_records]

    def all_tensors(self) -> list[torch.Tensor]:
        return [
            self.token_ids,
            self.positions,
            self.query_lengths,
            self.row_generations,
            self.live_rows,
            self.frame_index,
            self.submission_sequence,
            self.completion_records,
            self.cu_seqlens,
            *self.bucket_outputs.values(),
        ]
