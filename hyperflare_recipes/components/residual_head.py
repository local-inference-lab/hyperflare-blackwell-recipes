# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lossless BF16 vocabulary storage paired with an NVFP4 proposal head."""

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import math
from pathlib import Path

import torch
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

WIDTH = 5120
VOCAB = 129280
GROUP = 32
ESCAPE = 240
CAPACITY = 240
STRIDE = WIDTH + WIDTH // GROUP + 2 * CAPACITY


@cache
def _build(major, minor):
    from torch.utils.cpp_extension import load

    if (major, minor) not in ((12, 0), (12, 1)):
        raise ValueError("residual vocabulary projection requires SM120 or SM121")
    arch = f"{major}{minor}a"
    source = Path(__file__).parent / "csrc" / "residual_head.cu"
    digest = sha256(source.read_bytes()).hexdigest()[:16]
    return load(
        name=f"flare_residual_head_{arch}_{digest}",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
    )


def _predictors(gain):
    """Find the BF16 word at the low edge of each NVFP4 magnitude bin."""
    from .vocabulary import _E2M1_BOUNDS

    device = gain.device
    scales = torch.arange(128, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    scale = scales.float().nan_to_num() * gain.reshape(())
    edges = torch.tensor((_E2M1_BOUNDS[0], *_E2M1_BOUNDS), device=device, dtype=torch.float32)
    words = (scale[:, None] * edges).bfloat16().view(torch.int16).int()
    # Zero has no positive lower edge. Cover its largest magnitudes and
    # put smaller values in the exception list. Leave a rounding guard
    # below every other bin and room for a byte add in either half-word.
    words[:, 0] -= ESCAPE - 1
    words[:, 1:] -= 1
    return words.clamp_(0, 0x7F00).short()


def _encode_rows(target, codes, scales, predictors):
    """Encode complete rows and report overflow before publishing any weight."""
    rows = target.shape[0]
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(rows, -1, 16)
    base = predictors[(scales & 127).int().unsqueeze(-1), (nibbles & 7).int()]
    words = target.view(torch.int16)
    delta = (words & 0x7FFF) - base.view_as(words)
    escape = (delta < 0) | (delta >= ESCAPE) | ((words < 0) != (nibbles.view_as(words) >= 8))
    ranks = escape.view(rows, -1, GROUP).cumsum(-1, dtype=torch.int32)
    counts = ranks[:, :, -1]
    end = counts.cumsum(-1, dtype=torch.int32)
    overflow = (counts.amax(1) > 256 - ESCAPE) | (end[:, -1] > CAPACITY)
    starts = end - counts
    # An escape byte directly addresses a word relative to its group's
    # start. The decoder never needs to scan earlier values in the group.
    stored = torch.where(escape, ESCAPE - 1 + ranks.view_as(words), delta)
    # Find the first column reaching each exception number. Unused entries
    # have a fixed zero value and no two columns write the same destination.
    ordinal = (ranks + starts.unsqueeze(-1)).view_as(words)
    slots = torch.arange(1, CAPACITY + 1, dtype=torch.int32, device=words.device)
    columns = torch.searchsorted(ordinal, slots.expand(rows, -1).contiguous())
    exceptions = words.gather(1, columns.clamp_max(WIDTH - 1)).masked_fill_(columns == WIDTH, 0)
    packed = torch.cat((stored.byte(), starts.byte(), exceptions.view(torch.uint8)), 1)
    return packed, overflow


def _aligned(tensor, alignment):
    return tensor.is_contiguous() and tensor.storage_offset() * tensor.element_size() % alignment == 0


def _scales(draft):
    return draft.scale_mma.permute(5, 2, 4, 0, 1, 3).view(torch.uint8)


def _encode(target, draft):
    """Encode whole 128-row scale tiles with bounded conversion scratch."""
    rows = target.shape[0]
    predictors = _predictors(draft.global_scale)
    residual = target.new_empty((rows, STRIDE), dtype=torch.uint8)
    overflow = target.new_empty((rows,), dtype=torch.bool)
    scales = _scales(draft)[0]
    for start in range(0, rows, 512):
        end = min(start + 512, rows)
        block = scales[start // 128:end // 128].permute(0, 3, 2, 1, 4)
        residual[start:end], overflow[start:end] = _encode_rows(
            target[start:end], draft.values[start:end], block.reshape(end - start, -1), predictors,
        )
    # The projection indexes the low and high bytes independently.
    table = predictors.view(torch.uint8).view(128, 8, 2).transpose(1, 2).contiguous().view(128, 16)
    return residual, table, overflow


def _matches(draft, device):
    from b12x.gemm.blockscaled import NVFP4LinearWeight

    if not isinstance(draft, NVFP4LinearWeight) or draft.global_scale_kind != "multiplier":
        return False
    gain = draft.global_scale
    return (
        draft.in_features == WIDTH and draft.out_features == VOCAB
        and draft.values.shape == (VOCAB, WIDTH // 2) and draft.values.dtype == torch.uint8
        and draft.scale_mma.shape == (32, 4, VOCAB // 128, 4, WIDTH // 64, 1)
        and draft.scale_mma.dtype == torch.float8_e4m3fn
        and isinstance(gain, torch.Tensor) and gain.numel() == 1 and gain.dtype == torch.float32
        and all(tensor.device == device for tensor in (draft.values, draft.scale_mma, gain))
        and _aligned(draft.values, 16) and _aligned(_scales(draft), 4)
    )


# The DSpark weight group owns the shared codes, scales and gain.
@weight_container(("residual", "predictors"))
@dataclass(frozen=True)
class ResidualHead:
    residual: torch.Tensor
    predictors: torch.Tensor
    draft: object
    in_features = WIDTH
    out_features = VOCAB

    def __post_init__(self):
        r, p = self.residual, self.predictors
        if (not _matches(self.draft, r.device) or r.shape != (VOCAB, STRIDE)
                or r.dtype != torch.uint8 or not _aligned(r, 16)
                or p.shape != (128, 16) or p.dtype != torch.uint8
                or p.device != r.device or not _aligned(p, 16)):
            raise ValueError("invalid BF16 vocabulary residuals, predictors or NVFP4 draft storage")

    def operands(self):
        return self.residual, self.draft.values, _scales(self.draft), self.predictors


@torch.no_grad()
def pack_head(target, draft):
    """Return a checked residual or None if the exception storage overflows."""
    if (not target.is_cuda or not _matches(draft, target.device)
            or target.shape != (VOCAB, WIDTH) or target.dtype != torch.bfloat16
            or not _aligned(target, 4)):
        raise ValueError("vocabulary packing requires aligned BF16 weights and a matching NVFP4 draft on one GPU")
    with torch.cuda.device(target.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("vocabulary packing must finish before capture")
        gain = draft.global_scale.item()
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("NVFP4 draft gain must be finite and positive")
        residual, table, overflow = _encode(target, draft)
        if overflow.any().item():
            return None
        head = ResidualHead(residual, table, draft)
        module = _build(*torch.cuda.get_device_capability(target.device))
        module.check(target, *head.operands(), overflow)
        if overflow.any().item():
            raise RuntimeError("residual projection did not reconstruct every BF16 vocabulary weight")
        return head


def persist_head(target, draft):
    """Persist one target representation after lossless conversion."""
    packed = pack_head(target, draft)
    if packed is None:
        return persistent_copy(target)
    return ResidualHead(persistent_copy(packed.residual), persistent_copy(packed.predictors), draft)


@torch.library.custom_op("flare::residual_logits", mutates_args=("out",), device_types="cuda")
def _residual_logits(source: torch.Tensor, residual: torch.Tensor, codes: torch.Tensor,
                     scales: torch.Tensor, predictors: torch.Tensor, out: torch.Tensor) -> None:
    module = _build(*torch.cuda.get_device_capability(source.device))
    module.project(source, residual, codes, scales, predictors, out)


@_residual_logits.register_fake
def _residual_logits_fake(source, residual, codes, scales, predictors, out):
    return None


class ResidualProjection:
    """Project aligned BF16 rows directly into the requested logits buffer."""

    def __init__(self, source, weight, output, *, session, name):
        if (source.ndim != 2 or source.shape[1] != WIDTH or not source.shape[0]
                or source.dtype != torch.bfloat16 or source.stride(1) != 1
                or source.stride(0) < WIDTH or source.stride(0) % 8 or source.storage_offset() % 8
                or source.device != weight.residual.device):
            raise ValueError(f"{name} requires aligned BF16 input rows of width {WIDTH}")
        if (output.shape != (source.shape[0], VOCAB) or not output.is_contiguous()
                or output.dtype not in (torch.float32, torch.bfloat16) or output.device != source.device):
            raise ValueError(f"{name} requires contiguous FP32 or BF16 vocabulary logits")
        self.args = weight.operands()
        for tensor in self.args:
            record_numeric_tensor(tensor)
        self.output = output
        self.dtype = output.dtype

    def functional(self, *, session):
        self.output = None
        return self

    def __call__(self, source):
        out = self.output
        if out is None:
            out = torch.empty((source.shape[0], VOCAB), device=source.device, dtype=self.dtype)
        _residual_logits(source, *self.args, out)
        return out
