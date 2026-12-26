# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
# Layout checks and the Recipes projection.

"""Restore every BF16 vocabulary weight from an immutable NVFP4 draft and residual."""

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import math
from pathlib import Path

import torch
from ignition.preparation.rebuild_manifest import weight_container


VOCAB = 129280
WIDTH = 5120
STRIDE = 5760
CAPACITY = 160


@cache
def _build(major, minor):
    from torch.utils.cpp_extension import load

    if (major, minor) not in ((12, 0), (12, 1)):
        raise ValueError("paired vocabulary projection requires SM120 or SM121")
    arch = f"{major}{minor}a"
    source = Path(__file__).parent / "csrc/residual_head.cu"
    digest = sha256(source.read_bytes()).hexdigest()[:16]
    load(
        name=f"flare_residual_head_{arch}_{digest}",
        sources=[str(source)],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        is_python_module=False,
    )

    @torch.library.register_fake("flare::residual_logits")
    def meta(source, stored, codes, scales, gain, out, ticket=None):
        return None


def _scales(draft):
    # Undo the MMA view, leaving the physical 128-row tiles intact.
    return draft.scale_mma.permute(5, 2, 4, 0, 1, 3).view(torch.uint8)


def _matches(draft, device):
    from b12x.gemm.blockscaled import NVFP4LinearWeight

    if (not isinstance(draft, NVFP4LinearWeight) or draft.global_scale_kind != "multiplier"
            or draft.out_features not in (VOCAB, VOCAB // 2) or draft.in_features != WIDTH
            or draft.values.shape != (draft.out_features, WIDTH // 2) or draft.values.dtype != torch.uint8
            or draft.scale_mma.shape != (32, 4, draft.out_features // 128, 4, WIDTH // 64, 1)
            or draft.scale_mma.dtype != torch.float8_e4m3fn):
        return False
    gain = draft.global_scale
    return (gain is not None and gain.numel() == 1 and gain.dtype == torch.float32
            and draft.values.storage_offset() % 16 == draft.scale_mma.storage_offset() % 4 == 0
            and all(t.device == device and t.is_contiguous() for t in (gain, draft.values, _scales(draft))))


# Rebuild declares the shared codes, scales and gain once, under the draft.
@weight_container(("residual",))
@dataclass(frozen=True)
class ResidualHead:
    residual: torch.Tensor
    draft: object
    in_features = WIDTH

    @property
    def out_features(self):
        return self.residual.shape[0]

    def __post_init__(self):
        r = self.residual
        if (not _matches(self.draft, r.device) or r.shape != (self.draft.out_features, STRIDE)
                or r.dtype != torch.uint8 or not r.is_contiguous() or r.storage_offset() % 16):
            raise ValueError("invalid BF16 residual or NVFP4 draft storage")


@torch.no_grad()
def pack_head(target, draft):
    """Return None on incompatibility or overflow; a decoding fault aborts export."""
    if (not target.is_cuda or not _matches(draft, target.device) or target.shape != (draft.out_features, WIDTH)
            or target.dtype != torch.bfloat16 or not target.is_contiguous() or target.storage_offset() % 2):
        return None
    arch = torch.cuda.get_device_capability(target.device)
    if arch not in ((12, 0), (12, 1)):
        return None
    with torch.cuda.device(target.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("vocabulary packing must finish before capture")
        gain = draft.global_scale.item()
        if not math.isfinite(gain) or gain < 512 * torch.finfo(torch.float32).tiny:
            return None
        _build(*arch)
        stored, counts = torch.ops.flare.pack_head(target, draft.values, _scales(draft), draft.global_scale)
        if counts.min().item() < 0:
            raise RuntimeError("residual decoding changed a BF16 vocabulary weight")
        if counts.max().item() > CAPACITY:
            return None
        return ResidualHead(stored, draft)


def persist_head(target, draft):
    """Persist exactly one target representation. The draft owns its own storage."""
    from ignition.preparation.persistent import persistent_copy

    packed = pack_head(target, draft)
    if packed is None:
        return persistent_copy(target)
    return ResidualHead(persistent_copy(packed.residual), draft)


class ResidualProjection:
    """Compute logits for every vocabulary row, including the padded tail."""

    def __init__(self, source, weight, output, *, session, name):
        if (source.ndim != 2 or source.shape[1] != WIDTH or not source.shape[0]
                or source.dtype != torch.bfloat16 or source.stride(1) != 1
                or source.stride(0) < WIDTH or source.stride(0) % 8 or source.storage_offset() % 8
                or source.device != weight.residual.device):
            raise ValueError(f"{name} requires aligned BF16 input rows of width {WIDTH}")
        if (output.shape != (source.shape[0], weight.out_features) or not output.is_contiguous()
                or output.dtype not in (torch.float32, torch.bfloat16) or output.device != source.device):
            raise ValueError(f"{name} requires contiguous FP32 or BF16 vocabulary logits")
        draft = weight.draft
        self.args = (weight.residual, draft.values, _scales(draft), draft.global_scale)
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        for tensor in self.args:
            record_numeric_tensor(tensor)
        self.output = output
        self.dtype = output.dtype

    def __setstate__(self, state):
        # Compile workers unpickle the projection without having packed the head themselves.
        # Restored guards carry placeholders for the fields they do not check.
        self.__dict__.update(state)
        args = state.get("args")
        stored = args[0] if isinstance(args, tuple) and args else None
        if isinstance(stored, torch.Tensor) and stored.device.type == "cuda":
            _build(*torch.cuda.get_device_capability(stored.device))

    def functional(self, *, session):
        self.output = None
        return self

    def __call__(self, source):
        out = self.output
        if out is None:
            out = torch.empty((source.shape[0], self.args[0].shape[0]), device=source.device, dtype=self.dtype)
        if self.args[0].shape[0] == VOCAB:
            # Full vocabulary calls each own a ticket, including concurrent graphs.
            ticket = torch.empty((1,), device=source.device, dtype=torch.int32)
            torch.ops.flare.residual_logits(source, *self.args, out, ticket)
        else:
            torch.ops.flare.residual_logits(source, *self.args, out)
        return out
