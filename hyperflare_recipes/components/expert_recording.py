# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Count how often each routed expert is used while a prepared model runs diagnostically."""

from __future__ import annotations

from pathlib import Path
import warnings

import torch
from ignition.preparation.persistent import persistent_zeros


class ExpertUseRecorder:
    """Count the steps that request each expert, and write the counts when the model closes.

    The counts stay on the model's device, so captured graphs update them on every replay. A step
    adds at most one to an expert's count, however many of its rows select that expert.
    """

    def __init__(self, path, *, layers: int, experts: int, device):
        self.path = Path(path)
        self.counts = persistent_zeros((layers, experts), dtype=torch.int64, device=device)

    def record(self, layer: int, ids: torch.Tensor, valid_rows: torch.Tensor | None = None) -> None:
        """Count one step's routed IDs, shaped ``[rows, top_k]``, skipping unused rows and invalid IDs."""
        experts = self.counts.shape[1]
        valid = (ids >= 0) & (ids < experts)
        if valid_rows is not None:
            valid = valid & (torch.arange(ids.shape[0], device=ids.device) < valid_rows).unsqueeze(1)
        # Everything invalid lands in one extra entry, which keeps the shapes fixed for graph capture.
        used = torch.zeros(experts + 1, dtype=torch.int64, device=ids.device)
        used.index_fill_(0, torch.where(valid, ids, experts).flatten().long(), 1)
        self.counts[layer].add_(used[:experts])

    def attach(self, layers) -> None:
        """Record the routes of each prepared layer. Layers that are already recorded are left alone."""
        layers = tuple(layers)
        if len(layers) != self.counts.shape[0]:
            raise ValueError(f"expected {self.counts.shape[0]} routed layers, got {len(layers)}")
        for index, layer in enumerate(layers):
            if getattr(layer, "persistent_decode", None) is not None or layer.router is None:
                raise ValueError("expert use can be recorded only for layers with a separate router")
            if not isinstance(layer.router, RecordingRouter):
                layer.router = RecordingRouter(layer.router, self, index)

    def reset(self) -> None:
        """Drop the counts that preparation added."""
        self.counts.zero_()

    def close(self) -> None:
        """Write the counts once, as the int64 ``expert_counts`` tensor of a safetensors file."""
        from safetensors import SafetensorError
        from safetensors.torch import save_file

        if self.counts is None:
            return
        counts, self.counts = self.counts.cpu(), None
        if not bool(counts.any()):
            warnings.warn(f"no expert use was recorded, so {self.path} was not written", stacklevel=2)
            return
        try:
            save_file({"expert_counts": counts}, self.path)
        except (OSError, SafetensorError) as error:
            # The model still has storage to release after this.
            warnings.warn(f"could not write {self.path}: {error}", stacklevel=2)


class RecordingRouter:
    """A prepared router that also reports its routes to an :class:`ExpertUseRecorder`."""

    def __init__(self, router, recorder: ExpertUseRecorder, layer: int):
        self._router, self._recorder, self._layer = router, recorder, layer

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._router, name)

    def __call__(self, logits, *, num_valid_tokens=None, **options):
        routes = self._router(logits, num_valid_tokens=num_valid_tokens, **options)
        self._recorder.record(self._layer, routes.ids, num_valid_tokens)
        return routes
