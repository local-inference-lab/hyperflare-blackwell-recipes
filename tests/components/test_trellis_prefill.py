# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""One disposable workspace across serialized TP1 encoder replays."""

import pickle

import pytest
import torch

from hyperflare_recipes.components.trellis_prefill import EncoderWorkspace, HIDDEN, layout
from ignition.preparation.tensor_metadata import NumericStorage


@pytest.mark.parametrize("capacity", [32768, 65536, 131072])
def test_encoder_budget_and_worker_views(capacity):
    workspace = pickle.loads(pickle.dumps(EncoderWorkspace(capacity, "meta")))
    if capacity == 32768:
        assert sum(t.nbytes for t in workspace.buffers) == 7040 << 20
    for rows in (capacity, 32768, 8192):
        views = workspace.views(rows)
        assert tuple(t.nbytes for t in views) == layout(rows)
        assert all(t.is_contiguous() and t.storage_offset() == 0 for t in views)
        assert views[0].shape == (rows, 4, HIDDEN)
        assert views[1].shape == views[2].shape == (rows, HIDDEN)
    for rows in (-1, 0, capacity + 1):
        with pytest.raises(ValueError, match="capacity"):
            workspace.views(rows)


def test_partial_encoder_replay_preserves_inactive_rows():
    with NumericStorage() as numeric:
        workspace = EncoderWorkspace(8, "cpu")
    full = workspace.views(8)
    spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in full)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert sum(end - start for start, end in numeric.ranges()) == sum(layout(8))
    for index, tensor in enumerate(full):
        tensor[-1].fill_(index + 10)
    for index, tensor in enumerate(workspace.views(4)):
        assert tensor.data_ptr() == full[index].data_ptr()
        tensor[0].fill_(index + 1)
        tensor[-1].fill_(index + 2)
    for index, tensor in enumerate(workspace.views(8)):
        assert torch.all(tensor[0] == index + 1)
        assert torch.all(tensor[-1] == index + 10)
