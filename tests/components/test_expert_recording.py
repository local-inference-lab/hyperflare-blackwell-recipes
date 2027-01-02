# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Counting rules, attachment and output file of the routed expert use recorder."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from hyperflare_recipes.components.expert_recording import ExpertUseRecorder, RecordingRouter


def _recorder(tmp_path, layers=2, experts=6):
    return ExpertUseRecorder(tmp_path / "counts.safetensors", layers=layers, experts=experts, device="cpu")


def test_a_step_counts_each_valid_expert_once(tmp_path):
    recorder = _recorder(tmp_path)
    ids = torch.tensor([[0, 1], [1, 3], [5, 4]], dtype=torch.int32)
    recorder.record(0, ids, torch.tensor([2]))  # The third row is padding.
    recorder.record(0, ids, torch.tensor([1]))
    recorder.record(1, torch.tensor([[-1, 2], [6, 2]], dtype=torch.int32))  # -1 and 6 aren't experts.
    recorder.record(1, ids, torch.tensor([0]))
    assert recorder.counts.tolist() == [[2, 2, 0, 1, 0, 0], [0, 0, 1, 0, 0, 0]]
    recorder.reset()
    assert not recorder.counts.any()


def test_attached_layers_keep_routing_and_report_their_layer(tmp_path):
    calls = []

    class Router:
        plan = "plan"

        def __call__(self, logits, *, image_mask=None, num_valid_tokens=None):
            calls.append((image_mask, num_valid_tokens))
            return SimpleNamespace(ids=logits.topk(2).indices.to(torch.int32), weights=None)

    recorder = _recorder(tmp_path)
    layers = [SimpleNamespace(router=Router(), persistent_decode=None) for _ in range(2)]
    recorder.attach(layers)
    recorder.attach(layers)  # Draft widths share prepared layers.
    assert all(isinstance(layer.router, RecordingRouter) for layer in layers)
    assert isinstance(layers[0].router._router, Router) and layers[0].router.plan == "plan"
    live = torch.tensor([1])
    routes = layers[1].router(torch.tensor([[0.0, 9, 8, 0, 0, 0], [7.0, 0, 0, 0, 0, 7]]),
                              image_mask=None, num_valid_tokens=live)
    assert routes.ids[0].tolist() == [1, 2]
    assert calls == [(None, live)]
    assert recorder.counts.tolist() == [[0] * 6, [0, 1, 1, 0, 0, 0]]


def test_attach_rejects_layers_it_cannot_observe(tmp_path):
    recorder = _recorder(tmp_path)
    good = SimpleNamespace(router=object(), persistent_decode=None)
    with pytest.raises(ValueError, match="expected 2"):
        recorder.attach([good])
    for bad in (SimpleNamespace(router=object(), persistent_decode=object()),
                SimpleNamespace(router=None, persistent_decode=None)):
        with pytest.raises(ValueError, match="separate router"):
            recorder.attach([bad, bad])


def test_close_writes_the_counts_once(tmp_path):
    recorder = _recorder(tmp_path)
    recorder.record(1, torch.tensor([[4, 2]]))
    recorder.close()
    recorder.close()
    counts = load_file(recorder.path)["expert_counts"]
    assert counts.dtype == torch.int64 and counts.tolist() == [[0] * 6, [0, 0, 1, 0, 1, 0]]


def test_close_warns_without_failing_shutdown(tmp_path):
    recorder = _recorder(tmp_path)
    with pytest.warns(UserWarning, match="no expert use"):
        recorder.close()
    assert not recorder.path.exists()
    recorder = ExpertUseRecorder(tmp_path / "missing" / "counts.safetensors", layers=1, experts=4, device="cpu")
    recorder.record(0, torch.tensor([[1, 2]]))
    with pytest.warns(UserWarning, match="could not write"):
        recorder.close()
