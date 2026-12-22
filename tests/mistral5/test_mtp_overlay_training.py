# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for ``scripts/train_mistral5_mtp_overlay.py``."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from ignition.preparation import tuning
import pytest
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.mistral5 import decoder, reference
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.recipe import _overlay_has_global_kv_tap
from hyperflare_recipes.recipes.mistral5.weights import (
    Mistral5WeightLoader,
    Mistral5Weights,
    inspect_mistral5_checkpoint,
    mxfp8_scale_exponents,
)
from tests.mistral5.test_localspark import _canonical_mistral5_config_dict

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "train_mistral5_mtp_overlay.py"
_SPEC = importlib.util.spec_from_file_location("train_mistral5_mtp_overlay", _SCRIPT)
overlay = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(overlay)


def test_walk_rounds_starts_behind_each_rejection_and_stops_at_segment_ends_cpu() -> None:
    # Row 0 accepts both drafts (3 tokens), row 3 accepts none, row 4 accepts one but only one row is left.
    correct = torch.tensor([[1, 1], [0, 0], [1, 1], [0, 1], [1, 0], [1, 1], [0, 0]], dtype=torch.bool)
    visited, rounds, tokens = overlay.walk_rounds(correct, [5, 2])
    assert visited.tolist() == [True, False, False, True, True, True, False]
    assert (rounds, tokens) == (4, 7)


def test_acceptance_probability_reproduces_speculative_sampling_cpu() -> None:
    """Weighted by the emitted token, the acceptance equals the overlap of both distributions."""
    torch.manual_seed(2)
    target, draft = torch.randn(1, 9).expand(9, 9), torch.randn(1, 9).expand(9, 9)
    tokens = torch.arange(9)
    chance = overlay.acceptance_probability(target, draft, tokens, 0.7)
    p, q = ((logits[0] / 0.7).softmax(-1) for logits in (target, draft))
    torch.testing.assert_close((p * chance).sum(), torch.minimum(p, q).sum())
    # Greedy serving keeps a draft only when both argmax tokens agree; positions behind the end never count.
    same = overlay.acceptance_probability(target, target, tokens, 0.0)
    assert same.nonzero()[:, 0].tolist() == [int(target[0].argmax())]
    assert overlay.acceptance_probability(target, target, torch.full((9,), -1), 1.0).eq(0).all()


def test_fake_quantize_matches_the_saved_weight_and_scale_pair_cpu() -> None:
    torch.manual_seed(0)
    weight = (torch.randn(6, 96) * torch.logspace(-6, 2, 6)[:, None]).to(torch.bfloat16)
    weight[2, 32:64] = 0
    scale = overlay.block_scales(weight.float())
    assert torch.equal(torch.exp2(torch.log2(scale).round()), scale)
    assert (weight.float().view(6, 3, 32).abs().amax(-1) <= scale * overlay.FP8_E4M3_MAX).all()
    trained = weight.float().requires_grad_()
    rounded = overlay.fake_quantize(trained)
    assert torch.equal(rounded.detach(), reference.dequantize_mxfp8_weight_ref(weight, scale))
    rounded.sum().backward()
    assert torch.equal(trained.grad, torch.ones_like(trained))


@pytest.mark.parametrize("rows", [3, 90])
def test_padded_expert_batches_match_one_expert_at_a_time_cpu(rows: int) -> None:
    """90 rows put more than one tier of tokens on expert 0, so the second batch runs."""
    torch.manual_seed(1)
    experts, top, latent_dim, hidden = 7, 3, 32, 64
    layer = object.__new__(overlay.DraftLayer)
    layer.device, layer.reference = torch.device("cpu"), reference
    layer.moe = SimpleNamespace(num_experts=experts)
    layer.config = SimpleNamespace(squared_relu_tanh_clamp_scale=10.0)
    layer.w1 = torch.randn(experts, hidden, latent_dim, dtype=torch.bfloat16)
    layer.w2 = torch.randn(experts, latent_dim, hidden, dtype=torch.bfloat16) * 0.1
    latent = torch.randn(rows, latent_dim, requires_grad=True)
    other = torch.stack([torch.randperm(experts - 1)[: top - 1] + 1 for _ in range(rows)])
    ids = torch.cat((torch.zeros(rows, 1, dtype=torch.long), other), 1)
    scores = torch.rand(rows, top)

    result = layer._experts(latent, ids, scores)
    expected = torch.zeros(rows, latent_dim)
    for row in range(rows):
        for slot in range(top):
            expert = ids[row, slot]
            inner = layer._gate(F.linear(latent[row : row + 1].to(torch.bfloat16), layer.w1[expert]).float())
            value = F.linear(layer._activation(inner).to(torch.bfloat16), layer.w2[expert]).float()
            expected[row] += scores[row, slot] * value[0]
    torch.testing.assert_close(result, expected, rtol=2e-2, atol=2e-2)
    result.sum().backward()
    assert latent.grad.abs().sum(1).gt(0).all()


def test_a_hot_expert_does_not_widen_the_padding_of_the_others_cpu() -> None:
    """One expert with 744 extra tokens beside 63 small ones must not pad all 64 to its width."""
    widths = [1] * 63 + [744]
    sizes = overlay.width_groups(widths)
    assert sizes == [63, 1]
    widths = sorted(torch.randint(1, 745, (300,)).tolist())
    groups = torch.tensor(widths).split(overlay.width_groups(widths))
    assert max(map(len, groups)) <= 64
    assert sum(len(group) * int(group.max()) for group in groups) <= 2 * sum(widths)
    assert overlay.width_groups([]) == []


def test_sequences_without_context_rows_are_skipped_cpu(tmp_path: Path) -> None:
    rows = [([5], [1, 2, 3]), ([5, 6], [1, 2, 3]), ([5, 6], [4]), ([], [1, 2, 3]), (None, [1, 2, 3]), ([7, 8], None)]
    path = tmp_path / "tokens.jsonl"
    path.write_text("\n".join(json.dumps({"prompt": prompt, "output": output}) for prompt, output in rows))
    assert dict(overlay._load_sequences(str(path), 2)) == {(5, 6): [[1, 2, 3]]}


def _tiny_nano_checkpoint(directory: Path) -> Mistral5Config:
    """Write a checkpoint that holds the draft layer, the embedding, and the head at small sizes."""
    raw = _canonical_mistral5_config_dict(
        pattern="M*E",
        dim=64,
        head_dim=128,
        n_heads=2,
        vocab_size=48,
        num_experts=4,
        num_experts_per_tok=2,
        expert_hidden_dim=128,
        expert_latent_dim=64,
    )
    raw["quantization"] = {
        "qscheme_act": "BLOCK",
        "qformat_act": "fp8_e4m3",
        "qdynamic_act": True,
        "qscheme_weight": "BLOCK",
        "qformat_weight": "fp8_e4m3",
        "use_ue8m0_for_qscales": True,
        "block_size_out": 1,
        "block_size_in": 32,
        "quantize_kv_a": False,
        "quantize_attn_projections": True,
        "quantize_indexer_q_projection": True,
    }
    raw["converted"] = {"PackMxfp4RoutedExperts": True}
    (directory / "params.json").write_text(json.dumps(raw), encoding="utf-8")
    config = Mistral5Config.load(directory)
    specs = config.expected_mtp_tensors() | {
        name: ("BF16", (config.vocab_size, config.dim)) for name in ("tok_embeddings.weight", "output.weight")
    }
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
    tensors = {}
    for name, (dtype, shape) in specs.items():
        if name.endswith("scale") or name.endswith("qscale_weight"):
            tensors[name] = torch.full(shape, 2**-8 if dtype == "F32" else 119, dtype=dtypes[dtype])
        elif dtype == "U8":
            tensors[name] = torch.randint(0, 256, shape, dtype=torch.uint8)
        else:
            tensors[name] = (torch.randn(shape) * 0.1 + ("norm" in name)).to(dtypes[dtype])
    save_file(tensors, str(directory / "consolidated.safetensors"))
    index = {"metadata": {}, "weight_map": dict.fromkeys(tensors, "consolidated.safetensors")}
    (directory / "consolidated.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return config


class _CpuTorch:
    """``torch`` with every device request answered by the CPU, because ``capture`` names a GPU."""

    def __getattr__(self, name: str):
        return getattr(torch, name)

    @staticmethod
    def device(*_) -> torch.device:
        return torch.device("cpu")


class _RecurrentDecoder:
    """Model the state contract of the GDP layers with exact integer sums.

    As in ``PreparedGDP``, the convolution history comes from ``state_slot_ids`` and the
    recurrent state from ``initial_state_indices``. Hidden column 0 is the sum over the
    convolution window, column 1 the sum over the sequence.
    """

    def __init__(self, weights, pool, metadata, **_):
        self.metadata, self.width = metadata, pool.config.dim
        self.state = pool.gdp_states()[0]
        self.history = pool.config.gdp.conv_kernel_size - 1

    def __call__(self):
        gdp = self.metadata.gdp
        slot, count = int(gdp.state_slot_ids[0]), int(gdp.num_tokens[0])
        history = [0.0] * self.history
        if not gdp.state_is_fresh[0]:
            history = self.state.conv_state[slot, 0, : self.history].tolist()
        recurrent = self.state.recurrent_state.flatten(1)
        total = float(recurrent[int(gdp.initial_state_indices[0]), 0])
        hidden = torch.zeros(self.metadata.token_ids.numel(), self.width, dtype=torch.bfloat16)
        for row, token in enumerate(self.metadata.token_ids[:count].tolist()):
            total += token
            hidden[row, 0], hidden[row, 1] = sum(history) + token, total
            history = [*history[1:], float(token)]
        self.state.conv_state[slot, 0, : self.history] = torch.tensor(history, dtype=self.state.conv_state.dtype)
        recurrent[int(gdp.final_state_indices[0]), 0] = total
        return None, hidden


def test_capture_continues_every_output_from_the_prompt_state_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every output reads the prompt end as its history, and a second run adds only missing outputs."""
    torch.manual_seed(4)
    config = _tiny_nano_checkpoint(tmp_path)
    ends = load_file(str(tmp_path / "consolidated.safetensors"))
    session = MagicMock()
    session.__enter__.return_value = session
    monkeypatch.setattr(overlay, "torch", _CpuTorch())
    monkeypatch.setattr(tuning, "RecordedPreparationSession", lambda **_: session)
    monkeypatch.setattr(decoder, "PreparedMistral5Decoder", _RecurrentDecoder)
    monkeypatch.setattr(decoder.DecoderWorkspaces, "create", lambda *_, **__: MagicMock())
    monkeypatch.setattr(
        Mistral5Weights, "load", lambda *_, **__: SimpleNamespace(embedding=ends["tok_embeddings.weight"])
    )
    tokens, output = tmp_path / "tokens.jsonl", tmp_path / "capture"
    args = SimpleNamespace(
        checkpoint=str(tmp_path), tokens=str(tokens), output=str(output), chunk=4, pages=4, min_output=2, held_out_every=16
    )

    def run(rows: list[tuple[list[int], list[int]]]) -> dict[tuple[int, ...], list[list[int]]]:
        tokens.write_text("\n".join(json.dumps({"prompt": prompt, "output": out}) for prompt, out in rows))
        overlay.capture(args)
        found = {}
        for path in output.glob("*.pt"):
            record = torch.load(path, weights_only=True)
            for sequence in record["sequences"]:
                # The first stored state belongs to the last prompt token.
                ids, hidden = sequence["tokens"].tolist(), sequence["hidden"].float()
                prompt = next(p for p, o in rows if o == ids and len(p) == len(record["key"]) + 1)
                stream = prompt + ids
                ends_at = range(len(prompt), len(stream) + 1)
                window = [sum(stream[max(0, end - config.gdp.conv_kernel_size) : end]) for end in ends_at]
                assert hidden[:, 0].tolist() == window
                assert hidden[:, 1].tolist() == [sum(stream[:end]) for end in ends_at]
                found.setdefault(tuple(prompt), []).append(ids)
        return found

    first = [([1, 2, 3, 4, 5], [6, 7, 8, 9, 1]), ([1, 2, 3, 4, 5], [2, 3])]
    assert run(first) == {(1, 2, 3, 4, 5): [[6, 7, 8, 9, 1], [2, 3]]}
    # An added prompt in front shifts every position, and the known prompt has one more output.
    rows = [([9, 8, 7], [5, 4, 3]), *first, ([1, 2, 3, 4, 5], [8, 8, 8])]
    assert run(rows) == {(9, 8, 7): [[5, 4, 3]], (1, 2, 3, 4, 5): [[6, 7, 8, 9, 1], [2, 3], [8, 8, 8]]}


@pytest.mark.parametrize("topk", [2048, 4])
def test_first_draft_matches_the_reference_layer_cpu(tmp_path: Path, topk: int) -> None:
    """The differentiable layer and ``reference.mtp_layer_ref`` agree, also when the indexer selects rows."""
    torch.manual_seed(5)
    config = _tiny_nano_checkpoint(tmp_path)
    layer = overlay.DraftLayer(str(tmp_path), None, torch.device("cpu"))
    layer.dsa = dsa = dataclasses.replace(config.mtp.dsa or config.dsa, topk=topk)
    # The trainer reads unrounded draft key and value rows, so the reference must not round them either.
    assert not dsa.fp8_kv_cache
    config = dataclasses.replace(config, mtp=dataclasses.replace(config.mtp, dsa=dsa))
    rows = 12
    tokens = torch.randint(0, config.vocab_size, (rows,))
    hidden = torch.randn(rows, config.dim, dtype=torch.bfloat16)
    raw = reference.load_raw_checkpoint_prefix(str(tmp_path), "mtp_", device=layer.device, strip_prefix=False)
    expected, _ = reference.mtp_layer_ref(layer.embedding[tokens], hidden, raw, config)

    empty = torch.zeros(rows, dtype=torch.long)
    with torch.no_grad():
        blank = [torch.zeros(rows, width) for width in (config.head_dim, config.head_dim, dsa.head_dim)]
        _, [own] = layer.step(tokens, hidden, [(rows, *blank, empty)], [], layer.weights())
        result, _ = layer.step(tokens, hidden, [(rows, *own, torch.arange(rows))], [], layer.weights())
    assert F.cosine_similarity(result, expected.float()).min() > 0.999
    torch.testing.assert_close(result.norm(dim=-1), expected.float().norm(dim=-1), rtol=2e-2, atol=0)


def test_trained_overlay_passes_the_overlay_loader_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Roll out, take one optimizer step, save, and read the file through the ``--mtp-overlay`` loader."""
    torch.manual_seed(3)
    config = _tiny_nano_checkpoint(tmp_path)
    device = torch.device("cpu")
    layer = overlay.DraftLayer(str(tmp_path), None, device)
    dsa = config.mtp.dsa or config.dsa

    def rows(count: int) -> dict[str, torch.Tensor]:
        widths = {"key": config.head_dim, "value": config.head_dim, "index": dsa.head_dim}
        return {name: torch.randn(count, width, dtype=torch.bfloat16) for name, width in widths.items()}

    sequence = rows(6) | {
        "tokens": torch.randint(0, config.vocab_size, (6,)),
        "hidden": torch.randn(7, config.dim, dtype=torch.bfloat16),
    }
    steps = layer.rollout([(rows(3), sequence, 0, 5)], layer.weights(), 2)
    # Step j predicts token i + j + 1; the last start row has no second label.
    assert [tokens.tolist() for _, tokens, _ in steps] == [
        sequence["tokens"][1:6].tolist(),
        [*sequence["tokens"][2:6].tolist(), -1],
    ]
    accepted = overlay._accepted(layer, steps, 1.0, torch.Generator().manual_seed(0))
    assert accepted.shape == (5, 2) and not accepted[-1, 1]
    sum(logits.log_softmax(-1)[:, 0].sum() for logits, _, _ in steps).backward()
    assert all(parameter.grad is not None for parameter in layer.parameters.values())
    torch.optim.AdamW(layer.parameters.values(), lr=1e-2).step()

    path = tmp_path / "overlay.safetensors"
    layer.save(str(path))
    assert not _overlay_has_global_kv_tap(path)

    # The base class opens the checkpoint on a GPU. The overlay checks behind it run on the CPU.
    base = load_file(str(tmp_path / "consolidated.safetensors"))
    monkeypatch.setattr(DirectWeightLoader, "__enter__", lambda self: setattr(self, "_sources", dict(base)))
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda self, *_: None)
    manifest = inspect_mistral5_checkpoint(tmp_path)
    with Mistral5WeightLoader(manifest, "cuda", mtp_overlay=path) as loader:
        assert set(overlay.TRAINED) <= loader._overlay_keys
        scales = {name for name in loader._overlay_keys if name.endswith(".qscale_weight")}
        assert scales == {f"{overlay.LAYER}{name}.qscale_weight" for name in overlay.QUANTIZED}
        for name in scales:
            mxfp8_scale_exponents(loader._sources[name], validate=True)

    stale = load_file(str(path))
    del stale[f"{overlay.LAYER}attention.wq.qscale_weight"]
    save_file(stale, str(path))
    with pytest.raises(ValueError, match="without matching"), Mistral5WeightLoader(manifest, "cuda", mtp_overlay=path):
        pass


def test_other_draft_layers_are_rejected_before_loading_cpu() -> None:
    config = SimpleNamespace(expected_mtp_tensors=dict, mtp=None)
    with pytest.raises(ValueError, match="NemoChonk Nano"):
        overlay.check_draft_layer(config)
