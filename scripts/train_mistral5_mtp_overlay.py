#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fine-tune the Mistral 5 Nano MTP draft layer into an ``--mtp-overlay`` file.

The checkpoint draft layer is accurate for about three chained drafts and then degrades,
because later drafts read hidden states that the draft layer produced itself. This script
trains the layer on its own rollouts. The target model is frozen, and exact verification
still decides every token, so an overlay changes acceptance and speed, never the output
distribution.

Three steps. ``collect`` appends to its output, and ``capture`` skips outputs it already stored:

1. ``collect`` sends prompts to a running server and stores the prompt and output token ids.
2. ``capture`` replays them through the resident target decoder and stores final hidden
   states and the frozen draft context rows (key, value, DSA index key).
3. ``train`` rolls the draft layer out from every output position and fits the target.

Trained: ``attention.wq``/``wo``, shared expert ``w1``/``w2`` (MXFP8 straight-through),
the router gate, the latent projections, and the norms after the attention input. Frozen:
the input projection, ``attention_norm``, ``wk``, ``wv``, the DSA indexer, and the routed
experts. The draft context rows therefore stay valid, and a step needs no target forward.

Example (one 96 GB GPU, server on another one or stopped between the steps)::

  python scripts/train_mistral5_mtp_overlay.py collect --url http://127.0.0.1:8000 \
    --prompts prompts.jsonl --output tokens.jsonl
  python scripts/train_mistral5_mtp_overlay.py capture --checkpoint CKPT \
    --tokens tokens.jsonl --output capture/
  python scripts/train_mistral5_mtp_overlay.py train --checkpoint CKPT \
    --capture capture/ --output mtp_overlay.safetensors
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import threading
import time
import urllib.request

import torch
import torch.nn.functional as F

FP8_E4M3_MAX = 448.0
LAYER = "mtp_layers.0."
QUANTIZED = ("attention.wq", "attention.wo", "shared_experts.w1", "shared_experts.w2")
DENSE = (
    "gate",
    "routed_expert_down_proj",
    "routed_expert_up_proj",
    "routed_expert_norm",
    "ffn_norm",
    "shortcut_moe_pre_norm",
)
TRAINED = tuple(f"{LAYER}{name}.weight" for name in QUANTIZED + DENSE) + ("mtp_norm.weight",)

# The frozen tensors that turn target hidden states into draft context rows.
CONTEXT = (
    "mtp_norm_e.weight",
    "mtp_norm_h.weight",
    "mtp_linear.weight",
    "mtp_linear.qscale_weight",
    f"{LAYER}attention_norm.weight",
    f"{LAYER}attention.wk.weight",
    f"{LAYER}attention.wk.qscale_weight",
    f"{LAYER}attention.wv.weight",
    f"{LAYER}attention.wv.qscale_weight",
    f"{LAYER}attention.indexer.wk.weight",
    f"{LAYER}attention.indexer.k_norm.weight",
    f"{LAYER}attention.indexer.k_norm.bias",
)


def check_draft_layer(config) -> None:
    """Reject checkpoints without the Nano draft layer before any weight is loaded."""
    expected = config.expected_mtp_tensors()
    frozen = (
        f"{LAYER}router_biases",
        f"{LAYER}experts.0.w1.weight_scale",
        f"{LAYER}attention.indexer.wq_b.qscale_weight",
    )
    missing = [name for name in (*TRAINED, *CONTEXT, *frozen) if name not in expected]
    if config.mtp is not None and (config.mtp.dsa or config.dsa).fp8_kv_cache:
        raise ValueError("the draft layer of the runtime has no FP8 KV cache")
    if config.mtp is not None and not (config.mtp.dsa or config.dsa).fp8_indexer:
        raise ValueError("the DSA indexer of the runtime needs fp8_indexer")
    if config.mtp is None or config.mtp.n_layers != 1 or not config.mtp.shortcut_moe or missing:
        raise ValueError(f"this script supports the NemoChonk Nano shortcut-MoE draft layer only; missing {missing[:3]}")


def _fp8_rows(x: torch.Tensor) -> torch.Tensor:
    """Round to E4M3 with one power-of-two scale per row, as the runtime stores index queries and keys."""
    peak = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / FP8_E4M3_MAX
    scale = torch.exp2(torch.ceil(torch.log2(peak)))
    return (x.float() / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).float() * scale


def index_key(reference, normed: torch.Tensor, tensors, eps: float) -> torch.Tensor:
    """Return the DSA index keys of draft rows after ``attention_norm``."""
    prefix = f"{LAYER}attention.indexer."
    key = F.linear(normed.to(torch.bfloat16), tensors[f"{prefix}wk.weight"])
    key = reference.layer_norm_ref(key, tensors[f"{prefix}k_norm.weight"], tensors[f"{prefix}k_norm.bias"], eps)
    return _fp8_rows(key).to(torch.bfloat16)


def load_tensors(checkpoint: str, names: tuple[str, ...], device: torch.device) -> dict[str, torch.Tensor]:
    """Load the named tensors, each by its exact name."""
    from hyperflare_recipes.recipes.mistral5 import reference

    tensors = {}
    for name in names:
        tensors |= reference.load_raw_checkpoint_prefix(checkpoint, name, device=device, strip_prefix=False)
    return tensors


def prompt_digest(prompt: list[int]) -> str:
    """Identify a prompt by its content, independent of its position in the token file."""
    return hashlib.sha256(json.dumps(prompt).encode()).hexdigest()


def is_held_out(prompt: list[int], every: int = 16) -> bool:
    """Assign a prompt to the held-out set by content, so repeated samples stay together."""
    return int(prompt_digest(prompt)[:16], 16) % every == 0


def walk_rounds(correct: torch.Tensor, lengths: list[int]) -> tuple[torch.Tensor, int, int]:
    """Follow the speculative rounds through consecutive starts.

    ``correct[i, j]`` states whether draft ``j`` of a round that starts at row ``i`` is accepted.
    A round accepts the correct prefix plus one target token, and the next round
    starts right behind it. Averages over all rows overstate acceptance, because rounds start
    more often at hard positions. Returns the visited rows, the round count, and the token count.
    """
    accepted = correct.int().cumprod(1).sum(1).tolist()
    visited = torch.zeros(len(accepted), dtype=torch.bool)
    rounds = tokens = base = 0
    for length in lengths:
        row = 0
        while row < length:
            visited[base + row] = True
            advance = accepted[base + row] + 1
            rounds += 1
            tokens += min(advance, length - row)
            row += advance
        base += length
    return visited, rounds, tokens


def acceptance_probability(target: torch.Tensor, draft: torch.Tensor, tokens: torch.Tensor, temperature: float):
    """Return the probability that exact verification keeps the draft at the token the target emitted.

    ``target`` and ``draft`` are full-vocabulary logits, ``tokens`` the emitted tokens (``-1`` behind
    the end of the sequence). Speculative sampling emits ``x`` through an accepted draft with
    probability ``min(1, q(x) / p(x))``. Near temperature 0 this is argmax agreement.
    """
    temperature = max(temperature, 1e-3)
    index = tokens.clamp_min(0)[:, None]
    p, q = ((logits.float() / temperature).log_softmax(-1).gather(1, index)[:, 0] for logits in (target, draft))
    # A token the target would not emit at this temperature never comes from an accepted draft.
    possible = (tokens >= 0) & (p > math.log(1e-4))
    return torch.where(possible, (q - p).clamp_max(0.0).exp(), 0.0)


def block_scales(weight: torch.Tensor) -> torch.Tensor:
    """Return the smallest power-of-two scale per 32-column block that avoids E4M3 saturation."""
    rows, cols = weight.shape
    peak = weight.reshape(rows, cols // 32, 32).abs().amax(-1) / FP8_E4M3_MAX
    scale = torch.exp2(torch.ceil(torch.log2(peak.clamp_min(torch.finfo(torch.float32).tiny))))
    return torch.where(peak > 0, scale, 1.0)


def fake_quantize(weight: torch.Tensor) -> torch.Tensor:
    """MXFP8 round trip with a straight-through gradient."""
    with torch.no_grad():
        rows, cols = weight.shape
        scale = block_scales(weight)[..., None]
        blocks = (weight.reshape(rows, cols // 32, 32) / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        rounded = (blocks.to(torch.float8_e4m3fn).float() * scale).reshape(rows, cols)
    return weight + (rounded - weight).detach()


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------


def collect(args: argparse.Namespace) -> None:
    """Store token ids for every ``{"messages": [...]}`` line, with optional per-line request fields."""
    requests = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    lock = threading.Lock()
    counts = {"requests": 0, "tokens": 0, "failed": 0}
    with Path(args.output).open("a") as handle:

        def send(request: dict) -> None:
            body = {"model": args.model, "max_tokens": args.max_tokens, **request, "stream": False, "return_token_ids": True}
            call = urllib.request.Request(
                f"{args.url.rstrip('/')}/v1/chat/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(call, timeout=args.timeout) as response:
                    reply = json.load(response)
                choice = reply["choices"][0]
                prompt = reply.get("prompt_token_ids") or choice.get("prompt_token_ids")
                output = choice["token_ids"]
            except (OSError, LookupError, TypeError, ValueError) as exc:
                with lock:
                    counts["failed"] += 1
                print(f"request failed: {type(exc).__name__}", flush=True)
                return
            with lock:
                handle.write(json.dumps({"prompt": prompt, "output": output}) + "\n")
                handle.flush()
                counts["requests"] += 1
                counts["tokens"] += len(output)

        with ThreadPoolExecutor(args.concurrency) as executor:
            list(executor.map(send, requests))
    print(json.dumps(counts))


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------


def _load_sequences(path: str, minimum: int) -> OrderedDict[tuple[int, ...], list[list[int]]]:
    groups: OrderedDict[tuple[int, ...], list[list[int]]] = OrderedDict()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        # A one-token prompt has no draft context rows: row i pairs hidden state i with token i + 1.
        if len(row["prompt"] or ()) >= 2 and len(row["output"] or ()) >= minimum:
            groups.setdefault(tuple(row["prompt"]), []).append(row["output"])
    return groups


def stored_sequences(path: Path) -> list[dict[str, torch.Tensor]]:
    """Return the output sequences that an earlier ``capture`` run stored for a prompt."""
    return torch.load(path, weights_only=True, mmap=True)["sequences"] if path.exists() else []


def missing_outputs(outputs: list[list[int]], stored: list[dict[str, torch.Tensor]]) -> list[list[int]]:
    """Return the outputs without a stored sequence."""
    known = {tuple(sequence["tokens"].tolist()) for sequence in stored}
    return [output for output in outputs if tuple(output) not in known]


@torch.no_grad()
def capture(args: argparse.Namespace) -> None:
    """Replay the token ids through the resident decoder and store the training inputs."""
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5 import reference
    from hyperflare_recipes.recipes.mistral5.decoder import (
        DecoderWorkspaces,
        Mistral5Metadata,
        PreparedMistral5Decoder,
    )
    from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, Mistral5StatePool
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5Weights, inspect_mistral5_checkpoint

    device = torch.device("cuda", 0)
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    groups = _load_sequences(args.tokens, args.min_output)
    manifest = inspect_mistral5_checkpoint(args.checkpoint)
    config = manifest.config
    check_draft_layer(config)
    weights = Mistral5Weights.load(
        manifest, device, shard=TensorParallelShard(0, 1), include_mtp=False, prepare_b12x_moe=True
    )
    chunk, pages = args.chunk, args.pages
    pool = Mistral5StatePool.for_model(config, slots=4, pages=pages, device=device, include_mtp=False)
    metadata = Mistral5Metadata.allocate(chunk, 1, pages, device, shared_page_table=True, logit_rows=1)
    workspaces = DecoderWorkspaces.create(device, stream_overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint=str(Path(args.checkpoint).resolve()),
        workload_schema="mistral5-mtp-overlay-capture-v1",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        # Leaving the session releases every prepared kernel, so the replay stays inside it.
        session.register_scratch(workspaces.main)
        decoder = PreparedMistral5Decoder(
            weights,
            pool,
            metadata,
            mode="prefill",
            session=session,
            workspace=workspaces.main,
            moe_workspace=workspaces.moe,
            stream_overlap=False,
            compute_logits=False,
            name="mtp_overlay.capture",
        )
        session.tune()
        workspaces.release_preparation()
        session.freeze()

        mtp = load_tensors(args.checkpoint, CONTEXT, device)
        attention = f"{LAYER}attention."
        dsa = config.mtp.dsa or config.dsa

        def context_rows(tokens: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
            """Draft key, value, and index key of the positions that hold ``tokens``."""
            joined = torch.cat(
                (
                    reference.rms_norm_ref(weights.embedding[tokens.long()], mtp["mtp_norm_e.weight"], config.norm_eps),
                    reference.rms_norm_ref(hidden, mtp["mtp_norm_h.weight"], config.norm_eps),
                ),
                -1,
            )
            x = reference.mxfp8_linear_ref(joined, mtp["mtp_linear.weight"], mtp["mtp_linear.qscale_weight"])
            x = reference.rms_norm_ref(x, mtp[f"{LAYER}attention_norm.weight"], config.norm_eps)
            key, value = (
                reference.mxfp8_linear_ref(x, mtp[f"{attention}{name}.weight"], mtp[f"{attention}{name}.qscale_weight"])
                for name in ("wk", "wv")
            )
            return key, value, index_key(reference, x, mtp, dsa.norm_eps)

        def forward(tokens: torch.Tensor, start: int, slot: int) -> torch.Tensor:
            """Advance the recurrent and convolution state of ``slot`` over ``tokens``."""
            hidden = []
            for offset in range(0, len(tokens), chunk):
                part = tokens[offset : offset + chunk]
                metadata.populate_single_sequence(
                    part,
                    start_pos=start + offset,
                    state_slot=slot,
                    fresh=start + offset == 0,
                )
                hidden.append(decoder()[1][: len(part)].clone())
            return torch.cat(hidden)

        started, seen, too_long = time.time(), 0, 0
        for number, (prompt, outputs) in enumerate(groups.items()):
            path = destination / f"{prompt_digest(list(prompt))}.pt"
            stored = stored_sequences(path)
            outputs = missing_outputs(outputs, stored)
            if not outputs:
                continue
            if len(prompt) + max(map(len, outputs)) > pages * PAGE_TOKENS - 8:
                too_long += 1
                continue
            tokens = torch.tensor(prompt, dtype=torch.int32, device=device)
            hidden = forward(tokens, 0, 1)
            parts = [
                context_rows(tokens[i + 1 : i + 8193], hidden[i : min(i + 8192, len(prompt) - 1)])
                for i in range(0, len(prompt) - 1, 8192)
            ]
            record = {"held_out": is_held_out(list(prompt), args.held_out_every), "sequences": stored}
            for name, column in zip(("key", "value", "index"), zip(*parts, strict=True), strict=True):
                record[name] = torch.cat(column).cpu()
            for output in outputs:
                ids = torch.tensor(output, dtype=torch.int32, device=device)
                # The short convolution reads its history from the output slot, so copy the whole prompt state.
                pool.snapshot_slots([1], [2])
                states = torch.cat((hidden[-1:], forward(ids, len(prompt), 2)))
                key, value, index = context_rows(ids, states[:-1])
                sequence = {"tokens": ids, "hidden": states, "key": key, "value": value, "index": index}
                record["sequences"].append({name: tensor.cpu() for name, tensor in sequence.items()})
                seen += len(output)
            # An interrupted write leaves no partial record behind.
            partial = path.with_suffix(".tmp")
            torch.save(record, partial)
            partial.replace(path)
            seen += len(prompt)
            if (number + 1) % 50 == 0:
                print(f"{number + 1}/{len(groups)} prompts, {seen / (time.time() - started):.0f} tokens/s", flush=True)
        if too_long:
            print(f"skipped {too_long} prompts that do not fit into {pages} pages", flush=True)


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


def width_groups(widths: list[int], limit: int = 64) -> list[int]:
    """Split ascending widths into group sizes, so that padding to the widest member at most doubles a group."""
    sizes, start = [], 0
    for i, width in enumerate(widths):
        if i > start and (i - start == limit or width > 2 * widths[start]):
            sizes.append(i - start)
            start = i
    return [*sizes, len(widths) - start] if widths else []


class DraftLayer:
    """Differentiable reference of the Nano draft layer with frozen context rows."""

    def __init__(self, checkpoint: str, initial: str | None, device: torch.device):
        from safetensors.torch import load_file

        from hyperflare_recipes.recipes.mistral5 import reference
        from hyperflare_recipes.recipes.mistral5.config import Mistral5Config

        self.reference, self.device = reference, device
        self.config = config = Mistral5Config.load(checkpoint)
        check_draft_layer(config)
        self.moe, self.dsa, self.eps = config.moe, config.mtp.dsa or config.dsa, config.norm_eps
        self.raw = reference.load_raw_checkpoint_prefix(checkpoint, "mtp_", device=device, strip_prefix=False)
        ends = load_tensors(checkpoint, ("tok_embeddings.weight", "output.weight"), device)
        self.embedding = ends["tok_embeddings.weight"]
        self.head = ends["output.weight"]
        self.w1, self.w2 = (
            torch.stack(
                [
                    reference.dequantize_mxfp4_weight_ref(
                        self.raw[f"{LAYER}experts.{expert}.{name}.weight"],
                        self.raw[f"{LAYER}experts.{expert}.{name}.weight_scale"],
                    ).to(torch.bfloat16)
                    for expert in range(self.moe.num_experts)
                ]
            )
            for name in ("w1", "w2")
        )
        # Only the dequantized experts are read from here on.
        self.raw = {name: tensor for name, tensor in self.raw.items() if not name.startswith(f"{LAYER}experts.")}
        self.input_projection = self._mxfp8("mtp_linear")
        self.wk, self.wv, self.index_query = (
            self._mxfp8(f"{LAYER}attention.{name}") for name in ("wk", "wv", "indexer.wq_b")
        )
        self.router_bias = self.raw[f"{LAYER}router_biases"].float()
        source = self.raw if initial is None else {**self.raw, **load_file(initial, device=str(device))}
        self.parameters = {name: torch.nn.Parameter(source[name].float().clone()) for name in TRAINED}

    def _mxfp8(self, name: str) -> torch.Tensor:
        return self.reference.dequantize_mxfp8_weight_ref(self.raw[f"{name}.weight"], self.raw[f"{name}.qscale_weight"])

    def weights(self) -> dict[str, torch.Tensor]:
        """Return the trained weights as the runtime reads them."""
        quantized = {f"{LAYER}{name}.weight" for name in QUANTIZED}
        return {name: fake_quantize(p) if name in quantized else p for name, p in self.parameters.items()}

    def _activation(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            rounded = self.reference.quantize_dequantize_mxfp8_activation_ref(x.to(torch.bfloat16))
        return x + (rounded - x).detach()

    def _rms(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * weight.float()

    @staticmethod
    def _linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(torch.bfloat16), weight.to(torch.bfloat16)).float()

    def _gate(self, x: torch.Tensor) -> torch.Tensor:
        clamp = float(self.config.squared_relu_tanh_clamp_scale)
        return torch.relu(clamp * torch.tanh(x / clamp)).square()

    def _experts(self, latent: torch.Tensor, ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Run the routed experts as padded batches: a short tier for all, a second one for busy experts."""
        tier, experts = 24, self.moe.num_experts
        rows, top = ids.shape
        flat = ids.reshape(-1)
        order = flat.argsort(stable=True)
        expert = flat[order]
        row = torch.arange(rows, device=self.device).repeat_interleave(top)[order]
        count = torch.bincount(flat, minlength=experts)
        slot = torch.arange(len(flat), device=self.device) - (count.cumsum(0) - count)[expert]
        source = latent.index_select(0, row).to(torch.bfloat16)
        score = scores.reshape(-1)[order]
        result = torch.zeros_like(latent).float()

        def run(select, batch, position, batches, width, w1, w2):
            padded = torch.zeros(batches, width, source.shape[1], dtype=torch.bfloat16, device=self.device)
            padded = padded.index_put((batch, position), source[select])
            hidden = self._gate(torch.bmm(padded, w1.mT).float())
            return torch.bmm(self._activation(hidden).to(torch.bfloat16), w2.mT)[batch, position].float()

        first = (slot < tier).nonzero()[:, 0]
        values = run(first, expert[first], slot[first], experts, tier, self.w1, self.w2)
        result = result.index_add(0, row[first], values * score[first, None])
        busy = (count > tier).nonzero()[:, 0]
        busy = busy[count[busy].argsort()]
        for group in busy.split(width_groups((count[busy] - tier).tolist())):
            local = torch.full((experts,), -1, device=self.device)
            local[group] = torch.arange(len(group), device=self.device)
            rest = ((slot >= tier) & (local[expert] >= 0)).nonzero()[:, 0]
            width = int(count[group].max()) - tier
            values = run(rest, local[expert[rest]], slot[rest] - tier, len(group), width, self.w1[group], self.w2[group])
            result = result.index_add(0, row[rest], values * score[rest, None])
        return result

    def step(self, tokens, hidden, contexts, own, weights):
        """Run one draft step. ``contexts`` holds ``(rows, key, value, index, positions)`` per sequence."""
        config, dsa, raw = self.config, self.dsa, self.raw
        joined = torch.cat(
            (self._rms(self.embedding[tokens], raw["mtp_norm_e.weight"]), self._rms(hidden, raw["mtp_norm_h.weight"])), -1
        )
        x = self._linear(self._activation(joined), self.input_projection)
        normed = self._rms(x, raw[f"{LAYER}attention_norm.weight"])
        rounded = self._activation(normed)
        query = self._linear(rounded, weights[f"{LAYER}attention.wq.weight"]).view(-1, config.n_heads, config.head_dim)
        with torch.no_grad():
            own_index = index_key(self.reference, normed, raw, dsa.norm_eps)
        own = [*own, (self._linear(rounded, self.wk), self._linear(rounded, self.wv), own_index)]
        own_key, own_value, own_index = (torch.stack(entries, 1) for entries in zip(*own, strict=True))
        with torch.no_grad():
            prefix = f"{LAYER}attention.indexer."
            index_input = self.reference.layer_norm_ref(
                normed, raw[f"{prefix}q_input_norm.weight"], raw[f"{prefix}q_input_norm.bias"], dsa.norm_eps
            )
            index_query = self._linear(self._activation(index_input), self.index_query).view(-1, dsa.n_heads, dsa.head_dim)
            index_query = _fp8_rows(index_query)
            index_weight = self._linear(normed, raw[f"{prefix}weights_proj.weight"]) * dsa.weights_scale

        outputs, base = [], 0
        for rows, key, value, index, positions in contexts:
            for first in range(base, base + rows, 256):
                last = min(first + 256, base + rows)
                limit = positions[first - base : last - base]
                total = int(limit.max())
                mask = torch.arange(total, device=self.device)[None] < limit[:, None]
                mine_key, mine_value = own_key[first:last], own_value[first:last]
                if total + len(own) > dsa.topk:
                    # The drafts of this round compete with the context for the same selection budget.
                    with torch.no_grad():
                        score = torch.cat(
                            (
                                torch.einsum("nhd,sd->nhs", index_query[first:last], index[:total].float()),
                                torch.einsum("nhd,njd->nhj", index_query[first:last], own_index[first:last].float()),
                            ),
                            -1,
                        )
                        score = torch.einsum("nh,nhs->ns", index_weight[first:last], torch.relu(score))
                        score = score.masked_fill(~F.pad(mask, (0, len(own)), value=True), -1e30)
                        best, selected = score.topk(dsa.topk, -1)
                        drafted = (selected >= total)[..., None]
                        near = (selected - total).clamp_min(0)[..., None]
                        far = selected.masked_fill(drafted[..., 0], 0)
                    keys, values = (
                        torch.where(drafted, mine.gather(1, near.expand(-1, -1, mine.shape[-1])), context[far].float())
                        for mine, context in ((mine_key, key), (mine_value, value))
                    )
                    parts = [(keys, values, best > -1e29)]
                else:
                    keys, values = (t[:total].float()[None].expand(last - first, -1, -1) for t in (key, value))
                    parts = [(keys, values, mask), (mine_key, mine_value, None)]
                logits = []
                for keys, _, allowed in parts:
                    part = torch.einsum("nhd,nsd->nhs", query[first:last], keys)
                    logits.append(part if allowed is None else part.masked_fill(~allowed[:, None], -1e30))
                probability = (torch.cat(logits, -1) * config.head_dim**-0.5).softmax(-1)
                shares = probability.split([keys.shape[1] for keys, _, _ in parts], -1)
                outputs.append(
                    sum(torch.einsum("nhs,nsd->nhd", p, values) for p, (_, values, _) in zip(shares, parts, strict=True))
                )
            base += rows
        mixed = torch.cat(outputs).reshape(len(x), -1)
        residual = x + self._linear(self._activation(mixed), weights[f"{LAYER}attention.wo.weight"])

        shortcut = self._rms(x, weights[f"{LAYER}shortcut_moe_pre_norm.weight"])
        router_logits = F.linear(shortcut, weights[f"{LAYER}gate.weight"])
        scores = torch.sigmoid(router_logits)
        with torch.no_grad():
            biased = router_logits if self.moe.router_bias_space == "logit" else scores
            ids = (biased + self.router_bias).topk(self.moe.num_experts_per_tok, -1).indices
        chosen = scores.gather(1, ids)
        chosen = chosen / chosen.sum(-1, keepdim=True) * float(self.moe.routed_scale)
        latent = self._activation(self._linear(shortcut, weights[f"{LAYER}routed_expert_down_proj.weight"]))
        routed = self._rms(self._experts(latent, ids, chosen), weights[f"{LAYER}routed_expert_norm.weight"])
        routed = self._linear(routed, weights[f"{LAYER}routed_expert_up_proj.weight"])

        shared = self._activation(self._rms(residual, weights[f"{LAYER}ffn_norm.weight"]))
        shared = self._gate(self._linear(shared, weights[f"{LAYER}shared_experts.w1.weight"]))
        shared = self._linear(self._activation(shared), weights[f"{LAYER}shared_experts.w2.weight"])
        return self._rms(residual + routed + shared, weights["mtp_norm.weight"]), own

    def rollout(self, batch, weights, depth: int):
        """Draft ``depth`` tokens from every start row, with the true tokens as inputs."""
        contexts, inputs, labels, hidden, targets, starts, ends, offset = [], [], [], [], [], [], [], 0
        for record, sequence, first, last in batch:
            tokens, rows = sequence["tokens"].to(self.device), last - first
            # The records stay in host memory. A start row attends to the rows before it.
            context = [
                torch.cat((record[name].to(self.device), sequence[name][: last - 1].to(self.device)))
                for name in ("key", "value", "index")
            ]
            positions = torch.arange(len(record["key"]) + first, len(record["key"]) + last, device=self.device)
            contexts.append((rows, *context, positions))
            # Hidden row i precedes token i. Step j reads token i + j and predicts token i + j + 1.
            def window(source: torch.Tensor, shift: int) -> torch.Tensor:
                part = source[first + shift : last + shift]
                return F.pad(part, (0, rows - len(part)), value=-1)

            inputs.append(torch.stack([window(tokens.long(), j) for j in range(depth)], 1))
            labels.append(torch.stack([window(tokens.long(), j + 1) for j in range(depth)], 1))
            targets.append(sequence["hidden"][first : last + depth].to(self.device))
            hidden.append(targets[-1][:rows])
            starts.append(torch.arange(offset, offset + rows, device=self.device))
            offset += len(targets[-1])
            ends.append(torch.full((rows,), offset - 1, device=self.device))
        inputs, labels = torch.cat(inputs), torch.cat(labels)
        state, targets, own, steps = torch.cat(hidden).float(), torch.cat(targets), [], []
        starts, ends = torch.cat(starts), torch.cat(ends)
        for j in range(depth):
            state, own = self.step(inputs[:, j].clamp_min(0), state, contexts, own, weights)
            logits = F.linear(state.to(torch.bfloat16), self.head).float()
            target = targets[torch.minimum(starts + j + 1, ends)]
            steps.append((logits, labels[:, j], target))
        return steps

    def save(self, path: str) -> None:
        """Write the overlay with matching ``qscale_weight`` tensors."""
        from safetensors.torch import save_file

        tensors = {}
        for name, parameter in self.parameters.items():
            weight = parameter.detach().to(torch.bfloat16)
            tensors[name] = weight.cpu().contiguous()
            scale_name = name.removesuffix(".weight") + ".qscale_weight"
            if scale_name in self.raw:
                tensors[scale_name] = block_scales(weight.float()).cpu().contiguous()
        partial = Path(f"{path}.tmp")
        partial.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, partial)
        partial.replace(path)


def _batches(data, size: int, segment: int, shuffle: random.Random | None):
    parts = [
        (record, sequence, first, min(first + segment, len(sequence["tokens"]) - 1))
        for record, sequence in data
        for first in range(0, len(sequence["tokens"]) - 1, segment)
    ]
    if shuffle is not None:
        shuffle.shuffle(parts)
    batch, rows = [], 0
    for part in parts:
        length = part[3] - part[2]
        if batch and rows + length > size:
            yield batch
            batch, rows = [], 0
        batch.append(part)
        rows += length
    if batch:
        yield batch


def _accepted(layer: DraftLayer, steps, temperature: float, generator: torch.Generator) -> torch.Tensor:
    """Sample which drafts verification accepts, given the tokens the target emitted."""
    columns = []
    for logits, tokens, target in steps:
        chance = acceptance_probability(F.linear(target, layer.head), logits, tokens, temperature)
        columns.append(torch.rand(len(chance), generator=generator, device=chance.device) < chance)
    return torch.stack(columns, 1)


@torch.no_grad()
def evaluate(layer: DraftLayer, data, args: argparse.Namespace) -> dict[int, float]:
    """Return target tokens per round for widths 2, 4, ... on held-out sequences."""
    widths = [w for w in (2, 4, 8, 16) if w <= args.depth + 1]
    totals = {width: [0, 0] for width in widths}
    weights = layer.weights()
    generator = torch.Generator(layer.device).manual_seed(0)
    for batch in _batches(data, args.batch_rows, args.segment, None):
        correct = _accepted(layer, layer.rollout(batch, weights, args.depth), args.temperature, generator)
        lengths = [last - first for *_, first, last in batch]
        for width in widths:
            _, rounds, tokens = walk_rounds(correct[:, : width - 1], lengths)
            totals[width][0] += rounds
            totals[width][1] += tokens
    return {width: tokens / max(1, rounds) for width, (rounds, tokens) in totals.items()}


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(args.seed)
    shuffle = random.Random(args.seed)
    layer = DraftLayer(args.checkpoint, args.initial_overlay, device)
    training, held_out = [], []
    for path in sorted(Path(args.capture).glob("*.pt")):
        record = torch.load(path, weights_only=True)
        context = {name: record[name] for name in ("key", "value", "index")}
        (held_out if record["held_out"] else training).extend((context, sequence) for sequence in record["sequences"])
    held_out = random.Random(1).sample(held_out, min(len(held_out), args.eval_sequences))
    if not training or not held_out:
        raise ValueError("the capture needs training and held-out prompts; collect more prompts")

    def report(name: str) -> float:
        result = evaluate(layer, held_out, args)
        print(f"{name}: tokens per round " + ", ".join(f"width {w}: {v:.3f}" for w, v in result.items()), flush=True)
        return result[max(result)]

    rows = sum(len(sequence["tokens"]) - 1 for _, sequence in training)
    print(f"training rows {rows}, held-out sequences {len(held_out)}", flush=True)
    baseline = best = report("start")
    steps = math.ceil(args.epochs * rows / args.batch_rows * 1.05)
    optimizer = torch.optim.AdamW(layer.parameters.values(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.0, fused=True)
    generator = torch.Generator(device).manual_seed(args.seed)
    iteration, started = 0, time.time()
    while iteration < steps:
        for batch in _batches(training, args.batch_rows, args.segment, shuffle):
            decay = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * iteration / steps))
            for group in optimizer.param_groups:
                group["lr"] = args.lr * min(1.0, (iteration + 1) / 50) * decay
            rollout = layer.rollout(batch, layer.weights(), args.depth)
            with torch.no_grad():
                accepted = _accepted(layer, rollout, args.temperature, generator)
            visited, _, _ = walk_rounds(accepted, [last - first for *_, first, last in batch])
            # Rounds start at the visited rows, so these rows decide the acceptance.
            start_weight = torch.where(visited.to(device), 1.0, args.unvisited_weight)
            loss, prefix = 0.0, torch.ones_like(start_weight)
            for j, (logits, tokens, target) in enumerate(rollout):
                present = tokens >= 0
                # A later draft counts only when all earlier ones are accepted.
                weight = start_weight * present * (0.15 + 0.85 * prefix)
                with torch.no_grad():
                    reference = F.linear(target, layer.head).float()
                    sharp = (reference / max(args.temperature, 1e-3)).softmax(-1)
                    smooth = reference.softmax(-1)
                # Cross-entropy against the served distribution, softened by the one at temperature 1.
                goal = (1 - args.smooth) * sharp + args.smooth * smooth
                entropy = -(goal * logits.log_softmax(-1)).sum(-1)
                loss = loss + (weight * entropy).sum() / (start_weight * present).sum().clamp_min(1)
                prefix = prefix * accepted[:, j]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(layer.parameters.values(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            iteration += 1
            if iteration % 50 == 0:
                pace = (time.time() - started) / iteration
                print(f"step {iteration}/{steps} loss {loss.item():.3f} {pace:.2f} s/step", flush=True)
            if iteration % max(50, steps // args.evaluations) == 0 or iteration == steps:
                score = report(f"step {iteration}")
                if score > best:
                    best = score
                    layer.save(args.output)
            if iteration >= steps:
                break
    if best == baseline:
        print(f"no evaluation was better than the start ({baseline:.3f}); {args.output} was not written", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("collect", help="store prompt and output token ids from a running server")
    sub.add_argument("--url", required=True)
    sub.add_argument("--prompts", required=True, help='JSONL; each line is a chat request with "messages"')
    sub.add_argument("--output", required=True)
    sub.add_argument("--model", default="NemoChonk-Nano-95B-A7B-Preview")
    sub.add_argument("--max-tokens", type=int, default=2048)
    sub.add_argument("--concurrency", type=int, default=16)
    sub.add_argument("--timeout", type=float, default=600.0)
    sub.set_defaults(run=collect)

    sub = commands.add_parser("capture", help="store target hidden states and draft context rows")
    sub.add_argument("--checkpoint", required=True)
    sub.add_argument("--tokens", required=True)
    sub.add_argument("--output", required=True)
    sub.add_argument("--chunk", type=int, default=4096)
    sub.add_argument("--pages", type=int, default=1408, help="64-token pages; bounds prompt plus output")
    sub.add_argument("--min-output", type=int, default=8)
    sub.add_argument("--held-out-every", type=int, default=16)
    sub.set_defaults(run=capture)

    sub = commands.add_parser("train", help="train the draft layer and write the overlay")
    sub.add_argument("--checkpoint", required=True)
    sub.add_argument("--capture", required=True)
    sub.add_argument("--output", required=True)
    sub.add_argument("--initial-overlay", help="continue from an earlier overlay")
    sub.add_argument("--epochs", type=float, default=3.0)
    sub.add_argument("--lr", type=float, default=2e-4)
    sub.add_argument("--depth", type=int, default=7)
    sub.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="temperature the core serves; a core without a declared range serves its default for every request",
    )
    sub.add_argument("--smooth", type=float, default=0.3, help="share of the temperature-1 target distribution")
    sub.add_argument("--unvisited-weight", type=float, default=0.3)
    sub.add_argument("--batch-rows", type=int, default=768)
    sub.add_argument("--segment", type=int, default=384)
    sub.add_argument("--eval-sequences", type=int, default=120)
    sub.add_argument("--evaluations", type=int, default=6)
    sub.add_argument("--seed", type=int, default=0)
    sub.set_defaults(run=train)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
