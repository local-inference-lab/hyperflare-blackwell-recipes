# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grouped-query attention geometry for full-rotary DFlash2 drafts."""

from dataclasses import dataclass
import json
from pathlib import Path

from hyperflare_recipes.components.draft_snapshot import resolve_draft_snapshot as resolve_draft_snapshot


def _matches(actual, expected) -> bool:
    if type(expected) in (int, bool):
        return type(actual) is type(expected) and actual == expected
    if type(expected) is float:
        return type(actual) in (int, float) and actual == expected
    return actual == expected


def conv_geometry(config) -> tuple[int, int]:
    """Return validated (conv_kernel_size, conv_group_size) from a DFlash2 draft config."""
    options = config.text.get("dflash_config")
    if not isinstance(options, dict):
        raise ValueError("DFlash2 requires a dflash_config mapping")
    taps, group = options.get("conv_kernel_size"), options.get("conv_group_size")
    if type(taps) is not int or taps <= 0:
        raise ValueError("DFlash2 requires a positive conv_kernel_size")
    if type(group) is not int or group <= 0:
        raise ValueError("DFlash2 requires a positive conv_group_size")
    return taps, group


def conv_channels(config) -> int:
    """Return dynamic convolution coefficient channels for a DFlash2 draft config."""
    taps, group = conv_geometry(config)
    hidden = config.text["hidden_size"]
    if hidden % group:
        raise ValueError("DFlash2 conv_group_size must divide hidden_size")
    return 2 * taps * (hidden // group)


@dataclass(frozen=True)
class DraftAttentionGeometry:
    heads: int
    kv_heads: int
    key_dim: int
    value_dim: int
    rotary_dim: int
    theta: float
    window: int | None

    def local_partition(self, shard) -> tuple[int, int, int, int, int, int]:
        """Return ``(q_start, q_end, local_q, kv_start, kv_end, local_kv)``.

        When ``world_size`` divides ``heads`` and cleanly divides or is a multiple
        of ``kv_heads``, partitions exactly with zero padding. Otherwise (e.g. TP9
        on 96Q/12KV), balances real KV heads across ranks and uniformly zero-pads
        both Q and KV heads so every rank has identical GQA geometry. Note that
        ``local_q`` and ``local_kv`` are padded per-rank widths
        (``>= q_end - q_start`` and ``>= kv_end - kv_start``), not global head
        indices.
        """
        w = shard.world_size
        r = shard.rank
        if self.heads % w == 0 and (
            (self.kv_heads >= w and self.kv_heads % w == 0)
            or (self.kv_heads < w and w % self.kv_heads == 0)
        ):
            q_start, q_end = shard.partition(self.heads)
            kv_start, kv_end = shard.replicated_partition(self.kv_heads)
            return q_start, q_end, q_end - q_start, kv_start, kv_end, kv_end - kv_start
        gqa = self.heads // self.kv_heads
        local_kv = -(-self.kv_heads // w)
        local_q = local_kv * gqa
        base = self.kv_heads // w
        rem = self.kv_heads % w
        if r < rem:
            kv_start = r * (base + 1)
            kv_end = kv_start + base + 1
        else:
            kv_start = rem * (base + 1) + (r - rem) * base
            kv_end = kv_start + base
        return kv_start * gqa, kv_end * gqa, local_q, kv_start, kv_end, local_kv

    def local(self, shard):
        _, _, local_q, _, _, local_kv = self.local_partition(shard)
        return local_q, local_kv


@dataclass(frozen=True)
class DFlash2Config:
    """Validated block drafter geometry and its target feature contract."""

    text: dict

    @classmethod
    def load(cls, snapshot, **kwargs):
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()), **kwargs)

    @classmethod
    def from_dict(cls, text, *, target_hidden, target_vocabulary, target_layers, expected,
                  allow_final_norm_tap=False):
        required = dict(model_type="qwen3", architectures=["DFlash2DraftModel"], hidden_act="silu",
            dtype="bfloat16", attention_bias=False, attention_dropout=0., tie_word_embeddings=False,
            use_sliding_window=True, is_causal=expected.get("is_causal", False))
        if any(name not in text or not _matches(text[name], value) for name, value in required.items()):
            raise ValueError("unsupported DFlash2 decoder arithmetic")
        options = text.get("dflash_config")
        if not isinstance(options, dict):
            raise ValueError("DFlash2 requires a dflash_config mapping")
        for name, value in expected.items():
            actual = options if name == "dflash_config" else text.get(name)
            matches = (all(key in actual and _matches(actual[key], entry) for key, entry in value.items())
                       if name == "dflash_config" else name in text and _matches(actual, value))
            if not matches:
                raise ValueError(f"DFlash2 checkpoint disagrees with its declared {name}")
        for name in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                     "num_key_value_heads", "head_dim", "sliding_window"):
            if type(text.get(name)) is not int or text[name] <= 0:
                raise ValueError(f"DFlash2 requires a positive {name}")
        if "max_position_embeddings" in text:
            limit = text["max_position_embeddings"]
            if type(limit) is not int or limit <= 0:
                raise ValueError("DFlash2 requires a positive max_position_embeddings")
        if (text["num_attention_heads"] % text["num_key_value_heads"]
                or text.get("layer_types") != ["sliding_attention"] * text["num_hidden_layers"]):
            raise ValueError("DFlash2 requires grouped-query sliding attention in every layer")
        rope = text.get("rope_parameters", {})
        if (rope.get("rope_type") != "default" or float(rope.get("rope_theta", 0)) <= 0
                or float(text.get("rms_norm_eps", 0)) <= 0):
            raise ValueError("DFlash2 requires default rotary embeddings and positive normalization epsilon")
        num_target_layers = text.get("num_target_layers")
        if (text["hidden_size"] != target_hidden
                or type(text.get("vocab_size")) is not int or text["vocab_size"] != target_vocabulary
                or (num_target_layers is not None
                    and (type(num_target_layers) is not int or num_target_layers != target_layers))):
            raise ValueError("DFlash2 draft does not match the target model")
        for name in ("block_size", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k"):
            if type(options.get(name)) is not int or options[name] <= 0:
                raise ValueError(f"DFlash2 requires a positive {name}")
        if options["block_size"] > text["sliding_window"]:
            raise ValueError("DFlash2 block_size must not exceed sliding_window")
        if options["conv_kernel_size"] > options["block_size"]:
            raise ValueError("DFlash2 conv_kernel_size must not exceed block_size")
        if text["hidden_size"] % options["conv_group_size"]:
            raise ValueError("DFlash2 conv_group_size must divide hidden_size")
        taps = options.get("target_layer_ids", [])
        max_tap = target_layers if allow_final_norm_tap else target_layers - 1
        if (not taps or any(type(index) is not int or not 0 <= index <= max_tap for index in taps)
                or taps != sorted(set(taps))
                or (allow_final_norm_tap and taps[-1] != target_layers)):
            raise ValueError("DFlash2 target layers must be distinct ordered decoder indices")
        mask_token_id = options.get("mask_token_id", -1)
        if type(mask_token_id) is not int or not 0 <= mask_token_id < target_vocabulary:
            raise ValueError("DFlash2 mask token must belong to the target vocabulary")
        expected_options = expected.get("dflash_config", {})
        expected_softcap = expected_options.get("final_logit_softcapping", None)
        expected_mode = expected_options.get("selector_softcap_mode", "before_correction")
        for source in (text, options):
            multiplier = source.get("output_multiplier", 1.)
            if type(multiplier) is bool or multiplier != 1.:
                raise ValueError("unsupported DFlash2 output transform")
        raw_softcap = text.get("final_logit_softcapping", None)
        if type(raw_softcap) is bool or (raw_softcap is not None and not _matches(raw_softcap, expected_softcap)):
            raise ValueError("unsupported DFlash2 output transform")
        opt_softcap = options.get("final_logit_softcapping", None)
        if type(opt_softcap) is bool or not _matches(opt_softcap, expected_softcap):
            raise ValueError("unsupported DFlash2 output transform")
        mode = options.get("selector_softcap_mode", "before_correction")
        if mode not in ("before_correction", "after_correction") or mode != expected_mode:
            raise ValueError("unsupported DFlash2 selector softcap mode")
        for source in (text, options):
            scale = source.get("input_embedding_scale", 1.)
            if type(scale) is bool or scale != 1.:
                raise ValueError("unsupported DFlash2 input embedding scale")
        return cls(text)

    @property
    def is_causal(self) -> bool:
        return bool(self.text.get("is_causal", False))

    @property
    def final_logit_softcapping(self):
        return self.text.get("dflash_config", {}).get("final_logit_softcapping")

    @property
    def selector_softcap_mode(self):
        return self.text.get("dflash_config", {}).get("selector_softcap_mode", "before_correction")

    @property
    def layers(self):
        return self.text["num_hidden_layers"]

    @property
    def target_layers(self):
        return tuple(self.text["dflash_config"]["target_layer_ids"])

    @property
    def block_size(self):
        return self.text["dflash_config"]["block_size"]

    @property
    def conv_kernel_size(self):
        return self.text["dflash_config"]["conv_kernel_size"]

    @property
    def conv_group_size(self):
        return self.text["dflash_config"]["conv_group_size"]

    @property
    def conv_channels(self) -> int:
        return conv_channels(self)

    @property
    def max_position_embeddings(self) -> int | None:
        return self.text.get("max_position_embeddings")

    @property
    def noise_token(self):
        return self.text["dflash_config"]["mask_token_id"]

    @property
    def attention(self):
        c = self.text
        return DraftAttentionGeometry(c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"],
            c["head_dim"], c["head_dim"], c["rope_parameters"]["rope_theta"], c["sliding_window"])

    def validate_context(self, context: int) -> None:
        """Reject a serving context exceeding the draft's declared max_position_embeddings."""
        limit = self.max_position_embeddings
        if limit is not None and context > limit:
            raise ValueError(
                f"context {context:,} exceeds DFlash2 draft max_position_embeddings {limit:,}"
            )

    def local_hidden(self, shard) -> int:
        hidden = self.text["hidden_size"]
        if hidden % shard.world_size == 0:
            return hidden // shard.world_size
        first, last = shard.padded_partition(hidden, alignment=64)
        return last - first

    def local_intermediate(self, shard) -> int:
        inter = self.text["intermediate_size"]
        if inter % shard.world_size == 0:
            return inter // shard.world_size
        first, last = shard.padded_partition(inter, alignment=128)
        return last - first

    def validate_shard(self, shard):
        self.attention.local_partition(shard)
        if self.text["hidden_size"] % shard.world_size == 0:
            shard.partition(self.text["hidden_size"], alignment=64)
        else:
            self.local_hidden(shard)
        if self.text["intermediate_size"] % shard.world_size == 0:
            shard.partition(self.text["intermediate_size"], alignment=128)
        else:
            self.local_intermediate(shard)


def draft_context_specs(config, shard, *, dtype=None):
    """Continuation storage for the drafter's accepted target KV rings."""
    import torch

    kv_dtype = torch.float8_e4m3fn if dtype is None else dtype
    geometry = config.attention
    _, heads = geometry.local(shard)
    for layer in range(config.layers):
        for name, width in (("key", geometry.key_dim), ("value", geometry.value_dim)):
            yield f"draft{layer}.{name}", (geometry.window, heads, width), kv_dtype

