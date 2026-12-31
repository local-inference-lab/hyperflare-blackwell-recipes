# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint geometry, multi-bucket ENCODE catalog, and Helios contract helpers for Qwen3-Embedding-4B."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from ignition.components.capacity import MAX_CONCURRENCY

# Pinned Qwen/Qwen3-Embedding-4B@5cf2132abc99cad020ac570b19d031efec650f2b geometry.
PINNED_REPOSITORY = "Qwen/Qwen3-Embedding-4B"
PINNED_REVISION = "5cf2132abc99cad020ac570b19d031efec650f2b"
HIDDEN_SIZE = 2560
INTERMEDIATE_SIZE = 9728
NUM_HIDDEN_LAYERS = 36
NUM_ATTENTION_HEADS = 32
NUM_KEY_VALUE_HEADS = 8
HEAD_DIM = 128
RMS_NORM_EPS = 1e-6
ROPE_THETA = 1_000_000.0
VOCAB_SIZE = 151_665
ENDOFTEXT_TOKEN_ID = 151_643
IM_END_TOKEN_ID = 151_645
DEFAULT_CONTEXT = 8192
MAX_POSITION_EMBEDDINGS = 40_960
DEFAULT_MAX_CONCURRENCY = 16

# Exact BF16 tensor byte sum from Qwen/Qwen3-Embedding-4B/model.safetensors.index.json:
# embed_tokens (151665 * 2560 * 2 = 776,524,800)
# + 36 layers * (201,850,880 linear bytes + 10,752 norm bytes)
# + final norm (2560 * 2 = 5,120) = 8,043,548,672 bytes.
STORED_BYTES = 8_043_548_672
BF16_DEVICE_BYTES = 8_043_548_672

# Blockscaled MXFP8 linear byte sum across all 36 layers (retain_scale_rows=True, all dimensions 128-aligned):
# per layer: (6144*2560 + 2560*4096 + 19456*2560 + 2560*9728) * 34 / 32 = 107,233,280 bytes
# 36 * 107,233,280 + 776,524,800 (BF16 embed_tokens) + 36 * 10,752 (BF16 norms) + 5,120 (BF16 norm)
# = 4,637,315,072 bytes.
MXFP8_DEVICE_BYTES = 4_637_315_072

SUPPORTED_ARCHITECTURES = ("Qwen3ForCausalLM", "Qwen3Model")
QUANTIZATION_CHOICES = ("bf16", "mxfp8")

# Baseline (batch_capacity, token_capacity, packed_token_capacity) tiers for B in {1, 4, 8, 16} up to 8,192 tokens.
# Only seven distinct packed_token_capacity values ({128, 512, 1024, 2048, 4096, 8192, 16384}) appear across
# all 16 buckets so b12x projection plans and activation scratch stay compact while covering single queries,
# 4-item compare_vectors batches, and 16-item concurrent bursts through 8,192 tokens.
_BASE_ENCODE_BUCKETS_8K: tuple[tuple[int, int, int], ...] = (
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


def encode_buckets_for(
    context: int = DEFAULT_CONTEXT,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
) -> tuple[tuple[int, int, int], ...]:
    """Build sorted ``(batch_capacity, token_capacity, packed_token_capacity)`` ENCODE buckets.

    Every returned bucket satisfies Helios and Ignition ``GraphSignature`` invariants:
    ``1 <= batch_capacity <= max_concurrency <= 64``,
    ``1 <= token_capacity <= context <= 40,960``, and
    ``max(batch_capacity, token_capacity) <= packed_token_capacity <= batch_capacity * token_capacity``.
    """
    if type(context) is not int or not 64 <= context <= MAX_POSITION_EMBEDDINGS or context % 64 != 0:
        raise ValueError(
            f"context must be a 64-aligned integer in [64, {MAX_POSITION_EMBEDDINGS}], got {context!r}"
        )
    if type(max_concurrency) is not int or not 1 <= max_concurrency <= MAX_CONCURRENCY:
        raise ValueError(
            f"max_concurrency must be an integer in [1, {MAX_CONCURRENCY}], got {max_concurrency!r}"
        )

    candidates: set[tuple[int, int, int]] = set()
    for b_raw, t_raw, p_raw in _BASE_ENCODE_BUCKETS_8K:
        b = min(b_raw, max_concurrency)
        t = min(t_raw, context)
        p = max(b, t, min(p_raw, b * t, max(16384, context)))
        p = min(p, b * t)
        candidates.add((b, t, p))

    # Ensure exact context ceiling coverage across active batch tiers when context != 8192.
    batch_tiers = sorted({min(b, max_concurrency) for b in (1, 4, 8, 16, max_concurrency)})
    if context > 8192:
        long_steps = sorted({s for s in (16384, 32768, context) if 8192 < s <= context})
        for t_long in long_steps:
            candidates.add((1, t_long, t_long))
            if max_concurrency >= 4:
                b_long = min(4, max_concurrency)
                p_long = min(b_long * t_long, max(t_long, 32768 if t_long <= 16384 else t_long))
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


def matches_qwen3_embedding_config(config_json: Mapping[str, Any]) -> bool:
    """Return True when ``config.json`` matches the 36-layer H=2560 Qwen3-Embedding-4B backbone."""
    if not isinstance(config_json, Mapping):
        return False
    if config_json.get("model_type") != "qwen3":
        return False
    archs = config_json.get("architectures") or ()
    if not isinstance(archs, (list, tuple)) or not any(a in SUPPORTED_ARCHITECTURES for a in archs):
        return False
    head_dim = config_json.get("head_dim")
    hidden_size = config_json.get("hidden_size")
    num_heads = config_json.get("num_attention_heads")
    if head_dim is None and type(hidden_size) is int and type(num_heads) is int and num_heads > 0:
        head_dim = hidden_size // num_heads
    return (
        hidden_size == HIDDEN_SIZE
        and config_json.get("intermediate_size") == INTERMEDIATE_SIZE
        and config_json.get("num_hidden_layers") == NUM_HIDDEN_LAYERS
        and num_heads == NUM_ATTENTION_HEADS
        and config_json.get("num_key_value_heads") == NUM_KEY_VALUE_HEADS
        and head_dim == HEAD_DIM
        and bool(config_json.get("attention_bias", False)) is False
        and bool(config_json.get("use_sliding_window", False)) is False
        and config_json.get("hidden_act", "silu") == "silu"
    )


def _extract_post_processor_suffix_token(tokenizer_json_path: Path) -> int | None:
    """Extract the single-sequence trailing special token ID from ``tokenizer.json`` when present."""
    if not tokenizer_json_path.is_file():
        return None
    raw = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    post = raw.get("post_processor")
    if not isinstance(post, Mapping):
        return None
    processors = post.get("processors") if post.get("type") == "Sequence" else [post]
    if not isinstance(processors, list):
        return None
    for proc in processors:
        if not isinstance(proc, Mapping) or proc.get("type") != "TemplateProcessing":
            continue
        single = proc.get("single")
        special = proc.get("special_tokens")
        if not isinstance(single, list) or len(single) < 2 or not isinstance(special, Mapping):
            continue
        tail = single[-1]
        if isinstance(tail, Mapping) and "SpecialToken" in tail:
            sp_id = tail["SpecialToken"].get("id")
            entry = special.get(sp_id)
            if isinstance(entry, Mapping):
                ids = entry.get("ids")
                if isinstance(ids, list) and len(ids) == 1 and type(ids[0]) is int:
                    return ids[0]
    return None


def _optional_config_int(raw: Mapping[str, Any], key: str) -> int | None:
    val = raw.get(key)
    if val is None:
        return None
    if type(val) is not int:
        raise ValueError(f"invalid {key} {val!r}; expected integer or null")
    return val


@dataclass(frozen=True)
class Qwen3EmbeddingConfig:
    """Validated structural configuration for a Qwen3-Embedding-4B checkpoint."""

    vocab_size: int = VOCAB_SIZE
    hidden_size: int = HIDDEN_SIZE
    intermediate_size: int = INTERMEDIATE_SIZE
    num_hidden_layers: int = NUM_HIDDEN_LAYERS
    num_attention_heads: int = NUM_ATTENTION_HEADS
    num_key_value_heads: int = NUM_KEY_VALUE_HEADS
    head_dim: int = HEAD_DIM
    rms_norm_eps: float = RMS_NORM_EPS
    rope_theta: float = ROPE_THETA
    max_position_embeddings: int = MAX_POSITION_EMBEDDINGS
    pad_token_id: int = ENDOFTEXT_TOKEN_ID
    suffix_token_id: int = ENDOFTEXT_TOKEN_ID

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        pooling_config: Mapping[str, Any] | None = None,
        suffix_token_id: int | None = None,
    ) -> Qwen3EmbeddingConfig:
        if not matches_qwen3_embedding_config(raw):
            raise ValueError(
                "checkpoint config.json does not match 36-layer H=2560 Qwen3-Embedding-4B geometry"
            )
        if raw.get("rope_scaling") is not None:
            raise ValueError("Qwen3-Embedding-4B expects unscaled default RoPE (rope_scaling=null)")
        vocab_size = raw.get("vocab_size")
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError(f"invalid vocab_size {vocab_size!r}")
        max_pos = raw.get("max_position_embeddings")
        if type(max_pos) is not int or max_pos < 64:
            raise ValueError(f"invalid max_position_embeddings {max_pos!r}")
        eps = float(raw.get("rms_norm_eps", RMS_NORM_EPS))
        if not 0.0 < eps < 1.0:
            raise ValueError(f"invalid rms_norm_eps {eps!r}")
        rope_theta = float(raw.get("rope_theta", ROPE_THETA))
        if not rope_theta > 0.0:
            raise ValueError(f"invalid rope_theta {rope_theta!r}")

        if pooling_config is not None:
            if not pooling_config.get("pooling_mode_lasttoken", False):
                raise ValueError(
                    "Qwen3-Embedding-4B requires 1_Pooling/config.json with pooling_mode_lasttoken=true"
                )
            word_dim = pooling_config.get("word_embedding_dimension")
            if word_dim is not None and word_dim != HIDDEN_SIZE:
                raise ValueError(
                    f"1_Pooling/config.json word_embedding_dimension ({word_dim!r}) != {HIDDEN_SIZE}"
                )

        # Qwen3-Embedding-4B sets bos_token_id=151643 (<|endoftext|>) in config.json and appends
        # <|endoftext|> (151643) via tokenizer.json TemplateProcessing. Explicit JSON null values
        # fall back cleanly rather than passing None to int(...).
        raw_pad = _optional_config_int(raw, "pad_token_id")
        raw_bos = _optional_config_int(raw, "bos_token_id")
        pad_id = (
            raw_pad
            if raw_pad is not None
            else (raw_bos if raw_bos is not None else ENDOFTEXT_TOKEN_ID)
        )
        resolved_suffix = pad_id if suffix_token_id is None else int(suffix_token_id)
        if not 0 <= pad_id < vocab_size or not 0 <= resolved_suffix < vocab_size:
            raise ValueError("pad_token_id and suffix_token_id must lie within [0, vocab_size)")

        return cls(
            vocab_size=vocab_size,
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw.get("head_dim", HEAD_DIM)),
            rms_norm_eps=eps,
            rope_theta=rope_theta,
            max_position_embeddings=max_pos,
            pad_token_id=pad_id,
            suffix_token_id=resolved_suffix,
        )

    @classmethod
    def load(cls, snapshot: Path) -> Qwen3EmbeddingConfig:
        snapshot = Path(snapshot)
        raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        pooling_path = snapshot / "1_Pooling" / "config.json"
        pooling = (
            json.loads(pooling_path.read_text(encoding="utf-8"))
            if pooling_path.is_file()
            else None
        )
        suffix_id = _extract_post_processor_suffix_token(snapshot / "tokenizer.json")
        raw_bos = _optional_config_int(raw, "bos_token_id")
        expected_suffix = raw_bos if raw_bos is not None else ENDOFTEXT_TOKEN_ID
        if suffix_id is not None and suffix_id != expected_suffix:
            raise ValueError(
                f"tokenizer.json post_processor suffix token ({suffix_id}) disagrees with "
                f"checkpoint <|endoftext|> token ({expected_suffix})"
            )
        return cls.from_dict(raw, pooling_config=pooling, suffix_token_id=suffix_id)


def frontend_contract(cfg: Qwen3EmbeddingConfig) -> dict[str, Any]:
    """Build the declarative Helios EncodeFrontendContract reproducing Qwen3-Embedding TEI framing.

    Helios ``POST /v1/embeddings`` calls ``frontend.encode_ordinary_batch`` (which omits
    ``tokenizer.json`` post-processing) and wraps each sequence with ``single_prefix_tokens``
    and ``single_suffix_tokens``. Appending ``cfg.suffix_token_id`` (``151643``, ``<|endoftext|>``)
    reproduces ``Tokenizer.encode(text, add_special_tokens=True)`` bit-for-bit so last-token
    pooling extracts the ``<|endoftext|>`` hidden state identically to TEI, SentenceTransformers,
    and Transformers.
    """
    from ignition.preparation import contract as c

    return c.encode_frontend(
        single_prefix_tokens=(),
        single_suffix_tokens=(cfg.suffix_token_id,),
        allow_pretokenized=True,
    )


def prepare_frontend_settings(snapshot: Path) -> dict[str, Any]:
    """Extract serialized Helios FrontendSettings for raw-text encode-only serving."""
    from ignition.preparation.frontend import PromptEncoder, prepare_frontend

    return prepare_frontend(
        Path(snapshot),
        eos_token_ids=(),
        prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT,
        encode_only=True,
    )


def runtime_assets(snapshot: Path) -> dict[str, dict[str, str]]:
    """Return the verified ``tokenizer.json`` asset descriptor for native core packaging."""
    from hyperflare_recipes.components.frontend_assets import verified_file_asset

    tok_path = Path(snapshot) / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"missing tokenizer.json in {snapshot}")
    return {"tokenizer": verified_file_asset(tok_path)}


def prepare_model_contract(signatures: Mapping[str, Any], cfg: Qwen3EmbeddingConfig) -> dict[str, Any]:
    """Build the stateless zero-KV Helios ModelContract for Qwen3-Embedding-4B ENCODE graphs."""
    from ignition.preparation import contract as c
    from ignition.preparation import runtime_core_pb2 as pb

    enc_inputs = c.encode_inputs()
    enc_inputs["token_ids"] = c.binding(
        "token_ids", pb.PROMPT_TOKEN, pb.PACKED_TOKEN, padding=cfg.pad_token_id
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
                pb.EMBEDDING_F32,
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
        input_vocabulary=cfg.vocab_size,
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=graphs,
        frontend=frontend_contract(cfg),
    )
