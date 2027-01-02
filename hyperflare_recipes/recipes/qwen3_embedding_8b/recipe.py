# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU BF16 export of Qwen/Qwen3-Embedding-8B."""

from dataclasses import dataclass
import json
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

MODEL = "Qwen/Qwen3-Embedding-8B"
REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
WEIGHT_BYTES = 15_134_590_976
CONTEXT = 32_768
HIDDEN = 4096
VOCAB = 151_665
LAYERS = 36
INTERMEDIATE = 12_288
HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
EPS = 1e-6

# At 32,768 tokens the SM120 capture pool uses 2,714 MiB. Budget 5 GiB for
# the pool shared by all shapes, graph executables, I/O and rotary tables.
RANKS = MappingProxyType({1: RankCosts(state_row_bytes=0, graph_bytes=5 << 30)})


@dataclass(frozen=True)
class EmbeddingParameters(RecipeParameters):
    def validate(self, context: ParameterContext) -> None:
        if self.speculation is not None:
            raise UsageError(f"{context.alias} cannot generate speculative tokens")
        super().validate(context)


def validate_config(snapshot):
    config = json.loads((snapshot / "config.json").read_text())
    expected = dict(
        model_type="qwen3", hidden_size=HIDDEN, num_hidden_layers=LAYERS,
        intermediate_size=INTERMEDIATE, num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM, vocab_size=VOCAB,
        attention_bias=False, hidden_act="silu", rms_norm_eps=EPS,
        rope_theta=1_000_000, rope_scaling=None, sliding_window=None,
        quantization_config=None,
    )
    for key, value in expected.items():
        if config.get(key) != value:
            raise UsageError(f"{MODEL} requires {key}={value!r}, got {config.get(key)!r}")
    positions = config.get("max_position_embeddings")
    if type(positions) is not int or positions < CONTEXT:
        raise UsageError(f"{MODEL} requires integer max_position_embeddings >= {CONTEXT}, got {positions!r}")


def inspect_replacement(metadata, replacement):
    # Generative Qwen3 checkpoints share the architecture string.
    validate_config(metadata)


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress,
            retain_graphs=False, core_storage=None, ranks=None):
    from .bootstrap import PreparationConfig, capture

    if plan.world_size != 1 or ranks is not None:
        raise UsageError(f"{MODEL} requires a single local GPU")
    config = PreparationConfig(**common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    ))
    return capture(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(0, prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="qwen3_embedding_8b",
    served_model_name=MODEL,
    checkpoints=(Checkpoint(
        alias="qwen3-embedding-8b", repository=MODEL, revision=REVISION,
        architecture="Qwen3ForCausalLM", stored_bytes=WEIGHT_BYTES, device_bytes=WEIGHT_BYTES,
        allow_patterns=("config.json", "model*.safetensors", "model.safetensors.index.json",
                        "tokenizer.json", "tokenizer_config.json"),
    ),),
    context=CONTEXT,
    page_tokens=0,
    parameters=EmbeddingParameters(max_concurrency=32, max_concurrency_limit=32, prefill_chunk=CONTEXT),
    preparation_capabilities=((12, 0),),
    verification_rows=0,
    ranks=RANKS,
    plain_ranks=RANKS,
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
)
