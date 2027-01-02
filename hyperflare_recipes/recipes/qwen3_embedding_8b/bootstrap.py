# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the stateless ENCODE graph catalog and its text frontend."""

from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch
from b12x.preparation import PreparationSession

from ignition.components.capacity import request_capacity
from ignition.components.completion import COMPLETION_FRAMES, VECTOR_TOKENS_FIELD
from ignition.preparation import contract, runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.encode import encode_server_config
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from hyperflare_recipes.components.weights import transient_storage_context

from .model import encode, load_weights, rotary_tables
from .recipe import CONTEXT, HIDDEN, MODEL, RECIPE, VOCAB, WEIGHT_BYTES, EmbeddingParameters, validate_config

# Eight steps per doubling bound extra packed rows to 12.5% above 512 tokens.
CAPACITIES = (
    *range(32, 256, 32), *range(256, 512, 64),
    *(size for power in range(9, 15)
      for size in range(2**power, 2**(power + 1), 2**(power - 3))),
    CONTEXT,
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: EmbeddingParameters = RECIPE.parameters
    context: int = CONTEXT

    def __post_init__(self):
        if self.context != CONTEXT:
            raise ValueError(f"{MODEL} requires a fixed context of {CONTEXT} tokens")
        if self.prefill_chunk_size != CONTEXT:
            raise ValueError(f"{MODEL} does not support chunked prefill")
        request_capacity(self.max_active)
        if self.max_active > RECIPE.max_concurrency:
            raise ValueError(f"{MODEL} limits concurrency to {RECIPE.max_concurrency}")

    @property
    def speculative_round_shapes(self):
        return ()


def signatures(max_active):
    batch = request_capacity(max_active)
    return {
        f"encode_{size}": GraphSignature(
            kind="encode", batch_capacity=batch, token_capacity=size, packed_token_capacity=size,
            inputs=("token_ids", "positions", "query_lengths", "row_generations"),
            output_bindings=(OutputReadback("embeddings"),),
        )
        for size in reversed(CAPACITIES)
    }


def metadata(snapshot, catalog, max_active, *, shards=()):
    tokenizer = verified_file_asset(snapshot / "tokenizer.json")
    if tokenizer["sha256"] != "83cdf8c3a34f68862319cb1810ee7b1e2c0a44e0864ae930194ddb76bb7feb8d":
        raise ValueError(f"{MODEL} requires its original tokenizer with the end-of-text suffix")
    # The text tokenizer adds <|endoftext|>. Pretokenized inputs already include framing.
    frontend = contract.encode_frontend(single_suffix_tokens=[151643], allow_pretokenized=True)
    graphs = contract.graph_contracts(
        catalog, {"encode": contract.encode_inputs()}, continuation=None,
        outputs={name: [contract.output_binding("embeddings", pb.EMBEDDING_F32)] for name in catalog},
    )
    model = contract.model_contract(input_vocabulary=VOCAB, graphs=graphs, frontend=frontend)
    identity = sha256((snapshot / "config.json").read_bytes())
    identity.update((snapshot / "model.safetensors.index.json").read_bytes())
    identity.update(tokenizer["sha256"].encode())
    for shard in shards:
        identity.update(bytes.fromhex(shard.header_sha256))
    return encode_server_config(
        model_id=MODEL, identity=identity.hexdigest(), served_names=[RECIPE.checkpoints[0].alias],
        model_contract=model, max_sequence_tokens=CONTEXT, max_active=max_active,
        frontend=dict(tokenizer={}, eos_token_ids=[], prompt_encoder=pb.PROMPT_RAW_TEXT),
        assets=dict(tokenizer=tokenizer),
    )


def buffers(max_active, device):
    # Helios retains power-of-two request slots even for a lower admission limit.
    batch = request_capacity(max_active)

    def zeros(*shape, dtype=torch.int32):
        return torch.zeros(shape, dtype=dtype, device=device)

    return dict(
        frame_index=zeros(1), submission_sequence=zeros(1, dtype=torch.int64),
        completion_records=zeros(COMPLETION_FRAMES, batch, VECTOR_TOKENS_FIELD + 1, dtype=torch.int64),
        token_ids=zeros(CONTEXT), positions=zeros(CONTEXT), query_lengths=zeros(batch),
        row_generations=zeros(batch, dtype=torch.int64), embeddings=zeros(batch, HIDDEN, dtype=torch.float32),
    )


@torch.no_grad()
def capture(snapshot, config, *, progress=None, core_storage=None):
    snapshot = Path(snapshot)
    validate_config(snapshot)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    catalog = signatures(config.max_active)
    manifest = inspect_indexed_checkpoint(snapshot)
    server = metadata(snapshot, catalog, config.max_active, shards=manifest.shards)
    with transient_storage_context(core_storage):
        weights = load_weights(manifest, device, progress)
        tables = rotary_tables(snapshot, device)
    buf = buffers(config.max_active, device)
    forwards = {name: partial(encode, weights, tables, buf, sig.packed_token_capacity)
                for name, sig in catalog.items()}

    def materialize():
        for tensor in buf.values():
            tensor.zero_()
        buf["query_lengths"][0] = 1
        buf["row_generations"][0] = 1
        buf["submission_sequence"].fill_(1)

    stream = torch.cuda.Stream(device=device)
    pool = core_storage.graph_pool.id if core_storage is not None else torch.cuda.graph_pool_handle()
    session = PreparationSession(device=device, autotune=False)
    graphs, _ = capture_forwards(
        forwards, catalog, session=session, device=device, stream=stream, pool=pool,
        compile_decoder=False, materialize=materialize, progress=progress,
        retain_graphs=config.retain_graphs, warmup_storage=core_storage,
    )
    session.freeze()
    free, total = torch.cuda.mem_get_info(device)
    return PreparedModel(
        device=device.index, graphs=graphs, signatures=catalog, buffers=buf,
        forwards=forwards, resources=(weights, tables, stream, pool), session=session,
        max_active=config.max_active, server_config=server, export_zero_ranges=storage_ranges(buf),
        rebuild_weights=declare_weights(weights, components=("embed", "norm")),
        memory_report=dict(
            rank=0, world_size=1, device=device.index, weights_bytes=WEIGHT_BYTES, graphs=len(graphs),
            state_rows=0, pages=0, page_bytes=0, page_tokens=0, kv_bytes=0,
            free_device_bytes=free, total_device_bytes=total, headroom_bytes=config.headroom_bytes,
        ),
    )
