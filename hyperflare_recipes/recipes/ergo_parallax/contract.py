# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, continuation storage, and frontend contract for Ergo."""

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.sampling_grammar import bind_sampling_grammar_contract

from .config import PAGE_TOKENS
from .frontend import FRONTEND


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int,
    draft_lag: int | None = None,
    page_tokens: int = PAGE_TOKENS,
    regions=(),
):
    """Assemble the v3 Ignition serving contract for Ergo."""
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()}}
    bind_sampling_grammar_contract(inputs)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view(
                "state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes
            ),
            lag_tokens=draft_lag,
        )
    )
    pending = c.state_view("request_pending_token", 8)
    graphs = c.graph_contracts(
        signatures, inputs, continuation=continuation, pending=pending, cursor=cursor
    )
    return c.model_contract(
        vocabulary=vocabulary,
        input_vocabulary=vocabulary,
        page_tokens=page_tokens,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=graphs,
        frontend=FRONTEND,
    )
