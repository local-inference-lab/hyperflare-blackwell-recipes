# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity tests for L2-pinned PreparedVPMarkovShortlists."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight
from hyperflare_recipes.components.vp_markov_shortlists import (
    PreparedVPMarkovShortlists,
    build_markov_coupled_shortlists,
    make_markov_logits_fn,
)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


@pytest.mark.parametrize("parent_mix_k", [1, 2])
@pytest.mark.parametrize("fp8", [False, True])
def test_vp_markov_shortlists_cuda_matches_exact_reference(parent_mix_k: int, fp8: bool):
    """PreparedVPMarkovShortlists matches exact marginal parent mixture reference on CUDA."""
    torch.manual_seed(17 + parent_mix_k)
    device = torch.device("cuda:0")
    batch, depth, vocab, rank, top_k = 2, 4, 1024, 64, 16

    mk_embed = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.25
    raw_head = torch.randn((vocab, rank), dtype=torch.float32, device=device) * 0.25
    if fp8:
        scale = raw_head.abs().amax(dim=1).clamp_min(1e-6) / 448.0
        vals = (raw_head / scale[:, None]).to(torch.float8_e4m3fn).contiguous()
        head = RowScaledFP8MarkovWeight(values=vals, scale=scale.contiguous())
    else:
        head = raw_head.to(torch.bfloat16).contiguous()

    base_logits = torch.randn((batch, depth, vocab), dtype=torch.float32, device=device)
    root_tokens = torch.tensor([5, 42], dtype=torch.int64, device=device)

    vp = PreparedVPMarkovShortlists(
        batch=batch,
        depth=depth,
        local_vocab=vocab,
        vocab_size=vocab,
        top_k=top_k,
        start=0,
        world_size=1,
        device=device,
        markov_embed=mk_embed,
        markov_head=head,
        parent_mix_k=parent_mix_k,
    )
    got_lp, got_ids = vp(base_logits, root_tokens, temperatures=0.9)
    if isinstance(head, torch.Tensor):
        ref_fn = lambda toks: F.linear(F.embedding(toks.to(torch.int64), mk_embed).float(), head.float())
    else:
        ref_fn = make_markov_logits_fn(mk_embed, head)
    ref_lp, ref_ids = build_markov_coupled_shortlists(
        base_logits,
        root_tokens,
        top_k=top_k,
        markov_root_fn=ref_fn,
        parent_mix_k=parent_mix_k,
        temperatures=0.9,
    )
    assert torch.equal(got_ids, ref_ids)
    torch.testing.assert_close(got_lp, ref_lp, rtol=1e-4, atol=1e-4)
