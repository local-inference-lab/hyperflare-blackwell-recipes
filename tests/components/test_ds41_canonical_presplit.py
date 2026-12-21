# SPDX-License-Identifier: Apache-2.0
"""CPU contract and bit-exactness tests for W4A8 canonical_presplit and pool workspace sharing."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.tiered_moe import ops as tiered_ops, packer as tiered_packer
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment
from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap


@pytest.mark.parametrize(
    "n64_repack,hidden,inter",
    [
        (False, 256, 256),
        (True, 256, 192),
    ],
)
def test_w4a8_canonical_presplit_roundtrip_bit_exact(
    n64_repack: bool, hidden: int, inter: int
) -> None:
    """repack_w4a8_weight + unrepack_w4a8_to_logical round-trips bit-exact for standard and canonical_presplit."""
    gen = torch.Generator(device="cpu").manual_seed(4100 + inter + int(n64_repack))
    experts = 3
    w3 = torch.randint(0, 256, (experts, inter, hidden // 2), dtype=torch.uint8, generator=gen)
    w1 = torch.randint(0, 256, (experts, inter, hidden // 2), dtype=torch.uint8, generator=gen)
    w2 = torch.randint(0, 256, (experts, hidden, inter // 2), dtype=torch.uint8, generator=gen)
    w13 = torch.cat((w3, w1), dim=1).contiguous()

    w13_std = tiered_packer.repack_w4a8_weight(
        w13, size_n=2 * inter, size_k=hidden, n64_repack=n64_repack, group_rows=inter, weight_pack="standard"
    )
    w2_std = tiered_packer.repack_w4a8_weight(
        w2, size_n=hidden, size_k=inter, n64_repack=n64_repack, group_rows=hidden, weight_pack="standard"
    )
    w13_pre = tiered_packer.repack_w4a8_weight(
        w13,
        size_n=2 * inter,
        size_k=hidden,
        n64_repack=n64_repack,
        group_rows=inter,
        weight_pack="canonical_presplit",
    )
    w2_pre = tiered_packer.repack_w4a8_weight(
        w2,
        size_n=hidden,
        size_k=inter,
        n64_repack=n64_repack,
        group_rows=hidden,
        weight_pack="canonical_presplit",
    )
    assert not torch.equal(w13_std, w13_pre)
    assert not torch.equal(w2_std, w2_pre)

    r_w3, r_w1, r_w2 = tiered_packer.unrepack_w4a8_to_logical(
        w13_pre,
        w2_pre,
        hidden_size=hidden,
        intermediate_size=inter,
        n64_repack=n64_repack,
        weight_pack="canonical_presplit",
    )
    assert torch.equal(r_w3, w3)
    assert torch.equal(r_w1, w1)
    assert torch.equal(r_w2, w2)

    with pytest.raises(ValueError, match="unsupported W4A8 weight_pack"):
        tiered_packer.repack_w4a8_weight(
            w13, size_n=2 * inter, size_k=hidden, n64_repack=n64_repack, weight_pack="bogus"
        )
    with pytest.raises(TypeError, match="weight_pack must be a str"):
        tiered_packer._normalize_w4a8_weight_pack(123)  # type: ignore[arg-type]


def test_python_and_cuda_canonical_presplit_word_formulas_match_bit_exact() -> None:
    """Verify Python canonical lane + nibble split matches CUDA pack_w4a8_canonical_presplit_word."""
    gen = torch.Generator(device="cpu").manual_seed(9876)
    # Shape: [N, cgrp=4, n8=4] int32 words.
    raw = torch.randint(-0x80000000, 0x7FFFFFFF, (17, 4, 4), dtype=torch.int32, generator=gen)
    py_out = tiered_packer._apply_w4a8_nibble_split_u32(
        tiered_packer._apply_w4a8_canonical_lane_u32(raw)
    )

    def _cuda_pack_word(w_lo: int, w_hi: int, cgrp: int) -> int:
        half_shift = (cgrp & 1) << 4
        u = ((w_lo >> half_shift) & 0xFFFF) | (((w_hi >> half_shift) & 0xFFFF) << 16)
        out = (
            (u & 0x0000000F)
            | ((u & 0x000000F0) << 4)
            | ((u & 0x00000F00) << 8)
            | ((u & 0x0000F000) << 12)
            | ((u & 0x000F0000) >> 12)
            | ((u & 0x00F00000) >> 8)
            | ((u & 0x0F000000) >> 4)
            | (u & 0xF0000000)
        )
        return out - 0x100000000 if out >= 0x80000000 else out

    for idx in range(raw.shape[0]):
        for cgrp in range(4):
            lo_cgrp = cgrp >> 1
            for n8 in range(4):
                w_lo = int(raw[idx, lo_cgrp, n8].item()) & 0xFFFFFFFF
                w_hi = int(raw[idx, lo_cgrp + 2, n8].item()) & 0xFFFFFFFF
                assert int(py_out[idx, cgrp, n8].item()) == _cuda_pack_word(w_lo, w_hi, cgrp)


def test_tiered_moe_canonical_presplit_ops_and_attachment_identity() -> None:
    """TieredMoe ops default canonical_presplit=0 and TieredMoeAttachment identity tracks weight_pack."""
    # TieredMoe ops accept canonical_presplit default 0.
    assert inspect.signature(tiered_ops._op_tile_prepare._init_fn).parameters["canonical_presplit"].default == 0
    assert inspect.signature(tiered_ops._op_wait_and_gather._init_fn).parameters["canonical_presplit"].default == 0

    # TieredMoeAttachment identity omits tiered_moe_weight_pack for standard and includes it for canonical_presplit.
    layout_obj = SimpleNamespace(
        lcm_shards=12,
        atoms_per_expert=4,
        atom_bytes=1024,
        sfb_aligned_bytes=0,
        n64_repack=False,
        weight_pack="standard",
        csf_resident_scales=False,
    )
    att = object.__new__(TieredMoeAttachment)
    att.params = SimpleNamespace(
        enabled=True,
        predictor="none",
        predictor_weights=None,
        fetch_knapsack=False,
        share_expert_slabs=False,
        canonical_atoms=True,
    )
    att.config = SimpleNamespace(lcm_shards=12, model_tag="deepseek41", world_size=3)
    att.packer = SimpleNamespace(layout=layout_obj, uses_canonical_atoms=True)
    att.identity_fields_for = lambda *_a, **_kw: {"tiered_moe_offload": "none"}
    assert "tiered_moe_weight_pack" not in att.identity_fields()
    layout_obj.weight_pack = "canonical_presplit"
    assert att.identity_fields()["tiered_moe_weight_pack"] == "canonical_presplit"

    # Bootstrap skips canonical atom resolution on non-primary tuning replicas (index > 0).
    src = Path(inspect.getsourcefile(ds_bootstrap)).read_text()
    assert "if config.tuning_replica is None or config.tuning_replica.index == 0:" in src
