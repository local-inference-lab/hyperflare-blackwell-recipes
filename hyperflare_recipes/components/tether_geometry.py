# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validated Zero-KV Tether block-drafter configuration and target state contract."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path



@dataclass(frozen=True)
class TetherConfig:
    """Validated Zero-KV Tether drafter geometry and target layer bindings."""

    text: dict
    tether_version: int
    hidden_size: int
    hc_count: int
    d_draft: int
    intermediate_size: int
    layers: int
    block_size: int
    default_block_size: int
    target_kv_layer_ids: tuple[int, ...]
    target_num_kv_heads: int
    target_head_dim: int
    cross_num_q_heads: int
    self_num_heads: int
    self_head_dim: int
    rotary_dim: int
    rope_theta: float
    kv_window_size: int
    kv_sink_tokens: int
    rms_norm_eps: float
    vocab_size: int
    use_gdn_state_readout: bool
    target_gdn_layer_ids: tuple[int, ...]
    target_gdn_num_k_heads: int
    target_gdn_num_v_heads: int
    target_gdn_head_k_dim: int
    target_gdn_head_v_dim: int
    use_dynamic_conv: bool
    conv_kernel_size: int
    conv_group_size: int
    use_trilinear_selector: bool
    selector_rank: int
    selector_top_k: int
    use_ple_ngram: bool
    ple_embed_dim: int
    eos_token_id: int
    split_swiglu_proj: bool

    @property
    def noise_token(self) -> int:
        return self.eos_token_id

    @property
    def conv_channels(self) -> int:
        if not self.use_dynamic_conv:
            return 0
        return 2 * self.conv_kernel_size * (self.d_draft // self.conv_group_size)

    @classmethod
    def load(
        cls,
        snapshot: Path | str,
        *,
        target_hidden: int,
        target_vocabulary: int,
        target_hc_count: int,
        target_qsa_layers: tuple[int, ...],
        target_gdn_layers: tuple[int, ...],
        target_kv_heads: int,
        target_head_dim: int,
        target_gdn_k_heads: int,
        target_gdn_v_heads: int,
    ) -> TetherConfig:
        raw = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(
            raw,
            target_hidden=target_hidden,
            target_vocabulary=target_vocabulary,
            target_hc_count=target_hc_count,
            target_qsa_layers=target_qsa_layers,
            target_gdn_layers=target_gdn_layers,
            target_kv_heads=target_kv_heads,
            target_head_dim=target_head_dim,
            target_gdn_k_heads=target_gdn_k_heads,
            target_gdn_v_heads=target_gdn_v_heads,
        )

    @classmethod
    def from_dict(
        cls,
        raw: dict,
        *,
        target_hidden: int,
        target_vocabulary: int,
        target_hc_count: int,
        target_qsa_layers: tuple[int, ...],
        target_gdn_layers: tuple[int, ...],
        target_kv_heads: int,
        target_head_dim: int,
        target_gdn_k_heads: int,
        target_gdn_v_heads: int,
    ) -> TetherConfig:
        if raw.get("model_type") != "qwen4_tether" and "Qwen4TetherModel" not in (raw.get("architectures") or ()):
            raise ValueError("Tether draft checkpoint requires model_type='qwen4_tether' or Qwen4TetherModel")
        version = int(raw.get("tether_version", 2))
        if version not in (2, 3, 4):
            raise ValueError(f"Flare Tether supports tether_version in (2, 3, 4), got {version}")
        if not bool(raw.get("use_trilinear_selector", False)):
            raise ValueError("Flare Tether requires use_trilinear_selector=True checkpoints")

        hidden_size = int(raw["hidden_size"])
        hc_count = int(raw.get("hc_count", 4))
        vocab_size = int(raw["vocab_size"])
        if hidden_size != target_hidden:
            raise ValueError(f"Tether hidden_size {hidden_size} disagrees with target {target_hidden}")
        if hc_count != target_hc_count:
            raise ValueError(f"Tether hc_count {hc_count} disagrees with target {target_hc_count}")
        if vocab_size != target_vocabulary:
            raise ValueError(f"Tether vocab_size {vocab_size} disagrees with target {target_vocabulary}")

        d_draft = int(raw["d_draft"])
        intermediate_size = int(raw["intermediate_size"])
        layers = int(raw["num_draft_layers"])
        max_block_size = int(raw.get("max_block_size", 8))
        default_block_size = int(raw.get("default_block_size", max_block_size))
        if layers < 1 or d_draft <= 0 or d_draft % 64 != 0 or intermediate_size <= 0 or intermediate_size % 64 != 0:
            raise ValueError("Tether d_draft and intermediate_size must be positive multiples of 64")
        if d_draft != 2048 or layers != 5 or intermediate_size != 4096 or raw.get("use_anchor_residual"):
            raise ValueError("Qwen4 Tether requires five 2048-wide layers with 4096-wide MLPs and a pre-head norm")
        if not 2 <= max_block_size <= 8 or not 1 <= default_block_size <= max_block_size:
            raise ValueError(f"Tether max_block_size must be in [2, 8], got {max_block_size}")

        kv_layer_ids = tuple(int(x) for x in raw["target_kv_layer_ids"])
        if len(kv_layer_ids) != layers or any(lid not in target_qsa_layers for lid in kv_layer_ids):
            raise ValueError(
                f"Tether target_kv_layer_ids {kv_layer_ids} must match {layers} target QSA layers in {target_qsa_layers}"
            )
        kv_heads = int(raw.get("target_num_kv_heads", 2))
        head_dim = int(raw.get("target_head_dim", 256))
        cross_q_heads = int(raw.get("cross_num_q_heads", 8))
        if kv_heads != target_kv_heads or head_dim != target_head_dim:
            raise ValueError("Tether target KV head geometry disagrees with target QSA geometry")
        if cross_q_heads < kv_heads or cross_q_heads % kv_heads != 0:
            raise ValueError("Tether cross_num_q_heads must be a positive multiple of target_num_kv_heads")

        self_heads = int(raw["self_num_heads"])
        self_head_dim = int(raw["self_head_dim"])
        if self_heads * self_head_dim != d_draft:
            raise ValueError("Tether self_num_heads * self_head_dim must equal d_draft")

        rotary_dim = int(raw.get("rotary_dim", 64))
        rope_theta = float(raw.get("rope_theta", 10_000_000.0))
        if rotary_dim != 64 or rope_theta != 10_000_000.0:
            raise ValueError(f"invalid Tether rotary_dim {rotary_dim}")

        kv_window_size = int(raw.get("kv_window_size", 1024))
        kv_sink_tokens = int(raw.get("kv_sink_tokens", 0))
        if kv_window_size < 32 or kv_window_size % 32 != 0:
            raise ValueError("Tether kv_window_size must be a multiple of 32 >= 32")
        if not 0 <= kv_sink_tokens < kv_window_size:
            raise ValueError("Tether kv_sink_tokens must be in [0, kv_window_size)")

        use_gdn = bool(raw.get("use_gdn_state_readout", False))
        gdn_layer_ids = tuple(int(x) for x in raw.get("target_gdn_layer_ids", ()))
        gdn_k_heads = int(raw.get("target_gdn_num_k_heads", target_gdn_k_heads))
        gdn_v_heads = int(raw.get("target_gdn_num_v_heads", target_gdn_v_heads))
        gdn_k_dim = int(raw.get("target_gdn_head_k_dim", 128))
        gdn_v_dim = int(raw.get("target_gdn_head_v_dim", 128))
        if use_gdn:
            if len(gdn_layer_ids) != layers or any(lid not in target_gdn_layers for lid in gdn_layer_ids):
                raise ValueError(
                    f"Tether target_gdn_layer_ids {gdn_layer_ids} must match {layers} target GDN layers in {target_gdn_layers}"
                )
            if (
                gdn_k_heads != target_gdn_k_heads
                or gdn_v_heads != target_gdn_v_heads
                or gdn_k_dim != 128
                or gdn_v_dim != 128
            ):
                raise ValueError("Tether GDN head dimensions disagree with target GDN state")

        use_conv = bool(raw.get("use_dynamic_conv", False))
        conv_k = int(raw.get("conv_kernel_size", 2))
        conv_g = int(raw.get("conv_group_size", 16))
        if use_conv and (conv_k != 2 or conv_g != 16):
            raise ValueError("Tether dynamic conv requires conv_kernel_size=2 and conv_group_size=16")

        selector_rank = int(raw.get("selector_rank", 256))
        selector_top_k = int(raw.get("selector_top_k", 16))
        if selector_rank <= 0 or (selector_rank & (selector_rank - 1)) != 0:
            raise ValueError("Tether selector_rank must be a positive power of two")
        if not 1 <= selector_top_k <= 64:
            raise ValueError("Tether selector_top_k must be in [1, 64]")

        if raw.get("use_ple_ngram") and (raw.get("ple_embed_dim", hidden_size) != hidden_size
                                          or raw.get("eos_token_id", 248044) != 248044):
            raise ValueError("Tether PLE embedding width and EOS must match the Qwen4 table")
        text = {
            **raw,
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            "intermediate_size": intermediate_size,
            "rms_norm_eps": float(raw.get("rms_norm_eps", 1e-6)),
            "dflash_config": {
                "block_size": max_block_size,
                "conv_kernel_size": conv_k,
                "conv_group_size": conv_g,
                "selector_rank": selector_rank,
                "selector_top_k": selector_top_k,
            },
        }
        return cls(
            text=text,
            tether_version=version,
            hidden_size=hidden_size,
            hc_count=hc_count,
            d_draft=d_draft,
            intermediate_size=intermediate_size,
            layers=layers,
            block_size=max_block_size,
            default_block_size=default_block_size,
            target_kv_layer_ids=kv_layer_ids,
            target_num_kv_heads=kv_heads,
            target_head_dim=head_dim,
            cross_num_q_heads=cross_q_heads,
            self_num_heads=self_heads,
            self_head_dim=self_head_dim,
            rotary_dim=rotary_dim,
            rope_theta=rope_theta,
            kv_window_size=kv_window_size,
            kv_sink_tokens=kv_sink_tokens,
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            vocab_size=vocab_size,
            use_gdn_state_readout=use_gdn,
            target_gdn_layer_ids=gdn_layer_ids,
            target_gdn_num_k_heads=gdn_k_heads,
            target_gdn_num_v_heads=gdn_v_heads,
            target_gdn_head_k_dim=gdn_k_dim,
            target_gdn_head_v_dim=gdn_v_dim,
            use_dynamic_conv=use_conv,
            conv_kernel_size=conv_k,
            conv_group_size=conv_g,
            use_trilinear_selector=True,
            selector_rank=selector_rank,
            selector_top_k=selector_top_k,
            use_ple_ngram=bool(raw.get("use_ple_ngram", False)),
            ple_embed_dim=int(raw.get("ple_embed_dim", hidden_size)),
            eos_token_id=int(raw.get("eos_token_id", 248044)),
            split_swiglu_proj=bool(raw.get("split_swiglu_proj", False)),
        )

    @staticmethod
    def validate_world_size(world_size: int | None) -> None:
        if world_size not in (None, 1):
            raise ValueError("Tether requires unsharded target state on one GPU (TP1)")

    def validate_context(self, context: int) -> None:
        if type(context) is not int or context <= 0:
            raise ValueError("Tether context length must be a positive integer")
