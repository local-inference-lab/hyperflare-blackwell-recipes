# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static and checkpoint-loaded configuration for GLM-5.4 (GlmLoopForConditionalGeneration)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

VOCAB_SIZE = 154_880
PAGE_TOKENS = 64
KV_ROW_BYTES = 576  # Native FP8 E4M3FN D576 MLA: 512 c_kv + 64 k_rope (no FP4 KV cache).
INDEX_RECORD_BYTES = 132  # Planar FlashInfer index page: 128 FP8 key + 4 FP32 scale per token.
CYCLE1_RING_TOKENS = 256  # Power-of-2 ring >= loop_swa_window (128) + verify rollback headroom (128).

IMAGE_START_TOKEN_ID = 154_830
IMAGE_END_TOKEN_ID = 154_831
VIDEO_START_TOKEN_ID = 154_832
VIDEO_END_TOKEN_ID = 154_833
IMAGE_TOKEN_ID = 154_854
VIDEO_TOKEN_ID = 154_855
EOS_TOKEN_IDS = (154_820, 154_827, 154_829)

TEXT_PREFIX = "model.language_model"


@dataclass(frozen=True)
class Glm54Config:
    """Architecture parameters parsed from GLM-5.4 ``config.json``."""

    vocab_size: int = VOCAB_SIZE
    hidden_size: int = 6144
    intermediate_size: int = 12288
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 78
    loop_prelude_layers: int = 26
    loop_layers: int = 28
    loop_coda_layers: int = 24
    loop_cycles: int = 2
    loop_swa_window: int = 128
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    routed_scaling_factor: float = 2.5
    rms_norm_eps: float = 1e-5
    rope_theta: float = 8_000_000.0
    mrope_section: tuple[int, int, int] = (8, 12, 12)
    max_position_embeddings: int = 1_048_576
    num_nextn_predict_layers: int = 1
    attention_bias: bool = False
    indexer_types: tuple[str, ...] = ()
    mlp_layer_types: tuple[str, ...] = ()
    eos_token_ids: tuple[int, ...] = EOS_TOKEN_IDS
    has_vision: bool = True

    def __post_init__(self) -> None:
        if not self.indexer_types:
            # Canonical GLM-5.4 IndexShare schedule: full on L0, L1, L2, then every 4th layer (L6..L74).
            full = {0, 1, 2, *range(6, self.num_hidden_layers, 4)}
            object.__setattr__(
                self,
                "indexer_types",
                tuple("full" if i in full else "shared" for i in range(self.num_hidden_layers)),
            )
        if not self.mlp_layer_types:
            object.__setattr__(
                self,
                "mlp_layer_types",
                tuple("dense" if i < 3 else "sparse" for i in range(self.num_hidden_layers)),
            )
        if len(self.indexer_types) != self.num_hidden_layers:
            raise ValueError("indexer_types length must equal num_hidden_layers")
        if len(self.mlp_layer_types) != self.num_hidden_layers:
            raise ValueError("mlp_layer_types length must equal num_hidden_layers")
        if self.loop_prelude_layers + self.loop_layers + self.loop_coda_layers != self.num_hidden_layers:
            raise ValueError("loop prelude + loop + coda layer counts must sum to num_hidden_layers")
        if self.loop_cycles != 2:
            raise ValueError(f"GLM-5.4 SM103 recipe requires loop_cycles=2, got {self.loop_cycles}")

    @classmethod
    def load(cls, snapshot: Path | str) -> Glm54Config:
        raw = json.loads((Path(snapshot) / "config.json").read_text())
        tc = raw.get("text_config", raw)
        rope = tc.get("rope_parameters", {})
        eos_raw = raw.get("eos_token_id", tc.get("eos_token_id", EOS_TOKEN_IDS))
        eos = tuple(int(x) for x in eos_raw) if isinstance(eos_raw, list) else (int(eos_raw),)
        mrope = tuple(int(x) for x in rope.get("mrope_section", (8, 12, 12)))
        return cls(
            vocab_size=int(tc.get("vocab_size", VOCAB_SIZE)),
            hidden_size=int(tc.get("hidden_size", 6144)),
            intermediate_size=int(tc.get("intermediate_size", 12288)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 2048)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 78)),
            loop_prelude_layers=int(tc.get("loop_prelude_layers", 26)),
            loop_layers=int(tc.get("loop_layers", 28)),
            loop_coda_layers=int(tc.get("loop_coda_layers", 24)),
            loop_cycles=int(tc.get("loop_cycles", 2)),
            loop_swa_window=int(tc.get("loop_swa_window", 128)),
            num_attention_heads=int(tc.get("num_attention_heads", 64)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 64)),
            q_lora_rank=int(tc.get("q_lora_rank", 2048)),
            kv_lora_rank=int(tc.get("kv_lora_rank", 512)),
            qk_nope_head_dim=int(tc.get("qk_nope_head_dim", 192)),
            qk_rope_head_dim=int(tc.get("qk_rope_head_dim", 64)),
            v_head_dim=int(tc.get("v_head_dim", 256)),
            index_n_heads=int(tc.get("index_n_heads", 32)),
            index_head_dim=int(tc.get("index_head_dim", 128)),
            index_topk=int(tc.get("index_topk", 2048)),
            n_routed_experts=int(tc.get("n_routed_experts", 256)),
            n_shared_experts=int(tc.get("n_shared_experts", 1)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", 2.5)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            rope_theta=float(rope.get("rope_theta", 8_000_000.0)),
            mrope_section=(mrope[0], mrope[1], mrope[2]),
            max_position_embeddings=int(tc.get("max_position_embeddings", 1_048_576)),
            num_nextn_predict_layers=int(tc.get("num_nextn_predict_layers", 1)),
            attention_bias=bool(tc.get("attention_bias", False)),
            indexer_types=tuple(str(x) for x in tc.get("indexer_types", ())),
            mlp_layer_types=tuple(str(x) for x in tc.get("mlp_layer_types", ())),
            eos_token_ids=eos,
            has_vision="vision_config" in raw and raw["vision_config"] is not None,
        )

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def kv_row_bytes(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def softmax_scale(self) -> float:
        return float(self.qk_head_dim ** -0.5)

    @property
    def effective_num_hidden_layers(self) -> int:
        return self.loop_prelude_layers + self.loop_cycles * self.loop_layers + self.loop_coda_layers

    @property
    def loop_start(self) -> int:
        return self.loop_prelude_layers

    @property
    def loop_end(self) -> int:
        return self.loop_prelude_layers + self.loop_layers

    def is_loop_layer(self, layer_idx: int) -> bool:
        return self.loop_start <= layer_idx < self.loop_end

    def is_full_indexer(self, layer_idx: int) -> bool:
        return self.indexer_types[layer_idx] == "full"

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.mlp_layer_types[layer_idx] == "sparse"

    @property
    def full_indexer_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if self.is_full_indexer(i))

    @property
    def moe_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if self.is_moe_layer(i))

    @property
    def loop_layer_indices(self) -> tuple[int, ...]:
        return tuple(range(self.loop_start, self.loop_end))
