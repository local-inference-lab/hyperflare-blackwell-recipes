# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""LiteTree branching speculator configuration, weight containers, and SHA-256 loader.

This module owns the recipe-agnostic 17-tensor FP32 ``litetree/head.safetensors`` weight
schema and optional ``markov_fusion.safetensors`` sidecar consumed by
``hyperflare_recipes.components.litetree``. It is intentionally separate from the
Nemotron-H 19-tensor tree head (``hyperflare_recipes/recipes/nemotron_h/draft_weights.py``),
which includes Mamba/hybrid per-request n-gram Markov inputs (``mk_in.weight``) rather than
a vocabulary-wide ``MarkovFusionSidecar``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import load_file

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .prediction_carry import DEFAULT_MASK_TOKEN_ID

TREEHEAD_TO_HYPERFLARE_MAP: dict[str, str] = {
    "parent_hidden_mix.weight": "M.weight",
    "slot_table": "T",
    "hidden_proj.weight": "Wh.weight",
    "hidden_mlp_proj.weight": "Wm.weight",
    "parent_proj.weight": "Wu.weight",
    "cand_proj.weight": "Wv.weight",
    "none_bias": "bn",
    "repeat_bias": "eq",
    "parent_gain": "g",
    "hidden_gain": "gh",
    "lp_log_scale": "log_a",
    "mlp.0.bias": "mlp.0.bias",
    "mlp.0.weight": "mlp.0.weight",
    "mlp.2.bias": "mlp.2.bias",
    "mlp.2.weight": "mlp.2.weight",
    "neighbor_rank.weight": "q.weight",
    "token_prior.weight": "w.weight",
}


def _checked_bytes(path: Path, expected_sha256: str | None) -> bytes:
    data = path.read_bytes()
    if expected_sha256 is not None:
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected_sha256:
            raise ValueError(
                f"LiteTree SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}"
            )
    return data


def _embedding_raw_sha256(embedding: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for chunk in embedding.detach().split(1024):
        digest.update(memoryview(chunk.contiguous().view(torch.uint8).cpu().numpy()))
    return digest.hexdigest()


def litetree_expected_head_shapes(cfg: "LiteTreeConfig") -> dict[str, tuple[int, ...]]:
    k, d, r, m_h, hid = cfg.top_k, cfg.depth, cfg.rank, cfg.hidden_features, cfg.mlp_dim
    in_dim = 2 * k + 1 + d + (k + 1) + 1 + (k + 1) + m_h
    return {
        "M.weight": (r, r),
        "T": (d, k + 1, k),
        "Wh.weight": (r, cfg.hidden_dim),
        "Wm.weight": (m_h, r),
        "Wu.weight": (r, cfg.embed_dim),
        "Wv.weight": (r, cfg.embed_dim),
        "bn": (d,),
        "eq": (d,),
        "g": (d, r),
        "gh": (d, r),
        "log_a": (d,),
        "mlp.0.bias": (hid,),
        "mlp.0.weight": (hid, in_dim),
        "mlp.2.bias": (k + 2,),
        "mlp.2.weight": (k + 2, hid),
        "q.weight": (1, 2 * (k + 1)),
        "w.weight": (1, cfg.embed_dim),
    }


@dataclass(frozen=True)
class LiteTreeConfig:
    """Geometry contract for a 17-tensor LiteTree head."""

    top_k: int = 20
    embed_dim: int = 5120
    hidden_dim: int = 5120
    depth: int = 15
    rank: int = 512
    mlp_dim: int = 512
    hidden_features: int = 32
    candidate_dropout: float = 0.5
    hidden_dropout: float = 0.1
    mask_token_id: int = DEFAULT_MASK_TOKEN_ID

    @property
    def K(self) -> int:
        return self.top_k

    @classmethod
    def from_dict(
        cls, raw: Mapping[str, Any], *, mask_token_id: int = DEFAULT_MASK_TOKEN_ID
    ) -> "LiteTreeConfig":
        required = ("K", "d_embed", "d_h", "depth", "hid", "m_h", "r")
        missing = [key for key in required if key not in raw]
        if missing:
            raise ValueError(f"litetree/config.json missing required keys: {missing}")
        cfg = cls(
            top_k=int(raw["K"]),
            embed_dim=int(raw["d_embed"]),
            hidden_dim=int(raw["d_h"]),
            depth=int(raw["depth"]),
            rank=int(raw["r"]),
            mlp_dim=int(raw["hid"]),
            hidden_features=int(raw["m_h"]),
            candidate_dropout=float(raw.get("drop", 0.5)),
            hidden_dropout=float(raw.get("drop_h", 0.1)),
            mask_token_id=int(mask_token_id),
        )
        if cfg.top_k < 2 or cfg.top_k > 64:
            raise ValueError(f"LiteTree K must be in [2, 64], got {cfg.top_k}")
        if cfg.depth < 1 or cfg.depth > 64:
            raise ValueError(f"LiteTree depth must be in [1, 64], got {cfg.depth}")
        if (
            min(
                cfg.embed_dim,
                cfg.hidden_dim,
                cfg.rank,
                cfg.mlp_dim,
                cfg.hidden_features,
            )
            < 1
        ):
            raise ValueError("LiteTree dimensions must be positive")
        return cfg

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
        mask_token_id: int = DEFAULT_MASK_TOKEN_ID,
    ) -> "LiteTreeConfig":
        raw = json.loads(_checked_bytes(Path(path), expected_sha256).decode("utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("litetree/config.json must decode to a JSON object")
        return cls.from_dict(raw, mask_token_id=mask_token_id)


@weight_container(("markov_embed", "markov_head", "gate_logits"))
@dataclass(frozen=True)
class MarkovFusionSidecar:
    """Optional rank-R Markov transition fusion sidecar for LiteTree.

    Precision contract: ``markov_embed`` and ``markov_head`` must share a checkpoint dtype in
    ``(torch.bfloat16, torch.float32)`` and are preserved verbatim on load without silent
    downcasting; ``gate_logits`` requires ``torch.float32`` of shape ``(depth,)``.
    """

    markov_embed: torch.Tensor
    markov_head: torch.Tensor
    gate_logits: torch.Tensor

    @property
    def rank(self) -> int:
        return int(self.markov_embed.shape[1])

    @property
    def vocab_size(self) -> int:
        return int(self.markov_embed.shape[0])

    @property
    def depth(self) -> int:
        return int(self.gate_logits.shape[0])


@weight_container(("head", "markov_fusion"))
@dataclass(frozen=True)
class LiteTreeWeights:
    """Persistent zero-offset LiteTree head weights and optional Markov fusion sidecar."""

    config: LiteTreeConfig
    head: dict[str, torch.Tensor]
    markov_fusion: MarkovFusionSidecar | None = None
    manifest_sha256: str | None = None

    @classmethod
    def from_tensors(
        cls,
        config: LiteTreeConfig,
        tensors: Mapping[str, torch.Tensor],
        device: torch.device | str,
        *,
        markov_tensors: Mapping[str, torch.Tensor] | None = None,
        manifest_sha256: str | None = None,
    ) -> "LiteTreeWeights":
        dev = torch.device(device)
        expected = litetree_expected_head_shapes(config)
        if set(tensors.keys()) != set(expected.keys()):
            missing = sorted(set(expected) - set(tensors))
            extra = sorted(set(tensors) - set(expected))
            raise ValueError(
                f"LiteTree head tensor keys mismatch: missing={missing}, unexpected={extra}"
            )
        head: dict[str, torch.Tensor] = {}
        for name, shape in expected.items():
            tensor = tensors[name]
            if tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:
                raise ValueError(
                    f"LiteTree head tensor {name!r} requires FP32 {shape}, got {tensor.dtype} {tuple(tensor.shape)}"
                )
            if not torch.isfinite(tensor).all():
                raise ValueError(
                    f"LiteTree head tensor {name!r} contains non-finite values"
                )
            copied = persistent_copy(
                tensor.detach().to(device=dev, dtype=torch.float32).contiguous()
            )
            record_numeric_tensor(copied)
            head[name] = copied

        markov_fusion = None
        if markov_tensors is not None:
            req_mk = {"markov_embed.weight", "markov_head.weight", "markov_gate_logits"}
            if set(markov_tensors.keys()) != req_mk:
                raise ValueError(
                    f"markov_fusion.safetensors keys must be {sorted(req_mk)}, got {sorted(markov_tensors)}"
                )
            me = markov_tensors["markov_embed.weight"]
            mh = markov_tensors["markov_head.weight"]
            gl = markov_tensors["markov_gate_logits"]
            if me.ndim != 2 or mh.ndim != 2 or me.shape != mh.shape:
                raise ValueError(
                    f"markov_embed and markov_head shape mismatch: {tuple(me.shape)} vs {tuple(mh.shape)}"
                )
            allowed_mk_dtypes = (torch.bfloat16, torch.float32)
            if (
                me.dtype not in allowed_mk_dtypes
                or mh.dtype not in allowed_mk_dtypes
                or me.dtype != mh.dtype
            ):
                raise ValueError(
                    "Markov fusion sidecar weights markov_embed.weight and markov_head.weight require matching "
                    f"checkpoint dtype in (torch.bfloat16, torch.float32), got {me.dtype} and {mh.dtype}"
                )
            if gl.ndim != 1 or int(gl.shape[0]) != config.depth:
                raise ValueError(
                    f"markov_gate_logits must have shape ({config.depth},), got {tuple(gl.shape)}"
                )
            if gl.dtype != torch.float32:
                raise ValueError(f"markov_gate_logits requires FP32, got {gl.dtype}")
            for nm, t in (
                ("markov_embed.weight", me),
                ("markov_head.weight", mh),
                ("markov_gate_logits", gl),
            ):
                if not torch.isfinite(t).all():
                    raise ValueError(
                        f"Markov fusion tensor {nm!r} contains non-finite values"
                    )
            me_p = persistent_copy(me.detach().to(device=dev).contiguous())
            mh_p = persistent_copy(mh.detach().to(device=dev).contiguous())
            gl_p = persistent_copy(gl.detach().to(device=dev).contiguous())
            for t in (me_p, mh_p, gl_p):
                record_numeric_tensor(t)
            markov_fusion = MarkovFusionSidecar(
                markov_embed=me_p, markov_head=mh_p, gate_logits=gl_p
            )

        return cls(
            config=config,
            head=head,
            markov_fusion=markov_fusion,
            manifest_sha256=manifest_sha256,
        )

    @classmethod
    def load(
        cls,
        checkpoint_dir: str | Path,
        device: torch.device | str,
        *,
        mask_token_id: int = DEFAULT_MASK_TOKEN_ID,
        embedding: torch.Tensor | None = None,
        verify_manifest: bool = True,
    ) -> "LiteTreeWeights":
        """Load ``litetree/{config.json,head.safetensors}`` + optional ``markov_fusion.safetensors``."""
        root = Path(checkpoint_dir)
        lt_dir = root / "litetree" if (root / "litetree").is_dir() else root
        cfg_sha = head_sha = manifest_sha = None
        manifest_path = root / "manifest.json"
        if verify_manifest and manifest_path.is_file():
            raw_manifest = manifest_path.read_bytes()
            manifest_sha = hashlib.sha256(raw_manifest).hexdigest()
            manifest = json.loads(raw_manifest.decode("utf-8"))
            digests = manifest.get("files_sha256") or {}
            cfg_sha = digests.get("litetree/config.json")
            head_sha = digests.get("litetree/head.safetensors")
            emb_decl = manifest.get("embedding")
            if (
                embedding is not None
                and isinstance(emb_decl, dict)
                and "raw_tensor_sha256" in emb_decl
            ):
                if list(embedding.shape) != emb_decl.get("shape"):
                    raise ValueError(
                        f"LiteTree embedding shape mismatch: expected {emb_decl.get('shape')}, got {list(embedding.shape)}"
                    )
                actual_emb_sha = _embedding_raw_sha256(embedding)
                if actual_emb_sha != emb_decl["raw_tensor_sha256"]:
                    raise ValueError(
                        "LiteTree target embedding SHA-256 mismatch against manifest.json"
                    )

        cfg = LiteTreeConfig.load(
            lt_dir / "config.json", expected_sha256=cfg_sha, mask_token_id=mask_token_id
        )
        head_bytes = _checked_bytes(lt_dir / "head.safetensors", head_sha)
        head_tensors = load_safetensors_bytes(head_bytes)

        markov_tensors = None
        for cand in (
            lt_dir / "markov_fusion.safetensors",
            root / "markov_fusion.safetensors",
        ):
            if cand.is_file():
                markov_tensors = load_file(str(cand), device="cpu")
                break

        return cls.from_tensors(
            cfg,
            head_tensors,
            device,
            markov_tensors=markov_tensors,
            manifest_sha256=manifest_sha,
        )


__all__ = [
    "LiteTreeConfig",
    "LiteTreeWeights",
    "MarkovFusionSidecar",
    "TREEHEAD_TO_HYPERFLARE_MAP",
    "litetree_expected_head_shapes",
]
