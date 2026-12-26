# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Load the output-projection factors and the matched LiteTree scorer, not a second decoder."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .solospec_config import DEPTH, FILES, RANK, TOP_K, checked_bytes


HEAD_SHAPES = {
    "M.weight": (512, 512), "T": (DEPTH, TOP_K + 1, TOP_K), "Wh.weight": (512, 5120),
    "Wm.weight": (32, 512), "Wu.weight": (512, 5120), "Wv.weight": (512, 5120),
    "bn": (DEPTH,), "eq": (DEPTH,), "g": (DEPTH, 512), "gh": (DEPTH, 512),
    "log_a": (DEPTH,), "mlp.0.bias": (512,), "mlp.0.weight": (512, 147),
    "mlp.2.bias": (22,), "mlp.2.weight": (22, 512), "q.weight": (1, 42), "w.weight": (1, 5120),
}


def adapter_sites(layers):
    for index, kind in enumerate(layers):
        projection = "linear_attn.out_proj" if kind == "linear_attention" else "self_attn.o_proj"
        yield f"base_model.model.model.layers.{index}.{projection}"


def validate_tensors(tensors, shapes):
    if tensors.keys() != shapes.keys():
        raise ValueError("SoloSpec tensor names do not match the complete projection or head layout")
    for name, shape in shapes.items():
        tensor = tensors[name]
        if tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:
            raise ValueError(f"SoloSpec requires FP32 {name} with shape {shape}")


def validate_embedding(embedding, declaration):
    if (declaration.get("source") != "base_model" or declaration.get("dtype") != "BF16"
            or declaration.get("safetensors_key") != "model.language_model.embed_tokens.weight"
            or list(embedding.shape) != declaration.get("shape") or embedding.dtype != torch.bfloat16):
        raise ValueError("LiteTree requires the declared BF16 target embedding")
    digest = hashlib.sha256()
    for rows in embedding.detach().split(1024):
        digest.update(memoryview(rows.contiguous().view(torch.uint8).cpu().numpy()))
    if digest.hexdigest() != declaration.get("raw_tensor_sha256"):
        raise ValueError("LiteTree target embedding digest mismatch")


@weight_container(("factors", "head"))
@dataclass(frozen=True)
class SoloSpecWeights:
    factors: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    head: dict[str, torch.Tensor]

    @classmethod
    def load(cls, snapshot, config, embedding):
        manifest = config.draft.text
        if (config.layers != ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 16
                or config.text["num_attention_heads"] != 24 or config.text["num_key_value_heads"] != 4
                or (config.vocabulary, config.hidden) != (248320, 5120)):
            raise ValueError("SoloSpec requires the Qwen3.8-27B hybrid decoder geometry")
        validate_embedding(embedding, manifest["embedding"])

        def read(name, shapes):
            tensors = load(checked_bytes(Path(snapshot) / name, manifest["files_sha256"][name]))
            validate_tensors(tensors, shapes)
            loaded = {}
            for key, value in tensors.items():
                tensor = persistent_empty(value.shape, value.dtype, embedding.device).copy_(value)
                record_numeric_tensor(tensor)
                loaded[key] = tensor
            return loaded

        sites = tuple(adapter_sites(config.layers))
        adapter = read(FILES[1], {f"{site}.lora_{side}.weight": shape for site in sites
                                  for side, shape in (("A", (RANK, 6144)), ("B", (5120, RANK)))})
        factors = tuple((adapter[f"{site}.lora_A.weight"], adapter[f"{site}.lora_B.weight"]) for site in sites)
        return cls(factors, read(FILES[3], HEAD_SHAPES))
