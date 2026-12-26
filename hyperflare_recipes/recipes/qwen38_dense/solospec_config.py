# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pinned two-pass Qwen adapter and LiteTree checkpoint contract."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


REPOSITORY = "nvidia/Qwen3.8-27B-SoloSpec"
REVISION = "5c95e259eb0d6cb3b897e8d171566656616a7304"
MANIFEST_SHA256 = "433d43ed62ea21a6a06abdbf675e8731e2fed82cfbf7bfffe3b9599353beffaf"
FILES = ("adapter_config.json", "adapter_model.safetensors", "litetree/config.json", "litetree/head.safetensors")
WEIGHT_BYTES = 4 * (92_274_688 + 8_279_929)
RANK = 128
ALPHA = 256
DEPTH = 31
TOP_K = 20
MASK_ID = 248063  # <|fim_pad|> in the pinned target tokenizer.


def checked_bytes(path: Path, digest: str) -> bytes:
    """Deserialize the same bytes that passed the digest check."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SoloSpec SHA-256 mismatch: {path.name}")
    return data


@dataclass(frozen=True)
class SoloSpecConfig:
    text: dict
    noise_token: int = MASK_ID

    @classmethod
    def load(cls, snapshot, *, target_repository, target_revision, manifest_sha256):
        root = Path(snapshot)
        manifest = json.loads(checked_bytes(root / "manifest.json", manifest_sha256))
        if not isinstance(manifest, dict) or manifest.get("format") != "SoloSpec two-pass LoRA and LiteTree":
            raise ValueError("expected a two-pass SoloSpec manifest")
        if manifest.get("base_model") != dict(repository=target_repository, revision=target_revision, precision="NVFP4"):
            raise ValueError("SoloSpec target repository, revision or precision mismatch")
        # The manifest identifies the weight release, not the Hub revision of its documentation.
        if manifest.get("checkpoint") != dict(repository=REPOSITORY, revision="2e1c77c5e46b2553cb15bafde6ea8a33852eb879"):
            raise ValueError("unexpected SoloSpec weight release")
        if manifest.get("adapter") != dict(config=FILES[0], weights=FILES[1], dtype="float32",
                                           rank=RANK, alpha=ALPHA, tensors=128, parameters=92_274_688):
            raise ValueError("unexpected SoloSpec adapter declaration")
        if manifest.get("litetree") != dict(config=FILES[2], weights=FILES[3], dtype="float32", tensors=17,
                                            parameters=8_279_929, state_dict="named parameters, strict loading"):
            raise ValueError("unexpected LiteTree declaration")
        digests = manifest.get("files_sha256")
        if not isinstance(digests, dict) or set(digests) != set(FILES):
            raise ValueError("SoloSpec requires the matched adapter and LiteTree files")
        adapter = json.loads(checked_bytes(root / FILES[0], digests[FILES[0]]))
        expected = dict(base_model_name_or_path=target_repository, revision=target_revision,
                        peft_type="LORA", task_type="CAUSAL_LM", r=RANK, lora_alpha=ALPHA,
                        target_modules=["o_proj", "out_proj"], inference_mode=True, bias="none",
                        use_dora=False, use_rslora=False, fan_in_fan_out=False, lora_bias=False,
                        lora_dropout=0.0, rank_pattern={}, alpha_pattern={}, modules_to_save=None,
                        layers_to_transform=None, layer_replication=None, exclude_modules=None)
        if not isinstance(adapter, dict) or not expected.items() <= adapter.items():
            raise ValueError("incompatible SoloSpec PEFT output projections")
        head = json.loads(checked_bytes(root / FILES[2], digests[FILES[2]]))
        if head != dict(K=TOP_K, d_embed=5120, d_h=5120, depth=DEPTH, drop=0.5, drop_h=0.1,
                        hid=512, m_h=32, r=512):
            raise ValueError("incompatible LiteTree geometry")
        return cls(manifest)
