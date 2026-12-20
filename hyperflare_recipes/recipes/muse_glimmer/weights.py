# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-local EXL3 (zero-copy Trellis) and BF16 checkpoint weight loading for Muse-Glimmer."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import cached_property
import resource
import sys

import torch

from ignition.preparation.persistent import allocated_tensor_bytes, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container

from hyperflare_recipes.components.trellis_linear import is_exl3_linear_prefix
from hyperflare_recipes.components.weights import DirectWeightLoader, transient_storage_context
from .config import HADAMARD_ALIGNMENT, ModelConfig, VISION_PREFIXES

PREFIX = "model.language_model"


def is_vision_tensor_name(name: str) -> bool:
    """Return True if ``name`` belongs to the vision tower, adapter, or projection."""
    return any(name.startswith(prefix) for prefix in VISION_PREFIXES)


def inspect_vision_preservation(
    weight_map: Mapping[str, object],
    *,
    vision_bits: int = 16,
) -> dict[str, int]:
    """Validate vision tensor quantization against declared ``vision_bits`` (6 or 16).

    For ``vision_bits=16``, raises if any vision tensor is EXL3-quantized.
    For ``vision_bits=6``, accepts EXL3-quantized vision tensors alongside BF16
    non-linear vision tensors. Returns total and EXL3-quantized vision counts.
    """
    if type(vision_bits) is not int or vision_bits not in (6, 16):
        raise ValueError(
            f"Muse-Glimmer EXL3 supports vision_bits in (6, 16) (-vb 6 or -vb 16), got vision_bits={vision_bits!r}"
        )
    vision_names = [name for name in weight_map if is_vision_tensor_name(name)]
    quantized_vision = [
        name for name in vision_names if name.endswith((".trellis", ".suh", ".svh", ".mul1", ".mcg"))
    ]
    if vision_bits == 16 and quantized_vision:
        sample = ", ".join(sorted(quantized_vision)[:4])
        raise ValueError(
            f"Muse-Glimmer EXL3 with vision_bits=16 expects untouched BF16 vision tensors (-vb 16), "
            f"but found {len(quantized_vision)} EXL3 vision tensors (e.g. {sample})"
        )
    return {
        "vision_tensor_count": len(vision_names),
        "quantized_vision_count": len(quantized_vision),
    }


@weight_container(
    (
        "qkv",
        "q_proj",
        "k_proj",
        "v_proj",
        "gate_proj",
        "output",
        "input_norm",
        "post_attention_norm",
        "pre_feedforward_norm",
        "post_feedforward_norm",
        "mlp_gate_up",
        "mlp_gate",
        "mlp_up",
        "mlp_down",
    )
)
@dataclass(frozen=True)
class LayerWeights:
    """One Muse-Glimmer decoder layer's attention, 4 centered norms, and dense SwiGLU weights.

    EXL3 layers keep independent zero-copy ``PreparedTrellis256DenseWeight`` projections
    (``q_proj``, ``k_proj``, ``v_proj``, ``gate_proj``, ``mlp_gate``, ``mlp_up``) because
    ExLlamaV3 gives each linear its own ``suh`` sign vector. BF16 layers pack fused
    ``qkv`` and ``mlp_gate_up`` tensors.
    """

    output: object
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    pre_feedforward_norm: torch.Tensor
    post_feedforward_norm: torch.Tensor
    mlp_down: object
    qkv: torch.Tensor | None = None
    q_proj: object | None = None
    k_proj: object | None = None
    v_proj: object | None = None
    gate_proj: object | None = None
    mlp_gate_up: torch.Tensor | None = None
    mlp_gate: object | None = None
    mlp_up: object | None = None


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    draft: object | None = None
    vision: object | None = None
    scale_scratch: tuple = ()

    @classmethod
    def load(
        cls,
        manifest,
        device,
        *,
        shard,
        progress=None,
        core_storage=None,
        draft_snapshot=None,
        online_mxfp8: bool = False,
    ):
        before = allocated_tensor_bytes(device)
        with (
            transient_storage_context(core_storage),
            MuseGlimmerWeightLoader(manifest, device, shard=shard, progress=progress) as loader,
        ):
            config = loader.config
            if draft_snapshot is not None:
                from .draft_config import DraftConfig

                config = replace(config, draft=DraftConfig.load(draft_snapshot, config))
            first, last = shard.partition(config.hidden, alignment=HADAMARD_ALIGNMENT)
            embedding = loader.load_tensor(
                PREFIX + ".embed_tokens.weight",
                dtype=torch.bfloat16,
                extent=(slice(None), slice(first, last)),
            )
            norm = loader.load_tensor(PREFIX + ".norm.weight", dtype=torch.bfloat16)
            head = loader.load_head()
            layers = tuple(loader.load_layer(i) for i in range(config.layers))
        draft = None
        if draft_snapshot is not None:
            from .draft_weights import DraftWeights

            with transient_storage_context(core_storage):
                draft = DraftWeights.load(
                    draft_snapshot,
                    config.draft,
                    device,
                    shard,
                    progress=progress,
                    online_mxfp8=online_mxfp8,
                )
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=layers,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            draft=draft,
        )


class _SafetensorsSource:
    """Lazy mmap-backed safetensors slice view for hosts where RLIMIT_MEMLOCK < 16 MiB blocks io_uring bounce."""

    def __init__(self, handle, name: str, shape: tuple[int, ...], dtype: torch.dtype, key=()):
        self._handle = handle
        self._name = name
        self._key = key
        self.shape = shape
        self.dtype = dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def element_size(self) -> int:
        return self.dtype.itemsize

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        if self._key:
            raise NotImplementedError("nested slicing on _SafetensorsSource is unsupported")
        # Compute sliced shape cleanly using a zero-byte meta tensor.
        meta_shape = tuple(torch.empty(self.shape, dtype=self.dtype, device="meta")[key].shape)
        return _SafetensorsSource(self._handle, self._name, meta_shape, self.dtype, key=key)

    def read(self) -> torch.Tensor:
        if not self._key:
            return self._handle.get_tensor(self._name)
        return self._handle.get_slice(self._name)[self._key]


class _SafetensorsWeightSession:
    """Drop-in synchronous safetensors reader matching DirectWeightSession's minimal interface."""

    def __init__(self) -> None:
        self.payload_bytes = 0
        self._handles: list = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._handles.clear()
        return False

    def weights(self, paths, *, index_path=None, skip=None, needs_values=None):
        del index_path, needs_values
        from safetensors import safe_open

        # Map safetensors dtype string to torch.dtype.
        dtype_map = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
            "I16": torch.int16,
            "I32": torch.int32,
            "I64": torch.int64,
            "U8": torch.uint8,
            "F8_E4M3": torch.float8_e4m3fn,
        }
        out = {}
        for path in paths:
            handle = safe_open(str(path), framework="pt", device="cpu")
            self._handles.append(handle)
            for name in handle.keys():
                if skip is not None and skip(name):
                    continue
                sl = handle.get_slice(name)
                shape = tuple(int(d) for d in sl.get_shape())
                dtype = dtype_map[str(sl.get_dtype())]
                out[name] = _SafetensorsSource(handle, name, shape, dtype)
        return out

    def __call__(self, destination: torch.Tensor, source: _SafetensorsSource) -> bool:
        data = source.read()
        if data.dtype != destination.dtype:
            data = data.to(destination.dtype)
        destination.copy_(data)
        self.payload_bytes += destination.nbytes
        return True

    def flush(self) -> None:
        pass

    def stats(self) -> dict:
        return {
            "read_mode": "safetensors_mmap",
            "payload_bytes": self.payload_bytes,
            "physical_bytes": self.payload_bytes,
        }


def _memlock_below_bounce_ring() -> bool:
    """Return True when the process RLIMIT_MEMLOCK is strictly below b12x's 16 MiB io_uring bounce ring."""
    try:
        soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    except (AttributeError, OSError, ValueError):
        return False
    return soft != resource.RLIM_INFINITY and soft < (16 << 20)


class MuseGlimmerWeightLoader(DirectWeightLoader):
    """Direct loader for Muse-Glimmer EXL3 (zero-copy Trellis) and BF16 text checkpoints."""

    def __init__(self, manifest, device, *, shard, progress=None, prefixes=None):
        super().__init__(manifest, device, progress=progress, prefixes=prefixes)
        self.config = ModelConfig.load(manifest.snapshot)
        self.shard = shard
        self.config.validate_shard(shard)

    def __enter__(self):
        if not _memlock_below_bounce_ring():
            return super().__enter__()
        if self._stack is not None:
            raise RuntimeError("weight loader context is already open")
        device = torch.device(self.device)
        if device.type != "cuda":
            raise ValueError(f"{type(self).__name__} requires a CUDA device")
        self.device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        stack = ExitStack()
        try:
            if self.progress is not None:
                self._load_stats = stack.enter_context(self._loading_display())
            selected = self._selected_names()
            shards = {self.manifest.tensors[name].shard for name in selected}
            self._session = stack.enter_context(_SafetensorsWeightSession())
            if self._display is not None:
                self._display.source(len(shards))
            paths = [self.manifest.snapshot / shard for shard in sorted(shards)]
            self._sources = dict(
                self._session.weights(paths, skip=lambda name: name not in selected)
            )
            if self._sources.keys() != selected:
                raise ValueError("direct loader tensor coverage differs from the inspected checkpoint")
            if self._display is not None:
                self._display.phase("execute")
            self._stack = stack
            return self
        except BaseException:
            stack.__exit__(*sys.exc_info())
            self._session = None
            self._display = self._load_stats = None
            self._sources.clear()
            raise

    @cached_property
    def quantization(self):
        return {}

    def _selected_names(self):
        all_names = super()._selected_names()
        if self.config.is_exl3:
            inspect_vision_preservation(
                {name: True for name in all_names},
                vision_bits=self.config.exl3.vision_bits,
            )
        return {
            name
            for name in all_names
            if (name.startswith(PREFIX + ".") or name.startswith("lm_head."))
            and not is_vision_tensor_name(name)
        }

    def _load_projection(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        pad_rows_to: int | None = None,
    ):
        if is_exl3_linear_prefix(self._sources, prefix):
            return self.load_trellis_linear(
                prefix,
                rows=rows,
                columns=columns,
                pad_rows_to=pad_rows_to,
            )
        if self.config.is_exl3:
            raise ValueError(
                f"{prefix}: expected EXL3 tensors (.trellis/.suh/.svh) in EXL3 Muse-Glimmer checkpoint"
            )
        return self.load_linear(prefix, rows=rows, columns=columns)

    def load_head(self):
        """Load the untied vocabulary projection shard, handling ExLlamaV3 128-row padding."""
        if is_exl3_linear_prefix(self._sources, "lm_head"):
            first, last, width = self.config.exl3_vocabulary_partition(self.shard)
            return self.load_trellis_linear("lm_head", rows=(first, last), pad_rows_to=width)
        first, last, width = self.config.vocabulary_partition(self.shard)
        head = persistent_zeros((width, self.config.hidden), dtype=torch.bfloat16, device=self.device)
        source = self._sources["lm_head.weight"]
        if source.dtype == torch.bfloat16:
            self._copy(head[: last - first], source[first:last])
            self._session.flush()
        else:
            copied = self.load_tensor("lm_head.weight", dtype=torch.bfloat16, extent=(slice(first, last), slice(None)), temporary=True)
            head[: last - first].copy_(copied)
        return head

    def load_layer(self, layer: int) -> LayerWeights:
        prefix = f"{PREFIX}.layers.{layer}"
        a = self.config.attention(layer)
        q0, q1 = self.shard.partition(a.heads * a.key_dim, alignment=HADAMARD_ALIGNMENT)
        k0, k1 = self.shard.replicated_partition(a.kv_heads)
        kv = (k0 * a.key_dim, k1 * a.key_dim)
        m0, m1 = self.shard.partition(self.config.intermediate, alignment=HADAMARD_ALIGNMENT)
        attn = prefix + ".self_attn"
        mlp = prefix + ".mlp"

        def load_norm(suffix: str) -> torch.Tensor:
            return self.load_tensor(prefix + "." + suffix, dtype=torch.bfloat16)

        input_norm = load_norm("input_layernorm.weight")
        post_attention_norm = load_norm("post_attention_layernorm.weight")
        pre_feedforward_norm = load_norm("pre_feedforward_layernorm.weight")
        post_feedforward_norm = load_norm("post_feedforward_layernorm.weight")

        if self.config.is_exl3:
            return LayerWeights(
                q_proj=self._load_projection(attn + ".q_proj", rows=(q0, q1)),
                k_proj=self._load_projection(attn + ".k_proj", rows=kv),
                v_proj=self._load_projection(attn + ".v_proj", rows=kv),
                gate_proj=self._load_projection(attn + ".gate_proj", rows=(q0, q1)),
                output=self._load_projection(attn + ".o_proj", columns=(q0, q1)),
                input_norm=input_norm,
                post_attention_norm=post_attention_norm,
                pre_feedforward_norm=pre_feedforward_norm,
                post_feedforward_norm=post_feedforward_norm,
                mlp_gate=self._load_projection(mlp + ".gate_proj", rows=(m0, m1)),
                mlp_up=self._load_projection(mlp + ".up_proj", rows=(m0, m1)),
                mlp_down=self._load_projection(mlp + ".down_proj", columns=(m0, m1)),
            )

        qkv = self.load_linear_group(
            tuple(attn + "." + name + "_proj" for name in ("q", "k", "v", "gate")),
            row_ranges=((q0, q1), kv, kv, (q0, q1)),
        )
        mlp_gate_up = self.load_linear_group(
            (mlp + ".gate_proj", mlp + ".up_proj"),
            row_ranges=((m0, m1), (m0, m1)),
        )
        return LayerWeights(
            qkv=qkv,
            output=self.load_linear(attn + ".o_proj", columns=(q0, q1)),
            input_norm=input_norm,
            post_attention_norm=post_attention_norm,
            pre_feedforward_norm=pre_feedforward_norm,
            post_feedforward_norm=post_feedforward_norm,
            mlp_gate_up=mlp_gate_up,
            mlp_down=self.load_linear(mlp + ".down_proj", columns=(m0, m1)),
        )
