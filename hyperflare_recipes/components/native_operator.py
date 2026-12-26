# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FlashInfer-native operators declared through b12x tuning and scratch planning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
import importlib
from weakref import WeakKeyDictionary

import torch
from b12x.preparation import (
    Knob,
    MemoryRequirements,
    Plan,
    TuningContract,
    custom_plan,
    scratch_buffer_spec,
)
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.scratch import planned_scratch

_REGISTERED_TRITON_DEVICES: WeakKeyDictionary = WeakKeyDictionary()


def is_sm120(device) -> bool:
    """Whether ``device`` is a CUDA device of compute capability 12.0."""
    device = torch.device(device)
    if device.type != "cuda":
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return torch.cuda.get_device_capability(index) == (12, 0)


def is_sm121(device) -> bool:
    """Whether ``device`` is a CUDA device of compute capability 12.1 (GB10)."""
    device = torch.device(device)
    if device.type != "cuda":
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return torch.cuda.get_device_capability(index) == (12, 1)


def is_sm12x(device) -> bool:
    """Whether ``device`` is a Blackwell consumer/desktop CUDA device (SM120 or SM121)."""
    device = torch.device(device)
    if device.type != "cuda":
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return torch.cuda.get_device_capability(index) in ((12, 0), (12, 1))


def load_b12x_symbol(module: str, symbol: str | None = None):
    """Lazily import a b12x module or attribute, returning ``None`` when unavailable."""
    try:
        loaded = importlib.import_module(module)
    except ImportError:
        return None
    if symbol is None:
        return loaded
    return getattr(loaded, symbol, None)


def resolve_scratch(specs, workspace):
    """Allocate or slice caller-owned scratch tensors matching ``specs``."""
    specs = tuple(specs)
    if not specs:
        return []
    values = planned_scratch(specs, workspace)
    return list(values) if isinstance(values, tuple) else [values]


def operand_aligned(tensor: torch.Tensor, align: int) -> bool:
    """Whether ``tensor`` has unit inner stride and ``align``-byte aligned base and outer strides."""
    if tensor.stride(-1) != 1 or tensor.data_ptr() % align:
        return False
    elem = tensor.element_size()
    return all((stride * elem) % align == 0 for stride in tensor.stride()[:-1])


def valid_relative_logits(
    relative_logits: torch.Tensor,
    query: torch.Tensor,
    *,
    rel_extent: int | None = None,
) -> bool:
    """Whether ``relative_logits`` is a unit-stride 3-D BF16 tensor on ``query``'s device."""
    return (
        relative_logits.ndim == 3
        and relative_logits.dtype == torch.bfloat16
        and relative_logits.device == query.device
        and relative_logits.stride(-1) == 1
        and tuple(relative_logits.shape[:2]) == tuple(query.shape[:2])
        and (rel_extent is None or int(relative_logits.shape[2]) == int(rel_extent))
    )


def valid_attention_sink(sink: torch.Tensor, query: torch.Tensor) -> bool:
    """Whether ``sink`` is a unit-stride 1-D or 2-D BF16 per-head sink on ``query``'s device."""
    return (
        sink.ndim in (1, 2)
        and sink.dtype == torch.bfloat16
        and sink.device == query.device
        and sink.stride(-1) == 1
        and int(sink.shape[-1]) == int(query.shape[1])
        and (sink.ndim == 1 or int(sink.shape[0]) in (1, int(query.shape[0])))
    )


def _persistent_example(
    examples,
    role: str,
    attrs: tuple,
    device,
    factory: Callable[[torch.device], torch.Tensor],
) -> torch.Tensor:
    """Normalize ``device`` and deduplicate a persistent tensor in ``examples``."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if examples is not None:
        key = (role, device, *attrs)
        tensor = examples.get(key)
        if tensor is None:
            tensor = examples[key] = factory(device)
        return tensor
    return factory(device)


def persistent_zero_buffer(examples, shape, dtype, device) -> torch.Tensor:
    """Return a persistent zero tensor, deduplicated by ``(device, shape, dtype)`` in ``examples``."""
    shape = tuple(shape)
    return _persistent_example(
        examples,
        "flare.persistent_zeros",
        (shape, dtype),
        device,
        lambda dev: persistent_zeros(shape, dtype, dev),
    )


def persistent_scalar_i32(examples, value: int, device) -> torch.Tensor:
    """Return a persistent 1-element int32 tensor holding ``value``, deduplicated in ``examples``."""
    value = int(value)
    return _persistent_example(
        examples,
        "flare.persistent_scalar_i32",
        (value,),
        device,
        lambda dev: persistent_copy(torch.full((1,), value, dtype=torch.int32, device=dev)),
    )


def compile_triton(kernel, grid, *args, **kwargs):
    """Register the active device's Triton executable cache for reclamation during b12x preparation."""
    from b12x._lib.compile_plan import launch_triton
    from b12x._lib.program_cache import register_program_cache

    program = launch_triton(kernel, grid, *args, **kwargs)
    ordinal = torch.cuda.current_device()
    registered = _REGISTERED_TRITON_DEVICES.get(kernel)
    if registered is None or ordinal not in registered:
        entry = kernel.device_caches.get(ordinal)
        if entry is not None:
            register_program_cache(entry[0])
            _REGISTERED_TRITON_DEVICES.setdefault(kernel, set()).add(ordinal)
    return program


def _tactic(value):
    """Restore tuple tactics after a JSON round trip through the selection cache."""
    if isinstance(value, (list, tuple)):
        return tuple(_tactic(item) for item in value)
    if value is not None and type(value) not in (int, bool, str):
        raise TypeError("native tactics are nested tuples of integers, booleans, and strings")
    return value


@dataclass(frozen=True)
class NativeConfig:
    """One legal launch tactic of a FlashInfer-native kernel."""

    tactic: object

    def __post_init__(self):
        object.__setattr__(self, "tactic", _tactic(self.tactic))

    def to_dict(self):
        return {"tactic": self.tactic}

    @classmethod
    def from_config(cls, payload):
        if set(payload) != {"tactic"}:
            raise ValueError("native kernel configs contain exactly one tactic")
        return cls(payload["tactic"])


def native_contract(*, component_id: str, query_type: type,
                    tactics: Callable[[object], tuple], semantic_version: int = 1) -> TuningContract:
    """Tune one native kernel over ``tactics(query)``, whose first entry is the default.

    ``query_type`` is a frozen dataclass of JSON-compatible fields that fully
    determines the legal tactics; ``tactics`` should be cached by query.
    """
    names = frozenset(field.name for field in fields(query_type))

    def legal(query):
        values = tuple(_tactic(value) for value in tactics(query))
        if not values:
            raise ValueError(f"{component_id} has no legal tactic for {query}")
        return values

    def validate_query(query, device):
        if not isinstance(query, query_type):
            raise TypeError(f"{component_id} queries must be {query_type.__name__}")

    def validate_config(query, config, device):
        if not isinstance(config, NativeConfig):
            raise TypeError(f"{component_id} configs must be NativeConfig")
        if config.tactic not in legal(query):
            raise ValueError(f"{config.tactic!r} is not a legal {component_id} tactic")

    return TuningContract(
        component_id=component_id,
        query_schema_version=1,
        config_schema_version=1,
        query_fields=names,
        config_fields=frozenset({"tactic"}),
        encode_query=lambda query: {name: getattr(query, name) for name in names},
        encode_config=NativeConfig.to_dict,
        decode_config=NativeConfig.from_config,
        validate_query=validate_query,
        validate_config=validate_config,
        default_config=lambda query, device: NativeConfig(legal(query)[0]),
        knobs=(Knob(name="tactic", values=None),),
        parameters=lambda query, device: {"tactic": legal(query)},
        semantic_version=semantic_version,
    )


def native_plan(*, contract: TuningContract, query, device, scratch_bytes: Callable[[object], int],
                materialize: Callable[[object], object],
                compile_jobs: Callable[[object, object], tuple] = lambda tactic, detected: ()) -> Plan:
    """Declare one native operator over a single caller-owned byte buffer.

    ``scratch_bytes(tactic)`` sizes the buffer; ``materialize(tactic)``
    returns the prepared state. FlashInfer kernels build or load when their
    state is materialized, never at declaration. Any Triton programs the
    state launches must come from ``compile_jobs(tactic, detected_device)``,
    since b12x forbids Triton compilation after its compile phase.
    """
    device = torch.device(device)

    def memory(config, detected):
        return MemoryRequirements(scratch=(scratch_buffer_spec(
            contract.component_id, nbytes=scratch_bytes(config.tactic),
            device=torch.device("cuda", detected.ordinal)),))

    return custom_plan(
        contract=contract,
        query=query,
        compile_jobs=lambda config, detected: tuple(compile_jobs(config.tactic, detected)),
        memory_requirements=memory,
        materialize=lambda selection, detected: materialize(selection.config.tactic),
        device=device,
    )
