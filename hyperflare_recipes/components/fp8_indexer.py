# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FP8 sparse selection with prepared quantization and caller-owned pages."""

from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl
from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer import glm_pool, write_glm_pool as _write_pool
from b12x.preparation import PreparedCall

from hyperflare_recipes.components import sm103
from hyperflare_recipes.components.indexer import PreparedSparseIndexer
from hyperflare_recipes.components.indexer_sm103 import Sm103SparseIndexer
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tuning import declare, register_finalizer


@triton.jit
def _write_keys(Keys, Cache, ScaleCache, Slots, stride, HADAMARD: tl.constexpr, POWER_OF_TWO_SCALE: tl.constexpr):
    row = tl.program_id(0)
    dim = tl.arange(0, 128)
    slot = tl.load(Slots + row)
    values = tl.load(Keys + row * 128 + dim)
    _write_pool(Cache, ScaleCache, slot, values, dim, dim < 128, slot >= 0,
                stride, 64, 128, 448.0, HADAMARD=HADAMARD, POWER_OF_TWO_SCALE=POWER_OF_TWO_SCALE)


@triton.jit
def _norm_and_write_keys(
    RawKeys,
    Weight,
    Bias,
    NormOut,
    Cache,
    ScaleCache,
    Slots,
    raw_stride,
    out_stride,
    cache_stride,
    eps,
    HADAMARD: tl.constexpr,
    POWER_OF_TWO_SCALE: tl.constexpr,
    WRITE_OUT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dim = tl.arange(0, 128)
    slot = tl.load(Slots + row)
    key = tl.load(RawKeys + row * raw_stride + dim).to(tl.float32)
    mean = tl.sum(key, axis=0) * (1.0 / 128.0)
    centered = key - mean
    variance = tl.sum(centered * centered, axis=0) * (1.0 / 128.0)
    w = tl.load(Weight + dim).to(tl.float32)
    b = tl.load(Bias + dim).to(tl.float32)
    normed = (centered * tl.rsqrt(variance + eps) * w + b).to(tl.bfloat16)
    if WRITE_OUT:
        tl.store(NormOut + row * out_stride + dim, normed)
    _write_pool(
        Cache,
        ScaleCache,
        slot,
        normed,
        dim,
        dim < 128,
        slot >= 0,
        cache_stride,
        64,
        128,
        448.0,
        HADAMARD=HADAMARD,
        POWER_OF_TWO_SCALE=POWER_OF_TWO_SCALE,
    )


def norm_and_write_fp8_index_keys(raw_keys, weight, bias, eps, slots, cache, *, hadamard, power_of_two, out=None):
    """Fused FP32 LayerNorm(128) + BF16 round + FP8 index key cache write."""
    write_out = out is not None
    norm_out = raw_keys if out is None else out
    torch.library.wrap_triton(_norm_and_write_keys)[(raw_keys.shape[0],)](
        raw_keys,
        weight,
        bias,
        norm_out,
        cache.view(torch.float8_e4m3fn),
        cache.view(torch.float32),
        slots,
        raw_keys.stride(0),
        norm_out.stride(0),
        cache.stride(0),
        float(eps),
        HADAMARD=hadamard,
        POWER_OF_TWO_SCALE=power_of_two,
        WRITE_OUT=write_out,
        num_warps=4,
    )


@triton.jit
def _quantize_queries_and_weights_kernel(
    q,
    raw_weights,
    q_out,
    scale_out,
    weights_out,
    rows,
    pre_scale,
    weight_norm,
    HEAD_DIM: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_R: tl.constexpr,
    APPLY_PRE_SCALE: tl.constexpr,
):
    """Fused FP8 query quantization + BF16 head weight scaling (bitwise match to copy+mul+quant)."""
    pid = tl.program_id(0)
    row = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = row < rows
    dim = tl.arange(0, HEAD_DIM)
    x = tl.load(
        q + row[:, None] * HEAD_DIM + dim[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    scale = tl.exp2(tl.ceil(tl.log2(absmax / FP8_MAX)))
    quantized = tl.minimum(tl.maximum(x / scale[:, None], -FP8_MAX), FP8_MAX)
    tl.store(
        q_out + row[:, None] * HEAD_DIM + dim[None, :],
        quantized,
        mask=row_mask[:, None],
    )
    tl.store(scale_out + row, scale, mask=row_mask)
    w = tl.load(raw_weights + row, mask=row_mask, other=0.0).to(tl.float32)
    if APPLY_PRE_SCALE:
        w = (w * pre_scale).to(tl.bfloat16).to(tl.float32)
    w = w * weight_norm
    w = w * scale
    w = w * (1.0 / 64.0)
    tl.store(weights_out + row, w, mask=row_mask)


def write_fp8_index_keys(keys, slots, cache, *, hadamard, power_of_two):
    """Write owner-local keys independently of the cache used for query selection."""
    torch.library.wrap_triton(_write_keys)[(keys.shape[0],)](
        keys, cache.view(torch.float8_e4m3fn), cache.view(torch.float32),
        slots, cache.stride(0), HADAMARD=hadamard, POWER_OF_TWO_SCALE=power_of_two, num_warps=4)


class PreparedFP8Indexer:
    """Quantize BF16 queries/keys and select from planar 64-record FP8 pages.

    Hadamard rotation and power-of-two key scales are enabled by default.
    Identity transforms and ordinary FP32 key scales can be declared explicitly.
    Query scales remain powers of two for either transform.

    Query scales are folded into FP32 head weights. B12x's prepared query
    operation includes normalization for 32 heads, so the input weight copy
    compensates for the declared head count before that operation runs.
    The default scales raw weights by ``1 / sqrt(heads)``; an explicit
    ``head_weight_scale`` replaces that multiplier. Already normalized gates
    use one, yielding ``weights * query_scale / sqrt(128)`` in FP32.
    ``prefill_records_per_call`` bounds each sequential candidate window and
    its score workspace; all declared cache records participate in selection.
    """

    def __init__(self, query, weights, cache, pages, lengths, active, output, *,
                 mode, session, name, workspace, buffers=None, prefill_records_per_call=None, topk=512, scores=None,
                 head_weight_scale=None, hadamard=True, key_power_of_two=True, examples=None, example_role=None,
                 selector_cls=PreparedSparseIndexer):
        if type(hadamard) is not bool or type(key_power_of_two) is not bool:
            raise ValueError("FP8 Hadamard and key power-of-two declarations must be booleans")
        if head_weight_scale is not None and (type(head_weight_scale) not in (int, float)
                or not math.isfinite(head_weight_scale) or head_weight_scale <= 0):
            raise ValueError("FP8 head-weight scale must be a finite positive scalar")
        if prefill_records_per_call is not None and (type(prefill_records_per_call) is not int
                                                     or prefill_records_per_call <= 0):
            raise ValueError("FP8 prefill record capacity per call must be a positive integer")
        if type(topk) is not int or topk <= 0 or output.shape != (query.shape[0], topk):
            raise ValueError("FP8 selection output must match a positive top-k capacity")
        rows, heads, width = query.shape
        if width != 128 or query.dtype != torch.bfloat16 or cache.shape[1] != 64 * 132:
            raise ValueError("FP8 indexing requires BF16 128-channel queries and 64-record pages")
        self.query, self.weights, self.cache = query, weights, cache
        self.hadamard, self.key_power_of_two = hadamard, key_power_of_two
        if examples is not None and (not isinstance(example_role, str) or not example_role):
            raise ValueError("shared indexer declarations require an explicit operand role")

        def zeros(role, shape, dtype):
            if examples is not None:
                return declaration_tensor(examples, example_role + "." + role, shape, dtype, query.device)
            return (torch.zeros(shape, dtype=dtype, device=query.device) if buffers is None
                    else buffers.zeros(shape, dtype))
        self.quantized = zeros("quantized", query.shape, torch.float8_e4m3fn)
        self.scales = zeros("scales", (rows, heads), torch.float32)
        self.scaled_weights = zeros("scaled_weights", (rows, heads), torch.float32)
        self.weight_normalization = ((32 / heads) ** 0.5 if head_weight_scale is None
                                     else 32 ** 0.5 * head_weight_scale)
        self.query_outputs = (self.quantized.view(-1, 128), self.scales.view(-1),
                              self.scaled_weights.view(-1))
        self.query_arguments = (query.view(-1, 128), *self.query_outputs)
        self.query_plan = glm_pool.plan_queries(*self.query_arguments, hadamard=hadamard)
        query_arguments = self.query_arguments
        declare(session, (self.query_plan.request(name=name + ".query",
            prepare_call=lambda state: PreparedCall(run=lambda: state.quantize(*query_arguments))),))
        self.pages = pages
        self.packed_pages = (pages if mode == "prefill" or (pages.is_contiguous() and pages.dtype == torch.int32)
                             else zeros("packed_pages", pages.shape, torch.int32))
        caps = dsa_indexer.Caps(device=query.device, num_q_heads=heads, max_q_rows=rows,
            max_page_table_width=pages.shape[1], topk=topk, mode=mode,
            supertile_k=(min(prefill_records_per_call, pages.shape[1] * 64)
                         if mode == "prefill" and prefill_records_per_call is not None else 0))
        self._selector_cls = selector_cls
        self.selection = selector_cls(self.quantized, self.scaled_weights, cache,
            self.packed_pages, lengths, active, output, caps=caps, session=session,
            name=name + ".select", workspace=workspace, scores=scores)

    def rebind_cache(self, cache):
        self.cache = cache
        self.selection.rebind_cache(cache)

    def write_keys(self, keys, slots):
        write_fp8_index_keys(keys, slots, self.cache,
                            hadamard=self.hadamard, power_of_two=self.key_power_of_two)

    def functional(self, *, session, dynamic_cache=False):
        self.dynamic_cache = dynamic_cache
        self.query_layout = tuple(self.query.shape)
        self.copy_pages = self.packed_pages is not self.pages
        self.selection.functional(session=session)
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.query = self.weights = self.quantized = self.scales = self.scaled_weights = None
        self.query_arguments = self.query_outputs = self.pages = self.packed_pages = None
        if self.dynamic_cache:
            self.cache = None
            if self._selector_cls is PreparedSparseIndexer:
                self.selection.inputs["index_k_cache"] = None
            else:
                self.selection.cache = None

    def __call__(self, query=None, weights=None, pages=None, lengths=None, active=None, *, cache=None):
        output, _, _ = self._run(query, weights, pages, lengths, active, cache=cache)
        return output

    def _run(self, query=None, weights=None, pages=None, lengths=None, active=None, *, cache=None):
        output, quantized, _, scaled_weights = self._run_observed(query, weights, pages, lengths, active, cache=cache)
        return output, quantized, scaled_weights

    def _run_observed(self, query=None, weights=None, pages=None, lengths=None, active=None, *, cache=None,
                      raw_pre_scale=None):
        if self.query is None:
            rows, heads, _ = self.query_layout
            quantized = torch.empty(self.query_layout, dtype=torch.float8_e4m3fn, device=query.device)
            scales = torch.empty((rows, heads), dtype=torch.float32, device=query.device)
            scaled_weights = torch.empty((rows, heads), dtype=torch.float32, device=query.device)
            if (not self.hadamard and weights.dtype == torch.bfloat16 and weights.is_contiguous()
                    and query.is_contiguous() and query.dtype == torch.bfloat16):
                total_rows = rows * heads
                torch.library.wrap_triton(_quantize_queries_and_weights_kernel)[(triton.cdiv(total_rows, 4),)](
                    query.view(-1, 128),
                    weights.view(-1),
                    quantized.view(-1, 128),
                    scales.view(-1),
                    scaled_weights.view(-1),
                    total_rows,
                    float(1.0 if raw_pre_scale is None else raw_pre_scale),
                    float(self.weight_normalization),
                    HEAD_DIM=128,
                    FP8_MAX=448.0,
                    BLOCK_R=4,
                    APPLY_PRE_SCALE=raw_pre_scale is not None,
                    num_warps=1,
                )
            else:
                if raw_pre_scale is not None:
                    weights = weights * raw_pre_scale
                scaled_weights.copy_(weights)
                scaled_weights.mul_(self.weight_normalization)
                glm_pool.quantize_queries(query.view(-1, 128), quantized.view(-1, 128), scales.view(-1),
                                          scaled_weights.view(-1), plan=self.query_plan)
            output = self.selection(quantized, scaled_weights, pages.clone() if self.copy_pages else pages,
                                    lengths, active, cache=cache)
            return output, quantized, scales, scaled_weights
        query = self.query if query is None else query
        weights = self.weights if weights is None else weights
        self.scaled_weights.copy_(weights)
        self.scaled_weights.mul_(self.weight_normalization)
        glm_pool.quantize_queries(query.view(-1, 128), *self.query_outputs, plan=self.query_plan)
        if self.packed_pages is not self.pages:
            self.packed_pages.copy_(self.pages)
        return self.selection(), self.quantized, self.scales, self.scaled_weights


# ---------------------------------------------------------------------------
# GlmMoeDsa Shared FP8 DSA Indexer (32 heads x 128 dim, LayerNorm BEFORE RoPE)
# ---------------------------------------------------------------------------


GLM_DSA_INDEX_HEADS = 32
GLM_DSA_INDEX_DIM = 128
GLM_DSA_ROPE_DIM = 64
GLM_DSA_TOPK = 2048
GLM_DSA_INDEX_RECORD_BYTES = 132
GLM_DSA_MLA_RECORD_BYTES = 656
GLM_DSA_PAGE_TOKENS = 64


@dataclass(frozen=True)
class GlmDsaIndexerSchedule:
    """Layerwise full/shared DSA indexer schedule and exact KV byte accounting."""

    target_types: tuple[str, ...]
    mtp_type: str | None
    index_share_for_mtp_iteration: bool

    @property
    def num_target_layers(self) -> int:
        return len(self.target_types)

    @property
    def full_target_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.target_types) if kind == "full")

    @property
    def shared_target_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.target_types) if kind == "shared")

    def allocates_index_cache(self, layer_idx: int) -> bool:
        if 0 <= layer_idx < len(self.target_types):
            return self.target_types[layer_idx] == "full"
        if layer_idx == len(self.target_types) and self.mtp_type is not None:
            return self.mtp_type == "full"
        raise IndexError(f"layer index {layer_idx} out of range")

    @property
    def num_mla_caches(self) -> int:
        return len(self.target_types) + (1 if self.mtp_type is not None else 0)

    @property
    def num_index_caches(self) -> int:
        return len(self.full_target_layers) + (1 if self.mtp_type == "full" else 0)

    @property
    def kv_bytes_per_token(self) -> int:
        return (
            self.num_mla_caches * GLM_DSA_MLA_RECORD_BYTES
            + self.num_index_caches * GLM_DSA_INDEX_RECORD_BYTES
        )

    @property
    def kv_page_bytes(self) -> int:
        return self.kv_bytes_per_token * GLM_DSA_PAGE_TOKENS


def build_glm_dsa_indexer_schedule(
    config: dict,
    *,
    include_mtp: bool = False,
    index_share_for_mtp_iteration: bool | None = None,
) -> GlmDsaIndexerSchedule:
    """Derive exact ``full``/``shared`` indexer types matching ``GlmMoeDsaConfig``."""
    num_layers = int(config.get("num_hidden_layers", 78))
    explicit = config.get("indexer_types")
    if explicit is not None:
        types = tuple({"F": "full", "S": "shared"}.get(x, x) for x in explicit)
    elif config.get("index_topk_pattern") is not None:
        pat = config["index_topk_pattern"]
        types = tuple({"F": "full", "S": "shared"}[c] for c in pat) if isinstance(pat, str) else tuple(pat)
    else:
        freq = max(int(config.get("index_topk_freq", 4)), 1)
        offset = int(config.get("index_skip_topk_offset", 2))
        types = tuple(
            "full" if (max(i - offset + 1, 0) % freq) == 0 else "shared"
            for i in range(num_layers)
        )
    if len(types) != num_layers or any(t not in ("full", "shared") for t in types) or types[0] != "full":
        raise ValueError(f"invalid GlmMoeDsa indexer_types schedule of length {len(types)}")
    share_mtp = (
        bool(config.get("index_share_for_mtp_iteration", True))
        if index_share_for_mtp_iteration is None
        else bool(index_share_for_mtp_iteration)
    )
    mtp_type = None if not include_mtp else ("shared" if share_mtp else "full")
    return GlmDsaIndexerSchedule(
        target_types=types,
        mtp_type=mtp_type,
        index_share_for_mtp_iteration=share_mtp,
    )


@triton.jit
def _norm_rope_and_write_keys_kernel(
    RawKeys,
    Weight,
    Bias,
    PosPtr,
    InvFreqPtr,
    NormOut,
    Cache,
    ScaleCache,
    Slots,
    raw_stride,
    out_stride,
    cache_stride,
    eps,
    attention_scaling,
    HADAMARD: tl.constexpr,
    POWER_OF_TWO_SCALE: tl.constexpr,
    WRITE_OUT: tl.constexpr,
):
    """FP32 LayerNorm(128, eps=1e-6) -> BF16 round -> in-register 64-dim interleaved RoPE -> FP8 cache write."""
    row = tl.program_id(0).to(tl.int64)
    dim = tl.arange(0, 128)
    slot = tl.load(Slots + row)

    # 1. LayerNorm(128, eps=1e-6) BEFORE RoPE (all in registers; no global-memory bounce).
    key = tl.load(RawKeys + row * raw_stride + dim).to(tl.float32)
    mean = tl.sum(key, axis=0) * (1.0 / 128.0)
    centered = key - mean
    variance = tl.sum(centered * centered, axis=0) * (1.0 / 128.0)
    w = tl.load(Weight + dim).to(tl.float32)
    b = tl.load(Bias + dim).to(tl.float32)
    normed = (centered * tl.rsqrt(variance + eps) * w + b).to(tl.bfloat16)

    # 2. In-register 64-dim interleaved-to-split-half RoPE on [:64], leaving [64:128] unrotated.
    first64, tail64 = tl.split(tl.trans(tl.reshape(normed, (2, 64))))
    k1_bf16, k2_bf16 = tl.split(tl.reshape(first64, (32, 2)))
    pos = tl.load(PosPtr + row)
    valid_pos = pos >= 0
    safe_pos = tl.where(valid_pos, pos, 0).to(tl.float32)
    pair = tl.arange(0, 32)
    freq = safe_pos * tl.load(InvFreqPtr + pair).to(tl.float32)
    cos = (tl.cos(freq) * attention_scaling).to(tl.bfloat16).to(tl.float32)
    sin = (tl.sin(freq) * attention_scaling).to(tl.bfloat16).to(tl.float32)
    k1 = k1_bf16.to(tl.float32)
    k2 = k2_bf16.to(tl.float32)
    kr_lo = tl.where(valid_pos, (k1 * cos - k2 * sin).to(tl.bfloat16), 0.0).to(tl.bfloat16)
    kr_hi = tl.where(valid_pos, (k2 * cos + k1 * sin).to(tl.bfloat16), 0.0).to(tl.bfloat16)
    rot64 = tl.reshape(tl.trans(tl.join(kr_lo, kr_hi)), (64,))
    rotated = tl.reshape(tl.trans(tl.join(rot64, tail64)), (128,))

    if WRITE_OUT:
        tl.store(NormOut + row * out_stride + dim, rotated)

    _write_pool(
        Cache,
        ScaleCache,
        slot,
        rotated,
        dim,
        dim < 128,
        slot >= 0,
        cache_stride,
        64,
        128,
        448.0,
        HADAMARD=HADAMARD,
        POWER_OF_TWO_SCALE=POWER_OF_TWO_SCALE,
    )


@triton.jit
def _rope_index_queries_kernel(
    QPtr,
    PosPtr,
    InvFreqPtr,
    QOutPtr,
    q_row_stride,
    q_head_stride,
    out_row_stride,
    out_head_stride,
    attention_scaling,
):
    """Apply 64-dim interleaved RoPE to ``q[:, :, :64]`` while preserving ``q[:, :, 64:128]``."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    pos = tl.load(PosPtr + row)
    valid_pos = pos >= 0
    safe_pos = tl.where(valid_pos, pos, 0).to(tl.float32)
    pair = tl.arange(0, 32)
    freq = safe_pos * tl.load(InvFreqPtr + pair).to(tl.float32)
    cos = (tl.cos(freq) * attention_scaling).to(tl.bfloat16).to(tl.float32)
    sin = (tl.sin(freq) * attention_scaling).to(tl.bfloat16).to(tl.float32)

    q_base = QPtr + row * q_row_stride + head * q_head_stride
    o_base = QOutPtr + row * out_row_stride + head * out_head_stride
    q1 = tl.load(q_base + 2 * pair).to(tl.float32)
    q2 = tl.load(q_base + 2 * pair + 1).to(tl.float32)
    tail = tl.load(q_base + 64 + tl.arange(0, 64))
    tl.store(o_base + pair, tl.where(valid_pos, (q1 * cos - q2 * sin).to(tl.bfloat16), 0.0))
    tl.store(o_base + 32 + pair, tl.where(valid_pos, (q2 * cos + q1 * sin).to(tl.bfloat16), 0.0))
    tl.store(o_base + 64 + tl.arange(0, 64), tail)


def _tensor_storage_byte_range(tensor: torch.Tensor) -> tuple[int, int] | None:
    """Return half-open absolute byte range ``(start, end)`` covered by ``tensor``, or ``None`` if empty."""
    if tensor.numel() == 0:
        return None
    base_ptr = int(tensor.untyped_storage().data_ptr())
    if base_ptr == 0:
        return None
    esize = int(tensor.element_size())
    offset_elems = int(tensor.storage_offset())
    min_delta = 0
    max_delta = 0
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        extent = (int(size) - 1) * int(stride)
        if extent < 0:
            min_delta += extent
        else:
            max_delta += extent
    return (
        base_ptr + (offset_elems + min_delta) * esize,
        base_ptr + (offset_elems + max_delta + 1) * esize,
    )


def _validate_distinct_out(out: torch.Tensor, src: torch.Tensor, *, fn_name: str) -> None:
    """Validate that ``out`` matches ``src`` shape/dtype/device, is inner-contiguous, and does not overlap."""
    if out.shape != src.shape:
        raise ValueError(f"{fn_name} out shape {tuple(out.shape)} must match input shape {tuple(src.shape)}")
    if out.dtype != src.dtype:
        raise ValueError(f"{fn_name} out dtype {out.dtype} must match input dtype {src.dtype}")
    if out.device != src.device:
        raise ValueError(f"{fn_name} out device {out.device} must match input device {src.device}")
    if out.ndim > 0 and out.stride(-1) != 1:
        raise ValueError(f"{fn_name} requires inner-contiguous out (stride(-1) == 1), got {out.stride(-1)}")
    if out is src:
        raise ValueError(f"{fn_name} does not support in-place aliasing (out must not overlap input storage)")
    try:
        src_span = _tensor_storage_byte_range(src)
        out_span = _tensor_storage_byte_range(out)
    except RuntimeError:
        return
    if src_span is not None and out_span is not None and src_span[0] < out_span[1] and out_span[0] < src_span[1]:
        raise ValueError(f"{fn_name} does not support in-place aliasing (out must not overlap input storage)")


def rope_index_queries(
    queries: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Rotate first 64 dims of ``[rows, 32, 128]`` BF16 index queries with interleaved RoPE."""
    rows, heads, width = queries.shape
    if (heads, width) != (GLM_DSA_INDEX_HEADS, GLM_DSA_INDEX_DIM):
        raise ValueError(f"GlmMoeDsa index queries require [rows, 32, 128], got {tuple(queries.shape)}")
    if queries.stride(-1) != 1:
        raise ValueError(
            f"rope_index_queries requires inner-contiguous queries (stride(-1) == 1), got {queries.stride(-1)}"
        )
    if out is not None:
        _validate_distinct_out(out, queries, fn_name="rope_index_queries")
    if queries.device.type != "cuda":
        from .glm_nsa_mla_sm103 import apply_interleaved_rope_reference

        q_rot = apply_interleaved_rope_reference(
            queries[:, :, :64], positions, inv_freq, attention_scaling=attention_scaling
        )
        res = torch.cat((q_rot, queries[:, :, 64:]), dim=-1)
        if out is not None:
            out.copy_(res)
            return out
        return res
    dst = torch.empty_like(queries) if out is None else out
    torch.library.wrap_triton(_rope_index_queries_kernel)[(rows, heads)](
        queries,
        positions,
        inv_freq,
        dst,
        queries.stride(0),
        queries.stride(1),
        dst.stride(0),
        dst.stride(1),
        float(attention_scaling),
        num_warps=2,
    )
    return dst


def norm_rope_and_write_fp8_index_keys(
    raw_keys: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    *,
    hadamard: bool = False,
    power_of_two: bool = False,
    attention_scaling: float = 1.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """LayerNorm(128, eps=1e-6) BEFORE 64-dim interleaved RoPE on [:64], then planar 132B FP8 write."""
    rows, width = raw_keys.shape
    if width != GLM_DSA_INDEX_DIM:
        raise ValueError(f"GlmMoeDsa index keys require width 128, got {width}")
    if raw_keys.stride(-1) != 1:
        raise ValueError(
            f"norm_rope_and_write_fp8_index_keys requires inner-contiguous raw_keys (stride(-1) == 1), got {raw_keys.stride(-1)}"
        )
    if out is not None:
        _validate_distinct_out(out, raw_keys, fn_name="norm_rope_and_write_fp8_index_keys")
    if raw_keys.device.type != "cuda":
        from .glm_nsa_mla_sm103 import apply_interleaved_rope_reference

        normed = torch.nn.functional.layer_norm(
            raw_keys.float(), (128,), weight.float(), bias.float(), eps=float(eps)
        ).to(torch.bfloat16)
        k_rot = apply_interleaved_rope_reference(
            normed[:, :64], positions, inv_freq, attention_scaling=attention_scaling
        )
        rotated = torch.cat((k_rot, normed[:, 64:]), dim=-1)
        if out is not None:
            out.copy_(rotated)
            rotated = out
        # Planar 64-record page layout: [pages, 64*128 FP8 bytes | 64*4 FP32 scale bytes] = [pages, 8448]
        pages = cache.reshape(-1, 64 * 132)
        for r in range(rows):
            s = int(slots[r].item())
            if s < 0:
                continue
            page_idx, offset = divmod(s, 64)
            vec = rotated[r].float()
            amax = vec.abs().amax().clamp_min(1e-12)
            scale = (2.0 ** torch.ceil(torch.log2(amax / 448.0))) if power_of_two else (amax / 448.0)
            q = (vec / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            pages[page_idx, offset * 128 : (offset + 1) * 128].copy_(q.view(torch.uint8))
            pages[page_idx, 64 * 128 + offset * 4 : 64 * 128 + (offset + 1) * 4].view(torch.float32).copy_(
                scale.reshape(1)
            )
        return rotated
    write_out = out is not None
    norm_out = raw_keys if not write_out else out
    flat_cache = cache.view(-1, 64 * 132)
    torch.library.wrap_triton(_norm_rope_and_write_keys_kernel)[(rows,)](
        raw_keys,
        weight,
        bias,
        positions,
        inv_freq,
        norm_out,
        flat_cache.view(torch.float8_e4m3fn),
        flat_cache.view(torch.float32),
        slots,
        raw_keys.stride(0),
        norm_out.stride(0),
        flat_cache.stride(0),
        float(eps),
        float(attention_scaling),
        HADAMARD=hadamard,
        POWER_OF_TWO_SCALE=power_of_two,
        WRITE_OUT=write_out,
        num_warps=4,
    )
    return out


def glm_dsa_indexer_reference_cpu(
    hidden_states: torch.Tensor,
    q_resid: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    wq_b: torch.Tensor,
    wk: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    weights_proj: torch.Tensor,
    eps: float = 1e-6,
    topk: int = GLM_DSA_TOPK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference CPU scorer for ``GlmMoeDsaIndexer`` unit tests."""
    from .glm_nsa_mla_sm103 import apply_interleaved_rope_reference

    rows = hidden_states.shape[0]
    q = torch.nn.functional.linear(q_resid.bfloat16(), wq_b.bfloat16()).view(rows, 32, 128)
    raw_k = torch.nn.functional.linear(hidden_states.bfloat16(), wk.bfloat16())
    norm_k = torch.nn.functional.layer_norm(
        raw_k.float(), (128,), k_norm_weight.float(), k_norm_bias.float(), eps=eps
    ).to(torch.bfloat16)
    q = torch.cat((apply_interleaved_rope_reference(q[:, :, :64], positions, inv_freq), q[:, :, 64:]), dim=-1)
    k = torch.cat((apply_interleaved_rope_reference(norm_k[:, :64], positions, inv_freq), norm_k[:, 64:]), dim=-1)
    scores = torch.relu(torch.einsum("rhd,td->rht", q.float(), k.float()) * (128.0 ** -0.5))
    head_w = torch.nn.functional.linear(hidden_states.bfloat16(), weights_proj.bfloat16()).float() * (32.0 ** -0.5)
    index_scores = torch.einsum("rh,rht->rt", head_w, scores)
    causal = positions[:, None] >= positions[None, :]
    index_scores = index_scores.masked_fill(~causal, float("-inf"))
    k_sel = min(topk, rows)
    top_idx = index_scores.topk(k_sel, dim=-1).indices.to(torch.int32)
    if k_sel < topk:
        pad = torch.full((rows, topk - k_sel), -1, dtype=torch.int32, device=hidden_states.device)
        top_idx = torch.cat((top_idx, pad), dim=-1)
    lengths = (positions + 1).clamp(min=0, max=topk).to(torch.int32)
    return top_idx, lengths


class PreparedGlmDsaFP8Indexer:
    """Prepared ``GlmMoeDsaIndexer`` for a ``full`` layer on SM103/SM120.

    Produces ``(selected_indices [rows, 2048], selected_lengths [rows])`` which
    subsequent ``shared`` layers consume directly without allocating an index cache.
    """

    PREFILL_SLICE_ROWS = 128

    def __init__(
        self,
        weights: dict[str, object],
        source: torch.Tensor,
        query_latent: torch.Tensor | None,
        cache: torch.Tensor,
        pages: torch.Tensor | None,
        lengths: torch.Tensor | None,
        inv_freq: torch.Tensor,
        *,
        mode: str,
        eps: float = 1e-6,
        topk: int = GLM_DSA_TOPK,
        attention_scaling: float = 1.0,
        keys_only: bool = False,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        from hyperflare_recipes.components.linear import prepare_projection

        rows = source.shape[0]
        device = source.device
        self.mode = mode
        self.eps = float(eps)
        self.topk = int(topk)
        self.attention_scaling = float(attention_scaling)
        self.keys_only = bool(keys_only)
        self.inv_freq = inv_freq
        self.k_norm_weight = weights["indexer.k_norm.weight"]
        self.k_norm_bias = weights["indexer.k_norm.bias"]
        self.cache = cache.view(-1, 64 * 132)

        self.k_buf = declaration_tensor(examples, "glm5.idx.k_buf", (rows, 128), torch.bfloat16, device)
        self.wk = prepare_projection(
            source, weights["indexer.wk"], self.k_buf,
            session=session, name=f"{name}.wk", workspace=workspace, activation_mode="auto",
        ).functional(session=session)

        if self.keys_only:
            self.q_buf = None
            self.w_buf = None
            self.wq_b = None
            self.weights_proj = None
            self.slices = ()
            self.selectors = []
            register_finalizer(session, self._release_examples)
            return

        if query_latent is None or pages is None or lengths is None:
            raise ValueError(
                "PreparedGlmDsaFP8Indexer(keys_only=False) requires query_latent, pages, and lengths"
            )

        self.q_buf = declaration_tensor(examples, "glm5.idx.q_buf", (rows, 32 * 128), torch.bfloat16, device)
        self.w_buf = declaration_tensor(examples, "glm5.idx.w_buf", (rows, 32), torch.bfloat16, device)

        self.wq_b = prepare_projection(
            query_latent, weights["indexer.wq_b"], self.q_buf,
            session=session, name=f"{name}.wq_b", workspace=workspace, activation_mode="auto",
        ).functional(session=session)
        self.weights_proj = prepare_projection(
            source, weights["indexer.weights_proj"], self.w_buf,
            session=session, name=f"{name}.weights_proj", workspace=workspace, activation_mode="auto",
        ).functional(session=session)

        step = self.PREFILL_SLICE_ROWS if mode == "prefill" else rows
        self.slices = tuple((start, min(start + step, rows)) for start in range(0, rows, step))
        selector_cls = Sm103SparseIndexer if sm103.is_sm103(device) else PreparedSparseIndexer
        self.selectors = []
        for start, end in self.slices:
            cnt = end - start
            slice_pages = pages[:1] if mode == "prefill" else pages[start:end]
            out_example = declaration_tensor(examples, "glm5.idx.out", (cnt, topk), torch.int32, device)
            indexer = PreparedFP8Indexer(
                self.q_buf[start:end].view(cnt, 32, 128),
                self.w_buf[start:end],
                self.cache,
                slice_pages,
                lengths[start:end],
                None,
                out_example,
                mode="prefill" if mode == "prefill" else "decode",
                session=session,
                name=f"{name}.fp8" if len(self.slices) == 1 else f"{name}.fp8_{start}",
                workspace=workspace,
                topk=topk,
                head_weight_scale=None,
                hadamard=False,
                key_power_of_two=False,
                examples=examples,
                example_role="glm5.fp8_idx",
                selector_cls=selector_cls,
            ).functional(session=session)
            self.selectors.append(indexer)
        register_finalizer(session, self._release_examples)

    def _release_examples(self):
        self.q_buf = self.k_buf = self.w_buf = None

    def rebind_cache(self, cache: torch.Tensor):
        flat = cache.view(-1, 64 * 132)
        self.cache = flat
        for selector in self.selectors:
            selector.rebind_cache(flat)

    def write_keys_only(
        self,
        source: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
    ) -> None:
        """Project, LayerNorm, rotate, and write FP8 index keys without query projection or top-k selection."""
        raw_k = self.wk(source)
        norm_rope_and_write_fp8_index_keys(
            raw_k,
            self.k_norm_weight,
            self.k_norm_bias,
            self.eps,
            positions,
            self.inv_freq,
            slots,
            self.cache,
            hadamard=False,
            power_of_two=False,
            attention_scaling=self.attention_scaling,
        )

    def __call__(
        self,
        source: torch.Tensor,
        query_latent: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        pages: torch.Tensor,
        visible_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.keys_only or self.wq_b is None or self.weights_proj is None or not self.selectors:
            raise RuntimeError(
                "PreparedGlmDsaFP8Indexer(keys_only=True) only supports write_keys_only(); full selection is disabled"
            )
        rows = source.shape[0]
        raw_q = self.wq_b(query_latent).view(rows, 32, 128)
        raw_w = self.weights_proj(source)

        self.write_keys_only(source, positions, slots)
        rot_q = rope_index_queries(
            raw_q,
            positions,
            self.inv_freq,
            attention_scaling=self.attention_scaling,
        )
        selected_lengths = visible_lengths.clamp(min=0, max=self.topk).to(torch.int32)
        if len(self.slices) == 1:
            p_arg = pages[:1] if self.mode == "prefill" else pages
            selected = self.selectors[0](rot_q, raw_w, p_arg, visible_lengths, None, cache=self.cache)
            return selected, selected_lengths

        selected = torch.empty((rows, self.topk), dtype=torch.int32, device=source.device)
        for (start, end), selector in zip(self.slices, self.selectors, strict=True):
            p_arg = pages[:1] if self.mode == "prefill" else pages[start:end]
            selected[start:end].copy_(
                selector(
                    rot_q[start:end],
                    raw_w[start:end],
                    p_arg,
                    visible_lengths[start:end],
                    None,
                    cache=self.cache,
                )
            )
        return selected, selected_lengths
