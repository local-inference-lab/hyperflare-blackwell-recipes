# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer-major, wave-interleaved K-wave pipelined prefill for GLM-5.4 over PCIe DMA.

Overlaps copy-engine PCIe DMA AllReduce on an auxiliary CUDA stream with
main-stream MLA/MoE compute across ``K >= 2`` equal-width token microbatches
(e.g., ``3,840 = 2 * 1,920``, ``7,680 = 2 * 3,840``, ``15,360 = 4 * 3,840``,
``30,720 = 8 * 3,840``):

  - **Wave-interleaved ``(A_{w+1}, M_w)`` schedule (0 ms PCIe bubble):**
    Within each physical layer, wave ``A_{w+1}`` depends only on wave ``A_w``'s
    KV/indexer writes, NOT on ``M_w``. Interleaving::

        A0 -> [ar_attn(0), CSF expand]
        -> A1 -> ar_attn(1) -> wait ar_attn(0) -> M0 -> ar_mlp(0)
        -> A2 -> ar_attn(2) -> wait ar_attn(1) -> M1 -> ar_mlp(1) -> wait ar_mlp(0)
        ...
        -> [wait prev_layer M_{K-1}] -> A_{K-1} -> ar_attn(K-1) -> wait ar_attn(K-2) -> M_{K-2} -> ar_mlp(K-2) -> wait ar_mlp(K-3)
        -> wait ar_attn(K-1) -> M_{K-1} -> ar_mlp(K-1) [carries to next layer] -> wait ar_mlp(K-2)

    pairs every ``(A_{w+1} + M_w)`` SM compute window against ``(ar_attn + ar_mlp)``
    DMA transfers and caps live activation memory to O(2) waves instead of O(K).
  - **Inter-layer fused Add+RMSNorm:** When consecutive layers share no loop gate or
    context tap, resolving ``ar_mlp(w)`` executes ``_glm54_add_rms_norm_op`` once to
    produce both ``out_waves[w]`` and ``next_norm_waves[w]`` (saving 45 MiB DRAM/wave/layer).
  - **Single-expansion CSF amortization:** Inspects exact 3-buffer ``[w1, w2, active]`` vs
    2-buffer ``[w1, active]`` functional layouts (`supports_w1_scale_reuse`) so scales are
    expanded safely once per physical MoE layer and reused read-only across all ``K`` waves.
  - **Zero-copy compact DFlash2 context tap:** Gathers trailing ``window`` (2,048) rows
    directly across waves without allocating a ``377 MiB`` ``torch.cat`` buffer.
"""

from __future__ import annotations

import itertools
import weakref

import torch

from hyperflare_recipes.components.collectives import (
    PreparedAllReduce,
    StreamEventSlot,
    _EVENTS,
    stream_event_wait,
)

from .indexer import IndexMetadata

_DMA_AR_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_DMA_AR_HANDLES = itertools.count(1)
_CSF_EXP_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_CSF_EXP_HANDLES = itertools.count(1)


@torch.library.custom_op(
    "flare::glm54_dma_allreduce_enqueue",
    mutates_args=("output", "channel_token"),
)
def _dma_allreduce_enqueue(
    source: torch.Tensor,
    output: torch.Tensor,
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
    stream: int,
    handoff_ev: int,
    done_ev: int,
) -> None:
    del channel_token, dependencies
    main = torch.cuda.current_stream(source.device)
    aux = torch.cuda.ExternalStream(stream, device=source.device)
    if handoff_ev >= 0:
        ev = _EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    op = _DMA_AR_OWNERS[handle]
    with torch.cuda.stream(aux):
        if getattr(op, "single", False):
            output.copy_(source)
        else:
            op.runtime.all_reduce(source, out=output, plan=op.plan)
        if done_ev >= 0:
            _EVENTS[done_ev].get().record(aux)


@_dma_allreduce_enqueue.register_fake
def _dma_allreduce_enqueue_fake(
    source, output, channel_token, dependencies, handle, stream, handoff_ev, done_ev
) -> None:
    return None


@torch.library.custom_op(
    "flare::glm54_dma_allreduce_addend_enqueue",
    mutates_args=("output", "channel_token"),
)
def _dma_allreduce_addend_enqueue(
    source: torch.Tensor,
    addend: torch.Tensor,
    output: torch.Tensor,
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
    stream: int,
    handoff_ev: int,
    done_ev: int,
) -> None:
    del channel_token, dependencies
    main = torch.cuda.current_stream(source.device)
    aux = torch.cuda.ExternalStream(stream, device=source.device)
    if handoff_ev >= 0:
        ev = _EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    op = _DMA_AR_OWNERS[handle]
    with torch.cuda.stream(aux):
        if getattr(op, "single", False):
            torch.add(source, addend, out=output)
        elif getattr(op, "fused_addend", False):
            op.runtime.all_reduce(source, out=output, addend=addend, plan=op.plan)
        else:
            raise RuntimeError(
                "glm54_dma_allreduce_addend_enqueue called without single or fused_addend support; "
                "use combine_output=True on MoE instead"
            )
        if done_ev >= 0:
            _EVENTS[done_ev].get().record(aux)


@_dma_allreduce_addend_enqueue.register_fake
def _dma_allreduce_addend_enqueue_fake(
    source, addend, output, channel_token, dependencies, handle, stream, handoff_ev, done_ev
) -> None:
    return None


@torch.library.custom_op(
    "flare::glm54_expand_csf_scales",
    mutates_args=("scale_storage",),
)
def _expand_csf_scales_op(
    anchor: torch.Tensor,
    scale_storage: list[torch.Tensor],
    handle: int,
    plane_select: int,
) -> None:
    del anchor
    raw_experts = _CSF_EXP_OWNERS[handle]
    impl = getattr(raw_experts, "_impl", raw_experts)
    decoder = None if impl is None else getattr(impl, "nvfp4_csf", None)
    if decoder is None or not scale_storage:
        return
    from b12x.moe.fused_moe import resolve_scale_buffers, scale_templates

    metadata = scale_templates(raw_experts)
    resolved = resolve_scale_buffers(raw_experts, scale_storage)
    w1_plane = resolved[0].view(metadata.planes[0].dtype).as_strided(
        metadata.planes[0].shape, metadata.planes[0].stride
    )
    w2_plane = resolved[1].view(metadata.planes[1].dtype).as_strided(
        metadata.planes[1].shape, metadata.planes[1].stride
    )
    with torch.cuda.device(scale_storage[0].device):
        if plane_select == 1:
            decoder.decode_all(w1_plane, w2_plane, plane_select=1, active=resolved[2])
        else:
            decoder.decode_all(w1_plane, w2_plane, active=resolved[2])


@_expand_csf_scales_op.register_fake
def _expand_csf_scales_fake(anchor, scale_storage, handle, plane_select) -> None:
    return None


class PreparedCsfLayerExpander:
    """Expand NVFP4-CSF scales once per physical MoE layer into forward-local ``scale_storage``.

    Supports all functional CSF buffer layouts safely after ``release_scale_templates``:
      - 3-buffer ``[w1, w2, active]`` -> decodes both planes once (``mode='full'``);
        waves pass ``scale_storage=storage, scales_expanded=True``.
      - 2-buffer ``[w1, active]`` with ``supports_w1_scale_reuse=True`` -> decodes W1
        once with ``plane_select=1`` (``mode='w1_only'``); waves pass
        ``scale_storage=storage, skip_w1_csf_decode=True``.
      - 2-buffer split-dynamic (W2 aliases W1) -> disables cross-wave reuse
        (``mode='none'``) so each wave decodes cleanly without aliasing corruption.
    """

    def __init__(self, routed_experts) -> None:
        raw_experts = getattr(routed_experts, "experts", routed_experts)
        impl = getattr(raw_experts, "_impl", raw_experts)
        self.routed_experts = routed_experts
        self.has_decoder = bool(
            impl is not None
            and getattr(impl, "nvfp4_csf", None) is not None
            and getattr(raw_experts, "has_csf_blocks", False)
        )
        self.handle = next(_CSF_EXP_HANDLES)
        _CSF_EXP_OWNERS[self.handle] = raw_experts

    def reuse_mode(self) -> str:
        """Resolve exact functional CSF reuse mode (must be queried after ``.functional()``)."""
        if not self.has_decoder:
            return "none"
        layouts = getattr(self.routed_experts, "scale_layouts", ())
        if len(layouts) == 3:
            return "full"
        if len(layouts) == 2 and bool(getattr(self.routed_experts, "supports_w1_scale_reuse", False)):
            return "w1_only"
        return "none"

    def expand(self, anchor: torch.Tensor) -> tuple[list[torch.Tensor] | None, str]:
        mode = self.reuse_mode()
        if mode == "none":
            return None, "none"
        layouts = self.routed_experts.scale_layouts
        storage = [
            torch.empty_strided(shape, stride, dtype=dtype, device=anchor.device)
            for shape, stride, dtype in layouts
        ]
        plane_select = 1 if mode == "w1_only" else 0
        _expand_csf_scales_op(anchor, storage, self.handle, plane_select)
        return storage, mode


class AsyncDmaAllReduce:
    """Ordered asynchronous PCIe DMA AllReduce on an auxiliary CUDA stream.

    Requires functional mode (``op.output is None``) so concurrent waves never alias
    a single bound output tensor. Uses dedicated per-wave ``handoff_evs[wave]`` and
    ``done_evs[wave]`` event slots so back-to-back enqueues never overwrite an
    unconsumed CUDA event.
    """

    def __init__(
        self,
        op: PreparedAllReduce,
        *,
        stream_handle: int,
        num_waves: int,
    ) -> None:
        if num_waves < 2:
            raise ValueError(f"AsyncDmaAllReduce requires num_waves >= 2, got {num_waves}")
        self.op = op
        self.stream_handle = int(stream_handle)
        self.handoff_evs = tuple(StreamEventSlot() for _ in range(num_waves))
        self.done_evs = tuple(StreamEventSlot() for _ in range(num_waves))
        self.handle = next(_DMA_AR_HANDLES)
        _DMA_AR_OWNERS[self.handle] = op

    def functional(self, *, session) -> AsyncDmaAllReduce:
        self.op.functional(session=session)
        return self

    def start(
        self,
        wave: int,
        source: torch.Tensor,
        channel_token: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
        addend: torch.Tensor | None = None,
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if getattr(self.op, "output", None) is not None:
            raise RuntimeError(
                "AsyncDmaAllReduce requires functional PreparedAllReduce (op.output must be None "
                "to prevent cross-wave output aliasing)"
            )
        shape, stride, dtype = self.op.output_layout
        output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        handoff_ev = self.handoff_evs[wave].handle
        done_ev = self.done_evs[wave].handle
        if addend is not None:
            if not (getattr(self.op, "single", False) or getattr(self.op, "fused_addend", False)):
                raise RuntimeError(
                    "AsyncDmaAllReduce.start(addend=...) requires single or fused_addend support; "
                    "fuse residual add in MoE (combine_output=True) instead"
                )
            deps = [source, addend, *dependencies]
            _dma_allreduce_addend_enqueue(
                source,
                addend,
                output,
                channel_token,
                deps,
                self.handle,
                self.stream_handle,
                handoff_ev,
                done_ev,
            )
            return (done_ev, source, output, addend)
        deps = [source, *dependencies]
        _dma_allreduce_enqueue(
            source,
            output,
            channel_token,
            deps,
            self.handle,
            self.stream_handle,
            handoff_ev,
            done_ev,
        )
        return (done_ev, source, output, None)

    @staticmethod
    def finish(
        pending: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None],
        dependency: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
    ) -> torch.Tensor:
        done_ev, source, output, addend = pending
        extra = list(dependency) if isinstance(dependency, (tuple, list)) else [dependency]
        deps = [source, *extra] if addend is None else [source, addend, *extra]
        stream_event_wait([output], deps, done_ev)
        return output


def resolve_multiwave_geometry(
    chunk_tokens: int,
    *,
    world_size: int,
    min_chunk_tokens: int = 3840,
    preferred_wave_tokens: int = 3840,
    max_wave_tokens: int = 7680,
    max_waves: int = 8,
) -> tuple[int, int] | None:
    """Return ``(num_waves, wave_tokens)`` for multi-wave prefill, or ``None`` for single-wave.

    Keeps per-rank AllReduce shard at ``<= 5.000 MiB <= 5.9375 MiB`` (``DMA_MAX_PAYLOAD_BYTES``):
      - ``3,840``  -> ``(2, 1920)``
      - ``7,680``  -> ``(2, 3840)``
      - ``11,520`` -> ``(3, 3840)``
      - ``15,360`` -> ``(4, 3840)``
      - ``30,720`` -> ``(8, 3840)``
    Every wave satisfies ``(wave_tokens * 6144) % (world_size * 8) == 0`` for PCIe DMA.
    """
    if world_size < 2 or chunk_tokens < min_chunk_tokens:
        return None
    if preferred_wave_tokens <= 0 or max_wave_tokens < preferred_wave_tokens or max_waves < 2:
        raise ValueError("invalid multi-wave geometry bounds")
    wave = preferred_wave_tokens
    if chunk_tokens % wave == 0 and chunk_tokens // wave >= 2:
        k = chunk_tokens // wave
        if k <= max_waves and (wave * 6144) % (world_size * 8) == 0:
            return k, wave
    for k in (2, 3, 4, 8):
        if k <= max_waves and chunk_tokens % k == 0:
            cand = chunk_tokens // k
            if (
                192 <= cand <= max_wave_tokens
                and cand % 64 == 0
                and (cand * 6144) % (world_size * 8) == 0
            ):
                return k, cand
    return None


def split_prefill_index_metadata(
    indexed: IndexMetadata,
    *,
    wave_tokens: int,
    num_waves: int,
) -> tuple[IndexMetadata, ...]:
    """Slice single-sequence prefill ``IndexMetadata`` into ``num_waves`` device views."""
    total_tokens = int(indexed.positions.numel())
    if wave_tokens * num_waves != total_tokens:
        raise ValueError(
            f"multi-wave split {num_waves}x{wave_tokens} disagrees with capacity {total_tokens}"
        )
    if int(indexed.state_slots.numel()) != 1:
        raise ValueError("multi-wave prefill requires single-sequence prefill metadata (rows == 1)")
    device = indexed.positions.device
    total_live = indexed.num_tokens.to(torch.int32)
    has_seq = indexed.num_seqs > 0
    cu_mask = torch.arange(2, dtype=torch.int32, device=device) == 1
    waves: list[IndexMetadata] = []
    for k in range(num_waves):
        s = k * wave_tokens
        e = s + wave_tokens
        len_k = (total_live - s).clamp(0, wave_tokens).to(torch.int32)
        cu_k = torch.where(cu_mask, len_k, 0)
        num_seqs_k = torch.where(has_seq & (len_k > 0), 1, 0).to(torch.int32)
        waves.append(
            IndexMetadata(
                positions=indexed.positions[s:e],
                mrope_positions=indexed.mrope_positions[:, s:e],
                requests=indexed.requests[s:e],
                block_table=indexed.block_table,
                token_slots=indexed.token_slots[s:e],
                swa_token_slots=indexed.swa_token_slots[s:e],
                swa_block_table=indexed.swa_block_table,
                query_start_loc=cu_k,
                state_slots=indexed.state_slots,
                num_tokens=len_k,
                num_seqs=num_seqs_k,
            )
        )
    return tuple(waves)


def split_chunk_swa_views(
    chunk_swa_slots: torch.Tensor,
    chunk_swa_indices: torch.Tensor,
    chunk_swa_lengths: torch.Tensor,
    *,
    wave_tokens: int,
    num_waves: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]:
    """Slice pre-built chunk-SWA slot/index/length buffers into ``num_waves`` wave views."""
    return tuple(
        (
            chunk_swa_slots[k * wave_tokens : (k + 1) * wave_tokens],
            chunk_swa_indices[k * wave_tokens : (k + 1) * wave_tokens],
            chunk_swa_lengths[k * wave_tokens : (k + 1) * wave_tokens],
        )
        for k in range(num_waves)
    )


def write_multiwave_context_tap(
    context_capture,
    capture_state,
    hidden_waves: list[torch.Tensor | None],
    column: int,
) -> None:
    """Write trailing ``window`` auxiliary tap rows from ``K`` wave hidden tensors without full cat."""
    if capture_state is None:
        return
    if any(h is None for h in hidden_waves):
        raise RuntimeError(
            "write_multiwave_context_tap called with unresolved wave tensor (drain pending_mlp_last first)"
        )
    resolved_waves = [h for h in hidden_waves if h is not None]
    _, indices, _ = capture_state
    if indices is None:
        full_hidden = torch.cat(resolved_waves, dim=0)
        context_capture(capture_state, full_hidden, column)
        return
    wave_tokens = int(resolved_waves[0].shape[0])
    w_id = torch.div(indices, wave_tokens, rounding_mode="floor")
    local = (indices - w_id * wave_tokens).clamp(0, wave_tokens - 1)
    values = resolved_waves[0][local]
    for w in range(1, len(resolved_waves)):
        values = torch.where((w_id == w)[:, None], resolved_waves[w][local], values)
    context_capture.write_selected(capture_state, values, column)


def drain_multiwave_pending_mlp_last(
    out_waves: list[torch.Tensor | None],
    next_norm_waves: list[torch.Tensor | None],
    pending_mlp_last,
    mlp_residual_last: torch.Tensor | None,
    *,
    post_fn=None,
    next_input_layernorm_weight: torch.Tensor | None = None,
    next_input_eps: float | None = None,
    add_rms_norm_fn=None,
    rms_norm_fn=None,
) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
    """Resolve in-flight wave ``K-1`` MLP AllReduce into ``out_waves[-1]`` (and optional norm)."""
    k_waves = len(out_waves)
    if pending_mlp_last is not None:
        assert mlp_residual_last is not None
        dep = out_waves[k_waves - 2] if k_waves >= 2 and out_waves[k_waves - 2] is not None else mlp_residual_last
        last_out = AsyncDmaAllReduce.finish(pending_mlp_last, dep)
        if (
            post_fn is None
            and next_input_layernorm_weight is not None
            and next_input_eps is not None
            and add_rms_norm_fn is not None
        ):
            h_last = torch.empty_like(mlp_residual_last)
            n_last = torch.empty_like(mlp_residual_last)
            add_rms_norm_fn(
                mlp_residual_last,
                last_out,
                next_input_layernorm_weight,
                h_last,
                n_last,
                float(next_input_eps),
            )
            out_waves[k_waves - 1] = h_last
            next_norm_waves[k_waves - 1] = n_last
        else:
            h_last = mlp_residual_last + last_out
            if post_fn is not None:
                h_last = post_fn(h_last)
            out_waves[k_waves - 1] = h_last
            if (
                next_input_layernorm_weight is not None
                and next_input_eps is not None
                and rms_norm_fn is not None
            ):
                n_last = torch.empty_like(h_last)
                rms_norm_fn(
                    h_last,
                    next_input_layernorm_weight,
                    n_last,
                    float(next_input_eps),
                    round_before_weight=True,
                )
                next_norm_waves[k_waves - 1] = n_last
            else:
                next_norm_waves[k_waves - 1] = None
    if any(h is None for h in out_waves):
        raise RuntimeError("drain_multiwave_pending_mlp_last left an unresolved wave slot")
    return [h for h in out_waves if h is not None], next_norm_waves


def run_multiwave_layer_step(
    layer,
    hidden_waves: list[torch.Tensor | None],
    wave_metas: tuple[IndexMetadata, ...],
    *,
    ar_attn: AsyncDmaAllReduce,
    ar_mlp: AsyncDmaAllReduce,
    csf_expander: PreparedCsfLayerExpander | None,
    channel_token: torch.Tensor,
    pending_prev_mlp_last,
    prev_mlp_residual_last: torch.Tensor | None,
    post_prev_mlp_last_fn=None,
    pre_normed_waves: list[torch.Tensor | None] | None = None,
    next_input_layernorm_weight: torch.Tensor | None = None,
    next_input_eps: float | None = None,
    prev_topk_waves: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    swa_views: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...] | None = None,
    extra_cache: torch.Tensor | None = None,
    linear_latent_cache: torch.Tensor | None = None,
    linear_index_cache: torch.Tensor | None = None,
    add_rms_norm_fn,
    rms_norm_fn,
    apply_steering_fn=None,
    token_scale_waves: tuple[torch.Tensor | None, ...] | None = None,
) -> tuple[
    list[torch.Tensor | None],
    list[torch.Tensor | None],
    list[tuple[torch.Tensor, torch.Tensor]],
    tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None],
    torch.Tensor,
]:
    """Execute one physical (or cycle-1) GLM-5.4 layer with wave-interleaved ``(A_{w+1}, M_w)``.

    Schedule for ``K`` waves:
      - ``A0`` -> ``ar_attn(0)`` -> once-per-layer CSF expand (if supported)
      - For ``step = 0 .. K-2``:
          ``A_{step+1}`` -> ``ar_attn(step+1)``
          -> wait ``ar_attn(step)`` -> ``M_{step}`` -> ``ar_mlp(step)``
          -> (if ``step > 0``) wait ``ar_mlp(step-1)`` -> fused ``out[step-1]`` (+ next norm)
      - Wait ``ar_attn(K-1)`` -> ``M_{K-1}`` -> ``ar_mlp(K-1)`` [stays in flight!]
      - Wait ``ar_mlp(K-2)`` -> fused ``out[K-2]`` (+ next norm)

    Returns ``(out_waves, next_norm_waves, topk_waves, pending_mlp_last, residual_last)``
    where ``out_waves[K - 1]`` and ``next_norm_waves[K - 1]`` are explicitly ``None``
    until resolved by the next layer or ``drain_multiwave_pending_mlp_last``.
    """
    k_waves = len(hidden_waves)
    if k_waves < 2:
        raise ValueError("run_multiwave_layer_step requires at least 2 waves")

    attn_residuals: list[torch.Tensor | None] = list(hidden_waves)
    pending_attn: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None] | None] = [
        None
    ] * k_waves
    pending_mlp: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None] | None] = [
        None
    ] * k_waves
    mlp_residuals: list[torch.Tensor | None] = [None] * k_waves
    out_waves: list[torch.Tensor | None] = [None] * k_waves
    next_norm_waves: list[torch.Tensor | None] = [None] * k_waves
    topk_waves: list[tuple[torch.Tensor, torch.Tensor]] = []
    last_enqueued_out: torch.Tensor | None = None
    last_main_dep: torch.Tensor | None = None

    def _run_attn_wave(w: int) -> None:
        nonlocal last_enqueued_out, last_main_dep
        norm_in: torch.Tensor | None = None
        if w == k_waves - 1 and pending_prev_mlp_last is not None:
            dep = last_main_dep if last_main_dep is not None else attn_residuals[0]
            assert dep is not None and prev_mlp_residual_last is not None
            prev_mlp_out = AsyncDmaAllReduce.finish(pending_prev_mlp_last, dep)
            if post_prev_mlp_last_fn is None:
                h_last = torch.empty_like(prev_mlp_residual_last)
                norm_in = torch.empty_like(prev_mlp_residual_last)
                add_rms_norm_fn(
                    prev_mlp_residual_last,
                    prev_mlp_out,
                    layer.input_layernorm_weight,
                    h_last,
                    norm_in,
                    layer.eps,
                )
            else:
                h_last = post_prev_mlp_last_fn(prev_mlp_residual_last + prev_mlp_out)
            attn_residuals[w] = h_last

        h_w = attn_residuals[w]
        assert h_w is not None, f"wave {w} hidden state is None before attention"
        if norm_in is None:
            pre = None if pre_normed_waves is None else pre_normed_waves[w]
            if pre is not None:
                norm_in = pre
            else:
                norm_in = torch.empty_like(h_w)
                rms_norm_fn(
                    h_w, layer.input_layernorm_weight, norm_in, layer.eps, round_before_weight=True
                )

        prev_tk = None if prev_topk_waves is None else prev_topk_waves[w][0]
        prev_len = None if prev_topk_waves is None else prev_topk_waves[w][1]
        if swa_views is not None:
            e_slots, swa_idx, swa_len = swa_views[w]
        else:
            e_slots = swa_idx = swa_len = None

        attn_partial, tk, sl = layer.attention(
            norm_in,
            wave_metas[w],
            prev_topk_indices=prev_tk,
            prev_selected_lengths=prev_len,
            swa_selected_indices=swa_idx,
            swa_selected_lengths=swa_len,
            extra_cache=extra_cache,
            extra_slots=e_slots,
            linear_latent_cache=linear_latent_cache,
            linear_index_cache=linear_index_cache,
        )
        topk_waves.append((tk, sl))
        deps = (attn_partial,) if last_enqueued_out is None else (attn_partial, last_enqueued_out)
        p_attn = ar_attn.start(w, attn_partial, channel_token, dependencies=deps)
        pending_attn[w] = p_attn
        last_enqueued_out = p_attn[2]
        last_main_dep = attn_partial

    def _finish_mlp_wave(w: int, dep: torch.Tensor) -> None:
        p_m = pending_mlp[w]
        res_m = mlp_residuals[w]
        assert p_m is not None and res_m is not None
        mlp_out = AsyncDmaAllReduce.finish(p_m, (dep, channel_token))
        if next_input_layernorm_weight is not None and next_input_eps is not None:
            h_next = torch.empty_like(res_m)
            n_next = torch.empty_like(res_m)
            add_rms_norm_fn(
                res_m,
                mlp_out,
                next_input_layernorm_weight,
                h_next,
                n_next,
                float(next_input_eps),
            )
            out_waves[w] = h_next
            next_norm_waves[w] = n_next
        else:
            out_waves[w] = res_m + mlp_out
            next_norm_waves[w] = None
        # Free intermediate references early (O(2) wave peak memory).
        mlp_residuals[w] = None
        pending_mlp[w] = None

    def _run_mlp_wave(
        w: int,
        scale_storage: list[torch.Tensor] | None,
        csf_mode: str,
    ) -> None:
        nonlocal last_enqueued_out, last_main_dep
        p_a = pending_attn[w]
        h_w = attn_residuals[w]
        assert p_a is not None and h_w is not None
        wait_dep = last_main_dep if last_main_dep is not None else p_a[1]
        attended = AsyncDmaAllReduce.finish(p_a, (wait_dep, channel_token))
        pending_attn[w] = None
        if getattr(layer, "steering", None) is not None and apply_steering_fn is not None:
            ts = None if token_scale_waves is None else token_scale_waves[w]
            attended = apply_steering_fn(attended, layer.steering, ts)
        residual = torch.empty_like(h_w)
        norm_mlp = torch.empty_like(h_w)
        add_rms_norm_fn(
            h_w,
            attended,
            layer.post_attention_layernorm_weight,
            residual,
            norm_mlp,
            layer.post_eps,
        )
        attn_residuals[w] = None
        mlp_residuals[w] = residual

        if layer.is_moe:
            if csf_mode == "full" and scale_storage is not None:
                moe_scale_kw = {"scale_storage": scale_storage, "scales_expanded": True}
            elif csf_mode == "w1_only" and scale_storage is not None:
                moe_scale_kw = {"scale_storage": scale_storage, "skip_w1_csf_decode": True}
            else:
                moe_scale_kw = {}
            if getattr(ar_mlp.op, "fused_addend", False):
                routed, shared = layer.mlp(
                    norm_mlp,
                    num_valid_tokens=wave_metas[w].num_tokens,
                    combine_output=False,
                    **moe_scale_kw,
                )
                deps = (routed, shared) if last_enqueued_out is None else (routed, shared, last_enqueued_out)
                p_mlp = ar_mlp.start(w, routed, channel_token, dependencies=deps, addend=shared)
                last_main_dep = routed
            else:
                # combine_output=True fuses residual=routed inside shared.down GEMM epilogue at 0 DRAM cost.
                mlp_partial = layer.mlp(
                    norm_mlp,
                    num_valid_tokens=wave_metas[w].num_tokens,
                    combine_output=True,
                    **moe_scale_kw,
                )
                deps = (mlp_partial,) if last_enqueued_out is None else (mlp_partial, last_enqueued_out)
                p_mlp = ar_mlp.start(w, mlp_partial, channel_token, dependencies=deps)
                last_main_dep = mlp_partial
        else:
            mlp_partial = layer.mlp(norm_mlp)
            deps = (mlp_partial,) if last_enqueued_out is None else (mlp_partial, last_enqueued_out)
            p_mlp = ar_mlp.start(w, mlp_partial, channel_token, dependencies=deps)
            last_main_dep = mlp_partial

        pending_mlp[w] = p_mlp
        last_enqueued_out = p_mlp[2]

    # 1. Wave 0 attention + once-per-layer CSF scale expansion (overlapped with ar_attn(0)).
    _run_attn_wave(0)
    assert last_main_dep is not None
    if csf_expander is not None:
        scale_storage, csf_mode = csf_expander.expand(last_main_dep)
    else:
        scale_storage, csf_mode = None, "none"

    # 2. Interleaved core: (A_{step+1}, M_{step}) pairs hide both ar_attn and ar_mlp completely.
    for step in range(k_waves - 1):
        _run_attn_wave(step + 1)
        _run_mlp_wave(step, scale_storage, csf_mode)
        if step > 0:
            assert last_main_dep is not None
            _finish_mlp_wave(step - 1, last_main_dep)

    # 3. Final wave M_{K-1} + resolve M_{K-2}; ar_mlp(K-1) carries across the layer boundary!
    _run_mlp_wave(k_waves - 1, scale_storage, csf_mode)
    assert last_main_dep is not None
    _finish_mlp_wave(k_waves - 2, last_main_dep)

    last_pending = pending_mlp[k_waves - 1]
    last_residual = mlp_residuals[k_waves - 1]
    assert last_pending is not None and last_residual is not None
    return out_waves, next_norm_waves, topk_waves, last_pending, last_residual


__all__ = [
    "AsyncDmaAllReduce",
    "PreparedCsfLayerExpander",
    "drain_multiwave_pending_mlp_last",
    "resolve_multiwave_geometry",
    "run_multiwave_layer_step",
    "split_chunk_swa_views",
    "split_prefill_index_metadata",
    "write_multiwave_context_tap",
]
