# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1 SoloDSpark adaptive tree speculative rounds."""

from __future__ import annotations

from collections.abc import Callable
import inspect

import torch
import triton

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.dspark import (
    _build_tree_context_slots,
    _draft_kv_write_3l_kernel,
)
from hyperflare_recipes.components.global_kv_index import PreparedGlobalKVIndexBroadcast
from hyperflare_recipes.components.litetree import (
    DEFAULT_COST_OPTIMAL_WIDTHS,
    DraftTreeBatch,
    LiteTreeAuxPending,
    PreparedLiteTreeScorer,
    PreparedPipelinedShortlistLiteTree,
    build_best_first_trees_batched,
    compute_tree_depth_survival_confidence,
    hedge_scores_batched,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.prediction_carry import (
    DEFAULT_CARRY_TOPK,
    DSPARK_NOISE_TOKEN_ID,
    PredictionCarryState,
)
from hyperflare_recipes.components.speculation import PreparedSpeculativeCommit
from hyperflare_recipes.components.tree_broadcast import (
    DEFAULT_BRIDGE_CHAIN_WIDTHS,
    DEFAULT_NARROW_CHAIN_WIDTHS,
    DEFAULT_TREE_WIDTHS,
    PreparedTreeBroadcast,
    _expand_token_page_table,
    pack_tree_round_prologue,
    pack_tree_verify_metadata,
)
from hyperflare_recipes.components.vp_markov_shortlists import (
    PreparedVPMarkovShortlists,
    build_markov_coupled_shortlists,
    make_markov_logits_fn,
)
from hyperflare_recipes.components.vp_tree_verifier import (
    PreparedVPTreeVerifier,
    TreeVerificationResult,
    map_tree_sample_indices_to_accepted_path,
    sample_and_match_tree_verify,
)
from ignition.components.state import save_hidden
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor

SOLODSPARK_MAX_TREE_BATCH = 2
SOLODSPARK_MIN_TREE_BUDGET = 4
SOLODSPARK_MAX_TREE_BUDGET = 16
SOLODSPARK_NARROW_CHAIN_WIDTHS: tuple[int, ...] = tuple(
    sorted(DEFAULT_NARROW_CHAIN_WIDTHS)
)
SOLODSPARK_B1_BRIDGE_CHAIN_WIDTHS: tuple[int, ...] = tuple(
    sorted(DEFAULT_BRIDGE_CHAIN_WIDTHS)
)
SOLODSPARK_TREE_WIDTHS: tuple[int, ...] = tuple(sorted(DEFAULT_TREE_WIDTHS))
SOLODSPARK_COST_OPTIMAL_WIDTHS = DEFAULT_COST_OPTIMAL_WIDTHS
# Reference SM120 TP4 DeepSeek-V4.1 tree-round latency profile (ms) for widths (4, 6, 8, 16).
DEFAULT_SM120_TP4_COST_MS: tuple[float, ...] = (5.66, 6.55, 7.56, 10.95)
SOLODSPARK_SM120_TP4_COST_MS = DEFAULT_SM120_TP4_COST_MS


def _publish_tree_confidence(
    confidence_output: torch.Tensor | None,
    frame: torch.Tensor | None,
    tree: DraftTreeBatch,
    active: torch.Tensor,
    *,
    batch: int,
    max_tree_budget: int,
    conf_out: torch.Tensor | None = None,
    valid_out: torch.Tensor | None = None,
) -> None:
    """Publish exact per-depth tree survival confidence ratios into Helios's double-buffered confidence table."""
    if confidence_output is None or frame is None or max_tree_budget <= 1:
        return
    cap = int(confidence_output.shape[1])
    out_d = int(confidence_output.shape[2])
    device = active.device
    rp_src = (
        tree.confidence_reach_probs
        if tree.confidence_reach_probs is not None
        else tree.reach_probs
    )
    dep_src = (
        tree.confidence_depths if tree.confidence_depths is not None else tree.depths
    )
    if rp_src is not None and dep_src is not None:
        step_conf = compute_tree_depth_survival_confidence(
            rp_src,
            dep_src,
            active=active,
            max_drafts=out_d,
        )
    else:
        step_conf = torch.full((batch, out_d), 0.5, dtype=torch.float32, device=device)
    if active.is_cuda:
        from hyperflare_recipes.components.packed_speculation import (
            _mask_and_publish_confidence_kernel,
        )

        if conf_out is None:
            conf_out = torch.empty((batch, out_d), dtype=torch.float32, device=device)
        if valid_out is None:
            valid_out = torch.empty((batch,), dtype=torch.bool, device=device)
        act_b = active.to(torch.bool).contiguous()
        torch.library.wrap_triton(_mask_and_publish_confidence_kernel)[(1,)](
            step_conf,
            act_b,
            act_b,
            frame,
            conf_out,
            valid_out,
            confidence_output,
            step_conf.stride(0),
            B=batch,
            D=out_d,
            CAP=cap,
            OUT_D=out_d,
            BLOCK_CAP=max(16, triton.next_power_of_2(cap)),
            COMPUTE_VALID=False,
            num_warps=4,
        )
    else:
        masked = torch.where(
            active[:, None].bool(), step_conf, torch.zeros_like(step_conf)
        )
        padded = torch.zeros((cap, out_d), dtype=torch.float32, device=device)
        padded[:batch, :out_d] = masked[:, :out_d]
        confidence_output.index_copy_(0, frame.long(), padded.unsqueeze(0))


@torch.library.custom_op(
    "flare::solodspark_start_draft_kv_commit",
    mutates_args=("draft_windows",),
)
def _start_solodspark_draft_kv_commit(
    normalized_all: torch.Tensor,
    slots: torch.Tensor,
    draft_windows: list[torch.Tensor],
    stream_handle: int,
) -> None:
    """Enqueue the 3-layer FP8 draft SWA ring write on the auxiliary stream behind Helios commit."""
    w0, w1, w2 = draft_windows[0], draft_windows[1], draft_windows[2]
    main = torch.cuda.current_stream(normalized_all.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=normalized_all.device)
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        _draft_kv_write_3l_kernel[(normalized_all.shape[1], 3)](
            normalized_all,
            slots,
            w0,
            w1,
            w2,
            normalized_all.stride(0),
            normalized_all.stride(1),
            w0.stride(0),
            w1.stride(0),
            w2.stride(0),
            w0.shape[0] * 128,
            w1.shape[0] * 128,
            w2.shape[0] * 128,
            num_warps=4,
        )


@_start_solodspark_draft_kv_commit.register_fake
def _fake_start_solodspark_draft_kv_commit(
    normalized_all, slots, draft_windows, stream_handle
):
    pass


@torch.library.custom_op(
    "flare::solodspark_join_draft_kv_commit",
    mutates_args=(
        "draft_windows",
        "pending_buffers",
        "workspace_buf",
        "normalized_all",
        "flags",
    ),
)
def _join_solodspark_draft_kv_commit(
    commit_anchor: torch.Tensor,
    auxiliary: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    draft_windows: list[torch.Tensor],
    pending_buffers: list[torch.Tensor],
    workspace_buf: torch.Tensor,
    normalized_all: torch.Tensor,
    flags: list[torch.Tensor],
    stream_handle: int,
) -> None:
    """Join the auxiliary draft KV commit stream back onto the main CUDA stream."""
    dev = normalized_all.device
    torch.cuda.current_stream(dev).wait_stream(
        torch.cuda.ExternalStream(stream_handle, device=dev)
    )


@_join_solodspark_draft_kv_commit.register_fake
def _fake_join_solodspark_draft_kv_commit(
    commit_anchor,
    auxiliary,
    positions,
    slots,
    draft_windows,
    pending_buffers,
    workspace_buf,
    normalized_all,
    flags,
    stream_handle,
):
    pass


def _should_enable_async_early_engram(decoder_op, aux_stream) -> bool:
    """Return True when tree Engram publishing can safely overlap on ``aux_stream``.

    Inspects only the first Engram layer on ``decoder_op`` so an active ``side_task``
    on that layer prevents arming async overlap against a later layer.
    """
    if aux_stream is None:
        return False
    table_requests = getattr(decoder_op, "table_requests", None)
    if not (
        callable(getattr(table_requests, "start_publish_tree_engram", None))
        and callable(getattr(table_requests, "join_publish_tree_engram", None))
    ):
        return False
    for layer in getattr(decoder_op, "layers", ()):
        engram_mod = getattr(layer, "engram", None)
        if engram_mod is None:
            continue
        return getattr(engram_mod, "side_task", None) is None
    return False


def use_tree_speculation_for_batch(
    method: str | None, batch: int, *, has_litetree: bool = True
) -> bool:
    """Return True when ``batch`` uses SoloDSpark tree verification graphs instead of chain DSpark."""
    return (
        method == "solodspark"
        and has_litetree
        and 1 <= int(batch) <= SOLODSPARK_MAX_TREE_BATCH
    )


def compute_ratio2_max_odd_nodes(
    starts: torch.Tensor,
    *,
    max_budget: int,
    scratch_page_id: int = -1,
) -> torch.Tensor:
    """Return per-request odd-node staging cap guaranteeing zero collision with committed ratio=2 pages."""
    if scratch_page_id >= 0:
        return torch.full_like(starts, int(max_budget), dtype=torch.int32)
    s = starts.clamp_min(0).to(torch.int64)
    p0 = s // 128
    p_last = (s + int(max_budget) - 1) // 128
    free_in_p0 = 64 - (s % 128) // 2
    cap = torch.where(
        p_last > p0, torch.full_like(free_in_p0, int(max_budget)), free_in_p0
    )
    return cap.clamp(1, int(max_budget)).to(torch.int32)


def adaptive_tree_budgets(
    top1_logprobs: torch.Tensor,
    *,
    min_budget: int = SOLODSPARK_MIN_TREE_BUDGET,
    max_budget: int = SOLODSPARK_MAX_TREE_BUDGET,
    high_conf_logp: float = -0.35,
    low_conf_logp: float = -1.60,
) -> torch.Tensor:
    """Compute device-resident per-request adaptive tree budgets in ``[min_budget, max_budget]``.

    High drafter confidence concentrates probability mass on a narrow path (smaller budget);
    lower confidence widens branching up to ``max_budget`` without any host synchronization.
    """
    mean_lp = top1_logprobs.float().mean(dim=-1)
    span = max(float(high_conf_logp) - float(low_conf_logp), 1e-6)
    uncertainty = ((float(high_conf_logp) - mean_lp) / span).clamp(0.0, 1.0)
    raw = float(min_budget) + uncertainty * float(max_budget - min_budget)
    return torch.round(raw).to(torch.int32).clamp(int(min_budget), int(max_budget))


class SoloDSparkTreeRound:
    """CUDA-graph-safe SoloDSpark adaptive tree speculate-verify-commit round (B = 1..2).

    Pipeline per round (zero host synchronization):
      1. Blend top-8 soft Verifier Prediction Carry into DSpark draft embeddings (noise tail 128799).
      2. Run DSpark 3-layer draft forward -> draft hidden states + top-K candidate tokens/log-probs.
      3. Score transition lattice with ``PreparedLiteTreeScorer`` (+ optional Markov fusion sidecar).
      4. Apply deterministic MurmurHash3 Gumbel Hedge (``w=0.5``) and FP64 best-first tree builder
         with adaptive per-request budgets ``8..16`` (bounded by ratio=2 free staging capacity).
      5. Run tree-verify ``PreparedDecoder`` (collision-free SWA + read-only global KV + tree Engram).
      6. Run device-resident sample-and-match tree verification returning ``TreeVerificationResult``
         and standard Helios ``SpeculativeAcceptance``.
      7. Commit standard Helios ``CompletionOutputs``, path-indexed SWA + deferred global KV +
         Engram history + DSpark context rings + ``last_hidden[terminal_node]`` + top-8 Carry.
    """

    def __init__(
        self,
        *,
        decoder,
        draft,
        context,
        litetree: PreparedLiteTreeScorer,
        carry: PredictionCarryState | None = None,
        embed_weight: torch.Tensor,
        batch: int,
        max_tree_budget: int = SOLODSPARK_MAX_TREE_BUDGET,
        min_tree_budget: int = SOLODSPARK_MIN_TREE_BUDGET,
        hedge_weight: float = 0.5,
        hedge_top_p: float = 0.95,
        carry_topk: int = DEFAULT_CARRY_TOPK,
        carry_enabled: bool | None = None,
        noise_token_id: int = DSPARK_NOISE_TOKEN_ID,
        scratch_page_id: int = -1,
        commit_op: PreparedSpeculativeCommit | None = None,
        use_cost_optimal_sizing: bool = True,
        cost_optimal_widths: tuple[int, ...] = SOLODSPARK_COST_OPTIMAL_WIDTHS,
        cost_optimal_ms: tuple[float, ...] = SOLODSPARK_SM120_TP4_COST_MS,
        markov_root_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        markov_mix_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        markov_embed: torch.Tensor | None = None,
        markov_head=None,
        parent_mix_k: int = 1,
        vp_shortlist: PreparedVPMarkovShortlists | None = None,
        vp_verifier: PreparedVPTreeVerifier | None = None,
        auxiliary_stream: torch.cuda.Stream | None = None,
        overlap_context: bool = False,
        overlap_context_main: bool = False,
        context_main_dependencies: tuple[torch.Tensor, ...] = (),
        confidence_slots: int = 0,
        confidence_output: torch.Tensor | None = None,
        confidence_frame: torch.Tensor | None = None,
        tree_broadcast: PreparedTreeBroadcast | None = None,
        global_kv_index_broadcast: PreparedGlobalKVIndexBroadcast | None = None,
        async_early_engram: bool = False,
    ) -> None:
        if not 1 <= batch <= SOLODSPARK_MAX_TREE_BATCH:
            raise ValueError(
                f"SoloDSparkTreeRound supports B in [1, {SOLODSPARK_MAX_TREE_BATCH}], got {batch}"
            )
        if not 1 <= min_tree_budget <= max_tree_budget <= 64:
            raise ValueError(
                f"Invalid tree budget range [{min_tree_budget}, {max_tree_budget}]"
            )
        if len(cost_optimal_widths) != len(cost_optimal_ms) or not cost_optimal_widths:
            raise ValueError(
                "cost_optimal_widths and cost_optimal_ms must be non-empty tuples of equal length"
            )
        resolved_carry_enabled = (
            (carry is not None) if carry_enabled is None else bool(carry_enabled)
        )
        if resolved_carry_enabled and carry is None:
            raise ValueError(
                "SoloDSparkTreeRound requires carry state when carry_enabled=True"
            )
        self.decoder = decoder
        try:
            _dec_commit_params = inspect.signature(decoder.commit).parameters
        except (TypeError, ValueError, AttributeError):
            _dec_commit_params = ()
        self._decoder_commit_accepts_hidden = (
            "hidden" in _dec_commit_params
            and "last_hidden" in _dec_commit_params
            and "width" in _dec_commit_params
        )
        self.draft = draft
        self.context = context
        self.litetree = litetree
        self.carry = carry
        self.carry_enabled = resolved_carry_enabled
        self.embed_weight = embed_weight
        self.batch = int(batch)
        self.max_tree_budget = int(max_tree_budget)
        self.min_tree_budget = int(min_tree_budget)
        self.hedge_weight = float(hedge_weight)
        self.hedge_top_p = float(hedge_top_p)
        self.carry_topk = int(carry_topk)
        self.noise_token_id = int(noise_token_id)
        self.scratch_page_id = int(scratch_page_id)
        self.commit_op = commit_op
        self.use_cost_optimal_sizing = bool(use_cost_optimal_sizing)
        self.parent_mix_k = max(1, int(parent_mix_k))
        self.vp_shortlist = vp_shortlist
        self.vp_verifier = vp_verifier
        self._vp_verifier_is_prepared = isinstance(vp_verifier, PreparedVPTreeVerifier)
        if vp_verifier is not None:
            try:
                _vp_verify_params = inspect.signature(vp_verifier.__call__).parameters
            except (TypeError, ValueError, AttributeError):
                _vp_verify_params = ()
            self._vp_verifier_accepts_base_sample_idx = (
                "base_sample_indices" in _vp_verify_params
            )
        else:
            self._vp_verifier_accepts_base_sample_idx = False
        self._aux_stream = auxiliary_stream
        self._has_aux_stream = auxiliary_stream is not None
        self._aux_stream_handle = (
            int(auxiliary_stream.cuda_stream) if auxiliary_stream is not None else 0
        )
        self._draft_split_head = callable(
            getattr(draft, "run_backbone", None)
        ) and callable(getattr(draft, "run_head", None))
        self._supports_early_engram = callable(
            getattr(decoder, "publish_tree_engram", None)
        ) and bool(
            getattr(getattr(decoder, "table_requests", None), "tree_verify", False)
        )
        self.tree_broadcast = tree_broadcast
        self._tree_broadcast_supports_fused_verify = bool(
            tree_broadcast is not None
            and not getattr(tree_broadcast, "_noop", False)
            and callable(getattr(tree_broadcast, "broadcast_and_prepare_verify", None))
        )
        self.global_kv_index_broadcast = global_kv_index_broadcast
        table_requests = getattr(decoder, "table_requests", None)
        self._async_early_engram = bool(
            async_early_engram
            and self._supports_early_engram
            and self._has_aux_stream
            and callable(getattr(table_requests, "start_publish_tree_engram", None))
            and callable(getattr(table_requests, "join_publish_tree_engram", None))
        )
        self._use_vp_raw_lse = bool(
            vp_verifier is not None and getattr(vp_verifier, "compute_raw_lse", False)
        )
        self._overlap_context = bool(overlap_context and context is not None)
        self._overlap_context_main = bool(
            (not self._overlap_context) and overlap_context_main and context is not None
        )
        self._context_main_dependencies = tuple(context_main_dependencies)
        self._can_async_draft_kv_commit = bool(
            self._overlap_context
            and commit_op is not None
            and getattr(context, "fused_commit", False)
            and getattr(context, "draft_windows", None) is not None
            and getattr(context, "stream_handle", None) is not None
        )
        self.confidence_output = confidence_output
        self.confidence_frame = confidence_frame
        self._publish_confidence_enabled = bool(
            confidence_output is not None
            and confidence_frame is not None
            and self.max_tree_budget > 1
        )
        inferred_slots = (
            int(confidence_output.shape[2])
            if self._publish_confidence_enabled and int(confidence_slots) <= 0
            else max(0, int(confidence_slots))
        )
        self.confidence_slots = inferred_slots
        self._confidence_width = (
            max(self.max_tree_budget, self.confidence_slots + 1)
            if self.confidence_slots > 0
            else None
        )
        self.pipelined_scorer = (
            PreparedPipelinedShortlistLiteTree(
                vp_shortlist, litetree, auxiliary_stream=auxiliary_stream
            )
            if vp_shortlist is not None
            else None
        )
        if markov_root_fn is not None:
            self._markov_root_fn = markov_root_fn
            self._markov_mix_fn = markov_mix_fn
        elif markov_embed is not None and markov_head is not None:
            self._markov_root_fn = make_markov_logits_fn(markov_embed, markov_head)
            self._markov_mix_fn = None
        else:
            self._markov_root_fn = None
            self._markov_mix_fn = None
        active_pairs = [
            (int(v), float(c))
            for v, c in zip(cost_optimal_widths, cost_optimal_ms)
            if self.min_tree_budget <= int(v) <= self.max_tree_budget
        ]
        if not active_pairs:
            active_pairs = [(self.max_tree_budget, float(cost_optimal_ms[-1]))]
        self.cost_optimal_widths = tuple(v for v, _ in active_pairs)
        self.cost_optimal_ms = tuple(c for _, c in active_pairs)
        dev = embed_weight.device
        total = self.batch * self.max_tree_budget
        self._verify_qsl = persistent_copy(
            torch.arange(
                0, total + 1, self.max_tree_budget, dtype=torch.int32, device=dev
            )
        )
        self._verify_live_counts = persistent_copy(
            torch.tensor([total, self.batch], dtype=torch.int32, device=dev)
        )
        self._verify_sample_indices = persistent_copy(
            torch.arange(total, dtype=torch.int64, device=dev)
        )
        self._verify_requests = persistent_copy(
            torch.arange(self.batch, dtype=torch.int32, device=dev)[:, None]
            .expand(self.batch, self.max_tree_budget)
            .reshape(-1)
            .contiguous()
        )
        record_numeric_tensor(self._verify_qsl)
        record_numeric_tensor(self._verify_live_counts)
        record_numeric_tensor(self._verify_sample_indices)
        record_numeric_tensor(self._verify_requests)
        if self._publish_confidence_enabled and not self._tree_broadcast_supports_fused_verify:
            assert confidence_output is not None
            out_d = int(confidence_output.shape[2])
            self._conf_scratch_out: torch.Tensor | None = persistent_copy(
                torch.zeros((self.batch, out_d), dtype=torch.float32, device=dev)
            )
            self._conf_scratch_valid: torch.Tensor | None = persistent_copy(
                torch.zeros((self.batch,), dtype=torch.bool, device=dev)
            )
        else:
            self._conf_scratch_out = None
            self._conf_scratch_valid = None

    def run_step(
        self,
        *,
        slots: torch.Tensor,
        generations: torch.Tensor,
        pending_tokens: torch.Tensor,
        starts: torch.Tensor,
        state_rows: torch.Tensor,
        page_table: torch.Tensor,
        active: torch.Tensor,
        seeds: torch.Tensor,
        draft_metadata: Metadata,
        temperatures: torch.Tensor | None = None,
        eos_ids: torch.Tensor | None = None,
        eos_counts: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        fixed_budget: int | None = None,
        pool=None,
        global_kv_indices: torch.Tensor | None = None,
        max_odd_nodes: torch.Tensor | None = None,
    ) -> tuple[DraftTreeBatch, TreeVerificationResult]:
        """Execute one complete SoloDSpark tree round end-to-end on device."""
        device = starts.device
        batch = self.batch
        block_size = int(draft_metadata.max_query_tokens)
        k_cand = int(self.litetree.config.top_k)
        use_aux = self._has_aux_stream and pending_tokens.is_cuda

        # Stage 1: Fork LiteTree root projection + depth-0 sharded Markov logits behind draft backbone.
        draft_kw: dict[str, object] = {}
        if self.carry_enabled:
            blended_emb = self.carry.blend_embeddings(
                self.embed_weight,
                slots,
                generations,
                pending_tokens,
                active,
                starts=starts,
                block_size=block_size,
            )
            draft_kw["precomputed_embedding"] = blended_emb
        if global_kv_indices is not None:
            draft_kw["global_kv_indices"] = global_kv_indices

        root_state = None
        mk_d0_local = None
        root_pending: LiteTreeAuxPending | None = None
        if use_aux:
            root_state, mk_d0_local, root_pending = self.litetree.start_prepare_root(
                pending_tokens,
                auxiliary_stream_handle=self._aux_stream_handle,
                vp_shortlist=self.vp_shortlist,
                anchors=(draft_metadata.token_ids, draft_metadata.positions),
            )

        # Stage 2: Run draft backbone, fork LiteTree hidden projection behind draft LM head, then join.
        hidden_state = None
        hidden_pending: LiteTreeAuxPending | None = None
        if use_aux and self._draft_split_head:
            _, normed_flat = self.draft.run_backbone(draft_metadata, **draft_kw)
            normed_3d = normed_flat.view(batch, -1, normed_flat.shape[-1])
            draft_depth = min(
                int(normed_3d.shape[1]),
                int(self.litetree.config.depth),
                max(1, self.max_tree_budget - 1),
            )
            head_hidden = normed_3d[:, :draft_depth, :].contiguous()
            hidden_state, hidden_pending = self.litetree.start_prepare_hidden(
                head_hidden,
                auxiliary_stream_handle=self._aux_stream_handle,
                anchors=(normed_flat,),
            )
            draft_logits = self.draft.run_head(normed_flat)
            draft_logits_3d = draft_logits.view(batch, -1, draft_logits.shape[-1])
        else:
            draft_logits, _, draft_features = self.draft(draft_metadata, **draft_kw)
            draft_logits_3d = draft_logits.view(batch, -1, draft_logits.shape[-1])
            draft_depth = min(
                int(draft_logits_3d.shape[1]),
                int(self.litetree.config.depth),
                max(1, self.max_tree_budget - 1),
            )
            lt_hidden_src = draft_features.get("normed_hidden")
            if lt_hidden_src is None:
                lt_hidden_src = draft_features["head_hidden"]
            head_hidden = lt_hidden_src[:, :draft_depth, :].contiguous()

        pending_aux = [p for p in (root_pending, hidden_pending) if p is not None]
        if pending_aux:
            PreparedLiteTreeScorer.join_auxiliary(
                pending_aux,
                [draft_logits],
                auxiliary_stream_handle=self._aux_stream_handle,
            )

        # Stage 3: Pipelined vocabulary-parallel Markov shortlists overlapped with LiteTree + fused Hedge.
        draft_logits_d = draft_logits_3d[:, :draft_depth, :]
        if self.pipelined_scorer is not None:
            top_lp, top_ids, unhedged_scores, _, hedged_scores = self.pipelined_scorer(
                draft_logits_d,
                pending_tokens,
                head_hidden,
                temperatures=temperatures,
                seeds=seeds if self.hedge_weight > 0.0 else None,
                root_positions=starts if self.hedge_weight > 0.0 else None,
                hedge_w=self.hedge_weight,
                hedge_top_p=self.hedge_top_p,
                root_state=root_state,
                hidden_state=hidden_state,
                precomputed_markov_d0=mk_d0_local,
            )
            lattice_scores = unhedged_scores if hedged_scores is None else hedged_scores
        else:
            if self._markov_root_fn is not None:
                top_lp, top_ids = build_markov_coupled_shortlists(
                    draft_logits_d,
                    pending_tokens,
                    top_k=k_cand,
                    markov_root_fn=self._markov_root_fn,
                    markov_mix_fn=self._markov_mix_fn,
                    noise_token_id=self.noise_token_id,
                    parent_mix_k=self.parent_mix_k,
                    temperatures=temperatures,
                )
            else:
                z_d = draft_logits_d.float().clone()
                if 0 <= self.noise_token_id < z_d.shape[-1]:
                    z_d[:, :, self.noise_token_id] = -float("inf")
                lse = torch.logsumexp(z_d, dim=-1, keepdim=True)
                top_vals, top_ids = torch.topk(z_d, k=k_cand, dim=-1)
                top_lp = (top_vals - lse).contiguous()
                top_ids = top_ids.to(torch.int64).contiguous()

            if self.hedge_weight > 0.0 and top_ids.is_cuda:
                unhedged_scores, _, lattice_scores = self.litetree.score_with_hedge(
                    pending_tokens,
                    head_hidden,
                    top_lp,
                    top_ids,
                    seeds=seeds,
                    root_positions=starts,
                    hedge_w=self.hedge_weight,
                    hedge_top_p=self.hedge_top_p,
                    temperatures=temperatures,
                    root_state=root_state,
                    hidden_state=hidden_state,
                )
            else:
                unhedged_scores, _ = self.litetree.score(
                    pending_tokens,
                    head_hidden,
                    top_lp,
                    top_ids,
                    root_state=root_state,
                    hidden_state=hidden_state,
                )
                if self.hedge_weight > 0.0:
                    hedged_scores = hedge_scores_batched(
                        unhedged_scores,
                        top_ids,
                        top_lp,
                        seeds,
                        starts,
                        w=self.hedge_weight,
                        top_p=self.hedge_top_p,
                    )
                    if isinstance(temperatures, torch.Tensor):
                        use_hedge = (
                            temperatures.to(device=device, dtype=torch.float32).reshape(
                                batch
                            )
                            > 0.0
                        ).view(batch, 1, 1, 1)
                        lattice_scores = torch.where(
                            use_hedge, hedged_scores, unhedged_scores
                        )
                    elif temperatures is not None and float(temperatures) <= 0.0:
                        lattice_scores = unhedged_scores
                    else:
                        lattice_scores = hedged_scores
                else:
                    lattice_scores = unhedged_scores

        # Stage 4: Prefix-sliced best-first tree build with optional full-width survival confidence expansion.
        max_odd = (
            max_odd_nodes
            if max_odd_nodes is not None
            else compute_ratio2_max_odd_nodes(
                starts,
                max_budget=self.max_tree_budget,
                scratch_page_id=self.scratch_page_id,
            )
        )
        if fixed_budget is not None:
            budgets = torch.full(
                (batch,), int(fixed_budget), dtype=torch.int32, device=device
            )
            tree = build_best_first_trees_batched(
                lattice_scores,
                top_ids,
                pending_tokens,
                starts,
                max_budget=self.max_tree_budget,
                budgets=budgets,
                max_odd_nodes=max_odd,
                sizing_scores=unhedged_scores,
                confidence_width=self._confidence_width,
            )
        elif self.use_cost_optimal_sizing:
            tree = build_best_first_trees_batched(
                lattice_scores,
                top_ids,
                pending_tokens,
                starts,
                max_budget=self.max_tree_budget,
                max_odd_nodes=max_odd,
                sizing_scores=unhedged_scores,
                candidate_widths=self.cost_optimal_widths,
                cost_ms=self.cost_optimal_ms,
                confidence_width=self._confidence_width,
            )
        else:
            budgets = adaptive_tree_budgets(
                top_lp[:, :, 0],
                min_budget=self.min_tree_budget,
                max_budget=self.max_tree_budget,
            )
            tree = build_best_first_trees_batched(
                lattice_scores,
                top_ids,
                pending_tokens,
                starts,
                max_budget=self.max_tree_budget,
                budgets=budgets,
                max_odd_nodes=max_odd,
                sizing_scores=unhedged_scores,
                confidence_width=self._confidence_width,
            )

        # Stage 5: Rank-0 tree consensus broadcast, verify metadata packing, confidence publish, and early tree Engram.
        raw_history = None
        pending_engram = None
        if self._tree_broadcast_supports_fused_verify and tree.tokens.is_cuda:
            assert self.tree_broadcast is not None
            tree, verify_meta, tree_parents = (
                self.tree_broadcast.broadcast_and_prepare_verify(
                    tree,
                    active=active,
                    starts=starts,
                    state_rows=state_rows,
                    page_table=page_table,
                    qsl=self._verify_qsl,
                    live_counts=self._verify_live_counts,
                    sample_indices=self._verify_sample_indices,
                    requests=self._verify_requests,
                    confidence_output=self.confidence_output
                    if self._publish_confidence_enabled
                    else None,
                    confidence_frame=self.confidence_frame
                    if self._publish_confidence_enabled
                    else None,
                )
            )
            if self._supports_early_engram:
                # broadcast_and_prepare_verify already packed verify_meta and published confidence,
                # so no intervening work remains to overlap with an auxiliary-stream Engram fork/join.
                raw_history = self.decoder.publish_tree_engram(
                    token_ids=tree.tokens,
                    tree_parents=tree.parents,
                    starts=starts,
                    state_rows=state_rows,
                    query_start_loc=self._verify_qsl,
                    live_counts=self._verify_live_counts,
                    lengths=verify_meta.lengths,
                )
        else:
            if self.tree_broadcast is not None:
                tree = self.tree_broadcast(tree, starts=starts)
            if self._supports_early_engram:
                active_lengths = torch.where(
                    active.bool(),
                    tree.lengths.to(torch.int32),
                    torch.zeros_like(tree.lengths, dtype=torch.int32),
                )
                if self._async_early_engram:
                    pending_engram = (
                        self.decoder.table_requests.start_publish_tree_engram(
                            token_ids=tree.tokens,
                            tree_parents=tree.parents,
                            starts=starts,
                            state_rows=state_rows,
                            auxiliary_stream_handle=self._aux_stream_handle,
                            has_auxiliary_stream=True,
                            query_start_loc=self._verify_qsl,
                            live_counts=self._verify_live_counts,
                            lengths=active_lengths,
                            anchors=(tree.tokens,),
                        )
                    )
                else:
                    raw_history = self.decoder.publish_tree_engram(
                        token_ids=tree.tokens,
                        tree_parents=tree.parents,
                        starts=starts,
                        state_rows=state_rows,
                        query_start_loc=self._verify_qsl,
                        live_counts=self._verify_live_counts,
                        lengths=active_lengths,
                    )
            if self._publish_confidence_enabled:
                _publish_tree_confidence(
                    self.confidence_output,
                    self.confidence_frame,
                    tree,
                    active,
                    batch=batch,
                    max_tree_budget=self.max_tree_budget,
                    conf_out=self._conf_scratch_out,
                    valid_out=self._conf_scratch_valid,
                )

            verify_meta, tree_parents = pack_tree_verify_metadata(
                tree,
                active=active,
                starts=starts,
                state_rows=state_rows,
                page_table=page_table,
                qsl=self._verify_qsl,
                live_counts=self._verify_live_counts,
                sample_indices=self._verify_sample_indices,
            )
        if pending_engram is not None:
            raw_history = self.decoder.table_requests.join_publish_tree_engram(
                pending_engram, verify_meta.token_ids
            )
        if raw_history is not None:
            hidden, logits, auxiliary, records = self.decoder(
                verify_meta,
                tree_parents=tree_parents,
                scratch_page_id=self.scratch_page_id,
                precomputed_raw_history=raw_history,
            )
        else:
            hidden, logits, auxiliary, records = self.decoder(
                verify_meta,
                tree_parents=tree_parents,
                scratch_page_id=self.scratch_page_id,
            )

        # Stage 6: Fork DSpark context preparation on auxiliary stream behind vocabulary-parallel tree verification.
        pending_context = None
        pending_context_main = None
        if auxiliary is not None:
            if self._overlap_context:
                pending_context = self.context.start_prepare(
                    auxiliary, verify_meta, anchors=(logits,)
                )
            elif self._overlap_context_main:
                pending_context_main = self.context.start_prepare_main(
                    auxiliary, anchors=(logits,)
                )

        verify_logits_3d = logits.view(batch, self.max_tree_budget, -1)
        if self.vp_verifier is not None:
            vp_verify_kw: dict[str, object] = {}
            if self._vp_verifier_accepts_base_sample_idx:
                vp_verify_kw["base_sample_indices"] = self._verify_sample_indices
            verification = self.vp_verifier(
                tree,
                verify_logits_3d,
                seeds=seeds,
                root_positions=starts,
                active=active,
                slots=slots,
                temperature=1.0 if temperatures is None else temperatures,
                token_limits=token_limits,
                eos_ids=eos_ids,
                eos_counts=eos_counts,
                carry_block=self.carry.max_block if self.carry_enabled else 1,
                **vp_verify_kw,
            )
        else:
            verification = sample_and_match_tree_verify(
                tree,
                seeds=seeds,
                root_positions=starts,
                active=active,
                target_logits=verify_logits_3d,
                temperature=1.0 if temperatures is None else temperatures,
                token_limits=token_limits,
                row_slot_ids=slots
                if (eos_ids is not None or eos_counts is not None)
                else None,
                eos_ids=eos_ids,
                eos_counts=eos_counts,
                carry_block=self.carry.max_block if self.carry_enabled else 1,
                carry_topk=self.carry_topk,
                mask_token_id=self.noise_token_id,
                compute_carry_top8=self.carry_enabled,
            )

        # Stage 7: Path-indexed decoder + hidden commits concurrent with auxiliary context preparation,
        # followed by overlapped draft KV commit on the auxiliary stream beside Helios commit + VP logprobs.
        accepted_counts = (
            verification.path_len
            if self._vp_verifier_is_prepared
            else torch.where(
                active.bool(),
                verification.path_len,
                torch.zeros_like(verification.path_len),
            )
        )
        fuse_hidden_commit = pool is not None and self._decoder_commit_accepts_hidden
        commit_kw: dict[str, object] = {"accepted_path": verification.path_nodes}
        if self.global_kv_index_broadcast is not None:
            commit_kw["broadcast_indices_fn"] = self.global_kv_index_broadcast
        if fuse_hidden_commit:
            commit_kw["hidden"] = hidden
            commit_kw["last_hidden"] = pool.last_hidden
            commit_kw["width"] = self.max_tree_budget
        self.decoder.commit(accepted_counts, records, verify_meta, **commit_kw)
        if pool is not None and not fuse_hidden_commit:
            term_flat = torch.arange(
                batch, dtype=torch.int64, device=device
            ) * self.max_tree_budget + verification.terminal_node.to(torch.int64)
            save_hidden(hidden[term_flat], pool.last_hidden, state_rows, active.bool())
        if (
            self.carry_enabled
            and self.carry is not None
            and verification.carry_top8_ids is not None
            and verification.carry_top8_probs is not None
        ):
            self.carry.update(
                verification.carry_top8_ids,
                verification.carry_top8_probs,
                verification.bonus_tokens,
                slots,
                generations,
                active.bool(),
                starts=starts,
                accepted_counts=accepted_counts,
                carry_src_rows=verification.carry_src_rows,
                verify_tokens=tree.tokens,
            )

        if (
            pending_context is not None
            and self._can_async_draft_kv_commit
            and accepted_counts.is_cuda
        ):
            ctx_aux, ctx_pos, ctx_bufs, ctx_ws, ctx_norm = pending_context
            ctx_slots = _build_tree_context_slots(
                verify_meta, accepted_counts, verification.path_nodes
            )
            draft_windows = list(self.context.draft_windows)
            _start_solodspark_draft_kv_commit(
                ctx_norm,
                ctx_slots,
                draft_windows,
                self.context.stream_handle,
            )
            logits_c = logits.contiguous()
            order_barrier(logits_c, draft_windows)
            order_barrier(verification.path_input_tokens, draft_windows)
            path_sample_idx = (
                verification.path_sample_indices
                if verification.path_sample_indices is not None
                else map_tree_sample_indices_to_accepted_path(
                    self._verify_sample_indices,
                    verification.path_nodes,
                    batch=batch,
                    width=self.max_tree_budget,
                )
            )
            commit_kw: dict[str, object] = {}
            if self._use_vp_raw_lse and verification.path_raw_lse is not None:
                commit_kw["raw_lse"] = verification.path_raw_lse
            committed = self.commit_op(
                logits_c,
                acceptance=verification.acceptance,
                inputs=verification.path_input_tokens,
                slots=slots,
                generations=generations,
                token_limits=token_limits,
                sample_indices=path_sample_idx,
                **commit_kw,
            )
            ctx_flags = list(getattr(self.context, "_context_flag_tensors", ()) or ())
            _join_solodspark_draft_kv_commit(
                committed.emitted_count,
                ctx_aux,
                ctx_pos,
                ctx_slots,
                draft_windows,
                ctx_bufs,
                ctx_ws,
                ctx_norm,
                ctx_flags,
                self.context.stream_handle,
            )
        else:
            if self.commit_op is not None:
                path_sample_idx = (
                    verification.path_sample_indices
                    if verification.path_sample_indices is not None
                    else map_tree_sample_indices_to_accepted_path(
                        self._verify_sample_indices,
                        verification.path_nodes,
                        batch=batch,
                        width=self.max_tree_budget,
                    )
                )
                commit_kw = {}
                if self._use_vp_raw_lse and verification.path_raw_lse is not None:
                    commit_kw["raw_lse"] = verification.path_raw_lse
                self.commit_op(
                    logits.contiguous(),
                    acceptance=verification.acceptance,
                    inputs=verification.path_input_tokens,
                    slots=slots,
                    generations=generations,
                    token_limits=token_limits,
                    sample_indices=path_sample_idx,
                    **commit_kw,
                )
            if pending_context is not None:
                self.context.commit_prepared(
                    pending_context,
                    accepted_counts,
                    verify_meta,
                    accepted_path=verification.path_nodes,
                )
            elif pending_context_main is not None:
                self.context.commit_prepared_main(
                    pending_context_main,
                    accepted_counts,
                    verify_meta,
                    dependencies=self._context_main_dependencies,
                    accepted_path=verification.path_nodes,
                )
            elif self.context is not None and auxiliary is not None:
                self.context(
                    auxiliary,
                    accepted_counts,
                    verify_meta,
                    accepted_path=verification.path_nodes,
                )
        return tree, verification


class _LocalMarkovProjection:
    """Zero-collective full-vocabulary FP32 Markov logits from replicated embed and FP8/BF16 head."""

    def __init__(
        self,
        markov_embed: torch.Tensor,
        markov_head,
        tokens: torch.Tensor,
        *,
        session,
        name: str,
    ) -> None:
        from hyperflare_recipes.components.embedding import PreparedEmbedding
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from hyperflare_recipes.components.markov_sampling import (
            PreparedRowScaledFP8MarkovProjection,
            RowScaledFP8MarkovWeight,
        )

        rows, device = int(tokens.numel()), tokens.device
        rank = int(markov_embed.shape[1])
        vocab = int(markov_embed.shape[0])
        embedding = torch.zeros((rows, rank), dtype=torch.bfloat16, device=device)
        output = torch.zeros((rows, vocab), dtype=torch.float32, device=device)
        self.embed = PreparedEmbedding(
            markov_embed, tokens, embedding, session=session, name=name + ".embed"
        ).functional(session=session, dynamic_inputs=True)
        if isinstance(markov_head, RowScaledFP8MarkovWeight):
            self.projection = PreparedRowScaledFP8MarkovProjection(
                embedding, markov_head, output, session=session, name=name + ".head"
            ).functional(session=session)
        else:
            self.projection = UnquantizedProjection(
                embedding, markov_head, output, session=session, name=name + ".head"
            ).functional(session=session)

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.projection(self.embed(token_ids=tokens)).float()


def _prepare_global_kv_index_broadcast(
    gk_state: object | None,
    *,
    batch: int,
    world_size: int,
    device: torch.device,
    result_runtime: object,
    session: object,
    coordinator: object,
    name: str,
    draft_op: object,
    draft_weights: object,
):
    """Build TP GlobalKVIndex broadcast or fail closed if active GlobalKVTap cannot broadcast."""
    if world_size <= 1 or gk_state is None:
        return None
    topk = int(gk_state.indices.shape[1])
    if PreparedGlobalKVIndexBroadcast.fits(
        batch, topk, result_runtime, allow_chunked=True
    ):
        return PreparedGlobalKVIndexBroadcast(
            batch=batch,
            topk=topk,
            device=device,
            runtime=result_runtime,
            session=session,
            coordinator=coordinator,
            name=name,
        )
    tap_w = getattr(draft_weights, "global_kv_tap", None)
    tap_max_b = int(getattr(tap_w, "max_batch", 15)) if tap_w is not None else 15
    if getattr(draft_op, "global_kv_tap", None) is not None or (
        tap_w is not None and batch <= tap_max_b
    ):
        raise ValueError(
            f"GlobalKVTap draft batch={batch} (max_batch={tap_max_b}) on TP={world_size} "
            "requires a result_runtime capable of PreparedGlobalKVIndexBroadcast"
        )
    return None


class PreparedSoloDSparkHeliosRound:
    """Helios-callable SoloDSpark tree round registered for B = 1..2."""

    def __init__(
        self,
        owner,
        batch: int,
        max_tree_budget: int,
        name: str,
        *,
        min_tree_budget: int = SOLODSPARK_MIN_TREE_BUDGET,
        hedge_weight: float = 0.5,
        hedge_top_p: float = 0.95,
        use_cost_optimal_sizing: bool = False,
        cost_optimal_widths: tuple[int, ...] = SOLODSPARK_COST_OPTIMAL_WIDTHS,
        cost_optimal_ms: tuple[float, ...] = SOLODSPARK_SM120_TP4_COST_MS,
        carry_enabled: bool | None = None,
        parent_mix_k: int = 1,
        draft_block_size: int | None = None,
        prefix_limits: torch.Tensor | None = None,
        confidence_output: torch.Tensor | None = None,
        shared_draft_backbone=None,
        shared_litetree=None,
        shared_markov_root=None,
        shared_markov_mix=None,
        shared_vp_shortlist_gather=None,
    ) -> None:
        self.owner = owner
        self.batch = int(batch)
        self.max_tree_budget = int(max_tree_budget)
        self.min_tree_budget = int(min(min_tree_budget, max_tree_budget))
        self.hedge_weight = float(hedge_weight)
        self.hedge_top_p = float(hedge_top_p)
        self.use_cost_optimal_sizing = bool(use_cost_optimal_sizing)
        self.cost_optimal_widths = tuple(int(v) for v in cost_optimal_widths)
        self.cost_optimal_ms = tuple(float(c) for c in cost_optimal_ms)
        self.carry_enabled = carry_enabled
        self.parent_mix_k = max(1, int(parent_mix_k))
        self.draft_block_size = (
            None if draft_block_size is None else int(draft_block_size)
        )
        self.prefix_limits = prefix_limits
        self.confidence_output = confidence_output
        self.shared_draft_backbone = shared_draft_backbone
        self.shared_litetree = shared_litetree
        self.shared_markov_root = shared_markov_root
        self.shared_markov_mix = shared_markov_mix
        self.shared_vp_shortlist_gather = shared_vp_shortlist_gather
        self.name = name
        self.round: SoloDSparkTreeRound | None = None
        self.commit_op: PreparedSpeculativeCommit | None = None
        self.draft_op = None
        self.litetree_scorer: PreparedLiteTreeScorer | None = None
        self.markov_root = None
        self.markov_mix = None
        self.vp_shortlist_gather = None
        self._draft_meta_qsl: torch.Tensor | None = None
        self._draft_meta_live: torch.Tensor | None = None
        self._draft_meta_samples: torch.Tensor | None = None
        self._draft_meta_requests: torch.Tensor | None = None
        self._resolved_draft_block_size: int = 0
        self._has_parameters: bool = False
        self._state_rows_2d: bool = False

    def prepare(self) -> None:
        o = self.owner
        b = self.batch
        w = self.max_tree_budget
        device = o.pool.backing.device
        solodspark = getattr(o.weights, "solodspark", None)
        if solodspark is None or solodspark.litetree is None:
            raise ValueError(
                "SoloDSpark tree round requires loaded weights.solodspark.litetree artifacts"
            )
        shard = getattr(o.weights, "shard", None)
        world_size = 1 if shard is None else int(shard.world_size)
        rank = 0 if shard is None else int(shard.rank)
        result_runtime = getattr(o, "result_runtime", None)
        if world_size > 1 and result_runtime is None:
            raise ValueError(
                "PreparedSoloDSparkHeliosRound requires result_runtime when world_size > 1"
            )
        block = (
            int(o.block_size)
            if self.draft_block_size is None
            else self.draft_block_size
        )
        self._resolved_draft_block_size = block
        draft_tokens = b * block
        verify_tokens = b * w
        blocks = int(o.inputs.page_tables.shape[1])
        self._has_parameters = hasattr(o.requests, "parameters")
        self._state_rows_2d = o.inputs.request_state_rows.ndim == 2

        draft_qsl = persistent_copy(
            torch.arange(0, draft_tokens + 1, block, dtype=torch.int32, device=device)
        )
        draft_live = persistent_copy(
            torch.tensor([draft_tokens, b], dtype=torch.int32, device=device)
        )
        draft_samples = persistent_copy(
            torch.arange(draft_tokens, dtype=torch.int64, device=device)
        )
        draft_requests = persistent_copy(
            torch.arange(b, dtype=torch.int32, device=device)[:, None]
            .expand(b, block)
            .reshape(-1)
            .contiguous()
        )
        record_numeric_tensor(draft_qsl)
        record_numeric_tensor(draft_live)
        record_numeric_tensor(draft_samples)
        record_numeric_tensor(draft_requests)
        self._draft_meta_qsl = draft_qsl
        self._draft_meta_live = draft_live
        self._draft_meta_samples = draft_samples
        self._draft_meta_requests = draft_requests

        draft_pt = torch.zeros((b, blocks), dtype=torch.int32, device=device)
        draft_meta = Metadata(
            token_ids=torch.zeros((draft_tokens,), dtype=torch.int64, device=device),
            positions=torch.arange(draft_tokens, dtype=torch.int64, device=device),
            requests=torch.arange(b, dtype=torch.int32, device=device)[:, None]
            .expand(b, block)
            .reshape(-1)
            .contiguous(),
            query_start_loc=draft_qsl,
            starts=torch.zeros((b,), dtype=torch.int64, device=device),
            lengths=torch.full((b,), block, dtype=torch.int32, device=device),
            state_rows=torch.arange(1, b + 1, dtype=torch.int64, device=device),
            page_table=draft_pt,
            token_page_table=_expand_token_page_table(draft_pt, b, block),
            live_counts=draft_live,
            sample_indices=draft_samples,
            max_query_tokens=block,
        )
        verify_qsl = torch.arange(
            0, verify_tokens + 1, w, dtype=torch.int32, device=device
        )
        verify_pt = torch.zeros((b, blocks), dtype=torch.int32, device=device)
        verify_meta = Metadata(
            token_ids=torch.zeros((verify_tokens,), dtype=torch.int64, device=device),
            positions=torch.arange(verify_tokens, dtype=torch.int64, device=device),
            requests=torch.arange(b, dtype=torch.int32, device=device)[:, None]
            .expand(b, w)
            .reshape(-1)
            .contiguous(),
            query_start_loc=verify_qsl,
            starts=torch.zeros((b,), dtype=torch.int64, device=device),
            lengths=torch.full((b,), w, dtype=torch.int32, device=device),
            state_rows=torch.arange(1, b + 1, dtype=torch.int64, device=device),
            page_table=verify_pt,
            token_page_table=_expand_token_page_table(verify_pt, b, w),
            live_counts=torch.tensor(
                [verify_tokens, b], dtype=torch.int32, device=device
            ),
            sample_indices=torch.arange(
                verify_tokens, dtype=torch.int64, device=device
            ),
            max_query_tokens=w,
        )
        effective_carry = (
            bool(solodspark.carry_enabled)
            if self.carry_enabled is None
            else bool(self.carry_enabled)
        )
        if (
            effective_carry
            and world_size > 1
            and getattr(o, "vocabulary_parallel_sampling", False)
        ):
            raise ValueError(
                "SoloDSpark checkpoints with carry_enabled=True do not support "
                "vocabulary_parallel_sampling on TP > 1"
            )
        use_vp = bool(
            getattr(o, "vocabulary_parallel_sampling", False)
            and world_size > 1
            and getattr(o, "sampling_runtime", None) is not None
            and getattr(o, "logprob_runtime", None) is not None
            and not effective_carry
        )
        draft_depth = min(block, int(solodspark.litetree.config.depth), max(1, w - 1))

        draft_scratch = o.draft_scratch.rows(draft_tokens, draft_tokens)
        draft_kwargs: dict[str, object] = dict(
            session=o.session,
            name=f"{self.name}.draft",
            workspace=o.workspace,
            vocabulary_parallel=use_vp,
            logit_slice=(0, draft_depth),
            **o.collectives,
        )
        if self.shared_draft_backbone is not None:
            draft_kwargs["backbone"] = self.shared_draft_backbone
        draft_op = o.forwards.draft(
            o.weights, draft_scratch, draft_meta, o.pool, **draft_kwargs
        )
        if hasattr(draft_op, "release_outputs"):
            draft_op.release_outputs()
        self.draft_op = draft_op

        verify_scratch = o.scratch.rows(verify_tokens, verify_tokens)
        decoder_op = o.forwards.decoder(
            o.weights,
            o.tables,
            verify_scratch,
            verify_meta,
            o.pool,
            mode="verify",
            session=o.session,
            name=f"{self.name}.verify",
            workspace=o.workspace,
            vocabulary_parallel=use_vp,
            tree_verify=True,
            **o.collectives,
        )
        dec_local_logits = getattr(decoder_op, "local_logits", None)
        weight_head = getattr(o.weights, "head", None)
        verify_local_vocab = (
            int(dec_local_logits.shape[-1])
            if dec_local_logits is not None
            else (
                int(weight_head.shape[0])
                if weight_head is not None
                else int(o.requests.vocab_size)
            )
        )
        if hasattr(decoder_op, "release_outputs"):
            decoder_op.release_outputs()
        aux_shape = getattr(decoder_op, "auxiliary_shape", (verify_tokens, 0))
        context_op = (
            o.forwards.context(
                o.weights,
                torch.zeros(aux_shape, dtype=torch.bfloat16, device=device),
                verify_meta,
                o.pool,
                session=o.session,
                name=f"{self.name}.context",
                workspace=o.workspace,
            ).functional()
            if aux_shape[1] > 0
            else None
        )
        draft_weights = getattr(o.weights, "draft", None)
        if self.shared_litetree is not None:
            litetree_scorer = self.shared_litetree
        else:
            lt_markov_embed = None
            lt_markov_head = None
            if solodspark.litetree.markov_fusion is None and draft_weights is not None:
                lt_markov_embed = getattr(draft_weights, "markov_embedding", None)
                lt_markov_head = (
                    solodspark.replicated_markov_head
                    if solodspark.replicated_markov_head is not None
                    else getattr(draft_weights, "markov_head", None)
                )
            litetree_scorer = PreparedLiteTreeScorer(
                solodspark.litetree,
                o.weights.embedding,
                markov_embed=lt_markov_embed,
                markov_head=lt_markov_head,
                bf16_projections=bool(device.type == "cuda"),
            )
        self.litetree_scorer = litetree_scorer

        vp_shortlist = None
        vp_verifier = None
        markov_root = self.shared_markov_root
        markov_mix = self.shared_markov_mix
        if use_vp:
            draft_local_vocab = int(draft_op.local_logit_shape[-1])
            draft_start = rank * draft_local_vocab
            verify_start = rank * verify_local_vocab
            mk_embed = (
                getattr(draft_weights, "markov_embedding", None)
                if draft_weights is not None
                else None
            )
            mk_head = (
                getattr(draft_weights, "markov_head", None)
                if draft_weights is not None
                else None
            )
            vp_shortlist = PreparedVPMarkovShortlists(
                batch=b,
                depth=draft_depth,
                local_vocab=draft_local_vocab,
                vocab_size=o.requests.vocab_size,
                top_k=int(solodspark.litetree.config.top_k),
                start=draft_start,
                world_size=world_size,
                device=device,
                markov_embed=mk_embed,
                markov_head=mk_head,
                noise_token_id=o.weights.config.draft.noise_token,
                parent_mix_k=self.parent_mix_k,
                runtime=o.logprob_runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=f"{self.name}.vp_shortlist",
                shared_gather=self.shared_vp_shortlist_gather,
            )
            self.vp_shortlist_gather = vp_shortlist.gather
            vp_verifier = PreparedVPTreeVerifier(
                batch=b,
                nodes=w,
                local_vocab=verify_local_vocab,
                vocab_size=o.requests.vocab_size,
                start=verify_start,
                world_size=world_size,
                device=device,
                requests=o.requests,
                apply_filters=bool(getattr(o, "vocabulary_filter_targets", False)),
                compute_raw_lse=True,
                runtime=o.sampling_runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=f"{self.name}.vp_verify",
            )
        elif (
            markov_root is None
            and o.forwards.markov is not None
            and draft_weights is not None
            and getattr(draft_weights, "markov_head", None) is not None
        ):
            replicated_mk = getattr(solodspark, "replicated_markov_head", None)
            m_mix = min(self.parent_mix_k, int(solodspark.litetree.config.top_k))
            if replicated_mk is not None:
                markov_root = _LocalMarkovProjection(
                    draft_weights.markov_embedding,
                    replicated_mk,
                    torch.zeros(b, dtype=torch.int64, device=device),
                    session=o.session,
                    name=f"{self.name}.markov_root",
                )
                if draft_depth > 1:
                    markov_mix = _LocalMarkovProjection(
                        draft_weights.markov_embedding,
                        replicated_mk,
                        torch.zeros(b * m_mix, dtype=torch.int64, device=device),
                        session=o.session,
                        name=f"{self.name}.markov_mix",
                    )
            else:
                mk_head = draft_weights.markov_head
                mk_rows = (
                    int(mk_head.shape[0])
                    if isinstance(mk_head, torch.Tensor)
                    else int(mk_head.out_features)
                )
                mk_vocab = int(draft_weights.markov_embedding.shape[0])
                mk_rt = (
                    o.collectives["vocabulary_runtime"] if mk_rows != mk_vocab else None
                )
                markov_root = o.forwards.markov(
                    o.weights,
                    torch.zeros(b, dtype=torch.int64, device=device),
                    runtime=mk_rt,
                    coordinator=o.collectives["coordinator"],
                    session=o.session,
                    name=f"{self.name}.markov_root",
                )
                if draft_depth > 1:
                    markov_mix = o.forwards.markov(
                        o.weights,
                        torch.zeros(b * m_mix, dtype=torch.int64, device=device),
                        runtime=mk_rt,
                        coordinator=o.collectives["coordinator"],
                        session=o.session,
                        name=f"{self.name}.markov_mix",
                    )
        self.markov_root = markov_root
        self.markov_mix = markov_mix

        if effective_carry and (
            not hasattr(o, "prediction_carry") or o.prediction_carry is None
        ):
            o.prediction_carry = PredictionCarryState.allocate(
                o.requests.capacity,
                max(block, w),
                device,
                topk=DEFAULT_CARRY_TOPK,
                mask_id=o.weights.config.draft.noise_token,
            )
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        dummy_acc = SpeculativeAcceptance.allocate(b, w, device)
        dummy_in = torch.zeros((b, w), dtype=torch.int64, device=device)
        dummy_limits = torch.full((b,), w, dtype=torch.int32, device=device)
        if use_vp:
            from hyperflare_recipes.components.vocabulary_logprobs import (
                PreparedVocabularyParallelLogprobs,
            )

            dummy_local_logits = torch.zeros(
                (b * w, verify_local_vocab), dtype=torch.float32, device=device
            )
            dummy_sample_idx = torch.arange(b * w, dtype=torch.int64, device=device)
            dummy_raw_lse = torch.zeros((b, w), dtype=torch.float32, device=device)
            vp_logprobs = PreparedVocabularyParallelLogprobs(
                dummy_local_logits,
                o.completion,
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                o.inputs.live_rows,
                o.frame,
                vocabulary=o.requests.vocab_size,
                offset=rank * verify_local_vocab,
                runtime=o.logprob_runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=f"{self.name}.logprobs",
                sample_indices=dummy_sample_idx,
                batch=b,
                width=w,
                raw_lse=dummy_raw_lse,
            )
            commit_op = PreparedSpeculativeCommit(
                o.requests,
                dummy_acc,
                dummy_in,
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                o.inputs.live_rows,
                o.completion,
                o.frame,
                o.sequence,
                logits=None,
                logprobs=vp_logprobs,
                rng=o.rng,
                draft_context_lag=0,
                token_limits=dummy_limits,
                verification_width=w,
                compact_logits=False,
            )
            commit_op.prepare()
            self.commit_op = commit_op.functional(session=o.session)
        else:
            dummy_logits = torch.zeros(
                (b * w, o.requests.vocab_size), dtype=torch.float32, device=device
            )
            commit_op = PreparedSpeculativeCommit(
                o.requests,
                dummy_acc,
                dummy_in,
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                o.inputs.live_rows,
                o.completion,
                o.frame,
                o.sequence,
                logits=dummy_logits,
                rng=o.rng,
                draft_context_lag=0,
                token_limits=dummy_limits,
                verification_width=w,
                compact_logits=True,
            )
            commit_op.prepare()
            self.commit_op = commit_op.functional()
        aux_stream = (
            o.workspace.auxiliary_stream
            if isinstance(o.workspace, ScratchArena)
            and getattr(o.workspace, "overlap", False)
            else None
        )
        overlap_context = bool(
            context_op is not None
            and callable(getattr(context_op, "can_overlap_with", None))
            and context_op.can_overlap_with(
                getattr(o, "sampling_runtime", None),
                getattr(o, "logprob_runtime", None),
                getattr(o, "result_runtime", None),
            )
        )
        overlap_context_main = bool(
            (not overlap_context)
            and context_op is not None
            and callable(getattr(context_op, "can_overlap_main", None))
            and context_op.can_overlap_main()
        )
        context_main_deps = (
            (o.pool.last_hidden,)
            if (o.completion is None or o.completion.logprobs is None)
            else (o.completion.logprobs, o.pool.last_hidden)
        )
        publish_conf = self.confidence_output is not None and w > 1
        conf_slots = int(self.confidence_output.shape[2]) if publish_conf else 0
        conf_width = max(w, conf_slots + 1) if publish_conf else 0
        tree_broadcast = None
        global_kv_index_broadcast = None
        if world_size > 1:
            tree_broadcast = PreparedTreeBroadcast(
                batch=b,
                width=w,
                confidence_width=conf_width,
                world_size=world_size,
                device=device,
                runtime=result_runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=f"{self.name}.tree_bcast",
            )
            gk_state = getattr(decoder_op, "global_kv_index_state", None)
            global_kv_index_broadcast = _prepare_global_kv_index_broadcast(
                gk_state,
                batch=b,
                world_size=world_size,
                device=device,
                result_runtime=result_runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=f"{self.name}.global_kv_index_bcast",
                draft_op=draft_op,
                draft_weights=draft_weights,
            )
        async_early_engram = _should_enable_async_early_engram(decoder_op, aux_stream)
        self.round = SoloDSparkTreeRound(
            decoder=decoder_op,
            draft=draft_op,
            context=context_op,
            litetree=litetree_scorer,
            carry=o.prediction_carry if effective_carry else None,
            carry_enabled=effective_carry,
            embed_weight=o.weights.embedding,
            batch=b,
            max_tree_budget=w,
            min_tree_budget=self.min_tree_budget,
            hedge_weight=self.hedge_weight,
            hedge_top_p=self.hedge_top_p,
            noise_token_id=o.weights.config.draft.noise_token,
            commit_op=self.commit_op,
            use_cost_optimal_sizing=self.use_cost_optimal_sizing,
            cost_optimal_widths=self.cost_optimal_widths,
            cost_optimal_ms=self.cost_optimal_ms,
            markov_root_fn=markov_root,
            markov_mix_fn=markov_mix,
            parent_mix_k=self.parent_mix_k,
            vp_shortlist=vp_shortlist,
            vp_verifier=vp_verifier,
            auxiliary_stream=aux_stream,
            overlap_context=overlap_context,
            overlap_context_main=overlap_context_main,
            context_main_dependencies=context_main_deps,
            confidence_slots=conf_slots,
            confidence_output=self.confidence_output if publish_conf else None,
            confidence_frame=o.frame if publish_conf else None,
            tree_broadcast=tree_broadcast,
            global_kv_index_broadcast=global_kv_index_broadcast,
            async_early_engram=async_early_engram,
        )

    def _publish_confidence(self, tree: DraftTreeBatch, active: torch.Tensor) -> None:
        _publish_tree_confidence(
            self.confidence_output,
            self.owner.frame,
            tree,
            active,
            batch=self.batch,
            max_tree_budget=self.max_tree_budget,
        )

    def __call__(self):
        if self.round is None:
            raise RuntimeError(
                "PreparedSoloDSparkHeliosRound.prepare() must run before invocation"
            )
        o = self.owner
        b = self.batch
        w = self.max_tree_budget
        block = self._resolved_draft_block_size
        slots = o.inputs.row_slot_ids[:b]
        generations = o.inputs.row_generations[:b]
        raw_state_rows = o.inputs.request_state_rows
        host_lim_src = (
            self.prefix_limits[:b]
            if self.prefix_limits is not None
            else o.inputs.query_lengths[:b]
        )
        (
            active,
            starts,
            state_rows,
            pending_tokens,
            seeds,
            out_temps,
            token_limits,
            draft_tok_flat,
            draft_pos_flat,
            draft_lengths,
            page_table,
            max_odd,
        ) = pack_tree_round_prologue(
            row_slots=slots,
            row_gens=generations,
            live_rows=o.inputs.live_rows,
            req_gen=o.requests.generation,
            req_status=o.requests.status,
            req_consumed=o.requests.consumed_tokens,
            req_state_rows=raw_state_rows,
            req_pending=o.requests.pending_token,
            req_page_tables=o.inputs.page_tables,
            req_seed_i64=o.requests.seed.view(torch.int64),
            req_params=o.requests.parameters if self._has_parameters else None,
            req_max_new=o.requests.max_new_tokens,
            req_gen_toks=o.requests.generated_tokens,
            host_limits=host_lim_src,
            batch=b,
            width=w,
            block_len=block,
            capacity=int(o.requests.capacity),
            vocab=int(o.requests.vocab_size),
            max_blocks=int(o.inputs.page_tables.shape[1]),
            noise_token_id=int(o.weights.config.draft.noise_token),
            scratch_page_nonneg=self.round.scratch_page_id >= 0,
        )
        temperatures = out_temps if self._has_parameters else None
        draft_meta = Metadata(
            token_ids=draft_tok_flat,
            positions=draft_pos_flat,
            requests=self._draft_meta_requests,
            query_start_loc=self._draft_meta_qsl,
            starts=starts,
            lengths=draft_lengths,
            state_rows=state_rows,
            page_table=page_table,
            token_page_table=_expand_token_page_table(page_table, b, block),
            live_counts=self._draft_meta_live,
            sample_indices=self._draft_meta_samples,
            max_query_tokens=block,
        )
        self.round.run_step(
            slots=slots,
            generations=generations,
            pending_tokens=pending_tokens,
            starts=starts,
            state_rows=state_rows,
            page_table=page_table,
            active=active,
            seeds=seeds,
            draft_metadata=draft_meta,
            temperatures=temperatures,
            eos_ids=o.requests.eos_token_ids,
            eos_counts=o.requests.eos_count,
            token_limits=token_limits,
            fixed_budget=w if not self.use_cost_optimal_sizing else None,
            pool=o.pool,
            max_odd_nodes=max_odd,
        )
        return None


__all__ = [
    "DEFAULT_SM120_TP4_COST_MS",
    "PreparedSoloDSparkHeliosRound",
    "SOLODSPARK_B1_BRIDGE_CHAIN_WIDTHS",
    "SOLODSPARK_COST_OPTIMAL_WIDTHS",
    "SOLODSPARK_MAX_TREE_BATCH",
    "SOLODSPARK_MAX_TREE_BUDGET",
    "SOLODSPARK_MIN_TREE_BUDGET",
    "SOLODSPARK_NARROW_CHAIN_WIDTHS",
    "SOLODSPARK_SM120_TP4_COST_MS",
    "SOLODSPARK_TREE_WIDTHS",
    "SoloDSparkTreeRound",
    "adaptive_tree_budgets",
    "compute_ratio2_max_odd_nodes",
    "pack_tree_verify_metadata",
    "use_tree_speculation_for_batch",
]
