# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen Zero-KV Tether speculative preparation, target state, and live Helios PLE delivery."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components._cuda_device import cuda_device_context, same_operand_device
from b12x.preparation import PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared
from b12x.sequence import ple_embedding

from hyperflare_recipes.components.collectives import readiness_barrier
from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.components.speculation import SpeculativeRngState
from hyperflare_recipes.components.tether import (
    PreparedTetherContext,
    PreparedTetherDraft,
    TetherScratch,
)
from ignition.components.readiness import PreparedReadinessWait, wait_for_readiness
from ignition.preparation.storage_views import MappedHostAllocation
from ignition.preparation.tuning import declare

from .decoder import PreparedDecoder, PreparedDecoderForward
from .dflash import PreparedTargetState
from .ple import _caps


@triton.jit
def _tether_ple_hash_publish_kernel(
    bonus_ids_ptr,
    hist_ptr,
    active_ptr,
    mult_ptr,
    primes_ptr,
    offsets_ptr,
    hashes_out_ptr,
    mailbox_ptr,
    request_items,
    eos_id,
    TAIL_BLOCK: tl.constexpr,
    B_SZ: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    TOTAL_HEADS: tl.constexpr = 2 * HEADS_PER_NGRAM
    h_offs = tl.arange(0, HEADS_PER_NGRAM)

    # The target verifies up to several tokens per request. Distribute its
    # extra mailbox slots over the draft rows without touching unused hashes.
    if TAIL_BLOCK > 0:
        tail = B_SZ * TOTAL_HEADS + row * TAIL_BLOCK + tl.arange(0, TAIL_BLOCK)
        tl.store(mailbox_ptr + tail, -1, mask=tail < request_items)

    is_act = tl.load(active_ptr + row) != 0
    if is_act:
        p2 = tl.load(hist_ptr + row * 2 + 0).to(tl.int64)
        p1 = tl.load(hist_ptr + row * 2 + 1).to(tl.int64)
        c0 = tl.load(bonus_ids_ptr + row).to(tl.int64)
        eff_p1 = p1
        eff_p2 = tl.where(p1 == eos_id, eos_id, p2)

        m0 = tl.load(mult_ptr + 0).to(tl.int64)
        m1 = tl.load(mult_ptr + 1).to(tl.int64)
        m2 = tl.load(mult_ptr + 2).to(tl.int64)
        mix2 = (c0 * m0) ^ (eff_p1 * m1)
        mix3 = mix2 ^ (eff_p2 * m2)

        s2 = tl.load(primes_ptr + h_offs).to(tl.int64)
        o2 = tl.load(offsets_ptr + h_offs).to(tl.int64)
        s3 = tl.load(primes_ptr + HEADS_PER_NGRAM + h_offs).to(tl.int64)
        o3 = tl.load(offsets_ptr + HEADS_PER_NGRAM + h_offs).to(tl.int64)

        # Match the target PLE hash for signed products, including overflow.
        r2 = mix2 % s2
        r3 = mix3 % s3
        ids2 = tl.where(r2 < 0, r2 + s2, r2) + o2
        ids3 = tl.where(r3 < 0, r3 + s3, r3) + o3
    else:
        ids2 = tl.full([HEADS_PER_NGRAM], -1, dtype=tl.int64)
        ids3 = tl.full([HEADS_PER_NGRAM], -1, dtype=tl.int64)

    base = row * TOTAL_HEADS
    tl.store(hashes_out_ptr + base + h_offs, ids2)
    tl.store(hashes_out_ptr + base + HEADS_PER_NGRAM + h_offs, ids3)
    tl.store(mailbox_ptr + base + h_offs, ids2)
    tl.store(mailbox_ptr + base + HEADS_PER_NGRAM + h_offs, ids3)


@triton.jit
def _clear_requests(mailbox_ptr, count):
    offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(mailbox_ptr + offsets, -1, mask=offsets < count)


@triton.jit
def _publish_flag(
    mailbox_ptr,
    sequence_ptr,
    FLAG_IDX: tl.constexpr,
):
    seq_val = tl.load(sequence_ptr)
    tl.atomic_xchg(mailbox_ptr + FLAG_IDX, seq_val, sem="release", scope="sys")


@torch.library.custom_op("flare::tether_ple_publish", mutates_args=("hashes", "mailbox"))
def _tether_ple_publish_op(
    bonus_ids: torch.Tensor,
    history: torch.Tensor,
    active: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    hashes: torch.Tensor,
    mailbox: torch.Tensor,
    sequence: torch.Tensor,
    graph_tokens: int,
    eos_id: int,
) -> None:
    device, first_tensor = same_operand_device(
        bonus_ids,
        history,
        active,
        multipliers,
        primes,
        offsets,
        hashes,
        mailbox,
        sequence,
        op_name="flare::tether_ple_publish",
        require_cuda=True,
    )
    b_sz = int(bonus_ids.shape[0])
    # Helios reads graph.packed_tokens() * heads entries, including on
    # restore. Zero is a valid ID, so write every slot in that prefix.
    request_items = graph_tokens * 16
    if not 0 < b_sz <= graph_tokens or hashes.numel() != b_sz * 16 or request_items >= mailbox.numel():
        raise ValueError("Tether PLE request capacity does not fit its mailbox")
    extra = request_items - b_sz * 16
    tail_block = triton.next_power_of_2(triton.cdiv(extra, b_sz)) if extra else 0
    with cuda_device_context(device, tensor=first_tensor):
        _tether_ple_hash_publish_kernel[(b_sz,)](
            bonus_ids,
            history,
            active,
            multipliers,
            primes,
            offsets,
            hashes,
            mailbox,
            request_items,
            int(eos_id),
            TAIL_BLOCK=tail_block,
            B_SZ=b_sz,
            HEADS_PER_NGRAM=8,
            num_warps=1,
        )
        _publish_flag[(1,)](
            mailbox,
            sequence,
            FLAG_IDX=mailbox.numel() - 1,
            num_warps=1,
        )


@_tether_ple_publish_op.register_fake
def _tether_ple_publish_op_fake(
    bonus_ids, history, active, multipliers, primes, offsets, hashes, mailbox, sequence, max_batch, eos_id
):
    pass


@torch.library.custom_op("flare::tether_ple_publish_inactive", mutates_args=("mailbox",))
def _tether_ple_publish_inactive_op(
    mailbox: torch.Tensor,
    sequence: torch.Tensor,
    graph_tokens: int,
) -> None:
    device, first_tensor = same_operand_device(
        mailbox,
        sequence,
        op_name="flare::tether_ple_publish_inactive",
        require_cuda=True,
    )
    clear_ints = graph_tokens * 16
    if not 0 < clear_ints < mailbox.numel():
        raise ValueError("Tether PLE inactive graph exceeds its mailbox")
    with cuda_device_context(device, tensor=first_tensor):
        _clear_requests[(triton.cdiv(clear_ints, 256),)](mailbox, clear_ints, num_warps=4)
        _publish_flag[(1,)](
            mailbox,
            sequence,
            FLAG_IDX=mailbox.numel() - 1,
            num_warps=2,
        )


@_tether_ple_publish_inactive_op.register_fake
def _tether_ple_publish_inactive_op_fake(mailbox, sequence, graph_tokens):
    pass


@torch.library.custom_op("flare::tether_staged_ple_lookup", mutates_args=("out", "timings", "barrier_output"))
def _tether_staged_ple_lookup_op(
    source: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor | None,
    ids: torch.Tensor,
    count: torch.Tensor,
    out: torch.Tensor,
    timings: torch.Tensor,
    frame: torch.Tensor,
    barrier_input: torch.Tensor,
    barrier_output: torch.Tensor,
    barrier: int,
    plan: int,
    event: int,
    interval: int,
) -> None:
    wait_for_readiness(source, event, timings, frame, int(interval), barrier_input, barrier_output, barrier)
    if int(plan) >= 0 and out.shape[0] > 0:
        state = require_prepared(plan_from_handle(plan), "sequence.ple_embedding", out.device)
        state.run_lookup(weight, weight_scale, weight_scale_2, ids, count, out, token_count=out.shape[0])


@_tether_staged_ple_lookup_op.register_fake
def _tether_staged_ple_lookup_op_fake(
    source, weight, weight_scale, weight_scale_2, ids, count, out, timings, frame,
    barrier_input, barrier_output, barrier, plan, event, interval
):
    pass


@torch.library.custom_op("flare::tether_staged_ple_wait_only", mutates_args=("timings", "barrier_output"))
def _tether_staged_ple_wait_only_op(
    source: torch.Tensor,
    timings: torch.Tensor,
    frame: torch.Tensor,
    barrier_input: torch.Tensor,
    barrier_output: torch.Tensor,
    barrier: int,
    event: int,
    interval: int,
) -> None:
    wait_for_readiness(source, event, timings, frame, int(interval), barrier_input, barrier_output, barrier)


@_tether_staged_ple_wait_only_op.register_fake
def _tether_staged_ple_wait_only_op_fake(source, timings, frame, barrier_input, barrier_output, barrier, event, interval):
    pass


@dataclass
class TetherPLEChannel:
    """Secondary Helios EngramTable delivery channel sharing Target's 10.7 GiB PLE shards on disk/RAM."""

    target_table: object
    weights: torch.Tensor
    scales: torch.Tensor | None
    hashes: torch.Tensor
    mailbox: object
    ready: torch.cuda.Event
    max_batch: int
    interval: int = 1

    @classmethod
    def allocate(cls, target_table, *, max_tokens: int, max_batch: int, host_allocator=None) -> TetherPLEChannel:
        from .geometry import QWEN4_35B_GEOMETRY

        device = target_table.weights.device
        heads = target_table.layout.caps.head_count
        shape = (max_tokens * heads + 1,)
        mailbox = (
            MappedHostAllocation(shape, torch.int64, device)
            if host_allocator is None
            else host_allocator("tether_ple_requests", shape, torch.int64)
        )
        try:
            mailbox.host_view[:-1].fill_(-1)
            mailbox.host_view[-1] = 0
            ready = torch.cuda.Event(external=True)
            ready.record(torch.cuda.current_stream(device))
            weights = torch.zeros_like(target_table.weights)
            scales = None if target_table.scales is None else torch.zeros_like(target_table.scales)
            hashes = torch.full((max_tokens, heads), -1, dtype=torch.int64, device=device)
            channel = cls(
                target_table=target_table,
                weights=weights,
                scales=scales,
                hashes=hashes,
                mailbox=mailbox,
                ready=ready,
                max_batch=max_batch,
            )
            expected = QWEN4_35B_GEOMETRY.ple_staging_bytes(max_tokens, fp8=scales is None)
            if channel.staging_bytes != expected:
                raise ValueError(f"Tether PLE allocated {channel.staging_bytes} device bytes, expected {expected}")
            return channel
        except BaseException as exc:
            try:
                mailbox.close()
            except Exception as close_exc:
                exc.add_note(f"rollback close failure: {close_exc!r}")
            raise

    @property
    def staging_bytes(self) -> int:
        return self.weights.nbytes + self.hashes.nbytes + (0 if self.scales is None else self.scales.nbytes)

    def buffers(self) -> dict[str, torch.Tensor]:
        out = {
            "tether_ple_weights": self.weights,
            "tether_ple_hashes": self.hashes,
            "tether_ple_requests": self.mailbox.device_view,
        }
        if self.scales is not None:
            out["tether_ple_scales"] = self.scales
        return out

    def events(self) -> dict[str, int]:
        return {"tether_ple_ready": self.ready.cuda_event}

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple((t.data_ptr(), t.nbytes) for t in self.buffers().values())

    def export_table_dict(self) -> dict:
        base_meta = self.target_table.export_metadata()
        t0 = dict(base_meta["tables"][0])
        t0.pop("prefetch_buffer", None)
        t0.update(
            layer=0,
            weight_buffer="tether_ple_weights",
            scale_buffer="" if self.scales is None else "tether_ple_scales",
            hash_buffer="tether_ple_hashes",
            ready_event="tether_ple_ready",
            request_buffer="tether_ple_requests",
        )
        return t0

    def close(self) -> None:
        if not getattr(self, "_mailbox_closed", False):
            self.mailbox.close()
            self._mailbox_closed = True


@dataclass
class CombinedPLETable:
    """Export facade combining Target Layer-1 PLE table and Tether Layer-0 PLE delivery channel."""

    target: object
    tether: TetherPLEChannel

    def export_metadata(self) -> dict:
        meta = self.target.export_metadata()
        meta["tables"] = [*meta["tables"], self.tether.export_table_dict()]
        return meta

    def events(self) -> dict[str, int]:
        return {**self.target.events(), **self.tether.events()}

    def close(self) -> None:
        primary = None
        if not getattr(self, "_tether_closed", False):
            try:
                self.tether.close()
            except BaseException as exc:
                primary = exc
            else:
                self._tether_closed = True
        if not getattr(self, "_target_closed", False):
            try:
                self.target.close()
            except BaseException as exc:
                if primary is None:
                    primary = exc
                else:
                    primary.add_note(f"secondary close failure: {exc!r}")
            else:
                self._target_closed = True
        if primary is not None:
            raise primary


class PreparedTetherPLEInactiveHook:
    """Publish inactive rows on graphs that skip proposal generation."""

    def __init__(self, channel: TetherPLEChannel, *, session, name: str, runtime=None, coordinator=None):
        self.event = channel.ready.cuda_event
        self.mailbox = channel.mailbox.device_view
        self.sequence = channel.target_table.sequence
        self.interval = channel.interval
        device = channel.weights.device
        barrier = readiness_barrier(device, runtime=runtime, session=session, coordinator=coordinator, name=name + ".barrier")
        self.wait = PreparedReadinessWait(channel.target_table.timings, channel.interval, barrier=barrier)

    def functional(self, *, session):
        self.wait.functional(session=session)
        return self

    def publish(self, graph_tokens: int) -> None:
        _tether_ple_publish_inactive_op(self.mailbox, self.sequence, graph_tokens)

    def wait_ready(self, source: torch.Tensor) -> None:
        bi, bo = self.wait.operands(source)
        _tether_staged_ple_wait_only_op(
            source,
            self.wait.timings.timestamps,
            self.wait.timings.frame,
            bi,
            bo,
            self.wait.handle,
            self.event,
            self.interval,
        )


def _tether_lookup_planes(mode, weight, scales, scale):
    """Bind Qwen4's byte buffers to the b12x lookup operands once during preparation."""
    if mode == "fp8_e4m3_per_tensor" and scales is None and scale is not None:
        return weight.view(torch.float8_e4m3fn), scale, None
    if mode == "nvfp4_group16" and scales is not None and scale is not None:
        return weight, scales.view(torch.float8_e4m3fn), scale
    raise ValueError(f"Invalid Tether PLE lookup planes for {mode!r}")


class PreparedTetherPLELookup:
    """Overlapped live 20.5B 3-gram PLE publish and dequantized lookup for PreparedTetherDraft."""

    def __init__(self, channel: TetherPLEChannel, batch: int, *, graph_tokens: int,
                 session, name: str, runtime=None, coordinator=None):
        if not 0 < batch <= channel.max_batch or not batch <= graph_tokens <= channel.hashes.shape[0]:
            raise ValueError("Tether PLE batch and graph must fit the staging capacity")
        self.event = channel.ready.cuda_event
        self.mailbox = channel.mailbox.device_view
        self.sequence = channel.target_table.sequence
        self.interval = channel.interval
        self.batch = batch
        target = channel.target_table
        device = channel.weights.device
        heads = target.layout.caps.head_count
        self.eos_id = int(target.layout.caps.eos_token_id)
        self.geometry = target.geometry
        self.graph_tokens = graph_tokens
        self.ids = channel.hashes[:batch]
        weights = channel.weights[: batch * heads]
        scales = None if channel.scales is None else channel.scales[: batch * heads]
        barrier = readiness_barrier(device, runtime=runtime, session=session, coordinator=coordinator, name=name + ".barrier")
        self.wait = PreparedReadinessWait(target.timings, channel.interval, barrier=barrier)

        caps = _caps(
            target.config,
            device,
            batch,
            batch,
            rank=target.layout.caps.tp_rank,
            world_size=target.layout.caps.tp_size,
            quant_mode=target.layout.caps.quant_mode,
        )
        tok_ex = torch.full((batch,), self.eos_id, dtype=torch.int64, device=device)
        qsl_ex = torch.arange(batch + 1, dtype=torch.int32, device=device)
        hist_ex = torch.full((batch, 2), self.eos_id, dtype=torch.int64, device=device)
        zero_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
        out_ex = torch.zeros((batch, caps.embedding_dim), dtype=torch.bfloat16, device=device)
        lw, ls, ls2 = _tether_lookup_planes(caps.quant_mode, weights, scales, target.scale)
        self.weight, self.weight_scale, self.weight_scale_2 = lw, ls, ls2
        self.plan = ple_embedding.plan(
            caps,
            geometry=self.geometry.geometry,
            prime_sizes=self.geometry.prime_sizes,
            table_offsets=self.geometry.table_offsets,
            multipliers=self.geometry.multipliers,
            invocation=ple_embedding.invocation_from_tensors(
                weight=lw,
                weight_scale=ls,
                weight_scale_2=ls2,
                token_ids=tok_ex,
                query_start_loc=qsl_ex,
                committed_history=hist_ex,
                num_seqs=zero_cnt,
                num_tokens=zero_cnt,
                prime_sizes=self.geometry.prime_sizes,
                table_offsets=self.geometry.table_offsets,
                multipliers=self.geometry.multipliers,
                out=out_ex,
            ),
        )
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run_lookup(lw, ls, ls2, self.ids, zero_cnt, out_ex, token_count=batch),
                        owners=(channel,),
                    ),
                ),
            ),
        )
        self.output_dim = int(caps.embedding_dim)
        self.wait.functional(session=session)

    def publish_tether(self, bonus_ids: torch.Tensor, history: torch.Tensor, active: torch.Tensor) -> None:
        g = self.geometry
        _tether_ple_publish_op(
            bonus_ids,
            history,
            active,
            g.multipliers,
            g.prime_sizes,
            g.table_offsets,
            self.ids,
            self.mailbox,
            self.sequence,
            self.graph_tokens,
            self.eos_id,
        )

    def lookup_tether(self, dep_source: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        out = torch.empty((self.batch, self.output_dim), dtype=torch.bfloat16, device=dep_source.device)
        bi, bo = self.wait.operands(dep_source)
        _tether_staged_ple_lookup_op(
            dep_source,
            self.weight,
            self.weight_scale,
            self.weight_scale_2,
            self.ids,
            count,
            out,
            self.wait.timings.timestamps,
            self.wait.timings.frame,
            bi,
            bo,
            self.wait.handle,
            self.plan.handle,
            self.event,
            self.interval,
        )
        return out


class PreparedTetherTarget:
    """Expose Qwen's target forward + GDN commit + pre-mixer residual output to PreparedParallelDraftRound."""

    def __init__(
        self,
        owner: TetherSpeculativePreparation,
        scratch,
        metadata,
        *,
        session,
        name: str,
        workspace,
        mode: str,
        vocabulary_parallel: bool = False,
        **collectives,
    ):
        del mode
        self.session = session
        self.state = PreparedTargetState(owner, metadata)
        wide = metadata.max_query_tokens > 1
        qsa_shard = (
            dict(qsa_gather_runtime=owner.qsa_gather_runtime, qsa_shard_mode="group")
            if (
                getattr(owner, "qsa_gather_runtime", None) is not None
                and self.state.tokens <= 128
                and owner.context % (64 * owner.target_weights.shard.world_size) == 0
            )
            else {}
        )
        inactive_hook = None
        if not wide and owner.tether_ple_channel is not None:
            inactive_hook = PreparedTetherPLEInactiveHook(
                owner.tether_ple_channel,
                session=session,
                name=name + ".tether_ple_inactive",
                runtime=collectives.get("runtime"),
                coordinator=collectives.get("coordinator"),
            )
        self.forward = PreparedDecoder(
            owner.target_weights,
            scratch,
            self.state,
            owner.cache,
            owner.rotary,
            owner.table,
            workspace,
            owner.completion,
            owner.frame,
            owner.sequence,
            session=session,
            name=name,
            max_cache_pages=owner.max_cache_pages,
            verification=True,
            gdn_records=owner.records if wide else None,
            gdn_in_place=not wide,
            vocabulary_parallel=vocabulary_parallel,
            tether_ple_inactive=inactive_hook,
            **qsa_shard,
            **collectives,
        )
        self.auxiliary = None
        self.local_logits = self.forward.local_logits
        self.scratch = SimpleNamespace(
            logits=self.forward.scratch.logits,
            local_logits=self.forward.local_logits,
            hidden=self.forward.scratch.sample_hidden,
        )
        self.commit_counts = torch.zeros_like(metadata.lengths)
        self.replay = None
        if wide:
            g = owner.target_weights.geometry
            heads = owner.records.delta.shape[2]
            key_heads = g.linear_num_key_heads // owner.target_weights.shard.world_size
            self.replay = PreparedGDNCommit(
                owner.pool.backing,
                {layer: state.recurrent for layer, state in owner.pool.gdn.items()},
                owner.records,
                self.state.gdn,
                self.commit_counts,
                key_heads=key_heads,
                value_heads=heads,
            )
        owner.decoders.append(self.forward)

    def release_outputs(self):
        self.forward.functional(session=self.session)
        self.forward.release_outputs()
        if self.replay is not None:
            self.replay.functional(session=self.session, dynamic_metadata=True)
        self.scratch = self.auxiliary = self.commit_counts = self.local_logits = None

    def __call__(self, metadata):
        runtime = self.state.begin_runtime(metadata)
        hidden, logits, auxiliary, records = self.forward(runtime)
        return hidden, logits, auxiliary.residual, records

    def commit(self, counts, records=None, metadata=None):
        if self.replay is not None:
            self.replay(counts, records=records, metadata=self.state._delta(metadata))
        self.state.retain_accepted(counts)


class TetherSpeculativePreparation:
    """Zero-KV Tether speculative round preparation with 0 B draft KV ring and live PLE delivery."""

    def __init__(
        self,
        *,
        weights,
        draft_weights,
        draft_config,
        draft_embedding,
        pool,
        requests,
        inputs,
        scratch,
        workspaces,
        rotary,
        cache,
        table,
        session,
        completion,
        frame,
        sequence,
        context: int,
        prefill_capacity: int,
        max_cache_pages: int,
        draft_head=None,
        tether_ple_channel: TetherPLEChannel | None = None,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        verification_width: int = 8,
        sampling_workspace=None,
        gather_runtime=None,
        result_runtime=None,
        shortlist_runtime=None,
        qsa_gather_runtime=None,
        block_proposal_broadcast: bool = True,
        shortlist_only: bool = True,
        vocabulary_top_k: int | None = None,
        target_topk_runtime=None,
        logprob_runtime=None,
        valid_vocabulary: int | None = None,
    ):
        del prefill_capacity, sampling_workspace
        if type(verification_width) is not int or not 1 <= verification_width <= 16:
            raise ValueError("Tether verification width must be an integer in [1, 16]")
        self.target_weights, self.cache, self.rotary, self.table = weights, cache, rotary, table
        self.tether_ple_channel = tether_ple_channel
        self.context, self.max_cache_pages = context, max_cache_pages
        self.qsa_gather_runtime = qsa_gather_runtime
        self.page_tokens = 64
        self.study_width = None
        device = pool.backing.device

        self.decoders = []
        self.owners = []
        self.tether_drafts: list[PreparedTetherDraft] = []
        self.previous_accepted = torch.ones(requests.capacity, dtype=torch.int32, device=device)
        self.draft_tables = None

        g = weights.geometry
        heads = next(iter(pool.gdn.values())).recurrent.shape[1]
        key_heads = g.linear_num_key_heads // weights.shard.world_size
        self.records = GDNLayerRecords.allocate(
            pool.gdn, requests.capacity, device, key_heads=key_heads, value_heads=heads, width=verification_width
        )

        self.examples = {}
        self.weights = SimpleNamespace(
            config=SimpleNamespace(
                text={"hidden_size": g.hidden_size, "vocab_size": g.vocab_size},
                draft=draft_config,
            ),
            draft=draft_weights,
            shard=weights.shard,
        )
        self.tables = None
        self.pool = pool
        self.requests, self.inputs, self.scratch = requests, inputs, scratch
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace = session, workspaces
        self.collectives = dict(runtime=runtime, vocabulary_runtime=vocabulary_runtime, coordinator=coordinator)
        self.gather_runtime = gather_runtime
        self.result_runtime = result_runtime
        self.block_proposal_broadcast = block_proposal_broadcast
        self.vocabulary_top_k = vocabulary_top_k
        self.target_topk_runtime = target_topk_runtime
        self.logprob_runtime = logprob_runtime
        self.markov_runtime = None

        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.generation = torch.zeros_like(requests.generation)
        self.offset = torch.zeros_like(requests.generation)
        self.block_size = max(verification_width, draft_config.block_size)
        self.logit_offset = 0
        self.draft_scratch = TetherScratch.allocate(
            draft_config, weights.shard, requests.capacity * self.block_size, device, block_size=self.block_size
        )

        eff_head = weights.target_lm_head if draft_head is None else draft_head
        head_act = "a16" if draft_head is not None else "auto"

        def make_decoder(w_facade, tables, dec_scratch, metadata, dec_pool, **kwargs):
            del w_facade, tables, dec_pool
            return PreparedTetherTarget(self, dec_scratch, metadata, **kwargs)

        def make_context(w_facade, auxiliary, metadata, ctx_pool, *, session, name, workspace):
            del w_facade, auxiliary, metadata, ctx_pool, session, name, workspace
            return PreparedTetherContext(pool)

        def make_draft(w_facade, d_scratch, metadata, d_pool, *, graph_tokens, logit_slice=None, **kwargs):
            b_rows = metadata.starts.numel()
            ple_lk = (
                PreparedTetherPLELookup(
                    self.tether_ple_channel,
                    b_rows,
                    graph_tokens=graph_tokens,
                    session=kwargs["session"],
                    name=kwargs["name"] + ".ple",
                    runtime=kwargs.get("runtime"),
                    coordinator=kwargs.get("coordinator"),
                )
                if self.tether_ple_channel is not None and draft_weights.ple_in_proj is not None
                else None
            )
            mod = PreparedTetherDraft(
                w_facade,
                d_scratch,
                metadata,
                d_pool,
                qsa_cache=self.cache,
                logit_slice=logit_slice,
                target_weights=self.target_weights,
                request_history=self.requests.ple_history,
                row_slots=self.inputs.row_slot_ids,
                max_cache_pages=self.max_cache_pages,
                ple_lookup=ple_lk,
                embedding=draft_embedding,
                head=eff_head,
                embedding_runtime=gather_runtime,
                examples=self.examples,
                shortlist_only=shortlist_only,
                shortlist_runtime=shortlist_runtime,
                valid_vocabulary=valid_vocabulary,
                head_activation_mode=head_act,
                **kwargs,
            )
            self.tether_drafts.append(mod)
            return mod

        self.forwards = SimpleNamespace(
            decoder=make_decoder,
            context=make_context,
            draft=make_draft,
            markov=None,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {} if self.tether_ple_channel is None else self.tether_ple_channel.buffers()

    def inactive_ple_hook(self, name: str):
        if self.tether_ple_channel is None:
            return None
        return PreparedTetherPLEInactiveHook(
            self.tether_ple_channel,
            session=self.session,
            name=name + ".tether_ple_inactive",
            runtime=self.collectives["runtime"],
            coordinator=self.collectives["coordinator"],
        )

    def prefill(self, decoder, name: str):
        del name
        decoder.functional(session=self.session)
        decoder.release_outputs()
        op = PreparedDecoderForward(decoder)
        self.owners.append(op)
        return op

    def resume(self, resume):
        return resume

    def round(self, batch: int, width: int, name: str, *, target_token_capacity: int | None = None):
        tokens = batch * width if target_token_capacity is None else target_token_capacity
        forwards = SimpleNamespace(
            decoder=self.forwards.decoder,
            context=self.forwards.context,
            draft=partial(self.forwards.draft, graph_tokens=tokens),
        )
        operation = PreparedParallelDraftRound(
            self, batch, width, name, target_token_capacity=tokens, forwards=forwards
        )
        operation.prepare()
        self.owners.append(operation)
        return operation

    def rebind_pages_for_preparation(self, cache: dict) -> None:
        self.cache = cache
        for mod in self.tether_drafts:
            mod.rebind_pages_for_preparation(cache)

    def release_examples(self) -> None:
        self.scratch = self.draft_scratch = None
        self.examples.clear()
        self.examples = None
        self.records = None

    def __copy__(self):
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        return clone

    def __getstate__(self):
        # Forward tracing never reads catalog registries or constructor closures.
        state = dict(self.__dict__)
        state["owners"] = []
        state["decoders"] = []
        state["tether_drafts"] = []
        state["forwards"] = None
        return state
