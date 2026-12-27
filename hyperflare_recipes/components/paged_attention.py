# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared b12x GQA over explicit cache pages, metadata and shared scratch."""

import torch
import triton
from b12x.attention import paged, paged_decode, paged_kv_write, paged_nvfp4
from b12x.preparation import PreparedCall, plan_from_handle

from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.scratch import prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

from . import sm103
from .native_operator import resolve_scratch


_BOUND_OPERAND = object()


@torch.library.custom_op("flare::paged_attention", mutates_args=("output", "scratch", "live_metadata"))
def _attend(q: torch.Tensor, key: torch.Tensor, value: torch.Tensor, pages: torch.Tensor,
            lengths: torch.Tensor, cu: torch.Tensor, sink: torch.Tensor | None,
            output: torch.Tensor, scratch: list[torch.Tensor], k_descale: torch.Tensor | None,
            v_descale: torch.Tensor | None, selected_blocks: torch.Tensor | None,
            handle: int, decode: bool, window: int,
            schedule_storage: torch.Tensor | None, schedule_slot: int, output_gate: torch.Tensor | None,
            metadata_seeds: list[torch.Tensor], live_metadata: list[torch.Tensor],
            chunk_pages_lut: torch.Tensor | None, relative_bias: torch.Tensor | None,
            relative_bias_factors: torch.Tensor | None, relative_bias_projection: torch.Tensor | None,
            tail_key: torch.Tensor | None, tail_value: torch.Tensor | None,
            tree_mask: torch.Tensor | None = None) -> None:
    plan = plan_from_handle(handle)
    if plan.component_id == "flare.paged_tma":
        from b12x.preparation.types import require_prepared

        require_prepared(plan, plan.component_id).run(q, key, value, pages, lengths, cu, output, scratch[0], output_gate)
        return
    arguments = dict(q=q, k_cache=key, v_cache=value, page_table=pages, cache_seqlens=lengths,
                     cu_seqlens_q=cu, attention_sink_bias=sink, output=output, scratch=scratch,
                     k_descale=k_descale, v_descale=v_descale, relative_attention_bias=relative_bias)
    if decode:
        arguments.update(tail_k_cache=tail_key, tail_v_cache=tail_value)
        if tree_mask is not None:
            arguments["tree_mask"] = tree_mask
    else:
        arguments.update(relative_bias_factors=relative_bias_factors, relative_bias_projection=relative_bias_projection)
    if metadata_seeds:
        arguments["replay_metadata"] = paged.ReplayMetadata(
            tuple(live_metadata if live_metadata else metadata_seeds), chunk_pages_lut)
    if selected_blocks is not None:
        arguments["q2k_indices"] = selected_blocks
    if schedule_slot >= 0:
        from b12x.attention.paged.schedule import PrefillSchedule

        arguments["external_schedule"] = PrefillSchedule.from_plan(plan).bind(schedule_storage[schedule_slot])
    if decode:
        paged_decode.run(paged_decode.bind(plan, **arguments))
    else:
        paged.run(binding=paged.bind(plan, **arguments, window_left=window), plan=plan)


@_attend.register_fake
def _fake_attend(q, key, value, pages, lengths, cu, sink, output, scratch, k_descale, v_descale, selected_blocks, handle, decode, window, schedule_storage, schedule_slot, output_gate, metadata_seeds, live_metadata, chunk_pages_lut, relative_bias, relative_bias_factors, relative_bias_projection, tail_key, tail_value, tree_mask=None):
    pass


@torch.library.custom_op("flare::paged_attention_nvfp4", mutates_args=("output", "scratch"))
def _attend_nvfp4(q: torch.Tensor, key: torch.Tensor, k_scales: torch.Tensor,
                  value: torch.Tensor, v_scales: torch.Tensor,
                  pages: torch.Tensor, lengths: torch.Tensor, cu: torch.Tensor,
                  sink: torch.Tensor | None, output: torch.Tensor, scratch: list[torch.Tensor],
                  handle: int, decode: bool,
                  relative_bias: torch.Tensor | None,
                  relative_bias_factors: torch.Tensor | None,
                  relative_bias_projection: torch.Tensor | None,
                  tree_mask: torch.Tensor | None = None) -> None:
    plan = plan_from_handle(handle)
    if decode:
        extra = {"tree_mask": tree_mask} if tree_mask is not None else {}
        paged_decode.run(paged_decode.bind(
            plan, q=q, k_cache=key, k_scales=k_scales, v_cache=value, v_scales=v_scales,
            page_table=pages, cache_seqlens=lengths, cu_seqlens_q=cu,
            attention_sink_bias=sink, output=output, scratch=scratch,
            relative_attention_bias=relative_bias, **extra,
        ))
    else:
        paged_nvfp4.run(paged_nvfp4.bind(
            plan, q=q, k_cache=key, k_scales=k_scales, v_cache=value, v_scales=v_scales,
            page_table=pages, cache_seqlens=lengths, cu_seqlens_q=cu,
            attention_sink_bias=sink, output=output, scratch=scratch,
            relative_bias_factors=relative_bias_factors,
            relative_bias_projection=relative_bias_projection,
        ))


@_attend_nvfp4.register_fake
def _fake_attend_nvfp4(q, key, k_scales, value, v_scales, pages, lengths, cu, sink, output, scratch,
                       handle, decode, relative_bias, relative_bias_factors, relative_bias_projection,
                       tree_mask=None):
    pass


class PreparedPagedAttention:
    def __init__(self, q, key, value, pages, lengths, cu, output, *, sink=None, mode,
                 window=-1, width=1, causal=True, k_descale=None, v_descale=None,
                 k_scales=None, v_scales=None,
                 selected_blocks=None, session, workspace, name, schedules=None, tuning_page_count=None, output_gate=None,
                 caller_owned_placeholders=False, relative_bias=None, relative_bias_factors=None,
                 relative_bias_projection=None, tail_key=None, tail_value=None, tree_mask=None):
        if (k_scales is None) != (v_scales is None):
            raise ValueError("nvfp4_4o6k paged attention requires both k_scales and v_scales")
        self.nvfp4 = k_scales is not None
        self.nvfp4_prefill = False
        if (tail_key is None) != (tail_value is None):
            raise ValueError("private tail key and value must be supplied together")
        tail_pages = 0
        if tail_key is not None:
            if mode not in ("decode", "verify") or tail_key.shape[0] % pages.shape[0]:
                raise ValueError("private tail pages require decode/verify with equal pages per request")
            tail_pages = tail_key.shape[0] // pages.shape[0]
            if tail_pages < 1:
                raise ValueError("private tail pages must have positive capacity")
        if (relative_bias_factors is None) != (relative_bias_projection is None):
            raise ValueError("relative bias factors and projection must be supplied together")
        if relative_bias is not None and relative_bias_factors is not None:
            raise ValueError("dense and factored relative bias cannot be combined")
        if relative_bias_factors is not None and mode in ("decode", "verify"):
            raise ValueError("decode and verify require dense relative bias")
        if self.nvfp4:
            if k_descale is not None or v_descale is not None:
                raise ValueError("nvfp4_4o6k paged attention uses k_scales/v_scales, not FP8 k_descale/v_descale")
            if selected_blocks is not None:
                raise ValueError("nvfp4_4o6k paged attention does not support selected-block sparse attention")
            if tail_key is not None:
                raise ValueError("nvfp4_4o6k paged attention does not support private tail pages")
            if not causal:
                raise ValueError("nvfp4_4o6k paged attention supports causal attention only")
            if output_gate is not None:
                raise ValueError("nvfp4_4o6k paged attention does not support fused output gating")
            if schedules is not None:
                raise ValueError("nvfp4_4o6k paged attention does not use external prefill schedules")
            if any(t.ndim != 4 for t in (key, value, k_scales, v_scales)):
                raise ValueError("nvfp4_4o6k paged attention requires rank-4 cache and scale tensors")
            head_dim_vo = output.shape[2]
            if (key.shape[3] * 2 != q.shape[2] or value.shape[3] * 2 != head_dim_vo
                    or k_scales.shape[3] * 16 != q.shape[2] or v_scales.shape[3] * 16 != head_dim_vo):
                raise ValueError("nvfp4_4o6k cache and scale inner dimensions disagree with query/output head dims")
            page_cap = min(key.shape[0], value.shape[0], k_scales.shape[0], v_scales.shape[0])
        else:
            head_dim_vo = value.shape[3]
            page_cap = min(key.shape[0], value.shape[0])
        if tuning_page_count is None:
            tuning_page_count = page_cap
        if type(tuning_page_count) is not int or not 0 < tuning_page_count <= page_cap:
            raise ValueError("attention tuning requires a positive backed page count within both cache views")
        self.tuning_page_count = tuning_page_count
        self.schedules = schedules
        from .paged_tma import PreparedTma, supports

        self.tma = None
        self.output_gate = None
        if (not self.nvfp4 and mode in ("prefill", "extend") and causal and window == -1 and sink is None
                and selected_blocks is None and k_descale is None and v_descale is None
                and relative_bias is None and relative_bias_factors is None and tree_mask is None
                and supports(q, key, value, pages, cu, output)):
            self.tma = PreparedTma(q, key, value, pages, lengths, cu, output,
                session=session, workspace=workspace, name=name, output_gate=output_gate)
            self.output_gate = output_gate
            self.plan = self.tma.plan
            return
        self.schedule_storage, self.schedule_slot = None, -1
        if not self.nvfp4 and key.dtype == torch.float8_e4m3fn:
            if k_descale is None:
                k_descale = persistent_empty((1,), torch.float32, key.device).fill_(1)
            if v_descale is None:
                v_descale = persistent_empty((1,), torch.float32, value.device).fill_(1)
        self.selected_blocks = selected_blocks
        if selected_blocks is not None:
            if (selected_blocks.shape != (key.shape[2], q.shape[0], 16)
                    or selected_blocks.dtype != torch.int32 or not selected_blocks.is_contiguous()):
                raise ValueError("selected blocks must be contiguous int32 [kv_heads, query_capacity, 16]")
            if not causal or window != -1 or sink is not None or relative_bias is not None or relative_bias_factors is not None:
                raise ValueError("selected-block attention requires causal full-context GQA without sinks")
            if mode in ("decode", "verify"):
                mode = "decode" if width == 1 else "verify"
            else:
                mode = "extend"
        sink_layout = "row" if sink is not None and sink.ndim == 2 else "head"
        kv_dtype_arg = "nvfp4_4o6k" if self.nvfp4 else key.dtype
        tree_kw = {"has_tree_mask": True} if tree_mask is not None else {}
        self.decode = selected_blocks is None and mode in ("decode", "verify") and paged_decode.supports(
            num_q_heads=q.shape[1], num_kv_heads=key.shape[2], head_dim_qk=q.shape[2],
            head_dim_vo=head_dim_vo, page_size=key.shape[1], kv_dtype=kv_dtype_arg,
            max_q_per_req=width, window_left=window, causal=causal, has_sinks=sink is not None,
            has_relative_bias=relative_bias is not None, sink_layout=sink_layout,
            tail_pages_per_request=tail_pages, **tree_kw)
        if self.nvfp4 and mode in ("decode", "verify") and not self.decode:
            raise ValueError("nvfp4_4o6k decode/verify requires a supported paged_decode geometry")
        if self.nvfp4 and not self.decode:
            if relative_bias is not None:
                raise ValueError("nvfp4_4o6k prefill supports factored relative bias only")
            max_q_per_req = (
                min(q.shape[0], width)
                if width > 1 and pages.shape[0] * width >= q.shape[0]
                else q.shape[0]
            )
            if not paged_nvfp4.supports(
                kv_format="nvfp4_4o6k", num_q_heads=q.shape[1], num_kv_heads=key.shape[2],
                head_dim_qk=q.shape[2], head_dim_vo=head_dim_vo, page_size=key.shape[1],
                max_q_per_req=max_q_per_req, window_left=window, causal=causal,
                has_sinks=sink is not None, sink_layout=sink_layout,
                has_factored_relative_bias=relative_bias_factors is not None,
            ):
                raise ValueError("nvfp4_4o6k prefill requires a supported paged_nvfp4 geometry")
            self.nvfp4_prefill = True
        if tail_key is not None and not self.decode:
            raise ValueError("private tail pages require a supported paged-decode geometry")
        if not causal and not self.decode:
            raise ValueError("noncausal paged attention requires a supported paged-decode geometry")
        if tree_mask is not None and not self.decode:
            raise ValueError("tree-masked paged attention requires a supported paged-decode geometry")
        self.compact_decode = None
        if not self.decode and mode == "decode":
            # The GQA decode schedule has one physical query row per request.
            # Recurrent batches pack active queries, including holes between live requests.
            self.compact_decode = (q, output, cu, selected_blocks)
            q, output = torch.zeros_like(q), torch.zeros_like(output)
            cu = torch.arange(pages.shape[0] + 1, dtype=torch.int32, device=q.device)
            if selected_blocks is not None:
                selected_blocks = torch.full_like(selected_blocks, -1)
                self.selected_blocks = selected_blocks
        self.window, self.workspace = window, workspace
        if self.nvfp4:
            self.arguments = dict(q=q, k_cache=key, k_scales=k_scales, v_cache=value, v_scales=v_scales,
                page_table=pages, cache_seqlens=lengths, cu_seqlens_q=cu, output=output,
                attention_sink_bias=sink)
            if self.decode:
                self.arguments["relative_attention_bias"] = relative_bias
            else:
                self.arguments.update(relative_bias_factors=relative_bias_factors,
                                      relative_bias_projection=relative_bias_projection)
        else:
            self.arguments = dict(q=q, k_cache=key, v_cache=value, page_table=pages,
                cache_seqlens=lengths, cu_seqlens_q=cu, output=output, attention_sink_bias=sink,
                k_descale=k_descale, v_descale=v_descale, relative_attention_bias=relative_bias)
            if self.decode:
                self.arguments.update(tail_k_cache=tail_key, tail_v_cache=tail_value)
                if tree_mask is not None:
                    self.arguments["tree_mask"] = tree_mask
            else:
                self.arguments.update(relative_bias_factors=relative_bias_factors, relative_bias_projection=relative_bias_projection)
            if selected_blocks is not None:
                self.arguments["q2k_indices"] = selected_blocks
        if self.decode:
            if self.nvfp4 and tree_mask is not None:
                self.arguments["tree_mask"] = tree_mask
            tree_kw = {"has_tree_mask": True} if tree_mask is not None else {}
            self.plan = paged_decode.plan(paged_decode.Caps(device=q.device, num_q_heads=q.shape[1],
                num_kv_heads=key.shape[2], head_dim_qk=q.shape[2], head_dim_vo=head_dim_vo,
                page_size=key.shape[1], max_batch=pages.shape[0], max_q_per_req=width,
                window_left=window, has_sinks=sink is not None, causal=causal, kv_dtype=kv_dtype_arg,
                caller_owned_placeholders=caller_owned_placeholders, has_relative_bias=relative_bias is not None,
                sink_layout=sink_layout,
                tail_pages_per_request=tail_pages, **tree_kw))
        elif self.nvfp4_prefill:
            self.plan = paged_nvfp4.plan(paged_nvfp4.Caps(
                device=q.device, kv_format="nvfp4_4o6k",
                num_q_heads=q.shape[1], num_kv_heads=key.shape[2],
                head_dim_qk=q.shape[2], head_dim_vo=head_dim_vo,
                page_size=key.shape[1], max_batch=pages.shape[0],
                max_q_per_req=max_q_per_req, window_left=window,
                causal=causal, has_sinks=sink is not None, sink_layout=sink_layout,
                has_factored_relative_bias=relative_bias_factors is not None,
                caller_owned_placeholders=caller_owned_placeholders,
            ))
        else:
            geometry = dict(device=q.device, q_dtype=q.dtype, kv_dtype=key.dtype,
                num_q_heads=q.shape[1], num_kv_heads=key.shape[2], head_dim_qk=q.shape[2],
                head_dim_vo=head_dim_vo, page_size=key.shape[1], batch=pages.shape[0],
                max_cache_page_count=pages.shape[1], window_left=window)
            if mode == "decode":
                capacity = paged.decode_graph_capacity(**geometry)
            elif mode == "verify":
                capacity = paged.verify_graph_capacity(**geometry, query_len=width)
            else:
                capacity = paged.extend_graph_capacity(**geometry, total_q_capacity=q.shape[0])
            # Verify replay reserves a schedule for W queries per request;
            # live cumulative lengths still index the P-row query/output tensors,
            # while padded MSA verify tensors can carry inactive suffix rows beyond batch * W.
            caps_mode = mode if mode in ("decode", "verify") else "extend"
            schedule_rows = pages.shape[0] * width if caps_mode == "verify" else q.shape[0]
            max_total_q = max(schedule_rows, q.shape[0])
            max_work_items = (
                max(capacity.max_work_items, schedule_rows * 32)
                if selected_blocks is not None and caps_mode in ("decode", "verify")
                else capacity.max_work_items
            )
            base_partial_rows = getattr(capacity, "max_partial_rows", 0)
            if selected_blocks is None:
                max_partial_rows = base_partial_rows
            elif caps_mode == "extend":
                max_partial_rows = 0
            else:
                max_partial_rows = max(base_partial_rows, schedule_rows * 32)
            caps = paged.Caps(device=q.device, mode=caps_mode,
                dtype=q.dtype, kv_dtype=key.dtype,
                num_q_heads=q.shape[1], num_kv_heads=key.shape[2], head_dim_qk=q.shape[2],
                head_dim_vo=head_dim_vo, page_size=key.shape[1], max_total_q=max_total_q,
                max_batch=pages.shape[0], max_page_table_width=pages.shape[1], num_cache_pages=key.shape[0],
                max_work_items=max_work_items,
                max_partial_rows=max_partial_rows,
                use_cuda_graph=True,
                copy_runtime_metadata=not all(t.dtype == torch.int32 and t.is_contiguous()
                                              for t in (pages, lengths, cu)),
                msa_block_sparse=selected_blocks is not None,
                msa_union_tile=selected_blocks is not None and caps_mode == "extend")
            invocation = dict(paged.invocation_from_tensors(caps, **self.arguments), window_left=window)
            if caps_mode == "verify":
                invocation["query_len"] = width
            if selected_blocks is not None and caps_mode in ("decode", "verify"):
                invocation["force_split_kv"] = True
            self.plan = paged.plan(caps, invocation=invocation)
            if schedules is not None and caps.mode in ("verify", "extend"):
                schedules.register(self, caps)

        def prepared_call(state, arguments):
            from b12x.attention.paged_decode import scratch_specs

            if self.decode:
                specs = scratch_specs(state.query, state.config, q.device)
            elif self.nvfp4_prefill:
                specs = state.scratch_specs()
            else:
                specs = state.scratch_plan.scratch_specs()
            scratch = resolve_scratch(specs, workspace)
            kwargs = {"plan": self.plan} if (self.decode or self.nvfp4_prefill) else {"window_left": window}
            binding = state.bind(scratch=scratch, **arguments, **kwargs)
            return PreparedCall(run=lambda: state.run(binding),
                                produce=lambda: state.bind(scratch=scratch, **arguments, **kwargs),
                                owners=prime_owners(workspace, scratch, binding))

        def benchmark(state):
            def inputs():
                arguments = dict(self.arguments)
                for field in ("q", "page_table", "cache_seqlens", "cu_seqlens_q", "output"):
                    value = arguments[field]
                    arguments[field] = torch.empty_strided(value.shape, value.stride(),
                                                         dtype=value.dtype, device=value.device)
                arguments["q"].normal_(std=.2)
                extent = min(max(4096, q.shape[0]), pages.shape[1] * key.shape[1])
                pages_per_row = triton.cdiv(extent, key.shape[1])
                page_ids = (torch.arange(pages.shape[0], device=pages.device, dtype=torch.int64)[:, None]
                            * pages_per_row + torch.arange(pages.shape[1], device=pages.device, dtype=torch.int64))
                arguments["page_table"].copy_((page_ids % self.tuning_page_count).to(pages.dtype))
                arguments["cache_seqlens"].fill_(extent)
                benchmark_rows = min(q.shape[0], pages.shape[0] * width) if mode == "verify" else q.shape[0]
                arguments["cu_seqlens_q"].copy_((torch.arange(cu.numel(), device=cu.device, dtype=torch.int64)
                                                   * benchmark_rows // pages.shape[0]).to(cu.dtype))
                if selected_blocks is not None:
                    blocks = torch.arange(16, dtype=torch.int32, device=q.device)
                    blocks = torch.where(blocks < triton.cdiv(extent, 128), blocks, -1)
                    arguments["q2k_indices"] = blocks.expand_as(selected_blocks).contiguous()
                if tree_mask is not None:
                    tm_cpu = torch.zeros(tree_mask.shape, dtype=tree_mask.dtype)
                    cu_cpu = arguments["cu_seqlens_q"].tolist()
                    for seq_i in range(len(cu_cpu) - 1):
                        q0, q1 = cu_cpu[seq_i], cu_cpu[seq_i + 1]
                        for t in range(q1 - q0):
                            tm_cpu[q0 + t] = (1 << (t + 1)) - 1
                    arguments["tree_mask"] = tm_cpu.to(device=tree_mask.device)
                return arguments, arguments["q"].clone()

            operands, seed = benchmark_resource(session, ("paged_attention", name), inputs)
            call = prepared_call(state, operands)
            def produce():
                operands["q"].copy_(seed)
                # Candidate bindings share scratch, including their scheduling metadata.
                call.produce()

            return PreparedCall(run=call.run, produce=produce,
                                owners=(*call.owners, operands, seed), output=operands["output"])

        def prime(state):
            call = benchmark(state)
            return PreparedCall(run=call.run, produce=call.produce,
                                owners=prime_owners(workspace))

        declare(session, (self.plan.request(name=name,
            prepare_call=prime if selected_blocks is not None else lambda state: prepared_call(state, self.arguments),
            benchmark_call=benchmark),))
        register_finalizer(session, self.rebind, workspace=workspace)

    def rebind(self):
        self.scratch = resolve_scratch(self.plan.scratch_specs(), self.workspace)
        if not self.decode and not self.nvfp4_prefill:
            paged.bind(self.plan, scratch=self.scratch, **self.arguments, window_left=self.window)

    def functional(self, *, session, k_cache=_BOUND_OPERAND, v_cache=_BOUND_OPERAND,
                   k_scales=_BOUND_OPERAND, v_scales=_BOUND_OPERAND,
                   cache_seqlens=_BOUND_OPERAND, page_table=_BOUND_OPERAND, cu_seqlens_q=_BOUND_OPERAND,
                   selected_blocks=_BOUND_OPERAND, schedule_storage=_BOUND_OPERAND, sink=_BOUND_OPERAND,
                   relative_bias=_BOUND_OPERAND, relative_bias_factors=_BOUND_OPERAND, relative_bias_projection=_BOUND_OPERAND,
                   tail_key=_BOUND_OPERAND, tail_value=_BOUND_OPERAND, tree_mask=_BOUND_OPERAND):
        """Return attention with local output and selected-plan scratch.

        Omitted operands retain their prepared bindings. Bind an operand to None
        to require it at invocation without retaining its preparation tensor.
        """
        if not self.nvfp4 and (k_scales is not _BOUND_OPERAND or v_scales is not _BOUND_OPERAND):
            raise ValueError("k_scales and v_scales are only valid for nvfp4_4o6k paged attention")
        operation = _FunctionalPagedAttention(self)
        for name, value in (("k_cache", k_cache), ("v_cache", v_cache),
                            ("k_scales", k_scales), ("v_scales", v_scales),
                            ("cache_seqlens", cache_seqlens),
                            ("page_table", page_table), ("cu_seqlens_q", cu_seqlens_q),
                            ("attention_sink_bias", sink), ("relative_attention_bias", relative_bias),
                            ("relative_bias_factors", relative_bias_factors), ("relative_bias_projection", relative_bias_projection),
                            ("tail_k_cache", tail_key), ("tail_v_cache", tail_value),
                            ("tree_mask", tree_mask)):
            if value is not _BOUND_OPERAND:
                operation.arguments[name] = value
        if cu_seqlens_q is None and operation.compact_decode is not None:
            operation.compact_decode = (None, operation.compact_decode[1])
        if selected_blocks is not _BOUND_OPERAND:
            operation.selected_blocks = selected_blocks
            if operation.compact_decode is not None:
                operation.compact_decode = (operation.compact_decode[0], selected_blocks)
        if schedule_storage is not _BOUND_OPERAND:
            operation.schedule_storage = schedule_storage
        if self.schedules is not None:
            if (schedule_storage is _BOUND_OPERAND
                    and any(component is self for component in self.schedules.components)
                    and operation.arguments["cache_seqlens"] is not self.schedules.lengths):
                raise ValueError("shared attention schedules require their bound cache lengths")
            self.schedules.components[:] = [operation if component is self else component
                                           for component in self.schedules.components]
        register_finalizer(session, operation.bind)
        if not operation.tma and not operation.decode and not operation.nvfp4_prefill:
            self.workspace.register_preparation_release(operation.release_metadata)
        return operation

    def __call__(self):
        if self.tma is not None:
            q, key, value, pages, lengths, cu, output = self.tma.arguments
            _attend(q, key, value, pages, lengths, cu, None, output, [self.tma.scratch],
                None, None, None, self.plan.handle, False, -1, None, -1, self.output_gate, [], [], None, None, None, None, None, None)
            return output
        a = self.arguments
        if self.nvfp4:
            _attend_nvfp4(a["q"], a["k_cache"], a["k_scales"], a["v_cache"], a["v_scales"],
                a["page_table"], a["cache_seqlens"], a["cu_seqlens_q"],
                a["attention_sink_bias"], a["output"], self.scratch,
                self.plan.handle, self.decode,
                a.get("relative_attention_bias"), a.get("relative_bias_factors"), a.get("relative_bias_projection"),
                a.get("tree_mask"))
            return a["output"]
        if self.compact_decode is not None:
            source, destination, cu, selected = self.compact_decode
            indices = cu[:-1].long().clamp(0, source.shape[0] - 1)
            active = cu[1:] > cu[:-1]
            a["q"].copy_(torch.where(active[:, None, None], source[indices], 0))
            if selected is not None:
                self.selected_blocks.copy_(torch.where(active[None, :, None], selected[:, indices], -1))
        _attend(a["q"], a["k_cache"], a["v_cache"], a["page_table"], a["cache_seqlens"],
                a["cu_seqlens_q"], a["attention_sink_bias"], a["output"], self.scratch,
                a["k_descale"], a["v_descale"], self.selected_blocks,
                self.plan.handle, self.decode, self.window, self.schedule_storage, self.schedule_slot, None, [], [], None, a["relative_attention_bias"],
                a.get("relative_bias_factors"), a.get("relative_bias_projection"),
                a.get("tail_k_cache"), a.get("tail_v_cache"), a.get("tree_mask"))
        if self.compact_decode is not None:
            positions = torch.arange(destination.shape[0], device=destination.device)
            requests = (positions[:, None] >= cu[None, 1:]).sum(1).clamp_max(cu.numel() - 2)
            destination.copy_(torch.where((positions < cu[-1])[:, None, None], a["output"][requests], 0))
            return destination
        return a["output"]


class _FunctionalPagedAttention:
    def __init__(self, prepared):
        self.plan = prepared.plan
        # Callers and tests inspect the prepared tuning scope through the
        # functional wrapper the same way they inspect it from the prepared
        # kernel.
        self.tuning_page_count = prepared.tuning_page_count
        self.tma = prepared.tma is not None
        self.nvfp4 = getattr(prepared, "nvfp4", False)
        self.nvfp4_prefill = getattr(prepared, "nvfp4_prefill", False)
        if self.tma:
            q, key, value, pages, lengths, cu, output = prepared.tma.arguments
            kernel_output = output
            self.arguments = dict(k_cache=key, v_cache=value, page_table=pages,
                cache_seqlens=lengths, cu_seqlens_q=cu, attention_sink_bias=None,
                k_descale=None, v_descale=None)
            self.decode, self.window = False, -1
            self.selected_blocks, self.compact_decode = None, None
            self.schedule_storage, self.schedule_slot = None, -1
        else:
            q, output = prepared.arguments["q"], prepared.arguments["output"]
            kernel_output = output
            self.arguments = {name: value for name, value in prepared.arguments.items()
                              if name not in ("q", "output", "q2k_indices")}
            self.decode, self.window = prepared.decode, prepared.window
            self.selected_blocks = prepared.selected_blocks
            self.compact_decode = None
            if prepared.compact_decode is not None:
                q, output, cu, selected = prepared.compact_decode
                self.compact_decode = cu, selected
                self.selected_blocks = None
            self.schedule_storage, self.schedule_slot = prepared.schedule_storage, prepared.schedule_slot
        self.optional_layouts = {name: (tuple(value.shape), tuple(value.stride()), value.dtype)
                             for name in ("attention_sink_bias", "relative_attention_bias", "relative_bias_factors", "relative_bias_projection", "tail_k_cache", "tail_v_cache", "tree_mask")
                             if (value := self.arguments.get(name)) is not None}
        selected = None if self.tma else prepared.selected_blocks
        self.selected_shape = None if selected is None else tuple(selected.shape)
        self.query_shape, self.query_dtype = tuple(q.shape), q.dtype
        self.output_shape, self.output_dtype = tuple(output.shape), output.dtype
        self.kernel_output_shape = tuple(kernel_output.shape)
        self.gated = prepared.output_gate is not None
        self.scratch_layout = None
        self.metadata_seeds, self.chunk_pages_lut = (), None
        self.live_metadata = False

    def bind(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        if not self.tma and not self.decode and not self.nvfp4_prefill:
            metadata = paged.replay_metadata(self.plan)
            self.metadata_seeds = metadata.tensors
            self.chunk_pages_lut = metadata.chunk_pages_lut
            self.live_metadata = metadata.live

    def release_metadata(self):
        self.metadata_seeds = tuple(persistent_copy(value) for value in self.metadata_seeds)
        if self.chunk_pages_lut is not None:
            self.chunk_pages_lut = persistent_copy(self.chunk_pages_lut)
        paged.release_replay_metadata(self.plan)

    def __call__(self, q, *, output_gate=None, k_cache=None, v_cache=None, k_scales=None, v_scales=None,
                 cache_seqlens=None, page_table=None, cu_seqlens_q=None, selected_blocks=None, schedule_storage=None, sink=None,
                 relative_bias=None, relative_bias_factors=None, relative_bias_projection=None, tail_key=None, tail_value=None,
                 tree_mask=None):
        if self.scratch_layout is None:
            raise RuntimeError("functional paged attention requires finalized preparation")
        if not self.nvfp4 and (k_scales is not None or v_scales is not None):
            raise ValueError("k_scales and v_scales are only valid for nvfp4_4o6k paged attention")
        if tuple(q.shape) != self.query_shape or q.dtype != self.query_dtype:
            raise ValueError("functional paged attention query differs from prepared geometry")
        if (output_gate is not None) != self.gated:
            raise ValueError("functional paged attention gate differs from prepared geometry")
        a = self.arguments
        if (self.schedule_slot >= 0 and schedule_storage is None and cache_seqlens is not None
                and cache_seqlens is not a["cache_seqlens"]):
            raise ValueError("shared attention schedules require their bound cache lengths")
        optional_operands = {}
        for name, value in (("attention_sink_bias", sink), ("relative_attention_bias", relative_bias),
                            ("relative_bias_factors", relative_bias_factors), ("relative_bias_projection", relative_bias_projection),
                            ("tail_k_cache", tail_key), ("tail_v_cache", tail_value), ("tree_mask", tree_mask)):
            operand = a.get(name) if value is None else value
            layout = self.optional_layouts.get(name)
            if ((operand is None) != (layout is None) or operand is not None
                    and (tuple(operand.shape), tuple(operand.stride()), operand.dtype) != layout):
                raise ValueError(f"functional paged attention requires {name} with its prepared geometry")
            optional_operands[name] = operand
        key = a["k_cache"] if k_cache is None else k_cache
        value = a["v_cache"] if v_cache is None else v_cache
        lengths = a["cache_seqlens"] if cache_seqlens is None else cache_seqlens
        pages = a["page_table"] if page_table is None else page_table
        cu = a["cu_seqlens_q"] if cu_seqlens_q is None else cu_seqlens_q
        if key is None or value is None or lengths is None or pages is None or cu is None:
            raise ValueError("functional paged attention requires cache tensors and metadata at invocation")
        output = (torch.empty(self.kernel_output_shape, dtype=self.output_dtype, device=q.device) if self.tma
                  else torch.zeros(self.kernel_output_shape, dtype=self.output_dtype, device=q.device))
        scratch = [torch.empty(shape, dtype=dtype, device=q.device) for shape, dtype in self.scratch_layout]
        if self.nvfp4:
            key_scales = a["k_scales"] if k_scales is None else k_scales
            val_scales = a["v_scales"] if v_scales is None else v_scales
            if key_scales is None or val_scales is None:
                raise ValueError("functional nvfp4_4o6k paged attention requires k_scales and v_scales at invocation")
            _attend_nvfp4(q, key, key_scales, value, val_scales, pages, lengths, cu,
                optional_operands["attention_sink_bias"], output, scratch,
                self.plan.handle, self.decode,
                optional_operands["relative_attention_bias"],
                optional_operands["relative_bias_factors"],
                optional_operands["relative_bias_projection"],
                optional_operands["tree_mask"])
            return output
        selected = self.selected_blocks if selected_blocks is None else selected_blocks
        if self.compact_decode is not None:
            selected = self.compact_decode[1] if selected_blocks is None else selected_blocks
        if ((selected is None) != (self.selected_shape is None)
                or selected is not None and (tuple(selected.shape) != self.selected_shape
                    or selected.dtype != torch.int32 or not selected.is_contiguous())):
            raise ValueError("functional selected blocks differ from prepared geometry")
        schedules = self.schedule_storage if schedule_storage is None else schedule_storage
        if self.schedule_slot >= 0 and schedules is None:
            raise ValueError("functional paged attention requires shared scheduling storage")
        if self.compact_decode is not None:
            bound_cu, bound_selected = self.compact_decode
            selected = bound_selected if selected_blocks is None else selected_blocks
            cu = cu if bound_cu is None else bound_cu
            indices = cu[:-1].long().clamp(0, q.shape[0] - 1)
            active = cu[1:] > cu[:-1]
            q = torch.where(active[:, None, None], q[indices], 0)
            if selected is not None:
                selected = torch.where(active[None, :, None], selected[:, indices], -1)
        live_metadata = [value.clone() for value in self.metadata_seeds] if self.live_metadata else []
        _attend(q, key, value, pages, lengths,
            cu, optional_operands["attention_sink_bias"], output, scratch,
            a["k_descale"], a["v_descale"], selected, self.plan.handle, self.decode,
            self.window, schedules,
            self.schedule_slot, output_gate, list(self.metadata_seeds), live_metadata, self.chunk_pages_lut, optional_operands["relative_attention_bias"],
            optional_operands["relative_bias_factors"], optional_operands["relative_bias_projection"],
            optional_operands["tail_k_cache"], optional_operands["tail_v_cache"],
            optional_operands["tree_mask"])
        if self.compact_decode is not None:
            positions = torch.arange(self.output_shape[0], device=output.device)
            requests = (positions[:, None] >= cu[None, 1:]).sum(1).clamp_max(cu.numel() - 2)
            return torch.where((positions < cu[-1])[:, None, None], output[requests], 0)
        return output


class PreparedPagedKVWriter:
    def __init__(self, key, value, key_cache, value_cache, slots, *, session, name, k_scale=None, v_scale=None,
                 k_scales=None, v_scales=None, caller_owned_placeholders=False):
        if (k_scales is None) != (v_scales is None):
            raise ValueError("nvfp4_4o6k KV writer requires both k_scales and v_scales")
        self.nvfp4 = k_scales is not None
        if self.nvfp4:
            if k_scale is not None or v_scale is not None:
                raise ValueError("nvfp4_4o6k KV writer uses k_scales/v_scales, not per-tensor k_scale/v_scale")
            self.arguments = dict(key=key, value=value, k_cache=key_cache, v_cache=value_cache, slot_mapping=slots,
                                  k_scales=k_scales, v_scales=v_scales)
            kv_dtype = "nvfp4_4o6k"
        else:
            if key_cache.dtype == torch.float8_e4m3fn:
                if k_scale is None:
                    k_scale = persistent_empty((1,), torch.float32, key.device).fill_(1)
                if v_scale is None:
                    v_scale = persistent_empty((1,), torch.float32, value.device).fill_(1)
            self.arguments = dict(key=key, value=value, k_cache=key_cache, v_cache=value_cache, slot_mapping=slots,
                                  k_scale=k_scale, v_scale=v_scale)
            if caller_owned_placeholders and key_cache.dtype == torch.bfloat16:
                self.arguments["dummy_scale"] = torch.empty((1,), dtype=torch.float32, device=key.device)
            kv_dtype = key_cache.dtype
        self.plan = paged_kv_write.plan(paged_kv_write.Caps(device=key.device, num_kv_heads=key.shape[1],
            head_dim_k=key.shape[2], head_dim_v=value.shape[2], page_size=key_cache.shape[1], kv_dtype=kv_dtype,
            caller_owned_placeholders=caller_owned_placeholders))
        declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(**self.arguments))),))

    def __call__(self):
        paged_kv_write.run(self.plan, **self.arguments)

    def functional(self, *, k_cache=_BOUND_OPERAND, v_cache=_BOUND_OPERAND,
                   k_scales=_BOUND_OPERAND, v_scales=_BOUND_OPERAND):
        """Accept projected rows, slots, and explicitly unbound caches at invocation."""
        nvfp4 = getattr(self, "nvfp4", False)
        if not nvfp4 and (k_scales is not _BOUND_OPERAND or v_scales is not _BOUND_OPERAND):
            raise ValueError("k_scales and v_scales are only valid for nvfp4_4o6k KV writers")
        operation = _FunctionalPagedKVWriter(self)
        for name, value in (("k_cache", k_cache), ("v_cache", v_cache),
                            ("k_scales", k_scales), ("v_scales", v_scales)):
            if value is not _BOUND_OPERAND:
                operation.arguments[name] = value
        return operation


class _FunctionalPagedKVWriter:
    def __init__(self, prepared):
        self.plan = prepared.plan
        self.nvfp4 = getattr(prepared, "nvfp4", False)
        self.arguments = {name: value for name, value in prepared.arguments.items()
                          if name not in ("key", "value", "slot_mapping", "dummy_scale")}
        self.caller_owned_placeholders = "dummy_scale" in prepared.arguments

    def __call__(self, key, value, slots, *, k_cache=None, v_cache=None, k_scales=None, v_scales=None):
        if not self.nvfp4 and (k_scales is not None or v_scales is not None):
            raise ValueError("k_scales and v_scales are only valid for nvfp4_4o6k KV writers")
        arguments = dict(self.arguments)
        if k_cache is not None:
            arguments["k_cache"] = k_cache
        if v_cache is not None:
            arguments["v_cache"] = v_cache
        if self.nvfp4:
            if k_scales is not None:
                arguments["k_scales"] = k_scales
            if v_scales is not None:
                arguments["v_scales"] = v_scales
            if (arguments["k_cache"] is None or arguments["v_cache"] is None
                    or arguments["k_scales"] is None or arguments["v_scales"] is None):
                raise ValueError("functional nvfp4_4o6k cache writing requires cache and scale tensors at invocation")
            paged_kv_write.run(self.plan, key=key, value=value, slot_mapping=slots, **arguments)
            return
        if arguments["k_cache"] is None or arguments["v_cache"] is None:
            raise ValueError("functional cache writing requires cache tensors at invocation")
        dummy_scale = (torch.empty((1,), dtype=torch.float32, device=key.device)
                       if self.caller_owned_placeholders else None)
        paged_kv_write.run(self.plan, key=key, value=value,
            slot_mapping=slots, dummy_scale=dummy_scale, **arguments)


def supports_fused_rope_nvfp4_kv_write(
    device=None,
    *,
    num_q_heads: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    rope_dim: int | None = None,
    page_size: int | None = None,
    rope_interleaved: bool = False,
) -> bool:
    """True when b12x exposes SM120 single-launch QK-Norm + RoPE + NVFP4 KV write for the geometry."""
    try:
        from b12x.attention import fused_rope_nvfp4_kv
    except ImportError:
        return False
    if not getattr(fused_rope_nvfp4_kv, "SUPPORTS_FUSED_ROPE_NVFP4_KV", False):
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and sm103.is_sm103(dev):
            return False
        if dev.type == "cuda" and not fused_rope_nvfp4_kv.is_supported(dev):
            return False
    if head_dim is not None and head_dim not in fused_rope_nvfp4_kv.SUPPORTED_HEAD_DIMS:
        return False
    if page_size is not None and page_size not in fused_rope_nvfp4_kv.SUPPORTED_PAGE_SIZES:
        return False
    if (
        num_q_heads is not None
        and num_kv_heads is not None
        and head_dim is not None
        and rope_dim is not None
        and page_size is not None
    ):
        try:
            fused_rope_nvfp4_kv.validate_geometry(
                num_q_heads=int(num_q_heads),
                num_kv_heads=int(num_kv_heads),
                head_dim=int(head_dim),
                rope_dim=int(rope_dim),
                page_size=int(page_size),
                rope_interleaved=bool(rope_interleaved),
            )
        except ValueError:
            return False
    return True


class PreparedFusedRoPENVFP4KVWriter:
    """Single-launch SM120 QK-RMSNorm + RoPE + block-16 NVFP4 paged KV cache write.

    Replaces separate Q/K headwise RMSNorm, rotary embedding, and NVFP4 KV-cache
    write launches with ``b12x.attention.fused_rope_nvfp4_kv`` (PDL-enabled).
    """

    def __init__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        q_out: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        k_scales: torch.Tensor,
        v_scales: torch.Tensor,
        slots: torch.Tensor,
        positions: torch.Tensor,
        inv_freq: torch.Tensor,
        *,
        session,
        name: str,
        q_norm_weight: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
        eps: float = 1e-6,
        mscale: float = 1.0,
        rope_interleaved: bool = False,
        norm_unit_offset: bool = False,
        kv_4o6_v: bool = False,
        use_pdl: bool = True,
    ) -> None:
        from b12x.attention import fused_rope_nvfp4_kv

        if (q_norm_weight is None) != (k_norm_weight is None):
            raise ValueError("q_norm_weight and k_norm_weight must both be provided or both be None")
        has_qk_norm = q_norm_weight is not None
        if has_qk_norm:
            if q_norm_weight.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(
                    f"q_norm_weight dtype must be bfloat16 or float32, got {q_norm_weight.dtype}"
                )
            if k_norm_weight.dtype != q_norm_weight.dtype:
                raise ValueError(
                    f"k_norm_weight dtype ({k_norm_weight.dtype}) must match "
                    f"q_norm_weight dtype ({q_norm_weight.dtype})"
                )
        norm_weight_bf16 = bool(has_qk_norm and q_norm_weight.dtype == torch.bfloat16)
        record_numeric_tensor(inv_freq)
        if q_norm_weight is not None:
            record_numeric_tensor(q_norm_weight)
            record_numeric_tensor(k_norm_weight)

        self.q_out_layout = (tuple(q_out.shape), q_out.stride(), q_out.dtype)
        self.eps = float(eps)
        self.mscale = float(mscale)
        self.arguments = dict(
            query=query,
            key=key,
            value=value,
            q_out=q_out,
            k_cache=key_cache,
            k_scales=k_scales,
            v_cache=value_cache,
            v_scales=v_scales,
            slot_mapping=slots,
            positions=positions,
            inv_freq=inv_freq,
            q_norm_weight=q_norm_weight,
            k_norm_weight=k_norm_weight,
            eps=self.eps,
            mscale=self.mscale,
        )
        self.plan = fused_rope_nvfp4_kv.plan(
            fused_rope_nvfp4_kv.Caps(
                device=query.device,
                num_q_heads=int(query.shape[1]),
                num_kv_heads=int(key.shape[1]),
                head_dim=int(query.shape[2]),
                rope_dim=int(inv_freq.shape[0]) * 2,
                page_size=int(key_cache.shape[1]),
                rope_interleaved=bool(rope_interleaved),
                has_qk_norm=has_qk_norm,
                norm_weight_bf16=norm_weight_bf16,
                norm_unit_offset=bool(norm_unit_offset),
                kv_4o6_v=bool(kv_4o6_v),
                use_pdl=bool(use_pdl),
            )
        )
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: PreparedCall(run=lambda: state.run(**self.arguments)),
                ),
            ),
        )

    def __call__(self) -> torch.Tensor:
        from b12x.attention import fused_rope_nvfp4_kv

        fused_rope_nvfp4_kv.run(self.plan, **self.arguments)
        return self.arguments["q_out"]

    def functional(
        self,
        *,
        k_cache=_BOUND_OPERAND,
        v_cache=_BOUND_OPERAND,
        k_scales=_BOUND_OPERAND,
        v_scales=_BOUND_OPERAND,
        inv_freq=_BOUND_OPERAND,
        q_norm_weight=_BOUND_OPERAND,
        k_norm_weight=_BOUND_OPERAND,
    ):
        """Accept projected Q/K/V, slots, positions, and optional unbound caches/constants at invocation."""
        operation = _FunctionalFusedRoPENVFP4KVWriter(self)
        for name, value in (
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("k_scales", k_scales),
            ("v_scales", v_scales),
            ("inv_freq", inv_freq),
            ("q_norm_weight", q_norm_weight),
            ("k_norm_weight", k_norm_weight),
        ):
            if value is not _BOUND_OPERAND:
                operation.arguments[name] = value
        return operation


class _FunctionalFusedRoPENVFP4KVWriter:
    def __init__(self, prepared: PreparedFusedRoPENVFP4KVWriter) -> None:
        self.plan = prepared.plan
        self.q_out_layout = prepared.q_out_layout
        self.eps = prepared.eps
        self.mscale = prepared.mscale
        self.arguments = {
            name: value
            for name, value in prepared.arguments.items()
            if name not in ("query", "key", "value", "q_out", "slot_mapping", "positions", "eps", "mscale")
        }

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        slots: torch.Tensor,
        positions: torch.Tensor,
        *,
        q_out: torch.Tensor | None = None,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        k_scales: torch.Tensor | None = None,
        v_scales: torch.Tensor | None = None,
        inv_freq: torch.Tensor | None = None,
        q_norm_weight: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from b12x.attention import fused_rope_nvfp4_kv

        arguments = dict(self.arguments)
        for name, value_arg in (
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("k_scales", k_scales),
            ("v_scales", v_scales),
            ("inv_freq", inv_freq),
            ("q_norm_weight", q_norm_weight),
            ("k_norm_weight", k_norm_weight),
        ):
            if value_arg is not None:
                arguments[name] = value_arg
        if (
            arguments.get("k_cache") is None
            or arguments.get("v_cache") is None
            or arguments.get("k_scales") is None
            or arguments.get("v_scales") is None
            or arguments.get("inv_freq") is None
        ):
            raise ValueError(
                "functional fused QK-norm/RoPE/NVFP4 KV writer requires caches, scales, and inv_freq"
            )
        if q_out is None:
            shape, stride, dtype = self.q_out_layout
            q_out = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        fused_rope_nvfp4_kv.run(
            self.plan,
            query=query,
            key=key,
            value=value,
            q_out=q_out,
            slot_mapping=slots,
            positions=positions,
            eps=self.eps,
            mscale=self.mscale,
            **arguments,
        )
        return q_out


def build_rope_cos_sin_cache(
    inv_freq: torch.Tensor,
    max_pos: int,
    *,
    mscale: float = 1.0,
) -> torch.Tensor:
    """Build a persistent FP32 ``[max_pos, rotary_dim]`` ``[cos | sin]`` RoPE table."""
    positions = torch.arange(int(max_pos), dtype=torch.float32, device=inv_freq.device)
    freqs = torch.outer(positions, inv_freq.to(torch.float32))
    cos = freqs.cos() * float(mscale)
    sin = freqs.sin() * float(mscale)
    return persistent_copy(torch.cat((cos, sin), dim=-1).contiguous())


def supports_fused_rope_fp8_kv_write(
    device=None,
    *,
    num_q_heads: int | None = None,
    num_kv_heads: int | None = None,
    head_dim_k: int | None = None,
    head_dim_v: int | None = None,
    page_size: int | None = None,
    rotary_dim: int | None = None,
    rope_style: str = "neox",
    kv_dtype: torch.dtype | str = "float8_e4m3fn",
    q_norm_weight_dtype: torch.dtype | str = "bfloat16",
    k_norm_weight_dtype: torch.dtype | str = "bfloat16",
) -> bool:
    """True when b12x exposes SM120/SM121 single-launch QK(V)-Norm + RoPE + FP8/BF16 KV write."""
    try:
        from b12x.attention import fused_rope_fp8_kv
    except ImportError:
        return False
    if not getattr(fused_rope_fp8_kv, "SUPPORTS_FUSED_ROPE_FP8_KV", False):
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and sm103.is_sm103(dev):
            return False
        if dev.type == "cuda" and not fused_rope_fp8_kv.is_supported(dev):
            return False
    if head_dim_k is not None and head_dim_k not in fused_rope_fp8_kv.FUSED_ROPE_FP8_KV_HEAD_DIMS:
        return False
    dv = head_dim_k if head_dim_v is None else head_dim_v
    if dv is not None and dv not in fused_rope_fp8_kv.FUSED_ROPE_FP8_KV_HEAD_DIMS:
        return False
    kv_dt = (
        "float8_e4m3fn"
        if kv_dtype in (torch.float8_e4m3fn, torch.uint8, "float8_e4m3fn")
        else ("bfloat16" if kv_dtype in (torch.bfloat16, "bfloat16") else str(kv_dtype))
    )
    qw_dt = (
        "float32"
        if q_norm_weight_dtype in (torch.float32, "float32")
        else ("bfloat16" if q_norm_weight_dtype in (torch.bfloat16, "bfloat16") else str(q_norm_weight_dtype))
    )
    kw_dt = (
        "float32"
        if k_norm_weight_dtype in (torch.float32, "float32")
        else ("bfloat16" if k_norm_weight_dtype in (torch.bfloat16, "bfloat16") else str(k_norm_weight_dtype))
    )
    if (
        num_q_heads is not None
        and num_kv_heads is not None
        and head_dim_k is not None
        and page_size is not None
    ):
        rd = head_dim_k if rotary_dim is None else rotary_dim
        return bool(
            fused_rope_fp8_kv.fused_rope_fp8_kv_write_supported(
                num_tokens=1,
                num_q_heads=int(num_q_heads),
                num_kv_heads=int(num_kv_heads),
                head_dim_k=int(head_dim_k),
                head_dim_v=int(dv),
                page_size=int(page_size),
                rotary_dim=int(rd),
                rope_style=rope_style,
                kv_dtype=kv_dt,
                q_norm_weight_dtype=qw_dt,
                k_norm_weight_dtype=kw_dt,
            )
        )
    return True


class PreparedFusedRoPEFP8KVWriter:
    """Single-launch SM120 QK(V)-RMSNorm + RoPE + optional FP8 Q + FP8/BF16 paged KV write.

    Wraps ``b12x.attention.fused_rope_fp8_kv`` (PDL-enabled) for both bound and
    functional CUDA-graph-captured execution. Supports Gemma-4 parameterless
    ``v_norm=True`` and ``weight_offset``, asymmetric ``(Dk, Dv) in {64, 128, 256}^2``,
    full/partial/NoPE RoPE, and optional static FP8 query quantization.
    """

    def __init__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slots: torch.Tensor,
        *,
        session,
        name: str,
        q_out: torch.Tensor | None = None,
        q_fp8_out: torch.Tensor | None = None,
        k_out: torch.Tensor | None = None,
        v_out: torch.Tensor | None = None,
        q_norm_weight: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
        v_norm: bool = False,
        cos_sin_cache: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rotary_dim: int | None = None,
        rope_style: str = "neox",
        eps: float = 1e-6,
        weight_offset: float = 0.0,
        fp64_norm: bool = False,
        use_pdl: bool | None = None,
    ) -> None:
        from b12x.attention import fused_rope_fp8_kv

        if q_out is None and q_fp8_out is None:
            raise ValueError("PreparedFusedRoPEFP8KVWriter requires q_out and/or q_fp8_out")
        kv_is_fp8 = key_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
        kv_dtype_name = "float8_e4m3fn" if kv_is_fp8 else "bfloat16"
        if kv_is_fp8:
            if k_scale is None:
                k_scale = persistent_empty((1,), torch.float32, query.device).fill_(1.0)
            if v_scale is None:
                v_scale = persistent_empty((1,), torch.float32, query.device).fill_(1.0)
        if q_fp8_out is not None and q_scale is None:
            q_scale = persistent_empty((1,), torch.float32, query.device).fill_(1.0)
        for const in (q_norm_weight, k_norm_weight, cos_sin_cache, q_scale, k_scale, v_scale):
            if const is not None:
                record_numeric_tensor(const)

        rd = 0 if cos_sin_cache is None else (int(cos_sin_cache.shape[1]) if rotary_dim is None else int(rotary_dim))
        qwdt = "float32" if (q_norm_weight is not None and q_norm_weight.dtype == torch.float32) else "bfloat16"
        kwdt = "float32" if (k_norm_weight is not None and k_norm_weight.dtype == torch.float32) else "bfloat16"
        pos_i64 = True if positions is None else (positions.dtype == torch.int64)
        slot_i64 = slots.dtype == torch.int64

        self.q_out_layout = None if q_out is None else (tuple(q_out.shape), q_out.stride(), q_out.dtype)
        self.q_fp8_layout = None if q_fp8_out is None else (tuple(q_fp8_out.shape), q_fp8_out.stride(), q_fp8_out.dtype)
        self.k_out_layout = None if k_out is None else (tuple(k_out.shape), k_out.stride(), k_out.dtype)
        self.v_out_layout = None if v_out is None else (tuple(v_out.shape), v_out.stride(), v_out.dtype)
        self.eps = float(eps)
        self.weight_offset = float(weight_offset)
        self.arguments = dict(
            q=query,
            k=key,
            v=value,
            k_cache=key_cache,
            v_cache=value_cache,
            slot_mapping=slots,
            q_out=q_out,
            q_fp8_out=q_fp8_out,
            k_out=k_out,
            v_out=v_out,
            q_norm_weight=q_norm_weight,
            k_norm_weight=k_norm_weight,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            eps=self.eps,
            weight_offset=self.weight_offset,
        )
        self.plan = fused_rope_fp8_kv.plan(
            fused_rope_fp8_kv.Caps(
                device=query.device,
                max_tokens=int(query.shape[0]),
                num_q_heads=int(query.shape[1]),
                num_kv_heads=int(key.shape[1]),
                head_dim_k=int(query.shape[2]),
                head_dim_v=int(value.shape[2]),
                page_size=int(key_cache.shape[1]),
                rotary_dim=rd,
                rope_style=rope_style,
                kv_dtype=kv_dtype_name,
                has_q_norm=q_norm_weight is not None,
                has_k_norm=k_norm_weight is not None,
                has_v_norm=bool(v_norm),
                q_norm_weight_dtype=qwdt,
                k_norm_weight_dtype=kwdt,
                emit_q_bf16=q_out is not None,
                emit_q_fp8=q_fp8_out is not None,
                emit_k_bf16=k_out is not None,
                emit_v_bf16=v_out is not None,
                positions_i64=pos_i64,
                slot_mapping_i64=slot_i64,
                fp64_norm=bool(fp64_norm),
                use_pdl=use_pdl,
            )
        )
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: PreparedCall(run=lambda: state.run(**self.arguments)),
                ),
            ),
        )

    def __call__(self):
        from b12x.attention import fused_rope_fp8_kv

        fused_rope_fp8_kv.run(self.plan, **self.arguments)
        return self.arguments["q_out"] if self.arguments["q_out"] is not None else self.arguments["q_fp8_out"]

    def functional(
        self,
        *,
        k_cache=_BOUND_OPERAND,
        v_cache=_BOUND_OPERAND,
        cos_sin_cache=_BOUND_OPERAND,
        q_norm_weight=_BOUND_OPERAND,
        k_norm_weight=_BOUND_OPERAND,
        q_scale=_BOUND_OPERAND,
        k_scale=_BOUND_OPERAND,
        v_scale=_BOUND_OPERAND,
    ):
        """Accept projected Q/K/V, slots, positions, and optional unbound caches/constants at invocation."""
        operation = _FunctionalFusedRoPEFP8KVWriter(self)
        for name, value in (
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("cos_sin_cache", cos_sin_cache),
            ("q_norm_weight", q_norm_weight),
            ("k_norm_weight", k_norm_weight),
            ("q_scale", q_scale),
            ("k_scale", k_scale),
            ("v_scale", v_scale),
        ):
            if value is not _BOUND_OPERAND:
                operation.arguments[name] = value
        return operation


class _FunctionalFusedRoPEFP8KVWriter:
    def __init__(self, prepared: PreparedFusedRoPEFP8KVWriter) -> None:
        self.plan = prepared.plan
        self.q_out_layout = prepared.q_out_layout
        self.q_fp8_layout = prepared.q_fp8_layout
        self.k_out_layout = prepared.k_out_layout
        self.v_out_layout = prepared.v_out_layout
        self.eps = prepared.eps
        self.weight_offset = prepared.weight_offset
        self.arguments = {
            name: value
            for name, value in prepared.arguments.items()
            if name not in (
                "q",
                "k",
                "v",
                "q_out",
                "q_fp8_out",
                "k_out",
                "v_out",
                "slot_mapping",
                "positions",
                "eps",
                "weight_offset",
            )
        }

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        slots: torch.Tensor,
        positions: torch.Tensor | None = None,
        *,
        q_out: torch.Tensor | None = None,
        q_fp8_out: torch.Tensor | None = None,
        k_out: torch.Tensor | None = None,
        v_out: torch.Tensor | None = None,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
        q_norm_weight: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
    ):
        from b12x.attention import fused_rope_fp8_kv

        arguments = dict(self.arguments)
        for name, value_arg in (
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("cos_sin_cache", cos_sin_cache),
            ("q_norm_weight", q_norm_weight),
            ("k_norm_weight", k_norm_weight),
            ("q_scale", q_scale),
            ("k_scale", k_scale),
            ("v_scale", v_scale),
        ):
            if value_arg is not None:
                arguments[name] = value_arg
        if arguments.get("k_cache") is None or arguments.get("v_cache") is None:
            raise ValueError("functional fused RoPE/FP8 KV writer requires k_cache and v_cache")
        if q_out is None and self.q_out_layout is not None:
            shape, stride, dtype = self.q_out_layout
            q_out = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        if q_fp8_out is None and self.q_fp8_layout is not None:
            shape, stride, dtype = self.q_fp8_layout
            q_fp8_out = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        if k_out is None and self.k_out_layout is not None:
            shape, stride, dtype = self.k_out_layout
            k_out = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        if v_out is None and self.v_out_layout is not None:
            shape, stride, dtype = self.v_out_layout
            v_out = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        fused_rope_fp8_kv.run(
            self.plan,
            q=query,
            k=key,
            v=value,
            slot_mapping=slots,
            positions=positions,
            q_out=q_out,
            q_fp8_out=q_fp8_out,
            k_out=k_out,
            v_out=v_out,
            eps=self.eps,
            weight_offset=self.weight_offset,
            **arguments,
        )
        if self.q_out_layout is not None and self.q_fp8_layout is not None:
            return q_out, q_fp8_out
        return q_out if q_out is not None else q_fp8_out


class PagedAttentionMetadata:
    """Cache-write slots and sequence extents shared by layers with one page geometry."""

    def __init__(self, metadata, *, page_tokens, buffers):
        self.metadata, self.page_tokens = metadata, page_tokens
        self.slots = buffers.zeros(metadata.positions.shape, torch.int64).fill_(-1)
        self.lengths = buffers.zeros(metadata.lengths.shape, torch.int32)

    def __call__(self):
        m = self.metadata
        columns = (m.positions.clamp_min(0) // self.page_tokens).clamp(max=m.token_page_table.shape[1] - 1)
        rows = torch.arange(m.positions.numel(), device=m.positions.device)
        pages = m.token_page_table[rows, columns]
        self.slots.copy_(torch.where((m.positions >= 0) & (pages >= 0),
            pages.long() * self.page_tokens + m.positions.remainder(self.page_tokens), -1))
        self.lengths.copy_(torch.where(m.lengths > 0, (m.starts + m.lengths).int(), 0))
