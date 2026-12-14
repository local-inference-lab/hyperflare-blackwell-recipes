# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare DeepSeek text weights, file-backed Engram tables, and native graph catalogs."""

import contextlib
import ctypes
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prefill_capacity import (
    aligned_prefill_capacities,
    row_shard_prefill_alignment,
)
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_graph_count, prefill_modes,
    terminal_prefill_capacities,
)

from ignition.components.capacity import (
    speculative_token_capacity, batch_capacities,
    request_capacity, serving_modes,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import transient_storage_context
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.parameters import (
    PromptLogprobsParameters,
    SpeculationParameters,
    VisionParameters,
)
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from .contract import prepare as prepare_contract, PATCH_CAPACITIES, INPUT_VOCABULARY
from hyperflare_recipes.components.deepseek_vision import (PreparedVision, VisionInputs, VisionScratch,
    PrefillVisionInputs, PreparedVisionGeneration, VisionState)
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from hyperflare_recipes.components.collectives import (
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
    create_ep_all_to_all_runtime,
    create_result_broadcast_runtime,
)
from ignition.preparation.disposable import storage_ranges
from ignition.preparation import core_snapshot
from ignition.preparation.execution import GraphSignature, TunedBinding, TuningGraph
from ignition.preparation.host_memory import virtual_device_memory, release_unused
from hyperflare_recipes.components.image_specs import DEEPSEEK41_IMAGE_SPEC
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.frontend import PromptEncoder, prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.runtime_core import record_export_graph
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_recipes.components.packed_prefill import (
    has_terminal_prefill_op,
    packed_prefill_graph_name,
    packed_prefill_max_batch,
    packed_prefill_max_tokens,
    packed_prefill_shapes as _packed_prefill_shapes,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from .recipe import DeepSeek41Parameters, EP_MAX_LOCAL_TOKENS, RECIPE
from .attention import HIERARCHICAL_INDEXER_QUERY_ROWS, INDEXER_QUERY_ROWS
from .config import (
    DFly2Config,
    EP_NUM_BANKS,
    NarrowCatalogSizing,
    block_scaled_proposal_probabilities_enabled,
    narrow_batch_capacities,
    narrow_catalog_sizing,
    narrow_packed_speculative_shapes,
    narrow_prefill_capacities,
)
from .decoder import PreparedDecoder, Scratch, DraftScratch
from .dfly2 import PreparedDFly2Context, PreparedDFly2Draft
from .dfly2_weights import DFly2Weights
from hyperflare_recipes.components.dspark import PreparedContext, PreparedMarkov
from .dspark import PreparedDraft
from .engram import LookaheadInputs, Tables
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from .pool import ContinuationPool, PAGE_TOKENS, continuation_layout, page_bytes
from hyperflare_recipes.components.paged_resume import PreparedResume
from .weights import ModelWeights, annotate_deepseek41_weights
from .sm103 import SM103Config, packed_speculative_depth_shapes as _packed_speculative_depth_shapes
from ignition.preparation.bootstrap import BasePreparationConfig


_CONTEXT = partial(PreparedContext, compact_prefill=True)
_CONTEXT_DFLY2 = partial(PreparedDFly2Context, compact_prefill=True)


def _has_terminal_prefill_op() -> bool:
    return has_terminal_prefill_op()


def _default_parameters() -> DeepSeek41Parameters:
    return DeepSeek41Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        mla_compute_mode="auto",
        expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
    )


def _context_gather_runtime(config, group, device, *, coordinator, core_storage, collective=None):
    """Allocate a BF16 column-gather channel for output-sharded ``mtp.0.main_proj``."""
    world = len(config.devices)
    if not config.dspark or config.dp_ep or world < 2 or coordinator is None or 5120 % (world * 64) != 0:
        return None
    if coordinator.spans_hosts:
        return collective
    return create_all_gather_runtime(
        group, device, max_rows=max(128, config.decode_tokens, config.packed_prefill_max_tokens), columns=5120,
        ipc=core_storage.peer_storage)


def _prepare_draft(*args, draft_vocabulary_runtime, vocabulary_runtime=None,
                   logit_slice=None, backbone=None, **kwargs):
    # Fixed-width PCIe channels distinguish FP32 target words from BF16 proposals.
    runtime = vocabulary_runtime if draft_vocabulary_runtime is None else draft_vocabulary_runtime
    return PreparedDraft(*args, vocabulary_runtime=runtime,
                         logit_slice=logit_slice, backbone=backbone, **kwargs)


def _forward_factories(mla_compute_mode, *, vision,
                       draft_vocabulary_runtime=None, kv_runtime=None, examples=None,
                       row_shard_prefill=False, row_shard_attention=False, dfly2=False,
                       dp_ep: bool = False, ep_runtime=None, draft_ep_runtime=None,
                       ep_dispatch_codec: str = "mxfp8",
                       ep_hetero_recv_tokens: int = 0,
                       ep_local_only: bool = False,
                       ep_expert_layout: str = "interleaved",
                       ep_rank_tensor: torch.Tensor | None = None):
    """Bind attention arithmetic and the proposal head's BF16 gather channel."""
    draft_factory = (
        partial(PreparedDFly2Draft, mla_compute_mode=mla_compute_mode, examples=examples)
        if dfly2 else
        partial(_prepare_draft, draft_vocabulary_runtime=draft_vocabulary_runtime,
                mla_compute_mode=mla_compute_mode, examples=examples,
                dp_ep=dp_ep, ep_runtime=draft_ep_runtime,
                ep_dispatch_codec=ep_dispatch_codec,
                ep_hetero_recv_tokens=ep_hetero_recv_tokens,
                ep_local_only=ep_local_only,
                ep_expert_layout=ep_expert_layout,
                ep_rank_tensor=ep_rank_tensor)
    )
    return (partial(PreparedDecoder, vision=vision, mla_compute_mode=mla_compute_mode,
                    kv_runtime=kv_runtime, examples=examples, row_shard_prefill=row_shard_prefill,
                    row_shard_attention=row_shard_attention,
                    dp_ep=dp_ep, ep_runtime=ep_runtime,
                    ep_dispatch_codec=ep_dispatch_codec,
                    ep_hetero_recv_tokens=ep_hetero_recv_tokens,
                    ep_local_only=ep_local_only,
                    ep_expert_layout=ep_expert_layout,
                    ep_rank_tensor=ep_rank_tensor),
            draft_factory)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: DeepSeek41Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0, 1, 2, 3)
    # Device ordinals are host-local when each rank runs on its own Spark.
    hosts: tuple[str, ...] | None = None
    context: int = 1048576
    minimum_pages: int = 8
    # An explicit cache capacity makes memory comparisons independent of automatic sizing.
    kv_pages: int | None = None
    draft_checkpoint: str | None = None
    draft_is_embedded: bool = False
    speculation_reference_graphs: bool = False
    sm103: SM103Config | None = None
    lcm_shards: int | None = None
    trellismx_sidecar_sha256: str | None = None
    trellismx_source: object | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def dspark(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_method(self) -> str | None:
        return None if self.parameters.speculation is None else self.parameters.speculation.method

    @property
    def draft_body_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_body_quantization

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def markov_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.markov_head_quantization

    @property
    def vocabulary_parallel_sampling(self) -> bool:
        return self.parameters.vocabulary_parallel_sampling

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def steering_sidecar(self) -> str | None:
        return self.parameters.steering_sidecar

    @property
    def expert_scale_compression(self) -> str | None:
        return self.parameters.expert_scale_compression.encoding

    @property
    def mla_compute_mode(self) -> str:
        return self.parameters.mla_compute_mode

    @property
    def row_shard_prefill(self) -> bool:
        return self.parameters.row_shard_prefill

    @property
    def row_shard_attention(self) -> bool:
        return self.parameters.row_shard_attention

    @property
    def tiered_moe_offload(self):
        return self.parameters.tiered_moe_offload

    @property
    def packed_prefill(self) -> bool:
        return self.parameters.packed_prefill

    @property
    def packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        """Compact text-only multi-request ``terminal_prefill`` `(B, W_req, P)` shapes."""
        # Per-request width is capped at 128 until per-request decoder suffix replay is implemented.
        return _packed_prefill_shapes(
            enabled=self.packed_prefill,
            max_active=self.max_active,
            request_capacity=self.request_capacity,
            prefill_chunk_size=self.prefill_chunk_size,
        )

    @property
    def packed_prefill_max_tokens(self) -> int:
        return packed_prefill_max_tokens(self.packed_prefill_shapes)

    @property
    def packed_prefill_max_batch(self) -> int:
        return packed_prefill_max_batch(self.packed_prefill_shapes)

    @property
    def packed_verification(self) -> bool:
        return bool(self.parameters.speculation and self.parameters.speculation.packed_verification)

    @property
    def speculative_schedule(self) -> str:
        return self.parameters.speculative_schedule

    @property
    def packed_grammar_mask(self) -> bool:
        return self.parameters.packed_grammar_mask

    @property
    def draft_prefix_selection(self) -> str:
        if self.parameters.speculation is None:
            return "cpu"
        return self.parameters.speculation.draft_prefix_selection

    @property
    def dp_ep(self) -> bool:
        return self.parameters.dp_ep

    @property
    def ep_dispatch_codec(self) -> str:
        return self.parameters.ep_dispatch_codec

    @property
    def ep_combine_codec(self) -> str:
        return self.parameters.ep_combine_codec

    @property
    def ep_expert_layout(self) -> str:
        return self.parameters.ep_expert_layout

    @property
    def ep_max_local_tokens(self) -> int:
        return self.parameters.effective_ep_max_local_tokens(len(self.devices))

    @property
    def ep_hetero_recv_tokens(self) -> int:
        return self.parameters.ep_hetero_recv_tokens

    @property
    def dp_ep_narrow_max_fleet_concurrency(self) -> int:
        return self.parameters.dp_ep_narrow_max_fleet_concurrency

    @property
    def dp_ep_narrow_enabled(self) -> bool:
        return bool(self.dp_ep and self.dp_ep_narrow_max_fleet_concurrency > 0 and len(self.devices) > 1)

    @property
    def narrow_vocabulary_parallel_sampling(self) -> bool:
        return bool(
            self.dp_ep_narrow_enabled
            and len(self.devices) in self.parameters.vocabulary_parallel_world_sizes
            and self.markov_head_quantization != "nvfp4"
        )

    def __post_init__(self):
        if not isinstance(self.parameters, DeepSeek41Parameters):
            raise TypeError("DeepSeek V4.1 PreparationConfig requires DeepSeek41Parameters")
        if self.speculative_method not in (None, "dspark", "dfly2"):
            raise ValueError("DeepSeek V4.1 speculative method must be None, 'dspark', or 'dfly2'")
        if self.mtp_only and (not self.dspark
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if (self.draft_head_quantization is not None or self.markov_head_quantization is not None
                or self.draft_body_quantization is not None) and (not self.dspark or self.draft_tokens < 1):
            raise ValueError("draft precision overrides require positive learned draft depth")
        if self.is_dfly2:
            if self.dp_ep:
                raise ValueError("DeepSeek V4.1 DFly2 cannot accompany dp_ep")
            if not self.draft_tokens:
                raise ValueError("DeepSeek V4.1 DFly2 requires positive draft depth")
            if max(self.speculative_widths) > 6:
                raise ValueError("DeepSeek V4.1 DFly2-B6 supports at most five draft tokens")
            if not self.draft_checkpoint:
                raise ValueError("DeepSeek V4.1 DFly2 requires a resolved draft checkpoint")
            if not self.vocabulary_parallel_sampling:
                raise ValueError("DeepSeek V4.1 DFly2 requires --vocabulary-parallel-sampling")
            if self.markov_head_quantization is not None:
                raise ValueError("DeepSeek V4.1 DFly2 has no Markov transition head")
            if self.draft_body_quantization not in (None, "mxfp8"):
                raise ValueError("DeepSeek V4.1 DFly2 draft body quantization must be None or 'mxfp8'")
        else:
            if self.speculative_widths and max(self.speculative_widths) > 8:
                raise ValueError("DeepSeek V4.1 draft model supports at most seven draft tokens")
            if self.draft_body_quantization is not None:
                raise ValueError("DeepSeek V4.1 draft body quantization requires --speculative-method dfly2")
        from hyperflare_recipes.components.compressed_mla import validate_mla_compute_mode

        validate_mla_compute_mode(self.mla_compute_mode)
        self.speculative_shapes
        self.packed_speculative_shapes
        drafting = self.dspark and self.draft_tokens > 0
        if drafting:
            if not self.packed_verification or self.draft_prefix_selection != "gpu":
                raise ValueError("DeepSeek V4.1 DSpark requires packed GPU draft prefix selection")
            if self.speculative_fixed_width is not None or self.speculation_reference_graphs:
                raise ValueError("DeepSeek V4.1 DSpark requires adaptive packed GPU rounds")
        elif self.packed_verification or self.draft_prefix_selection != "cpu" or self.speculation_reference_graphs:
            raise ValueError("packed GPU speculation requires positive DSpark draft depth")
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("DeepSeek V4.1 expert scale compression must be None or 'csf'")
        if type(self.stream_overlap) is not bool:
            raise TypeError("stream_overlap must be a boolean")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise ValueError("row_shard_attention requires row_shard_prefill")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill:
            raise ValueError("tiered_moe_offload cannot accompany row_shard_prefill")
        if self.speculative_schedule not in ("fused", "split", "both"):
            raise ValueError("speculative_schedule must be 'fused', 'split', or 'both'")
        if type(self.packed_grammar_mask) is not bool:
            raise TypeError("packed_grammar_mask must be a boolean")
        if self.speculative_schedule != "fused" and not drafting:
            raise ValueError("--speculative-schedule requires positive learned draft depth")
        if self.packed_grammar_mask and self.speculative_schedule == "fused":
            raise ValueError("--packed-grammar-mask requires --speculative-schedule split or both")
        if self.dp_ep:
            if self.tiered_moe_offload.enabled:
                raise ValueError("tiered_moe_offload cannot accompany dp_ep")
            if self.tiered_moe_offload.extents_dir is not None:
                raise ValueError("tiered_moe_offload extents_dir cannot accompany dp_ep")
            if self.row_shard_prefill or self.row_shard_attention:
                raise ValueError("row_shard_prefill and row_shard_attention cannot accompany dp_ep")
            if self.vocabulary_parallel_sampling:
                raise ValueError("vocabulary_parallel_sampling cannot accompany dp_ep")
            if self.is_dfly2:
                raise ValueError("DeepSeek V4.1 DFly2 cannot accompany dp_ep")
            if self.parameters.multi_host or self.roce_ring or self.roce_chain:
                raise ValueError("--dp-ep requires single-host PCIe GPUs and does not support multi-host or RoCE placements")
            if self.lcm_shards is not None:
                raise ValueError("lcm_shards cannot accompany dp_ep")
            if self.sm103 is not None:
                raise ValueError("reference SM103 preparation does not support --dp-ep")
            if self.trellismx_sidecar_sha256 is not None or self.trellismx_source is not None:
                raise ValueError("TrellisMX sidecars cannot accompany dp_ep")
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if self.sm103 is not None and (not isinstance(self.sm103, SM103Config)
                or self.hosts is not None or self.kernel_cache is None):
            raise ValueError("SM103 preparation requires explicit placement and kernel cache on one local GPU")
        if self.sm103 is not None and self.expert_scale_compression is not None:
            raise ValueError("SM103 MegaMoE requires expanded native expert scales; CSF checkpoint loading remains lossless")
        if self.sm103 is not None:
            if self.prompt_logprobs:
                raise ValueError("reference SM103 preparation does not support --prompt-logprobs")
            if self.row_shard_prefill:
                raise ValueError("reference SM103 preparation does not support --row-shard-prefill")
            if self.packed_prefill:
                raise ValueError("reference SM103 preparation does not support --packed-prefill")
            if self.speculative_schedule != "fused":
                raise ValueError("reference SM103 preparation does not support --speculative-schedule")
            if self.vocabulary_parallel_sampling:
                raise ValueError("reference SM103 preparation does not support vocabulary-parallel sampling on one GPU")
            if self.is_dfly2:
                raise ValueError("reference SM103 preparation does not support --speculative-method dfly2")
            if self.steering_sidecar is not None:
                raise ValueError("reference SM103 preparation does not support --steering-sidecar")
            if self.draft_head_quantization not in (None, "nvfp4", "mxfp8"):
                raise ValueError("reference SM103 draft head quantization must be None, 'nvfp4', or 'mxfp8'")
            if self.markov_head_quantization not in (None, "fp8"):
                raise ValueError("reference SM103 Markov head quantization must be None or 'fp8'")
        if self.lcm_shards is not None:
            if type(self.lcm_shards) is not int or self.lcm_shards <= 0:
                raise ValueError("lcm_shards must be a positive integer")
            from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition

            if isinstance(self.devices, tuple) and len(self.devices) > 0:
                EmbeddingHeadPartition.resolve_lcm_shards(24, len(self.devices), self.lcm_shards)
        worlds = (
            (1,) if self.sm103 is not None
            else (
                self.parameters.dp_ep_world_sizes if self.dp_ep
                else (
                    (1, 2, 3, 4, 6) if self.tiered_moe_offload.enabled
                    else ((2, 3, 4, 6) if self.trellismx_sidecar_sha256 is not None else (3, 4, 6))
                )
            )
        )
        if (not isinstance(self.devices, tuple) or len(self.devices) not in worlds
                or len(set(placements)) != len(self.devices)
                or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                or any(type(d) is not int or d < 0 for d in self.devices)):
            raise ValueError(
                "DeepSeek V4.1 Flash preparation requires three, four, or six distinct GPUs, "
                "TP1/TP2 with --enable-offload, TP2 with TrellisMX sidecars, "
                "2/4/8 GPUs with --dp-ep, or explicit SM103 TP1 preparation"
            )
        if self.is_dfly2 and len(self.devices) < 2:
            raise ValueError("DeepSeek V4.1 DFly2 requires tensor parallelism with at least two GPUs")
        spans_hosts = self.hosts is not None and len(set(self.hosts)) > 1
        if self.dp_ep and spans_hosts:
            raise ValueError("--dp-ep requires single-host PCIe GPUs and does not support multi-host or RoCE placements")
        if self.dp_ep and self.ep_hetero_recv_tokens > len(self.devices) * EP_MAX_LOCAL_TOKENS:
            max_recv = len(self.devices) * EP_MAX_LOCAL_TOKENS
            raise ValueError(
                f"--ep-hetero-recv-tokens ({self.ep_hetero_recv_tokens})"
                f" exceeds world_size * {EP_MAX_LOCAL_TOKENS} ({max_recv})"
            )
        if self.dp_ep and not self.parameters._pcie_ep_all_to_all_available():
            raise ValueError(
                "--dp-ep requires b12x.comm.pcie.EpAllToAll support in the installed flashinfer package"
            )
        if len(self.devices) == 3 and not spans_hosts and (
            self.vocabulary_parallel_sampling or self.row_shard_prefill
        ):
            if not self.parameters._pcie_dcp_supports_tp3():
                raise ValueError(
                    "TP3 vocabulary-parallel sampling and row-sharded prefill require cross-host RoCE ranks"
                    " or TP3 support in b12x DcpAllToAll"
                )
        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("DeepSeek context must be 128-aligned in [128,1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64,context]")
        if (self.sm103 is not None and self.sm103.prefill_staging is not None
                and self.sm103.prefill_staging.min_rows > self.prefill_chunk_size):
            raise ValueError("prefill staging row threshold exceeds the prepared prefill capacity")
        if self.packed_prefill and not _has_terminal_prefill_op():
            raise ValueError(
                "--packed-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
            )
        request_capacity(self.max_active)
        if self.dp_ep_narrow_max_fleet_concurrency > 0:
            if self.dp_ep_narrow_max_fleet_concurrency > self.request_capacity:
                raise ValueError(
                    f"--dp-ep-narrow-max-fleet-concurrency ({self.dp_ep_narrow_max_fleet_concurrency})"
                    f" cannot exceed prepared request capacity ({self.request_capacity})"
                )
            if self.is_dfly2:
                raise ValueError("--dp-ep-narrow-max-fleet-concurrency does not support --speculative-method dfly2")
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("fixed verification width must belong to the prepared widths")
        if self.minimum_pages <= 0 or self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("page and snapshot budgets must be positive and headroom nonnegative")
        if self.kv_pages is not None and (type(self.kv_pages) is not int or self.kv_pages < self.minimum_pages):
            raise ValueError("kv_pages must cover the minimum page capacity")

    @property
    def request_capacity(self):
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self):
        alignment = row_shard_prefill_alignment(
            row_shard_prefill=self.row_shard_prefill,
            world_size=len(self.devices),
            stream_overlap=self.stream_overlap,
            supported_world_sizes=self.parameters.row_shard_prefill_world_sizes,
        )
        return aligned_prefill_capacities(self.prefill_chunk_size, alignment=alignment)

    @property
    def batch_capacities(self):
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def speculative_shapes(self):
        from ignition.components.capacity import speculative_shapes

        return tuple((batch, width) for batch, width in
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if width == 1) if self.dspark else ()

    @property
    def packed_speculative_shapes(self):
        if self.sm103 is not None:
            return tuple(sorted({(batch, tokens) for batch, _, tokens in self.packed_speculative_depth_shapes}))
        from ignition.components.capacity import packed_speculative_shapes

        return packed_speculative_shapes(self.max_active, max(self.speculative_widths),
            self.speculative_token_capacity, self.speculative_graph_budget) if self.draft_tokens else ()

    @property
    def packed_speculative_depth_shapes(self):
        return _packed_speculative_depth_shapes(self.max_active, self.speculative_widths,
            self.speculative_token_capacity, self.speculative_graph_budget) if self.draft_tokens else ()

    @property
    def decode_tokens(self):
        return max(
            self.request_capacity,
            max((tokens for _, tokens in self.packed_speculative_shapes), default=0),
        )

    @property
    def is_dfly2(self):
        return self.dspark and self.speculative_method == "dfly2"

    @property
    def draft_tokens(self):
        return max(self.speculative_widths) - 1 if self.dspark else 0

    @property
    def draft_block_size(self):
        return (self.draft_tokens + 1) if self.is_dfly2 else self.draft_tokens

    @property
    def all_reduce_tokens(self):
        return max(self.decode_tokens, self.request_capacity * self.draft_block_size,
                   *(capacity for capacity in self.prefill_capacities if capacity < 512))

    @property
    def pcie_all_reduce_tokens(self):
        # Cover [5 * decode_tokens, 5120] BF16 Engram reductions and any prefill
        # capacities that cannot satisfy DmaAllReduce native shard alignment (e.g.
        # 512 / 1024 on TP=3/6 where 5120 % world != 0) in one PCIe all-reduce.
        world = len(self.devices)
        fallback_prefill = [
            capacity
            for capacity in self.prefill_capacities
            if not _prefill_uses_dma(capacity, world, stream_overlap=self.stream_overlap)
        ]
        fallback_prefill.extend(
            packed
            for _, _, packed in self.packed_prefill_shapes
            if not _prefill_uses_dma(packed, world, stream_overlap=self.stream_overlap)
        )
        return max(self.all_reduce_tokens, 5 * self.decode_tokens, *fallback_prefill)

    @property
    def completion_token_capacity(self):
        return max(self.speculative_widths) if self.dspark else 1

    @property
    def narrow_sizing(self) -> NarrowCatalogSizing | None:
        if not self.dp_ep_narrow_enabled:
            return None
        return narrow_catalog_sizing(
            max_fleet_concurrency=self.dp_ep_narrow_max_fleet_concurrency,
            prefill_chunk=self.prefill_chunk_size,
            prefill_capacities=self.prefill_capacities,
            packed_prefill=self.packed_prefill,
            speculation=self.dspark,
            widths=self.speculative_widths,
            draft_tokens=self.draft_tokens,
            draft_block_size=self.draft_block_size,
            token_capacity=self.speculative_token_capacity,
            graph_budget=self.speculative_graph_budget,
        )

    @property
    def narrow_batch_capacities(self) -> tuple[int, ...]:
        sizing = self.narrow_sizing
        return () if sizing is None else tuple(reversed(sizing.batch_capacities))

    @property
    def narrow_max_batch(self) -> int:
        sizing = self.narrow_sizing
        return 0 if sizing is None else sizing.max_batch

    @property
    def narrow_prefill_capacities(self) -> tuple[int, ...]:
        sizing = self.narrow_sizing
        return () if sizing is None else sizing.prefill_capacities

    @property
    def narrow_packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        sizing = self.narrow_sizing
        return () if sizing is None else sizing.packed_prefill_shapes

    @property
    def narrow_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        sizing = self.narrow_sizing
        if sizing is None or not self.dspark:
            return ()
        return tuple((batch, 1) for batch in sizing.batch_capacities)

    @property
    def narrow_packed_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        sizing = self.narrow_sizing
        return () if sizing is None else sizing.packed_speculative_shapes

    @property
    def narrow_decode_tokens(self) -> int:
        sizing = self.narrow_sizing
        return 0 if sizing is None else sizing.decode_tokens

    @property
    def narrow_all_reduce_tokens(self) -> int:
        sizing = self.narrow_sizing
        return 0 if sizing is None else sizing.all_reduce_tokens

    @property
    def narrow_pcie_all_reduce_tokens(self) -> int:
        sizing = self.narrow_sizing
        return 0 if sizing is None else sizing.pcie_all_reduce_tokens


def _packed_proposal_depth(batch: int, packed_tokens: int, max_drafts: int) -> int:
    if batch < 1 or packed_tokens <= batch or max_drafts < 1:
        raise ValueError("packed proposal depth requires batch >= 1, packed_tokens > batch, and max_drafts >= 1")
    return min(max_drafts, packed_tokens - 1)


@dataclass(frozen=True)
class _SpeculativePackedSchedule:
    """Unified graph-emission plan for fused and/or split packed speculative catalogs."""

    emit_fused: bool
    emit_split: bool
    sorted_packed: tuple[tuple[int, int], ...]
    proposal_batches: tuple[int, ...]
    proposal_depths_by_batch: dict[int, tuple[int, ...]]

    @property
    def graph_count(self) -> int:
        if not self.sorted_packed:
            return 0
        count = 0
        if self.emit_fused:
            count += len(self.sorted_packed)
        if self.emit_split:
            count += len(self.proposal_batches) + len(self.sorted_packed)
        return count


def _plan_speculative_packed_schedule(
    packed_shapes: tuple[tuple[int, int], ...],
    schedule: str,
    *,
    draft_tokens: int = 0,
    is_dfly2: bool = False,
) -> _SpeculativePackedSchedule:
    """Resolve schedule flags, proposal depths, and exact graph count in one place."""
    if schedule not in ("fused", "split", "both"):
        raise ValueError("speculative_schedule must be 'fused', 'split', or 'both'")
    emit_fused = schedule in ("fused", "both")
    emit_split = schedule in ("split", "both")
    sorted_packed = tuple(sorted(packed_shapes, key=lambda shape: (shape[1], shape[0]), reverse=True))
    proposal_batches = tuple(sorted({batch for batch, _ in sorted_packed}, reverse=True))
    depths_by_batch: dict[int, tuple[int, ...]] = {}
    if draft_tokens > 0 and sorted_packed:
        for batch in proposal_batches:
            depth_set: set[int] = set()
            if emit_fused:
                if is_dfly2:
                    depth_set.add(draft_tokens)
                else:
                    depth_set.update(
                        _packed_proposal_depth(batch, packed_tokens, draft_tokens)
                        for b, packed_tokens in sorted_packed
                        if b == batch
                    )
            if emit_split:
                depth_set.add(draft_tokens)
            depths_by_batch[batch] = tuple(sorted(depth_set, reverse=True))
    return _SpeculativePackedSchedule(
        emit_fused=emit_fused,
        emit_split=emit_split,
        sorted_packed=sorted_packed,
        proposal_batches=proposal_batches,
        proposal_depths_by_batch=depths_by_batch,
    )


def _speculative_packed_graph_count(
    packed_shapes: tuple[tuple[int, int], ...],
    schedule: str,
) -> int:
    """Return the count of fused, proposal, and verification packed speculative graphs."""
    return _plan_speculative_packed_schedule(packed_shapes, schedule).graph_count


@dataclass
class _SharedSplitBuffers:
    """Shared host-visible and persistent bridge storage across one or both speculation catalogs."""

    confidence: object = None
    prefix_limits: torch.Tensor | None = None
    grammar_drafts: torch.Tensor | None = None
    grammar_mask: torch.Tensor | None = None
    storages: list = field(default_factory=list)
    host_resources: list = field(default_factory=list)

    @property
    def device_resources(self) -> list:
        resources = list(self.storages)
        if self.grammar_mask is not None:
            resources.append(self.grammar_mask)
        return resources

    @property
    def split_proposal_storage_bytes(self) -> int:
        """Deduplicated persistent device bytes across split storages (never double-counting aliased views)."""
        ranges_by_storage: dict[tuple, list[tuple[int, int]]] = {}
        fallback_total = 0
        for storage in self.storages:
            tensors = getattr(storage, "tensors", ())
            if not tensors:
                fallback_total += int(getattr(storage, "nbytes", 0))
                continue
            for tensor in tensors:
                if tensor.nbytes == 0:
                    continue
                untyped = tensor.untyped_storage()
                try:
                    ptr = untyped.data_ptr() if tensor.device.type != "meta" else 0
                except Exception:
                    ptr = 0
                key = (tensor.device, "ptr", ptr) if ptr else (tensor.device, "cdata", untyped._cdata)
                start = tensor.storage_offset() * tensor.element_size()
                ranges_by_storage.setdefault(key, []).append((start, start + tensor.nbytes))
        total = fallback_total
        for spans in ranges_by_storage.values():
            spans.sort()
            cur_start, cur_end = spans[0]
            for start, end in spans[1:]:
                if start <= cur_end:
                    if end > cur_end:
                        cur_end = end
                else:
                    total += cur_end - cur_start
                    cur_start, cur_end = start, end
            total += cur_end - cur_start
        return total

    @property
    def packed_grammar_mask_bytes(self) -> int:
        return 0 if self.grammar_mask is None else self.grammar_mask.nbytes


def _validate_shared_packed_grammar_buffers(
    grammar_drafts: torch.Tensor | None,
    grammar_mask: torch.Tensor | None,
    *,
    max_split_batch: int,
    draft_tokens: int,
    logical_width: int,
    mask_words: int,
) -> None:
    if (grammar_drafts is None) != (grammar_mask is None):
        raise ValueError("shared packed grammar drafts and mask buffers must be provided together")
    if grammar_drafts is None:
        return
    if (
        grammar_drafts.ndim != 2
        or grammar_drafts.shape[0] < max_split_batch
        or grammar_drafts.shape[1] != draft_tokens
        or grammar_drafts.dtype != torch.int32
        or not grammar_drafts.is_contiguous()
    ):
        raise ValueError("shared packed_grammar_drafts must be contiguous int32[max_batch, draft_tokens]")
    if (
        grammar_mask.ndim != 3
        or grammar_mask.shape[0] < max_split_batch
        or grammar_mask.shape[1] != logical_width
        or grammar_mask.shape[2] != mask_words
        or grammar_mask.dtype != torch.int32
        or not grammar_mask.is_contiguous()
    ):
        raise ValueError(
            "shared packed_grammar_mask must be contiguous int32[max_batch, width, mask_words]"
        )


def _allocate_shared_split_buffers(
    config,
    *,
    all_packed: tuple[tuple[int, int], ...],
    requests,
    host_allocate,
    buffers: dict,
    device,
    shared: _SharedSplitBuffers | None = None,
) -> _SharedSplitBuffers:
    """Allocate shared confidence, prefix-limit, and optional packed-grammar buffers once."""
    state = _SharedSplitBuffers() if shared is None else shared
    if not (config.draft_tokens and all_packed):
        return state
    slots = config.request_capacity
    if state.confidence is None:
        state.confidence = host_allocate("proposal_confidence", (2, slots, config.draft_tokens), torch.float32)
        buffers["proposal_confidence"] = state.confidence.device_view
    if state.prefix_limits is None:
        state.prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)
        buffers["speculative_prefix_limits"] = state.prefix_limits
    schedule = getattr(config, "speculative_schedule", "fused")
    if schedule in ("split", "both") and getattr(config, "packed_grammar_mask", False):
        max_split_batch = max(batch for batch, _ in all_packed)
        logical_width = max(config.speculative_widths)
        mask_words = requests.grammar_mask.shape[1]
        _validate_shared_packed_grammar_buffers(
            state.grammar_drafts,
            state.grammar_mask,
            max_split_batch=max_split_batch,
            draft_tokens=config.draft_tokens,
            logical_width=logical_width,
            mask_words=mask_words,
        )
        if state.grammar_drafts is None:
            drafts_handle = host_allocate("packed_grammar_drafts", (max_split_batch, config.draft_tokens), torch.int32)
            state.grammar_drafts = drafts_handle.device_view
            # Zero-initialize to deny all tokens until the runtime stages rows for each verification replay.
            state.grammar_mask = torch.zeros((max_split_batch, logical_width, mask_words), dtype=torch.int32, device=device)
            buffers.update(
                packed_grammar_drafts=state.grammar_drafts,
                packed_grammar_mask=state.grammar_mask,
            )
            state.host_resources.append(drafts_handle)
    return state


def _allocate_split_proposal_storage(
    storage_cls,
    max_batch: int,
    max_width: int,
    vocab_shard: int,
    *,
    device,
    mass_blocks: int | None = None,
    has_rotary_offsets: bool = False,
    probability_dtype: torch.dtype = torch.float32,
    scale_blocks: int | None = None,
    existing_storages=(),
):
    """Allocate split proposal storage, aliasing probabilities across serialized wide/narrow catalogs."""
    if probability_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("split proposal storage probabilities must be float32 or bfloat16")
    if scale_blocks is not None and (type(scale_blocks) is not int or scale_blocks < 1):
        raise ValueError("split proposal storage scale block count must be positive")
    if (probability_dtype == torch.bfloat16) != (scale_blocks is not None):
        raise ValueError("bfloat16 split proposal storage requires scale_blocks and vice versa")
    if scale_blocks is not None and mass_blocks is not None:
        raise ValueError("block-scaled split proposal storage cannot be combined with tile masses")
    depth = max_width - 1
    needed = max_batch * depth * vocab_shard
    needed_bytes = needed * probability_dtype.itemsize
    shared_probs = None
    aliased_owners = []
    for existing in existing_storages:
        probs = getattr(existing, "probabilities", None)
        if (
            isinstance(probs, torch.Tensor)
            and probs.device == torch.device(device)
            and probs.is_contiguous()
            and probs.nbytes >= needed_bytes
            and probs.data_ptr() % probability_dtype.itemsize == 0
        ):
            if probs.dtype == probability_dtype:
                shared_probs = probs.view(-1)[:needed].view(max_batch, depth, vocab_shard)
            else:
                shared_probs = (
                    probs.view(torch.uint8)
                    .reshape(-1)[:needed_bytes]
                    .view(probability_dtype)
                    .view(max_batch, depth, vocab_shard)
                )
            aliased_owners.append(existing)
            break
    shared_scales = None
    if scale_blocks is not None:
        needed_scales = max_batch * depth * scale_blocks
        for existing in existing_storages:
            scales = getattr(existing, "probability_block_scales", None)
            if (
                isinstance(scales, torch.Tensor)
                and scales.dtype == torch.float32
                and scales.device == torch.device(device)
                and scales.is_contiguous()
                and scales.numel() >= needed_scales
            ):
                shared_scales = scales.view(-1)[:needed_scales].view(max_batch, depth, scale_blocks)
                if not any(owner is existing for owner in aliased_owners):
                    aliased_owners.append(existing)
                break
    alloc_extra: dict = {}
    if probability_dtype != torch.float32 or scale_blocks is not None:
        alloc_extra["probability_dtype"] = probability_dtype
        alloc_extra["scale_blocks"] = scale_blocks
    if shared_probs is not None:
        alloc_extra["probabilities"] = shared_probs
    if shared_scales is not None:
        alloc_extra["probability_block_scales"] = shared_scales
    storage = storage_cls.allocate(
        max_batch,
        max_width,
        vocab_shard,
        device=device,
        mass_blocks=mass_blocks,
        has_rotary_offsets=has_rotary_offsets,
        **alloc_extra,
    )
    register_alias = getattr(storage, "register_alias", None)
    if callable(register_alias):
        for owner in aliased_owners:
            register_alias(owner)
    return storage
def _prepare_speculation_catalog(
    config,
    speculation,
    *,
    add,
    buffers,
    forward_inputs,
    host_allocate,
    device,
    name_prefix: str = "",
    speculative_shapes=None,
    packed_speculative_shapes=None,
    shared_buffers: _SharedSplitBuffers | None = None,
):
    if speculation is None:
        return None if shared_buffers is None else shared_buffers.confidence
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    schedule = getattr(config, "speculative_schedule", "fused")
    packed_grammar_mask = getattr(config, "packed_grammar_mask", False)
    raw_width1 = config.speculative_shapes if speculative_shapes is None else speculative_shapes
    raw_packed = config.packed_speculative_shapes if packed_speculative_shapes is None else packed_speculative_shapes
    plan = _plan_speculative_packed_schedule(
        tuple(raw_packed),
        schedule,
        draft_tokens=config.draft_tokens,
        is_dfly2=config.is_dfly2,
    )
    shared = _SharedSplitBuffers() if shared_buffers is None else shared_buffers
    if config.draft_tokens and plan.sorted_packed:
        if shared_buffers is None or shared.confidence is None or shared.prefix_limits is None:
            raise ValueError(
                "_prepare_speculation_catalog requires pre-allocated shared_buffers "
                "from _prepare_speculation_catalogs()"
            )
        if schedule in ("split", "both") and packed_grammar_mask:
            requests = getattr(speculation, "requests", None)
            _validate_shared_packed_grammar_buffers(
                shared.grammar_drafts,
                shared.grammar_mask,
                max_split_batch=max(batch for batch, _ in plan.sorted_packed),
                draft_tokens=config.draft_tokens,
                logical_width=max(config.speculative_widths),
                mask_words=requests.grammar_mask.shape[1],
            )
            if shared.grammar_drafts is None or shared.grammar_mask is None:
                raise ValueError(
                    "_prepare_speculation_catalog requires pre-allocated packed_grammar_drafts "
                    "and packed_grammar_mask from _prepare_speculation_catalogs()"
                )
    if config.draft_tokens and plan.sorted_packed:
        from ignition.components.capacity import proposal_shapes
        from hyperflare_recipes.components.packed_speculation import (
            PreparedPackedSpeculativeRound,
            PreparedSplitProposalRound,
            PreparedSplitVerifyRound,
            SplitProposalStorage,
        )

        packed_inputs = (
            *(field for field in forward_inputs if field != "query_lengths"),
            "speculative_prefix_limits",
        )
        packed_batches = set(plan.proposal_batches)
        proposals = {}
        if config.is_dfly2:
            for batch, depth in sorted(proposal_shapes(config.max_active, config.draft_tokens), reverse=True):
                if batch not in packed_batches:
                    continue
                if not plan.emit_fused and depth != config.draft_tokens:
                    continue
                name = f"{name_prefix}proposal{batch}x{depth + 1}"
                source = PreparedParallelDraftRound(speculation, batch, depth + 1, name,
                    proposal_only=True)
                source.prepare()
                proposals[(batch, depth)] = source
        else:
            for batch in plan.proposal_batches:
                depths = plan.proposal_depths_by_batch[batch]
                widest = depths[0]
                widest_name = f"{name_prefix}proposal{batch}x{widest + 1}"
                source = PreparedParallelDraftRound(speculation, batch, widest + 1, widest_name,
                    proposal_only=True)
                source.prepare()
                proposals[(batch, widest)] = source
                backbone = getattr(source, "draft", None)
                for eff_drafts in depths[1:]:
                    name = f"{name_prefix}proposal{batch}x{eff_drafts + 1}"
                    narrower = PreparedParallelDraftRound(speculation, batch, eff_drafts + 1, name,
                        proposal_only=True, draft_backbone=backbone)
                    narrower.prepare()
                    proposals[(batch, eff_drafts)] = narrower
    for batch, _ in reversed(raw_width1):
        name = f"{name_prefix}speculative{batch}x1"
        forward = PreparedParallelDraftRound(speculation, batch, 1, name)
        forward.prepare()
        add(name, forward, "speculative", batch, 1, forward_inputs, enabled=True)
    # Fused and unmasked split verification graphs sharing (batch, packed_tokens) reuse one target forward.
    fused_targets = {}
    if plan.emit_fused and config.draft_tokens and plan.sorted_packed:
        logical_width = max(config.speculative_widths)
        for batch, packed_tokens in plan.sorted_packed:
            eff_drafts = (
                config.draft_tokens
                if config.is_dfly2
                else _packed_proposal_depth(batch, packed_tokens, config.draft_tokens)
            )
            eff_width = eff_drafts + 1
            target_name = f"{name_prefix}verification{batch}x{eff_width}-tokens{packed_tokens}"
            target = PreparedParallelDraftRound(speculation, batch, eff_width, target_name,
                generate_proposals=False, target_token_capacity=packed_tokens,
                reported_verification_width=logical_width)
            target.prepare()
            fused_targets[(batch, packed_tokens)] = target
            name = f"{name_prefix}packed-speculative{batch}x{logical_width}-drafts{eff_drafts}-tokens{packed_tokens}"
            forward = PreparedPackedSpeculativeRound(
                proposals[(batch, eff_drafts)], target, shared.prefix_limits, shared.confidence.device_view,
                name=name,
            )
            add(name, forward, "speculative", batch, logical_width, packed_inputs,
                enabled=True, packed_tokens=packed_tokens, draft_tokens=eff_drafts)
    if plan.emit_split and config.draft_tokens and plan.sorted_packed:
        from hyperflare_recipes.components.paged_batch import RotaryBatch

        logical_width = max(config.speculative_widths)
        max_split_batch = plan.proposal_batches[0]
        sample_source = proposals[(max_split_batch, config.draft_tokens)]
        vocab_shard = sample_source.probability_shape[-1]
        prob_dtype = getattr(sample_source, "probability_dtype", torch.float32)
        scale_shape = getattr(sample_source, "probability_scale_shape", None)
        scale_blocks = None if scale_shape is None else scale_shape[-1]
        expected_block_scaled = getattr(speculation, "block_scaled_probabilities", None)
        if expected_block_scaled is not None:
            expected_prob_dtype = torch.bfloat16 if expected_block_scaled else torch.float32
            if prob_dtype != expected_prob_dtype or (scale_blocks is not None) != bool(expected_block_scaled):
                raise ValueError(
                    f"realized proposal probability contract ({prob_dtype}, scale_blocks={scale_blocks}) "
                    f"diverged from block_scaled_probabilities={expected_block_scaled}"
                )
        mass_blocks = (
            sample_source.draft_mass_shape[-1]
            if getattr(sample_source, "vocabulary_parallel", False)
            else None
        )
        has_rotary = isinstance(getattr(sample_source, "validator", None), RotaryBatch)
        split_storage = _allocate_split_proposal_storage(
            SplitProposalStorage,
            max_split_batch,
            logical_width,
            vocab_shard,
            device=device,
            mass_blocks=mass_blocks,
            has_rotary_offsets=has_rotary,
            probability_dtype=prob_dtype,
            scale_blocks=scale_blocks,
            existing_storages=shared.storages,
        )
        shared.storages.append(split_storage)
        grammar_drafts = shared.grammar_drafts if packed_grammar_mask else None
        grammar_mask = shared.grammar_mask if packed_grammar_mask else None
        verify_inputs = (*packed_inputs, "packed_grammar_mask") if packed_grammar_mask else packed_inputs
        for batch in plan.proposal_batches:
            prop_name = f"{name_prefix}packed-proposal{batch}x{logical_width}-drafts{config.draft_tokens}"
            prop_forward = PreparedSplitProposalRound(
                proposals[(batch, config.draft_tokens)],
                shared.prefix_limits,
                shared.confidence.device_view,
                split_storage,
                name=prop_name,
                packed_grammar_drafts=None if grammar_drafts is None else grammar_drafts[:batch],
            )
            add(prop_name, prop_forward, "speculative", batch, logical_width, packed_inputs,
                enabled=True, packed_tokens=batch, draft_tokens=config.draft_tokens,
                confidence_width=config.draft_tokens)
        for batch, packed_tokens in plan.sorted_packed:
            eff_drafts = (
                config.draft_tokens
                if config.is_dfly2
                else _packed_proposal_depth(batch, packed_tokens, config.draft_tokens)
            )
            eff_width = eff_drafts + 1
            if (grammar_mask is not None or not plan.emit_fused) and batch > 1:
                # Keep the full published SplitProposalStorage row stride on batched
                # split verifiers (all masked verifiers, and unmasked split-only verifiers
                # where no fused target is reused) so PreparedSplitVerifyRound's
                # .contiguous() stays zero-copy on SplitProposalStorage.probabilities/drafts.
                eff_width = logical_width
            target = fused_targets.get((batch, packed_tokens)) if grammar_mask is None else None
            if target is None:
                target_name = f"{name_prefix}split-verification{batch}x{eff_width}-tokens{packed_tokens}"
                target = PreparedParallelDraftRound(speculation, batch, eff_width, target_name,
                    generate_proposals=False, target_token_capacity=packed_tokens,
                    reported_verification_width=logical_width,
                    packed_grammar_mask=None if grammar_mask is None else grammar_mask[:batch])
                target.prepare()
            verify_name = f"{name_prefix}packed-verify{batch}x{logical_width}-drafts{config.draft_tokens}-tokens{packed_tokens}"
            verify_forward = PreparedSplitVerifyRound(
                target,
                shared.prefix_limits,
                split_storage,
                proposal_width=logical_width,
                name=verify_name,
            )
            add(verify_name, verify_forward, "speculative", batch, logical_width, verify_inputs,
                enabled=True, packed_tokens=packed_tokens, draft_tokens=config.draft_tokens,
                confidence_width=0)
    return shared.confidence


def _prepare_speculation_catalogs(
    config,
    speculation,
    narrow_speculation,
    *,
    add,
    buffers,
    requests,
    forward_inputs,
    host_allocate,
    device,
    shared_buffers: _SharedSplitBuffers | None = None,
):
    """Register wide and optional dual-catalog narrow speculation graphs sharing host-visible split buffers."""
    all_packed = (
        *(config.packed_speculative_shapes if speculation is not None else ()),
        *(config.narrow_packed_speculative_shapes if narrow_speculation is not None else ()),
    )
    shared = _allocate_shared_split_buffers(
        config,
        all_packed=all_packed,
        requests=requests,
        host_allocate=host_allocate,
        buffers=buffers,
        device=device,
        shared=shared_buffers,
    )
    confidence = _prepare_speculation_catalog(
        config,
        speculation,
        add=add,
        buffers=buffers,
        forward_inputs=forward_inputs,
        host_allocate=host_allocate,
        device=device,
        shared_buffers=shared,
    )
    if narrow_speculation is None:
        return confidence
    return _prepare_speculation_catalog(
        config,
        narrow_speculation,
        add=add,
        buffers=buffers,
        forward_inputs=forward_inputs,
        host_allocate=host_allocate,
        device=device,
        name_prefix="narrow-",
        speculative_shapes=config.narrow_speculative_shapes,
        packed_speculative_shapes=config.narrow_packed_speculative_shapes,
        shared_buffers=shared,
    )


def _prefill_uses_dma(capacity: int, world: int, *, stream_overlap: bool) -> bool:
    """Return whether a prefill capacity satisfies DmaAllReduce shard alignment."""
    if capacity < 512 or world <= 1:
        return False
    align = world * 8
    if (capacity * 5120) % align != 0:
        return False
    if stream_overlap and capacity >= 1024 and capacity % 2 == 0:
        if ((capacity // 2) * 5120) % align != 0:
            return False
    return True


def _peer_storage_owned_bytes(peer_storage) -> int:
    owned = getattr(peer_storage, "owned", None)
    return sum(owned.values()) if isinstance(owned, Mapping) else 0


def _prepare_narrow_resume_catalog(
    config, weights, requests, pool, inputs, completion, frame, sequence, *,
    runtime, vocabulary_runtime, coordinator, session, workspace, add, resume_inputs,
):
    """Construct cached-prefix resume graphs with the narrow TP vocabulary layout."""
    for capacity in config.narrow_batch_capacities:
        name = f"narrow-resume{capacity}"
        forward = PreparedResume(
            weights, requests, pool, inputs, completion, frame, sequence,
            rows=capacity, runtime=runtime, vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator, session=session, name=name,
            logits_dtype=torch.float32, workspace=workspace,
        )
        add(name, forward, "resume", capacity, 1, resume_inputs, enabled=True)


def _prefill_dma_tokens(config) -> int:
    """Compute the DmaAllReduce token capacity needed across all prepared prefill graphs.

    Non-row-sharded prefill graphs (capacity < 1024, prompt-logprobs scoring,
    non-overlapping streams, or capacities not divisible by 2 * world * 128)
    size the DMA buffer to 1.2x capacity (6144 / 5120) so Engram AllGather fits
    in one transfer. Eligible row-sharded capacities (>= 1024) transfer at most
    half-chunk [capacity // 2, 5120] per DMA call and chunk Engram via AllToAll.
    """
    def _full_tokens(cap: int) -> int:
        return ((cap * 6 + 4) // 5 + 63) // 64 * 64

    world = len(config.devices)
    dma_caps = tuple(
        cap
        for cap in config.prefill_capacities
        if _prefill_uses_dma(cap, world, stream_overlap=config.stream_overlap)
    )
    if not dma_caps:
        return _full_tokens(config.prefill_chunk_size)
    if (
        not config.row_shard_prefill
        or not config.stream_overlap
        or config.prompt_logprobs
        or world <= 1
    ):
        return _full_tokens(max(dma_caps))

    align = 2 * world * 128
    needed = 0
    for cap in dma_caps:
        if cap >= 1024 and cap % align == 0:
            needed = max(needed, cap // 2)
        else:
            needed = max(needed, _full_tokens(cap))
    for _, _, packed in getattr(config, "packed_prefill_shapes", ()):
        if _prefill_uses_dma(packed, world, stream_overlap=config.stream_overlap):
            needed = max(needed, _full_tokens(packed))
    return needed or _full_tokens(max(dma_caps))


def _collective_runtimes(config, group, device, *, coordinator, core_storage, verification_samples):
    """Share one RoCE channel across ordered graph collectives on separate hosts."""
    if len(config.devices) == 1 or config.dp_ep:
        return None, None, None, None, None
    tokens = max(config.prefill_chunk_size, config.decode_tokens, config.request_capacity * config.draft_block_size)
    sample_rows = max(verification_samples, config.request_capacity * config.draft_block_size)
    layouts = ()
    if config.dspark:
        from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        batch = max(config.batch_capacities)
        layouts = (SpeculativeAcceptance.broadcast_layout(batch, max(config.speculative_widths)),)
        if config.draft_tokens:
            layouts += (PreparedDraftBlockBroadcast.broadcast_layout(batch, config.draft_tokens),)
    if coordinator.spans_hosts:
        from hyperflare_recipes.components.collectives import packed_broadcast_layout

        # Vocabulary partitions and packed sampling results use the same serial gather channel.
        result_bytes = max((packed_broadcast_layout(layout.values())[1] for layout in layouts), default=0)
        _, local_vocab = TensorParallelShard(0, len(config.devices)).padded_partition(129280, alignment=64)
        context_gather_bytes = (
            max(128, config.decode_tokens, config.packed_prefill_max_tokens) * (5120 // len(config.devices)) * 2
            if config.dspark and 5120 % (len(config.devices) * 64) == 0 else 0
        )
        gather_bytes = max(sample_rows * local_vocab * 4,
                           context_gather_bytes,
                           (result_bytes + 15) // 16 * 16)
        decode_tokens = config.all_reduce_tokens
        runtime = create_roce_runtime(group, device, max_tokens=decode_tokens, pipe_tokens=tokens,
            hidden_size=5120, gather_bytes=gather_bytes, ring=config.roce_ring, ring_open=config.roce_chain, core_storage=core_storage)
        return runtime, runtime, runtime, runtime if layouts else None, runtime if config.dspark else None
    ipc = core_storage.peer_storage
    if config.tiered_moe_offload.enabled:
        # Helios rejects combining peer DMA copy nodes with AsyncTransfer channels.
        collective = create_all_reduce_runtime(
            group,
            device,
            max_tokens=max(config.pcie_all_reduce_tokens, config.prefill_chunk_size),
            hidden_size=5120,
            ipc=ipc,
        )
        prefill = None
    else:
        collective = create_all_reduce_runtime(group, device, max_tokens=config.pcie_all_reduce_tokens, hidden_size=5120, ipc=ipc)
        has_dma_prefill = any(
            _prefill_uses_dma(cap, len(config.devices), stream_overlap=config.stream_overlap)
            for cap in (
                *config.prefill_capacities,
                *(packed for _, _, packed in getattr(config, "packed_prefill_shapes", ())),
            )
        )
        if has_dma_prefill:
            dma_tokens = _prefill_dma_tokens(config)
            prefill = create_dma_all_reduce_runtime(group, device,
                max_tokens=dma_tokens, hidden_size=5120, ipc=ipc)
        else:
            prefill = None
    _, local_vocab = TensorParallelShard(0, len(config.devices)).padded_partition(129280, alignment=64)
    vocabulary = create_all_gather_runtime(group, device, max_rows=sample_rows,
        columns=local_vocab * len(config.devices) * 2, ipc=ipc)
    draft_vocabulary = (create_all_gather_runtime(group, device, max_rows=sample_rows,
        columns=local_vocab * len(config.devices), ipc=ipc) if (config.dspark and not config.is_dfly2) else None)
    result = create_result_broadcast_runtime(group, device, layouts=layouts, ipc=ipc) if layouts else None
    return collective, prefill, vocabulary, result, draft_vocabulary


class NarrowCollectiveRuntimes(NamedTuple):
    """Compact TP-Attention and sampling PCIe collectives for dual-mode ``narrow-*`` graphs."""

    collective: Any = None
    prefill: Any = None
    vocabulary: Any = None
    result: Any = None
    draft_vocabulary: Any = None
    context: Any = None
    sampling: Any = None
    logprob: Any = None

    def resources(self) -> tuple[Any, ...]:
        """Return runtimes in the retention order expected by ``PreparedModel.resources``."""
        return (
            self.collective,
            self.prefill,
            self.vocabulary,
            self.draft_vocabulary,
            self.result,
            self.sampling,
            self.logprob,
            self.context,
        )

    def close_resources(self) -> tuple[Any, ...]:
        """Return runtimes in the teardown order expected by ``PreparedModel.close_resources``."""
        return (
            self.sampling,
            self.logprob,
            self.result,
            self.prefill,
            self.context,
            self.vocabulary,
            self.draft_vocabulary,
            self.collective,
        )


def _narrow_collective_runtimes(
    config,
    group,
    device,
    *,
    coordinator,
    core_storage,
    verification_samples: int,
    max_prefill_samples: int = 1,
    max_packed_prefill_tokens: int = 0,
) -> NarrowCollectiveRuntimes:
    """Allocate compact TP-Attention + VP-sampling collectives for dual-mode ``narrow-*`` graphs."""
    if not config.dp_ep_narrow_enabled:
        return NarrowCollectiveRuntimes()
    world = len(config.devices)
    narrow_vp = config.narrow_vocabulary_parallel_sampling
    narrow_batch = config.narrow_max_batch
    layouts = ()
    if config.dspark and narrow_batch > 0:
        from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        layouts = (SpeculativeAcceptance.broadcast_layout(narrow_batch, max(config.speculative_widths)),)
        if config.draft_tokens:
            layouts += (PreparedDraftBlockBroadcast.broadcast_layout(narrow_batch, config.draft_tokens),)
    _, local_vocab = TensorParallelShard(0, world).padded_partition(129280, alignment=64)
    if coordinator is not None and coordinator.spans_hosts:
        raise ValueError("--dp-ep narrow collectives require single-host PCIe GPUs")
    sizing = config.narrow_sizing
    assert sizing is not None
    ipc = core_storage.peer_storage
    collective = create_all_reduce_runtime(
        group, device, max_tokens=sizing.pcie_all_reduce_tokens, hidden_size=5120, ipc=ipc
    )
    prefill = (
        create_dma_all_reduce_runtime(
            group, device, max_tokens=sizing.dma_prefill_max_tokens, hidden_size=5120, ipc=ipc
        )
        if sizing.dma_prefill_max_tokens > 0 else None
    )
    eff_verification_samples = max(verification_samples, sizing.verification_samples)
    eff_prefill_samples = max(max_prefill_samples, sizing.max_prefill_samples)
    eff_packed_prefill_tokens = max(max_packed_prefill_tokens, sizing.max_packed_prefill_tokens)
    sampling = logprob = None
    if narrow_vp:
        vocab_rows = max(sizing.vocab_rows_vp, eff_prefill_samples)
        vocabulary = create_all_gather_runtime(
            group, device, max_rows=vocab_rows,
            columns=local_vocab * world * 2, ipc=ipc,
        )
        draft_vocabulary = None
        sampling = create_all_gather_runtime(
            group, device, max_rows=eff_verification_samples,
            columns=64 * world, ipc=ipc,
        )
        logprob = create_all_gather_runtime(
            group, device, max_rows=eff_verification_samples,
            columns=512 * world, ipc=ipc,
        )
    else:
        sample_rows = max(sizing.sample_rows_non_vp, eff_verification_samples, eff_prefill_samples)
        vocabulary = create_all_gather_runtime(
            group, device, max_rows=sample_rows,
            columns=local_vocab * world * 2, ipc=ipc,
        )
        draft_vocabulary = (
            create_all_gather_runtime(
                group, device, max_rows=sample_rows,
                columns=local_vocab * world, ipc=ipc,
            )
            if config.dspark else None
        )
    result = create_result_broadcast_runtime(group, device, layouts=layouts, ipc=ipc) if layouts else None
    context = (
        create_all_gather_runtime(
            group, device,
            max_rows=max(sizing.context_rows, eff_packed_prefill_tokens),
            columns=5120, ipc=ipc,
        )
        if config.dspark and 5120 % (world * 64) == 0 else None
    )
    return NarrowCollectiveRuntimes(
        collective=collective,
        prefill=prefill,
        vocabulary=vocabulary,
        result=result,
        draft_vocabulary=draft_vocabulary,
        context=context,
        sampling=sampling,
        logprob=logprob,
    )


def _release_dynamic_regions(core_storage, unbacked_dynamic):
    """Unmap VMM backing for dynamic KV/state regions while preserving their virtual reservations."""
    for region in core_storage.dynamic_regions:
        if region.nbytes <= 0:
            continue
        unbacked_dynamic.append((region, region.nbytes))
        while region.mappings:
            addr, sz = region.mappings[-1]
            region.cuda.call("cuMemUnmap", ctypes.c_uint64(addr), ctypes.c_size_t(sz))
            region.mappings.pop()
            region.nbytes -= sz


def _restore_dynamic_regions(unbacked_dynamic):
    """Restore VMM backing for previously unmapped dynamic KV/state regions."""
    while unbacked_dynamic:
        region, saved_nbytes = unbacked_dynamic[-1]
        region.grow(saved_nbytes)
        unbacked_dynamic.pop()


def _bind_reference_draft_heads(model, config):
    if model.draft is None or (config.draft_head_quantization is None and config.markov_head_quantization is None):
        return
    if model.draft_head is not None or model.target_head is not None or model.markov_head is not None:
        return
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

    draft_head = target_head = None
    if config.draft_head_quantization == "nvfp4":
        draft_head = nvfp4_draft_head(model.lm_head.weight)
    elif config.draft_head_quantization == "mxfp8":
        draft_head = mxfp8_draft_head(model.lm_head.weight)
        target_head = draft_head
    markov_head = (fp8_markov_head(model.draft.markov_w2.weight)
                   if config.markov_head_quantization == "fp8" else None)
    model.bind_draft_heads(draft_head=draft_head, target_head=target_head, markov_head=markov_head)


def _prepare_reference_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    import gc
    from deepinfer.model_executor.execution_settings import ExecutionSettings
    from deepinfer.model_executor.parallel_utils.parallel_state import LocalProcessGroup, PG
    from ignition.preparation.persistent import allocated_tensor_bytes
    from .config import ModelConfig
    from .reference_checkpoint import ReferenceCheckpoint
    from .reference_engram import ReferenceEngramDelivery
    from .reference_model import (
        ReferenceExpertPreparation, ReferenceModel, reference_yoco_keep_tokens,
    )
    from .reference_parameters import ReferenceParameters

    if core_storage is None:
        raise ValueError("DeepSeek preparation requires core storage")
    if rank != 0 or group is not None or len(config.devices) != 1:
        raise ValueError("reference SM103 preparation requires one local GPU rank")
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise ValueError("reference SM103 preparation requires an SM103 GPU")
    if torch.distributed.is_initialized():
        raise ValueError("reference SM103 preparation requires single-device process geometry")
    if PG.world is None:
        PG.initialize_local()
    if not isinstance(PG.world, LocalProcessGroup):
        raise ValueError("reference SM103 preparation requires LocalProcessGroup")

    with phase(progress, "Inspect checkpoint"):
        checkpoint = ReferenceCheckpoint(snapshot)
        metadata_path = checkpoint.source.metadata_path
        model_config = ModelConfig.load(metadata_path)
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(metadata_path, config.context, recipe="DeepSeek V4.1")
    dspark_loaded = config.dspark and config.draft_tokens > 0
    config.sm103.validate_model(model_config, dspark=dspark_loaded)
    modes = serving_modes(config.dspark, config.mtp_only)
    verification_width = max(config.speculative_widths) if dspark_loaded else 1
    yoco_keep_tokens = reference_yoco_keep_tokens(
        model_config.decoder_start if model_config.decoder_start is not None else model_config.layers,
        model_config.layers, model_config.text["sliding_window"], verification_width,
        config.prefill_chunk_size)
    target_row_set = set(config.prefill_capacities)
    if yoco_keep_tokens is not None:
        target_row_set.add(yoco_keep_tokens)
    if False in modes:
        target_row_set.update(config.batch_capacities)
    if True in modes:
        target_row_set.update(batch for batch, _ in config.speculative_shapes)
        target_row_set.update(tokens for _, _, tokens in config.packed_speculative_depth_shapes)
    target_rows = tuple(sorted(target_row_set))
    draft_rows = tuple(sorted({batch * (width - 1) for batch, width, _ in config.packed_speculative_depth_shapes}))

    identity = hashlib.sha256(json.dumps({"config": json.loads((metadata_path / "config.json").read_text()),
        "headers": [s.header_sha256 for s in checkpoint.source.shards], "world_size": 1,
        "contract": "deepseek41.reference-sm103.v2",
        "sm103": config.sm103.to_dict()}, sort_keys=True).encode()).hexdigest()
    session = RecordedPreparationSession(
        compile_workers=config.compile_workers, autotune_effort=config.autotune_effort,
        tuning_replica=config.tuning_replica, native_dense_activations=config.native_dense_activations,
        lock_gpu_clocks=config.lock_gpu_clocks, device=device, checkpoint=identity,
        workload_schema="deepseek41-reference-sm103", numerical_policy="reference-checkpoint",
        coordinator=None, headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
    session.__enter__()

    before_weights = allocated_tensor_bytes(device)
    with phase(progress, "Load reference model and tiered experts"):
        compute_sm_count = 0
        if config.sm103.dynamic_mover is not None:
            import deep_gemm
            from hyperflare_recipes.components.sm103_expert_mover import query_green_context_compute_sms

            _, compute_sm_count = query_green_context_compute_sms(
                device.index, config.sm103.dynamic_mover.worker_sm_count
            )
            deep_gemm.set_num_sms(compute_sm_count)
        with core_storage.transient(allow_pinned=True):
            parameters = ReferenceParameters(checkpoint)
            parameters.load_ordinary(device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        delivery = ReferenceEngramDelivery.from_checkpoint(checkpoint, parameters.config.gpt,
            capacity=max(config.prefill_chunk_size, config.decode_tokens),
            sequence=sequence, frame=frame, host_allocator=core_storage.host_allocate)
        verification_samples = (config.request_capacity * max(config.speculative_widths)
                                if config.packed_verification else config.decode_tokens)
        execution = ExecutionSettings(draft_tokens=config.draft_tokens, batch_invariant=False,
            yoco_prefill_truncation="compact" if yoco_keep_tokens is not None else "off",
            index_memory_limit=max(256 << 20, config.context * 1024),
            sampler_topk=0, confidence_temperature=1.)
        model = ReferenceModel(parameters, None, delivery, execution=execution,
            context=config.context, request_capacity=config.request_capacity,
            prefill_tokens=config.prefill_chunk_size, verification_tokens=verification_samples,
            yoco_keep_tokens=yoco_keep_tokens)
        del parameters
        gc.collect()
        release_unused()
        with core_storage.transient():
            _bind_reference_draft_heads(model, config)
            if config.sm103.host_embed_tokens:
                from .reference_model import relocate_embed_tokens_to_host

                relocate_embed_tokens_to_host(model, core_storage)
        gc.collect()
        release_unused()
        torch.cuda.empty_cache()
        with core_storage.transient(allow_pinned=True):
            experts = ReferenceExpertPreparation.load(checkpoint, dict(config.sm103.placements),
                target_rows=target_rows, draft_rows=draft_rows, storage=core_storage,
                kernel_cache=config.kernel_cache, session=session,
                host_lane_clusters=config.sm103.host_lane_clusters, dspark=dspark_loaded,
                dynamic_mover=config.sm103.dynamic_mover, compute_sm_count=compute_sm_count,
                inline_csf=config.sm103.inline_csf)
            model.attach_experts(experts)
        gc.collect()
        release_unused()
        torch.cuda.empty_cache()
    weights_bytes = max(0, allocated_tensor_bytes(device) - before_weights)

    if progress is not None:
        progress(f"Resident reference tensors: {weights_bytes / (1 << 30):.3f} GiB")
    tier_bytes = config.sm103.expert_bytes(model_config, dspark=dspark_loaded)
    return _assemble_reference_prepared_model(model, config=config, metadata_path=metadata_path,
        snapshot_name=snapshot.name, identity=identity, session=session, core_storage=core_storage,
        sequence=sequence, frame=frame, weights_bytes=weights_bytes, tier_bytes=tier_bytes,
        has_vision=model_config.vision is not None, progress=progress,
        compute_sm_count=compute_sm_count)


def _assemble_reference_prepared_model(model, *, config, metadata_path, snapshot_name, identity,
                                       session, core_storage, sequence, frame, weights_bytes,
                                       tier_bytes, has_vision=True, progress=None,
                                       compute_sm_count=0):
    import inspect
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from ignition.preparation.compilation import _OPTIONS as _COMPILE_OPTIONS
    from ignition.preparation.tensor_metadata import record_numeric_tensor
    from .reference_cache import ReferenceCacheLayout, ReferenceCacheStorage, ReferenceCacheTransaction
    from .reference_engram import ReferenceEngramHistory
    from .reference_generation import ReferenceGeneration, ReferencePrefill
    from .reference_model import _restore_reference_process_globals, declare_reference_weights
    from .reference_resume import ReferenceResume
    from .reference_speculation import ReferenceSpeculation
    from .reference_vision import ReferenceVision

    device = torch.device("cuda", config.devices[0])
    shard = TensorParallelShard(0, 1)
    experts, delivery = model.experts, model.delivery
    if compute_sm_count == 0 and experts.mover is not None:
        from hyperflare_recipes.components.sm103_expert_mover import query_green_context_compute_sms

        _, compute_sm_count = query_green_context_compute_sms(
            device.index, experts.mover.worker_sm_count
        )
    dspark_loaded = config.dspark and config.draft_tokens > 0
    modes = serving_modes(config.dspark, config.mtp_only)

    with core_storage.transient():
        _bind_reference_draft_heads(model, config)
    from hyperflare_recipes.components.sm103_projection import LOW_LATENCY_FP8_MAX_ROWS

    target_small_rows = sorted({
        *(r for r in config.batch_capacities if r <= LOW_LATENCY_FP8_MAX_ROWS),
        *(b for b, _ in config.speculative_shapes if b <= LOW_LATENCY_FP8_MAX_ROWS),
        *(t for _, _, t in config.packed_speculative_depth_shapes if t <= LOW_LATENCY_FP8_MAX_ROWS),
    })
    draft_small_rows = sorted({
        b * (w - 1) for b, w, _ in config.packed_speculative_depth_shapes
        if 1 <= b * (w - 1) <= LOW_LATENCY_FP8_MAX_ROWS
    })
    _restore_reference_process_globals(compute_sm_count)
    model.bind_low_latency_fp8_projections(
        target_rows=target_small_rows, draft_rows=draft_small_rows,
        session=session, kernel_cache=config.kernel_cache)
    sm103_decode_resources = model.bind_sm103_decode_optimizations(
        target_rows=target_small_rows, draft_rows=draft_small_rows,
        kernel_cache=config.kernel_cache, session=session,
        stream_overlap=config.stream_overlap, compute_sm_count=compute_sm_count)
    with phase(progress, "Allocate reference model state"):
        verification_width = max(config.speculative_widths) if dspark_loaded else 1
        geometry = ReferenceCacheLayout.from_config(model.cfg, verification_width=verification_width,
            page_tokens=PAGE_TOKENS, dspark=dspark_loaded)
        snapshots = geometry.continuation.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        execution_rows = slots
        state_rows = snapshots + execution_rows
        pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = sum(shape[0] for _, shape in geometry.pages)
        total_memory = virtual_device_memory(device, None, tuning_replica=config.tuning_replica)
        max_row_bytes = min(total_memory, 64 << 30)
        max_page_bytes = min(total_memory, 160 << 30)
        pool = ReferenceCacheStorage.allocate(geometry, state_rows + 1, pages, device,
            storage=core_storage,
            maximum_pages=max(pages, max_page_bytes // bytes_per_page),
            maximum_rows=max(state_rows + 1, max_row_bytes // geometry.continuation.row_bytes),
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots))
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        history = ReferenceEngramHistory.from_config(pool.reserved_region("engram_history"), model.cfg)
        requests = DeviceRequestState.allocate(device, vocab_size=model.cfg.vocab_size, capacity=slots)
        inputs = BatchInputs.allocate(max(config.prefill_chunk_size, slots), blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=model.cfg.vocab_size, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)

        vision_state = vision_inputs = vision_prefill = feature_pool = None
        if has_vision and config.image_concurrency:
            tuner = model.vision_language_tuner
            vision_weights = {name: getattr(tuner.params, name)
                              for name in ("image_start", "image_end", "image_newline")}
            vision_inputs = VisionInputs.allocate(device, patches=max(PATCH_CAPACITIES))
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            feature_pool = core_storage.scratch_pool()
            with feature_pool:
                feature_arena = torch.zeros((config.image_concurrency, 4096,
                    vision_weights["image_start"].numel()), dtype=torch.bfloat16, device=device)
            vision_state = VisionState(vision_weights, inputs, vision_prefill, requests, features=4096,
                token_base=model.cfg.vocab_size,
                sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1, image_slots=config.image_concurrency, arena=feature_arena)

        buffers = dict(inputs.buffers(), **delivery.buffers(), **commands.buffers(), **{
            name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

        expert_stagers = {}
        staging = None if config.sm103 is None else config.sm103.prefill_staging
        if staging is not None:
            from hyperflare_recipes.components.megamoe_staging import PreparedExpertStage

            streams = ([torch.cuda.Stream(device=device, priority=-1) for _ in range(2)]
                       if config.stream_overlap else [None, None])
            placements = dict(config.sm103.placements)
            stage_limit = (model.model.yoco_boundary_layer_idx
                           if model.yoco_keep_tokens is not None and model.yoco_keep_tokens < staging.min_rows
                           else len(model.model.layers))
            mover_layer_indices = (
                {tier: idx for idx, (tier, _) in enumerate(experts.mover.layers)}
                if experts.mover is not None else {}
            )
            for index in range(stage_limit):
                expert = experts.weights[f"layers.{index}.ffn"]
                placement = placements[f"layers.{index}.ffn"]
                host_experts = placement.host
                is_indir = bool(expert.host_tier is not None and getattr(expert.host_tier, "indirection", False))
                cold_budget = (placement.experts - len(placement.hbm)) if is_indir else (
                    0 if expert.host_tier is None else expert.host_tier.rows
                )
                if expert.host_tier is not None and cold_budget >= staging.min_cold_experts:
                    worker_mover = None
                    mover_layer_idx = None
                    if is_indir:
                        stage_map = expert.host_tier.live_slot_map
                        stage_ids = range(expert.host_tier.rows)
                        max_cold_rows = cold_budget
                        if expert.host_tier in mover_layer_indices:
                            worker_mover = experts.mover
                            mover_layer_idx = mover_layer_indices[expert.host_tier]
                    else:
                        stage_map = expert.expert_map
                        stage_ids = host_experts
                        max_cold_rows = None
                    expert_stagers[index] = PreparedExpertStage(
                        expert.host_tier, streams[len(expert_stagers) % 2],
                        stage_map, stage_ids, session=session, workspace=arena,
                        name=f"prefill-stage-{index}", min_cold=staging.min_cold_experts,
                        worker_mover=worker_mover, layer_idx=mover_layer_idx,
                        max_cold_rows=max_cold_rows)
            if not expert_stagers:
                raise ValueError("prefill staging requires eligible target host experts")
        model.bind_prefill_staging(expert_stagers, min_rows=1024 if staging is None else staging.min_rows)

    from ignition.preparation import runtime_core_pb2 as _pb2

    reference_terminal_window = 256
    has_terminal_prefill = (
        hasattr(_pb2, "TERMINAL_PREFILL")
        and model.yoco_keep_tokens is not None
        and config.prefill_chunk_size > reference_terminal_window
    )
    terminal_prefill_count = (
        sum(1 for capacity in config.prefill_capacities if capacity > reference_terminal_window)
        if has_terminal_prefill else 0
    )
    forwards, signatures = {}, {}
    count = (len(modes) * (len(config.prefill_capacities) + terminal_prefill_count + 4 * len(config.batch_capacities))
             + len(config.speculative_shapes) + len(config.packed_speculative_depth_shapes)
             + (len(config.batch_capacities) if False in modes else 0)
             + (len(PATCH_CAPACITIES) if vision_state is not None else 0))
    catalog_bytes = {}
    catalog_previous = torch.cuda.memory_allocated(device)
    confidence = rng = proposal_generation = proposal_offset = None
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None):
            nonlocal catalog_previous
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields),
                speculation_enabled=enabled, packed_token_capacity=packed_tokens,
                draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0)
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, None):
                for capacity in capacities:
                    variants = (
                        (("prefill", False), ("terminal_prefill", True))
                        if has_terminal_prefill and kind == "prefill" and capacity > reference_terminal_window
                        else ((kind, True),)
                    )
                    for graph_kind, terminal in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        batch_op = PreparedBatch(inputs, requests, Metadata.allocate(capacity, rows, blocks, device),
                            mode=mode, shard=shard, pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=vision_state.validate_prefill
                                if vision_state is not None and mode == "prefill" else None)
                        if terminal:
                            forward = ReferenceGeneration(model, batch_op, history, completion, frame, sequence,
                                session=session, vision=vision_state if mode == "prefill" else None,
                                speculation_enabled=enabled, workspace=arena, name=name)
                        else:
                            forward = ReferencePrefill(model, batch_op, history, completion, frame, sequence,
                                vision=vision_state)
                        fields = ((*forward_inputs, "vision_token_indices", "vision_feature_slot")
                                  if mode == "prefill" and vision_state is not None else forward_inputs)
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)

        if config.dspark:
            rng = SpeculativeRngState.allocate(device, capacity=slots)
            proposal_generation = torch.zeros(slots, dtype=torch.int64, device=device)
            proposal_offset = torch.zeros(slots, dtype=torch.int64, device=device)
            for tensor in (rng.generation, rng.target_offset, proposal_generation, proposal_offset):
                record_numeric_tensor(tensor)
            shared_transaction = ReferenceCacheTransaction(pool) if config.draft_tokens else None
            if config.draft_tokens:
                confidence = core_storage.host_allocate(
                    "proposal_confidence", (2, slots, config.draft_tokens), torch.float32)
                confidence.host_view.zero_()
                buffers["proposal_confidence"] = confidence.device_view
                prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)
                buffers["speculative_prefix_limits"] = prefix_limits
                packed_inputs = tuple(field for field in forward_inputs if field != "query_lengths")
                packed_inputs += ("speculative_prefix_limits",)
            for batch, _ in reversed(config.speculative_shapes):
                name = f"speculative{batch}x1"
                batch_op = PreparedBatch(inputs, requests, Metadata.allocate(batch, batch, blocks, device),
                    mode="decode", shard=shard, pool=pool, verification_width=1)
                forward = ReferenceSpeculation(model, batch_op, history, completion, frame, sequence,
                    rng=rng, proposal_generation=proposal_generation, proposal_offset=proposal_offset,
                    session=session, workspace=arena)
                add(name, forward, "speculative", batch, 1, forward_inputs, enabled=True)
            for batch, logical_width, packed_tokens in sorted(config.packed_speculative_depth_shapes,
                    key=lambda shape: (shape[2], shape[0], shape[1]), reverse=True):
                depth = logical_width - 1
                name = f"packed-speculative{batch}x{logical_width}-drafts{depth}-tokens{packed_tokens}"
                batch_op = PreparedBatch(inputs, requests, Metadata.allocate(batch, batch, blocks, device),
                    mode="decode", shard=shard, pool=pool, verification_width=logical_width)
                forward = ReferenceSpeculation(model, batch_op, history, completion, frame, sequence,
                    rng=rng, proposal_generation=proposal_generation, proposal_offset=proposal_offset,
                    session=session, prefix_limits=prefix_limits, confidence_output=confidence.device_view,
                    target_token_capacity=packed_tokens, transaction=shared_transaction, workspace=arena)
                add(name, forward, "speculative", batch, logical_width, packed_inputs,
                    enabled=True, packed_tokens=packed_tokens, draft_tokens=depth)

        if vision_state is not None:
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                encoder = ReferenceVision(
                    model.vision_language_tuner, vision_inputs, capacity=capacity, compute_sm_count=compute_sm_count
                )
                add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        draft_excluded = (tuple(f"layer{model.cfg.num_hidden_layers + i}.window"
                                for i in range(len(model.draft.layers)))
                          if model.draft is not None else ())
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = ReferenceResume(model, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, session=session, speculation_enabled=enabled, workspace=arena, name=name)
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=None, coordinator=None, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled,
                        excluded_regions=() if enabled else draft_excluded)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)

    release_unused()
    torch.cuda.empty_cache()
    if progress is not None:
        msg = (f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB allocated, "
               f"{torch.cuda.memory_reserved(device) >> 20} MiB reserved, "
               f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
        progress(msg)
        progress(f"Graph operand allocation by operation: {catalog_bytes}")

    unbacked_dynamic = []

    def release_dynamic_regions():
        # Dynamic KV and state regions are unbacked while CompilePool workers run because
        # materialize() restores them before warmup and CUDA graph capture.
        if not config.compile_decoder:
            return
        torch.cuda.synchronize(device)
        _release_dynamic_regions(core_storage, unbacked_dynamic)

    def restore_dynamic_regions():
        _restore_dynamic_regions(unbacked_dynamic)

    def materialize():
        restore_dynamic_regions()
        if feature_pool is not None:
            feature_pool.materialize()
        pool.clear_for_preparation()

    if feature_pool is not None:
        feature_pool.release_backing()
    try:
        with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
        arena.release_preparation()
        release_unused()
        # Prefill cold-expert staging forks large staging planes onto auxiliary
        # streams; disabling Inductor peak-memory reordering keeps the fork ahead
        # of smaller main-stream work while retaining storage reuse.
        compile_options = ({**_COMPILE_OPTIONS, "reorder_for_peak_memory": False}
                           if expert_stagers else None)
        # DeepGEMM lazily allocates per-stream barrier/workspace tensors on first use and
        # asserts CaptureStatus::None. Because capture_forwards warms on a separate stream,
        # seed the capture stream once here in persistent storage before graph capture.
        import deep_gemm as _dg
        _h = int(model.cfg.hidden_size)
        _hc = int(getattr(model.cfg, "hc_mult", 4))
        _e = 64
        _k = 1
        with core_storage.transient(allow_pinned=True):
            _x = torch.zeros((1, _h), dtype=torch.bfloat16, device=device)
            _res = torch.zeros((1, _hc, _h), dtype=torch.bfloat16, device=device)
            _pm = torch.zeros((1, _hc, 1), dtype=torch.float32, device=device)
            _cm = torch.zeros((1, _hc, _hc), dtype=torch.float32, device=device)
            _fn = torch.zeros((_hc * (_hc + 2), _hc * _h), dtype=torch.float32, device=device)
            _ms = torch.zeros((3,), dtype=torch.float32, device=device)
            _mb = torch.zeros((_hc * (_hc + 2),), dtype=torch.float32, device=device)
            _nw = torch.ones((_h,), dtype=torch.bfloat16, device=device)
            _nres = torch.empty_like(_res)
            _npm = torch.empty_like(_pm)
            _ncm = torch.empty_like(_cm)
            _y = torch.empty_like(_x)
            _gw = torch.zeros((_e, _h), dtype=torch.bfloat16, device=device)
            _gids = torch.empty((1, _k), dtype=torch.int64, device=device)
            _gprob = torch.empty((1, _k), dtype=torch.float32, device=device)
            _ks = torch.zeros((1,), dtype=torch.int32, device=device)
            _ke = torch.zeros((1,), dtype=torch.int32, device=device)
            _sblk = torch.zeros((1, 4), dtype=torch.int32, device=device)
            _cb = torch.zeros((32, _h), dtype=torch.bfloat16, device=device)
            _cd = torch.empty((1, 32), dtype=torch.bfloat16, device=device)
        from ignition.preparation.capture import _seed_warmup_workspaces, _warmup_pools, _warmup_stream

        warm_stream = _warmup_stream(device)
        _seed_warmup_workspaces(warm_stream, device)
        warm_pool = _warmup_pools[torch.cuda.current_device() if device.index is None else device.index]
        mhc_streams = tuple(
            s for s in (stream, getattr(model, "_sm103_aux_stream", None)) if s is not None
        )
        cublaslt_streams = tuple(
            s for s in (getattr(model, "_sm103_aux_kv_stream", None),) if s is not None
        )
        for _seed_stream in (*mhc_streams, warm_stream):
            pool_ctx = (
                torch.cuda.use_mem_pool(warm_pool, device=device)
                if _seed_stream is warm_stream
                else contextlib.nullcontext()
            )
            with pool_ctx, torch.cuda.stream(_seed_stream):
                if hasattr(_dg, "mega_mhc"):
                    _dg.mega_mhc(
                        _x, _res, None, _pm, _cm,
                        fn=_fn, mix_scales=_ms, mix_bases=_mb, hc_mult=_hc,
                        hc_norm_eps=1e-20, hc_pre_eps=1e-6, hc_post_scale=2.0,
                        sinkhorn_eps=1e-6, num_sinkhorn_iters=20,
                        rmsnorm_weight=_nw, rmsnorm_eps=1e-20, rmsnorm_scale=1.0,
                        new_residual=_nres, new_prev_mix=None, new_post_mix=_npm,
                        new_comb_res_mix=_ncm, y_bf16=_y,
                    )
                if _seed_stream in (stream, warm_stream):
                    if hasattr(_dg, "bf16_mega_gate"):
                        _dg.bf16_mega_gate(
                            _x, _gw, num_topk=_k, use_shared_as_routed=False,
                            num_shared_experts=0, routed_scaling_factor=1.0,
                            ep_rank=0, scoring_func="sqrtsoftplus", out=(_gids, _gprob),
                        )
                    if hasattr(_dg, "get_sparse_mqa_logits_metadata"):
                        _dg.get_sparse_mqa_logits_metadata(
                            _ks, _ke, 0, _sblk, torch.float8_e4m3fn, 16,
                        )
            _seed_stream.synchronize()
        for _seed_stream in cublaslt_streams:
            with torch.cuda.stream(_seed_stream):
                if hasattr(_dg, "cublaslt_gemm_nt"):
                    _dg.cublaslt_gemm_nt(_x, _cb, _cd)
            _seed_stream.synchronize()
        del (_x, _res, _pm, _cm, _fn, _ms, _mb, _nw, _nres, _npm, _ncm, _y,
             _gw, _gids, _gprob, _ks, _ke, _sblk, _cb, _cd)
        torch.cuda.empty_cache()
        release_dynamic_regions()
        capture_kwargs = {}
        if "compile_options" in inspect.signature(capture_forwards).parameters:
            capture_kwargs["compile_options"] = compile_options
        graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device, stream=stream,
            pool=graph_pool, collective=None, coordinator=None, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=materialize, warmup_storage=core_storage,
            compile_kinds=("prefill", "terminal_prefill", "decode", "resume", "speculative", "vision"),
            **capture_kwargs)
        persistent_worker = None
        if experts.mover is not None:
            persistent_worker = experts.mover.capture_worker_graph(
                name="sm103_expert_mover", retain_graphs=config.retain_graphs, stream=stream
            )
            buffers[experts.mover.control_buffer_name] = experts.mover.control_region.device_view
    finally:
        restore_dynamic_regions()
        if feature_pool is not None:
            feature_pool.materialize()
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    for stager in expert_stagers.values():
        stager.decision.zero_()
    if experts.mover is not None:
        experts.mover.reset_runtime_state()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    free, total = torch.cuda.mem_get_info(device)
    assets = {"tokenizer": verified_file_asset(metadata_path / "tokenizer.json")}
    buffers["request_pending_token"] = requests.pending_token
    server_config = {"identity": identity, "model_id": snapshot_name,
        "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(metadata_path, eos_token_ids=[1], prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_spec=DEEPSEEK41_IMAGE_SPEC if vision_state is not None else None),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool,
            image_slots=config.image_concurrency if vision_state is not None else 0,
            page_tokens=PAGE_TOKENS, draft_lag=0 if config.dspark else None, rows=1,
            embedding_tables=range(delivery.num_tables))}
    staging_estimate = 0
    if config.sm103 is not None and config.sm103.prefill_staging is not None:
        from types import SimpleNamespace
        geom = experts.weights["layers.0.ffn"].workspace.geometry
        staging_model = SimpleNamespace(
            text={"hidden_size": geom.hidden, "moe_intermediate_size": geom.intermediate}
        )
        staging_estimate = config.sm103.staging_bytes(staging_model)
    workspace_bytes = sum(workspace.buffer.nbytes for workspace in {
        id(w.workspace): w.workspace for w in experts.weights.values()}.values())
    expert_host_bytes = sum(region.extent for w in experts.weights.values()
                            if w.host_tier is not None for region in w.host_tier.regions)
    offloaded_bytes = sum(weight_src.nbytes + scale_src.nbytes
                          for weight_src, scale_src in delivery.sources.values())
    memory = {"rank": 0, "world_size": 1, "device": config.devices[0],
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights_bytes, "mapped_host_bytes": expert_host_bytes,
        "expert_tier_bytes": tier_bytes,
        "expert_staging_scratch_estimate": staging_estimate,
        "megamoe_workspace_bytes": workspace_bytes,
        "expert_scale_compression": None,
        "sm103": config.sm103.to_dict(),
        "mla_compute_mode": config.mla_compute_mode,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "vocabulary_parallel_sampling": False,
        "target_logits_dtype": "bfloat16" if getattr(model, "target_head", None) is not None else "float32",
        "draft_logits_dtype": ("bfloat16" if config.draft_head_quantization is not None else "float32") if config.dspark else None,
        "offloaded_bytes": offloaded_bytes,
        "continuation_bytes": pool.backing.nbytes, "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * geometry.continuation.row_bytes,
        "pages": pages, "page_bytes": bytes_per_page, "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page, "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs), "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free, "total_device_bytes": total, "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning, "compiled_decoder": config.compile_decoder,
        "draft_prefix_selection": config.draft_prefix_selection}
    if config.dspark:
        server_config.update(speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width)
        memory.update(speculative_shapes=config.speculative_shapes,
            packed_speculative_shapes=config.packed_speculative_shapes,
            packed_speculative_depth_shapes=config.packed_speculative_depth_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
            packed_speculative_graphs=len(config.packed_speculative_depth_shapes))
    disposable = [delivery.buffers()]
    if vision_state is not None:
        disposable.append(vision_state.arena)
    worker_kwargs = {"persistent_workers": (persistent_worker,)} if persistent_worker is not None else {}
    prepared = PreparedModel(rebuild_weights=declare_reference_weights(model),
        device=config.devices[0], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        export_zero_ranges=(*storage_ranges(disposable), *completion.zero_ranges()),
        export_events=delivery.export_events(),
        embedding_catalog=delivery.resident_catalog(),
        core_data=delivery,
        resources=(model, experts, experts.mover, delivery, history, pool, requests, inputs, admission, commands,
            forwards, compiled, stream, graph_pool, session, rng, proposal_generation, proposal_offset,
            confidence, vision_state, vision_inputs, vision_prefill, feature_pool,
            *sm103_decode_resources),
        close_resources=(),
        **worker_kwargs)
    if experts.mover is not None:
        from hyperflare_recipes.components.sm103_expert_mover import attach_worker_metrics_to_export_manifest

        attach_worker_metrics_to_export_manifest(
            prepared, core_storage, control_buffer_name=experts.mover.control_buffer_name
        )
    if confidence is not None:
        prepared.proposal_confidence = confidence.host_view
    return prepared


def _kv_gather_runtime(config, group, device, *, coordinator, core_storage):
    """Allocate a peer-to-peer KV gather channel for single-host row-sharded attention.

    Sizes batch rows to 5x the per-rank shard rows with 512 columns per rank so one
    DcpAllToAll channel covers both full layers ([st, 512]) and mla_wo layers
    ([st, 2560] viewed as [5*st, 512]) without extra IPC handles.
    """
    if (len(config.devices) < 2
            or coordinator is None
            or coordinator.spans_hosts
            or not config.row_shard_attention
            or config.prefill_chunk_size < 1024):
        return None
    from b12x.comm.pcie.pcie_dcp_a2a import (
        DCP_A2A_REQUIRED_SMS, SUPPORTED_WORLD_SIZES as _DCP_WORLD_SIZES,
    )

    world = len(config.devices)
    max_kv_shard_rows = config.prefill_chunk_size // (2 * world)
    if (world not in _DCP_WORLD_SIZES
            or max_kv_shard_rows <= 0
            or torch.cuda.get_device_properties(device).multi_processor_count < DCP_A2A_REQUIRED_SMS):
        return None
    return create_all_gather_runtime(
        group, device, max_rows=5 * max_kv_shard_rows,
        columns=512 * world, ipc=core_storage.peer_storage)


def _capture_w4a8_resident_repack(
    layers,
    *,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
    stream: torch.cuda.Stream,
    graph_pool,
    core_storage,
    serving_graph_names,
    chunk_experts: int = 16,
    kernel_cache: Path | str | None = None,
):
    """Capture an idempotent startup tuning graph that repacks logical MXFP4 resident experts to W4A8.

    Repacking is gated inside the GPU kernels on ``w4a8_repack_needed[0] != 0`` and cleared to ``0``
    at the end of the graph. Live preparation and ``ignition debug-serve`` keep the flag at ``0`` so
    already-prepared weights stay untouched, while exported cores initialize the flag to ``1`` via a
    4-byte ``StridedInitializerSpec`` alongside the raw logical MXFP4 weight segments.
    """
    import tempfile
    from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel

    if type(chunk_experts) is not int or chunk_experts <= 0:
        raise ValueError("chunk_experts must be a positive integer")
    if hidden_size % 8 != 0 or intermediate_size % 8 != 0:
        raise ValueError("W4A8 resident repack requires hidden_size and intermediate_size divisible by 8")
    w1_rows = 2 * intermediate_size
    w13_q_cols = hidden_size // 8
    w2_q_cols = intermediate_size // 8
    w13_words = w1_rows * w13_q_cols
    w2_words = hidden_size * w2_q_cols

    layer_specs = []
    for layer_idx, layer in enumerate(layers):
        experts = getattr(getattr(layer, "experts", None), "experts", layer)
        impl = getattr(experts, "_impl", None)
        rep = getattr(impl, "representation", None)
        rep_val = getattr(rep, "value", None)
        if impl is None or rep_val is None or not hasattr(rep_val, "w13_rp") or not hasattr(rep_val, "w2_rp"):
            raise ValueError(f"resident layer {layer_idx} does not expose b12x W4A8 repacked weights")
        n64_repack = bool(getattr(rep_val, "n64_repack", False))
        w13_layout = str(getattr(getattr(impl, "plan", None), "w13_layout", "w13")).lower()
        if w13_layout != "w13":
            raise ValueError(
                f"resident layer {layer_idx} W4A8 repack requires w13_layout == 'w13', got {w13_layout!r}"
            )
        w13_rp = impl.w1_fp4
        w2_rp = impl.w2_fp4
        if not (w13_rp.is_contiguous() and w2_rp.is_contiguous()):
            raise ValueError(f"resident layer {layer_idx} W4A8 expert weights must be contiguous")
        num_experts = int(w13_rp.shape[0])
        w13_i32 = w13_rp.view(torch.int32).reshape(num_experts, -1)
        w2_i32 = w2_rp.view(torch.int32).reshape(num_experts, -1)
        if int(w13_i32.shape[1]) != w13_words or int(w2_i32.shape[1]) != w2_words:
            raise ValueError(
                f"resident layer {layer_idx} W4A8 word counts ({int(w13_i32.shape[1])}, {int(w2_i32.shape[1])}) "
                f"do not match in-place logical geometry ({w13_words}, {w2_words})"
            )
        if not n64_repack and (
            w1_rows % 256 != 0 or hidden_size % 256 != 0 or intermediate_size % 128 != 0
        ):
            raise ValueError(
                f"resident layer {layer_idx} W4A8 rp repack requires 256/128-aligned geometry without tail padding"
            )
        layer_specs.append((w13_i32, w2_i32, num_experts, n64_repack))

    if not layer_specs:
        raise ValueError("W4A8 resident repack requires at least one expert layer")
    max_chunk = max(min(chunk_experts, num_experts) for _, _, num_experts, _ in layer_specs)
    max_words = max(w13_words, w2_words)

    cache_dir = (
        Path(kernel_cache)
        if kernel_cache is not None
        else Path(tempfile.gettempdir()) / "flare-tiered-moe-kernel"
    )
    mod = init_tiered_kernel(cache_dir)

    repack_needed = persistent_zeros((1,), dtype=torch.int32, device=device)
    repack_status = persistent_zeros((1,), dtype=torch.int32, device=device)
    repack_ready = persistent_zeros((1,), dtype=torch.int32, device=device)
    repack_scratch = persistent_empty((max_chunk * max_words,), dtype=torch.int32, device=device)
    for tensor in (repack_needed, repack_status, repack_ready, repack_scratch):
        record_numeric_tensor(tensor)

    # Materialize every kernel before graph capture while repack_needed == 0 so live prepared GPU
    # weights stay untouched and stream capture never triggers lazy module loading.
    transient_ctx = transient_storage_context(core_storage)
    with torch.cuda.device(device), transient_ctx:
        caller_stream = torch.cuda.current_stream(device)
        stream.wait_stream(caller_stream)
        with torch.cuda.stream(stream):
            warm_needed = torch.zeros((1,), dtype=torch.int32, device=device)
            warm_ready = torch.zeros((1,), dtype=torch.int32, device=device)
            warm_status = torch.zeros((1,), dtype=torch.int32, device=device)
            first_w13, first_w2, _, first_n64 = layer_specs[0]
            mod.tiered_moe_repack_w4a8_resident(
                first_w13,
                first_w2,
                repack_scratch,
                repack_scratch,
                hidden_size,
                intermediate_size,
                int(first_n64),
                warm_needed,
            )
            mod.tiered_moe_finish_w4a8_repack(warm_needed, warm_ready, warm_status)
        stream.synchronize()
        del warm_needed, warm_ready, warm_status

    def _record_all():
        for w13_i32, w2_i32, _, n64_repack in layer_specs:
            mod.tiered_moe_repack_w4a8_resident(
                w13_i32,
                w2_i32,
                repack_scratch,
                repack_scratch,
                hidden_size,
                intermediate_size,
                int(n64_repack),
                repack_needed,
            )
        mod.tiered_moe_finish_w4a8_repack(repack_needed, repack_ready, repack_status)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.device(device), torch.cuda.graph(graph, pool=graph_pool, stream=stream):
        _record_all()
    stream.synchronize()
    if core_storage is not None:
        record_export_graph(graph, core_storage)
    tuner = TuningGraph(
        graph=graph,
        outputs=("w4a8_repack_ready",),
        status_buffer="w4a8_repack_status",
    )
    binding = TunedBinding(buffer="w4a8_repack_ready", tuning_graph="w4a8_resident_repack")
    bindings = {name: (binding,) for name in serving_graph_names}
    return (
        {"w4a8_resident_repack": tuner},
        bindings,
        {
            "w4a8_repack_needed": repack_needed,
            "w4a8_repack_ready": repack_ready,
            "w4a8_repack_status": repack_status,
        },
        repack_scratch,
    )


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    if config.sm103 is not None:
        return _prepare_reference_rank(snapshot, config, rank=rank, group=group,
                                       progress=progress, core_storage=core_storage)
    if core_storage is None:
        raise ValueError("DeepSeek preparation requires core storage")
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    lcm_shards = config.lcm_shards
    if lcm_shards is None:
        lcm_shards = core_snapshot.current_lcm_shards()
    if lcm_shards is not None:
        if config.dp_ep:
            raise ValueError("lcm_shards cannot accompany dp_ep")
        from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition

        EmbeddingHeadPartition.resolve_lcm_shards(24, shard.world_size, lcm_shards)
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    metadata_path = manifest.metadata_path
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(metadata_path, config.context, recipe="DeepSeek V4.1")
    coordinator = CollectivePreparation(group) if group is not None else None
    if config.dp_ep and coordinator is not None and coordinator.spans_hosts:
        raise ValueError("--dp-ep requires single-host PCIe GPUs and does not support multi-host or RoCE placements")
    load_engram_full = (
        shard.world_size > 1
        and not config.dp_ep
        and not config.tiered_moe_offload.enabled
        and max(config.prefill_capacities, default=0) >= 512
        and (coordinator is None or not coordinator.spans_hosts or config.row_shard_prefill)
    )
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    from .trellismx import resolve_trellismx_source, trellismx_predictor_model_tag

    tmx_source = (
        config.trellismx_source
        if config.trellismx_source is not None
        else resolve_trellismx_source(manifest.snapshot, world_size=shard.world_size)
    )
    if config.dp_ep and tmx_source is not None:
        raise ValueError("TrellisMX sidecars cannot accompany dp_ep")
    model_tag = trellismx_predictor_model_tag(tmx_source)
    offload_params = config.tiered_moe_offload
    if tmx_source is not None and offload_params.enabled:
        offload_params = replace(
            offload_params,
            default_predictor_model=model_tag,
            default_multi_gpu_predictor="none",
        )
    tiered = TieredMoeAttachment.configure(
        offload_params,
        model_tag=model_tag,
        num_layers=40,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=2304 // shard.world_size,
        top_k=6,
        kernel_cache=config.kernel_cache,
        manifest=manifest,
        group=group,
        checkpoint_key_salt=tmx_source.manifest_sha256 if tmx_source is not None else None,
        s_active_decode=128,
        s_active_prefill=128,
        router_score_mode="sqrtsoftplus",
        k_dma=1,
        k_nvme=4,
        rank=shard.rank,
        world_size=shard.world_size,
        lcm_shards=lcm_shards,
    )
    dfly_identity = None
    with core_storage.transient():
        weights = ModelWeights.load(manifest, device, shard=shard, progress=progress,
                                    dspark=config.dspark and not config.is_dfly2,
                                    confidence=config.draft_tokens > 0 and not config.is_dfly2,
                                    expert_scale_compression=config.expert_scale_compression,
                                    draft_head_quantization=None if config.is_dfly2 else config.draft_head_quantization,
                                    markov_head_quantization=None if config.is_dfly2 else config.markov_head_quantization,
                                    vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
                                    engram_full_projection=load_engram_full,
                                    row_shard_attention=config.row_shard_attention,
                                    tiered_packer=tiered.packer,
                                    share_expert_slabs=tiered.shares_resident_slabs,
                                    steering_sidecar=config.steering_sidecar,
                                    lcm_shards=lcm_shards,
                                    trellismx_source=tmx_source,
                                    dp_ep=config.dp_ep,
                                    ep_expert_layout=config.ep_expert_layout,
                                    dp_ep_narrow=config.dp_ep_narrow_enabled,
                                    narrow_vocabulary_parallel_sampling=config.narrow_vocabulary_parallel_sampling)
        if config.is_dfly2:
            from hyperflare_recipes.components.draft_snapshot import resolve_draft_snapshot
            from .config import (
                DFLY2_ALLOW_PATTERNS,
                DFLY2_DRAFT_DIRECTORY,
                DFLY2_REPOSITORY,
                DFLY2_REVISION,
            )

            dfly_snapshot = resolve_draft_snapshot(
                config.draft_checkpoint,
                repository=DFLY2_REPOSITORY,
                revision=DFLY2_REVISION,
                rank=rank,
                hosts=config.hosts,
                allow_patterns=DFLY2_ALLOW_PATTERNS,
                allow_sharded=True,
                local_subdir=snapshot / DFLY2_DRAFT_DIRECTORY,
                expect_local_subdir=config.draft_is_embedded,
            ).resolve()
            dfly_manifest = inspect_indexed_checkpoint(dfly_snapshot)
            dfly_identity = {
                "config": json.loads((dfly_manifest.metadata_path / "config.json").read_text()),
                "headers": [s.header_sha256 for s in dfly_manifest.shards],
                "body_quantization": config.draft_body_quantization,
                "head_quantization": config.draft_head_quantization,
            }
            del dfly_manifest
            dfly_cfg = DFly2Config.load(dfly_snapshot, weights.config)
            dfly_model_cfg = replace(weights.config, draft_override=dfly_cfg)
            dfly_weights = DFly2Weights.load(
                dfly_snapshot, dfly_model_cfg, device, shard=shard, target_head=weights.head,
                progress=progress, expert_scale_compression=config.expert_scale_compression,
                draft_head_quantization=config.draft_head_quantization,
                draft_body_quantization=config.draft_body_quantization,
            )
            weights = replace(
                weights,
                config=dfly_model_cfg,
                draft=dfly_weights,
                allocated_bytes=weights.allocated_bytes + dfly_weights.allocated_bytes,
            )
            annotate_deepseek41_weights(
                weights,
                lcm_shards=lcm_shards,
                vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
            )
        release_unused()
    tiered.bind_weights(weights, device=device, core_storage=core_storage)
    if progress is not None:
        progress("Target head: BF16 checkpoint weights with FP32 accumulation and logits")
    if progress is not None:
        progress(f"Resident model tensors: {weights.allocated_bytes / (1 << 30):.3f} GiB per rank")
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    tables_shard = TensorParallelShard(0, 1) if config.dp_ep else shard
    tables = Tables.prepare(manifest, weights.config, tokens=max(config.prefill_chunk_size, config.decode_tokens),
        device=device, sequence=sequence, frame=frame, host_allocator=core_storage.host_allocate, progress=progress,
        shard=tables_shard, lcm_shards=None if config.dp_ep else lcm_shards)
    with phase(progress, "Allocate model state and collectives"):
        layout = continuation_layout(weights.config, dspark=config.dspark and not config.is_dfly2, dfly2=config.is_dfly2)
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        execution_rows = slots * (max(config.speculative_widths) if config.dspark else 1)
        state_rows = snapshots + execution_rows
        pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = page_bytes(weights.config)
        total_memory = virtual_device_memory(device, group, tuning_replica=config.tuning_replica)
        max_row_bytes = min(total_memory, 64 << 30)
        pool = ContinuationPool.allocate(weights.config, state_rows + 1, pages, device,
            storage=core_storage, maximum_pages=total_memory // bytes_per_page,
            maximum_rows=max(state_rows + 1, max_row_bytes // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots),
            dspark=config.dspark and not config.is_dfly2, dfly2=config.is_dfly2)
        requests = DeviceRequestState.allocate(device, vocab_size=129280, capacity=slots)
        has_steering = getattr(weights, "steering", None) is not None
        inputs = BatchInputs.allocate(
            config.prefill_chunk_size, blocks, device, capacity=slots, steering=has_steering,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=129280, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        verification_samples = (
            slots * max(config.speculative_widths)
            if config.packed_verification else config.decode_tokens
        )
        collective, prefill_collective, vocabulary_collective, result_collective, draft_vocabulary_collective = _collective_runtimes(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            verification_samples=verification_samples)
        kv_collective = _kv_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage)
        context_collective = _context_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            collective=collective)
        use_vp_sampling = config.vocabulary_parallel_sampling and shard.world_size > 1
        sampling_collective = logprob_collective = None
        if use_vp_sampling:
            sampling_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=64 * shard.world_size,
                ipc=core_storage.peer_storage))
            logprob_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=512 * shard.world_size,
                ipc=core_storage.peer_storage))
        ep_max_local = config.ep_max_local_tokens
        ep_collective = (
            create_ep_all_to_all_runtime(
                group,
                device,
                max_local_tokens=ep_max_local,
                hidden_size=weights.config.text["hidden_size"],
                local_experts=weights.config.text["n_routed_experts"] // shard.world_size,
                topk=weights.config.text["num_experts_per_tok"],
                dispatch_codec=config.ep_dispatch_codec,
                combine_codec=config.ep_combine_codec,
                expert_layout=config.ep_expert_layout,
                num_banks=EP_NUM_BANKS,
                ipc=core_storage.peer_storage,
            )
            if (config.dp_ep and shard.world_size > 1)
            else None
        )
        draft_ep_collective = (
            create_ep_all_to_all_runtime(
                group,
                device,
                max_local_tokens=min(max(1, config.request_capacity * config.draft_block_size), EP_MAX_LOCAL_TOKENS),
                hidden_size=weights.config.text["hidden_size"],
                local_experts=weights.config.draft.experts // shard.world_size,
                topk=weights.config.draft.top_k,
                dispatch_codec=config.ep_dispatch_codec,
                combine_codec=config.ep_combine_codec,
                expert_layout=config.ep_expert_layout,
                num_banks=EP_NUM_BANKS,
                ipc=core_storage.peer_storage,
            )
            if (config.dp_ep and config.dspark and not config.is_dfly2 and shard.world_size > 1)
            else None
        )
        tables = replace(tables, readiness_runtime=collective)
        tuning_payload = {"config": json.loads((metadata_path / "config.json").read_text()),
            "headers": [s.header_sha256 for s in manifest.shards], "world_size": shard.world_size,
            "contract": "deepseek41.graph-inputs.v1"}
        if tmx_source is not None:
            tuning_payload["trellismx_manifest_sha256"] = tmx_source.manifest_sha256
        if config.dp_ep:
            tuning_payload["dp_ep"] = True
            tuning_payload["ep_dispatch_codec"] = config.ep_dispatch_codec
            tuning_payload["ep_combine_codec"] = config.ep_combine_codec
            tuning_payload["ep_expert_layout"] = config.ep_expert_layout
            if config.ep_hetero_recv_tokens > 0:
                tuning_payload["ep_hetero_recv_tokens"] = config.ep_hetero_recv_tokens
            if config.dp_ep_narrow_max_fleet_concurrency > 0:
                tuning_payload["dp_ep_narrow_max_fleet_concurrency"] = config.dp_ep_narrow_max_fleet_concurrency
        if dfly_identity is not None:
            tuning_payload["speculative_method"] = "dfly2"
            tuning_payload["dfly2"] = dfly_identity
        if getattr(weights, "steering", None) is not None:
            tuning_payload["steering_sidecar_sha256"] = weights.steering.sha256.hex()
        tuning_identity = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True).encode()).hexdigest()
        identity_payload = {**tuning_payload, **tiered.identity_fields()}
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=tuning_identity, forward_namespace=tiered.identity_fields(),
            workload_schema="deepseek41-text", numerical_policy="default", coordinator=coordinator,
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        session.__enter__()
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        examples = {}
        scratch_examples = {} if config.dp_ep_narrow_enabled else None
        candidate_tokens = config.prefill_chunk_size
        if (weights.config.decoder_start is not None
                and weights.config.text["candidate_source_layer_id"] >= weights.config.decoder_start):
            candidate_tokens = max(min(candidate_tokens, 128), config.packed_prefill_max_tokens)
        scratch_world = 1 if config.dp_ep else shard.world_size
        prefill_storage = Scratch.allocate(config.prefill_chunk_size, config.packed_prefill_max_batch,
            scratch_world, device, candidate_tokens=candidate_tokens, examples=scratch_examples)
        scored_storage = (Scratch.allocate(config.prefill_chunk_size, 1, scratch_world, device,
            candidate_tokens=config.prefill_chunk_size)
            if config.prompt_logprobs else None)
        decoder_storage = Scratch.allocate(config.decode_tokens, verification_samples, scratch_world, device,
            examples=scratch_examples)
        narrow_weights = (
            weights.for_narrow(vocabulary_parallel_sampling=config.narrow_vocabulary_parallel_sampling)
            if config.dp_ep_narrow_enabled else None
        )
        narrow_packed_prefill_catalog = config.narrow_packed_prefill_shapes
        max_narrow_prefill_samples = max(
            (batch for batch, _, _ in narrow_packed_prefill_catalog),
            default=1,
        )
        max_narrow_packed_prefill_tokens = max(
            (packed for _, _, packed in narrow_packed_prefill_catalog),
            default=0,
        )
        narrow_verification_samples = (
            config.narrow_max_batch * max(config.speculative_widths)
            if config.dp_ep_narrow_enabled else 0
        )
        narrow_peer_before = _peer_storage_owned_bytes(core_storage.peer_storage)
        narrow_collectives = _narrow_collective_runtimes(
            config, group, device,
            coordinator=coordinator,
            core_storage=core_storage,
            verification_samples=narrow_verification_samples,
            max_prefill_samples=max_narrow_prefill_samples,
            max_packed_prefill_tokens=max_narrow_packed_prefill_tokens,
        )
        narrow_collective_slab_bytes = max(
            0, _peer_storage_owned_bytes(core_storage.peer_storage) - narrow_peer_before
        )
        narrow_tables = None
        narrow_ep_rank = None
        if config.dp_ep_narrow_enabled:
            from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition

            narrow_heads = EmbeddingHeadPartition.rank_heads(24, shard.rank, shard.world_size)
            narrow_columns = persistent_copy(torch.tensor(
                [head * 256 + column for head in narrow_heads for column in range(256)],
                dtype=torch.int64,
                device=device,
            ))
            record_numeric_tensor(narrow_columns)
            narrow_ep_rank = persistent_copy(
                torch.tensor([shard.rank], dtype=torch.int32, device=device)
            )
            record_numeric_tensor(narrow_ep_rank)
            narrow_tables = replace(
                tables,
                shard=shard,
                columns=narrow_columns,
                readiness_runtime=narrow_collectives.collective,
            )
        narrow_examples = {}
        narrow_prefill_storage = narrow_decoder_storage = None
        if config.dp_ep_narrow_enabled:
            narrow_candidate_tokens = config.prefill_chunk_size
            if (weights.config.decoder_start is not None
                    and weights.config.text["candidate_source_layer_id"] >= weights.config.decoder_start):
                narrow_candidate_tokens = max(min(narrow_candidate_tokens, 128), max_narrow_packed_prefill_tokens)
            # Wide and narrow graphs are declared serially; share scratch backing, not operator examples.
            narrow_prefill_storage = Scratch.allocate(
                config.prefill_chunk_size, max_narrow_prefill_samples, shard.world_size, device,
                candidate_tokens=narrow_candidate_tokens, examples=scratch_examples,
            )
            narrow_decoder_storage = Scratch.allocate(
                config.narrow_decode_tokens, narrow_verification_samples, shard.world_size, device,
                examples=scratch_examples,
            )
        vision_state = vision_inputs = vision_prefill = vision_max = vision_storage = feature_pool = None
        if weights.vision is not None and config.image_concurrency > 0:
            vision_inputs = VisionInputs.allocate(device, patches=max(PATCH_CAPACITIES))
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            feature_pool = core_storage.scratch_pool()
            with feature_pool:
                feature_arena = torch.zeros((config.image_concurrency, 4096,
                    weights.vision["image_start"].numel()), dtype=torch.bfloat16, device=device)
            vision_state = VisionState(weights.vision, inputs, vision_prefill, requests, features=4096,
                token_base=129280, sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1, image_slots=config.image_concurrency, arena=feature_arena)
            vision_storage = {}
        decoder_factory, draft_factory = _forward_factories(config.mla_compute_mode,
            vision=vision_state,
            draft_vocabulary_runtime=draft_vocabulary_collective,
            kv_runtime=kv_collective, examples=examples,
            row_shard_prefill=config.row_shard_prefill,
            row_shard_attention=config.row_shard_attention,
            dfly2=config.is_dfly2,
            dp_ep=config.dp_ep,
            ep_runtime=ep_collective,
            draft_ep_runtime=draft_ep_collective,
            ep_dispatch_codec=config.ep_dispatch_codec,
            ep_hetero_recv_tokens=config.ep_hetero_recv_tokens)
        buffers = dict(inputs.buffers(), **tables.buffers(), **commands.buffers(), **{
            name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        tiered.register_buffers(buffers)
        lookahead_inputs = (
            LookaheadInputs.allocate(config.prefill_chunk_size, config.request_capacity, device)
            if tables.prefetch_mailboxes else None
        )
        if lookahead_inputs is not None:
            buffers.update(lookahead_inputs.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())
        context_factory = (
            partial(_CONTEXT, runtime=context_collective, coordinator=coordinator)
            if context_collective is not None else _CONTEXT
        )
        scored_context_factory = (
            partial(PreparedContext, runtime=context_collective, coordinator=coordinator)
            if context_collective is not None else PreparedContext
        )
        narrow_decoder_factory = narrow_draft_factory = narrow_context_factory = None
        if config.dp_ep_narrow_enabled:
            narrow_decoder_factory, narrow_draft_factory = _forward_factories(
                config.mla_compute_mode,
                vision=vision_state,
                draft_vocabulary_runtime=narrow_collectives.draft_vocabulary,
                kv_runtime=None,
                examples=narrow_examples,
                row_shard_prefill=False,
                row_shard_attention=False,
                dfly2=False,
                dp_ep=False,
                ep_local_only=True,
                ep_expert_layout=config.ep_expert_layout,
                ep_rank_tensor=narrow_ep_rank,
            )
            narrow_context_factory = (
                partial(_CONTEXT, runtime=narrow_collectives.context, coordinator=coordinator)
                if narrow_collectives.context is not None else _CONTEXT
            )
        forwards, signatures, metadata, scratch = {}, {}, {}, {}
        speculation = None
        narrow_speculation = None
        if config.dspark:
            from hyperflare_recipes.components.dspark import DSparkForwards, SpeculativePreparation

            speculation = SpeculativePreparation(weights, tables, pool, requests, inputs, decoder_storage,
                draft_tokens=config.draft_tokens,
                completion=completion, frame=frame, sequence=sequence,
                session=session, workspace=arena,
                runtime=collective, vocabulary_runtime=vocabulary_collective,
                markov_runtime=None, coordinator=coordinator, result_runtime=result_collective,
                block_proposal_broadcast=True,
                vocabulary_parallel_sampling=use_vp_sampling,
                block_scaled_probabilities=block_scaled_proposal_probabilities_enabled(
                    is_dfly2=config.is_dfly2,
                    vocabulary_parallel_sampling=use_vp_sampling,
                    markov_head_quantization=config.markov_head_quantization,
                ),
                sampling_runtime=sampling_collective, logprob_runtime=logprob_collective,
                forwards=DSparkForwards(
                    decoder_factory, DraftScratch,
                    _CONTEXT_DFLY2 if config.is_dfly2 else context_factory,
                    draft_factory,
                    None if config.is_dfly2 else PreparedMarkov,
                ),
                block_size=config.draft_block_size if config.is_dfly2 else None,
                logit_offset=1 if config.is_dfly2 else 0)
            if config.dp_ep_narrow_enabled:
                narrow_speculation = SpeculativePreparation(
                    narrow_weights, narrow_tables, pool, requests, inputs, narrow_decoder_storage,
                    draft_tokens=config.draft_tokens,
                    completion=completion, frame=frame, sequence=sequence,
                    session=session, workspace=arena,
                    runtime=narrow_collectives.collective, vocabulary_runtime=narrow_collectives.vocabulary,
                    markov_runtime=None, coordinator=coordinator, result_runtime=narrow_collectives.result,
                    block_proposal_broadcast=True,
                    vocabulary_parallel_sampling=config.narrow_vocabulary_parallel_sampling,
                    block_scaled_probabilities=block_scaled_proposal_probabilities_enabled(
                        is_dfly2=config.is_dfly2,
                        vocabulary_parallel_sampling=config.narrow_vocabulary_parallel_sampling,
                        markov_head_quantization=config.markov_head_quantization,
                    ),
                    sampling_runtime=narrow_collectives.sampling, logprob_runtime=narrow_collectives.logprob,
                    forwards=DSparkForwards(
                        narrow_decoder_factory, DraftScratch,
                        narrow_context_factory,
                        narrow_draft_factory,
                        PreparedMarkov,
                    ),
                    block_size=None,
                    logit_offset=0,
                    rng=speculation.rng,
                    generation=speculation.generation,
                    offset=speculation.offset,
                )

    scoring = PromptScoring.allocate(config, device, buffers, frame=frame,
        group=None if config.dp_ep else group,
        ipc=core_storage.peer_storage, runtime=collective, coordinator=coordinator)
    del manifest
    modes = serving_modes(config.dspark, config.mtp_only)
    has_terminal_op = _has_terminal_prefill_op()
    if config.packed_prefill_shapes and not has_terminal_op:
        raise ValueError(
            "--packed-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
        )
    has_terminal_prefill = has_terminal_op and weights.config.decoder_start is not None
    terminal_capacities = frozenset(
        terminal_prefill_capacities(config.prefill_capacities, has_terminal_op=has_terminal_prefill)
    )
    narrow_terminal_capacities = (
        frozenset(terminal_prefill_capacities(config.narrow_prefill_capacities, has_terminal_op=has_terminal_prefill))
        if config.dp_ep_narrow_enabled else frozenset()
    )
    wide_packed_graph_count = _speculative_packed_graph_count(
        config.packed_speculative_shapes if config.draft_tokens else (),
        config.speculative_schedule,
    )
    narrow_packed_graph_count = _speculative_packed_graph_count(
        config.narrow_packed_speculative_shapes if config.draft_tokens else (),
        config.speculative_schedule,
    )
    narrow_count = (
        len(config.narrow_batch_capacities)
        + len(config.narrow_prefill_capacities)
        + len(narrow_terminal_capacities)
        + len(narrow_packed_prefill_catalog)
        + len(config.narrow_speculative_shapes)
        + narrow_packed_graph_count
        if config.dp_ep_narrow_enabled else 0
    )
    count = (len(modes) * (prefill_graph_count(config.prefill_capacities, scoring)
                           + len(terminal_capacities)
                           + len(config.packed_prefill_shapes)
                           + 4 * len(config.batch_capacities))
             + len(config.speculative_shapes) + wide_packed_graph_count
             + (len(config.batch_capacities) if False in modes else 0)
             + narrow_count)
    count += len(PATCH_CAPACITIES) if vision_state is not None else 0
    catalog_bytes = {}
    catalog_previous = torch.cuda.memory_allocated(device)
    split_buffers = _SharedSplitBuffers()
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None,
                confidence_width=None):
            nonlocal catalog_previous
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            resolved_confidence_width = (
                (draft_tokens if "speculative_prefix_limits" in fields else 0)
                if confidence_width is None
                else confidence_width
            )
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                                              packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
                confidence_width=resolved_confidence_width)
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        batch_shard = TensorParallelShard(0, 1) if config.dp_ep else shard
        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        resume_inputs = (*row_inputs, *(("steering_scales",) if has_steering else ()), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, scoring):
                for capacity in capacities:
                    variants = (
                        (("prefill", True, False), ("terminal_prefill", False, True))
                        if kind == "prefill" and capacity in terminal_capacities
                        else ((kind, False, True),)
                    )
                    for graph_kind, encoder_only, sample in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        metadata[name] = Metadata.allocate(
                            capacity, rows, blocks, device, steering=has_steering,
                        )
                        storage = prefill_storage if mode == "prefill" else decoder_storage
                        if graph_kind == "scored_prefill":
                            storage = scored_storage
                        scratch[name] = storage.rows(capacity, rows)
                        from b12x.comm import pcie
                        use_prefill_collective = (
                            prefill_collective is not None
                            and mode == "prefill"
                            and capacity >= 512
                            and (
                                not isinstance(prefill_collective, pcie.DmaAllReduce)
                                or _prefill_uses_dma(capacity, shard.world_size, stream_overlap=config.stream_overlap)
                            )
                        )
                        decoder = decoder_factory(mode_weights, tables, scratch[name], metadata[name], pool,
                            mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            runtime=prefill_collective if use_prefill_collective else collective,
                            suffix_runtime=collective if use_prefill_collective else None,
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator, session=session, name=name, workspace=arena,
                            encoder_only=encoder_only,
                            lookahead_inputs=lookahead_inputs if graph_kind == "prefill" else None)
                        batch = PreparedBatch(inputs, requests, metadata[name], mode=mode, shard=batch_shard, pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=vision_state.validate_prefill if vision_state is not None and mode == "prefill" else None,
                            )
                        ctx_factory = (
                            (PreparedDFly2Context if graph_kind == "scored_prefill" else _CONTEXT_DFLY2)
                            if config.is_dfly2 else
                            (scored_context_factory if graph_kind == "scored_prefill" else context_factory)
                        )
                        forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                            coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                            context_factory=ctx_factory,
                            sample=sample)
                        fields = (*forward_inputs, "vision_token_indices", "vision_feature_slot") if mode == "prefill" and vision_state is not None else forward_inputs
                        if graph_kind == "prefill" and lookahead_inputs is not None:
                            fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)
            for batch_rows, req_tokens, packed_tokens in config.packed_prefill_shapes:
                name = packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens, suffix=suffix)
                metadata[name] = Metadata.allocate(
                    packed_tokens, batch_rows, blocks, device, max_query_tokens=req_tokens,
                    steering=has_steering,
                )
                scratch[name] = prefill_storage.rows(packed_tokens, batch_rows)
                from b12x.comm import pcie
                use_packed_prefill_collective = (
                    prefill_collective is not None
                    and packed_tokens >= 512
                    and (
                        not isinstance(prefill_collective, pcie.DmaAllReduce)
                        or _prefill_uses_dma(packed_tokens, shard.world_size, stream_overlap=config.stream_overlap)
                    )
                )
                decoder = decoder_factory(
                    mode_weights, tables, scratch[name], metadata[name], pool,
                    mode="prefill",
                    scoring=None,
                    runtime=prefill_collective if use_packed_prefill_collective else collective,
                    suffix_runtime=None,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, workspace=arena,
                    encoder_only=False,
                    lookahead_inputs=None,
                )
                batch = PreparedBatch(
                    inputs, requests, metadata[name], mode="prefill", shard=batch_shard, pool=pool,
                    input_vocabulary=None,
                    validate_prefill=None,
                )
                ctx_factory = _CONTEXT_DFLY2 if config.is_dfly2 else context_factory
                forward = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, runtime=collective,
                    coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                    context_factory=ctx_factory,
                    sample=True,
                )
                add(
                    name, forward, "terminal_prefill", batch_rows, req_tokens,
                    forward_inputs, enabled=enabled, packed_tokens=packed_tokens,
                )
        if config.dp_ep_narrow_enabled:
            _prepare_narrow_resume_catalog(
                config, narrow_weights, requests, pool, inputs, completion, frame, sequence,
                runtime=narrow_collectives.collective, vocabulary_runtime=narrow_collectives.vocabulary,
                coordinator=coordinator, session=session, workspace=arena, add=add,
                resume_inputs=resume_inputs,
            )
            for capacity in config.narrow_prefill_capacities:
                variants = (
                    (("prefill", True, False), ("terminal_prefill", False, True))
                    if capacity in narrow_terminal_capacities
                    else (("prefill", False, True),)
                )
                for graph_kind, encoder_only, sample in variants:
                    name = f"narrow-{graph_kind}{capacity}"
                    metadata[name] = Metadata.allocate(
                        capacity, 1, blocks, device, steering=has_steering,
                    )
                    scratch[name] = narrow_prefill_storage.rows(capacity, 1)
                    use_narrow_prefill_collective = (
                        narrow_collectives.prefill is not None and capacity >= 512
                    )
                    decoder = narrow_decoder_factory(
                        narrow_weights, narrow_tables, scratch[name], metadata[name], pool,
                        mode="prefill",
                        scoring=None,
                        runtime=narrow_collectives.prefill if use_narrow_prefill_collective else narrow_collectives.collective,
                        suffix_runtime=narrow_collectives.collective if use_narrow_prefill_collective else None,
                        vocabulary_runtime=narrow_collectives.vocabulary,
                        coordinator=coordinator, session=session, name=name, workspace=arena,
                        encoder_only=encoder_only,
                        lookahead_inputs=lookahead_inputs if graph_kind == "prefill" else None,
                    )
                    batch = PreparedBatch(
                        inputs, requests, metadata[name], mode="prefill", shard=shard, pool=pool,
                        input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                        validate_prefill=vision_state.validate_prefill if vision_state is not None else None,
                    )
                    forward = PreparedGeneration(
                        decoder, batch, completion, frame, sequence, runtime=narrow_collectives.collective,
                        coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                        context_factory=narrow_context_factory,
                        sample=sample,
                    )
                    fields = (
                        (*forward_inputs, "vision_token_indices", "vision_feature_slot")
                        if vision_state is not None
                        else forward_inputs
                    )
                    if graph_kind == "prefill" and lookahead_inputs is not None:
                        fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                    add(name, forward, graph_kind, 1, capacity, fields, enabled=True)
            for batch_rows, req_tokens, packed_tokens in narrow_packed_prefill_catalog:
                name = f"narrow-{packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens)}"
                metadata[name] = Metadata.allocate(
                    packed_tokens, batch_rows, blocks, device, max_query_tokens=req_tokens,
                    steering=has_steering,
                )
                scratch[name] = narrow_prefill_storage.rows(packed_tokens, batch_rows)
                decoder = narrow_decoder_factory(
                    narrow_weights, narrow_tables, scratch[name], metadata[name], pool,
                    mode="prefill",
                    scoring=None,
                    runtime=(
                        narrow_collectives.prefill
                        if (narrow_collectives.prefill is not None and packed_tokens >= 512)
                        else narrow_collectives.collective
                    ),
                    suffix_runtime=None,
                    vocabulary_runtime=narrow_collectives.vocabulary,
                    coordinator=coordinator, session=session, name=name, workspace=arena,
                    encoder_only=False,
                    lookahead_inputs=None,
                )
                batch = PreparedBatch(
                    inputs, requests, metadata[name], mode="prefill", shard=shard, pool=pool,
                    input_vocabulary=None,
                    validate_prefill=None,
                )
                forward = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, runtime=narrow_collectives.collective,
                    coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                    context_factory=narrow_context_factory,
                    sample=True,
                )
                add(
                    name, forward, "terminal_prefill", batch_rows, req_tokens,
                    forward_inputs, enabled=True, packed_tokens=packed_tokens,
                )
        confidence = _prepare_speculation_catalogs(
            config, speculation, narrow_speculation,
            add=add, buffers=buffers, requests=requests,
            forward_inputs=forward_inputs,
            host_allocate=core_storage.host_allocate, device=device,
            shared_buffers=split_buffers,
        )
        if vision_state is not None:
            vision_max = VisionScratch.allocate(max(PATCH_CAPACITIES), device, hidden=5120)
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                vision_storage[capacity] = vision_max.rows(capacity)
                encoder = PreparedVision(weights.vision, vision_storage[capacity], vision_inputs,
                    session=session, workspace=arena, name=name)
                add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, logits_dtype=torch.float32,
                    workspace=arena, gather=not config.dp_ep)
                add(name, forward, "resume", capacity, 1, resume_inputs, enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)
    release_unused()
    torch.cuda.empty_cache()
    if progress is not None:
        progress(f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB allocated, "
                 f"{torch.cuda.memory_reserved(device) >> 20} MiB reserved, "
                 f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
        progress(f"Graph operand allocation by operation: {catalog_bytes}")
    def materialize():
        if feature_pool is not None:
            feature_pool.materialize()
        pool.clear_for_preparation()

    if feature_pool is not None:
        feature_pool.release_backing()
    try:
        with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
            tuning = session.tune(show_progress=progress is not None and rank == 0,
                                  console=stage.console)
        stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
        if speculation is not None:
            speculation.release_examples()
        if narrow_speculation is not None:
            narrow_speculation.release_examples()
        metadata.clear()
        scratch.clear()
        examples.clear()
        if scratch_examples is not None:
            scratch_examples.clear()
        narrow_examples.clear()
        vision_max = vision_storage = None
        prefill_storage = decoder_storage = scored_storage = storage = decoder = batch = None
        narrow_prefill_storage = narrow_decoder_storage = None
        arena.release_preparation()
        release_unused()
        capture_collective = collective if collective is not None else narrow_collectives.collective
        graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device, stream=stream,
            pool=graph_pool, collective=capture_collective, coordinator=coordinator, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=materialize, warmup_storage=core_storage,
            compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision"))
        repack_tuning_graphs = None
        repack_tuned_bindings = None
        repack_scratch = None
        repack_needed = None
        repack_resources = ()
        if getattr(tiered, "uses_canonical_w4a8_atoms", False) and not config.tiered_moe_offload.enabled:
            repack_tuning_graphs, repack_tuned_bindings, repack_buffers, repack_scratch = _capture_w4a8_resident_repack(
                weights.layers,
                hidden_size=5120,
                intermediate_size=2304 // shard.world_size,
                device=device,
                stream=stream,
                graph_pool=graph_pool,
                core_storage=core_storage,
                serving_graph_names=tuple(graphs.keys()),
                kernel_cache=config.kernel_cache,
            )
            repack_needed = repack_buffers["w4a8_repack_needed"]
            buffers.update(repack_buffers)
            repack_resources = (*repack_buffers.values(), repack_scratch)
        tiered_export = tiered.export_kwargs(
            stream=stream, graph_pool=graph_pool, core_storage=core_storage,
            serving_graph_names=tuple(graphs.keys()),
            tuning_graphs=repack_tuning_graphs,
            tuned_bindings=repack_tuned_bindings,
            repack_flag=repack_needed,
        )
    except Exception:
        tiered.close()
        raise
    finally:
        if feature_pool is not None:
            feature_pool.materialize()
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)
    ep_runtimes = tuple(c for c in (ep_collective, draft_ep_collective) if c is not None)
    if ep_runtimes:
        for runtime in ep_runtimes:
            if hasattr(runtime, "reset_state"):
                runtime.reset_state()
        torch.cuda.synchronize(device)
        if group is not None:
            torch.distributed.barrier(group=group)
    free, total = torch.cuda.mem_get_info(device)
    assets = {"tokenizer": verified_file_asset(metadata_path / "tokenizer.json")}
    buffers["request_pending_token"] = requests.pending_token
    server_config = {"identity": identity, "model_id": snapshot.name,
        "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(metadata_path, eos_token_ids=[1], prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_spec=DEEPSEEK41_IMAGE_SPEC if vision_state is not None else None),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool,
            image_slots=config.image_concurrency if vision_state is not None else 0,
            page_tokens=PAGE_TOKENS, draft_lag=0 if config.dspark else None,
            embedding_tables=range(len(tables.sources)),
            steering=has_steering)}
    memory = {"rank": rank, "world_size": shard.world_size, "device": config.devices[rank],
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights.allocated_bytes, "mapped_host_bytes": 0,
        "expert_scale_compression": config.expert_scale_compression,
        "mla_compute_mode": config.mla_compute_mode,
        "row_shard_prefill": config.row_shard_prefill,
        "row_shard_attention": config.row_shard_attention,
        "dp_ep": config.dp_ep,
        "ep_dispatch_codec": config.ep_dispatch_codec if config.dp_ep else None,
        "ep_combine_codec": config.ep_combine_codec if config.dp_ep else None,
        "ep_expert_layout": config.ep_expert_layout if config.dp_ep else None,
        "ep_max_local_tokens": ep_max_local if config.dp_ep else 0,
        "ep_hetero_recv_tokens": config.ep_hetero_recv_tokens if config.dp_ep else 0,
        "dp_ep_narrow_max_fleet_concurrency": config.dp_ep_narrow_max_fleet_concurrency if config.dp_ep else 0,
        "ep_slab_bytes": sum(getattr(r, "slab_bytes", 0) for r in ep_runtimes),
        "narrow_collective_slab_bytes": narrow_collective_slab_bytes,
        "speculative_method": config.speculative_method,
        "draft_body_quantization": config.draft_body_quantization,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "vocabulary_parallel_sampling": use_vp_sampling,
        "target_logits_dtype": "float32",
        "draft_logits_dtype": "bfloat16" if config.dspark else None,
        "proposal_probabilities_dtype": (
            ("bfloat16" if getattr(speculation, "block_scaled_probabilities", False) else "float32")
            if config.dspark else None
        ),
        "offloaded_bytes": sum(tables.partition(ordinal, tables_shard.rank).rows * 264
                               for ordinal in range(len(tables.sources))),
        "continuation_bytes": pool.backing.nbytes, "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * layout.row_bytes,
        "pages": pages, "page_bytes": bytes_per_page, "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page, "completion_output_bytes": completion.nbytes, "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs), "prefill_capacities": config.prefill_capacities,
        "indexer_query_rows": INDEXER_QUERY_ROWS,
        "hierarchical_indexer_query_rows": HIERARCHICAL_INDEXER_QUERY_ROWS,
        "free_device_bytes": free, "total_device_bytes": total, "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning, "compiled_decoder": config.compile_decoder}
    if scoring is not None:
        memory.update(scoring.memory_report())
    memory["draft_prefix_selection"] = config.draft_prefix_selection
    memory["speculative_schedule"] = config.speculative_schedule
    memory["packed_grammar_mask"] = config.packed_grammar_mask
    memory["split_proposal_storage_bytes"] = split_buffers.split_proposal_storage_bytes
    memory["packed_grammar_mask_bytes"] = split_buffers.packed_grammar_mask_bytes
    if config.dspark:
        server_config.update(speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width)
        memory.update(speculative_shapes=config.speculative_shapes,
            packed_speculative_shapes=config.packed_speculative_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
            packed_speculative_graphs=len(config.packed_speculative_shapes))
        if config.dp_ep_narrow_enabled:
            memory.update(
                narrow_graphs=sum(1 for name in graphs if name.startswith("narrow-")),
                narrow_prefill_capacities=config.narrow_prefill_capacities,
                narrow_packed_prefill_shapes=config.narrow_packed_prefill_shapes,
                narrow_speculative_shapes=config.narrow_speculative_shapes,
                narrow_packed_speculative_shapes=config.narrow_packed_speculative_shapes,
            )
    split_device_resources = split_buffers.device_resources
    disposable = [tables.buffers(), *split_device_resources]
    if repack_scratch is not None:
        disposable.append(repack_scratch)
    if vision_state is not None:
        disposable.append(vision_state.arena)
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)
    weight_components = ("embedding", "norm", "head", "vision", "draft")
    if weights.replicated_attention is not None:
        weight_components += ("replicated_attention",)
    if weights.narrow is not None:
        weight_components += ("narrow",)
    model = PreparedModel(rebuild_weights=declare_weights(weights, components=weight_components), device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        **tiered_export,
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *storage_ranges(disposable), *completion.zero_ranges(), *tiered.zero_ranges(),
                           *(z for r in ep_runtimes if hasattr(r, "zero_ranges") for z in r.zero_ranges())),
        export_events=tables.events(),
        embedding_catalog=tables.resident_catalog(),
        core_data=tables if rank == 0 else None,
        resources=(scoring, weights, narrow_weights, tables, narrow_tables, narrow_ep_rank, pool, requests, inputs, admission, commands, forwards,
            compiled, stream, graph_pool, session,
            collective, prefill_collective, vocabulary_collective, draft_vocabulary_collective, result_collective, sampling_collective, logprob_collective, kv_collective, context_collective,
            *narrow_collectives.resources(),
            coordinator, speculation, narrow_speculation, confidence,
            *split_device_resources, *split_buffers.host_resources,
            *ep_runtimes,
            vision_state, vision_inputs, vision_prefill, feature_pool, *repack_resources, *tiered.resources()),
        close_resources=tuple(dict.fromkeys(c for c in
            (scoring, sampling_collective, logprob_collective, result_collective, prefill_collective, kv_collective, context_collective, vocabulary_collective, draft_vocabulary_collective,
             *narrow_collectives.close_resources(),
             collective, *ep_runtimes, *tiered.close_resources()) if c is not None)))
    if confidence is not None:
        model.proposal_confidence = confidence.host_view
    return model
