# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bind reference Engram consumers to Helios's single-device row delivery."""

from dataclasses import dataclass
from functools import partial
import math

import torch

from hyperflare_recipes.components.delivered_fp8_projection import (
    DeliveredFP8Projection,
    DeliveredFP8Rows,
    DeliveredFP8SplitRows,
)
from ignition.components.ngram_delivery import publish_requests
from ignition.components.readiness import ReadinessTimings
from ignition.components.state import save_hidden
from ignition.preparation.runtime_core import FileSource
from ignition.preparation.tensor_metadata import record_numeric_tensor

# Cap each exported Engram companion shard below Hugging Face's 64 GB file limit
# with comfortable margin for safetensors headers and alignment padding.
MAX_ENGRAM_PLANE_BYTES = 60_000_000_000


def _rows(inputs):
    return inputs


@torch.library.custom_op(
    "flare::publish_engram_split4",
    mutates_args=("req0", "req1", "req2", "req3", "mb0", "mb1", "mb2", "mb3", "valid0", "valid1"),
)
def _publish_engram_split4(
    hashes: torch.Tensor,
    req0: torch.Tensor,
    req1: torch.Tensor,
    req2: torch.Tensor,
    req3: torch.Tensor,
    mb0: torch.Tensor,
    mb1: torch.Tensor,
    mb2: torch.Tensor,
    mb3: torch.Tensor,
    valid0: torch.Tensor,
    valid1: torch.Tensor,
    sequence: torch.Tensor,
    row_start_l0_p1: int,
    row_start_l1_p1: int,
) -> None:
    from hyperflare_recipes.components.sm103_swizzle_kernel import prepare as prepare_swizzle

    prepare_swizzle(device=hashes.device).launch_publish_engram_split4(
        hashes, req0, req1, req2, req3, mb0, mb1, mb2, mb3,
        valid0, valid1, sequence, row_start_l0_p1, row_start_l1_p1,
    )


@_publish_engram_split4.register_fake
def _publish_engram_split4_fake(
    hashes, req0, req1, req2, req3, mb0, mb1, mb2, mb3,
    valid0, valid1, sequence, row_start_l0_p1, row_start_l1_p1,
):
    pass


@dataclass(frozen=True)
class ReferenceEngramTokens:
    ngrams: torch.Tensor
    prior_history: torch.Tensor
    raw_tokens: torch.Tensor


class ReferenceEngramHistory:
    """Prepare reference n-grams and commit only consumed request tokens.

    History rows belong to native continuation storage. Admission validates
    packed inputs and unique active state rows; sampling supplies counts within
    each request's input length. Each invocation snapshots history before commit,
    so rejected speculative tokens never become persistent context.
    """

    def __init__(self, storage, token_map, *, pad_token_id, max_ngram_size):
        values = tuple(token_map)
        if (storage.ndim != 2 or storage.dtype != torch.int64 or storage.shape[0] < 2
                or type(max_ngram_size) is not int or max_ngram_size < 2
                or storage.shape[1] != max_ngram_size - 1
                or type(pad_token_id) is not int or not 0 <= pad_token_id < len(values)
                or any(type(value) is not int or not 0 <= value <= torch.iinfo(torch.int32).max
                       for value in values)):
            raise ValueError("reference Engram history requires matching continuation and vocabulary geometry")
        self.storage = storage
        self.width = max_ngram_size - 1
        self.pad = values[pad_token_id]
        self.token_map = torch.tensor(values, dtype=torch.int32, device=storage.device)
        record_numeric_tensor(self.token_map)

    @classmethod
    def from_config(cls, storage, config):
        from deepinfer.model_executor.models.v4_modules.engram_metadata import CompressedVocabulary

        cfg = config.engram
        vocabulary = CompressedVocabulary(cfg.tokenizer_name_or_path)
        if len(vocabulary.old2new) != cfg.tokenizer_vocab_size:
            raise ValueError("reference Engram tokenizer differs from the checkpoint vocabulary")
        values = vocabulary.old2new if cfg.enable_tokenizer_compression else range(cfg.tokenizer_vocab_size)
        pad = vocabulary.tokenizer.token_to_id("<｜▁pad▁｜>")
        return cls(storage, values, pad_token_id=pad, max_ngram_size=cfg.engram_max_ngram_size)

    def __call__(self, metadata, *, images_seq_mask=None):
        m = metadata
        if m.token_ids.device != self.storage.device:
            raise ValueError("reference Engram inputs and history must share a device")
        if images_seq_mask is not None and (
                images_seq_mask.shape != m.token_ids.shape or images_seq_mask.dtype != torch.bool
                or images_seq_mask.device != m.token_ids.device):
            raise ValueError("reference Engram image mask must match the packed tokens")
        raw = m.token_ids if images_seq_mask is None else torch.where(images_seq_mask, -1, m.token_ids)
        prior = self.storage[m.state_rows]
        row = torch.arange(raw.numel(), device=raw.device)[:, None]
        lookback = torch.arange(self.width + 1, device=raw.device)[None, :]
        relative = row - m.query_start_loc[m.requests, None] - lookback
        indices = (row - lookback).clamp(0, raw.numel() - 1)
        history = prior[m.requests].gather(1, (relative + self.width).clamp(0, self.width - 1))
        tokens = torch.where(relative >= 0, raw[indices], history)
        exists = (m.positions[:, None] >= lookback) & (m.positions[:, None] >= 0)
        text = (tokens >= 0) & (tokens < self.token_map.numel())
        image_boundary = ((~text) & exists).int().cumsum(1) > 0
        mapped = self.token_map[tokens.clamp(0, self.token_map.numel() - 1)]
        ngrams = torch.where(exists & ~image_boundary, mapped, self.pad)
        return ReferenceEngramTokens(ngrams, prior, raw)

    def commit(self, metadata, counts, prepared):
        """Append accepted input prefixes; zero-count and inactive rows retain bytes."""
        m = metadata
        if (counts.shape != m.lengths.shape or counts.dtype not in (torch.int32, torch.int64)
                or counts.device != m.token_ids.device):
            raise ValueError("reference Engram commit requires one integer count per request")
        columns = torch.arange(self.width, device=m.token_ids.device)
        relative = counts[:, None].long() + columns - self.width
        indices = (m.query_start_loc[:-1, None] + relative).clamp(0, m.token_ids.numel() - 1)
        history = torch.where(relative >= 0, prepared.raw_tokens[indices],
            prepared.prior_history.gather(1, (relative + self.width).clamp(0, self.width - 1)))
        save_hidden(history, self.storage, m.state_rows, counts > 0)


@dataclass(frozen=True)
class _EngramPartition:
    key: int | str
    tag: str
    layer: int
    wire_layer: int
    interval: int
    head_start: int
    head_end: int
    row_start: int
    rows: int
    weight_source: FileSource
    scale_source: FileSource

    @property
    def active_heads(self) -> int:
        return self.head_end - self.head_start


def _partition_head_spans(offsets, primes, total_rows: int, row_bytes: int, max_plane_bytes: int):
    """Split contiguous head row ranges so every partition's weight plane is <= max_plane_bytes."""
    heads = len(primes)
    if (len(offsets) != heads or heads <= 0 or offsets[0] != 0
            or any(primes[i] < 2 for i in range(heads))
            or any(offsets[i + 1] != offsets[i] + primes[i] for i in range(heads - 1))
            or offsets[-1] + primes[-1] != total_rows):
        raise ValueError("Engram head-group partitioning requires contiguous monotonic head offsets and primes >= 2")
    head_bytes = [primes[i] * row_bytes for i in range(heads)]
    if any(b > max_plane_bytes for b in head_bytes):
        raise ValueError("single Engram head exceeds max_plane_bytes")
    total_bytes = total_rows * row_bytes
    if total_bytes <= max_plane_bytes:
        return ((0, heads),)
    target_parts = max(2, math.ceil(total_bytes / max_plane_bytes))
    spans = []
    start = 0
    remaining_bytes = total_bytes
    while start < heads:
        parts_left = max(1, target_parts - len(spans))
        ideal = remaining_bytes / parts_left
        acc = 0
        end = start
        while end < heads:
            nxt = acc + head_bytes[end]
            if end > start and nxt > max_plane_bytes:
                break
            # Keep at least one head per remaining planned partition when possible,
            # and split near the balanced byte target when neither side overflows.
            if (parts_left > 1 and end > start and (heads - end) >= (parts_left - 1)
                    and abs(acc - ideal) <= abs(nxt - ideal)
                    and (remaining_bytes - acc) <= (parts_left - 1) * max_plane_bytes):
                break
            acc = nxt
            end += 1
        spans.append((start, end))
        remaining_bytes -= acc
        start = end
    return tuple(spans)


class ReferenceEngramDelivery:
    """Own compact FP8 planes, mapped request mailboxes and readiness events.

    The caller retains this owner through native drain. ``fetch`` executes only
    during preparation and capture; native graph replay publishes the requests.
    Table files are bound by the native resident-table owner or core exporter.
    Tables whose FP8 weight plane exceeds ``max_plane_bytes`` are partitioned
    across contiguous head groups into multiple native ``EngramTable`` entries
    so every exported companion ``.safetensors`` file stays within 64 GB.
    This binding has no DeepEP allocation or distributed initialization.
    """

    def __init__(self, sources, *, vocabulary, heads, width, capacity, sequence, frame, host_allocator,
                 token_map=None, pad_token_id=2, compressed_vocabulary=None, table_hashes=None,
                 max_plane_bytes: int = MAX_ENGRAM_PLANE_BYTES):
        if (not sources or len(sources) > 64
                or vocabulary <= 0 or heads <= 0 or width <= 0 or width % 128 or capacity <= 0
                or type(max_plane_bytes) is not int or max_plane_bytes <= 0
                or sequence.shape != (1,) or sequence.dtype != torch.int64 or not sequence.is_cuda
                or sequence.device != frame.device):
            raise ValueError("reference Engram delivery requires table geometry and a CUDA submission sequence")
        for weights, scales in sources.values():
            if weights.nbytes <= 0 or weights.nbytes % width or scales.nbytes * 32 != weights.nbytes:
                raise ValueError("reference Engram planes must contain matching FP8 and E8M0 rows")
        self.sources = dict(sources)
        self.vocabulary, self.heads, self.width, self.capacity = vocabulary, heads, width, capacity
        self.max_plane_bytes = max_plane_bytes
        self.token_map = None if token_map is None else tuple(int(v) for v in token_map)
        self.pad_token_id = int(pad_token_id)
        self.compressed_vocabulary = (None if compressed_vocabulary is None else int(compressed_vocabulary))
        self.table_hashes = None if table_hashes is None else dict(table_hashes)
        self.sequence = sequence

        scale_width = width // 32
        partitions = []
        used_wire_layers = {int(layer) for layer in self.sources}
        self._layer_partitions: dict[int, tuple[_EngramPartition, ...]] = {}
        for layer, (weight_src, scale_src) in self.sources.items():
            total_rows = weight_src.nbytes // width
            if weight_src.nbytes <= max_plane_bytes:
                part = _EngramPartition(
                    key=layer,
                    tag=str(layer),
                    layer=int(layer),
                    wire_layer=int(layer),
                    interval=len(partitions),
                    head_start=0,
                    head_end=heads,
                    row_start=0,
                    rows=total_rows,
                    weight_source=weight_src,
                    scale_source=scale_src,
                )
                partitions.append(part)
                self._layer_partitions[layer] = (part,)
            else:
                if self.table_hashes is None or layer not in self.table_hashes:
                    raise ValueError(
                        f"reference Engram table {layer} ({weight_src.nbytes} B) exceeds max_plane_bytes "
                        f"({max_plane_bytes} B) and requires table_hashes for head-group partitioning"
                    )
                hash_meta = self.table_hashes[layer]
                offsets = hash_meta["offsets"]
                primes = hash_meta["primes"]
                if len(offsets) != heads or len(primes) != heads:
                    raise ValueError(f"reference Engram hash metadata differs from table {layer} head count")
                spans = _partition_head_spans(offsets, primes, total_rows, width, max_plane_bytes)
                layer_parts = []
                for part_idx, (h_start, h_end) in enumerate(spans):
                    row_start = int(offsets[h_start])
                    row_end = total_rows if h_end == heads else int(offsets[h_end])
                    part_rows = row_end - row_start
                    if part_idx == 0:
                        wire_layer = int(layer)
                        key: int | str = layer
                        tag = str(layer)
                    else:
                        wire_layer = 1024 + int(layer) * 64 + part_idx
                        while wire_layer in used_wire_layers:
                            wire_layer += 1
                        used_wire_layers.add(wire_layer)
                        tag = f"{layer}_p{part_idx}"
                        key = tag
                    part = _EngramPartition(
                        key=key,
                        tag=tag,
                        layer=int(layer),
                        wire_layer=wire_layer,
                        interval=len(partitions),
                        head_start=h_start,
                        head_end=h_end,
                        row_start=row_start,
                        rows=part_rows,
                        weight_source=FileSource(
                            weight_src.path, weight_src.offset + row_start * width, part_rows * width
                        ),
                        scale_source=FileSource(
                            scale_src.path, scale_src.offset + row_start * scale_width, part_rows * scale_width
                        ),
                    )
                    partitions.append(part)
                    layer_parts.append(part)
                self._layer_partitions[layer] = tuple(layer_parts)

        if len(partitions) > 64:
            raise ValueError("reference Engram delivery exceeds 64 native tables after partitioning")
        self._partitions = tuple(partitions)
        self.timings = ReadinessTimings(frame, len(self._partitions))
        self.planes, self.mailboxes, self.events = {}, {}, {}
        device = sequence.device
        for part in self._partitions:
            weights = torch.zeros((capacity * heads, width), dtype=torch.uint8, device=device)
            scales = torch.zeros((capacity * heads, scale_width), dtype=torch.uint8, device=device)
            hashes = torch.full((capacity, heads), -1, dtype=torch.int64, device=device)
            self.planes[part.key] = weights, scales, hashes
            mailbox = host_allocator(f"reference_engram_{part.tag}", (capacity * heads + 1,), torch.int64)
            mailbox.host_view.zero_()
            self.mailboxes[part.key] = mailbox
            event = torch.cuda.Event(external=True)
            event.record(torch.cuda.current_stream(device))
            self.events[part.key] = event
        from hyperflare_recipes.components.sm103_projection import is_sm103

        self._fast_split4 = False
        if (is_sm103(device) and len(self.sources) == 2 and self.heads == 24
                and len(self._partitions) == 4):
            src_layers = tuple(self.sources)
            p_l0 = self._layer_partitions[src_layers[0]]
            p_l1 = self._layer_partitions[src_layers[1]]
            if (len(p_l0) == 2 and len(p_l1) == 2
                    and p_l0[0].head_start == 0 and p_l0[0].head_end == 12 and p_l0[0].row_start == 0
                    and p_l0[1].head_start == 12 and p_l0[1].head_end == 24
                    and p_l1[0].head_start == 0 and p_l1[0].head_end == 12 and p_l1[0].row_start == 0
                    and p_l1[1].head_start == 12 and p_l1[1].head_end == 24):
                from hyperflare_recipes.components.sm103_swizzle_kernel import prepare as prepare_swizzle

                prepare_swizzle(device=device)
                self._fast_split4 = True

    @property
    def num_tables(self) -> int:
        return len(self._partitions)

    @classmethod
    def export_hash_metadata(cls, config):
        """Extract canonical tokenizer compression and XOR-modulo hash tables on CPU."""
        from deepinfer.model_executor.models.v4_modules.engram_metadata import (
            CompressedVocabulary, NgramHashMapping,
        )

        cfg = config.engram
        vocab = CompressedVocabulary(cfg.tokenizer_name_or_path)
        if len(vocab.old2new) != cfg.tokenizer_vocab_size:
            raise ValueError("reference Engram tokenizer differs from the checkpoint vocabulary")
        token_map = vocab.old2new if cfg.enable_tokenizer_compression else range(cfg.tokenizer_vocab_size)
        compressed_vocab = len(vocab) if cfg.enable_tokenizer_compression else int(cfg.tokenizer_vocab_size)
        pad_id = vocab.tokenizer.token_to_id("<｜▁pad▁｜>")
        mapping = NgramHashMapping(cfg, device="cpu")
        orders = [order for order, count in zip(range(2, int(cfg.engram_max_ngram_size) + 1),
                                                cfg.n_head_per_ngram, strict=True)
                  for _ in range(int(count))]
        table_hashes = {}
        for ordinal, layer in enumerate(mapping.layer_ids):
            table_hashes[int(layer)] = dict(
                method="XOR_MODULO",
                orders=orders,
                multipliers=mapping.ngram_multipliers[ordinal].tolist(),
                primes=mapping.ngram_vocab_sizes[ordinal].flatten().tolist(),
                offsets=mapping.ngram_offsets[ordinal].flatten().tolist(),
            )
        return dict(token_map=tuple(token_map), pad_token_id=int(pad_id),
                    compressed_vocabulary=int(compressed_vocab), table_hashes=table_hashes)

    @classmethod
    def from_checkpoint(cls, checkpoint, config, **kwargs):
        cfg = config.engram
        heads = sum(cfg.n_head_per_ngram)
        widths = {dim // count for dim, count in zip(cfg.n_embed_per_ngram, cfg.n_head_per_ngram, strict=True)}
        if len(widths) != 1:
            raise ValueError("reference Engram delivery requires equal head widths")
        width = widths.pop()
        sources = {}
        for layer in cfg.engram_layer_ids:
            pair = []
            rows = None
            for suffix, columns, dtype in (("weight", width, "F8_E4M3"), ("scale", width // 32, "F8_E8M0")):
                tensor = checkpoint.source.tensors[f"layers.{layer}.engram.embed.{suffix}"]
                if (len(tensor.shape) != 2 or tensor.shape[1] != columns or tensor.dtype != dtype
                        or (rows is not None and tensor.shape[0] != rows)):
                    raise ValueError("reference Engram checkpoint planes differ from configured geometry")
                rows = tensor.shape[0]
                pair.append(FileSource(checkpoint.source.snapshot / tensor.shard, tensor.offset, rows * columns))
            sources[layer] = tuple(pair)
        metadata = cls.export_hash_metadata(config)
        return cls(sources, vocabulary=cfg.tokenizer_vocab_size, heads=heads, width=width, **metadata, **kwargs)

    def bind(self, layers):
        layers = tuple(layers)
        if tuple(layer.layer_id for layer in layers) != tuple(self.sources):
            raise ValueError("reference Engram consumers must match native table order")
        replacements = []
        for layer in layers:
            projection = layer.fused_kv_projection
            if projection.weight.shape[1] != self.heads * self.width:
                raise ValueError("reference Engram projection does not match delivered head geometry")
            parts = self._layer_partitions[layer.layer_id]
            if len(parts) == 1:
                part = parts[0]
                replacements.append(
                    DeliveredFP8Projection(
                        (projection.weight, projection.weight.sf),
                        ready=self.events[part.key],
                        timings=self.timings,
                        interval=part.interval,
                    )
                )
            else:
                replacements.append(
                    DeliveredFP8Projection(
                        (projection.weight, projection.weight.sf),
                        ready_parts=tuple(self.events[p.key] for p in parts),
                        timings=self.timings,
                        intervals=tuple(p.interval for p in parts),
                    )
                )
        for layer, projection in zip(layers, replacements, strict=True):
            layer.fused_kv_projection = projection

    def fetch(self, hashes):
        if (hashes.ndim != 3 or hashes.shape[0] != len(self.sources) or hashes.shape[2] != self.heads
                or not 0 < hashes.shape[1] <= self.capacity or hashes.dtype != torch.int32
                or hashes.device != self.sequence.device):
            raise ValueError("reference Engram hashes exceed prepared native delivery geometry")
        tokens = hashes.shape[1]
        if getattr(self, "_fast_split4", False):
            src_layers = tuple(self.sources)
            p00, p01 = self._layer_partitions[src_layers[0]]
            p10, p11 = self._layer_partitions[src_layers[1]]
            w00, s00, r00 = self.planes[p00.key]
            w01, s01, r01 = self.planes[p01.key]
            w10, s10, r10 = self.planes[p10.key]
            w11, s11, r11 = self.planes[p11.key]
            mb00 = self.mailboxes[p00.key].device_view
            mb01 = self.mailboxes[p01.key].device_view
            mb10 = self.mailboxes[p10.key].device_view
            mb11 = self.mailboxes[p11.key].device_view
            req00, req01, req10, req11 = r00[:tokens], r01[:tokens], r10[:tokens], r11[:tokens]
            valid0 = torch.empty((tokens,), dtype=torch.bool, device=hashes.device)
            valid1 = torch.empty((tokens,), dtype=torch.bool, device=hashes.device)
            _publish_engram_split4(
                hashes.contiguous(), req00, req01, req10, req11,
                mb00, mb01, mb10, mb11, valid0, valid1, self.sequence,
                int(p01.row_start), int(p11.row_start),
            )
            active_count = tokens * 12
            val_w = 12 * self.width
            scl_w = 12 * (self.width // 32)
            in0 = DeliveredFP8SplitRows(
                (w00[:active_count].view(torch.float8_e4m3fn).view(tokens, val_w),
                 w01[:active_count].view(torch.float8_e4m3fn).view(tokens, val_w)),
                (s00[:active_count].view(tokens, scl_w),
                 s01[:active_count].view(tokens, scl_w)),
                valid0,
                (req00, req01),
                (mb00, mb01),
            )
            in1 = DeliveredFP8SplitRows(
                (w10[:active_count].view(torch.float8_e4m3fn).view(tokens, val_w),
                 w11[:active_count].view(torch.float8_e4m3fn).view(tokens, val_w)),
                (s10[:active_count].view(tokens, scl_w),
                 s11[:active_count].view(tokens, scl_w)),
                valid1,
                (req10, req11),
                (mb10, mb11),
            )
            return {src_layers[0]: partial(_rows, in0), src_layers[1]: partial(_rows, in1)}
        hooks = {}
        for index, layer in enumerate(self.sources):
            parts = self._layer_partitions[layer]
            valid = (hashes[index] >= 0).any(dim=1)
            if len(parts) == 1:
                part = parts[0]
                weights, scales, requests = self.planes[part.key]
                requests[:tokens].copy_(hashes[index])
                mailbox = self.mailboxes[part.key].device_view
                publish_requests(requests[:tokens], mailbox, self.sequence)
                inputs = DeliveredFP8Rows(
                    weights[:tokens * self.heads].view(torch.float8_e4m3fn).view(tokens, -1),
                    scales[:tokens * self.heads].view(tokens, -1),
                    valid,
                    requests[:tokens],
                    mailbox,
                )
            else:
                values_parts, scale_parts, hashes_parts, mailbox_parts = [], [], [], []
                for part in parts:
                    weights, scales, requests = self.planes[part.key]
                    active_heads = part.active_heads
                    active_count = tokens * active_heads
                    total_count = tokens * self.heads
                    sub = hashes[index, :, part.head_start:part.head_end]
                    shifted = torch.where(sub >= 0, sub.to(torch.int64) - part.row_start, -1)
                    flat_req = requests.view(-1)
                    flat_req[:active_count].view(tokens, active_heads).copy_(shifted)
                    if active_count < total_count:
                        flat_req[active_count:total_count].fill_(-1)
                    mailbox = self.mailboxes[part.key].device_view
                    publish_requests(requests[:tokens], mailbox, self.sequence)
                    values_parts.append(
                        weights[:active_count].view(torch.float8_e4m3fn).view(tokens, active_heads * self.width)
                    )
                    scale_parts.append(
                        scales[:active_count].view(tokens, active_heads * (self.width // 32))
                    )
                    hashes_parts.append(requests[:tokens])
                    mailbox_parts.append(mailbox)
                inputs = DeliveredFP8SplitRows(
                    tuple(values_parts),
                    tuple(scale_parts),
                    valid,
                    tuple(hashes_parts),
                    tuple(mailbox_parts),
                )
            hooks[layer] = partial(_rows, inputs)
        return hooks

    def buffers(self):
        return {
            **{
                f"engram_{part.tag}_{name}": tensor
                for part in self._partitions
                for name, tensor in zip(("weights", "scales", "hashes"), self.planes[part.key], strict=True)
            },
            **{f"engram_{part.tag}_requests": self.mailboxes[part.key].device_view for part in self._partitions},
            **self.timings.buffers(),
        }

    def export_events(self):
        return {f"engram_{part.tag}_ready": self.events[part.key].cuda_event for part in self._partitions}

    def resident_catalog(self):
        return dict(
            vocabulary=self.vocabulary,
            tables=[
                dict(
                    planes=[
                        dict(
                            segments=[dict(path=str(source.path), offset=source.offset, nbytes=source.nbytes)],
                            row_bytes=row_width,
                        )
                        for source, row_width in zip(
                            (part.weight_source, part.scale_source),
                            (self.width, self.width // 32),
                            strict=True,
                        )
                    ],
                    heads=self.heads,
                    weights=f"engram_{part.tag}_weights",
                    scales=f"engram_{part.tag}_scales",
                    hashes=f"engram_{part.tag}_hashes",
                    event=f"engram_{part.tag}_ready",
                    request=f"engram_{part.tag}_requests",
                )
                for part in self._partitions
            ],
        )

    def export_metadata(self):
        """Describe table geometry, hash functions and checkpoint spans for native export."""
        if (self.token_map is None or self.compressed_vocabulary is None or self.table_hashes is None
                or len(self.token_map) != self.vocabulary
                or set(self.table_hashes) != set(self.sources)):
            raise ValueError("reference Engram export requires complete tokenizer and hash metadata")
        tables = []
        for layer, (weight_source, _) in self.sources.items():
            full_rows = weight_source.nbytes // self.width
            hash_meta = self.table_hashes[layer]
            if (len(hash_meta["orders"]) != self.heads or len(hash_meta["primes"]) != self.heads
                    or len(hash_meta["offsets"]) != self.heads
                    or hash_meta["offsets"][-1] + hash_meta["primes"][-1] != full_rows):
                raise ValueError(f"reference Engram hash metadata differs from table {layer} geometry")
            for part in self._layer_partitions[layer]:
                primes = [
                    int(hash_meta["primes"][h]) if part.head_start <= h < part.head_end else 2
                    for h in range(self.heads)
                ]
                offsets = [
                    int(hash_meta["offsets"][h]) - part.row_start if part.head_start <= h < part.head_end else 0
                    for h in range(self.heads)
                ]
                tables.append(dict(
                    layer=part.wire_layer,
                    rows=part.rows,
                    embedding_width=self.width,
                    scale_block=32,
                    encoding="FP8_E4M3_E8M0",
                    weight_buffer=f"engram_{part.tag}_weights",
                    scale_buffer=f"engram_{part.tag}_scales",
                    hash_buffer=f"engram_{part.tag}_hashes",
                    ready_event=f"engram_{part.tag}_ready",
                    request_buffer=f"engram_{part.tag}_requests",
                    weights=[dict(
                        path=str(part.weight_source.path),
                        offset=part.weight_source.offset,
                        nbytes=part.weight_source.nbytes,
                    )],
                    scales=[dict(
                        path=str(part.scale_source.path),
                        offset=part.scale_source.offset,
                        nbytes=part.scale_source.nbytes,
                    )],
                    hash=dict(
                        method=hash_meta["method"],
                        orders=list(hash_meta["orders"]),
                        multipliers=list(hash_meta["multipliers"]),
                        primes=primes,
                        offsets=offsets,
                    ),
                ))
        return dict(token_map=list(self.token_map), pad_token_id=self.pad_token_id,
                    compressed_vocabulary=self.compressed_vocabulary, tables=tables)
