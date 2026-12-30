# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA vision encoder, publication, and multimodal prefill tests for GLM-5.4."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation.checkpoint import IndexedCheckpoint, _read_header
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.glm54.batch import BatchInputs, PreparedBatch
from hyperflare_recipes.recipes.glm54.contract import VOCABULARY
from hyperflare_recipes.recipes.glm54.generation import PreparedGeneration
from hyperflare_recipes.recipes.glm54.mla import HIDDEN_SIZE
from hyperflare_recipes.recipes.glm54.model import (
    Glm54Config,
    Glm54VisionModel,
    apply_rotary_pos_emb_vision,
)
from hyperflare_recipes.recipes.glm54.pool import ContinuationPool
from hyperflare_recipes.recipes.glm54.speculative import PreparedPrefill, SpeculativePreparation
from hyperflare_recipes.recipes.glm54.stack import DecoderScratch, PreparedGlm54Stack
from hyperflare_recipes.recipes.glm54.state import (
    LAST_MROPE_POSITION_REGION,
    MROPE_DELTA_REGION,
    DecoderMetadata,
)
from hyperflare_recipes.recipes.glm54.vision import (
    PreparedVision,
    VisionMetadata,
    VisionScratch,
    VisionWeights,
    compute_mrope_positions,
)
from hyperflare_recipes.recipes.glm54.vision_state import (
    VISION_OUTPUT_HIDDEN,
    PreparedVisionGeneration,
    VisionInputs,
)
from tests.components.completion_support import completion_outputs

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned SM120/SM121 CUDA device and FLARE_RUN_CUDA_TESTS=1",
)

_ALLOCATOR_KEYS = (
    "allocation.all.allocated",
    "allocation.all.freed",
    "segment.all.allocated",
    "segment.all.freed",
)


def _find_glm54_snapshot() -> Path | None:
    if env_snap := os.environ.get("FLARE_GLM54_SNAPSHOT"):
        candidate = Path(env_snap)
        if candidate.is_dir():
            return candidate
    model = resolve("glm-5.4-nvfp4")
    candidates: list[Path] = []
    if env_hub := os.environ.get("HF_HUB_CACHE"):
        candidates.append(Path(env_hub))
    if env_home := os.environ.get("HF_HOME"):
        candidates.append(Path(env_home) / "hub")
    candidates.extend((Path("/data/cache/huggingface/hub"), Path.home() / ".cache/huggingface/hub"))
    for root in candidates:
        if model.cached(root):
            return model.snapshot(root)
    return None


@pytest.fixture(scope="module")
def vision_manifest() -> IndexedCheckpoint:
    snapshot = _find_glm54_snapshot()
    if snapshot is None:
        pytest.skip("RadixArk/GLM-5.4-NVFP4 checkpoint is not cached locally")
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    files = sorted({shard for name, shard in index.items() if name.startswith("model.visual.")})
    tensors, shards = {}, []
    for filename in files:
        record, entries = _read_header(snapshot / filename, filename)
        assert all(index[name] == filename for name in entries)
        shards.append(record)
        tensors.update(entries)
    return IndexedCheckpoint(snapshot, tensors, tuple(shards))


def _load_reference_vision(manifest: IndexedCheckpoint, device: torch.device) -> Glm54VisionModel:
    """Load all 347 checkpoint BF16 ``model.visual.*`` tensors into a reference module."""
    config = Glm54Config.load(manifest.snapshot).vision_config
    with torch.device("meta"):
        module = Glm54VisionModel(config).eval().requires_grad_(False)
    with DirectWeightLoader(manifest, device, prefixes=("model.visual.",)) as loader:
        for path, _ in list(module.named_parameters()):
            tensor = loader.load_tensor("model.visual." + path)
            parent, _, attr = path.rpartition(".")
            setattr(module.get_submodule(parent), attr, torch.nn.Parameter(tensor, requires_grad=False))
    module.rotary_pos_emb = type(module.rotary_pos_emb)(config).to(device)
    return module


def _reference_attention(
    attn,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    *,
    backend: str,
) -> torch.Tensor:
    seq_len = hidden_states.shape[0]
    qkv = attn.qkv(hidden_states).view(seq_len, 3, attn.num_heads, attn.head_dim)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    q, k = apply_rotary_pos_emb_vision(attn.q_norm(q), attn.k_norm(k), *position_embeddings)
    # Transpose to [1, heads, seq, dim] per packed image span.
    q_h = q.transpose(0, 1).unsqueeze(0)
    k_h = k.transpose(0, 1).unsqueeze(0)
    v_h = v.transpose(0, 1).unsqueeze(0)
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    chunks = []
    offset = 0
    for length in lengths:
        if length <= 0:
            continue
        end = offset + length
        qs, ks, vs = q_h[:, :, offset:end], k_h[:, :, offset:end], v_h[:, :, offset:end]
        if backend == "sdpa":
            out = F.scaled_dot_product_attention(qs, ks, vs)
        elif backend == "eager":
            scale = attn.head_dim**-0.5
            scores = torch.matmul(qs.float(), ks.float().transpose(-1, -2)) * scale
            probs = torch.softmax(scores, dim=-1).to(vs.dtype)
            out = torch.matmul(probs, vs)
        else:
            raise ValueError(f"unsupported backend {backend!r}")
        chunks.append(out.squeeze(0).transpose(0, 1))
        offset = end
    attended = torch.cat(chunks, dim=0).reshape(seq_len, attn.dim)
    return attn.proj(attended)


def _reference_vision_forward(
    module: Glm54VisionModel,
    pixels: torch.Tensor,
    position_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    backend: str = "eager",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Canonical GLM-5.4 vision forward: unclamped SwiGLU and rms_norm_eps=1e-5 throughout."""
    x = pixels.to(dtype)
    x = x.view(-1, 3, 2, 14, 14)
    hidden = module.patch_embed.proj(x).view(-1, module.config.hidden_size)
    rope = module.rotary_pos_emb(hidden, position_ids)
    for block in module.blocks:
        hidden = hidden + _reference_attention(block.attn, block.norm1(hidden), cu_seqlens, rope, backend=backend)
        hidden = hidden + block.mlp(block.norm2(hidden))
    hidden = module.post_layernorm(hidden)
    hidden = hidden.view(-1, 2, 2, module.config.hidden_size).permute(0, 3, 1, 2)
    hidden = module.downsample(hidden).view(-1, module.config.out_hidden_size)
    return module.merger(hidden)


def _make_images(sizes: list[tuple[int, int]], variant: int):
    from PIL import Image
    from transformers.models.glm5_next.image_processing_glm5_next import Glm5NextImageProcessor

    images = []
    for width, height in sizes:
        pixels = bytes(
            component
            for y in range(height)
            for x in range(width)
            for component in ((x * 7 + variant * 31) % 256, (y * 11) % 256, (x + y * 3) % 256)
        )
        images.append(Image.frombytes("RGB", (width, height), pixels))
    return Glm5NextImageProcessor()(images=images, return_tensors="pt")


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))


def _cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float(F.cosine_similarity(actual.float().reshape(-1), expected.float().reshape(-1), dim=0).item())


@dataclass
class _VisionRunner:
    encoder: PreparedVision
    pixels: torch.Tensor
    metadata: VisionMetadata
    output: torch.Tensor

    def __call__(self):
        self.output.copy_(self.encoder(self.pixels.to(torch.bfloat16), self.metadata))
        return self.output


@torch.no_grad()
@pytest.mark.parametrize("capacity", [256, 1024])
def test_glm54_checkpoint_vision_bf16_parity_and_graph_replay(
    vision_manifest: IndexedCheckpoint,
    capacity: int,
):
    """Real RadixArk/GLM-5.4-NVFP4 BF16 vision parity against eager/SDPA with compiled CUDAGraph replay."""
    from transformers.vision_utils import get_vision_position_ids

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False

    config = Glm54Config.load(vision_manifest.snapshot).vision_config
    with torch.device("meta"):
        module = Glm54VisionModel(config).eval().requires_grad_(False)
    with DirectWeightLoader(vision_manifest, device, prefixes=("model.visual.",)) as loader:
        weights = VisionWeights.load(module, loader)
    reference = _load_reference_vision(vision_manifest, device)
    reference_fp32 = _load_reference_vision(vision_manifest, device).float()

    scratch = VisionScratch.allocate(capacity, device)
    metadata = VisionMetadata.allocate(capacity, 2, device)
    pixels = torch.zeros((capacity, 1176), dtype=torch.float32, device=device)
    arena = ScratchArena(device)

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"glm54-vision-{capacity}",
        workload_schema="glm54-vision-v1",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        prepared = PreparedVision(
            module,
            scratch,
            metadata,
            weights,
            session=session,
            projection_workspace=arena,
            attention_workspace=arena,
        )
        prepared.functional(session=session)
        session.tune()
        arena.release_preparation()
        session.freeze()

        runner = _VisionRunner(prepared, pixels, metadata, scratch.output)
        compiled = compile_forward(runner)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            compiled()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            compiled()
        stream.synchronize()

        side = int(capacity**0.5) * 14
        variants = ([(side, side)], [(112, 112), (112, 224)], [(112, 112)])
        for variant, sizes in enumerate(variants):
            batch = _make_images(sizes, variant)
            grid = batch.image_grid_thw
            count = int(batch.pixel_values.shape[0])
            metadata.position_ids.zero_()
            metadata.position_ids[:count].copy_(get_vision_position_ids(grid, 2))
            lengths = grid.prod(-1).cumsum(0).tolist()
            metadata.cu_seqlens.copy_(
                torch.tensor([0, *lengths, *([count] * (2 - len(lengths)))], dtype=torch.int32, device=device)
            )
            metadata.num_patches.fill_(count)
            pixels.fill_(7.0)
            pixels[:count].copy_(batch.pixel_values)

            # Check per-stage parity on the full-capacity single-image case.
            if variant == 0:
                ref_h = reference.patch_embed.proj(pixels[:count].to(torch.bfloat16).view(-1, 3, 2, 14, 14)).view(
                    -1, 1024
                )
                act_patch = prepared.patch_embed(pixels.to(torch.bfloat16))[:count]
                assert _rel_l2(act_patch, ref_h) < 0.01
                rope = reference.rotary_pos_emb(ref_h, metadata.position_ids[:count])
                padded_rope = reference.rotary_pos_emb(pixels.to(torch.bfloat16), metadata.position_ids)
                for idx, (act_blk, ref_blk) in enumerate(zip(prepared.module.blocks, reference.blocks, strict=True)):
                    ref_out = ref_h + _reference_attention(
                        ref_blk.attn, ref_blk.norm1(ref_h), metadata.cu_seqlens, rope, backend="eager"
                    )
                    ref_out = ref_out + ref_blk.mlp(ref_blk.norm2(ref_out))
                    padded_in = torch.zeros((capacity, 1024), dtype=torch.bfloat16, device=device)
                    padded_in[:count].copy_(ref_h)
                    act_out = act_blk(padded_in, cu_seqlens=metadata.cu_seqlens, position_embeddings=padded_rope)[:count]
                    assert _rel_l2(act_out, ref_out) < 0.015, f"block {idx} drifted"
                    ref_h = ref_out

            expected_fp32 = _reference_vision_forward(
                reference_fp32,
                batch.pixel_values.to(device),
                get_vision_position_ids(grid, 2).to(device),
                metadata.cu_seqlens,
                backend="eager",
                dtype=torch.float32,
            )
            expected_eager = _reference_vision_forward(
                reference,
                batch.pixel_values.to(device),
                get_vision_position_ids(grid, 2).to(device),
                metadata.cu_seqlens,
                backend="eager",
            )
            expected_sdpa = _reference_vision_forward(
                reference,
                batch.pixel_values.to(device),
                get_vision_position_ids(grid, 2).to(device),
                metadata.cu_seqlens,
                backend="sdpa",
            )
            bf16_floor = max(_rel_l2(expected_eager, expected_fp32), _rel_l2(expected_sdpa, expected_fp32))
            bf16_cos_floor = min(_cosine(expected_eager, expected_fp32), _cosine(expected_sdpa, expected_fp32))

            # Poison scratch and output, replay captured graph, and assert zero allocator delta.
            if arena.nbytes > 0:
                arena.tensor.fill_(0xA5)
            scratch.output.fill_(float("nan"))
            torch.cuda.synchronize(device)
            before = torch.cuda.memory_stats(device)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            after = torch.cuda.memory_stats(device)
            for key in _ALLOCATOR_KEYS:
                assert before[key] == after[key], f"CUDA allocator {key} changed during vision replay"

            actual = scratch.output[: count // 4].clone()
            assert torch.isfinite(actual).all()
            assert torch.count_nonzero(scratch.output[count // 4 :]) == 0

            # Verify bit-exact padding invariance when trailing unused patches change from 7.0 to 0.0.
            if count < capacity:
                pixels[count:].zero_()
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                torch.testing.assert_close(scratch.output[: count // 4], actual, rtol=0, atol=0)

            rel_fp32 = _rel_l2(actual, expected_fp32)
            cos_fp32 = _cosine(actual, expected_fp32)
            cos_eager = _cosine(actual, expected_eager)
            cos_sdpa = _cosine(actual, expected_sdpa)
            print(
                f"  [vision cap={capacity} var={variant} patches={count}] "
                f"vs_fp32(cos={cos_fp32:.6f}, bf16_ref_cos={bf16_cos_floor:.6f}, "
                f"rel={rel_fp32:.5f}, bf16_ref_rel={bf16_floor:.5f}) "
                f"cos_eager={cos_eager:.6f} cos_sdpa={cos_sdpa:.6f}"
            )
            assert cos_fp32 >= bf16_cos_floor - 0.002, (
                f"BF16 vision cos_fp32 {cos_fp32:.5f} trailed canonical BF16 ref {bf16_cos_floor:.5f}"
            )
            assert rel_fp32 <= bf16_floor + 0.015, (
                f"BF16 vision rel_fp32 {rel_fp32:.5f} exceeded canonical BF16 ref error {bf16_floor:.5f} + 0.015"
            )


@torch.no_grad()
def test_glm54_vision_generation_publication_and_rejection(vision_manifest: IndexedCheckpoint):
    """PreparedVisionGeneration publishes multi-chunk features and rejects malformed/stale inputs cleanly."""
    from transformers.vision_utils import get_vision_position_ids

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    config = Glm54Config.load(vision_manifest.snapshot).vision_config
    with torch.device("meta"):
        module = Glm54VisionModel(config).eval().requires_grad_(False)
    with DirectWeightLoader(vision_manifest, device, prefixes=("model.visual.",)) as loader:
        weights = VisionWeights.load(module, loader)

    capacity = 256
    scratch = VisionScratch.allocate(capacity, device)
    metadata = VisionMetadata.allocate(capacity, 1, device)
    inputs = VisionInputs.allocate(device)
    requests = DeviceRequestState.allocate(device, vocab_size=VOCABULARY, capacity=2)
    batch = BatchInputs.allocate(4, 1, device, capacity=2, prefill_positions=True)
    prefill = PrefillVisionInputs.allocate(4, device)
    state = VisionState(
        batch,
        prefill,
        requests,
        image_token=154854,
        video_token=154855,
        features=128,
        hidden=VISION_OUTPUT_HIDDEN,
        image_slots=1,
    )
    completion = CompletionOutputs.allocate((2, 2, 32), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)
    requests.generation[1], requests.status[1] = 7, 1
    inputs.vision_slot.fill_(1)
    inputs.vision_generation.fill_(7)
    state.feature_slot.zero_()
    arena = ScratchArena(device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-vision-pub",
        workload_schema="glm54-vision-pub-v1",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        encoder = PreparedVision(
            module,
            scratch,
            metadata,
            weights,
            session=session,
            projection_workspace=arena,
            attention_workspace=arena,
        )
        encoder.functional(session=session)
        session.tune()
        arena.release_preparation()
        session.freeze()

        operation = PreparedVisionGeneration(encoder, inputs, state, completion, frame, sequence)
        errors = torch.zeros(1, dtype=torch.int32, device=device)

        def forward():
            output, status = operation.forward()
            scratch.output.copy_(output)
            errors.copy_(status)

        compiled = compile_forward(forward)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            compiled()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            compiled()
        stream.synchronize()

        def replay():
            torch.cuda.synchronize(device)
            before = torch.cuda.memory_stats(device)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            after = torch.cuda.memory_stats(device)
            for key in _ALLOCATOR_KEYS:
                assert before[key] == after[key]

        offset = 0
        for variant, size in enumerate((224, 112)):
            image = _make_images([(size, size)], variant)
            count = int(image.pixel_values.shape[0])
            inputs.vision_pixel_values.fill_(float("nan"))
            inputs.vision_pixel_values[:count].copy_(image.pixel_values)
            inputs.vision_position_ids[:count].copy_(get_vision_position_ids(image.image_grid_thw, 2))
            inputs.vision_num_patches.fill_(count)
            inputs.vision_cu_seqlens[0] = 0
            inputs.vision_cu_seqlens[1] = count
            inputs.vision_feature_offset.fill_(offset)
            requests.status[1] = 1

            expected = operation.forward()[0][: count // 4].clone()
            state.count[1] = offset
            state.arena[:, offset:].fill_(float("nan"))
            replay()
            assert errors.item() == 0
            assert state.generation.tolist() == [0, 7]
            assert state.count.tolist() == [0, offset + count // 4]
            torch.testing.assert_close(
                state.arena[0, offset : offset + count // 4], expected, rtol=0, atol=0
            )
            assert torch.isnan(state.arena[0, offset + count // 4 :]).all()
            offset += count // 4

        # Prefill validation accepts both image (154854) and video (154855) placeholder tokens.
        batch.row_slot_ids[0], batch.row_generations[0] = 1, 7
        batch.token_ids.copy_(torch.tensor([10, 154854, 154855, 12], device=device))
        prefill.vision_token_indices.copy_(torch.tensor([-1, 0, offset - 1, -1], device=device))
        assert bool(state.validate_prefill(batch.token_ids, torch.tensor([4], device=device)).item())

        embedding = torch.ones((4, VISION_OUTPUT_HIDDEN), dtype=torch.bfloat16, device=device)
        state.inject(batch, embedding)
        assert (embedding[0] == 1).all() and (embedding[3] == 1).all()
        torch.testing.assert_close(embedding[1], state.arena[0, 0], rtol=0, atol=0)
        torch.testing.assert_close(embedding[2], state.arena[0, offset - 1], rtol=0, atol=0)

        # Reject non-media token carrying a visual feature index.
        batch.token_ids[1] = 999
        assert not bool(state.validate_prefill(batch.token_ids, torch.tensor([4], device=device)).item())
        batch.token_ids[1] = 154854

        # Reject out-of-bounds feature index.
        prefill.vision_token_indices[2] = offset
        assert not bool(state.validate_prefill(batch.token_ids, torch.tensor([4], device=device)).item())

        # Reject stale generation upload without mutating arena, counts, or active request status.
        before_arena = state.arena.clone()
        requests.generation[1] = 8
        replay()
        assert errors.item() != 0
        assert requests.status[1].item() == 1
        assert state.count.tolist() == [0, offset]
        torch.testing.assert_close(state.arena, before_arena, rtol=0, atol=0, equal_nan=True)


@torch.no_grad()
def test_glm54_multimodal_prefill_mrope_delta_and_chunked_mtp_cuda():
    """End-to-end multimodal prefill injects features, commits 3D mrope_delta & last_mrope_position, and decodes."""
    from tests.recipes.test_glm54_stack_cuda import (
        _get_cached_bundle,
        _make_glm54_config,
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    config = _make_glm54_config()
    weights, _ = _get_cached_bundle(
        config=config,
        device=device,
        base_seed=5460,
        online_mxfp8=True,
        host_embedding=False,
        include_mtp=True,
        quantize_draft=True,
    )

    # Prompt layout (14 tokens total, split into chunk 0 = 8 tokens and chunk 1 = 6 tokens):
    #   [0, 1] text, [2..11] image grid (T=1, H=4, W=10 -> 2x5 = 10 merged tokens, token 154854),
    #   [12, 13] trailing text. Chunk 0 ends at token 7 (mid-image at 3D MRoPE (2, 3, 2))!
    img_id = 154854
    prompt_tokens = torch.tensor(
        [100, 101, *([img_id] * 10), 102, 103],
        dtype=torch.int64,
        device=device,
    )
    mrope_3d, expected_delta = compute_mrope_positions(
        prompt_tokens,
        image_grid_thw=torch.tensor([[1, 4, 10]], dtype=torch.long, device=device),
    )
    assert mrope_3d[:, 7].tolist() == [2, 3, 2]
    assert mrope_3d[:, 13].tolist() == [8, 8, 8]
    assert expected_delta.item() == 9 - 14  # -5

    chunk_cap = 16
    blocks = 4
    pages = 8
    slots = 4
    pool = ContinuationPool.allocate(config, slots=slots, pages=pages, device=device, mtp=True, paged_swa=False)
    requests = DeviceRequestState.allocate(
        device, vocab_size=VOCABULARY, capacity=2, consumed_tokens=pool.consumed_tokens[1:3, 0]
    )
    inputs = BatchInputs.allocate(chunk_cap, blocks, device, capacity=2, prefill_positions=True)
    inputs.request_state_rows[:, 0].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
    prefill_vision = PrefillVisionInputs.allocate(chunk_cap, device)
    vision_state = VisionState(
        inputs,
        prefill_vision,
        requests,
        image_token=154854,
        video_token=154855,
        features=16,
        hidden=HIDDEN_SIZE,
        image_slots=1,
    )
    # Stage distinct non-zero visual features for the 10 image tokens.
    gen = torch.Generator(device=device).manual_seed(5461)
    visual_features = (torch.randn((10, HIDDEN_SIZE), generator=gen, device=device, dtype=torch.bfloat16) * 0.25)
    vision_state.arena[0, :10].copy_(visual_features)
    vision_state.generation[0] = 11
    vision_state.count[0] = 10
    vision_state.feature_slot.fill_(0)

    records = torch.zeros((2, 2, 32), dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)
    completion = completion_outputs(records)
    arena = ScratchArena(device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-synthetic-multimodal",
        workload_schema="glm54-mm-v1",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        prefill_scratch = DecoderScratch.allocate(chunk_cap, blocks, "prefill", device, shard=weights.shard, sample_rows=1)
        decode_scratch = DecoderScratch.allocate(1, blocks, "decode", device, shard=weights.shard, sample_rows=1)
        spec_prep = SpeculativePreparation(
            weights,
            pool,
            requests,
            inputs,
            decode_scratch,
            prefill_scratch,
            session=session,
            workspace=arena,
            completion=completion,
            frame=frame,
            sequence=sequence,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            prefill_tokens=chunk_cap,
            decode_tokens=1,
        )
        meta_prefill = DecoderMetadata.allocate(chunk_cap, 1, blocks, device, samples=1, swa_blocks=1)
        prefill_feedback = torch.empty((chunk_cap, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        prefill_decoder = PreparedGlm54Stack(
            weights,
            prefill_scratch,
            pool.decoder,
            meta_prefill,
            mode="prefill",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="mm_prefill16",
            workspace=arena,
            feedback=prefill_feedback,
            vision=vision_state,
            memory_capacity=pool.memory_capacity,
        )
        prefill_batch = PreparedBatch(
            inputs,
            requests,
            meta_prefill,
            mode="prefill",
            shard=weights.shard,
            pool=pool,
            validate_prefill=vision_state.validate_prefill,
        )
        prefill_gen = PreparedGeneration(
            prefill_decoder,
            prefill_batch,
            completion,
            frame,
            sequence,
            pool=pool,
            runtime=None,
            coordinator=None,
            session=session,
            name="mm_prefill16.gen",
        )
        prefill_op = PreparedPrefill(spec_prep, prefill_gen, "mm_prefill16")

        meta_decode = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=1)
        decode_decoder = PreparedGlm54Stack(
            weights,
            decode_scratch,
            pool.decoder,
            meta_decode,
            mode="decode",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="mm_decode1",
            workspace=arena,
            memory_capacity=pool.memory_capacity,
        )
        decode_batch = PreparedBatch(inputs, requests, meta_decode, mode="decode", shard=weights.shard, pool=pool)
        decode_op = PreparedGeneration(
            decode_decoder,
            decode_batch,
            completion,
            frame,
            sequence,
            pool=pool,
            runtime=None,
            coordinator=None,
            session=session,
            name="mm_decode1.gen",
        )
        spec_prep.release_examples()
        session.tune()
        arena.release_preparation()
        session.freeze()

        def run_prompt_on_slot(slot_idx: int, state_row: int, chunk_slices: list[tuple[int, int]]):
            requests.admit(
                slot_idx,
                RequestAdmission(generation=11, seed=11, temperature=1.0, top_k=1, max_new_tokens=8),
                prompt_tokens.tolist(),
            )
            inputs.page_tables[slot_idx].copy_(torch.tensor([slot_idx * 2, slot_idx * 2 + 1, -1, -1], dtype=torch.int32, device=device))
            spec_prep.draft_tables[slot_idx].copy_(torch.tensor([slot_idx * 2 + 4, slot_idx * 2 + 5, -1, -1], dtype=torch.int32, device=device))
            inputs.row_slot_ids[0] = slot_idx
            inputs.row_generations[0] = 11
            inputs.live_rows[0] = 1
            vision_state.generation[slot_idx] = 11
            vision_state.count[slot_idx] = 10

            last_out = None
            for idx, (start, end) in enumerate(chunk_slices):
                length = end - start
                inputs.query_lengths[0] = length
                inputs.token_ids.zero_()
                inputs.token_ids[:length].copy_(prompt_tokens[start:end])
                inputs.prefill_positions.fill_(-1)
                inputs.prefill_positions[:length].copy_(mrope_3d[:, start:end].transpose(0, 1))
                prefill_vision.vision_token_indices.fill_(-1)
                for pos in range(start, end):
                    if 2 <= pos < 12:
                        prefill_vision.vision_token_indices[pos - start] = pos - 2
                inputs.sample_enabled[0] = 1 if idx == len(chunk_slices) - 1 else 0
                last_out = prefill_op.forward()
                if idx == 0 and len(chunk_slices) > 1:
                    # Mid-image chunk 0 boundary must save exact 3D coordinate [2, 3, 2] for MTP chunk 1!
                    saved_pos = pool.reserved_region(LAST_MROPE_POSITION_REGION)[state_row].tolist()
                    assert saved_pos == [2, 3, 2], f"expected mid-image last_mrope_position [2, 3, 2], got {saved_pos}"
            return last_out

        # Slot 0: single 14-token prefill chunk; Slot 1: split across mid-image boundary (8 + 6).
        out_single = run_prompt_on_slot(0, 1, [(0, 14)])
        out_chunked = run_prompt_on_slot(1, 2, [(0, 8), (8, 14)])

        # Both slots must commit exact mrope_delta = -5 and final last_mrope_position = [8, 8, 8].
        deltas = pool.reserved_region(MROPE_DELTA_REGION)
        assert deltas[1, 0].item() == expected_delta.item()
        assert deltas[2, 0].item() == expected_delta.item()
        assert pool.reserved_region(LAST_MROPE_POSITION_REGION)[1].tolist() == [8, 8, 8]
        assert pool.reserved_region(LAST_MROPE_POSITION_REGION)[2].tolist() == [8, 8, 8]

        # Single-chunk and mid-image two-chunk prefill logits must closely agree under online MXFP8.
        cos_prefill = float(
            F.cosine_similarity(out_single.logits.float().reshape(-1), out_chunked.logits.float().reshape(-1), dim=0)
        )
        assert cos_prefill > 0.995, f"single vs chunked multimodal prefill cosine {cos_prefill:.5f}"

        # Layer-78 MTP draft KV cache slot 7 (written across chunk boundary) must match single-chunk slot 7.
        draft_cache = pool.draft.cache
        slot7_single = draft_cache[4, 7]
        slot7_chunked = draft_cache[6, 7]
        from tests.recipes.test_glm54_stack_cuda import _dequantize_glm_nsa_records

        dq_single = _dequantize_glm_nsa_records(slot7_single)
        dq_chunked = _dequantize_glm_nsa_records(slot7_chunked)
        cos_slot7 = float(F.cosine_similarity(dq_single, dq_chunked, dim=0))
        assert cos_slot7 > 0.995, f"chunk-boundary MTP draft latent cosine {cos_slot7:.5f}"

        # Decode the same next token on both slots: mrope_positions must equal 14 + (-5) = 9 across all 3 axes.
        sampled_pair = requests.pending_token[:2].tolist()
        requests.pending_token[1] = requests.pending_token[0]
        decode_outs = []
        for slot_idx in (0, 1):
            inputs.row_slot_ids[0] = slot_idx
            inputs.row_generations[0] = 11
            inputs.live_rows[0] = 1
            inputs.sample_enabled[0] = 1
            out = decode_op.forward()
            assert out.metadata.indexed.positions[0].item() == 14
            assert out.metadata.indexed.mrope_positions[:, 0].tolist() == [9, 9, 9]
            decode_outs.append(out.logits.clone())
        cos_decode = float(
            F.cosine_similarity(decode_outs[0].float().reshape(-1), decode_outs[1].float().reshape(-1), dim=0)
        )
        print(
            f"  [mm stack] sampled={sampled_pair} cos_prefill={cos_prefill:.6f} "
            f"cos_slot7_mtp={cos_slot7:.6f} cos_decode={cos_decode:.6f}"
        )
        assert cos_decode > 0.995, f"single vs chunked multimodal decode cosine {cos_decode:.5f}"

        # Verify visual feature injection genuinely affects model logits by zeroing arena features.
        vision_state.arena[0, :10].zero_()
        out_zero_vis = run_prompt_on_slot(0, 1, [(0, 14)])
        cos_vs_zero_vis = float(
            F.cosine_similarity(out_single.logits.float().reshape(-1), out_zero_vis.logits.float().reshape(-1), dim=0)
        )
        assert cos_vs_zero_vis < 0.99, (
            f"visual injection had unexpectedly small logit impact (cos={cos_vs_zero_vis:.5f})"
        )

        # Fault rejection: bad visual feature index fails prefill without mutating consumed_tokens or mrope_delta.
        requests.consumed_tokens[0] = 0
        requests.pending_token[0] = -1
        requests.status[0] = 1
        requests.error_code[0] = 0
        deltas[1, 0] = 0
        inputs.row_slot_ids[0] = 0
        inputs.query_lengths[0] = 4
        inputs.token_ids[:4].copy_(torch.tensor([100, img_id, 102, 103], dtype=torch.int64, device=device))
        prefill_vision.vision_token_indices[:4].copy_(torch.tensor([-1, 15, -1, -1], dtype=torch.int32, device=device))
        prefill_op.forward()
        assert requests.status[0].item() == 3
        assert requests.error_code[0].item() == 32
        assert requests.consumed_tokens[0].item() == 0
        assert deltas[1, 0].item() == 0


@torch.no_grad()
def test_glm54_vision_scratch_graph_buffer_pool_cuda_aliasing_and_graph_parity():
    """Aliased VisionScratch + DecoderScratch saves GPU memory and matches unaliased CUDAGraph vision output."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA device")
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from ignition.preparation.scratch import GraphBufferPool

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False

    # 1. Verify real GPU VRAM savings from GraphBufferPool aliasing at production geometry (TP=4).
    shard = TensorParallelShard(0, 4)
    patches, prefill_tokens, decode_tokens, blocks = 4096, 512, 32, 64
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated(device)
    sep_v = VisionScratch.allocate(patches, device)
    sep_p = DecoderScratch.allocate(prefill_tokens, blocks, "prefill", device, shard=shard, sample_rows=1)
    sep_d = DecoderScratch.allocate(decode_tokens, blocks, "decode", device, shard=shard, sample_rows=decode_tokens)
    separate_bytes = torch.cuda.memory_allocated(device) - base_alloc
    del sep_v, sep_p, sep_d
    torch.cuda.empty_cache()

    base_pooled = torch.cuda.memory_allocated(device)
    pool = GraphBufferPool(device, chunk_bytes=2 << 20)
    dec_buf = pool.cursor()
    pooled_v = VisionScratch.allocate(patches, device, buffers=pool.cursor())
    pooled_p = DecoderScratch.allocate(
        prefill_tokens, blocks, "prefill", device, shard=shard, sample_rows=1, buffers=dec_buf
    )
    pooled_d = DecoderScratch.allocate(
        decode_tokens, blocks, "decode", device, shard=shard, sample_rows=decode_tokens, buffers=dec_buf
    )
    pooled_bytes = torch.cuda.memory_allocated(device) - base_pooled
    assert pooled_bytes < separate_bytes, (
        f"expected aliased GPU scratch ({pooled_bytes}) < separate GPU scratch ({separate_bytes})"
    )
    assert (
        {getattr(pooled_v, f).untyped_storage().data_ptr() for f in pooled_v.__dataclass_fields__}
        & {pooled_p.embedding.untyped_storage().data_ptr(), pooled_p.mla.query.untyped_storage().data_ptr()}
    )

    # 2. Verify functional PreparedVision captured into a CUDAGraph produces identical output
    # whether declared from aliased GraphBufferPool VisionScratch or standalone VisionScratch.
    capacity = 64
    cfg = Glm54Config().vision_config
    gen = torch.Generator(device=device).manual_seed(2026)
    with torch.device("meta"):
        ref_mod = Glm54VisionModel(cfg).eval().requires_grad_(False)
    parameters: dict[str, torch.Tensor] = {}
    projections: dict[str, torch.Tensor] = {}
    for path, param in ref_mod.named_parameters():
        parent, _, attr = path.rpartition(".")
        if path == "downsample.weight":
            continue
        tensor = (
            torch.ones(param.shape, dtype=torch.bfloat16, device=device)
            if "norm" in path and attr == "weight"
            else (
                torch.zeros(param.shape, dtype=torch.bfloat16, device=device)
                if attr == "bias"
                else torch.randn(param.shape, dtype=torch.bfloat16, device=device, generator=gen) * 0.02
            )
        )
        if attr == "weight" and isinstance(ref_mod.get_submodule(parent), torch.nn.Linear):
            projections[path.removesuffix(".weight")] = tensor
        else:
            parameters[path] = tensor
    downsample = torch.randn((6144, 4096), dtype=torch.bfloat16, device=device, generator=gen) * 0.02
    weights = VisionWeights(parameters=parameters, projections=projections, downsample=downsample)

    pixels = torch.randn((capacity, 1176), dtype=torch.float32, device=device, generator=gen) * 0.1
    pos_ids = torch.zeros((capacity, 2), dtype=torch.int64, device=device)
    pos_ids[:, 0] = torch.arange(capacity, device=device) // 8
    pos_ids[:, 1] = torch.arange(capacity, device=device) % 8
    cu = torch.tensor([0, capacity], dtype=torch.int32, device=device)
    num_patches = torch.tensor([capacity], dtype=torch.int32, device=device)

    def run_graph(
        aliased: bool,
        *,
        shared_vision: VisionScratch | None = None,
        shared_prefill: DecoderScratch | None = None,
        shared_decode: DecoderScratch | None = None,
    ) -> torch.Tensor:
        arena = ScratchArena(device)
        meta = VisionMetadata.allocate(capacity, 1, device)
        with torch.device("meta"):
            mod = Glm54VisionModel(cfg).eval().requires_grad_(False)
        if aliased:
            assert shared_vision is not None
            decl_scratch = shared_vision.rows(capacity)
        else:
            decl_scratch = VisionScratch.allocate(capacity, device)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"glm54-vision-alias-{int(aliased)}",
            workload_schema="glm54-vision-alias-v1",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            session.register_scratch(arena)
            encoder = PreparedVision(
                mod,
                decl_scratch,
                meta,
                weights,
                session=session,
                name="vision64",
                projection_workspace=arena,
                attention_workspace=arena,
            )
            encoder.functional(session=session)
            # Corrupt aliased decoder BF16 memory before tuning/capture to verify functional
            # execution has zero runtime dependency on the aliased declaration scratch.
            if aliased:
                assert shared_prefill is not None and shared_decode is not None
                shared_prefill.embedding.fill_(123.0)
                shared_decode.embedding.fill_(-456.0)
            session.tune()
            arena.release_preparation()
            session.freeze()

            out = torch.full((capacity // 4, VISION_OUTPUT_HIDDEN), float("nan"), dtype=torch.bfloat16, device=device)
            runner = _VisionRunner(encoder, pixels, meta, out)
            compiled = compile_forward(runner)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                compiled()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                compiled()
            stream.synchronize()
            meta.position_ids.copy_(pos_ids)
            meta.cu_seqlens.copy_(cu)
            meta.num_patches.copy_(num_patches)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            return out.clone()

    out_unaliased = run_graph(aliased=False)
    out_aliased = run_graph(
        aliased=True,
        shared_vision=pooled_v,
        shared_prefill=pooled_p,
        shared_decode=pooled_d,
    )
    assert torch.isfinite(out_aliased).all()
    torch.testing.assert_close(out_aliased, out_unaliased, rtol=0.0, atol=0.0)


@torch.no_grad()
def test_glm54_vision_decoder_scratch_pool_retires_completely_after_tune():
    """Real PreparedVision + PreparedGlmNsaLatentCacheWriter release all pooled BF16 chunks before scratch_pool.retire()."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA device")
    import gc
    from torch.multiprocessing.reductions import StorageWeakRef
    from hyperflare_recipes.components.collectives import release_preparation_session_owners
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.sparse_mla import PreparedGlmNsaLatentCacheWriter
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.scratch import GraphBufferPool

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    capacity = 64
    cfg = Glm54Config().vision_config
    gen = torch.Generator(device=device).manual_seed(2027)
    with torch.device("meta"):
        ref_mod = Glm54VisionModel(cfg).eval().requires_grad_(False)
    parameters: dict[str, torch.Tensor] = {}
    projections: dict[str, torch.Tensor] = {}
    for path, param in ref_mod.named_parameters():
        parent, _, attr = path.rpartition(".")
        if path == "downsample.weight":
            continue
        tensor = (
            torch.ones(param.shape, dtype=torch.bfloat16, device=device)
            if "norm" in path and attr == "weight"
            else (
                torch.zeros(param.shape, dtype=torch.bfloat16, device=device)
                if attr == "bias"
                else torch.randn(param.shape, dtype=torch.bfloat16, device=device, generator=gen) * 0.02
            )
        )
        if attr == "weight" and isinstance(ref_mod.get_submodule(parent), torch.nn.Linear):
            projections[path.removesuffix(".weight")] = tensor
        else:
            parameters[path] = tensor
    downsample = torch.randn((6144, 4096), dtype=torch.bfloat16, device=device, generator=gen) * 0.02
    weights = VisionWeights(parameters=parameters, projections=projections, downsample=downsample)

    kv_cache = torch.zeros((4, 64, 656), dtype=torch.uint8, device=device)
    slots = torch.arange(capacity, dtype=torch.int32, device=device)
    meta = VisionMetadata.allocate(capacity, 1, device)
    shard = TensorParallelShard(0, 1)

    with CoreStorage(rank=0, world=1, device=0) as core_storage:
        arena = ScratchArena(device)
        scratch_pool = core_storage.scratch_pool()
        graph_buffers = GraphBufferPool(device, chunk_bytes=2 << 20)
        decoder_buffers = graph_buffers.cursor()
        with scratch_pool:
            vision_storage = VisionScratch.allocate(512, device, buffers=graph_buffers.cursor())
            prefill_storage = DecoderScratch.allocate(
                capacity, 4, "prefill", device, shard=shard, sample_rows=1, buffers=decoder_buffers
            )
            decode_storage = DecoderScratch.allocate(
                16, 4, "decode", device, shard=shard, sample_rows=16, buffers=decoder_buffers
            )
        chunk_refs = [
            StorageWeakRef(chunk.untyped_storage())
            for chunks in graph_buffers.chunks.values()
            for chunk in chunks
        ]
        assert chunk_refs, "expected GraphBufferPool backing chunks inside CoreStorage.scratch_pool()"

        with RecordedPreparationSession(
            device=device,
            checkpoint="glm54-retire-check",
            workload_schema="glm54-retire-v1",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            session.register_scratch(arena)
            with torch.device("meta"):
                mod = Glm54VisionModel(cfg).eval().requires_grad_(False)
            encoder = PreparedVision(
                mod,
                vision_storage.rows(capacity),
                meta,
                weights,
                session=session,
                name="vision64",
                projection_workspace=arena,
                attention_workspace=arena,
            )
            encoder.functional(session=session)
            writer = PreparedGlmNsaLatentCacheWriter(
                prefill_storage.mla.latent,
                prefill_storage.mla.k_pe,
                kv_cache,
                slots,
                session=session,
                name="prefill64.layer0.writer",
            )
            writer.functional(session=session)

            # Mirror bootstrap.py:1229-1276 (non-DCP, before session.freeze()).
            del vision_storage, prefill_storage, decode_storage, decoder_buffers, graph_buffers
            torch.cuda.empty_cache()

            session.tune()
            arena.release_preparation()
            release_preparation_session_owners(session)
            gc.collect()
            torch.cuda.empty_cache()

            # Every pooled GraphBufferPool chunk must already have zero live owners BEFORE retire()
            # while encoder, writer, and the unfrozen session all stay alive.
            alive_chunks = sum(not ref.expired() for ref in chunk_refs)
            assert alive_chunks == 0, f"{alive_chunks}/{len(chunk_refs)} pooled scratch chunks stayed pinned"

            scratch_pool.retire()
            torch.cuda.synchronize(device)
            stats = scratch_pool.stats() if hasattr(scratch_pool, "stats") else None
            if isinstance(stats, dict) and "reserved_bytes.all.current" in stats:
                assert stats["reserved_bytes.all.current"] == 0
            # Keep encoder and writer live past the assertions so GC cannot prematurely drop them.
            assert encoder is not None and writer is not None
