# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, planning, image-spec, and SM120 CUDA graph parity tests for MiniCPM-o 5.5 vision."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path

from google.protobuf.json_format import ParseDict
import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.image_specs import minicpmo_image_spec
from hyperflare_recipes.components.paged_batch import RotaryBatchInputs
from hyperflare_recipes.recipes import recipes as official_recipes, resolve
from hyperflare_recipes.recipes.minicpmo import contract as minicpmo_contract
from hyperflare_recipes.recipes.minicpmo.audio_state import AudioState, PrefillAudioInputs
from hyperflare_recipes.recipes.minicpmo.config import (
    AUDIO_TOKEN_ID,
    ModelConfig,
    PAGE_TOKENS,
    VISION_FEATURES_PER_REQUEST,
    VISION_HEADS,
    VISION_HIDDEN_SIZE,
    VISION_IMAGE_SIZE,
    VISION_INSERT_LAYER_ID,
    VISION_INTERMEDIATE_SIZE,
    VISION_LAYERS,
    VISION_MAX_SLICE_NUMS,
    VISION_MERGE_KERNEL_SIZE,
    VISION_MERGER_TIMES,
    VISION_NUM_CHANNELS,
    VISION_PATCHES_PER_FEATURE,
    VISION_PATCH_CAPACITIES,
    VISION_PATCH_FEATURES,
    VISION_PATCH_SIZE,
    VISION_POSITION_GRID_SIZE,
    VISION_SCALE_RESOLUTION,
    VISION_TOKEN_ID,
    VISION_UPLOAD_BYTES,
    VISION_VPM_BYTES,
    VISION_WINDOW_KERNEL_SIZE,
    matches_supported_vision_contract,
    supports_vision_config,
    vision_resampler_bytes,
    vision_slot_bytes,
    vision_tower_bytes,
)
from hyperflare_recipes.recipes.minicpmo.pool import ContinuationPool
from hyperflare_recipes.recipes.minicpmo.recipe import (
    FP8_IMAGE_STATE_ROW_BYTES,
    FP8_PAGE_BYTES,
    FP8_STATE_ROW_BYTES,
    RECIPE,
    VISION_BYTES,
    VISION_SLOT_BYTES,
)
from hyperflare_recipes.recipes.minicpmo.vision import (
    PreparedVision,
    VisionMetadata,
    VisionScratch,
    VisionWeights,
)
from hyperflare_recipes.recipes.minicpmo.vision_state import (
    FEATURES,
    PATCH_CAPACITIES,
    PreparedVisionGeneration,
    VisionInputs,
)
from hyperflare_recipes.recipes.minicpmo.weights import _MiniCPMOWeightLoader, should_load_vision
from ignition import planning
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation import runtime_core_pb2 as wire
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

FLARE_CACHE_HUB = Path.home() / ".cache/huggingface/hub"


def _vision_config_dict() -> dict:
    return {
        "model_type": "minicpmv4_7_vision",
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": VISION_HIDDEN_SIZE,
        "image_size": VISION_IMAGE_SIZE,
        "insert_layer_id": VISION_INSERT_LAYER_ID,
        "intermediate_size": VISION_INTERMEDIATE_SIZE,
        "layer_norm_eps": 1e-6,
        "num_attention_heads": VISION_HEADS,
        "num_channels": VISION_NUM_CHANNELS,
        "num_hidden_layers": VISION_LAYERS,
        "patch_size": VISION_PATCH_SIZE,
        "window_kernel_size": list(VISION_WINDOW_KERNEL_SIZE),
    }


def _raw_with_vision() -> dict:
    from .test_minicpmo import _synthetic_raw_config

    raw = _synthetic_raw_config()
    raw["init_vision"] = True
    raw["mrope_mode"] = "canvas"
    raw["downsample_mode"] = "16x"
    raw["drop_vision_last_layer"] = False
    raw["insert_layer_id"] = VISION_INSERT_LAYER_ID
    raw["merge_kernel_size"] = list(VISION_MERGE_KERNEL_SIZE)
    raw["merger_times"] = VISION_MERGER_TIMES
    raw["vision_config"] = _vision_config_dict()
    return raw


def test_minicpmo_vision_config_and_byte_budget():
    from .test_minicpmo import _synthetic_raw_config

    cfg_vision = ModelConfig.from_dict(_raw_with_vision())
    assert supports_vision_config(cfg_vision)
    assert cfg_vision.vision_token_id == VISION_TOKEN_ID == 248_077
    assert VISION_TOKEN_ID != AUDIO_TOKEN_ID
    assert vision_resampler_bytes(2048) == 61_373_440
    assert vision_tower_bytes(2048) == VISION_VPM_BYTES + 61_373_440 == 1_105_972_064
    assert vision_slot_bytes(2048) == VISION_FEATURES_PER_REQUEST * 2048 * 2 == 33_554_432
    assert VISION_BYTES == 1_105_972_064 + VISION_UPLOAD_BYTES
    assert VISION_SLOT_BYTES == 33_554_432

    cfg_text_only = ModelConfig.from_dict(_synthetic_raw_config())
    assert not supports_vision_config(cfg_text_only)
    assert not should_load_vision(cfg_text_only, {"vpm.post_layernorm.weight"})
    assert should_load_vision(cfg_vision, {}, include_vision=True)
    assert not should_load_vision(cfg_vision, {}, include_vision=False)

    hub = Path(os.environ.get("HF_HUB_CACHE", str(FLARE_CACHE_HUB)))
    snap = resolve("minicpm-o-5.5").snapshot(hub)
    if (snap / "config.json").is_file():
        real_cfg = ModelConfig.load(snap)
        assert supports_vision_config(real_cfg)
        manifest = inspect_indexed_checkpoint(snap)
        vpm_bytes = sum(t.nbytes for n, t in manifest.tensors.items() if n.startswith("vpm."))
        res_bytes = sum(t.nbytes for n, t in manifest.tensors.items() if n.startswith("resampler."))
        assert vpm_bytes == VISION_VPM_BYTES
        assert res_bytes == vision_resampler_bytes(2048)
        assert vpm_bytes + res_bytes == vision_tower_bytes(2048)

    assert not matches_supported_vision_contract({**_vision_config_dict(), "num_hidden_layers": 24})
    assert not matches_supported_vision_contract({**_vision_config_dict(), "hidden_size": 1024})
    assert not matches_supported_vision_contract(_vision_config_dict(), downsample_mode="4x")
    assert not matches_supported_vision_contract(_vision_config_dict(), drop_vision_last_layer=True)
    assert not matches_supported_vision_contract(_vision_config_dict(), mrope_mode="vanilla")


def test_minicpmo_image_spec_extracts_real_checkpoint_sliced_canvas_settings():
    hub = Path(os.environ.get("HF_HUB_CACHE", str(FLARE_CACHE_HUB)))
    snap = resolve("minicpm-o-5.5").snapshot(hub)
    if not (snap / "preprocessor_config.json").is_file():
        pytest.skip("MiniCPM-o 5.5 snapshot is not cached locally")

    prepared = prepare_frontend(
        snap,
        eos_token_ids=[248046, 248044, 248101],
        image_spec=minicpmo_image_spec(snap),
    )
    proto = ParseDict(prepared, wire.FrontendSettings())
    assert proto.image.WhichOneof("profile") == "sliced_canvas"
    sc = proto.image.sliced_canvas
    assert sc.patch_size == VISION_PATCH_SIZE == 14
    assert sc.spatial_merge_size == 4
    assert sc.scale_resolution == VISION_SCALE_RESOLUTION == 448
    assert sc.max_slice_nums == VISION_MAX_SLICE_NUMS == 9
    assert sc.position_grid_size == VISION_POSITION_GRID_SIZE == 70
    assert list(sc.image_mean) == pytest.approx([0.5, 0.5, 0.5])
    assert list(sc.image_std) == pytest.approx([0.5, 0.5, 0.5])
    assert sc.placeholder_text == "<image>./</image>"
    assert sc.image_token == "<unk>"
    assert sc.image_start_token == "<image>"
    assert sc.image_end_token == "</image>"
    assert sc.slice_start_token == "<slice>"
    assert sc.slice_end_token == "</slice>"
    assert sc.image_id_start_token == "<image_id>"
    assert sc.image_id_end_token == "</image_id>"


def test_minicpmo_unified_omni_contract_and_planning():
    raw = _raw_with_vision()
    cfg = ModelConfig.from_dict(raw)
    pool = ContinuationPool.for_model(cfg, slots=3, pages=4, device="cpu", rotary_offset=True)
    buffers: dict[str, torch.Tensor] = {}

    vision_fields = (
        "vision_pixel_values",
        "vision_position_ids",
        "vision_cu_seqlens",
        "vision_num_patches",
        "vision_slot",
        "vision_generation",
        "vision_feature_offset",
        "vision_feature_slot",
    )
    audio_fields = (
        "audio_tensor",
        "audio_length",
        "audio_feature_slot",
        "audio_slot",
        "audio_generation",
    )
    prefill_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "page_tables",
        "token_ids",
        "query_lengths",
        "prefill_positions",
        "vision_token_indices",
        "vision_feature_slot",
        "audio_feature_slots",
        "sampling_temperatures",
        "sampling_top_k",
        "sampling_top_p",
        "sampling_min_p",
        "sampling_seeds",
        "sampling_presence_penalties",
        "sampling_frequency_penalties",
        "sampling_repetition_penalties",
        "sampling_grammar_mask",
    )
    decode_fields = tuple(
        f
        for f in prefill_fields
        if f not in ("prefill_positions", "vision_token_indices", "vision_feature_slot", "audio_feature_slots")
    )

    signatures = {
        **{
            f"vision{cap}": GraphSignature("vision", 1, cap, vision_fields, speculation_enabled=None)
            for cap in PATCH_CAPACITIES
        },
        "audio_encode": GraphSignature("audio_encode", 1, 1, audio_fields, speculation_enabled=None),
        "prefill1024": GraphSignature("prefill", 1, 1024, prefill_fields, speculation_enabled=False),
        "terminal_prefill1024": GraphSignature("terminal_prefill", 1, 1024, prefill_fields, speculation_enabled=False),
        "decode1": GraphSignature("decode", 1, 1, decode_fields, speculation_enabled=False),
    }

    contract_dict = minicpmo_contract.prepare(
        signatures,
        buffers,
        pool,
        audio=True,
        audio_slots=4,
        vision=True,
        image_slots=4,
    )
    proto = ParseDict(contract_dict, wire.ModelContract())
    assert proto.frontend.image_preparation == wire.SLICED_CANVAS_IMAGE_PREPARATION
    assert proto.frontend.image_layout == wire.SLICED_CANVAS_IMAGE_LAYOUT
    assert proto.frontend.position_dimensions == 3
    assert proto.frontend.image_tokens.feature_token == VISION_TOKEN_ID
    assert proto.vision.feature_slots == 4
    assert proto.vision.features_per_request == FEATURES
    assert proto.vision.patches_per_feature == VISION_PATCHES_PER_FEATURE == 16
    assert proto.vision.patch_features == VISION_PATCH_FEATURES == 588
    assert list(proto.vision.patch_capacities) == list(VISION_PATCH_CAPACITIES)
    assert proto.audio_input.feature_slots == 4

    # Verify RankCosts planning for default omni (vision + audio) vs --language-model-only.
    model = resolve("minicpm-o-5.5")
    gpu_96g = (planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0)),)
    plan_omni = planning.fit(model.recipe, model.checkpoint, gpu_96g, parameters=RECIPE.parameters, reserve_bytes=0)
    assert plan_omni.fits
    assert plan_omni.costs.vision_bytes == VISION_BYTES
    assert plan_omni.costs.state_row_bytes == FP8_IMAGE_STATE_ROW_BYTES

    lmonly_params = replace(
        RECIPE.parameters,
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
    )
    plan_lmonly = planning.fit(model.recipe, model.checkpoint, gpu_96g, parameters=lmonly_params, reserve_bytes=0)
    assert plan_lmonly.fits
    assert plan_lmonly.costs.state_row_bytes == FP8_STATE_ROW_BYTES
    assert plan_omni.costs.graph_bytes - plan_lmonly.costs.graph_bytes == VISION_BYTES + 4 * VISION_SLOT_BYTES
    assert plan_lmonly.pages > plan_omni.pages

    rank_cost = RECIPE.checkpoints[0].ranks[1]
    assert rank_cost.state_row_bytes == FP8_STATE_ROW_BYTES
    assert rank_cost.image_state_row_bytes == FP8_IMAGE_STATE_ROW_BYTES == FP8_STATE_ROW_BYTES + 256
    assert rank_cost.page_bytes == FP8_PAGE_BYTES


def _nearest_position_ids_cpu(grid_h: int, grid_w: int, side: int = VISION_POSITION_GRID_SIZE) -> np.ndarray:
    step = 1.0 / float(side)
    count = int(np.ceil((1.0 - step) / step))
    boundaries = np.array([np.float32(step + k * step) for k in range(count)], dtype=np.float32)

    def bucket(length: int) -> np.ndarray:
        coords = np.arange(length, dtype=np.float32) / np.float32(length)
        return np.minimum(np.searchsorted(boundaries, coords, side="right"), side - 1)

    bh = bucket(grid_h)
    bw = bucket(grid_w)
    return (bh[:, None] * side + bw[None, :]).astype(np.int64)


def _pack_view_hierarchical(
    strip: torch.Tensor,
    grid_h: int,
    grid_w: int,
    view_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a ``[3, 14, num_patches * 14]`` patch strip into ``(r, c, wy, wx, dy, dx)`` order matching Helios ``SlicedCanvas``."""
    p = VISION_PATCH_SIZE
    pos_2d = torch.from_numpy(_nearest_position_ids_cpu(grid_h, grid_w))
    patches_grid = (
        strip.reshape(3, p, grid_h * grid_w, p)
        .permute(2, 0, 1, 3)
        .reshape(grid_h, grid_w, VISION_PATCH_FEATURES)
    )
    rh, cw = grid_h // 4, grid_w // 4
    ordered_patches = (
        patches_grid.reshape(rh, 2, 2, cw, 2, 2, VISION_PATCH_FEATURES)
        .permute(0, 3, 1, 4, 2, 5, 6)
        .reshape(-1, VISION_PATCH_FEATURES)
        .contiguous()
    )
    ordered_pos = (
        pos_2d.reshape(rh, 2, 2, cw, 2, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(-1)
    )
    view_col = torch.full_like(ordered_pos, view_id)
    return ordered_patches.float(), torch.stack((ordered_pos, view_col), dim=-1).contiguous()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires SM120 GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_minicpmo_prepared_vision_cuda_graph_parity_and_multimodal_injection():
    import importlib.util

    hub = Path(os.environ.get("HF_HUB_CACHE", str(FLARE_CACHE_HUB)))
    snap = resolve("minicpm-o-5.5").snapshot(hub)
    if not (snap / "model.safetensors.index.json").is_file():
        pytest.skip("MiniCPM-o 5.5 checkpoint is not cached locally")

    device = torch.device("cuda", 0)
    real_cfg = ModelConfig.load(snap)
    manifest = inspect_indexed_checkpoint(snap)

    with _MiniCPMOWeightLoader(
        manifest,
        device,
        prefixes=("vpm.", "resampler."),
        quantization={},
    ) as loader:
        vision_weights = VisionWeights.from_checkpoint(
            loader,
            real_cfg.vision_config,
            real_cfg.hidden,
            insert_layer_id=real_cfg.insert_layer_id,
            merge_kernel_size=real_cfg.merge_kernel_size,
            merger_times=real_cfg.merger_times,
            downsample_mode=real_cfg.downsample_mode,
            drop_vision_last_layer=real_cfg.drop_vision_last_layer,
            mrope_mode=real_cfg.mrope_mode,
        )

    # Load OpenBMB reference image processor + MiniCPMV4_7VisionModel + MiniCPMV4_7Merger on GPU.
    spec = importlib.util.spec_from_file_location("minicpmo_proc_ref", snap / "processing_minicpmo.py")
    proc_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proc_mod)
    img_proc = proc_mod.MiniCPMVImageProcessor(
        max_slice_nums=9,
        scale_resolution=448,
        patch_size=14,
        use_image_id=True,
        slice_mode=True,
        downsample_mode="16x",
        version=5.0,
    )

    from transformers.models.minicpmv4_7.configuration_minicpmv4_7 import MiniCPMV4_7Config, MiniCPMV4_7VisionConfig
    from transformers.models.minicpmv4_7.modeling_minicpmv4_7 import MiniCPMV4_7Merger, MiniCPMV4_7VisionModel

    v_cfg = MiniCPMV4_7VisionConfig.from_dict(real_cfg.vision_config)
    v_cfg.insert_layer_id = real_cfg.insert_layer_id
    v_cfg._attn_implementation = "sdpa"
    ref_vpm = MiniCPMV4_7VisionModel(v_cfg).to(device=device, dtype=torch.bfloat16).eval()
    ref_vpm.load_state_dict(vision_weights.vpm_parameters, strict=True)

    m_cfg = MiniCPMV4_7Config(
        text_config={"hidden_size": real_cfg.hidden, "model_type": "qwen3_5_text"},
        vision_config={"hidden_size": VISION_HIDDEN_SIZE, "model_type": "minicpmv4_7_vision"},
        merge_kernel_size=list(real_cfg.merge_kernel_size),
        merger_times=real_cfg.merger_times,
    )
    ref_merger = MiniCPMV4_7Merger(m_cfg).to(device=device, dtype=torch.bfloat16).eval()
    ref_merger.load_state_dict(
        {
            "mlp.0.pre_norm.weight": vision_weights.res_norm_w,
            "mlp.0.pre_norm.bias": vision_weights.res_norm_b,
            "mlp.0.linear_1.weight": vision_weights.res_w1,
            "mlp.0.linear_1.bias": vision_weights.res_b1,
            "mlp.0.linear_2.weight": vision_weights.res_w2,
            "mlp.0.linear_2.bias": vision_weights.res_b2,
        },
        strict=True,
    )

    # Capture a single static CUDA graph at capacity=8192 and replay across real checkpoint images.
    capacity = 8192
    slots = 4
    requests = DeviceRequestState.allocate(device, vocab_size=real_cfg.vocabulary, capacity=slots)
    batch_inputs = RotaryBatchInputs.allocate(1024, 8, device, capacity=slots, mixed=False)
    vision_inputs = VisionInputs.allocate(device)
    vision_prefill = PrefillVisionInputs.allocate(1024, device)
    vision_state = VisionState(
        batch_inputs,
        vision_prefill,
        requests,
        image_token=VISION_TOKEN_ID,
        features=FEATURES,
        hidden=real_cfg.hidden,
        image_slots=slots,
    )
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)

    session = RecordedPreparationSession(
        compile_workers=1,
        device=device,
        checkpoint="test-minicpmo-vision-parity",
        workload_schema="minicpmo-vision-test",
        numerical_policy="default",
    )
    session.__enter__()
    graph = None
    try:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        with torch.device("meta"):
            meta_vpm = MiniCPMV4_7VisionModel(v_cfg)
        meta_vpm.eval().requires_grad_(False)
        v_scratch = VisionScratch.allocate(capacity, device, out_hidden_size=real_cfg.hidden)
        v_meta = VisionMetadata.allocate(capacity, device)
        encoder = PreparedVision(
            meta_vpm,
            v_scratch,
            v_meta,
            vision_weights,
            session=session,
            name="vision8192",
            attention_workspace=arena,
        )
        forward = PreparedVisionGeneration(
            encoder,
            vision_inputs,
            vision_state,
            completion,
            frame,
            sequence,
        )
        session.tune(show_progress=False)
        arena.release_preparation()

        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            forward()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            forward()
        stream.synchronize()
        session.freeze()

        # Admit slot 1 with generation 42.
        requests.generation[1] = 42
        requests.status[1] = RUNNING
        vision_prefill.vision_feature_slot.fill_(0)

        fossil_img = Image.open(snap / "assets" / "fossil.png").convert("RGB")
        highway_img = Image.open(snap / "assets" / "highway.png").convert("RGB")

        running_offset = 0
        for img in (fossil_img, highway_img):
            pre = img_proc.preprocess([img], return_tensors="pt")
            views = pre["pixel_values"][0]
            tgt_sizes = pre["tgt_sizes"][0].to(device=device, dtype=torch.int32)

            with torch.no_grad():
                flat_views = torch.cat([v.to(device=device, dtype=torch.bfloat16) for v in views], dim=-1).unsqueeze(0)
                ref_vpm_out = ref_vpm(flat_views, target_sizes=tgt_sizes, use_vit_merger=True).last_hidden_state
                ref_tokens = torch.cat(ref_merger(ref_vpm_out, tgt_sizes // 2), dim=0)

            sizes_cpu = pre["tgt_sizes"][0].tolist()
            packed_list = [
                _pack_view_hierarchical(v, int(sizes_cpu[vid][0]), int(sizes_cpu[vid][1]), vid)
                for vid, v in enumerate(views)
            ]
            packed_pixels = torch.cat([p for p, _ in packed_list], dim=0)
            packed_pos = torch.cat([pos for _, pos in packed_list], dim=0)
            n_patches = int(packed_pixels.shape[0])
            n_features = n_patches // VISION_PATCHES_PER_FEATURE
            assert n_features == ref_tokens.shape[0]
            assert n_patches <= capacity

            vision_inputs.vision_pixel_values.zero_()
            vision_inputs.vision_position_ids.zero_()
            vision_inputs.vision_pixel_values[:n_patches].copy_(packed_pixels.to(device))
            vision_inputs.vision_position_ids[:n_patches].copy_(packed_pos.to(device))
            vision_inputs.vision_cu_seqlens.copy_(torch.tensor([0, n_patches], dtype=torch.int32, device=device))
            vision_inputs.vision_num_patches.fill_(n_patches)
            vision_inputs.vision_slot.fill_(1)
            vision_inputs.vision_generation.fill_(42)
            vision_inputs.vision_feature_offset.fill_(running_offset)

            graph.replay()
            torch.cuda.synchronize(device)

            assert int(requests.status[1].item()) == RUNNING
            assert int(vision_state.generation[1].item()) == 42
            assert int(vision_state.count[1].item()) == running_offset + n_features

            actual_tokens = vision_state.arena[0, running_offset : running_offset + n_features]
            diffs = (actual_tokens.float() - ref_tokens.float()).abs()
            cos = F.cosine_similarity(actual_tokens.float().flatten(), ref_tokens.float().flatten(), dim=0).item()
            mean_diff = diffs.mean().item()
            max_diff = diffs.max().item()
            assert cos >= 0.9994, f"expected cosine similarity >= 0.9994, got {cos:.6f}"
            assert mean_diff <= 0.003, f"expected mean_diff <= 0.003, got {mean_diff:.6f}"
            assert max_diff <= 0.20, f"expected max_diff <= 0.20, got {max_diff:.6f}"
            running_offset += n_features

        # Test simultaneous VisionState (<unk> = 248077) + AudioState (<|audio_pad|> = 248076) prefill injection.
        audio_prefill = PrefillAudioInputs.allocate(slots, device)
        audio_state = AudioState(
            batch_inputs,
            audio_prefill,
            requests,
            audio_token_id=AUDIO_TOKEN_ID,
            hidden=real_cfg.hidden,
            feature_slots=slots,
        )
        audio_state.arena[0, :3].fill_(7.25)
        audio_state.feature_owner_slot[0] = 1
        audio_state.feature_owner_generation[0] = 42
        audio_state.feature_count[0] = 3
        audio_prefill.audio_feature_slots[0] = 0

        batch_inputs.row_slot_ids[0] = 1
        batch_inputs.row_generations[0] = 42
        batch_inputs.live_rows[0] = 1
        requests.consumed_tokens[1] = 0

        seq_tokens = torch.tensor(
            [248045, VISION_TOKEN_ID, VISION_TOKEN_ID, 846, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 248046],
            dtype=torch.int32,
            device=device,
        )
        lengths = torch.tensor([seq_tokens.numel()], dtype=torch.int32, device=device)
        vision_prefill.vision_token_indices.fill_(-1)
        vision_prefill.vision_token_indices[1] = 0
        vision_prefill.vision_token_indices[2] = 1

        assert bool((vision_state.validate_prefill(seq_tokens, lengths) & audio_state.validate_prefill(seq_tokens, lengths)).item())

        class _DummyMeta:
            token_ids = seq_tokens
            positions = torch.arange(seq_tokens.numel(), dtype=torch.int32, device=device)

        _DummyMeta.lengths = lengths
        emb = torch.zeros((seq_tokens.numel(), real_cfg.hidden), dtype=torch.bfloat16, device=device)
        vision_state.inject(_DummyMeta, emb)
        audio_state.inject(_DummyMeta, emb)
        assert torch.equal(emb[1:3], vision_state.arena[0, 0:2])
        assert torch.all(emb[4:7] == torch.tensor(7.25, dtype=torch.bfloat16, device=device))
        assert torch.all(emb[0] == 0) and torch.all(emb[3] == 0) and torch.all(emb[7] == 0)

        # Invalid view_id must fail closed inside the captured vision graph without corrupting earlier arena slots.
        saved_first = vision_state.arena[0, 0].clone()
        vision_inputs.vision_position_ids[0, 1] = 99
        vision_inputs.vision_feature_offset.fill_(running_offset)
        graph.replay()
        torch.cuda.synchronize(device)
        assert int(requests.status[1].item()) == ERROR
        assert torch.equal(vision_state.arena[0, 0], saved_first)
    finally:
        if graph is not None:
            graph.reset()
        torch.cuda.synchronize(device)
        session.__exit__(None, None, None)
