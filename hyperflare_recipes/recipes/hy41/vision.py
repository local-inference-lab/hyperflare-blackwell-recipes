# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash (`hy_v4_flash`) image preprocessing, token expansion, and vision tower reference.

The checkpoint carries a 27-layer ViT (`vit.*`, EXL3 K=6 MUL1 dense projections)
with a 2x2 spatial-merge `rmsnorm_mlp_adapter` projector.  This module holds the
recipe-owned CPU reference for that tower plus the HYV4 input geometry; the
serving path executes the static-shape tower in ``vision_gpu.py``.

The image profile is engine-gated: ``image_processor_spec`` declares the
parameterized ``row_newline`` profile (NVIDIA/hyperflare-inference#1698) with
the Hy4.1 instance of its settings, and fails closed on an engine whose
``IMAGE_PROFILES`` does not declare it.  The older
``max_side_patch_merge`` / ``ROW_BROKEN_IMAGE_LAYOUT`` pair does not implement
HYV4 semantics (``smart_resize(factor=16*2=32, min_pixels=4096,
max_pixels=4194304)`` which upscales tiny images, the learned
``vit.perceive.image_newline`` vector appended to every merged row, and 3-axis
M-RoPE positions), so the processor is not silently mis-declared on such an
engine.

Video (``expand_video_tokens`` / ``reference_video_forward``) is implemented
here as the reference processor/layout, but it is **engine + recipe**, not
recipe-only: the engine contract carries a single ``image_tokens`` feature id
and no video modality, so a video layout needs a second feature id (120124) and
per-frame 3-axis positions on top of the row-newline image profile.  The served
processor inherits the HYV4VL video scheme
(``class HYV4FlashProcessor(HYV4VLProcessor): pass``): per frame
``<T.T seconds>`` text + ``image_start`` + video pads + ``image_end``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

# ---- checkpoint / geometry constants ---------------------------------------

MODEL_TYPE = "hy_v4_flash"

IMAGE_START_TOKEN_ID = 120118
IMAGE_END_TOKEN_ID = 120119
IMAGE_PAD_TOKEN_ID = 120120
IMAGE_NEWLINE_TOKEN_ID = 120121
VIDEO_START_TOKEN_ID = 120122
VIDEO_END_TOKEN_ID = 120123
VIDEO_PAD_TOKEN_ID = 120124
IMAGE_TOKEN_IDS = (
    IMAGE_START_TOKEN_ID,
    IMAGE_END_TOKEN_ID,
    IMAGE_PAD_TOKEN_ID,
    IMAGE_NEWLINE_TOKEN_ID,
)
VIDEO_TOKEN_IDS = (VIDEO_START_TOKEN_ID, VIDEO_END_TOKEN_ID, VIDEO_PAD_TOKEN_ID)

VISION_HIDDEN = 1152
VISION_INTERMEDIATE = 4304
VISION_INTERMEDIATE_PADDED = 4352  # EXL3 pads linear output rows to 128
VISION_LAYERS = 27
VISION_HEADS = 16
VISION_HEAD_DIM = VISION_HIDDEN // VISION_HEADS
VISION_CHANNELS = 3
VISION_PATCH = 16
VISION_MERGE = 2
VISION_FACTOR = VISION_PATCH * VISION_MERGE  # 32
VISION_MIN_PIXELS = 4096
VISION_MAX_PIXELS = 4194304
VISION_MAX_IMAGE_SIZE = 2048
VISION_MAX_RATIO = 200
VISION_OUT_HIDDEN = 3072
VISION_MAX_PATCHES = (VISION_MAX_IMAGE_SIZE // VISION_PATCH) ** 2  # 16384
VISION_POSITION_SIDE = VISION_MAX_IMAGE_SIZE // VISION_PATCH  # 128
VISION_PATCH_DIM = VISION_CHANNELS * VISION_PATCH * VISION_PATCH  # 768
VISION_PATCHES_PER_FEATURE = VISION_MERGE * VISION_MERGE  # 4
VISION_RMS_NORM_EPS = 1e-5
VISION_INTERPOLATE_MODE = "bilinear"
VISION_HIDDEN_ACT = "gelu"

# Video (HYV4VLVideoProcessor defaults, checkpoint processor_config.json `video_processor`).
VIDEO_FPS = 2.0
VIDEO_MIN_FRAMES = 2
VIDEO_MAX_FRAMES = 2048
VIDEO_MIN_PIXELS = 16384
VIDEO_MAX_PIXELS = 61440000
VIDEO_MAX_IMAGE_SIZE = 1024 * 1024  # HYV4VLVideoProcessor.max_image_size.longest_edge (pixels)
VIDEO_ADD_TIMESTAMPS = True

VISION_GEOMETRY = {
    "hidden_size": VISION_HIDDEN,
    "intermediate_size": VISION_INTERMEDIATE,
    "num_hidden_layers": VISION_LAYERS,
    "num_attention_heads": VISION_HEADS,
    "patch_size": VISION_PATCH,
    "spatial_merge_size": VISION_MERGE,
    "num_channels": VISION_CHANNELS,
    "out_hidden_size": VISION_OUT_HIDDEN,
    "interpolate_mode": VISION_INTERPOLATE_MODE,
    "hidden_act": VISION_HIDDEN_ACT,
}

# Names expected in the checkpoint weight_map / safetensors header.
VISION_WEIGHT_PREFIX = "vit."
VISION_LAYER_PREFIX = "vit.layers."
VISION_PERCEIVE_PREFIX = "vit.perceive."


# ---- preprocessing geometry (HF HYV4VLImageProcessor.smart_resize) ---------


def smart_resize(
    height: int,
    width: int,
    *,
    patch_size: int = VISION_PATCH,
    merge_size: int = VISION_MERGE,
    min_pixels: int = VISION_MIN_PIXELS,
    max_pixels: int = VISION_MAX_PIXELS,
) -> tuple[int, int]:
    """Return ``(resized_height, resized_width)`` matching HYV4 ``smart_resize``."""
    if type(height) is not int or type(width) is not int or height <= 0 or width <= 0:
        raise ValueError(f"image extents must be positive integers, got {(height, width)!r}")
    if max(height, width) / min(height, width) > VISION_MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be <= {VISION_MAX_RATIO}, got {max(height, width) / min(height, width)}"
        )
    factor = patch_size * merge_size
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = (height * width / max_pixels) ** 0.5
        h_bar = max(factor, int(height / beta / factor) * factor)
        w_bar = max(factor, int(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = (min_pixels / (height * width)) ** 0.5
        h_bar = int(height * beta / factor + 0.999999) * factor
        w_bar = int(width * beta / factor + 0.999999) * factor
    return h_bar, w_bar


@dataclass(frozen=True)
class ImageGrid:
    """Validated HYV4 image geometry: patch grid and merged token grid."""

    resized_height: int
    resized_width: int
    grid_h: int
    grid_w: int

    @property
    def rows(self) -> int:
        return self.grid_h // VISION_MERGE

    @property
    def cols(self) -> int:
        return self.grid_w // VISION_MERGE

    @property
    def patches(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def merged_tokens(self) -> int:
        return self.rows * self.cols

    @property
    def expanded_tokens(self) -> int:
        """Placeholder count after row-newline expansion: ``rows * (cols + 1)``."""
        return self.rows * (self.cols + 1)

    @property
    def grid_thw(self) -> tuple[int, int, int]:
        return (1, self.grid_h, self.grid_w)


def image_grid(height: int, width: int) -> ImageGrid:
    """Resolve one image's HYV4 patch grid from its pixel extents."""
    resized_h, resized_w = smart_resize(height, width)
    grid_h, grid_w = resized_h // VISION_PATCH, resized_w // VISION_PATCH
    if grid_h % VISION_MERGE or grid_w % VISION_MERGE:
        raise ValueError(f"HYV4 patch grid must be merge-aligned, got {(grid_h, grid_w)}")
    if grid_h * grid_w > VISION_MAX_PATCHES:
        raise ValueError(f"HYV4 image grid exceeds {VISION_MAX_PATCHES} patches: {grid_h}x{grid_w}")
    return ImageGrid(resized_h, resized_w, grid_h, grid_w)

# ---- video geometry (HF HYV4VLVideoProcessor) ------------------------------


@dataclass(frozen=True)
class VideoGrid:
    """Validated HYV4 video geometry: ``grid_t`` temporal patches and per-frame patch grid.

    ``temporal_patch_size`` is 1 for Hy4.1, so ``grid_t == num_frames``.
    """

    grid_t: int
    resized_height: int
    resized_width: int
    grid_h: int
    grid_w: int

    @property
    def rows(self) -> int:
        return self.grid_h // VISION_MERGE

    @property
    def cols(self) -> int:
        return self.grid_w // VISION_MERGE

    @property
    def frame_patches(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def patches(self) -> int:
        return self.grid_t * self.grid_h * self.grid_w

    @property
    def frame_expanded_tokens(self) -> int:
        """Expanded placeholder tokens for one frame: ``rows * (cols + 1)``."""
        return self.rows * (self.cols + 1)

    @property
    def expanded_tokens(self) -> int:
        """Expanded placeholder tokens for the whole video: ``grid_t * rows * (cols + 1)``."""
        return self.grid_t * self.frame_expanded_tokens

    @property
    def grid_thw(self) -> tuple[int, int, int]:
        return (self.grid_t, self.grid_h, self.grid_w)


def video_smart_resize(
    frame_height: int,
    frame_width: int,
    num_frames: int,
    *,
    patch_size: int = VISION_PATCH,
    merge_size: int = VISION_MERGE,
    max_pixels: int = VIDEO_MAX_PIXELS,
    max_image_size: int = VIDEO_MAX_IMAGE_SIZE,
) -> tuple[int, int]:
    """Return the largest aligned ``(height, width)`` per frame that fits every video budget.

    Mirrors ``HYV4VLVideoProcessor.smart_resize`` (post ``d21dedb``): a frame of
    ``rows x cols`` merged patches costs ``rows * (cols + 1)`` tokens (one
    newline per row), so the token budget is
    ``num_frames * rows * (cols + 1) <= max_pixels // factor**2``.  The result
    never upscales (idempotent on its own output) and keeps each frame within
    ``max_image_size`` pixels.
    """
    factor = patch_size * merge_size
    if min(num_frames, frame_height, frame_width, factor, max_pixels, max_image_size) <= 0:
        raise ValueError("video dimensions, resize factor, and budgets must be positive")
    if max(frame_height, frame_width) / min(frame_height, frame_width) > VISION_MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be <= {VISION_MAX_RATIO}, "
            f"got {max(frame_height, frame_width) / min(frame_height, frame_width)}"
        )
    max_rows = max(1, frame_height // factor)
    max_cols = max(1, frame_width // factor)
    visual_budget = max_pixels // (factor * factor)
    for rows in range(max_rows, 0, -1):
        low_cols = 1 if rows == 1 else max(1, frame_width * rows // frame_height)
        high_cols = min(max_cols, max(1, -(-frame_width * (rows + 1) // frame_height) - 1))
        budget_cols = visual_budget // (num_frames * rows) - 1 if visual_budget > 0 else 0
        cap_cols = max_image_size // (factor * factor * rows)
        cols = min(high_cols, budget_cols, cap_cols)
        if cols >= low_cols:
            return rows * factor, cols * factor
    return factor, factor


def video_grid(
    num_frames: int,
    height: int,
    width: int,
    *,
    temporal_patch_size: int = 1,
) -> VideoGrid:
    """Resolve one video's HYV4 patch grid from frame count and frame extents."""
    if type(num_frames) is not int or num_frames <= 0:
        raise ValueError(f"num_frames must be a positive integer, got {num_frames!r}")
    if type(height) is not int or type(width) is not int or height <= 0 or width <= 0:
        raise ValueError(f"frame extents must be positive integers, got {(height, width)!r}")
    if temporal_patch_size < 1:
        raise ValueError(f"temporal_patch_size must be >= 1, got {temporal_patch_size!r}")
    resized_h, resized_w = video_smart_resize(height, width, num_frames)
    grid_t = (num_frames + (-num_frames) % temporal_patch_size) // temporal_patch_size
    grid_h, grid_w = resized_h // VISION_PATCH, resized_w // VISION_PATCH
    if grid_h % VISION_MERGE or grid_w % VISION_MERGE:
        raise ValueError(f"HYV4 video patch grid must be merge-aligned, got {(grid_h, grid_w)}")
    return VideoGrid(grid_t, resized_h, resized_w, grid_h, grid_w)


def video_timestamp_text(timestamps: Sequence[float] | None, grid_t: int) -> list[str]:
    """Return the per-temporal-patch ``<T.T seconds>`` prefixes HYV4 puts before each frame.

    ``HYV4VLProcessor.replace_video_token`` prefixes every temporal patch with
    the midpoint of its sampled frames, or with the temporal-patch index when
    the timing is absent/inconsistent (``range(grid_t)``).  The text is ordinary
    text tokens (the tokenizer has no special timestamp token).
    """
    if timestamps is None or len(timestamps) != grid_t:
        return [f"<{i:.1f} seconds>" for i in range(grid_t)]
    return [f"<{float(t):.1f} seconds>" for t in timestamps]


# ---- token expansion and 3-axis M-RoPE positions ---------------------------


def expand_image_tokens(
    token_ids: Sequence[int],
    grids: Sequence[ImageGrid],
) -> tuple[list[int], list[tuple[int, int, int]], list[int]]:
    """Expand HYV4 image pads into row-newline placeholder spans with M-RoPE positions.

    Matches the HF reference (``HYV4VLProcessor`` + ``get_rope_index``) and the
    external Hy4 layout reference:

    * a single ``IMAGE_PAD_TOKEN_ID`` placeholder becomes ``rows * (cols + 1)``
      pad tokens (every slot, including each row's trailing newline slot, is
      the image pad token; the newline *feature* is emitted by the vision tower);
    * each image token gets ``[current, current + r, current + c]`` positions
      and text tokens get ``[current, current, current]``;
    * the cursor advances by ``max(rows, cols + 1)`` for each image.

    Returns ``(expanded_tokens, positions, vision_token_indices)`` where
    ``vision_token_indices`` is the running feature index for every expanded
    token of an image (``-1`` for text).
    """
    pads = sum(1 for token in token_ids if token == IMAGE_PAD_TOKEN_ID)
    if pads != len(grids):
        raise ValueError(f"image placeholder count {pads} does not match {len(grids)} images")
    tokens: list[int] = []
    positions: list[tuple[int, int, int]] = []
    indices: list[int] = []
    grid_iter = iter(grids)
    current = 0
    feature = 0
    for token in token_ids:
        if token != IMAGE_PAD_TOKEN_ID:
            tokens.append(int(token))
            positions.append((current, current, current))
            indices.append(-1)
            current += 1
            continue
        grid = next(grid_iter)
        for r in range(grid.rows):
            for c in range(grid.cols):
                tokens.append(IMAGE_PAD_TOKEN_ID)
                positions.append((current, current + r, current + c))
                indices.append(feature)
                feature += 1
            tokens.append(IMAGE_PAD_TOKEN_ID)
            positions.append((current, current + r, current + grid.cols))
            indices.append(feature)
            feature += 1
        current += max(grid.rows, grid.cols + 1)
    return tokens, positions, indices


def expand_video_tokens(
    token_ids: Sequence[int],
    grids: Sequence[VideoGrid],
    *,
    add_timestamps: bool = VIDEO_ADD_TIMESTAMPS,
    tokenize: "callable | None" = None,
    timestamps: Sequence[Sequence[float] | None] | None = None,
) -> tuple[list[int], list[tuple[int, int, int]], list[int]]:
    """Expand HYV4 video pads into per-frame delimited spans with 3-axis M-RoPE positions.

    Matches ``HYV4VLProcessor.replace_video_token`` + ``get_rope_index``.  The
    served Hy4.1 processor inherits that method verbatim:
    ``class HYV4FlashProcessor(HYV4VLProcessor): pass``; the separate generated
    ``processing_hy_v4_flash.py`` in older drops is stale.

    * each ``VIDEO_PAD_TOKEN_ID`` placeholder becomes ``grid_t`` frames, each
      wrapped as ``IMAGE_START + video_pad * (rows*(cols+1)) + IMAGE_END``;
    * with ``add_timestamps`` each temporal patch is **preceded** by its own
      ``<T.T seconds>`` text prefix (the reference builds
      ``"".join(f"<{t:.1f} seconds>{frame}" for t in timestamps)``), tokenized
      through ``tokenize`` — the checkpoint has no dedicated timestamp token;
    * every video token gets the per-frame M-RoPE positions
      ``[current, current + r, current + c]`` with ``current`` advancing by
      ``max(rows, cols + 1)`` for every frame (the reference splits a video into
      ``grid_t`` single-frame blocks by repeat-interleaving ``video_grid_thw``);
    * the delimiter ``image_start``/``image_end`` tokens are ordinary text
      positions.

    ``vision_token_indices`` is the running feature index for every video pad
    token (``-1`` for text *and* for the frame delimiters).
    """
    pads = sum(1 for token in token_ids if token == VIDEO_PAD_TOKEN_ID)
    if pads != len(grids):
        raise ValueError(f"video placeholder count {pads} does not match {len(grids)} videos")
    if add_timestamps and tokenize is None:
        raise ValueError("add_timestamps requires a tokenize(text) -> token ids callable")

    tokens: list[int] = []
    positions: list[tuple[int, int, int]] = []
    indices: list[int] = []
    grid_iter = iter(grids)
    ts_iter = iter(timestamps) if timestamps is not None else None
    current = 0
    feature = 0
    for token in token_ids:
        if token != VIDEO_PAD_TOKEN_ID:
            tokens.append(int(token))
            positions.append((current, current, current))
            indices.append(-1)
            current += 1
            continue
        grid = next(grid_iter)
        ts = next(ts_iter) if ts_iter is not None else None
        prefixes = video_timestamp_text(ts, grid.grid_t) if add_timestamps else None
        for frame in range(grid.grid_t):
            if prefixes is not None:
                for piece in tokenize(prefixes[frame]):
                    tokens.append(int(piece))
                    positions.append((current, current, current))
                    indices.append(-1)
                    current += 1
            tokens.append(IMAGE_START_TOKEN_ID)
            positions.append((current, current, current))
            indices.append(-1)
            current += 1
            for r in range(grid.rows):
                for c in range(grid.cols):
                    tokens.append(VIDEO_PAD_TOKEN_ID)
                    positions.append((current, current + r, current + c))
                    indices.append(feature)
                    feature += 1
                tokens.append(VIDEO_PAD_TOKEN_ID)
                positions.append((current, current + r, current + grid.cols))
                indices.append(feature)
                feature += 1
            current += max(grid.rows, grid.cols + 1)
            tokens.append(IMAGE_END_TOKEN_ID)
            positions.append((current, current, current))
            indices.append(-1)
            current += 1
    return tokens, positions, indices


def expand_prompt_tokens(
    token_ids: Sequence[int],
    image_grids: Sequence[ImageGrid] = (),
    video_grids: Sequence[VideoGrid] = (),
    *,
    add_timestamps: bool = VIDEO_ADD_TIMESTAMPS,
    tokenize: "callable | None" = None,
    timestamps: Sequence[Sequence[float] | None] | None = None,
) -> tuple[list[int], list[tuple[int, int, int]], list[int]]:
    """Expand a mixed image + video prompt in one pass (one shared M-RoPE cursor).

    The reference ``get_rope_index`` walks the whole sequence with a single
    ``current_pos`` and one running feature id, so image and video spans in
    the same prompt must share both.  Equivalent to calling
    :func:`expand_image_tokens` when ``video_grids`` is empty and
    :func:`expand_video_tokens` when ``image_grids`` is empty.
    """
    if not video_grids:
        return expand_image_tokens(token_ids, image_grids)
    if not image_grids:
        return expand_video_tokens(
            token_ids, video_grids, add_timestamps=add_timestamps,
            tokenize=tokenize, timestamps=timestamps)
    tokens: list[int] = []
    positions: list[tuple[int, int, int]] = []
    indices: list[int] = []
    # Walk the sequence once: dispatch each placeholder to its own expander is
    # not possible with independent cursors, so re-implement the loop here.
    imgs = iter(image_grids)
    vids = iter(video_grids)
    ts_iter = iter(timestamps) if timestamps is not None else None
    current = 0
    feature = 0
    if add_timestamps and tokenize is None:
        raise ValueError("add_timestamps requires a tokenize(text) -> token ids callable")
    for token in token_ids:
        if token == IMAGE_PAD_TOKEN_ID:
            grid = next(imgs)
            for r in range(grid.rows):
                for c in range(grid.cols):
                    tokens.append(IMAGE_PAD_TOKEN_ID)
                    positions.append((current, current + r, current + c))
                    indices.append(feature)
                    feature += 1
                tokens.append(IMAGE_PAD_TOKEN_ID)
                positions.append((current, current + r, current + grid.cols))
                indices.append(feature)
                feature += 1
            current += max(grid.rows, grid.cols + 1)
        elif token == VIDEO_PAD_TOKEN_ID:
            grid = next(vids)
            ts = next(ts_iter) if ts_iter is not None else None
            prefixes = video_timestamp_text(ts, grid.grid_t) if add_timestamps else None
            for frame in range(grid.grid_t):
                if prefixes is not None:
                    for piece in tokenize(prefixes[frame]):
                        tokens.append(int(piece))
                        positions.append((current, current, current))
                        indices.append(-1)
                        current += 1
                tokens.append(IMAGE_START_TOKEN_ID)
                positions.append((current, current, current))
                indices.append(-1)
                current += 1
                for r in range(grid.rows):
                    for c in range(grid.cols):
                        tokens.append(VIDEO_PAD_TOKEN_ID)
                        positions.append((current, current + r, current + c))
                        indices.append(feature)
                        feature += 1
                    tokens.append(VIDEO_PAD_TOKEN_ID)
                    positions.append((current, current + r, current + grid.cols))
                    indices.append(feature)
                    feature += 1
                current += max(grid.rows, grid.cols + 1)
                tokens.append(IMAGE_END_TOKEN_ID)
                positions.append((current, current, current))
                indices.append(-1)
                current += 1
        else:
            tokens.append(int(token))
            positions.append((current, current, current))
            indices.append(-1)
            current += 1
    return tokens, positions, indices


# ---- bilinear position-embedding taps (PyTorch F.interpolate parity) -------


def _interpolation_axis(index: int, extent: int) -> tuple[tuple[int, int], tuple[float, float]]:
    """One axis of the 128x128 learned-grid bilinear resample (scale (extent+0.1)/128)."""
    if extent == VISION_POSITION_SIDE:
        return (index, index), (1.0, 0.0)
    scale = VISION_POSITION_SIDE / (extent + 0.1)
    source = max(0.0, min(VISION_POSITION_SIDE - 1.0, scale * (index + 0.5) - 0.5))
    lo = min(int(source // 1), VISION_POSITION_SIDE - 1)
    hi = min(lo + 1, VISION_POSITION_SIDE - 1)
    frac = (source - lo) if lo < VISION_POSITION_SIDE - 1 else 0.0
    return (lo, hi), (1.0 - frac, frac)


@torch.no_grad()
def position_embedding_taps(grid: ImageGrid, *, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(indices[int64 [patches, 4]], weights[float32 [patches, 4]])`` in patchify order.

    Iterates ``(bh, bw, dh, dw)`` exactly as :func:`patchify` so tap ``i`` is
    patch ``i``.  Coordinates index rows ``1..128*128`` of the checkpoint's
    ``vit.embeddings.position_embedding.weight`` (row 0 is the unused CLS slot),
    matching ``HYV4VLVisionPatchEmbed.interpolate_pos_encoding``.
    """
    out_indices: list[list[int]] = []
    out_weights: list[list[float]] = []
    side = VISION_POSITION_SIDE
    gh, gw, m = grid.grid_h, grid.grid_w, VISION_MERGE
    for bh in range(gh // m):
        for bw in range(gw // m):
            for dh in range(m):
                for dw in range(m):
                    y = bh * m + dh
                    x = bw * m + dw
                    (y0, y1), (yw0, yw1) = _interpolation_axis(y, gh)
                    (x0, x1), (xw0, xw1) = _interpolation_axis(x, gw)
                    out_indices.append([
                        y0 * side + x0, y0 * side + x1,
                        y1 * side + x0, y1 * side + x1,
                    ])
                    out_weights.append([yw0 * xw0, yw0 * xw1, yw1 * xw0, yw1 * xw1])
    return (
        torch.tensor(out_indices, dtype=torch.int64, device=device),
        torch.tensor(out_weights, dtype=torch.float32, device=device),
    )


# ---- patchify (merge-block CHW order, [-1, 1] normalization) ---------------


def patchify(rgb: torch.Tensor, grid: ImageGrid) -> torch.Tensor:
    """Cut a resized RGB uint8/float ``[H, W, 3]`` image into merge-block CHW patches.

    Patches are emitted in 2x2 merge-block order ``(bh, bw, dh, dw)`` so each
    group of four contiguous patches forms one merged feature; each patch is
    flattened in CHW order ``[channel, ph, pw]`` and normalized to ``[-1, 1]``
    with mean/std 0.5.
    """
    if rgb.ndim != 3 or tuple(rgb.shape[2:]) != (VISION_CHANNELS,):
        raise ValueError(f"image must be HxWx3, got {tuple(rgb.shape)}")
    if tuple(rgb.shape[:2]) != (grid.resized_height, grid.resized_width):
        raise ValueError(
            f"image extent {tuple(rgb.shape[:2])} does not match grid "
            f"{(grid.resized_height, grid.resized_width)}"
        )
    pixels = rgb.to(torch.float32)
    if not rgb.is_floating_point():
        pixels = pixels / 255.0
    pixels = (pixels - 0.5) / 0.5
    p, m = VISION_PATCH, VISION_MERGE
    gh, gw = grid.grid_h, grid.grid_w
    # [H, W, 3] -> patches [gh, gw, 3, p, p]
    pixels = pixels.reshape(gh // m, m, p, gw // m, m, p, VISION_CHANNELS)
    pixels = pixels.permute(0, 3, 1, 4, 6, 2, 5)  # (bh, bw, dh, dw, c, ph, pw)
    return pixels.reshape(grid.patches, VISION_PATCH_DIM).contiguous()


# ---- EXL3 `vit.*` weight decoding -----------------------------------------


def _decode_exl3_linear(read, prefix: str, *, out_dim: int, in_dim: int):
    """Decode one EXL3 K=6 MUL1 linear (padded to 128) into dense ``[out_dim, in_dim]`` plus bias."""
    from .exl3 import dequantize_mul1_linear

    trellis = read(f"{prefix}.trellis")
    suh = read(f"{prefix}.suh")
    svh = read(f"{prefix}.svh")
    mul1 = read(f"{prefix}.mul1")
    bias = read(f"{prefix}.bias")
    if trellis.ndim != 3 or trellis.dtype != torch.int16:
        raise ValueError(f"{prefix}.trellis must be 3D int16, got {trellis.dtype} {tuple(trellis.shape)}")
    stored_k, stored_n = int(trellis.shape[0]) * 16, int(trellis.shape[1]) * 16
    if stored_k != (in_dim + 127) // 128 * 128 or stored_n != (out_dim + 127) // 128 * 128:
        raise ValueError(
            f"{prefix}: expected padded EXL3 grid {(in_dim, out_dim)}, got {(stored_k, stored_n)}"
        )
    if bias.dtype not in (torch.float16, torch.bfloat16, torch.float32) or bias.numel() != stored_n:
        raise ValueError(f"{prefix}.bias must be a floating tensor of {stored_n} padded outputs")
    dense = dequantize_mul1_linear(
        trellis, suh, svh, mul1=mul1, name=prefix, out_dtype=torch.float32
    )
    dense = dense[:out_dim, :in_dim].contiguous()
    dense_bias = bias[:out_dim].to(torch.float32)
    return dense, dense_bias


def vision_weight_names() -> tuple[str, ...]:
    """Checkpoint keys the HYV4 vision tower consumes."""
    names = [
        "vit.embeddings.patch_embedding.weight",
        "vit.embeddings.patch_embedding.bias",
        "vit.embeddings.position_embedding.weight",
    ]
    for layer in range(VISION_LAYERS):
        p = f"vit.layers.{layer}"
        for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                     "self_attn.o_proj", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"):
            for suffix in ("bias", "mul1", "suh", "svh", "trellis"):
                names.append(f"{p}.{proj}.{suffix}")
        for norm in ("input_layernorm", "post_attention_layernorm"):
            names.append(f"{p}.{norm}.weight")
            names.append(f"{p}.{norm}.bias")
    names += [
        "vit.perceive.norm.weight",
        "vit.perceive.image_newline",
        "vit.perceive.proj.0.weight",
        "vit.perceive.proj.0.bias",
        "vit.perceive.proj.2.weight",
        "vit.perceive.proj.2.bias",
    ]
    return tuple(names)


def decode_vision_weights(read) -> dict[str, torch.Tensor]:
    """Decode the checkpoint's ``vit.*`` EXL3 weights into dense BF16/FP32 tensors.

    ``read(name) -> torch.Tensor`` abstracts the checkpoint reader (safetensors
    in tests).  The 4304-wide ViT intermediate is stored padded to 4352; the
    logical slice is returned.
    """
    out: dict[str, torch.Tensor] = {}
    patch_w = read("vit.embeddings.patch_embedding.weight")
    if patch_w.shape != (VISION_HIDDEN, VISION_CHANNELS, VISION_PATCH, VISION_PATCH):
        raise ValueError(f"unexpected patch_embedding.weight shape {tuple(patch_w.shape)}")
    out["patch_weight"] = patch_w.reshape(VISION_HIDDEN, VISION_PATCH_DIM).to(torch.bfloat16)
    out["patch_bias"] = read("vit.embeddings.patch_embedding.bias").to(torch.bfloat16)

    pos = read("vit.embeddings.position_embedding.weight")
    if pos.shape[0] != VISION_POSITION_SIDE * VISION_POSITION_SIDE + 1 or pos.shape[1] != VISION_HIDDEN:
        raise ValueError(f"unexpected position_embedding.weight shape {tuple(pos.shape)}")
    out["position_embedding"] = pos[1:].to(torch.bfloat16)

    for layer in range(VISION_LAYERS):
        p = f"vit.layers.{layer}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weight = read(f"{p}.{norm}.weight")
            bias = read(f"{p}.{norm}.bias")
            if weight.shape != (VISION_HIDDEN,) or bias.shape != (VISION_HIDDEN,):
                raise ValueError(f"{p}.{norm} shape mismatch")
            out[f"{p}.{norm}.weight"] = weight.to(torch.bfloat16)
            out[f"{p}.{norm}.bias"] = bias.to(torch.bfloat16)
        # q/k/v are concatenated at load into one [3H, H] projection.
        q_w, q_b = _decode_exl3_linear(read, f"{p}.self_attn.q_proj", out_dim=VISION_HIDDEN, in_dim=VISION_HIDDEN)
        k_w, k_b = _decode_exl3_linear(read, f"{p}.self_attn.k_proj", out_dim=VISION_HIDDEN, in_dim=VISION_HIDDEN)
        v_w, v_b = _decode_exl3_linear(read, f"{p}.self_attn.v_proj", out_dim=VISION_HIDDEN, in_dim=VISION_HIDDEN)
        out[f"{p}.qkv_weight"] = torch.cat((q_w, k_w, v_w), dim=0).to(torch.bfloat16)
        out[f"{p}.qkv_bias"] = torch.cat((q_b, k_b, v_b), dim=0).to(torch.bfloat16)
        o_w, o_b = _decode_exl3_linear(read, f"{p}.self_attn.o_proj", out_dim=VISION_HIDDEN, in_dim=VISION_HIDDEN)
        out[f"{p}.o_weight"], out[f"{p}.o_bias"] = o_w.to(torch.bfloat16), o_b.to(torch.bfloat16)
        fc1_w, fc1_b = _decode_exl3_linear(
            read, f"{p}.mlp.dense_h_to_4h", out_dim=VISION_INTERMEDIATE, in_dim=VISION_HIDDEN)
        out[f"{p}.fc1_weight"], out[f"{p}.fc1_bias"] = fc1_w.to(torch.bfloat16), fc1_b.to(torch.bfloat16)
        fc2_w, fc2_b = _decode_exl3_linear(
            read, f"{p}.mlp.dense_4h_to_h", out_dim=VISION_HIDDEN, in_dim=VISION_INTERMEDIATE)
        out[f"{p}.fc2_weight"], out[f"{p}.fc2_bias"] = fc2_w.to(torch.bfloat16), fc2_b.to(torch.bfloat16)

    out["perceive_norm"] = read("vit.perceive.norm.weight").to(torch.bfloat16)
    out["image_newline"] = read("vit.perceive.image_newline").to(torch.bfloat16)
    # Conv2d(k=2, s=2) over merge-block CHW patches == Linear(4H -> 4H); the
    # weight [out, in, kh, kw] permutes to [out, kh, kw, in] to match the
    # patch-major block order used by `patchify`.
    proj0 = read("vit.perceive.proj.0.weight")
    proj2 = read("vit.perceive.proj.2.weight")
    if tuple(proj0.shape) != (VISION_HIDDEN * 4, VISION_HIDDEN, VISION_MERGE, VISION_MERGE):
        raise ValueError(f"unexpected perceive.proj.0.weight shape {tuple(proj0.shape)}")
    if tuple(proj2.shape) != (VISION_OUT_HIDDEN, VISION_HIDDEN * 4, 1, 1):
        raise ValueError(f"unexpected perceive.proj.2.weight shape {tuple(proj2.shape)}")
    out["perceive_fc1_weight"] = proj0.permute(0, 2, 3, 1).reshape(
        VISION_HIDDEN * 4, VISION_HIDDEN * 4).to(torch.bfloat16)
    out["perceive_fc1_bias"] = read("vit.perceive.proj.0.bias").to(torch.bfloat16)
    out["perceive_fc2_weight"] = proj2.reshape(VISION_OUT_HIDDEN, VISION_HIDDEN * 4).to(torch.bfloat16)
    out["perceive_fc2_bias"] = read("vit.perceive.proj.2.bias").to(torch.bfloat16)
    return out


# ---- pure-torch HYV4 vision tower reference --------------------------------


@dataclass(frozen=True)
class VisionConfig:
    """Geometry of the HYV4 vision tower (checkpoint ``vision_config``)."""

    hidden_size: int = VISION_HIDDEN
    intermediate_size: int = VISION_INTERMEDIATE
    num_hidden_layers: int = VISION_LAYERS
    num_attention_heads: int = VISION_HEADS
    patch_size: int = VISION_PATCH
    spatial_merge_size: int = VISION_MERGE
    out_hidden_size: int = VISION_OUT_HIDDEN
    rms_norm_eps: float = VISION_RMS_NORM_EPS
    position_side: int = VISION_POSITION_SIDE

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * weight.float()


def _layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), weight.float(), bias.float(), eps)


def reference_vision_forward(
    weights: dict[str, torch.Tensor],
    patches: torch.Tensor,
    grids: Sequence[ImageGrid],
    *,
    config: VisionConfig = VisionConfig(),
) -> torch.Tensor:
    """Run the HYV4 ViT + perceive merger and return one feature per expanded slot.

    ``patches`` is ``[total_patches, 768]`` in merge-block CHW order from
    :func:`patchify`; the output is ``[sum(rows * (cols + 1)), out_hidden]`` with
    the learned ``image_newline`` appended to every merged row.
    """
    if patches.ndim != 2 or patches.shape[1] != config.patch_size ** 2 * 3:
        raise ValueError(f"patches must be [patches, {config.patch_size ** 2 * 3}], got {tuple(patches.shape)}")
    expected_patches = sum(g.patches for g in grids)
    if patches.shape[0] != expected_patches:
        raise ValueError(f"patch count {patches.shape[0]} does not match grids ({expected_patches})")
    eps = config.rms_norm_eps
    hidden = F.linear(patches.float(), weights["patch_weight"].float(), weights["patch_bias"].float())
    pos = weights["position_embedding"].float()
    side = config.position_side
    offset = 0
    positions: list[torch.Tensor] = []
    for grid in grids:
        idx, w = position_embedding_taps(grid, device=patches.device)
        taps = pos[idx] * w.unsqueeze(-1)  # [patches, 4, hidden]
        positions.append(taps.sum(dim=1))
        offset += grid.patches
    hidden = hidden + torch.cat(positions, dim=0)

    heads, head_dim = config.num_attention_heads, config.head_dim
    lengths = [grid.patches for grid in grids]
    for layer in range(config.num_hidden_layers):
        p = f"vit.layers.{layer}"
        residual = hidden
        x = _layer_norm(hidden, weights[f"{p}.input_layernorm.weight"],
                        weights[f"{p}.input_layernorm.bias"], eps)
        qkv = F.linear(x, weights[f"{p}.qkv_weight"].float(), weights[f"{p}.qkv_bias"].float())
        qkv = qkv.view(-1, 3, heads, head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = []
        start = 0
        for length in lengths:
            qq = q[start:start + length].transpose(0, 1).unsqueeze(0)
            kk = k[start:start + length].transpose(0, 1).unsqueeze(0)
            vv = v[start:start + length].transpose(0, 1).unsqueeze(0)
            out = F.scaled_dot_product_attention(qq, kk, vv)
            attn.append(out[0].transpose(0, 1).reshape(length, -1))
            start += length
        attn = torch.cat(attn, dim=0)
        hidden = residual + F.linear(attn, weights[f"{p}.o_weight"].float(), weights[f"{p}.o_bias"].float())

        residual = hidden
        x = _layer_norm(hidden, weights[f"{p}.post_attention_layernorm.weight"],
                        weights[f"{p}.post_attention_layernorm.bias"], eps)
        x = F.gelu(F.linear(x, weights[f"{p}.fc1_weight"].float(), weights[f"{p}.fc1_bias"].float()))
        hidden = residual + F.linear(x, weights[f"{p}.fc2_weight"].float(), weights[f"{p}.fc2_bias"].float())

    out_hidden = config.out_hidden_size
    norm_weight = weights["perceive_norm"].float()
    fc1_w = weights["perceive_fc1_weight"].float()
    fc1_b = weights["perceive_fc1_bias"].float()
    fc2_w = weights["perceive_fc2_weight"].float()
    fc2_b = weights["perceive_fc2_bias"].float()
    newline = weights["image_newline"].float()
    features: list[torch.Tensor] = []
    start = 0
    m = config.spatial_merge_size
    for grid in grids:
        count = grid.patches
        x = _rms_norm(hidden[start:start + count], norm_weight, eps)
        # Patches arrive in 2x2 merge-block order (bh, bw, dh, dw) from `patchify`
        # and `position_embedding_taps`, which is the exact (dh, dw, c) block layout
        # `perceive_fc1_weight` expects (Conv2d k=2, s=2 as Linear): merge directly.
        x = x.reshape(grid.rows * grid.cols, m * m * config.hidden_size)
        x = F.gelu(F.linear(x, fc1_w, fc1_b))
        x = F.linear(x, fc2_w, fc2_b).view(grid.rows, grid.cols, out_hidden)
        x = torch.cat((x, newline.view(1, 1, out_hidden).expand(grid.rows, 1, out_hidden)), dim=1)
        features.append(x.reshape(grid.expanded_tokens, out_hidden))
        start += count
    return torch.cat(features, dim=0)


# ---- video tower reference (per-frame ViT + merger, same tower as images) --


def reference_video_forward(
    weights: dict[str, torch.Tensor],
    frames: Sequence[torch.Tensor],
    grid: VideoGrid,
    *,
    config: VisionConfig = VisionConfig(),
) -> torch.Tensor:
    """Run the HYV4 ViT + merger over every frame of one video.

    ``frames`` is a sequence of ``grid_t`` resized RGB ``[H, W, 3]`` images.
    Each frame is patched independently in merge-block order and merged into
    ``rows * (cols + 1)`` features (learned ``image_newline`` appended to every
    merged row); the per-frame outputs are concatenated in temporal order.
    """
    if len(frames) != grid.grid_t:
        raise ValueError(f"expected {grid.grid_t} frames, got {len(frames)}")
    frame_grid = ImageGrid(grid.resized_height, grid.resized_width, grid.grid_h, grid.grid_w)
    patches = torch.cat([patchify(frame, frame_grid) for frame in frames], dim=0)
    # The reference flattens t frames into one sequence with block-diagonal
    # attention (`cu_seqlens` repeated per frame); the tower is per-frame
    # identical, so run the image reference once per frame.
    out = [
        reference_vision_forward(weights, patches[i * grid.frame_patches:(i + 1) * grid.frame_patches],
                                 [frame_grid], config=config)
        for i in range(grid.grid_t)
    ]
    return torch.cat(out, dim=0)


# ---- recipe-owned ImageProcessorSpec (fail closed until engine support) ----


class EngineVisionProfileMissing(RuntimeError):
    """The engine lacks the row_newline image profile this recipe declares."""


# The engine contract is the parameterized row-newline image profile
# (NVIDIA/hyperflare-inference#1698): row-major patches, merged rows terminated by
# a newline token, 3-axis M-RoPE. The geometry below is the Hy4.1 instance of it.
HY41_IMAGE_PROFILE = "row_newline"
HY41_IMAGE_PREPARATION = "ROW_NEWLINE_IMAGE_PREPARATION"
HY41_IMAGE_LAYOUT = "ROW_NEWLINE_IMAGE_LAYOUT"
HY41_MAX_IMAGE_SPAN_TOKENS = 4096  # img_max_token_num; rows*(cols+1) cap


def engine_supports_row_newline() -> bool:
    """Whether the installed engine declares the ``row_newline`` image profile.

    Checks ``IMAGE_PROFILES`` plus the preparation/layout enum members without
    raising, so parameter resolution can gate vision off on an engine that lacks
    them (the profile is submitted in NVIDIA/hyperflare-inference#1698 and is not
    on the pinned ignition revision yet).
    """
    try:
        from ignition.preparation import runtime_core_pb2 as p
        from ignition.preparation.frontend import IMAGE_PROFILES
    except Exception:  # pragma: no cover - ignition always importable in tests
        return False
    return (HY41_IMAGE_PROFILE in IMAGE_PROFILES
            and hasattr(p, HY41_IMAGE_PREPARATION)
            and hasattr(p, HY41_IMAGE_LAYOUT))


def image_processor_spec():
    """Return the recipe-owned ``ImageProcessorSpec`` for the row-newline image profile.

    Fails closed with :class:`EngineVisionProfileMissing` on an engine whose
    ``IMAGE_PROFILES`` does not declare ``row_newline`` (NVIDIA/hyperflare-inference#1698).
    """
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.preparation.frontend import IMAGE_PROFILES, ImageProcessorSpec

    if HY41_IMAGE_PROFILE not in IMAGE_PROFILES:
        raise EngineVisionProfileMissing(
            "Hy4.1 vision requires the engine row_newline image profile "
            "(ImagePreparationKind.ROW_NEWLINE_IMAGE_PREPARATION / "
            "ImageLayoutKind.ROW_NEWLINE_IMAGE_LAYOUT); the pinned engine does not carry it"
        )
    if not hasattr(p, HY41_IMAGE_PREPARATION) or not hasattr(p, HY41_IMAGE_LAYOUT):
        raise EngineVisionProfileMissing(
            "ignition.preparation.runtime_core_pb2 lacks "
            "ROW_NEWLINE_IMAGE_PREPARATION/ROW_NEWLINE_IMAGE_LAYOUT"
        )

    def _extract(_image, _model):
        return {
            "min_pixels": VISION_MIN_PIXELS,
            "max_pixels": VISION_MAX_PIXELS,
            "patch_size": VISION_PATCH,
            "merge_size": VISION_MERGE,
            "position_side": VISION_POSITION_SIDE,
            "image_token_id": IMAGE_PAD_TOKEN_ID,
            "newline_token_id": IMAGE_NEWLINE_TOKEN_ID,
        }

    return ImageProcessorSpec(
        profile=HY41_IMAGE_PROFILE,
        label="Hy4",
        processor_fields={"processor_class": "HYV4FlashProcessor"},
        image_processor_key="image_processor",
        image_processor_fields={
            "image_processor_type": "HYV4VLImageProcessor",
            "patch_size": VISION_PATCH,
            "merge_size": VISION_MERGE,
            "min_pixels": VISION_MIN_PIXELS,
            "max_pixels": VISION_MAX_PIXELS,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        },
        model_fields={
            "model_type": MODEL_TYPE,
            "image_token_id": IMAGE_PAD_TOKEN_ID,
            "image_start_token_id": IMAGE_START_TOKEN_ID,
            "image_end_token_id": IMAGE_END_TOKEN_ID,
            "image_newline_token_id": IMAGE_NEWLINE_TOKEN_ID,
            "video_token_id": VIDEO_PAD_TOKEN_ID,
        },
        vision_fields={**VISION_GEOMETRY},
        default_preprocessor="processor_config.json",
        requires_preprocessor=True,
        extract=_extract,
    )


def frontend_contract(*, vision: bool = False) -> dict:
    """Hy4.1 Helios frontend contract; ``vision=True`` adds the HY4 image fields.

    Mirrors ``recipes/hy41/contract.py:FRONTEND`` exactly when ``vision=False``
    so the default catalog stays byte-identical.
    """
    from ignition.preparation import contract as c
    from ignition.preparation import runtime_core_pb2 as p

    hy_start = "<｜hy_start:opensource｜>"
    hy_middle = "<｜hy_middle:opensource｜>"
    hy_end = "<｜hy_end:opensource｜>"
    extra: dict = {}
    if vision:
        if not hasattr(p, HY41_IMAGE_PREPARATION) or not hasattr(p, HY41_IMAGE_LAYOUT):
            raise EngineVisionProfileMissing(
                "pinned runtime_core_pb2 lacks "
                "ROW_NEWLINE_IMAGE_PREPARATION/ROW_NEWLINE_IMAGE_LAYOUT"
            )
        extra = {
            "image_preparation": getattr(p, HY41_IMAGE_PREPARATION),
            "image_layout": getattr(p, HY41_IMAGE_LAYOUT),
            "position_dimensions": 3,
            "rejected_tokens": list(VIDEO_TOKEN_IDS),
            "image_tokens": dict(feature_token=IMAGE_PAD_TOKEN_ID, span=None),
        }
    return c.frontend(
        tools=p.GLM_ARGUMENT_TAGS,
        tool_open="<tool_call:opensource>",
        tool_close="</tool_call:opensource>",
        assistant_marker=hy_start + "assistant" + hy_middle,
        message_end_markers=[hy_start + "user" + hy_middle, hy_end],
        prefix_boundary=c.prefix_boundary(["system"]),
        reasoning_open="<think:opensource>",
        reasoning_close="</think:opensource>",
        terminal_markers=["<tool_call:opensource>"],
        **extra,
    )


__all__ = [
    "EngineVisionProfileMissing",
    "HY41_IMAGE_LAYOUT",
    "HY41_IMAGE_PREPARATION",
    "HY41_IMAGE_PROFILE",
    "engine_supports_row_newline",
    "HY41_MAX_IMAGE_SPAN_TOKENS",
    "IMAGE_END_TOKEN_ID",
    "IMAGE_NEWLINE_TOKEN_ID",
    "IMAGE_PAD_TOKEN_ID",
    "IMAGE_START_TOKEN_ID",
    "IMAGE_TOKEN_IDS",
    "ImageGrid",
    "VIDEO_PAD_TOKEN_ID",
    "VIDEO_TOKEN_IDS",
    "VISION_FACTOR",
    "VISION_GEOMETRY",
    "VIDEO_ADD_TIMESTAMPS",
    "VIDEO_FPS",
    "VIDEO_MAX_FRAMES",
    "VIDEO_MAX_IMAGE_SIZE",
    "VIDEO_MAX_PIXELS",
    "VIDEO_MIN_FRAMES",
    "VIDEO_MIN_PIXELS",
    "VideoGrid",
    "expand_prompt_tokens",
    "expand_video_tokens",
    "reference_video_forward",
    "video_grid",
    "video_smart_resize",
    "video_timestamp_text",
    "VISION_HIDDEN",
    "VISION_LAYERS",
    "VISION_MAX_PATCHES",
    "VISION_MAX_PIXELS",
    "VISION_MIN_PIXELS",
    "VISION_POSITION_SIDE",
    "VISION_PATCH_DIM",
    "VisionConfig",
    "decode_vision_weights",
    "expand_image_tokens",
    "frontend_contract",
    "image_grid",
    "image_processor_spec",
    "patchify",
    "position_embedding_taps",
    "reference_vision_forward",
    "smart_resize",
    "vision_weight_names",
]
