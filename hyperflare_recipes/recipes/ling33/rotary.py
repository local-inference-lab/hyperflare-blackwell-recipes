# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Interleaved rotary embeddings and 3D multimodal MRoPE for Ling-3.3-flash."""

from __future__ import annotations

import torch

from ignition.preparation.persistent import persistent_copy


def apply_video_rope(
    cos: torch.Tensor,
    sin: torch.Tensor,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleave height and width channels before temporal channels in each rotary half.

    Matches ``BailingMoeV3VLRotaryEmbedding.apply_video_rope`` exactly.
    ``cos`` and ``sin`` have shape ``[3, ..., rotary_dim]`` where axis 0 indexes ``(T, H, W)``.
    For text-only tokens where ``T == H == W``, this reduces to an exact identity.
    """
    t_sec, h_sec, w_sec = mrope_section
    hw_sec = h_sec + w_sec
    sections = (hw_sec, t_sec, hw_sec, t_sec)

    index = 0
    out_cos: list[torch.Tensor] = []
    out_sin: list[torch.Tensor] = []
    for i, sec in enumerate(sections):
        if i % 2 == 0:
            for j in range(sec):
                row = 1 if j % 2 == 0 else 2
                out_cos.append(cos[row, ..., index : index + 1])
                out_sin.append(sin[row, ..., index : index + 1])
                index += 1
        else:
            out_cos.append(cos[0, ..., index : index + sec])
            out_sin.append(sin[0, ..., index : index + sec])
            index += sec
    return torch.cat(out_cos, dim=-1), torch.cat(out_sin, dim=-1)


def apply_interleaved_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply adjacent-pair interleaved RoPE matching ``apply_rotary_pos_emb_interleave``.

    ``x`` has shape ``[tokens, ..., rotary_dim]``; ``cos`` and ``sin`` have shape
    ``[tokens, rotary_dim]`` (the leading ``rotary_dim // 2`` frequencies are used per pair).
    """
    half = x.shape[-1] // 2
    pair_cos = cos[..., :half].to(x.dtype)
    pair_sin = sin[..., :half].to(x.dtype)
    while pair_cos.ndim < x.ndim:
        pair_cos = pair_cos.unsqueeze(1)
        pair_sin = pair_sin.unsqueeze(1)
    x_pairs = x.reshape(*x.shape[:-1], half, 2)
    x_even, x_odd = x_pairs.unbind(dim=-1)
    rotated = torch.stack(
        (x_even * pair_cos - x_odd * pair_sin, x_odd * pair_cos + x_even * pair_sin),
        dim=-1,
    ).flatten(-2)
    return rotated


def rotate_leading_interleaved(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> torch.Tensor:
    """Rotate the leading ``rotary_dim`` channels of ``x`` with interleaved RoPE (used by CSA indexer)."""
    rot, rest = x[..., :rotary_dim], x[..., rotary_dim:]
    return torch.cat((apply_interleaved_rope(rot, cos, sin), rest), dim=-1)


class BailingRotary:
    """Precomputed inverse frequencies for Ling-3.3-flash interleaved text and 3D MRoPE."""

    def __init__(
        self,
        rotary_dim: int,
        rope_theta: float,
        device: torch.device | str,
        *,
        mrope_section: tuple[int, int, int] = (8, 12, 12),
    ):
        self.rotary_dim = int(rotary_dim)
        self.rope_theta = float(rope_theta)
        self.mrope_section = tuple(int(v) for v in mrope_section)
        inv = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(
                    0, self.rotary_dim, 2, dtype=torch.int64, device=device
                ).float()
                / self.rotary_dim
            )
        )
        self.inv_freq = persistent_copy(inv)

    def cos_sin(
        self,
        positions: torch.Tensor,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(cos, sin)`` for 1D text positions ``[T]`` or 3D MRoPE positions ``[3, T]``."""
        pos = positions.clamp_min(0).float()
        if pos.ndim == 1:
            freqs = torch.outer(pos, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(dtype), emb.sin().to(dtype)
        if pos.ndim == 2 and pos.shape[0] == 3:
            freqs = torch.einsum("at,d->atd", pos, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = apply_video_rope(emb.cos(), emb.sin(), self.mrope_section)
            return cos.to(dtype), sin.to(dtype)
        raise ValueError(
            f"positions must have shape [T] or [3, T], got {tuple(positions.shape)}"
        )


def compute_ling_mrope_positions(
    input_ids: torch.Tensor,
    *,
    image_grid_thw: torch.Tensor | None = None,
    video_grid_thw: torch.Tensor | None = None,
    spatial_merge_size: int = 2,
    image_token_id: int = 157_157,
    video_token_id: int = 156_909,
    vision_start_token_id: int = 157_158,
    video_start_token_id: int = 157_160,
    use_interleaved_frame_timestamp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute centered 3D MRoPE ``(T, H, W)`` coordinates and ``rope_deltas``.

    Matches ``BailingMoeV3VLModel.get_rope_index`` for both text-only and multimodal prompts:
    - ``t_index = arange(llm_grid_t) * 2 + text_len + st_idx``
    - ``h_index = arange(llm_grid_h) - (llm_grid_h - 1) // 2 + t_index``
    - ``w_index = arange(llm_grid_w) - (llm_grid_w - 1) // 2 + t_index``
    - Subsequent segments advance from ``llm_pos_ids_list[-1][0].max() + 1``.
    """
    if input_ids.ndim != 2:
        raise ValueError(
            f"input_ids must be 2D [batch, seq_len], got {tuple(input_ids.shape)}"
        )
    device = input_ids.device
    batch_size, seq_len = input_ids.shape
    if video_grid_thw is not None and use_interleaved_frame_timestamp:
        video_grid_thw = torch.repeat_interleave(
            video_grid_thw, video_grid_thw[:, 0], dim=0
        ).clone()
        video_grid_thw[:, 0] = 1

    position_ids = torch.zeros(
        (3, batch_size, seq_len), dtype=input_ids.dtype, device=device
    )
    deltas: list[torch.Tensor] = []
    image_index = 0
    video_index = 0

    for b in range(batch_size):
        tokens_t = input_ids[b]
        tokens = tokens_t.tolist()
        pos_parts: list[torch.Tensor] = []

        image_nums = 0
        if image_grid_thw is not None:
            starts = torch.argwhere(tokens_t == vision_start_token_id).flatten()
            starts = starts[starts + 1 < tokens_t.numel()]
            if starts.numel() > 0:
                image_nums = int((tokens_t[starts + 1] == image_token_id).sum().item())

        video_nums = 0
        if video_grid_thw is not None:
            v_start = (
                vision_start_token_id
                if use_interleaved_frame_timestamp
                else video_start_token_id
            )
            starts = torch.argwhere(tokens_t == v_start).flatten()
            starts = starts[starts + 1 < tokens_t.numel()]
            if starts.numel() > 0:
                video_nums = int((tokens_t[starts + 1] == video_token_id).sum().item())

        st = 0
        rem_img, rem_vid = image_nums, video_nums
        for _ in range(image_nums + video_nums):
            ed_img = (
                tokens.index(image_token_id, st)
                if (rem_img > 0 and image_token_id in tokens[st:])
                else len(tokens) + 1
            )
            ed_vid = (
                tokens.index(video_token_id, st)
                if (rem_vid > 0 and video_token_id in tokens[st:])
                else len(tokens) + 1
            )
            if ed_img < ed_vid:
                if image_grid_thw is None or image_index >= image_grid_thw.shape[0]:
                    raise ValueError(
                        "Not enough image_grid_thw entries for image patch tokens"
                    )
                t_val, h_val, w_val = image_grid_thw[image_index]
                image_index += 1
                rem_img -= 1
                ed = ed_img
            else:
                if video_grid_thw is None or video_index >= video_grid_thw.shape[0]:
                    raise ValueError(
                        "Not enough video_grid_thw entries for video patch tokens"
                    )
                t_val, h_val, w_val = video_grid_thw[video_index]
                video_index += 1
                rem_vid -= 1
                ed = ed_vid

            llm_t = int(t_val.item())
            llm_h = int(h_val.item()) // spatial_merge_size
            llm_w = int(w_val.item()) // spatial_merge_size
            text_len = ed - st
            st_idx = pos_parts[-1][0].max() + 1 if pos_parts else 0
            if text_len > 0:
                pos_parts.append(
                    torch.arange(text_len, device=device, dtype=torch.float32)
                    .view(1, -1)
                    .expand(3, -1)
                    + st_idx
                )
            t_index = (
                torch.arange(llm_t, device=device, dtype=torch.float32)
                .view(-1, 1)
                .expand(-1, llm_h * llm_w)
                .flatten()
                * 2.0
                + text_len
                + st_idx
            )
            h_index = (
                torch.arange(llm_h, device=device, dtype=torch.float32)
                .view(1, -1, 1)
                .expand(llm_t, -1, llm_w)
                .flatten()
                - (llm_h - 1) // 2
                + t_index
            )
            w_index = (
                torch.arange(llm_w, device=device, dtype=torch.float32)
                .view(1, 1, -1)
                .expand(llm_t, llm_h, -1)
                .flatten()
                - (llm_w - 1) // 2
                + t_index
            )
            pos_parts.append(torch.stack((t_index, h_index, w_index), dim=0))
            st = ed + llm_t * llm_h * llm_w

        if st < len(tokens):
            st_idx = pos_parts[-1][0].max() + 1 if pos_parts else 0
            text_len = len(tokens) - st
            pos_parts.append(
                torch.arange(text_len, device=device, dtype=torch.float32)
                .view(1, -1)
                .expand(3, -1)
                + st_idx
            )

        if pos_parts:
            llm_pos = torch.cat(pos_parts, dim=1).reshape(3, -1)
        else:
            llm_pos = (
                torch.arange(len(tokens), device=device, dtype=torch.float32)
                .view(1, -1)
                .expand(3, -1)
            )
        llm_pos = llm_pos.to(dtype=position_ids.dtype, device=device)
        position_ids[:, b, : llm_pos.shape[1]] = llm_pos
        deltas.append(llm_pos[0].max() + 1 - len(tokens))

    return position_ids, torch.stack(deltas).to(device=device).unsqueeze(1)
