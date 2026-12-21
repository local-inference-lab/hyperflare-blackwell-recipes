# PaddleOCR-VL recipe (`paddleocr_vl`)

Single-GPU (`TP=1`) SM120 multimodal OCR recipe combining an 18-layer Ernie4_5
GQA language model (16 query / 2 KV heads, `head_dim=128`, hidden `1024`,
SwiGLU intermediate `3072`, untied 103,424 vocabulary, 3D contiguous MRoPE
`[16, 24, 24]`), a 27-layer NaViT vision encoder (`hidden=1152`, 16 heads,
`head_dim=72`, 2x2 `mlp_AR` projector), GPU bicubic patch extraction for
batched raw RGB8 uploads (`rows=32`), 8,192-token context, 128-token KV pages,
packed multi-request image-conditioned prefill, and greedy
`SamplingDefaults(temperature=0.01, top_p=1.0, top_k=1)`. Default preparation is
target-only (`speculation=None`); DFlash2 speculation plumbing is present for
future qualification once a trained drafter checkpoint is published.

- **Checkpoint:**
  - `paddleocr-vl`: `PaddlePaddle/PaddleOCR-VL-1.8@7ce6ff8e` (Apache-2.0,
    1.92 GB stored / 1.92 GB device, `TP=1`, served as `PaddleOCR-VL-1.8`;
    config matching also admits compatible `PaddleOCRVLForConditionalGeneration`
    fine-tunes via `matches_paddleocr_vl_config`).
- **Execution and precision paths:**
  - Default precision is BF16 across the language model, vision tower, and KV
    cache; `--online-mxfp8` supports scopes `bf16kv-bf16vit` (default),
    `bf16kv`, `bf16kv-fp8vit`, `all`, `all-head`, `all-head-fp8vit`,
    `all-head-bf16kv`, `all-head-bf16kv-fp8vit`, `llm-only`, and `vit-only`.
  - Plain BF16 decode at `B in {1, 2, 4}` dispatches the clamp-safe cooperative
    18-layer CuTe-DSL BF16 decode megakernel (`clamp_largest_axis`,
    `min_compute_sms=1`, runtime `grid_dim()[0]` across 3-slot ring barriers and
    grid-stride loops). The kernel zeroes Layer 0 FP32 accumulators at entry so
    shared disposable scratch is safe across `B=1/2/4` transitions, while the
    256-byte ring-barrier state lives in a separate persistent tensor outside
    `export_zero_ranges`. Larger decode batches and MXFP8 decode use b12x Tensor
    Core projections and paged attention.
  - `*-fp8vit` scopes require SM120 `(12, 0)` and FlashInfer `valid_head_dim`
    support in `compile_sm120_fmha_fp8_ragged_kernel`; preparation fails closed
    otherwise (including on SM121).
- **Qualification:**
  - Single-GPU SM120 (RTX PRO 6000 Blackwell): `PaddlePaddle/PaddleOCR-VL-1.8@7ce6ff8e`
    exports and serves through `ignition export` and live `flare run`
    (`--max-concurrency 64 --image-concurrency 32 --no-mtp --packed-prefill`) in
    BF16 (1.8 GB signed core, 920.1 tokens/s single-stream `C=1`, 155.4 ms mean
    latency across 12 OCR images, 0 errors) and `--online-mxfp8 --online-mxfp8-scope bf16kv-bf16vit`
    (1,179.6 tokens/s `C=1`, 124.4 ms mean latency, 9/12 exact token match vs
    BF16, 0 errors).
  - SM120 CUDA unit, parity, and disposable-replay suites (`FLARE_RUN_CUDA_TESTS=1`)
    pass for `tests/recipes/test_paddleocr_vl_cuda.py` (single-compile
    reduced-grid BF16 megakernel parity from full grid down to 1 CTA with `0xFF`
    scratch poisoning, alternating `b=4 -> b=2 -> b=1 -> b=4 -> b=1` shared-scratch
    parity, CUDA-graph cooperative capture attributes, `paged_tma` `dim in (128, 256)`
    and packed FP8 `PreparedPagedAttention` with zero-length rows and multi-row
    BF16 guard, vision `cu_seqlens` bounds rejection, per-row vision isolation
    under sibling cancellation and NaN injection, and active-slice `valid_head_dim=72`
    FP8 vision FMHA), `tests/components/test_paged_tma_cuda.py`, and
    `python -m qualify.disposable_replay` on `PaddleOCR-VL-1.8`
    (`--no-compile --autotune-effort off --max-concurrency 8 --image-concurrency 4
    --prefill-chunk-size 2048 --packed-prefill --sentinels 0xa5 0x5a 0xff`:
    45/45 graphs `active=True`, bitwise exact across 3,797 ranges / 1,251.62 MiB).
  - Unqualified / limits: SM121 (GB10) and live DFlash2 speculative serving have
    not been qualified on hardware; batched raw-RGB8 vision (`rows=32`) and
    per-row packed `vision_feature_slots` depend on the companion batched-vision
    Helios contract support in `NVIDIA/hyperflare-inference`.
- **Flags:** `--online-mxfp8`, `--online-mxfp8-scope`, `--packed-prefill`,
  `--draft-checkpoint`, `--no-draft` / `--no-mtp`, `--draft-head-quantization`,
  `--draft-body-quantization`, `--native-dense-activations`.
