# Gemma 4 and Muse recipes

## `gemma4`

- **Checkpoints and topology:** TP1, TP2, or TP4, 262,144-token context,
  128-token pages, default concurrency 4 (max 64), 4,096-token prefill chunks,
  `--prompt-logprobs`, and
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64)`:
  - Vision enabled by default: `gemma-4-e2b` (9.5 GiB), `gemma-4-e4b`
    (14.9 GiB), `gemma-4-e4b-nvfp4` (`unsloth/`, 7.6 GiB), `gemma-4-26b-a4b`
    (48.1 GiB), `gemma-4-26b-a4b-nvfp4` (`nvidia/`, 17.5 GiB), `gemma-4-31b`
    (58.3 GiB), `gemma-4-31b-nvfp4` (`nvidia/`, 30.4 GiB). Set
    `--image-concurrency` up to `max_concurrency` or use `--language-model-only`
    to omit the vision tower and reclaim KV capacity.
  - Audio enabled by default: `gemma-4-e2b`, `gemma-4-e4b`, and
    `gemma-4-e4b-nvfp4` include the 12-layer, 1,024-dimensional BF16
    clipped-linear USM Conformer audio encoder and `embed_audio` projection for
    `/v1/audio/transcriptions` and `/v1/audio/translations` alongside
    chat/vision/tools/reasoning (16 kHz mono up to 30 s / 750 soft tokens). Pass
    `--no-audio` to omit the audio tower independently of
    `--language-model-only`. On SM120 (RTX PRO 6000 Blackwell), `gemma-4-e2b`
    (`3e22461f`) passes real-checkpoint Hugging Face mel-frontend parity
    (`max_abs_diff = 0.01563`), `ignition export` (`32` graphs / `9.6 GiB`
    audio-enabled vs `31` graphs / `9.0 GiB` with `--no-audio`, `--no-mtp`),
    and live `flare run` serving across `/v1/audio/transcriptions` (`json`,
    `text`, `verbose_json`, SSE delta/done parity, `prompt`),
    `/v1/audio/translations`, hybrid `/v1/chat/completions`, and `--no-audio`
    HTTP 400 rejection; real-checkpoint qualification for `gemma-4-e4b` and
    `gemma-4-e4b-nvfp4` remains open in `docs/TODO.txt`.
  - Text-only: `gemma-4-12b` (22.3 GiB) and `gemma-4-12b-nvfp4` (`unsloth/`,
    8.7 GiB). The unified tower (`gemma4_unified_vision`) is not implemented;
    these checkpoints reject `--image-concurrency`.
- **Vision preparation:** E2B and E4B use a 16-block, 768-dimensional BF16
  tower with checkpoint clipping bounds before and after each attention and
  MLP projection. Pooled features go directly to the multimodal embedder, and
  text attention stays causal (`use_bidirectional_attention` is unset) while
  per-layer input embeddings look up `pad_token_id` at image and audio positions
  and project the injected multimodal features. The 27-block, 1,152-dimensional
  26B-A4B and 31B towers instead standardize pooled features, do not clip
  projections, and apply bidirectional image-span attention. On SM120,
  `gemma-4-e2b` passes real-checkpoint Hugging Face vision encoder parity,
  `ignition export --no-audio` (`35` graphs including `5` vision graphs), and live
  `flare run` multimodal vision and audio serving; real-checkpoint qualification
  for `gemma-4-e4b` and `gemma-4-e4b-nvfp4` remains open.
- **Speculation:** Rectangular verification defaulting to 5 drafts (max 7) with
  `google/gemma-4-*-it-assistant` (pinned in
  `hyperflare_recipes/recipes/gemma4/config.py`, or local `assistant/`
  directory). Default target-token capacity derives from
  `max(padded_concurrency, draft_tokens + 1)` (6 rows at default concurrency 4:
  5 drafts at batch 1, 1 at batch 2, width-one at batch 4).
- **Templates:** Always fetches Google's canonical templates by hidden size
  rather than publisher-bundled templates (see
  [sampling and frontend assets](../model-development.md#sampling-and-frontend-assets)).
- **Flags and sliding KV storage:** Non-shared sliding-window layers store
  history in fixed-size per-continuation circular rings (`405 MiB`/row in FP8
  E4M3 or `810 MiB`/row in BF16 on 31B TP1), keeping paged KV storage
  global-only (`5 MiB`/page in FP8 E4M3 or `10 MiB`/page in BF16 on 31B TP1).
  `--kv-cache-dtype {fp8,bf16}` selects FP8 E4M3 (default) or native 16-bit
  BF16 KV storage, avoiding FP8 KV quantization error at 2× KV byte cost and
  reducing fixed-memory paged-KV token and snapshot-slot capacity by ~51%
  (on 31B NVFP4 TP1 at ~62.8 GiB cache: `6,108` pages / `781,824` tokens /
  `75` snapshot slots in BF16 vs `12,544` / `1,605,632` / `154` in FP8).
  `--packed-prefill` batches short text prompts. `--mixed-prefill` combines
  one text prompt with decode or Assistant verification. Each request stages
  its own sliding window. Verification commits the entire prompt and only
  the accepted input prefix for each decode request. Both flags are opt-in;
  SM120 packed and mixed sliding parity and rollback tests pass, while
  exported-core serving remains unqualified. Image prompts and
  prompt scoring use single-request prefill.
- **Checkpoint admission:** Nonempty `baseten_modeling_overrides` are rejected
  during replacement resolution and configuration validation. The causal recipe
  does not support slot-decision or other custom modeling semantics.

## `muse_glimmer` (`muse-glimmer-1.5-30b-nvfp4`)

- **Checkpoint and topology:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4@10be8b0a`
  (16.2 GiB stored / 19.8 GiB resident with vision + DFlash2 + BF16 embeddings),
  qualified at TP1 on SM120 with FP8 KV, vision, DFlash2, and `--host-vision`
  on the exported core `gb203-tp1-202612250916` via `flare run` (`1,589,248`
  KV tokens at the 31G limit; 19.80 s for 20 local Keycloak screenshots), and
  at single-host TP2 (`--gpus 0,1`) with `--host-vision` on the exported core
  `gb203-tp2-202612251033` (`6,029,312` KV tokens; 21.93 s for the same
  20-screenshot workload) using the single mapped-host slab and local-TP2
  collective path, a runtime that includes the separate
  `NVIDIA/hyperflare-inference#1663` change for hosts with PCIe relaxed
  ordering disabled, and the isolated `local-inference-lab/flashinfer` main
  commit `4c58f170` overlay required for the `include_tagged_storage` collective
  signature (the base `flashinfer-python` 0.7.3 wheel lacks it; the TP1 export
  used the base environment). The default GPU-resident quantized vision path
  remains the recipe default; both qualification cores above use
  `--host-vision`, and the GPU-resident path is not yet qualified at TP2.
  `--native-dense-activations` is verified through
  live uncompiled SM120 preparation plus CPU tests and `--language-model-only`
  through `qualify/glimmer_text.py` text parity plus CPU planning tests
  (neither has been served through `flare run`), while two-host TP2
  (`ignition export --ranks 2` and `ignition join`) and
  `--kv-cache-dtype bf16` are implemented and CPU-tested but not yet
  GPU-qualified. Native context is 1,048,576 tokens (capped to available GPU KV
  pages during planning and serving), 128-token pages, concurrency 4 (up to 32),
  2,048-token prefill chunks, and `--prompt-logprobs`. Sampling follows the
  model card (`temperature=1.0`, `top_p=0.95`, `top_k=64`).
- **Text precision and KV storage:** Target text layers support both
  `W4A16_NVFP4` and `MXFP8` (`weight_scale` or `weight_scale_inv`) attention
  and output projections, calibrated `NVFP4` SwiGLU MLPs (using `auto`
  A16-admitting activations on low-token decode/verify for `M <= 64` on SM120
  and `M <= 32` on SM121 and `quantized` W4A4 above those thresholds, unless
  `--native-dense-activations` is passed to force W4A4 across all row counts),
  `W4A16_NVFP4`/`NVFP4`
  (expanded on load) or unquantized `BF16` embeddings, and `W4A16_NVFP4`,
  `MXFP8`, native per-tensor `FP8`, or unquantized `BF16` `lm_head`. When the
  checkpoint stores an unquantized `BF16` `lm_head`, `--online-mxfp8` repacks
  `lm_head` to `MXFP8` on load (leaving the DFlash2 draft body unchanged);
  native per-tensor `FP8` `lm_head` checkpoints (such as
  `original-el8/Muse-Glimmer-1.5-30B-NVFP4-MXFP8-QAD` rev `b65c2b7376`,
  qualified at TP2 on SM121 with FP8 KV, vision, and DFlash2 without
  `--online-mxfp8`) load directly via `TensorFP8Weight`. With DFlash2 enabled,
  opt-in `--draft-head-quantization {nvfp4,mxfp8}` builds a separate quantized
  proposal head for `PreparedDraft` while keeping target `lm_head` verification
  untouched (`nvfp4` applies to `BF16`, `MXFP8`, and native per-tensor `FP8`
  target heads and adds `~721 MiB / world_size` persistent VRAM; `mxfp8` applies
  to unquantized `BF16` target heads without `--online-mxfp8` and adds
  `~1.3 GiB / world_size`). `--draft-head-quantization nvfp4` from a native
  per-tensor `FP8` `lm_head` is verified on SM121 TP2 (unit/CUDA parity,
  offline real-hidden-state acceptance, and combined-stack exported-core
  serving); `--draft-head-quantization mxfp8` is unit- and SM121 CUDA-tested
  but not yet live-served on exported cores. Each
  continuation stores 39 circular sliding windows of 2,048 tokens; the 13
  global NoPE layers use 128-token paged KV storage.
  `--kv-cache-dtype {fp8,bf16}` selects FP8 E4M3 (default: 60 MiB/row with
  DFlash2, 851,968 B/page at TP1) or BF16 (100 MiB/row with DFlash2,
  1,703,936 B/page at TP1). When the checkpoint sets
  `kv_cache_quant_algo="FP8"`, required paired per-layer `k_scale`/`v_scale`
  tensors are applied in paged KV writes, paged attention, and sliding-window
  staging/commit (and bypassed under `--kv-cache-dtype bf16`). Two-host TP2
  SM121 (2× GB10) qualification covers mixed-precision MXFP8/BF16 export
  (`original-el8/Muse-Glimmer-1.5-30B-NVFP4-MXFP8-QAD`) with `--online-mxfp8`,
  calibrated FP8 KV, 50-layer MXFP8 vision, 15-token DFlash2 (`--include-no-mtp`),
  and `--steering-sidecar`, followed by live `flare run` serving.
- **Unified multi-TP LCM weight sharing:** `annotate_muse_glimmer_weights`
  attaches canonical Heliopause LCM partition descriptors when
  `core_snapshot.current_lcm_shards() > 1`, deduplicating embeddings, 52 decoder
  layers, checkpoint-NVFP4 or BF16 DFlash-2 draft weights, vision, and steering
  across `TP=1` and `TP=2` deployments (and enabling cross-architecture shard
  relocation between SM121 and SM120 TP1 builds via `ignition relocate-weights`).
  Tail-padded vocabulary heads (such as `vocab_size=202048` where
  `202048 % (lcm_shards * 128) != 0`), online rank-local `draft_head`, and
  online rank-local BF16-to-NVFP4 draft dense projections remain fail-closed
  `Opaque`. Verified via CPU byte-exact TP1/TP2 reconstruction tests and live
  SM121 GB10 `TP=1+TP=2` export (`--fail-on-divergence`) plus SM120 GB202
  relocation and serving.
- **Multimodal vision (`PATCH_MERGE_IMAGE_PREPARATION` + `BRACKETED_IMAGE_LAYOUT`):**
  Prepares the 50-layer windowed/global vision tower (`MXFP8` attention and
  `mlp.fc2`, `W4A16_NVFP4` or `MXFP8` `mlp.fc1`, BF16 patch embedder with `(T,C)->(C,T)`
  column permutation, GELU adapter, text-space projection, and weightless
  perception RMSNorm) with on-GPU 32×32 bilinear position-embedding
  interpolation and 32×32-patch window partitioning across capacities
  `1024`, `4096`, and `16384` (up to 4 images of 4,096 merged tokens per
  request). Pass `--language-model-only` to omit the vision encoder and arena.
  Pass `--host-vision` to dequantize the 2D vision tower, adapter, and
  projection weights to BF16 in one mapped host slab (`~3.59 GiB` per rank)
  instead of keeping the native MXFP8/W4A16_NVFP4 weights on the GPU; this
  frees about `1.61 GiB` of device memory for KV pages while the small 1D
  norms and biases stay in VRAM. Captured vision graphs stage each layer's
  BF16 weights into transient VRAM before its matmuls, avoiding direct
  host-memory GEMM reads, and stage the patch embedder and position table into
  transient VRAM as well. It requires the vision encoder (`--host-vision`
  cannot accompany `--language-model-only`) and discrete GPU memory
  (`--host-vision` is rejected on unified-memory/integrated GPUs, where host
  mapping does not free capacity). The default remains GPU-resident quantized
  vision weights.
- **Speculation (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd`):**
  5-layer `W4A16_NVFP4` or unquantized `BF16` DFlash2 draft (resolved from a
  co-located `assistant/` directory when present, otherwise downloaded at its
  pinned `W4A16_NVFP4` revision) tapping layers 1/13/25/37/49 with 2,048-token
  FP8 sliding windows; defaults to 7 draft tokens (up to 15), 64 packed target
  rows, and 16 speculative graphs. Checkpoint precision (including TP-sharded
  BF16 grouped-convolution projections) is preserved by default; passing
  `--draft-body-quantization nvfp4` online MSE-NVFP4 quantizes unquantized BF16
  draft linear layers and replicates NVFP4-quantized grouped-convolution
  projections across ranks (62.3 MB/rank across all 10 convs, eliminating the
  10 per-round TP2 conv AllGathers).
- **Template and reasoning:** Applies
  `hyperflare_recipes/recipes/muse_glimmer/assets/chat_template.patch.json`;
  supports recipient headers (`self` reasoning, `commentary`/`user` content),
  ATEM tool calls, and `low`, `medium`, `high`, or `xhigh` reasoning effort
  (default `xhigh`).
- **Runtime steering (`--steering-sidecar PATH`):** Loads a Flare Schema-v2
  safetensors sidecar (`format = "flare-runtime-steering-v2"`, rank 1..3
  orthonormal `basis` `[R, 6656]`, scalar or `[R]` `strength` in `[0, 2]`,
  optional `post_o_proj` `read_basis` `[R, 6656]`; `pre_o_proj` is not
  implemented) indexed by decoder layer `0..51` and applies
  `project_subspace_steering` to each active layer's post-MLP block residual
  output before DFlash2 context capture. Per-request
  `core_parameters.steering_scale` in `[0.0, 1.0]` defaults to `0.0` (bit-exact
  passthrough), isolates prefix caches across scales, and hashes the sidecar
  under `muse_glimmer.steering_sidecar_sha256` (`ParameterScope.TARGET_WEIGHT`)
  so `--reuse-weights` never mixes unsteered and steered cores. SM120 TP1
  qualification covers CPU contract/decoder/manifest tests, SM120 CUDA parity,
  CUDA Graph replay, `torch.compile(fullgraph=True)`, compiled
  `ignition export`, `--reuse-weights` mismatch/match verification, and live
  `flare run` serving (`0.0` bit-exact parity, active `0.5`/`1.0` and mixed-scale
  concurrent batch isolation, prefix-cache isolation, and multimodal vision);
  two-host TP2 and SM103/SM121 remain tracked in `docs/TODO.txt`.

## `muse_spark` (`muse-spark-open-nvfp4`)

- **Checkpoint and topology:** `meta-models/Muse-Spark-Open-816B-A42B-NVFP4@4239e4db`
  (496.4 GiB stored / 507.9 GiB device, TP8 on SM120, 262,144-token context,
  128-token pages, text-only — image/audio/video not prepared, concurrency 4
  max 4, 4,096-token prefill chunks, `--prompt-logprobs`). Sampling follows the
  model card (`temperature=1.0`, `top_p=1.0`, `top_k=-1` — overriding
  `generation_config.json`'s `top_k=64`).
- **Speculation (`nvidia/Muse-Spark-Open-816B-A42B-DFlash2@fbec887a`):** 5-layer
  BF16 DFlash2 draft (~1.49 GiB/rank at TP8) tapping layers 3/19/31/47/59 with
  2,048-token unit-scale FP8 E4M3 sliding windows; defaults to 7 drafts, 32
  packed target rows, and 64-graph budget (49 packed + 3 width-one graphs at
  concurrency 4).
- **Template and reasoning:** Applies
  `hyperflare_recipes/recipes/muse_spark/assets/chat_template.patch.json`;
  reasoning effort accepts `low`, `medium`, `high`, `xhigh` (template default
  `xhigh`). Native recipient headers route `self` to reasoning, `commentary`/
  `user` to content, and tool recipients through ATEM function calls
  (`<|eom|>` separates messages; `<|eot|>` / `<|end_of_text|>` terminate).
- **Flags:** `--packed-prefill` (opt-in text-only packed `TERMINAL_PREFILL`),
  `--mixed-prefill` (ordinary width-1 and speculative Assistant MTP `width > 1`
  `MIXED` graphs), and `--native-dense-activations`.
