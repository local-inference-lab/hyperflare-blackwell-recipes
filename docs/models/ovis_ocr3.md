# OvisOCR3 (`ovis_ocr3`)

- **Checkpoint and topology:** `ovis-ocr3` -> `ATH-MaaS/OvisOCR3`
  (`5836ee09721235682afe7229595b688e7ba750bb`, `Qwen3_5ForConditionalGeneration`,
  1.59 GiB stored / 1.40 GiB language-model device weights + 191.9 MiB vision
  tower, TP1, 32,768-token default context up to 262,144, 128-token logical
  pages, `SamplingDefaults(temperature=0.01, top_p=1.0, top_k=1)` matching
  greedy OCR decoding in the model card). Prepares vision (`512..32768` patch
  buckets, up to 8,388,608 pixels / 8,192 visual tokens per image, 16,384
  visual feature capacity per request) and `--language-model-only` text-only
  cores.
- **Architecture:** 24-layer hybrid decoder (`hidden=1024`,
  `intermediate=3584`, `vocab=248320`, tied BF16 embeddings and output head)
  combining 18 Gated DeltaNet layers (`16` key / `16` value heads,
  `head_dim=128`, `conv_kernel=4`, `6144` conv channels) with 6 full-attention
  GQA layers (`8` Q / `2` KV heads, `head_dim=256`, output-gated, partial
  `64/256` 3-axis interleaved mRoPE with sections `[11, 11, 10]`,
  `rope_theta=1e7`) and a 12-layer `768`-wide ViT (`12` heads, `head_dim=64`,
  `intermediate=3072`, `patch_size=16`, `temporal_patch_size=2`, `2x2` spatial
  patch merger to `1024`).
- **Execution regimes and SM120 CuTe-DSL kernels:**
  - Single-request decode (`B = 1`, `MEGAKERNEL_SERVE_MAX_BATCH = 1`): runs a
    single-launch 24-layer SM120 cooperative decode megakernel
    (`cute_decode_megakernel.py`) registered with
    `COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS` and `min_compute_sms = 1`,
    deriving all barriers and grid-stride work loops from runtime `gridDim.x`.
    Its per-batch barrier/accumulator buffer lives in persistent zeroed device
    storage (outside `export_zero_ranges`) and is re-zeroed after graph capture.
  - Batched decode (`B = 2..64`): runs single-launch `cute_gdn_decode_fused`
    per GDN layer, zero-SMEM `cute_qk_norm_mrope_kv_write`,
    `PreparedPagedAttention`, and `cute_attn_output_gate`.
  - Prefill (`128..6144` tokens) and 12-layer ViT: fuses bilinear position
    embedding + 2D RoPE (`cute_vision_pos_and_rope2d`), residual + LayerNorm /
    RMSNorm (+ direct MXFP8 quantization), 2D RoPE QKV split, and optional
    SM120 FP8-TMA ragged ViT attention (`compile_sm120_fmha_fp8_ragged_kernel`
    with `head_dim=64`).
- **Precision scopes:** Default export keeps BF16 weights and BF16 KV cache.
  `--online-mxfp8` converts eligible projections at load using explicit
  orthogonal `--online-mxfp8-scope` names across `{llm, llm-head} x
  {bf16kv, fp8kv} x {bf16vit, mxfp8vit, fp8vit}` (default
  `llm-bf16kv-bf16vit`). Sensitive layers (embeddings, norms, conv1d, GDN
  `A_log`/`dt_bias` FP32, GDN `in_proj_ba`, and ViT patch/pos/merger layers)
  remain BF16/FP32. FP8 vision attention (`*-fp8vit`) validates SM120
  capability and FlashInfer ragged FMHA availability before weight load.
- **Frontend assets and budgets:** Uses the shared Helios Qwen 3D mRoPE image
  contract (`QWEN_IMAGE_PREPARATION`, `QWEN_IMAGE_LAYOUT`) and SHA-256-pinned
  `hyperflare_recipes/recipes/ovis_ocr3/assets/chat_template.patch.json`
  (`annotated_template_asset`). Exact single-GPU budgets:
  `VISION_TOWER_BYTES = 201_185_792`, `STATE_ROW_BYTES_TEXT = 21_113_088`,
  `STATE_ROW_BYTES_IMAGE = 21_113_344`, `KV_PAGE_BYTES_BF16 = 1_572_864`.
- **Flags:** `--online-mxfp8`, `--online-mxfp8-scope`,
  `--native-dense-activations`, `--language-model-only`.
- **Qualification:** On single-GPU SM120 (RTX PRO 6000 Blackwell, TP1), default
  BF16 (`--max-concurrency 64 --image-concurrency 32 --prefill-chunk-size 6144`,
  64 graphs) passes `qualify.disposable_replay` across all 64 serving graphs
  (`0xA5`/`0x5A` + `0xFF` sentinels) and live `flare run --verify-weights` text
  (`B=1` megakernel and concurrent `B=4` batched decode) and document-image OCR
  serving. `--online-mxfp8 --online-mxfp8-scope llm-fp8kv-fp8vit` (57 graphs at
  `--max-concurrency 32 --image-concurrency 8 --prefill-chunk-size 4096`) passes
  `ignition export` and live `flare run --verify-weights` text and image OCR
  serving on SM120. `--language-model-only` export, other `--online-mxfp8-scope`
  presets, SM121, and SM103 hardware have not been qualified end-to-end.
