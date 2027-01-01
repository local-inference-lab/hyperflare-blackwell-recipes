# Nemotron 3.5 recipes (`nemotron_h`, `nemotron_parse`, `nemotron_retrieval`)

## Nemotron 3.5 hybrid reasoning recipes (`nemotron_h`)

Both checkpoints share `NemotronH_Omni_Reasoning_V3`, 262,144-token context,
128-token pages, C-RADIO still-image vision (video is not prepared),
`SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1, min_p=0.0)`,
default concurrency 32 (max 64), 4,096-token prefill chunks, `--prompt-logprobs`,
and LiLiCorr speculation (7 drafts default, packed 128-row target cap, 64-graph
budget). Supports `ignition bench nemotron-bolt-24gb` at TP1.

- **Checkpoints:**
  - `nemotron-bolt-24gb`: `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`
    (22.4 GiB stored / 23.3 GiB device, TP1 SM120/SM121; pairs with
    `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr`).
  - `nemotron-3.5-super-vl-nvfp4`:
    `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (69.8 GiB stored /
    69.4 GiB device, TP1 or TP2; skips the 1.65 GiB MTP tensors and video
    embedder, loading backbone, C-RADIO with `vision_final_layernorm`, and
    LiLiCorr draft).
- **Checkpoint weight formats:** Supports BF16, `IQ2_XXS`, `Q8_0`, `NVFP4`,
  `W4A16_NVFP4` (including row-wise dequantization of `W4A16_NVFP4` G16
  embeddings to BF16), and packed pseudorandom-quantized (`NRV1` G128,
  `NRV2` G16/G32/G64/G128, `NRV3` G16/G32/G128, plus byte-packed `PRQ1` G128
  routed experts, `PRQ2` dense/routed experts including G128 A4 hybrid and
  lossless G64/G256 scale expansion, and `PRQ3` dense projections with optional
  FP32 `weight_scale_2` global scales) dense and routed-expert weights,
  with `hf_quant_config.json` fallback when `config.json` omits
  `quantization_config`, split Mamba input projections (`z_proj`, `x_proj`,
  `B_proj`, `C_proj`, `dt_proj`), and row-wise dequantization of `FP8_WO`
  C-RADIO vision weights to BF16. Dense `NRV2` G128 shared experts stay on A16
  unless calibrated `input_scale` tensors are present. Synthetic NRV2 geometry
  substitution for kernel/latency benchmarking is exposed programmatically via
  `PreparationConfig(nrv2_mock_mode="hybrid"|"a16"|"a4")` rather than as a
  public catalog alias.
- **Execution and state:** Mamba-2 prefill uses b12x packed selective scan;
  decode and verification use FlashInfer state updates. Continuation rows retain
  BF16 recurrent state, convolution history, partial KV pages (FP8 E4M3 or
  block-16 `nvfp4_4o6k` under `--kv-cache-dtype nvfp4`), and LiLiCorr
  context/rollback records. When paired with a single-GPU LiteTree draft
  checkpoint (`litetree_enabled=true` and `tree_head/model.safetensors`,
  including local embedded `draft/` directories; TP2 LiteTree preparation is
  rejected at admission), preparation builds ragged/packed tree verification
  rounds with tree-masked paged attention and Mamba verification, post-accept
  KV/ring/convolution path compaction, mixed unconstrained and
  grammar-constrained chain execution, and device Markov bigram tables
  (~20 MiB per concurrency slot at 131,072 vocabulary, zero-exported on disk
  and reported in `memory_report["markov_state_bytes"]`). Routing excludes
  padded target rows via valid-token counts. Under `--autotune-effort default`
  and `--autotune-effort audit`, `PreparedLatentMoE` races `serial`,
  `overlap_immediate`, and `overlap_deferred` shared-expert schedules once per
  unique MoE geometry and active SM count through 64 rows via
  `race_compositions`, and split Mamba gates and unfused separately scaled draft
  gate/up projections race `serial` against `overlapped` at preparation time
  through 64 rows via `race_compositions` (`cache_policy="cold"`, keyed by
  active compute SM count and materialized child plans); above 64 rows, shared
  experts and split Mamba gates stay serial and unfused draft gate/up
  projections retain their fallback schedules (overlapped on SM120, serial on
  SM121). Under `--autotune-effort off`, shared experts and split Mamba gates
  keep conservative defaults (overlap through 64 rows on SM120 and through 16
  rows on SM121, serial above those thresholds, with deferred shared-expert
  launch for 2–8 tokens), and unfused separately scaled draft gate/up
  projections overlap unconditionally on SM120 and through 16 rows on SM121
  (`--no-stream-overlap` serializes all).
- **Flags (`NemotronHParameters`):** `--kv-cache-dtype fp8|nvfp4` (default
  `fp8`; `nvfp4` stores paged attention K/V in SM120/SM121 block-16
  `nvfp4_4o6k` four-plane layout, shrinking KV page bytes by 43.75% for
  +77.8% KV page capacity), `--expert-scale-compression csf` (on
  `nemotron-3.5-super-vl-nvfp4`, compresses ungated ReLU-squared NVFP4 A4
  routed-expert block scales and shares expansion scratch across routed layers;
  planning keeps the native weight budget; rejected on `nemotron-bolt-24gb`),
  `--no-stream-overlap`,
  `--native-dense-activations`, `--online-mxfp8` (requires LiLiCorr
  speculation; quantizes unquantized BF16 LiLiCorr draft-body projections to
  MXFP8), and `--draft-body-quantization mxfp8|nvfp4` (requires LiLiCorr
  speculation; quantizes unquantized BF16 draft-body projections independently
  of target and proposal-head precision, and rejects `nvfp4` when combined with
  `--online-mxfp8`).

## Nemotron-3.5-Parse document OCR recipe (`nemotron_parse`)

Single-GPU SM120 recipe for `nvidia/Nemotron-3.5-Parse` (`RadioMBartPrefixForCausalLM`,
16,384-token context, 128-token pages, default concurrency 64, 4,096-token prefill
chunks, 1-step native MTP speculation, and greedy OCR sampling defaults
`SamplingDefaults(temperature=0.01, top_p=1.0, top_k=1, repetition_penalty=1.1)`
matching the official `generation_config.json` and model card).

- **Checkpoints:**
  - `nemotron-3.5-parse` / `nemotron-parse`: `nvidia/Nemotron-3.5-Parse`
    (`c06ae3d0360b0c7ad02dd2c8ca678eb8d379f423`, 2.35 GiB stored / 1.21 GiB device,
    TP1 SM120). Architecture-compatible fine-tuned checkpoints are matched via
    `matches_nemotron_parse_config`.
- **Architecture and execution:**
  - **Vision tower (`vision.py`):** 27-layer C-RADIOv4-SO400M (`H=1152`, 16 heads
    × `D=72`, 10 CLS/register tokens, 128×128 content-normalized bilinear positional
    embedding, exact erf-GELU `4304`) plus 4× horizontal `conv2` neck and 1 summary
    token across 8 NaViT patch capacities (`1024..13312`, up to 4,096 features per
    request), using Helios `NEMOTRON_PARSE_IMAGE_PREPARATION` and
    `NEMOTRON_PARSE_IMAGE_LAYOUT` contracts with a `TokenSegments` chat template
    (`assets/chat_template.jinja`) placing image placeholders before text.
  - **Decoder and MTP (`decoder.py`, `mtp.py`, `cute_decode_megakernel.py`):**
    10-layer NoPE GQA decoder (`H=1024`, 16Q / 8KV heads × `D=64`, `FFN=4096`,
    tied `72,512 × 1,024` BF16 embedding and LM head) and a stateless 1-step
    two-linear MTP head (`extra_proj[0]` `[1024, 1024]` + `extra_heads[0]`
    `[1024, 1024]` feeding the tied LM head, no RMSNorm). Prefill and `T > 8` decode use per-layer
    `PreparedDecoder`; `T <= 8` decode and `W=2` MTP verification execute in a
    single runtime-clampable SM120 cooperative decode megakernel (`cooperative=True`,
    runtime `gridDim.x` barriers/work loops, `COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS`,
    `min_compute_sms=1`) backed by persistent zero-initialized barrier and split-K
    accumulator storage outside `export_zero_ranges`.
- **Precision scopes (`NemotronParseParameters`):** Default preparation preserves
  lossless BF16 weights and BF16 KV cache. Optional `--online-mxfp8` scopes
  (`bf16kv`, `llm-bf16kv-bf16vit`, `llm-fp8kv-bf16vit`, `all-head-bf16kv-bf16vit`,
  `all-head-fp8kv-bf16vit`, `all-head-bf16kv-fp8attn`, `all-head-fp8kv-fp8attn`,
  `all-head-bf16kv-fp8vit`, `all-head-fp8kv-fp8vit`, `llm-only`) select explicit
  MXFP8 weight planes, FP8 KV cache, and SM120/SM121 FP8-TMA ViT ragged attention
  (`compile_sm120_fmha_fp8_ragged_kernel` with calibrated static scales
  `RADIO_FP8_QK_SCALE=2.0` / `RADIO_FP8_V_SCALE=4.0`, dynamic-range bounds
  `|Q|, |K| <= 224.0` and `|V| <= 112.0`).
- **Qualification:** Qualified at TP1 on SM120 (RTX PRO 6000 Blackwell) across
  Layer 1 CPU tests, Layer 2 CUDA kernel/megakernel clamp and real-checkpoint
  parity tests, 69-graph `qualify/disposable_replay.py` sentinel replay, and
  Layer 3 `ignition export` + live `flare run` document OCR serving. On SM121
  (GB10), Layer 2 CUDA kernel, megakernel clamp, and FP8-TMA ViT `CUDAGraph`
  parity tests pass; Layer 3 `ignition export` and live `flare run` on SM121
  and SM103 remain open in [docs/TODO.txt](../TODO.txt).

## Nemotron-3.5 multimodal retrieval recipes (`nemotron_retrieval`)

Single-GPU SM120 stateless `GraphOperation::ENCODE` + `GraphOperation::VISION`
recipes for NVIDIA's Nemotron-3.5 Embed and Rerank NVFP4 family
(`Mistral3Model` / `Mistral3ForSequenceClassification`: bidirectional Ministral 3
text encoder + 24-layer Pixtral vision tower), serving `/v1/embeddings` and
`/v1/rerank` (text, image, and image+text inputs) with zero KV cache
(`page_tokens=0`, `max_sequence_tokens=16384`, default concurrency 8).

- **Checkpoints (all TP1 SM120):**
  - `nemotron-3.5-embed-1b-nvfp4`: `nvidia/Nemotron-3.5-Embed-1B-NVFP4`
    (`568022c49584f4b9b596f43070ec9b1f5e7480e5`, 1.18 GiB stored, `EMBEDDING_F32` `[B, 1536]`).
  - `nemotron-3.5-rerank-1b-nvfp4`: `nvidia/Nemotron-3.5-Rerank-1B-NVFP4`
    (`0f4b9b908e6ea0ae6669e9158672f899ef9fb307`, 1.30 GiB stored, `SCORE_F32` `[B, 1]`,
    MXFP8 self-attention + NVFP4 MLP/vision).
  - `nemotron-3.5-embed-8b-nvfp4`: `nvidia/Nemotron-3.5-Embed-8B-NVFP4`
    (`4b87b4556ec5320fe8fec698c2f56c8dbd3c2040`, 5.12 GiB stored, `EMBEDDING_F32` `[B, 4096]`).
  - `nemotron-3.5-rerank-8b-nvfp4`: `nvidia/Nemotron-3.5-Rerank-8B-NVFP4`
    (`b96668bf1022b52a9ea357ea118104c6327bb72d`, 5.12 GiB stored, `SCORE_F32` `[B, 1]`).
- **Execution:** Five Pixtral vision patch buckets (`64, 256, 1024, 4096, 6400`,
  `longest_edge=1120`, 2×2 patch merger permuted to Helios `(bh, bw, dh, dw)`
  order) publish validated BF16 features into a bounded `VisionFeatureArena` via
  masked Triton scatter kernels. Four packed bidirectional `ENCODE` buckets
  (`(512, 8, 512)`, `(2048, 8, 2048)`, `(8192, 8, 8192)`, `(16384, 4, 16384)`)
  bind per-row `vision_feature_slots` (`ValueSource::IMAGE_FEATURE_SLOT`), fuse
  projected vision features at `[IMG]` positions, run YaRN RoPE + Llama-4
  Q-scaling + `PreparedRMSNorm` + `PreparedVarlenAttention`, and compute FP32
  mean-pooled L2-normalized embeddings or linear relevance logits on GPU.
- **Qualification:** Implemented and verified at TP1 on SM120 (RTX PRO 6000
  Blackwell) across Layer 1 CPU tests, Layer 2 CUDA AOT capture/replay and HF
  parity (`Embed-1B`, `Rerank-1B`, `Embed-8B`); full Layer 3 `ignition export`,
  `qualify/disposable_replay.py`, live `flare run`, `Rerank-8B` GPU parity, and
  SM121/SM103 runs remain open pending companion contract approval
  (`NVIDIA/hyperflare-inference#1654`).
