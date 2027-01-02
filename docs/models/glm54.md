# GLM-5.4 (`glm54`)

GLM-5.4 (`GlmLoopForConditionalGeneration`) prepares the multimodal language
and vision stack across TP4 and TP8 with a 1,048,576-token logical context,
replicated 64-record per-rank KV pages (`page_tokens=64`), 4,096-token default
prefill chunks, rectangular multi-token prediction (MTP) speculation (5 drafts
default, max 7, 128-row token capacity), and a separable 24-layer
`glm_loop_vision` encoder supporting images and timestamped video chunks
(`--language-model-only` omits vision preparation and rejects visual markers).
Sampling defaults follow the `zai-org/GLM-5.4` / `RadixArk/GLM-5.4-NVFP4` model
card: `temperature=1.0`, `top_p=0.95`, `top_k=-1`. Serving multimodal prompts
requires Helios 3D `ImageLayoutKind::Glm` position emission and GLM video
preprocessing (`NVIDIA/hyperflare-inference#1406`).

## Architecture summary

- **Looped decoder topology:** 78 physical decoder layers execute as 106
  effective layers: 26 prelude layers (`0..25`), 28 loop layers (`26..53`)
  executed for 2 cycles with per-cycle learned scalar damping gates
  (`loop_region_gate_1_{0,1}`), and 24 coda layers (`54..77`), with
  `hidden_size=6144` and `vocab_size=154880`.
- **Mixture of Experts:** Layers `0..2` use dense SwiGLU MLPs
  (`intermediate_size=12288`). Layers `3..77` and MTP layer `78` use 256 routed
  experts (`moe_intermediate_size=2048`, sigmoid routing, top-8 with
  `routed_scaling_factor=2.5`) plus 1 shared expert.
- **Attention, IndexShare, and cycle-1 sliding window:** All 78 physical layers
  and MTP layer `78` use absorbed multi-head latent attention
  (`num_attention_heads=64`, `q_lora_rank=2048`, `kv_lora_rank=512`,
  `qk_nope_head_dim=192`, `qk_rope_head_dim=64`, `v_head_dim=256`) with
  interleaved rotary embeddings (`mrope_section=[8, 12, 12]`,
  `rope_theta=8e6`). Sparse attention indexing (DSA, `index_n_heads=32`,
  `index_head_dim=128`, `index_topk=2048`, one 132-byte index record per token)
  runs on 21 full-indexer target layers (`0, 1, 2`, then every fourth layer
  starting at `6` through `74`) plus MTP layer `78`; the remaining 57 target
  layers share top-k indices from the preceding full-indexer layer. During loop
  cycle 1, layers `26..53` read and write a separate 128-token sliding-window
  latent bank (`loop_swa_window=128`) rather than the full-context bank used in
  cycle 0.
- **Vision encoder, 3D MRoPE, and video framing (`glm_loop_vision`):** A
  replicated 24-layer ViT (`hidden_size=1024`, `intermediate_size=4096`,
  `num_heads=16`, `patch_size=14`, `temporal_patch_size=2`,
  `spatial_merge_size=2`, `rms_norm_eps=1e-5` across all block, Q/K, final, and
  merger norms, unclamped SwiGLU) downsamples `2×2` patch groups through a
  `6144 × 4096` projection and SwiGLU merger (`projection_intermediate_size=10240`)
  into the 6,144-wide language hidden space. Vision graphs cover patch
  capacities `(64, 256, 1024, 4096, 16384, 32768)` with up to 8,192 visual
  features per request (`96.00 MiB` per `--image-concurrency` slot, default 4;
  `147.50 MiB` fixed upload buffers). Prefill graphs bind `prefill_positions`
  (`int64[tokens, 3]`), inject published features for `<|image|>` (`154854`)
  and `<|video|>` (`154855`) placeholders, and commit both `mrope_delta` and
  (with MTP) `last_mrope_position` (`int64[3]`) into continuation storage so
  multi-chunk mid-image boundaries and subsequent decode steps preserve exact
  3D rotary alignment. Video frontend metadata configures `Glm5NextVideoProcessor`
  defaults (`fps=2.0`, `2..2048` frames, 2-frame chunks, `16..240,000` tokens,
  timestamped `<|begin_of_image|>`/`<|end_of_image|>` framing); audio markers
  (`154834`, `154835`) remain rejected at admission.
- **KV and continuation storage:** Each replicated 64-record rank page occupies
  `3.29 MiB` (`3,452,160` bytes: 78 latent planes × `64 × 656` B + 21 index
  planes × `64 × 132` B) without MTP and `3.34 MiB` (`3,502,592` bytes) with
  MTP. In default ring mode (`paged_swa=False`), each of the 28 cycle-1
  `SWA=128` rings (`128 × 656` B = `82.00 KiB` per loop layer, `2.24 MiB` total)
  is stored directly inside `state_pool` (`CONTINUATION_STATE`) as a strided
  view spanning Helios's dynamic `STATE_ROWS` virtual extent, giving `5.64 MiB`
  (`5,917,184` bytes, including `last_mrope_position`) per MTP continuation row
  (`5.55 MiB` / `5,816,064` bytes without MTP) and native init/snapshot/restore
  transfers without a fixed SWA slot cap. Enabling `--paged-swa` moves the 28
  cycle-1 SWA banks into `KV_PAGES`, adding `1.12 MiB` (`1,175,552` bytes) per
  KV page (`4.46 MiB` with MTP, `4.41 MiB` without) and reducing each
  continuation row by `1.12 MiB` to one partial 64-record page per loop layer
  (`4.52 MiB` / `4,741,632` bytes with MTP, `4.43 MiB` / `4,640,512` bytes
  without).

## Checkpoint precision and load-time weight diet

| Alias | Repository | Revision | Stored / Draft | Checkpoint precision |
| --- | --- | --- | ---: | --- |
| `glm-5.4-nvfp4` | `RadixArk/GLM-5.4-NVFP4` | `846b0582a7c70ddbfc435c6f4a974833139c2c97` | `434.10 GiB` / `18.54 GiB` | Experts-only NVFP4 W4A4 (`group_size=16`) on target MoE layers `3..77` (`379.69 GiB` raw: `337.50 GiB` weights + `42.19 GiB` E4M3 scales); all non-expert target projections, embeddings, `lm_head`, `model.visual.*` (`1.22 GiB`, 347 tensors), and MTP layer `78` (`18.00 GiB` routed experts + `551.69 MiB` dense/attention weights) are stored in BF16. |
| `glm-5.4` | `zai-org/GLM-5.4` | `e123c583d8cea643b7fec941d9b4b925a4ca4c2b` | `726.64 GiB` / `9.63 GiB` | Native MXFP8 (`quant_method="mxfp8"`, E4M3 weights with `[1, 32]` UE8M0 `weight_scale_inv` scales) on all target and MTP layer-78 attention (`q_a_proj`, `kv_a_proj_with_mqa`, `q_b_proj`, `kv_b_proj`, `o_proj`), full-indexer `wk`/`wq_b`, dense MLPs (`0..2`), shared experts, and routed experts (`3..77`: `696.09 GiB`, MTP `78`: `9.28 GiB`). `embed_tokens`, `lm_head`, MTP `eh_proj`, `indexer.weights_proj`/`k_norm`, routers, norms, loop damping gates, and `model.visual.*` (`1.22 GiB`) are stored in BF16 (`e_score_correction_bias` in FP32). Absorbed `kv_b_proj` expands bit-exactly from MXFP8 to BF16 at load time (`+264.47 MiB`/rank target + `+3.39 MiB`/rank MTP at TP4; `+132.23 MiB`/rank target + `+1.70 MiB`/rank MTP at TP8); routed experts execute natively through `b12x` W8A8 MXFP8 (`mxfp8_e8m0_k32`) on SM120/SM121. |

By default on SM120/SM121, load-time conversion applies four memory reductions
before graph capture:

1. **Lossless compact scale format (CSF) expert scale compression
   (`--compress-expert-scales`, default on):** Encodes NVFP4 E4M3 routed-expert
   block scales losslessly (measured `46.7%`–`47.8%` scale reduction on
   `RadixArk/GLM-5.4-NVFP4` TP4 shards: `144.00 MiB` raw to `75.21`–`76.72 MiB`
   per layer; planner estimates `42%` conservatively before loading) backed by
   one shared per-rank scale-expansion scratch buffer (`144 MiB` at TP4,
   `72 MiB` at TP8). SM103 and shared-slab offload paths keep expanded scales
   automatically.
2. **Online MXFP8 for BF16 text linear projections (`--online-mxfp8`, default on):**
   Quantizes eligible BF16 target attention (`qkv_a_proj`, `q_b_proj`,
   `o_proj`), dense MLPs (`0..2`), shared experts, and padded `lm_head` to
   MXFP8 (`33/32` B/element with swizzled UE8M0 scales) to stay within TP4/TP8
   resident and offload memory budgets; pass `--no-online-mxfp8` to retain
   checkpoint BF16 weights. Absorbed `kv_b_proj`, indexers, routers, norms,
   loop damping gates, `embed_tokens`, and the 24-layer `model.visual.*` tower
   (`1.22 GiB` replicated; online MXFP8 amplifies error across 24 unclamped-SwiGLU
   blocks to `25.8%` relative L2 / `0.966` cosine for only `604 MiB` savings)
   remain in checkpoint precision.
3. **MTP layer-78 load-time quantization (defaults:
   `--draft-expert-quantization nvfp4_w4a16`,
   `--draft-projection-quantization nvfp4`,
   `--draft-head-quantization nvfp4`):** Quantizes BF16 MTP routed experts to
   NVFP4 W4A16 with CSF scales (~`13.16 GiB` total reduction vs BF16), quantizes
   eligible MTP dense/attention projections (`eh_proj`, `qkv_a_proj`, `q_b_proj`,
   `o_proj`, shared experts) to NVFP4, and builds an NVFP4 proposal head
   (`+127.64 MiB`/rank at TP4, `+63.94 MiB`/rank at TP8) while target
   verification retains its precision.
4. **Optional host-mapped token embedding (`--host-embedding`, default off):**
   Places replicated BF16 `embed_tokens` in device-visible mapped host memory
   accessed via `HostRowGather`, saving `1.77 GiB` (`1,903,165,440` bytes) of
   VRAM per rank.

### Measured real-checkpoint quantization parity (`RadixArk/GLM-5.4-NVFP4`, SM120)

Single-rank (`TP1`) operator parity measured directly against checkpoint BF16
weights on 64 real-embedding token activations (`RTX PRO 6000 Blackwell Max-Q`,
`SM120`):

| Component (quantized vs checkpoint BF16) | Cosine similarity | Relative L2 | Notes |
| --- | ---: | ---: | --- |
| Layer `0` (`qkv_a` / `q_b` / `o_proj` / dense MLP, MXFP8) | `0.99982` / `0.99988` / `0.99929` / `0.99935` | `1.91%` / `1.55%` / `3.77%` / `3.62%` | Target online MXFP8 |
| Layer `3` (`qkv_a` / `q_b` / `o_proj` / shared expert, MXFP8) | `0.99954` / `0.99983` / `0.99928` / `0.99883` | `3.03%` / `1.85%` / `3.78%` / `4.85%` | Target online MXFP8 |
| Layer `26` (`qkv_a` / `q_b` / `o_proj` / shared expert, MXFP8) | `0.99930` / `0.99967` / `0.99928` / `0.99895` | `3.73%` / `2.58%` / `3.79%` / `4.59%` | Loop layer online MXFP8 |
| `lm_head` (154,880 rows, MXFP8) | `0.99929` | `3.77%` | `89.1%` top-1, `92.2%` top-5 on layer-0 activations |
| `draft_head` (154,880 rows, NVFP4) | `0.99667` | `8.15%` | `87.5%` top-1, `86.9%` top-5 (draft proposal only) |
| MTP layer `78` (`eh_proj` NVFP4 / 256-expert MoE NVFP4 W4A16+CSF) | `0.99828` / `0.98722` | `5.86%` / `15.96%` | Draft proposal only; target verifies all tokens |
| Vision tower (`model.visual.*`, 24 blocks + merger, BF16 vs FP32) | `0.99617`–`0.99929` | `4.25%`–`8.92%` | Across 64–1,024 patches (single and 2-image varlen); beats canonical PyTorch BF16 eager/SDPA (`6.54%`–`11.61%` vs FP32) with `0.0` padding diff |

### Planned per-rank resident weight budgets

| Configuration | TP4 per rank | TP8 per rank | Target GPU fit |
| --- | ---: | ---: | --- |
| Default multimodal diet (`RadixArk/GLM-5.4-NVFP4`, BF16 vision, device `embed_tokens`) | `100.97 GiB` | `52.92 GiB` | TP4 requires `--enable-offload` on `95.59 GiB` SM120 GPUs and runs resident on `>= 128 GiB` GPUs; TP8 runs resident on 8× `95.59 GiB` SM120 GPUs. |
| Default diet + `--language-model-only` (`glm-5.4-nvfp4`) | `99.75 GiB` | `51.69 GiB` | Drops `1.22 GiB`/rank vision weights plus `147.50 MiB` upload buffers and `96.00 MiB`/slot vision arenas. |
| Default multimodal diet (`glm-5.4-nvfp4`, `--host-embedding`) | `99.20 GiB` | `51.14 GiB` | Saves `1.77 GiB`/rank of VRAM on both TP4 and TP8. |
| Default multimodal diet (`glm-5.4-nvfp4`, `--no-mtp`) | `99.54 GiB` | `52.17 GiB` | Omits MTP layer `78` and the NVFP4 proposal head. |
| Default multimodal diet + `--enable-offload --offload-only` (`glm-5.4-nvfp4`) | `10.48 GiB` | `7.67 GiB` | Non-expert + vision + MTP resident weights after offloading `379.69 GiB` (`407,686,348,800` B) of target routed experts (`9.26 GiB` TP4 / `6.45 GiB` TP8 with `--language-model-only`); fits 4× `95.59 GiB` SM120 GPUs. |
| Raw precision (`glm-5.4-nvfp4`, `--no-online-mxfp8 --no-compress-expert-scales --draft-expert-quantization bf16 --draft-projection-quantization bf16 --draft-head-quantization bf16`) | `113.11 GiB` | `59.61 GiB` | Retains checkpoint BF16 projections, BF16 vision, BF16 MTP layer `78`, and uncompressed E4M3 scales. |
| Native MXFP8 multimodal default (`zai-org/GLM-5.4`, `glm-5.4`) | `185.32 GiB` | `95.00 GiB` | Native MXFP8 weights with bit-exact BF16 `kv_b_proj`, online MXFP8 `lm_head`, NVFP4 `eh_proj` and draft head, and BF16 vision; requires SM120/SM121 resident memory (e.g., 8× `>= 128 GiB` at TP8 or 4× `>= 256 GiB` at TP4). |
| Native MXFP8 + `--no-mtp --host-embedding --language-model-only` (`glm-5.4`) | `179.77 GiB` | `90.69 GiB` | Minimum resident text-only footprint for `zai-org/GLM-5.4` without offloading. |

## Recipe-specific flags (`Glm54Parameters`)

- `--online-mxfp8` / `--no-online-mxfp8`: enable (default) or disable load-time
  MXFP8 conversion of eligible BF16 linear projections.
- `--compress-expert-scales` / `--no-compress-expert-scales`: enable (default)
  or disable lossless CSF encoding of NVFP4 routed-expert block scales on
  SM120/SM121.
- `--draft-expert-quantization {nvfp4_w4a16,bf16}` (default `nvfp4_w4a16`):
  load-time quantization of BF16 MTP layer-78 routed experts.
- `--draft-projection-quantization {nvfp4,mxfp8,bf16}` (default `nvfp4`):
  load-time quantization of eligible BF16 MTP layer-78 linear projections.
- `--draft-head-quantization {nvfp4,mxfp8,bf16}` (default `nvfp4`): separate
  quantized draft proposal vocabulary head (`bf16` shares the target head).
- `--host-embedding`: place BF16 `embed_tokens` in device-visible mapped host
  memory (`-1.77 GiB`/rank VRAM).
- `--dcp`: enable opt-in `TP=4` interleaved Decode Context Parallelism (`DCP=4`)
  on single-host PCIe SM120 (`(12, 0)`) topologies (rejects non-TP4, multi-host,
  any known GPU capability `!= (12, 0)` including SM103, SM110, SM121, or mixed
  topologies, and `--paged-swa`). Scales logical page size from `64` to `256` tokens
  (`64` local KV/index records per rank, `1,048,576 = 4,096 × 256`), sharding
  full-context KV and index history `4×` across the 4 ranks while preserving
  ring cycle-1 `SWA=128` (`32` owned SWA records per rank) and MTP-5 drafting.
- `--paged-swa`: store the 28 cycle-1 `SWA=128` banks in paged `KV_PAGES`
  regions (`PAGED_LATENT`) instead of `state_pool` per-row rings.
- `--enable-offload` (`--offload-only`, `--offload-predictor`,
  `--offload-predictor-weights`, `--offload-max-concurrency`): 3-tier MoE
  routed-expert offloading on SM120/SM121 (`auto` resolves to demand-only
  `none` unless `--offload-predictor-weights` or `--offload-predictor direct`
  is specified).
- `--image-concurrency N` / `--language-model-only`: configure active visual
  request feature slots (default `min(4, max_concurrency)`, `96.00 MiB`/slot)
  or omit the separable `1.22 GiB` vision encoder and vision graphs.
- `--no-stream-overlap`, `--native-dense-activations`, `--prompt-logprobs`.

## Qualification status

- **Verified on 4× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120`, `95.59 GiB`/GPU):**
  CPU recipe, planning, multimodal contract, frontend spec, cached-checkpoint
  byte, and chat-template patch tests; SM120 CUDA loop-op and dual-bank
  sparse-MLA component suites; SM120 CUDA real-checkpoint `model.visual.*`
  BF16 parity (64–1,024 patches, single and multi-image varlen, compiled
  `CUDAGraph` replay, zero allocator delta, bit-exact padding invariance),
  `PreparedVisionGeneration` publication and fault rejection, and end-to-end
  multimodal prefill/MTP mid-image chunk-boundary `last_mrope_position` +
  `mrope_delta` + decode parity; SM120 CUDA synthetic looped-stack, dynamic
  `STATE_ROWS` ring-SWA, and 4-GPU TP4 collective parity suites; and
  single-rank real-checkpoint BF16-vs-MXFP8, NVFP4, and lossless CSF parity on
  `RadixArk/GLM-5.4-NVFP4`; 4-GPU SM120 `TP=4` Pure `DCP=4` (`--dcp`)
  reconstruct, head-exchange, dual-bank SWA, multi-step MTP `IndexShare`
  saturation-boundary, CUDA-graph replay, and SM-40 component parity suites;
  and full 78-layer `RadixArk/GLM-5.4-NVFP4` (`--gpus 0,1,2,3 --dcp
  --enable-offload --offload-only --language-model-only --mtp-draft-tokens 5
  --include-no-mtp --prefill-chunk-size 4096`) `ignition export` (`12.46 GiB`/GPU
  fixed core mappings, `61` graphs/rank, `256`-token superpages, `1,048,576`-token
  context) plus live `flare 0.7.11 run --verify-weights --kv-cache-extend off`
  serving in both No-MTP and MTP-5 modes (`4,096` pure-VRAM KV pages =
  `1,048,576` tokens in `13.4 GiB`/GPU, up to `6,393` pages = `1,636,608` tokens
  in `21.04 GiB`/GPU uncapped; `256`-token superpage-boundary prompts; `4,391`-,
  `8,826`-, and `17,866`-token chunked prefill needle retrieval; `8,974`-token
  multi-turn prefix reuse; and multi-step MTP-5 speculative decoding at
  top-`2,048` saturation).
- **Unqualified / unsupported:** Full 78-layer exported-core `flare run`
  serving for multimodal (image and MP4/NVDEC video), non-DCP TP4
  `--enable-offload --offload-only` on 4× SM120, resident TP8 on 8× SM120,
  resident TP4 on `>= 128 GiB` GPUs, SM121, and SM103; live CUDA weight loading
  and export parity on `zai-org/GLM-5.4` (`glm-5.4`); tiered MoE offloading for
  MXFP8 routed experts (`--enable-offload` is rejected on `glm-5.4`); MXFP8
  routed experts on SM103 (rejected; `b12x` W8A8 MXFP8 experts require
  SM120/SM121); vision capacities `4096`–`32768` live serving; `--paged-swa`,
  `--host-embedding`, and `--prompt-logprobs` live serving; and `--dcp` on any
  known capability `!= (12, 0)` (SM103, SM110, SM121, mixed), multi-host, or
  non-TP4 topologies.
