# LLaDA3.0-Live (`llada3_live`, `llada3_live_talker`)

- **Checkpoints and topology:**
  - `llada3.0-live` -> `inclusionAI/LLaDA3.0-Live@b7a2ee16` (`thinker/`:
    `17,084,573,056 B` stored safetensors; `15.92 GiB` BF16 + FP32 MoE routers,
    or `8.45 GiB` online `b12x` MXFP8 resident weights; single-GPU TP1;
    32,768-token context, 64-token `LATENT_576` KV pages, default concurrency 8
    up to 64, 4,096-token prefill chunks).
  - `llada3.0-live-talker` -> `inclusionAI/LLaDA3.0-Live@b7a2ee16` (`talker/`:
    `4,974,588,948 B` stored safetensors; `4.63 GiB` BF16 Talker/MTP + FP32
    `Code2Wav`, or `2.97 GiB` online `b12x` MXFP8 Talker/MTP + FP32 `Code2Wav`;
    single-GPU TP1; 8,192-token context, 64-token KV pages, default concurrency 4
    up to 8, 256-token prefill chunks).
- **Thinker hybrid architecture and audio encoder (`llada3_live`):**
  - **24-layer BiKDA + MLA + 128-expert MoE backbone:** `hidden_size=1536`,
    `vocab_size=157248`, untied `word_embeddings` and `lm_head`, logit masking
    on `mask_token_id=156895` and trailing reserved IDs `>= 157217`. Interleaves
    18 Kimi Delta Attention layers (`idx % 4 != 3`: 16 heads x `128`, causal
    `width=4` short convolution in `CONVOLUTION_32`, L2-normalized Q/K, bounded
    decay `g = exp(-5.0 * sigmoid(exp(A_log) * (f + dt_bias)))`, FP32 recurrent
    delta matrix `[16, 128, 128]` in `FLOAT32_MATRIX_128`, gated RMSNorm) with 6
    matrix-absorbed Dense MLA layers (`idx % 4 == 3`: `q_a_proj 1536->256` +
    RMSNorm + `q_b_proj 256->3072` with `128` nope + `64` interleaved RoPE at
    `theta=6e6`, `kv_a_proj_with_mqa 1536->576` written via Triton
    `_write_latent_records_kernel` into `LATENT_576` pages, sigmoid `g_proj`
    output gate). Layer 0 uses a dense SwiGLU MLP (`4608`), and
    Layers `1..23` use 128 routed experts (`intermediate=512`, Top-8 grouped
    sigmoid routing `n_group=8, topk_group=4`, FP32 `gate.weight` and
    `expert_bias`, `routed_scaling_factor=2.5`) plus 1 shared SwiGLU expert.
  - **Captured 16 kHz `AUDIO_ENCODE` tower:** Precomputed `[400, 402]` FP32
    periodic-Hann real DFT basis (cuFFT-free inside `CoreStorage`), 128-bin
    Slaney log-mel projection, 100-frame chunked `3x Conv2d(k=3, s=2, p=1)`
    (`1 -> 480 -> 480 -> 480`, cuDNN disabled) + `conv_out(7680 -> 1280)` +
    13-step sinusoidal positions (`5` `<|audio_pad|>` tokens per 400 ms /
    `6,400`-sample duplex frame; `390` tokens per 30 s / `480,000`-sample chunk),
    32-layer 104-token-windowed Transformer, and 2-layer GELU projector
    (`1280 -> 1280 -> 1536`) writing into an owner- and generation-bound
    `audio_feature_arena` spliced at `<|audio_pad|>` (`157168`) positions.
    Serves `POST /v1/chat/completions` (`input_audio` + text),
    `POST /v1/responses`, `POST /v1/audio/transcriptions`, and
    `POST /v1/audio/translations` (`THINK_TAGS` + `QWEN_CODER`).
  - **Optional Thinker SM-budget cap (`--max-compute-sms N`, `16..512`):**
    Binds `ignition.preparation.kv_codec.bind_active_sm_budget` across the
    Thinker `prepare()` scope (kernel planning, autotuning, spawned AOT forward
    compilation, and CUDA graph capture) so online MXFP8 blockscaled
    `b12x.moe.fused_moe` cooperative persistent grids record
    `min_compute_sms <= N` instead of sizing against the export host's full SM
    count (`180` SMs uncapped on a `188`-SM RTX PRO 6000 exceeds a `170`-SM RTX
    5090 or `70`-SM RTX 5070 Ti; BF16 Thinker uses non-cooperative MoE kernels
    with `min_compute_sms == 0`). Because the budget applies across the whole
    Thinker preparation scope (including KDA, MLA, `AUDIO_ENCODE`, and dense
    projections), capping SMs trades export-host peak prefill occupancy for
    cross-SKU SM120 portability (`llada3_live_talker` contains no cooperative
    MoE kernels and exposes no SM cap).
- **Talker 24 kHz streaming speech synthesizer (`llada3_live_talker`):**
  - **28-layer Talker + 19-layer Temporal MTP + FeedbackRouter + FP32
    `Code2Wav`:** Dual-track `text_projection(text_embedding) + codec_embedding`
    (`hidden=2048`, 16 Q / 8 KV heads x `128`, Q/K RMSNorm, half-split FP32 RoPE
    `theta=1e6`, preset speaker `llada_female=3011`, `pad_after=4`, 128-frame
    sliding `codec_0` repetition-penalty ring), 19-layer Temporal Codebook MTP
    (4 shared + 15 residual layers, `1024` hidden, GPU-side `keep_recent=32`
    compaction, stateless SplitMix64 sampling of `c_1..c_15`), 15-table
    `FeedbackRouter`, and 1-frame causal FP32 `Code2Wav` (`SplitRVQ` -> causal
    `pre_conv` -> 8-layer 72-frame sliding `pre_transformer` -> 2x ConvNeXt ->
    4x `SnakeBeta` `[8, 5, 4, 3]` upsampler) emitting `[1, 1, 1920]`
    `AUDIO_PCM_F32` samples on `PREFILL` (`batch_capacity=1`) and
    `[max_active, 1, 1920]` batch-row-indexed `AUDIO_PCM_F32` samples (`80 ms` @
    `24,000 Hz`) on `DECODE` and `RESUME` (`batch_capacity=max_active`) over
    `POST /v1/audio/speech` across 10 languages (`chinese`, `english`, `french`,
    `german`, `italian`, `japanese`, `korean`, `portuguese`, `russian`,
    `spanish`) with `supports_instructions=True`. Validated `INIT` admissions
    compute a duplicate-safe per-slot `reset_mask` and reset Talker, MTP, and
    `Code2Wav` caches in-place via `masked_fill_` (`0 B` `graph_pool` temporary
    allocation) without touching active sibling slots, while rejected admissions
    and fail-closed `SNAPSHOT`/`RESTORE` (`snapshots=0`) preserve resident
    request and acoustic state; `RESUME` samples and emits at most one deferred
    `DECODE` (`sample_enabled=0`) frame per slot and rejects invalid invocations
    with error code `33`.
- **Qualification:** Qualified at TP1 on SM120 (`NVIDIA RTX PRO 6000 Blackwell
  Server Edition`, `hyperflare-inference` `457614a1`) across offline CPU
  contract/planning/CLI/frontend suites (`515 passed, 66 skipped`), `< 4 GiB`
  SM120 miniature `CoreStorage` export + lifecycle (`bf16` at
  `max_concurrency=1` and `4`, `mxfp8` at `max_concurrency=4`, and
  `mxfp8 --native-dense-activations` at `max_concurrency=4` with 4:2 GQA) +
  real-weight KDA / MLA / 128-expert MoE / AudioEncoder / `Code2Wav` parity
  tests (`tests/recipes/test_llada3_live.py`, `16` collected cases across `12`
  test functions: `11` self-contained without cached weights, `16` with cached
  `inclusionAI/LLaDA3.0-Live` snapshot), full-checkpoint `ignition export`,
  `flare inspect` (`external_extents == []`), live `flare run` serving, and
  side-by-side comparison against upstream `inclusionAI/LLaDA3.0-Live` PyTorch
  (`AutoModel` + `LLaDA3LiveDuplexSession`):
  - `llada3.0-live` (`Thinker`, `37` graphs): `BF16` (`15.98 GiB` core,
    `17.43 GiB` / `17,850 MiB` peak VRAM at `16,384` KV) completes a `400 ms`
    `16 kHz` `input_audio` duplex protocol turn in `52.1 ms` (`256.1 tok/s`
    text decode); uncapped `MXFP8` (`8.57 GiB` core, `9.93 GiB` / `10,164 MiB`
    peak VRAM at `8,192` KV, `min_compute_sms=180` on a `188`-SM RTX PRO 6000)
    completes the same audio turn in `45.1 ms` (`282.7 tok/s` text decode),
    matching Official PyTorch duplex state (`<listen>`). Exporting `llada3.0-live
    --quantization mxfp8 --max-compute-sms 62` produces an `8.57 GiB` signed
    core (`gb202-tp1-202701010354`, `external_extents == []`) verified by
    `flare inspect --json --graphs` to record `min_compute_sms == 62` across all
    captured prefill and decode graphs (`<= 62` SMs fits `70`-SM RTX 5070 Ti,
    `84`-SM RTX 5080, `170`-SM RTX 5090, and `188`-SM RTX PRO 6000 with 8-SM
    GPU KV codec headroom).
  - `llada3.0-live-talker` (`24 kHz` Talker, `6` graphs): single-stream
    (`--max-concurrency 1`) `BF16` (`4.64 GiB` core, `6.26 GiB` / `6,412 MiB`
    peak VRAM) synthesizes `24,000 Hz` English and paralinguistic-instruct
    Mandarin speech at `2.62x–2.63x` real-time factor (`1.06x–1.61x` faster than
    Official PyTorch); single-stream `MXFP8` (`3.04 GiB` core, `4.66 GiB` /
    `4,772 MiB` peak VRAM) synthesizes at `2.82x–2.84x` real-time factor
    (`1.31x–1.71x` faster than Official PyTorch), with matching
    `whisper-large-v3-turbo` ASR transcripts. Multi-stream batched execution
    (`max_concurrency=4`, limit `8`, with 4:2 GQA `enable_gqa` and layer-by-layer
    MTP compaction) is verified on CPU and SM120 miniature `CoreStorage` CUDA
    graph capture/export (`bf16`, `mxfp8`, and `mxfp8 --native-dense-activations`);
    the full-checkpoint `mxfp8` export (`--max-concurrency 4`,
    `gb202-tp1-202701011413`) serves four concurrent `/v1/audio/speech` streams
    on an RTX PRO 6000 Blackwell Workstation Edition (`1.50-1.61 s` each,
    `3.2-3.44 s` audio) and on a 16 GB 70-SM RTX 5070 Ti (`1.83-1.96 s` each).
  - Co-resident `MXFP8` Thinker (`8,192` KV) + `MXFP8` Talker (`4,096` KV) on a
    single SM120 RTX PRO 6000 GPU occupies `14.58 GiB` (`14,932 MiB`) combined
    peak VRAM and serves `400 ms` duplex frames at `47.32 ms` p50 (`48.56 ms`
    mean vs `51.98 ms` in-process Official PyTorch); on a physical 32 GB RTX
    5090 the same pair occupies `17,601 MiB` of `32,607 MiB`, serves a `400 ms`
    duplex turn in `51 ms`, and completes four concurrent Talker streams
    (`2.64-2.88 s` each). The `--max-compute-sms 62` Thinker core also serves
    on the 70-SM RTX 5070 Ti (`48 ms` duplex turn) and the 170-SM RTX 5090
    (`54 ms`), confirming the capped export on both physical SKUs.
  - Multi-GPU tensor parallelism, block-diffusion preview/verify speculation,
    SM121, and SM103 are untested on hardware.
