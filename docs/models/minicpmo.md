# MiniCPM-o 5.5 (`minicpmo`)

MiniCPM-o 5.5 (`MiniCPMO` wrapping `Qwen3_5MoeForCausalLM` under `llm.*`,
`MiniCPMWhisperEncoder` under `apm.*`, and `MiniCPMV4_7VisionModel` +
`BatchedMiniCPMOMerger` under `vpm.*` and `resampler.*`) prepares the 40-layer
hybrid Gated DeltaNet and gated full-attention sparse MoE language backbone
alongside its captured 24-layer Whisper-medium audio encoder and 27-layer
sliced-canvas vision encoder on a single GPU (`TP1`) with a 262,144-token
logical context, 128-token KV pages, 4,096-token default prefill chunks, and
default concurrency 4 (`--max-concurrency` up to 32). Sampling defaults follow
OpenBMB's turn-based generation documentation linked from the
`openbmb/MiniCPM-o-5_5` model card (`docs/minicpm_o5dot5/transformers.md` and
`vllm.md`): `temperature=0.7` (`0.1..1.0`), `top_p=0.8` (`0.8..0.95`),
`top_k=100` (`20..100`), and `repetition_penalty=1.02` (`1.0..1.05`).

## Architecture summary

- **Hybrid decoder topology:** 40 decoder layers (`hidden_size=2048`,
  `vocab_size=248168`, untied `llm.lm_head.weight`, zero-centered
  `Qwen3_5MoeRMSNorm` with `eps=1e-6`) alternate 3 Gated DeltaNet
  (`linear_attention`) layers with 1 full-attention (`full_attention`) layer
  (30 GDN layers and 10 full-attention layers, ending on full-attention layer
  `39`). Non-terminal prefill graphs skip layer-39 query/output projections and
  MoE computation (`cache_only=True`), writing only layer-39 keys and values.
- **Gated DeltaNet (`linear_attention`, 30 layers):** 16 key heads and 32 value
  heads (`head_dim=128`, `conv_dim=8192`, causal `conv1d` kernel width 4, BF16
  `A_log`, `dt_bias`, and gated RMSNorm weights) executed through `PreparedGDN`
  against per-request `[8192, 3]` BF16 convolution and `[32, 128, 128]` FP32
  recurrent continuation regions.
- **Gated full attention (`full_attention`, 10 layers):** 16 query heads and 2
  KV heads (`head_dim=256`, `attn_output_gate=True`, Q/K head RMSNorm, partial
  rotary factor `0.25` = 64 rotated dimensions, `rope_theta=1e7`,
  `mrope_section=[11, 11, 10]`). When vision is enabled, prefill consumes
  3-axis `[T, H, W]` canvas M-RoPE prompt positions and records the post-prompt
  scalar `rotary_offset` in each request's continuation row (`image_state_row_bytes`).
  Prefill uses SM120/SM121 TMA FP8 paged attention when `--kv-cache-dtype fp8`
  (default) is active and BF16 generic paged extend/decode when
  `--kv-cache-dtype bf16` is selected.
- **Sparse Mixture of Experts (all 40 layers):** Each layer routes tokens
  through an FP32 `256 × 2048` router with softmax top-8 renormalized weights
  (`PreparedRouter(score_func="softmax", renormalize=True)`) into 256 SwiGLU
  experts (`moe_intermediate_size=512`, BF16 `PreparedBF16Experts` by default or
  NVFP4 W4A16 `PreparedRoutedExperts` under `--expert-quantization nvfp4`)
  summed with 1 sigmoid-gated shared SwiGLU expert
  (`shared_expert_intermediate_size=512`, `PreparedMLP` scaled by
  `sigmoid(shared_expert_gate(x))`).
- **Whisper-medium audio encoder and GPU log-mel frontend (`apm.*` +
  `audio_projection_layer.*`, default enabled; `--no-audio` omits):** A
  captured `audio_encode` (`AUDIO_ENCODE`) CUDA graph converts mono 16 kHz PCM
  uploads (`up to 30 s` / `480,000` samples) into 80-bin Slaney Whisper log-mel
  spectrograms (`n_fft=400`, `hop_length=160`, reflect-padded 400-sample
  Hann-windowed cosine/sine DFT matrices with zero cuFFT dynamic allocations,
  `log10` floor `1e-10`, dynamic `max - 8.0` clamp, and `(x + 4.0) / 4.0`
  scaling), runs the 24-layer 1,024-dim `WhisperEncoder` (`apm.*`,
  `585.97 MiB` across 367 BF16 tensors) with MiniCPM-o's `1.0 s` (`50`-frame)
  block-causal self-attention mask (`audio_chunk_length=1.0`), projects through
  `audio_projection_layer` (`1024 -> 2048 -> ReLU -> 2048`, `12.01 MiB` across 4
  BF16 tensors), and pools 5× (`AvgPool1d(5, 5)`) into 10 Hz text-space BF16
  soft tokens (`max 300` tokens for 30 s) stored in owner-bound `AudioState`
  arenas. Prefill graphs validate ownership and contiguity and inject soft
  tokens at `<|audio_pad|>` (`248076`, disjoint from vision `<unk>` `248077`)
  inside `<|audio_start|>...<|audio_end|>` (`248070..248071`), serving
  `/v1/audio/transcriptions` and `/v1/audio/translations` alongside
  `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and
  `/v1/completions`.
- **Sliced-canvas vision encoder (`vpm.*` + `resampler.*`, default enabled;
  `--language-model-only` omits):** Helios preprocesses images natively via
  `SLICED_CANVAS_IMAGE_PREPARATION` (`scale_resolution=448`, `max_slice_nums=9`,
  `patch_size=14`, `size_divisor=56`, `mean=[0.5, 0.5, 0.5]`,
  `std=[0.5, 0.5, 0.5]`) and lays out `<image>...</image>` global thumbnails
  plus `<slice>...</slice>` high-resolution tiles with 3-axis `[T, H, W]`
  canvas halo coordinates via `SLICED_CANVAS_IMAGE_LAYOUT`. Captured `vision_*`
  (`VISION`) CUDA graphs across patch capacities `(1024, 4096, 8192, 16384)` run
  the 27-layer 1,152-dim `MiniCPMV4_7VisionModel` (`vpm.*`, GPU 2D bilinear
  position-embedding interpolation from the `70 × 70` base grid and `2 × 2`
  window `vit_merger` self-attention) followed by `BatchedMiniCPMOMerger`
  (`resampler.*`, `2 × 2` spatial merge = `16×` total patch reduction into
  2,048-dim BF16 features, up to `1,024` features per image and `8,192` per
  request) writing into `VisionState` (`32.00 MiB` per image slot) and injecting
  features at `<unk>` (`248077`).
- **KV and continuation storage:** Under default `--kv-cache-dtype fp8`, each
  128-token KV page occupies `1.25 MiB` (`1,310,720` B across 20 planes, encoded
  with `FP8_PAGE_512` for lossless Selene prefix checkpoint compression) and
  each 256-byte-aligned continuation row occupies `62.66 MiB` (`65,704,448` B
  with rotary offset; `65,704,192` B with `--language-model-only`). With
  `--kv-cache-dtype bf16`, each 128-token KV page occupies `2.50 MiB`
  (`2,621,440` B, `BFLOAT16` codec encoding) and each continuation row occupies
  `63.91 MiB` (`67,015,168` B with rotary offset; `67,014,912` B without).
- **Chat template and frontend contract:** `assets/chat_template.patch.json`
  annotates the pinned `openbmb/MiniCPM-o-5_5` `chat_template.jinja` with
  closed-turn message marks, `QWEN_CODER` structured tool-call parsing,
  `<think>...</think>` reasoning extraction (`wrapping_newlines=1`,
  `terminal_markers=["<tool_call>"]`), end-of-sequence IDs
  `[248046, 248044, 248101]` (`<|im_end|>`, `<|endoftext|>`, `<|tts_eos|>`),
  `system`-only prefix boundary (`chat_template.jinja` rejects `developer` role
  messages), and `<|tts_bos|>`-prefixed non-thinking Chinese/multilingual ASR
  and English speech translation Jinja prompt templates when audio is enabled.

## Checkpoint precision and memory options

| Alias | Repository | Revision | Total stored | Resident `llm.*` BF16 | Whisper audio (`apm.*`) | Vision (`vpm.*` + `resampler.*` + upload) | `--online-mxfp8` (`llm.*`) | `--online-mxfp8 --expert-quantization nvfp4` (`llm.*`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `minicpm-o-5.5` | `openbmb/MiniCPM-o-5_5` | `b2edea784972888c43d42ce5c76d97ea5814d4b9` | `66.95 GiB` (`71,889,658,276` B) | `64.56 GiB` (`69,319,976,192` B) | `+597.98 MiB` (`627,023,872` B) | `+1.07 GiB` (`1,144,769,404` B + `32 MiB`/slot) | `63.33 GiB` (`67,999,139,072` B) | `20.20 GiB` (`21,694,104,832` B) |

- **`--language-model-only` (default vision enabled) and `--image-concurrency N`:**
  `--language-model-only` omits `vpm.*`, `resampler.*`, `37.00 MiB` vision upload
  buffers, per-slot `32.00 MiB` vision feature arenas, and `vision_*` graphs.
- **`--no-audio` (default audio enabled):** Omits the 24-layer Whisper-medium
  audio tower (`597.98 MiB`), PCM upload buffer (`1.83 MiB`), per-slot audio
  feature arena, `audio_encode` graph, and `/v1/audio/transcriptions` +
  `/v1/audio/translations` endpoints.
- **`--online-mxfp8` (default off):** Quantizes dense full-attention
  (`qgkv_proj`, `o_proj`), GDN (`in_proj_qkvz`, `out_proj`), and shared-expert
  (`gate_up`, `down`) BF16 projections to MXFP8 at load time (`1.23 GiB`
  reduction).
- **`--expert-quantization nvfp4` (default off):** Quantizes the 40 layers of
  256 BF16 routed SwiGLU experts (`60.00 GiB`) online to NVFP4 W4A16 (`16.88 GiB`,
  saving `43.12 GiB`). Combined with `--online-mxfp8`, the unified omni + Whisper
  + vision core fits within a single **32 GiB SM120 GPU (`RTX 5090`)**, leaving
  headroom to run the `5.95 GiB` `minicpm-o-5.5-speech` 24 kHz voice-cloning
  speech core concurrently on the same 32 GiB GPU (`16 GiB` SM120 targets such
  as `RTX 5070 Ti` can run `minicpm-o-5.5-speech` directly or the 15B sibling
  `minicpm5-15b-a2.5b` under `--online-mxfp8 --expert-quantization nvfp4`).
- **`--kv-cache-dtype {fp8,bf16}` (default `fp8`), `--packed-prefill`, and
  `--prompt-logprobs`:** Select 8-bit E4M3 or 16-bit BF16 paged KV storage,
  opt-in packed multi-request `TERMINAL_PREFILL` shapes, and dedicated
  `SCORED_PREFILL` prompt-logprob graphs.

## Concurrent 24 kHz speech synthesis, Mimick, and full-duplex TDM deployment

- **24 kHz zero-shot voice cloning and Mimick (`hyperflare-audio-recipes`
  `minicpm-o-5.5-speech`):** Speech generation (`tts.*` 24-layer `LlamaModel`
  talker + `Token2wav` causal Conformer/10-step DiT flow + causal HiFT 24 kHz
  vocoder + GPU `CampPlus` and `S3TokenizerV2` reference voice encoder, `5.95 GiB`
  fixed `CoreStorage`) runs as a companion `flare run` service (`:8011`)
  exposing `/v1/audio/voices` and streaming `/v1/audio/speech` alongside the
  unified omni core (`:8010`). **Mimick** speech reconstruction transcribes a
  source clip on `:8010/v1/audio/transcriptions` and re-synthesizes it on
  `:8011/v1/audio/speech` with the same clip's acoustic voice conditioning.
- **1-second TDM `/v1/realtime` (`map.realtime`) full-duplex runtime:** The
  zero-VRAM WebSocket coordinator (`minicpmo-flare-realtime`) drives `:8010` and
  `:8011` across 1-second 16 kHz audio (+ optional `1..stack_frames` video
  frame) units by cascading rolling 12-second `/v1/audio/transcriptions`,
  binary `<|listen|>` (`248102`) vs `<|speak|>` (`248103`) log-probability
  scoring via `logprob_token_ids: [248102, 248103]` on `/v1/completions`
  (`speak_threshold` default `0.3`), full `max_slice_nums=9` sliced-canvas
  `/v1/chat/completions`, and cancellable 24 kHz `/v1/audio/speech` synthesis
  (rather than persistent soft-audio KV state or hidden-state transfer between
  Thinker and Talker). It enforces `< 500 ms` explicit (`input.break`) and
  acoustic barge-in and brackets `OmniAgent-Flow` (`fc_duplex=true`) `<think>`
  reasoning, tool calls, and streaming `input.tool_result.delta`/`.done` events
  per unit. Because default recipe preparation sets `--max-concurrency 4`,
  workloads driving 16 simultaneous GPU executions without admission queueing
  should export the omni and speech cores with `--max-concurrency 16`.
- **DuFlex full-duplex agent prompting guidance:** OpenBMB's DuFlex agent pattern
  separates three developer-controlled axes in the `system` prompt and session
  configuration:
  1. **Context organization:** Declare which continuous streams (`16 kHz` 1 s
     microphone units, `1 fps` camera/screen frames or `stack_frames=5`
     sub-second filmstrips) and discrete `input.standalone_event` telemetry
     arrive on each unit, and which background audio (accompaniment, ambient
     dialogue) must be ignored unless referenced by an active instruction.
  2. **Role, turn-taking, and barge-in rules:** State explicitly when the agent
     should interrupt immediately (for example, real-time form or pronunciation
     alerts), when it must remain `<silent>` / `<|listen|>` until a visual or
     acoustic trigger condition is met (never calling tools while an instruction
     is still being spoken), and how it should adapt when interrupted mid-turn.
  3. **Tool schemas and response mode:** Provide strict JSON-schema function
     definitions via `tools` and specify whether tool completion uses
     `tool_only` (silent execution) or `tool_and_speech` (concise natural
     summary of the verified tool output).
- **Architectural relationship to frame-synchronous dual-stream audio duplex
  (`kyutai/moshiko-pytorch-bf16`):** MiniCPM-o 5.5 multiplexes 1-second audio,
  video, speech, and tool slots on a single causal language-model timeline via
  `<|listen|>`/`<|speak|>` gating and sentence-streamed 24 kHz codec synthesis,
  whereas Moshi advances parallel user and assistant 12.5 Hz (80 ms) 8-codebook
  Mimi audio streams through a 7B Temporal Transformer + Depth Transformer
  (`DepFormer`) on every 80 ms frame without turn boundaries while sharing the
  same zero-VRAM WebSocket admission, cancellation, and `AUDIO_PCM_F32`
  word-7 completion-record primitives.

## Qualification and limitations

- **Qualified `minicpmo` cores exported by `hyperflare-recipes` on NVIDIA RTX PRO
  6000 Blackwell Server Edition (`SM120`, 96 GB):**
  - Unified BF16 TP1 omni core (`gb202-tp1-202612300848`, `31` graphs,
    `67.61 GiB` device storage, `0` external extents) verified via `ignition export`
    and standalone `flare run` across factual chat, SSE streaming,
    `enable_thinking=True` reasoning, `QWEN_CODER` tool calls, `7,771`-token
    multi-chunk prefill, GDN+KV prefix cache reuse, Whisper-medium
    `/v1/audio/transcriptions` and `/v1/audio/translations` (`cos >= 0.99988`),
    and `MiniCPMV4_7VisionModel` single- and multi-image chat (`assets/fossil.png`,
    `assets/highway.png`, feature `cos >= 0.99984`).
  - Quantized `--online-mxfp8 --expert-quantization nvfp4` TP1 omni core
    (`gb202-tp1-202612301056`, `31` graphs, `23.42 GiB` fixed device storage, `0`
    external extents) verified via `ignition export` and `flare run` across
    thinking chat, `QWEN_CODER` tool calls, `assets/fossil.png` vision
    identification, and Whisper ASR (`0` failed requests).
- **External companion-stack validation (outside `hyperflare-recipes` and not
  gated by `Depends-On`):**
  - Concurrent dual-core serving (`:8010` `minicpmo` omni core paired with
    `:8011` `minicpm-o-5.5-speech` `gb202-tp1-202612301011` from external
    `hyperflare-audio-recipes`, `31,654 MiB` / `30.91 GiB` combined VRAM with
    quantized omni or `77,192 MiB` with BF16 omni) and 1-second TDM
    `/v1/realtime` (`map.realtime`) streaming via the external
    `minicpmo-flare-realtime` coordinator were exercised on `SM120` across
    zero-shot English and Chinese 24 kHz voice cloning (`RTF = 0.226`,
    `TTFT = 182.1 ms`), Mimick speech reconstruction (`spk_cos_sim = 0.7940`),
    `< 500 ms` explicit and acoustic barge-in, 5-frame screen-alert tool
    calling, the `OmniLiveAct` `odb_PR_event_reminder_176` causal 1 s
    audio+video stream, and 16 concurrent WebSocket sessions (`0` failed
    requests). Those speech and `/v1/realtime` surfaces live in external
    repositories rather than `hyperflare-recipes`.
- **Not implemented or unqualified:** Multi-turn chat `input_audio` content
  parts on `/v1/chat/completions`, speculative decoding (`DSpark` VL-only
  external drafter), multi-GPU tensor parallelism, `TieredMoeOffloadParameters`
  host-pinned expert offloading for 16 GiB omni serving, `--kv-cache-dtype bf16`
  / `--packed-prefill` / `--prompt-logprobs` full-checkpoint exports, and
  `SM103` / `SM121` hardware qualification.
