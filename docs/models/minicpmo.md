# MiniCPM-o 5.5 (`minicpmo`)

MiniCPM-o 5.5 (`MiniCPMO` wrapping `Qwen3_5MoeForCausalLM` under `llm.*` and
`MiniCPMWhisperEncoder` under `apm.*`) prepares the 40-layer hybrid Gated
DeltaNet and gated full-attention sparse MoE language backbone alongside its
captured 24-layer Whisper-medium audio encoder on a single GPU (`TP1`) with a
262,144-token logical context, 128-token KV pages, 4,096-token default prefill
chunks, and default concurrency 4 (`--max-concurrency` up to 32). Sampling
defaults follow OpenBMB's turn-based generation documentation linked from the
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
  `mrope_section=[11, 11, 10]`). Prefill uses SM120/SM121 TMA FP8 paged
  attention when `--kv-cache-dtype fp8` (default) is active and BF16 generic
  paged extend/decode when `--kv-cache-dtype bf16` is selected.
- **Sparse Mixture of Experts (all 40 layers):** Each layer routes tokens
  through an FP32 `256 × 2048` router with softmax top-8 renormalized weights
  (`PreparedRouter(score_func="softmax", renormalize=True)`) into 256 BF16
  SwiGLU experts (`moe_intermediate_size=512`, `PreparedBF16Experts`) summed
  with 1 sigmoid-gated shared SwiGLU expert (`shared_expert_intermediate_size=512`,
  `PreparedMLP` scaled by `sigmoid(shared_expert_gate(x))`).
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
- **KV and continuation storage:** Under default `--kv-cache-dtype fp8`, each
  128-token KV page occupies `1.25 MiB` (`1,310,720` B across 20 planes, encoded
  with `FP8_PAGE_512` for lossless Selene prefix checkpoint compression) and
  each 256-byte-aligned continuation row occupies `62.66 MiB` (`65,704,192` B).
  With `--kv-cache-dtype bf16`, each 128-token KV page occupies `2.50 MiB`
  (`2,621,440` B, `BFLOAT16` codec encoding) and each continuation row occupies
  `63.91 MiB` (`67,014,912` B).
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

| Alias | Repository | Revision | Total stored | Resident `llm.*` BF16 | Whisper audio (`apm.*` + projector) | `--online-mxfp8` (`llm.*`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `minicpm-o-5.5` | `openbmb/MiniCPM-o-5_5` | `b2edea784972888c43d42ce5c76d97ea5814d4b9` | `66.95 GiB` (`71,889,658,276` B) | `64.56 GiB` (`69,319,976,192` B) | `+597.98 MiB` (`627,023,872` B) | `63.33 GiB` (`67,999,139,072` B) |

- **`--no-audio` (default audio enabled):** Omits the 24-layer Whisper-medium
  audio tower (`597.98 MiB`), PCM upload buffer (`1.83 MiB`), per-slot audio
  feature arena, `audio_encode` graph, and `/v1/audio/transcriptions` +
  `/v1/audio/translations` endpoints.
- **`--online-mxfp8` (default off):** Quantizes dense full-attention
  (`qgkv_proj`, `o_proj`), GDN (`in_proj_qkvz`, `out_proj`), and shared-expert
  (`gate_up`, `down`) BF16 projections to MXFP8 at load time (`1.23 GiB`
  reduction) while keeping routed BF16 experts, routers, embeddings, norms,
  `lm_head`, and the BF16 Whisper audio tower in BF16.
- **`--kv-cache-dtype {fp8,bf16}` (default `fp8`):** Selects 8-bit E4M3 or
  16-bit BF16 paged KV storage across the 10 full-attention layers.
- **`--packed-prefill` and `--prompt-logprobs`:** Opt-in packed multi-request
  `TERMINAL_PREFILL` shapes and dedicated `SCORED_PREFILL` prompt-logprob
  graphs.

## Qualification and limitations

- **Qualified on NVIDIA RTX PRO 6000 Blackwell Server Edition (`SM120`, 96 GB):**
  Full `openbmb/MiniCPM-o-5_5` (`b2edea78`) BF16 TP1 export and live `flare run`
  serving verified across factual chat, SSE streaming, `enable_thinking=True`
  reasoning extraction, `QWEN_CODER` structured tool calls, `> 4,096`-token
  multi-chunk prefill (`7,771` prompt tokens), GDN+KV prefix cache reuse,
  Whisper-medium real-checkpoint WAV parity (`cos >= 0.99988`, `max_diff <= 0.03125`
  across 16 kHz and resampled 48 kHz clips up to 30 s), and live
  `/v1/audio/transcriptions` + `/v1/audio/translations` endpoints.
- **Not implemented or unqualified:** Vision (`vpm.*` / `resampler.*` + canvas
  M-RoPE), speech synthesis (`tts.*` + `Token2wav`), full-duplex 1 s TDM
  streaming, multi-turn chat `input_audio` content parts, speculative decoding
  (`DSpark` VL-only external drafter), multi-GPU tensor parallelism,
  `--online-mxfp8` / `--kv-cache-dtype bf16` / `--packed-prefill` /
  `--prompt-logprobs` full-65 GiB live `flare run` serving, and `SM103` /
  `SM121` hardware qualification.
