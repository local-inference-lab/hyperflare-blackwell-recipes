# Voxtral (`voxtral`)

- **Checkpoints and topology:**
  - `voxtral-mini-3b-2507` -> `mistralai/Voxtral-Mini-3B-2507@3060fe34`
    (8.71 GiB stored: 7.48 GiB sharded BF16 Llama decoder + 1.24 GiB replicated
    Whisper large-v3 audio tower and multimodal projector; declared TP1, TP2,
    or TP4).
  - `voxtral-small-24b-2507` -> `mistralai/Voxtral-Small-24B-2507@da5b4240`
    (45.19 GiB stored: 43.91 GiB sharded BF16 Llama decoder + 1.29 GiB
    replicated Whisper large-v3 audio tower and multimodal projector; declared
    TP1, TP2, or TP4).
  Both checkpoints share a 32,768-token context, 128-token KV pages, default
  concurrency 8 (max 64), 4,096-token prefill chunks, and model-card
  `SamplingDefaults(temperature=0.2, top_p=0.95, top_k=-1,
  ranges={"temperature": SamplingRange(0.01, 0.2)})` (matching the model cards'
  `temperature=0.2, top_p=0.95` chat/audio-understanding preset and clamping
  transcription `temperature=0.0` requests to the strictly positive `0.01`
  floor).
- **Audio encoder and `--max-audio-chunks`:** Replicates the 32-layer,
  1,280-dimensional Whisper large-v3 audio tower (20 heads, `head_dim=64`,
  5,120-dimensional GELU FFN, `k_proj` without bias, FP32 `embed_positions`
  added in FP32 and cast to BF16) plus the 2-layer bias-free GELU 4x temporal
  downsampling projector (`5120 -> text_hidden -> text_hidden`). Inside the
  captured `AUDIO_ENCODE` CUDA graph, `VoxtralAudioFrontend` computes cuFFT-free
  periodic-Hann STFT (`n_fft=400`, `hop_length=160`, center reflect padding)
  and Slaney 128-bin log10-mel features across the entire active padded clip
  with global `max - 8.0` dynamic-range clamping, emitting `375` `[AUDIO]`
  tokens per 30-second chunk (`480,000` samples at 16 kHz mono).
  - `--max-audio-chunks N` (`1..60`, default `2` = 60 s / `960,000` samples /
    `750` audio tokens) configures `AudioInputCapacity.max_samples`, the
    captured `audio_encode` upload buffer and encoder batch size, the per-slot
    `AudioState` feature arena, and the prompt templates' chunk clamp. Preparation
    requires `prefill_chunk_size >= max_audio_chunks * 375` and
    `max_audio_chunks * 375 + 64 <= context`.
  - `AudioState` binds every feature slot to `(owner_slot, owner_generation,
    count, start_pos)` and indexes audio features from `pos - start_pos`,
    failing closed on cross-slot mismatches, non-contiguous audio spans,
    cross-generation mid-clip restores, and invalid PCM (`error_code=129`) or
    non-finite encoder output (`error_code=192`).
- **Language model, `--online-mxfp8`, and KV cache:** BF16 Llama GQA decoder
  (`32` query heads, `8` KV heads, explicit `head_dim=128` where
  `num_heads * head_dim = 4096 != hidden_size`, `rope_theta=1e8`,
  `rms_norm_eps=1e-5`, untied `lm_head`; 30 layers / `hidden=3072` /
  `intermediate=8192` on Mini-3B, 40 layers / `hidden=5120` /
  `intermediate=32768` on Small-24B).
  - `--online-mxfp8` converts the decoder's BF16 linear projections (`qkv`,
    `o_proj`, `gate_up`, `down_proj`) to packed `MXFP8LinearWeight` storage on
    load while keeping `embed_tokens`, `lm_head`, RMSNorms, `audio_tower`
    (BF16 plus FP32 `embed_positions`), and `multi_modal_projector` in exact
    checkpoint precision. On-load conversion reduces sharded decoder weight
    memory from `7.48 GiB` to `4.68 GiB` on `voxtral-mini-3b-2507` (`5.91 GiB`
    total resident weights at TP1) and from `43.91 GiB` to `24.50 GiB` on
    `voxtral-small-24b-2507` (`25.79 GiB` total resident weights at TP1,
    fitting on a 48 GiB GPU at the default 32,768-token context). Preparation
    requires 32-aligned local projection
    input widths (`hidden_size`, `q_dim / world_size`, and
    `intermediate_size / world_size`) and still rejects pre-quantized
    checkpoints declaring `quantization_config`. Combining `--online-mxfp8`
    with `--native-dense-activations` enables quantized A8 activations across
    all dense decoder projections instead of the `auto` precision policy.
  - `--kv-cache-dtype {fp8,bf16}` selects unit-scale FP8 E4M3 (default:
    `7.5 MiB`/page on Mini-3B TP1, `10 MiB`/page on Small-24B TP1) or native
    BF16 (`15 MiB`/page on Mini-3B TP1, `20 MiB`/page on Small-24B TP1).
- **Tokenizer and endpoints:** `hyperflare_recipes/recipes/voxtral/tokenizer.py`
  converts Tekken v7 (`tekken.json`, slicing the first `130,072` of `150,000`
  BPE ranks plus `1,000` special tokens to `vocab_size=131,072`) into an inline
  `tokenizers` JSON asset. Exported cores serve:
  - `POST /v1/audio/transcriptions` using native `[TRANSCRIBE]` framing
    (`<s>[INST][BEGIN_AUDIO][AUDIO]*n[/INST][lang:XX][TRANSCRIBE]`) with
    `languages=("en", "fr", "de", "es", "it", "pt", "nl", "hi")` and
    `default_language=""` (preserving auto-detection when omitted and exact
    Tekken v7 tokenization for `lang:nl`), switching to audio-instruct framing
    when `prompt` is supplied.
  - `POST /v1/audio/translations` using audio-instruct framing (defaulting to
    English translation or following caller `prompt` for other target
    languages).
  - `POST /v1/chat/completions` using text-only Mistral Instruct v7
    `TEMPLATE_TOKEN_SEGMENTS` framing (`<s>`, `[SYSTEM_PROMPT]`, `[INST]`,
    `[/INST]`, `</s>`) with control-token isolation.
- **Qualification:** Qualified at TP1 on SM120 (`NVIDIA RTX PRO 5000 72GB
  Blackwell`, FP8 KV cache, default `--max-audio-chunks 2`) across offline CPU
  contract/planning/tokenizer tests (`tests/recipes/test_voxtral.py`), Layer-2
  CUDA parity and `CUDAGraph` replay tests (`tests/recipes/test_voxtral_cuda.py`),
  `--clean-cache` `ignition export`, and live `flare run --verify-weights`
  serving with VMM sleep/wake:
  - `voxtral-mini-3b-2507` (`3060fe34`):
    - BF16 (`hyperflare-inference@3aaf16e`, `flashinfer@199b1f1be`): `37`
      graphs, `9.06 GiB` loaded VRAM, `60.40 GiB` / `1,052,672`-token FP8 KV;
      `1.93%` LibriSpeech `test-clean` short WER (`100` clips, RTF `0.0309`),
      `2.83%` multi-chunk 30–60 s WER (`20` clips, `750` audio tokens), `4.24%`
      FLEURS 4-language macro ASR WER (`en`/`fr`/`es`/`de`, `160` clips),
      `36.50` `flores200` `spBLEU` (`60.57` `chrF`) X->En and `38.35` `spBLEU`
      En->Fr translation, `5/5` text chat checks, and `168.6 tok/s` BS=1
      streaming decode. `--max-audio-chunks 1` (`37` graphs, `9.04 GiB` loaded
      VRAM) verifies 30 s admission (`30.1 s` rejected HTTP 400) and `69.45 GiB`
      VMM sleep/wake.
    - `--online-mxfp8` (`hyperflare-inference@3640c2a`, `flashinfer@48dec6613`):
      `37` graphs, `6.27 GiB` loaded VRAM (`-2.79 GiB`), `63.20 GiB` /
      `1,101,824`-token FP8 KV (`+49,152` tokens); `1.93%` LibriSpeech short
      WER (`100` clips, RTF `0.0216`), `2.78%` multi-chunk 30–60 s WER (`20`
      clips, RTF `0.0142`), `4.27%` FLEURS 4-language macro ASR WER (`160`
      clips), `35.97` `spBLEU` (`60.11` `chrF`) X->En and `38.62` `spBLEU`
      En->Fr translation, `5/5` text chat checks, `269.10 tok/s` BS=1 streaming
      decode (`1.60x` vs BF16, `3.716 ms/tok`), and `69.37 GiB` VMM sleep/wake.
  - `voxtral-small-24b-2507` (`da5b4240`):
    - BF16 (`hyperflare-inference@3aaf16e`, `flashinfer@199b1f1be`): `37`
      graphs, `46.13 GiB` loaded VRAM, `23.34 GiB` / `303,104`-token FP8 KV;
      `1.76%` LibriSpeech `test-clean` short WER (`100` clips, RTF `0.1497`),
      `2.93%` multi-chunk 30–60 s WER (`20` clips, RTF `0.1178`), `2.88%`
      FLEURS 4-language macro ASR WER (`160` clips), `42.43` `flores200`
      `spBLEU` (`65.26` `chrF`) X->En and `47.32` `spBLEU` En->Fr translation,
      `5/5` text chat checks, `29.1 tok/s` BS=1 streaming decode, and
      `69.32 GiB` VMM sleep/wake.
    - `--online-mxfp8` (`hyperflare-inference@3640c2a`, `flashinfer@48dec6613`):
      `37` graphs, `26.65 GiB` loaded VRAM (`-19.48 GiB`), `42.81 GiB` /
      `559,104`-token FP8 KV (`+256,000` tokens / `+84.5%`); `1.76%`
      LibriSpeech short WER (`100` clips, RTF `0.0849`), `2.88%` multi-chunk
      30–60 s WER (`20` clips, RTF `0.0656`), `2.98%` FLEURS 4-language macro
      ASR WER (`160` clips), `43.19` `spBLEU` (`65.65` `chrF`) X->En and
      `46.05` `spBLEU` En->Fr translation, `5/5` text chat checks, `52.68 tok/s`
      BS=1 streaming decode (`1.81x` vs BF16, `18.982 ms/tok`), and `69.37 GiB`
      VMM sleep/wake.
  - Multi-GPU TP2/TP4, `--kv-cache-dtype bf16` exported-core serving,
    `--native-dense-activations` exported-core serving (covered in Layer-2
    CUDA parity tests), SM121, and SM103 remain implemented and untested on
    hardware (tracked in [`docs/TODO.txt`](../TODO.txt)).
