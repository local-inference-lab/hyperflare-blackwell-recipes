# Stateless `ENCODE` decision models (`nemotron_decision`, `d3_decision`)

Stateless zero-KV `ENCODE` decision recipes score 1 to 64 structured questions
(`choice`, `noul` / `predicate`, and `score`) over a shared string or JSON
`state` in one batched forward pass (`GraphOperation::ENCODE`, `SCORE_F32`
`float32 [B, S]`, `pages == 0`, `page_tokens == 0`, `state_rows == 0`,
`vocabulary == 0`, `PromptEncoder::PROMPT_JINJA`,
`TemplateEncoding::TEMPLATE_TEXT`), serving `POST /v1/systemone` and
`POST /v1/decisions` without autoregressive token generation.

Both recipes synthesize a standalone Jinja `chat_template` from the checkpoint's
decision schema (`decision.json` + `decision_template.jinja` on
`nemotron_decision`; `decision_config.json` on `d3_decision`) consuming Helios's
`decision_state` and `decision_question` context variables. Special delimiters
and option readout markers authored in the template resolve to their special
token IDs, while every string interpolated from `decision_state` or
`decision_question` tokenizes strictly through the ordinary tokenizer so
untrusted payloads cannot inject control tokens or option codes.

## `nemotron_decision` (`nemotron-3.5-decision-8b-bf16`, `nemotron-3.5-decision-8b-nvfp4`)

- **Backbone and readout:** 34-layer bidirectional Ministral-3 encoder
  (`model_type="ministral3"`, `hidden_size=4096`, `intermediate_size=14336`,
  32 query heads and 8 KV heads with `head_dim=128`, YaRN rotary scaling with
  `rope_theta=5e6`, `factor=16.0`, `original_max_position_embeddings=16384`, and
  Llama-4 position-dependent query scaling `beta=0.1`). All 34 layers run
  noncausal variable-length full attention (`PreparedVarlenAttention`,
  `causal=False`) across packed question sequences (`cu_seqlens`), apply final
  RMSNorm to each question's trailing `<SPECIAL_100>` (`readout_token_id=100`)
  hidden state, and project against the 256 sliced `lm_head.weight` rows
  corresponding to `decision.json`'s 256 single-token option codes into FP32
  `SCORE_F32` `[B, 256]` logits.
- **Checkpoints and precision modes:**
  - `nemotron-3.5-decision-8b-bf16` (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`
    @ `cb83b36347f5d5e018c25f9c4e5b27cf7c9eb864`): `--quantization checkpoint`
    preserves lossless BF16 weights (`18.38 GiB` stored at 8K default context);
    `--quantization mxfp8` quantizes linear projections online to blockscaled
    MXFP8 while retaining BF16 embeddings, norms, and readout rows.
  - `nemotron-3.5-decision-8b-nvfp4` (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`
    @ `0fd7092f83574b762c23aef162fe79b1c651b368`): loads calibrated ModelOpt
    mixed NVFP4 and per-tensor FP8 E4M3 projections (`TensorFP8Projection` and
    `NVFP4LinearWeight`) directly without requantization (`11.16 GiB` stored at
    8K default context).
- **Capacity flags:** `--max-sequence-tokens` (`64..131,072`, multiple of 64;
  default `8,192`), `--max-concurrency` (`1..64`, default `16`), and
  `--native-dense-activations`.

## `d3_decision` (`d3-mini`)

- **Backbone and readout:** 32-layer hybrid Qwen3.5-4B encoder (`vllm-sr/d3-mini`
  @ `df99bf4caef409eb8f3e318cf79f2daebed0cc98`, `hidden_size=2560`,
  `intermediate_size=9728`, zero-centered `Qwen3_5RMSNorm` with `eps=1e-6`,
  omitting the unused `visual.*` tower) alternating 3 causal Gated-DeltaNet
  (`linear_attention`) layers with 1 noncausal full-attention (`full_attention`)
  layer (24 GDN layers with 16 key heads, 32 value heads, `head_dim=128`, causal
  `conv1d` width 4, and 8 noncausal gated full-attention layers with 16 query
  heads, 4 KV heads, `head_dim=256`, 64-dim partial RoPE at `rope_theta=1e7`).
  Each captured `ENCODE` graph resets stateless `DeltaMetadata` on GPU
  (`fresh=True`, `accepted_tokens=1`, `initial_state_indices=0`, and disjoint
  per-row scratch slots `1..live` in `convolution_slots`, `final_state_indices`,
  and `state_indices`) so `short_conv` and GDN recurrence start from zero
  initial history on every layer without cross-layer or cross-row state sharing
  on SM120 or SM103. The final prompt token ending the empty assistant thinking
  block (`<|im_start|>assistant\n<think>\n\n</think>\n\n`) is normalized and
  projected through `readout.safetensors["weight"]` (`float32 [255, 2560]`) into
  `SCORE_F32` `[B, 255]` option logits (`<|fim_pad|>` + `<|extra_0|>`..`<|extra_253|>`).
- **Precision and capacity flags:** `--quantization {bf16,mxfp8}` (default
  `bf16`, `12.77 GiB` stored at 8K default context; `mxfp8` `9.73 GiB`),
  `--max-sequence-tokens` (`64..65,536`, multiple of 64; default `8,192`),
  `--max-concurrency` (`1..64`, default `16`), and `--native-dense-activations`.

## Limitations

- Single-GPU (`TP1`) preparation only; multi-GPU tensor parallelism is not
  implemented.
- Text and structured JSON `state` only (`vision` and `audio_input` contracts
  are absent; image assets on `/v1/systemone` are rejected with HTTP 400).
- Serving requires `NVIDIA/hyperflare-inference#1674` (`SCORE_F32` `ENCODE`
  decision-model contract).
