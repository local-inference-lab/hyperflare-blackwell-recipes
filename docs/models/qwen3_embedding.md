# Qwen3 Embedding (`qwen3_embedding`)

- **Checkpoint and stateless `ENCODE` topology:**
  - `qwen3-embedding-4b` -> `Qwen/Qwen3-Embedding-4B@5cf2132a`
    (`8,043,548,672` stored BF16 bytes / `7.49 GiB` BF16 device weights;
    `4,637,315,072` bytes / `4.32 GiB` with `--quantization mxfp8`; single-GPU
    TP1).
  - Stateless zero-KV `GraphOperation::ENCODE` core (`page_tokens=0`,
    `pages=0`, `state_rows=0`, `snapshots=0`, `vocabulary=0`,
    `input_vocabulary=151,665`, `sampling_defaults=None`), default `8,192`-token
    context configurable from `64` through `40,960` tokens via
    `--max-sequence-tokens`, and default concurrency `16` (up to `64`).
- **Backbone, causal varlen attention, and last-token pooling:**
  - 36-layer dense `Qwen3Model` transformer (`hidden_size=2,560`,
    `intermediate_size=9,728`, `32` query heads, `8` KV heads, `head_dim=128`,
    `rms_norm_eps=1e-6`, `rope_theta=1,000,000`, bias-free projections, SwiGLU
    MLP, no `lm_head`).
  - Each layer applies per-head `q_norm` and `k_norm` (`RMSNorm(128, eps=1e-6)`)
    before NeoX half-split FP32-angle rotary embeddings and executes packed
    causal varlen FlashAttention (`PreparedVarlenAttention(..., causal=True)`)
    segmented by `cu_seqlens = [0, L_0, L_0 + L_1, ...]` with per-item reset
    `positions` (`0..L_i - 1`), preventing padding waste and cross-item leakage
    across packed requests.
  - Last-token pooling selects packed index `cu_seqlens[i + 1] - 1` for each
    active lane `0 <= i < live_rows`, applies final `RMSNorm(2,560, eps=1e-6)`,
    L2-normalizes in FP32 (`v / max(||v||_2, 1e-12)`) into the
    `float32[batch_capacity, 2560]` `EMBEDDING_F32` readback buffer (zeroing
    inactive lanes `i >= live_rows`), and writes two-frame Helios
    `CompletionRecord` entries (`status=2`, `token_id=-1`,
    `verification_width=1`, `tokens=[-1]`) with zero host-device synchronization.
- **Tokenization, `<|endoftext|>` suffix framing, and `POST /v1/embeddings`:**
  - Packages `tokenizer.json` with `PromptEncoder.PROMPT_RAW_TEXT`
    (`encode_only=True`) and `EncodeFrontendContract(single_prefix_tokens=(),
    single_suffix_tokens=(151643,), allow_pretokenized=True)`. Appending token
    ID `151643` (`<|endoftext|>`) to Helios's `encode_ordinary_batch` output
    reproduces `Tokenizer.encode(text, add_special_tokens=True)` (`$A:0
    <|endoftext|>:0`) and matches TEI, SentenceTransformers, Transformers, and
    vLLM framing without prepending an automatic prompt.
  - Helios `POST /v1/embeddings` serves both `float` and `base64` encodings at
    the full `2,560`-dimensional width by default and slices
    `embedding[..dimensions]` with `f64`-accumulated L2 renormalization when
    `"dimensions"` in `1..2,559` (such as `1,536`) is requested.
- **Multi-bucket graph catalog and precision flags:**
  - Default `--max-sequence-tokens 8192 --max-concurrency 16` captures `16`
    `(batch_capacity, token_capacity, packed_token_capacity)` `ENCODE` graphs
    spanning `B in {1, 4, 8, 16}` up to `16,384` packed tokens across seven
    shared projection row capacities (`128`, `512`, `1,024`, `2,048`, `4,096`,
    `8,192`, `16,384`), planning `5.0 GiB` `graph_bytes`. Passing
    `--max-sequence-tokens 32768` captures `20` graphs across eight projection
    row capacities up to `32,768` packed tokens (`8.0 GiB` `graph_bytes`), and
    `--max-sequence-tokens 40960` captures `22` graphs across nine projection
    row capacities up to `40,960` packed tokens (`9.5 GiB` `graph_bytes`).
    Higher `--max-concurrency` (up to `64`) extends the batch ladder
    monotonically.
  - `--quantization {bf16,mxfp8}` defaults to lossless `bf16`. `--quantization
    mxfp8` converts all 36 layers' linear weights (`qkv`, `o_proj`, `gate_up`,
    `down`) to blockscaled MXFP8 while retaining BF16 `embed_tokens`, RMSNorms,
    RoPE, and BF16 causal varlen attention (`--native-dense-activations`
    selects quantized dense activation dispatch on MXFP8 projections).
- **Qualification:**
  - Relies on the stateless `GraphOperation::ENCODE` (`EMBEDDING_F32`,
    `encode_server_config`, `EncodeFrontendContract`, `PromptEncoder.PROMPT_RAW_TEXT`)
    runtime contract merged in `NVIDIA/hyperflare-inference@457614a1`.
  - Verified on CPU (`tests/recipes/test_qwen3_embedding.py`,
    `tests/cli/test_models.py`, `tests/preparation/test_frontend_metadata.py`)
    covering checkpoint resolution, CLI/memory planning (including short-context
    replacement checkpoints), `GraphSignature` bucket invariants,
    `flare_heliopause` `ModelContract` / `EncodeFrontendContract` protobuf
    serialization, semantic `declare_weights` coverage, strict
    `transient_storage_context` weight-load scoping, `Qwen/Qwen3-Embedding-4B`
    `<|endoftext|>` tokenization parity, and miniature 2-layer BF16 `Qwen3Model`
    numerical parity (`cosine > 0.99999` vs left-padded 2D `Qwen3Model`), packed
    cross-item isolation, Matryoshka projection parity, and two-frame
    `CompletionRecord` publication.
  - Exported via `ignition export qwen3-embedding-4b --gpus 0`
    (and `--quantization mxfp8`) and live-served via zero-flag `flare run <CORE>`
    on a single NVIDIA RTX PRO 6000 Blackwell (`SM120`, `gb202-tp1`,
    default `8,192`-token sequence cap and concurrency `16`, `16` captured `ENCODE` CUDA
    graphs) across a 40-document corpus (`19,255` prompt tokens, `12` to `5,604`
    tokens per document) against full-precision FP32 `Qwen3Model` reference
    vectors computed with identical Text Embeddings Inference (TEI)
    `<|endoftext|>` (`151643`) framing, causal attention, last-token pooling,
    and FP32 L2 normalization (`POST /v1/embeddings` with `dimensions=1536` and
    `dimensions=2560`):
    - `--quantization bf16` (`7,686.02 MiB` core payload, `12,190 MiB` peak
      VRAM, `18,828.1` prompt tokens/s): `median cosine = 0.999915` and
      `min cosine = 0.999760` at `dimensions=1536`; `median cosine = 0.999914`
      and `min cosine = 0.999751` at `dimensions=2560` (`encoding_format="base64"`
      matches `"float"` within `3.64e-9` max absolute difference; output L2
      norms `1.000000`).
    - `--quantization mxfp8` (`4,611.48 MiB` core payload, `9,086 MiB` peak
      VRAM, `24,037.9` prompt tokens/s): `median cosine = 0.996635` and
      `min cosine = 0.993331` at `dimensions=1536`; `median cosine = 0.996486`
      and `min cosine = 0.993241` at `dimensions=2560` (`~0.0034` median cosine
      drift across 36 quantized transformer blocks; workloads requiring
      `median >= 0.999` and `min >= 0.995` parity with FP32/BF16 reference
      embeddings must use the default `--quantization bf16` core).
  - Opt-in long-sequence settings `--max-sequence-tokens 32768` (`20` graphs,
    `8.0 GiB` planned `graph_bytes`) and `--max-sequence-tokens 40960` (`22`
    graphs, `9.5 GiB` planned `graph_bytes`) are verified on CPU for bucket
    catalog construction, `ModelContract` serialization, and `32 GiB` (`mxfp8`)
    / `96 GiB` (`bf16`) memory planning; SM120 CUDA graph capture and
    long-sequence (`> 8,192` tokens) numerical parity have not yet been
    executed on hardware.
  - Tensor-parallel execution (`TP > 1`) and non-Blackwell (`SM89` / `SM80` /
    `SM86`) targets are not supported by `b12x` SM120 operators in this recipe.
