# Ling-3.3-flash (`ling33`)

Text-only FLARE preparation recipe for `inclusionAI/Ling-3.3-flash`
(`BailingMoeV3VLForConditionalGeneration` text decoder: 72-layer hybrid
KDA + CSA Sparse MLA + 512-expert MoE).

## Architecture summary

- **72 hybrid decoder layers (`7:1` KDA : CSA Sparse MLA ratio):**
  - **63 KDA linear-attention layers** (`layer_idx % 8 != 7`):
    `num_heads = 64`, `head_dim = 128`, `short_conv_kernel_size = 4`,
    `no_kda_lora = True` (separate full-rank `f_proj` and `g_proj` projections),
    `kda_safe_gate = True` with `kda_lower_bound = -5.0`
    (`log_decay = kda_lower_bound * sigmoid(exp(A_log) * (raw_g + dt_bias))`),
    `linear_silu = True`, and sigmoid-gated per-head RMSNorm (`o_norm`,
    `group_norm_size = 1`) via `b12x` native KDA kernels.
  - **9 CSA Sparse MLA layers** (`layers 7, 15, 23, 31, 39, 47, 55, 63, 71`):
    - **MLA (`64` heads):** `q_lora_rank = 1536`, `kv_lora_rank = 512`,
      `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64`, `v_head_dim = 128`,
      interleaved RoPE (`rope_interleave = True`, `rope_theta = 20_000_000`),
      and latent RMSNorms `q_a_layernorm` (`1536`) and `kv_a_layernorm` (`512`)
      (no head-wise QK norm).
    - **CSA Indexer (`C4` weighted pooling):** `index_n_heads = 32`,
      `index_head_dim = 128`, `index_topk = 2048` (`512` 4-token blocks),
      `index_compress_ratio = 4`, `wk_gate` + learned `wk_gate_ape [4, 128]`
      softmax-weighted pooling over 4-token groups, `LayerNorm` on keys
      (`eps = 1e-6`), interleaved RoPE at block-start position, and per-head
      `weights_proj` with `head_weight_scale = 1.0`.
  - **Feed-forward & MoE:**
    - Layers `0..3`: dense SwiGLU MLP (`intermediate_size = 10240 = 80 × 128`).
    - Layers `4..71`: `512` routed experts (`moe_intermediate_size = 1280`),
      `top_k = 8`, group-limited sigmoid router (`n_group = 8`,
      `topk_group = 4`, `expert_bias` FP32, `router_dtype = "fp32"`,
      `routed_scaling_factor = 2.5`, `norm_topk_prob = True`), plus `1` shared
      expert (`1280`).
    - Per-layer SwiGLU clamping: `0` (unclamped) on layers `0..63`, `10.0` on
      layers `64..71` (`gate_act.clamp(max=10)`, `up.clamp(-10, 10)`).
  - **Context length:** `1,048,576` tokens (`1M`).

## Checkpoint precision and KV/state sizing

| Alias | Repository | Revision | Stored | Precision |
| --- | --- | --- | ---: | --- |
| `ling-3.3-flash` | `inclusionAI/Ling-3.3-flash` | `dc830a57e4d00d675978946b7a48f33115a6af6c` | `527.74 GiB` | FP8 E4M3 with FP32 `[128, 128]` `weight_scale_inv` on attention/KDA linears, dense MLPs, shared experts, and 512 routed experts; BF16 on `word_embeddings`, `lm_head`, `norm`, `b_proj`, `g_proj`, `w_kc`, `w_vc`, and CSA indexers; FP32 on `gate.weight` (`router_dtype="fp32"`), `A_log`, `dt_bias`, and `expert_bias`. |

- **KV page footprint (9 CSA MLA layers only):**
  - Per logical rank page (`256` local tokens = `256 * dcp_size` global tokens):
    `9 × (256 × 656 B + 64 × 132 B) = 1,587,456 B` (`1.51 MiB` per page, using
    packed 656-byte `GLM_NSA` FP8-latent + BF16-RoPE records).
  - Under `DCP = 1` (`--no-context-parallel` or `--dcp-size 1`), every TP rank
    stores identical pages (`HistoryRegion.replicated = True`). Under
    `DCP ∈ {2, 4, 8, 16}`, global positions are striped in 4-token CSA blocks
    (`owner = (pos // 4) % dcp_size`), keeping C4 pooling 100% rank-local and
    marking KV/index regions per-rank (`replicated = False`).
- **Continuation state footprint (`state_pool`, 63 KDA + 9 CSA tails):**
  - Each KDA layer stores `FP32 [64 // world_size, 128, 128]` recurrent state
    and `BF16 [3 * (64 // world_size) * 128, 3]` convolution history.
  - Each CSA layer stores `BF16 [2, 4, 128]` incomplete-block pooling tails and
    `int64 [4, 3]` position history.

## Preparation flags and qualification scope

- **Supported GPUs & topologies:** SM120/SM121 (Blackwell) GPUs only (native
  FlashInfer SM12x Block-FP8 MoE kernels; non-SM12x GPUs such as SM103 are
  rejected at planning and preparation time); `world_size ∈ {4, 8, 16}`
  (feasible for the 540 GiB Block-FP8 text weights).
- `--dcp-size {1,2,4,8,16}` / `--no-context-parallel`: selects decode context
  parallelism over divisors of `world_size` and `64` MLA heads.
- `--native-dense-activations` / `--prompt-logprobs`: supported through the
  shared FLARE preparation session and `PreparedScoredPrefill` graphs.
- Verified sampling defaults (from the `inclusionAI/Ling-3.3-flash` model card):
  `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`.

**Current qualification boundary:** Unit contracts, CLI resolution,
`FakeTensorMode` tracing, and SM121 (`GB10`) CUDA numerical parity against
`modeling_bailing_moe_v3_3.py` (KDA, CSA 4× indexer, Sparse MLA, group-limited
MoE with `limit = 0` and `limit = 10` in native SM12x Block-FP8 against BF16 reference,
DCP=2/4 candidate merge and LSE combine, end-to-end `prepare_rank()` + `usage()`
with CUDA graph capture/replay, scratch poisoning, and `compile_decoder=True`) are
validated. Full 72-layer multi-GPU (`TP4`/`TP8`) checkpoint export and live
`flare run` serving are tracked as follow-up qualification.

## Implementation Notes

- **Router Precision & Masking:** The MoE router projection preserves native
  FP32 `gate.weight` and runs in FP32 (matching `router_dtype="fp32"`) with
  `float("-inf")` masking on excluded expert groups so negative `expert_bias`
  terms never leak excluded groups into top-k. Peer EP expert IDs outside a
  rank's local slice are marked `-1` so FlashInfer's SM12x route metadata
  kernels skip them natively without wasting expert-0 compute.
- **Block-FP8 `128x128` TP Alignment:** Dense MLP
  (`intermediate_size = 10240 = 80 × 128`) and shared expert
  (`moe_shared_expert_intermediate_size = 1280 = 10 × 128`) weights are
  partitioned on exact 128-row scale-block boundaries across TP ranks and
  zero-padded to a uniform padded extent across ranks, avoiding mid-block scale
  misalignment at TP4/TP8/TP16.
- **Follow-ups (intentionally omitted from this text-only PR):**
  - **Vision (`Qwen3VLMoeVision` + `linear_proj`):** requires Helios
    `LING_IMAGE_PREPARATION` / `LING_IMAGE_LAYOUT` (CLIP mean/std normalization
    and centered signed 3D MRoPE coordinates with axis-0 `mrope_delta`).
  - **DSpark (`inclusionAI/Ling-3.3-flash-dspark`):** requires 63-layer KDA
    verification-record replay (`components/kda_speculation.py`) and
    `PreparedParallelDraftRound` integration for the 3-layer SWA MLA drafter.
