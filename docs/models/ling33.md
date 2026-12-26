# Ling-3.3-flash (`ling33`)

Ling-3.3-flash (`inclusionAI/Ling-3.3-flash`, `BailingMoeV3VLForConditionalGeneration`)
is a 560B-parameter (25B active) hybrid-linear Mixture-of-Experts model with a
1,048,576-token context window and an optional 3-layer DSpark speculative drafter
(`inclusionAI/Ling-3.3-flash-dspark`, `LingV3ForCausalLMDSparkMLA`).

## Architecture

- **72-layer 7:1 hybrid decoder (`layer_group_size`):**
  - **63 Kimi Delta Attention (KDA) layers** (`layer_group_size[i] == 1`):
    64 heads × 128 head dimension (`width = 8192`), `no_kda_lora = True`
    (direct `f_proj` and `g_proj` projections), `kda_safe_gate = True`,
    `kda_lower_bound = -5.0`, `short_conv_kernel_size = 4` (SiLU depthwise
    convolution), and per-head sigmoid-gated RMSNorm (`o_norm`, `eps = 1e-6`).
    Executed through `b12x.sequence.short_conv`, `b12x.sequence.kda_prefill`,
    and `b12x.sequence.gdn_decode`.
  - **9 Compressed Sparse Attention (CSA) MLA layers** (`layer_group_size[i] == 0`,
    indices `7, 15, 23, 31, 39, 47, 55, 63, 71`):
    64 attention heads, `q_lora_rank = 1536`, `kv_lora_rank = 512`,
    `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64`, `v_head_dim = 128`,
    interleaved RoPE (`rope_theta = 20,000,000`, `mrope_section = [8, 12, 12]`),
    direct absorbed `w_kc [64, 128, 512]` and `w_vc [64, 512, 128]`, and
    head-wise sigmoid output gating (`g_proj [64, 4096]`).
    Each CSA layer pairs with a 4× weighted-pooling indexer (`index_n_heads = 32`,
    `index_head_dim = 128`, `index_compress_ratio = 4`, `index_topk = 2048` /
    `512` complete blocks plus up to `3` trailing causal tokens = `<= 2051`
    selected KV slots, post-pooling `LayerNorm(128, eps = 1e-6)`, and leading-64
    interleaved RoPE using the block's first token position).
- **Feed-forward and MoE blocks:**
  - Layers `0..3`: dense SwiGLU MLP (`intermediate_size = 10240`, unclamped).
  - Layers `4..71`: 512 routed experts (`moe_intermediate_size = 1280`,
    `top_k = 8`, group-limited sigmoid routing `n_group = 8`, `topk_group = 4`,
    `expert_bias`, `routed_scaling_factor = 2.5`, `norm_topk_prob = True`) plus
    1 shared expert (`intermediate_size = 1280`).
  - Per-layer SwiGLU clamping (`expert_swiglu_limit_list` and
    `share_expert_swiglu_limit_list`): unclamped on layers `0..63`; clamped at
    `10.0` (post-SiLU gate upper bound `10.0`, up projection `[-10.0, 10.0]`) on
    layers `64..71`.
- **Vision tower (`Qwen3VLMoeVision`) and 3D MRoPE:**
  - 27-block ViT (`hidden_size = 1152`, `intermediate_size = 4304`,
    `num_heads = 16`, `patch_size = 16`, `spatial_merge_size = 2`,
    `temporal_patch_size = 2`, `num_position_embeddings = 2304`,
    `disable_merger_proj = True`) followed by `linear_proj`
    (`4608 -> 4096 -> 4096` GELU).
  - Centered 3D MRoPE coordinates (`H = t + y - (h - 1) // 2`,
    `W = t + x - (w - 1) // 2`, advancing by `t_max + 1`) with CLIP
    normalization (`mean = [0.48145466, 0.4578275, 0.40821073]`,
    `std = [0.26862954, 0.26130258, 0.27577711]`).
  - Live native HTTP multimodal serving requires a companion Helios runtime
    `ImageLayoutKind` / `ImagePreparationKind` addition
    (`LING_IMAGE_PREPARATION` / `LING_IMAGE_LAYOUT`); until that Helios enum is
    installed, `contract.prepare(...)` without vision graphs serves the text stack
    against `NVIDIA/hyperflare-inference` `main` while `ling33/vision.py`
    provides the prepared GPU vision encoder and 3D MRoPE operators.
- **DSpark drafter (`inclusionAI/Ling-3.3-flash-dspark`):**
  - 3 BF16 SWA (`swa_window_size = 2048`) MLA layers with head-wise `g_proj`
    gating and 128-expert BF16 MoE (`top_k = 4`) + 1 TP-sharded BF16 shared expert, tapping
    target CSA layers `[55, 63, 71]` via `target_norm(target_proj(cat))`,
    `block_size = 5`, `mask_token_id = 156894`, low-rank Markov transition head
    (`markov_rank = 256`), and pre-norm Markov-augmented confidence head
    (`confidence_head_with_markov = True`, input width `4352`).

## Checkpoint precision and KV/state sizing

| Alias | Repository | Revision | Stored / Draft | Precision |
| --- | --- | --- | ---: | --- |
| `ling-3.3-flash` | `inclusionAI/Ling-3.3-flash` | `dc830a57e4d00d675978946b7a48f33115a6af6c` | `527.74 GiB` / `11.97 GiB` | FP8 E4M3 with FP32 `[128, 128]` `weight_scale_inv` on attention/KDA linears, dense MLPs, shared experts, and 512 routed experts; BF16 on `word_embeddings`, `lm_head`, `norm`, `b_proj`, `g_proj`, `w_kc`, `w_vc`, CSA indexers, vision tower, `linear_proj`, and DSpark draft weights; FP32 on `A_log`, `dt_bias`, and `expert_bias`. |

- **KV page footprint (9 CSA MLA layers only):**
  - Per logical rank page (`256` local tokens = `256 * dcp_size` global tokens):
    `9 × (256 × 656 B + 64 × 132 B) = 1,587,456 B` (`1.51 MiB` per page, using packed 656-byte `GLM_NSA` FP8-latent + BF16-RoPE records).
  - Under `DCP = 1` (`--no-context-parallel` or `--dcp-size 1`), every TP rank
    stores identical pages (`HistoryRegion.replicated = True`). Under
    `DCP ∈ {2, 4, 8, 16}`, global positions are striped in 4-token CSA blocks
    (`owner = (pos // 4) % dcp_size`), keeping C4 pooling 100% rank-local and
    marking KV/index regions per-rank (`replicated = False`).
- **Continuation state footprint (`state_pool`, 63 KDA + 9 CSA tails):**
  - Each KDA layer stores `FP32 [64 // world_size, 128, 128]` recurrent state
    and `BF16 [3 * (64 // world_size) * 128, 3]` convolution history.
  - Each CSA layer stores `BF16 [2, 4, 128]` incomplete-block pooling tails and
    `int64 [4, 3]` 3D MRoPE positions.

## Preparation flags and qualification scope

- `--dcp-size {1,2,4,8,16}` / `--no-context-parallel`: selects decode context
  parallelism over divisors of `world_size` and `64` MLA heads.
- `--speculative-method dspark`: configures the 3-layer DSpark drafter
  (`block_size = 5`: 1 anchor + `--mtp-draft-tokens 4`, companion `inclusionAI/Ling-3.3-flash-dspark`).
- Verified sampling defaults (from the `inclusionAI/Ling-3.3-flash` model card):
  `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`.

**Current qualification boundary:** Unit contracts, CLI resolution,
`FakeTensorMode` tracing, and SM121 (`GB10`) CUDA numerical parity against
`modeling_bailing_moe_v3_3.py` (KDA, CSA 4× indexer, Sparse MLA, group-limited
MoE with `limit = 0` and `limit = 10` in both BF16 and native SM12x Block-FP8,
DCP=2/4 candidate merge and LSE combine, `Qwen3VLMoeVision` + `linear_proj` +
3D MRoPE, DSpark 3-layer SWA MLA + Markov + confidence head, and multi-layer
hybrid stack CUDA graph capture/replay with scratch poisoning) are validated.
Full 72-layer multi-GPU (`TP4`/`TP8`) checkpoint export and live `flare run`
serving (including live multimodal HTTP serving once Helios `LING_IMAGE_LAYOUT`
lands) are not yet qualified.


## Implementation Notes

- **Router Precision & Masking:** The MoE router projection executes directly in FP32 (matching `router_dtype="fp32"`) with `float("-inf")` masking on excluded expert groups so negative `expert_bias` terms never leak excluded groups into top-k.
- **Block-FP8 `128x128` TP Alignment:** Dense MLP (`intermediate_size = 10240 = 80 x 128`) and shared expert (`moe_shared_expert_intermediate_size = 1280 = 10 x 128`) weights are partitioned on exact 128-row scale-block boundaries across TP ranks and zero-padded to a uniform padded extent across ranks, avoiding mid-block scale misalignment at TP4/TP8/TP16.
- **Vision & DSpark Wiring:** `prepare_rank()` wires `vision{capacity}` graphs (with `QWEN_IMAGE_PREPARATION` / `QWEN_IMAGE_LAYOUT` and `preprocessor_config.json`) unless `--language-model-only` is passed, and `scored_prefill` when prompt logprobs are enabled. Standalone `ling33/dspark.py` checkpoint loading and `PreparedDSparkModel` HF parity are implemented and tested, while `prepare_rank()` currently fails closed with `NotImplementedError` on `dspark_snapshot` pending KDA verification-record replay (`components/kda_speculation.py`) and `PreparedParallelDraftRound` integration.
