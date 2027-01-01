# MiniCPM5-15B-A2.5B (`minicpm5_moe`)

MiniCPM5-15B-A2.5B (`MiniCPM5MoEForCausalLM`, `model_type="minicpm5_moe"`)
prepares OpenBMB's 28-layer gated full-attention sparse Mixture-of-Experts text
model (`15B` total parameters, `~2.5B` active parameters per token) on a single
GPU (`TP1`) with a 524,288-token logical context, 128-token KV pages,
4,096-token default prefill chunks, and default concurrency 4
(`--max-concurrency` up to 32). Sampling defaults are verified from the
`openbmb/MiniCPM5-15B-A2.5B` model card (`temperature=1.0` in `[0.7, 1.0]`,
`top_p=0.95` in `[0.8, 0.95]`, `top_k=-1`, `min_p=0.0`,
`presence_penalty=0.0` in `[0.0, 1.5]`, and `repetition_penalty=1.0` in
`[1.0, 1.05]`).

## Architecture summary

- **Decoder topology (dense layer 0 + 27 sparse MoE layers):** 28 decoder
  layers (`hidden_size=2048`, `vocab_size=130560`, untied `lm_head.weight`,
  standard unit-centered `T5LayerNorm`-equivalent RMSNorm with `eps=1e-6`).
  Layer `0` (`first_k_dense_replace=1`, `mlp_layer_types[0] == "dense"`) uses a
  dense SwiGLU MLP (`intermediate_size=8192`), while layers `1..27` use sparse
  MoE blocks. Non-terminal prefill graphs skip layer-27 query/output
  projections and MoE computation (`cache_only=True`), writing only layer-27
  keys and values.
- **Gated full attention (all 28 layers):** 32 query heads and 2 KV heads
  (`head_dim=128`, 16:1 GQA, no Q/K head RMSNorm, `use_gated_attention=True`),
  full 128-dim NeoX rotary position embeddings (`rope_theta=5,000,000.0`,
  `max_position_embeddings=524,288`), and a per-head sigmoid output gate
  (`attn_output * sigmoid(gate)`). Safetensors checkpoints store `q_proj.weight`
  with shape `(8192, 2048)` packing `[query_head_i, gate_head_i]` pairs of
  128 channels across all 32 query heads; `--online-mxfp8` unpacks and fuses
  `(query, gate, k_proj, v_proj)` into one MXFP8 `qgkv_proj` GEMM per layer.
- **160-expert sigmoid top-16 MoE with ungated shared expert (layers 1..27):**
  Each sparse layer projects tokens in FP32 through `gate.weight` (`160 × 2048`,
  cast once to persistent FP32 at load time), evaluates `scores = sigmoid(logits)`, selects top-16 experts from
  `scores + e_score_correction_bias` (FP32 `(160,)`), renormalizes the gathered
  unbiased `scores` (`norm_topk_prob=True`), and scales by
  `routed_scaling_factor=3.66` (`PreparedRouter(score_func="sigmoid",
  renormalize=True, routed_scaling_factor=3.66, correction_bias=...)`). Routed
  SwiGLU experts (`n_routed_experts=160`, `moe_intermediate_size=512`, stored
  per expert in safetensors as `experts.{0..159}.{gate,up,down}_proj.weight`)
  execute in BF16 via `PreparedBF16Experts` (supporting non-power-of-two expert
  counts without zero-padding) or online NVFP4 W4A16 via
  `PreparedRoutedExperts` (`--expert-quantization nvfp4`), and sum directly
  with `1` ungated shared SwiGLU expert (`shared_experts.{gate,up,down}_proj.weight`,
  `moe_intermediate_size=512`).
- **KV and continuation storage:** Under default `--kv-cache-dtype fp8`, each
  128-token KV page across all 28 layers occupies `1.75 MiB` (`1,835,008` B
  across 56 planes) and each 256-byte-aligned continuation row occupies
  `1.754 MiB` (`1,839,360` B). With `--kv-cache-dtype bf16`, each 128-token KV
  page occupies `3.50 MiB` (`3,670,016` B, `BFLOAT16` Selene codec encoding)
  and each continuation row occupies `3.504 MiB` (`3,674,368` B).
- **Frontend contract (`XML_FUNCTION_ELEMENTS` and `<think>`):** Thinking is
  enabled by default (`<think>\n...` closed by `</think>`), end-of-sequence IDs
  are `[1, 130073]` (`</s>`, `<|im_end|>`), and tool calls use Helios's native
  `XML_FUNCTION_ELEMENTS` (`11`) streaming parser for
  `<function name="..."><param name="...">...</param></function>` (supporting
  `<![CDATA[...]]>` multi-line code or markup parameter values with optional
  surrounding tag whitespace, XML character and numeric entity unescaping
  outside CDATA, collapsed `<functionname="...">` / `<paramname="...">`
  attributes, `strict: true` JSON Schema and custom Lark/regex tool grammars,
  forced `tool_choice`, and single-token control markers `<function`,
  `</function>`, `<param`, and `</param>`).
  `assets/chat_template.patch.json` annotates `chat_template.jinja` with
  root-level closed-turn prefix boundaries.

## Export and serving

Full BF16 checkpoint precision (fits 48 GiB+ GPUs):

```sh
.venv/bin/python -m hyperflare_recipes.cli export minicpm5-15b-a2.5b --gpus 0
flare run CACHE_ENTRY --gpus 0
```

Compact online NVFP4 routed experts + MXFP8 dense projections (`8.99 GiB`
prepared weights / `9.47 GiB` fixed core storage vs `27.94 GiB` weights /
`28.37 GiB` fixed core storage in BF16, serving with `16,384` FP8 KV tokens in
`10,446 MiB` total VRAM so it fits 12 GiB and 16 GiB SM120 GPUs):

```sh
.venv/bin/python -m hyperflare_recipes.cli export minicpm5-15b-a2.5b \
  --online-mxfp8 --expert-quantization nvfp4 --gpus 0
flare run CACHE_ENTRY --gpus 0
```

## Qualification and limitations

- **Qualified on SM120 (`TP1`):** Exported and served through `flare run` on an
  NVIDIA RTX PRO 6000 Blackwell Server Edition (`96 GiB`, SM120) for
  `openbmb/MiniCPM5-15B-A2.5B` @ `060a32668a2363f99451509bac436c103e7c5268` in
  both BF16 (`26` graphs, `28.37 GiB` fixed device storage, `0` external
  extents, `18.2 ms` SSE TTFT, `170.6 tok/s` single-stream decode, `19.4k tok/s`
  `8,368`-token multi-chunk prefill) and `--online-mxfp8 --expert-quantization nvfp4`
  (`26` graphs, `9.47 GiB` fixed device storage, `10,446 MiB` live VRAM at
  `--kv-cache-limit 16384`, `1.96 s` cold start, `9.1 ms` SSE TTFT,
  `298.3 tok/s` single-stream decode, `33.9k tok/s` `8,368`-token prefill),
  covering default `<think>` reasoning, `enable_thinking: false` chat,
  streaming `XML_FUNCTION_ELEMENTS` tool calls (including `<![CDATA[...]]>`
  arguments and multi-turn `role: "tool"` continuations), and multi-turn prefix
  cache reuse (`8,361+` cached tokens).
- **Supported topology and admission bounds:** Single-GPU (`TP1`) preparation
  only; multi-token speculation (including the external
  `openbmb/MiniCPM5-15B-A2.5B-DSpark` drafter checkpoint), multi-GPU tensor
  parallelism, and `SM103` / `SM121` hardware qualification are not implemented
  or not yet qualified.
