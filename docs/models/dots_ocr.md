# Dots.OCR (`dots_ocr`)

- **Checkpoint and topology:** `dots-ocr` -> `dots-studio/dots.mocr` pinned at
  `6f8b484f2b2ab8f8fb7817ca41b38958776ca9aa` (`DotsOCRForCausalLM`, MIT license,
  6.08 GB stored / 3.55 GB LLM device + 2.52 GB separable vision tower, single
  GPU `TP=1`, 16,384-token context, 128-token logical pages,
  `SamplingDefaults(temperature=0.1, top_p=1.0, top_k=-1)`). Prepares text and
  PatchMerge vision (`14x14` patches, `2x2` spatial merge, up to 32,768 patches
  or 8,192 merged tokens per image across 10 captured patch capacities
  `512..32768`, up to 8 images per request, Bracketed image layout).
- **Architecture:** 42-layer `DotsVisionTransformer` (`hidden=1536`, 12 heads,
  2D NeoX RoPE, SwiGLU intermediate `4224`, RMSNorm `1e-5` with post-trunk
  RMSNorm `1e-5` + merger LayerNorm `1e-6`) paired with a 28-layer dense
  Qwen2.5-1.5B decoder (`hidden=1536`, 12 Q / 2 KV heads, head dim `128`,
  SwiGLU intermediate `8960`, QKV bias, RMSNorm `1e-6`, 1D RoPE
  `theta=1,000,000`).
- **Precision scopes (`--online-mxfp8`, `--online-mxfp8-scope`):**
  - Default preparation runs BF16 weights and BF16 KV cache.
  - `--online-mxfp8` converts projections to MXFP8 at load time. Supported
    scopes: `bf16kv-fp8vit` (default on SM120/SM121), `all-head-bf16kv-fp8vit`,
    `bf16kv`, `all-head-bf16kv`, `all`, `all-head`, and `llm-only`.
  - FP8-KV scopes (`all`, `all-head`, `llm-only`) store unit-scale FP8 E4M3 KV
    cache, halving page and continuation partial-page bytes from 3,670,016 to
    1,835,008 bytes.
  - Patch embed and merger projections stay BF16 across all scopes.
- **Native CuTe-DSL kernels and 28-layer decode megakernel:**
  - `cute_kernels.py` provides fused patch extraction + 2D RoPE, vision QKV
    split + 2D RoPE (BF16 and FP8), post-trunk RMSNorm + LayerNorm, LLM QKV
    bias + 1D RoPE + paged KV write, SM120/SM121 fused residual + RMSNorm +
    MXFP8 activation quantization (for prefill `M >= 128` and ViT blocks), and
    SM120/SM121 FP8 ragged vision attention via FlashInfer
    `compile_sm120_fmha_fp8_ragged_kernel`.
  - For `B=1` decode under `--online-mxfp8` on SM120/SM121,
    `cute_decode_megakernel.py` runs all 28 dense MXFP8 decoder layers in one
    cooperative launch with runtime `grid_dim()[0]` grid-stride scheduling, a
    3-slot ring cooperative barrier in persistent zero-initialized scratch,
    `cooperative_grid_policy = "clamp_largest_axis"`, and
    `min_compute_sms = 2`. Batch sizes `B >= 2`, BF16 exports, SM103 devices,
    and GPUs/partitions with fewer than 2 active compute SMs use the
    layer-by-layer decoder path.
- **Hardware gating and qualification:**
  - Single-GPU SM120 (NVIDIA RTX PRO 6000 Blackwell) is qualified for BF16
    and `--online-mxfp8` (`bf16kv-fp8vit`). On SM121 (DGX Spark), only
    BF16 image serving is qualified.
  - On SM103, fused pre-encoded MXFP8 projections and the SM120/SM121 decode
    megakernel are disabled so `--online-mxfp8` falls back to `PreparedRMSNorm`
    + `QuantizedProjection` and layer-by-layer decoding.
  - FP8 ragged vision attention requires compute capability `12.0` or `12.1`
    (SM120/SM121): default `--online-mxfp8` falls back to BF16
    `PreparedVarlenAttention` on SM103 and other non-SM120/SM121 GPUs, while
    explicit `*-fp8vit` scopes are rejected at admission on unsupported GPUs.
  - SM121 MXFP8 serving, SM103, CUDA Green Context partitions and
    `--reuse-weights` remain open in [docs/TODO.txt](../TODO.txt).
- **Frontend and template:** `frontend.py` validates checkpoint tokenizer IDs
  and `generation_config.json` `eos_token_id` (`[151643, 151672, 151673]`),
  strips the outer `<|img|>` / `<|endofimg|>` wrapper around `<|imgpad|>` for
  Helios's Bracketed PatchMerge layout, and inserts `{%- mark -%}` prefix
  boundaries after each closed message envelope (failing closed if any expected
  marker is missing).
- **Flags:** `--online-mxfp8`, `--online-mxfp8-scope`,
  `--language-model-only`, `--image-concurrency`, `--native-dense-activations`.

## DGX Spark (GB10, SM121) BF16 image serving

Use BF16 weights, KV cache and vision attention with the 16,384-token
context. The stock recipe fixes temperature at `0.1`. Omit the request
temperature to use that value.

BF16 exports contain no stacked MXFP8 weights, so decoding runs layer by
layer even at batch size one. With `--online-mxfp8`, SM121 can use the
decode megakernel at batch size one when the cooperative launch requirements
are met. MXFP8 serving remains unqualified on GB10.

On one GB10 GPU with `NVIDIA/hyperflare-inference@21b6e4b6` and
`local-inference-lab/flashinfer@84fa0d61`, all 34 graphs in the BF16
export configuration passed `qualify.disposable_replay` with the `0xa5`
and `0x5a` scratch fills. The 34 graphs comprise 10 vision graphs,
5 prefill and 4 terminal prefill graphs, plus 5 graphs (decode, resume,
init, restore and snapshot) for each batch capacity of 1, 2 and 4.

Use the same preparation flags for replay and export. After export, set
`CORE` to the printed cache entry and run the server command with a
trusted local publisher.

```bash
args=(dots-ocr --gpus 0 --max-concurrency 4 --image-concurrency 4
      --prefill-chunk-size 2048 --compile-workers 1 --autotune-effort off)
.venv/bin/python -m qualify.disposable_replay "${args[@]}" --output dots-ocr-gb10.json
.venv/bin/ignition export "${args[@]}"
flare run "${CORE:?Set CORE to the exported cache entry}" --gpus 0 --verify-weights \
  --max-concurrency 4 --memory-limit 16g --host 127.0.0.1 --port 18081 --no-advertise
```
