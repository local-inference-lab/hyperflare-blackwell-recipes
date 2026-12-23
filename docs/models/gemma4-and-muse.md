# Gemma 4 and Muse recipes

## `gemma4`

- **Checkpoints and topology:** TP1, TP2, or TP4, 262,144-token context,
  128-token pages, default concurrency 4 (max 64), 4,096-token prefill chunks,
  `--prompt-logprobs`, and
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64)`:
  - Vision enabled by default (`--image-concurrency` up to `max_concurrency`,
    or `--language-model-only` to drop the vision tower and reclaim KV capacity):
    `gemma-4-26b-a4b` (48.1 GiB), `gemma-4-26b-a4b-nvfp4` (`nvidia/`, 17.5 GiB),
    `gemma-4-31b` (58.3 GiB), `gemma-4-31b-nvfp4` (`nvidia/`, 30.4 GiB).
  - Audio enabled by default (12-layer 1024-dim BF16 USM Conformer audio encoder
    plus `embed_audio` projection for `/v1/audio/transcriptions` and
    `/v1/audio/translations` alongside chat/tools/reasoning; 16 kHz mono up to
    30 s / 750 soft tokens; pass `--no-audio` or `--language-model-only` to
    drop the audio tower and reclaim ~586–589 MiB/rank; 16-layer clipped-linear
    vision towers are not yet parameterized and reject `--image-concurrency`):
    `gemma-4-e2b` (9.5 GiB), `gemma-4-e4b` (14.9 GiB), `gemma-4-e4b-nvfp4`
    (`unsloth/`, 7.6 GiB). Audio encoder numerical parity against
    `transformers.models.gemma4` and CUDA graph capture/replay are verified on
    SM120 with synthetic checkpoint weights; full `ignition export` and live
    `flare run` on the published `google/gemma-4-E2B-it` / `E4B-it` checkpoints
    have not yet been run.
  - Text-only by default (unified `12B` vision tower is not yet parameterized;
    `--image-concurrency` is rejected):
    `gemma-4-12b` (22.3 GiB), `gemma-4-12b-nvfp4` (`unsloth/`, 8.7 GiB).
- **Speculation:** Rectangular verification defaulting to 5 drafts (max 7) with
  `google/gemma-4-*-it-assistant` (pinned in
  `hyperflare_recipes/recipes/gemma4/config.py`, or local `assistant/`
  directory). Default target-token capacity derives from
  `max(padded_concurrency, draft_tokens + 1)` (6 rows at default concurrency 4:
  5 drafts at batch 1, 1 at batch 2, width-one at batch 4).
- **Templates:** Always fetches Google's canonical templates by hidden size
  rather than publisher-bundled templates (see
  [sampling and frontend assets](../model-development.md#sampling-and-frontend-assets)).
- **Flags and sliding KV storage:** Non-shared sliding-window layers store
  history in fixed-size per-continuation circular rings (`405 MiB`/row in FP8
  E4M3 or `810 MiB`/row in BF16 on 31B TP1), keeping paged KV storage
  global-only (`5 MiB`/page in FP8 E4M3 or `10 MiB`/page in BF16 on 31B TP1).
  `--kv-cache-dtype {fp8,bf16}` selects FP8 E4M3 (default) or native 16-bit
  BF16 KV storage, avoiding FP8 KV quantization error at 2× KV byte cost and
  reducing fixed-memory paged-KV token and snapshot-slot capacity by ~51%
  (on 31B NVFP4 TP1 at ~62.8 GiB cache: `6,108` pages / `781,824` tokens /
  `75` snapshot slots in BF16 vs `12,544` / `1,605,632` / `154` in FP8).
  `--packed-prefill` and `--mixed-prefill` are rejected with circular
  sliding-window KV; `--native-dense-activations` remains available.
- **Checkpoint admission:** Nonempty `baseten_modeling_overrides` are rejected
  during replacement resolution and configuration validation. The causal recipe
  does not support slot-decision or other custom modeling semantics.

## `muse_glimmer` (`muse-glimmer-1.5-30b-nvfp4`)

- **Checkpoint and topology:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4@10be8b0a`
  (16.2 GiB stored / 19.8 GiB resident with vision + DFlash2 + BF16 embeddings),
  qualified at TP1 on SM120 with FP8 KV, vision, and DFlash2 on exported cores
  via `flare run --verify-weights`; `--native-dense-activations` is verified
  through live uncompiled SM120 preparation plus CPU tests and
  `--language-model-only` through `qualify/glimmer_text.py` text parity plus CPU
  planning tests (neither has been served through `flare run`), while two-host
  TP2 (`ignition export --ranks 2` and `ignition join`) and
  `--kv-cache-dtype bf16` are implemented and CPU-tested but not yet
  GPU-qualified. Default context is 262,144 tokens (up to 1,048,576),
  128-token pages, concurrency 4 (up to 32), 2,048-token prefill chunks, and
  `--prompt-logprobs`. Sampling follows the model card (`temperature=1.0`,
  `top_p=0.95`, `top_k=64`).
- **Text precision and KV storage:** Target text layers use `W4A16_NVFP4`
  attention/output projections, `NVFP4` (W4A4) SwiGLU MLPs, and BF16 embeddings
  expanded on load. Each continuation stores 39 circular sliding windows of
  2,048 tokens; the 13 global NoPE layers use 128-token paged KV storage.
  `--kv-cache-dtype {fp8,bf16}` selects FP8 E4M3 (default: 60 MiB/row with
  DFlash2, 851,968 B/page at TP1) or BF16 (100 MiB/row with DFlash2,
  1,703,936 B/page at TP1).
- **Multimodal vision (`PATCH_MERGE_IMAGE_PREPARATION` + `BRACKETED_IMAGE_LAYOUT`):**
  Prepares the 50-layer windowed/global vision tower (`MXFP8` attention and
  `mlp.fc2`, `W4A16_NVFP4` `mlp.fc1`, BF16 patch embedder with `(T,C)->(C,T)`
  column permutation, GELU adapter, text-space projection, and weightless
  perception RMSNorm) with on-GPU 32×32 bilinear position-embedding
  interpolation and 32×32-patch window partitioning across capacities
  `1024`, `4096`, and `16384` (up to 4 images of 4,096 merged tokens per
  request). Pass `--language-model-only` to omit the vision encoder and arena.
- **Speculation (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd`):**
  5-layer `W4A16_NVFP4` DFlash2 draft (resolved from a co-located `assistant/`
  directory when present, otherwise downloaded at its pinned revision) tapping
  layers 1/13/25/37/49 with 2,048-token FP8 sliding windows; defaults to 7 draft
  tokens (up to 15), 64 packed target rows, and 16 speculative graphs.
- **Template and reasoning:** Applies
  `hyperflare_recipes/recipes/muse_glimmer/assets/chat_template.patch.json`;
  supports recipient headers (`self` reasoning, `commentary`/`user` content),
  ATEM tool calls, and `low`, `medium`, `high`, or `xhigh` reasoning effort
  (default `xhigh`).

## `muse_spark` (`muse-spark-open-nvfp4`)

- **Checkpoint and topology:** `meta-models/Muse-Spark-Open-816B-A42B-NVFP4@4239e4db`
  (496.4 GiB stored / 507.9 GiB device, TP8 on SM120, 262,144-token context,
  128-token pages, text-only — image/audio/video not prepared, concurrency 4
  max 4, 4,096-token prefill chunks, `--prompt-logprobs`). Sampling follows the
  model card (`temperature=1.0`, `top_p=1.0`, `top_k=-1` — overriding
  `generation_config.json`'s `top_k=64`).
- **Speculation (`nvidia/Muse-Spark-Open-816B-A42B-DFlash2@fbec887a`):** 5-layer
  BF16 DFlash2 draft (~1.49 GiB/rank at TP8) tapping layers 3/19/31/47/59 with
  2,048-token unit-scale FP8 E4M3 sliding windows; defaults to 7 drafts, 32
  packed target rows, and 64-graph budget (49 packed + 3 width-one graphs at
  concurrency 4).
- **Template and reasoning:** Applies
  `hyperflare_recipes/recipes/muse_spark/assets/chat_template.patch.json`;
  reasoning effort accepts `low`, `medium`, `high`, `xhigh` (template default
  `xhigh`). Native recipient headers route `self` to reasoning, `commentary`/
  `user` to content, and tool recipients through ATEM function calls
  (`<|eom|>` separates messages; `<|eot|>` / `<|end_of_text|>` terminate).
- **Flags:** `--packed-prefill` (opt-in text-only packed `TERMINAL_PREFILL`),
  `--mixed-prefill` (ordinary width-1 and speculative Assistant MTP `width > 1`
  `MIXED` graphs), and `--native-dense-activations`.
