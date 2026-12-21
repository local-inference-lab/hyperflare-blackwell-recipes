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
  - Text-only by default (16-layer clipped-linear `E2B`/`E4B` and unified `12B`
    vision towers are not yet parameterized; `--image-concurrency` is rejected):
    `gemma-4-e2b` (9.5 GiB), `gemma-4-e4b` (14.9 GiB), `gemma-4-e4b-nvfp4`
    (`unsloth/`, 7.6 GiB), `gemma-4-12b` (22.3 GiB), `gemma-4-12b-nvfp4`
    (`unsloth/`, 8.7 GiB).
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

## Muse Glimmer 1.5

The `muse-glimmer-1.5-30b-nvfp4` recipe prepares the text decoder from
`meta-models/Muse-Glimmer-1.5-30B-NVFP4@10be8b0a`. Export on one GPU or
on two hosts with one GPU each using `ignition export --ranks 2` and
`ignition join`. The default context is 262,144 tokens with up to four
requests and 2,048-token prefill chunks.

The target uses W4A16 attention and output projections, NVFP4 MLPs and a
BF16 embedding table decoded from the checkpoint. Each continuation holds
39 BF16 sliding windows of 2,048 tokens. The 13 global layers use 128-token
BF16 pages. At TP2 each rank owns one global KV head. Both output shards
have 101,056 rows. Sampling excludes the 64 padding rows on rank 1.

DFlash2 uses `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd`.
Its five layers keep independent KV calibration scales and FP8 windows.
The default verification budget is 16 target rows with up to 15 draft
tokens. The chat template supports recipient headers, ATEM tool calls and
`low`, `medium`, `high` or `xhigh` reasoning effort (default `xhigh`).

Native serving checks on SM121 cover streamed text, tool calls and
four concurrent long prompts at TP1 and two-host TP2. For these checks
use `--mtp-draft-tokens 15 --no-mtp-adaptive-verification` at export and
`--memory-limit 40G --kv-cache-limit 1114112` per serving rank. Full
numerical qualification remains open.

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
