# Gemma 4 and Muse Spark recipes

## `gemma4`

- **Checkpoints and topology:** TP1, TP2, or TP4, 262,144-token context,
  128-token pages, text-only (no vision), default concurrency 4 (max 64),
  4,096-token prefill chunks, `--prompt-logprobs`, and
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64)`:
  - BF16 (`google/`): `gemma-4-e2b` (9.5 GiB), `gemma-4-e4b` (14.9 GiB),
    `gemma-4-12b` (22.3 GiB), `gemma-4-26b-a4b` (48.1 GiB), `gemma-4-31b`
    (58.3 GiB).
  - NVFP4: `gemma-4-e4b-nvfp4` (`unsloth/`, 7.6 GiB), `gemma-4-12b-nvfp4`
    (`unsloth/`, 8.7 GiB), `gemma-4-26b-a4b-nvfp4` (`nvidia/`, 17.5 GiB),
    `gemma-4-31b-nvfp4` (`nvidia/`, 30.4 GiB).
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
  history in fixed-size per-continuation circular FP8 E4M3 rings (`405 MiB`/row
  on 31B TP1), keeping paged KV storage global-only. `--packed-prefill` and
  `--mixed-prefill` are rejected with circular sliding-window KV;
  `--native-dense-activations` remains available.
- **Checkpoint admission:** Nonempty `baseten_modeling_overrides` are rejected
  during replacement resolution and configuration validation. The causal recipe
  does not support slot-decision or other custom modeling semantics.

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
